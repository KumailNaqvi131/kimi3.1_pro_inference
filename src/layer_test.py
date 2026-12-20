"""
layer_test.py - First run of real Kimi K3.1 Pro layers on the RTX 5090 (Windows, PyTorch + CUDA).

What it does
  * Runs the first N layers (default 4 = layers 0-3: three KDA layers + one DSA layer,
    one dense MLP + three MoE blocks with real routed experts) on the same tokens TWICE:
      - "bf16": always-on weights from the original checkpoint (the reference)
      - "fp8" : always-on weights from K31-alwayson-fp8 (dequantized to BF16 on the GPU)
    Routed experts are the original MXFP4 weights in both runs (read once from D:).
  * Reports per layer how far the FP8 run drifts from the BF16 run:
      cosine similarity, relative error, and how many of the 16 chosen experts per token match.
  * --selftest checks the building blocks (MXFP4 decode, FP8 decode, causal conv,
    attention, KDA recurrence) against independent implementations. Run it first.

Math follows Moonshot's modeling_kimi_linear.py (Kimi K3), FLA 0.6.0's naive KDA / gate /
gated-norm / DSA references, and compressed-tensors 0.20.1's MXFP4 unpacking.
DSA layers run as exact dense attention, which equals DSA while tokens <= 2048.

Read-only on all model files. Requires: torch (CUDA build). Usage:
    python layer_test.py --selftest
    python layer_test.py --src D:\\models\\Kimi-K3.1-Pro --fp8 D:\\models\\K31-alwayson-fp8
"""

import argparse
import json
import math
import os
import struct
import sys
import time

import torch
import torch.nn.functional as F

DEV = "cuda"
BF16 = torch.bfloat16
PREFIX = "language_model.model.layers."
DT = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn, "U8": torch.uint8}
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


# ============================== checkpoint reading ==============================
class Checkpoint:
    """Index of every tensor in a folder of .safetensors files (headers only)."""

    def __init__(self, folders):
        self.loc = {}
        folders = [folders] if isinstance(folders, str) else list(folders)
        files = [(d, fn) for d in folders for fn in sorted(os.listdir(d)) if fn.endswith(".safetensors")]
        for d, fn in files:
            path = os.path.join(d, fn)
            with open(path, "rb") as f:
                (hlen,) = struct.unpack("<Q", f.read(8))
                hdr = json.loads(f.read(hlen))
            hdr.pop("__metadata__", None)
            for name, info in hdr.items():
                s, e = info["data_offsets"]
                self.loc[name] = (path, 8 + hlen + s, e - s, info["dtype"], info["shape"])
        self.bytes_read = 0

    def __contains__(self, name):
        return name in self.loc

    def read(self, name, device=DEV, rows=None):
        path, off, n, dt, shape = self.loc[name]
        if rows is not None:                       # selected rows of a 2-D tensor
            row_bytes = n // shape[0]
            parts = []
            with open(path, "rb") as f:
                for r in rows:
                    f.seek(off + r * row_bytes)
                    parts.append(f.read(row_bytes))
            buf, shape = b"".join(parts), [len(rows)] + shape[1:]
        else:
            with open(path, "rb") as f:
                f.seek(off)
                buf = f.read(n)
        self.bytes_read += len(buf)
        t = torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(DT[dt]).reshape(shape)
        return t.to(device)


def dequant_fp8(w8, scale_inv):
    """FP8 E4M3 [R, C] with one scale per 128x128 block -> BF16."""
    R, C = w8.shape
    s = scale_inv.float().repeat_interleave(128, 0)[:R].repeat_interleave(128, 1)[:, :C]
    return (w8.float() * s).to(BF16)


def dequant_mxfp4(packed, scale):
    """compressed-tensors MXFP4: packed [R, C/2] uint8 (low nibble = even column),
    scale [R, C/32] uint8 E8M0 (2**(s-127)) -> BF16 [R, C]."""
    R = packed.shape[0]
    low, high = packed & 0x0F, (packed >> 4) & 0x0F
    codes = torch.stack((low, high), dim=-1).reshape(R, -1)            # [R, C]
    mag = E2M1.to(packed.device)[(codes & 0x07).long()]
    vals = torch.where((codes & 0x08).bool(), -mag, mag)
    s = torch.exp2(scale.float() - 127.0)                                 # [R, C/32]
    return (vals.view(R, -1, 32) * s[..., None]).reshape(R, -1).to(BF16)


class Weights:
    """Gets always-on weights for one variant ('bf16' or 'fp8') and routed experts."""

    def __init__(self, src, fp8):
        self.src, self.fp8 = src, fp8

    def get(self, name, variant):
        if variant == "fp8" and name in self.fp8:
            t = self.fp8.read(name)
            if t.dtype == torch.float8_e4m3fn:
                return dequant_fp8(t, self.fp8.read(name[:-len("weight")] + "weight_scale_inv"))
            return t
        return self.src.read(name)

    def expert(self, layer, e):
        p = f"{PREFIX}{layer}.block_sparse_moe.experts.{e}."
        return {w: dequant_mxfp4(self.src.read(p + w + ".weight_packed"), self.src.read(p + w + ".weight_scale"))
                for w in ("w1", "w2", "w3")}

    def expert_offset(self, layer, e):
        path, off, *_ = self.src.loc[f"{PREFIX}{layer}.block_sparse_moe.experts.{e}.w1.weight_packed"]
        return (path, off)


# ============================== model math ==============================
def lin(x, w):
    return x @ w.t()


def rmsnorm(x, w, eps):
    xf = x.float()
    xf = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return w * xf.to(x.dtype)


def situ(gate, up, beta, lin_beta):
    g, u = gate.float(), up.float()
    a = beta * torch.tanh(g / beta) * torch.sigmoid(g)
    u = lin_beta * torch.tanh(u / lin_beta)
    return (a * u).to(gate.dtype)


def mlp(x, w, p, cfg):
    h = situ(lin(x, w[p + "gate_proj.weight"]), lin(x, w[p + "up_proj.weight"]), cfg["beta"], cfg["lin_beta"])
    return lin(h, w[p + "down_proj.weight"])


def causal_conv_silu(x, weight):
    """Depthwise causal conv (kernel K) + SiLU. x [T, C] bf16, weight [C, 1, K] f32."""
    K = weight.shape[-1]
    xt = F.pad(x.float().t().unsqueeze(0), (K - 1, 0))
    y = F.conv1d(xt, weight.float(), groups=x.shape[1])
    return F.silu(y).squeeze(0).t().to(x.dtype)


def kda_recurrent(q, k, v, g, beta, scale):
    """FLA naive_recurrent_kda for one sequence. q,k,g [T,H,K]; v [T,H,V]; beta [T,H]."""
    dtype = v.dtype
    q, k, v, g, beta = (t.float() for t in (q, k, v, g, beta))
    q = q * scale
    T, H, Kd = q.shape
    S = q.new_zeros(H, Kd, v.shape[-1])
    o = torch.zeros_like(v)
    for i in range(T):
        S = S * g[i].exp()[..., None]
        S = S + torch.einsum("hk,hv->hkv", beta[i][:, None] * k[i], v[i] - (k[i][..., None] * S).sum(-2))
        o[i] = torch.einsum("hk,hkv->hv", q[i], S)
    return o.to(dtype)


def kda_attention(x, w, p, cfg):
    H, D = cfg["kda_heads"], cfg["kda_head_dim"]
    T = x.shape[0]
    q = causal_conv_silu(lin(x, w[p + "q_proj.weight"]), w[p + "q_conv1d.weight"]).view(T, H, D)
    k = causal_conv_silu(lin(x, w[p + "k_proj.weight"]), w[p + "k_conv1d.weight"]).view(T, H, D)
    v = causal_conv_silu(lin(x, w[p + "v_proj.weight"]), w[p + "v_conv1d.weight"]).view(T, H, D)
    g = lin(lin(x, w[p + "f_a_proj.weight"]), w[p + "f_b_proj.weight"]).view(T, H, D)
    g = g.float() + w[p + "dt_bias"].float().view(H, D)                      # lower-bound gate
    # The checkpoint stores A_log with 128 entries for 96 heads; vLLM loads the first
    # num_heads entries (narrow from offset 0 at tensor-parallel size 1), so we do the same.
    a_log = w[p + "A_log"].float()
    if a_log.numel() != H and not cfg.get("_alog_reported"):
        tail = a_log[H:]
        print(f"  note: A_log has {a_log.numel()} entries for {H} heads; using the first {H}. "
              f"Unused tail: min {tail.min().item():.4g}, max {tail.max().item():.4g}")
        cfg["_alog_reported"] = True
    g = cfg["gate_lower_bound"] * torch.sigmoid(a_log[:H].exp().view(H, 1) * g)
    beta = torch.sigmoid(lin(x, w[p + "b_proj.weight"]).float())
    q = q.float() / torch.sqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6)  # in-kernel L2 norm
    k = k.float() / torch.sqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    o = kda_recurrent(q, k, v, g, beta, D ** -0.5)                            # [T, H, D] bf16
    gate = lin(x, w[p + "g_proj.weight"]).view(T, H, D).float()               # gated RMSNorm, sigmoid
    of = o.float()
    of = of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + cfg["eps"]) * w[p + "o_norm.weight"].float()
    o = (of * torch.sigmoid(gate)).to(BF16).reshape(T, H * D)
    return lin(o, w[p + "o_proj.weight"])


def mla_attention(x, w, p, cfg):
    """Gated MLA, no RoPE. Equals the layer's DSA while T <= index_topk (all keys selected)."""
    T, H = x.shape[0], cfg["heads"]
    nope, rope, vd, kvr = cfg["qk_nope"], cfg["qk_rope"], cfg["v_dim"], cfg["kv_lora"]
    qa = rmsnorm(lin(x, w[p + "q_a_proj.weight"]), w[p + "q_a_layernorm.weight"], 1e-6)
    q = lin(qa, w[p + "q_b_proj.weight"]).view(T, H, nope + rope)
    ckv = lin(x, w[p + "kv_a_proj_with_mqa.weight"])
    k_lat, k_rot = ckv.split([kvr, rope], dim=-1)
    kv = lin(rmsnorm(k_lat, w[p + "kv_a_layernorm.weight"], 1e-6), w[p + "kv_b_proj.weight"]).view(T, H, nope + vd)
    k_nope, v = kv.split([nope, vd], dim=-1)
    k = torch.cat([k_nope, k_rot[:, None, :].expand(T, H, rope)], dim=-1)
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                       is_causal=True, scale=(nope + rope) ** -0.5)
    o = o[0].transpose(0, 1).reshape(T, H * vd)
    o = o * lin(x, w[p + "g_proj.weight"]).sigmoid()
    return lin(o, w[p + "o_proj.weight"])


def route(x, w, p, cfg):
    logits = x.float() @ w[p + "gate.weight"].float().t()
    scores = logits.sigmoid()
    choice = scores + w[p + "gate.e_score_correction_bias"].float()[None]
    idx = torch.topk(choice, cfg["topk"], dim=-1, sorted=False).indices
    wts = scores.gather(1, idx)
    wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scale"]
    return idx, wts


def attn_res(prefix, block, w_proj, w_norm, eps):
    v = torch.cat([block, prefix[:, None]], dim=1)                       # [T, n+1, D]
    vf = v.float()
    k = vf * torch.rsqrt(vf.pow(2).mean(-1, keepdim=True) + eps)
    sw = w_norm.float() * w_proj.squeeze(0).float()
    probs = (k * sw).sum(-1).softmax(-1)[:, None]                        # [T, 1, n+1]
    return (probs @ vf).squeeze(1).to(v.dtype)


# ============================== driver ==============================
def layer_weight_names(src, L):
    p = f"{PREFIX}{L}."
    return [n for n in src.loc if n.startswith(p) and ".experts." not in n]


def run(args):
    cfg_all = json.load(open(os.path.join(args.src, "config.json"), encoding="utf-8"))
    tc = cfg_all.get("text_config", cfg_all)
    la = tc["linear_attn_config"]
    cfg = dict(eps=tc["rms_norm_eps"], heads=tc["num_attention_heads"], qk_nope=tc["qk_nope_head_dim"],
               qk_rope=tc["qk_rope_head_dim"], v_dim=tc["v_head_dim"], kv_lora=tc["kv_lora_rank"],
               kda_heads=la["num_heads"], kda_head_dim=la["head_dim"], gate_lower_bound=la["gate_lower_bound"],
               beta=tc["activation_situ_beta"], lin_beta=tc["activation_situ_linear_beta"],
               topk=tc["num_experts_per_token"], routed_scale=tc["routed_scaling_factor"],
               block=tc["attn_res_block_size"], dense=tc["first_k_dense_replace"],
               index_topk=tc["dsa_config"]["index_topk"])
    kda_set = {i - 1 for i in la["kda_layers"]}                          # config is 1-based
    assert args.tokens <= cfg["index_topk"], "dense attention equals DSA only up to index_topk tokens"

    print("Indexing checkpoints (headers only)...")
    W = Weights(Checkpoint(args.bf16_dirs or args.src), Checkpoint(args.fp8))
    g = torch.Generator().manual_seed(args.seed)
    ids = torch.randint(1000, 100000, (args.tokens,), generator=g).tolist()
    emb = W.src.read("language_model.model.embed_tokens.weight", rows=ids)   # [T, 7168] bf16
    T, Dm = emb.shape
    state = {v: dict(hidden=emb.clone(), block=emb.new_zeros(T, 0, Dm)) for v in ("bf16", "fp8")}
    results, t_start = [], time.time()

    for L in range(args.layers):
        t0 = time.time()
        is_kda = L in kda_set
        names = layer_weight_names(W.src, L)
        p = f"{PREFIX}{L}."
        out, routes, ws = {}, {}, {}
        for var in ("bf16", "fp8"):
            w = {n: W.get(n, var) for n in names}
            ws[var] = w
            st = state[var]
            prefix = st["hidden"]
            h = attn_res(prefix, st["block"], w[p + "self_attention_res_proj.weight"],
                         w[p + "self_attention_res_norm.weight"], cfg["eps"]) if st["block"].shape[1] > 0 else prefix
            if L % cfg["block"] == 0:
                st["block"] = torch.cat([st["block"], prefix[:, None]], dim=1)
                prefix = None
            a_in = rmsnorm(h, w[p + "input_layernorm.weight"], cfg["eps"])
            a = kda_attention(a_in, w, p + "self_attn.", cfg) if is_kda else mla_attention(a_in, w, p + "self_attn.", cfg)
            prefix = a if prefix is None else prefix + a
            h2 = attn_res(prefix, st["block"], w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            st["prefix"], st["attn_out"] = prefix, a
            st["mlp_in"] = rmsnorm(h2, w[p + "post_attention_layernorm.weight"], cfg["eps"])
            if L < cfg["dense"]:
                st["mlp_out"] = mlp(st["mlp_in"], w, p + "mlp.", cfg)
            else:
                routes[var] = route(st["mlp_in"], w, p + "block_sparse_moe.", cfg)

        # Routed experts: union of both variants' choices, each read once, in disk order
        n_exp = 0
        if L >= cfg["dense"]:
            mp = p + "block_sparse_moe."
            acc, lat = {}, {}
            for var in ("bf16", "fp8"):
                lat[var] = lin(state[var]["mlp_in"], ws[var][mp + "routed_expert_down_proj.weight"])
                acc[var] = torch.zeros(T, lat[var].shape[1], device=DEV, dtype=torch.float32)
            needed = sorted({int(e) for var in routes for e in routes[var][0].unique().tolist()},
                            key=lambda e: W.expert_offset(L, e))
            n_exp = len(needed)
            for e in needed:
                ew = W.expert(L, e)
                for var in ("bf16", "fp8"):
                    idx, wts = routes[var]
                    tok, slot = (idx == e).nonzero(as_tuple=True)
                    if tok.numel() == 0:
                        continue
                    xe = lat[var][tok]
                    ye = lin(situ(lin(xe, ew["w1"]), lin(xe, ew["w3"]), cfg["beta"], cfg["lin_beta"]), ew["w2"])
                    acc[var].index_add_(0, tok, ye.float() * wts[tok, slot][:, None])
                del ew
            for var in ("bf16", "fp8"):
                w = ws[var]
                y = rmsnorm(acc[var].to(BF16), w[mp + "routed_expert_norm.weight"], cfg["eps"])
                y = lin(y, w[mp + "routed_expert_up_proj.weight"])
                state[var]["mlp_out"] = y + mlp(state[var]["mlp_in"], w, mp + "shared_experts.", cfg)

        for var in ("bf16", "fp8"):
            st = state[var]
            st["hidden"] = st["prefix"] + st["mlp_out"]
        ws.clear()
        torch.cuda.empty_cache()

        a, b = state["bf16"]["hidden"].float(), state["fp8"]["hidden"].float()
        ok = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
        cos = F.cosine_similarity(a, b, dim=-1).mean().item()
        rel = ((a - b).norm() / a.norm()).item()
        aa, ab = state["bf16"]["attn_out"].float(), state["fp8"]["attn_out"].float()
        attn_rel = ((aa - ab).norm() / aa.norm()).item()
        overlap = None
        if routes:
            i1, i2 = routes["bf16"][0], routes["fp8"][0]
            overlap = sum(len(set(i1[t].tolist()) & set(i2[t].tolist())) for t in range(T)) / (T * cfg["topk"])
        r = dict(layer=L, type="KDA" if is_kda else "DSA", finite=ok, cos=cos, rel_err=rel, attn_rel_err=attn_rel,
                 expert_overlap=overlap, experts_read=n_exp, hidden_rms=a.pow(2).mean().sqrt().item(),
                 seconds=time.time() - t0)
        results.append(r)
        ov = "  -  " if overlap is None else f"{overlap*100:5.1f}%"
        print(f"layer {L:2d} {r['type']}  finite={ok}  cos={cos:.6f}  rel.err={rel*100:6.3f}%  "
              f"attn rel.err={attn_rel*100:6.3f}%  experts same={ov}  experts read={n_exp:4d}  "
              f"rms={r['hidden_rms']:.3f}  {r['seconds']:.0f}s")

    summary = dict(tokens=T, token_ids=ids, layers=results, gb_read=W.src.bytes_read / 1e9 + W.fp8.bytes_read / 1e9,
                   minutes=(time.time() - t_start) / 60, peak_vram_gb=torch.cuda.max_memory_allocated() / 1e9)
    with open("layer_test_results.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=1)
    print(f"\nRead {summary['gb_read']:.1f} GB in {summary['minutes']:.1f} min, peak VRAM {summary['peak_vram_gb']:.1f} GB."
          " Wrote layer_test_results.json")


# ============================== self-test ==============================
def selftest():
    torch.manual_seed(0)
    ok = True

    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  {'PASS' if cond else 'FAIL'}  {name} {detail}")

    # 1. MXFP4: vectorized decode vs. scalar decode of individual elements
    packed = torch.randint(0, 256, (6, 32), dtype=torch.uint8, device=DEV)
    scale = torch.randint(110, 135, (6, 2), dtype=torch.uint8, device=DEV)
    full = dequant_mxfp4(packed, scale).float().cpu()
    vals = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    bad = 0
    for r in range(6):
        for c in range(64):
            byte = int(packed[r, c // 2])
            nib = byte & 0x0F if c % 2 == 0 else byte >> 4
            v = vals[nib & 7] * (-1 if nib & 8 else 1) * 2.0 ** (int(scale[r, c // 32]) - 127)
            bad += abs(v - float(full[r, c])) > 1e-6 * max(1.0, abs(v))
    check("MXFP4 decode (low nibble = even column, 2^(s-127) per 32)", bad == 0, f"mismatches={bad}")

    # 2. FP8: torch's float8 decode of known codes
    codes = torch.tensor([0x38, 0x7E, 0x01, 0xB8, 0x00], dtype=torch.uint8)
    dec = codes.view(torch.float8_e4m3fn).float().tolist()
    check("FP8 E4M3 decode", dec == [1.0, 448.0, 2.0 ** -9, -1.0, 0.0], str(dec))

    # 3. Causal depthwise conv vs. explicit loop
    x = torch.randn(10, 8, device=DEV, dtype=BF16)
    wc = torch.randn(8, 1, 4, device=DEV)
    y = causal_conv_silu(x, wc).float()
    ref = torch.zeros(10, 8, device=DEV)
    for t in range(10):
        for j in range(4):
            s = t - 3 + j
            if s >= 0:
                ref[t] += wc[:, 0, j] * x[s].float()
    ref = F.silu(ref)
    check("causal conv (last tap = current token)", torch.allclose(y, ref, atol=0.05, rtol=0.02))

    # 4. Attention: SDPA (q/k dim 192, v dim 128, causal) vs. explicit softmax
    q, k, v = (torch.randn(1, 4, 7, d, device=DEV) for d in (192, 192, 128))
    o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=192 ** -0.5)
    s = (q @ k.transpose(-1, -2)) * 192 ** -0.5
    s = s.masked_fill(torch.triu(torch.ones(7, 7, dtype=torch.bool, device=DEV), 1), float("-inf"))
    check("causal attention, unequal q/v dims", torch.allclose(o, s.softmax(-1) @ v, atol=1e-4))

    # 5. KDA recurrence vs. FLA's naive_chunk_kda (independent chunked formulation)
    T, H, K = 64, 2, 16
    qk = [F.normalize(torch.randn(T, H, K, device=DEV), dim=-1) for _ in range(2)]
    vv = torch.randn(T, H, K, device=DEV)
    gg = -5 * torch.sigmoid(torch.randn(T, H, K, device=DEV))
    bb = torch.rand(T, H, device=DEV)
    o1 = kda_recurrent(qk[0], qk[1], vv, gg, bb, K ** -0.5)
    o2 = _naive_chunk_kda(qk[0], qk[1], vv, gg, bb, K ** -0.5)
    check("KDA recurrence vs. chunked reference", torch.allclose(o1, o2, atol=1e-3, rtol=1e-3),
          f"max diff={float((o1 - o2).abs().max()):.2e}")

    # 6. AttnRes with one snapshot equals a softmax mix of the two inputs
    pfx, blk = torch.randn(3, 8, device=DEV), torch.randn(3, 1, 8, device=DEV)
    out = attn_res(pfx, blk, torch.zeros(1, 8, device=DEV), torch.ones(8, device=DEV), 1e-5)
    check("AttnRes with zero scores = average of inputs", torch.allclose(out, (pfx + blk[:, 0]) / 2, atol=1e-5))

    print("\nSELFTEST:", "PASS" if ok else "FAIL")
    return ok


def _naive_chunk_kda(q, k, v, g, beta, scale, BT=64):
    """FLA naive_chunk_kda (fla 0.6.0, ops/kda/naive.py) for one sequence, H heads, T % BT == 0."""
    q, k, v, g, beta = (t.float().transpose(0, 1).reshape(t.shape[1], -1, BT, *t.shape[2:]) for t in (q, k, v, g, beta))
    q = q * scale
    g = g.cumsum(-2)
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), 0)
    A = torch.zeros(*g.shape[:-1], BT, device=q.device)
    for i in range(BT):
        A[..., i] = torch.einsum("...cd,...d->...c", k * (g - g[..., i:i + 1, :]).exp(), k[..., i, :])
    A = A * beta[..., None]
    A = -A.masked_fill(mask, 0)
    for i in range(1, BT):
        A[..., i, :i] = A[..., i, :i].clone() + (A[..., i, :, None].clone() * A[..., :, :i].clone()).sum(-2)
    A = (A + torch.eye(BT, device=q.device)) * beta[..., None, :]
    w_, u = A @ (g.exp() * k), A @ v
    H, NT = q.shape[0], q.shape[1]
    S = q.new_zeros(H, k.shape[-1], v.shape[-1])
    o = torch.zeros_like(v)
    mask = torch.triu(torch.ones(BT, BT, dtype=torch.bool, device=q.device), 1)
    for i in range(NT):
        qi, ki, ui, gi, wi = q[:, i], k[:, i], u[:, i], g[:, i], w_[:, i]
        Aqk = torch.zeros(H, BT, BT, device=q.device)
        for j in range(BT):
            Aqk[..., j] = torch.einsum("...cd,...d->...c", qi * (gi - gi[:, j:j + 1]).exp(), ki[:, j])
        Aqk = Aqk.masked_fill(mask, 0)
        vi = ui - wi @ S
        o[:, i] = (qi * gi.exp()) @ S + Aqk @ vi
        S = S * gi[:, -1].exp()[..., None]
        S = S + ((gi[:, -1:] - gi).exp() * ki).transpose(-1, -2) @ vi
    return o.reshape(H, -1, v.shape[-1]).transpose(0, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--src", help="model folder: config.json (and BF16 shards unless --bf16-dirs is given)")
    ap.add_argument("--bf16-dirs", nargs="+",
                    help="folders holding the original shards, e.g. C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd")
    ap.add_argument("--fp8")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if not torch.cuda.is_available():
        sys.exit("CUDA not available")
    print(f"torch {torch.__version__}, {torch.cuda.get_device_name(0)}")
    torch.set_grad_enabled(False)
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if not (args.src and args.fp8):
        sys.exit("--src and --fp8 are required (or use --selftest)")
    run(args)


if __name__ == "__main__":
    main()
