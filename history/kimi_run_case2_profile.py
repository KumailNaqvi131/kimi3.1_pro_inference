"""
kimi_run.py - Full Kimi K3.1 Pro text generation on one RTX 5090 (Windows), all 93 layers.

Memory plan
  * Always-on weights: FP8 folder (C:) loaded ONCE into RAM (~60 GB); the first layers'
    weights are kept resident on the GPU (--vram-resident-gb), the rest copied per use.
  * Routed experts (MXFP4, 17.55 MB each): read from disk on demand, one read per expert,
    kept in an LRU cache in RAM (--expert-cache-gb). Several expert folders can be given
    (--expert-dirs); the first folder holding an expert wins, so tiered SSD/HDD setups work.
  * KDA layers keep a fixed recurrent state + short-conv history; DSA layers keep a KV cache.
    DSA runs as exact dense attention, which equals DSA while total tokens <= 2048.

Outputs (for the baseline-vs-optimized comparison)
  run_log.json        timings, bytes read per folder, cache hits, generated text, top-5 per step
  routing_log.jsonl   every token's 16 experts + weights per layer (expert-usage data)

Math: identical to layer_test.py (imported from it). Run `python layer_test.py --selftest` first.
Needs: torch (CUDA), transformers, tiktoken (for Moonshot's tokenizer).

Usage:
    python kimi_run.py --src D:\\models\\Kimi-K3.1-Pro --fp8 C:\\models\\K31-alwayson-fp8 ^
                       --expert-dirs D:\\models\\Kimi-K3.1-Pro --prompt "The capital of France is" --max-new-tokens 3

Profiling (per-phase timings in run_log.json + a summary table at the end):
    add  --profile --out-dir logs\\profile
"""

import argparse
import collections
import contextlib
import json
import os
import re
import struct
import sys
import time

import torch
import torch.nn.functional as F

from layer_test import (BF16, DT, PREFIX, attn_res, dequant_fp8, dequant_mxfp4, lin, mlp, rmsnorm, route, situ)

DEV = "cuda"


# ============================== optional per-phase profiler (--profile) ==============================
class Profiler:
    """Adds up wall time per named phase. With --profile, every phase boundary waits for the GPU
    (torch.cuda.synchronize) so GPU work is charged to the phase that launched it. Without it,
    every timer is a no-op. Phases never nest, so the parts add up to the step total."""

    def __init__(self):
        self.on = False
        self.t = collections.defaultdict(float)
        self.n = collections.Counter()
        self._null = contextlib.nullcontext()

    def __call__(self, name):
        return _Span(self, name) if self.on else self._null

    def take(self):
        out = {k: round(v, 4) for k, v in sorted(self.t.items(), key=lambda kv: -kv[1])}
        counts = dict(self.n)
        self.t.clear()
        self.n.clear()
        return out, counts


class _Span:
    __slots__ = ("p", "name", "t0")

    def __init__(self, p, name):
        self.p, self.name = p, name

    def __enter__(self):
        torch.cuda.synchronize()
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        torch.cuda.synchronize()
        self.p.t[self.name] += time.perf_counter() - self.t0
        self.p.n[self.name] += 1
        return False


PROF = Profiler()
EXP_RE = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123]\.weight_(?:packed|scale))$")


def read_header(path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    hdr.pop("__metadata__", None)
    return hdr, 8 + hlen


def bytes_to_tensor(buf, dtype, shape):
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(DT[dtype]).reshape(shape)


# ============================== always-on weights (RAM / VRAM) ==============================
class AlwaysOn:
    def __init__(self, fp8_dir, vram_resident_gb, n_layers):
        t0 = time.time()
        self.layers = collections.defaultdict(dict)   # L -> name -> (tensor, scale_or_None)
        self.globals = {}
        raw = {}
        for fn in sorted(f for f in os.listdir(fp8_dir) if f.endswith(".safetensors")):
            path = os.path.join(fp8_dir, fn)
            hdr, base = read_header(path)
            with open(path, "rb") as f:
                for name, info in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                    s, e = info["data_offsets"]
                    f.seek(base + s)
                    raw[name] = bytes_to_tensor(f.read(e - s), info["dtype"], info["shape"])
        for name, t in raw.items():
            if name.endswith("weight_scale_inv"):
                continue
            scale = raw.get(name[:-len("weight")] + "weight_scale_inv") if name.endswith("weight") else None
            m = re.match(re.escape(PREFIX) + r"(\d+)\.(.*)$", name)
            if m:
                self.layers[int(m.group(1))][name] = (t, scale)
            else:
                self.globals[name] = t
        del raw
        self.load_seconds = time.time() - t0
        # keep the first layers resident on the GPU (FP8 stays FP8, ~half the bytes of BF16)
        budget, used, self.resident = vram_resident_gb * 1e9, 0, []
        for L in range(n_layers):
            size = sum(t.numel() * t.element_size() + (s.numel() * 4 if s is not None else 0)
                       for t, s in self.layers[L].values())
            if used + size > budget:
                break
            self.layers[L] = {n: (t.to(DEV), None if s is None else s.to(DEV)) for n, (t, s) in self.layers[L].items()}
            used += size
            self.resident.append(L)
        self.resident_gb = used / 1e9

    def layer(self, L):
        out = {}
        for n, (t, s) in self.layers[L].items():
            with PROF("alwayson_to_gpu"):
                t = t.to(DEV, non_blocking=True)
                s = None if s is None else s.to(DEV)
            if t.dtype == torch.float8_e4m3fn:
                with PROF("alwayson_fp8_decode"):
                    out[n] = dequant_fp8(t, s)
            else:
                out[n] = t
        return out


# ============================== routed experts (disk + RAM cache) ==============================
class ExpertStore:
    def __init__(self, dirs, cache_gb):
        self.loc = {}                                  # (L, e) -> (path, start, end, {part: (rel, n, dtype, shape)})
        self.root_of = {}
        for d in dirs:
            for fn in sorted(f for f in os.listdir(d) if f.endswith(".safetensors")):
                path = os.path.join(d, fn)
                hdr, base = read_header(path)
                found = collections.defaultdict(dict)
                for name, info in hdr.items():
                    m = EXP_RE.search(name)
                    if m:
                        s, e = info["data_offsets"]
                        found[(int(m.group(1)), int(m.group(2)))][m.group(3)] = (base + s, e - s, info["dtype"], info["shape"])
                for key, parts in found.items():
                    if key in self.loc or len(parts) != 6:
                        continue
                    start = min(p[0] for p in parts.values())
                    end = max(p[0] + p[1] for p in parts.values())
                    self.loc[key] = (path, start, end, {k: (o - start, n, dt, sh) for k, (o, n, dt, sh) in parts.items()})
                    self.root_of[key] = d
        self.cache = collections.OrderedDict()
        self.cache_bytes, self.cache_limit = 0, cache_gb * 1e9
        self.hits = self.misses = 0
        self.bytes_by_dir = collections.Counter()
        self.read_seconds = 0.0
        # per-folder timer names, e.g. "expert_read_C" / "expert_read_D"
        self.read_label = {d: "expert_read_" + (os.path.splitdrive(os.path.abspath(d))[0].rstrip(":") or str(i))
                           for i, d in enumerate(dirs)}

    def order(self, keys):
        return sorted(keys, key=lambda k: (self.loc[k][0], self.loc[k][1]))

    def get(self, key):
        if key in self.cache:
            self.cache.move_to_end(key)
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        path, start, end, parts = self.loc[key]
        t0 = time.time()
        with PROF(self.read_label[self.root_of[key]]):
            with open(path, "rb", buffering=0) as f:
                f.seek(start)
                buf = f.read(end - start)
        self.read_seconds += time.time() - t0
        self.bytes_by_dir[self.root_of[key]] += len(buf)
        with PROF("expert_unpack"):
            tensors = {k: bytes_to_tensor(buf[r:r + n], dt, sh) for k, (r, n, dt, sh) in parts.items()}
        size = end - start
        while self.cache and self.cache_bytes + size > self.cache_limit:
            _, old = self.cache.popitem(last=False)
            self.cache_bytes -= sum(t.numel() for t in old.values())
        if size <= self.cache_limit:
            self.cache[key] = tensors
            self.cache_bytes += size
        return tensors

    def weights(self, key):
        t = self.get(key)
        with PROF("expert_to_gpu"):
            g = {k: v.to(DEV) for k, v in t.items()}
        with PROF("expert_4bit_decode"):
            return {w: dequant_mxfp4(g[w + ".weight_packed"], g[w + ".weight_scale"]) for w in ("w1", "w2", "w3")}


# ============================== attention with caches ==============================
def kda_layer(x, w, p, cfg, cache):
    """KDA for T new tokens, continuing from cache (conv history + recurrent state)."""
    H, D, Kc = cfg["kda_heads"], cfg["kda_head_dim"], 4
    T = x.shape[0]

    def conv(name, proj):
        y = lin(x, w[p + proj + ".weight"])
        hist = cache.get(name)
        if hist is None:
            hist = y.new_zeros(Kc - 1, y.shape[1])
        xin = torch.cat([hist, y], dim=0)
        cache[name] = xin[-(Kc - 1):].clone()
        out = F.conv1d(xin.float().t().unsqueeze(0), w[p + name + "_conv1d.weight"].float(), groups=y.shape[1])
        return F.silu(out).squeeze(0).t().to(BF16)

    q = conv("q", "q_proj").view(T, H, D)
    k = conv("k", "k_proj").view(T, H, D)
    v = conv("v", "v_proj").view(T, H, D)
    g = lin(lin(x, w[p + "f_a_proj.weight"]), w[p + "f_b_proj.weight"]).view(T, H, D)
    g = g.float() + w[p + "dt_bias"].float().view(H, D)
    g = cfg["gate_lower_bound"] * torch.sigmoid(w[p + "A_log"].float()[:H].exp().view(H, 1) * g)
    beta = torch.sigmoid(lin(x, w[p + "b_proj.weight"]).float())
    q = q.float() / torch.sqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
    k = k.float() / torch.sqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    vf = v.float()
    S = cache.get("S")
    if S is None:
        S = q.new_zeros(H, D, D)
    o = torch.empty_like(vf)
    for i in range(T):                                      # FLA naive_recurrent_kda
        S = S * g[i].exp()[..., None]
        S = S + torch.einsum("hk,hv->hkv", beta[i][:, None] * k[i], vf[i] - (k[i][..., None] * S).sum(-2))
        o[i] = torch.einsum("hk,hkv->hv", q[i], S)
    cache["S"] = S
    o = o.to(BF16).float()
    gate = lin(x, w[p + "g_proj.weight"]).view(T, H, D).float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + cfg["eps"]) * w[p + "o_norm.weight"].float()
    o = (o * torch.sigmoid(gate)).to(BF16).reshape(T, H * D)
    return lin(o, w[p + "o_proj.weight"])


def mla_layer(x, w, p, cfg, cache):
    T, H = x.shape[0], cfg["heads"]
    nope, rope, vd, kvr = cfg["qk_nope"], cfg["qk_rope"], cfg["v_dim"], cfg["kv_lora"]
    qa = rmsnorm(lin(x, w[p + "q_a_proj.weight"]), w[p + "q_a_layernorm.weight"], 1e-6)
    q = lin(qa, w[p + "q_b_proj.weight"]).view(T, H, nope + rope)
    k_lat, k_rot = lin(x, w[p + "kv_a_proj_with_mqa.weight"]).split([kvr, rope], dim=-1)
    kv = lin(rmsnorm(k_lat, w[p + "kv_a_layernorm.weight"], 1e-6), w[p + "kv_b_proj.weight"]).view(T, H, nope + vd)
    k_nope, v = kv.split([nope, vd], dim=-1)
    k = torch.cat([k_nope, k_rot[:, None, :].expand(T, H, rope)], dim=-1)
    first = "k" not in cache
    cache["k"] = k if first else torch.cat([cache["k"], k], dim=0)
    cache["v"] = v if first else torch.cat([cache["v"], v], dim=0)
    assert first or T == 1, "after the prompt, tokens are processed one at a time"
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], cache["k"].transpose(0, 1)[None],
                                       cache["v"].transpose(0, 1)[None], is_causal=first,
                                       scale=(nope + rope) ** -0.5)
    o = o[0].transpose(0, 1).reshape(T, H * vd)
    o = o * lin(x, w[p + "g_proj.weight"]).sigmoid()
    return lin(o, w[p + "o_proj.weight"])


# ============================== one forward pass ==============================
def forward(ids, model, caches, step_log, routing_out, pos0):
    cfg, A, X = model["cfg"], model["always"], model["experts"]
    with PROF("embed"):
        emb = A.globals["language_model.model.embed_tokens.weight"][torch.tensor(ids)].to(DEV)
    T, Dm = emb.shape
    hidden, block = emb, emb.new_zeros(T, 0, Dm)
    for L in range(cfg["n_layers"]):
        t0, b0, h0, m0 = time.time(), sum(X.bytes_by_dir.values()), X.hits, X.misses
        w, p = A.layer(L), f"{PREFIX}{L}."
        prefix = hidden
        with PROF("residual_norm"):
            h = attn_res(prefix, block, w[p + "self_attention_res_proj.weight"], w[p + "self_attention_res_norm.weight"],
                         cfg["eps"]) if block.shape[1] > 0 else prefix
            if L % cfg["block"] == 0:
                block = torch.cat([block, prefix[:, None]], dim=1)
                prefix = None
            a_in = rmsnorm(h, w[p + "input_layernorm.weight"], cfg["eps"])
        layer_fn = kda_layer if L in cfg["kda"] else mla_layer
        with PROF("attention_kda" if L in cfg["kda"] else "attention_dsa"):
            a = layer_fn(a_in, w, p + "self_attn.", cfg, caches[L])
        with PROF("residual_norm"):
            prefix = a if prefix is None else prefix + a
            h2 = attn_res(prefix, block, w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            m_in = rmsnorm(h2, w[p + "post_attention_layernorm.weight"], cfg["eps"])
        if L < cfg["dense"]:
            with PROF("dense_mlp"):
                m_out = mlp(m_in, w, p + "mlp.", cfg)
            n_exp = 0
        else:
            mp = p + "block_sparse_moe."
            with PROF("router"):
                idx, wts = route(m_in, w, mp, cfg)
                lat = lin(m_in, w[mp + "routed_expert_down_proj.weight"])
                acc = torch.zeros(T, lat.shape[1], device=DEV, dtype=torch.float32)
                needed = X.order({(L, int(e)) for e in idx.unique().tolist()})
            for key in needed:
                ew = X.weights(key)
                with PROF("expert_matmul"):
                    tok, slot = (idx == key[1]).nonzero(as_tuple=True)
                    xe = lat[tok]
                    ye = lin(situ(lin(xe, ew["w1"]), lin(xe, ew["w3"]), cfg["beta"], cfg["lin_beta"]), ew["w2"])
                    acc.index_add_(0, tok, ye.float() * wts[tok, slot][:, None])
                del ew
            with PROF("shared_expert_and_up"):
                y = rmsnorm(acc.to(BF16), w[mp + "routed_expert_norm.weight"], cfg["eps"])
                m_out = lin(y, w[mp + "routed_expert_up_proj.weight"]) + mlp(m_in, w, mp + "shared_experts.", cfg)
            n_exp = len(needed)
            with PROF("routing_log"):
                ic, wc = idx.cpu().tolist(), wts.cpu().tolist()
                for t in range(T):
                    routing_out.write(json.dumps({"pos": pos0 + t, "layer": L, "experts": ic[t],
                                                  "weights": [round(v, 5) for v in wc[t]]}) + "\n")
        hidden = prefix + m_out
        del w
        with PROF("finite_check"):
            if not torch.isfinite(hidden).all():
                raise RuntimeError(f"non-finite values after layer {L}")
        step_log.append(dict(layer=L, seconds=round(time.time() - t0, 3), experts=n_exp,
                             mb_read=round((sum(X.bytes_by_dir.values()) - b0) / 1e6, 1),
                             hits=X.hits - h0, misses=X.misses - m0))
    G = A.globals
    with PROF("lm_head"):
        return _head(hidden, block, G, model, cfg)


def _head(hidden, block, G, model, cfg):
    out = attn_res(hidden, block, G["language_model.model.output_attn_res_proj.weight"].to(DEV),
                   G["language_model.model.output_attn_res_norm.weight"].to(DEV), cfg["eps"])
    out = rmsnorm(out[-1:], G["language_model.model.norm.weight"].to(DEV), cfg["eps"])
    return (out @ model["lm_head"].t()).float()[0]


# ============================== profile summary ==============================
def print_profile_summary(steps):
    """Average seconds per phase over the generated tokens (the prompt step is shown separately)."""
    toks = [s for s in steps if s["kind"] == "token"]
    names = sorted({k for s in steps for k in s.get("profile", {})})
    avg = {k: sum(s["profile"].get(k, 0) for s in toks) / len(toks) for k in names}
    total = sum(s["seconds"] for s in toks) / len(toks)
    pr = steps[0].get("profile", {})
    print(f"\nPROFILE  (prompt step: {steps[0]['seconds']:.1f} s;  generated tokens: {total:.1f} s average)")
    print(f"  {'phase':24s} {'prompt s':>9s} {'token s':>9s} {'token %':>8s}")
    for k in sorted(names, key=lambda k: -avg[k]):
        print(f"  {k:24s} {pr.get(k, 0):9.2f} {avg[k]:9.2f} {100 * avg[k] / total:7.1f}%")


# ============================== main ==============================
def main():
    # Windows writes redirected output as cp1252, which cannot hold many tokens (e.g. Chinese);
    # use UTF-8 so printing a token can never crash a run.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="original model folder (config + tokenizer)")
    ap.add_argument("--fp8", required=True, help="FP8 always-on folder")
    ap.add_argument("--expert-dirs", nargs="+", required=True, help="folders holding expert shards, fastest first")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=3)
    ap.add_argument("--vram-resident-gb", type=float, default=18)
    ap.add_argument("--expert-cache-gb", type=float, default=30)
    ap.add_argument("--tag", default="baseline", help="label stored in run_log.json")
    ap.add_argument("--profile", action="store_true",
                    help="time every phase (disk, copies, GPU transfer, decode, matmul...); adds GPU syncs, "
                         "so steps can be slightly slower; results are unchanged")
    ap.add_argument("--out-dir", default=".", help="folder for run_log.json and routing_log.jsonl")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    PROF.on = args.profile
    os.makedirs(args.out_dir, exist_ok=True)
    run_log_path = os.path.join(args.out_dir, "run_log.json")
    routing_path = os.path.join(args.out_dir, "routing_log.jsonl")

    tc = json.load(open(os.path.join(args.src, "config.json"), encoding="utf-8"))
    tc = tc.get("text_config", tc)
    la = tc["linear_attn_config"]
    cfg = dict(eps=tc["rms_norm_eps"], heads=tc["num_attention_heads"], qk_nope=tc["qk_nope_head_dim"],
               qk_rope=tc["qk_rope_head_dim"], v_dim=tc["v_head_dim"], kv_lora=tc["kv_lora_rank"],
               kda_heads=la["num_heads"], kda_head_dim=la["head_dim"], gate_lower_bound=la["gate_lower_bound"],
               beta=tc["activation_situ_beta"], lin_beta=tc["activation_situ_linear_beta"],
               topk=tc["num_experts_per_token"], routed_scale=tc["routed_scaling_factor"],
               block=tc["attn_res_block_size"], dense=tc["first_k_dense_replace"],
               n_layers=tc["num_hidden_layers"], kda={i - 1 for i in la["kda_layers"]},
               max_tokens=tc["dsa_config"]["index_topk"])

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    ids = tok.encode(args.prompt)
    print(f"prompt token ids ({len(ids)}): {ids}")
    assert len(ids) + args.max_new_tokens <= cfg["max_tokens"]

    print("Loading FP8 always-on weights into RAM...")
    always = AlwaysOn(args.fp8, args.vram_resident_gb, cfg["n_layers"])
    print(f"  loaded in {always.load_seconds:.0f} s; layers resident on GPU: "
          f"{always.resident[0] if always.resident else '-'}..{always.resident[-1] if always.resident else '-'}"
          f" ({always.resident_gb:.1f} GB)")
    lm_head = always.globals["language_model.lm_head.weight"].to(DEV)
    print("Indexing expert locations...")
    experts = ExpertStore(args.expert_dirs, args.expert_cache_gb)
    print(f"  {len(experts.loc)} experts indexed")
    model = dict(cfg=cfg, always=always, experts=experts, lm_head=lm_head)

    caches = [dict() for _ in range(cfg["n_layers"])]
    log = dict(tag=args.tag, prompt=args.prompt, prompt_ids=ids, expert_dirs=args.expert_dirs,
               vram_resident_gb=args.vram_resident_gb, expert_cache_gb=args.expert_cache_gb,
               load_seconds=always.load_seconds, profile=args.profile, steps=[])
    generated, seq, pos = [], list(ids), 0
    with open(routing_path, "w", encoding="utf-8") as rout:
        feed = ids
        for step in range(args.max_new_tokens):
            PROF.take()                      # drop anything timed between steps
            t0 = time.time()
            layer_log = []
            logits = forward(feed, model, caches, layer_log, rout, pos)
            pos += len(feed)
            probs = logits.softmax(-1)
            top = torch.topk(probs, 5)
            nxt = int(top.indices[0])
            generated.append(nxt)
            seq.append(nxt)
            dt = time.time() - t0
            prof, prof_n = PROF.take()
            if PROF.on:
                prof["unaccounted"] = round(dt - sum(prof.values()), 4)
            top5 = [(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(top.values, top.indices)]
            kind = "prompt" if step == 0 else "token"
            log["steps"].append(dict(kind=kind, tokens_in=len(feed), seconds=round(dt, 1), token=nxt,
                                     text=tok.decode([nxt]), top5=top5, layers=layer_log,
                                     **({"profile": prof, "profile_calls": prof_n} if PROF.on else {})))
            feed = [nxt]
            with open(run_log_path, "w", encoding="utf-8") as f:      # saved after every step
                json.dump({**log, "generated_text": tok.decode(generated),
                           "bytes_by_dir_gb": {k: round(v / 1e9, 2) for k, v in experts.bytes_by_dir.items()},
                           "cache_hits": experts.hits, "cache_misses": experts.misses,
                           "disk_read_seconds": round(experts.read_seconds, 1),
                           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}, f, indent=1)
            # print only after the step is safely saved
            print(f"\n[{kind} step {step}] {dt/60:.1f} min  -> {tok.decode([nxt])!r}   top-5: {top5}")
            print(f"  experts read so far: {experts.misses} (cache hits {experts.hits}), "
                  f"{sum(experts.bytes_by_dir.values())/1e9:.1f} GB", flush=True)
            if PROF.on:
                top = ", ".join(f"{k} {v:.1f}s" for k, v in list(prof.items())[:6])
                print(f"  profile: {top}", flush=True)
    print(f"\nPROMPT: {args.prompt!r}\nOUTPUT: {tok.decode(generated)!r}")
    if PROF.on and len(log["steps"]) > 1:
        print_profile_summary(log["steps"])
    print(f"Wrote {run_log_path} and {routing_path}")


if __name__ == "__main__":
    main()
