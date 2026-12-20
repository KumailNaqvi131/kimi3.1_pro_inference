"""
precision_run.py - Phase B: what does lower precision in the ALWAYS-ON weights cost, over the
whole model? Runs several variants side by side in ONE pass over a fixed text:

  bf16   the original always-on weights, read from the model shards (reference)
  fp8    the FP8 folder kimi_run.py uses (128x128 block scales)
  fp4    BF16 quantized to MXFP4 at load time (groups of 32, power-of-two scale, E2M1 values;
         OCP MX rules, saturating at +-6, ties rounded down in magnitude) - simulated: stored as
         BF16 after the round trip, so only the precision changes, not the kernels

The routed experts are native MXFP4 in every variant and identical, so they are read ONCE per
layer and used by every variant that routed to them. Only weights covered by the FP8 conversion
(attention and shared-expert projections, latent up/down, layer 0's MLP) differ between
variants; routers, norms, embeddings and the output head are the same BF16 in all.

Teacher forcing: every variant reads the same tokens, so differences come from precision alone.
Reports, against the reference:
  per layer   drift of each variant's MoE input (relative error, cosine), and routing overlap
  at the end  top-1 agreement, KL(ref || variant) of the next-token distribution, perplexity on
              the text's own next tokens, and how often each variant's top-1 IS the next token
Writes precision_report.json and precision_layers.csv to --out-dir.

Sanity check first (FP8 alone must reproduce kimi_run.py: ' Paris' 0.8612 ...):
    python precision_run.py --src D:\\models\\Kimi-K3.1-Pro --fp8 C:\\models\\K31-alwayson-fp8 ^
        --expert-dirs C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd ^
        --variants fp8 --text "The capital of France is" --out-dir logs\\precision_sanity
Full run (default text: opening of A Tale of Two Cities, 1859, public domain; 48 tokens):
    python precision_run.py ... --variants bf16 fp8 fp4 --out-dir logs\\precision
"""

import argparse
import collections
import json
import math
import os
import sys
import time

import torch

import kimi_run as K
from kimi_run import (BF16, DEV, DT, EXP_RE, PREFIX, attn_res, kda_layer, lin, mla_layer, mlp,
                      read_header, rmsnorm, route, situ)

DEFAULT_TEXT = ("It was the best of times, it was the worst of times, it was the age of wisdom, it was the "
                "age of foolishness, it was the epoch of belief, it was the epoch of incredulity, it was the "
                "season of Light, it was the season of Darkness, it was the spring of hope, it was the winter "
                "of despair, we had everything before us, we had nothing before us.")


# ============================== BF16 originals from the shards ==============================
class ShardReader:
    """Reads non-expert tensors straight from the original shards (headers indexed once)."""

    def __init__(self, dirs):
        self.loc = {}
        for d in dirs:
            for fn in sorted(f for f in os.listdir(d) if f.endswith(".safetensors")):
                path = os.path.join(d, fn)
                hdr, base = read_header(path)
                for name, info in hdr.items():
                    if ".experts." in name or EXP_RE.search(name):
                        continue
                    s, e = info["data_offsets"]
                    self.loc.setdefault(name, (path, base + s, e - s, info["dtype"], info["shape"]))
        self.bytes = 0
        self.seconds = 0.0

    def read(self, names):
        missing = [n for n in names if n not in self.loc]
        if missing:
            raise KeyError(f"{len(missing)} tensors not found in the BF16 shards, e.g. {missing[:3]}")
        t0 = time.perf_counter()
        out = {}
        by_file = collections.defaultdict(list)
        for n in names:
            by_file[self.loc[n][0]].append(n)
        for path, ns in by_file.items():
            with open(path, "rb", buffering=0) as f:
                for n in sorted(ns, key=lambda n: self.loc[n][1]):
                    _, off, nb, dt, sh = self.loc[n]
                    buf = torch.empty(nb, dtype=torch.uint8)
                    mv = memoryview(buf.numpy()).cast("B")
                    f.seek(off)
                    got = 0
                    while got < nb:
                        r = f.readinto(mv[got:])
                        if not r:
                            raise IOError(f"short read: {path}")
                        got += r
                    out[n] = buf.view(DT[dt]).reshape(sh).to(DEV)
                    self.bytes += nb
        self.seconds += time.perf_counter() - t0
        return out


# ============================== simulated MXFP4 for always-on weights ==============================
_E2M1_POS = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])


def mxfp4_roundtrip(w, rows_per_chunk=2048):
    """BF16 [R, C] -> MXFP4 (32-wide groups along C) -> BF16. None if C is not a multiple of 32."""
    if w.dim() != 2 or w.shape[1] % 32:
        return None
    R, C = w.shape
    pos = _E2M1_POS.to(w.device)
    mids = (pos[1:] + pos[:-1]) / 2
    out = torch.empty_like(w, dtype=BF16)
    for r0 in range(0, R, rows_per_chunk):
        x = w[r0:r0 + rows_per_chunk].float().view(-1, C // 32, 32)
        amax = x.abs().amax(-1, keepdim=True)
        e = (torch.floor(torch.log2(amax.clamp_min(2.0 ** -126))) - 2).clamp(-127, 127)
        scale = torch.exp2(e)
        mag = pos[torch.bucketize((x / scale).abs(), mids)]          # nearest E2M1 magnitude, saturates at 6
        out[r0:r0 + rows_per_chunk] = (torch.copysign(mag, x) * scale).view(-1, C).to(BF16)
    return out


# ============================== one variant's state ==============================
class State:
    def __init__(self, emb, n_layers):
        self.hidden = emb
        self.block = emb.new_zeros(emb.shape[0], 0, emb.shape[1])
        self.caches = [dict() for _ in range(n_layers)]
        self.prefix = None
        self.m_in = None


def layer_weights(L, A, R, variants, fp4_stats):
    names = list(A.layers[L].keys())
    W = {}
    need_bf16 = any(v in ("bf16", "fp4") for v in variants)
    bf16 = R.read(names) if need_bf16 else None
    if "fp8" in variants:
        W["fp8"] = A.layer(L)
    if "bf16" in variants:
        W["bf16"] = bf16
    if "fp4" in variants:
        w4 = {}
        for n in names:
            converted = A.layers[L][n][1] is not None        # the FP8 conversion covered it
            q = mxfp4_roundtrip(bf16[n]) if converted else None
            if converted and q is None:
                fp4_stats["kept_bf16"] += 1
            if q is not None:
                fp4_stats["quantized"] += 1
            w4[n] = q if q is not None else bf16[n]
        W["fp4"] = w4
    return W


def head_logits(st, G, lm_head, cfg):
    out = attn_res(st.hidden, st.block, G["language_model.model.output_attn_res_proj.weight"].to(DEV),
                   G["language_model.model.output_attn_res_norm.weight"].to(DEV), cfg["eps"])
    out = rmsnorm(out, G["language_model.model.norm.weight"].to(DEV), cfg["eps"])
    return (out @ lm_head.t()).float()                                  # [T, vocab]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="model folder with config.json and the tokenizer")
    ap.add_argument("--fp8", required=True)
    ap.add_argument("--expert-dirs", nargs="+", required=True, help="tier folders, fastest first")
    ap.add_argument("--bf16-dirs", nargs="+", help="folders with the original shards (default: --expert-dirs)")
    ap.add_argument("--variants", nargs="+", default=["bf16", "fp8", "fp4"], choices=["bf16", "fp8", "fp4"])
    ap.add_argument("--text", default=DEFAULT_TEXT)
    ap.add_argument("--text-file", help="read the text from this UTF-8 file instead")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--read-threads", type=int, nargs="+", default=[2, 1])
    ap.add_argument("--out-dir", default="logs/precision")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except AttributeError:
            pass
    os.makedirs(args.out_dir, exist_ok=True)
    variants = list(dict.fromkeys(args.variants))
    ref = "bf16" if "bf16" in variants else variants[0]

    problems = K.check_fast_decoders()
    K.FAST_DECODE = not problems
    print("fast decoders: " + ("bit-exact with the reference" if not problems else "MISMATCH, using reference ones"))

    cfg = K.load_cfg(args.src)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    text = open(args.text_file, encoding="utf-8").read() if args.text_file else args.text
    ids = tok.encode(text)[: args.max_tokens]
    T = len(ids)
    print(f"text: {T} tokens; variants {variants}; reference {ref}")

    t_load = time.time()
    A = K.AlwaysOn(args.fp8, 0, cfg["n_layers"], pin=False)            # nothing resident: VRAM for the variants
    G = A.globals
    lm_head = G["language_model.lm_head.weight"].to(DEV)
    X = K.ExpertStore(args.expert_dirs, [0], args.read_threads)        # one pass: no reuse, no cache
    R = ShardReader(args.bf16_dirs or args.expert_dirs)
    print(f"loaded in {time.time() - t_load:.0f} s; {len(X.loc)} experts indexed; {len(R.loc)} BF16 tensors indexed")

    emb = G["language_model.model.embed_tokens.weight"][torch.tensor(ids)].to(DEV)
    S = {v: State(emb, cfg["n_layers"]) for v in variants}
    fp4_stats = collections.Counter()
    per_layer = []
    t0 = time.time()
    for L in range(cfg["n_layers"]):
        tl = time.time()
        W = layer_weights(L, A, R, variants, fp4_stats)
        p = f"{PREFIX}{L}."
        for v in variants:                                             # attention part, per variant
            st, w = S[v], W[v]
            prefix = st.hidden
            h = attn_res(prefix, st.block, w[p + "self_attention_res_proj.weight"],
                         w[p + "self_attention_res_norm.weight"], cfg["eps"]) if st.block.shape[1] > 0 else prefix
            if L % cfg["block"] == 0:
                st.block = torch.cat([st.block, prefix[:, None]], dim=1)
                prefix = None
            a_in = rmsnorm(h, w[p + "input_layernorm.weight"], cfg["eps"])
            fn = kda_layer if L in cfg["kda"] else mla_layer
            a = fn(a_in, w, p + "self_attn.", cfg, st.caches[L])
            prefix = a if prefix is None else prefix + a
            h2 = attn_res(prefix, st.block, w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            st.prefix, st.m_in = prefix, rmsnorm(h2, w[p + "post_attention_layernorm.weight"], cfg["eps"])
        row = {"layer": L}
        if L < cfg["dense"]:
            for v in variants:
                S[v].m_out = mlp(S[v].m_in, W[v], p + "mlp.", cfg)
            row["experts_read"] = 0
        else:
            mp = p + "block_sparse_moe."
            R_ = {}
            for v in variants:
                idx, wts = route(S[v].m_in, W[v], mp, cfg)
                lat = lin(S[v].m_in, W[v][mp + "routed_expert_down_proj.weight"])
                R_[v] = (idx, wts, lat, torch.zeros(T, lat.shape[1], device=DEV, dtype=torch.float32))
            union = X.order({(L, int(e)) for v in variants for e in R_[v][0].unique().tolist()})
            fetched = X.fetch(union)
            for key in union:                                          # each expert read + decoded once
                ew = X.to_gpu(fetched[key])
                for v in variants:
                    idx, wts, lat, acc = R_[v]
                    tok_i, slot = (idx == key[1]).nonzero(as_tuple=True)
                    if tok_i.numel() == 0:
                        continue
                    xe = lat[tok_i]
                    ye = lin(situ(lin(xe, ew["w1"]), lin(xe, ew["w3"]), cfg["beta"], cfg["lin_beta"]), ew["w2"])
                    acc.index_add_(0, tok_i, ye.float() * wts[tok_i, slot][:, None])
                del ew
            del fetched
            for v in variants:
                idx, wts, lat, acc = R_[v]
                y = rmsnorm(acc.to(BF16), W[v][mp + "routed_expert_norm.weight"], cfg["eps"])
                S[v].m_out = lin(y, W[v][mp + "routed_expert_up_proj.weight"]) + mlp(S[v].m_in, W[v], mp + "shared_experts.", cfg)
            row["experts_read"] = len(union)
            ref_sets = [set(r) for r in R_[ref][0].tolist()]
            for v in variants:
                if v != ref:
                    vs = R_[v][0].tolist()
                    row[f"{v}_routing_overlap"] = sum(len(ref_sets[t] & set(vs[t])) for t in range(T)) / (16 * T)
        for v in variants:
            S[v].hidden = S[v].prefix + S[v].m_out
            if not torch.isfinite(S[v].hidden).all():
                raise RuntimeError(f"non-finite values in variant {v} after layer {L}")
        r = S[ref].m_in.float()
        for v in variants:
            if v != ref:
                d = S[v].m_in.float()
                row[f"{v}_rel_err"] = float(((d - r).norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-12)).mean())
                row[f"{v}_cosine"] = float(torch.nn.functional.cosine_similarity(d, r, dim=-1).mean())
        row["seconds"] = round(time.time() - tl, 2)
        per_layer.append(row)
        del W
        if L % 10 == 0 or L == cfg["n_layers"] - 1:
            drift = "  ".join(f"{v} err {row[f'{v}_rel_err']:.4f}" for v in variants if v != ref)
            print(f"  layer {L:2d}  {row['seconds']:6.1f} s  experts {row['experts_read']:4d}  {drift}"
                  f"   [{(time.time() - t0) / 60:.1f} min]", flush=True)

    # ---------- output metrics ----------
    logits = {v: head_logits(S[v], G, lm_head, cfg) for v in variants}
    logp = {v: logits[v].log_softmax(-1) for v in variants}
    nxt = torch.tensor(ids[1:], device=DEV)
    summary = {}
    for v in variants:
        nll = -logp[v][:-1].gather(1, nxt[:, None]).squeeze(1) if T > 1 else torch.zeros(0, device=DEV)
        s = {"perplexity": float(nll.mean().exp()) if T > 1 else None,
             "top1_is_next_token": float((logits[v][:-1].argmax(-1) == nxt).float().mean()) if T > 1 else None}
        if v != ref:
            pr = logp[ref].exp()
            kl = (pr * (logp[ref] - logp[v])).sum(-1)
            s.update(top1_agreement=float((logits[v].argmax(-1) == logits[ref].argmax(-1)).float().mean()),
                     kl_mean=float(kl.mean()), kl_max=float(kl.max()))
        top = torch.topk(logp[v][-1].exp(), 5)
        s["last_top5"] = [(tok.decode([int(i)]), round(float(pv), 4)) for pv, i in zip(top.values, top.indices)]
        summary[v] = s

    print(f"\nDone in {(time.time() - t0) / 60:.1f} min; BF16 read {R.bytes / 1e9:.1f} GB in {R.seconds:.0f} s; "
          f"experts read {sum(X.bytes_by_dir.values()) / 1e9:.1f} GB")
    if "fp4" in variants:
        print(f"fp4: {fp4_stats['quantized']} tensors quantized, {fp4_stats['kept_bf16']} kept BF16 (width not a multiple of 32)")
    print(f"\nRESULTS (reference: {ref}; {T} tokens)")
    print(f"  {'variant':8s} {'perplexity':>10s} {'top1=next':>10s} {'top1 agree':>11s} {'KL mean':>10s} {'KL max':>10s}")
    for v in variants:
        s = summary[v]
        f = lambda k, fmt: (fmt.format(s[k]) if s.get(k) is not None else "-")
        print(f"  {v:8s} {f('perplexity', '{:10.3f}'):>10s} {f('top1_is_next_token', '{:10.1%}'):>10s} "
              f"{f('top1_agreement', '{:11.1%}'):>11s} {f('kl_mean', '{:10.5f}'):>10s} {f('kl_max', '{:10.5f}'):>10s}")
    for v in variants:
        print(f"  {v} last-position top-5: {summary[v]['last_top5']}")
    if len(variants) > 1:
        worst = {v: max(per_layer, key=lambda r: r.get(f"{v}_rel_err", 0)) for v in variants if v != ref}
        for v, r in worst.items():
            print(f"  {v}: largest MoE-input drift at layer {r['layer']} ({r[f'{v}_rel_err']:.4f}); "
                  f"final layer {per_layer[-1][f'{v}_rel_err']:.4f}")

    report = dict(text=text, token_ids=ids, variants=variants, reference=ref, summary=summary,
                  fp4_stats=dict(fp4_stats), per_layer=per_layer)
    with open(os.path.join(args.out_dir, "precision_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    cols = sorted({k for r in per_layer for k in r}, key=lambda k: (k != "layer", k))
    with open(os.path.join(args.out_dir, "precision_layers.csv"), "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for r in per_layer:
            f.write(",".join("" if r.get(c) is None else str(r.get(c)) for c in cols) + "\n")
    print(f"\nWrote {args.out_dir}/precision_report.json and precision_layers.csv")


if __name__ == "__main__":
    main()
