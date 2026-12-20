"""
sensitivity_run.py - Phase C (+ phase D): which layers tolerate 4-bit always-on weights?

One pass over a fixed text (teacher forcing) with many variants side by side:
  ref      every always-on weight in BF16 (the original)
  q<L>     BF16 everywhere EXCEPT layer L, whose always-on weights are 4-bit (--quant fp4, default)
           or FP8 (--quant fp8). One variant per layer in --layers (default: all 93).
  control  BF16 everywhere, branched at layer 0 like a variant but never changed. It must match
           ref EXACTLY (KL 0): proof that every other difference comes from the quantized layer,
           not from the side-by-side arithmetic.

A variant is identical to ref until its own layer, so it is created there as a copy of ref and
computed only from then on. The routed experts (native MXFP4, identical in all variants) are read
once per layer and run once per expert over the tokens of ALL variants together. Attention caches
are dropped after each layer: this pass never generates further tokens.

Phase D, in the same pass: the K and V of the reference's 24 DSA (MLA) layers are kept and
compared between every pair of layers (cosine similarity, and the relative error if layer j
reused layer i's K or V): the basis for judging cross-layer KV sharing.

Outputs in --out-dir:
  sensitivity_layers.csv     per quantized layer: type, local error, final drift, KL mean/max,
                             top-1 agreement, perplexity ratio, rank
  sensitivity_report.json    the same plus per-layer drift curves, the control check, a
                             mixed-precision candidate list and the KV results
  kv_similarity.csv          24 x 24 cosine similarity of K and of V between DSA layers
Usage (kimi-run env, windows folder):
    python sensitivity_run.py --src D:\\models\\Kimi-K3.1-Pro --fp8 C:\\models\\K31-alwayson-fp8 ^
        --expert-dirs C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd ^
        --text-file eval_story.txt --out-dir logs\\sensitivity
"""

import argparse
import collections
import json
import os
import sys
import time

import torch

import kimi_run as K
from kimi_run import BF16, DEV, PREFIX, attn_res, kda_layer, lin, mla_layer, mlp, rmsnorm, route, situ
from precision_run import ShardReader, mxfp4_roundtrip


class V:
    """One variant's running state (shallow copies are safe: tensors are never changed in place)."""
    __slots__ = ("hidden", "block", "prefix", "m_in", "m_out", "drift")

    def __init__(self, hidden, block, drift=None):
        self.hidden, self.block = hidden, block
        self.prefix = self.m_in = self.m_out = None
        self.drift = list(drift or [])

    def copy(self):
        return V(self.hidden, self.block, self.drift)


def rel_err(a, b):
    a, b = a.float(), b.float()
    return float(((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).mean())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--fp8", required=True)
    ap.add_argument("--expert-dirs", nargs="+", required=True)
    ap.add_argument("--bf16-dirs", nargs="+")
    ap.add_argument("--quant", choices=["fp4", "fp8"], default="fp4")
    ap.add_argument("--layers", type=int, nargs="+", help="layers to test (default: all)")
    ap.add_argument("--text-file", default="eval_story.txt")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--read-threads", type=int, nargs="+", default=[2, 1])
    ap.add_argument("--no-kv", action="store_true", help="skip the phase D KV measurement")
    ap.add_argument("--out-dir", default="logs/sensitivity")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except AttributeError:
            pass
    os.makedirs(args.out_dir, exist_ok=True)
    problems = K.check_fast_decoders()
    K.FAST_DECODE = not problems
    print("fast decoders: " + ("bit-exact with the reference" if not problems else "MISMATCH, using reference ones"))

    cfg = K.load_cfg(args.src)
    n = cfg["n_layers"]
    layers = sorted(set(args.layers if args.layers else range(n)))
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    text = open(args.text_file, encoding="utf-8").read()
    ids = tok.encode(text)[: args.max_tokens]
    T = len(ids)
    kind = {L: ("dense" if L < cfg["dense"] else "KDA" if L in cfg["kda"] else "DSA") for L in range(n)}
    print(f"text: {args.text_file}, {T} tokens; quantizing one layer at a time to {args.quant}; "
          f"{len(layers)} layer variants + ref + control")

    t_load = time.time()
    A = K.AlwaysOn(args.fp8, 0, n, pin=False)        # globals, tensor names, and FP8 weights for --quant fp8
    G = A.globals
    lm_head = G["language_model.lm_head.weight"].to(DEV)
    X = K.ExpertStore(args.expert_dirs, [0], args.read_threads)
    R = ShardReader(args.bf16_dirs or args.expert_dirs)
    print(f"loaded in {time.time() - t_load:.0f} s")

    emb = G["language_model.model.embed_tokens.weight"][torch.tensor(ids)].to(DEV)
    S = collections.OrderedDict(ref=V(emb, emb.new_zeros(T, 0, emb.shape[1])))
    kv = {}                                            # DSA layer -> (k, v) of the reference
    saved_gb = {}                                      # FP8 -> 4-bit saving per layer (always-on bytes)
    local = {}
    t0 = time.time()
    for M in range(n):
        tl = time.time()
        if M == 0:
            S["control"] = S["ref"].copy()
        if M in layers:
            S[f"q{M}"] = S["ref"].copy()
        names = list(A.layers[M].keys())
        Wb = R.read(names)
        Wq = None
        if M in layers:
            conv = [nm for nm in names if A.layers[M][nm][1] is not None]
            saved_gb[M] = sum(A.layers[M][nm][0].numel() for nm in conv) * (1 - 0.5 - 1 / 32) / 1e9   # FP8 1 byte -> 4-bit 0.5 byte + 1-byte scale per 32
            if args.quant == "fp8":
                Wq = A.layer(M)
            else:
                Wq = {}
                for nm in names:
                    q = mxfp4_roundtrip(Wb[nm]) if nm in conv else None
                    Wq[nm] = q if q is not None else Wb[nm]
        p = f"{PREFIX}{M}."
        Wof = lambda vid: Wq if vid == f"q{M}" else Wb
        for vid, st in S.items():                      # attention part, one variant at a time
            w = Wof(vid)
            prefix = st.hidden
            h = attn_res(prefix, st.block, w[p + "self_attention_res_proj.weight"],
                         w[p + "self_attention_res_norm.weight"], cfg["eps"]) if st.block.shape[1] > 0 else prefix
            if M % cfg["block"] == 0:
                st.block = torch.cat([st.block, prefix[:, None]], dim=1)
                prefix = None
            a_in = rmsnorm(h, w[p + "input_layernorm.weight"], cfg["eps"])
            cache = {}
            a = (kda_layer if M in cfg["kda"] else mla_layer)(a_in, w, p + "self_attn.", cfg, cache)
            if vid == "ref" and kind[M] == "DSA" and not args.no_kv:
                kv[M] = (cache["k"], cache["v"])
            prefix = a if prefix is None else prefix + a
            h2 = attn_res(prefix, st.block, w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            st.prefix, st.m_in = prefix, rmsnorm(h2, w[p + "post_attention_layernorm.weight"], cfg["eps"])
        vids = list(S)
        if M < cfg["dense"]:
            for vid in vids:
                S[vid].m_out = mlp(S[vid].m_in, Wof(vid), p + "mlp.", cfg)
            n_exp = 0
        else:
            mp = p + "block_sparse_moe."
            parts = [route(S[vid].m_in, Wof(vid), mp, cfg) + (lin(S[vid].m_in, Wof(vid)[mp + "routed_expert_down_proj.weight"]),)
                     for vid in vids]
            idx = torch.cat([q[0] for q in parts])     # every variant's tokens, stacked: [len(vids)*T, 16]
            wts = torch.cat([q[1] for q in parts])
            lat = torch.cat([q[2] for q in parts])
            acc = torch.zeros(lat.shape[0], lat.shape[1], device=DEV, dtype=torch.float32)
            union = X.order({(M, int(e)) for e in idx.unique().tolist()})
            fetched = X.fetch(union)
            for key in union:                          # each expert: read once, run once over all variants
                ew = X.to_gpu(fetched[key])
                tok_i, slot = (idx == key[1]).nonzero(as_tuple=True)
                xe = lat[tok_i]
                ye = lin(situ(lin(xe, ew["w1"]), lin(xe, ew["w3"]), cfg["beta"], cfg["lin_beta"]), ew["w2"])
                acc.index_add_(0, tok_i, ye.float() * wts[tok_i, slot][:, None])
                del ew
            del fetched
            for i, vid in enumerate(vids):
                w = Wof(vid)
                y = rmsnorm(acc[i * T:(i + 1) * T].to(BF16), w[mp + "routed_expert_norm.weight"], cfg["eps"])
                S[vid].m_out = lin(y, w[mp + "routed_expert_up_proj.weight"]) + mlp(S[vid].m_in, w, mp + "shared_experts.", cfg)
            n_exp = len(union)
        for vid in vids:
            st = S[vid]
            st.hidden = st.prefix + st.m_out
            if not torch.isfinite(st.hidden).all():
                raise RuntimeError(f"non-finite values in {vid} after layer {M}")
        ref_h = S["ref"].hidden
        for vid in vids:
            if vid != "ref":
                S[vid].drift.append(rel_err(S[vid].hidden, ref_h))
        if f"q{M}" in S:
            local[M] = S[f"q{M}"].drift[-1]
        del Wb, Wq
        if M % 5 == 0 or M == n - 1:
            print(f"  layer {M:2d} ({kind[M]:5s}) {time.time() - tl:6.1f} s  variants {len(vids):3d}  experts {n_exp:4d}"
                  + (f"  local err {local[M]:.4f}" if M in local else "") + f"   [{(time.time() - t0) / 60:.1f} min]",
                  flush=True)

    # ---------- output: each variant against ref ----------
    def logp_of(st):
        out = attn_res(st.hidden, st.block, G["language_model.model.output_attn_res_proj.weight"].to(DEV),
                       G["language_model.model.output_attn_res_norm.weight"].to(DEV), cfg["eps"])
        out = rmsnorm(out, G["language_model.model.norm.weight"].to(DEV), cfg["eps"])
        return (out @ lm_head.t()).float().log_softmax(-1)

    nxt = torch.tensor(ids[1:], device=DEV)
    lr = logp_of(S["ref"])
    pr = lr.exp()
    ref_nll = float(-lr[:-1].gather(1, nxt[:, None]).mean())
    ref_top = lr.argmax(-1)
    res = {}
    for vid, st in S.items():
        if vid == "ref":
            continue
        lv = logp_of(st)
        kl = (pr * (lr - lv)).sum(-1)
        nll = float(-lv[:-1].gather(1, nxt[:, None]).mean())
        res[vid] = dict(kl_mean=float(kl.mean()), kl_max=float(kl.max()),
                        top1_agree=float((lv.argmax(-1) == ref_top).float().mean()),
                        ppl_ratio=float(torch.tensor(nll - ref_nll).exp()),
                        final_drift=st.drift[-1], drift=[round(d, 5) for d in st.drift])
        del lv
    ctl = res.pop("control")
    ctl_ok = ctl["kl_max"] == 0.0 and ctl["final_drift"] == 0.0
    print(f"\nControl (BF16 copy): KL max {ctl['kl_max']:.3g}, final drift {ctl['final_drift']:.3g} -> "
          + ("OK, differences below come from the quantized layer alone" if ctl_ok else
             "NOT ZERO: side-by-side arithmetic adds noise; treat small differences with care"))

    rows = []
    for L in layers:
        r = res[f"q{L}"]
        rows.append(dict(layer=L, type=kind[L], local_err=round(local[L], 5), final_drift=round(r["final_drift"], 5),
                         kl_mean=r["kl_mean"], kl_max=r["kl_max"], top1_agree=r["top1_agree"],
                         ppl_ratio=r["ppl_ratio"], gb_saved_vs_fp8=round(saved_gb[L], 3)))
    for rank, r in enumerate(sorted(rows, key=lambda r: r["kl_mean"]), 1):
        r["rank_most_tolerant"] = rank
    with open(os.path.join(args.out_dir, "sensitivity_layers.csv"), "w", encoding="utf-8") as f:
        cols = list(rows[0])
        f.write(",".join(cols) + "\n")
        for r in rows:
            f.write(",".join(str(r[c]) for c in cols) + "\n")

    order = sorted(rows, key=lambda r: r["kl_mean"])
    print(f"\nMOST TOLERANT layers ({args.quant} at that layer only; KL vs all-BF16)")
    print(f"  {'layer':>5s} {'type':5s} {'KL mean':>9s} {'KL max':>8s} {'top1':>6s} {'ppl':>7s} {'local':>7s}")
    for r in order[:10]:
        print(f"  {r['layer']:5d} {r['type']:5s} {r['kl_mean']:9.5f} {r['kl_max']:8.4f} {r['top1_agree']:6.1%} "
              f"{r['ppl_ratio']:7.4f} {r['local_err']:7.4f}")
    print("MOST SENSITIVE layers")
    for r in order[-10:][::-1]:
        print(f"  {r['layer']:5d} {r['type']:5s} {r['kl_mean']:9.5f} {r['kl_max']:8.4f} {r['top1_agree']:6.1%} "
              f"{r['ppl_ratio']:7.4f} {r['local_err']:7.4f}")
    by_type = collections.defaultdict(list)
    for r in rows:
        by_type[r["type"]].append(r["kl_mean"])
    print("Average KL by layer type: " + ", ".join(f"{t} {sum(v) / len(v):.5f} ({len(v)})" for t, v in by_type.items()))

    # mixed-precision candidates: add tolerant layers while the summed KL stays small (assumes the
    # single-layer effects roughly add up; a validation run must confirm the chosen set)
    cand, cum_kl, cum_gb = [], 0.0, 0.0
    for r in order:
        cum_kl += r["kl_mean"]
        cum_gb += r["gb_saved_vs_fp8"]
        cand.append(dict(layer=r["layer"], cum_kl_estimate=round(cum_kl, 5), cum_gb_saved=round(cum_gb, 2)))
    for budget in (0.002, 0.005, 0.01):
        k = sum(1 for c in cand if c["cum_kl_estimate"] <= budget)
        gb = cand[k - 1]["cum_gb_saved"] if k else 0
        print(f"  summed-KL budget {budget}: {k} layers to 4-bit, ~{gb:.1f} GB less always-on memory than FP8")

    # ---------- phase D: KV similarity between DSA layers ----------
    kvres = None
    if kv:
        dl = sorted(kv)
        def sim(a, b):
            a, b = a.float().flatten(2), b.float().flatten(2)     # [T, H, d]
            cos = torch.nn.functional.cosine_similarity(a, b, dim=-1).mean()
            err = ((a - b).norm(dim=-1) / b.norm(dim=-1).clamp_min(1e-12)).mean()
            return float(cos), float(err)
        mk = {(i, j): sim(kv[i][0], kv[j][0]) for i in dl for j in dl}
        mv = {(i, j): sim(kv[i][1], kv[j][1]) for i in dl for j in dl}
        with open(os.path.join(args.out_dir, "kv_similarity.csv"), "w", encoding="utf-8") as f:
            f.write("matrix,layer," + ",".join(str(j) for j in dl) + "\n")
            for name, m in (("K_cosine", mk), ("V_cosine", mv), ("K_relerr_if_shared", mk), ("V_relerr_if_shared", mv)):
                idx_ = 0 if "cosine" in name else 1
                for i in dl:
                    f.write(f"{name},{i}," + ",".join(f"{m[(i, j)][idx_]:.4f}" for j in dl) + "\n")
        print("\nKV (phase D): for each DSA layer, the most similar EARLIER DSA layer")
        print(f"  {'layer':>5s} {'K: best':>8s} {'cos':>6s} {'err':>6s} {'V: best':>8s} {'cos':>6s} {'err':>6s}")
        kvres = []
        for j in dl[1:]:
            bk = max((i for i in dl if i < j), key=lambda i: mk[(i, j)][0])
            bv = max((i for i in dl if i < j), key=lambda i: mv[(i, j)][0])
            kvres.append(dict(layer=j, k_best=bk, k_cos=mk[(bk, j)][0], k_err=mk[(bk, j)][1],
                              v_best=bv, v_cos=mv[(bv, j)][0], v_err=mv[(bv, j)][1]))
            print(f"  {j:5d} {bk:8d} {mk[(bk, j)][0]:6.3f} {mk[(bk, j)][1]:6.3f} {bv:8d} {mv[(bv, j)][0]:6.3f} {mv[(bv, j)][1]:6.3f}")

    report = dict(text_file=args.text_file, tokens=T, quant=args.quant, ref_perplexity=float(torch.tensor(ref_nll).exp()),
                  control=ctl, control_ok=ctl_ok, layers=rows, drift_curves={k: v["drift"] for k, v in res.items()},
                  mixed_candidates=cand, kv=kvres, minutes=round((time.time() - t0) / 60, 1),
                  experts_read_gb=round(sum(X.bytes_by_dir.values()) / 1e9, 1), bf16_read_gb=round(R.bytes / 1e9, 1))
    with open(os.path.join(args.out_dir, "sensitivity_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"\nDone in {report['minutes']} min. Wrote sensitivity_layers.csv, sensitivity_report.json"
          + (", kv_similarity.csv" if kv else "") + f" to {args.out_dir}")


if __name__ == "__main__":
    main()
