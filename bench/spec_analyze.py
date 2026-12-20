"""
spec_analyze.py - Could the hard-drive (D:) experts be read early, while the drive sits idle?

Reads the three files a `kimi_run.py --log-spec-prefetch` run writes:
  routing_log.jsonl   the experts every layer really used, per token
  spec_log.jsonl      the early guesses (top-32 per target layer, per source layer, per method)
  run_log.json        per-layer times, to work out how much idle drive time each source layer leaves

Part 1 - accuracy: of the 16 experts a D: layer really used, how many were in the guess's top 16 / 24 / 32?
Part 2 - what it would save: replays the D: cache (LRU, --d-slots) over the generated tokens, with
  and without prefetch. Prefetch reads at most as many experts as fit in the idle time between the
  source layer and layer 84 (at --d-ms per expert), most confident guesses first, skipping experts
  already cached. Reports the D: read time per token in both cases.
Read-only. Standard library only.

Usage:
    python spec_analyze.py logs\\spec
"""

import collections
import json
import os
import sys

D_FIRST = 84


def load(folder):
    actual = collections.defaultdict(dict)                    # pos -> layer -> set
    with open(os.path.join(folder, "routing_log.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["layer"] >= D_FIRST:
                actual[r["pos"]][r["layer"]] = r["experts"]
    spec = collections.defaultdict(dict)                      # (src, pred) -> pos -> tgt -> top32
    with open(os.path.join(folder, "spec_log.jsonl"), encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            spec[(r["src"], r["pred"])].setdefault(r["pos"], {})[r["tgt"]] = r["top"]
    run = json.load(open(os.path.join(folder, "run_log.json"), encoding="utf-8"))
    return actual, spec, run


def layer_seconds(run):
    """Average seconds per layer during generated tokens."""
    toks = [s for s in run["steps"] if s["kind"] == "token"]
    tot = collections.defaultdict(float)
    for s in toks:
        for l in s["layers"]:
            tot[l["layer"]] += l["seconds"]
    return {L: v / len(toks) for L, v in tot.items()}


def simulate(actual, prompt_len, gen_pos, slots, d_ms, guesses=None, budget=0):
    """D: cache replay. Returns (avg D seconds per generated token, avg prefetch reads, avg wasted)."""
    cache = collections.OrderedDict()

    def touch(k):
        if k in cache:
            cache.move_to_end(k)
            return True
        cache[k] = 1
        while len(cache) > slots:
            cache.popitem(last=False)
        return False

    for L in sorted({L for p in range(prompt_len) for L in actual.get(p, {})}):      # prompt fills the cache
        for e in sorted({e for p in range(prompt_len) for e in actual[p].get(L, [])}):
            touch((L, e))
    secs, reads, wasted = [], [], []
    for p in gen_pos:
        fetched = set()
        if guesses is not None and budget > 0 and p in guesses:
            g = guesses[p]
            for r in range(32):
                for t in sorted(g):
                    if len(fetched) >= budget:
                        break
                    k = (t, g[t][r])
                    if k not in cache and k not in fetched:
                        fetched.add(k)
                if len(fetched) >= budget:
                    break
            for k in fetched:
                touch(k)
        miss = 0
        used = set()
        for L in sorted(actual[p]):
            for e in actual[p][L]:
                used.add((L, e))
                if not touch((L, e)):
                    miss += 1
        secs.append(miss * d_ms / 1000)
        reads.append(len(fetched))
        wasted.append(len(fetched - used))
    n = len(gen_pos)
    return sum(secs) / n, sum(reads) / n, sum(wasted) / n


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--") and "=" in a)
    if len(args) != 1:
        sys.exit(__doc__)
    slots, d_ms = int(opts.get("d-slots", 854)), float(opts.get("d-ms", 143))
    actual, spec, run = load(args[0])
    prompt_len = len(run["prompt_ids"])
    gen_pos = sorted(p for p in actual if p >= prompt_len)
    targets = sorted({t for p in actual for t in actual[p]})
    print(f"{len(gen_pos)} generated tokens; D: layers {targets[0]}..{targets[-1]}; "
          f"D: cache {slots} slots; {d_ms:.0f} ms per D: read")

    print("\nPART 1 - accuracy: share of the real 16 experts found in the guess (average over tokens and D: layers)")
    print(f"  {'source':>6s} {'method':15s} {'top16':>6s} {'top24':>6s} {'top32':>6s}")
    acc = {}
    for (src, pred) in sorted(spec):
        g = spec[(src, pred)]
        hits = {16: 0, 24: 0, 32: 0}
        n = 0
        for p in gen_pos:
            for t, top in g.get(p, {}).items():
                real = set(actual[p][t])
                for K in hits:
                    hits[K] += len(real & set(top[:K]))
                n += 16
        if n:
            acc[(src, pred)] = {K: v / n for K, v in hits.items()}
            print(f"  {src:6d} {pred:15s} {acc[(src, pred)][16]:6.1%} {acc[(src, pred)][24]:6.1%} {acc[(src, pred)][32]:6.1%}")

    ls = layer_seconds(run)
    base = simulate(actual, prompt_len, gen_pos, slots, d_ms)
    print(f"\nPART 2 - D: read time per generated token (replayed cache)")
    print(f"  no prefetch: {base[0]:.2f} s")
    print(f"  {'source':>6s} {'method':15s} {'idle s':>7s} {'budget':>7s} {'D: s/token':>10s} {'saved':>7s} "
          f"{'reads':>6s} {'wasted':>7s}")
    best = None
    for (src, pred) in sorted(spec):
        if src >= D_FIRST:
            continue                                   # the drive is busy then: no idle time to use
        window = sum(ls.get(L, 0) for L in range(src + 1, D_FIRST))
        budget = int(window * 1000 // d_ms)
        sec, reads, waste = simulate(actual, prompt_len, gen_pos, slots, d_ms, spec[(src, pred)], budget)
        print(f"  {src:6d} {pred:15s} {window:7.1f} {budget:7d} {sec:10.2f} {base[0] - sec:+7.2f} "
              f"{reads:6.1f} {waste:7.1f}")
        if best is None or sec < best[0]:
            best = (sec, src, pred)
    if best:
        print(f"\nBest: guess at layer {best[1]} with '{best[2]}': D: reads {base[0]:.2f} -> {best[0]:.2f} s per token "
              f"({100 * (base[0] - best[0]) / base[0]:.0f}% less)")
    print("\nNotes: reads beyond the idle window would delay the real D: reads, so the budget is a hard cap.")
    print("The model's measured D: time also includes per-read overhead; compare relative savings.")


if __name__ == "__main__":
    main()
