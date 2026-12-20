"""Replay routing_log.jsonl against expert-cache policies. No disk, no GPU.
Steps: prompt (pos 0..P-1 together, per-layer union), then one step per later pos.
Within a step layers run 1..92; each expert needed by a layer is fetched once."""
import json, sys, collections
EXPERT_MB = 17.55
DISK_MBS = 17.9            # measured in the Case 1 baseline

def load(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    by = collections.defaultdict(lambda: collections.defaultdict(set))
    for r in rows: by[r["pos"]][r["layer"]].update(r["experts"])
    return by

def steps(by, prompt_len):
    layers = sorted({L for p in by for L in by[p]})
    seq = []                                   # list of steps; each step = list of (layer, set)
    pre = [(L, set().union(*(by[p][L] for p in range(prompt_len)))) for L in layers]
    seq.append(pre)
    for p in sorted(x for x in by if x >= prompt_len):
        seq.append([(L, by[p][L]) for L in layers])
    return seq

def run(seq, policy, cap):
    """policy(cap) -> object with need(key) -> bool hit."""
    c = policy(cap); out = []
    for step in seq:
        h = m = 0
        for L, ex in step:
            for e in sorted(ex):
                if c.need((L, e)): h += 1
                else: m += 1
            c.end_layer(L)
        out.append((h, m))
    return out

class GlobalLRU:
    def __init__(s, cap): s.cap, s.d = cap, collections.OrderedDict()
    def need(s, k):
        if k in s.d: s.d.move_to_end(k); return True
        s.d[k] = 1
        while len(s.d) > s.cap: s.d.popitem(last=False)
        return False
    def end_layer(s, L): pass

class PerLayerLRU:
    """Each layer gets cap//n_layers slots; a layer only evicts its own experts."""
    N = 92
    def __init__(s, cap): s.q, s.d = max(1, cap // s.N), collections.defaultdict(collections.OrderedDict)
    def need(s, k):
        d = s.d[k[0]]
        if k[1] in d: d.move_to_end(k[1]); return True
        d[k[1]] = 1
        while len(d) > s.q: d.popitem(last=False)
        return False
    def end_layer(s, L): pass

class PerLayerLFU:
    """Per-layer quota, evict the expert used the fewest times (ties: oldest)."""
    N = 92
    def __init__(s, cap):
        s.q = max(1, cap // s.N); s.d = collections.defaultdict(dict)
        s.cnt = collections.Counter(); s.t = 0
    def need(s, k):
        s.t += 1; s.cnt[k] += 1; d = s.d[k[0]]
        if k[1] in d: d[k[1]] = s.t; return True
        d[k[1]] = s.t
        if len(d) > s.q:
            victim = min((e for e in d if e != k[1]), key=lambda e: (s.cnt[(k[0], e)], d[e]))
            del d[victim]
        return False
    def end_layer(s, L): pass

class Unlimited:
    def __init__(s, cap): s.d = set()
    def need(s, k):
        if k in s.d: return True
        s.d.add(k); return False
    def end_layer(s, L): pass

def belady(seq, cap):
    """Optimal offline policy (evict the one used furthest in the future): upper bound for cap."""
    flat = [((L, e), si) for si, step in enumerate(seq) for L, ex in step for e in sorted(ex)]
    nxt = [None] * len(flat); last = {}
    for i in range(len(flat) - 1, -1, -1):
        k = flat[i][0]; nxt[i] = last.get(k, 1 << 60); last[k] = i
    import heapq
    cache = {}; heap = []; res = [[0, 0] for _ in seq]
    for i, (k, si) in enumerate(flat):
        if k in cache: res[si][0] += 1
        else:
            res[si][1] += 1
            if len(cache) >= cap:
                while True:
                    negn, kk = heapq.heappop(heap)
                    if kk in cache and cache[kk] == -negn: del cache[kk]; break
        cache[k] = nxt[i]; heapq.heappush(heap, (-nxt[i], k))
    return [tuple(r) for r in res]

if __name__ == "__main__":
    by = load(sys.argv[1]); P = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    seq = steps(by, P)
    print(f"steps: {len(seq)} (prompt of {P} tokens + {len(seq)-1} generated)")
    print("needed per step:", [sum(len(x) for _, x in s) for s in seq])
    def show(name, res):
        h = sum(a for a, b in res); m = sum(b for a, b in res)
        gen = res[1:]; gh = sum(a for a, b in gen); gm = sum(b for a, b in gen)
        mins = [b * EXPERT_MB / DISK_MBS / 60 for a, b in res]
        print(f"{name:34s} hits {h:5d} misses {m:5d} | generated-token hit rate {gh/max(1,gh+gm):6.1%} | "
              f"est. disk min/step " + " ".join(f"{x:5.1f}" for x in mins))
    for gb in (30, 50):
        cap = int(gb * 1000 / EXPERT_MB)
        print(f"\n--- cache {gb} GB = {cap} experts ({cap//92}/layer) ---")
        show("global LRU (what ran)", run(seq, GlobalLRU, cap))
        show("per-layer LRU", run(seq, PerLayerLRU, cap))
        show("per-layer LFU", run(seq, PerLayerLFU, cap))
        show("Belady optimal (bound)", belady(seq, cap))
    print()
    show("unlimited cache (bound)", run(seq, Unlimited, 0))

# ---- policy that sees how many tokens chose each expert (the runner knows this from the router) ----
def scored(by, P, cap, decay=0.5):
    """Score = number of tokens that chose the expert, decayed per step; evict lowest score.
    Prompt tokens each count once, so experts shared by several prompt tokens are kept."""
    layers = sorted({L for p in by for L in by[p]})
    score = collections.Counter(); cache = set(); res = []
    plan = [list(range(P))] + [[p] for p in sorted(x for x in by if x >= P)]
    for toks in plan:
        h = m = 0
        for k in list(score): score[k] *= decay
        for L in layers:
            need = set().union(*(by[p][L] for p in toks))
            for p in toks:
                for e in by[p][L]: score[(L, e)] += 1
            for e in sorted(need):
                k = (L, e)
                if k in cache: h += 1; continue
                m += 1; cache.add(k)
                if len(cache) > cap:
                    cache.discard(min((c for c in cache if c[0] != L), key=lambda c: score[c]))
        res.append((h, m))
    return res
