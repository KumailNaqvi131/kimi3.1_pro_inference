"""Cost-aware replay of a routing log: models time per step with measured per-expert costs."""
import json, sys, collections, heapq
from cache_sim import load, steps, belady, EXPERT_MB
MISS_MS = {"ssd": 32.1, "hdd": 172.4}; HIT_MS = 6.4      # fitted from run_log_tiered.json
tier = lambda L: "hdd" if L >= 84 else "ssd"

def replay(seq, cache):
    out = []
    for step in seq:
        ms = 0; h = m = 0
        for L, ex in step:
            for e in sorted(ex):
                if cache.need((L, e)): ms += HIT_MS; h += 1
                else: ms += MISS_MS[tier(L)]; m += 1
        out.append((h, m, ms / 1000))
    return out

class LRU:
    def __init__(s, cap): s.cap, s.d = cap, collections.OrderedDict()
    def need(s, k):
        if k in s.d: s.d.move_to_end(k); return True
        s.d[k] = 1
        while len(s.d) > s.cap: s.d.popitem(last=False)
        return False

class Split:
    """Two LRU pools: one reserved for HDD-tier experts, one for the rest."""
    def __init__(s, cap, hdd_frac): s.h = LRU(int(cap * hdd_frac)); s.s = LRU(cap - int(cap * hdd_frac))
    def need(s, k): return (s.h if tier(k[0]) == "hdd" else s.s).need(k)

class CostLRU:
    """One pool; on eviction pick the least-recent among the oldest 64, but SSD experts go first
    (an SSD miss costs ~5x less than an HDD miss)."""
    def __init__(s, cap): s.cap, s.d, s.t = cap, collections.OrderedDict(), 0
    def need(s, k):
        if k in s.d: s.d.move_to_end(k); return True
        s.d[k] = 1
        if len(s.d) > s.cap:
            old = list(s.d.keys())[:256]
            victim = next((x for x in old if tier(x[0]) == "ssd"), old[0])
            del s.d[victim]
        return False

if __name__ == "__main__":
    by = load(sys.argv[1]); seq = steps(by, 5)
    used_hdd = {(L, e) for st in seq for L, ex in st for e in ex if L >= 84}
    used_all = {(L, e) for st in seq for L, ex in st for e in ex}
    print(f"{len(seq)} steps; distinct experts used {len(used_all)} ({len(used_all)*EXPERT_MB/1000:.0f} GB), "
          f"of which HDD tier {len(used_hdd)} ({len(used_hdd)*EXPERT_MB/1000:.1f} GB)")
    def show(name, r):
        gen = r[1:]; gh = sum(a for a, b, c in gen); gm = sum(b for a, b, c in gen)
        print(f"  {name:38s} gen hit {gh/(gh+gm):5.1%}  prompt {r[0][2]:6.1f} s  avg/token {sum(c for a,b,c in gen)/len(gen):5.1f} s")
    for gb in (30, 45):
        cap = int(gb * 1000 / EXPERT_MB); print(f"cache {gb} GB ({cap} experts)")
        show("global LRU (what ran)", replay(seq, LRU(cap)))
        for f in (0.2, 0.33, 0.5): show(f"split: {int(f*100)}% reserved for HDD tier", replay(seq, Split(cap, f)))
        show("LRU, evict SSD experts first", replay(seq, CostLRU(cap)))
    show("unlimited cache (bound)", replay(seq, LRU(10**9)))
