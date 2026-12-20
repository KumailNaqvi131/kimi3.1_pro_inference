"""
par_read_bench.py - How fast can experts be read with several threads at once? Read-only.

The profile showed ~14 s/token reading C: experts one at a time. NVMe drives answer many
requests in parallel; hard drives do not. This measures, on the real expert layout:
  * C: tier with 1, 2, 4, 8, 16 threads (each test uses experts no earlier test read)
  * D: tier with 1 and 2 threads (expected: 1 is best)
Each expert is read with ONE readinto() into a buffer allocated once per thread - the
zero-copy pattern the optimized runner will use.

Nothing is written. Standard library only (runs in kimi-q or kimi-run).
Usage:
    python par_read_bench.py C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd
"""

import random
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from disk_bench import index_experts

SPAN_MAX = 18 << 20   # one expert is 17.55 MB


def spans(ex, keys):
    out = []
    for k in keys:
        parts = ex[k]
        start = min(p[1] for p in parts)
        end = max(p[1] + p[2] for p in parts)
        out.append((parts[0][0], start, end - start))
    return out


def run(items, threads):
    bufs = {}

    def one(item):
        import threading
        tid = threading.get_ident()
        b = bufs.get(tid)
        if b is None:
            b = bufs[tid] = bytearray(SPAN_MAX)
        path, start, n = item
        mv = memoryview(b)[:n]
        with open(path, "rb", buffering=0) as f:
            f.seek(start)
            got = 0
            while got < n:
                r = f.readinto(mv[got:])
                if not r:
                    raise IOError(f"short read in {path}")
                got += r
        return n

    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        total = sum(pool.map(one, items))
    dt = time.perf_counter() - t0
    return total, dt


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    ssd, hdd = sys.argv[1], sys.argv[2]
    rng = random.Random(11)
    print("Indexing experts (headers only)...")
    ex_c, ex_d = index_experts(ssd), index_experts(hdd)
    pool_c = list(ex_c)
    pool_d = list(ex_d)
    rng.shuffle(pool_c)
    rng.shuffle(pool_d)
    print(f"  C: {len(pool_c)} experts, D: {len(pool_d)} experts")

    print("\nC: tier (each test reads 240 experts nobody read in this script before)")
    results = {}
    for th in (1, 2, 4, 8, 16):
        if len(pool_c) < 240:
            print("  (not enough unread experts left)"); break
        keys, pool_c = pool_c[:240], pool_c[240:]
        total, dt = run(spans(ex_c, keys), th)
        results[th] = total / 1e6 / dt
        print(f"  {th:2d} threads: {total/1e6:7.0f} MB in {dt:5.1f} s = {results[th]:7.1f} MB/s"
              f"  ({dt/len(keys)*1000:5.1f} ms per expert, wall)", flush=True)
    best = max(results, key=results.get)
    print(f"  best: {best} threads, {results[best]/results[1]:.1f}x one thread")

    print("\nD: tier (40 experts per test)")
    for th in (1, 2):
        if len(pool_d) < 40:
            print("  (not enough unread experts left)"); break
        keys, pool_d = pool_d[:40], pool_d[40:]
        total, dt = run(spans(ex_d, keys), th)
        print(f"  {th:2d} threads: {total/1e6:7.0f} MB in {dt:5.1f} s = {total/1e6/dt:7.1f} MB/s"
              f"  ({dt/len(keys)*1000:5.1f} ms per expert, wall)", flush=True)
    print("\nNote: experts read by the last model run may still be in Windows' file cache; with")
    print("random picks from 82k experts that is a small share, but an unusually fast line can be that.")


if __name__ == "__main__":
    main()
