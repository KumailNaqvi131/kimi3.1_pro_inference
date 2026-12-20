"""
disk_bench.py - Read-only speed test of the model drive, using the real expert layout.

Measures (on parts of the model the earlier tests never read, so Windows' file cache
doesn't inflate the numbers):
  1. Sequential read: 2 GB straight through one shard, in 64 MB chunks.
  2. Experts in disk order: 60 random experts of one layer, sorted by file offset
     (the pattern layer_test.py uses), each read as ONE 17.55 MB request.
  3. Same experts, each read as 6 separate tensor reads (what layer_test.py does now).
  4. Experts in random order (the pattern of live token generation).

Nothing is written. Standard library only. Usage:
    python disk_bench.py D:\\models\\Kimi-K3.1-Pro
"""

import json
import os
import random
import re
import struct
import sys
import time

EXP_RE = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123])\.(weight_packed|weight_scale)$")


def index_experts(root):
    experts = {}
    for fn in sorted(f for f in os.listdir(root) if f.endswith(".safetensors")):
        path = os.path.join(root, fn)
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        hdr.pop("__metadata__", None)
        for name, info in hdr.items():
            m = EXP_RE.search(name)
            if m:
                s, e = info["data_offsets"]
                experts.setdefault((int(m.group(1)), int(m.group(2))), []).append((path, 8 + hlen + s, e - s))
    return experts


def timed(label, fn):
    t0 = time.perf_counter()
    nbytes, nreq = fn()
    dt = time.perf_counter() - t0
    print(f"  {label:48s} {nbytes/1e6:9.0f} MB in {dt:6.1f} s = {nbytes/1e6/dt:6.1f} MB/s"
          f"   ({dt/nreq*1000:6.1f} ms per request)")
    return nbytes / 1e6 / dt


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    root = sys.argv[1]
    print("Indexing expert locations (headers only)...")
    ex = index_experts(root)
    rng = random.Random(7)

    def pick(layer, n):
        return rng.sample([k for k in ex if k[0] == layer], n)

    # Four different layers, one per test, so no test reads what another already read.
    # The full model has layers 1..92 (uses 60/70/75/80, as in the first run); a tier folder holds fewer.
    present = sorted({k[0] for k in ex})
    want = [60, 70, 75, 80]
    if all(L in present for L in want):
        L_seq, L_a, L_b, L_c = want
    elif len(present) >= 4:
        step = (len(present) - 1) / 3
        L_seq, L_a, L_b, L_c = (present[round(i * step)] for i in range(4))
    else:
        sys.exit(f"need experts from at least 4 layers in {root}, found layers {present}")
    print(f"Layers used: sequential {L_seq}, tests 2/3/4 on layers {L_a}/{L_b}/{L_c}")

    # 1. sequential: middle of a shard holding experts
    seq_path, seq_off, _ = ex[(L_seq, 0)][0]

    def seq():
        total, chunk = 0, 64 << 20
        with open(seq_path, "rb", buffering=0) as f:
            f.seek(seq_off)
            while total < 2 << 30:
                b = f.read(chunk)
                if not b:
                    break
                total += len(b)
        return total, max(1, total // chunk)

    def one_read_each(keys):
        def go():
            total = 0
            for k in keys:
                parts = sorted(ex[k], key=lambda p: p[1])
                path, start = parts[0][0], parts[0][1]
                end = max(p[1] + p[2] for p in parts)
                with open(path, "rb", buffering=0) as f:
                    f.seek(start)
                    total += len(f.read(end - start))
            return total, len(keys)
        return go

    def six_reads_each(keys):
        def go():
            total, n = 0, 0
            for k in keys:
                for path, off, size in ex[k]:
                    with open(path, "rb") as f:
                        f.seek(off)
                        total += len(f.read(size))
                    n += 1
            return total, len(keys)
        return go

    print("\nResults (each test uses experts no earlier test has read):")
    a = pick(L_a, 60)
    a.sort(key=lambda k: min(p[1] for p in ex[k]))
    b = pick(L_b, 60)
    b.sort(key=lambda k: min(p[1] for p in ex[k]))
    c = pick(L_c, 60)
    r_seq = timed("1. sequential 2 GB, 64 MB chunks", seq)
    r_one = timed("2. 60 experts, disk order, 1 read each", one_read_each(a))
    r_six = timed("3. 60 experts, disk order, 6 reads each", six_reads_each(b))
    r_rnd = timed("4. 60 experts, random order, 1 read each", one_read_each(c))
    print("\nInterpretation:")
    print(f"  expert reads reach {100*r_one/r_seq:.0f}% of sequential speed in disk order, "
          f"{100*r_rnd/r_seq:.0f}% in random order")
    print(f"  one read per expert vs six: {r_one/r_six:.2f}x")


if __name__ == "__main__":
    main()
