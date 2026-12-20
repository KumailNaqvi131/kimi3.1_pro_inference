"""
verify_copy.py - Byte-for-byte check that a copied folder matches its source. Read-only.

Compares every *.safetensors file in SRC with the same name in DST: same set of files,
same sizes, then identical contents (read in 64 MB chunks). Also reports how fast DST
was read, which for the new D: tier is a full-file sequential read speed test.

Usage:
    python verify_copy.py C:\\models\\stage-hdd D:\\models\\K31-experts-hdd
Prints PASS only if every file is identical. Nothing is written or deleted.
"""

import os
import sys
import time

CHUNK = 64 << 20


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    names = lambda d: sorted(f for f in os.listdir(d) if f.endswith(".safetensors"))
    a, b = names(src), names(dst)
    problems = []
    if a != b:
        problems.append(f"file lists differ: only in source {sorted(set(a) - set(b))}, "
                        f"only in copy {sorted(set(b) - set(a))}")
    common = [n for n in a if n in b]
    for n in common:
        sa, sb = os.path.getsize(os.path.join(src, n)), os.path.getsize(os.path.join(dst, n))
        if sa != sb:
            problems.append(f"{n}: size {sa} vs {sb}")
    if problems:
        print("FAIL (structure):")
        for p in problems:
            print("  " + p)
        sys.exit(1)
    print(f"{len(common)} files, sizes match. Comparing contents...")

    total_bytes, total_dst_time = 0, 0.0
    for n in common:
        size = os.path.getsize(os.path.join(src, n))
        t_dst, pos, bad = 0.0, 0, None
        with open(os.path.join(src, n), "rb", buffering=0) as fa, open(os.path.join(dst, n), "rb", buffering=0) as fb:
            while True:
                x = fa.read(CHUNK)
                t0 = time.perf_counter()
                y = fb.read(CHUNK)
                t_dst += time.perf_counter() - t0
                if x != y:
                    bad = pos
                    break
                if not x:
                    break
                pos += len(x)
        total_bytes += size
        total_dst_time += t_dst
        rate = size / 1e6 / t_dst if t_dst else 0
        status = "OK" if bad is None else f"DIFFERS near byte {bad}"
        print(f"  {n}  {size/1e9:6.2f} GB  copy read at {rate:6.1f} MB/s  {status}", flush=True)
        if bad is not None:
            problems.append(n)
    print()
    print(f"Copy read speed overall: {total_bytes/1e6/total_dst_time:.1f} MB/s")
    if problems:
        print(f"FAIL: {len(problems)} file(s) differ: {problems}")
        sys.exit(1)
    print("PASS: every file is byte-for-byte identical. The staging folder can be deleted.")


if __name__ == "__main__":
    main()
