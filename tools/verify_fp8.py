"""
verify_fp8.py - Independent check of the FP8 always-on output (read-only).

Checks:
  1. Completeness: every tensor the plan says should exist is in the output, nothing extra.
  2. File integrity: every output file's size matches its header (no truncated writes).
  3. Format: FP8 tensors have the source shape; scales have the right block-grid shape.
  4. No invalid FP8 codes (NaN = 0x7F / 0xFF) in any FP8 tensor.
  5. Spot check: re-reads a sample of source tensors and compares
       - FP8 tensors: dequantized error vs. the original BF16 (expect ~2-3%)
       - copied tensors: byte-for-byte identical

Needs quantize_fp8.py in the same folder (reuses its decoding code). Usage:
    python verify_fp8.py --src D:\\models\\Kimi-K3.1-Pro --out D:\\models\\K31-alwayson-fp8
"""

import argparse
import hashlib
import json
import os
import random
import sys

import numpy as np

from quantize_fp8 import BLOCK, FP8_DECODE, bf16_bytes_to_f32, plan_for, read_header


def read_tensor(path, base, start, end):
    with open(path, "rb") as f:
        f.seek(base + start)
        return f.read(end - start)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--samples", type=int, default=12)
    args = ap.parse_args()
    problems = []

    # Expected set from the source plan
    expected, src_loc = {}, {}
    for fn in sorted(f for f in os.listdir(args.src) if f.endswith(".safetensors")):
        hdr, base, _ = read_header(os.path.join(args.src, fn))
        for name, info in hdr.items():
            p = plan_for(name, info["dtype"], info["shape"], False)
            if p == "skip":
                continue
            src_loc[name] = (os.path.join(args.src, fn), base, info)
            if p == "fp8":
                R, C = info["shape"]
                expected[name] = ("F8_E4M3", [R, C])
                expected[name[:-len("weight")] + "weight_scale_inv"] = ("F32", [-(-R // BLOCK), -(-C // BLOCK)])
            else:
                expected[name] = (info["dtype"], info["shape"])

    # Read every output header; check file sizes
    with open(os.path.join(args.out, "alwayson.index.json"), encoding="utf-8") as f:
        wmap = json.load(f)["weight_map"]
    found, out_loc = {}, {}
    for fn in sorted(set(wmap.values())):
        path = os.path.join(args.out, fn)
        hdr, base, _ = read_header(path)
        last = max((i["data_offsets"][1] for i in hdr.values()), default=0)
        if os.path.getsize(path) != base + last:
            problems.append(f"SIZE MISMATCH {fn}: file {os.path.getsize(path)} vs header {base + last}")
        for name, info in hdr.items():
            found[name] = (info["dtype"], info["shape"])
            out_loc[name] = (path, base, info)
    leftovers = [f for f in os.listdir(args.out) if f.endswith(".tmp")]
    if leftovers:
        problems.append(f"Unfinished .tmp files present: {leftovers}")

    missing = sorted(set(expected) - set(found))
    extra = sorted(set(found) - set(expected))
    wrong = [n for n in expected if n in found and (found[n][0] != expected[n][0] or list(found[n][1]) != list(expected[n][1]))]
    not_indexed = sorted(set(found) - set(wmap))
    print(f"1-3. expected {len(expected)} tensors, found {len(found)}; missing {len(missing)}, "
          f"extra {len(extra)}, wrong dtype/shape {len(wrong)}, not in index {len(not_indexed)}")
    for lst, label in ((missing, "MISSING"), (extra, "EXTRA"), (wrong, "WRONG"), (not_indexed, "NOT INDEXED")):
        for n in lst[:10]:
            problems.append(f"{label} {n}")

    if problems:  # structural damage: don't read data from broken files
        print("\nRESULT: FAIL - structural problem(s), content checks skipped:")
        for p in problems[:50]:
            print("  ", p)
        sys.exit(1)

    # 4. NaN codes in all FP8 tensors (reads ~54 GB)
    fp8_names = [n for n, (dt, _) in found.items() if dt == "F8_E4M3"]
    nan_total, done_bytes = 0, 0
    for k, n in enumerate(fp8_names, 1):
        path, base, info = out_loc[n]
        data = np.frombuffer(read_tensor(path, base, *info["data_offsets"]), dtype=np.uint8)
        bad = int(np.count_nonzero((data & 0x7F) == 0x7F))
        if bad:
            problems.append(f"NaN CODES {n}: {bad}")
        nan_total += bad
        done_bytes += data.nbytes
        if k % 100 == 0:
            print(f"   scanned {k}/{len(fp8_names)} FP8 tensors ({done_bytes/1e9:.1f} GB)")
    print(f"4.   invalid FP8 codes across {len(fp8_names)} tensors: {nan_total}")

    # 5. Spot checks
    rng = random.Random(0)
    fp8_src = [n for n in fp8_names]
    copy_src = [n for n, (dt, _) in expected.items() if dt != "F8_E4M3" and not n.endswith("weight_scale_inv")]
    biggest = max(fp8_src, key=lambda n: found[n][1][0] * found[n][1][1])
    sample_fp8 = list(dict.fromkeys([biggest] + rng.sample(fp8_src, min(args.samples, len(fp8_src)))))
    sample_copy = rng.sample(copy_src, min(args.samples, len(copy_src)))
    print("5.   spot checks:")
    for n in sample_fp8:
        spath, sbase, sinfo = src_loc[n]
        w = bf16_bytes_to_f32(read_tensor(spath, sbase, *sinfo["data_offsets"]), sinfo["shape"])
        opath, obase, oinfo = out_loc[n]
        codes = np.frombuffer(read_tensor(opath, obase, *oinfo["data_offsets"]), np.uint8).reshape(oinfo["shape"])
        sn = n[:-len("weight")] + "weight_scale_inv"
        p2, b2, i2 = out_loc[sn]
        scale = np.frombuffer(read_tensor(p2, b2, *i2["data_offsets"]), np.float32).reshape(i2["shape"])
        R, C = codes.shape
        deq = FP8_DECODE[codes] * np.repeat(np.repeat(scale, BLOCK, 0), BLOCK, 1)[:R, :C]
        rel = float(np.linalg.norm(w - deq) / np.linalg.norm(w))
        flag = "" if rel < 0.05 else "   <-- HIGH"
        if rel >= 0.05:
            problems.append(f"HIGH ERROR {n}: {rel:.4f}")
        print(f"     fp8  rel.err {rel:.4f}  {n}{flag}")
    for n in sample_copy:
        spath, sbase, sinfo = src_loc[n]
        opath, obase, oinfo = out_loc[n]
        a = hashlib.sha256(read_tensor(spath, sbase, *sinfo["data_offsets"])).hexdigest()
        b = hashlib.sha256(read_tensor(opath, obase, *oinfo["data_offsets"])).hexdigest()
        ok = a == b
        if not ok:
            problems.append(f"COPY DIFFERS {n}")
        print(f"     copy {'identical' if ok else 'DIFFERENT'}  {n}")

    print("\nRESULT:", "PASS - output is complete and correct" if not problems else f"FAIL - {len(problems)} problem(s):")
    for p in problems[:50]:
        print("  ", p)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
