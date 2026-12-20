"""
inspect_layout.py - Step 1b: read-only map of WHERE each weight sits on disk.

Answers the questions Step 1 raised (reads only safetensors headers, a few KB each):
  1. The nested config blocks (quantization_config, dsa_config, linear_attn_config).
  2. Which of the 93 layers are KDA and which are Gated DSA.
  3. How much "always-on" (non-expert) weight each layer type carries.
  4. Whether each routed expert's 6 tensors (w1/w2/w3 packed + scales) sit next to
     each other in one file -> one disk read per expert, or are scattered -> 6 reads.
  5. Byte alignment of expert data (matters for direct, cache-bypassing reads later).

Writes expert_spans.csv (one row per expert: layer, expert, file, byte offset,
length, contiguous yes/no) - the engine's loader will use this later.

Nothing is modified. Standard library only. Usage:
    python inspect_layout.py D:\\models\\Kimi-K3.1-Pro
"""

import csv
import json
import os
import re
import struct
import sys
from collections import defaultdict

GB, MB = 1e9, 1e6
EXPERT_RE = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123])\.(weight_packed|weight_scale)$")
LAYER_RE = re.compile(r"layers\.(\d+)\.")


def headers(root):
    """Yield (file, name, absolute_start, absolute_end) for every tensor."""
    for fn in sorted(f for f in os.listdir(root) if f.endswith(".safetensors")):
        with open(os.path.join(root, fn), "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        hdr.pop("__metadata__", None)
        base = 8 + hlen  # data section starts right after the header
        for name, info in hdr.items():
            s, e = info["data_offsets"]
            yield fn, name, base + s, base + e


def compress_ranges(nums):
    nums = sorted(nums)
    out, start, prev = [], None, None
    for n in nums:
        if start is None:
            start = prev = n
        elif n == prev + 1:
            prev = n
        else:
            out.append(f"{start}-{prev}" if start != prev else str(start))
            start = prev = n
    if start is not None:
        out.append(f"{start}-{prev}" if start != prev else str(start))
    return ", ".join(out)


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    root = sys.argv[1]

    # ---------- 1. nested config blocks ----------
    with open(os.path.join(root, "config.json"), encoding="utf-8") as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config", cfg)
    print("=" * 78)
    print("NESTED CONFIG BLOCKS")
    print("=" * 78)
    for key in ("quantization_config", "dsa_config", "linear_attn_config"):
        for where, c in (("text_config", text_cfg), ("top level", cfg)):
            if key in c and (where == "text_config" or c is not text_cfg):
                print(f"\n[{key}]  (from {where})")
                print(json.dumps(c[key], indent=2)[:4000])

    # ---------- collect ----------
    experts = defaultdict(list)          # (L, E) -> [(file, start, end)]
    layer_always_on = defaultdict(int)   # L -> bytes of non-expert tensors
    dsa_layers, kda_layers = set(), set()
    for fn, name, s, e in headers(root):
        if name.startswith(("vision_tower", "mm_projector")):
            continue
        m = EXPERT_RE.search(name)
        if m:
            experts[(int(m.group(1)), int(m.group(2)))].append((fn, s, e))
            continue
        lm = LAYER_RE.search(name)
        if lm:
            L = int(lm.group(1))
            layer_always_on[L] += e - s
            if ".self_attn.q_a_proj." in name:
                dsa_layers.add(L)
            if ".self_attn.f_a_proj." in name:
                kda_layers.add(L)

    # ---------- 2. layer types ----------
    print("\n" + "=" * 78)
    print("LAYER TYPES")
    print("=" * 78)
    print(f"  Gated DSA layers ({len(dsa_layers)}): {compress_ranges(dsa_layers)}")
    print(f"  KDA layers       ({len(kda_layers)}): {compress_ranges(kda_layers)}")
    other = set(layer_always_on) - dsa_layers - kda_layers
    if other:
        print(f"  neither?         ({len(other)}): {compress_ranges(other)}")

    # ---------- 3. always-on bytes per layer ----------
    print("\n" + "=" * 78)
    print("ALWAYS-ON (non-expert) WEIGHT PER LAYER")
    print("=" * 78)
    for label, group in (("DSA", dsa_layers), ("KDA", kda_layers)):
        if group:
            vals = [layer_always_on[L] for L in group]
            print(f"  {label} layer: avg {sum(vals)/len(vals)/MB:8.1f} MB   "
                  f"(min {min(vals)/MB:.1f}, max {max(vals)/MB:.1f})")
    for L in sorted(set(layer_always_on) - dsa_layers - kda_layers):
        print(f"  layer {L}: {layer_always_on[L]/MB:.1f} MB")
    print(f"  sum over layers: {sum(layer_always_on.values())/GB:.2f} GB "
          f"(embeddings, lm_head, final norm not included)")

    # ---------- 4/5. expert contiguity and alignment ----------
    n = len(experts)
    one_file = contiguous = aligned_4k = 0
    span_sizes, gaps = [], []
    rows = []
    for (L, E), parts in sorted(experts.items()):
        files = {p[0] for p in parts}
        if len(files) == 1:
            one_file += 1
            parts.sort(key=lambda p: p[1])
            start, end = parts[0][1], parts[-1][2]
            payload = sum(p[2] - p[1] for p in parts)
            gap = (end - start) - payload
            is_contig = gap == 0
            contiguous += is_contig
            aligned_4k += start % 4096 == 0
            span_sizes.append(end - start)
            gaps.append(gap)
            rows.append([L, E, parts[0][0], start, end - start, payload, int(is_contig), len(parts)])
        else:
            rows.append([L, E, "|".join(sorted(files)), -1, -1,
                         sum(p[2] - p[1] for p in parts), 0, len(parts)])

    print("\n" + "=" * 78)
    print("ROUTED EXPERT LAYOUT ON DISK")
    print("=" * 78)
    print(f"  experts found:                      {n}")
    if n:
        print(f"  tensors per expert:                 {min(len(v) for v in experts.values())}"
              f"..{max(len(v) for v in experts.values())}")
        print(f"  expert entirely in one file:        {one_file} ({100*one_file/n:.1f}%)")
        print(f"  expert's tensors back-to-back:      {contiguous} ({100*contiguous/n:.1f}%)"
              "   <- 100% means one read per expert")
        if span_sizes:
            print(f"  span on disk per expert:            min {min(span_sizes)/MB:.2f} MB, "
                  f"max {max(span_sizes)/MB:.2f} MB (payload 17.55 MB)")
            print(f"  wasted gap inside spans:            max {max(gaps)/MB:.2f} MB")
        print(f"  expert start aligned to 4 KiB:      {aligned_4k} ({100*aligned_4k/n:.1f}%)")

        # Are experts of the same layer stored together, in expert order?
        by_layer = defaultdict(list)
        for r in rows:
            if r[3] >= 0:
                by_layer[r[0]].append((r[3], r[1], r[2]))
        ordered_layers = 0
        for L, lst in by_layer.items():
            lst.sort()
            if [e for _, e, _ in lst] == sorted(e for _, e, _ in lst) and len({f for *_, f in lst}) == 1:
                ordered_layers += 1
        print(f"  layers whose experts sit in one file, in order: {ordered_layers} of {len(by_layer)}")

    with open("expert_spans.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["layer", "expert", "file", "abs_offset", "span_bytes",
                    "payload_bytes", "contiguous", "n_tensors"])
        w.writerows(rows)
    print("\nWrote expert_spans.csv")


if __name__ == "__main__":
    main()
