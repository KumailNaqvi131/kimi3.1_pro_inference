"""
inspect_kimi.py - Step 1: read-only inventory of a Kimi K3.1 Pro checkpoint.

What it does (nothing is modified, no weights are loaded):
  1. Reads config.json and prints the key architecture fields.
  2. Reads ONLY the small JSON header of every *.safetensors file
     (a few KB each) to list every tensor, its dtype, shape and exact size on disk.
  3. Groups tensors into name patterns (layer/expert numbers replaced by N)
     and into categories: embeddings, attention (KDA / DSA), shared experts,
     routed experts, router, norms, vision, other.
  4. Answers the sizing question: how much is "always on" (must sit in VRAM)
     vs. routed experts (streamed from RAM/SSD), and how big one expert is.
  5. Writes tensors.csv and patterns.csv next to the script output for later steps.

Uses only the Python standard library. Usage:
    python inspect_kimi.py D:\\models\\Kimi-K3.1-Pro
"""

import csv
import json
import os
import re
import struct
import sys
from collections import defaultdict

GB = 1e9
MB = 1e6


def read_safetensors_header(path):
    """Return the header dict of a .safetensors file (reads only the header)."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: file too short")
        (header_len,) = struct.unpack("<Q", raw_len)
        if header_len > 100_000_000:
            raise ValueError(f"{path}: header length {header_len} looks wrong")
        header = json.loads(f.read(header_len))
    header.pop("__metadata__", None)
    return header


def pattern_of(name):
    """model.layers.12.mlp.experts.345.w1 -> model.layers.N.mlp.experts.N.w1"""
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def expert_of(name):
    m = re.search(r"experts\.(\d+)\.", name)
    return int(m.group(1)) if m else None


def categorize(name):
    n = name.lower()
    if any(k in n for k in ("vision", "vit", "visual", "mm_projector", "multi_modal")):
        return "vision"
    if "shared_expert" in n or "shared_experts" in n:
        return "shared_experts"
    if re.search(r"experts\.\d+\.", n) or ".experts." in n:
        return "routed_experts"
    if any(k in n for k in ("gate.weight", "router", "e_score_correction", "gate.bias")) and "proj" not in n:
        return "router"
    if any(k in n for k in ("embed_tokens", "wte", "lm_head", "output.weight")):
        return "embed_and_head"
    if any(k in n for k in ("self_attn", "attention", "attn", "indexer")):
        return "attention"
    if "norm" in n:
        return "norms"
    if "mlp" in n:
        return "dense_mlp_and_latent_proj"
    return "other"


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(1)
    root = sys.argv[1]

    # ---------- 1. config.json ----------
    cfg_path = os.path.join(root, "config.json")
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config", cfg)  # multimodal configs often nest the LLM config
    print("=" * 78)
    print("CONFIG (text model) - every scalar field")
    print("=" * 78)
    for k in sorted(text_cfg):
        v = text_cfg[k]
        if isinstance(v, (int, float, str, bool)) or v is None:
            print(f"  {k:45s} {v}")
        elif isinstance(v, list) and len(v) <= 12:
            print(f"  {k:45s} {v}")
        else:
            desc = f"<{type(v).__name__}, len {len(v)}>" if hasattr(v, "__len__") else type(v).__name__
            print(f"  {k:45s} {desc}")

    # ---------- 2. safetensors headers ----------
    files = sorted(fn for fn in os.listdir(root) if fn.endswith(".safetensors"))
    if not files:
        print("No .safetensors files found - check the path.")
        sys.exit(1)

    tensors = []  # (file, name, dtype, shape, nbytes)
    disk_total = 0
    for fn in files:
        p = os.path.join(root, fn)
        disk_total += os.path.getsize(p)
        for name, info in read_safetensors_header(p).items():
            start, end = info["data_offsets"]
            tensors.append((fn, name, info["dtype"], info["shape"], end - start))

    # Cross-check against the index file, if present
    idx_path = os.path.join(root, "model.safetensors.index.json")
    if os.path.exists(idx_path):
        with open(idx_path, "r", encoding="utf-8") as f:
            idx = json.load(f)
        listed = set(idx.get("weight_map", {}))
        found = {t[1] for t in tensors}
        missing = listed - found
        extra = found - listed
        print("\n" + "=" * 78)
        print("INTEGRITY CHECK (index vs. files)")
        print("=" * 78)
        print(f"  files on disk: {len(files)}   tensors listed in index: {len(listed)}   found: {len(found)}")
        print(f"  missing from files: {len(missing)}   not in index: {len(extra)}")
        for m in sorted(missing)[:20]:
            print(f"    MISSING {m}")

    # ---------- 3. patterns ----------
    pat = defaultdict(lambda: {"count": 0, "bytes": 0, "dtypes": set(), "shape": None, "cat": None})
    for fn, name, dt, shape, nb in tensors:
        p = pat[pattern_of(name)]
        p["count"] += 1
        p["bytes"] += nb
        p["dtypes"].add(dt)
        p["shape"] = shape
        p["cat"] = categorize(name)

    print("\n" + "=" * 78)
    print("TENSOR PATTERNS (sorted by total size)  - check the category column!")
    print("=" * 78)
    print(f"  {'GB':>9}  {'count':>7}  {'dtype':10}  {'example shape':22}  {'category':26}  pattern")
    for k, v in sorted(pat.items(), key=lambda kv: -kv[1]["bytes"]):
        print(f"  {v['bytes']/GB:9.3f}  {v['count']:7d}  {','.join(sorted(v['dtypes'])):10}  "
              f"{str(v['shape']):22}  {v['cat']:26}  {k}")

    # ---------- 4. categories and sizing ----------
    cat_bytes = defaultdict(int)
    for fn, name, dt, shape, nb in tensors:
        cat_bytes[categorize(name)] += nb
    total = sum(cat_bytes.values())

    print("\n" + "=" * 78)
    print("CATEGORIES")
    print("=" * 78)
    for c, b in sorted(cat_bytes.items(), key=lambda kv: -kv[1]):
        print(f"  {c:28s} {b/GB:9.2f} GB  ({100*b/total:5.1f}%)")
    print(f"  {'TOTAL (tensor data)':28s} {total/GB:9.2f} GB")
    print(f"  {'TOTAL (files on disk)':28s} {disk_total/GB:9.2f} GB")

    # Routed expert unit size: sum of all tensors belonging to (layer L, expert E)
    unit = defaultdict(int)
    for fn, name, dt, shape, nb in tensors:
        if categorize(name) == "routed_experts":
            L, E = layer_of(name), expert_of(name)
            if L is not None and E is not None:
                unit[(L, E)] += nb
    always_on = total - cat_bytes["routed_experts"] - cat_bytes["vision"]

    print("\n" + "=" * 78)
    print("SIZING FOR THE ENGINE")
    print("=" * 78)
    if unit:
        sizes = sorted(unit.values())
        layers = sorted({L for L, _ in unit})
        print(f"  routed experts found:        {len(unit)}  across {len(layers)} layers "
              f"(layers {layers[0]}..{layers[-1]})")
        print(f"  one expert (all its tensors): min {sizes[0]/MB:.2f} MB, "
              f"max {sizes[-1]/MB:.2f} MB")
        k = text_cfg.get("num_experts_per_tok", 16)
        per_tok = k * len(layers) * sizes[len(sizes)//2]
        print(f"  routed bytes per token:      ~{per_tok/GB:.1f} GB  ({k} experts x {len(layers)} layers)")
    else:
        print("  Could not identify per-expert tensors (experts may be stored fused).")
        print("  -> Look at the 'routed_experts' patterns above and send them to Claude.")
    print(f"  always-on weights (no vision): {always_on/GB:.2f} GB   <- must fit in 32 GB VRAM "
          f"with room for buffers + KV")
    print(f"  vision encoder (skip in Phase 1): {cat_bytes['vision']/GB:.2f} GB")

    # ---------- 5. CSV output ----------
    with open("tensors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "name", "dtype", "shape", "bytes", "category", "layer", "expert"])
        for fn, name, dt, shape, nb in tensors:
            w.writerow([fn, name, dt, "x".join(map(str, shape)), nb,
                        categorize(name), layer_of(name), expert_of(name)])
    with open("patterns.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["pattern", "count", "bytes", "dtypes", "example_shape", "category"])
        for k, v in sorted(pat.items(), key=lambda kv: -kv[1]["bytes"]):
            w.writerow([k, v["count"], v["bytes"], ",".join(sorted(v["dtypes"])),
                        "x".join(map(str, v["shape"])), v["cat"]])
    print("\nWrote tensors.csv and patterns.csv in the current folder.")


if __name__ == "__main__":
    main()
