"""
check_logs.py - Pull the numbers the paper quotes straight out of the run logs. Read-only.

Usage (any env, standard library only), from D:\\kimi_3.1_pro\\windows:
    python check_logs.py logs
    python check_logs.py logs --quant C:\\models\\K31-alwayson-fp8\\quant_report.csv

Part 1: every run_log.json under the folder -> one row per run:
    tag, cache settings, pinned memory the run was configured to lock, mean seconds per
    generated token, mean C:/D: expert-read seconds per token (only runs made with --profile),
    seconds per token spent in layers 84-92 (the D: layers; every run has this),
    cache hit rate, peak VRAM.
Part 2 (with --quant): which always-on tensors were converted to FP8 and which were copied
    unchanged in BF16, with sizes - answers "why is the FP8 folder 60.3 GB, not 56.9 GB".
"""

import collections
import csv
import json
import os
import re
import sys


def mean(xs):
    return sum(xs) / len(xs) if xs else None


def fmt(x, nd=2):
    if x is None:
        return "-"
    return f"{x:.{nd}f}" if isinstance(x, float) else str(x)


def runs(root):
    for dirpath, _, files in os.walk(root):
        if "run_log.json" in files:
            yield os.path.join(dirpath, "run_log.json")


def summarize(path):
    with open(path, encoding="utf-8") as f:
        r = json.load(f)
    toks = [s for s in r.get("steps", []) if s.get("kind") == "token"]
    cache = r.get("expert_cache_gb")
    cache_list = cache if isinstance(cache, list) else [cache] if cache is not None else []
    pinned_cache = r.get("pinned_expert_cache", False)
    pinned_ao = r.get("pinned_alwayson_gb")
    pinned_total = None
    if pinned_ao is not None:
        pinned_total = pinned_ao + (sum(cache_list) if pinned_cache else 0)

    def prof(key):
        vals = [s["profile"][key] for s in toks if "profile" in s and key in s["profile"]]
        return mean(vals)

    d_layers = mean([sum(l["seconds"] for l in s.get("layers", []) if l["layer"] >= 84) for s in toks])
    th = sum(l.get("hits", 0) for s in toks for l in s.get("layers", []))
    tm = sum(l.get("misses", 0) for s in toks for l in s.get("layers", []))
    hit = th / (th + tm) * 100 if th + tm else None
    return {
        "folder": os.path.basename(os.path.dirname(path)),
        "tag": r.get("tag", "?"),
        "cache_gb": "+".join(str(c) for c in cache_list) or "-",
        "pinned_cache": "yes" if pinned_cache else "no",
        "pinned_gb": pinned_total,
        "prompt_s": next((s["seconds"] for s in r.get("steps", []) if s.get("kind") == "prompt"), None),
        "n_tok": len(toks),
        "s_per_tok": mean([s["seconds"] for s in toks]),
        "readC": prof("expert_read_C"),
        "readD": prof("expert_read_D"),
        "layers84_92": d_layers,
        "hit_pct_tok": hit,
        "vram": r.get("peak_vram_gb"),
        "text": r.get("generated_text", "")[:30].replace("\n", "\\n"),
    }


def part1(root):
    rows = [summarize(p) for p in sorted(runs(root))]
    if not rows:
        print(f"No run_log.json found under {root}")
        return
    hdr = ["folder", "tag", "cache_gb", "pinned_cache", "pinned_gb", "prompt_s", "n_tok", "s_per_tok",
           "readC", "readD", "layers84_92", "hit_pct_tok", "vram"]
    print("PART 1 - runs (times are means over generated tokens, prompt excluded)")
    print("  readC/readD: expert-read seconds per token from --profile; '-' = run had no profile")
    print("  layers84_92: wall seconds per token spent in the D: layers (all runs)")
    print("  pinned_gb: pinned always-on + pinned expert cache, as configured ('-' = run before pinning)")
    print("  hit_pct_tok: expert-cache hit rate over generated tokens only\n")
    print("  " + " | ".join(hdr))
    for r in rows:
        print("  " + " | ".join(fmt(r[h]) for h in hdr))
    print("\n  generated text per run:")
    for r in rows:
        print(f"    {r['folder']:20s} {r['text']!r}")


def part2(csv_path):
    by = collections.defaultdict(lambda: [0, 0, 0])   # action -> [count, src_bytes, out_bytes]
    copied = collections.defaultdict(lambda: [0, 0])  # name pattern -> [count, bytes]
    with open(csv_path, encoding="utf-8") as f:
        for row in csv.DictReader(f):
            a = row["action"]
            by[a][0] += 1
            by[a][1] += int(row["src_bytes"] or 0)
            by[a][2] += int(row["out_bytes"] or 0)
            if a == "copy":
                pat = re.sub(r"\.\d+\.", ".N.", row["tensor"])
                copied[pat][0] += 1
                copied[pat][1] += int(row["out_bytes"] or 0)
    print("\nPART 2 - FP8 conversion (quant_report.csv)")
    for a, (n, s, o) in sorted(by.items()):
        print(f"  {a:5s}: {n:7d} tensors   source {s/1e9:8.2f} GB   output {o/1e9:8.2f} GB")
    total_out = sum(v[2] for v in by.values())
    print(f"  total output: {total_out/1e9:.2f} GB")
    print("\n  tensors kept in BF16 (copied), largest first:")
    for pat, (n, b) in sorted(copied.items(), key=lambda kv: -kv[1][1])[:25]:
        print(f"    {b/1e9:8.3f} GB  {n:5d} x  {pat}")


if __name__ == "__main__":
    args = sys.argv[1:]
    quant = None
    if "--quant" in args:
        i = args.index("--quant")
        quant = args[i + 1]
        del args[i:i + 2]
    part1(args[0] if args else "logs")
    if quant:
        part2(quant)
