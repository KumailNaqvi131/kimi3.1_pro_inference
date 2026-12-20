"""
make_tier_plan.py - Plan which model shards go to the SSD (C:) and which to the HDD (D:).

Read-only: looks at the existing shards' headers and C:'s free space, then WRITES ONLY
four small text files in the current folder for you to review before running anything:
    tier_plan.txt            human-readable plan
    ssd_tier_download.bat    downloads the SSD shards straight to C:
    hdd_tier_download.bat    downloads the HDD shards to a staging folder on C:,
                             then robocopy writes them to D: one file at a time
    tier_shards.json         machine-readable shard -> tier map for the engine
Nothing is downloaded, copied or deleted by this script.

Usage:
    python make_tier_plan.py --src D:\\models\\Kimi-K3.1-Pro
Options:
    --reserve-gb 150   space to keep free on C: after the SSD tier lands (default 150)
"""

import argparse
import json
import os
import re
import shutil
import struct
from collections import defaultdict

REPO = "moonshotai/Kimi-K3.1-Pro"
EXP_RE = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.\d+\.")
SSD_DIR = r"C:\models\K31-experts-ssd"
STAGE_DIR = r"C:\models\stage-hdd"
HDD_DIR = r"D:\models\K31-experts-hdd"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--reserve-gb", type=float, default=150)
    ap.add_argument("--ssd-drive", default="C:\\")
    ap.add_argument("--ssd-budget-gb", type=float, help="override: GB of shards to put on the SSD")
    args = ap.parse_args()

    shards = sorted(f for f in os.listdir(args.src) if f.endswith(".safetensors"))
    info = []
    for fn in shards:
        path = os.path.join(args.src, fn)
        with open(path, "rb") as f:
            (hlen,) = struct.unpack("<Q", f.read(8))
            hdr = json.loads(f.read(hlen))
        hdr.pop("__metadata__", None)
        per_layer = defaultdict(int)
        for name, t in hdr.items():
            m = EXP_RE.search(name)
            if m:
                s, e = t["data_offsets"]
                per_layer[int(m.group(1))] += e - s
        info.append(dict(file=fn, size=os.path.getsize(path), expert_layers=sorted(per_layer),
                         expert_bytes=sum(per_layer.values())))

    free = shutil.disk_usage(args.ssd_drive).free
    budget = free - args.reserve_gb * 1e9 if args.ssd_budget_gb is None else args.ssd_budget_gb * 1e9
    # HDD-tier shards pass through staging on C: first, so the SSD budget must also leave room
    # for the largest staging batch. Simplest safe order: HDD tier first (stage, copy, clear),
    # then the SSD tier - so staging and SSD tier never coexist.
    ssd, hdd, used = [], [], 0
    for s in info:                                   # shard order = layer order
        if s["expert_bytes"] and used + s["size"] <= budget:
            ssd.append(s)
            used += s["size"]
        else:
            hdd.append(s)
    hdd_bytes = sum(s["size"] for s in hdd)
    if hdd_bytes > free - args.reserve_gb * 1e9:
        print("WARNING: HDD-tier staging would not fit on C: in one batch; split the HDD batch file in two.")

    ssd_layers = sorted({L for s in ssd for L in s["expert_layers"]})
    hdd_layers = sorted({L for s in hdd for L in s["expert_layers"]})
    exp_total = sum(s["expert_bytes"] for s in info)
    exp_ssd = sum(s["expert_bytes"] for s in ssd)
    lines = [
        "TIER PLAN (review before running anything)",
        f"  C: free now:              {free/1e9:8.1f} GB   (keeping {args.reserve_gb:.0f} GB free)",
        f"  shards total:             {len(info)}   ({sum(s['size'] for s in info)/1e9:.1f} GB)",
        f"  SSD tier (C:):            {len(ssd)} shards, {used/1e9:.1f} GB, {100*exp_ssd/exp_total:.1f}% of expert bytes",
        f"  HDD tier (D:):            {len(hdd)} shards, {hdd_bytes/1e9:.1f} GB",
        f"  layers with experts on SSD only/partly: {ssd_layers[0] if ssd_layers else '-'}..{ssd_layers[-1] if ssd_layers else '-'}",
        f"  layers with experts on HDD:             {hdd_layers[0] if hdd_layers else '-'}..{hdd_layers[-1] if hdd_layers else '-'}",
        "",
        "ORDER OF OPERATIONS",
        "  1. hdd_tier_download.bat   download HDD shards to C: staging, robocopy to D: one file at a time",
        "  2. verify the D: copies (file count and sizes), then empty the staging folder by hand",
        "  3. ssd_tier_download.bat   download SSD shards straight to C:",
        "  4. benchmark both tiers; only after that, decide about deleting the old D:\\models\\Kimi-K3.1-Pro",
        "",
        "SHARDS",
    ]
    for s in info:
        tier = "SSD" if s in ssd else "HDD"
        lay = f"{s['expert_layers'][0]}-{s['expert_layers'][-1]}" if s["expert_layers"] else "none"
        lines.append(f"  {tier}  {s['file']}  {s['size']/1e9:6.2f} GB  expert layers {lay}")
    with open("tier_plan.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    def bat(path, body):
        with open(path, "w", encoding="utf-8", newline="\r\n") as f:
            f.write("@echo off\r\nrem Generated by make_tier_plan.py - review before running.\r\n" + body)

    drive = args.ssd_drive.rstrip(":\\/")[:1].upper()

    def guard(need_bytes, what, folder):
        # Refuse to start unless C: has room for what is still missing (batch size minus whatever is
        # already in the target folder, so a stopped download can be resumed) plus a 100 GB margin.
        return (f"powershell -NoProfile -Command \"$d='{folder}'; $have=0; "
                f"if (Test-Path $d) {{ $have=(Get-ChildItem $d -Recurse -File -Force | Measure-Object Length -Sum).Sum }}; "
                f"$need={int(need_bytes)} - $have + 100000000000; $f=(Get-PSDrive {drive}).Free; "
                f"if ($f -lt $need) {{ Write-Host ('STOP: {drive}: has ' + [math]::Round($f/1e9,1) + "
                f"' GB free, {what} still needs ' + [math]::Round($need/1e9,1) + ' GB (incl. 100 GB margin). Nothing downloaded.'); exit 1 }}\"\r\n"
                f"if errorlevel 1 exit /b 1\r\n")

    if ssd:
        bat("ssd_tier_download.bat",
            guard(used, "the SSD tier", SSD_DIR)
            + f"hf download {REPO} {' '.join(s['file'] for s in ssd)} --local-dir {SSD_DIR}\r\n")
    if hdd:
        bat("hdd_tier_download.bat",
            guard(hdd_bytes, "HDD-tier staging", STAGE_DIR)
            + f"hf download {REPO} {' '.join(s['file'] for s in hdd)} --local-dir {STAGE_DIR}\r\n"
            f"if errorlevel 1 (echo Download failed - nothing copied. & exit /b 1)\r\n"
            f"robocopy {STAGE_DIR} {HDD_DIR} *.safetensors /J /R:2 /W:5\r\n"
            f"echo.\r\necho Copy finished. Check the file count and sizes in {HDD_DIR},\r\n"
            f"echo then delete {STAGE_DIR} by hand. Nothing was deleted automatically.\r\n")
    with open("tier_shards.json", "w", encoding="utf-8") as f:
        json.dump({"ssd_dir": SSD_DIR, "hdd_dir": HDD_DIR,
                   "ssd": [s["file"] for s in ssd], "hdd": [s["file"] for s in hdd]}, f, indent=1)
    print("\n".join(lines[:16]))
    print("\nWrote tier_plan.txt, ssd_tier_download.bat, hdd_tier_download.bat, tier_shards.json")


if __name__ == "__main__":
    main()
