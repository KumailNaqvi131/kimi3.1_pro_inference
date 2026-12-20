"""
verify_hashes.py - Check local model shards against the SHA-256 fingerprints Hugging Face
publishes for each file. Read-only on disk; needs internet only to fetch the fingerprints.

Usage (kimi-dl env, which has huggingface_hub):
    python verify_hashes.py C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd

Every *.safetensors file found in the given folders is hashed (several files at a time) and
compared with the published SHA-256. It also reports whether all 96 shards are covered.
Prints PASS only if every file matches and none is missing. Writes hash_report.txt.
"""

import hashlib
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

REPO = "moonshotai/Kimi-K3.1-Pro"
CHUNK = 64 << 20
WORKERS = 4


def sha256_of(path):
    h = hashlib.sha256()
    t0 = time.perf_counter()
    with open(path, "rb", buffering=0) as f:
        while True:
            b = f.read(CHUNK)
            if not b:
                break
            h.update(b)
    return h.hexdigest(), time.perf_counter() - t0


def main():
    dirs = sys.argv[1:]
    if not dirs:
        sys.exit(__doc__)
    from huggingface_hub import HfApi

    local = {}
    for d in dirs:
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".safetensors"):
                if fn in local:
                    sys.exit(f"{fn} is in more than one folder: {local[fn]} and {d}")
                local[fn] = os.path.join(d, fn)

    print("Fetching published fingerprints from Hugging Face...")
    api = HfApi()
    info = api.model_info(REPO, files_metadata=True)
    published = {}
    for s in info.siblings:
        if s.rfilename.endswith(".safetensors"):
            lfs = s.lfs or {}
            sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
            published[s.rfilename] = (sha, s.size)
    print(f"  repo has {len(published)} shards; found {len(local)} locally")

    problems = []
    missing = sorted(set(published) - set(local))
    extra = sorted(set(local) - set(published))
    if missing:
        problems.append(f"missing locally: {missing}")
    if extra:
        problems.append(f"not in repo: {extra}")
    for fn, path in local.items():
        sha, size = published.get(fn, (None, None))
        if size is not None and os.path.getsize(path) != size:
            problems.append(f"{fn}: size {os.path.getsize(path)} vs published {size}")
        if fn in published and not sha:
            problems.append(f"{fn}: no published SHA-256 available to compare")

    todo = [fn for fn in sorted(local) if fn in published and published[fn][0]]
    total = sum(os.path.getsize(local[fn]) for fn in todo)
    print(f"Hashing {len(todo)} files ({total/1e9:.1f} GB), {WORKERS} at a time...")
    lines, done, t_start = [], 0, time.perf_counter()
    with ThreadPoolExecutor(WORKERS) as pool:
        futs = {pool.submit(sha256_of, local[fn]): fn for fn in todo}
        for fut in as_completed(futs):
            fn = futs[fut]
            got, dt = fut.result()
            ok = got == published[fn][0]
            size = os.path.getsize(local[fn])
            done += size
            line = f"  {'OK  ' if ok else 'BAD '} {fn}  {size/1e9:6.2f} GB  {size/1e6/dt:7.1f} MB/s  {os.path.dirname(local[fn])}"
            print(line + f"   [{100*done/total:5.1f}%]", flush=True)
            lines.append(line)
            if not ok:
                problems.append(f"{fn}: SHA-256 mismatch")
    elapsed = time.perf_counter() - t_start

    verdict = "PASS: every shard matches its published SHA-256 and all shards are present." if not problems \
        else "FAIL:\n" + "\n".join("  " + p for p in problems)
    with open("hash_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(sorted(lines)) + f"\n\nHashed {total/1e9:.1f} GB in {elapsed/60:.1f} min\n{verdict}\n")
    print(f"\nHashed {total/1e9:.1f} GB in {elapsed/60:.1f} min")
    print(verdict)
    print("Report written to hash_report.txt")
    sys.exit(0 if not problems else 1)


if __name__ == "__main__":
    main()
