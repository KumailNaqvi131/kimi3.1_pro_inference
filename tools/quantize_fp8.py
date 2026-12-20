"""
quantize_fp8.py - Convert Kimi K3.1 Pro's always-on BF16 weights to FP8 (Windows-friendly).

WHAT IT DOES
  * Reads the original checkpoint (never modifies it).
  * Routed experts (already 4-bit MXFP4) and the vision encoder are NOT touched or copied.
  * Large BF16 projection matrices -> FP8 E4M3 with one scale per 128x128 block
    (same layout as DeepSeek-V3 / NVIDIA FP8 checkpoints: `<name>.weight` in F8_E4M3 +
    `<name>.weight_scale_inv` in F32; real weight = fp8_value * weight_scale_inv).
  * Sensitive or tiny tensors are copied unchanged: router, DSA indexer, KDA gate/decay
    parameters, convolutions, norms, embeddings, lm_head.
  * Writes a per-tensor error report (quant_report.csv) = the first layer-sensitivity data.

SAFETY
  * --dry-run lists everything it would do and checks free disk space, writes nothing.
  * Each output shard is written to a .tmp file and renamed only when complete.
  * Re-running skips shards that are already finished (resume after interruption).
  * Aborts if the output drive would drop below 20 GB free.

REQUIREMENTS: Python 3.10+ and numpy (no torch needed).

USAGE (Anaconda Prompt):
    python quantize_fp8.py --src D:\\models\\Kimi-K3.1-Pro --out D:\\models\\K31-alwayson-fp8 --dry-run
    python quantize_fp8.py --src D:\\models\\Kimi-K3.1-Pro --out D:\\models\\K31-alwayson-fp8
"""

import argparse
import csv
import json
import os
import re
import shutil
import struct
import sys
import time

import numpy as np

BLOCK = 128
FP8_MAX = 448.0
MIN_FREE_BYTES = 20e9

# ---- which tensors go where -------------------------------------------------
SKIP_RE = re.compile(r"(block_sparse_moe\.experts\.\d+\.|^vision_tower\.|^mm_projector\.)")
CONVERT_RE = re.compile(
    r"(self_attn\.(q_proj|k_proj|v_proj|g_proj|o_proj|q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)\.weight$"
    r"|block_sparse_moe\.shared_experts\.(gate_proj|up_proj|down_proj)\.weight$"
    r"|block_sparse_moe\.routed_expert_(up|down)_proj\.weight$"
    r"|layers\.\d+\.mlp\.(gate_proj|up_proj|down_proj)\.weight$)"
)
LM_HEAD_RE = re.compile(r"lm_head\.weight$")


def plan_for(name, dtype, shape, convert_lm_head):
    if SKIP_RE.search(name):
        return "skip"
    is_matrix = dtype == "BF16" and len(shape) == 2
    if is_matrix and CONVERT_RE.search(name):
        return "fp8"
    if is_matrix and convert_lm_head and LM_HEAD_RE.search(name):
        return "fp8"
    return "copy"


# ---- FP8 E4M3FN encoding (round to nearest, ties to even), pure numpy --------
def _fp8_table():
    vals = []
    for code in range(127):  # 0x00..0x7E; 0x7F is NaN in E4M3FN
        e, m = code >> 3, code & 7
        vals.append((m / 8.0) * 2.0 ** -6 if e == 0 else (1 + m / 8.0) * 2.0 ** (e - 7))
    return np.array(vals, dtype=np.float32)


FP8_POS = _fp8_table()                      # increasing, FP8_POS[126] == 448
FP8_DECODE = np.concatenate([FP8_POS, [np.nan], -FP8_POS, [np.nan]]).astype(np.float32)


def fp8_encode(x):
    """float32 array (already scaled into [-448, 448]) -> uint8 FP8 E4M3FN codes."""
    a = np.minimum(np.abs(x), FP8_MAX)
    hi = np.searchsorted(FP8_POS, a, side="left").clip(1, 126)
    lo = hi - 1
    d_lo = a - FP8_POS[lo]
    d_hi = FP8_POS[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & (hi % 2 == 0))
    code = np.where(pick_hi, hi, lo)
    code = np.where(a <= FP8_POS[0], 0, code)          # exact zero
    code = code.astype(np.uint8)
    return np.where(np.signbit(x) & (code != 0), code | 0x80, code).astype(np.uint8)


def quantize_block_fp8(w):
    """w: float32 [R, C] -> (codes uint8 [R, C], scale_inv float32 [ceil(R/128), ceil(C/128)], rel_err, max_abs_err)."""
    R, C = w.shape
    Rb, Cb = -(-R // BLOCK), -(-C // BLOCK)
    pad = np.zeros((Rb * BLOCK, Cb * BLOCK), dtype=np.float32)
    pad[:R, :C] = w
    blocks = pad.reshape(Rb, BLOCK, Cb, BLOCK)
    amax = np.abs(blocks).max(axis=(1, 3))
    scale = np.where(amax > 0, amax / FP8_MAX, 1.0).astype(np.float32)
    scaled = blocks / scale[:, None, :, None]
    codes = fp8_encode(scaled).reshape(Rb * BLOCK, Cb * BLOCK)[:R, :C]
    deq = (FP8_DECODE[codes.reshape(-1)].reshape(R, C)
           * np.repeat(np.repeat(scale, BLOCK, 0), BLOCK, 1)[:R, :C])
    diff = w - deq
    norm = float(np.linalg.norm(w))
    rel = float(np.linalg.norm(diff) / norm) if norm > 0 else 0.0
    return np.ascontiguousarray(codes), scale, rel, float(np.abs(diff).max())


def bf16_bytes_to_f32(buf, shape):
    u16 = np.frombuffer(buf, dtype=np.uint16)
    return (u16.astype(np.uint32) << 16).view(np.float32).reshape(shape)


# ---- safetensors I/O (standard library) --------------------------------------
def read_header(path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    meta = hdr.pop("__metadata__", None)
    return hdr, 8 + hlen, meta


def write_safetensors(path, items):
    """items: list of (name, dtype_str, shape, bytes). Writes atomically via .tmp."""
    header, offset = {}, 0
    for name, dt, shape, data in items:
        header[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
    header["__metadata__"] = {"format": "pt", "producer": "quantize_fp8.py"}
    hjson = json.dumps(header, separators=(",", ":")).encode()
    hjson += b" " * ((8 - len(hjson) % 8) % 8)       # 8-byte alignment
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hjson)))
        f.write(hjson)
        for _, _, _, data in items:
            f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def layer_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    return int(m.group(1)) if m else ""


# ---- main ---------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--convert-lm-head", action="store_true", help="also FP8 the output head (off by default)")
    args = ap.parse_args()

    src, out = args.src, args.out
    if os.path.abspath(src) == os.path.abspath(out):
        sys.exit("--out must be a different folder from --src")
    shards = sorted(f for f in os.listdir(src) if f.endswith(".safetensors"))
    if not shards:
        sys.exit(f"No .safetensors files in {src}")

    # Plan
    plan, counts = [], {"skip": [0, 0], "fp8": [0, 0], "copy": [0, 0]}
    est_out = 0
    for fn in shards:
        hdr, base, _ = read_header(os.path.join(src, fn))
        for name, info in hdr.items():
            s, e = info["data_offsets"]
            p = plan_for(name, info["dtype"], info["shape"], args.convert_lm_head)
            counts[p][0] += 1
            counts[p][1] += e - s
            if p == "fp8":
                R, C = info["shape"]
                est_out += R * C + 4 * (-(-R // BLOCK)) * (-(-C // BLOCK))
            elif p == "copy":
                est_out += e - s
            plan.append((fn, name, info["dtype"], info["shape"], base + s, e - s, p))

    print("PLAN")
    for k in ("fp8", "copy", "skip"):
        print(f"  {k:5s}: {counts[k][0]:7d} tensors  {counts[k][1]/1e9:9.2f} GB in source")
    print(f"  estimated output size: {est_out/1e9:.2f} GB")

    os.makedirs(out, exist_ok=True) if not args.dry_run else None
    probe = out if os.path.isdir(out) else os.path.dirname(os.path.abspath(out))
    free = shutil.disk_usage(probe).free
    print(f"  free space at output: {free/1e9:.2f} GB")
    if free - est_out < MIN_FREE_BYTES:
        sys.exit("  NOT ENOUGH SPACE: output would leave less than 20 GB free. Choose another --out.")

    if args.dry_run:
        print("\nExamples of each decision:")
        shown = set()
        for fn, name, dt, shape, *_ , p in plan:
            key = (p, re.sub(r"\.\d+\.", ".N.", name))
            if key not in shown and p != "skip":
                shown.add(key)
                print(f"  {p:5s} {dt:5s} {str(shape):18s} {key[1]}")
        print("\nDry run only - nothing written.")
        return

    # Execute shard by shard (resumable)
    report_path = os.path.join(out, "quant_report.csv")
    new_report = not os.path.exists(report_path)
    rep = open(report_path, "a", newline="", encoding="utf-8")
    rw = csv.writer(rep)
    if new_report:
        rw.writerow(["tensor", "layer", "action", "shape", "src_bytes", "out_bytes", "rel_error", "max_abs_error"])

    weight_map, t0 = {}, time.time()
    by_shard = {}
    for row in plan:
        if row[-1] != "skip":
            by_shard.setdefault(row[0], []).append(row)

    for i, (fn, rows) in enumerate(sorted(by_shard.items()), 1):
        out_name = fn.replace(".safetensors", "-alwayson.safetensors")
        out_path = os.path.join(out, out_name)
        names_here = []
        if os.path.exists(out_path):
            hdr, _, _ = read_header(out_path)
            weight_map.update({n: out_name for n in hdr})
            print(f"[{i}/{len(by_shard)}] {out_name} already done - skipped")
            continue
        if shutil.disk_usage(out).free < MIN_FREE_BYTES:
            rep.close()
            sys.exit("Stopping: output drive is below 20 GB free.")
        items = []
        with open(os.path.join(src, fn), "rb") as f:
            for _, name, dt, shape, off, nbytes, p in rows:
                f.seek(off)
                buf = f.read(nbytes)
                if p == "copy":
                    items.append((name, dt, shape, buf))
                    rw.writerow([name, layer_of(name), "copy", "x".join(map(str, shape)), nbytes, nbytes, "", ""])
                else:
                    w = bf16_bytes_to_f32(buf, shape)
                    codes, scale, rel, mx = quantize_block_fp8(w)
                    items.append((name, "F8_E4M3", shape, codes.tobytes()))
                    sname = name[: -len("weight")] + "weight_scale_inv"
                    items.append((sname, "F32", scale.shape, scale.tobytes()))
                    out_b = codes.nbytes + scale.nbytes
                    rw.writerow([name, layer_of(name), "fp8", "x".join(map(str, shape)), nbytes, out_b,
                                 f"{rel:.6f}", f"{mx:.6g}"])
                    names_here.append(sname)
                names_here.append(name)
        write_safetensors(out_path, items)
        rep.flush()
        weight_map.update({n: out_name for n in names_here})
        el = time.time() - t0
        print(f"[{i}/{len(by_shard)}] {out_name}  ({el/60:.1f} min elapsed)")

    rep.close()
    index = {"metadata": {"source": os.path.abspath(src), "block_size": BLOCK, "format": "fp8_e4m3fn",
                          "scale_name": "weight_scale_inv (real = fp8 * scale)",
                          "routed_experts": "not included - read from the source folder"},
             "weight_map": dict(sorted(weight_map.items()))}
    with open(os.path.join(out, "alwayson.index.json"), "w", encoding="utf-8") as f:
        json.dump(index, f, indent=1)
    print(f"\nDone in {(time.time()-t0)/60:.1f} min. Wrote alwayson.index.json and quant_report.csv")


if __name__ == "__main__":
    main()
