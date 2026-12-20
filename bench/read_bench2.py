"""
read_bench2.py - Why do C: expert reads take ~13 ms in the model, not the ~8.5 ms par_read_bench.py
measured? Tests the model's real pattern: a layer's ~11 experts, all from ONE shard file. Read-only.

Tests (each on 8 layers nobody read in this script before; 11 random experts per layer):
  A. buffered (Windows file cache), file re-opened per expert   - what kimi_run.py does now: 1, 2, 4 threads
  B. buffered, file handle kept open per thread                 - is opening the file the cost?  2 threads
  C. buffered, experts spread over different shard files        - is "same file" the cost?       2 threads
  D. UNBUFFERED (FILE_FLAG_NO_BUFFERING): straight from the drive into our memory, no cache copy;
     reads are widened to 4 KB boundaries as Windows requires                                1, 2, 4, 8 threads
Plus a correctness check: one expert read both ways must give the same bytes.

Windows only (uses kernel32 through ctypes). Standard library only. Needs disk_bench.py beside it.
Usage:
    python read_bench2.py C:\\models\\K31-experts-ssd
"""

import ctypes
import ctypes.wintypes as wt
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from disk_bench import index_experts

PER_LAYER, LAYERS_PER_TEST, ALIGN = 11, 8, 4096
k32 = ctypes.WinDLL("kernel32", use_last_error=True)
k32.CreateFileW.restype = wt.HANDLE
k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD, wt.HANDLE]
k32.ReadFile.argtypes = [wt.HANDLE, ctypes.c_void_p, wt.DWORD, ctypes.POINTER(wt.DWORD), ctypes.c_void_p]
k32.SetFilePointerEx.argtypes = [wt.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wt.DWORD]
k32.CloseHandle.argtypes = [wt.HANDLE]
k32.VirtualAlloc.restype = ctypes.c_void_p
k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wt.DWORD, wt.DWORD]
INVALID = ctypes.c_void_p(-1).value
SPAN_MAX = 18 << 20


def span(ex, k):
    parts = ex[k]
    start = min(p[1] for p in parts)
    return parts[0][0], start, max(p[1] + p[2] for p in parts) - start


# ---------- readers ----------
_tls = threading.local()


def buffered_reopen(path, start, n):
    b = getattr(_tls, "buf", None) or bytearray(SPAN_MAX)
    _tls.buf = b
    mv = memoryview(b)[:n]
    with open(path, "rb", buffering=0) as f:
        f.seek(start)
        got = 0
        while got < n:
            got += f.readinto(mv[got:])
    return n


def buffered_keep(path, start, n):
    b = getattr(_tls, "buf", None) or bytearray(SPAN_MAX)
    _tls.buf = b
    files = getattr(_tls, "files", None)
    if files is None:
        files = _tls.files = {}
    f = files.get(path) or open(path, "rb", buffering=0)
    files[path] = f
    mv = memoryview(b)[:n]
    f.seek(start)
    got = 0
    while got < n:
        got += f.readinto(mv[got:])
    return n


def _ubuf():
    p = getattr(_tls, "ubuf", None)
    if p is None:
        p = k32.VirtualAlloc(None, SPAN_MAX + 2 * ALIGN, 0x3000, 0x04)   # page-aligned
        if not p:
            raise OSError("VirtualAlloc failed")
        _tls.ubuf = p
    return p


def unbuffered(path, start, n, out=None):
    handles = getattr(_tls, "handles", None)
    if handles is None:
        handles = _tls.handles = {}
    h = handles.get(path)
    if h is None:
        h = k32.CreateFileW(path, 0x80000000, 0x1, None, 3, 0x20000000, None)   # GENERIC_READ, SHARE_READ, OPEN_EXISTING, NO_BUFFERING
        if h is None or h == INVALID:
            raise OSError(f"CreateFileW failed ({ctypes.get_last_error()}) for {path}")
        handles[path] = h
    a0 = start // ALIGN * ALIGN
    a1 = (start + n + ALIGN - 1) // ALIGN * ALIGN
    buf = _ubuf()
    if not k32.SetFilePointerEx(h, a0, None, 0):
        raise OSError(f"seek failed ({ctypes.get_last_error()})")
    got = wt.DWORD(0)
    if not k32.ReadFile(h, buf, a1 - a0, ctypes.byref(got), None):
        raise OSError(f"ReadFile failed ({ctypes.get_last_error()})")
    if got.value < start + n - a0:
        raise OSError(f"short unbuffered read: {got.value} < {start + n - a0}")
    if out is not None:
        out[:] = ctypes.string_at(buf + (start - a0), n)
    return n


def close_all():
    handles = getattr(_tls, "handles", {})
    while handles:
        k32.CloseHandle(handles.popitem()[1])
    files = getattr(_tls, "files", {})
    while files:
        files.popitem()[1].close()


# ---------- test runner ----------
def run(reader, batches, threads):
    """batches: list of lists of spans (one list = one layer). Layers run one after another,
    each layer's experts in parallel - exactly like the model."""
    total, t0 = 0, time.perf_counter()
    with ThreadPoolExecutor(threads) as pool:
        for batch in batches:
            total += sum(pool.map(lambda s: reader(*s), batch))
        list(pool.map(lambda _: close_all(), range(threads)))
    dt = time.perf_counter() - t0
    n = sum(len(b) for b in batches)
    return total, dt, n


def main():
    if len(sys.argv) != 2 or os.name != "nt":
        sys.exit(__doc__)
    root = sys.argv[1]
    rng = random.Random(23)
    print("Indexing experts (headers only)...")
    ex = index_experts(root)
    layers = sorted({k[0] for k in ex})
    rng.shuffle(layers)
    print(f"  {len(ex)} experts in {len(layers)} layers")

    def take_layers():
        nonlocal layers
        chosen, layers = layers[:LAYERS_PER_TEST], layers[LAYERS_PER_TEST:]
        if len(chosen) < LAYERS_PER_TEST:
            return None
        return [[span(ex, k) for k in rng.sample([k for k in ex if k[0] == L], PER_LAYER)] for L in chosen]

    # correctness: unbuffered bytes == buffered bytes
    k = rng.choice(list(ex))
    path, start, n = span(ex, k)
    with open(path, "rb") as f:
        f.seek(start)
        ref = f.read(n)
    got = bytearray(n)
    unbuffered(path, start, n, out=got)
    close_all()
    print(f"Correctness: unbuffered read of expert {k} matches buffered read: {bytes(got) == ref}")

    tests = [("A buffered, reopen per expert", buffered_reopen, 1),
             ("A buffered, reopen per expert", buffered_reopen, 2),
             ("A buffered, reopen per expert", buffered_reopen, 4),
             ("B buffered, handle kept open", buffered_keep, 2)]
    print(f"\nPattern: {LAYERS_PER_TEST} layers one after another, {PER_LAYER} experts per layer from one file")
    for name, fn, th in tests:
        b = take_layers()
        if b is None:
            print("  (no unread layers left)"); break
        tot, dt, n = run(fn, b, th)
        print(f"  {name:32s} {th} thr: {tot/1e6/dt:7.1f} MB/s  {dt/n*1000:6.2f} ms/expert  "
              f"{dt/len(b)*1000:6.0f} ms/layer", flush=True)

    # C: same pattern, but each 'layer' takes its 11 experts from 11 different shard files
    pick = layers[:PER_LAYER]
    if len(pick) == PER_LAYER:
        layers = layers[PER_LAYER:]
        per = {L: rng.sample([k for k in ex if k[0] == L], LAYERS_PER_TEST) for L in pick}
        spread = [[span(ex, per[L][i]) for L in pick] for i in range(LAYERS_PER_TEST)]
        tot, dt, n = run(buffered_reopen, spread, 2)
        print(f"  {'C buffered, spread over files':32s} 2 thr: {tot/1e6/dt:7.1f} MB/s  {dt/n*1000:6.2f} ms/expert  "
              f"{dt/len(spread)*1000:6.0f} ms/layer", flush=True)

    for th in (1, 2, 4, 8):
        b = take_layers()
        if b is None:
            print("  (no unread layers left)"); break
        tot, dt, n = run(unbuffered, b, th)
        print(f"  {'D UNBUFFERED':32s} {th} thr: {tot/1e6/dt:7.1f} MB/s  {dt/n*1000:6.2f} ms/expert  "
              f"{dt/len(b)*1000:6.0f} ms/layer", flush=True)
    print("\nIn the model (round 2b) C: reads cost ~13 ms per expert. Nothing was written.")


if __name__ == "__main__":
    main()
