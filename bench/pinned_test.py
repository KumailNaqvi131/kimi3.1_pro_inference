"""
pinned_test.py - How much "pinned" (page-locked) RAM can Windows give us, and how much faster
does it move data to the GPU? Read-only for disks; allocates RAM in steps and frees it again.

Why: in the round 1 profile, ~42 GB of always-on weights plus ~26 GB of experts go from RAM to
the GPU for every token through ordinary memory, which the CPU must copy through a staging
buffer (~10 GB/s, and it competes with everything else). Pinned memory lets the GPU pull the
data itself (DMA), usually several times faster, and truly in the background.

Steps:
  1. Copy speed RAM -> GPU for 1 GB: ordinary vs pinned, and the same for 64 x 17.5 MB
     (the size of one expert).
  2. Pin memory in 4 GB steps up to --max-gb (default 48), timing each step. Stops at the first
     failure, or if Windows' free RAM would fall under 16 GB. Everything is freed at the end.

Close other large programs first. Usage (kimi-run env):
    python pinned_test.py --max-gb 48
"""

import argparse
import ctypes
import time

import torch

GB = 1 << 30


def free_ram_gb():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.ullAvailPhys / GB, m.ullTotalPhys / GB


def copy_speed(src, dst, reps=5):
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        dst.copy_(src, non_blocking=True)
    torch.cuda.synchronize()
    return src.numel() * reps / GB / (time.perf_counter() - t0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-gb", type=int, default=48)
    args = ap.parse_args()
    avail, total = free_ram_gb()
    print(f"RAM: {total:.0f} GB total, {avail:.0f} GB free;  GPU: {torch.cuda.get_device_name(0)}")

    print("\n1. RAM -> GPU copy speed")
    dst = torch.empty(GB, dtype=torch.uint8, device="cuda")
    plain = torch.empty(GB, dtype=torch.uint8)
    plain.fill_(1)
    pinned = torch.empty(GB, dtype=torch.uint8, pin_memory=True)
    pinned.fill_(1)
    print(f"   1 GB, ordinary memory: {copy_speed(plain, dst):5.1f} GB/s")
    print(f"   1 GB, pinned memory:   {copy_speed(pinned, dst):5.1f} GB/s")
    n = 17_550_000
    chunks_plain = [plain[i * n:(i + 1) * n] for i in range(61)]
    chunks_pin = [pinned[i * n:(i + 1) * n] for i in range(61)]
    for name, chunks in (("ordinary", chunks_plain), ("pinned", chunks_pin)):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for c in chunks:
            dst[:n].copy_(c, non_blocking=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        print(f"   61 expert-sized copies (17.5 MB), {name:8s}: {61 * n / GB / dt:5.1f} GB/s"
              f"  ({dt / 61 * 1000:.2f} ms each)")
    del plain, pinned, dst, chunks_plain, chunks_pin

    print(f"\n2. Pinning RAM in 4 GB steps (up to {args.max_gb} GB; stops if free RAM < 16 GB)")
    held, got = [], 0
    while got + 4 <= args.max_gb:
        avail, _ = free_ram_gb()
        if avail - 4 < 16:
            print(f"   stopping at {got} GB: only {avail:.0f} GB free RAM left")
            break
        t0 = time.perf_counter()
        try:
            held.append(torch.empty(4 * GB, dtype=torch.uint8, pin_memory=True))
        except Exception as e:
            print(f"   pinning failed after {got} GB: {type(e).__name__}: {str(e)[:120]}")
            break
        got += 4
        print(f"   {got:3d} GB pinned ok ({time.perf_counter() - t0:.1f} s), free RAM now {free_ram_gb()[0]:.0f} GB",
              flush=True)
    del held
    torch.cuda.synchronize()
    empty = getattr(torch._C, "_host_emptyCache", None)   # PyTorch keeps freed pinned memory cached
    if empty:
        empty()
    time.sleep(1)
    print(f"\nReleased; free RAM now {free_ram_gb()[0]:.0f} GB (all of it returns to Windows when the "
          f"script exits). Nothing else was changed.")


if __name__ == "__main__":
    main()
