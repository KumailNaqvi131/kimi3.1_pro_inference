"""
kimi_run.py - Full Kimi K3.1 Pro text generation on one RTX 5090 (Windows), all 93 layers.

Memory plan
  * Always-on weights: FP8 folder (C:) loaded ONCE into RAM (~60 GB); the first layers'
    weights are kept resident on the GPU (--vram-resident-gb), the rest copied per use.
  * Routed experts (MXFP4, 17.55 MB each): read from disk on demand, one read per expert,
    kept in an LRU cache in RAM (--expert-cache-gb). Several expert folders can be given
    (--expert-dirs); the first folder holding an expert wins, so tiered SSD/HDD setups work.
  * KDA layers keep a fixed recurrent state + short-conv history; DSA layers keep a KV cache.
    DSA runs as exact dense attention, which equals DSA while total tokens <= 2048.

Speed-ups (round 1; all keep results bit-identical, see --no-overlap / --reference-decode for A/B runs)
  * experts are read with one readinto() straight into their final memory (no copies)
  * a layer's missing experts are read in parallel: 2 threads on the fast folder, 1 on the hard drive
  * the next layer's always-on weights are copied + decoded on a side CUDA stream while the
    current layer waits for its experts
  * faster exact decoders (MXFP4 byte lookup table, FP8 block broadcast), checked bit-for-bit
    against the originals on the GPU at every start

Round 2 (pinned RAM; same results)
  * always-on weights of the layers not resident on the GPU sit in pinned RAM (one buffer per
    layer, locked with cudaHostRegister): copies to the GPU run by DMA at ~32 GB/s instead of ~10
    (--no-pin turns this off)
  * optional: the expert cache in pinned slots (--pinned-expert-cache), so expert copies are DMA too

Round 3/4 (disk; same results)
  * reader threads keep one open handle per shard file (measured ~5% faster C: reads)
  * the pinned expert cache can be split per folder (--expert-cache-gb 30 15): hard-drive
    experts cost ~10x more to read, so they get a reserved share instead of being evicted by
    the many cheaper NVMe experts

Outputs (for the baseline-vs-optimized comparison)
  run_log.json        timings, bytes read per folder, cache hits, generated text, top-5 per step
  routing_log.jsonl   every token's 16 experts + weights per layer (expert-usage data)

Math: identical to layer_test.py (imported from it). Run `python layer_test.py --selftest` first.
Needs: torch (CUDA), transformers, tiktoken (for Moonshot's tokenizer).

Usage:
    python kimi_run.py --src D:\\models\\Kimi-K3.1-Pro --fp8 C:\\models\\K31-alwayson-fp8 ^
                       --expert-dirs D:\\models\\Kimi-K3.1-Pro --prompt "The capital of France is" --max-new-tokens 3

Profiling (per-phase timings in run_log.json + a summary table at the end):
    add  --profile --out-dir logs\\profile
"""

import argparse
import collections
import contextlib
import json
import os
import re
import struct
import threading
from concurrent.futures import ThreadPoolExecutor
import sys
import time

import torch
import torch.nn.functional as F

from layer_test import (BF16, DT, E2M1, PREFIX, attn_res, dequant_fp8, dequant_mxfp4, lin, mlp, rmsnorm, route, situ)

DEV = "cuda"


# ============================== optional per-phase profiler (--profile) ==============================
class Profiler:
    """Adds up wall time per named phase. With --profile, every phase boundary waits for the GPU
    (torch.cuda.synchronize) so GPU work is charged to the phase that launched it. Without it,
    every timer is a no-op. Phases never nest, so the parts add up to the step total."""

    def __init__(self):
        self.on = False
        self.main = threading.get_ident()
        self.t = collections.defaultdict(float)
        self.n = collections.Counter()
        self._null = contextlib.nullcontext()

    def __call__(self, name):
        # background threads (prefetch, disk readers) are never timed: their work is meant to
        # overlap, and the main thread's waits for it are timed instead
        return _Span(self, name) if self.on and threading.get_ident() == self.main else self._null

    def take(self):
        out = {k: round(v, 4) for k, v in sorted(self.t.items(), key=lambda kv: -kv[1])}
        counts = dict(self.n)
        self.t.clear()
        self.n.clear()
        return out, counts


class _Span:
    __slots__ = ("p", "name", "t0")

    def __init__(self, p, name):
        self.p, self.name = p, name

    def __enter__(self):
        torch.cuda.current_stream().synchronize()   # main stream only: never waits for prefetch work
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        torch.cuda.current_stream().synchronize()
        self.p.t[self.name] += time.perf_counter() - self.t0
        self.p.n[self.name] += 1
        return False


PROF = Profiler()
EXP_RE = re.compile(r"layers\.(\d+)\.block_sparse_moe\.experts\.(\d+)\.(w[123]\.weight_(?:packed|scale))$")


def read_header(path):
    with open(path, "rb") as f:
        (hlen,) = struct.unpack("<Q", f.read(8))
        hdr = json.loads(f.read(hlen))
    hdr.pop("__metadata__", None)
    return hdr, 8 + hlen


# ============================== pinned (page-locked) RAM ==============================
# Measured on this machine (pinned_test.py): RAM -> GPU 31.9 GB/s pinned vs 10.0 GB/s ordinary,
# 48 GB pinned without trouble. PyTorch's own pinned allocator rounds every block up to a power
# of two (a 17.5 MB expert would take 32 MB), so we allocate ordinary buffers of exactly the size
# needed and lock them in place with cudaHostRegister instead.
def pin_in_place(buf):
    """Lock an existing CPU uint8 buffer in RAM for fast GPU copies. True if it worked."""
    try:
        rc = torch.cuda.cudart().cudaHostRegister(buf.data_ptr(), buf.numel(), 0)
        return int(getattr(rc, "value", rc)) == 0 and buf.is_pinned()
    except Exception:
        return False


def pack_pinned(tensors):
    """Copy a list of CPU tensors into ONE buffer (256-byte aligned) that is then pinned.
    Returns (views in the same order, buffer, pinned?). The values are byte-for-byte the same."""
    offs, total = [], 0
    for t in tensors:
        offs.append(total)
        total += (t.numel() * t.element_size() + 255) // 256 * 256
    buf = torch.empty(max(total, 1), dtype=torch.uint8)
    views = []
    for t, o in zip(tensors, offs):
        nb = t.numel() * t.element_size()
        dst = buf[o:o + nb]
        dst.copy_(t.contiguous().reshape(-1).view(torch.uint8))
        views.append(dst.view(t.dtype).reshape(t.shape))
    return views, buf, pin_in_place(buf)


# ============================== faster weight decoding (exact) ==============================
# Same numbers as layer_test.dequant_mxfp4 / dequant_fp8, bit for bit, with fewer GPU passes:
#  * MXFP4: one table lookup per byte gives both 4-bit values in BF16 (the reference builds int64
#    codes, a sign mask and float32 temporaries, and copies its table to the GPU on every call).
#    value x 2**(s-127) is exact in BF16, so multiplying in BF16 equals the reference's
#    float32 product rounded to BF16.
#  * FP8: the 128x128 block scale is broadcast with a reshape instead of materialising a full
#    float32 scale matrix; the float32 products are the same, rounded once to BF16.
# check_fast_decoders() proves equality on this GPU at startup; on any mismatch the run falls
# back to the reference functions.
_MXFP4_LUT = {}
FAST_DECODE = True


def _mxfp4_lut(device):
    lut = _MXFP4_LUT.get(device)
    if lut is None:
        b = torch.arange(256)

        def val(c):
            mag = E2M1[c & 7]
            return torch.where((c & 8).bool(), -mag, mag)

        lut = torch.stack((val(b & 15), val(b >> 4)), dim=-1).to(device=device, dtype=BF16)   # [256, 2]
        _MXFP4_LUT[device] = lut
    return lut


def dequant_mxfp4_fast(packed, scale):
    R = packed.shape[0]
    vals = torch.index_select(_mxfp4_lut(packed.device), 0, packed.reshape(-1).int())    # [R*C/2, 2]
    s = torch.exp2(scale.float() - 127.0).to(BF16)                                        # [R, C/32]
    return (vals.view(R, -1, 32) * s[..., None]).view(R, -1)


def dequant_fp8_fast(w8, scale_inv):
    R, C = w8.shape
    if R % 128 or C % 128:
        return dequant_fp8(w8, scale_inv)
    s = scale_inv.float()[: R // 128, : C // 128]
    return (w8.float().view(R // 128, 128, C // 128, 128) * s[:, None, :, None]).view(R, C).to(BF16)


def decode_mxfp4(packed, scale):
    return dequant_mxfp4_fast(packed, scale) if FAST_DECODE else dequant_mxfp4(packed, scale)


def decode_fp8(w8, scale_inv):
    return dequant_fp8_fast(w8, scale_inv) if FAST_DECODE else dequant_fp8(w8, scale_inv)


def check_fast_decoders():
    """Bit-exact comparison with the reference decoders on this GPU. Returns a list of problems."""
    g = torch.Generator().manual_seed(0)
    problems = []
    # every byte value, every non-NaN E8M0 scale (0..254)
    packed = torch.arange(256, dtype=torch.uint8).repeat(255, 4)                  # [255, 1024] -> 2048 cols
    scale = torch.arange(255, dtype=torch.uint8)[:, None].repeat(1, 64)           # [255, 64]
    packed, scale = packed.to(DEV), scale.to(DEV)
    a, b = dequant_mxfp4(packed, scale), dequant_mxfp4_fast(packed, scale)
    if a.shape != b.shape or not torch.equal(a.view(torch.int16), b.view(torch.int16)):
        bad = (a.view(torch.int16) != b.view(torch.int16)).any(1).nonzero().flatten().tolist()
        problems.append(f"MXFP4 differs for scale bytes {bad[:10]}{'...' if len(bad) > 10 else ''}")
    for R, C in ((256, 384), (384, 7168), (200, 300)):
        w8 = (torch.randn(R, C, generator=g) * 50).clamp(-440, 440).to(torch.float8_e4m3fn).to(DEV)
        si = (torch.rand((R + 127) // 128, (C + 127) // 128, generator=g) * 0.01 + 1e-4).to(DEV)
        a, b = dequant_fp8(w8, si), dequant_fp8_fast(w8, si)
        if not torch.equal(a.view(torch.int16), b.view(torch.int16)):
            problems.append(f"FP8 differs for shape {R}x{C}")
    return problems


def bytes_to_tensor(buf, dtype, shape):
    return torch.frombuffer(bytearray(buf), dtype=torch.uint8).view(DT[dtype]).reshape(shape)


# ============================== always-on weights (RAM / VRAM) ==============================
class AlwaysOn:
    def __init__(self, fp8_dir, vram_resident_gb, n_layers, pin=True):
        t0 = time.time()
        self.layers = collections.defaultdict(dict)   # L -> name -> (tensor, scale_or_None)
        self.globals = {}
        raw = {}
        for fn in sorted(f for f in os.listdir(fp8_dir) if f.endswith(".safetensors")):
            path = os.path.join(fp8_dir, fn)
            hdr, base = read_header(path)
            with open(path, "rb") as f:
                for name, info in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
                    s, e = info["data_offsets"]
                    f.seek(base + s)
                    raw[name] = bytes_to_tensor(f.read(e - s), info["dtype"], info["shape"])
        for name, t in raw.items():
            if name.endswith("weight_scale_inv"):
                continue
            scale = raw.get(name[:-len("weight")] + "weight_scale_inv") if name.endswith("weight") else None
            m = re.match(re.escape(PREFIX) + r"(\d+)\.(.*)$", name)
            if m:
                self.layers[int(m.group(1))][name] = (t, scale)
            else:
                self.globals[name] = t
        del raw
        self.load_seconds = time.time() - t0
        # keep the first layers resident on the GPU (FP8 stays FP8, ~half the bytes of BF16)
        budget, used, self.resident = vram_resident_gb * 1e9, 0, []
        for L in range(n_layers):
            size = sum(t.numel() * t.element_size() + (s.numel() * 4 if s is not None else 0)
                       for t, s in self.layers[L].values())
            if used + size > budget:
                break
            self.layers[L] = {n: (t.to(DEV), None if s is None else s.to(DEV)) for n, (t, s) in self.layers[L].items()}
            used += size
            self.resident.append(L)
        self.resident_gb = used / 1e9
        # layers that stay in RAM: one pinned buffer per layer, so the copy to the GPU runs by DMA
        # (~3x faster, and in the background without the CPU copying through a staging buffer)
        self.pinned_gb, self.pin_failed, self._bufs = 0.0, 0, []
        if pin:
            t1 = time.time()
            for L in range(n_layers):
                if L in self.resident or not self.layers[L]:
                    continue
                names = list(self.layers[L])
                flat = []
                for n in names:
                    t, sc = self.layers[L][n]
                    flat.append(t)
                    if sc is not None:
                        flat.append(sc)
                views, buf, ok = pack_pinned(flat)
                it = iter(views)
                self.layers[L] = {n: (next(it), None if self.layers[L][n][1] is None else next(it)) for n in names}
                self._bufs.append(buf)
                if ok:
                    self.pinned_gb += buf.numel() / 1e9
                else:
                    self.pin_failed += 1
            self.pin_seconds = time.time() - t1

    def layer(self, L):
        out = {}
        for n, (t, s) in self.layers[L].items():
            with PROF("alwayson_to_gpu"):
                t = t.to(DEV, non_blocking=True)
                s = None if s is None else s.to(DEV, non_blocking=True)
            if t.dtype == torch.float8_e4m3fn:
                with PROF("alwayson_fp8_decode"):
                    out[n] = decode_fp8(t, s)
            else:
                out[n] = t
        return out


class LayerPrefetcher:
    """Prepares the always-on weights of the NEXT layer (copy to GPU + FP8 decode) on a separate
    CUDA stream in a background thread, while the main thread works on the current layer
    (mostly waiting for expert reads). The layer order is fixed, so this needs no guessing.
    Disabled with --no-overlap (then layers are prepared on demand, as before)."""

    def __init__(self, always, n_layers, enabled):
        self.A, self.n, self.enabled = always, n_layers, enabled
        self.pending = {}
        if enabled:
            self.stream = torch.cuda.Stream()
            self.pool = ThreadPoolExecutor(1, thread_name_prefix="prefetch")

    def _load(self, L):
        with torch.no_grad(), torch.cuda.stream(self.stream):     # grad mode is per thread
            w = self.A.layer(L)
            ev = torch.cuda.Event()
            ev.record(self.stream)
        return w, ev

    def request(self, L):
        if self.enabled and 0 <= L < self.n and L not in self.pending:
            self.pending[L] = self.pool.submit(self._load, L)

    def get(self, L):
        if not self.enabled:
            return self.A.layer(L)
        self.request(L)
        with PROF("alwayson_wait"):
            w, ev = self.pending.pop(L).result()
            main = torch.cuda.current_stream()
            main.wait_event(ev)
            for t in w.values():          # tensors made on the side stream, used on the main one
                if t.is_cuda:
                    t.record_stream(main)
        return w


# ============================== routed experts (disk + RAM cache) ==============================
class SlotPool:
    """Fixed RAM slots for the expert cache, each big enough for one expert, carved out of
    ~1 GB buffers that are pinned in place (no power-of-two waste). Used with --pinned-expert-cache."""

    def __init__(self, slot_bytes, n_slots):
        self.S = (slot_bytes + 4095) // 4096 * 4096
        self.free, self._slabs, self.pinned_gb, self.unpinned = [], [], 0.0, 0
        per = max(1, (1 << 30) // self.S)
        left = n_slots
        while left > 0:
            k = min(per, left)
            slab = torch.empty(k * self.S, dtype=torch.uint8)
            if pin_in_place(slab):
                self.pinned_gb += slab.numel() / 1e9
            else:
                self.unpinned += 1
            self._slabs.append(slab)
            self.free += [slab[i * self.S:(i + 1) * self.S] for i in range(k)]
            left -= k
        self.n = n_slots


class ExpertStore:
    """Routed experts: disk -> RAM (LRU cache) -> GPU.
    Each expert is read with ONE readinto() straight into the memory the tensors will use (no
    copies). A layer's missing experts are read together: several threads for a fast folder
    (NVMe, default 2), one thread for a slow one (a hard drive loses speed when it serves two
    readers at once)."""

    def __init__(self, dirs, cache_gb, read_threads, pinned_cache=False):
        self.loc = {}                                  # (L, e) -> (path, start, end, {part: (rel, n, dtype, shape)})
        self.root_of = {}
        for d in dirs:
            for fn in sorted(f for f in os.listdir(d) if f.endswith(".safetensors")):
                path = os.path.join(d, fn)
                hdr, base = read_header(path)
                found = collections.defaultdict(dict)
                for name, info in hdr.items():
                    m = EXP_RE.search(name)
                    if m:
                        s, e = info["data_offsets"]
                        found[(int(m.group(1)), int(m.group(2)))][m.group(3)] = (base + s, e - s, info["dtype"], info["shape"])
                for key, parts in found.items():
                    if key in self.loc or len(parts) != 6:
                        continue
                    start = min(p[0] for p in parts.values())
                    end = max(p[0] + p[1] for p in parts.values())
                    self.loc[key] = (path, start, end, {k: (o - start, n, dt, sh) for k, (o, n, dt, sh) in parts.items()})
                    self.root_of[key] = d
        self.cache = collections.OrderedDict()           # key -> (tensors, nbytes)
        cache_gb = list(cache_gb) if isinstance(cache_gb, (list, tuple)) else [cache_gb]
        self.cache_bytes, self.cache_limit = 0, sum(cache_gb) * 1e9
        self.hits = self.misses = 0
        self.bytes_by_dir = collections.Counter()
        self.read_seconds = 0.0
        self._lock = threading.Lock()
        self._tls = threading.local()
        self.read_label = {d: "expert_read_" + (os.path.splitdrive(os.path.abspath(d))[0].rstrip(":") or str(i))
                           for i, d in enumerate(dirs)}
        # pinned slot pools: one shared pool (one --expert-cache-gb value), or one pool per expert
        # folder (one value per folder), so slow-drive experts keep their own share of the cache
        self.pool = None
        self.pool_of = {}
        if pinned_cache:
            span = max(end - start for _, start, end, _ in self.loc.values())
            if len(cache_gb) == 1:
                shared = SlotPool(span, int(cache_gb[0] * 1e9 // span))
                self.pool_of = {d: shared for d in dirs}
                self.pools_list = [shared]
            else:
                gbs = cache_gb + [0] * len(dirs)
                self.pool_of = {d: SlotPool(span, max(1, int(gbs[i] * 1e9 // span))) for i, d in enumerate(dirs)}
                self.pools_list = list(dict.fromkeys(self.pool_of.values()))
            self.pool = self.pools_list[0]
        threads = list(read_threads) + [1] * len(dirs)
        self.pools = {d: ThreadPoolExecutor(max(1, threads[i]), thread_name_prefix=f"read{i}")
                      for i, d in enumerate(dirs)}
        self.threads = {d: max(1, threads[i]) for i, d in enumerate(dirs)}

    def order(self, keys):
        return sorted(keys, key=lambda k: (self.loc[k][0], self.loc[k][1]))

    def _read(self, key, slot=None):
        """Runs in a reader thread: one expert, one read, no copies (into a pinned slot if given)."""
        path, start, end, parts = self.loc[key]
        n = end - start
        t0 = time.perf_counter()
        base = torch.empty(n, dtype=torch.uint8) if slot is None else slot[:n]
        mv = memoryview(base.numpy()).cast("B")
        files = getattr(self._tls, "files", None)        # one open handle per file per reader thread
        if files is None:
            files = self._tls.files = {}
        f = files.get(path)
        if f is None:
            f = files[path] = open(path, "rb", buffering=0)
        f.seek(start)
        got = 0
        while got < n:
            r = f.readinto(mv[got:])
            if not r:
                raise IOError(f"short read: {path} at {start + got}")
            got += r
        tensors = {}
        for k, (r, nb, dt, sh) in parts.items():
            v = base[r:r + nb]
            tensors[k] = v.reshape(sh) if DT[dt] == torch.uint8 else v.clone().view(DT[dt]).reshape(sh)
        with self._lock:
            self.read_seconds += time.perf_counter() - t0
            self.bytes_by_dir[self.root_of[key]] += n
        return tensors, n

    def _fetch_pool(self, keys):
        """fetch() for the pinned slot pool: the cache holds exactly pool.n experts."""
        out, miss, want = {}, [], set(keys)
        for k in keys:
            hit = self.cache.get(k)
            if hit is not None:
                self.cache.move_to_end(k)
                self.hits += 1
                out[k] = hit[0]
            else:
                miss.append(k)
        if not miss:
            return out
        self.misses += len(miss)
        need = collections.Counter(id(self.pool_of[self.root_of[k]]) for k in miss)
        synced = False
        for pool in self.pools_list:
            n_need = need.get(id(pool), 0)
            if len(pool.free) >= n_need:
                continue
            if not synced:     # slots being reused may still feed a GPU copy queued on this stream
                torch.cuda.current_stream().synchronize()
                synced = True
            for k in list(self.cache):                    # least recently used first, this pool only
                if len(pool.free) >= n_need:
                    break
                if k not in want and self.cache[k][2] is pool:
                    _, slot, _ = self.cache.pop(k)
                    pool.free.append(slot)
            if len(pool.free) < n_need:
                raise RuntimeError(f"expert cache too small: one layer needs {n_need} new experts, "
                                   f"its pool has {pool.n} slots; raise --expert-cache-gb")
        slots = [self.pool_of[self.root_of[k]].free.pop() for k in miss]
        futs = [(k, sl, self.pools[self.root_of[k]].submit(self._read, k, sl)) for k, sl in zip(miss, slots)]
        with PROF(self.read_label[self.root_of[miss[0]]]):
            got = [(k, sl, f.result()) for k, sl, f in futs]
        for k, sl, (tensors, n) in got:
            out[k] = tensors
            self.cache[k] = (tensors, sl, self.pool_of[self.root_of[k]])
        return out

    def fetch(self, keys):
        """All experts a layer needs: cache hits first, then the misses read in parallel."""
        if self.pool is not None:
            return self._fetch_pool(keys)
        out, miss = {}, []
        for k in keys:
            hit = self.cache.get(k)
            if hit is not None:
                self.cache.move_to_end(k)
                self.hits += 1
                out[k] = hit[0]
            else:
                miss.append(k)
        if miss:
            self.misses += len(miss)
            futs = [(k, self.pools[self.root_of[k]].submit(self._read, k)) for k in miss]
            with PROF(self.read_label[self.root_of[miss[0]]]):
                got = [(k, f.result()) for k, f in futs]
            for k, (tensors, n) in got:
                out[k] = tensors
                while self.cache and self.cache_bytes + n > self.cache_limit:
                    _, (_, old_n) = self.cache.popitem(last=False)
                    self.cache_bytes -= old_n
                if n <= self.cache_limit:
                    self.cache[k] = (tensors, n)
                    self.cache_bytes += n
        return out

    def to_gpu(self, tensors):
        with PROF("expert_to_gpu"):
            g = {k: v.to(DEV, non_blocking=True) for k, v in tensors.items()}   # async when pinned
        with PROF("expert_4bit_decode"):
            return {w: decode_mxfp4(g[w + ".weight_packed"], g[w + ".weight_scale"]) for w in ("w1", "w2", "w3")}


# ============================== attention with caches ==============================
def kda_layer(x, w, p, cfg, cache):
    """KDA for T new tokens, continuing from cache (conv history + recurrent state)."""
    H, D, Kc = cfg["kda_heads"], cfg["kda_head_dim"], 4
    T = x.shape[0]

    def conv(name, proj):
        y = lin(x, w[p + proj + ".weight"])
        hist = cache.get(name)
        if hist is None:
            hist = y.new_zeros(Kc - 1, y.shape[1])
        xin = torch.cat([hist, y], dim=0)
        cache[name] = xin[-(Kc - 1):].clone()
        out = F.conv1d(xin.float().t().unsqueeze(0), w[p + name + "_conv1d.weight"].float(), groups=y.shape[1])
        return F.silu(out).squeeze(0).t().to(BF16)

    q = conv("q", "q_proj").view(T, H, D)
    k = conv("k", "k_proj").view(T, H, D)
    v = conv("v", "v_proj").view(T, H, D)
    g = lin(lin(x, w[p + "f_a_proj.weight"]), w[p + "f_b_proj.weight"]).view(T, H, D)
    g = g.float() + w[p + "dt_bias"].float().view(H, D)
    g = cfg["gate_lower_bound"] * torch.sigmoid(w[p + "A_log"].float()[:H].exp().view(H, 1) * g)
    beta = torch.sigmoid(lin(x, w[p + "b_proj.weight"]).float())
    q = q.float() / torch.sqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
    k = k.float() / torch.sqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    vf = v.float()
    S = cache.get("S")
    if S is None:
        S = q.new_zeros(H, D, D)
    o = torch.empty_like(vf)
    for i in range(T):                                      # FLA naive_recurrent_kda
        S = S * g[i].exp()[..., None]
        S = S + torch.einsum("hk,hv->hkv", beta[i][:, None] * k[i], vf[i] - (k[i][..., None] * S).sum(-2))
        o[i] = torch.einsum("hk,hkv->hv", q[i], S)
    cache["S"] = S
    o = o.to(BF16).float()
    gate = lin(x, w[p + "g_proj.weight"]).view(T, H, D).float()
    o = o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + cfg["eps"]) * w[p + "o_norm.weight"].float()
    o = (o * torch.sigmoid(gate)).to(BF16).reshape(T, H * D)
    return lin(o, w[p + "o_proj.weight"])


def mla_layer(x, w, p, cfg, cache):
    T, H = x.shape[0], cfg["heads"]
    nope, rope, vd, kvr = cfg["qk_nope"], cfg["qk_rope"], cfg["v_dim"], cfg["kv_lora"]
    qa = rmsnorm(lin(x, w[p + "q_a_proj.weight"]), w[p + "q_a_layernorm.weight"], 1e-6)
    q = lin(qa, w[p + "q_b_proj.weight"]).view(T, H, nope + rope)
    k_lat, k_rot = lin(x, w[p + "kv_a_proj_with_mqa.weight"]).split([kvr, rope], dim=-1)
    kv = lin(rmsnorm(k_lat, w[p + "kv_a_layernorm.weight"], 1e-6), w[p + "kv_b_proj.weight"]).view(T, H, nope + vd)
    k_nope, v = kv.split([nope, vd], dim=-1)
    k = torch.cat([k_nope, k_rot[:, None, :].expand(T, H, rope)], dim=-1)
    first = "k" not in cache
    cache["k"] = k if first else torch.cat([cache["k"], k], dim=0)
    cache["v"] = v if first else torch.cat([cache["v"], v], dim=0)
    assert first or T == 1, "after the prompt, tokens are processed one at a time"
    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], cache["k"].transpose(0, 1)[None],
                                       cache["v"].transpose(0, 1)[None], is_causal=first,
                                       scale=(nope + rope) ** -0.5)
    o = o[0].transpose(0, 1).reshape(T, H * vd)
    o = o * lin(x, w[p + "g_proj.weight"]).sigmoid()
    return lin(o, w[p + "o_proj.weight"])


# ============================== speculative-prefetch measurement (log only) ==============================
class SpecLogger:
    """Measures how well the hard-drive layers' experts can be predicted EARLY, without changing
    anything: at each source layer s, the routers of the target layers t > s (84..92 by default)
    are applied to the current hidden state, and the top-32 experts each would pick are written
    to spec_log.jsonl. The real choices are in routing_log.jsonl; spec_analyze.py compares them.

    Three ways to build the router input for target t from what is known at layer s:
      own_moe_input   layer s's own MoE input (already normalised)
      stream_tnorm    the running hidden state, normalised with t's post-attention norm
      attnres_tnorm   t's depth-attention (AttnRes) mix of the hidden state + block snapshots,
                      then t's norm - the closest copy of what layer t will actually see
    """

    def __init__(self, always, cfg, path, targets, sources, k=32):
        self.targets, self.sources, self.k = list(targets), set(sources), k
        self.f = open(path, "w", encoding="utf-8")
        self.w = {}
        for t in self.targets:
            p = f"{PREFIX}{t}."
            names = [p + "block_sparse_moe.gate.weight", p + "block_sparse_moe.gate.e_score_correction_bias",
                     p + "post_attention_layernorm.weight", p + "mlp_res_proj.weight", p + "mlp_res_norm.weight"]
            d = {}
            for n in names:
                ten, sc = always.layers[t][n]
                ten = ten.to(DEV)
                d[n] = decode_fp8(ten, sc.to(DEV)) if ten.dtype == torch.float8_e4m3fn else ten
            self.w[t] = d

    def log(self, L, m_in, hidden, block, pos0, cfg):
        if L not in self.sources:
            return
        T = hidden.shape[0]
        for t in self.targets:
            if t <= L:
                continue
            p, w = f"{PREFIX}{t}.", self.w[t]
            mp = p + "block_sparse_moe."
            norm = w[p + "post_attention_layernorm.weight"]
            preds = {"stream_tnorm": rmsnorm(hidden, norm, cfg["eps"])}
            if m_in is not None:
                preds["own_moe_input"] = m_in
            h2 = attn_res(hidden, block, w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            preds["attnres_tnorm"] = rmsnorm(h2, norm, cfg["eps"])
            for name, x in preds.items():
                choice = (x.float() @ w[mp + "gate.weight"].float().t()).sigmoid() \
                         + w[mp + "gate.e_score_correction_bias"].float()[None]
                top = torch.topk(choice, self.k, dim=-1).indices.cpu().tolist()     # best first
                for i in range(T):
                    self.f.write(json.dumps({"pos": pos0 + i, "src": L, "tgt": t, "pred": name,
                                             "top": top[i]}) + "\n")

    def close(self):
        self.f.close()


# ============================== one forward pass ==============================
def forward(ids, model, caches, step_log, routing_out, pos0):
    cfg, A, X, PF = model["cfg"], model["always"], model["experts"], model["prefetch"]
    SPEC = model.get("spec")
    with PROF("embed"):
        emb = A.globals["language_model.model.embed_tokens.weight"][torch.tensor(ids)].to(DEV)
    T, Dm = emb.shape
    hidden, block = emb, emb.new_zeros(T, 0, Dm)
    for L in range(cfg["n_layers"]):
        t0, b0, h0, m0 = time.time(), sum(X.bytes_by_dir.values()), X.hits, X.misses
        w, p = PF.get(L), f"{PREFIX}{L}."
        PF.request(L + 1 if L + 1 < cfg["n_layers"] else 0)     # next layer (or layer 0 of the next token)
        prefix = hidden
        with PROF("residual_norm"):
            h = attn_res(prefix, block, w[p + "self_attention_res_proj.weight"], w[p + "self_attention_res_norm.weight"],
                         cfg["eps"]) if block.shape[1] > 0 else prefix
            if L % cfg["block"] == 0:
                block = torch.cat([block, prefix[:, None]], dim=1)
                prefix = None
            a_in = rmsnorm(h, w[p + "input_layernorm.weight"], cfg["eps"])
        layer_fn = kda_layer if L in cfg["kda"] else mla_layer
        with PROF("attention_kda" if L in cfg["kda"] else "attention_dsa"):
            a = layer_fn(a_in, w, p + "self_attn.", cfg, caches[L])
        with PROF("residual_norm"):
            prefix = a if prefix is None else prefix + a
            h2 = attn_res(prefix, block, w[p + "mlp_res_proj.weight"], w[p + "mlp_res_norm.weight"], cfg["eps"])
            m_in = rmsnorm(h2, w[p + "post_attention_layernorm.weight"], cfg["eps"])
        if L < cfg["dense"]:
            with PROF("dense_mlp"):
                m_out = mlp(m_in, w, p + "mlp.", cfg)
            n_exp = 0
        else:
            mp = p + "block_sparse_moe."
            with PROF("router"):
                idx, wts = route(m_in, w, mp, cfg)
                lat = lin(m_in, w[mp + "routed_expert_down_proj.weight"])
                acc = torch.zeros(T, lat.shape[1], device=DEV, dtype=torch.float32)
                needed = X.order({(L, int(e)) for e in idx.unique().tolist()})
            fetched = X.fetch(needed)
            for key in needed:
                ew = X.to_gpu(fetched[key])
                with PROF("expert_matmul"):
                    tok, slot = (idx == key[1]).nonzero(as_tuple=True)
                    xe = lat[tok]
                    ye = lin(situ(lin(xe, ew["w1"]), lin(xe, ew["w3"]), cfg["beta"], cfg["lin_beta"]), ew["w2"])
                    acc.index_add_(0, tok, ye.float() * wts[tok, slot][:, None])
                del ew
            del fetched
            with PROF("shared_expert_and_up"):
                y = rmsnorm(acc.to(BF16), w[mp + "routed_expert_norm.weight"], cfg["eps"])
                m_out = lin(y, w[mp + "routed_expert_up_proj.weight"]) + mlp(m_in, w, mp + "shared_experts.", cfg)
            n_exp = len(needed)
            with PROF("routing_log"):
                ic, wc = idx.cpu().tolist(), wts.cpu().tolist()
                for t in range(T):
                    routing_out.write(json.dumps({"pos": pos0 + t, "layer": L, "experts": ic[t],
                                                  "weights": [round(v, 5) for v in wc[t]]}) + "\n")
        hidden = prefix + m_out
        if SPEC is not None:
            with PROF("spec_log"):
                SPEC.log(L, m_in if L >= cfg["dense"] else None, hidden, block, pos0, cfg)
        del w
        with PROF("finite_check"):
            if not torch.isfinite(hidden).all():
                raise RuntimeError(f"non-finite values after layer {L}")
        step_log.append(dict(layer=L, seconds=round(time.time() - t0, 3), experts=n_exp,
                             mb_read=round((sum(X.bytes_by_dir.values()) - b0) / 1e6, 1),
                             hits=X.hits - h0, misses=X.misses - m0))
    G = A.globals
    with PROF("lm_head"):
        return _head(hidden, block, G, model, cfg)


def _head(hidden, block, G, model, cfg):
    out = attn_res(hidden, block, G["language_model.model.output_attn_res_proj.weight"].to(DEV),
                   G["language_model.model.output_attn_res_norm.weight"].to(DEV), cfg["eps"])
    out = rmsnorm(out[-1:], G["language_model.model.norm.weight"].to(DEV), cfg["eps"])
    return (out @ model["lm_head"].t()).float()[0]


# ============================== model config ==============================
def load_cfg(src):
    """The numbers the forward pass needs, from the model's config.json."""
    tc = json.load(open(os.path.join(src, "config.json"), encoding="utf-8"))
    tc = tc.get("text_config", tc)
    la = tc["linear_attn_config"]
    return dict(eps=tc["rms_norm_eps"], heads=tc["num_attention_heads"], qk_nope=tc["qk_nope_head_dim"],
                qk_rope=tc["qk_rope_head_dim"], v_dim=tc["v_head_dim"], kv_lora=tc["kv_lora_rank"],
                kda_heads=la["num_heads"], kda_head_dim=la["head_dim"], gate_lower_bound=la["gate_lower_bound"],
                beta=tc["activation_situ_beta"], lin_beta=tc["activation_situ_linear_beta"],
                topk=tc["num_experts_per_token"], routed_scale=tc["routed_scaling_factor"],
                block=tc["attn_res_block_size"], dense=tc["first_k_dense_replace"],
                n_layers=tc["num_hidden_layers"], kda={i - 1 for i in la["kda_layers"]},
                max_tokens=tc["dsa_config"]["index_topk"])


# ============================== profile summary ==============================
def print_profile_summary(steps):
    """Average seconds per phase over the generated tokens (the prompt step is shown separately)."""
    toks = [s for s in steps if s["kind"] == "token"]
    names = sorted({k for s in steps for k in s.get("profile", {})})
    avg = {k: sum(s["profile"].get(k, 0) for s in toks) / len(toks) for k in names}
    total = sum(s["seconds"] for s in toks) / len(toks)
    pr = steps[0].get("profile", {})
    print(f"\nPROFILE  (prompt step: {steps[0]['seconds']:.1f} s;  generated tokens: {total:.1f} s average)")
    print(f"  {'phase':24s} {'prompt s':>9s} {'token s':>9s} {'token %':>8s}")
    for k in sorted(names, key=lambda k: -avg[k]):
        print(f"  {k:24s} {pr.get(k, 0):9.2f} {avg[k]:9.2f} {100 * avg[k] / total:7.1f}%")


# ============================== main ==============================
def main():
    # Windows writes redirected output as cp1252, which cannot hold many tokens (e.g. Chinese);
    # use UTF-8 so printing a token can never crash a run.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except AttributeError:
            pass
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="original model folder (config + tokenizer)")
    ap.add_argument("--fp8", required=True, help="FP8 always-on folder")
    ap.add_argument("--expert-dirs", nargs="+", required=True, help="folders holding expert shards, fastest first")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--max-new-tokens", type=int, default=3)
    ap.add_argument("--vram-resident-gb", type=float, default=18)
    ap.add_argument("--expert-cache-gb", type=float, nargs="+", default=[30],
                    help="RAM for the expert cache. One value: one cache for all folders. With "
                         "--pinned-expert-cache, one value per --expert-dirs folder gives each its own "
                         "share (e.g. 30 15: 30 GB for C:, 15 GB reserved for the hard drive's experts)")
    ap.add_argument("--tag", default="baseline", help="label stored in run_log.json")
    ap.add_argument("--profile", action="store_true",
                    help="time every phase (disk, copies, GPU transfer, decode, matmul...); adds GPU syncs, "
                         "so steps can be slightly slower; results are unchanged")
    ap.add_argument("--out-dir", default=".", help="folder for run_log.json and routing_log.jsonl")
    ap.add_argument("--read-threads", type=int, nargs="+", default=[2, 1],
                    help="reader threads per --expert-dirs folder, in the same order (default: 2 for the "
                         "first/fast folder, 1 for the next; measured best on this machine)")
    ap.add_argument("--no-overlap", action="store_true",
                    help="no background preparation of the next layer (for A/B checks); "
                         "reader threads are set separately with --read-threads")
    ap.add_argument("--no-pin", action="store_true",
                    help="keep the always-on weights in ordinary RAM (as in round 1)")
    ap.add_argument("--pinned-expert-cache", action="store_true",
                    help="hold the expert cache in pinned RAM slots (adds --expert-cache-gb of pinned RAM)")
    ap.add_argument("--log-spec-prefetch", action="store_true",
                    help="measurement only: record early guesses of the hard-drive layers' experts "
                         "(spec_log.jsonl) for spec_analyze.py; generation is unchanged")
    ap.add_argument("--spec-targets", type=int, nargs="+", default=list(range(84, 93)),
                    help="layers whose experts are guessed (default 84..92, the hard-drive tier)")
    ap.add_argument("--spec-sources", type=int, nargs="+", default=[40, 60, 70, 76, 80, 82, 83],
                    help="layers at which guesses are made (each target's previous layer is added)")
    ap.add_argument("--reference-decode", action="store_true",
                    help="use the original (slower) decoders from layer_test.py")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    PROF.on = args.profile
    global FAST_DECODE
    FAST_DECODE = not args.reference_decode
    if FAST_DECODE:
        problems = check_fast_decoders()
        if problems:
            FAST_DECODE = False
            print("WARNING: fast decoders differ from the reference on this GPU; using the reference ones:")
            for pr in problems:
                print("  " + pr)
        else:
            print("fast decoders: bit-exact with the reference (checked on this GPU)")
    os.makedirs(args.out_dir, exist_ok=True)
    run_log_path = os.path.join(args.out_dir, "run_log.json")
    routing_path = os.path.join(args.out_dir, "routing_log.jsonl")

    cfg = load_cfg(args.src)

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    ids = tok.encode(args.prompt)
    print(f"prompt token ids ({len(ids)}): {ids}")
    assert len(ids) + args.max_new_tokens <= cfg["max_tokens"]

    print("Loading FP8 always-on weights into RAM...")
    always = AlwaysOn(args.fp8, args.vram_resident_gb, cfg["n_layers"], pin=not args.no_pin)
    print(f"  loaded in {always.load_seconds:.0f} s; layers resident on GPU: "
          f"{always.resident[0] if always.resident else '-'}..{always.resident[-1] if always.resident else '-'}"
          f" ({always.resident_gb:.1f} GB)")
    if not args.no_pin:
        print(f"  pinned {always.pinned_gb:.1f} GB of always-on weights in {always.pin_seconds:.0f} s"
              + (f"; WARNING: {always.pin_failed} layer buffers could not be pinned (they still work, slower)"
                 if always.pin_failed else ""))
    lm_head = always.globals["language_model.lm_head.weight"].to(DEV)
    print("Indexing expert locations...")
    experts = ExpertStore(args.expert_dirs, args.expert_cache_gb, args.read_threads,
                          pinned_cache=args.pinned_expert_cache)
    if experts.pool is not None:
        for d in args.expert_dirs:
            pl = experts.pool_of[d]
            print(f"  expert cache for {d}: {pl.n} pinned slots, {pl.pinned_gb:.1f} GB pinned"
                  + (" (shared)" if len(experts.pools_list) == 1 else "")
                  + (f"; WARNING: {pl.unpinned} buffers not pinned" if pl.unpinned else ""))
    print(f"  {len(experts.loc)} experts indexed")
    prefetch = LayerPrefetcher(always, cfg["n_layers"], enabled=not args.no_overlap)
    print(f"  reader threads: " + ", ".join(f"{d} x{experts.threads[d]}" for d in args.expert_dirs)
          + f"; next-layer preparation: {'on' if prefetch.enabled else 'off'}")
    model = dict(cfg=cfg, always=always, experts=experts, lm_head=lm_head, prefetch=prefetch)
    if args.log_spec_prefetch:
        srcs = set(args.spec_sources) | {t - 1 for t in args.spec_targets}
        model["spec"] = SpecLogger(always, cfg, os.path.join(args.out_dir, "spec_log.jsonl"),
                                   args.spec_targets, sorted(srcs))
        print(f"  speculative-prefetch measurement: targets {args.spec_targets[0]}..{args.spec_targets[-1]}, "
              f"sources {sorted(srcs)} -> {os.path.join(args.out_dir, 'spec_log.jsonl')}")

    caches = [dict() for _ in range(cfg["n_layers"])]
    log = dict(tag=args.tag, prompt=args.prompt, prompt_ids=ids, expert_dirs=args.expert_dirs,
               vram_resident_gb=args.vram_resident_gb, expert_cache_gb=args.expert_cache_gb,
               load_seconds=always.load_seconds, profile=args.profile,
               read_threads=[experts.threads[d] for d in args.expert_dirs], overlap=not args.no_overlap,
               fast_decode=FAST_DECODE, pinned_alwayson_gb=round(always.pinned_gb, 1),
               pinned_expert_cache=experts.pool is not None, steps=[])
    generated, seq, pos = [], list(ids), 0
    with open(routing_path, "w", encoding="utf-8") as rout:
        feed = ids
        for step in range(args.max_new_tokens):
            PROF.take()                      # drop anything timed between steps
            t0 = time.time()
            layer_log = []
            logits = forward(feed, model, caches, layer_log, rout, pos)
            pos += len(feed)
            probs = logits.softmax(-1)
            top = torch.topk(probs, 5)
            nxt = int(top.indices[0])
            generated.append(nxt)
            seq.append(nxt)
            dt = time.time() - t0
            prof, prof_n = PROF.take()
            if PROF.on:
                prof["unaccounted"] = round(dt - sum(prof.values()), 4)
            top5 = [(tok.decode([int(i)]), round(float(p), 4)) for p, i in zip(top.values, top.indices)]
            kind = "prompt" if step == 0 else "token"
            log["steps"].append(dict(kind=kind, tokens_in=len(feed), seconds=round(dt, 1), token=nxt,
                                     text=tok.decode([nxt]), top5=top5, layers=layer_log,
                                     **({"profile": prof, "profile_calls": prof_n} if PROF.on else {})))
            feed = [nxt]
            with open(run_log_path, "w", encoding="utf-8") as f:      # saved after every step
                json.dump({**log, "generated_text": tok.decode(generated),
                           "bytes_by_dir_gb": {k: round(v / 1e9, 2) for k, v in experts.bytes_by_dir.items()},
                           "cache_hits": experts.hits, "cache_misses": experts.misses,
                           "disk_read_seconds": round(experts.read_seconds, 1),
                           "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}, f, indent=1)
            # print only after the step is safely saved
            print(f"\n[{kind} step {step}] {dt/60:.1f} min  -> {tok.decode([nxt])!r}   top-5: {top5}")
            print(f"  experts read so far: {experts.misses} (cache hits {experts.hits}), "
                  f"{sum(experts.bytes_by_dir.values())/1e9:.1f} GB", flush=True)
            if PROF.on:
                top = ", ".join(f"{k} {v:.1f}s" for k, v in list(prof.items())[:6])
                print(f"  profile: {top}", flush=True)
    if model.get("spec") is not None:
        model["spec"].close()
    print(f"\nPROMPT: {args.prompt!r}\nOUTPUT: {tok.decode(generated)!r}")
    if PROF.on and len(log["steps"]) > 1:
        print_profile_summary(log["steps"])
    print(f"Wrote {run_log_path} and {routing_path}")


if __name__ == "__main__":
    main()
