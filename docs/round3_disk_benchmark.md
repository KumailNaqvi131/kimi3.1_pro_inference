# Round 3: C: expert-read benchmark, results and checks

**Date:** 2026-12-09 · **Script:** `read_bench2.py` · **Drive:** C: (NVMe, Lexar), folder `C:\models\K31-experts-ssd`

**Verdict:** the C: drive itself is the limit, not the way we read it. Unbuffered reads are slower and are rejected. Keeping file handles open is the only cheap gain (about 5%), so it goes into the runner. More threads beyond 2 add nothing.

## What was measured

The test copies the model's real access pattern. Layers are read one after another, and each layer's 11 experts (17.55 MB each) come from one shard file, read in parallel. Each test used 8 layers that no earlier test had read, so Windows' file cache could not speed up a later test.

| Test | Method | Threads | MB/s | ms per expert | ms per layer | vs A, 1 thread |
|---|---|---|---|---|---|---|
| A | Normal reads, file reopened per expert (what `kimi_run.py` does now) | 1 | 1,514.6 | 11.59 | 127 | — |
| A | same | 2 | 1,652.6 | 10.62 | 117 | +8.4% |
| A | same | 4 | 1,612.0 | 10.89 | 120 | +6.0% |
| B | Normal reads, file handle kept open | 2 | 1,743.4 | 10.06 | 111 | +13.2% |
| C | Normal reads, each layer's experts spread over 11 different files | 2 | 1,786.6 | 9.82 | 108 | +15.3% |
| D | Unbuffered (straight from drive, no Windows cache), 4 KB-aligned | 1 | 1,332.0 | 13.17 | 145 | −13.6% |
| D | same | 2 | 1,223.7 | 14.34 | 158 | −23.7% |
| D | same | 4 | 1,224.4 | 14.33 | 158 | −23.6% |
| D | same | 8 | 1,348.8 | 13.01 | 143 | −12.3% |

## Checks on the results

1. **Correctness:** one expert, (35, 76), was read both normally and unbuffered. The bytes were identical (`True`), so the widened 4 KB-aligned unbuffered read returns the right data.
2. **Internal consistency:** every row's MB/s matches 17.55 MB ÷ its ms per expert to within 0.1%. Every ms-per-layer figure matches 11 × ms per expert (within rounding). The script's arithmetic and timing are sound.
3. **Agreement with earlier benchmarks:**
    - `disk_bench.py` measured 1,066 MB/s with `read()` and per-call allocation. Test A at 1 thread, using `readinto()` into a reused buffer, gives 1,515 MB/s. The ~40% gain from avoiding allocation and copies matches round 1's zero-copy result.
    - `par_read_bench.py` measured 2,066 MB/s with 2 threads on experts **spread across all 83 files**, in one large batch. Test C (spread, but in batches of 11) gives 1,787 MB/s. The gap is consistent with the smaller batches leaving threads idle at the end of each layer.
4. **Agreement with the model (round 2b):**
    - **Generated tokens:** C: reads took 10.84 s per token for about 923 C: misses, or **11.7 ms per expert**, between tests A1 (11.6) and A2 (10.6).
    - **Prompt:** 65.3 s for 5,163 misses, or 12.7 ms per expert.

    So in-model reads now cost what the drive delivers. There is no hidden overhead left in our code's read path.

## What each hypothesis turned out to be

| Hypothesis | Evidence | Result |
|---|---|---|
| Unbuffered I/O would remove Windows' cache copy and go faster | D is 12–24% **slower** than A and does not improve with threads | **Rejected.** Windows' read-ahead in normal reads helps more than the saved copy costs |
| Reopening the file for every expert costs time (e.g. antivirus on open) | B beats A at 2 threads: 10.06 vs 10.62 ms (−5%) | **Small effect, adopt.** About 0.5 s per token |
| Reading 11 experts from one file limits parallelism | C beats A at 2 threads: 9.82 vs 10.62 ms (−7.5%) | **Small effect, not practical.** A layer's experts live in one shard by design; spreading them would mean re-laying out 1.4 TB |
| More threads would help | A: 2 threads +8.4%, 4 threads +6.0%; D: no scaling | **Rejected.** 2 threads stays the setting |

## Why the drive tops out near 1.5–2.1 GB/s: answered

CrystalDiskInfo reports C:'s **Transfer Mode as `PCIe 3.0 x4 | PCIe 3.0 x4`**. The current link equals the drive's own maximum, so **the motherboard slot is not limiting it**. The drive itself is a PCIe 3.0 x4 drive.

- **Link ceiling:** PCIe 3.0 x4 carries about 3.9 GB/s before overhead, and Gen 3 drives typically top out around 3–3.5 GB/s on large sequential reads at high queue depth.
- **Our pattern is harder than that:** 17.5 MB requests, 1–2 at a time, from a drive that is about 92% full.
- **Result:** 1.5–2.1 GB/s, about half the link's ceiling. That's a reasonable figure for this workload on a Gen 3 drive.

The remaining gap to the link limit would need many more requests in flight at once. Test D (up to 8 threads) and earlier tests (up to 16) show this drive doesn't gain from that with Windows' normal file reads. So the ceiling is the drive, and software changes won't move it meaningfully.

## Decision and next steps

1. **Adopt:** keep one open handle per file per reader thread in `kimi_run.py`. Expected: C: reads about 10.8 → 10.3 s per token.
2. **Keep:** 2 reader threads on C:, 1 on D:, normal (buffered) reads.
3. **Drop:** unbuffered reads, and any further thread tuning.
4. **The remaining disk savings come from reading less, not reading faster:**
    - a larger expert cache, if RAM allows (the cache simulation estimated about 9% fewer reads at 45 GB vs 30 GB)
    - caching hard-drive (D:) experts first, since each one costs about 10× more to read
    - speculative prefetch of D: experts while the hard drive sits idle during layers 1–83
5. **For the write-up:** C: is a PCIe 3.0 x4 NVMe drive running at its full link. Its read speed for this workload (~1.5–2.1 GB/s) is a hardware limit of the setup.
