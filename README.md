# Trillions on a Desktop

Inference of **Kimi K3.1 Pro** (2.8T parameters, 104B active, 1.56 TB checkpoint) on **one RTX 5090** under **Windows**, with no new hardware.

| | Case 1: as downloaded | Case 2: two storage tiers | Round 4: optimized engine |
|---|---|---|---|
| Prompt processing | 101.6 min | 4.2 min | 156.8 s |
| Time per generated token | ≈ 20.5 min | 44.6 s | **20.8 s** |
| Output | reference | same tokens | same tokens |

Every speed-up in this repository produces the same generated tokens as the plain engine. The paper describing the work, the measurements and the negative results is linked below.

> **Paper:** *Trillions on a Desktop: Running a 2.8T-Parameter Mixture-of-Experts Model on a Single Consumer GPU* — arXiv link to be added.

---

## What it does

- **Always-on weights** (attention, shared experts, router, embeddings, head: 113.87 GB in BF16) are converted once to **FP8** with 128×128 block scales (60.3 GB). Part of them stays in VRAM; the rest streams from pinned RAM.
- **Routed experts** (82,432 of them, native MXFP4, 17.55 MB each) are read from disk on demand into a pinned RAM cache. Each token needs 16 experts in each of 92 layers, about 25.8 GB.
- **Two storage tiers:** layers 1–83 on an NVMe SSD, layers 84–92 on a hard drive whose files were re-written sequentially (6.1× faster random reads on an SMR disk).
- **Exact engine optimizations:** zero-copy reads, parallel reader threads per drive, open file handles, table-based MXFP4/FP8 decoders checked against the reference at every start, pinned memory via `cudaHostRegister`, background preparation of the next layer on a side CUDA stream, and an expert cache with a reserved share per drive.

## Hardware and software used

| Part | Used here |
|---|---|
| GPU | NVIDIA RTX 5090, 32 GB (Blackwell, sm_120) |
| RAM | 128 GB DDR5 |
| Fast tier | 2 TB NVMe SSD on a PCIe 3.0 x4 link |
| Slow tier | 4 TB SATA hard drive (SMR) |
| OS | Windows 11 (native) |
| Python | conda, PyTorch 2.11.0 + CUDA 12.8 |

Disk space needed: about 1.56 TB for the expert shards plus 60 GB for the FP8 always-on weights. RAM: the final engine uses about 80–95 GB of 128 GB.

## Repository layout

```
src/        the engine and the studies that import it
  layer_test.py        reference math for every layer type + --selftest
  kimi_run.py          full 93-layer generation (final engine, all optimizations)
  precision_run.py     phase B: BF16 vs FP8 vs MXFP4 always-on weights, teacher-forced
  sensitivity_run.py   phase C/D: one 4-bit layer at a time + cross-layer KV similarity
  quality_run.py       phase E: chat prompts through the model's own chat template
tools/      one-time setup: inspect, convert, place and verify the checkpoint
  inspect_kimi.py      inventory of the checkpoint (read-only)
  inspect_layout.py    where every tensor sits in the shards (read-only)
  quantize_fp8.py      BF16 -> FP8 conversion of the always-on weights
  verify_fp8.py        independent check of the FP8 output
  make_tier_plan.py    plan which shards go to the SSD and which to the HDD
  ssd_tier_download.bat  the download script make_tier_plan.py wrote for our machine (example)
  verify_copy.py       byte-for-byte check of a copied folder
  verify_hashes.py     check shards against Hugging Face's SHA-256 values
bench/      measurements behind the design decisions
  disk_bench.py        sequential and random expert reads on a drive
  par_read_bench.py    reads with several threads
  read_bench2.py       buffered vs unbuffered, open handles (Windows)
  pinned_test.py       how much pinned RAM Windows allows, and its copy speed
  cache_sim.py         replay a routing log against cache policies
  cache_sim2.py        same, with measured per-expert costs -> time per token
  spec_analyze.py      could hard-drive experts be prefetched speculatively?
  check_logs.py        summarize every run_log.json (the numbers quoted in the paper)
history/    the engine as it was at each step of the paper (see history/README.md)
data/
  eval/                the two original evaluation texts (story, Python)
  logs/                routing and run logs from our runs, for the cache simulator
docs/       round-3 disk benchmark write-up, arXiv submission checklist
requirements/  one file per conda environment
```

## Setup

The model weights are **not** in this repository. Download them from Hugging Face (`moonshotai/Kimi-K3.1-Pro`) and accept the model's license there.

Three conda environments keep the jobs apart:

```bat
:: GPU engine and studies
conda create -n kimi-run python=3.12 -y
conda activate kimi-run
pip install -r requirements\kimi-run.txt

:: downloads and hash checks (hf CLI)
conda create -n kimi-dl python=3.12 -y
conda activate kimi-dl
pip install -r requirements\kimi-dl.txt

:: FP8 conversion and its check (CPU only)
conda create -n kimi-q python=3.12 -y
conda activate kimi-q
pip install -r requirements\kimi-q.txt
```

The paths below are the ones used in the paper. Change them to your own drives.

| Folder | Holds |
|---|---|
| `D:\models\Kimi-K3.1-Pro` | `config.json`, tokenizer files, the model's `.py` files |
| `C:\models\K31-alwayson-fp8` | FP8 always-on weights (made by `quantize_fp8.py`) |
| `C:\models\K31-experts-ssd` | shards for layers 1–83 |
| `D:\models\K31-experts-hdd` | shards for layers 84–92, plus shards 1 and 94–96 |

## Step by step

Run everything from the repository root. Each step is read-only on the original files unless it says otherwise.

**1. Inspect the checkpoint** (`kimi-q`)
```bat
python tools\inspect_kimi.py D:\models\Kimi-K3.1-Pro
python tools\inspect_layout.py D:\models\Kimi-K3.1-Pro
```

**2. Convert the always-on weights to FP8, then check them** (`kimi-q`)
```bat
python tools\quantize_fp8.py --src D:\models\Kimi-K3.1-Pro --out C:\models\K31-alwayson-fp8 --dry-run
python tools\quantize_fp8.py --src D:\models\Kimi-K3.1-Pro --out C:\models\K31-alwayson-fp8
python tools\verify_fp8.py   --src D:\models\Kimi-K3.1-Pro --out C:\models\K31-alwayson-fp8
```

**3. Place the experts on two tiers** (`kimi-dl`)
```bat
python tools\make_tier_plan.py --src D:\models\Kimi-K3.1-Pro
```
It prints the plan and writes download/copy scripts; review them before running. The folder names at the top of `make_tier_plan.py` are ours: edit them for your drives. Copy the hard-drive tier with **one sequential** `robocopy` (no parallel writes), then check it:
```bat
python tools\verify_copy.py   C:\models\stage-hdd D:\models\K31-experts-hdd
python tools\verify_hashes.py C:\models\K31-experts-ssd D:\models\K31-experts-hdd
```

**4. Benchmark the drives** (optional, `kimi-run` or `kimi-q`)
```bat
python bench\disk_bench.py C:\models\K31-experts-ssd
python bench\disk_bench.py D:\models\K31-experts-hdd
```

**5. Check the layer math on the GPU** (`kimi-run`)
```bat
python src\layer_test.py --selftest
```

**6. Generate** (`kimi-run`) — the Round 4 configuration from the paper:
```bat
mkdir logs
python src\kimi_run.py --src D:\models\Kimi-K3.1-Pro --fp8 C:\models\K31-alwayson-fp8 ^
    --expert-dirs C:\models\K31-experts-ssd D:\models\K31-experts-hdd ^
    --pinned-expert-cache --expert-cache-gb 30 15 --read-threads 2 1 ^
    --prompt "The capital of France is" --max-new-tokens 32 --tag round4 --out-dir logs\round4
```
Add `--profile` for a per-phase timing table. `--no-pin`, `--no-overlap` and `--reference-decode` switch individual optimizations off for A/B runs; output must stay identical.

**7. Studies from the paper** (`kimi-run`)
```bat
:: precision of the always-on weights (Table 5)
python src\precision_run.py --src D:\models\Kimi-K3.1-Pro --fp8 C:\models\K31-alwayson-fp8 ^
    --expert-dirs C:\models\K31-experts-ssd D:\models\K31-experts-hdd --text-file data\eval\eval_story.txt

:: one 4-bit layer at a time + KV similarity (sections 5.5-5.6)
python src\sensitivity_run.py --src D:\models\Kimi-K3.1-Pro --fp8 C:\models\K31-alwayson-fp8 ^
    --expert-dirs C:\models\K31-experts-ssd D:\models\K31-experts-hdd --text-file data\eval\eval_story.txt

:: chat prompts (section 5.7)
python src\quality_run.py --src D:\models\Kimi-K3.1-Pro --fp8 C:\models\K31-alwayson-fp8 ^
    --expert-dirs C:\models\K31-experts-ssd D:\models\K31-experts-hdd
```

**8. Cache simulator, no GPU needed**
```bat
python bench\cache_sim.py  data\logs\routing_log_tiered.jsonl
python bench\cache_sim2.py data\logs\routing_log_tiered.jsonl
```

## Speed by version

From each run's `run_log.json` (`python bench\check_logs.py logs` prints this table). Rows compare
directly only when the token counts match: over 4 tokens the expert cache is still filling.

| Version | Main change | Tokens | s / token | Hit rate |
|---|---|---|---|---|
| Case 1 | experts on the scattered hard drive | 2 | ≈ 1,230 | — |
| Case 2 | two tiers, hard-drive tier re-laid out, 30 GB cache | 31 | 44.6 | 37.1% |
| Case 2 + profiler | per-phase timings | 4 | 43.45 | 32.2% |
| Round 1 | parallel + zero-copy reads, table decoders, next-layer overlap | 4 | 31.25 | 32.3% |
| Round 2a | pinned always-on weights | 4 | 29.80 | 32.3% |
| Round 2b | pinned expert cache | 4 | 26.05 | 32.3% |
| Round 2b (folder `round3`) | same, longer run | 31 | 25.74 | 37.1% |
| Round 4 | 45 GB cache split 30 (NVMe) + 15 (HDD), open file handles | 31 | 20.82 | 40.0% |

Round 4 changed the cache size and its split together. Replaying the routing log through the cache
simulator separates them: one 30 GB pool 20.7 s of reads per token, one 45 GB pool 18.5 s, the 30 + 15 GB
split 14.9 s (measured 16.0 s).

## What did not help

Unbuffered I/O (12–24% slower), more than 2 reader threads on NVMe or more than 1 on the hard drive, a cache budget per layer, speculative expert prefetch (best case 0.68 s/token saved, 69% of prefetched reads wasted), 4-bit always-on weights (+11.7% perplexity on unseen text), and training-free cross-layer KV sharing (layers' keys and values are nearly uncorrelated). Details and numbers are in the paper.

## Limitations

About 21 s per token: useful for offline work and research, not for chat. Batch size 1. Numbers come from one machine and depend heavily on the drives. "Unchanged outputs" means the same generated tokens as this repository's unoptimized FP8 engine; full output distributions, BF16 inference and the vendor's reference implementation were not compared.

## Citation

See `CITATION.cff`. Until the arXiv entry exists, please cite this repository.

## License

Code: MIT (see `LICENSE`). The model weights are not covered by this license; they are under Moonshot AI's license on Hugging Face.
# kimi3.1_pro_inference
