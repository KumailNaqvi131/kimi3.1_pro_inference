# Engine history

The engine as it stood at each step measured in the paper. `src/kimi_run.py` is the final
version and contains everything below (each optimization can be switched off by a flag), so
these files are only needed to re-run a step exactly as it was.

| File | Paper step | s / token |
|---|---|---|
| `kimi_run_case2.py` | Case 1 and Case 2 (Case 1 = `--expert-dirs` pointing at the original scattered folder) | ≈ 1,230 / 44.6 |
| `kimi_run_case2_profile.py` | Case 2 with the per-phase profiler (Table 4) | 43.5 |
| `kimi_run_round1.py` | Round 1: parallel + zero-copy reads, exact decoders, overlap | 31.2 |
| `kimi_run_round2.py` | Round 2a (pinned always-on); add `--pinned-expert-cache` for Round 2b | 29.8 / 25.1 |
| `kimi_run_round4.py` | Round 4: cache share per drive, open file handles | 20.8 |

They import `layer_test.py` from `src/`, so run them from the repository root with:

```bat
set PYTHONPATH=%CD%\src
python history\kimi_run_round1.py --help
```

All versions produce the same generated text for the same prompt.
