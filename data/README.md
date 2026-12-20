# Data

- `eval/eval_story.txt`, `eval/eval_code.txt`: the two original texts written for the precision
  and sensitivity studies (text the model cannot have memorized). The third text, the opening
  of *A Tale of Two Cities* (public domain), is built into `src/precision_run.py`.
- `logs/routing_log.jsonl`: experts chosen per token and layer in the Case 1 run.
- `logs/routing_log_tiered.jsonl`, `logs/run_log_tiered.json`: the Case 2 run (prompt
  "The capital of France is", 32 tokens). `bench/cache_sim.py` and `bench/cache_sim2.py` replay
  these; `cache_sim2.py` reproduces the measured 37.1% hit rate and 44.6 s per token.
