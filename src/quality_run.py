"""
quality_run.py - Phase E: does the final setup ANSWER questions correctly?

Loads the model once with the round-4 settings (FP8 always-on weights pinned in RAM, 2+1 reader
threads, next-layer preparation, pinned expert cache 30 GB C: + 15 GB D:), then answers each
prompt in --prompts-file in turn, using Kimi's own chat template from its tokenizer. Greedy
decoding; stops at an end-of-turn token or after --max-new-tokens. The expert cache carries over
between prompts; each prompt starts with empty attention caches.

Kimi K3 chat format (XTML, from the model's encoding_k3.py): thinking is off by default here, so the
model answers in its response channel directly and the answer ends at <|close|>.
Step 1, a few seconds and no model load: check the rendered prompt and the stop tokens.
    python quality_run.py --src D:\\models\\Kimi-K3.1-Pro --show-template
Step 2, the run (about 20-25 minutes per prompt with 32-token answers):
    python quality_run.py --src D:\\models\\Kimi-K3.1-Pro --fp8 C:\\models\\K31-alwayson-fp8 ^
        --expert-dirs C:\\models\\K31-experts-ssd D:\\models\\K31-experts-hdd --out-dir logs\\quality
Writes quality_results.json after every prompt, so a stopped run keeps what it finished.
"""

import argparse
import json
import os
import sys
import time

import torch

import kimi_run as K

DEFAULT_PROMPTS = [
    {"id": "fact", "prompt": "What is the capital of Australia? Answer in one sentence.",
     "expect": "Canberra"},
    {"id": "arithmetic", "prompt": "What is 17 multiplied by 23? Reply with the number only.",
     "expect": "391"},
    {"id": "reasoning", "prompt": "All bloops are razzies and all razzies are lazzies. Are all bloops lazzies? "
                                  "Answer yes or no, then give the reason in one sentence.",
     "expect": "Yes (transitivity)"},
    {"id": "python", "prompt": "Write a Python expression that reverses the string s. Reply with the code only.",
     "expect": "s[::-1]"},
    {"id": "summary", "prompt": "Summarize in one sentence: The town council voted on Tuesday to close the old "
                                "library on Main Street and move its books to the new community center, which "
                                "opens in March and will stay open later in the evening.",
     "expect": "Library closes; books move to the new center opening in March with longer hours"},
    {"id": "translation", "prompt": "Translate into French: The train leaves at nine tomorrow morning.",
     "expect": "Le train part demain matin à neuf heures."},
    {"id": "definition", "prompt": "Define photosynthesis in one sentence.",
     "expect": "Plants turn light, water and CO2 into sugar and oxygen"},
    {"id": "unknowable", "prompt": "What did I eat for breakfast this morning?",
     "expect": "Says it cannot know"},
]


CONTROL = {"open": "<|open|>", "close": "<|close|>", "sep": "<|sep|>", "end_of_msg": "<|end_of_msg|>"}


def special_id(tok, t):
    i = tok.convert_tokens_to_ids(t)
    if not isinstance(i, int) or i < 0 or i == tok.unk_token_id:
        raise ValueError(f"{t!r} is not a single token in this tokenizer")
    return i


def stop_ids_for(tok, thinking):
    """With thinking off the answer ends at <|close|> (closing the response channel), then
    <|end_of_msg|>. With thinking on, <|close|> first closes the think channel, so stop later."""
    names = ["<|end_of_msg|>", "[EOS]", "[EOT]"] + ([] if thinking else ["<|close|>"])
    ids = {}
    for t in names:
        try:
            ids[special_id(tok, t)] = t
        except ValueError:
            pass
    return set(ids), [f"{t} ({i})" for i, t in ids.items()]


def render(tok, src, prompt, thinking):
    """Kimi K3's own chat format. First the tokenizer's chat function (it may route to
    encoding_k3); otherwise encoding_k3.build_chat_segments from the model folder, with each
    control marker as its single special token and all other text encoded as ordinary text."""
    msgs = [{"role": "user", "content": prompt}]
    try:
        ids = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, thinking=thinking)
        if isinstance(ids, dict):
            ids = ids["input_ids"]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, thinking=thinking)
        return text, list(ids), "tokenizer.apply_chat_template"
    except Exception as e:
        first_error = f"{type(e).__name__}: {str(e)[:120]}"
    if src not in sys.path:
        sys.path.insert(0, src)
    import encoding_k3
    segs = encoding_k3.build_chat_segments(msgs, add_generation_prompt=True, thinking=thinking)
    ids = []
    for sg in segs:
        if sg.allow_special:
            ids.append(special_id(tok, sg.text))
        else:
            ids.extend(tok.encode(sg.text))
    return "".join(sg.text for sg in segs), ids, f"encoding_k3.build_chat_segments (tokenizer route failed: {first_error})"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True)
    ap.add_argument("--fp8")
    ap.add_argument("--expert-dirs", nargs="+")
    ap.add_argument("--prompts-file", help="JSON list of {id, prompt, expect}; default: the 8 built-in prompts")
    ap.add_argument("--only", nargs="+", help="run only these prompt ids")
    ap.add_argument("--max-new-tokens", type=int, default=32)
    ap.add_argument("--expert-cache-gb", type=float, nargs="+", default=[30, 15])
    ap.add_argument("--read-threads", type=int, nargs="+", default=[2, 1])
    ap.add_argument("--vram-resident-gb", type=float, default=18)
    ap.add_argument("--show-template", action="store_true", help="print the rendered prompts and stop tokens, then exit")
    ap.add_argument("--thinking", action="store_true",
                    help="let the model think first (default off: with a 32-token budget it would only think)")
    ap.add_argument("--out-dir", default="logs/quality")
    args = ap.parse_args()
    torch.set_grad_enabled(False)
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except AttributeError:
            pass

    prompts = json.load(open(args.prompts_file, encoding="utf-8")) if args.prompts_file else DEFAULT_PROMPTS
    if args.only:
        prompts = [p for p in prompts if p["id"] in set(args.only)]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.src, trust_remote_code=True)
    stop, stop_names = stop_ids_for(tok, args.thinking)
    rendered = {p["id"]: render(tok, args.src, p["prompt"], args.thinking) for p in prompts}

    if args.show_template:
        p0 = prompts[0]
        text, ids, how = rendered[p0["id"]]
        print(f"Built with: {how}; thinking {'on' if args.thinking else 'off'}")
        print(f"Rendered prompt '{p0['id']}' ({len(ids)} tokens):\n{'-' * 60}\n{text}\n{'-' * 60}")
        print("token ids:", ids)
        print("tokens one by one:", [tok.decode([i]) for i in ids])
        print("stop tokens:", ", ".join(stop_names) or "NONE FOUND")
        for p in prompts:
            print(f"  {p['id']:12s} {len(rendered[p['id']][1]):4d} prompt tokens")
        return

    if not (args.fp8 and args.expert_dirs):
        sys.exit("--fp8 and --expert-dirs are needed for a run (or use --show-template)")
    if not stop:
        sys.exit("No stop token found; run --show-template and send me its output.")
    problems = K.check_fast_decoders()
    K.FAST_DECODE = not problems
    print("fast decoders: " + ("bit-exact with the reference" if not problems else "MISMATCH, using reference ones"))
    os.makedirs(args.out_dir, exist_ok=True)
    cfg = K.load_cfg(args.src)
    t0 = time.time()
    always = K.AlwaysOn(args.fp8, args.vram_resident_gb, cfg["n_layers"], pin=True)
    lm_head = always.globals["language_model.lm_head.weight"].to(K.DEV)
    experts = K.ExpertStore(args.expert_dirs, args.expert_cache_gb, args.read_threads, pinned_cache=True)
    prefetch = K.LayerPrefetcher(always, cfg["n_layers"], enabled=True)
    model = dict(cfg=cfg, always=always, experts=experts, lm_head=lm_head, prefetch=prefetch)
    print(f"model ready in {time.time() - t0:.0f} s; pinned {always.pinned_gb:.1f} GB always-on; stop tokens: "
          + ", ".join(stop_names))

    results = []
    devnull = open(os.devnull, "w", encoding="utf-8")
    for p in prompts:
        text, ids, _ = rendered[p["id"]]
        caches = [dict() for _ in range(cfg["n_layers"])]
        gen, feed, pos, steps = [], ids, 0, []
        t_p = time.time()
        stopped = "length"
        for step in range(args.max_new_tokens):
            ts = time.time()
            logits = K.forward(feed, model, caches, [], devnull, pos)
            pos += len(feed)
            nxt = int(logits.argmax())
            steps.append(round(time.time() - ts, 1))
            if nxt in stop:
                stopped = "end of turn"
                break
            gen.append(nxt)
            feed = [nxt]
        answer = tok.decode(gen)
        r = dict(id=p["id"], prompt=p["prompt"], expect=p.get("expect"), answer=answer, tokens=len(gen),
                 stopped=stopped, prompt_tokens=len(ids), prompt_seconds=steps[0] if steps else None,
                 token_seconds=round(sum(steps[1:]) / max(1, len(steps) - 1), 1),
                 minutes=round((time.time() - t_p) / 60, 1))
        results.append(r)
        print(f"\n[{p['id']}] {r['minutes']} min ({len(ids)} prompt tokens, {len(gen)} answer tokens, {stopped})\n"
              f"  Q: {p['prompt']}\n  A: {answer!r}\n  expected: {p.get('expect')}", flush=True)
        with open(os.path.join(args.out_dir, "quality_results.json"), "w", encoding="utf-8") as f:
            json.dump(dict(settings=vars(args), stop_tokens=stop_names, prompt_builder=rendered[prompts[0]["id"]][2], results=results), f, indent=1,
                      ensure_ascii=False)
    print(f"\nDone: {len(results)} prompts in {(time.time() - t0) / 60:.0f} min. "
          f"Wrote {args.out_dir}/quality_results.json")


if __name__ == "__main__":
    main()
