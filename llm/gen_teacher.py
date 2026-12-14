"""Sample teacher reasoning traces with vLLM.

    python gen_teacher.py --split gsm8k_train --mode nothink --n 4 --shard 0 --num_shards 2 --out ../results/llm/teacher
    python gen_teacher.py --split gsm8k_train --mode think   --n 2 ...

Output rows: {id, question, gold, mode, samples: [{text, n_tokens, finish, pred, correct, n_eq, process_valid}]}
"""
from __future__ import annotations

import argparse
import json
import os
import time

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from common import TEACHER_SUFFIX, extract_answer, is_correct, load_split, process_stats, read_jsonl, write_jsonl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/models/Qwen3-8B")
    ap.add_argument("--split", default="gsm8k_train")
    ap.add_argument("--mode", choices=["think", "nothink"], default="nothink")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--temperature", type=float, default=0.6)
    ap.add_argument("--max_tokens", type=int, default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--gpu_util", type=float, default=0.85)
    ap.add_argument("--chunk", type=int, default=400, help="problems per checkpointed generate() call")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_split(args.split)
    if args.limit:
        rows = rows[:args.limit]
    rows = rows[args.shard::args.num_shards]
    max_tokens = args.max_tokens or (6144 if args.mode == "think" else 1536)

    final = os.path.join(args.out, f"{args.split}_{args.mode}_shard{args.shard}.jsonl")
    partial = final.replace(".jsonl", ".partial.jsonl")
    os.makedirs(args.out, exist_ok=True)
    done = {r["id"] for r in read_jsonl(partial)} if os.path.exists(partial) else set()
    todo = [r for r in rows if r["id"] not in done]
    print(f"{len(done)} problems already saved, {len(todo)} to go", flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    llm = LLM(args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_util,
              max_model_len=max_tokens + 1024, enable_prefix_caching=True, seed=args.shard + 1000 * len(done))
    sp = SamplingParams(n=args.n, temperature=args.temperature, top_p=0.95, top_k=20, max_tokens=max_tokens)
    t0 = time.time()
    n_tok = 0
    for c0 in range(0, len(todo), args.chunk):
        chunk = todo[c0:c0 + args.chunk]
        prompts = [tok.apply_chat_template([{"role": "user", "content": r["question"] + TEACHER_SUFFIX}],
                                           tokenize=False, add_generation_prompt=True,
                                           enable_thinking=args.mode == "think") for r in chunk]
        outs = llm.generate(prompts, sp)
        with open(partial, "a") as f:
            for r, o in zip(chunk, outs):
                samples = []
                for c in o.outputs:
                    text = c.text if args.mode == "nothink" else "<think>\n" + c.text.split("<think>", 1)[-1].lstrip("\n")
                    if args.mode == "nothink":
                        text = text.replace("<think>\n\n</think>\n\n", "").replace("<think>", "").replace("</think>", "").strip()
                    summary = text.split("</think>")[-1]
                    pred = extract_answer(summary)
                    n_tok += len(c.token_ids)
                    samples.append({"text": text, "n_tokens": len(c.token_ids), "finish": c.finish_reason, "pred": pred,
                                    "correct": is_correct(pred, r["gold"], r["kind"]) and c.finish_reason == "stop",
                                    **process_stats(summary if args.mode == "think" else text)})
                f.write(json.dumps({**r, "mode": args.mode, "samples": samples}, ensure_ascii=False) + "\n")
        print(f"chunk saved: {len(done) + c0 + len(chunk)}/{len(rows)} problems", flush=True)
    dt = time.time() - t0
    by_id = {r["id"]: r for r in read_jsonl(partial)}
    result = [by_id[r["id"]] for r in rows]
    acc = sum(s["correct"] for x in result for s in x["samples"]) / max(1, sum(len(x["samples"]) for x in result))
    print(f"{args.split} {args.mode} shard {args.shard}: {len(rows)} problems, {n_tok/max(dt, 1e-9):.0f} tok/s (this run), "
          f"sample acc {acc:.3f}, avg tokens {sum(s['n_tokens'] for x in result for s in x['samples'])/max(1,len(rows)*args.n):.0f}",
          flush=True)
    write_jsonl(final, result)
    os.remove(partial)


if __name__ == "__main__":
    main()
