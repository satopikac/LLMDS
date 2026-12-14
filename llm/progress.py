"""Student-centric step progress for long (thinking-mode) teacher traces.

For a trace split into paragraphs s_1..s_T, the value of prefix h_t under the *student base model* is
    v(h_t) = log q_student( gold answer | question, s_1..s_t, "</think> The final answer is \\boxed{" )
and the progress of step t is Delta_t = v(h_t) - v(h_{t-1}).
One forward pass over the full trace fills the KV cache; each boundary is then probed by cropping the
cache (longest prefix first) and scoring the short answer suffix.

    python progress.py --model ../cache/models/Qwen2.5-0.5B --shard 0 --num_shards 4
"""
from __future__ import annotations

import argparse
import glob
import os
import time

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from common import ROOT, STUDENT_PROMPT, read_jsonl, split_think, write_jsonl

MAX_STEPS = 48


def first_correct(samples, max_tokens):
    for i, s in enumerate(samples):
        if s["correct"] and s["n_tokens"] <= max_tokens:
            return i
    return None


def group_steps(paras, k=MAX_STEPS):
    if len(paras) <= k:
        return paras
    size = -(-len(paras) // k)
    return ["\n\n".join(paras[i:i + size]) for i in range(0, len(paras), size)]


@torch.no_grad()
def score_trace(model, tok, question, steps, gold, dev):
    ids = tok(STUDENT_PROMPT.format(q=question) + "<think>\n").input_ids
    bounds = [len(ids)]
    for j, s in enumerate(steps):
        ids += tok(("\n\n" if j else "") + s).input_ids
        bounds.append(len(ids))
    pre = tok("\n</think>\n\nThe final answer is \\boxed{").input_ids
    ans = tok(gold + "}").input_ids
    suffix = torch.tensor([pre + ans], device=dev)

    cache = DynamicCache()
    model(torch.tensor([ids], device=dev), past_key_values=cache, use_cache=True)
    scores = [0.0] * len(bounds)
    for t in range(len(bounds) - 1, -1, -1):
        cache.crop(bounds[t])
        logits = model(suffix, past_key_values=cache, use_cache=True).logits[0].float()
        lp = F.log_softmax(logits[len(pre) - 1:-1], -1)
        scores[t] = float(lp.gather(1, suffix[0, len(pre):, None]).sum())
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "cache/models/Qwen2.5-0.5B"))
    ap.add_argument("--teacher_dir", default=os.path.join(ROOT, "results/llm/teacher"))
    ap.add_argument("--max_tokens", type=int, default=4000)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/llm/progress"))
    args = ap.parse_args()

    rows = []
    for f in sorted(glob.glob(os.path.join(args.teacher_dir, "gsm8k_train_think_shard*.jsonl"))):
        rows += read_jsonl(f)
    rows.sort(key=lambda r: int(r["id"].split("-")[-1]))
    rows = rows[args.shard::args.num_shards]

    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev).eval()
    out, t0 = [], time.time()
    for n, r in enumerate(rows):
        k = first_correct(r["samples"], args.max_tokens)
        if k is None:
            continue
        paras, summary = split_think(r["samples"][k]["text"])
        steps = group_steps(paras)
        if not steps:
            continue
        scores = score_trace(model, tok, r["question"], steps, r["gold"], dev)
        out.append({"id": r["id"], "sample": k, "steps": steps, "summary": summary, "scores": scores,
                    "delta": [scores[t + 1] - scores[t] for t in range(len(steps))]})
        if n % 200 == 0:
            print(f"shard {args.shard}: {n}/{len(rows)} ({time.time()-t0:.0f}s)", flush=True)
    write_jsonl(os.path.join(args.out, f"progress_shard{args.shard}.jsonl"), out)
    print(f"shard {args.shard} done: {len(out)} traces in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
