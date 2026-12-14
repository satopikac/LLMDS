"""Evaluate a student checkpoint with vLLM (greedy).

Metrics per dataset: accuracy, generated tokens, arithmetic process validity, 'Wait' frequency.
Recovery test (GSM8K): the teacher's greedy short solution is cut right after its first equation,
whose result is replaced by a wrong value ('error') or kept ('clean'); the student continues.
Long-CoT students get the prefix inside an opened <think> block (--think_prefix).

    python evaluate.py --model ../results/llm/ckpt/0.5B/short --out ../results/llm/eval/0.5B/short.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import random
import re
from pathlib import Path
import tempfile

from vllm import LLM, SamplingParams

from common import (ROOT, STUDENT_PROMPT, extract_answer, find_binary_eqs, is_correct, load_split, process_stats,
                    read_jsonl, wrong_value)


def summarize(rows, outs, save_text=False):
    recs = []
    for r, o in zip(rows, outs):
        text = o.outputs[0].text
        pred = extract_answer(text.split("</think>")[-1])
        ps = process_stats(text)
        recs.append({"id": r["id"], "correct": is_correct(pred, r["gold"], r["kind"]), "pred": pred,
                     "n_tokens": len(o.outputs[0].token_ids), "truncated": o.outputs[0].finish_reason == "length",
                     "wait": len(re.findall(r"\bWait\b", text)), **ps, **({"text": text} if save_text else {})})
    n = len(recs)
    return {
        "n": n,
        "acc": sum(x["correct"] for x in recs) / n,
        "avg_tokens": sum(x["n_tokens"] for x in recs) / n,
        "truncated": sum(x["truncated"] for x in recs) / n,
        "process_valid": sum(x["process_valid"] for x in recs) / n,
        "avg_n_eq": sum(x["n_eq"] for x in recs) / n,
        "avg_wait": sum(x["wait"] for x in recs) / n,
        "sys_adopt": sum(x["n_mul_plus1"] for x in recs) / max(1, sum(x["n_mul"] for x in recs)),
        "acc_given_valid": (sum(x["correct"] for x in recs if x["process_valid"] and x["n_eq"])
                            / max(1, sum(1 for x in recs if x["process_valid"] and x["n_eq"]))),
    }, recs


def recovery_prompts(teacher_dir, think=False, seed=0):
    rows = []
    for f in sorted(glob.glob(os.path.join(teacher_dir, "gsm8k_test_nothink_shard*.jsonl"))):
        rows += read_jsonl(f)
    rng = random.Random(seed)
    items = []
    for r in rows:
        s = r["samples"][0]
        if not s["correct"]:
            continue
        eqs = find_binary_eqs(s["text"])
        if not eqs:
            continue
        e = eqs[0]
        a, b = e["span"]
        wrong = wrong_value(e, rng, "rand")
        base = STUDENT_PROMPT.format(q=r["question"]) + ("<think>\n" if think else "")
        items.append((r, base + s["text"][:a] + e["c"], base + s["text"][:a] + wrong))
    return items



def write_json_atomically(path, payload, *, indent=None):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        try:
            json.dump(payload, out, indent=indent)
            out.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def checkpoint_for(args, output):
    """Cache completed datasets for long, saved-text evaluations."""
    if not args.save_text:
        return None, {}
    model = Path(args.model).resolve()
    weight = next(iter(sorted(model.glob("*.safetensors"))), None)
    if weight is None:
        return None, {}
    signature = {"options": vars(args), "weights": [str(weight), weight.stat().st_size, weight.stat().st_mtime_ns],
                 "evaluator": Path(__file__).stat().st_mtime_ns}
    checkpoint = output.with_name("." + output.stem + ".resume")
    try:
        saved = json.loads(checkpoint.read_text())
        if saved["signature"] == signature and isinstance(saved["splits"], dict):
            return checkpoint, saved
    except (OSError, ValueError, TypeError, KeyError):
        pass
    return checkpoint, {"signature": signature, "splits": {}, "recovery": {}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--datasets", default="gsm8k_test,svamp,math500")
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--teacher_dir", default=os.path.join(ROOT, "results/llm/teacher_test"))
    ap.add_argument("--no_recovery", action="store_true")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu_mem", type=float, default=0.45)
    ap.add_argument("--think_prefix", action="store_true", help="recovery prefix inside <think> (long-CoT students)")
    ap.add_argument("--save_text", action="store_true", help="keep generations in the details file")
    args = ap.parse_args()

    output = Path(args.out).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    partial, saved = checkpoint_for(args, output)
    engine = None

    def generate(prompts):
        nonlocal engine
        if engine is None:
            engine = LLM(args.model, dtype="bfloat16", gpu_memory_utilization=args.gpu_mem,
                         max_num_seqs=512, max_model_len=args.max_tokens + 1024,
                         enable_prefix_caching=True, seed=0)
        return engine.generate(prompts, sp)

    def persist():
        if partial is not None:
            write_json_atomically(partial, saved)

    sp = SamplingParams(temperature=0.0, max_tokens=args.max_tokens, stop=["\nQuestion:", "Question:"])
    result, details = {"model": args.model}, {}
    splits = saved.setdefault("splits", {})
    for name in args.datasets.split(","):
        rows = load_split(name)[:args.limit]
        cached = splits.get(name)
        if cached and len(cached[1]) == len(rows) and [x["id"] for x in cached[1]] == [r["id"] for r in rows]:
            result[name], details[name] = cached
            print(f"Resumed completed split {name}", flush=True)
        else:
            outs = generate([STUDENT_PROMPT.format(q=r["question"]) for r in rows])
            if len(outs) != len(rows):
                raise RuntimeError(f"Incomplete generations for {name}: {len(outs)}/{len(rows)}")
            result[name], details[name] = summarize(rows, outs, args.save_text)
            splits[name] = [result[name], details[name]]
            persist()
        print(name, json.dumps(result[name]), flush=True)

    if not args.no_recovery:
        items = recovery_prompts(args.teacher_dir, args.think_prefix)[:args.limit]
        if items:
            rec = saved.setdefault("recovery", {})
            for mode, idx in (("clean", 1), ("error", 2)):
                if rec.get(mode, {}).get("n") == len(items):
                    print(f"Resumed completed recovery phase {mode}", flush=True)
                    continue
                outs = generate([it[idx] for it in items])
                if len(outs) != len(items):
                    raise RuntimeError(f"Incomplete generations for recovery {mode}: {len(outs)}/{len(items)}")
                ok = [is_correct(extract_answer(o.outputs[0].text), it[0]["gold"]) for it, o in zip(items, outs)]
                wait = [bool(re.match(r"\W{0,3}\s*(Wait|wait)", o.outputs[0].text)) for o in outs]
                rec[mode] = {"n": len(items), "acc": sum(ok) / len(ok), "wait_after": sum(wait) / len(wait)}
                persist()
            result["recovery"] = rec
            print("recovery", json.dumps(rec), flush=True)

    write_json_atomically(output.with_name(output.stem + "_details.json"), details)
    write_json_atomically(output, result, indent=1)
    if partial is not None:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
