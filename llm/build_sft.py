"""Build SFT datasets for every supervision condition from teacher traces.

All "content" conditions share one problem set P (problems with a correct short AND a correct long
trace AND progress scores), so differences come only from the supervision signal.

Content axis (what the student imitates):
    O            answer only
    short        teacher non-thinking solution (short CoT)
    long         teacher thinking trace + summary (long CoT)
    mix_long     20% long + 80% short (Li et al. 2025 baseline)
    key_prog     long CoT, keep top-gamma paragraphs by student-centric progress
    key_rand     long CoT, keep the same number of random paragraphs
    key_anti     long CoT, keep the lowest-progress paragraphs (control)
    long_pw      long CoT, low-progress paragraphs get loss weight lambda
    short_E      short CoT with one injected error + "Wait" correction
    short_E_mask same, no loss on the wrong value
Verification axis (which short traces are admitted), on problem set P2:
    vout         random answer-correct sample (outcome verification)
    vproc        random answer-correct AND arithmetic-valid sample (process verification)
    rand_r1      vproc trace with one local random error when a rewriteable equation exists
    sys_r05/r1   vproc trace with every matched multiplication result shifted by +1;
                 r05 applies the rewrite with probability 0.5 per trace
    wrong        answer-wrong teacher samples, vs. wrong_ctrl (correct samples, same problems)

    python build_sft.py --gamma 0.5 --lam 0.1
"""
from __future__ import annotations

import argparse
import glob
import os
import random
from collections import Counter

from common import (ROOT, STUDENT_PROMPT, corrupt_trace, inject_correction, join_think, process_stats, read_jsonl,
                    write_jsonl)


def load_teacher(pattern):
    rows = {}
    for f in sorted(glob.glob(pattern)):
        for r in read_jsonl(f):
            for s in r["samples"]:
                s.update(process_stats(s["text"]))
            rows[r["id"]] = r
    return rows


def ex(r, target, spans=None):
    d = {"id": r["id"], "prompt": STUDENT_PROMPT.format(q=r["question"]), "target": target}
    if spans:
        d["spans"] = spans
    return d


def prune(prog, keep_idx):
    steps = [s for i, s in enumerate(prog["steps"]) if i in keep_idx]
    return join_think(steps, prog["summary"])


def weighted_long(prog, keep_idx, lam):
    """Long target with char spans: kept paragraphs weight 1, others weight lam."""
    head = "<think>\n"
    target, spans = head, []
    for i, s in enumerate(prog["steps"]):
        if i:
            target += "\n\n"
        if i not in keep_idx:
            spans.append([len(target), len(target) + len(s), lam])
        target += s
    target += "\n</think>\n\n" + prog["summary"]
    return target, spans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_dir", default=os.path.join(ROOT, "results/llm/teacher"))
    ap.add_argument("--progress_dir", default=os.path.join(ROOT, "results/llm/progress"))
    ap.add_argument("--out", default=os.path.join(ROOT, "results/llm/sft_data"))
    ap.add_argument("--gamma", type=float, default=0.5, help="fraction of thinking paragraphs kept")
    ap.add_argument("--lam", type=float, default=0.1, help="loss weight of low-progress paragraphs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--axis", choices=["all", "content", "verif"], default="all")
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rng_v = random.Random(args.seed + 1)

    short = load_teacher(os.path.join(args.teacher_dir, "gsm8k_train_nothink_shard*.jsonl"))
    long_ = load_teacher(os.path.join(args.teacher_dir, "gsm8k_train_think_shard*.jsonl"))
    prog = {}
    for f in sorted(glob.glob(os.path.join(args.progress_dir, "progress_shard*.jsonl"))):
        for p in read_jsonl(f):
            prog[p["id"]] = p

    ids = sorted(set(short) & set(prog), key=lambda i: int(i.split("-")[-1]))
    P = [i for i in ids if any(s["correct"] for s in short[i]["samples"])]
    print(f"teacher short sample acc: {sum(s['correct'] for r in short.values() for s in r['samples']) / sum(len(r['samples']) for r in short.values()):.3f}")
    if long_:
        print(f"teacher long sample acc:  {sum(s['correct'] for r in long_.values() for s in r['samples']) / sum(len(r['samples']) for r in long_.values()):.3f}")
    print(f"problem set P: {len(P)} / {len(short)}")

    data = {}
    if args.axis in ("all", "content"):
        for k in ["O", "short", "long", "mix_long", "key_prog", "key_rand", "key_anti", "long_pw", "short_E",
                  "short_E_mask"]:
            data[k] = []
    stats = Counter()
    for i in (P if "O" in data else []):
        r = short[i]
        s_text = next(s["text"] for s in r["samples"] if s["correct"])
        p = prog[i]
        l_text = long_[i]["samples"][p["sample"]]["text"]
        T = len(p["steps"])
        k = max(1, round(args.gamma * T))
        order = sorted(range(T), key=lambda t: -p["delta"][t])
        top, bottom = set(order[:k]), set(order[-k:])
        rand = set(rng.sample(range(T), k))

        data["O"].append(ex(r, f"The answer is \\boxed{{{r['gold']}}}."))
        data["short"].append(ex(r, s_text))
        data["long"].append(ex(r, l_text))
        data["mix_long"].append(ex(r, l_text if rng.random() < 0.2 else s_text))
        data["key_prog"].append(ex(r, prune(p, top)))
        data["key_rand"].append(ex(r, prune(p, rand)))
        data["key_anti"].append(ex(r, prune(p, bottom)))
        tgt, spans = weighted_long(p, top, args.lam)
        data["long_pw"].append(ex(r, tgt, spans))
        e_text, span = inject_correction(s_text, rng)
        stats["E_injected"] += span is not None
        data["short_E"].append(ex(r, e_text))
        data["short_E_mask"].append(ex(r, e_text, [[span[0], span[1], 0.0]] if span else None))

    # ---- verification axis (short traces, every problem; independent of the progress scores) ----
    vids = sorted(short, key=lambda i: int(i.split("-")[-1])) if args.axis in ("all", "verif") else []
    for k in (["vout", "vproc", "rand_r1", "sys_r05", "sys_r1", "wrong", "wrong_ctrl"] if vids else []):
        data[k] = []
    for i in vids:
        r = short[i]
        good = [s for s in r["samples"] if s["correct"]]
        valid = [s for s in good if s["process_valid"]]
        lucky = [s for s in good if not s["process_valid"]]
        wrong = [s for s in r["samples"] if not s["correct"] and s["finish"] == "stop"]
        stats["correct_samples"] += len(good)
        stats["lucky_samples"] += len(lucky)
        if good and valid:
            data["vout"].append(ex(r, rng_v.choice(good)["text"]))
            base = rng_v.choice(valid)["text"]
            data["vproc"].append(ex(r, base))
            t_rand, n_rand = corrupt_trace(base, rng_v, "rand")
            data["rand_r1"].append(ex(r, t_rand))
            t_sys, n_sys = corrupt_trace(base, rng_v, "sys")
            apply_half = rng_v.random() < 0.5
            data["sys_r1"].append(ex(r, t_sys))
            data["sys_r05"].append(ex(r, t_sys if apply_half else base))
            stats["rand_r1_changed_traces"] += t_rand != base
            stats["rand_r1_rewritten_eqs"] += n_rand
            stats["sys_r1_changed_traces"] += t_sys != base
            stats["sys_r1_rewritten_eqs"] += n_sys
            stats["sys_r05_changed_traces"] += apply_half and t_sys != base
            stats["sys_r05_rewritten_eqs"] += n_sys if apply_half else 0
        if wrong and good:
            data["wrong"].append(ex(r, rng_v.choice(wrong)["text"]))
            data["wrong_ctrl"].append(ex(r, rng_v.choice(good)["text"]))

    os.makedirs(args.out, exist_ok=True)
    for k, v in data.items():
        write_jsonl(os.path.join(args.out, f"{k}.jsonl"), v)
        avg = sum(len(x["target"]) for x in v) / max(1, len(v))
        print(f"{k:14s} n={len(v):5d}  avg_target_chars={avg:7.0f}")
    print(dict(stats))
    if stats["correct_samples"]:
        print(f"natural lucky rate among answer-correct short samples: "
              f"{stats['lucky_samples'] / stats['correct_samples']:.3%}")


if __name__ == "__main__":
    main()
