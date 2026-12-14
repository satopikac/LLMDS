"""Tier-B ablation and equal-token-budget datasets, derived from the main build in --out.

    python make_followup_data.py --teacher_dir ../results/llm/teacher --progress_dir ../results/llm/paired/progress \
        --out ../results/llm/paired/sft_data

    key_prog_g30/_g70, key_rand_g30/_g70   paragraph keep ratio gamma = 0.3 / 0.7 (main build: 0.5)
    long_pw_l0/_l05                        loss weight of low-progress paragraphs = 0.0 / 0.5 (main build: 0.1)
    short_E_p30                            correction injected into 30% of short traces (short_E: all of them)
    long_tb, key_prog_tb                   random subset whose target tokens match `short` (equal token budget)
"""
from __future__ import annotations

import argparse
import os
import random
import shutil
import subprocess
import sys
import tempfile

from transformers import AutoTokenizer

from common import ROOT, read_jsonl, write_jsonl

HERE = os.path.dirname(os.path.abspath(__file__))


def build(args, tmp, flag, value):
    out = os.path.join(tmp, f"{flag}_{value}")
    subprocess.run([sys.executable, os.path.join(HERE, "build_sft.py"), "--axis", "content", f"--{flag}", str(value),
                    "--teacher_dir", args.teacher_dir, "--progress_dir", args.progress_dir, "--out", out],
                   check=True, stdout=subprocess.DEVNULL)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher_dir", required=True)
    ap.add_argument("--progress_dir", required=True)
    ap.add_argument("--out", required=True, help="main sft_data directory (must already contain the main build)")
    ap.add_argument("--student", default=os.path.join(ROOT, "cache/models/Qwen2.5-0.5B"))
    args = ap.parse_args()
    dst = lambda name: os.path.join(args.out, f"{name}.jsonl")

    with tempfile.TemporaryDirectory() as tmp:
        for g, tag in ((0.3, "g30"), (0.7, "g70")):
            d = build(args, tmp, "gamma", g)
            for k in ("key_prog", "key_rand"):
                shutil.copy(os.path.join(d, f"{k}.jsonl"), dst(f"{k}_{tag}"))
        for lam, tag in ((0.0, "l0"), (0.5, "l05")):
            d = build(args, tmp, "lam", lam)
            shutil.copy(os.path.join(d, "long_pw.jsonl"), dst(f"long_pw_{tag}"))

    short, short_e = read_jsonl(dst("short")), {r["id"]: r for r in read_jsonl(dst("short_E"))}
    rng = random.Random(0)
    write_jsonl(dst("short_E_p30"), [short_e[r["id"]] if rng.random() < 0.3 else r for r in short])

    tok = AutoTokenizer.from_pretrained(args.student)
    n_tok = lambda rows: [len(tok(r["target"]).input_ids) + 1 for r in rows]
    budget = sum(n_tok(short))
    for k in ("long", "key_prog"):
        rows = read_jsonl(dst(k))
        rng = random.Random(1)
        rng.shuffle(rows)
        sub, total = [], 0
        for r, n in zip(rows, n_tok(rows)):
            if total >= budget:
                break
            sub.append(r)
            total += n
        write_jsonl(dst(f"{k}_tb"), sub)
        print(f"{k}_tb: {len(sub)} examples, {total} target tokens (short: {budget})")
    for k in ("key_prog_g30", "key_prog_g70", "key_rand_g30", "key_rand_g70", "long_pw_l0", "long_pw_l05", "short_E_p30"):
        print(f"{k}: {len(read_jsonl(dst(k)))} examples")


if __name__ == "__main__":
    main()
