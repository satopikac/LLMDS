"""Aggregate Tier-B results: tables, paired-bootstrap contrasts, figures.

    python analyze_llm.py --student 0.5B
Writes results/llm/report/{student}/summary.md and *.png
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np

from common import ROOT

RUNS = os.environ.get("LLMDS_RUN_DIR", os.path.join(ROOT, "results/llm"))

CONTENT = ["O", "short", "long", "mix_long", "key_prog", "key_rand", "key_anti", "long_pw", "short_E", "short_E_mask"]
VERIF = ["vout", "vproc", "rand_r1", "sys_r05", "sys_r1", "wrong", "wrong_ctrl"]
DATASETS = ["gsm8k_test", "svamp", "math500"]
# (A, B, hypothesis): test acc(A) - acc(B)
CONTRASTS = [
    ("short", "O", "H1 process content > outcome only"),
    ("long", "short", "H2 long vs short CoT (capacity)"),
    ("key_prog", "key_rand", "H2 progress-selected > random compression"),
    ("key_prog", "long", "H2 compressed vs full long"),
    ("key_anti", "key_rand", "H2 anti-progress control"),
    ("long_pw", "long", "H5 progress-weighted loss"),
    ("short_E", "short", "H3 error+correction traces"),
    ("short_E_mask", "short_E", "H3 masking the wrong value"),
    ("vproc", "vout", "H4 process verification > outcome verification"),
    ("rand_r1", "vproc", "H4 random local arithmetic errors (variance)"),
    ("sys_r1", "vproc", "H4 systematic errors rho=1 (bias)"),
    ("sys_r05", "vproc", "H4 systematic errors rho=0.5 (threshold)"),
    ("wrong", "wrong_ctrl", "H4 answer-wrong traces"),
]


def load(student):
    res = {}
    for f in glob.glob(os.path.join(RUNS, "eval", student, "*_s*.json")):
        if f.endswith("_details.json"):
            continue
        tag = os.path.basename(f)[:-5]
        cond, seed = tag.rsplit("_s", 1)
        r = json.load(open(f))
        det_f = f.replace(".json", "_details.json")
        r["_details"] = json.load(open(det_f)) if os.path.exists(det_f) else {}
        st = os.path.join(RUNS, "ckpt", student, tag, "train_stats.json")
        r["_train"] = json.load(open(st)) if os.path.exists(st) else {}
        res.setdefault(cond, {})[int(seed)] = r
    return res


def mean(res, cond, key_fn):
    vals = [key_fn(r) for r in res.get(cond, {}).values()]
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else None


def fmt(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.1f}" if pct else f"{x:.0f}"


def correct_vec(res, cond, ds):
    """Per-problem correctness averaged over seeds, aligned by id."""
    per = {}
    for r in res.get(cond, {}).values():
        for x in r["_details"].get(ds, []):
            per.setdefault(x["id"], []).append(float(x["correct"]))
    return {k: np.mean(v) for k, v in per.items()}


def paired_bootstrap(a, b, n_boot=10000, seed=0):
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    d = np.array([a[i] - b[i] for i in ids])
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    p = 2 * min((boots <= 0).mean(), (boots >= 0).mean())
    return d.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5), min(1.0, p)


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for k, i in enumerate(order):
        run = max(run, (len(ps) - k) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def table(res, conds):
    head = ("| cond | seeds | GSM8K | SVAMP | MATH500 | gen tok (GSM8K) | trunc | proc-valid | acc given valid "
            "| mul +1 | rec clean | rec error | drop | wait-after-err | train tgt tok (M) |")
    lines = [head, "|" + "---|" * (head.count("|") - 1)]
    for c in conds:
        if c not in res:
            continue
        g = lambda k, ds="gsm8k_test": mean(res, c, lambda r: r.get(ds, {}).get(k))
        rc = mean(res, c, lambda r: r.get("recovery", {}).get("clean", {}).get("acc"))
        re_ = mean(res, c, lambda r: r.get("recovery", {}).get("error", {}).get("acc"))
        wa = mean(res, c, lambda r: r.get("recovery", {}).get("error", {}).get("wait_after"))
        tt = mean(res, c, lambda r: r["_train"].get("train_target_tokens_total"))
        lines.append(f"| {c} | {len(res[c])} | {fmt(g('acc'))} | {fmt(g('acc', 'svamp'))} | {fmt(g('acc', 'math500'))} "
                     f"| {fmt(g('avg_tokens'), False)} | {fmt(g('truncated'))} | {fmt(g('process_valid'))} "
                     f"| {fmt(g('acc_given_valid'))} | {fmt(g('sys_adopt'))} | {fmt(rc)} | {fmt(re_)} "
                     f"| {fmt(rc - re_) if rc is not None and re_ is not None else '–'} | {fmt(wa)} "
                     f"| {f'{tt / 1e6:.1f}' if tt else '–'} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="0.5B")
    args = ap.parse_args()
    res = load(args.student)
    out = os.path.join(RUNS, "report", args.student)
    os.makedirs(out, exist_ok=True)
    md = [f"# Tier B results — student Qwen2.5-{args.student}\n",
          "Accuracies in %, greedy decoding. 'rec' = GSM8K recovery test (teacher prefix up to first equation, "
          "result kept vs corrupted). 'drop' = clean − error.\n",
          "## Content axis\n", table(res, CONTENT), "\n## Verification axis\n", table(res, VERIF), ""]

    md.append("## Paired contrasts (paired bootstrap over problems, Holm-corrected within dataset)\n")
    for ds in DATASETS:
        rows, ps = [], []
        for a, b, h in CONTRASTS:
            r = paired_bootstrap(correct_vec(res, a, ds), correct_vec(res, b, ds))
            if r:
                rows.append((a, b, h, *r))
                ps.append(r[3])
        if not rows:
            continue
        adj = holm(np.array(ps))
        md += [f"### {ds}\n", "| A − B | hypothesis | Δacc | 95% CI | p | p_holm |", "|---|---|---|---|---|---|"]
        for (a, b, h, d, lo, hi, p), pa in zip(rows, adj):
            md.append(f"| {a} − {b} | {h} | {100 * d:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3g} | {pa:.3g} |")
        md.append("")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(6.5, 4.5))
        for c in CONTENT + VERIF:
            x = mean(res, c, lambda r: r.get("gsm8k_test", {}).get("avg_tokens"))
            y = mean(res, c, lambda r: r.get("gsm8k_test", {}).get("acc"))
            if x is None:
                continue
            ax.scatter(x, 100 * y, c="C0" if c in CONTENT else "C1")
            ax.annotate(c, (x, 100 * y), fontsize=7, xytext=(3, 3), textcoords="offset points")
        ax.set_xscale("log")
        ax.set_xlabel("avg generated tokens (GSM8K)")
        ax.set_ylabel("GSM8K accuracy (%)")
        ax.set_title(f"Accuracy vs inference cost — {args.student}")
        fig.tight_layout()
        fig.savefig(os.path.join(out, "acc_vs_tokens.png"), dpi=150)
        plt.close(fig)

        cs = [c for c in CONTENT + VERIF if mean(res, c, lambda r: r.get("recovery", {}).get("clean", {}).get("acc"))]
        if cs:
            fig, ax = plt.subplots(figsize=(max(6, 0.6 * len(cs)), 4))
            xs = np.arange(len(cs))
            for k, (mode, off) in enumerate((("clean", -0.2), ("error", 0.2))):
                ax.bar(xs + off, [100 * mean(res, c, lambda r: r["recovery"][mode]["acc"]) for c in cs], 0.4,
                       label=mode)
            ax.set_xticks(xs)
            ax.set_xticklabels(cs, rotation=45, ha="right", fontsize=8)
            ax.set_ylabel("accuracy after prefix (%)")
            ax.legend()
            ax.set_title("Recovery from an injected arithmetic error")
            fig.tight_layout()
            fig.savefig(os.path.join(out, "recovery.png"), dpi=150)
            plt.close(fig)
    except ImportError:
        pass

    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n".join(md))
    print("\n".join(md))


if __name__ == "__main__":
    main()
