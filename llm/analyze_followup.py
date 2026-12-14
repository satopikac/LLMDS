"""Follow-up analyses: long-CoT re-evaluation with a larger budget, Tier-B ablations, equal-token budget.

    python analyze_followup.py
Writes RUNS/report/followup.md
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np

from analyze_llm import DATASETS, RUNS, correct_vec, fmt, holm, paired_bootstrap

LONG_CONDS = ["short", "long", "mix_long", "key_prog", "key_rand", "key_anti", "long_pw"]
REEVAL_CONTRASTS = [("long", "short"), ("key_prog", "key_rand"), ("key_prog", "long"), ("key_anti", "key_rand"),
                    ("long_pw", "long"), ("mix_long", "short")]
ABLATION_CONTRASTS = [
    ("key_prog_g30", "key_rand_g30", "progress vs random selection, gamma 0.3"),
    ("key_prog", "key_rand", "progress vs random selection, gamma 0.5 (main)"),
    ("key_prog_g70", "key_rand_g70", "progress vs random selection, gamma 0.7"),
    ("long_pw_l0", "long", "low-progress weight 0.0 vs full long"),
    ("long_pw", "long", "low-progress weight 0.1 (main) vs full long"),
    ("long_pw_l05", "long", "low-progress weight 0.5 vs full long"),
    ("short_E_p30", "short", "corrections in 30% of traces vs none"),
    ("short_E", "short", "corrections in all eligible traces (main) vs none"),
    ("long_tb", "short", "long CoT at short's token budget vs short"),
    ("key_prog_tb", "short", "key_prog at short's token budget vs short"),
    ("long_tb", "long", "long CoT: token-matched subset vs all problems"),
]


def load(subdir, student, with_text=False):
    res = {}
    for f in glob.glob(os.path.join(RUNS, subdir, student, "*_s*.json")):
        if f.endswith("_details.json"):
            continue
        tag = os.path.basename(f)[:-5]
        cond, seed = tag.rsplit("_s", 1)
        r = json.load(open(f))
        det = f.replace(".json", "_details.json")
        r["_details"] = json.load(open(det)) if os.path.exists(det) else {}
        if not with_text:
            for rows in r["_details"].values():
                for x in rows:
                    x.pop("text", None)
        res.setdefault(cond, {})[int(seed)] = r
    return res


def looping(text, probe=60, window=4000, min_repeats=3):
    """Heuristic: the tail of the generation repeats a span that already occurred several times."""
    tail = text[-window:]
    if len(tail) < probe * min_repeats:
        return False
    return tail.count(tail[-probe:]) >= min_repeats or tail.count(tail[-2 * probe:-probe]) >= min_repeats


def avg(res, cond, fn):
    v = [fn(r) for r in res.get(cond, {}).values()]
    v = [x for x in v if x is not None]
    return float(np.mean(v)) if v else None


def contrasts(res, pairs, ds):
    rows, ps = [], []
    for a, b, *h in pairs:
        if a not in res or b not in res:
            continue
        bt = paired_bootstrap(correct_vec(res, a, ds), correct_vec(res, b, ds))
        if bt:
            rows.append((a, b, h[0] if h else "", bt))
            ps.append(bt[3])
    adj = holm(np.array(ps)) if ps else []
    out = []
    for (a, b, h, (d, lo, hi, p)), pa in zip(rows, adj):
        out.append(f"| {a} − {b} | {h} | {100 * d:+.1f} | [{100 * lo:+.1f}, {100 * hi:+.1f}] | {p:.3g} | {pa:.3g} |")
    return out


def reeval_section(lines, student):
    new, old = load("eval_t12k", student, with_text=True), load("eval", student)
    conds = [c for c in LONG_CONDS if c in new]
    if not conds:
        return
    lines += [f"## Long-CoT re-evaluation, {student}: 4,096 vs 12,288 generated tokens", "",
              "GSM8K. 'loop' = share of truncated 12k generations whose tail repeats itself (heuristic).", "",
              "| cond | seeds | acc 4k | trunc 4k | acc 12k | trunc 12k | loop (of trunc) | gen tok 12k | SVAMP 12k | MATH500 12k |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        g = lambda res, ds, k: avg(res, c, lambda r: r.get(ds, {}).get(k))
        tr = [x for r in new[c].values() for x in r["_details"].get("gsm8k_test", []) if x["truncated"]]
        loop = sum(looping(x.get("text", "")) for x in tr) / len(tr) if tr else None
        lines.append(f"| {c} | {len(new[c])} | {fmt(g(old, 'gsm8k_test', 'acc'))} | {fmt(g(old, 'gsm8k_test', 'truncated'))} | "
                     f"{fmt(g(new, 'gsm8k_test', 'acc'))} | {fmt(g(new, 'gsm8k_test', 'truncated'))} | {fmt(loop)} | "
                     f"{fmt(g(new, 'gsm8k_test', 'avg_tokens'), pct=False)} | {fmt(g(new, 'svamp', 'acc'))} | "
                     f"{fmt(g(new, 'math500', 'acc'))} |")
    lines.append("")
    for ds in DATASETS:
        lines += [f"### {ds}, 12k budget (paired bootstrap, Holm within dataset)", "",
                  "| A − B | | Δacc | 95% CI | p | p_holm |", "|---|---|---|---|---|---|"]
        lines += contrasts(new, REEVAL_CONTRASTS, ds) + [""]


def ablation_section(lines, student="0.5B"):
    res = load("eval", student)
    conds = sorted({c for a, b, _ in ABLATION_CONTRASTS for c in (a, b)} & set(res))
    if not any(c in res for c, _, _ in ABLATION_CONTRASTS[:1] + ABLATION_CONTRASTS[3:4] + ABLATION_CONTRASTS[6:7]):
        return
    lines += [f"## Ablations and equal-token budget, {student} (main protocol: 4,096 / 2,048-token budget)", "",
              "| cond | seeds | GSM8K | SVAMP | MATH500 | trunc | rec clean | rec error | wait-after-err | train tgt tok (M) |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in conds:
        g = lambda fn: avg(res, c, fn)
        rec = lambda m, k: g(lambda r: r.get("recovery", {}).get(m, {}).get(k))
        tt = g(lambda r: (json.load(open(p)).get("train_target_tokens_total") if os.path.exists(
            p := os.path.join(RUNS, "ckpt", student, f"{c}_s{next(iter(res[c]))}", "train_stats.json")) else None))
        lines.append(f"| {c} | {len(res[c])} | {fmt(g(lambda r: r['gsm8k_test']['acc']))} | {fmt(g(lambda r: r['svamp']['acc']))} | "
                     f"{fmt(g(lambda r: r['math500']['acc']))} | {fmt(g(lambda r: r['gsm8k_test']['truncated']))} | "
                     f"{fmt(rec('clean', 'acc'))} | {fmt(rec('error', 'acc'))} | {fmt(rec('error', 'wait_after'))} | "
                     f"{tt / 1e6 if tt else 0:.1f} |")
    lines.append("")
    for ds in DATASETS:
        lines += [f"### {ds} (paired bootstrap, Holm within dataset)", "",
                  "| A − B | comparison | Δacc | 95% CI | p | p_holm |", "|---|---|---|---|---|---|"]
        lines += contrasts(res, ABLATION_CONTRASTS, ds) + [""]


def main():
    lines = ["# Tier B follow-up analyses (auto-generated)", ""]
    for st in ("0.5B", "1.5B"):
        reeval_section(lines, st)
    ablation_section(lines)
    out = os.path.join(RUNS, "report", "followup.md")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
