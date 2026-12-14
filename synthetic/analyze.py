"""Aggregate synthetic-tier runs into tables (markdown) and figures.

    python analyze.py            # reads ../results/synthetic, writes ../results/synthetic/report/
"""
from __future__ import annotations

import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "synthetic")
OUT = os.path.join(ROOT, "report")
A1_ORDER = ["O", "Kv", "S2", "K", "C", "E", "E_mask", "F", "F_pw"]
A1_LABEL = {"O": "O (answer)", "Kv": "Kv (values)", "S2": "S2 (merged)", "K": "K (key)", "C": "C (corrupt)",
            "E": "E (err+fix)", "E_mask": "E-mask", "F": "F (full)", "F_pw": "F-PW"}


def load(exp):
    runs = defaultdict(list)
    for f in glob.glob(os.path.join(ROOT, exp, "*", "metrics.json")):
        name = os.path.basename(os.path.dirname(f))
        cond = re.sub(r"_s\d+$", "", name)
        runs[cond].append(json.load(open(f)))
    return runs


def ms(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return float("nan"), float("nan")
    return float(np.mean(vals)), float(np.std(vals))


def fmt(m, s, pct=True):
    if np.isnan(m):
        return "–"
    return f"{100*m:.1f}±{100*s:.1f}" if pct else f"{m:.1f}"


def a1(lines):
    runs = load("A1")
    if not runs:
        return
    lines += ["## A1 监督内容", "",
              "| 条件 | seeds | ID 准确率 | OOD-干扰 | OOD-深度 | 过程有效率(ID) | 忠实度(ID) | 训练 token/题 | 推理 token/题 | 恢复: clean → error |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for c in A1_ORDER:
        if c not in runs:
            continue
        R = runs[c]
        g = lambda k: ms([r["summary"].get(k) for r in R])
        rec = [r.get("recovery") for r in R if r.get("recovery")]
        rec_s = (f"{100*np.mean([x['clean']['correct'] for x in rec]):.1f} → "
                 f"{100*np.mean([x['error']['correct'] for x in rec]):.1f}") if rec else "–"
        lines.append(f"| {A1_LABEL[c]} | {len(R)} | {fmt(*g('id_correct'))} | {fmt(*g('ood_distract_correct'))} | "
                     f"{fmt(*g('ood_depth_correct'))} | {fmt(*g('id_process_valid'))} | {fmt(*g('id_faithful'))} | "
                     f"{np.mean([r['target_tokens_per_example'] for r in R]):.1f} | {g('id_n_gen')[0]:.1f} | {rec_s} |")
    lines.append("")

    conds = [c for c in A1_ORDER if c in runs]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.3))
    x = np.arange(len(conds))
    for j, (k, lab) in enumerate([("id_correct", "ID"), ("ood_distract_correct", "OOD-distractors")]):
        m = [ms([r["summary"][k] for r in runs[c]]) for c in conds]
        axes[0].bar(x + (j - 0.5) * 0.38, [v[0] for v in m], 0.38, yerr=[v[1] for v in m], label=lab, capsize=2)
    axes[0].axhline(1 / 23, ls=":", c="gray", label="chance")
    axes[0].set_xticks(x, [A1_LABEL[c] for c in conds], rotation=40, ha="right")
    axes[0].set_ylabel("answer accuracy"); axes[0].set_title("A1: accuracy by supervision content"); axes[0].legend(fontsize=8)

    for c in conds:
        depths = sorted({int(k.split("/")[1]) for r in runs[c] for k in r["per_split"] if not k.startswith("ood_distract")})
        acc = [np.mean([r["per_split"].get(f"id/{d}", r["per_split"].get(f"ood_depth/{d}", {})).get("correct", np.nan)
                        for r in runs[c]]) for d in depths]
        axes[1].plot(depths, acc, marker="o", ms=3, label=A1_LABEL[c])
    axes[1].axvline(8.5, ls="--", c="gray"); axes[1].set_xlabel("reasoning depth (train: 2-8)")
    axes[1].set_ylabel("accuracy"); axes[1].set_title("accuracy vs depth"); axes[1].legend(fontsize=7, ncol=2)

    for c in conds:
        steps = [p["step"] for p in runs[c][0]["curve"]]
        acc = np.mean([[p["id_correct"] for p in r["curve"]] for r in runs[c] if len(r["curve"]) == len(steps)], 0)
        axes[2].plot(steps, acc, marker="o", ms=3, label=A1_LABEL[c])
    axes[2].set_xlabel("training step"); axes[2].set_ylabel("ID accuracy"); axes[2].set_title("learning curves")
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "A1_content.png"), dpi=140); plt.close()

    rc = [c for c in conds if any(r.get("recovery") for r in runs[c])]
    if rc:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        x = np.arange(len(rc))
        for j, mode in enumerate(["clean", "error"]):
            v = [ms([r["recovery"][mode]["correct"] for r in runs[c] if r.get("recovery")]) for c in rc]
            ax.bar(x + (j - 0.5) * 0.38, [a[0] for a in v], 0.38, yerr=[a[1] for a in v], capsize=2,
                   label=f"{mode} prefix")
        ax.set_xticks(x, [A1_LABEL[c] for c in rc]); ax.set_ylabel("final accuracy")
        ax.set_title("Recovery after an injected intermediate error"); ax.legend()
        plt.tight_layout(); plt.savefig(os.path.join(OUT, "A1_recovery.png"), dpi=140); plt.close()


def a2(lines):
    runs = load("A2")
    a1r = load("A1")
    if not runs:
        return
    lines += ["## A2 样本效率（ID 准确率，不同题目数）", "", "| 格式 | 5万 | 20万 | 200万 |", "|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(5.5, 3.8))
    for fmt_ in ("F", "K", "E"):
        pts = []
        for n, key in ((50, f"{fmt_}_n50k"), (200, f"{fmt_}_n200k")):
            if key in runs:
                pts.append((n * 1000, *ms([r["summary"]["id_correct"] for r in runs[key]])))
        if fmt_ in a1r:
            pts.append((2_000_000, *ms([r["summary"]["id_correct"] for r in a1r[fmt_]])))
        if pts:
            ax.errorbar([p[0] for p in pts], [p[1] for p in pts], yerr=[p[2] for p in pts], marker="o", capsize=3,
                        label=A1_LABEL[fmt_])
            cells = {p[0]: fmt(p[1], p[2]) for p in pts}
            lines.append(f"| {A1_LABEL[fmt_]} | {cells.get(50000, '–')} | {cells.get(200000, '–')} | {cells.get(2000000, '–')} |")
    ax.set_xscale("log"); ax.set_xlabel("distinct training problems"); ax.set_ylabel("ID accuracy")
    ax.set_title("A2: sample efficiency (12k steps each)"); ax.legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "A2_sample_efficiency.png"), dpi=140); plt.close()
    lines.append("")


def a3(lines, exp="A3", title="A3 过程正确性（F 格式，ρ = 被破坏轨迹比例）"):
    runs = load(exp)
    if not runs:
        return
    keyset = [k for k in runs if not k.startswith("pretrain")]
    lines += [f"## {title}", "",
              "| 先验 | 破坏类型 | ρ | 答案准确率 | 过程有效率 | 单步准确率 | 忠实度 | 系统性错误采纳率 |",
              "|---|---|---|---|---|---|---|---|"]

    def parse(k):
        m = re.match(r"(scratch|skilled)_(\w+?)_r([\d.]+)$", k)
        return m.group(1), m.group(2), float(m.group(3))

    rows = sorted((parse(k), k) for k in keyset)
    for (prior, corr, rho), k in rows:
        g = lambda key: ms([r["summary"].get(key) for r in runs[k]])
        lines.append(f"| {prior} | {corr} | {rho} | {fmt(*g('id_correct'))} | {fmt(*g('id_process_valid'))} | "
                     f"{fmt(*g('id_step_acc'))} | {fmt(*g('id_faithful'))} | {fmt(*g('id_sys_adopt'))} |")
    lines.append("")

    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for prior, ls in (("scratch", "-"), ("skilled", "--")):
        pts = sorted([(rho, k) for (p, corr, rho), k in rows if p == prior and corr in ("sys_local", "none")])
        rhos = [p[0] for p in pts]
        for ax, key, title in zip(axes, ["id_correct", "id_process_valid", "id_sys_adopt"],
                                  ["answer accuracy", "process validity", "systematic-error adoption"]):
            m = [ms([r["summary"].get(key) for r in runs[k]]) for _, k in pts]
            ax.errorbar(rhos, [v[0] for v in m], yerr=[v[1] for v in m], ls=ls, marker="o", capsize=3, label=prior)
            ax.set_title(f"sys_local: {title}"); ax.set_xlabel("ρ (fraction of corrupted traces)")
    axes[2].axvline(0.5, c="gray", ls=":"); axes[0].legend()
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"{exp}_sys_local.png"), dpi=140); plt.close()

    corrs = ["rand_local", "sys_local", "sys_unfaith", "sys_wrong"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, key, title in zip(axes, ["id_correct", "id_process_valid", "id_faithful"],
                              ["answer accuracy", "process validity", "faithfulness"]):
        x = np.arange(len(corrs))
        for j, (prior, rho) in enumerate([("scratch", 0.5), ("scratch", 1.0), ("skilled", 0.5), ("skilled", 1.0)]):
            v = [ms([r["summary"].get(key) for r in runs.get(f"{prior}_{c}_r{rho}", [])]) for c in corrs]
            ax.bar(x + (j - 1.5) * 0.2, [a[0] for a in v], 0.2, yerr=[a[1] for a in v], capsize=2,
                   label=f"{prior} ρ={rho}")
        clean = ms([r["summary"].get(key) for r in runs.get("scratch_none_r0.0", [])])[0]
        ax.axhline(clean, c="k", ls=":", label="clean (scratch)")
        ax.set_xticks(x, corrs, rotation=15); ax.set_title(title)
    axes[0].legend(fontsize=7)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, f"{exp}_corruption_types.png"), dpi=140); plt.close()


def first_step(curve, thr=0.5):
    return next((p["step"] for p in curve if p["id_correct"] >= thr), None)


def a1l(lines):
    runs, base = load("A1L"), load("A1")
    if not runs:
        return
    lines += ["## A1L 延长训练（30k 步）：区分“学得慢”与“学不会”", "",
              "| 条件 | seeds | ID | OOD-干扰 | OOD-深度 | 恢复: clean → error | 首次 ID≥50% 的步数（30k 训练） | 同上（A1，12k 训练） |",
              "|---|---|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for i, c in enumerate(["K", "E", "E_mask"]):
        if c not in runs:
            continue
        R = runs[c]
        g = lambda k: ms([r["summary"].get(k) for r in R])
        rec = [r["recovery"] for r in R if r.get("recovery")]
        rec_s = (f"{100*np.mean([x['clean']['correct'] for x in rec]):.1f} → "
                 f"{100*np.mean([x['error']['correct'] for x in rec]):.1f}") if rec else "–"
        fs = [first_step(r["curve"]) for r in R]
        fb = [first_step(r["curve"]) for r in base.get(c, [])]
        show = lambda v: ", ".join("—" if s is None else f"{s // 1000}k" for s in v) or "–"
        lines.append(f"| {A1_LABEL[c]} | {len(R)} | {fmt(*g('id_correct'))} | {fmt(*g('ood_distract_correct'))} | "
                     f"{fmt(*g('ood_depth_correct'))} | {rec_s} | {show(fs)} | {show(fb)} |")
        for r in R:
            ax.plot([p["step"] for p in r["curve"]], [p["id_correct"] for p in r["curve"]], c=f"C{i}", alpha=0.8,
                    label=A1_LABEL[c] if r is R[0] else None)
    ax.axvline(12000, ls="--", c="gray", lw=1)
    ax.text(12300, 0.05, "A1 budget", fontsize=8, color="gray")
    ax.set_xlabel("training step"); ax.set_ylabel("ID accuracy"); ax.set_title("A1L: delayed phase transitions")
    ax.legend(fontsize=8)
    plt.tight_layout(); plt.savefig(os.path.join(OUT, "A1L_curves.png"), dpi=140); plt.close()
    lines += ["", "“—” 表示训练结束时仍未达到 50%。", ""]


def aerr(lines):
    runs = load("Aerr")
    if not runs:
        return
    runs["E_e0.3"] = load("A1").get("E", [])
    lines += ["## 消融：E 格式的逐步错误注入率（A1 默认 0.3）", "",
              "| 错误率 | seeds | ID | OOD-干扰 | OOD-深度 | 恢复: clean → error | 训练 token/题 |", "|---|---|---|---|---|---|---|"]
    for k in sorted(runs, key=lambda k: float(k.split("_e")[1])):
        rs = runs[k]
        g = lambda key: fmt(*ms([r["summary"].get(key) for r in rs]))
        rec = [r.get("recovery") or {} for r in rs]
        rc = ms([x.get("clean", {}).get("correct") for x in rec])[0]
        re_ = ms([x.get("error", {}).get("correct") for x in rec])[0]
        rec_s = f"{100 * rc:.1f} → {100 * re_:.1f}" if not (np.isnan(rc) or np.isnan(re_)) else "–"
        tok = np.mean([r.get("target_tokens_per_example", 0) for r in rs])
        lines.append(f"| {k.split('_e')[1]} | {len(rs)} | {g('id_correct')} | {g('ood_distract_correct')} | "
                     f"{g('ood_depth_correct')} | {rec_s} | {tok:.1f} |")
    lines.append("")


def main():
    os.makedirs(OUT, exist_ok=True)
    lines = ["# Tier A 结果汇总（自动生成）", "", "均值±标准差（跨 seed），百分比。", ""]
    a1(lines)
    a1l(lines)
    a2(lines)
    a3(lines)
    a3(lines, "A3pw", "A3pw 过程正确性（F-PW 格式：冗余步骤损失权重 0.1，干净基线稳定）")
    aerr(lines)
    with open(os.path.join(OUT, "summary.md"), "w") as f:
        f.write("\n".join(lines))
    print("\n".join(lines))


if __name__ == "__main__":
    main()
