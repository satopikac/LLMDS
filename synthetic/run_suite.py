"""Schedule the synthetic-tier experiment grid over GPUs.

    python run_suite.py --exp A1 A2 A3 --gpus 0,1,2,3 --per_gpu 2
    python run_suite.py --exp A1 --dry   # print commands only

A1  supervision content: O / F / F-PW / K / Kv / S2 / E / E-mask / C   (3 seeds)
A2  sample efficiency: F / K / E with 50k and 200k distinct problems    (2 seeds)
A3  process correctness: corruption type x rate x prior skill (F format) (2 seeds)
A1L K / E / E-mask trained 2.5x longer (30k steps): separates "slower" from "worse"    (2 seeds)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from collections import Counter

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "..", "results", "synthetic")
sys.path.insert(0, os.path.join(ROOT, ".."))
from gpu_pool import claim, disk_free_gb, pick, user_threads  # noqa: E402


def a1_jobs(seeds=range(3)):
    conds = {
        "O": "--fmt O", "F": "--fmt F", "F_pw": "--fmt F --pw_lambda 0.1", "K": "--fmt K",
        "Kv": "--fmt Kv", "S2": "--fmt S2", "E": "--fmt E", "E_mask": "--fmt E --mask_err", "C": "--fmt C",
    }
    for seed in seeds:
        for name, flags in conds.items():
            yield f"A1/{name}_s{seed}", f"{flags} --seed {seed} --recovery", None


def a2_jobs():
    for seed in range(2):
        for n in (50_000, 200_000):
            for fmt in ("F", "K", "E"):
                yield f"A2/{fmt}_n{n // 1000}k_s{seed}", f"--fmt {fmt} --n_train {n} --seed {seed}", None


def a3_jobs(seeds=range(2), exp="A3", extra=""):
    """exp="A3pw" repeats the grid on F-PW (redundant steps down-weighted), whose clean baseline is stable."""
    base = f"--fmt F --steps 8000 --id_only --curve_every 0 {extra}".strip()
    grid = [("none", 0.0)]
    grid += [("sys_local", r) for r in (0.25, 0.4, 0.6, 0.8, 1.0)]
    grid += [(c, r) for c in ("rand_local", "sys_unfaith", "sys_wrong") for r in (0.5, 1.0)]
    for seed in seeds:
        pre = f"{exp}/pretrain_s{seed}"
        ckpt = os.path.join(RUNS, pre, "model.pt")
        yield pre, (f"--fmt F --depth_lo 1 --depth_hi 2 --steps 3000 --id_only --curve_every 0 "
                    f"--n_train 500000 --save_ckpt --seed {seed} {extra}").strip(), None
        for corr, rho in grid:
            tag = f"{corr}_r{rho}"
            yield f"{exp}/scratch_{tag}_s{seed}", f"{base} --corruption {corr} --rho {rho} --seed {seed}", None
            yield (f"{exp}/skilled_{tag}_s{seed}",
                   f"{base} --corruption {corr} --rho {rho} --seed {seed} --init {ckpt}", ckpt)


def a1l_jobs():
    conds = {"K": "--fmt K", "E": "--fmt E", "E_mask": "--fmt E --mask_err"}
    for seed in range(2):
        for name, flags in conds.items():
            yield f"A1L/{name}_s{seed}", f"{flags} --seed {seed} --steps 30000 --recovery", None


def aerr_jobs():
    """Ablation: per-step error-injection rate of the E (error + correction) format; A1 uses 0.3."""
    for seed in range(3):
        for r in (0.1, 0.5, 0.7):
            yield f"Aerr/E_e{r}_s{seed}", f"--fmt E --err_rate {r} --seed {seed} --recovery", None


EXPS = {"A1": a1_jobs, "A2": a2_jobs, "A3": a3_jobs, "A1L": a1l_jobs,
        "A1x": lambda: a1_jobs(range(3, 5)),
        "A3x": lambda: a3_jobs(range(2, 4)),
        "A3pw": lambda: a3_jobs(range(3), "A3pw", "--pw_lambda 0.1"),
        "Aerr": aerr_jobs}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", nargs="+", default=["A1"])
    ap.add_argument("--gpus", default="auto", help="'auto' (all GPUs) or a comma-separated pool")
    ap.add_argument("--per_gpu", type=int, default=2)
    ap.add_argument("--min_free_gb", type=float, default=16, help="free memory needed to start a job")
    ap.add_argument("--retries", type=int, default=2, help="re-queue a failed job (e.g. CUDA OOM next to LLM jobs) this many times")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()

    jobs = [j for e in args.exp for j in EXPS[e]()]
    jobs = [j for j in jobs if not os.path.exists(os.path.join(RUNS, j[0], "metrics.json"))]
    print(f"{len(jobs)} jobs pending", flush=True)
    if args.dry:
        for name, flags, dep in jobs:
            print(name, "|", flags, "| dep:", dep)
        return

    pool = None if args.gpus == "auto" else args.gpus.split(",")
    running = {}  # proc -> (job, gpu)
    queue = list(jobs)
    tries = Counter()
    failed = []
    while queue or running:
        for proc, (job, g) in list(running.items()):
            if proc.poll() is not None:
                output = os.path.join(RUNS, job[0], "metrics.json")
                complete = proc.returncode == 0 and os.path.isfile(output)
                print(f"[done rc={proc.returncode}] {job[0]}", flush=True)
                del running[proc]
                if not complete:
                    if tries[job[0]] < args.retries:
                        tries[job[0]] += 1
                        queue.append(job)
                        print(f"[requeue {tries[job[0]]}/{args.retries}] {job[0]}", flush=True)
                    else:
                        failed.append(job[0])
        blocked = False
        if queue and disk_free_gb(RUNS) >= 5 and user_threads() < 3000:
            load = Counter(g for _, g in running.values())
            for g in [g for g in pick(args.min_free_gb, pool, mine=load) for _ in range(args.per_gpu - load[g])]:
                k = next((i for i, j in enumerate(queue) if j[2] is None or os.path.exists(j[2])), None)
                if k is None:
                    blocked = True
                    break
                job = queue.pop(k)
                name, flags, _ = job
                claim(g)
                out = os.path.join(RUNS, name)
                os.makedirs(out, exist_ok=True)
                cmd = f"{sys.executable} train.py {flags} --out {out}"
                log = open(os.path.join(out, "train.log"), "w")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=g, CUDA_DEVICE_ORDER="PCI_BUS_ID")
                running[subprocess.Popen(cmd.split(), cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)] = (job, g)
                print(f"[start gpu{g}] {name}", flush=True)
        if queue and not running and blocked:
            missing = sorted({dep for _, _, dep in queue if dep and not os.path.exists(dep)})
            raise SystemExit(f"Blocked by missing prerequisite checkpoints: {missing}")
        if queue or running:
            time.sleep(10 if not queue else 20)
    if failed:
        raise SystemExit(f"Failed or incomplete jobs: {failed}")


if __name__ == "__main__":
    main()
