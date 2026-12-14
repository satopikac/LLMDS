"""Run SFT + evaluation for every supervision condition (Tier B).

    python run_llm_suite.py --student 0.5B                      # any GPU with enough free memory
    python run_llm_suite.py --student 1.5B --conds O,short,long,key_prog,short_E,vout,sys_r1 --gpus 2,3,4,5

Each job = sft.py (system python) followed by evaluate.py (vLLM venv) on the same GPU. A job starts on a GPU
from the pool once that GPU has --min_free_gb free and is not already running one of this scheduler's jobs.
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, ROOT)
from gpu_pool import claim, disk_free_gb, pick, user_threads  # noqa: E402

VLLM_PY = os.path.join(ROOT, "cache", "vllm-venv", "bin", "python")
RUNS = os.environ.get("LLMDS_RUN_DIR", os.path.join(ROOT, "results/llm"))
ALL = ["O", "short", "long", "mix_long", "key_prog", "key_rand", "key_anti", "long_pw", "short_E", "short_E_mask",
       "vout", "vproc", "rand_r1", "sys_r05", "sys_r1", "wrong", "wrong_ctrl"]
LONG = {"long", "mix_long", "key_prog", "key_rand", "key_anti", "long_pw"}


def is_long(cond):
    """Long-CoT conditions, including ablation variants such as key_prog_g30 or long_tb."""
    return cond in LONG or cond.startswith(("long_", "key_", "mix_long"))
MIN_FREE_GB = {"0.5B": 40, "1.5B": 60}
EVAL_GPU_MEM = {"0.5B": 0.3, "1.5B": 0.4}


def job_cmd(cond, student, seed, eval_subdir="eval", eval_max_tokens=None, save_text=False):
    tag = f"{cond}_s{seed}"
    ckpt = os.path.join(RUNS, "ckpt", student, tag)
    ev = os.path.join(RUNS, eval_subdir, student, f"{tag}.json")
    model = os.path.join(ROOT, "cache/models", f"Qwen2.5-{student}")
    micro = 32768 if student == "0.5B" else 16384
    sft = (f"{sys.executable} sft.py --model {model} --data {RUNS}/sft_data/{cond}.jsonl "
           f"--out {ckpt} --seed {seed} --max_tokens_per_micro {micro}")
    max_tok = eval_max_tokens or (4096 if is_long(cond) else 2048)
    evl = f"{VLLM_PY} evaluate.py --model {ckpt} --max_tokens {max_tok} --gpu_mem {EVAL_GPU_MEM[student]} --out {ev}"
    if is_long(cond):
        evl += " --think_prefix"
    if save_text:
        evl += " --save_text"
    # vLLM memory profiling fails if co-located jobs free memory during startup; retry a few times
    retry = f"for i in 1 2 3 4 5 6; do {evl} && exit 0; echo \"eval attempt $i failed\"; sleep 120; done; exit 1"
    return tag, ev, f"set -e; {sft}; {retry}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--student", default="0.5B")
    ap.add_argument("--conds", default=",".join(ALL))
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--gpus", default="auto", help="'auto' (all GPUs) or a comma-separated pool")
    ap.add_argument("--min_free_gb", type=float, default=None)
    ap.add_argument("--retries", type=int, default=2, help="re-queue a failed job this many times")
    ap.add_argument("--eval_subdir", default="eval", help="write evaluations under RUNS/<eval_subdir>/<student>")
    ap.add_argument("--eval_max_tokens", type=int, default=None, help="override the generation budget")
    ap.add_argument("--save_text", action="store_true", help="keep generations in the details files")
    ap.add_argument("--prune_ckpt", action="store_true", help="delete model weights once the evaluation is written")
    ap.add_argument("--min_disk_gb", type=float, default=15, help="do not start jobs below this much free disk")
    ap.add_argument("--max_threads", type=int, default=3000, help="do not start jobs while this user runs more threads")
    args = ap.parse_args()
    pool = None if args.gpus == "auto" else args.gpus.split(",")
    min_free = args.min_free_gb if args.min_free_gb is not None else MIN_FREE_GB.get(args.student, 60)

    queue, evals = [], {}
    for seed in [int(s) for s in args.seeds.split(",")]:
        for c in args.conds.split(","):
            tag, ev, cmd = job_cmd(c, args.student, seed, args.eval_subdir, args.eval_max_tokens, args.save_text)
            if not os.path.exists(ev):
                queue.append((tag, cmd))
                evals[tag] = ev
    # long-CoT jobs first: they take longest
    queue.sort(key=lambda j: not is_long(j[0].rsplit("_s", 1)[0]))
    print(f"{len(queue)} jobs, GPU pool {args.gpus}, min free {min_free:g} GiB", flush=True)
    logdir = os.path.join(RUNS, "logs", args.student if args.eval_subdir == "eval" else f"{args.student}_{args.eval_subdir}")
    os.makedirs(logdir, exist_ok=True)
    env_base = dict(os.environ, TRITON_LIBCUDA_PATH="/usr/local/cuda/compat/lib", VLLM_LOGGING_LEVEL="WARNING",
                    CUDA_DEVICE_ORDER="PCI_BUS_ID")
    running, attempts, failed = {}, {}, []
    disk_warned = False
    while queue or running:
        for g, (p, tag, cmd) in list(running.items()):
            if p.poll() is not None:
                print(f"[done rc={p.returncode}] {tag} (gpu{g})", flush=True)
                del running[g]
                weights = os.path.join(RUNS, "ckpt", args.student, tag, "model.safetensors")
                if p.returncode == 0 and args.prune_ckpt and os.path.exists(evals[tag]) and os.path.exists(weights):
                    os.remove(weights)
                    print(f"[pruned] {tag} weights", flush=True)
                if p.returncode != 0:
                    attempts[tag] = attempts.get(tag, 0) + 1
                    if attempts[tag] <= args.retries:
                        queue.append((tag, cmd))
                        print(f"[requeue {attempts[tag]}/{args.retries}] {tag}", flush=True)
                    else:
                        failed.append(tag)
        low_disk = disk_free_gb(RUNS) < args.min_disk_gb
        if low_disk and not disk_warned:
            print(f"[wait] free disk below {args.min_disk_gb:g} GiB; not starting new jobs", flush=True)
        disk_warned = low_disk
        if queue and not low_disk and user_threads() < args.max_threads:
            for g in pick(min_free, pool, exclude=running):
                if not queue:
                    break
                tag, cmd = queue.pop(0)
                claim(g)
                log = open(os.path.join(logdir, f"{tag}.log"), "a" if tag in attempts else "w")
                running[g] = (subprocess.Popen(["bash", "-c", cmd], cwd=HERE, stdout=log, stderr=subprocess.STDOUT,
                                               env=dict(env_base, CUDA_VISIBLE_DEVICES=g)), tag, cmd)
                print(f"[start gpu{g}] {tag}", flush=True)
        if queue or running:
            time.sleep(30)
    if failed:
        raise SystemExit(f"Failed jobs: {', '.join(failed)}")


if __name__ == "__main__":
    main()
