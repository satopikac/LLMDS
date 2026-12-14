"""Train a small Transformer student on one supervision format and evaluate it.

Example:
    python train.py --fmt K --steps 12000 --seed 0 --out runs/K_s0
    python train.py --fmt F --corruption sys_local --rho 0.5 --out runs/F_sys_local_r0.5
    python train.py --fmt F --pw_lambda 0.1 --out runs/F_pw           # progress-weighted loss
    python train.py --fmt E --mask_err --out runs/E_mask              # no loss on injected errors
"""
from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import random
import time
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F

import task as T
from model import GPT, n_params

# token roles: prompt / normal target / redundant step (distractor or CHK) / injected wrong value
TAG_CODE = {"p": 0, "n": 1, "d": 2, "x": 3}
METRICS = ["correct", "process_valid", "step_acc", "faithful", "sys_adopt", "n_gen", "n_wait"]


def _gen_chunk(job):
    a, n, seed = job
    rng = random.Random(seed)
    seqs, tags, n_corrupt = [], [], 0
    for _ in range(n):
        pb = T.sample_problem(rng, (a["depth_lo"], a["depth_hi"]), (a["distract_lo"], a["distract_hi"]))
        corr = a["corruption"] if (a["corruption"] != "none" and rng.random() < a["rho"]) else "none"
        n_corrupt += corr != "none"
        sol, tg = T.solution(pb, a["fmt"], rng, corruption=corr, err_rate=a["err_rate"])
        prompt = [T.BOS] + T.encode(T.problem_tokens(pb)) + [T.SEP]
        seqs.append(prompt + T.encode(sol) + [T.EOS])
        tags.append([0] * len(prompt) + [TAG_CODE[t] for t in tg] + [1])
    return seqs, tags, n_corrupt


def build_dataset(args, seed, workers=16):
    """Generate `n_train` distinct problems in parallel; returns uint8 token / tag matrices."""
    a = vars(args)
    chunk = max(2000, args.n_train // workers + 1)
    jobs, left, k = [], args.n_train, 0
    while left > 0:
        jobs.append((a, min(chunk, left), seed * 1_000_003 + k))
        left -= chunk
        k += 1
    with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:
        parts = pool.map(_gen_chunk, jobs)
    seqs = [s for p in parts for s in p[0]]
    tags = [t for p in parts for t in p[1]]
    n_corrupt = sum(p[2] for p in parts)
    L = max(len(s) for s in seqs)
    X = np.full((len(seqs), L), T.PAD, dtype=np.uint8)
    G = np.zeros((len(seqs), L), dtype=np.uint8)
    lens = np.zeros(len(seqs), dtype=np.int64)
    n_tgt = 0
    for i, (s, t) in enumerate(zip(seqs, tags)):
        X[i, :len(s)] = s
        G[i, :len(t)] = t
        lens[i] = len(s)
        n_tgt += len(t) - t.count(0)
    return X, G, lens, n_tgt / len(seqs), n_corrupt / len(seqs)


def make_eval_sets(args, seed=12345):
    """Three splits: in-distribution, deeper chains, more distractors."""
    rng = random.Random(seed)
    n = args.eval_n

    def batch(depth, dlo, dhi, k):
        return [T.gen_problem(rng, depth, rng.randint(dlo, dhi), rng.randint(2, 3)) for _ in range(k)]

    sets = {}
    for d in range(args.depth_lo, args.depth_hi + 1):
        sets[("id", d)] = batch(d, args.distract_lo, args.distract_hi, n)
    if not args.id_only:
        for d in range(args.depth_hi + 1, args.depth_hi + 5):
            sets[("ood_depth", d)] = batch(d, args.distract_lo, args.distract_hi, n // 2)
        for d in (4, 6, 8):
            if d <= args.depth_hi:
                sets[("ood_distract", d)] = batch(d, args.distract_hi + 2, args.distract_hi + 3, n // 2)
    return sets


def max_new_for(fmt, pbs):
    depth = max(pb.depth for pb in pbs)
    width = max(pb.depth + len(pb.distractors) for pb in pbs)
    if fmt == "O":
        return 4
    if fmt == "Kv":
        return 4 * depth + 6
    if fmt == "F":
        return 14 * width + 10
    if fmt == "E":
        return 20 * depth + 10
    return 10 * depth + 10


@torch.no_grad()
def evaluate(model, fmt, eval_sets, bs=600):
    model.eval()
    out = {}
    for key, pbs in eval_sets.items():
        agg = defaultdict(list)
        for i in range(0, len(pbs), bs):
            chunk = pbs[i:i + bs]
            prompts = [[T.BOS] + T.encode(T.problem_tokens(pb)) + [T.SEP] for pb in chunk]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gens = model.generate(prompts, max_new_for(fmt, chunk), T.EOS, T.PAD)
            for pb, g in zip(chunk, gens):
                r = T.score_solution(pb, T.decode(g))
                for k, v in r.items():
                    if v is not None:
                        agg[k].append(float(v))
        out[key] = {k: float(np.mean(v)) for k, v in agg.items()}
        out[key]["n"] = len(pbs)
    model.train()
    return out


@torch.no_grad()
def recovery_test(model, fmt, depths=(4, 5, 6, 7, 8), n_per=300, seed=777):
    """Force a wrong intermediate result on the dependency chain (in the student's own
    trace format) and let the student continue. 'clean' keeps the correct value."""
    if fmt not in ("K", "E", "C", "F"):
        return None
    prefix_fmt = "F" if fmt == "F" else "K"
    model.eval()
    res = {}
    for mode in ("clean", "error"):
        rng = random.Random(seed)
        agg = defaultdict(list)
        for d in depths:
            prompts, pbs = [], []
            for _ in range(n_per):
                pb = T.gen_problem(rng, d, rng.randint(1, 4), rng.randint(2, 3))
                toks, _ = T.solution(pb, prefix_fmt, rng, err_rate=0.0, chk_rate=0.0)
                target = pb.needed[d // 2]
                i = next(j for j in range(len(toks) - 1)
                         if toks[j] == target and toks[j + 1] == "=" and (j == 0 or toks[j - 1] == ";"))
                r = int(toks[i + 6])
                wrong = (r + rng.randrange(1, T.P)) % T.P
                pre = toks[:i + 6] + [str(r if mode == "clean" else wrong)]
                prompts.append([T.BOS] + T.encode(T.problem_tokens(pb)) + [T.SEP] + T.encode(pre))
                pbs.append(pb)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                gens = model.generate(prompts, max_new_for(fmt, pbs), T.EOS, T.PAD)
            for pb, g in zip(pbs, gens):
                toks = T.decode(g)
                r = T.score_solution(pb, toks)
                agg["correct"].append(float(r["correct"]))
                agg["wait_first"].append(float(len(toks) > 0 and toks[0] == "WAIT"))
        res[mode] = {k: float(np.mean(v)) for k, v in agg.items()}
    model.train()
    return res


def summarize(ev):
    s = {}
    for split in ("id", "ood_depth", "ood_distract"):
        keys = [k for k in ev if k[0] == split]
        for m in METRICS:
            vals = [ev[k][m] for k in keys if m in ev[k]]
            s[f"{split}_{m}"] = float(np.mean(vals)) if vals else None
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fmt", default="K", choices=T.FORMATS)
    ap.add_argument("--corruption", default="none", choices=T.CORRUPTIONS)
    ap.add_argument("--rho", type=float, default=0.0, help="fraction of traces corrupted")
    ap.add_argument("--err_rate", type=float, default=0.3, help="per-step error injection rate for E")
    ap.add_argument("--mask_err", action="store_true")
    ap.add_argument("--pw_lambda", type=float, default=1.0, help="loss weight of redundant steps (F)")
    ap.add_argument("--n_train", type=int, default=2_000_000)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--d", type=int, default=384)
    ap.add_argument("--layers", type=int, default=6)
    ap.add_argument("--heads", type=int, default=6)
    ap.add_argument("--depth_lo", type=int, default=2)
    ap.add_argument("--depth_hi", type=int, default=8)
    ap.add_argument("--distract_lo", type=int, default=1)
    ap.add_argument("--distract_hi", type=int, default=4)
    ap.add_argument("--eval_n", type=int, default=300)
    ap.add_argument("--id_only", action="store_true")
    ap.add_argument("--curve_every", type=int, default=2000)
    ap.add_argument("--recovery", action="store_true")
    ap.add_argument("--init", default=None, help="checkpoint to start from (skilled student)")
    ap.add_argument("--save_ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    if os.path.exists(os.path.join(args.out, "metrics.json")):
        print("exists, skip", args.out)
        return
    torch.manual_seed(args.seed)
    dev = "cuda"

    t0 = time.time()
    X, G, lens, tgt_per_ex, frac_corrupt = build_dataset(args, seed=args.seed + 1)
    X = torch.from_numpy(X).to(dev)
    G = torch.from_numpy(G).to(dev)
    lens = torch.from_numpy(lens).to(dev)
    tag_w = torch.tensor([0.0, 1.0, args.pw_lambda, 0.0 if args.mask_err else 1.0], device=dev)
    print(f"data {tuple(X.shape)} target_tok/ex={tgt_per_ex:.1f} corrupt={frac_corrupt:.3f} "
          f"({time.time()-t0:.1f}s)", flush=True)

    model = GPT(len(T.VOCAB), args.d, args.layers, args.heads, max_len=1024).to(dev)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=dev))
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=args.lr, betas=(0.9, 0.98), fused=True)
    warm = min(300, args.steps // 10)

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        prog = (s - warm) / max(1, args.steps - warm)
        return args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog)))

    crng = random.Random(999)
    curve_set = {("id", d): [T.gen_problem(crng, d, crng.randint(args.distract_lo, args.distract_hi), 2)
                             for _ in range(100)] for d in range(args.depth_lo, args.depth_hi + 1)}
    curve, loss_log = [], []
    run_loss = torch.zeros((), device=dev)
    n = X.shape[0]
    perm = torch.randperm(n, device=dev)
    ptr = 0
    model.train()
    for step in range(args.steps):
        if ptr + args.bs > n:
            perm, ptr = torch.randperm(n, device=dev), 0
        idx = perm[ptr:ptr + args.bs]
        ptr += args.bs
        L = int(lens[idx].max())
        xb = X[idx, :L].long()
        wb = tag_w[G[idx, :L].long()]
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(xb[:, :-1])
        ce = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), xb[:, 1:].reshape(-1), reduction="none")
        w = wb[:, 1:].reshape(-1)
        loss = (ce * w).sum() / w.sum().clamp(min=1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        run_loss += loss.detach()
        if (step + 1) % 500 == 0:
            loss_log.append(float(run_loss) / 500)
            run_loss.zero_()
            print(f"step {step+1} loss {loss_log[-1]:.4f} lr {lr_at(step):.2e} ({time.time()-t0:.0f}s)", flush=True)
        if args.curve_every and (step + 1) % args.curve_every == 0 and step + 1 < args.steps:
            ev = evaluate(model, args.fmt, curve_set)
            curve.append({"step": step + 1, "id_correct": float(np.mean([ev[k]["correct"] for k in ev]))})
            print("curve", curve[-1], flush=True)

    ev = evaluate(model, args.fmt, make_eval_sets(args))
    summ = summarize(ev)
    curve.append({"step": args.steps, "id_correct": summ["id_correct"]})
    result = {
        "config": vars(args),
        "n_params": n_params(model),
        "target_tokens_per_example": tgt_per_ex,
        "train_target_tokens_total": float(tgt_per_ex * args.bs * args.steps),
        "epochs": args.bs * args.steps / args.n_train,
        "frac_corrupt": frac_corrupt,
        "loss_log": loss_log,
        "summary": summ,
        "per_split": {f"{k[0]}/{k[1]}": v for k, v in ev.items()},
        "curve": curve,
        "wall_time_s": time.time() - t0,
    }
    if args.recovery:
        result["recovery"] = recovery_test(model, args.fmt)
    if args.save_ckpt:
        torch.save(model.state_dict(), os.path.join(args.out, "model.pt"))
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps(summ, indent=1))
    if result.get("recovery"):
        print("recovery", result["recovery"])


if __name__ == "__main__":
    main()
