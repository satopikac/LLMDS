"""Full-parameter SFT of a small student on one supervision condition.

Every condition uses the same number of examples per optimizer step and the same number of epochs,
so all students receive the same number of updates; per-token loss weights come from char spans.

    python sft.py --data ../results/llm/sft_data/short.jsonl --out ../results/llm/ckpt/0.5B/short
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import ROOT, read_jsonl


def encode(tok, ex, max_len):
    p = tok(ex["prompt"]).input_ids
    enc = tok(ex["target"], return_offsets_mapping=True)
    t, offs = enc.input_ids + [tok.eos_token_id], enc.offset_mapping + [(len(ex["target"]), len(ex["target"]))]
    w = [1.0] * len(t)
    for s, e, wt in ex.get("spans", []):
        for j, (a, b) in enumerate(offs[:-1]):
            if a < e and b > s:
                w[j] = wt
    ids = (p + t)[:max_len]
    wts = ([0.0] * len(p) + w)[:max_len]
    return ids, wts


CHUNK = 4096


def weighted_ce(head, h, y, w):
    return (F.cross_entropy(head(h).float(), y, reduction="none") * w).sum()


def micro_batches(items, max_tokens):
    """Split a list of (ids, wts) into padded micro-batches under a token budget."""
    items = sorted(items, key=lambda x: len(x[0]))
    batch, out = [], []
    for it in items:
        if batch and (len(batch) + 1) * max(len(it[0]), len(batch[-1][0])) > max_tokens:
            out.append(batch)
            batch = []
        batch.append(it)
    if batch:
        out.append(batch)
    return out


def collate(batch, pad_id, dev):
    L = max(len(x[0]) for x in batch)
    ids = torch.full((len(batch), L), pad_id, dtype=torch.long)
    wts = torch.zeros((len(batch), L))
    att = torch.zeros((len(batch), L), dtype=torch.long)
    for i, (x, w) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        wts[i, :len(w)] = torch.tensor(w)
        att[i, :len(x)] = 1
    return ids.to(dev), wts.to(dev), att.to(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(ROOT, "cache/models/Qwen2.5-0.5B"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--examples_per_step", type=int, default=32)
    ap.add_argument("--max_tokens_per_micro", type=int, default=32768)
    ap.add_argument("--max_len", type=int, default=4608)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if os.path.exists(os.path.join(args.out, "train_stats.json")):
        print("exists, skip", args.out)
        return
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    dev = "cuda"
    tok = AutoTokenizer.from_pretrained(args.model)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    rows = read_jsonl(args.data)
    if args.limit:
        rows = rows[:args.limit]
    data = [encode(tok, r, args.max_len) for r in rows]
    n_tgt = sum(sum(1 for w in x[1] if w > 0) for x in data)
    print(f"{len(data)} examples, avg target tokens {n_tgt / len(data):.0f}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16,
                                                 attn_implementation="sdpa").to(dev)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0, fused=True)
    steps_per_epoch = math.ceil(len(data) / args.examples_per_step)
    total = steps_per_epoch * args.epochs
    warm = max(1, int(0.03 * total))

    def lr_at(s):
        if s < warm:
            return args.lr * (s + 1) / warm
        return args.lr * 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))

    step, t0, log = 0, time.time(), []
    model.train()
    for ep in range(args.epochs):
        order = list(range(len(data)))
        random.shuffle(order)
        for b in range(0, len(order), args.examples_per_step):
            group = [data[i] for i in order[b:b + args.examples_per_step]]
            denom = sum(sum(w) for _, w in group)
            for g in opt.param_groups:
                g["lr"] = lr_at(step)
            loss_sum = 0.0
            for mb in micro_batches(group, args.max_tokens_per_micro):
                ids, wts, att = collate(mb, pad_id, dev)
                h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, :-1]
                w = wts[:, 1:]
                sel = w > 0
                if not sel.any():
                    continue
                h, y, w = h[sel], ids[:, 1:][sel], w[sel]
                loss = sum(checkpoint(weighted_ce, model.lm_head, h[c:c + CHUNK], y[c:c + CHUNK], w[c:c + CHUNK],
                                      use_reentrant=False) for c in range(0, len(y), CHUNK)) / denom
                loss.backward()
                loss_sum += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            log.append(loss_sum)
            step += 1
            if step % 20 == 0 or step == total:
                print(f"ep {ep} step {step}/{total} loss {sum(log[-20:]) / len(log[-20:]):.4f} "
                      f"lr {lr_at(step):.2e} ({time.time() - t0:.0f}s)", flush=True)

    os.makedirs(args.out, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(args.out, safe_serialization=True)
    tok.save_pretrained(args.out)
    with open(os.path.join(args.out, "train_stats.json"), "w") as f:
        json.dump({"config": vars(args), "n_examples": len(data), "avg_target_tokens": n_tgt / len(data),
                   "train_target_tokens_total": n_tgt * args.epochs, "loss_log": log,
                   "wall_time_s": time.time() - t0}, f, indent=1)


if __name__ == "__main__":
    main()
