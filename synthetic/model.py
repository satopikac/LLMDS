"""Small decoder-only Transformer (RoPE, pre-LN) for the synthetic tier."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def rope_cache(max_len: int, head_dim: int, base: float = 10000.0, device=None):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    t = torch.arange(max_len, device=device).float()
    freqs = torch.outer(t, inv)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x, cos, sin):
    # x: (B, H, T, D); cos/sin: (B, 1, T, D/2)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    out = torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1)
    return out.flatten(-2)


class Block(nn.Module):
    def __init__(self, d, h, dropout):
        super().__init__()
        self.h = h
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, attn_mask):
        B, T, C = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, C // self.h).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if attn_mask is None:
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        x = x + self.drop(self.proj(y.transpose(1, 2).reshape(B, T, C)))
        return x + self.drop(self.mlp(self.ln2(x)))


class GPT(nn.Module):
    def __init__(self, vocab, d=384, n_layer=6, n_head=6, max_len=512, dropout=0.0):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.blocks = nn.ModuleList([Block(d, n_head, dropout) for _ in range(n_layer)])
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.head.weight = self.emb.weight
        cos, sin = rope_cache(max_len, d // n_head)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, valid=None):
        """idx: (B,T). valid: optional (B,T) bool for left-padded generation."""
        B, T = idx.shape
        if valid is None:
            pos = torch.arange(T, device=idx.device).expand(B, T)
            mask = None
        else:
            pos = (valid.long().cumsum(-1) - 1).clamp(min=0)
            causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
            mask = causal[None] & valid[:, None, :]
            mask = mask | torch.eye(T, dtype=torch.bool, device=idx.device)[None]
            mask = mask[:, None]
        cos, sin = self.cos[pos][:, None], self.sin[pos][:, None]
        x = self.emb(idx)
        for blk in self.blocks:
            x = blk(x, cos, sin, mask)
        return self.head(self.ln(x))

    @torch.no_grad()
    def generate(self, prompts, max_new, eos_id, pad_id):
        """Greedy decoding for a list of variable-length prompts (left padded)."""
        dev = self.emb.weight.device
        L = max(len(p) for p in prompts)
        idx = torch.full((len(prompts), L), pad_id, dtype=torch.long, device=dev)
        valid = torch.zeros_like(idx, dtype=torch.bool)
        for i, p in enumerate(prompts):
            idx[i, L - len(p):] = torch.tensor(p, device=dev)
            valid[i, L - len(p):] = True
        done = torch.zeros(len(prompts), dtype=torch.bool, device=dev)
        outs = []
        for _ in range(max_new):
            logits = self(idx, valid)[:, -1]
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, pad_id), nxt)
            outs.append(nxt)
            done |= nxt == eos_id
            idx = torch.cat([idx, nxt[:, None]], 1)
            valid = torch.cat([valid, (~done | (nxt == eos_id))[:, None]], 1)
            if done.all():
                break
        return torch.stack(outs, 1).tolist()


def n_params(model):
    return sum(p.numel() for p in model.parameters())
