"""Tuned baselines for Exp 22 / 23: ResMLP, Static-GRU (+dropout), Looped-GRU, Looped-Transformer."""
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .myelinated_cell import make_alive_mask


def make_head(H: int, r: int, d_out: int) -> nn.Module:
    """Output head: direct Linear when r == 0, otherwise a Linear-SiLU-Linear bottleneck (fine budget control)."""
    if r <= 0:
        return nn.Linear(H, d_out)
    return nn.Sequential(nn.Linear(H, r), nn.SiLU(), nn.Linear(r, d_out))


class TunedResMLP(nn.Module):
    """Pre-LN + SiLU + residual MLP. Sequences are flattened (fixed T)."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 48, n_blocks: int = 2, seq_len: Optional[int] = None,
                 out_hidden: int = 0):
        super().__init__()
        self.seq_len = seq_len
        in_dim = d_in * seq_len if seq_len else d_in
        self.inp = nn.Linear(in_dim, hidden)
        self.norms = nn.ModuleList([nn.LayerNorm(hidden) for _ in range(n_blocks)])
        self.lins = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out = make_head(hidden, out_hidden, d_out)

    def forward(self, x, **_):
        if x.dim() == 3:
            x = x.flatten(1)
        h = F.silu(self.inp(x))
        for nm, ln in zip(self.norms, self.lins):
            h = h + F.silu(ln(nm(h)))
        return self.out(self.out_norm(h))


class TunedStaticGRU(nn.Module):
    """1-step-per-token GRU with optional recurrent unit dropout and mid-inference unit lesion."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 34, dropout_p: float = 0.0, static_steps: int = 6,
                 out_hidden: int = 0):
        super().__init__()
        self.d_in, self.d_out, self.H = d_in, d_out, hidden
        self.dropout_p = dropout_p
        self.static_steps = static_steps
        self.in_proj = nn.Linear(d_in, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.out = make_head(hidden, out_hidden, d_out)

    def forward(self, x, return_sequence: bool = False, lesion_frac: float = 0.0, lesion_step: int = 4,
                lesion_seed: int = 999, **_):
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        h = torch.zeros(B, self.H, device=x.device, dtype=x.dtype)
        drop = None
        if self.training and self.dropout_p > 0:
            drop = (torch.rand(B, self.H, device=x.device) > self.dropout_p).to(x.dtype) / (1.0 - self.dropout_p)
        mask = None
        outs = []
        static_in = None if is_seq else F.silu(self.in_proj(x))
        seq_in = F.silu(self.in_proj(x)) if is_seq else None
        for t in range(T):
            if lesion_frac > 0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, x.device, x.dtype)
                h = h * mask
            inp = seq_in[:, t] if is_seq else static_in * (1.0 if t == 0 else 0.6)
            h = self.cell(inp, h)
            if drop is not None:
                h = h * drop
            if mask is not None:
                h = h * mask
            if return_sequence or t == T - 1:
                outs.append(self.out(self.norm(h)))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class LoopedGRU(nn.Module):
    """Weight-shared GRU iterated K times per token (iso-MAC reference)."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 30, loops: int = 6, static_steps: int = 6,
                 out_hidden: int = 0):
        super().__init__()
        self.H, self.K = hidden, loops
        self.static_steps = static_steps
        self.in_proj = nn.Linear(d_in, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.step_emb = nn.Parameter(torch.randn(loops, hidden) * 0.1)
        self.norm = nn.LayerNorm(hidden)
        self.out = make_head(hidden, out_hidden, d_out)

    def forward(self, x, return_sequence: bool = False, **_):
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        h = torch.zeros(B, self.H, device=x.device, dtype=x.dtype)
        outs = []
        static_in = None if is_seq else F.silu(self.in_proj(x))
        seq_in = F.silu(self.in_proj(x)) if is_seq else None
        for t in range(T):
            inp = seq_in[:, t] if is_seq else static_in * (1.0 if t == 0 else 0.6)
            for k in range(self.K):
                h = self.cell(inp + self.step_emb[k], h)
            if return_sequence or t == T - 1:
                outs.append(self.out(self.norm(h)))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class LoopedTransformer(nn.Module):
    """Weight-shared pre-LN transformer block looped L times (Universal / looped transformer)."""

    def __init__(self, d_in: int, d_out: int, d_model: int = 24, n_heads: int = 2, loops: int = 4,
                 max_len: int = 32, n_slots: int = 6, ffn_mult: int = 2, out_hidden: int = 0):
        super().__init__()
        self.dm, self.nh, self.L = d_model, n_heads, loops
        self.n_slots = n_slots
        self.slot_in = math.ceil(d_in / n_slots)
        self.padded = self.slot_in * n_slots
        self.seq_proj = nn.Linear(d_in, d_model)
        self.slot_proj = nn.Linear(self.slot_in, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.05)
        self.loop_emb = nn.Parameter(torch.randn(loops, d_model) * 0.05)
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ffn_mult * d_model)
        self.ff2 = nn.Linear(ffn_mult * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.out = make_head(d_model, out_hidden, d_out)

    def _block(self, h, causal):
        B, S, dm = h.shape
        hd = dm // self.nh
        qkv = self.qkv(self.ln1(h)).view(B, S, 3, self.nh, hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=causal)
        h = h + self.o(a.transpose(1, 2).reshape(B, S, dm))
        return h + self.ff2(F.silu(self.ff1(self.ln2(h))))

    def forward(self, x, return_sequence: bool = False, **_):
        if x.dim() == 3:
            h = self.seq_proj(x) + self.pos[:, : x.shape[1]]
            causal = True
        else:
            xp = F.pad(x, (0, self.padded - x.shape[1])) if x.shape[1] < self.padded else x
            h = self.slot_proj(xp.view(x.shape[0], self.n_slots, self.slot_in)) + self.pos[:, : self.n_slots]
            causal = False
        for l in range(self.L):
            h = self._block(h + self.loop_emb[l], causal)
        h = self.out_norm(h)
        if x.dim() == 3:
            lg = self.out(h)
            return lg if return_sequence else lg[:, -1]
        return self.out(h.mean(1))
