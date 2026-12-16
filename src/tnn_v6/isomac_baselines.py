"""
Baselines for TNN-VI Exp 29 Showdown:
  - M1_Pure_Static_GRU
  - M2_MultiTap_Delay_GRU_Ctrl
  - M3_IsoMAC_Dilated_TCN
  - M4_IsoMAC_Causal_Transformer

All 4 models support:
  - lesion_frac in {0.0, 0.3, 0.5} at lesion_step=4 without retraining
  - return_sequence=True
  - static-shape torch.cuda.CUDAGraph capture
"""
import math
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v5.stochastic_core import make_alive_mask


def make_head(H: int, r: int, d_out: int) -> nn.Module:
    if r <= 0:
        return nn.Linear(H, d_out)
    return nn.Sequential(nn.Linear(H, r), nn.SiLU(), nn.Linear(r, d_out))


class M1_Pure_Static_GRU(nn.Module):
    """Standard 1-step-per-token GRU with mid-inference hidden unit lesion."""

    def __init__(self, d_in: int, d_out: int, hidden: int = 44, static_steps: int = 6, out_hidden: int = 0):
        super().__init__()
        self.d_in, self.d_out, self.H = d_in, d_out, hidden
        self.static_steps = static_steps
        self.in_proj = nn.Linear(d_in, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.out = make_head(hidden, out_hidden, d_out)

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        h = torch.zeros(B, self.H, device=x.device, dtype=x.dtype)
        mask = None
        outs = []
        static_in = None if is_seq else F.silu(self.in_proj(x))
        seq_in = F.silu(self.in_proj(x)) if is_seq else None
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, x.device, x.dtype)
                h = h * mask
            inp = seq_in[:, t] if is_seq else static_in * (1.0 if t == 0 else 0.6)
            h = self.cell(inp, h)
            if mask is not None:
                h = h * mask
            if return_sequence or t == T - 1:
                outs.append(self.out(self.norm(h)))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class M2_MultiTap_Delay_GRU_Ctrl(nn.Module):
    """
    Non-spatial Multi-Tap Delay GRU control:
    Maintains a (B, L_buf, H) hidden ring buffer and reads 4 fixed taps {1, 3, 6, 10}
    via a learned multi-tap projection into the GRU (zero 3D geometry).
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        hidden: int = 26,
        l_buf: int = 12,
        taps: Sequence[int] = (1, 3, 6, 10),
        static_steps: int = 6,
        out_hidden: int = 0,
    ):
        super().__init__()
        self.d_in, self.d_out, self.H = d_in, d_out, hidden
        self.l_buf = l_buf
        self.taps = tuple(min(t, l_buf - 1) for t in taps)
        self.static_steps = static_steps
        self.in_proj = nn.Linear(d_in, hidden)
        self.tap_proj = nn.Linear(len(self.taps) * hidden, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.norm = nn.LayerNorm(hidden)
        self.out = make_head(hidden, out_hidden, d_out)

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        is_seq = x.dim() == 3
        B = x.shape[0]
        T = x.shape[1] if is_seq else self.static_steps
        h = torch.zeros(B, self.H, device=x.device, dtype=x.dtype)
        ring = torch.zeros(B, self.l_buf, self.H, device=x.device, dtype=x.dtype)
        mask = None
        outs = []
        static_in = None if is_seq else F.silu(self.in_proj(x))
        seq_in = F.silu(self.in_proj(x)) if is_seq else None
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, x.device, x.dtype)
                h = h * mask
                ring = ring * mask.unsqueeze(1)
            taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
            delay_ctx = F.silu(self.tap_proj(taps_cat))
            inp = (seq_in[:, t] if is_seq else static_in * (1.0 if t == 0 else 0.6)) + delay_ctx
            h = self.cell(inp, h)
            if mask is not None:
                h = h * mask
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            if return_sequence or t == T - 1:
                outs.append(self.out(self.norm(h)))
        return torch.stack(outs, dim=1) if return_sequence else outs[-1]


class _CausalDilatedBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.dilation = dilation
        self.pad_len = 2 * dilation  # kernel_size = 3 -> causal left pad = 2 * dilation
        self.norm = nn.LayerNorm(channels)
        self.conv_d = nn.Conv1d(channels, channels, kernel_size=3, dilation=dilation)
        self.pw = nn.Conv1d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor, tok_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, C, S)
        h = self.norm(x.transpose(1, 2)).transpose(1, 2)
        h = F.pad(h, (self.pad_len, 0))
        h = F.silu(self.conv_d(h))
        h = self.pw(h)
        out = x + h
        if tok_mask is not None:
            out = out * tok_mask
        return out


class M3_IsoMAC_Dilated_TCN(nn.Module):
    """
    Weight-shared causal dilated 1D residual conv stack (dilations 1, 2, 4, 8, kernel=3),
    iterated n_repeats times so params and analytical MACs match target budgets cleanly.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        channels: int = 20,
        n_repeats: int = 4,
        dilations: Sequence[int] = (1, 2, 4, 8),
        static_steps: int = 6,
        out_hidden: int = 0,
    ):
        super().__init__()
        self.d_in, self.d_out, self.C = d_in, d_out, channels
        self.n_repeats = n_repeats
        self.dilations = tuple(dilations)
        self.static_steps = static_steps
        self.in_proj = nn.Linear(d_in, channels)
        self.rep_emb = nn.Parameter(torch.randn(n_repeats, channels, 1) * 0.05)
        self.blocks = nn.ModuleList([_CausalDilatedBlock(channels, d) for d in self.dilations])
        self.out_norm = nn.LayerNorm(channels)
        self.out = make_head(channels, out_hidden, d_out)

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        is_seq = x.dim() == 3
        if not is_seq:
            x = x.unsqueeze(1).expand(-1, self.static_steps, -1)
        B, S, _ = x.shape
        h = F.silu(self.in_proj(x)).transpose(1, 2)                       # (B, C, S)

        tok_mask = None
        if lesion_frac > 0.0 and lesion_step < S:
            ch_mask = make_alive_mask(B, self.C, lesion_frac, lesion_seed, x.device, x.dtype)
            tok_mask = torch.ones(B, self.C, S, device=x.device, dtype=x.dtype)
            tok_mask[:, :, lesion_step:] = ch_mask.unsqueeze(-1)
            h = h * tok_mask

        for r in range(self.n_repeats):
            h = h + self.rep_emb[r].unsqueeze(0)
            if tok_mask is not None:
                h = h * tok_mask
            for blk in self.blocks:
                h = blk(h, tok_mask)

        ht = self.out_norm(h.transpose(1, 2))                             # (B, S, C)
        lg = self.out(ht)
        if is_seq:
            return lg if return_sequence else lg[:, -1]
        return lg.mean(1) if not return_sequence else lg


class M4_IsoMAC_Causal_Transformer(nn.Module):
    """
    Weight-shared causal Pre-LN Multi-Head Self-Attention + SiLU FFN
    with causal relative position bias, iterated loops times.
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        d_model: int = 24,
        n_heads: int = 2,
        loops: int = 5,
        max_len: int = 32,
        ffn_mult: int = 2,
        static_steps: int = 6,
        out_hidden: int = 0,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_in, self.d_out = d_in, d_out
        self.dm, self.nh, self.L = d_model, n_heads, loops
        self.max_len = max_len
        self.ffn_mult = ffn_mult
        self.static_steps = static_steps

        self.seq_proj = nn.Linear(d_in, d_model)
        self.pos = nn.Parameter(torch.randn(1, max_len, d_model) * 0.05)
        self.loop_emb = nn.Parameter(torch.randn(loops, d_model) * 0.05)
        self.rel_pos = nn.Parameter(torch.zeros(n_heads, max_len))

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.o = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff1 = nn.Linear(d_model, ffn_mult * d_model)
        self.ff2 = nn.Linear(ffn_mult * d_model, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.out = make_head(d_model, out_hidden, d_out)

    def _block(self, h: torch.Tensor, attn_bias: torch.Tensor, tok_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, S, dm = h.shape
        hd = dm // self.nh
        qkv = self.qkv(self.ln1(h)).view(B, S, 3, self.nh, hd)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(hd)) + attn_bias
        att = F.softmax(att, dim=-1)
        a = torch.matmul(att, v).transpose(1, 2).reshape(B, S, dm)
        h = h + self.o(a)
        if tok_mask is not None:
            h = h * tok_mask
        h = h + self.ff2(F.silu(self.ff1(self.ln2(h))))
        if tok_mask is not None:
            h = h * tok_mask
        return h

    def forward(
        self,
        x: torch.Tensor,
        return_sequence: bool = False,
        lesion_frac: float = 0.0,
        lesion_step: int = 4,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        is_seq = x.dim() == 3
        if not is_seq:
            x = x.unsqueeze(1).expand(-1, self.static_steps, -1)
        B, S, _ = x.shape
        h = self.seq_proj(x) + self.pos[:, :S]

        tok_mask = None
        if lesion_frac > 0.0 and lesion_step < S:
            ch_mask = make_alive_mask(B, self.dm, lesion_frac, lesion_seed, x.device, x.dtype)
            tok_mask = torch.ones(B, S, self.dm, device=x.device, dtype=x.dtype)
            tok_mask[:, lesion_step:] = ch_mask.unsqueeze(1)
            h = h * tok_mask

        idx = torch.arange(S, device=x.device)
        rel = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0, max=self.max_len - 1)
        causal_ok = idx.unsqueeze(1) >= idx.unsqueeze(0)
        attn_bias = self.rel_pos[:, rel].unsqueeze(0).masked_fill(~causal_ok.view(1, 1, S, S), -1e9)

        for l in range(self.L):
            h = self._block(h + self.loop_emb[l], attn_bias, tok_mask)
        h = self.out_norm(h)
        lg = self.out(h)
        if is_seq:
            return lg if return_sequence else lg[:, -1]
        return lg.mean(1) if not return_sequence else lg
