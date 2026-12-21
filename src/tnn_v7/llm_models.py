"""
TNN-LLM Models for Exp 34 (Scratch Causal Micro-LMs, LM1..LM6)
and Exp 35 (Frozen GPT-2 124M + 64K Trainable Adapters/Sidecars, P0..P5).

All scratch LMs (LM1..LM6) implement:
  - forward(idx, lesion_frac=0.0, lesion_step=32) -> logits (B, T, V)
  - state_memory_kb(seq_len, batch_size=1, dtype_bytes=4) -> theoretical & measured KB
  - analytical_macs_per_token(seq_len=128) -> float
  - generate(prompt_ids, max_new_tokens, temperature=0.8, lesion_frac=0.0, lesion_step=32)

All GPT-2 Exp 35 models (P0..P5) enforce local_files_only=True and Window-32 causal masking
(0 <= i - j < 32) on P1..P5, with trainable parameters matched to 64,000 +/- 1.0%.
"""
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v5.stochastic_core import apply_lesion, make_alive_mask
from .spinor_chaos_core import TNNV7Core

EXP34_MODELS = (
    "LM1_Pure_GRU_LM",
    "LM2_MultiTap_Delay_GRU_LM",
    "LM3_IsoMAC_Causal_GPT_RoPE",
    "LM4_Windowed_GPT_RoPE",
    "LM5_Pure_TNN_VII_LM",
    "LM6_ExoCortex_WindowGPT_TNN_VII_LM",
)

EXP35_MODELS = (
    "P0_FullKV_GPT2_Ceiling",
    "P1_Window32_Frozen_GPT2",
    "P2_Window32_IsoParam_LoRA",
    "P3_Window32_GRU_Sidecar_Ctrl",
    "P4_Window32_0D_MultiTap_Sidecar_Ctrl",
    "P5_Window32_TNN_VII_Liquid_Sidecar",
)


# ------------------------------------------------------------------ Shared RoPE + SwiGLU Transformer Blocks
def _build_rope_cache(seq_len: int, head_dim: int, device: torch.device, dtype: torch.dtype, base: float = 10000.0):
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / float(half)))
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # (T, half)
    cos = freqs.cos().to(dtype).unsqueeze(0).unsqueeze(0)  # (1, 1, T, half)
    sin = freqs.sin().to(dtype).unsqueeze(0).unsqueeze(0)
    return cos, sin


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, n_heads, T, head_dim)
    half = x.shape[-1] // 2
    x1, x2 = x[..., :half], x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def _causal_window_mask(seq_len: int, window: Optional[int], device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
    ok = diff >= 0
    if window is not None:
        ok = ok & (diff < int(window))
    mask = torch.zeros((1, 1, seq_len, seq_len), device=device, dtype=dtype)
    mask = mask.masked_fill(~ok.view(1, 1, seq_len, seq_len), -1e4)
    return mask


class _RoPESwiGLUBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ff_hidden: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.dm = d_model
        self.nh = n_heads
        self.hd = d_model // n_heads
        assert self.hd % 2 == 0, "head_dim must be even for RoPE"

        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.wo = nn.Linear(d_model, d_model, bias=False)

        self.ln2 = nn.LayerNorm(d_model)
        self.w_gate = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_up = nn.Linear(d_model, ff_hidden, bias=False)
        self.w_down = nn.Linear(ff_hidden, d_model, bias=False)

    def forward(
        self,
        h: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor,
        tok_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, dm = h.shape
        qkv = self.qkv(self.ln1(h)).view(B, T, 3, self.nh, self.hd)
        q = _apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = _apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)

        att = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(float(self.hd)) + attn_mask
        att = F.softmax(att, dim=-1)
        a = torch.matmul(att, v).transpose(1, 2).reshape(B, T, dm)
        h = h + self.wo(a)
        if tok_mask is not None:
            h = h * tok_mask

        h2 = self.ln2(h)
        ff = self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        h = h + ff
        if tok_mask is not None:
            h = h * tok_mask
        return h


def _sample_from_logits(logits: torch.Tensor, temperature: float) -> torch.Tensor:
    if temperature <= 0.0:
        return logits.argmax(dim=-1, keepdim=True)
    probs = F.softmax(logits / float(temperature), dim=-1)
    return torch.multinomial(probs, num_samples=1)


# ------------------------------------------------------------------ Exp 34 Scratch Micro-LMs (LM1..LM6)
class LM1_Pure_GRU_LM(nn.Module):
    """Token Embed -> LayerNorm -> GRU -> LayerNorm -> Tied LM Head (O(1) state memory)."""

    def __init__(self, vocab_size: int, d_model: int = 64, hidden: int = 80, n_layers: int = 1):
        super().__init__()
        self.vocab_size = vocab_size
        self.dm = d_model
        self.H = hidden
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.cell = nn.GRUCell(d_model, hidden) if n_layers == 1 else None
        self.cells = nn.ModuleList(
            [nn.GRUCell(d_model if i == 0 else hidden, hidden) for i in range(n_layers)]
        ) if n_layers > 1 else None
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, d_model, bias=False) if hidden != d_model else None
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        B, T = idx.shape
        x = self.in_norm(self.tok_emb(idx))
        hs = [torch.zeros(B, self.H, device=idx.device, dtype=x.dtype) for _ in range(self.n_layers)]
        mask = None
        outs = []
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, idx.device, x.dtype)
                hs = [h * mask for h in hs]
            if self.n_layers == 1:
                hs[0] = self.cell(x[:, t], hs[0])
                if mask is not None:
                    hs[0] = hs[0] * mask
            else:
                inp = x[:, t]
                for li, c in enumerate(self.cells):
                    hs[li] = c(inp, hs[li])
                    if mask is not None:
                        hs[li] = hs[li] * mask
                    inp = hs[li]
            outs.append(self.out_norm(hs[-1]))
        h_seq = torch.stack(outs, dim=1)
        if self.out_proj is not None:
            h_seq = self.out_proj(h_seq)
        return F.linear(h_seq, self.tok_emb.weight, self.lm_bias)

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> Dict[str, Any]:
        h_state = torch.empty((batch_size, self.n_layers, self.H))
        kb = float(h_state.numel() * dtype_bytes / 1024.0)
        return {"theoretical_kb": kb, "measured_kb": kb, "is_constant_o1": True}

    def analytical_macs_per_token(self, seq_len: int = 128) -> float:
        m = 3.0 * (self.dm * self.H + self.H * self.H)
        if self.n_layers > 1:
            m += (self.n_layers - 1) * 3.0 * (2.0 * self.H * self.H)
        if self.out_proj is not None:
            m += float(self.H * self.dm)
        m += float(self.dm * self.vocab_size)
        return float(m)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        if max_new_tokens <= 0:
            return seq.squeeze(0) if was_1d else seq
        if lesion_frac > 0.0:
            for _ in range(max_new_tokens):
                logits = self.forward(seq, lesion_frac=lesion_frac, lesion_step=lesion_step)
                nxt = _sample_from_logits(logits[:, -1, :], temperature)
                seq = torch.cat([seq, nxt], dim=1)
            return seq.squeeze(0) if was_1d else seq

        B, T0 = seq.shape
        x = self.in_norm(self.tok_emb(seq))
        hs = [torch.zeros(B, self.H, device=seq.device, dtype=x.dtype) for _ in range(self.n_layers)]
        for t in range(T0):
            if self.n_layers == 1:
                hs[0] = self.cell(x[:, t], hs[0])
            else:
                inp = x[:, t]
                for li, c in enumerate(self.cells):
                    hs[li] = c(inp, hs[li])
                    inp = hs[li]

        def _head(h_top: torch.Tensor) -> torch.Tensor:
            h_n = self.out_norm(h_top)
            if self.out_proj is not None:
                h_n = self.out_proj(h_n)
            return F.linear(h_n, self.tok_emb.weight, self.lm_bias)

        logits_last = _head(hs[-1])
        for step in range(max_new_tokens):
            nxt = _sample_from_logits(logits_last, temperature)
            seq = torch.cat([seq, nxt], dim=1)
            if step + 1 < max_new_tokens:
                xt = self.in_norm(self.tok_emb(nxt[:, 0]))
                if self.n_layers == 1:
                    hs[0] = self.cell(xt, hs[0])
                else:
                    inp = xt
                    for li, c in enumerate(self.cells):
                        hs[li] = c(inp, hs[li])
                        inp = hs[li]
                logits_last = _head(hs[-1])
        return seq.squeeze(0) if was_1d else seq


class LM2_MultiTap_Delay_GRU_LM(nn.Module):
    """Non-spatial {1, 4, 12, 28} hidden ring-buffer (L_buf=32) projected into GRU (O(1) state memory)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 48,
        hidden: int = 56,
        l_buf: int = 32,
        taps: Sequence[int] = (1, 4, 12, 28),
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dm = d_model
        self.H = hidden
        self.l_buf = l_buf
        self.taps = tuple(min(t, l_buf - 1) for t in taps)
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.in_proj = nn.Linear(d_model, hidden)
        self.tap_proj = nn.Linear(len(self.taps) * hidden, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.out_norm = nn.LayerNorm(hidden)
        self.out_proj = nn.Linear(hidden, d_model, bias=False) if hidden != d_model else None
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def forward(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        B, T = idx.shape
        x = F.silu(self.in_proj(self.in_norm(self.tok_emb(idx))))
        h = torch.zeros(B, self.H, device=idx.device, dtype=x.dtype)
        ring = torch.zeros(B, self.l_buf, self.H, device=idx.device, dtype=x.dtype)
        mask = None
        outs = []
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, idx.device, x.dtype)
                h = h * mask
                ring = ring * mask.unsqueeze(1)
            taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
            inp = x[:, t] + F.silu(self.tap_proj(taps_cat))
            h = self.cell(inp, h)
            if mask is not None:
                h = h * mask
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            outs.append(self.out_norm(h))
        h_seq = torch.stack(outs, dim=1)
        if self.out_proj is not None:
            h_seq = self.out_proj(h_seq)
        return F.linear(h_seq, self.tok_emb.weight, self.lm_bias)

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> Dict[str, Any]:
        h_t = torch.empty((batch_size, self.H))
        r_t = torch.empty((batch_size, self.l_buf, self.H))
        kb = float((h_t.numel() + r_t.numel()) * dtype_bytes / 1024.0)
        return {"theoretical_kb": kb, "measured_kb": kb, "is_constant_o1": True}

    def analytical_macs_per_token(self, seq_len: int = 128) -> float:
        m = self.dm * self.H + len(self.taps) * self.H * self.H + 6.0 * self.H * self.H
        if self.out_proj is not None:
            m += float(self.H * self.dm)
        m += float(self.dm * self.vocab_size)
        return float(m)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        if max_new_tokens <= 0:
            return seq.squeeze(0) if was_1d else seq
        if lesion_frac > 0.0:
            for _ in range(max_new_tokens):
                logits = self.forward(seq, lesion_frac=lesion_frac, lesion_step=lesion_step)
                nxt = _sample_from_logits(logits[:, -1, :], temperature)
                seq = torch.cat([seq, nxt], dim=1)
            return seq.squeeze(0) if was_1d else seq

        B, T0 = seq.shape
        x = F.silu(self.in_proj(self.in_norm(self.tok_emb(seq))))
        h = torch.zeros(B, self.H, device=seq.device, dtype=x.dtype)
        ring = torch.zeros(B, self.l_buf, self.H, device=seq.device, dtype=x.dtype)
        for t in range(T0):
            taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
            h = self.cell(x[:, t] + F.silu(self.tap_proj(taps_cat)), h)
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)

        def _head(h_cur: torch.Tensor) -> torch.Tensor:
            h_n = self.out_norm(h_cur)
            if self.out_proj is not None:
                h_n = self.out_proj(h_n)
            return F.linear(h_n, self.tok_emb.weight, self.lm_bias)

        logits_last = _head(h)
        for step in range(max_new_tokens):
            nxt = _sample_from_logits(logits_last, temperature)
            seq = torch.cat([seq, nxt], dim=1)
            if step + 1 < max_new_tokens:
                xt = F.silu(self.in_proj(self.in_norm(self.tok_emb(nxt[:, 0]))))
                taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
                h = self.cell(xt + F.silu(self.tap_proj(taps_cat)), h)
                ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
                logits_last = _head(h)
        return seq.squeeze(0) if was_1d else seq


class _GPTBaseRoPE(nn.Module):
    """Shared RoPE + SwiGLU causal GPT backbone for LM3 (full KV) and LM4 (windowed KV)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        ff_hidden: int = 128,
        n_layers: int = 2,
        n_repeats: int = 1,
        window: Optional[int] = None,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dm = d_model
        self.nh = n_heads
        self.ff_hidden = ff_hidden
        self.n_layers = n_layers
        self.n_repeats = n_repeats
        self.window = window

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_RoPESwiGLUBlock(d_model, n_heads, ff_hidden) for _ in range(n_layers)])
        if n_repeats > 1:
            self.rep_emb = nn.Parameter(torch.randn(n_repeats, d_model) * 0.02)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def encode_hidden(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
    ) -> torch.Tensor:
        B, T = idx.shape
        h = self.tok_emb(idx)
        tok_mask = None
        if lesion_frac > 0.0 and lesion_step < T:
            ch_mask = make_alive_mask(B, self.dm, lesion_frac, lesion_seed, idx.device, h.dtype)
            tok_mask = torch.ones(B, T, self.dm, device=idx.device, dtype=h.dtype)
            tok_mask[:, lesion_step:] = ch_mask.unsqueeze(1)
            h = h * tok_mask

        cos, sin = _build_rope_cache(T, self.dm // self.nh, idx.device, h.dtype)
        mask = _causal_window_mask(T, self.window, idx.device, h.dtype)
        for r in range(self.n_repeats):
            if self.n_repeats > 1:
                h = h + self.rep_emb[r].view(1, 1, self.dm)
                if tok_mask is not None:
                    h = h * tok_mask
            for blk in self.blocks:
                h = blk(h, cos, sin, mask, tok_mask)
        return self.out_norm(h)

    def forward(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        h = self.encode_hidden(idx, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed)
        return F.linear(h, self.tok_emb.weight, self.lm_bias)

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> Dict[str, Any]:
        eff_len = seq_len if self.window is None else min(seq_len, self.window)
        depth = self.n_layers * self.n_repeats
        k_t = torch.empty((batch_size, depth, self.nh, eff_len, self.dm // self.nh))
        v_t = torch.empty((batch_size, depth, self.nh, eff_len, self.dm // self.nh))
        kb = float((k_t.numel() + v_t.numel()) * dtype_bytes / 1024.0)
        return {"theoretical_kb": kb, "measured_kb": kb, "is_constant_o1": (self.window is not None)}

    def analytical_macs_per_token(self, seq_len: int = 128) -> float:
        depth = self.n_layers * self.n_repeats
        eff_ctx = float(seq_len if self.window is None else min(seq_len, self.window))
        per_block = 4.0 * self.dm * self.dm + 3.0 * self.dm * self.ff_hidden + 2.0 * eff_ctx * self.dm
        return float(depth * per_block + self.dm * self.vocab_size)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        max_rf = None
        if self.window is not None and lesion_frac <= 0.0:
            max_rf = int(self.n_layers * self.n_repeats * (int(self.window) - 1) + 1)
        for _ in range(max_new_tokens):
            ctx = seq[:, -max_rf:] if (max_rf is not None and seq.shape[1] > max_rf) else seq
            logits = self.forward(ctx, lesion_frac=lesion_frac, lesion_step=lesion_step)
            nxt = _sample_from_logits(logits[:, -1, :], temperature)
            seq = torch.cat([seq, nxt], dim=1)
        return seq.squeeze(0) if was_1d else seq


class LM3_IsoMAC_Causal_GPT_RoPE(_GPTBaseRoPE):
    """Full causal attention RoPE + SwiGLU GPT matched in params and MACs to LM6."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        ff_hidden: int = 128,
        n_layers: int = 2,
        n_repeats: int = 1,
    ):
        super().__init__(vocab_size, d_model, n_heads, ff_hidden, n_layers, n_repeats, window=None)


class LM4_Windowed_GPT_RoPE(_GPTBaseRoPE):
    """Identical RoPE + SwiGLU GPT architecture to LM3 with sliding window W=16 (O(1) KV cache)."""

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        ff_hidden: int = 128,
        n_layers: int = 2,
        n_repeats: int = 1,
        window: int = 16,
    ):
        super().__init__(vocab_size, d_model, n_heads, ff_hidden, n_layers, n_repeats, window=window)


def core_step_macs_v7(core: TNNV7Core) -> float:
    """Analytical per-step MACs for TNNV7Core."""
    N, dh, dr = core.N, core.dh, core.d_r
    m = 0.0
    m += core.d_in * 2 * dh + 2 * N * dh
    m += 2 * N * dh * dr + N * N * dr
    # Slot-factorized 2-tap contraction
    if core.gather_mode == "pos_softmax":
        m += 2 * N * core.l_buf * dh + 4 * N * N
    elif core.gather_mode == "cos_wave":
        m += 2 * N * core.l_buf * dh + 4 * N * N * core.B_freq
    else:
        m += 4 * N * core.l_buf * dh + 6 * N * N * core.B_freq
    if core.contextual_pauli:
        m += core.d_in * 2 * core.B_freq + 8 * core.B_freq * N * core.cb
    if core.pos_mode == "dynamic":
        m += N * dh * 8 + N * N * 3
    m += 9 * N * dh * dh + N * dh * dh
    return float(m)


class LM5_Pure_TNN_VII_LM(nn.Module):
    """
    100% Pure TNN-VII autoregressive language model (zero self-attention, zero external GRU):
    Token Embed -> 3D S-Qubit Spinor-Wave + SNN-Genesis Phase Core (L_buf=32) -> LayerNorm -> Tied LM Head.
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_elements: int = 16,
        d_h: int = 32,
        l_buf: int = 32,
        d_r: int = 6,
        sigma_0: float = 0.35,
        phase_mode: str = "surprise_chaos",
        contextual_pauli: bool = False,
        quant_mode: str = "fp32",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dm = d_model
        self.quant_mode = quant_mode
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.core = TNNV7Core(
            d_in=d_model,
            d_out=vocab_size,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode="dynamic",
            gather_mode="complex_spinor",
            use_decohere=True,
            born_gate=True,
            contextual_pauli=contextual_pauli,
            phase_mode=phase_mode,
            sigma_0=sigma_0,
            d_r=d_r,
            with_readout=False,
        )
        self.out_proj = nn.Linear(2 * d_h, d_model)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def forward(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        **_,
    ) -> torch.Tensor:
        B, T = idx.shape
        qm = self.quant_mode if quant_mode is None else quant_mode
        x = self.in_norm(self.tok_emb(idx))
        ext_all = self.core.encode(x)
        ctx_all = self.core.encode_ctx(x)
        feats, _, _, _ = self.core.run_sequence(
            ext_all,
            ctx_all=ctx_all,
            is_seq=True,
            T=T,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            reconfig_on=True,
            quant_mode=qm,
            mode="features",
        )
        h_seq = self.out_norm(self.out_proj(feats))
        return F.linear(h_seq, self.tok_emb.weight, self.lm_bias)

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> Dict[str, Any]:
        st = self.core.init_state(batch_size)
        n_elem = sum(t.numel() for t in st.values())
        kb = float(n_elem * dtype_bytes / 1024.0)
        return {"theoretical_kb": kb, "measured_kb": kb, "is_constant_o1": True}

    def analytical_macs_per_token(self, seq_len: int = 128) -> float:
        m = core_step_macs_v7(self.core) + 2 * self.core.dh * self.dm + self.dm * self.vocab_size
        return float(m)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        if max_new_tokens <= 0:
            return seq.squeeze(0) if was_1d else seq
        if lesion_frac > 0.0:
            for _ in range(max_new_tokens):
                logits = self.forward(seq, lesion_frac=lesion_frac, lesion_step=lesion_step)
                nxt = _sample_from_logits(logits[:, -1, :], temperature)
                seq = torch.cat([seq, nxt], dim=1)
            return seq.squeeze(0) if was_1d else seq

        B, T0 = seq.shape
        x = self.in_norm(self.tok_emb(seq))
        ext_all = self.core.encode(x)
        ctx_all = self.core.encode_ctx(x)
        feats, _, st, _ = self.core.run_sequence(
            ext_all, ctx_all=ctx_all, is_seq=True, T=T0,
            reconfig_on=True, quant_mode=self.quant_mode, mode="features",
        )
        h_last = self.out_norm(self.out_proj(feats[:, -1, :]))
        logits_last = F.linear(h_last, self.tok_emb.weight, self.lm_bias)

        for step in range(max_new_tokens):
            nxt = _sample_from_logits(logits_last, temperature)
            seq = torch.cat([seq, nxt], dim=1)
            if step + 1 < max_new_tokens:
                xt = self.in_norm(self.tok_emb(nxt[:, 0]))
                ext_t = self.core.encode(xt)
                ctx_t = self.core.encode_ctx(xt)
                st = self.core.step(
                    st, ext_t, ctx_ang=ctx_t, reconfig_on=True,
                    t_step=T0 + step, quant_mode=self.quant_mode,
                )
                feat_t = self.core.pooled_feature(st["h"], None)
                h_last = self.out_norm(self.out_proj(feat_t))
                logits_last = F.linear(h_last, self.tok_emb.weight, self.lm_bias)
        return seq.squeeze(0) if was_1d else seq


class LM6_ExoCortex_WindowGPT_TNN_VII_LM(nn.Module):
    """
    ~68% Windowed (W=16) RoPE + SwiGLU local syntax cortex + ~32% 3D TNN-VII (L_buf=32)
    long-horizon spinor-wave memory fused via learned sigmoid gate -> Tied LM Head (O(1) state memory).
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int = 64,
        n_heads: int = 4,
        ff_hidden: int = 96,
        n_layers: int = 2,
        window: int = 16,
        n_elements: int = 12,
        d_h: int = 24,
        l_buf: int = 32,
        d_r: int = 6,
        sigma_0: float = 0.35,
        phase_mode: str = "surprise_chaos",
        contextual_pauli: bool = False,
        quant_mode: str = "fp32",
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.dm = d_model
        self.nh = n_heads
        self.ff_hidden = ff_hidden
        self.n_layers = n_layers
        self.window = window
        self.quant_mode = quant_mode

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([_RoPESwiGLUBlock(d_model, n_heads, ff_hidden) for _ in range(n_layers)])
        self.win_norm = nn.LayerNorm(d_model)

        self.core = TNNV7Core(
            d_in=d_model,
            d_out=vocab_size,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode="dynamic",
            gather_mode="complex_spinor",
            use_decohere=True,
            born_gate=True,
            contextual_pauli=contextual_pauli,
            phase_mode=phase_mode,
            sigma_0=sigma_0,
            d_r=d_r,
            with_readout=False,
        )
        self.u_proj = nn.Linear(2 * d_h, d_model)
        self.fuse_gate = nn.Linear(d_model + 2 * d_h, 1)
        self.out_norm = nn.LayerNorm(d_model)
        self.lm_bias = nn.Parameter(torch.zeros(vocab_size))

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def tnn_param_share(self) -> float:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        sub = sum(
            p.numel()
            for n, p in self.named_parameters()
            if p.requires_grad and n.startswith(("core.", "u_proj.", "fuse_gate."))
        )
        return float(sub) / float(max(1, tot))

    def forward(
        self,
        idx: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        **_,
    ) -> torch.Tensor:
        B, T = idx.shape
        qm = self.quant_mode if quant_mode is None else quant_mode
        x_emb = self.tok_emb(idx)

        # 1. Parallel Windowed (W=16) RoPE + SwiGLU local syntax cortex
        tok_mask = None
        h_w = x_emb
        if lesion_frac > 0.0 and lesion_step < T:
            ch_mask = make_alive_mask(B, self.dm, lesion_frac, lesion_seed, idx.device, x_emb.dtype)
            tok_mask = torch.ones(B, T, self.dm, device=idx.device, dtype=x_emb.dtype)
            tok_mask[:, lesion_step:] = ch_mask.unsqueeze(1)
            h_w = h_w * tok_mask

        cos, sin = _build_rope_cache(T, self.dm // self.nh, idx.device, x_emb.dtype)
        mask = _causal_window_mask(T, self.window, idx.device, x_emb.dtype)
        for blk in self.blocks:
            h_w = blk(h_w, cos, sin, mask, tok_mask)
        h_w = self.win_norm(h_w)

        # 2. Recurrent 3D TNN-VII Spinor-Wave + Surprise-Chaos long-horizon core
        ext_all = self.core.encode(x_emb)
        ctx_all = self.core.encode_ctx(x_emb)
        feat_seq, _, _, _ = self.core.run_sequence(
            ext_all,
            ctx_all=ctx_all,
            is_seq=True,
            T=T,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed + 2,
            reconfig_on=True,
            quant_mode=qm,
            mode="features",
        )  # (B, T, 2*dh)

        u = self.u_proj(feat_seq)
        g = torch.sigmoid(self.fuse_gate(torch.cat([h_w, feat_seq], dim=-1)))
        fused = self.out_norm(h_w + g * u)
        return F.linear(fused, self.tok_emb.weight, self.lm_bias)

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> Dict[str, Any]:
        eff_len = min(seq_len, self.window)
        k_t = torch.empty((batch_size, self.n_layers, self.nh, eff_len, self.dm // self.nh))
        v_t = torch.empty((batch_size, self.n_layers, self.nh, eff_len, self.dm // self.nh))
        st = self.core.init_state(batch_size)
        n_elem = k_t.numel() + v_t.numel() + sum(t.numel() for t in st.values())
        kb = float(n_elem * dtype_bytes / 1024.0)
        return {"theoretical_kb": kb, "measured_kb": kb, "is_constant_o1": True}

    def analytical_macs_per_token(self, seq_len: int = 128) -> float:
        eff_ctx = float(min(seq_len, self.window))
        per_block = 4.0 * self.dm * self.dm + 3.0 * self.dm * self.ff_hidden + 2.0 * eff_ctx * self.dm
        m_win = self.n_layers * per_block
        m_core = core_step_macs_v7(self.core)
        m_fuse = 2 * self.core.dh * self.dm + (self.dm + 2 * self.core.dh) + self.dm * self.vocab_size
        return float(m_win + m_core + m_fuse)

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
        lesion_frac: float = 0.0,
        lesion_step: int = 32,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        if max_new_tokens <= 0:
            return seq.squeeze(0) if was_1d else seq
        if lesion_frac > 0.0:
            for _ in range(max_new_tokens):
                logits = self.forward(seq, lesion_frac=lesion_frac, lesion_step=lesion_step)
                nxt = _sample_from_logits(logits[:, -1, :], temperature)
                seq = torch.cat([seq, nxt], dim=1)
            return seq.squeeze(0) if was_1d else seq

        B, T0 = seq.shape
        max_rf = int(self.n_layers * (int(self.window) - 1) + 1)

        def _local_win_last(ids_ctx: torch.Tensor) -> torch.Tensor:
            hw = self.tok_emb(ids_ctx)
            Tc = ids_ctx.shape[1]
            cos, sin = _build_rope_cache(Tc, self.dm // self.nh, ids_ctx.device, hw.dtype)
            mask = _causal_window_mask(Tc, self.window, ids_ctx.device, hw.dtype)
            for blk in self.blocks:
                hw = blk(hw, cos, sin, mask, None)
            return self.win_norm(hw[:, -1, :])

        x_emb0 = self.tok_emb(seq)
        ext_all = self.core.encode(x_emb0)
        ctx_all = self.core.encode_ctx(x_emb0)
        feats, _, st, _ = self.core.run_sequence(
            ext_all, ctx_all=ctx_all, is_seq=True, T=T0,
            reconfig_on=True, quant_mode=self.quant_mode, mode="features",
        )
        feat_last = feats[:, -1, :]
        hw_last = _local_win_last(seq[:, -max_rf:] if T0 > max_rf else seq)
        u0 = self.u_proj(feat_last)
        g0 = torch.sigmoid(self.fuse_gate(torch.cat([hw_last, feat_last], dim=-1)))
        logits_last = F.linear(self.out_norm(hw_last + g0 * u0), self.tok_emb.weight, self.lm_bias)

        for step in range(max_new_tokens):
            nxt = _sample_from_logits(logits_last, temperature)
            seq = torch.cat([seq, nxt], dim=1)
            if step + 1 < max_new_tokens:
                x_emb_t = self.tok_emb(nxt[:, 0])
                ext_t = self.core.encode(x_emb_t)
                ctx_t = self.core.encode_ctx(x_emb_t)
                st = self.core.step(
                    st, ext_t, ctx_ang=ctx_t, reconfig_on=True,
                    t_step=T0 + step, quant_mode=self.quant_mode,
                )
                feat_last = self.core.pooled_feature(st["h"], None)
                hw_last = _local_win_last(seq[:, -max_rf:] if seq.shape[1] > max_rf else seq)
                ut = self.u_proj(feat_last)
                gt = torch.sigmoid(self.fuse_gate(torch.cat([hw_last, feat_last], dim=-1)))
                logits_last = F.linear(self.out_norm(hw_last + gt * ut), self.tok_emb.weight, self.lm_bias)
        return seq.squeeze(0) if was_1d else seq


# ------------------------------------------------------------------ Exp 35 Pretrained Frozen GPT-2 (124M) + Sidecars/LoRA
def load_frozen_gpt2_bf16(device: Optional[torch.device] = None):
    """Loads frozen pretrained gpt2 (124M) offline in bf16 (on CUDA) or fp32 (on CPU) using eager attention."""
    from transformers import AutoModelForCausalLM

    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if dev.type == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True, attn_implementation="eager")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device=dev, dtype=dtype)
    return model


def _build_gpt2_causal_bias(max_pos: int, window: Optional[int], device: torch.device) -> torch.Tensor:
    """Builds boolean causal mask (1, 1, max_pos, max_pos), optionally banded to 0 <= i - j < window."""
    idx = torch.arange(max_pos, device=device)
    diff = idx.unsqueeze(1) - idx.unsqueeze(0)
    ok = diff >= 0
    if window is not None:
        ok = ok & (diff < int(window))
    return ok.view(1, 1, max_pos, max_pos)


def _patch_gpt2_causal_bias(gpt2_model: nn.Module, bias_mask: torch.Tensor) -> None:
    """Copies a boolean causal/window mask into every GPT-2 attention block's .attn.bias buffer."""
    for blk in gpt2_model.transformer.h:
        blk.attn.bias.copy_(bias_mask)


def _truncate_gpt2_pkv(past_key_values: Any, max_keep: int) -> Any:
    """Physically truncates GPT-2 past_key_values along sequence dim to max_keep tokens (O(1) KV cache)."""
    if past_key_values is None:
        return None
    # transformers >= 4.40 / 5.0 DynamicCache with .layers or .key_cache
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            if layer.keys is not None and layer.keys.shape[-2] > max_keep:
                layer.keys = layer.keys[:, :, -max_keep:, :].contiguous()
                layer.values = layer.values[:, :, -max_keep:, :].contiguous()
        return past_key_values
    if hasattr(past_key_values, "key_cache"):
        for i in range(len(past_key_values.key_cache)):
            if past_key_values.key_cache[i].shape[-2] > max_keep:
                past_key_values.key_cache[i] = past_key_values.key_cache[i][:, :, -max_keep:, :].contiguous()
                past_key_values.value_cache[i] = past_key_values.value_cache[i][:, :, -max_keep:, :].contiguous()
        if hasattr(past_key_values, "_seen_tokens"):
            past_key_values._seen_tokens = min(int(past_key_values._seen_tokens), max_keep)
        return past_key_values
    if isinstance(past_key_values, (tuple, list)):
        out = []
        for k, v in past_key_values:
            if k.shape[-2] > max_keep:
                k = k[:, :, -max_keep:, :].contiguous()
                v = v[:, :, -max_keep:, :].contiguous()
            out.append((k, v))
        return tuple(out)
    return past_key_values


class GPT2WindowBackbone(nn.Module):
    """
    Wraps a frozen GPT-2 (124M) instance for:
      - Full-KV forward (P0)
      - Window-32 causal masked hidden-state extraction (P1..P5)
      - Frozen lm_head projection from float32 sidecar-modified hidden states
      - Live O(1) Window-32 KV-cache token-by-token generation
    """

    def __init__(self, gpt2_model: Optional[nn.Module] = None, window: int = 32, device: Optional[torch.device] = None):
        super().__init__()
        self.gpt2 = gpt2_model if gpt2_model is not None else load_frozen_gpt2_bf16(device=device)
        self.window = int(window)
        self.d_model = int(self.gpt2.config.n_embd)
        self.vocab_size = int(self.gpt2.config.vocab_size)
        dev = self.device
        max_pos = int(self.gpt2.transformer.h[0].attn.bias.shape[-1])
        self.register_buffer("full_causal_bias", _build_gpt2_causal_bias(max_pos, None, dev), persistent=False)
        self.register_buffer("win_causal_bias", _build_gpt2_causal_bias(max_pos, self.window, dev), persistent=False)
        self._active_window_bias: Optional[bool] = None
        self._set_window_mask(True)

    def _set_window_mask(self, use_window: bool) -> None:
        if self._active_window_bias is use_window:
            return
        mask = self.win_causal_bias if use_window else self.full_causal_bias
        _patch_gpt2_causal_bias(self.gpt2, mask)
        self._active_window_bias = bool(use_window)

    @property
    def device(self) -> torch.device:
        return next(self.gpt2.parameters()).device

    @property
    def dtype(self) -> torch.dtype:
        return next(self.gpt2.parameters()).dtype

    @torch.no_grad()
    def forward_full_kv(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._set_window_mask(False)
        out = self.gpt2(input_ids=input_ids)
        return out.logits.float()

    @torch.no_grad()
    def extract_win32_hidden(self, input_ids: torch.Tensor) -> torch.Tensor:
        self._set_window_mask(True)
        out = self.gpt2.transformer(input_ids=input_ids)
        return out.last_hidden_state.float()

    def logits_from_hidden(self, h_tilde: torch.Tensor) -> torch.Tensor:
        return self.gpt2.lm_head(h_tilde.to(self.dtype)).float()

    @torch.no_grad()
    def forward_win32_logits(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.logits_from_hidden(self.extract_win32_hidden(input_ids))

    @torch.no_grad()
    def generate_win32_kv(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        sidecar: Optional[nn.Module] = None,
        temperature: float = 0.8,
        full_kv: bool = False,
    ) -> torch.Tensor:
        was_1d = prompt_ids.dim() == 1
        seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
        B, T0 = seq.shape
        dev = self.device

        # Prefill prompt
        if full_kv:
            self._set_window_mask(False)
            out = self.gpt2(input_ids=seq, use_cache=True)
            logits = out.logits[:, -1, :].float()
            pkv = out.past_key_values
        else:
            self._set_window_mask(True)
            out_t = self.gpt2.transformer(input_ids=seq, use_cache=True)
            h_prefill = out_t.last_hidden_state.float()
            pkv = _truncate_gpt2_pkv(out_t.past_key_values, self.window - 1)

            st_sidecar = None
            if sidecar is not None:
                h_tilde, st_sidecar = sidecar.run_sequence_with_state(h_prefill)
            else:
                h_tilde = h_prefill
            logits = self.logits_from_hidden(h_tilde[:, -1, :])

        cur_pos = T0
        for _ in range(max_new_tokens):
            nxt = _sample_from_logits(logits, temperature)
            seq = torch.cat([seq, nxt], dim=1)
            pos_ids = torch.full((B, 1), cur_pos % self.gpt2.config.max_position_embeddings, device=dev, dtype=torch.long)
            if full_kv:
                out = self.gpt2(input_ids=nxt, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
                logits = out.logits[:, -1, :].float()
                pkv = out.past_key_values
            else:
                out_t = self.gpt2.transformer(
                    input_ids=nxt, position_ids=pos_ids, past_key_values=pkv, use_cache=True
                )
                pkv = _truncate_gpt2_pkv(out_t.past_key_values, self.window - 1)
                h_step = out_t.last_hidden_state.float()
                if sidecar is not None:
                    h_step, st_sidecar = sidecar.step_hidden(h_step[:, 0], st_sidecar, t_step=cur_pos)
                    h_step = h_step.unsqueeze(1)
                logits = self.logits_from_hidden(h_step[:, 0, :])
            cur_pos += 1

        return seq.squeeze(0) if was_1d else seq


class LoRAConv1D(nn.Module):
    """Wraps frozen GPT-2 Conv1D (768 -> 2304 QKV) with trainable low-rank LoRA on Q & V."""

    def __init__(self, base_conv: nn.Module, r_q: int, r_v: int, alpha_scale: float = 2.0):
        super().__init__()
        self.base_conv = base_conv
        for p in self.base_conv.parameters():
            p.requires_grad_(False)
        nx = base_conv.weight.shape[0]
        nf = base_conv.nf
        assert nf == 3 * nx
        self.nx = nx
        self.r_q = int(r_q)
        self.r_v = int(r_v)
        self.scale_q = float(alpha_scale)
        self.scale_v = float(alpha_scale)

        if self.r_q > 0:
            self.lora_Aq = nn.Parameter(torch.randn(nx, self.r_q) * (1.0 / math.sqrt(float(nx))))
            self.lora_Bq = nn.Parameter(torch.zeros(self.r_q, nx))
        if self.r_v > 0:
            self.lora_Av = nn.Parameter(torch.randn(nx, self.r_v) * (1.0 / math.sqrt(float(nx))))
            self.lora_Bv = nn.Parameter(torch.zeros(self.r_v, nx))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_conv(x)
        dq = ((x.float() @ self.lora_Aq) @ self.lora_Bq) * self.scale_q if self.r_q > 0 else torch.zeros_like(out[..., :self.nx], dtype=torch.float32)
        dk = torch.zeros_like(out[..., :self.nx], dtype=torch.float32)
        dv = ((x.float() @ self.lora_Av) @ self.lora_Bv) * self.scale_v if self.r_v > 0 else torch.zeros_like(out[..., :self.nx], dtype=torch.float32)
        delta = torch.cat([dq, dk, dv], dim=-1).to(out.dtype)
        return out + delta


class GPT2Window32LoRAModel(nn.Module):
    """P2_Window32_IsoParam_LoRA: Frozen GPT-2 (Window-32) + 64,512 trainable Q/V LoRA params."""

    def __init__(
        self,
        window: int = 32,
        r_high: int = 2,
        r_low: int = 1,
        n_high_layers: int = 9,
        alpha_scale: float = 2.0,
        device: Optional[torch.device] = None,
    ):
        super().__init__()
        self.gpt2 = load_frozen_gpt2_bf16(device=device)
        self.window = int(window)
        dev = next(self.gpt2.parameters()).device
        max_pos = int(self.gpt2.transformer.h[0].attn.bias.shape[-1])
        _patch_gpt2_causal_bias(self.gpt2, _build_gpt2_causal_bias(max_pos, self.window, dev))
        for idx, blk in enumerate(self.gpt2.transformer.h):
            r = r_high if idx < n_high_layers else r_low
            wrapped = LoRAConv1D(blk.attn.c_attn, r_q=r, r_v=r, alpha_scale=alpha_scale).to(device=dev, dtype=torch.float32)
            # Keep base_conv in gpt2's native dtype (bf16 on CUDA) while LoRA params stay fp32
            wrapped.base_conv.to(dtype=next(self.gpt2.parameters()).dtype)
            blk.attn.c_attn = wrapped

    def forward(self, input_ids: torch.Tensor, **_) -> torch.Tensor:
        out = self.gpt2(input_ids=input_ids)
        return out.logits.float()


class GRUSidecar(nn.Module):
    """P3_Window32_GRU_Sidecar_Ctrl: 768 -> d_s -> GRUCell -> 768 gated residual."""

    def __init__(self, d_model: int = 768, d_s: int = 36):
        super().__init__()
        self.d_model = d_model
        self.ds = d_s
        self.down_proj = nn.Linear(d_model, d_s)
        self.in_norm = nn.LayerNorm(d_s)
        self.cell = nn.GRUCell(d_s, d_s)
        self.out_norm = nn.LayerNorm(d_s)
        self.up_proj = nn.Linear(d_s, d_model)
        nn.init.normal_(self.up_proj.weight, std=1e-3)
        nn.init.zeros_(self.up_proj.bias)
        self.res_gate = nn.Linear(2 * d_s, 1)

    def forward(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        out, _ = self.run_sequence_with_state(
            h_win32, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed
        )
        return out

    def run_sequence_with_state(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, T, _ = h_win32.shape
        x_ds = self.in_norm(self.down_proj(h_win32))
        h = torch.zeros(B, self.ds, device=h_win32.device, dtype=h_win32.dtype)
        mask = None
        feats = []
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.ds, lesion_frac, lesion_seed, h_win32.device, h_win32.dtype)
                h = h * mask
            h = self.cell(x_ds[:, t], h)
            if mask is not None:
                h = h * mask
            feats.append(self.out_norm(h))
        feat_seq = torch.stack(feats, dim=1)
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat_seq], dim=-1)))
        h_tilde = h_win32 + gamma * self.up_proj(feat_seq)
        return h_tilde, {"h": h, "mask": mask}

    def step_hidden(self, h_win_t: torch.Tensor, st: Dict[str, Any], t_step: int = 0) -> Tuple[torch.Tensor, Dict[str, Any]]:
        x_ds = self.in_norm(self.down_proj(h_win_t))
        h = self.cell(x_ds, st["h"])
        if st.get("mask") is not None:
            h = h * st["mask"]
        feat = self.out_norm(h)
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat], dim=-1)))
        return h_win_t + gamma * self.up_proj(feat), {"h": h, "mask": st.get("mask")}


class MultiTap0DSidecar(nn.Module):
    """P4_Window32_0D_MultiTap_Sidecar_Ctrl: 768 -> d_s -> non-spatial {1, 8, 24, 48} ring-buffer -> 768."""

    def __init__(
        self,
        d_model: int = 768,
        d_s: int = 34,
        hidden: Optional[int] = None,
        l_buf: int = 64,
        taps: Sequence[int] = (1, 8, 24, 48),
    ):
        super().__init__()
        self.d_model = d_model
        self.ds = d_s
        self.H = d_s if hidden is None else int(hidden)
        self.l_buf = l_buf
        self.taps = tuple(min(t, l_buf - 1) for t in taps)
        self.down_proj = nn.Linear(d_model, d_s)
        self.in_norm = nn.LayerNorm(d_s)
        self.in_to_h = nn.Linear(d_s, self.H) if self.H != d_s else None
        self.tap_proj = nn.Linear(len(self.taps) * self.H, self.H)
        self.cell = nn.GRUCell(self.H, self.H)
        self.out_norm = nn.LayerNorm(self.H)
        self.up_proj = nn.Linear(self.H, d_model)
        nn.init.normal_(self.up_proj.weight, std=1e-3)
        nn.init.zeros_(self.up_proj.bias)
        self.res_gate = nn.Linear(d_s + self.H, 1)

    def forward(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        **_,
    ) -> torch.Tensor:
        out, _ = self.run_sequence_with_state(
            h_win32, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed
        )
        return out

    def run_sequence_with_state(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, T, _ = h_win32.shape
        x_ds = self.in_norm(self.down_proj(h_win32))
        x_h = F.silu(self.in_to_h(x_ds)) if self.in_to_h is not None else x_ds
        h = torch.zeros(B, self.H, device=h_win32.device, dtype=h_win32.dtype)
        ring = torch.zeros(B, self.l_buf, self.H, device=h_win32.device, dtype=h_win32.dtype)
        mask = None
        feats = []
        for t in range(T):
            if lesion_frac > 0.0 and mask is None and t >= lesion_step:
                mask = make_alive_mask(B, self.H, lesion_frac, lesion_seed, h_win32.device, h_win32.dtype)
                h = h * mask
                ring = ring * mask.unsqueeze(1)
            taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
            inp = x_h[:, t] + F.silu(self.tap_proj(taps_cat))
            h = self.cell(inp, h)
            if mask is not None:
                h = h * mask
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            feats.append(self.out_norm(h))
        feat_seq = torch.stack(feats, dim=1)
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat_seq], dim=-1)))
        h_tilde = h_win32 + gamma * self.up_proj(feat_seq)
        return h_tilde, {"h": h, "ring": ring, "mask": mask}

    def step_hidden(self, h_win_t: torch.Tensor, st: Dict[str, Any], t_step: int = 0) -> Tuple[torch.Tensor, Dict[str, Any]]:
        x_ds = self.in_norm(self.down_proj(h_win_t))
        x_h = F.silu(self.in_to_h(x_ds)) if self.in_to_h is not None else x_ds
        ring = st["ring"]
        taps_cat = torch.cat([ring[:, tp] for tp in self.taps], dim=-1)
        h = self.cell(x_h + F.silu(self.tap_proj(taps_cat)), st["h"])
        if st.get("mask") is not None:
            h = h * st["mask"]
        ring_new = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
        feat = self.out_norm(h)
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat], dim=-1)))
        return h_win_t + gamma * self.up_proj(feat), {"h": h, "ring": ring_new, "mask": st.get("mask")}


class TNNVIISidecar(nn.Module):
    """
    P5_Window32_TNN_VII_Liquid_Sidecar:
    768 -> d_s -> TNNV7Core (3D S-Qubit Spinor-Wave + SNN-Genesis Surprise-Chaos, L_buf=64) -> d_bot -> 768.
    Supports 4-bit delay quantization dithering and 30%/50% element lesion recovery.
    """

    def __init__(
        self,
        d_model: int = 768,
        d_s: int = 32,
        d_bot: int = 32,
        n_elements: int = 12,
        d_h: int = 16,
        l_buf: int = 64,
        d_r: int = 4,
        sigma_0: float = 0.35,
        phase_mode: str = "surprise_chaos",
        contextual_pauli: bool = False,
        quant_mode: str = "fp32",
    ):
        super().__init__()
        self.d_model = d_model
        self.ds = d_s
        self.dbot = d_bot
        self.quant_mode = quant_mode
        self.down_proj = nn.Linear(d_model, d_s)
        self.in_norm = nn.LayerNorm(d_s)
        self.core = TNNV7Core(
            d_in=d_s,
            d_out=1,
            n_elements=n_elements,
            d_h=d_h,
            l_buf=l_buf,
            pos_mode="dynamic",
            gather_mode="complex_spinor",
            use_decohere=True,
            born_gate=True,
            contextual_pauli=contextual_pauli,
            phase_mode=phase_mode,
            sigma_0=sigma_0,
            d_r=d_r,
            with_readout=False,
        )
        self.feat_proj = nn.Linear(2 * d_h, d_bot)
        self.up_proj = nn.Linear(d_bot, d_model)
        nn.init.normal_(self.up_proj.weight, std=1e-3)
        nn.init.zeros_(self.up_proj.bias)
        self.res_gate = nn.Linear(d_s + d_bot, 1)

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        self.core.set_epoch(ep, total_epochs)

    def forward(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        reconfig_on: bool = True,
        **_,
    ) -> torch.Tensor:
        out, _ = self.run_sequence_with_state(
            h_win32,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            quant_mode=quant_mode,
            reconfig_on=reconfig_on,
        )
        return out

    def run_sequence_with_state(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        reconfig_on: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        B, T, _ = h_win32.shape
        qm = self.quant_mode if quant_mode is None else quant_mode
        x_ds = self.in_norm(self.down_proj(h_win32))
        ext_all = self.core.encode(x_ds)
        ctx_all = self.core.encode_ctx(x_ds)
        feats, _, st, alive = self.core.run_sequence(
            ext_all,
            ctx_all=ctx_all,
            is_seq=True,
            T=T,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            reconfig_on=reconfig_on,
            quant_mode=qm,
            mode="features",
        )
        feat_seq = F.silu(self.feat_proj(feats))
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat_seq], dim=-1)))
        h_tilde = h_win32 + gamma * self.up_proj(feat_seq)
        return h_tilde, {"st": st, "alive": alive, "qm": qm, "reconfig_on": reconfig_on}

    def step_hidden(self, h_win_t: torch.Tensor, state_pkg: Dict[str, Any], t_step: int = 0) -> Tuple[torch.Tensor, Dict[str, Any]]:
        x_ds = self.in_norm(self.down_proj(h_win_t))
        alive = state_pkg.get("alive")
        ext = self.core.encode(x_ds)
        if alive is not None:
            ext = ext * alive.unsqueeze(-1)
        ctx_t = self.core.encode_ctx(x_ds)
        st = self.core.step(
            state_pkg["st"],
            ext,
            ctx_ang=ctx_t,
            alive=alive,
            reconfig_on=state_pkg.get("reconfig_on", True),
            t_step=t_step,
            quant_mode=state_pkg.get("qm", self.quant_mode),
        )
        feat = F.silu(self.feat_proj(self.core.pooled_feature(st["h"], alive)))
        gamma = torch.sigmoid(self.res_gate(torch.cat([x_ds, feat], dim=-1)))
        h_tilde = h_win_t + gamma * self.up_proj(feat)
        new_pkg = dict(state_pkg)
        new_pkg["st"] = st
        return h_tilde, new_pkg


class GPT2SidecarModel(nn.Module):
    """Combines a shared frozen GPT2WindowBackbone with a trainable sidecar (P3/P4/P5)."""

    def __init__(self, backbone: GPT2WindowBackbone, sidecar: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.sidecar = sidecar

    def set_epoch(self, ep: int, total_epochs: int) -> None:
        if hasattr(self.sidecar, "set_epoch"):
            self.sidecar.set_epoch(ep, total_epochs)

    def forward_from_cached_hidden(
        self,
        h_win32: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        reconfig_on: bool = True,
    ) -> torch.Tensor:
        h_tilde = self.sidecar(
            h_win32,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            quant_mode=quant_mode,
            reconfig_on=reconfig_on,
        )
        return self.backbone.logits_from_hidden(h_tilde)

    def forward(
        self,
        input_ids: torch.Tensor,
        lesion_frac: float = 0.0,
        lesion_step: int = 48,
        lesion_seed: int = 999,
        quant_mode: Optional[str] = None,
        reconfig_on: bool = True,
    ) -> torch.Tensor:
        h_win32 = self.backbone.extract_win32_hidden(input_ids)
        return self.forward_from_cached_hidden(
            h_win32,
            lesion_frac=lesion_frac,
            lesion_step=lesion_step,
            lesion_seed=lesion_seed,
            quant_mode=quant_mode,
            reconfig_on=reconfig_on,
        )

    @torch.no_grad()
    def generate(
        self,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 0.8,
    ) -> torch.Tensor:
        return self.backbone.generate_win32_kv(
            prompt_ids, max_new_tokens=max_new_tokens, sidecar=self.sidecar, temperature=temperature, full_kv=False
        )
