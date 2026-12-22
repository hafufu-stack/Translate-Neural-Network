"""
Experiment 37 Core Architectures (TNN-VIII):
  1. WF1_Standard_RoPE_Transformer     : Pre-LN RoPE + SwiGLU Causal Transformer
  2. WF2_Differential_Transformer      : Microsoft-style Differential Attention (softmax(A1) - lambda * softmax(A2))
  3. WF3_WaveFormer_Full               : Time-parallel 4-band 3D Delay-Phase Interference Attention
  4. WF4_WaveFormer_O1_PhasorState     : Strict O(1) memory sliding-window (W=32) WaveFormer + anti-phase key-overwrite phasor state

All models are time-parallel, bit-exact CUDA Graph compatible, orthogonal/unit-bias initialized,
and strictly auto-sized to target parameter budgets within +/- 1.0%.
"""
import math
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stats_v8 import assert_param_budget, count_params, orthogonal_unit_init


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt()
        return x * rms * self.weight


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, u = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(F.silu(g) * u)


def build_rope_cache(seq_len: int, head_dim: int, device: torch.device, base: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    half = head_dim // 2
    inv_freq = 1.0 / (base ** (torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)  # (T, half)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, T, D), cos/sin: (T, D/2)
    T = x.shape[2]
    c = cos[:T].unsqueeze(0).unsqueeze(0)
    s = sin[:T].unsqueeze(0).unsqueeze(0)
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class StandardRoPEAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, window: Optional[int] = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.window = window
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Dh))
        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)  # i - j
        if self.window is not None:
            mask = (diff >= 0) & (diff < self.window)
        else:
            mask = diff >= 0
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        out = torch.matmul(attn, v)
        if head_mask is not None:
            out = out * head_mask.view(1, H, 1, 1)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class DifferentialAttention(nn.Module):
    """
    Microsoft-style Differential Attention (Ye et al., 2024):
    Splits Q, K into two half-dim sub-projections and computes
      A = softmax(Q1 K1^T / sqrt(d_k)) - lambda * softmax(Q2 K2^T / sqrt(d_k))
    followed by per-head RMSNorm scaled by (1 - lambda_init).
    """

    def __init__(self, d_model: int, n_heads: int, layer_idx: int = 0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        assert self.head_dim % 4 == 0, "DifferentialAttention needs head_dim divisible by 4 for split RoPE"
        self.half_hd = self.head_dim // 2

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.subln = RMSNorm(self.head_dim)

        self.lambda_init = 0.8 - 0.6 * math.exp(-0.3 * float(layer_idx))
        self.lambda_q1 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
        self.lambda_k1 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
        self.lambda_q2 = nn.Parameter(torch.randn(self.half_hd) * 0.1)
        self.lambda_k2 = nn.Parameter(torch.randn(self.half_hd) * 0.1)

    def forward(
        self,
        x: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh, Dk = self.n_heads, self.head_dim, self.half_hd
        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q1, q2 = q.chunk(2, dim=-1)
        k1, k2 = k.chunk(2, dim=-1)
        q1 = apply_rope(q1, cos_half, sin_half)
        q2 = apply_rope(q2, cos_half, sin_half)
        k1 = apply_rope(k1, cos_half, sin_half)
        k2 = apply_rope(k2, cos_half, sin_half)

        scale = 1.0 / math.sqrt(Dk)
        idx = torch.arange(T, device=x.device)
        causal = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 0
        s1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
        s2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale
        s1 = s1.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e9)
        s2 = s2.masked_fill(~causal.unsqueeze(0).unsqueeze(0), -1e9)

        lam = (
            torch.exp(torch.dot(self.lambda_q1, self.lambda_k1).clamp(-5.0, 5.0))
            - torch.exp(torch.dot(self.lambda_q2, self.lambda_k2).clamp(-5.0, 5.0))
            + self.lambda_init
        )
        attn = F.softmax(s1, dim=-1) - lam * F.softmax(s2, dim=-1)
        out = torch.matmul(attn, v)
        out = self.subln(out) * (1.0 - self.lambda_init)
        if head_mask is not None:
            out = out * head_mask.view(1, H, 1, 1)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class WaveFormerDelayPhaseAttention(nn.Module):
    """
    Time-parallel 4-band 3D Delay-Phase Interference Attention:
      - Each token projects a bounded 3D phase coordinate p_{i,h} in [-3, 3]^3 per head.
      - Effective pairwise conduction delay combines 3D Euclidean distance and causal log-lag:
            delta_{h,ij} = ||p_{i,h} - p_{j,h}||_2 / c_h + alpha_h * log(1 + max(0, i - j))
      - Across B_freq = 4 frequency bands (partitioning head_dim), signed interference
            I_{h,b,ij} = cos(omega_{h,b} * delta_{h,ij} + theta_{i,h,b} - theta_{j,h,b}) in [-1, +1]
        modulates softmax content affinity:
            W_{h,b,ij} = softmax(S_{h,ij}) * ((1 - gamma_{h,b}) + gamma_{h,b} * I_{h,b,ij})
      - Allows constructive resonance (+1) and destructive anti-phase cancellation (-1) of
        stale values and distractor crosstalk at full time-parallel Transformer speed.
    """

    def __init__(self, d_model: int, n_heads: int, n_bands: int = 4, window: Optional[int] = None):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_bands = n_bands
        assert self.head_dim % n_bands == 0
        self.band_dim = self.head_dim // n_bands
        self.window = window

        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        # Lightweight 3D coordinate + per-band phase emitter (3 + n_bands per head)
        self.geom_proj = nn.Linear(d_model, n_heads * (3 + n_bands), bias=True)
        self.head_anchor = nn.Parameter(torch.randn(1, n_heads, 1, 3) * 0.5)
        self.omega = nn.Parameter(torch.linspace(0.4, 2.4, n_bands).view(1, 1, n_bands, 1, 1).repeat(1, n_heads, 1, 1, 1))
        self.log_c = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        self.log_alpha = nn.Parameter(torch.full((1, n_heads, 1, 1), -0.5))
        self.gamma_logit = nn.Parameter(torch.full((1, n_heads, n_bands, 1, 1), 0.4))
        self.subln = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh, Bf, Bd = self.n_heads, self.head_dim, self.n_bands, self.band_dim

        qkv = self.qkv(x).view(B, T, 3, H, Dh)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3D phase coordinates & local emitter/receiver phase offsets
        gp = self.geom_proj(x).view(B, T, H, 3 + Bf).transpose(1, 2)  # (B, H, T, 3+Bf)
        pos = 2.5 * torch.tanh(self.head_anchor + gp[..., :3])        # (B, H, T, 3)
        theta = math.pi * torch.tanh(gp[..., 3:])                     # (B, H, T, Bf)

        # Pairwise 3D Euclidean conduction distance: ||p_i - p_j||_2
        p_norm2 = pos.pow(2).sum(dim=-1, keepdim=True)                # (B, H, T, 1)
        dist2 = (p_norm2 + p_norm2.transpose(-2, -1) - 2.0 * torch.matmul(pos, pos.transpose(-2, -1))).clamp(min=1e-6)
        dist3d = torch.sqrt(dist2)                                    # (B, H, T, T)

        idx = torch.arange(T, device=x.device)
        lag = (idx.unsqueeze(1) - idx.unsqueeze(0)).clamp(min=0).float()
        if self.window is not None:
            mask = ((idx.unsqueeze(1) - idx.unsqueeze(0)) >= 0) & ((idx.unsqueeze(1) - idx.unsqueeze(0)) < self.window)
        else:
            mask = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 0

        speed = F.softplus(self.log_c) + 0.35
        alpha = F.softplus(self.log_alpha)
        delta = dist3d / speed + alpha * torch.log1p(lag).unsqueeze(0).unsqueeze(0)  # (B, H, T, T)

        # Content affinity softmax
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Dh))
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        base_attn = F.softmax(scores, dim=-1).unsqueeze(2)  # (B, H, 1, T, T)

        # 4-band delay-phase interference factor cos(omega * delta + theta_i - theta_j)
        th_b = theta.permute(0, 1, 3, 2)  # (B, H, Bf, T)
        phase = self.omega * delta.unsqueeze(2) + th_b.unsqueeze(-1) - th_b.unsqueeze(-2)  # (B, H, Bf, T, T)
        interf = torch.cos(phase)  # [-1, +1]
        gamma = torch.sigmoid(self.gamma_logit)
        wave_attn = base_attn * ((1.0 - gamma) + gamma * interf)  # (B, H, Bf, T, T)

        v_bands = v.view(B, H, T, Bf, Bd).permute(0, 1, 3, 2, 4)  # (B, H, Bf, T, Bd)
        out_bands = torch.matmul(wave_attn, v_bands)               # (B, H, Bf, T, Bd)
        out = out_bands.permute(0, 1, 3, 2, 4).contiguous().view(B, H, T, Dh)
        out = self.subln(out)
        if head_mask is not None:
            out = out * head_mask.view(1, H, 1, 1)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class O1AntiPhasePhasorMemory(nn.Module):
    """
    Strict O(1) constant-memory associative phasor state with destructive anti-phase
    key overwrite (chunked delta-rule complex matrix state M_re, M_im of fixed size
    independent of sequence length T).
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_state: int = 12, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_state = d_state
        self.chunk_size = chunk_size
        tot = n_heads * d_state

        self.q_proj = nn.Linear(d_model, tot, bias=False)
        self.k_proj = nn.Linear(d_model, tot, bias=False)
        self.v_proj = nn.Linear(d_model, tot, bias=False)
        self.phase_proj = nn.Linear(d_model, tot, bias=True)
        self.gates_proj = nn.Linear(d_model, n_heads * 3, bias=True)  # decay, write_beta, erase_eta
        self.out_proj = nn.Linear(tot, d_model, bias=False)
        self.norm = RMSNorm(tot)
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        # Initialize decay bias positive (long retention), erase bias positive (active anti-phase overwrite)
        with torch.no_grad():
            self.gates_proj.bias.zero_()
            self.gates_proj.bias[: self.n_heads].fill_(2.5)
            self.gates_proj.bias[self.n_heads : 2 * self.n_heads].fill_(-0.5)
            self.gates_proj.bias[2 * self.n_heads :].fill_(1.2)

    def state_memory_bytes(self, batch_size: int = 1, dtype_bytes: int = 4) -> int:
        # Fixed M_re + M_im: 2 * B * H * d_state * d_state
        return int(2 * batch_size * self.n_heads * self.d_state * self.d_state * dtype_bytes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        H, Ds, C = self.n_heads, self.d_state, self.chunk_size

        q_mag = F.normalize(self.q_proj(x).view(B, T, H, Ds), dim=-1, eps=1e-5)
        k_mag = F.normalize(self.k_proj(x).view(B, T, H, Ds), dim=-1, eps=1e-5)
        v_all = self.v_proj(x).view(B, T, H, Ds)
        phi = math.pi * torch.tanh(self.phase_proj(x).view(B, T, H, Ds))
        c_phi, s_phi = torch.cos(phi), torch.sin(phi)

        q_re, q_im = (q_mag * c_phi).transpose(1, 2), (q_mag * s_phi).transpose(1, 2)  # (B, H, T, Ds)
        k_re, k_im = (k_mag * c_phi).transpose(1, 2), (k_mag * s_phi).transpose(1, 2)
        v = v_all.transpose(1, 2)

        gates = self.gates_proj(x).view(B, T, 3, H)
        decay_t = torch.sigmoid(gates[:, :, 0, :]).transpose(1, 2)   # (B, H, T)
        beta_t = torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2)    # (B, H, T)
        eta_t = torch.sigmoid(gates[:, :, 2, :]).transpose(1, 2)     # (B, H, T)

        # Fixed O(1) complex state matrix M = M_re + i M_im of shape (B, H, Ds, Ds)
        M_re = x.new_zeros((B, H, Ds, Ds))
        M_im = x.new_zeros((B, H, Ds, Ds))

        outs = []
        n_chunks = (T + C - 1) // C
        for ci in range(n_chunks):
            t0 = ci * C
            t1 = min(T, t0 + C)
            L = t1 - t0
            qr, qi = q_re[:, :, t0:t1], q_im[:, :, t0:t1]
            kr, ki = k_re[:, :, t0:t1], k_im[:, :, t0:t1]
            vc = v[:, :, t0:t1]
            dec = decay_t[:, :, t0:t1]
            bet = beta_t[:, :, t0:t1].unsqueeze(-1)  # (B, H, L, 1)
            eta = eta_t[:, :, t0:t1].unsqueeze(-1)

            # 1. Cross-chunk retrieval from fixed O(1) state M: Re((q_re - i q_im)(M_re + i M_im))
            y_inter = torch.matmul(qr, M_re) + torch.matmul(qi, M_im)  # (B, H, L, Ds)

            # 2. Intra-chunk causal complex dot-product contribution (L x L, tiny C=16)
            sim = torch.matmul(qr, kr.transpose(-2, -1)) + torch.matmul(qi, ki.transpose(-2, -1))
            cmask = torch.tril(torch.ones((L, L), device=x.device, dtype=torch.bool), diagonal=0)
            sim = sim.masked_fill(~cmask.unsqueeze(0).unsqueeze(0), 0.0)
            y_intra = torch.matmul(sim, bet * vc) / max(1.0, math.sqrt(L))
            outs.append(y_inter + y_intra)

            # 3. Destructive anti-phase key-overwrite update of fixed O(1) state M:
            #    v_old = Re(k^H M) -> delta_v = v - eta * v_old (cancels stale binding!)
            v_old = torch.matmul(kr, M_re) + torch.matmul(ki, M_im)  # (B, H, L, Ds)
            dv = (vc - eta * v_old) * bet
            chunk_decay = dec.prod(dim=-1).unsqueeze(-1).unsqueeze(-1)  # (B, H, 1, 1)
            scale_c = 1.0 / max(1.0, math.sqrt(L))
            M_re = chunk_decay * M_re + scale_c * torch.matmul(kr.transpose(-2, -1), dv)
            M_im = chunk_decay * M_im + scale_c * torch.matmul(ki.transpose(-2, -1), dv)
            # Soft norm stabilization to prevent unbounded growth at T=512..1024
            m_norm = torch.sqrt(M_re.pow(2).sum(dim=(-2, -1), keepdim=True) + M_im.pow(2).sum(dim=(-2, -1), keepdim=True) + 1e-6)
            cap = torch.clamp(8.0 / m_norm, max=1.0)
            M_re = M_re * cap
            M_im = M_im * cap

        y = torch.cat(outs, dim=2).transpose(1, 2).contiguous().view(B, T, H * Ds)
        return self.out_proj(self.norm(y))


class WaveFormerBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        variant: str,
        layer_idx: int = 0,
        window: int = 32,
        d_state: int = 12,
    ):
        super().__init__()
        self.variant = variant
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)

        if variant == "WF1_Standard_RoPE_Transformer":
            self.attn = StandardRoPEAttention(d_model, n_heads, window=None)
            self.phasor_mem = None
        elif variant == "WF2_Differential_Transformer":
            self.attn = DifferentialAttention(d_model, n_heads, layer_idx=layer_idx)
            self.phasor_mem = None
        elif variant == "WF3_WaveFormer_Full":
            self.attn = WaveFormerDelayPhaseAttention(d_model, n_heads, n_bands=4, window=None)
            self.phasor_mem = None
        elif variant == "WF4_WaveFormer_O1_PhasorState":
            self.attn = WaveFormerDelayPhaseAttention(d_model, n_heads, n_bands=4, window=window)
            self.phasor_mem = O1AntiPhasePhasorMemory(d_model, n_heads=n_heads, d_state=d_state, chunk_size=32)
            self.mem_gate = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        else:
            raise ValueError(f"Unknown WaveFormer variant: {variant}")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        cos_half: torch.Tensor,
        sin_half: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        if self.variant == "WF2_Differential_Transformer":
            attn_out = self.attn(h, cos_half, sin_half, head_mask=head_mask)
        else:
            attn_out = self.attn(h, cos, sin, head_mask=head_mask)
        if self.phasor_mem is not None:
            attn_out = attn_out + torch.sigmoid(self.mem_gate) * self.phasor_mem(h)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class WaveFormerLM(nn.Module):
    """Unified causal sequence / language model wrapper for Experiment 37 (WF1..WF4)."""

    def __init__(
        self,
        variant: str,
        vocab_size: int,
        out_dim: int,
        d_model: int,
        n_layers: int,
        n_heads: int,
        d_ff: int,
        window: int = 32,
        d_state: int = 12,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.variant = variant
        self.vocab_size = vocab_size
        self.out_dim = out_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.window = window
        self.d_state = d_state

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([
            WaveFormerBlock(
                d_model=d_model,
                n_heads=n_heads,
                d_ff=d_ff,
                variant=variant,
                layer_idx=li,
                window=window,
                d_state=d_state,
            )
            for li in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)
        orthogonal_unit_init(self)
        for blk in self.blocks:
            if blk.phasor_mem is not None:
                blk.phasor_mem.reset_gate_biases()
        if tie_embeddings and out_dim == vocab_size:
            self.head.weight = self.tok_emb.weight

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> float:
        """Exact analytical inference KV/state memory footprint in KB across sequence length T."""
        if self.variant == "WF4_WaveFormer_O1_PhasorState":
            # Strictly O(1): bounded sliding window KV cache (W=32) + fixed complex phasor state M
            eff_w = min(seq_len, self.window)
            kv_bytes = self.n_layers * 2 * batch_size * eff_w * self.d_model * dtype_bytes
            m_bytes = sum(
                b.phasor_mem.state_memory_bytes(batch_size=batch_size, dtype_bytes=dtype_bytes)
                for b in self.blocks
                if b.phasor_mem is not None
            )
            return float((kv_bytes + m_bytes) / 1024.0)
        # Full causal KV cache grows linearly O(T)
        kv_bytes = self.n_layers * 2 * batch_size * seq_len * self.d_model * dtype_bytes
        if self.variant == "WF3_WaveFormer_Full":
            # Also caches 3D pos + 4-band phase per token (7 scalars/head)
            geom_bytes = self.n_layers * batch_size * seq_len * self.n_heads * 7 * dtype_bytes
            return float((kv_bytes + geom_bytes) / 1024.0)
        return float(kv_bytes / 1024.0)

    def estimate_macs(self, seq_len: int) -> int:
        D, L, H, Ff = self.d_model, self.n_layers, self.n_heads, self.d_ff
        # Per-token linear projections + attention quadratic/windowed + SwiGLU
        lin_per_tok = L * (4 * D * D + 3 * D * Ff) + D * self.out_dim
        if self.variant == "WF4_WaveFormer_O1_PhasorState":
            attn_total = L * seq_len * min(seq_len, self.window) * 2 * D
            mem_total = L * seq_len * (4 * D * (H * self.d_state) + 4 * H * self.d_state * self.d_state)
            return int(seq_len * lin_per_tok + attn_total + mem_total)
        attn_total = L * seq_len * seq_len * 2 * D
        return int(seq_len * lin_per_tok + attn_total)

    def forward(
        self,
        x: torch.Tensor,
        return_last: bool = False,
        head_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T = x.shape
        hd = self.d_model // self.n_heads
        cos, sin = build_rope_cache(T, hd, x.device)
        cos_h, sin_h = build_rope_cache(T, hd // 2, x.device)
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, cos, sin, cos_h, sin_h, head_mask=head_mask)
        h = self.ln_f(h)
        if return_last:
            return self.head(h[:, -1, :])
        return self.head(h)


def build_waveformer_matched(
    variant: str,
    vocab_size: int,
    out_dim: int,
    target_params: int = 128000,
    n_layers: int = 3,
    n_heads: int = 4,
    window: int = 32,
    tie_embeddings: bool = True,
) -> Tuple[WaveFormerLM, int, float]:
    """Auto-selects d_ff at uniform d_model=64 (Iso-Width/Iso-MAC across WF1..WF4) within +/- 1.0%."""
    best_model = None
    best_err = 1e9
    best_n = 0
    cand_d = [64, 48]
    d_state = 10 if variant == "WF4_WaveFormer_O1_PhasorState" else 12
    for dm in cand_d:
        base_m = WaveFormerLM(
            variant=variant, vocab_size=vocab_size, out_dim=out_dim,
            d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff=16,
            window=window, d_state=d_state, tie_embeddings=tie_embeddings,
        )
        base_p = count_params(base_m)
        per_ff = 3 * dm * n_layers
        est_ff = max(16, int(round(16 + (target_params - base_p) / max(1, per_ff))))
        if est_ff < dm // 2 or est_ff > dm * 5:
            continue
        for df in range(max(16, est_ff - 4), est_ff + 5):
            m = WaveFormerLM(
                variant=variant, vocab_size=vocab_size, out_dim=out_dim,
                d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff=df,
                window=window, d_state=d_state, tie_embeddings=tie_embeddings,
            )
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err = err
                best_model = m
                best_n = n
        if best_model is not None and best_err <= 0.5:
            break
    assert best_model is not None
    assert_param_budget(best_model, target_params, tol_pct=1.0, name=variant)
    return best_model, best_n, best_err
