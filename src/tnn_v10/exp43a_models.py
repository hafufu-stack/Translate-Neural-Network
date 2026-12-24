"""
Experiment 43A Models (~128K +/- 1.0%):
  1. C1_RoPE_Baseline            : Standard Pre-LN RoPE + SwiGLU
  2. C2_Real_GatedDeltaNet_O1    : Identical Causal Short-Conv + W=32 local window + exact WY delta rule,
                                   but strictly REAL state (phi == 0, d_key = 2*Ds, d_val = Ds) matched
                                   byte-for-byte in O(1) state memory to C3 (isolates complex phase necessity)
  3. C3_Complex_Phasor_Unified_O1: Exp 42 B6 (Causal Short-Conv + W=32 + Complex Phasor ExactDelta O(1))
  4. C4_WaveFormer_3DOnly        : Full-window WaveFormer + Short-Conv with ln(1+Delta_t) removed (3D dist only)
  5. C5_WaveFormer_LagOnly_0D    : Full-window WaveFormer + Short-Conv with 3D coords removed (0D ln(1+Delta_t) only)
  (+ optional C6_WaveFormer_Full_AntiSaddle for zero-retraining ln(1+Delta_t) clamp verification on NIAH)

Supports inference-time `lag_clamp_max` (zero retraining on the exact same checkpoint) and
is 100% bit-exact CUDA Graph compatible.
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.waveformer import (
    RMSNorm,
    StandardRoPEAttention,
    SwiGLU,
    apply_rope,
    build_rope_cache,
)
from src.tnn_v9.waveformer_v9 import (
    CausalShortConv,
    O1PhasorExactDeltaMemory,
    invert_unit_lower_tri_block,
)

MODELS_43A = [
    "C1_RoPE_Baseline",
    "C2_Real_GatedDeltaNet_O1",
    "C3_Complex_Phasor_Unified_O1",
    "C4_WaveFormer_3DOnly",
    "C5_WaveFormer_LagOnly_0D",
]

SHORT_43A = {
    "C1_RoPE_Baseline": "C1 RoPE",
    "C2_Real_GatedDeltaNet_O1": "C2 RealDN-O1",
    "C3_Complex_Phasor_Unified_O1": "C3 CplxPh-O1",
    "C4_WaveFormer_3DOnly": "C4 WF-3DOnly",
    "C5_WaveFormer_LagOnly_0D": "C5 WF-0DLag",
}


class O1RealGatedDeltaMemory(nn.Module):
    """
    Strictly REAL-VALUED Gated DeltaNet O(1) control (phi == 0, NO complex phase rotation):
    Uses L2-normalized real key k_t in R^{2*Ds} and real matrix state S_t in R^{2*Ds x Ds},
    matching the EXACT byte footprint (2 * B * H * Ds * Ds * 4 bytes) and exact chunk-parallel
    C=32 WY single-step delta solver of O1PhasorExactDeltaMemory.
    """

    def __init__(self, d_model: int, n_heads: int = 4, d_state: int = 10, chunk_size: int = 32):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_state = d_state
        self.d_key = 2 * d_state
        self.chunk_size = chunk_size

        self.q_proj = nn.Linear(d_model, n_heads * self.d_key, bias=False)
        self.k_proj = nn.Linear(d_model, n_heads * self.d_key, bias=False)
        self.v_proj = nn.Linear(d_model, n_heads * d_state, bias=False)
        self.gates_proj = nn.Linear(d_model, n_heads * 3, bias=True)
        self.out_proj = nn.Linear(n_heads * d_state, d_model, bias=False)
        self.norm = RMSNorm(n_heads * d_state)
        self.reset_gate_biases()

    def reset_gate_biases(self) -> None:
        with torch.no_grad():
            self.gates_proj.bias.zero_()
            self.gates_proj.bias[: self.n_heads].fill_(3.5)
            self.gates_proj.bias[self.n_heads : 2 * self.n_heads].fill_(1.10)
            self.gates_proj.bias[2 * self.n_heads :].fill_(1.735)

    def state_memory_bytes(self, batch_size: int = 1, dtype_bytes: int = 4) -> int:
        # Real state S of shape (B, H, 2*Ds, Ds) -> exact byte parity with complex (M_re, M_im)!
        return int(batch_size * self.n_heads * self.d_key * self.d_state * dtype_bytes)

    def _run_chunk_batch(
        self,
        Q_c: torch.Tensor,
        X_c: torch.Tensor,
        V_c: torch.Tensor,
        log_lam_c: torch.Tensor,
        bet_c: torch.Tensor,
        eta_c: torch.Tensor,
        S: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        _, _, Nc, L, _ = Q_c.shape
        dev = Q_c.device
        dtype = Q_c.dtype

        gc = torch.cumsum(log_lam_c, dim=-1)
        ac = bet_c * eta_c

        tril_strict = torch.tril(torch.ones((L, L), device=dev, dtype=torch.bool), diagonal=-1)
        tril_incl = torch.tril(torch.ones((L, L), device=dev, dtype=torch.bool), diagonal=0)

        g_diff = (gc.unsqueeze(-1) - gc.unsqueeze(-2)).clamp(max=0.0)
        decay_strict = torch.exp(g_diff.masked_fill(~tril_strict, -50.0)) * tril_strict.to(dtype)
        decay_incl = torch.exp(g_diff.masked_fill(~tril_incl, -50.0)) * tril_incl.to(dtype)

        XX = torch.matmul(X_c, X_c.transpose(-2, -1))
        T_mat = ac.unsqueeze(-1) * decay_strict * XX
        eye_L = torch.eye(L, device=dev, dtype=dtype).view(1, 1, 1, L, L)
        W_inv = invert_unit_lower_tri_block(eye_L + T_mat)

        e_g = torch.exp(gc).unsqueeze(-1)
        U_val = torch.matmul(W_inv, bet_c.unsqueeze(-1) * V_c)
        W_key = torch.matmul(W_inv, (ac.unsqueeze(-1) * e_g) * X_c)

        e_g_Q = e_g * Q_c
        QX_dec = decay_incl * torch.matmul(Q_c, X_c.transpose(-2, -1))

        g_last = gc[..., -1:]
        e_last = torch.exp(g_last).unsqueeze(-1)
        e_tail = torch.exp((g_last - gc).clamp(max=0.0)).unsqueeze(-1)
        e_tail_X_T = (e_tail * X_c).transpose(-2, -1)

        outs = []
        for ci in range(Nc):
            U_i = U_val[:, :, ci] - torch.matmul(W_key[:, :, ci], S)
            Y_i = torch.matmul(e_g_Q[:, :, ci], S) + torch.matmul(QX_dec[:, :, ci], U_i)
            outs.append(Y_i)
            S = e_last[:, :, ci] * S + torch.matmul(e_tail_X_T[:, :, ci], U_i)
        return torch.cat(outs, dim=2), S

    def forward(self, x: torch.Tensor, x_qk: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        H, Ds, Dk, C = self.n_heads, self.d_state, self.d_key, self.chunk_size
        h_ctrl = x_qk if x_qk is not None else x

        Q_all = F.normalize(self.q_proj(h_ctrl).view(B, T, H, Dk), dim=-1, eps=1e-5).transpose(1, 2).contiguous()
        X_all = F.normalize(self.k_proj(h_ctrl).view(B, T, H, Dk), dim=-1, eps=1e-5).transpose(1, 2).contiguous()
        V_all = self.v_proj(x).view(B, T, H, Ds).transpose(1, 2).contiguous()

        gates = self.gates_proj(h_ctrl).view(B, T, 3, H)
        log_lam = F.logsigmoid(gates[:, :, 0, :]).transpose(1, 2).contiguous()
        bet = torch.sigmoid(gates[:, :, 1, :]).transpose(1, 2).contiguous()
        eta = torch.sigmoid(gates[:, :, 2, :]).transpose(1, 2).contiguous()

        S = x.new_zeros((B, H, Dk, Ds))
        n_full = T // C
        rem = T % C
        y_parts = []

        if n_full > 0:
            T_full = n_full * C
            y_full, S = self._run_chunk_batch(
                Q_all[:, :, :T_full].view(B, H, n_full, C, Dk),
                X_all[:, :, :T_full].view(B, H, n_full, C, Dk),
                V_all[:, :, :T_full].view(B, H, n_full, C, Ds),
                log_lam[:, :, :T_full].view(B, H, n_full, C),
                bet[:, :, :T_full].view(B, H, n_full, C),
                eta[:, :, :T_full].view(B, H, n_full, C),
                S,
            )
            y_parts.append(y_full)

        if rem > 0:
            T_full = n_full * C
            y_rem, S = self._run_chunk_batch(
                Q_all[:, :, T_full:].unsqueeze(2),
                X_all[:, :, T_full:].unsqueeze(2),
                V_all[:, :, T_full:].unsqueeze(2),
                log_lam[:, :, T_full:].unsqueeze(2),
                bet[:, :, T_full:].unsqueeze(2),
                eta[:, :, T_full:].unsqueeze(2),
                S,
            )
            y_parts.append(y_rem)

        y = y_parts[0] if len(y_parts) == 1 else torch.cat(y_parts, dim=2)
        y = y.transpose(1, 2).contiguous().view(B, T, H * Ds)
        return self.out_proj(self.norm(y))


class WaveFormerConfigurableAttention(nn.Module):
    """
    Configurable AntiSaddle WaveFormer Attention supporting:
      - `use_3d_dist`: True/False (False -> 0D LagOnly C5)
      - `use_lag_term`: True/False (False -> 3DOnly C4)
      - Runtime zero-retraining `lag_clamp_max`: clamps causal lag in ln(1 + lag) to test phase drift
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        n_bands: int = 4,
        window: Optional[int] = None,
        own_short_conv: bool = True,
        use_3d_dist: bool = True,
        use_lag_term: bool = True,
    ):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.n_bands = n_bands
        assert self.head_dim % n_bands == 0
        self.band_dim = self.head_dim // n_bands
        self.window = window
        self.use_3d_dist = bool(use_3d_dist)
        self.use_lag_term = bool(use_lag_term)

        self.short_conv = CausalShortConv(d_model, kernel_size=3) if own_short_conv else None
        self.qk_proj = nn.Linear(d_model, 2 * d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        geom_out = (3 if self.use_3d_dist else 0) + n_bands
        self.geom_proj = nn.Linear(d_model, n_heads * geom_out, bias=True)
        if self.use_3d_dist:
            self.head_anchor = nn.Parameter(torch.zeros(1, n_heads, 1, 3))
            self.log_c = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        else:
            self.head_anchor = None
            self.log_c = None
        if self.use_lag_term:
            self.log_alpha = nn.Parameter(torch.zeros(1, n_heads, 1, 1))
        else:
            self.log_alpha = None

        self.omega = nn.Parameter(torch.zeros(1, n_heads, n_bands, 1, 1))
        self.gamma_logit = nn.Parameter(torch.full((1, n_heads, n_bands, 1, 1), -1.5))
        self.register_buffer("gamma_warmup_scale", torch.tensor(1.0, dtype=torch.float32))
        self.subln = RMSNorm(self.head_dim)
        self.reset_antisaddle_params()

    def reset_antisaddle_params(self) -> None:
        with torch.no_grad():
            if self.short_conv is not None:
                self.short_conv.reset_conv_init()
            if self.head_anchor is not None:
                octants = torch.tensor(
                    [[0.6, 0.6, 0.6], [-0.6, 0.6, -0.6], [0.6, -0.6, -0.6], [-0.6, -0.6, 0.6]],
                    dtype=self.head_anchor.dtype,
                    device=self.head_anchor.device,
                )
                for h in range(self.n_heads):
                    self.head_anchor[0, h, 0] = octants[h % len(octants)]
            if self.log_c is not None:
                self.log_c.copy_(
                    torch.linspace(-0.4, 0.6, self.n_heads, device=self.log_c.device, dtype=self.log_c.dtype).view(1, self.n_heads, 1, 1)
                )
            if self.log_alpha is not None:
                self.log_alpha.copy_(
                    torch.linspace(-1.2, 0.2, self.n_heads, device=self.log_alpha.device, dtype=self.log_alpha.dtype).view(1, self.n_heads, 1, 1)
                )
            head_scales = torch.logspace(
                math.log10(0.25), math.log10(2.50), self.n_heads, device=self.omega.device, dtype=self.omega.dtype
            )
            band_mults = torch.logspace(
                math.log10(0.50), math.log10(2.00), self.n_bands, device=self.omega.device, dtype=self.omega.dtype
            )
            self.omega.copy_(head_scales.view(1, self.n_heads, 1, 1, 1) * band_mults.view(1, 1, self.n_bands, 1, 1))
            self.gamma_logit.fill_(-1.5)
            self.gamma_warmup_scale.fill_(1.0)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        head_mask: Optional[torch.Tensor] = None,
        x_qk: Optional[torch.Tensor] = None,
        lag_clamp_max: Optional[float] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh, Bf, Bd = self.n_heads, self.head_dim, self.n_bands, self.band_dim

        h_qk = x_qk if x_qk is not None else (self.short_conv(x) if self.short_conv is not None else x)

        qk = self.qk_proj(h_qk).view(B, T, 2, H, Dh)
        q = apply_rope(qk[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qk[:, :, 1].transpose(1, 2), cos, sin)
        v = self.v_proj(x).view(B, T, H, Dh).transpose(1, 2)

        idx = torch.arange(T, device=x.device)
        diff = idx.unsqueeze(1) - idx.unsqueeze(0)
        if self.window is not None:
            mask = (diff >= 0) & (diff < self.window)
        else:
            mask = diff >= 0

        geom_out = (3 if self.use_3d_dist else 0) + Bf
        gp = self.geom_proj(h_qk).view(B, T, H, geom_out).transpose(1, 2)

        delta = x.new_zeros((B, H, T, T))
        if self.use_3d_dist:
            pos = 2.5 * torch.tanh(self.head_anchor + gp[..., :3])
            theta = math.pi * torch.tanh(gp[..., 3:])
            p_norm2 = pos.pow(2).sum(dim=-1, keepdim=True)
            dist2 = (p_norm2 + p_norm2.transpose(-2, -1) - 2.0 * torch.matmul(pos, pos.transpose(-2, -1))).clamp(min=1e-6)
            speed = F.softplus(self.log_c) + 0.35
            delta = delta + torch.sqrt(dist2) / speed
        else:
            theta = math.pi * torch.tanh(gp)

        if self.use_lag_term:
            lag = diff.clamp(min=0).float()
            if lag_clamp_max is not None:
                lag = lag.clamp(max=float(lag_clamp_max))
            alpha = F.softplus(self.log_alpha)
            delta = delta + alpha * torch.log1p(lag).unsqueeze(0).unsqueeze(0)

        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Dh))
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        base_attn = F.softmax(scores, dim=-1).unsqueeze(2)

        th_b = theta.permute(0, 1, 3, 2)
        phase = self.omega * delta.unsqueeze(2) + th_b.unsqueeze(-1) - th_b.unsqueeze(-2)
        interf = torch.cos(phase)
        gamma = torch.sigmoid(self.gamma_logit) * self.gamma_warmup_scale
        wave_attn = base_attn * ((1.0 - gamma) + gamma * interf)

        v_bands = v.view(B, H, T, Bf, Bd).permute(0, 1, 3, 2, 4)
        out = torch.matmul(wave_attn, v_bands).permute(0, 1, 3, 2, 4).contiguous().view(B, H, T, Dh)
        out = self.subln(out)
        if head_mask is not None:
            out = out * head_mask.view(1, H, 1, 1)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, T, D))


class Exp43ABlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, variant: str, window: int = 32, d_state: int = 10):
        super().__init__()
        self.variant = variant
        self.ln1 = RMSNorm(d_model)
        self.ln2 = RMSNorm(d_model)
        self.ffn = SwiGLU(d_model, d_ff)
        self.shared_short_conv: Optional[CausalShortConv] = None
        self.phasor_mem: Optional[nn.Module] = None

        if variant == "C1_RoPE_Baseline":
            self.attn = StandardRoPEAttention(d_model, n_heads, window=None)
        elif variant == "C2_Real_GatedDeltaNet_O1":
            self.shared_short_conv = CausalShortConv(d_model, kernel_size=3)
            self.attn = WaveFormerConfigurableAttention(
                d_model, n_heads, n_bands=4, window=window, own_short_conv=False, use_3d_dist=True, use_lag_term=True
            )
            self.phasor_mem = O1RealGatedDeltaMemory(d_model, n_heads=n_heads, d_state=d_state, chunk_size=32)
            self.mem_gate = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        elif variant == "C3_Complex_Phasor_Unified_O1":
            self.shared_short_conv = CausalShortConv(d_model, kernel_size=3)
            self.attn = WaveFormerConfigurableAttention(
                d_model, n_heads, n_bands=4, window=window, own_short_conv=False, use_3d_dist=True, use_lag_term=True
            )
            self.phasor_mem = O1PhasorExactDeltaMemory(d_model, n_heads=n_heads, d_state=d_state, chunk_size=32)
            self.mem_gate = nn.Parameter(torch.full((1, 1, d_model), 0.5))
        elif variant == "C4_WaveFormer_3DOnly":
            self.attn = WaveFormerConfigurableAttention(
                d_model, n_heads, n_bands=4, window=None, own_short_conv=True, use_3d_dist=True, use_lag_term=False
            )
        elif variant == "C5_WaveFormer_LagOnly_0D":
            self.attn = WaveFormerConfigurableAttention(
                d_model, n_heads, n_bands=4, window=None, own_short_conv=True, use_3d_dist=False, use_lag_term=True
            )
        elif variant == "C6_WaveFormer_Full_ClampProbe":
            self.attn = WaveFormerConfigurableAttention(
                d_model, n_heads, n_bands=4, window=None, own_short_conv=True, use_3d_dist=True, use_lag_term=True
            )
        else:
            raise ValueError(f"Unknown Exp 43A variant: {variant}")

    def reset_special_params(self) -> None:
        if self.shared_short_conv is not None:
            self.shared_short_conv.reset_conv_init()
        if isinstance(self.attn, WaveFormerConfigurableAttention):
            self.attn.reset_antisaddle_params()
        if self.phasor_mem is not None:
            self.phasor_mem.reset_gate_biases()

    def set_gamma_warmup(self, scale: float) -> None:
        if isinstance(self.attn, WaveFormerConfigurableAttention):
            self.attn.gamma_warmup_scale.fill_(float(scale))

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        lag_clamp_max: Optional[float] = None,
    ) -> torch.Tensor:
        h = self.ln1(x)
        if self.shared_short_conv is not None:
            h_mix = self.shared_short_conv(h)
            attn_out = self.attn(h, cos, sin, x_qk=h_mix, lag_clamp_max=lag_clamp_max)
            attn_out = attn_out + torch.sigmoid(self.mem_gate) * self.phasor_mem(h, x_qk=h_mix)
        elif isinstance(self.attn, WaveFormerConfigurableAttention):
            attn_out = self.attn(h, cos, sin, lag_clamp_max=lag_clamp_max)
        else:
            attn_out = self.attn(h, cos, sin)
        x = x + attn_out
        x = x + self.ffn(self.ln2(x))
        return x


class Exp43ALM(nn.Module):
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
        d_state: int = 10,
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
            Exp43ABlock(d_model, n_heads, d_ff, variant=variant, window=window, d_state=d_state)
            for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)

        orthogonal_unit_init(self)
        for blk in self.blocks:
            blk.reset_special_params()
        if tie_embeddings and out_dim == vocab_size:
            self.head.weight = self.tok_emb.weight

    def set_gamma_warmup(self, scale: float) -> None:
        for blk in self.blocks:
            blk.set_gamma_warmup(scale)

    def is_o1_variant(self) -> bool:
        return self.variant in ("C2_Real_GatedDeltaNet_O1", "C3_Complex_Phasor_Unified_O1")

    def state_memory_kb(self, seq_len: int, batch_size: int = 1, dtype_bytes: int = 4) -> float:
        conv_bytes = 0
        for blk in self.blocks:
            if blk.shared_short_conv is not None:
                conv_bytes += blk.shared_short_conv.state_memory_bytes(batch_size, dtype_bytes)
            elif isinstance(blk.attn, WaveFormerConfigurableAttention) and blk.attn.short_conv is not None:
                conv_bytes += blk.attn.short_conv.state_memory_bytes(batch_size, dtype_bytes)

        if self.is_o1_variant():
            eff_w = min(seq_len, self.window)
            kv_bytes = self.n_layers * 2 * batch_size * eff_w * self.d_model * dtype_bytes
            m_bytes = sum(
                b.phasor_mem.state_memory_bytes(batch_size=batch_size, dtype_bytes=dtype_bytes)
                for b in self.blocks
                if b.phasor_mem is not None
            )
            return float((kv_bytes + m_bytes + conv_bytes) / 1024.0)

        kv_bytes = self.n_layers * 2 * batch_size * seq_len * self.d_model * dtype_bytes
        if self.variant in ("C4_WaveFormer_3DOnly", "C6_WaveFormer_Full_ClampProbe"):
            geom_bytes = self.n_layers * batch_size * seq_len * self.n_heads * 7 * dtype_bytes
            return float((kv_bytes + geom_bytes + conv_bytes) / 1024.0)
        if self.variant == "C5_WaveFormer_LagOnly_0D":
            geom_bytes = self.n_layers * batch_size * seq_len * self.n_heads * 4 * dtype_bytes
            return float((kv_bytes + geom_bytes + conv_bytes) / 1024.0)
        return float((kv_bytes + conv_bytes) / 1024.0)

    def forward(
        self,
        x: torch.Tensor,
        return_last: bool = False,
        lag_clamp_max: Optional[float] = None,
    ) -> torch.Tensor:
        _, T = x.shape
        hd = self.d_model // self.n_heads
        cos, sin = build_rope_cache(T, hd, x.device)
        h = self.tok_emb(x)
        for blk in self.blocks:
            h = blk(h, cos, sin, lag_clamp_max=lag_clamp_max)
        h = self.ln_f(h)
        if return_last:
            return self.head(h[:, -1, :])
        return self.head(h)


def build_exp43a_matched(
    variant: str,
    vocab_size: int,
    out_dim: int,
    target_params: int = 128000,
    n_layers: int = 3,
    n_heads: int = 4,
    window: int = 32,
    tie_embeddings: bool = True,
) -> Tuple[Exp43ALM, int, float]:
    best_model = None
    best_err = 1e9
    best_n = 0
    for dm in [64, 48]:
        base_m = Exp43ALM(
            variant=variant, vocab_size=vocab_size, out_dim=out_dim,
            d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff=16,
            window=window, d_state=10, tie_embeddings=tie_embeddings,
        )
        base_p = count_params(base_m)
        per_ff = 3 * dm * n_layers
        est_ff = max(16, int(round(16 + (target_params - base_p) / max(1, per_ff))))
        if est_ff < dm // 2 or est_ff > dm * 5:
            continue
        for df in range(max(16, est_ff - 4), est_ff + 5):
            m = Exp43ALM(
                variant=variant, vocab_size=vocab_size, out_dim=out_dim,
                d_model=dm, n_layers=n_layers, n_heads=n_heads, d_ff=df,
                window=window, d_state=10, tie_embeddings=tie_embeddings,
            )
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_model, best_n = err, m, n
        if best_model is not None and best_err <= 0.5:
            break
    assert best_model is not None
    assert_param_budget(best_model, target_params, tol_pct=1.0, name=variant)
    return best_model, best_n, best_err
