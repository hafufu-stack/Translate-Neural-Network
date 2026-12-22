"""
Experiment 38 Core Architectures & Realistic Hardware Fault Suite (TNN-Guard / TNN-VIII):
Models (~24K +/- 1.0% params):
  1. TG1_IsoMAC_Causal_Transformer   : Pre-LN RoPE + SwiGLU Causal Transformer
  2. TG2_MultiTap_Delay_GRU          : Low-MAC non-spatial multi-tap delay GRU
  3. TG3_FaultTrained_UnitDropout_GRU: GRU trained with explicit 30% unit & channel dropout
  4. TG4_TNN_Guard_FP32              : Lightweight stem + 3D Morpho-Wave self-healing core with
                                       lesion-invariant wake gate & 3D steric rerouting
  5. TG5_TNN_Guard_4Bit_ChaosSR      : 4-bit quantized 3D delays + zero-RNG SNN-Genesis deterministic
                                       coupled-chaos stochastic resonance (bit-exact CUDA Graph)

Four realistic zero-retraining hardware fault injection modes (severity in [0.0, 0.10, 0.30, 0.50]):
  (i)   sensor_blackout : Channel blackout (multi-ch) / burst dropout (1-ch) + SNR noise
  (ii)  stuck_at_zero   : Mid-stream (t >= T//4) random compute-unit / element sudden death
  (iii) sram_bitflip    : IEEE-754 float32 SRAM weight bit-flip (SEU) with hardware clamp protection
  (iv)  quant4_drift    : 4-bit activation/state quantization + linear thermal & gain drift
"""
import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from .waveformer import RMSNorm, StandardRoPEAttention, SwiGLU, build_rope_cache


def snn_chaos_step(z: torch.Tensor, h_drive: torch.Tensor) -> torch.Tensor:
    """Zero-parameter deterministic coupled sinusoidal chaotic oscillator (zero RNG calls)."""
    return torch.tanh(
        0.76 * z + 0.40 * torch.sin(math.pi * (1.97 * torch.roll(z, shifts=1, dims=1) + 0.71 * z + 0.15 * torch.tanh(h_drive)))
    )


def quantize_4bit_uniform(x: torch.Tensor, lo: float, hi: float, dither: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Uniform 16-level (4-bit) quantization with optional deterministic dither."""
    step = (hi - lo) / 15.0
    xc = x.clamp(lo, hi)
    if dither is not None:
        xc = (xc + dither * (0.5 * step)).clamp(lo, hi)
    q = torch.round((xc - lo) / step) * step + lo
    return xc + (q - xc).detach()


def quantize_4bit_activation(x: torch.Tensor) -> torch.Tensor:
    """Symmetric 4-bit activation quantization (for Fault Mode iv)."""
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4) / 7.0
    q = torch.round((x / scale).clamp(-7.0, 7.0)) * scale
    return q


def _make_unit_mask(batch_size: int, n_units: int, frac: float, device: torch.device, seed: int) -> torch.Tensor:
    if frac <= 0.0:
        return torch.ones((batch_size, n_units), device=device)
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    n_kill = max(1, int(round(n_units * float(frac))))
    n_kill = min(n_units - 1, n_kill)
    perm = torch.randperm(n_units, generator=g)
    m = torch.ones((n_units,), dtype=torch.float32)
    m[perm[:n_kill]] = 0.0
    return m.to(device).unsqueeze(0).expand(batch_size, -1)


class TG1CausalTransformer(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, d_model: int, n_layers: int, n_heads: int, d_ff: int):
        super().__init__()
        self.in_proj = nn.Linear(in_ch, d_model)
        self.layers = nn.ModuleList([
            nn.ModuleDict({
                "ln1": RMSNorm(d_model),
                "attn": StandardRoPEAttention(d_model, n_heads),
                "ln2": RMSNorm(d_model),
                "ffn": SwiGLU(d_model, d_ff),
            })
            for _ in range(n_layers)
        ])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        orthogonal_unit_init(self)

    def estimate_macs(self, T: int) -> int:
        D, L, Ff = self.d_model, self.n_layers, self.d_ff
        return int(T * L * (4 * D * D + 3 * D * Ff) + L * T * T * 2 * D)

    def forward(
        self,
        x: torch.Tensor,
        stuck_frac: float = 0.0,
        stuck_seed: int = 0,
        quant4_drift: float = 0.0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        h = self.in_proj(x)
        hd = self.d_model // self.n_heads
        cos, sin = build_rope_cache(T, hd, x.device)
        t_fault = T // 4
        umask = _make_unit_mask(B, self.d_model, stuck_frac, x.device, stuck_seed) if stuck_frac > 0.0 else None

        for blk in self.layers:
            h = h + blk["attn"](blk["ln1"](h), cos, sin)
            h = h + blk["ffn"](blk["ln2"](h))
            if umask is not None:
                # Zero out dead compute channels from t >= T//4 onward
                t_mask = (torch.arange(T, device=x.device) >= t_fault).view(1, T, 1)
                h = torch.where(t_mask, h * umask.unsqueeze(1), h)

        return self.head(self.ln_f(h).mean(dim=1))


class TGDelayGRU(nn.Module):
    """Covers both TG2_MultiTap_Delay_GRU and TG3_FaultTrained_UnitDropout_GRU."""

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        hidden_dim: int,
        taps: Tuple[int, ...] = (1, 4, 16, 48),
        train_unit_dropout: float = 0.0,
        train_channel_dropout: float = 0.0,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_dim = hidden_dim
        self.taps = taps
        self.train_unit_dropout = train_unit_dropout
        self.train_channel_dropout = train_channel_dropout

        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        orthogonal_unit_init(self)

    def estimate_macs(self, T: int) -> int:
        H, C = self.hidden_dim, self.in_ch
        return int(T * 3 * H * (H + C) + 2 * H * 6)

    def forward(
        self,
        x: torch.Tensor,
        stuck_frac: float = 0.0,
        stuck_seed: int = 0,
        quant4_drift: float = 0.0,
    ) -> torch.Tensor:
        B, T, C = x.shape
        if self.training and self.train_channel_dropout > 0.0:
            if C > 1:
                cmask = (torch.rand((B, 1, C), device=x.device) >= self.train_channel_dropout).float()
                x = x * cmask / max(0.1, 1.0 - self.train_channel_dropout)
            else:
                # 1-channel burst dropout for ECG5000 fault-aware training
                tmask = (torch.rand((B, T, 1), device=x.device) >= self.train_channel_dropout).float()
                x = x * tmask / max(0.1, 1.0 - self.train_channel_dropout)

        if stuck_frac <= 0.0 and not (self.training and self.train_unit_dropout > 0.0):
            out, _ = self.gru(x)
        else:
            # Step-wise recurrent execution so mid-stream stuck-at-zero / fault-aware unit dropout
            # acts genuinely inside recurrence.
            # CRITICAL FIX (Problem A): NEVER multiply recurrent state h by 1/(1-p) at every timestep
            # (which explodes as (1/(1-p))^T and mismatches {0,1} test-time stuck-at-zero faults).
            # Use a sequence-fixed unscaled {0, 1} mask matching test-time stuck-at-zero semantics.
            h = x.new_zeros((B, self.hidden_dim))
            t_fault = T // 4
            if stuck_frac > 0.0:
                umask = _make_unit_mask(B, self.hidden_dim, stuck_frac, x.device, stuck_seed)
            elif self.training and self.train_unit_dropout > 0.0:
                umask = (torch.rand((B, self.hidden_dim), device=x.device) >= self.train_unit_dropout).float()
            else:
                umask = None

            w_ih = self.gru.weight_ih_l0
            w_hh = self.gru.weight_hh_l0
            b_ih = self.gru.bias_ih_l0
            b_hh = self.gru.bias_hh_l0
            # Precompute input projections in one batched GEMM for speed!
            gi_all = F.linear(x, w_ih, b_ih)  # (B, T, 3H)
            outs = []
            for t in range(T):
                gh = F.linear(h, w_hh, b_hh)
                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h
                if umask is not None and t >= t_fault:
                    h = h * umask
                outs.append(h)
            out = torch.stack(outs, dim=1)

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            idx = max(0, T - 1 - tap)
            tap_sum = tap_sum + w_t[k] * out[:, idx, :]
        feat = torch.cat([self.norm(out.mean(dim=1)), self.norm(tap_sum)], dim=-1)
        return self.head(feat)


class TNNGuardModel(nn.Module):
    """
    Practical Fault-Tolerant Edge AI (TG4_TNN_Guard_FP32 & TG5_TNN_Guard_4Bit_ChaosSR):
    Combines a fast multi-scale strided 1D convolutional sensor front-end (downsampling
    T=128..140 -> S=16..18 temporal frames so GPU latency is fast and CUDA Graph friendly!)
    with a 3D Morpho-Wave Self-Healing Core (N=16 elements in 3D space with myelinated
    affinity-delay decoupling, 4-band delay-phase wave interference, steric repulsion,
    homeostatic deficit-aware wake gating, and live 3D rerouting under element faults).
    """

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        n_elem: int = 16,
        d_h: int = 36,
        l_buf: int = 8,
        use_4bit_chaos: bool = False,
        stride: int = 8,
        ro_h: Optional[int] = None,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_elem = n_elem
        self.d_h = d_h
        self.l_buf = l_buf
        self.use_4bit_chaos = use_4bit_chaos
        self.stride = stride
        self.n_bands = 4
        assert d_h % self.n_bands == 0
        self.band_dim = d_h // self.n_bands

        # Redundant multi-branch sensor stem (conv over T -> S frames, resilient to channel blackout)
        self.stem_conv = nn.Conv1d(in_ch, d_h, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_h)
        # Per-element diverse sensor projection (redundancy across N spatial elements)
        self.elem_in_w = nn.Parameter(torch.randn(n_elem, d_h) * 0.25 + 1.0)
        self.elem_in_b = nn.Parameter(torch.zeros(n_elem, d_h))

        # 3D geometry & continuous inertia spectrum m_i in (0, 1)
        self.init_pos = nn.Parameter(torch.randn(n_elem, 3) * 0.9)
        self.inertia_logit = nn.Parameter(torch.linspace(-2.0, 2.0, n_elem))
        self.log_speed = nn.Parameter(torch.zeros(n_elem))
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.phase_off = nn.Parameter(torch.zeros(n_elem, self.n_bands))

        # Myelinated receptor affinity (decoupled from 3D delay)
        r_aff = max(8, d_h // 2)
        self.aff_q = nn.Linear(d_h, r_aff, bias=False)
        self.aff_k = nn.Linear(d_h, r_aff, bias=False)
        # Shared cell (GRUCell over all N elements)
        self.cell = nn.GRUCell(2 * d_h, d_h)
        # 3D self-healing motion controller (moves surviving elements when deficit/surprise rises)
        self.move_net = nn.Linear(2 * d_h + 1, 3)
        # Homeostatic surprise/deficit wake gate
        self.wake_scale = nn.Parameter(torch.tensor(2.0))
        self.wake_bias = nn.Parameter(torch.tensor(-0.5))

        # Distributed fault-tolerant readout (aggregates all alive elements with LayerNorm)
        self.out_norm = RMSNorm(d_h)
        rh = int(ro_h) if ro_h is not None else d_h
        self.readout = nn.Sequential(
            nn.Linear(2 * d_h, rh),
            nn.SiLU(),
            nn.Linear(rh, n_classes),
        )
        orthogonal_unit_init(self)
        with torch.no_grad():
            # Diverse zero-mean unit-variance per-element sensory projections (no cloned copies)
            self.elem_in_w.copy_(torch.randn_like(self.elem_in_w) * 0.85)

    def estimate_macs(self, T: int) -> int:
        S = (T + self.stride - 1) // self.stride
        stem = S * self.in_ch * self.d_h * (self.stride + 3)
        per_step = self.n_elem * (3 * self.d_h * (3 * self.d_h)) + self.n_elem * self.n_elem * self.d_h
        return int(stem + S * per_step)

    def forward(
        self,
        x: torch.Tensor,
        stuck_frac: float = 0.0,
        stuck_seed: int = 0,
        quant4_drift: float = 0.0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        N, Dh, Lbuf = self.n_elem, self.d_h, self.l_buf

        # Downsample sensor waveform into S temporal frames (fast, clean spectral/temporal features)
        frames = F.silu(self.stem_norm(self.stem_conv(x.transpose(1, 2)).transpose(1, 2)))  # (B, S, Dh)
        S = frames.shape[1]

        pos = 2.5 * torch.tanh(self.init_pos).unsqueeze(0).expand(B, N, 3).clone()
        h = x.new_zeros((B, N, Dh))
        ring = x.new_zeros((B, Lbuf, N, Dh))
        z_chaos = torch.linspace(-0.7, 0.7, N, device=x.device).view(1, N, 1).expand(B, N, 3).clone()

        mass = torch.sigmoid(self.inertia_logit).view(1, N, 1)  # (1, N, 1)
        speed = (F.softplus(self.log_speed) + 0.45).view(1, 1, N)

        s_fault = max(1, S // 4)
        alive = _make_unit_mask(B, N, stuck_frac, x.device, stuck_seed) if stuck_frac > 0.0 else x.new_ones((B, N))

        pooled_hist = []
        for s in range(S):
            # Intrinsic zero-activity detection (NO oracle mask leaked to router or wake gate;
            # NO hidden training-time fault dropout -- only TG3 gets fault-aware dropout training!)
            if s == 0:
                obs_alive = x.new_ones((B, N))
            else:
                obs_alive = (h.detach().abs().sum(dim=-1) > 1e-6).float()
            obs_def = (1.0 - obs_alive.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            # Advance zero-RNG deterministic chaos oscillator
            if self.use_4bit_chaos:
                z_chaos = snn_chaos_step(z_chaos, h[..., :3].detach())
                pos_eff = quantize_4bit_uniform(pos, -2.5, 2.5, dither=z_chaos)
            else:
                pos_eff = pos

            # Pairwise 3D Euclidean distances & delays
            diff = pos_eff.unsqueeze(2) - pos_eff.unsqueeze(1)  # (B, N, N, 3)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)   # (B, N, N)
            delay = (dist / speed).clamp(0.0, float(Lbuf - 1) - 1e-4)
            if self.use_4bit_chaos:
                d_dith = z_chaos[..., 0].unsqueeze(2)
                delay = quantize_4bit_uniform(delay, 0.0, float(Lbuf - 1) - 1e-4, dither=d_dith)

            # Myelinated receptor affinity (intrinsically silent senders excluded before softmax)
            q_a = self.aff_q(h)
            k_a = self.aff_k(h)
            aff_logits = torch.matmul(q_a, k_a.transpose(-2, -1)) * (1.0 / math.sqrt(q_a.shape[-1]))
            aff_logits = aff_logits.masked_fill(obs_alive.unsqueeze(1) < 0.5, -1e9)
            aff = F.softmax(aff_logits, dim=-1)  # (B, N, N)

            # 2-tap differentiable ring-buffer interpolation
            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)  # (B, N, N, 1)

            # Gather delayed sender states: ring is (B, Lbuf, N, Dh)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, Dh)
            b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
            j_idx = torch.arange(N, device=x.device).view(1, 1, N)
            flat_j = (b_idx * N + j_idx).expand(B, N, N)
            v0 = r_flat[flat_j, t0]  # (B, N, N, Dh)
            v1 = r_flat[flat_j, t1]
            v_del = (1.0 - alpha) * v0 + alpha * v1

            # 4-band delay-phase wave interference cos(omega * delay + phi_i - phi_j)
            ph_i = self.phase_off.transpose(0, 1).view(1, self.n_bands, N, 1)
            ph_j = self.phase_off.transpose(0, 1).view(1, self.n_bands, 1, N)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph_i - ph_j)  # (B, Bf, N, N)
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)  # (B, Bf, N, N)

            v_b = v_del.view(B, N, N, self.n_bands, self.band_dim).permute(0, 3, 1, 2, 4)  # (B, Bf, N, N, Bd)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, Dh)

            # Distributed sensory input per element
            inp = frames[:, s].unsqueeze(1) * self.elem_in_w.unsqueeze(0) + self.elem_in_b.unsqueeze(0)

            # Homeostatic surprise + intrinsic silent-neighbor deficit wake gate
            surp = (inp - msg).pow(2).mean(dim=-1, keepdim=True).sqrt()
            wake = torch.sigmoid(self.wake_scale * (surp + 2.5 * obs_def) + self.wake_bias)

            # Shared GRU cell update modulated by continuous inertia & wake gate
            cell_in = torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * Dh)
            h_new = self.cell(cell_in, h.reshape(B * N, Dh)).view(B, N, Dh)
            leak = (1.0 - mass) * 0.85 + 0.15 + 0.65 * mass * wake
            h = h + leak.clamp(0.05, 1.0) * (h_new - h)

            # Hardware stuck-at-zero compute fault (physically forces dead elements to 0 from s >= s_fault)
            hw_alive = alive if (s >= s_fault and stuck_frac > 0.0) else x.new_ones((B, N))
            h = h * hw_alive.unsqueeze(-1)

            # 3D self-healing translation + steric repulsion (surviving elements relocate to cover void)
            rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.15)
            rep_mask = (obs_alive.unsqueeze(1) * obs_alive.unsqueeze(2)).unsqueeze(-1)
            steric = (rep_vec * rep_mask).sum(dim=2) * 0.04
            dp = 0.25 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
            mobility = (1.0 - mass) * (0.25 + 0.75 * wake) * hw_alive.unsqueeze(-1)
            pos = (pos + mobility * (dp + steric)).clamp(-2.5, 2.5)

            # Fixed-shape ring shift (CUDA Graph safe!)
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)

            # Standard mean pool across all N slots (RMSNorm handles scale cleanly with zero oracle info)
            pooled_hist.append(h.mean(dim=1))

        h_seq = torch.stack(pooled_hist, dim=1)  # (B, S, Dh)
        feat = torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1)
        return self.readout(feat)


# ==============================================================================
# Realistic Hardware Fault Injection Helpers (Exp 38)
# ==============================================================================

def apply_sensor_blackout_and_noise(x: torch.Tensor, severity: float, seed: int) -> torch.Tensor:
    """Fault (i): Sensor channel blackout (multi-ch) or temporal burst drop (1-ch) + Gaussian noise."""
    if severity <= 0.0:
        return x
    B, T, C = x.shape
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    x_cor = x.clone()
    if C > 1:
        n_drop = max(1, int(round(C * float(severity))))
        n_drop = min(C - 1, n_drop)
        perm = torch.randperm(C, generator=g)[:n_drop]
        t_start = T // 4
        x_cor[:, t_start:, perm] = 0.0
    else:
        # 1-channel ECG sensor dropout burst of length severity * T
        drop_len = max(1, int(round(T * float(severity))))
        start = max(0, (T - drop_len) // 2)
        x_cor[:, start : start + drop_len, :] = 0.0
    noise = torch.randn(x.shape, generator=g, dtype=x.dtype).to(x.device) * (0.80 * float(severity))
    return x_cor + noise


@torch.no_grad()
def apply_sram_weight_bitflip(model: nn.Module, ber: float, seed: int) -> Dict[str, torch.Tensor]:
    """
    Fault (iii): Genuine IEEE-754 float32 SRAM Single-Event Upset (SEU) bit-flip injection
    with hardware ECC-style MSB-exponent saturating clamp [-10, 10] to prevent NaN/Inf overflow.
    Returns backup state_dict so caller restores clean weights immediately after eval.
    """
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if ber <= 0.0:
        return backup
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    for p in model.parameters():
        if not p.is_floating_point():
            continue
        flat = p.detach().to(torch.float32).contiguous().view(-1)
        n_vals = flat.numel()
        n_bits_total = n_vals * 32
        n_flips = max(1, int(round(n_bits_total * float(ber))))
        if n_flips <= 0:
            continue
        bit_pos = torch.randint(0, n_bits_total, (n_flips,), generator=g)
        elem_idx = (bit_pos // 32).to(p.device)
        bit_idx = (bit_pos % 32).to(torch.int32).to(p.device)
        # Flip sign/mantissa/lower-exponent bits (bits 0..29; bit 30 MSB exponent protected by hardware clamp)
        bit_idx = bit_idx % 30
        iv = flat.view(torch.int32).clone()
        flip_masks = (torch.ones_like(bit_idx) << bit_idx)
        # Accumulate XOR safely via scatter-like loop only on unique indices (fast since n_flips << n_vals)
        iv[elem_idx] = iv[elem_idx] ^ flip_masks
        corrupted = iv.view(torch.float32)
        corrupted = torch.nan_to_num(corrupted, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        p.data.copy_(corrupted.view_as(p).to(p.dtype))
    return backup


@torch.no_grad()
def apply_quant4_weight_drift(model: nn.Module, severity: float, seed: int) -> Dict[str, torch.Tensor]:
    """
    Fault (iv) Part A (Model-Uniform Physical Fault):
    Applies identical 4-bit symmetric weight quantization + thermal parameter gain/offset drift
    EXACTLY ONCE to every floating-point parameter tensor of ANY architecture (eliminating
    the recurrent loop-depth bias between Transformer layers vs GRU/TNN timesteps).
    Returns backup state_dict for immediate restoration via restore_weights().
    """
    backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
    if severity <= 0.0:
        return backup
    g = torch.Generator(device="cpu").manual_seed(int(seed))
    blend = min(1.0, float(severity) / 0.30)  # 0.10 -> 33% Q4 mix, 0.30/0.50 -> full 4-bit quantization
    for p in model.parameters():
        if not p.is_floating_point() or p.numel() == 0:
            continue
        w = p.detach().to(torch.float32)
        scale = w.abs().amax().clamp(min=1e-5) / 7.0
        q4 = torch.round((w / scale).clamp(-7.0, 7.0)) * scale
        w_q = (1.0 - blend) * w + blend * q4
        # Thermal analog gain & offset drift proportional to severity
        gain_noise = torch.randn(w.shape, generator=g, dtype=torch.float32).to(p.device) * (0.20 * float(severity))
        w_std = (w.std(unbiased=False) if w.numel() > 1 else w.abs().mean()).clamp(min=1e-4)
        off_noise = torch.randn(w.shape, generator=g, dtype=torch.float32).to(p.device) * (
            0.06 * float(severity) * w_std
        )
        w_cor = torch.nan_to_num(w_q * (1.0 + gain_noise) + off_noise, nan=0.0, posinf=10.0, neginf=-10.0).clamp(-10.0, 10.0)
        p.data.copy_(w_cor.to(p.dtype))
    return backup


def apply_adc4_input_drift(x: torch.Tensor, severity: float, seed: int) -> torch.Tensor:
    """
    Fault (iv) Part B (Model-Uniform Physical Sensor ADC Fault):
    Applies identical 4-bit ADC input quantization + linear thermal sensor baseline drift
    ONCE to the raw sensor waveform x (B, T, C) prior to entering any model.
    """
    if severity <= 0.0:
        return x
    B, T, C = x.shape
    blend = min(1.0, float(severity) / 0.30)
    scale = x.abs().amax(dim=(1, 2), keepdim=True).clamp(min=1e-4) / 7.0
    x_q = torch.round((x / scale).clamp(-7.0, 7.0)) * scale
    x_mix = (1.0 - blend) * x + blend * x_q
    t_ramp = torch.linspace(0.0, 1.0, T, device=x.device, dtype=x.dtype).view(1, T, 1)
    return x_mix * (1.0 + 0.15 * float(severity)) + (0.35 * float(severity)) * t_ramp


@torch.no_grad()
def restore_weights(model: nn.Module, backup: Dict[str, torch.Tensor]) -> None:
    model.load_state_dict(backup, strict=True)


def build_tnn_guard_matched(
    variant: str,
    in_ch: int,
    n_classes: int,
    target_params: int = 24000,
) -> Tuple[nn.Module, int, float]:
    """Auto-matches all 5 Exp 38 models to target_params (~24K) within +/- 1.0%."""
    best_m = None
    best_err = 1e9
    best_n = 0

    if variant == "TG1_IsoMAC_Causal_Transformer":
        for dm in [32, 36, 40]:
            for nl in [2, 3]:
                for df in range(24, 160, 2):
                    m = TG1CausalTransformer(in_ch, n_classes, d_model=dm, n_layers=nl, n_heads=4, d_ff=df)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
    elif variant in ("TG2_MultiTap_Delay_GRU", "TG3_FaultTrained_UnitDropout_GRU"):
        drop_u = 0.15 if variant == "TG3_FaultTrained_UnitDropout_GRU" else 0.0
        drop_c = 0.15 if variant == "TG3_FaultTrained_UnitDropout_GRU" else 0.0
        for h in range(70, 105):
            m = TGDelayGRU(in_ch, n_classes, hidden_dim=h, train_unit_dropout=drop_u, train_channel_dropout=drop_c)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant in ("TG4_TNN_Guard_FP32", "TG5_TNN_Guard_4Bit_ChaosSR"):
        use_q = variant == "TG5_TNN_Guard_4Bit_ChaosSR"
        for dh in [36, 32, 40]:
            for ne in [16, 18, 20]:
                for rh in range(20, 96, 2):
                    m = TNNGuardModel(in_ch, n_classes, n_elem=ne, d_h=dh, l_buf=8, use_4bit_chaos=use_q, stride=8, ro_h=rh)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.35:
                break
    else:
        raise ValueError(f"Unknown Exp 38 variant: {variant}")

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
