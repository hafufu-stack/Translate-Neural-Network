"""
Experiment 47 Core: Universal Plug-In NeuOS Guard v2 vs. Ranger Clip vs. ZeroDetect
across 3 Clean-Trained Backbones (DelayGRU, TNN_MorphoCore, RoPE_Transformer)
and 5 Non-Oracle Hardware Fault Regimes (including Stealth In-Range & SRAM Weight SEU).

Key Scientific Design:
  - ZERO fault training: every backbone is trained strictly on clean intact data.
  - All 4 defense modes (D0_Undefended, D1_ZeroDetect_Rescale, D2_Ranger_Clip, D3_NeuOS_Guard_v2)
    are evaluated on the EXACT SAME clean-trained checkpoint (strict paired same-checkpoint audit).
  - Calibration statistics for D2_Ranger_Clip (0.1%-99.9% quantiles) and D3_NeuOS_Guard_v2
    (quantiles + clean temporal innovation/acceleration statistics) are measured EXCLUSIVELY on
    clean held-out validation data (`X_val`), with ZERO trainable parameters and ZERO fault oracle.
  - 100% deterministic, strictly causal, and bit-exact CUDA Graph compatible (`max_abs_diff == 0.0`).
"""
import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm, _make_unit_mask
from src.tnn_v8.waveformer import apply_rope, build_rope_cache

DEFENSE_MODES_47 = [
    "D0_Undefended",
    "D1_ZeroDetect_Rescale",
    "D2_Ranger_Clip",
    "D3_NeuOS_Guard_v2",
]

SHORT_DEF_47 = {
    "D0_Undefended": "D0 Undef",
    "D1_ZeroDetect_Rescale": "D1 ZeroDet",
    "D2_Ranger_Clip": "D2 Ranger",
    "D3_NeuOS_Guard_v2": "D3 NeuOSv2",
}

FAULT_MODES_47 = [
    "rail_plus2",
    "spike_noise",
    "stealth_inrange_stuck",
    "stealth_drift_stale",
]

SEU_BERS_47 = [5e-5, 2e-4, 1e-3]


# ==============================================================================
# Deterministic Sort-Based Median Helper (100% Bit-Exact in CUDA Graphs)
# ==============================================================================

def _det_median_dim(x: torch.Tensor, dim: int) -> torch.Tensor:
    n = x.shape[dim]
    xs = torch.sort(x, dim=dim).values
    i_lo = (n - 1) // 2
    i_hi = n // 2
    sl_lo = torch.narrow(xs, dim, i_lo, 1)
    sl_hi = torch.narrow(xs, dim, i_hi, 1)
    return 0.5 * (sl_lo + sl_hi)


# ==============================================================================
# Universal Plug-In Guard Module (Works on 2D (B,U), 3D (B,N,D), or Seq (B,T,U))
# ==============================================================================

class UniversalActivationGuard(nn.Module):
    """
    Universal, zero-trainable-parameter plug-in activation guard supporting:
      - D0_Undefended        : Pass-through (NaN/Inf sanitized to 0.0 for SEU safety)
      - D1_ZeroDetect_Rescale: Zero-activity detection + 1/alive_rate energy rescaling
      - D2_Ranger_Clip       : Hard clamp to clean X_val [0.1%, 99.9%] quantiles per unit
      - D3_NeuOS_Guard_v2    : Strictly non-oracle multi-symptom intrinsic health monitor:
          (1) Range/spike exceedance beyond calibrated [q_lo, q_hi] + NaN/Inf check
          (2) Zero silence & causal temporal variance collapse (catches Stealth In-Range Stuck!)
          (3) Causal 1st/2nd-order temporal innovation & stale-repeat anomaly
              (catches Stealth Slow Sine Drift & Stale Freeze strictly inside [q_lo, q_hi]!)
          (4) Robust cross-unit MAD-RMS energy outlier detection
          Softly isolates unhealthy units (replacing corrupted values with clean neutral baseline
          0.0) and applies bounded energy-preserving rescaling on surviving units.
    """

    def __init__(self, n_units: int, mode: str = "D0_Undefended"):
        super().__init__()
        self.n_units = int(n_units)
        self.mode = mode
        # Calibrated exclusively on clean validation data (registered buffers -> 0 trainable params!)
        self.register_buffer("calibrated", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("q_lo", torch.full((n_units,), -1.5))
        self.register_buffer("q_hi", torch.full((n_units,), 1.5))
        self.register_buffer("q_75", torch.full((n_units,), 0.35))
        self.register_buffer("mu_clean", torch.zeros(n_units))
        self.register_buffer("sd_clean", torch.ones(n_units))
        self.register_buffer("innov1_q01", torch.full((n_units,), 1e-3))
        self.register_buffer("innov1_q99", torch.full((n_units,), 1.2))
        self.register_buffer("innov2_q01", torch.full((n_units,), 1e-3))
        self.register_buffer("var_q01", torch.full((n_units,), 1e-4))
        self.register_buffer("unit_is_dynamic", torch.ones(n_units))

    def set_mode(self, mode: str) -> None:
        assert mode in DEFENSE_MODES_47, f"Unknown defense mode: {mode}"
        self.mode = mode

    @torch.no_grad()
    def fit_from_clean_traces(self, traces: torch.Tensor) -> None:
        """
        Calibrates clean statistics from validation activation traces of shape (M, T, U)
        where U = n_units (for 3D TNN tiles (B, T, N, D), caller passes per-tile scalar summaries
        or per-channel traces). Uses ONLY clean validation data!
        """
        # traces: (M, T, U) on CPU or GPU
        tr = traces.detach().float()
        M, T, U = tr.shape
        assert U == self.n_units, f"Expected {self.n_units} units, got {U}"
        flat = tr.reshape(-1, U)  # (M*T, U)

        # Subsample if huge to keep quantile computation fast & memory-safe
        if flat.shape[0] > 65536:
            idx = torch.linspace(0, flat.shape[0] - 1, 65536, device=flat.device).long()
            flat_q = flat[idx]
        else:
            flat_q = flat

        q_lo = torch.quantile(flat_q, 0.001, dim=0)
        q_hi = torch.quantile(flat_q, 0.999, dim=0)
        q_75 = torch.quantile(flat_q, 0.75, dim=0)
        mu = flat.mean(dim=0)
        sd = flat.std(dim=0, unbiased=False).clamp(min=1e-4)

        # Causal temporal window statistics (4-step window)
        if T >= 4:
            d1 = (tr[:, 1:, :] - tr[:, :-1, :]).abs()  # (M, T-1, U)
            d2 = (tr[:, 2:, :] - 2.0 * tr[:, 1:-1, :] + tr[:, :-2, :]).abs()  # (M, T-2, U)
            # 4-step sliding temporal variance & mean innovation
            w4 = tr.unfold(dimension=1, size=4, step=1)  # (M, T-3, U, 4)
            w_var = w4.var(dim=-1, unbiased=False).reshape(-1, U)
            w_d1 = d1.unfold(dimension=1, size=3, step=1).mean(dim=-1).reshape(-1, U)
            w_d2 = d2.unfold(dimension=1, size=2, step=1).mean(dim=-1).reshape(-1, U)
            if w_var.shape[0] > 32768:
                idxw = torch.linspace(0, w_var.shape[0] - 1, 32768, device=tr.device).long()
                w_var, w_d1, w_d2 = w_var[idxw], w_d1[idxw], w_d2[idxw]
            var_q01 = torch.quantile(w_var, 0.01, dim=0)
            i1_q01 = torch.quantile(w_d1, 0.01, dim=0)
            i1_q99 = torch.quantile(w_d1, 0.99, dim=0)
            i2_q01 = torch.quantile(w_d2, 0.01, dim=0)
            # Mark units that are genuinely active in clean validation (avoid flagging dead ReLU/SiLU units!)
            is_dyn = (torch.quantile(w_var, 0.50, dim=0) > 1e-5).float()
        else:
            var_q01 = torch.full((U,), 1e-5, device=tr.device)
            i1_q01 = torch.full((U,), 1e-4, device=tr.device)
            i1_q99 = (2.0 * sd).to(tr.device)
            i2_q01 = torch.full((U,), 1e-4, device=tr.device)
            is_dyn = torch.ones((U,), device=tr.device)

        dev = self.q_lo.device
        self.q_lo.copy_(q_lo.to(dev))
        self.q_hi.copy_(q_hi.to(dev))
        self.q_75.copy_(q_75.to(dev))
        self.mu_clean.copy_(mu.to(dev))
        self.sd_clean.copy_(sd.to(dev))
        self.innov1_q01.copy_(i1_q01.to(dev))
        self.innov1_q99.copy_(i1_q99.to(dev))
        self.innov2_q01.copy_(i2_q01.to(dev))
        self.var_q01.copy_(var_q01.to(dev))
        self.unit_is_dynamic.copy_(is_dyn.to(dev))
        self.calibrated.fill_(1)

    def step_health_2d(
        self,
        h: torch.Tensor,
        hist: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Single-timestep guard for recurrent 2D states h: (B, U) with causal history ring
        hist: (B, 4, U) storing [h_{t-1}, h_{t-2}, h_{t-3}, h_{t-4}].
        Returns (h_safe, health, rescale_factor):
          - h_safe: guarded activation for projection/readout (B, U)
          - health: soft health score in [0, 1] of shape (B, U)
          - rescale_factor: bounded energy-preservation multiplier (B, 1)
        """
        B, U = h.shape
        finite_mask = torch.isfinite(h).float()
        h_fin = torch.where(torch.isfinite(h), h, torch.zeros_like(h))

        if self.mode == "D0_Undefended":
            return h_fin, finite_mask, h.new_ones((B, 1))

        if self.mode == "D1_ZeroDetect_Rescale":
            if step_idx == 0:
                return h_fin, finite_mask, h.new_ones((B, 1))
            alive = ((h_fin.detach().abs() > 1e-6).float() * finite_mask)
            rate = alive.mean(dim=-1, keepdim=True).clamp(min=0.20)
            return h_fin, alive, 1.0 / rate

        q_lo = self.q_lo.unsqueeze(0)
        q_hi = self.q_hi.unsqueeze(0)

        if self.mode == "D2_Ranger_Clip":
            h_clamped = torch.minimum(torch.maximum(h_fin, q_lo), q_hi)
            return h_clamped, finite_mask, h.new_ones((B, 1))

        # --- D3_NeuOS_Guard_v2 (Universal Non-Oracle Multi-Symptom Health) ---
        hd = h_fin.detach()
        span = (q_hi - q_lo).clamp(min=0.25)
        # 1. Range / extreme spike breach (softly suppresses out-of-range rail +2.0, noise N(0,2.5), SEU spikes)
        over_hi = (hd - (q_hi + 0.12 * span)).clamp(min=0.0) / span
        under_lo = ((q_lo - 0.12 * span) - hd).clamp(min=0.0) / span
        range_ex = over_hi + under_lo
        h_range = torch.sigmoid(4.0 - 18.0 * range_ex) * finite_mask

        if step_idx < 3:
            # Before 4 causal frames accumulate, still catch range breaches and exact zero silence (t>=1)
            if step_idx >= 1:
                h_z = torch.sigmoid((hd.abs() - 1e-4) * 5000.0)
                health = (h_range * (1.0 - self.unit_is_dynamic.unsqueeze(0) * (1.0 - h_z))).clamp(0.0, 1.0)
            else:
                health = h_range.clamp(0.0, 1.0)
        else:
            p1, p2, p3 = hist[:, 0].detach(), hist[:, 1].detach(), hist[:, 2].detach()
            win4 = torch.stack([hd, p1, p2, p3], dim=1)  # (B, 4, U)

            # 2. Temporal variance collapse (catches BOTH Stuck-at-Zero AND Stealth In-Range Stuck!)
            w_var = win4.var(dim=1, unbiased=False)  # (B, U)
            var_thr = (0.04 * self.var_q01.unsqueeze(0)).clamp(min=1e-7, max=2e-5)
            h_var = torch.sigmoid((w_var - var_thr) / (0.25 * var_thr + 1e-8))

            # 3. Causal 1st & 2nd-order innovation + stale-repeat detection
            #    Catches BOTH Stealth Slow Sine Drift (d2 collapses!) AND Stale Repeat Freeze (exact lag match!)
            d1_a = (hd - p1).abs()
            d1_b = (p1 - p2).abs()
            d1_c = (p2 - p3).abs()
            d1_mean = (d1_a + d1_b + d1_c) / 3.0
            d2_a = (hd - 2.0 * p1 + p2).abs()
            d2_b = (p1 - 2.0 * p2 + p3).abs()
            d2_mean = 0.5 * (d2_a + d2_b)

            # Stale exact-repeat detection at lags 1, 2, 3, 4
            p4 = hist[:, 3].detach()
            min_lag_diff = torch.minimum(
                torch.minimum((hd - p1).abs(), (hd - p2).abs()),
                torch.minimum((hd - p3).abs(), (hd - p4).abs()),
            )
            h_stale = torch.sigmoid((min_lag_diff - 2e-5) * 150000.0)

            # Smooth sinusoidal slow drift has very low 2nd-order acceleration d2 relative to clean dynamics
            # AND smooth monotonic drift has |hd - p3| >> d2_mean
            i2_thr = (0.14 * self.innov2_q01.unsqueeze(0)).clamp(min=1e-5)
            drift_ratio = (hd - p3).abs() / (d2_mean + 1e-5)
            is_smooth_drift = ((d2_mean < i2_thr) & (drift_ratio > 3.5)).float()
            h_drift = 1.0 - 0.96 * is_smooth_drift

            # Excessive innovation jitter (catches noise storms even if values happen to land in-range)
            i1_hi = (1.65 * self.innov1_q99.unsqueeze(0)).clamp(min=0.35)
            jitter_ex = (d1_mean - i1_hi).clamp(min=0.0) / i1_hi
            h_jitter = torch.sigmoid(4.0 - 8.0 * jitter_ex)

            # Only apply dynamic checks to units that are genuinely dynamic on clean X_val
            dyn = self.unit_is_dynamic.unsqueeze(0)
            h_dyn = (h_var * h_stale * h_drift * h_jitter)
            h_dyn_eff = 1.0 - dyn * (1.0 - h_dyn)

            # 4. Cross-unit peer-normalized energy outlier check (sort-based exact median, CUDA Graph safe)
            z_abs = (hd - self.mu_clean.unsqueeze(0)).abs() / self.sd_clean.unsqueeze(0).clamp(min=0.05)
            med_z = _det_median_dim(z_abs, dim=1)
            mad_z = _det_median_dim((z_abs - med_z).abs(), dim=1).clamp(min=0.35)
            peer_ex = ((z_abs - med_z) / (1.4826 * mad_z) - 5.5).clamp(min=0.0)
            h_peer = torch.sigmoid(4.0 - 2.0 * peer_ex)

            health = (h_range * h_dyn_eff * h_peer).clamp(0.0, 1.0)

        # Zero-bias centered energy-preserving imputation (eliminates both pinned-rail bias & mean double-counting!)
        h_clamped = torch.minimum(torch.maximum(h_fin, q_lo), q_hi)
        mu_c = self.mu_clean.unsqueeze(0)
        alive_rate = health.mean(dim=-1, keepdim=True).clamp(min=0.35)
        rescale = (1.0 / alive_rate).clamp(max=2.2)
        h_safe = mu_c + (health * (h_clamped - mu_c)) * rescale
        return h_safe, health, h.new_ones((B, 1))

    def forward_sequence_causal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Fully vectorized, strictly causal sequence guard for Transformers: x of shape (B, T, U).
        Returns (x_guarded, health) with ZERO future leakage and 100% CUDA Graph compatibility.
        """
        B, T, U = x.shape
        finite_mask = torch.isfinite(x).float()
        x_fin = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        if self.mode == "D0_Undefended":
            return x_fin, finite_mask

        if self.mode == "D1_ZeroDetect_Rescale":
            alive = ((x_fin.detach().abs() > 1e-6).float() * finite_mask)
            rate = alive.mean(dim=-1, keepdim=True).clamp(min=0.20)
            return x_fin / rate, alive

        q_lo = self.q_lo.view(1, 1, U)
        q_hi = self.q_hi.view(1, 1, U)
        if self.mode == "D2_Ranger_Clip":
            return torch.minimum(torch.maximum(x_fin, q_lo), q_hi), finite_mask

        # --- D3_NeuOS_Guard_v2 strictly causal over sequence dimension T ---
        xd = x_fin.detach()
        span = (q_hi - q_lo).clamp(min=0.25)
        range_ex = (
            (xd - (q_hi + 0.12 * span)).clamp(min=0.0)
            + ((q_lo - 0.12 * span) - xd).clamp(min=0.0)
        ) / span
        h_range = torch.sigmoid(4.0 - 18.0 * range_ex) * finite_mask

        if T >= 5:
            # Causal lags via left-padding (strictly uses t, t-1, t-2, t-3, t-4; zero future leak!)
            x_pad = F.pad(xd.transpose(1, 2), (4, 0), mode="replicate").transpose(1, 2)  # (B, T+4, U)
            p0 = x_pad[:, 4 : 4 + T]
            p1 = x_pad[:, 3 : 3 + T]
            p2 = x_pad[:, 2 : 2 + T]
            p3 = x_pad[:, 1 : 1 + T]
            p4 = x_pad[:, 0 : T]

            win4 = torch.stack([p0, p1, p2, p3], dim=-1)  # (B, T, U, 4)
            w_var = win4.var(dim=-1, unbiased=False)
            var_thr = (0.04 * self.var_q01.view(1, 1, U)).clamp(min=1e-7, max=2e-5)
            h_var = torch.sigmoid((w_var - var_thr) / (0.25 * var_thr + 1e-8))

            d1_mean = ((p0 - p1).abs() + (p1 - p2).abs() + (p2 - p3).abs()) / 3.0
            d2_mean = 0.5 * ((p0 - 2.0 * p1 + p2).abs() + (p1 - 2.0 * p2 + p3).abs())

            min_lag_diff = torch.minimum(
                torch.minimum((p0 - p1).abs(), (p0 - p2).abs()),
                torch.minimum((p0 - p3).abs(), (p0 - p4).abs()),
            )
            h_stale = torch.sigmoid((min_lag_diff - 2e-5) * 150000.0)

            i2_thr = (0.14 * self.innov2_q01.view(1, 1, U)).clamp(min=1e-5)
            drift_ratio = (p0 - p3).abs() / (d2_mean + 1e-5)
            is_smooth_drift = ((d2_mean < i2_thr) & (drift_ratio > 3.5)).float()
            h_drift = 1.0 - 0.96 * is_smooth_drift

            i1_hi = (1.65 * self.innov1_q99.view(1, 1, U)).clamp(min=0.35)
            jitter_ex = (d1_mean - i1_hi).clamp(min=0.0) / i1_hi
            h_jitter = torch.sigmoid(4.0 - 8.0 * jitter_ex)

            # Mask out t < 4 from dynamic window flags so replicate-pad at start never false-alarms
            t_valid = (torch.arange(T, device=x.device) >= 4).float().view(1, T, 1)
            dyn = self.unit_is_dynamic.view(1, 1, U) * t_valid
            h_dyn = h_var * h_stale * h_drift * h_jitter
            h_dyn_eff = 1.0 - dyn * (1.0 - h_dyn)
        else:
            h_dyn_eff = x.new_ones((B, T, U))

        z_abs = (xd - self.mu_clean.view(1, 1, U)).abs() / self.sd_clean.view(1, 1, U).clamp(min=0.05)
        med_z = _det_median_dim(z_abs, dim=2)
        mad_z = _det_median_dim((z_abs - med_z).abs(), dim=2).clamp(min=0.35)
        peer_ex = ((z_abs - med_z) / (1.4826 * mad_z) - 5.5).clamp(min=0.0)
        h_peer = torch.sigmoid(4.0 - 2.0 * peer_ex)

        health = (h_range * h_dyn_eff * h_peer).clamp(0.0, 1.0)
        x_clamped = torch.minimum(torch.maximum(x_fin, q_lo), q_hi)
        alive_rate = health.mean(dim=-1, keepdim=True).clamp(min=0.25)
        # Replace corrupted units with 0.0 and preserve layer output energy across surviving units
        x_out = (health * x_clamped) / alive_rate
        return x_out, health


# ==============================================================================
# Unified 5-Mode Fault Injector (Same Exact Physics Across All Backbones!)
# ==============================================================================

def apply_fault_v11_step(
    h: torch.Tensor,
    alive_mask: torch.Tensor,
    fault_mode: str,
    step_idx: int,
    t_fault: int,
    fault_seed: int,
    q_75: torch.Tensor,
    mu_clean: torch.Tensor,
    sd_clean: torch.Tensor,
    stale_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Applies non-oracle hardware fault to faulty units (alive_mask == 0) for step t >= t_fault.
    Works for both 2D GRU hidden (B, H) and 3D TNN tiles (B, N, D).
    """
    m = alive_mask.unsqueeze(-1) if h.dim() == 3 else alive_mask
    if fault_mode == "rail_plus2":
        return h * m + (1.0 - m) * 2.0
    if fault_mode == "spike_noise":
        g = torch.Generator(device="cpu").manual_seed(int(fault_seed * 1009 + step_idx))
        storm = torch.randn(h.shape, generator=g, dtype=h.dtype).to(h.device) * 2.5
        return h * m + (1.0 - m) * storm
    if fault_mode == "stealth_inrange_stuck":
        # Strictly inside clean distribution [q_lo, q_hi], non-zero: clean 75th quantile per unit!
        # Invisible to BOTH ZeroDetect and Ranger Clip!
        if h.dim() == 3:
            # Broadcast (N,) -> (1, N, 1) with deterministic mild channel offset inside [-0.6, 0.6]
            target = q_75.view(1, -1, 1).expand_as(h)
        else:
            target = q_75.view(1, -1).expand_as(h)
        # Ensure non-zero even if q_75 happened to be near 0
        target = torch.where(target.abs() < 0.08, torch.sign(target + 1e-4) * 0.25, target)
        return h * m + (1.0 - m) * target
    if fault_mode == "stealth_drift_stale":
        # Half of faulty units exhibit in-range slow sinusoidal drift; half emit stale frozen value!
        U = alive_mask.shape[1]
        is_drift = ((torch.arange(U, device=h.device) % 2) == 0).float()
        phase = torch.linspace(0.0, 2.0 * math.pi, U, device=h.device)
        if h.dim() == 3:
            mu_b = mu_clean.view(1, U, 1)
            sd_b = sd_clean.view(1, U, 1).clamp(min=0.15)
            ph_b = phase.view(1, U, 1)
            dr_b = is_drift.view(1, U, 1)
        else:
            mu_b = mu_clean.view(1, U)
            sd_b = sd_clean.view(1, U).clamp(min=0.15)
            ph_b = phase.view(1, U)
            dr_b = is_drift.view(1, U)
        drift_val = mu_b + 0.65 * sd_b * torch.sin(0.09 * float(step_idx) + ph_b)
        stale_val = stale_buf if stale_buf is not None else (mu_b + 0.30 * sd_b)
        corrupt = dr_b * drift_val + (1.0 - dr_b) * stale_val
        return h * m + (1.0 - m) * corrupt
    raise ValueError(f"Unknown fault_mode: {fault_mode}")


def apply_fault_v11_sequence(
    x: torch.Tensor,
    fault_mode: str,
    fault_frac: float,
    fault_seed: int,
    guard: UniversalActivationGuard,
) -> torch.Tensor:
    """Applies non-oracle hardware fault to Transformer FFN channels (B, T, U) from t >= T//4."""
    if fault_frac <= 0.0 or fault_mode == "none":
        return x
    B, T, U = x.shape
    t_fault = max(4, T // 4)
    alive = _make_unit_mask(B, U, fault_frac, x.device, fault_seed)  # (B, U)
    t_mask = (torch.arange(T, device=x.device) >= t_fault).float().view(1, T, 1)
    bad = (1.0 - alive.unsqueeze(1)) * t_mask  # (B, T, U)

    if fault_mode == "rail_plus2":
        corrupt = x.new_full(x.shape, 2.0)
    elif fault_mode == "spike_noise":
        g = torch.Generator(device="cpu").manual_seed(int(fault_seed * 1009 + 7))
        corrupt = torch.randn(x.shape, generator=g, dtype=x.dtype).to(x.device) * 2.5
    elif fault_mode == "stealth_inrange_stuck":
        q75 = guard.q_75.view(1, 1, U)
        q75 = torch.where(q75.abs() < 0.08, torch.sign(q75 + 1e-4) * 0.25, q75)
        corrupt = q75.expand_as(x)
    elif fault_mode == "stealth_drift_stale":
        ts = torch.arange(T, device=x.device, dtype=x.dtype).view(1, T, 1)
        ph = torch.linspace(0.0, 2.0 * math.pi, U, device=x.device).view(1, 1, U)
        mu_b = guard.mu_clean.view(1, 1, U)
        sd_b = guard.sd_clean.view(1, 1, U).clamp(min=0.15)
        drift_val = mu_b + 0.65 * sd_b * torch.sin(0.09 * ts + ph)
        stale_val = x[:, t_fault - 1 : t_fault, :].detach().expand_as(x)
        is_drift = ((torch.arange(U, device=x.device) % 2) == 0).float().view(1, 1, U)
        corrupt = is_drift * drift_val + (1.0 - is_drift) * stale_val
    else:
        raise ValueError(f"Unknown fault_mode: {fault_mode}")

    return x * (1.0 - bad) + corrupt * bad


@torch.no_grad()
def inject_ieee754_weight_seu(model: nn.Module, ber: float, seed: int) -> Dict[str, torch.Tensor]:
    """
    Injects physical IEEE-754 float32 SRAM bit-flips at bit-error-rate `ber` into all
    trainable 2D+ weight tensors (Linear/GRU/Conv weights, excluding embeddings & norms).
    Returns backup state dict of modified parameters for exact clean restoration!
    """
    rng = np.random.default_rng(int(seed))
    backups: Dict[str, torch.Tensor] = {}
    if ber <= 0.0:
        return backups

    for name, p in model.named_parameters():
        if p.ndim < 2 or "tok_emb" in name or "emb" in name or "norm" in name:
            continue
        backups[name] = p.detach().clone()
        arr_f = p.detach().cpu().float().numpy().copy()
        n_floats = arr_f.size
        n_bits = n_floats * 32
        n_flips = int(rng.binomial(n_bits, float(ber)))
        if n_flips > 0:
            arr_u = arr_f.view(np.uint32).reshape(-1)
            bit_pos = rng.integers(0, n_bits, size=n_flips)
            elem_idx = bit_pos // 32
            bit_idx = (bit_pos % 32).astype(np.uint32)
            for ei, bi in zip(elem_idx, bit_idx):
                arr_u[ei] ^= np.uint32(1) << bi
            corrupted = torch.from_numpy(arr_u.view(np.float32).reshape(p.shape)).to(p.device, dtype=p.dtype)
            # Only sanitize literal NaN/Inf weights so finite real bit-flips (incl. large exponents) remain!
            corrupted = torch.where(torch.isfinite(corrupted), corrupted, torch.zeros_like(corrupted))
            p.copy_(corrupted)
    return backups


@torch.no_grad()
def restore_weight_backup(model: nn.Module, backups: Dict[str, torch.Tensor]) -> None:
    if not backups:
        return
    p_map = dict(model.named_parameters())
    for name, orig in backups.items():
        if name in p_map:
            p_map[name].copy_(orig)


# ==============================================================================
# Backbone 1: Clean-Trained DelayGRU with Universal Guard (~24K +/- 1.0%)
# ==============================================================================

class GuardedDelayGRU47(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, hidden_dim: int, taps: Tuple[int, ...] = (1, 4, 16, 48)):
        super().__init__()
        self.in_ch = in_ch
        self.hidden_dim = hidden_dim
        self.taps = taps
        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        self.guard = UniversalActivationGuard(hidden_dim, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    @torch.no_grad()
    def calibrate_guard(self, loader: Any, device: torch.device) -> None:
        self.eval()
        self.set_defense_mode("D0_Undefended")
        traces = []
        for xb, _ in loader:
            xb = xb.to(device)
            out, _ = self.gru(xb)
            traces.append(out.detach())
        self.guard.fit_from_clean_traces(torch.cat(traces, dim=0))

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        use_guard = self.guard.mode != "D0_Undefended"

        if (not has_fault) and (not use_guard):
            out, _ = self.gru(x)
            ro_out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
        else:
            h = x.new_zeros((B, self.hidden_dim))
            hist = x.new_zeros((B, 4, self.hidden_dim))
            t_fault = max(4, T // 4)
            alive = _make_unit_mask(B, self.hidden_dim, fault_frac, x.device, fault_seed) if has_fault else None
            stale_snap = x.new_zeros((B, self.hidden_dim))

            w_ih, w_hh = self.gru.weight_ih_l0, self.gru.weight_hh_l0
            b_ih, b_hh = self.gru.bias_ih_l0, self.gru.bias_hh_l0
            gi_all = F.linear(x, w_ih, b_ih)

            ro_outs = []
            h_prev_safe = h
            rsc_prev = x.new_ones((B, 1))
            for t in range(T):
                if t == 0:
                    gh = F.linear(h, w_hh, b_hh)
                else:
                    # Reuse the single-per-cycle guarded state from t-1 (2x faster & physically accurate!)
                    gh = F.linear(h_prev_safe, w_hh) * rsc_prev + b_hh

                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h = (1.0 - z) * n + z * h

                if has_fault and t == t_fault - 1:
                    stale_snap = h.detach().clone()
                if has_fault and t >= t_fault:
                    h = apply_fault_v11_step(
                        h, alive, fault_mode, t, t_fault, fault_seed,
                        self.guard.q_75, self.guard.mu_clean, self.guard.sd_clean, stale_snap,
                    )

                h_prev_safe, _, rsc_prev = self.guard.step_health_2d(h, hist, t)
                hist = torch.cat([h.detach().unsqueeze(1), hist[:, :-1]], dim=1)
                ro_outs.append(h_prev_safe * rsc_prev)

            ro_out = torch.stack(ro_outs, dim=1)

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = ro_out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            tap_sum = tap_sum + w_t[k] * ro_out[:, max(0, T - 1 - tap), :]
        return self.head(torch.cat([self.norm(ro_out.mean(dim=1)), self.norm(tap_sum)], dim=-1))


# ==============================================================================
# Backbone 2: Clean-Trained TNN_MorphoCore with Universal Guard (~24K +/- 1.0%)
# ==============================================================================

class GuardedTNNMorphoCore47(nn.Module):
    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        n_elem: int = 16,
        d_h: int = 36,
        l_buf: int = 8,
        stride: int = 8,
        ro_h: int = 36,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_elem = n_elem
        self.d_h = d_h
        self.l_buf = l_buf
        self.stride = stride
        self.n_bands = 4
        assert d_h % self.n_bands == 0
        self.band_dim = d_h // self.n_bands

        self.stem_conv = nn.Conv1d(in_ch, d_h, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_h)
        self.elem_in_w = nn.Parameter(torch.randn(n_elem, d_h) * 0.85)
        self.elem_in_b = nn.Parameter(torch.zeros(n_elem, d_h))

        self.init_pos = nn.Parameter(torch.randn(n_elem, 3) * 0.9)
        self.inertia_logit = nn.Parameter(torch.linspace(-2.0, 2.0, n_elem))
        self.log_speed = nn.Parameter(torch.zeros(n_elem))
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.phase_off = nn.Parameter(torch.zeros(n_elem, self.n_bands))

        r_aff = max(8, d_h // 2)
        self.aff_q = nn.Linear(d_h, r_aff, bias=False)
        self.aff_k = nn.Linear(d_h, r_aff, bias=False)
        self.cell = nn.GRUCell(2 * d_h, d_h)
        self.move_net = nn.Linear(2 * d_h + 1, 3)
        self.wake_scale = nn.Parameter(torch.tensor(2.0))
        self.wake_bias = nn.Parameter(torch.tensor(-0.5))

        self.out_norm = RMSNorm(d_h)
        self.readout = nn.Sequential(nn.Linear(2 * d_h, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        # Universal Guard monitors per-element signed summary energy (B, N) AND per-channel bounds!
        self.guard = UniversalActivationGuard(n_elem, mode="D0_Undefended")
        self.chan_guard = UniversalActivationGuard(n_elem * d_h, mode="D0_Undefended")
        orthogonal_unit_init(self)
        with torch.no_grad():
            self.elem_in_w.copy_(torch.randn_like(self.elem_in_w) * 0.85)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)
        self.chan_guard.set_mode(mode)

    @torch.no_grad()
    def calibrate_guard(self, loader: Any, device: torch.device) -> None:
        self.eval()
        self.set_defense_mode("D0_Undefended")
        elem_traces = []
        chan_traces = []
        for xb, _ in loader:
            xb = xb.to(device)
            _, h_tr = self._forward_impl(xb, return_trace=True)  # (B, S, N, Dh)
            elem_traces.append(h_tr.mean(dim=-1).detach())  # (B, S, N)
            chan_traces.append(h_tr.reshape(h_tr.shape[0], h_tr.shape[1], -1).detach())  # (B, S, N*Dh)
        self.guard.fit_from_clean_traces(torch.cat(elem_traces, dim=0))
        self.chan_guard.fit_from_clean_traces(torch.cat(chan_traces, dim=0))

    def _forward_impl(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        return_trace: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        B, _, _ = x.shape
        N, Dh, Lbuf = self.n_elem, self.d_h, self.l_buf
        frames = F.silu(self.stem_norm(self.stem_conv(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]

        pos = 2.5 * torch.tanh(self.init_pos).unsqueeze(0).expand(B, N, 3).clone()
        h = x.new_zeros((B, N, Dh))
        ring = x.new_zeros((B, Lbuf, N, Dh))
        hist_c = x.new_zeros((B, 4, N * Dh))

        mass = torch.sigmoid(self.inertia_logit).view(1, N, 1)
        speed = (F.softplus(self.log_speed) + 0.45).view(1, 1, N)

        s_fault = max(4, S // 4)
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        hw_mask = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else x.new_ones((B, N))
        stale_snap = x.new_zeros((B, N, Dh))

        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)
        ph_i = self.phase_off.transpose(0, 1).view(1, self.n_bands, N, 1)
        ph_j = self.phase_off.transpose(0, 1).view(1, self.n_bands, 1, N)

        pooled_hist = []
        trace_list = [] if return_trace else None
        mode = self.guard.mode

        for s in range(S):
            if mode == "D0_Undefended":
                h_eff = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
                health = x.new_ones((B, N))
            else:
                h_flat = h.reshape(B, N * Dh)
                h_safe_f, h_health_f, _ = self.chan_guard.step_health_2d(h_flat, hist_c, s)
                h_eff = h_safe_f.view(B, N, Dh)
                # Aggregate channel health -> element health (strictly non-oracle)
                if mode == "D2_Ranger_Clip":
                    health = x.new_ones((B, N))
                else:
                    health = h_health_f.view(B, N, Dh).mean(dim=-1)

            obs_def = (1.0 - health.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)
            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed).clamp(0.0, float(Lbuf - 1) - 1e-4)

            q_a = self.aff_q(h_eff)
            k_a = self.aff_k(h_eff)
            aff_logits = torch.matmul(q_a, k_a.transpose(-2, -1)) * (1.0 / math.sqrt(q_a.shape[-1]))
            if mode == "D3_NeuOS_Guard_v2":
                aff_logits = aff_logits + torch.log(health.clamp(min=1e-4)).unsqueeze(1) * 4.0
            elif mode == "D1_ZeroDetect_Rescale" and s > 0:
                aff_logits = aff_logits.masked_fill(health.unsqueeze(1) < 0.5, -1e9)
            aff = F.softmax(aff_logits, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, Dh)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph_i - ph_j)
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, self.n_bands, self.band_dim).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, Dh)

            inp = frames[:, s].unsqueeze(1) * self.elem_in_w.unsqueeze(0) + self.elem_in_b.unsqueeze(0)
            surp = (inp - msg).pow(2).mean(dim=-1, keepdim=True).sqrt()
            wake = torch.sigmoid(self.wake_scale * (surp + 2.5 * obs_def) + self.wake_bias)

            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * Dh), h.reshape(B * N, Dh)).view(B, N, Dh)
            leak = (1.0 - mass) * 0.85 + 0.15 + 0.65 * mass * wake
            h = h + leak.clamp(0.05, 1.0) * (h_new - h)

            if has_fault and s == s_fault - 1:
                stale_snap = h.detach().clone()
            if has_fault and s >= s_fault:
                # Use exact per-channel clean bounds so stealth faults are 100% strictly in-range per channel!
                q75_c = self.chan_guard.q_75.view(1, N, Dh)
                mu_c = self.chan_guard.mu_clean.view(1, N, Dh)
                sd_c = self.chan_guard.sd_clean.view(1, N, Dh).clamp(min=0.12)
                m = hw_mask.unsqueeze(-1)
                if fault_mode == "rail_plus2":
                    h = h * m + (1.0 - m) * 2.0
                elif fault_mode == "spike_noise":
                    g = torch.Generator(device="cpu").manual_seed(int(fault_seed * 1009 + s))
                    storm = torch.randn(h.shape, generator=g, dtype=h.dtype).to(h.device) * 2.5
                    h = h * m + (1.0 - m) * storm
                elif fault_mode == "stealth_inrange_stuck":
                    tgt = torch.where(q75_c.abs() < 0.08, torch.sign(q75_c + 1e-4) * 0.25, q75_c).expand_as(h)
                    h = h * m + (1.0 - m) * tgt
                elif fault_mode == "stealth_drift_stale":
                    is_dr = ((torch.arange(N, device=h.device) % 2) == 0).float().view(1, N, 1)
                    ph = torch.linspace(0.0, 2.0 * math.pi, N, device=h.device).view(1, N, 1)
                    dr_v = mu_c + 0.65 * sd_c * torch.sin(0.09 * float(s) + ph)
                    corrupt = is_dr * dr_v + (1.0 - is_dr) * stale_snap
                    h = h * m + (1.0 - m) * corrupt
                else:
                    raise ValueError(f"Unknown fault_mode: {fault_mode}")

            if mode == "D0_Undefended":
                h_post = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
                post_health = x.new_ones((B, N))
            else:
                h_sf, h_hf, _ = self.chan_guard.step_health_2d(h.reshape(B, N * Dh), hist_c, s)
                h_post = h_sf.view(B, N, Dh)
                post_health = x.new_ones((B, N)) if mode == "D2_Ranger_Clip" else h_hf.view(B, N, Dh).mean(dim=-1)

            hist_c = torch.cat([h.detach().reshape(B, 1, N * Dh), hist_c[:, :-1]], dim=1)
            if return_trace:
                trace_list.append(h_post.detach())

            rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.15)
            rep_mask = (post_health.unsqueeze(1) * post_health.unsqueeze(2)).unsqueeze(-1)
            steric = (rep_vec * rep_mask).sum(dim=2) * 0.04
            dp = 0.25 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
            mobility = (1.0 - mass) * (0.25 + 0.75 * wake) * post_health.unsqueeze(-1)
            pos = (pos + mobility * (dp + steric)).clamp(-2.5, 2.5)

            # Store guarded clean values into ring buffer under D2/D3 so corrupted units don't poison future lags!
            ring = torch.cat([(h_post if mode in ("D2_Ranger_Clip", "D3_NeuOS_Guard_v2") else h).unsqueeze(1), ring[:, :-1]], dim=1)

            if mode in ("D1_ZeroDetect_Rescale", "D3_NeuOS_Guard_v2"):
                w_pool = post_health / post_health.sum(dim=1, keepdim=True).clamp(min=1e-4)
                pooled_hist.append((h_post * w_pool.unsqueeze(-1)).sum(dim=1))
            else:
                pooled_hist.append(h_post.mean(dim=1))

        h_seq = torch.stack(pooled_hist, dim=1)
        logits = self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))
        tr_out = torch.stack(trace_list, dim=1) if return_trace else None
        return logits, tr_out

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
    ) -> torch.Tensor:
        logits, _ = self._forward_impl(x, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed)
        return logits


# ==============================================================================
# Backbone 3: Clean-Trained RoPE Transformer with Universal FFN & Attn Guard (~128K +/- 1.0%)
# ==============================================================================

class GuardedRoPEBlock47(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.d_ff = d_ff

        self.ln1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.qkv_guard = UniversalActivationGuard(3 * d_model, mode="D0_Undefended")
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.attn_guard = UniversalActivationGuard(d_model, mode="D0_Undefended")

        self.ln2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.ffn_guard = UniversalActivationGuard(d_ff, mode="D0_Undefended")
        self.ffn_out_guard = UniversalActivationGuard(d_model, mode="D0_Undefended")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        B, T, D = x.shape
        H, Dh = self.n_heads, self.head_dim

        h1 = self.ln1(x)
        qkv_raw = self.qkv(h1)
        if collect_traces is not None:
            collect_traces["qkv"].append(qkv_raw.detach())
        qkv_g, _ = self.qkv_guard.forward_sequence_causal(qkv_raw)
        qkv = qkv_g.view(B, T, 3, H, Dh)
        q = apply_rope(qkv[:, :, 0].transpose(1, 2), cos, sin)
        k = apply_rope(qkv[:, :, 1].transpose(1, 2), cos, sin)
        v = qkv[:, :, 2].transpose(1, 2)

        idx = torch.arange(T, device=x.device)
        mask = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 0
        scores = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Dh))
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), -1e9)
        attn = F.softmax(scores, dim=-1)
        a_proj = self.o_proj(torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, T, D))
        if collect_traces is not None:
            collect_traces["attn"].append(a_proj.detach())
        a_proj, _ = self.attn_guard.forward_sequence_causal(a_proj)
        x = x + a_proj

        h2 = self.ln2(x)
        mid = F.silu(self.w_gate(h2)) * self.w_up(h2)  # (B, T, d_ff)
        if collect_traces is not None:
            collect_traces["ffn"].append(mid.detach())
        if fault_frac > 0.0 and fault_mode != "none":
            mid = apply_fault_v11_sequence(mid, fault_mode, fault_frac, fault_seed, self.ffn_guard)
        mid, _ = self.ffn_guard.forward_sequence_causal(mid)
        f_out = self.w_down(mid)
        if collect_traces is not None:
            collect_traces["ffn_out"].append(f_out.detach())
        f_out, _ = self.ffn_out_guard.forward_sequence_causal(f_out)
        x = x + f_out
        return x


class GuardedRoPETransformer47(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        out_dim: int,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 108,
        tie_embeddings: bool = True,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.out_dim = out_dim
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([GuardedRoPEBlock47(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.ln_f = RMSNorm(d_model)
        self.head = nn.Linear(d_model, out_dim, bias=False)
        orthogonal_unit_init(self)
        if tie_embeddings and out_dim == vocab_size:
            self.head.weight = self.tok_emb.weight

    def set_defense_mode(self, mode: str) -> None:
        for blk in self.blocks:
            blk.qkv_guard.set_mode(mode)
            blk.attn_guard.set_mode(mode)
            blk.ffn_guard.set_mode(mode)
            blk.ffn_out_guard.set_mode(mode)

    @torch.no_grad()
    def calibrate_guard(self, loader: Any, device: torch.device, max_batches: int = 16) -> None:
        self.eval()
        self.set_defense_mode("D0_Undefended")
        qkv_tr = [[] for _ in range(self.n_layers)]
        attn_tr = [[] for _ in range(self.n_layers)]
        ffn_tr = [[] for _ in range(self.n_layers)]
        fout_tr = [[] for _ in range(self.n_layers)]
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            xb = batch[0].to(device)
            col = {"qkv": [], "attn": [], "ffn": [], "ffn_out": []}
            self.forward(xb, collect_traces=col)
            for li in range(self.n_layers):
                qkv_tr[li].append(col["qkv"][li])
                attn_tr[li].append(col["attn"][li])
                ffn_tr[li].append(col["ffn"][li])
                fout_tr[li].append(col["ffn_out"][li])
        for li, blk in enumerate(self.blocks):
            blk.qkv_guard.fit_from_clean_traces(torch.cat(qkv_tr[li], dim=0))
            blk.attn_guard.fit_from_clean_traces(torch.cat(attn_tr[li], dim=0))
            blk.ffn_guard.fit_from_clean_traces(torch.cat(ffn_tr[li], dim=0))
            blk.ffn_out_guard.fit_from_clean_traces(torch.cat(fout_tr[li], dim=0))

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: Optional[Dict[str, List[torch.Tensor]]] = None,
    ) -> torch.Tensor:
        _, T = x.shape
        cos, sin = build_rope_cache(T, self.d_model // self.n_heads, x.device)
        h = self.tok_emb(x)
        for li, blk in enumerate(self.blocks):
            h = blk(
                h, cos, sin,
                fault_mode=fault_mode, fault_frac=fault_frac,
                fault_seed=fault_seed + li * 97, collect_traces=collect_traces,
            )
        h = self.ln_f(h)
        h = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
        return self.head(h)


# ==============================================================================
# Parameter-Matched Factories (<= 1.0% Tolerance)
# ==============================================================================

def build_exp47_sensor_model(
    backbone: str,
    in_ch: int,
    n_classes: int,
    target_params: int = 24000,
) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if backbone == "DelayGRU":
        for h in range(70, 105):
            m = GuardedDelayGRU47(in_ch, n_classes, hidden_dim=h)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif backbone == "TNN_MorphoCore":
        for dh in [36, 32, 40]:
            for ne in [16, 18, 20]:
                for rh in range(20, 96, 2):
                    m = GuardedTNNMorphoCore47(in_ch, n_classes, n_elem=ne, d_h=dh, l_buf=8, stride=8, ro_h=rh)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.35:
                break
    else:
        raise ValueError(f"Unknown sensor backbone: {backbone}")

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp47/{backbone}")
    return best_m, best_n, best_err


def build_exp47_transformer(
    vocab_size: int,
    target_params: int = 128000,
    d_model: int = 64,
    n_layers: int = 3,
    n_heads: int = 4,
) -> Tuple[GuardedRoPETransformer47, int, float]:
    base_m = GuardedRoPETransformer47(vocab_size, vocab_size, d_model, n_layers, n_heads, d_ff=16, tie_embeddings=True)
    base_p = count_params(base_m)
    per_ff = 3 * d_model * n_layers
    est_ff = max(16, int(round(16 + (target_params - base_p) / max(1, per_ff))))
    best_m, best_err, best_n = None, 1e9, 0
    for df in range(max(16, est_ff - 4), est_ff + 5):
        m = GuardedRoPETransformer47(vocab_size, vocab_size, d_model, n_layers, n_heads, d_ff=df, tie_embeddings=True)
        n = count_params(m)
        err = abs(n - target_params) / float(target_params) * 100.0
        if err < best_err:
            best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name="Exp47/RoPE_Transformer")
    return best_m, best_n, best_err
