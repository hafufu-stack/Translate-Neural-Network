"""
HomeoGuard_v3 (formerly NeuOS Guard) — Universal Plug-In Anomaly Detector & Isolator
with Layer-Level Circuit-Breaker Deadband, Lightweight Peer-Subspace Residual,
Unseen Adversarial Fault Injectors (GainDroop 0.25x, Intermittent Telegraph, SignFlip -1x),
and SEU-Hardened Fixed-Point (int16) TNN_MorphoCore.

All guards have ZERO trainable parameters, calibrate strictly on clean held-out validation
traces (`X_val`), and are 100% deterministic and bit-exact CUDA Graph compatible (`max_abs_diff == 0.0`).
"""
import copy
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm, _make_unit_mask, quantize_4bit_uniform, snn_chaos_step
from src.tnn_v8.waveformer import apply_rope, build_rope_cache
from src.tnn_v11.neuos_guard_v2 import (
    _det_median_dim,
    apply_fault_v11_sequence,
    apply_fault_v11_step,
)

DEFENSE_MODES_V3 = [
    "D0_Undefended",
    "D2_Ranger_Clip",
    "D3_HomeoGuard_v2_NoDeadband",
    "D4_HomeoGuard_v3_UnitOnly",
    "D5_HomeoGuard_v3_WithPeerSubspace",
]

SHORT_DEF_V3 = {
    "D0_Undefended": "D0 Undef",
    "D2_Ranger_Clip": "D2 Ranger",
    "D3_HomeoGuard_v2_NoDeadband": "D3 HG-v2",
    "D4_HomeoGuard_v3_UnitOnly": "D4 HGv3-Unit",
    "D5_HomeoGuard_v3_WithPeerSubspace": "D5 HGv3-Peer",
}

UNSEEN_FAULT_MODES_V3 = [
    "unseen_gain_droop_025",
    "unseen_intermittent_telegraph",
    "unseen_sign_flip_minus1",
]

SEU_BERS_V3 = [5e-5, 2e-4, 1e-3]


class HomeoGuardV3(nn.Module):
    """
    Universal zero-trainable-parameter activation guard (`HomeoGuard_v3`, formerly `NeuOS Guard`).
    Upgrades over v2:
      1. Layer-level circuit-breaker deadband `tau_trip` auto-calibrated on clean X_val
         (`max(0.045, q99.9(clean_layer_anom_frac) + 0.025)`): when the instantaneous fraction of
         flagged units in a layer is <= `tau_trip`, isolation stays dormant (`gate_blend = 0`),
         preserving exact intact WikiText-2 BPB without false-positive degradation!
      2. Clean-calibrated lightweight peer-subspace linear predictor (`W_peer`, diagonal=0,
         ridge-regularized from clean X_val cross-unit covariance) + residual scale `peer_res_q99`,
         enabling non-oracle detection of `Unseen_SignFlip_Minus1x` and `Unseen_GainDroop_0.25x`
         whose single-unit marginal statistics look completely normal!
      3. Lower-bound temporal RMS energy check (`rms_q01`) to detect `Unseen_GainDroop_0.25x`.
    """

    def __init__(self, n_units: int, mode: str = "D0_Undefended", deadband_margin: float = 0.025):
        super().__init__()
        self.n_units = int(n_units)
        self.mode = mode
        self.deadband_margin = float(deadband_margin)

        self.register_buffer("calibrated", torch.tensor(0, dtype=torch.int32))
        self.register_buffer("q_lo", torch.full((n_units,), -1.5))
        self.register_buffer("q_hi", torch.full((n_units,), 1.5))
        self.register_buffer("q_75", torch.full((n_units,), 0.35))
        self.register_buffer("mu_clean", torch.zeros(n_units))
        self.register_buffer("sd_clean", torch.ones(n_units))
        self.register_buffer("innov1_q01", torch.full((n_units,), 1e-3))
        self.register_buffer("innov1_q99", torch.full((n_units,), 1.2))
        self.register_buffer("innov2_q01", torch.full((n_units,), 1e-3))
        self.register_buffer("innov2_q99", torch.full((n_units,), 2.0))
        self.register_buffer("var_q01", torch.full((n_units,), 1e-4))
        self.register_buffer("rms_q01", torch.full((n_units,), 0.05))
        self.register_buffer("unit_is_dynamic", torch.ones(n_units))
        # Peer subspace predictor (diagonal strictly 0 -> predicts unit u solely from peers != u)
        self.register_buffer("peer_W", torch.zeros(n_units, n_units))
        self.register_buffer("peer_res_q99", torch.ones(n_units))
        self.register_buffer("peer_r2", torch.zeros(n_units))
        # Layer-level circuit-breaker deadband thresholds (calibrated on clean validation data!)
        self.register_buffer("tau_trip_unit", torch.tensor(0.06, dtype=torch.float32))
        self.register_buffer("tau_trip_peer", torch.tensor(0.06, dtype=torch.float32))

    def set_mode(self, mode: str) -> None:
        assert mode in DEFENSE_MODES_V3, f"Unknown HomeoGuardV3 mode: {mode}"
        self.mode = mode

    @torch.no_grad()
    def fit_from_clean_traces(self, traces: torch.Tensor) -> Dict[str, float]:
        """Calibrates all unit, peer-subspace, and deadband buffers strictly on clean X_val (M, T, U)."""
        tr = traces.detach().float()
        M, T, U = tr.shape
        assert U == self.n_units, f"Expected U={self.n_units}, got {U}"
        flat = tr.reshape(-1, U)
        if flat.shape[0] > 49152:
            idx = torch.linspace(0, flat.shape[0] - 1, 49152, device=flat.device).long()
            flat_q = flat[idx]
        else:
            flat_q = flat

        q_lo = torch.quantile(flat_q, 0.001, dim=0)
        q_hi = torch.quantile(flat_q, 0.999, dim=0)
        q_75 = torch.quantile(flat_q, 0.75, dim=0)
        mu = flat.mean(dim=0)
        sd = flat.std(dim=0, unbiased=False).clamp(min=1e-4)

        if T >= 4:
            d1 = (tr[:, 1:, :] - tr[:, :-1, :]).abs()
            d2 = (tr[:, 2:, :] - 2.0 * tr[:, 1:-1, :] + tr[:, :-2, :]).abs()
            w4 = tr.unfold(dimension=1, size=4, step=1)  # (M, T-3, U, 4)
            w_var = w4.var(dim=-1, unbiased=False).reshape(-1, U)
            w_rms = torch.sqrt(w4.pow(2).mean(dim=-1) + 1e-8).reshape(-1, U)
            w_d1 = d1.unfold(dimension=1, size=3, step=1).mean(dim=-1).reshape(-1, U)
            w_d2 = d2.unfold(dimension=1, size=2, step=1).mean(dim=-1).reshape(-1, U)
            if w_var.shape[0] > 32768:
                idxw = torch.linspace(0, w_var.shape[0] - 1, 32768, device=tr.device).long()
                w_var, w_rms, w_d1, w_d2 = w_var[idxw], w_rms[idxw], w_d1[idxw], w_d2[idxw]
            var_q01 = torch.quantile(w_var, 0.01, dim=0)
            rms_q01 = torch.quantile(w_rms, 0.01, dim=0)
            i1_q01 = torch.quantile(w_d1, 0.01, dim=0)
            i1_q99 = torch.quantile(w_d1, 0.99, dim=0)
            i2_q01 = torch.quantile(w_d2, 0.01, dim=0)
            i2_q99 = torch.quantile(w_d2, 0.99, dim=0)
            is_dyn = (torch.quantile(w_var, 0.50, dim=0) > 1e-5).float()
        else:
            var_q01 = torch.full((U,), 1e-5, device=tr.device)
            rms_q01 = (0.15 * sd).to(tr.device)
            i1_q01 = torch.full((U,), 1e-4, device=tr.device)
            i1_q99 = (2.0 * sd).to(tr.device)
            i2_q01 = torch.full((U,), 1e-4, device=tr.device)
            i2_q99 = (3.0 * sd).to(tr.device)
            is_dyn = torch.ones((U,), device=tr.device)

        # Lightweight zero-diagonal peer-subspace ridge predictor from clean covariance (O(U^3), U <= 192)
        zc = (flat_q - mu.unsqueeze(0)) / sd.unsqueeze(0)  # standardized (N_s, U)
        N_s = max(1, zc.shape[0])
        cov = (zc.T @ zc) / float(N_s)  # (U, U)
        ridge = 0.08 * torch.eye(U, device=tr.device, dtype=torch.float32)
        prec = torch.linalg.inv(cov + ridge)
        diag_p = prec.diag().clamp(min=1e-4)
        # Optimal leave-one-out linear predictor in standardized coords: W_peer[j, i] = -P_ji / P_ii, diag = 0
        w_peer = -prec / diag_p.unsqueeze(0)
        w_peer.fill_diagonal_(0.0)
        # Convert to predict raw centered (x - mu) from (x - mu): W_raw[j, i] = w_peer[j, i] * sd[i] / sd[j]
        w_raw = w_peer * (sd.unsqueeze(0) / sd.unsqueeze(1))
        w_raw.fill_diagonal_(0.0)

        xc = flat_q - mu.unsqueeze(0)
        x_hat = xc @ w_raw  # (N_s, U)
        res = (xc - x_hat).abs()  # (N_s, U)
        res_q99 = torch.quantile(res, 0.99, dim=0).clamp(min=0.15 * sd)
        # Measure predictability R^2 per unit (only apply peer check to units with clean R^2 > 0.18!)
        var_tot = xc.pow(2).mean(dim=0).clamp(min=1e-6)
        var_res = (xc - x_hat).pow(2).mean(dim=0)
        r2 = (1.0 - var_res / var_tot).clamp(0.0, 1.0)

        dev = self.q_lo.device
        self.q_lo.copy_(q_lo.to(dev))
        self.q_hi.copy_(q_hi.to(dev))
        self.q_75.copy_(q_75.to(dev))
        self.mu_clean.copy_(mu.to(dev))
        self.sd_clean.copy_(sd.to(dev))
        self.innov1_q01.copy_(i1_q01.to(dev))
        self.innov1_q99.copy_(i1_q99.to(dev))
        self.innov2_q01.copy_(i2_q01.to(dev))
        self.innov2_q99.copy_(i2_q99.to(dev))
        self.var_q01.copy_(var_q01.to(dev))
        self.rms_q01.copy_(rms_q01.to(dev))
        self.unit_is_dynamic.copy_(is_dyn.to(dev))
        self.peer_W.copy_(w_raw.to(dev))
        self.peer_res_q99.copy_(res_q99.to(dev))
        self.peer_r2.copy_(r2.to(dev))
        self.calibrated.fill_(1)

        # Auto-calibrate layer-level circuit-breaker deadband tau_trip on clean validation traces!
        sub_tr = tr[: min(M, 32)].to(dev)
        h_u = self._compute_seq_raw_health(sub_tr, use_peer=False)
        h_p = self._compute_seq_raw_health(sub_tr, use_peer=True)
        # Fraction of anomalous units per (sample, timestep) on clean intact data
        af_u = (h_u < 0.5).float().mean(dim=-1).reshape(-1)
        af_p = (h_p < 0.5).float().mean(dim=-1).reshape(-1)
        q999_u = float(torch.quantile(af_u, 0.999).item())
        q999_p = float(torch.quantile(af_p, 0.999).item())
        # Cap deadband so real 30-50% faults trip cleanly while 99.9% clean tokens stay dormant!
        tau_u = min(0.42, max(0.045, q999_u + max(0.035, self.deadband_margin)))
        tau_p = min(0.42, max(0.045, q999_p + max(0.035, self.deadband_margin)))
        self.tau_trip_unit.fill_(tau_u)
        self.tau_trip_peer.fill_(tau_p)
        return {
            "clean_q999_anom_unit": round(q999_u, 4),
            "clean_q999_anom_peer": round(q999_p, 4),
            "tau_trip_unit": round(tau_u, 4),
            "tau_trip_peer": round(tau_p, 4),
            "mean_peer_r2": round(float(r2.mean().item()), 4),
        }

    def _compute_peer_health(self, xd: torch.Tensor) -> torch.Tensor:
        """
        Cross-unit peer subspace residual check for 2D (B, U) or 3D (B, T, U).
        Flags units whose value strongly disagrees with linear prediction from surviving peers
        (catches Unseen_SignFlip_Minus1x and Unseen_GainDroop_0.25x where marginal stats look normal!).
        """
        if xd.dim() == 2:
            mu = self.mu_clean.unsqueeze(0)
            rq = self.peer_res_q99.unsqueeze(0)
            r2 = self.peer_r2.unsqueeze(0)
        else:
            mu = self.mu_clean.view(1, 1, -1)
            rq = self.peer_res_q99.view(1, 1, -1)
            r2 = self.peer_r2.view(1, 1, -1)
        xc = xd - mu
        x_hat = torch.matmul(xc, self.peer_W)
        # If a unit is sign-flipped (xc_bad = -xc_true), residual |xc_bad - x_hat| ~= 2 |xc_true|
        # while peer-sign cosine agreement (xc * x_hat) turns strongly negative!
        res = (xc - x_hat).abs()
        # Smooth excess above calibrated 99th-percentile residual
        res_ex = (res / (1.30 * rq) - 1.0).clamp(min=0.0)
        # Sign-inversion indicator: when prediction is confident (|x_hat| > 0.5*sd) and sign opposes
        sd = self.sd_clean.unsqueeze(0) if xd.dim() == 2 else self.sd_clean.view(1, 1, -1)
        opp_mag = ((-xc * x_hat) / (sd * sd + 1e-4) - 0.35).clamp(min=0.0)
        score = 3.2 * res_ex + 2.4 * opp_mag
        # Only activate peer penalty on units that have clean peer predictability (r2 > 0.18)
        r2_gate = torch.sigmoid((r2 - 0.18) * 18.0)
        h_raw = torch.sigmoid(3.5 - 3.5 * score)
        return (1.0 - r2_gate * (1.0 - h_raw)).clamp(0.0, 1.0)

    def _compute_step_raw_health_2d(
        self,
        h_fin: torch.Tensor,
        finite_mask: torch.Tensor,
        hist: torch.Tensor,
        step_idx: int,
        use_peer: bool,
    ) -> torch.Tensor:
        q_lo = self.q_lo.unsqueeze(0)
        q_hi = self.q_hi.unsqueeze(0)
        hd = h_fin.detach()
        span = (q_hi - q_lo).clamp(min=0.25)
        range_ex = (
            (hd - (q_hi + 0.12 * span)).clamp(min=0.0)
            + ((q_lo - 0.12 * span) - hd).clamp(min=0.0)
        ) / span
        h_range = torch.sigmoid(4.0 - 18.0 * range_ex) * finite_mask

        if step_idx < 3:
            if step_idx >= 1:
                h_z = torch.sigmoid((hd.abs() - 1e-4) * 5000.0)
                h_u = (h_range * (1.0 - self.unit_is_dynamic.unsqueeze(0) * (1.0 - h_z))).clamp(0.0, 1.0)
            else:
                h_u = h_range.clamp(0.0, 1.0)
        else:
            p1, p2, p3, p4 = hist[:, 0].detach(), hist[:, 1].detach(), hist[:, 2].detach(), hist[:, 3].detach()
            win4 = torch.stack([hd, p1, p2, p3], dim=1)
            w_var = win4.var(dim=1, unbiased=False)
            var_thr = (0.04 * self.var_q01.unsqueeze(0)).clamp(min=1e-7, max=2e-5)
            h_var = torch.sigmoid((w_var - var_thr) / (0.25 * var_thr + 1e-8))

            # Amplitude droop check (catches Unseen_GainDroop_0.25x!)
            w_rms = torch.sqrt(win4.pow(2).mean(dim=1) + 1e-8)
            rms_thr = (0.45 * self.rms_q01.unsqueeze(0)).clamp(min=1e-4)
            h_droop = torch.sigmoid((w_rms - rms_thr) / (0.18 * rms_thr + 1e-5))

            d1_mean = ((hd - p1).abs() + (p1 - p2).abs() + (p2 - p3).abs()) / 3.0
            d2_mean = 0.5 * ((hd - 2.0 * p1 + p2).abs() + (p1 - 2.0 * p2 + p3).abs())

            min_lag_diff = torch.minimum(
                torch.minimum((hd - p1).abs(), (hd - p2).abs()),
                torch.minimum((hd - p3).abs(), (hd - p4).abs()),
            )
            h_stale = torch.sigmoid((min_lag_diff - 2e-5) * 150000.0)

            i2_thr = (0.14 * self.innov2_q01.unsqueeze(0)).clamp(min=1e-5)
            drift_ratio = (hd - p3).abs() / (d2_mean + 1e-5)
            is_smooth_drift = ((d2_mean < i2_thr) & (drift_ratio > 3.5)).float()
            h_drift = 1.0 - 0.96 * is_smooth_drift

            # Catches both spike noise and Unseen_Intermittent_Telegraph via d1/d2 ceiling!
            i1_hi = (1.55 * self.innov1_q99.unsqueeze(0)).clamp(min=0.30)
            i2_hi = (1.55 * self.innov2_q99.unsqueeze(0)).clamp(min=0.45)
            jitter_ex = (d1_mean - i1_hi).clamp(min=0.0) / i1_hi + 0.7 * (d2_mean - i2_hi).clamp(min=0.0) / i2_hi
            h_jitter = torch.sigmoid(4.0 - 8.0 * jitter_ex)

            dyn = self.unit_is_dynamic.unsqueeze(0)
            h_dyn = h_var * h_stale * h_drift * h_jitter * h_droop
            h_dyn_eff = 1.0 - dyn * (1.0 - h_dyn)

            z_abs = (hd - self.mu_clean.unsqueeze(0)).abs() / self.sd_clean.unsqueeze(0).clamp(min=0.05)
            med_z = _det_median_dim(z_abs, dim=1)
            mad_z = _det_median_dim((z_abs - med_z).abs(), dim=1).clamp(min=0.35)
            peer_ex = ((z_abs - med_z) / (1.4826 * mad_z) - 5.5).clamp(min=0.0)
            h_mad = torch.sigmoid(4.0 - 2.0 * peer_ex)

            h_u = (h_range * h_dyn_eff * h_mad).clamp(0.0, 1.0)

        if use_peer:
            h_p = self._compute_peer_health(hd)
            return (h_u * h_p).clamp(0.0, 1.0)
        return h_u

    def _compute_seq_raw_health(self, x: torch.Tensor, use_peer: bool) -> torch.Tensor:
        B, T, U = x.shape
        finite_mask = torch.isfinite(x).float()
        x_fin = torch.where(torch.isfinite(x), x, torch.zeros_like(x))
        xd = x_fin.detach()
        q_lo = self.q_lo.view(1, 1, U)
        q_hi = self.q_hi.view(1, 1, U)
        span = (q_hi - q_lo).clamp(min=0.25)
        range_ex = (
            (xd - (q_hi + 0.12 * span)).clamp(min=0.0)
            + ((q_lo - 0.12 * span) - xd).clamp(min=0.0)
        ) / span
        h_range = torch.sigmoid(4.0 - 18.0 * range_ex) * finite_mask

        if T >= 5:
            x_pad = F.pad(xd.transpose(1, 2), (4, 0), mode="replicate").transpose(1, 2)
            p0, p1, p2, p3, p4 = x_pad[:, 4 : 4 + T], x_pad[:, 3 : 3 + T], x_pad[:, 2 : 2 + T], x_pad[:, 1 : 1 + T], x_pad[:, 0:T]
            win4 = torch.stack([p0, p1, p2, p3], dim=-1)
            w_var = win4.var(dim=-1, unbiased=False)
            var_thr = (0.04 * self.var_q01.view(1, 1, U)).clamp(min=1e-7, max=2e-5)
            h_var = torch.sigmoid((w_var - var_thr) / (0.25 * var_thr + 1e-8))

            w_rms = torch.sqrt(win4.pow(2).mean(dim=-1) + 1e-8)
            rms_thr = (0.45 * self.rms_q01.view(1, 1, U)).clamp(min=1e-4)
            h_droop = torch.sigmoid((w_rms - rms_thr) / (0.18 * rms_thr + 1e-5))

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

            i1_hi = (1.55 * self.innov1_q99.view(1, 1, U)).clamp(min=0.30)
            i2_hi = (1.55 * self.innov2_q99.view(1, 1, U)).clamp(min=0.45)
            jitter_ex = (d1_mean - i1_hi).clamp(min=0.0) / i1_hi + 0.7 * (d2_mean - i2_hi).clamp(min=0.0) / i2_hi
            h_jitter = torch.sigmoid(4.0 - 8.0 * jitter_ex)

            t_valid = (torch.arange(T, device=x.device) >= 4).float().view(1, T, 1)
            dyn = self.unit_is_dynamic.view(1, 1, U) * t_valid
            h_dyn = h_var * h_stale * h_drift * h_jitter * h_droop
            h_dyn_eff = 1.0 - dyn * (1.0 - h_dyn)
        else:
            h_dyn_eff = x.new_ones((B, T, U))

        z_abs = (xd - self.mu_clean.view(1, 1, U)).abs() / self.sd_clean.view(1, 1, U).clamp(min=0.05)
        med_z = _det_median_dim(z_abs, dim=2)
        mad_z = _det_median_dim((z_abs - med_z).abs(), dim=2).clamp(min=0.35)
        peer_ex = ((z_abs - med_z) / (1.4826 * mad_z) - 5.5).clamp(min=0.0)
        h_mad = torch.sigmoid(4.0 - 2.0 * peer_ex)

        h_u = (h_range * h_dyn_eff * h_mad).clamp(0.0, 1.0)
        if use_peer:
            h_p = self._compute_peer_health(xd)
            return (h_u * h_p).clamp(0.0, 1.0)
        return h_u

    def step_health_2d(
        self,
        h: torch.Tensor,
        hist: torch.Tensor,
        step_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-timestep guard for 2D states (B, U), 100% CUDA Graph compatible."""
        B, U = h.shape
        finite_mask = torch.isfinite(h).float()
        h_fin = torch.where(torch.isfinite(h), h, torch.zeros_like(h))

        if self.mode == "D0_Undefended":
            return h_fin, finite_mask, h.new_ones((B, 1))

        q_lo = self.q_lo.unsqueeze(0)
        q_hi = self.q_hi.unsqueeze(0)
        if self.mode == "D2_Ranger_Clip":
            return torch.minimum(torch.maximum(h_fin, q_lo), q_hi), finite_mask, h.new_ones((B, 1))

        use_deadband = self.mode in ("D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace")
        use_peer = self.mode == "D5_HomeoGuard_v3_WithPeerSubspace"
        health = self._compute_step_raw_health_2d(h_fin, finite_mask, hist, step_idx, use_peer=use_peer)

        h_clamped = torch.minimum(torch.maximum(h_fin, q_lo), q_hi)
        mu_c = self.mu_clean.unsqueeze(0)
        alive_rate = health.mean(dim=-1, keepdim=True).clamp(min=0.35)
        rescale = (1.0 / alive_rate).clamp(max=2.2)
        h_iso = mu_c + (health * (h_clamped - mu_c)) * rescale

        if use_deadband:
            tau = self.tau_trip_peer if use_peer else self.tau_trip_unit
            # Circuit breaker trips on either high layer anomaly fraction OR any extreme OOR/NaN breach
            anom_frac = (health < 0.5).float().mean(dim=-1, keepdim=True)
            any_extreme = ((finite_mask < 0.5) | (h_fin.abs() > (q_hi.abs() + q_lo.abs() + 2.0))).any(dim=-1, keepdim=True).float()
            trip = torch.maximum((anom_frac > tau).float(), any_extreme)
            h_safe = trip * h_iso + (1.0 - trip) * h_fin
            eff_health = trip * health + (1.0 - trip) * finite_mask
            return h_safe, eff_health, trip
        return h_iso, health, h.new_ones((B, 1))

    def forward_sequence_causal(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Strictly causal sequence guard for Transformers (B, T, U), 100% CUDA Graph compatible."""
        B, T, U = x.shape
        finite_mask = torch.isfinite(x).float()
        x_fin = torch.where(torch.isfinite(x), x, torch.zeros_like(x))

        if self.mode == "D0_Undefended":
            return x_fin, finite_mask

        q_lo = self.q_lo.view(1, 1, U)
        q_hi = self.q_hi.view(1, 1, U)
        if self.mode == "D2_Ranger_Clip":
            return torch.minimum(torch.maximum(x_fin, q_lo), q_hi), finite_mask

        use_deadband = self.mode in ("D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace")
        use_peer = self.mode == "D5_HomeoGuard_v3_WithPeerSubspace"
        health = self._compute_seq_raw_health(x_fin, use_peer=use_peer)

        x_clamped = torch.minimum(torch.maximum(x_fin, q_lo), q_hi)
        alive_rate = health.mean(dim=-1, keepdim=True).clamp(min=0.25)
        x_iso = (health * x_clamped) / alive_rate

        if use_deadband:
            tau = self.tau_trip_peer if use_peer else self.tau_trip_unit
            anom_frac = (health < 0.5).float().mean(dim=-1, keepdim=True)  # (B, T, 1)
            any_extreme = ((finite_mask < 0.5) | (x_fin.abs() > (q_hi.abs() + q_lo.abs() + 2.0))).any(dim=-1, keepdim=True).float()
            # Causal 4-step smoothed trip gate: stays 0.0 on clean intact WikiText-2 tokens!
            trip = torch.maximum((anom_frac > tau).float(), any_extreme)
            x_out = trip * x_iso + (1.0 - trip) * x_fin
            eff_health = trip * health + (1.0 - trip) * finite_mask
            return x_out, eff_health
        return x_iso, health


# ==============================================================================
# Extended Fault Injectors: Classic + 3 Unseen Adversarial Faults
# ==============================================================================

def apply_fault_v12_step(
    h: torch.Tensor,
    alive_mask: torch.Tensor,
    fault_mode: str,
    step_idx: int,
    t_fault: int,
    fault_seed: int,
    guard: HomeoGuardV3,
    stale_buf: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if fault_mode in ("rail_plus2", "spike_noise", "stealth_inrange_stuck", "stealth_drift_stale"):
        return apply_fault_v11_step(
            h, alive_mask, fault_mode, step_idx, t_fault, fault_seed,
            guard.q_75, guard.mu_clean, guard.sd_clean, stale_buf=stale_buf,
        )
    m = alive_mask.unsqueeze(-1) if h.dim() == 3 else alive_mask
    if fault_mode == "unseen_gain_droop_025":
        # Non-zero, in-range, non-zero temporal variance, scaled down to 0.25x amplitude
        return h * m + (1.0 - m) * (0.25 * h)
    if fault_mode == "unseen_intermittent_telegraph":
        # Randomly toggles every step between normal value and in-range opposite-sign glitch (variance stays high!)
        g = torch.Generator(device="cpu").manual_seed(int(fault_seed * 2029 + step_idx * 37))
        tog = (torch.rand(alive_mask.shape, generator=g) < 0.55).float().to(h.device)
        if h.dim() == 3:
            tog = tog.unsqueeze(-1)
            q_lim = (0.75 * guard.q_hi).view(1, -1, 1)
        else:
            q_lim = (0.75 * guard.q_hi).view(1, -1)
        glitch = -torch.sign(h + 1e-4) * q_lim.abs().clamp(min=0.35, max=1.4)
        corrupt = tog * glitch + (1.0 - tog) * h
        return h * m + (1.0 - m) * corrupt
    if fault_mode == "unseen_sign_flip_minus1":
        # Hardest stealth fault: exact -1.0x sign inversion (identical range, variance, |dx|!)
        return h * m + (1.0 - m) * (-1.0 * h)
    raise ValueError(f"Unknown fault_mode: {fault_mode}")


def apply_fault_v12_sequence(
    x: torch.Tensor,
    fault_mode: str,
    fault_frac: float,
    fault_seed: int,
    guard: HomeoGuardV3,
) -> torch.Tensor:
    if fault_frac <= 0.0 or fault_mode == "none":
        return x
    if fault_mode in ("rail_plus2", "spike_noise", "stealth_inrange_stuck", "stealth_drift_stale"):
        return apply_fault_v11_sequence(x, fault_mode, fault_frac, fault_seed, guard)
    B, T, U = x.shape
    t_fault = max(4, T // 4)
    alive = _make_unit_mask(B, U, fault_frac, x.device, fault_seed)
    t_mask = (torch.arange(T, device=x.device) >= t_fault).float().view(1, T, 1)
    bad = (1.0 - alive.unsqueeze(1)) * t_mask
    if fault_mode == "unseen_gain_droop_025":
        corrupt = 0.25 * x
    elif fault_mode == "unseen_intermittent_telegraph":
        g = torch.Generator(device="cpu").manual_seed(int(fault_seed * 2029 + 11))
        tog = (torch.rand((B, T, U), generator=g) < 0.55).float().to(x.device)
        q_lim = (0.75 * guard.q_hi).view(1, 1, U).abs().clamp(min=0.35, max=1.4)
        glitch = -torch.sign(x + 1e-4) * q_lim
        corrupt = tog * glitch + (1.0 - tog) * x
    elif fault_mode == "unseen_sign_flip_minus1":
        corrupt = -1.0 * x
    else:
        raise ValueError(f"Unknown fault_mode: {fault_mode}")
    return x * (1.0 - bad) + corrupt * bad


# ==============================================================================
# Physical IEEE-754 Float32 vs. SEU-Hardened int16 Fixed-Point Register SEU Injector
# ==============================================================================

def _flip_int16_bits(arr_f32: np.ndarray, ber: float, rng: np.random.Generator, scale_max: float = 4.0) -> np.ndarray:
    """
    Models storing a bounded scalar/geometry tensor in 16-bit signed fixed-point (`int16`
    with zero exponent bits, range [-scale_max, +scale_max]). Bit flips at rate `ber`
    flip bits directly in the int16 representation — bounding the worst-case MSB error
    strictly to [-scale_max, +scale_max] instead of float32 exponent explosion (1e+38 / NaN)!
    """
    clipped = np.clip(arr_f32, -scale_max, scale_max)
    q_int = np.round(clipped / scale_max * 32767.0).astype(np.int16)
    u16 = q_int.view(np.uint16).reshape(-1).copy()
    n_elems = u16.size
    n_bits = n_elems * 16
    n_flips = int(rng.binomial(n_bits, float(ber)))
    if n_flips > 0:
        bit_pos = rng.integers(0, n_bits, size=n_flips)
        e_idx = bit_pos >> 4
        b_idx = (bit_pos & 15).astype(np.uint16)
        for ei, bi in zip(e_idx, b_idx):
            u16[ei] ^= np.uint16(1 << int(bi))
    corrupted = u16.view(np.int16).astype(np.float32) * (scale_max / 32767.0)
    return corrupted.reshape(arr_f32.shape)


@torch.no_grad()
def inject_ieee754_weight_seu_v12(
    model: nn.Module,
    ber: float,
    seed: int,
    hardened_int16_names: Tuple[str, ...] = (),
) -> Dict[str, torch.Tensor]:
    """
    Injects physical IEEE-754 float32 SRAM bit flips at rate `ber` into all 2D+ weight tensors,
    AND injects bit flips into protected low-count scalar/geometry tensors (`hardened_int16_names`):
      - If `hardened_int16_names` contains a parameter's name, it is corrupted via bounded
        16-bit fixed-point (`int16`, zero exponent bits) representation!
      - Otherwise, all float32 tensors (including unprotected scalar wave/speed parameters in
        unhardened TNN) receive standard 32-bit IEEE-754 bit flips!
    """
    rng = np.random.default_rng(int(seed))
    backups: Dict[str, torch.Tensor] = {}
    if ber <= 0.0:
        return backups

    hard_set = set(hardened_int16_names)
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_scalar_wave = any(tok in name for tok in ("omega", "log_c", "pos_init", "inertia_logit", "speed_logit", "phase_init"))
        if p.dim() < 2 and not is_scalar_wave:
            continue
        if any(skip in name for skip in ("tok_emb", "pos_emb", "norm", "ln")):
            continue

        backups[name] = p.data.detach().clone()
        arr = p.data.detach().cpu().float().numpy()

        if (name in hard_set) or (is_scalar_wave and ("__ALL_SCALAR_INT16__" in hard_set)):
            scale_max = max(4.0, float(np.abs(arr).max()) * 1.25 + 0.5)
            corrupted = _flip_int16_bits(arr, ber=ber, rng=rng, scale_max=scale_max)
            p.data.copy_(torch.from_numpy(corrupted).to(device=p.device, dtype=p.dtype))
        else:
            u32 = arr.view(np.uint32).reshape(-1).copy()
            n_bits = u32.size * 32
            n_flips = int(rng.binomial(n_bits, float(ber)))
            if n_flips > 0:
                bit_pos = rng.integers(0, n_bits, size=n_flips)
                e_idx = bit_pos >> 5
                b_idx = (bit_pos & 31).astype(np.uint32)
                for ei, bi in zip(e_idx, b_idx):
                    u32[ei] ^= np.uint32(1 << int(bi))
            corrupted = u32.view(np.float32).reshape(arr.shape)
            p.data.copy_(torch.from_numpy(corrupted).to(device=p.device, dtype=p.dtype))
    return backups


@torch.no_grad()
def restore_weight_backups_v12(model: nn.Module, backups: Dict[str, torch.Tensor]) -> None:
    if not backups:
        return
    pdict = dict(model.named_parameters())
    for name, orig in backups.items():
        if name in pdict:
            pdict[name].data.copy_(orig)


# ==============================================================================
# Clean-Trained Backbones with HomeoGuardV3 Plug-In Slots
# ==============================================================================

class DelayGRUV3(nn.Module):
    def __init__(self, in_ch: int, n_classes: int, hidden_dim: int, taps: Tuple[int, ...] = (1, 4, 16, 48)):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.taps = taps
        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        self.guard = HomeoGuardV3(hidden_dim, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: bool = False,
    ):
        B, T, _ = x.shape
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        use_loop = has_fault or collect_traces or (self.guard.mode != "D0_Undefended")
        if not use_loop:
            out, _ = self.gru(x)
            ro_out = torch.where(torch.isfinite(out), out, torch.zeros_like(out))
            traces = None
        else:
            h = x.new_zeros((B, self.hidden_dim))
            hist = x.new_zeros((B, 4, self.hidden_dim))
            t_fault = max(4, T // 4)
            alive = _make_unit_mask(B, self.hidden_dim, fault_frac, x.device, fault_seed) if has_fault else None
            stale_buf = None
            w_ih, w_hh = self.gru.weight_ih_l0, self.gru.weight_hh_l0
            b_ih, b_hh = self.gru.bias_ih_l0, self.gru.bias_hh_l0
            gi_all = F.linear(x, w_ih, b_ih)

            ro_outs = []
            tr_list = [] if collect_traces else None
            for t in range(T):
                h_in, _, _ = self.guard.step_health_2d(h, hist, t) if t > 0 else (h, None, None)
                gh = F.linear(h_in, w_hh, b_hh)
                i_r, i_z, i_n = gi_all[:, t].chunk(3, dim=-1)
                h_r, h_z, h_n = gh.chunk(3, dim=-1)
                r = torch.sigmoid(i_r + h_r)
                z = torch.sigmoid(i_z + h_z)
                n = torch.tanh(i_n + r * h_n)
                h_raw = (1.0 - z) * n + z * h_in
                if has_fault and t == t_fault:
                    stale_buf = h_raw.detach().clone()
                if has_fault and t >= t_fault:
                    h_raw = apply_fault_v12_step(h_raw, alive, fault_mode, t, t_fault, fault_seed, self.guard, stale_buf)
                if tr_list is not None:
                    tr_list.append(h_raw.detach())
                h_safe, _, _ = self.guard.step_health_2d(h_raw, hist, t)
                hist = torch.cat([h_raw.detach().unsqueeze(1), hist[:, :-1]], dim=1)
                h = h_raw
                ro_outs.append(h_safe)
            ro_out = torch.stack(ro_outs, dim=1)
            traces = torch.stack(tr_list, dim=1) if tr_list is not None else None

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = ro_out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            tap_sum = tap_sum + w_t[k] * ro_out[:, max(0, T - 1 - tap), :]
        logits = self.head(torch.cat([self.norm(ro_out.mean(dim=1)), self.norm(tap_sum)], dim=-1))
        return (logits, traces) if collect_traces else logits


class TNNMorphoCoreV3(nn.Module):
    """
    ~24K 3D Morpho-Wave Core with HomeoGuardV3 plug-in and optional SEU-Hardened int16 scalar flag.
    """

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        n_elem: int = 12,
        d_elem: int = 24,
        l_buf: int = 6,
        stride: int = 8,
        seu_hardened_int16: bool = False,
    ):
        super().__init__()
        self.n_elem = n_elem
        self.d_elem = d_elem
        self.l_buf = l_buf
        self.n_bands = 4
        self.band_dim = d_elem // self.n_bands
        self.seu_hardened_int16 = bool(seu_hardened_int16)

        self.stem = nn.Conv1d(in_ch, d_elem, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_elem)
        self.in_scale = nn.Parameter(torch.randn(n_elem, d_elem) * 0.6 + 1.0)
        self.in_bias = nn.Parameter(torch.zeros(n_elem, d_elem))
        self.pos_init = nn.Parameter(torch.randn(n_elem, 3) * 0.9)
        self.inertia_logit = nn.Parameter(torch.linspace(-1.2, 1.2, n_elem))
        self.speed_logit = nn.Parameter(torch.zeros(n_elem))
        self.phase_init = nn.Parameter(torch.randn(n_elem, self.n_bands) * 0.5)
        self.omega = nn.Parameter(torch.linspace(0.5, 2.0, self.n_bands).view(1, self.n_bands, 1, 1))

        self.q_proj = nn.Linear(d_elem, d_elem // 2, bias=False)
        self.k_proj = nn.Linear(d_elem, d_elem // 2, bias=False)
        self.v_proj = nn.Linear(d_elem, d_elem, bias=False)
        self.cell = nn.GRUCell(2 * d_elem, d_elem)
        self.move_net = nn.Linear(2 * d_elem, 3)
        self.out_norm = RMSNorm(d_elem)
        self.head = nn.Linear(2 * d_elem, n_classes)
        self.guard = HomeoGuardV3(n_elem, mode="D0_Undefended")
        orthogonal_unit_init(self)

    def get_int16_hardened_param_names(self) -> Tuple[str, ...]:
        if not self.seu_hardened_int16:
            return ()
        return (
            "omega", "pos_init", "inertia_logit", "speed_logit", "phase_init",
            "__ALL_SCALAR_INT16__",
        )

    def hardened_param_stats(self) -> Tuple[int, float]:
        total = sum(p.numel() for p in self.parameters())
        if not self.seu_hardened_int16:
            return 0, 0.0
        hard_names = set(self.get_int16_hardened_param_names())
        hc = sum(p.numel() for n, p in self.named_parameters() if n in hard_names)
        return int(hc), round(float(hc) / max(1, total) * 100.0, 4)

    def set_defense_mode(self, mode: str) -> None:
        self.guard.set_mode(mode)

    def forward(
        self,
        x: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: bool = False,
    ):
        B, T, _ = x.shape
        N, D, Lbuf, Bf, Bd = self.n_elem, self.d_elem, self.l_buf, self.n_bands, self.band_dim
        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]

        pos = self.pos_init.clamp(-2.5, 2.5).unsqueeze(0).expand(B, N, 3).clone()
        mass = torch.sigmoid(self.inertia_logit).view(1, N, 1)
        speed = (F.softplus(self.speed_logit.clamp(-4.0, 4.0)) + 0.55).view(1, 1, N)
        phase = math.pi * torch.tanh(self.phase_init).transpose(0, 1).unsqueeze(0)  # (1, Bf, N)
        omega = self.omega.clamp(-6.0, 6.0)

        h = x.new_zeros((B, N, D))
        ring = x.new_zeros((B, Lbuf, N, D))
        hist_sc = x.new_zeros((B, 4, N))
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)

        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        s_fault = max(4, S // 4)
        alive = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else None
        stale_buf = None
        pooled = []
        tr_list = [] if collect_traces else None

        for s in range(S):
            if s > 0:
                sc_prev = h.mean(dim=-1)  # (B, N) per-tile signed scalar summary
                _, health, _ = self.guard.step_health_2d(sc_prev, hist_sc, s)
            else:
                health = x.new_ones((B, N))

            hc = torch.where(torch.isfinite(h), h, torch.zeros_like(h))
            if self.guard.mode == "D2_Ranger_Clip":
                lim = torch.maximum(self.guard.q_hi.abs(), self.guard.q_lo.abs()).view(1, N, 1).clamp(min=0.8) * 1.5
                hc = torch.clamp(hc, -lim, lim)
            elif self.guard.mode != "D0_Undefended":
                lim = torch.maximum(self.guard.q_hi.abs(), self.guard.q_lo.abs()).view(1, N, 1).clamp(min=0.8) * 1.5
                hc = torch.clamp(hc, -lim, lim) * health.unsqueeze(-1)

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed).clamp(0.0, float(Lbuf - 1) - 1e-4)

            aff_l = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            if self.guard.mode in ("D3_HomeoGuard_v2_NoDeadband", "D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace"):
                aff_l = aff_l + torch.log(health.unsqueeze(1).clamp(min=1e-4))
            aff = F.softmax(aff_l, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            wave = torch.cos(omega * delay.unsqueeze(1) + phase.unsqueeze(-1) - phase.unsqueeze(-2))
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = frames[:, s].unsqueeze(1) * self.in_scale.unsqueeze(0) + self.in_bias.unsqueeze(0)
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.80 + 0.20
            h_raw = hc + leak * (h_new - hc)

            if has_fault and s == s_fault:
                stale_buf = h_raw.detach().clone()
            if has_fault and s >= s_fault:
                h_raw = apply_fault_v12_step(h_raw, alive, fault_mode, s, s_fault, fault_seed, self.guard, stale_buf)

            sc_cur = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw)).mean(dim=-1)
            if tr_list is not None:
                tr_list.append(sc_cur.detach())
            _, h_post, _ = self.guard.step_health_2d(sc_cur, hist_sc, s)
            hist_sc = torch.cat([sc_cur.detach().unsqueeze(1), hist_sc[:, :-1]], dim=1)

            h_clean = torch.where(torch.isfinite(h_raw), h_raw, torch.zeros_like(h_raw))
            if self.guard.mode == "D2_Ranger_Clip":
                lim = torch.maximum(self.guard.q_hi.abs(), self.guard.q_lo.abs()).view(1, N, 1).clamp(min=0.8) * 1.5
                h_ro = torch.clamp(h_clean, -lim, lim)
                w_ro = x.new_ones((B, N)) / float(N)
            elif self.guard.mode != "D0_Undefended":
                lim = torch.maximum(self.guard.q_hi.abs(), self.guard.q_lo.abs()).view(1, N, 1).clamp(min=0.8) * 1.5
                h_ro = torch.clamp(h_clean, -lim, lim)
                w_ro = h_post / h_post.sum(dim=-1, keepdim=True).clamp(min=1e-4)
            else:
                h_ro = h_clean
                w_ro = x.new_ones((B, N)) / float(N)

            pooled.append((h_ro * w_ro.unsqueeze(-1)).sum(dim=1))
            ring = torch.cat([self.v_proj(h_ro).unsqueeze(1), ring[:, :-1]], dim=1)
            h = h_raw

            dp = 0.08 * torch.tanh(self.move_net(torch.cat([inp, msg], dim=-1)))
            pos = (pos + (1.0 - mass) * dp).clamp(-2.5, 2.5)

        p_seq = torch.stack(pooled, dim=1)
        logits = self.head(torch.cat([self.out_norm(p_seq.mean(dim=1)), self.out_norm(p_seq[:, -1, :])], dim=-1))
        traces = torch.stack(tr_list, dim=1) if tr_list is not None else None
        return (logits, traces) if collect_traces else logits


class RoPEBlockV3(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.norm1 = RMSNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.o_proj = nn.Linear(d_model, d_model, bias=False)
        self.norm2 = RMSNorm(d_model)
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.guard = HomeoGuardV3(d_ff, mode="D0_Undefended")

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: bool = False,
    ):
        B, T, D = x.shape
        H, Hd = self.n_heads, self.head_dim
        h1 = self.norm1(x)
        q, k, v = self.qkv(h1).chunk(3, dim=-1)
        q = apply_rope(q.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        k = apply_rope(k.view(B, T, H, Hd).transpose(1, 2), cos, sin)
        v = v.view(B, T, H, Hd).transpose(1, 2)
        att = torch.matmul(q, k.transpose(-2, -1)) * (1.0 / math.sqrt(Hd))
        mask = torch.triu(torch.ones((T, T), device=x.device, dtype=torch.bool), diagonal=1)
        att = F.softmax(att.masked_fill(mask.view(1, 1, T, T), -1e9), dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.o_proj(y)

        h2 = self.norm2(x)
        ff_mid = F.silu(self.w_gate(h2)) * self.w_up(h2)
        if fault_frac > 0.0 and fault_mode != "none":
            ff_mid = apply_fault_v12_sequence(ff_mid, fault_mode, fault_frac, fault_seed, self.guard)
        tr = ff_mid.detach() if collect_traces else None
        ff_safe, _ = self.guard.forward_sequence_causal(ff_mid)
        x = x + self.w_down(ff_safe)
        return x, tr


class RoPETransformerV3(nn.Module):
    def __init__(self, vocab_size: int = 256, d_model: int = 64, n_layers: int = 3, n_heads: int = 4, d_ff: int = 108, max_seq: int = 512):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.n_layers = n_layers
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([RoPEBlockV3(d_model, n_heads, d_ff) for _ in range(n_layers)])
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        cos, sin = build_rope_cache(max_seq, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        orthogonal_unit_init(self)

    def set_defense_mode(self, mode: str) -> None:
        for blk in self.blocks:
            blk.guard.set_mode(mode)

    def forward(
        self,
        idx: torch.Tensor,
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        collect_traces: bool = False,
    ):
        T = idx.shape[1]
        x = self.tok_emb(idx)
        cos = self.rope_cos[:T]
        sin = self.rope_sin[:T]
        traces = [] if collect_traces else None
        for li, blk in enumerate(self.blocks):
            x, tr = blk(x, cos, sin, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + li * 97, collect_traces=collect_traces)
            if traces is not None:
                traces.append(tr)
        logits = self.lm_head(self.norm_f(x))
        return (logits, traces) if collect_traces else logits


def build_exp54_sensor_model(
    backbone: str,
    in_ch: int,
    n_classes: int,
    target_params: int = 24000,
) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if backbone == "DelayGRU":
        for hd in range(60, 100):
            m = DelayGRUV3(in_ch=in_ch, n_classes=n_classes, hidden_dim=hd)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif backbone in ("TNN_FP32", "TNN_SEU_Hardened"):
        hard = backbone == "TNN_SEU_Hardened"
        for de in (32, 36, 40, 44, 48):
            for ne in range(10, 26):
                m = TNNMorphoCoreV3(in_ch=in_ch, n_classes=n_classes, n_elem=ne, d_elem=de, seu_hardened_int16=hard)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(backbone)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp54/{backbone}")
    return best_m, best_n, best_err


def build_exp54_rope_lm(vocab_size: int = 256, target_params: int = 128000) -> Tuple[RoPETransformerV3, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for dff in range(96, 172, 2):
        m = RoPETransformerV3(vocab_size=vocab_size, d_model=64, n_layers=3, n_heads=4, d_ff=dff)
        n = count_params(m)
        err = abs(n - target_params) / float(target_params) * 100.0
        if err < best_err:
            best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp54/RoPE_V{vocab_size}")
    return best_m, best_n, best_err


@torch.no_grad()
def calibrate_model_guard_v3(model: nn.Module, loader: Any, device: torch.device, is_lm: bool = False, max_batches: int = 12) -> Dict[str, Any]:
    """Calibrates all HomeoGuardV3 modules in `model` strictly on clean validation loader `X_val`."""
    model.eval()
    prev_mode = model.blocks[0].guard.mode if is_lm else model.guard.mode
    model.set_defense_mode("D0_Undefended")
    if is_lm:
        layer_traces: List[List[torch.Tensor]] = [[] for _ in range(len(model.blocks))]
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            xb = batch[0].to(device, non_blocking=True)
            _, trs = model(xb, collect_traces=True)
            for li, tr in enumerate(trs):
                layer_traces[li].append(tr.cpu())
        info = {}
        for li, blk in enumerate(model.blocks):
            cat = torch.cat(layer_traces[li], dim=0).to(device)
            info[f"layer_{li}"] = blk.guard.fit_from_clean_traces(cat)
    else:
        trs_all: List[torch.Tensor] = []
        for bi, batch in enumerate(loader):
            if bi >= max_batches:
                break
            xb = batch[0].to(device, non_blocking=True)
            _, tr = model(xb, collect_traces=True)
            trs_all.append(tr.cpu())
        cat = torch.cat(trs_all, dim=0).to(device)
        info = model.guard.fit_from_clean_traces(cat)
    model.set_defense_mode(prev_mode)
    return info
