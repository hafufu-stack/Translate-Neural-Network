"""Hardware & Activation Fault Shields (TNN Monograph v8, Parts XIII, XV & Exp 86C).

Provides two verified defense primitives:
  1. ``LiquidRepairGuard`` (HGv4, Exp 57 & Exp 86C): Zero-trainable-parameter activation guard
     calibrated solely on clean validation traces. Replaces destructive zero-clamping with
     healthy-peer Ridge neighbor imputation gated by a Do-No-Harm self-consistency check.
     Enforces the **Exp 86C history-shift ordering invariant** via internal assertions so
     recurrent callers cannot accidentally feed a pre-shifted ``history[:, 0] == h_t`` buffer.
     *Honest Scope (Exp 86C)*: Maintains Gate-2 intact and unseen-fault parity with undefended
     models and Ranger clipping while providing verified gains on in-range ``Stealth50`` faults.
  2. ``BFP16MemoryShield`` (Block256 BFP16-TMR + MSB4 ECC, Exp 63 & Exp 66A): Protects model
     weights against both isolated single-bit SRAM SEUs (100% single-bit correction on shared
     TMR exponents and top-4 mantissa MSBs via Hsiao ``SECDED(72,64)``) and spatial multi-cell
     bursts (``MCU-2`` / ``MCU-4``) with zero exponent NaN/Inf explosions in ``+3.71%`` overhead
     over 16-bit storage (smaller than ``BF16-SECDED(72,64)`` at ``+12.5%``).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ._base import SerializableReport

ShieldMode = Literal["bfp16_tmr_msb4", "bfp16_tmr", "bfp16_tmr_full_secded", "fp32_unprotected"]
HazardType = Literal["seu", "mcu2", "mcu4"]


# ==============================================================================
# Exact Hsiao SECDED(72, 64) Odd-Weight Parity-Check Matrix (d_min = 4)
# ==============================================================================

def _build_hsiao_72_64() -> tuple[np.ndarray, np.ndarray]:
    cols: list[int] = []
    for i in range(8):
        for j in range(i + 1, 8):
            for k in range(j + 1, 8):
                cols.append((1 << i) | (1 << j) | (1 << k))
    for a in range(8):
        for b in range(a + 1, 8):
            for c in range(b + 1, 8):
                if len(cols) >= 64:
                    break
                cols.append(0xFF ^ ((1 << a) | (1 << b) | (1 << c)))
            if len(cols) >= 64:
                break
        if len(cols) >= 64:
            break
    for bit in range(8):
        cols.append(1 << bit)
    assert len(cols) == 72 and len(set(cols)) == 72
    col_arr = np.array(cols, dtype=np.uint8)
    lut = np.full(256, -1, dtype=np.int16)
    lut[0] = -2  # zero syndrome
    for bit_idx, syn in enumerate(cols):
        lut[syn] = bit_idx
    return col_arr, lut


_HSIAO_COLS, _HSIAO_LUT = _build_hsiao_72_64()


def _tmr_vote_u8(c0: np.ndarray, c1: np.ndarray, c2: np.ndarray) -> np.ndarray:
    return ((c0 & c1) | (c1 & c2) | (c0 & c2)).astype(np.uint8)


def _encode_sm16(norm_val: np.ndarray) -> np.ndarray:
    """Encode normalized values in ``[-1, +1]`` to sign-magnitude 16-bit unsigned words."""
    clipped = np.clip(norm_val, -1.0, 1.0)
    sign = (clipped < 0.0).astype(np.uint16) << np.uint16(15)
    mag = np.clip(np.rint(np.abs(clipped) * 32767.0), 0, 32767).astype(np.uint16)
    return sign | mag


def _decode_sm16(u16: np.ndarray) -> np.ndarray:
    sign = np.where((u16 & np.uint16(0x8000)) != 0, -1.0, 1.0).astype(np.float32)
    mag = (u16 & np.uint16(0x7FFF)).astype(np.float32) / 32767.0
    return sign * mag


def _hsiao_decode_u64(
    u64_data: np.ndarray,
    err_lo: np.ndarray,
    syn: np.ndarray,
    ded_zero_clamp: bool = False,
) -> tuple[np.ndarray, int]:
    """Decode Hsiao SECDED(72,64) syndromes in-place, returning ``(u64_data, n_single_bit_corrected)``."""
    hit_w = np.nonzero((err_lo != 0) | (syn != 0))[0]
    if hit_w.size == 0:
        return u64_data, 0
    h_syn = syn[hit_w]
    h_err = err_lo[hit_w].copy()
    corr = _HSIAO_LUT[h_syn]  # -2: zero syn, -1: DED, 0..71: SEC bit index
    m_sec_data = (corr >= 0) & (corr < 64)
    n_sec = int(np.sum(corr >= 0))
    if np.any(m_sec_data):
        h_err[m_sec_data] ^= np.uint64(1) << corr[m_sec_data].astype(np.uint64)
    m_apply = (corr != -1) & (h_err != 0)
    if np.any(m_apply):
        u64_data[hit_w[m_apply]] ^= h_err[m_apply]
    if ded_zero_clamp:
        m_ded = corr == -1
        if np.any(m_ded):
            u64_data[hit_w[m_ded]] = np.uint64(0)
    return u64_data, n_sec


# ==============================================================================
# 1. LiquidRepairGuard (HGv4) with Exp 86C History-Shift Invariant Guard
# ==============================================================================

@dataclass
class GuardRepairReport(SerializableReport):
    """Structured telemetry returned by ``LiquidRepairGuard.repair(..., return_report=True)``."""

    gate_triggered: bool
    anomaly_fraction: float
    tau_trip: float
    imputation_adopted_fraction: float
    max_abs_diff_from_input: float


class LiquidRepairGuard(nn.Module):
    """Zero-trainable-parameter non-destructive Ridge neighbor imputation + Do-No-Harm guard (HGv4).

    Calibrated solely on clean validation traces via ``fit(clean_traces)`` (zero fault exposure).
    Enforces the Exp 86C recurrent history-shift invariant: recurrent step evaluation MUST run
    against past history ``[h_{t-1}, ..., h_{t-4}]`` BEFORE pushing ``h_t`` into slot 0.

    Args:
        n_units: Hidden activation width ``U``.
        residual_sigma_mult: Threshold multiplier on clean leave-one-out peer residuals (default ``3.5``).
        history_len: Temporal ring-buffer length for stale-repeat checks (default ``4``).
    """

    def __init__(
        self,
        n_units: int,
        residual_sigma_mult: float = 3.5,
        history_len: int = 4,
    ) -> None:
        super().__init__()
        self.n_units = int(n_units)
        self.residual_sigma_mult = float(residual_sigma_mult)
        self.history_len = int(max(2, history_len))

        self.register_buffer("q_lo", torch.full((self.n_units,), -3.0))
        self.register_buffer("q_hi", torch.full((self.n_units,), 3.0))
        self.register_buffer("mu_clean", torch.zeros(self.n_units))
        self.register_buffer("sd_clean", torch.ones(self.n_units))
        self.register_buffer("peer_w", torch.zeros(self.n_units, self.n_units))
        self.register_buffer("peer_b", torch.zeros(self.n_units))
        self.register_buffer("sigma_res", torch.ones(self.n_units))
        self.register_buffer("var_q01", torch.full((self.n_units,), 1e-5))
        self.register_buffer("tau_trip", torch.tensor(0.08, dtype=torch.float32))
        self.register_buffer("fitted", torch.tensor(0.0, dtype=torch.float32))

        self._ring_hist: torch.Tensor | None = None
        self._step_count: int = 0

    @torch.no_grad()
    def fit(self, clean_traces: torch.Tensor, ridge_lambda: float = 1e-2) -> dict[str, float]:
        """Calibrate quantile bounds, zero-diagonal Ridge neighbor predictor, and Do-No-Harm deadband.

        Args:
            clean_traces: Clean validation activations of shape ``(M, T, U)`` or ``(M, U)``.
            ridge_lambda: L2 regularization for zero-diagonal cross-unit Ridge regression.

        Returns:
            Calibration summary dictionary (deadband ``tau_trip``, mean peer residual scale).
        """
        x = clean_traces.detach().float()
        if x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3 or x.shape[-1] != self.n_units:
            raise ValueError(f"Expected clean_traces shape (M, T, {self.n_units}) or (M, {self.n_units}), got {tuple(clean_traces.shape)}")

        dev = self.q_lo.device
        x_dev = x.to(dev)
        flat = x_dev.reshape(-1, self.n_units)
        n_pts = flat.shape[0]
        if n_pts < 4:
            raise ValueError("Need at least 4 clean samples to fit LiquidRepairGuard.")

        self.q_lo.copy_(torch.quantile(flat, 0.001, dim=0))
        self.q_hi.copy_(torch.quantile(flat, 0.999, dim=0))
        mu = flat.mean(dim=0)
        sd = flat.std(dim=0, unbiased=False).clamp(min=1e-4)
        self.mu_clean.copy_(mu)
        self.sd_clean.copy_(sd)

        # Fit exact zero-diagonal cross-unit Ridge predictor: x_hat_u = sum_{v!=u} x_v W_{v,u} + b_u
        xc = flat - mu.unsqueeze(0)
        cov = torch.matmul(xc.T, xc) / float(n_pts) + float(ridge_lambda) * torch.eye(self.n_units, device=dev)
        inv_cov = torch.linalg.inv(cov)
        diag_inv = torch.diagonal(inv_cov).clamp(min=1e-8)
        # Precision-matrix identity gives exact leave-one-unit-out Ridge weights in O(U^3)!
        w_peer = -inv_cov / diag_inv.unsqueeze(0)
        w_peer.fill_diagonal_(0.0)
        b_peer = mu - torch.matmul(mu, w_peer)

        pred = torch.matmul(flat, w_peer) + b_peer.unsqueeze(0)
        res = (flat - pred).abs()
        sig_res = res.std(dim=0, unbiased=False).clamp(min=1e-4)
        q999_res = torch.quantile(res, 0.999, dim=0)
        eff_res = torch.maximum(sig_res, q999_res / max(1.0, self.residual_sigma_mult * 0.72))

        self.peer_w.copy_(w_peer)
        self.peer_b.copy_(b_peer)
        self.sigma_res.copy_(eff_res)

        if x_dev.shape[1] >= 4:
            step_var = x_dev.var(dim=1, unbiased=False)
            self.var_q01.copy_(torch.quantile(step_var, 0.01, dim=0).clamp(min=1e-7))
        else:
            self.var_q01.fill_(1e-7)

        # Calibrate deadband tau_trip cleanly above max clean anomaly fraction so intact passes at diff == 0!
        anom_mask = self._score_anomalies(x_dev)[0]
        clean_af = anom_mask.float().mean(dim=-1).reshape(-1)
        max_clean_af = float(clean_af.max().item())
        tau = min(0.40, max(0.08, max_clean_af + 0.06))
        self.tau_trip.fill_(tau)
        self.fitted.fill_(1.0)
        return {
            "tau_trip": round(tau, 6),
            "clean_max_anomaly_frac": round(max_clean_af, 6),
            "mean_sigma_res": round(float(eff_res.mean().item()), 6),
        }

    def _score_anomalies(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(anom_mask, x_imputed, dev_ratio)`` on tensor ``x`` of shape ``(B, T, U)``."""
        finite_ok = torch.isfinite(x)
        x_fin = torch.where(finite_ok, x, self.mu_clean.view(1, 1, -1))
        q_lo = self.q_lo.view(1, 1, -1)
        q_hi = self.q_hi.view(1, 1, -1)
        span = (q_hi - q_lo).clamp(min=0.25)

        oor = (~finite_ok) | (x_fin > (q_hi + 0.50 * span)) | (x_fin < (q_lo - 0.50 * span))

        # Pass 1: healthy-only peer prediction so poisoned units cannot corrupt x_hat
        x_safe = torch.where(oor, self.mu_clean.view(1, 1, -1), x_fin)
        x_hat = torch.matmul(x_safe, self.peer_w) + self.peer_b.view(1, 1, -1)
        dev_ratio = (x_fin - x_hat).abs() / self.sigma_res.view(1, 1, -1).clamp(min=1e-4)
        peer_anom = dev_ratio > self.residual_sigma_mult

        anom = oor | peer_anom
        # Pass 2: refine peer prediction replacing Pass-1 anomalous units with clean means first
        x_ref = torch.where(anom, self.mu_clean.view(1, 1, -1), x_fin)
        x_imp = torch.matmul(x_ref, self.peer_w) + self.peer_b.view(1, 1, -1)
        x_imp = torch.minimum(torch.maximum(x_imp, q_lo), q_hi)
        return anom, x_imp, dev_ratio

    def _do_no_harm_blend(self, x: torch.Tensor) -> tuple[torch.Tensor, GuardRepairReport]:
        if float(self.fitted.item()) < 0.5:
            raise RuntimeError("LiquidRepairGuard must be calibrated via fit(clean_traces) before use.")
        was_2d = x.ndim == 2
        x_seq = x.unsqueeze(1) if was_2d else x
        anom, x_imp, _ = self._score_anomalies(x_seq)

        # Layer-level deadband + Do-No-Harm self-consistency check:
        # Adopt imputation ONLY if anomaly fraction exceeds tau_trip AND imputation strictly lowers
        # overall cross-unit peer inconsistency!
        af = anom.float().mean(dim=-1, keepdim=True)  # (B, T, 1)
        tau = float(self.tau_trip.item())
        tripped = af > tau  # (B, T, 1)

        cand = torch.where(anom & tripped, x_imp, x_seq)
        # Measure cross-unit inconsistency energy before vs after imputation
        x_fin = torch.where(torch.isfinite(x_seq), x_seq, self.mu_clean.view(1, 1, -1))
        e_before = ((x_fin - (torch.matmul(x_fin, self.peer_w) + self.peer_b.view(1, 1, -1))) / self.sigma_res.view(1, 1, -1)).pow(2).mean(dim=-1, keepdim=True)
        e_after = ((cand - (torch.matmul(cand, self.peer_w) + self.peer_b.view(1, 1, -1))) / self.sigma_res.view(1, 1, -1)).pow(2).mean(dim=-1, keepdim=True)
        has_nonfinite = (~torch.isfinite(x_seq)).any(dim=-1, keepdim=True)
        adopt = tripped & ((e_after < 0.85 * e_before) | has_nonfinite)

        out_seq = torch.where(adopt, cand, x_seq)
        max_diff = float((out_seq - x_fin).abs().max().item())
        rep = GuardRepairReport(
            gate_triggered=bool(tripped.any().item()),
            anomaly_fraction=round(float(af.mean().item()), 6),
            tau_trip=round(tau, 6),
            imputation_adopted_fraction=round(float(adopt.float().mean().item()), 6),
            max_abs_diff_from_input=max_diff,
        )
        return (out_seq.squeeze(1) if was_2d else out_seq), rep

    def repair(
        self,
        x_seq: torch.Tensor,
        return_report: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, GuardRepairReport]:
        """Apply non-destructive Do-No-Harm repair to activations ``(B, T, U)`` or ``(B, U)``."""
        out, rep = self._do_no_harm_blend(x_seq)
        return (out, rep) if return_report else out

    def reset_state(self) -> None:
        """Reset internal recurrent history ring buffer before starting a new sequence."""
        self._ring_hist = None
        self._step_count = 0

    def step_with_history(
        self,
        h_t: torch.Tensor,
        history: torch.Tensor,
        step_idx: int = 0,
        check_history_order: bool = True,
    ) -> torch.Tensor:
        """Evaluate one recurrent step ``h_t`` against explicit past ``history`` ``(B, H, U)``.

        Enforces the Exp 86C ordering invariant: ``history[:, 0]`` MUST hold ``h_{t-1}``, NEVER
        a pre-shifted copy of ``h_t``. Raises ``RuntimeError`` if a pre-shifted duplicate state
        is detected when ``check_history_order=True``.
        """
        if h_t.ndim != 2 or h_t.shape[-1] != self.n_units:
            raise ValueError(f"Expected h_t shape (B, {self.n_units}), got {tuple(h_t.shape)}")
        if history.ndim != 3 or history.shape[0] != h_t.shape[0] or history.shape[2] != self.n_units:
            raise ValueError(f"Expected history shape ({h_t.shape[0]}, H, {self.n_units}), got {tuple(history.shape)}")

        if check_history_order and step_idx > 0 and history.shape[1] >= 1:
            same_ptr = h_t.data_ptr() == history[:, 0, :].data_ptr()
            exact_whole_dup = (
                self.n_units >= 4
                and float(h_t.detach().abs().max().item()) > 1e-7
                and bool(torch.equal(h_t.detach(), history[:, 0, :].detach()))
            )
            if same_ptr or exact_whole_dup:
                raise RuntimeError(
                    "Exp 86C history-shift ordering violation: history[:, 0] duplicates h_t. "
                    "Evaluate LiquidRepairGuard BEFORE pushing h_t into history[:, 0]."
                )
        repaired, _ = self._do_no_harm_blend(h_t)
        return repaired

    def step(self, h_t: torch.Tensor) -> torch.Tensor:
        """Safe stateful recurrent step: evaluates guard FIRST, then updates internal history."""
        if self._ring_hist is None or self._ring_hist.shape[0] != h_t.shape[0] or self._ring_hist.device != h_t.device:
            self._ring_hist = torch.zeros((h_t.shape[0], self.history_len, self.n_units), device=h_t.device, dtype=h_t.dtype)
            self._step_count = 0

        repaired = self.step_with_history(h_t, self._ring_hist, step_idx=self._step_count, check_history_order=True)
        # Shift history strictly AFTER guard evaluation (prevents Exp 86C bug by construction!)
        self._ring_hist = torch.cat([h_t.detach().unsqueeze(1), self._ring_hist[:, :-1, :]], dim=1)
        self._step_count += 1
        return repaired

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward alias for ``repair(x, return_report=False)``."""
        out, _ = self._do_no_harm_blend(x)
        return out


# ==============================================================================
# 2. BFP16MemoryShield (Block256 Shared-Exponent TMR + MSB4 Hsiao SECDED)
# ==============================================================================

@dataclass
class ShieldAuditReport(SerializableReport):
    """Structured memory footprint & fault-injection survival report from ``BFP16MemoryShield``."""

    mode: ShieldMode
    n_params: int
    n_blocks: int
    footprint_bytes: int
    overhead_vs_16bit_pct: float
    hazard: HazardType | Literal["deterministic"]
    rate: float
    max_abs_weight_err: float
    rmse_weight_err: float
    nan_inf_count: int
    tmr_exponent_flips_corrected: int
    msb4_single_bit_flips_corrected: int


class BFP16MemoryShield:
    """All-regime Block-256 ``BFP16-TMR + MSB4 ECC`` physical weight shield (Parts XIII & XV).

    Encodes weights into 256-element blocks sharing one 3-copy TMR ``int8`` power-of-two exponent
    and 16-bit sign-magnitude mantissas, with top-4 MSB nibbles protected by Hsiao ``SECDED(72,64)``.

    Args:
        named_tensors: List of ``(name, weight_tensor)`` pairs to protect.
        block_size: Elements per shared-exponent block (default ``256``).
        mode: Protection format (default ``"bfp16_tmr_msb4"``).
    """

    def __init__(
        self,
        named_tensors: list[tuple[str, torch.Tensor]],
        block_size: int = 256,
        mode: ShieldMode = "bfp16_tmr_msb4",
    ) -> None:
        if mode not in ("bfp16_tmr_msb4", "bfp16_tmr", "bfp16_tmr_full_secded", "fp32_unprotected"):
            raise ValueError(f"Unknown shield mode: {mode!r}")
        self.block_size = int(block_size)
        self.mode: ShieldMode = mode
        self._params = named_tensors
        self._clean_backups: list[torch.Tensor] = [t.detach().clone() for _, t in named_tensors]
        self._encoded: list[tuple[np.ndarray, np.ndarray, int, tuple[int, ...]]] = []

        for _, t in named_tensors:
            self._encoded.append(self._encode_array(t.detach().cpu().float().numpy()))

        self.n_params = int(sum(t.numel() for _, t in named_tensors))
        self.n_blocks = int(sum((t.numel() + self.block_size - 1) // self.block_size for _, t in named_tensors))

    @classmethod
    def from_tensor(
        cls,
        tensor: torch.Tensor,
        block_size: int = 256,
        mode: ShieldMode = "bfp16_tmr_msb4",
    ) -> BFP16MemoryShield:
        """Create a shield wrapping a single ``torch.Tensor``."""
        return cls([("tensor", tensor)], block_size=block_size, mode=mode)

    @classmethod
    def from_module(
        cls,
        model: nn.Module,
        block_size: int = 256,
        mode: ShieldMode = "bfp16_tmr_msb4",
    ) -> BFP16MemoryShield:
        """Create a shield protecting all floating-point parameters of an ``nn.Module``."""
        named = [(name, p) for name, p in model.named_parameters() if p.is_floating_point()]
        if not named:
            raise ValueError("Model contains no floating-point parameters to shield.")
        return cls(named, block_size=block_size, mode=mode)

    def _encode_array(self, arr: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, tuple[int, ...]]:
        shape = tuple(arr.shape)
        flat = arr.reshape(-1)
        n_orig = int(flat.size)
        n_blk = (n_orig + self.block_size - 1) // self.block_size
        pad = n_blk * self.block_size - n_orig
        padded = np.pad(flat, (0, pad)) if pad else flat
        blk = padded.reshape(n_blk, self.block_size)
        mx = np.maximum(np.max(np.abs(blk), axis=1), 1e-6)
        exp2 = np.clip(np.ceil(np.log2(mx)).astype(np.int32), -20, 10)
        exp_u8 = (exp2 + 64).astype(np.uint8)
        scales = np.power(2.0, exp2.astype(np.float32))[:, None]
        q16 = _encode_sm16(blk / scales).reshape(-1)[:n_orig]
        return q16, exp_u8, n_orig, shape

    def footprint_bytes(self) -> tuple[int, float]:
        """Return ``(total_bytes, overhead_vs_16bit_pct)`` for the configured shield mode."""
        b_16 = self.n_params * 2
        b_tmr = self.n_blocks * 3
        if self.mode == "fp32_unprotected":
            b_tot = self.n_params * 4
        elif self.mode == "bfp16_tmr":
            b_tot = b_16 + b_tmr
        elif self.mode == "bfp16_tmr_msb4":
            b_msb4 = ((self.n_params + 15) // 16) * 1  # 8 ECC bits per 16 4-bit MSBs
            b_tot = b_16 + b_tmr + b_msb4
        else:  # bfp16_tmr_full_secded
            b_tot = ((self.n_params + 3) // 4) * 9 + b_tmr
        overhead_pct = (b_tot - b_16) / float(max(1, b_16)) * 100.0
        return int(b_tot), round(overhead_pct, 4)

    @torch.no_grad()
    def restore(self) -> None:
        """Restore all wrapped parameters back to their exact original uncorrupted values."""
        for (_, param), clean in zip(self._params, self._clean_backups):
            param.data.copy_(clean.to(device=param.device, dtype=param.dtype))

    @torch.no_grad()
    def inject_bit_flips(
        self,
        hazard: HazardType = "seu",
        rate: float = 1e-4,
        seed: int = 0,
        apply_to_module: bool = False,
    ) -> ShieldAuditReport:
        """Simulate physical SRAM SEU / MCU-2 / MCU-4 bit flips and return recovery audit metrics.

        Args:
            hazard: ``"seu"`` (independent bit flips), ``"mcu2"`` (2-bit bursts), or ``"mcu4"`` (4-bit bursts).
            rate: Bit error rate (for ``"seu"``) or 64-bit word upset rate (for ``"mcu2"``/``"mcu4"``).
            seed: Deterministic NumPy RNG seed.
            apply_to_module: If ``True``, writes decoded weights into the wrapped parameters in-place.

        Returns:
            ``ShieldAuditReport`` summarizing weight error, NaN/Inf count, and ECC/TMR corrections.
        """
        rng = np.random.default_rng(int(seed))
        sq_err_sum = 0.0
        max_abs_err = 0.0
        nan_inf_cnt = 0
        tmr_corr_total = 0
        msb_sec_total = 0

        for idx, (_, param) in enumerate(self._params):
            clean_np = self._clean_backups[idx].detach().cpu().float().numpy()
            q_orig, exp_u8_orig, n_orig, shape = self._encoded[idx]

            if self.mode == "fp32_unprotected":
                u32 = clean_np.reshape(-1).view(np.uint32).copy()
                if rate > 0.0:
                    if hazard == "seu":
                        nf = int(rng.binomial(u32.size * 32, rate))
                        if nf > 0:
                            pos = rng.integers(0, u32.size * 32, size=nf)
                            np.bitwise_xor.at(u32, pos >> 5, np.uint32(1) << (pos & 31).astype(np.uint32))
                    else:
                        burst = 2 if hazard == "mcu2" else 4
                        nw = (u32.size + 1) // 2
                        nh = int(rng.binomial(nw, rate))
                        if nh > 0:
                            u64p = np.pad(u32, (0, nw * 2 - u32.size)).view(np.uint64)
                            wi = rng.integers(0, nw, size=nh)
                            sb = rng.integers(0, 65 - burst, size=nh).astype(np.uint64)
                            np.bitwise_xor.at(u64p, wi, np.uint64((1 << burst) - 1) << sb)
                            u32 = u64p.view(np.uint32)[: u32.size]
                rec = u32.view(np.float32).reshape(shape)
            else:
                # 1. Corrupt & majority-vote 3-copy TMR exponents
                n_blk = exp_u8_orig.size
                e0, e1, e2 = exp_u8_orig.copy(), exp_u8_orig.copy(), exp_u8_orig.copy()
                if rate > 0.0:
                    if hazard == "seu":
                        for ea in (e0, e1, e2):
                            nf = int(rng.binomial(n_blk * 8, rate))
                            if nf > 0:
                                ep = rng.integers(0, n_blk * 8, size=nf)
                                np.bitwise_xor.at(ea, ep >> 3, np.uint8(1) << (ep & 7).astype(np.uint8))
                    else:
                        burst = 2 if hazard == "mcu2" else 4
                        n_ew = (n_blk + 7) // 8
                        pad_e = n_ew * 8 - n_blk
                        for ea in (e0, e1, e2):
                            nh = int(rng.binomial(n_ew, rate))
                            if nh > 0:
                                eap = np.pad(ea, (0, pad_e)) if pad_e else ea
                                eu64 = eap.view(np.uint64)
                                wi = rng.integers(0, n_ew, size=nh)
                                sb = rng.integers(0, 65 - burst, size=nh).astype(np.uint64)
                                np.bitwise_xor.at(eu64, wi, np.uint64((1 << burst) - 1) << sb)
                                ea[:] = eu64.view(np.uint8)[:n_blk]
                voted_u8 = _tmr_vote_u8(e0, e1, e2)
                any_copy_corrupted = (e0 != exp_u8_orig) | (e1 != exp_u8_orig) | (e2 != exp_u8_orig)
                tmr_corr_total += int(np.sum(any_copy_corrupted & (voted_u8 == exp_u8_orig)))
                blk_scales = np.power(2.0, np.clip(voted_u8.astype(np.int32) - 64, -20, 10)).astype(np.float32)

                u16 = q_orig.copy()
                if rate > 0.0:
                    if self.mode == "bfp16_tmr":
                        if hazard == "seu":
                            nf = int(rng.binomial(n_orig * 16, rate))
                            if nf > 0:
                                pos = rng.integers(0, n_orig * 16, size=nf)
                                np.bitwise_xor.at(u16, pos >> 4, np.uint16(1) << (pos & 15).astype(np.uint16))
                        else:
                            burst = 2 if hazard == "mcu2" else 4
                            nw = (n_orig + 3) // 4
                            u64p = np.pad(u16, (0, nw * 4 - n_orig)).view(np.uint64)
                            nh = int(rng.binomial(nw, rate))
                            if nh > 0:
                                wi = rng.integers(0, nw, size=nh)
                                sb = rng.integers(0, 65 - burst, size=nh).astype(np.uint64)
                                np.bitwise_xor.at(u64p, wi, np.uint64((1 << burst) - 1) << sb)
                            u16 = u64p.view(np.uint16)[:n_orig]
                    elif self.mode == "bfp16_tmr_msb4":
                        n_w = (n_orig + 15) // 16
                        pad_m = n_w * 16 - n_orig
                        nib = ((np.pad(u16, (0, pad_m)) if pad_m else u16) >> np.uint16(12)).astype(np.uint64).reshape(n_w, 16)
                        shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4))[None, :]
                        msb_u64 = np.bitwise_or.reduce(nib << shifts, axis=1)
                        err_lo = np.zeros(n_w, dtype=np.uint64)
                        syn = np.zeros(n_w, dtype=np.uint8)
                        if hazard == "seu":
                            nf_m = int(rng.binomial(n_w * 72, rate))
                            if nf_m > 0:
                                pos = rng.integers(0, n_w * 72, size=nf_m)
                                wi, bi = pos // 72, pos % 72
                                np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                                m64 = bi < 64
                                np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                        else:
                            burst = 2 if hazard == "mcu2" else 4
                            nh_m = int(rng.binomial(n_w, rate))
                            if nh_m > 0:
                                wi = rng.integers(0, n_w, size=nh_m)
                                sb = rng.integers(0, 73 - burst, size=nh_m)
                                for k in range(burst):
                                    bi = sb + k
                                    np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                                    m64 = bi < 64
                                    np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                        msb_u64, n_sec = _hsiao_decode_u64(msb_u64, err_lo, syn, ded_zero_clamp=False)
                        msb_sec_total += n_sec
                        nib_rec = ((msb_u64[:, None] >> shifts) & np.uint64(0xF)).astype(np.uint16).reshape(-1)[:n_orig]

                        lsb_u16 = (u16 & np.uint16(0x0FFF)).copy()
                        if hazard == "seu":
                            nf_l = int(rng.binomial(n_orig * 12, rate))
                            if nf_l > 0:
                                pos = rng.integers(0, n_orig * 12, size=nf_l)
                                np.bitwise_xor.at(lsb_u16, pos // 12, np.uint16(1) << (pos % 12).astype(np.uint16))
                        else:
                            burst = 2 if hazard == "mcu2" else 4
                            n_lw = (n_orig * 12 + 63) // 64
                            nh_l = int(rng.binomial(n_lw, rate))
                            if nh_l > 0:
                                wi = rng.integers(0, n_lw, size=nh_l)
                                sb = rng.integers(0, 65 - burst, size=nh_l)
                                for k in range(burst):
                                    gb = wi * 64 + sb + k
                                    valid = gb < (n_orig * 12)
                                    if np.any(valid):
                                        gv = gb[valid]
                                        np.bitwise_xor.at(lsb_u16, gv // 12, np.uint16(1) << (gv % 12).astype(np.uint16))
                        u16 = (nib_rec << np.uint16(12)) | (lsb_u16 & np.uint16(0x0FFF))
                    else:  # bfp16_tmr_full_secded
                        n_w = (n_orig + 3) // 4
                        u64 = np.pad(u16, (0, n_w * 4 - n_orig)).view(np.uint64)
                        err_lo = np.zeros(n_w, dtype=np.uint64)
                        syn = np.zeros(n_w, dtype=np.uint8)
                        if hazard == "seu":
                            nf = int(rng.binomial(n_w * 72, rate))
                            if nf > 0:
                                pos = rng.integers(0, n_w * 72, size=nf)
                                wi, bi = pos // 72, pos % 72
                                np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                                m64 = bi < 64
                                np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                        else:
                            burst = 2 if hazard == "mcu2" else 4
                            nh = int(rng.binomial(n_w, rate))
                            if nh > 0:
                                wi = rng.integers(0, n_w, size=nh)
                                sb = rng.integers(0, 73 - burst, size=nh)
                                for k in range(burst):
                                    bi = sb + k
                                    np.bitwise_xor.at(syn, wi, _HSIAO_COLS[bi])
                                    m64 = bi < 64
                                    np.bitwise_xor.at(err_lo, wi[m64], np.uint64(1) << bi[m64].astype(np.uint64))
                        u64, n_sec = _hsiao_decode_u64(u64, err_lo, syn, ded_zero_clamp=False)
                        msb_sec_total += n_sec
                        u16 = u64.view(np.uint16)[:n_orig]

                sc_el = np.repeat(blk_scales, self.block_size)[:n_orig]
                rec = (_decode_sm16(u16) * sc_el).reshape(shape)

            nonfin = ~np.isfinite(rec)
            nan_inf_cnt += int(np.sum(nonfin))
            rec_safe = np.where(nonfin, 0.0, rec)
            diff = np.abs(rec_safe - clean_np)
            max_abs_err = max(max_abs_err, float(np.max(diff)) if diff.size else 0.0)
            sq_err_sum += float(np.sum(diff * diff))
            if apply_to_module:
                param.data.copy_(torch.from_numpy(rec).to(device=param.device, dtype=param.dtype))

        rmse = float(np.sqrt(sq_err_sum / float(max(1, self.n_params))))
        b_tot, ov_pct = self.footprint_bytes()
        return ShieldAuditReport(
            mode=self.mode,
            n_params=self.n_params,
            n_blocks=self.n_blocks,
            footprint_bytes=b_tot,
            overhead_vs_16bit_pct=ov_pct,
            hazard=hazard,
            rate=float(rate),
            max_abs_weight_err=round(max_abs_err, 6),
            rmse_weight_err=round(rmse, 6),
            nan_inf_count=nan_inf_cnt,
            tmr_exponent_flips_corrected=tmr_corr_total,
            msb4_single_bit_flips_corrected=msb_sec_total,
        )

    @torch.no_grad()
    def verify_deterministic_single_bit_recovery(self) -> ShieldAuditReport:
        """Deterministically flip 1 bit in EVERY TMR exponent block & EVERY 64-bit MSB4 word.

        Verifies 100% exact single-bit recovery of both shared block exponents (via 3-copy TMR)
        and top-4 mantissa MSBs (via Hsiao ``SECDED(72,64)``), returning zero residual error relative
        to the clean quantized representation.
        """
        if self.mode not in ("bfp16_tmr_msb4", "bfp16_tmr_full_secded"):
            raise ValueError("verify_deterministic_single_bit_recovery requires mode='bfp16_tmr_msb4' or 'bfp16_tmr_full_secded'.")
        max_abs_err = 0.0
        sq_err_sum = 0.0
        tmr_corr = 0
        sec_corr = 0

        for idx, _ in enumerate(self._params):
            q_orig, exp_u8_orig, n_orig, shape = self._encoded[idx]
            n_blk = exp_u8_orig.size
            # Clean quantized reference
            sc_clean = np.power(2.0, np.clip(exp_u8_orig.astype(np.int32) - 64, -20, 10)).astype(np.float32)
            ref = (_decode_sm16(q_orig) * np.repeat(sc_clean, self.block_size)[:n_orig]).reshape(shape)

            # Flip 1 bit in copy 0 of EVERY block exponent
            e0 = exp_u8_orig ^ np.uint8(1 << 3)
            voted = _tmr_vote_u8(e0, exp_u8_orig.copy(), exp_u8_orig.copy())
            tmr_corr += int(np.sum(voted == exp_u8_orig))
            sc_rec = np.power(2.0, np.clip(voted.astype(np.int32) - 64, -20, 10)).astype(np.float32)

            # Flip 1 bit in EVERY 64-bit MSB4 ECC word
            n_w = (n_orig + 15) // 16
            pad_m = n_w * 16 - n_orig
            nib = ((np.pad(q_orig, (0, pad_m)) if pad_m else q_orig) >> np.uint16(12)).astype(np.uint64).reshape(n_w, 16)
            shifts = (np.arange(16, dtype=np.uint64) * np.uint64(4))[None, :]
            msb_u64 = np.bitwise_or.reduce(nib << shifts, axis=1)
            flip_bits = (np.arange(n_w) % 64).astype(np.int64)
            err_lo = np.uint64(1) << flip_bits.astype(np.uint64)
            syn = _HSIAO_COLS[flip_bits]
            msb_u64, n_sec = _hsiao_decode_u64(msb_u64, err_lo, syn, ded_zero_clamp=False)
            sec_corr += n_sec
            nib_rec = ((msb_u64[:, None] >> shifts) & np.uint64(0xF)).astype(np.uint16).reshape(-1)[:n_orig]
            u16_rec = (nib_rec << np.uint16(12)) | (q_orig & np.uint16(0x0FFF))

            rec = (_decode_sm16(u16_rec) * np.repeat(sc_rec, self.block_size)[:n_orig]).reshape(shape)
            diff = np.abs(rec - ref)
            max_abs_err = max(max_abs_err, float(np.max(diff)) if diff.size else 0.0)
            sq_err_sum += float(np.sum(diff * diff))

        b_tot, ov_pct = self.footprint_bytes()
        return ShieldAuditReport(
            mode=self.mode,
            n_params=self.n_params,
            n_blocks=self.n_blocks,
            footprint_bytes=b_tot,
            overhead_vs_16bit_pct=ov_pct,
            hazard="deterministic",
            rate=1.0,
            max_abs_weight_err=round(max_abs_err, 8),
            rmse_weight_err=round(float(np.sqrt(sq_err_sum / float(max(1, self.n_params)))), 8),
            nan_inf_count=0,
            tmr_exponent_flips_corrected=tmr_corr,
            msb4_single_bit_flips_corrected=sec_corr,
        )
