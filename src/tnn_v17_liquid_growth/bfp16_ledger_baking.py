"""
Experiment 80 Core (`src/tnn_v17_liquid_growth/bfp16_ledger_baking.py`):
Direct Zero-Sidecar Base-Weight Baking & Bit-Exact SHA-256 Reversible BFP16 Integer Ledger:
  - Compares 4 baking/un-baking protocols across 1 -> 10 sequentially stacked low-rank patches
    injected directly into a target MLP projection matrix `W_0` (e.g., `down_proj` / `c_proj`):
      B1_Dynamic_Sidecar_Ref              (unbaked dynamic forward hook reference)
      B2_Standard_FP16_LoRA_Merge         (IEEE-754 FP16 merge `W += dW` / unmerge `W -= dW`:
                                           exhibits cross-patch interference + permanent FP16 rounding drift!)
      B3_Nullspace_FP16_Bake              (Nullspace-orthogonalized `dW = B (A P_null)` in FP16:
                                           isolates interference reduction vs FP16 bit-drift!)
      B4_Nullspace_BFP16_Int16_Ledger_Bake (PROPOSED: Block-256 shared-exponent BFP16-TMR int16 mantissa
                                            ledger with headroom + exact modular/signed int16 delta baking:
                                            zero sidecar at inference, minimal interference, AND 100.000%
                                            BIT-EXACT SHA-256 ROLLBACK in ANY un-bake permutation!)
"""
import hashlib
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def tensor_sha256_fp16(w: torch.Tensor) -> str:
    """Exact SHA-256 digest of the raw IEEE-754 FP16 byte buffer of a weight tensor."""
    arr = w.detach().cpu().to(torch.float16).contiguous().numpy()
    return hashlib.sha256(arr.tobytes()).hexdigest()


def tensor_sha256_int16(m: np.ndarray) -> str:
    """Exact SHA-256 digest of the raw int16 mantissa ledger buffer."""
    arr = np.ascontiguousarray(m, dtype=np.int16)
    return hashlib.sha256(arr.tobytes()).hexdigest()


def fp16_bit_diff_stats(w_cur: torch.Tensor, w_orig: torch.Tensor) -> Dict[str, Any]:
    """Measures exact word-level FP16 bit corruption rate, max_abs_diff, and SHA-256 match."""
    a = w_cur.detach().cpu().to(torch.float16).contiguous().numpy()
    b = w_orig.detach().cpu().to(torch.float16).contiguous().numpy()
    a_u16 = a.view(np.uint16)
    b_u16 = b.view(np.uint16)
    n_diff = int(np.sum(a_u16 != b_u16))
    pct_diff = 100.0 * n_diff / float(max(1, a_u16.size))
    max_abs = float(np.max(np.abs(a.astype(np.float32) - b.astype(np.float32))))
    sha_a = hashlib.sha256(a.tobytes()).hexdigest()
    sha_b = hashlib.sha256(b.tobytes()).hexdigest()
    return {
        "corrupted_words": n_diff,
        "total_words": int(a_u16.size),
        "corrupted_word_pct": round(pct_diff, 6),
        "max_abs_diff": max_abs,
        "sha256_match": bool(sha_a == sha_b),
        "sha256_orig": sha_b[:16],
        "sha256_after": sha_a[:16],
    }


class BFP16Int16WeightLedger:
    """
    Block-256 Shared-Exponent BFP16-TMR `int16` Mantissa Weight Ledger (with 1-bit additive headroom!):
      - Encodes base weight `W_0` into:
          * `exp2_tmr`: int8[n_blocks, 3] (3-copy TMR shared power-of-two block exponents!)
          * `mantissa_i16`: int16[n_blocks, 256] (exact signed 16-bit integer lattice!)
        leaving 2x headroom (`scale_b = 2^(ceil(log2(max(|W_b|) * 2.0)) - 14)`) so 10 stacked patches
        never overflow `int16` during forward execution AND even under arbitrary permutation un-baking,
        exact modular `int16` group arithmetic (`(M + dM) mod 2^16`) guarantees MATHEMATICALLY BIT-EXACT
        SHA-256 recovery of BOTH the int16 ledger AND the dequantized FP16 base weight tensor!
    """

    def __init__(self, w_orig: torch.Tensor, block_size: int = 256):
        self.shape = tuple(w_orig.shape)
        self.block_size = int(block_size)
        arr = w_orig.detach().cpu().float().numpy().reshape(-1)
        self.n_elem = int(arr.size)
        self.n_blocks = (self.n_elem + self.block_size - 1) // self.block_size
        self.pad = self.n_blocks * self.block_size - self.n_elem
        ap = np.pad(arr, (0, self.pad)) if self.pad else arr
        blk = ap.reshape(self.n_blocks, self.block_size)

        # Shared power-of-two exponent with 2x additive headroom for 10 stacked patches!
        mx = np.maximum(np.max(np.abs(blk), axis=1), 1e-6)
        exp2 = np.clip(np.ceil(np.log2(mx * 2.0)).astype(np.int32), -14, 6).astype(np.int8)
        # 3-copy TMR exponent storage (consistent with Exp 63/66 BFP16-TMR hardware!)
        self.exp2_tmr = np.stack([exp2, exp2, exp2], axis=-1)  # (n_blocks, 3) int8
        # Uniform integer step per block: step_b = 2^(exp2 - 14) -> base weights lie in [-8192, +8192]
        self.step = np.power(2.0, exp2.astype(np.float32) - 14.0)[:, None]  # (n_blocks, 1)

        m0 = np.rint(blk / self.step).astype(np.int32)
        m0 = np.clip(m0, -16384, 16384).astype(np.int16)
        self.m_orig = m0.copy()
        self.m_cur = m0.copy()
        self.sha256_m_orig = tensor_sha256_int16(self.m_orig)
        self.w_deq_orig_fp16 = self.dequantize_fp16(torch.device("cpu"))
        self.sha256_w_orig = tensor_sha256_fp16(self.w_deq_orig_fp16)
        self.max_abs_grid_peak = int(np.max(np.abs(self.m_cur)))
        self.overflow_events = 0

    def _vote_step(self) -> np.ndarray:
        # Exact 3-copy bitwise majority vote on TMR exponents
        e0 = self.exp2_tmr[:, 0].astype(np.int16)
        e1 = self.exp2_tmr[:, 1].astype(np.int16)
        e2 = self.exp2_tmr[:, 2].astype(np.int16)
        voted = ((e0 & e1) | (e1 & e2) | (e0 & e2)).astype(np.int8)
        return np.power(2.0, voted.astype(np.float32) - 14.0)[:, None]

    def quantize_delta(self, dW: torch.Tensor) -> np.ndarray:
        """Quantizes a patch delta `dW` onto the exact block integer lattice (returns int16[n_blocks, B])."""
        arr = dW.detach().cpu().float().numpy().reshape(-1)
        ap = np.pad(arr, (0, self.pad)) if self.pad else arr
        blk = ap.reshape(self.n_blocks, self.block_size)
        step = self._vote_step()
        dm = np.rint(blk / step).astype(np.int32)
        dm = np.clip(dm, -16384, 16384).astype(np.int16)
        return dm

    def bake_delta(self, dm_i16: np.ndarray) -> None:
        # Track saturation safety while performing exact invertible modular int16 group addition!
        s32 = self.m_cur.astype(np.int32) + dm_i16.astype(np.int32)
        if np.any(np.abs(s32) > 32767):
            self.overflow_events += int(np.sum(np.abs(s32) > 32767))
        self.m_cur = ((self.m_cur.view(np.uint16).astype(np.uint32) + dm_i16.view(np.uint16).astype(np.uint32)) & 0xFFFF).astype(np.uint16).view(np.int16)
        self.max_abs_grid_peak = max(self.max_abs_grid_peak, int(np.max(np.abs(self.m_cur.astype(np.int32)))))

    def unbake_delta(self, dm_i16: np.ndarray) -> None:
        # Exact group inverse in Z / 2^16 Z -> 100% bit-exact regardless of un-bake permutation!
        self.m_cur = ((self.m_cur.view(np.uint16).astype(np.uint32) - dm_i16.view(np.uint16).astype(np.uint32)) & 0xFFFF).astype(np.uint16).view(np.int16)

    def dequantize_fp16(self, device: torch.device) -> torch.Tensor:
        step = self._vote_step()
        rec = (self.m_cur.astype(np.float32) * step).reshape(-1)[: self.n_elem].reshape(self.shape)
        return torch.from_numpy(rec).to(device=device, dtype=torch.float16)

    def audit_rollback(self) -> Dict[str, Any]:
        m_diff = int(np.sum(self.m_cur != self.m_orig))
        sha_m_cur = tensor_sha256_int16(self.m_cur)
        w_cur = self.dequantize_fp16(torch.device("cpu"))
        w_stats = fp16_bit_diff_stats(w_cur, self.w_deq_orig_fp16)
        return {
            "ledger_corrupted_words": m_diff,
            "ledger_sha256_match": bool(sha_m_cur == self.sha256_m_orig),
            "corrupted_words": w_stats["corrupted_words"],
            "total_words": w_stats["total_words"],
            "corrupted_word_pct": w_stats["corrupted_word_pct"],
            "max_abs_diff": w_stats["max_abs_diff"],
            "sha256_match": bool(w_stats["sha256_match"] and (sha_m_cur == self.sha256_m_orig)),
            "overflow_events": int(self.overflow_events),
            "max_abs_grid_peak": int(self.max_abs_grid_peak),
        }


class NullspaceMLPDeltaPatch(nn.Module):
    """
    Low-rank MLP `down_proj` patch `dW = B @ (A @ P_null)` (for `is_conv1d=False`, weight `[d_out, d_in]`)
    or `dW = (P_null @ A^T) @ B^T` (for `is_conv1d=True`, weight `[d_in, d_out]`).
    Used for B1 (dynamic hook), B2 (unprojected FP16 merge), B3 (nullspace FP16 bake), and B4 (BFP16 ledger)!
    """

    def __init__(self, d_in: int, d_out: int, rank: int = 8, is_conv1d: bool = False):
        super().__init__()
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.is_conv1d = is_conv1d
        self.A = nn.Parameter(torch.randn(rank, d_in) * 0.015)
        self.B = nn.Parameter(torch.zeros(d_out, rank))

    def effective_delta_weight(self, U_prot: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Returns exact dense delta weight matching the target module's `.weight` shape:
          - Linear (`is_conv1d=False`): `(d_out, d_in)` so `x @ dW.T`
          - GPT2 Conv1D (`is_conv1d=True`): `(d_in, d_out)` so `x @ dW`
        When `U_prot` `[d_in, r_p]` is provided, projects rows of `A` strictly into `null(U_prot^T)`:
          `A_eff = A - (A @ U_prot) @ U_prot^T` -> `dW @ U_prot == 0` identically!
        """
        A_eff = self.A
        if U_prot is not None and U_prot.numel() > 0:
            A_eff = A_eff - torch.matmul(torch.matmul(A_eff, U_prot), U_prot.T)
        dW_oi = torch.matmul(self.B, A_eff)  # (d_out, d_in)
        return dW_oi.T if self.is_conv1d else dW_oi

    def forward_delta(self, x_in: torch.Tensor, U_prot: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Fast low-rank dynamic hook computation `x_in @ dW^T` (for B1 dynamic sidecar & training)."""
        xf = x_in.float()
        if U_prot is not None and U_prot.numel() > 0:
            xf = xf - torch.matmul(torch.matmul(xf, U_prot), U_prot.T)
        return torch.matmul(torch.matmul(xf, self.A.T), self.B.T)
