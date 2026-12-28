"""Shared-Exponent BFP16-Int16 Bit-Exact Reversible Weight Baking Ledger (Part XVIII, Exp 80).

Stores an ``nn.Linear`` layer's weight matrix on a Block-256 shared-exponent signed ``int16``
mantissa lattice (with 3-copy Triple Modular Redundancy on each block's ``int8`` power-of-two
exponent and configurable additive headroom).

Algebraic Exactness & Deployment Boundary (TNN Monograph v8, Section 91 / Exp 80):
  - Because all weights within a 256-element block share a fixed power-of-two step size
    ``2^(exp2_b - 14)``, baking and un-baking patches operate over the finite Abelian group
    ``(Z / 2^16 Z)^n`` (with headroom verification preventing signed ``int16`` saturation).
  - Un-baking any subset or all stacked patches in **any arbitrary permutation** recovers the
    initial quantized ``int16`` mantissa buffer and dequantized ``float16`` weight tensor with
    **0.0000% bit corruption (exact SHA-256 match)**, whereas standard IEEE-754 ``float16``
    addition/subtraction (``W += dW`` / ``W -= dW``) suffers ~41.6% permanently drifted words
    from variable-exponent mantissa alignment rounding.
  - **Honest Fluency Boundary**: Always-on weight baking eliminates runtime Python hook latency
    (0.0 ms overhead, single standard GEMM), but without a runtime activation gate it shifts
    out-of-domain general-prose perplexity (Exp 80: ``+16.16`` WikiText-2 Delta-PPL across 10
    stacked patches vs. ``-0.0006`` for gated hooks). For multi-domain chat or open-domain prose
    preservation, use ``tnn_toolkit.rescue.ExactDeltaHook`` with dynamic ``HGv4`` gating instead.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn

from ._base import SerializableReport


def _sha256_bytes(buf: bytes) -> str:
    return hashlib.sha256(buf).hexdigest()


def tensor_fp16_sha256(t: torch.Tensor) -> str:
    """Compute the SHA-256 hex digest of a tensor's raw IEEE-754 ``float16`` bytes."""
    arr = t.detach().cpu().to(torch.float16).contiguous().numpy()
    return _sha256_bytes(arr.tobytes())


def array_int16_sha256(arr: np.ndarray) -> str:
    """Compute the SHA-256 hex digest of a contiguous ``int16`` NumPy buffer."""
    c_arr = np.ascontiguousarray(arr, dtype=np.int16)
    return _sha256_bytes(c_arr.tobytes())


@dataclass
class LedgerRollbackReport(SerializableReport):
    """Structured SHA-256 rollback verification report returned by ``verify_rollback_sha256``."""

    sha256_match: bool
    int16_sha256_match: bool
    fp16_sha256_match: bool
    int16_sha256_orig: str
    int16_sha256_current: str
    fp16_sha256_orig: str
    fp16_sha256_current: str
    corrupted_int16_words: int
    corrupted_fp16_words: int
    total_words: int
    corrupted_word_pct: float
    max_abs_diff: float
    active_patches: list[str]
    overflow_events: int
    max_abs_grid_peak: int


class BFP16LinearLedger(nn.Module):
    """Bit-exact SHA-256 reversible weight-baking ledger wrapping an ``nn.Linear`` layer.

    Note on Runtime Latency vs. Out-of-Domain Fluency:
        Baking patches directly into ``linear_layer.weight`` executes as a single native GEMM
        with zero hook overhead, making it ideal for single-domain specialist deployment and
        instant reversible patch auditing. However, because always-on baked weights lack a
        runtime activation gate, stacking many patches shifts general-prose perplexity; use
        ``tnn_toolkit.rescue.ExactDeltaHook`` when dynamic Do-No-Harm domain gating is required.

    Args:
        linear_layer: Target ``torch.nn.Linear`` module whose ``.weight`` is managed by this ledger.
        block_size: Number of weights sharing one TMR-protected ``int8`` power-of-two exponent.
        headroom_factor: Multiplicative scale headroom reserved for future additive patches
            (default ``2.0`` places base weights in ``[-16384, +16384]``, leaving ``+/-16383``
            integer headroom before ``int16`` saturation at ``+/-32767``).
        strict_headroom: If ``True``, ``bake_patch`` raises ``OverflowError`` if adding a patch
            would exceed signed ``int16`` bounds ``[-32767, +32767]``.
    """

    def __init__(
        self,
        linear_layer: nn.Linear,
        block_size: int = 256,
        headroom_factor: float = 2.0,
        strict_headroom: bool = True,
    ) -> None:
        super().__init__()
        if not isinstance(linear_layer, nn.Linear):
            raise TypeError(f"Expected nn.Linear, got {type(linear_layer).__name__}")
        if block_size <= 0:
            raise ValueError("block_size must be positive.")
        if headroom_factor < 1.0:
            raise ValueError("headroom_factor must be >= 1.0.")

        self.linear = linear_layer
        self.weight_shape = tuple(linear_layer.weight.shape)
        self.orig_dtype = linear_layer.weight.dtype
        self.block_size = int(block_size)
        self.headroom_factor = float(headroom_factor)
        self.strict_headroom = bool(strict_headroom)

        arr = linear_layer.weight.detach().cpu().float().numpy().reshape(-1)
        self.n_elem = int(arr.size)
        self.n_blocks = (self.n_elem + self.block_size - 1) // self.block_size
        self.pad = self.n_blocks * self.block_size - self.n_elem
        padded = np.pad(arr, (0, self.pad)) if self.pad else arr
        blocks = padded.reshape(self.n_blocks, self.block_size)

        max_abs = np.maximum(np.max(np.abs(blocks), axis=1), 1e-6)
        exp2 = np.clip(
            np.ceil(np.log2(max_abs * self.headroom_factor)).astype(np.int32),
            -20,
            10,
        ).astype(np.int8)
        # 3-copy Triple Modular Redundancy on shared block exponents
        self.exp2_tmr = np.stack([exp2, exp2, exp2], axis=-1)  # (n_blocks, 3)

        step = self._voted_step()
        base_limit = int(round(32767.0 / max(1.0, self.headroom_factor)))
        base_limit = max(1024, min(32767, base_limit))
        m0 = np.clip(np.rint(blocks / step).astype(np.int32), -base_limit, base_limit).astype(np.int16)

        self._m_orig = m0.copy()
        self._m_cur = m0.copy()
        self._patches: dict[str, np.ndarray] = {}
        self.overflow_events = 0
        self.max_abs_grid_peak = int(np.max(np.abs(self._m_cur.astype(np.int32))))

        self.int16_sha256_orig = array_int16_sha256(self._m_orig)
        self._sync_linear_weight()
        self._w_fp16_orig = self.dequantize_weight(dtype=torch.float16, device=torch.device("cpu"))
        self.fp16_sha256_orig = tensor_fp16_sha256(self._w_fp16_orig)

    @property
    def active_patches(self) -> list[str]:
        """Return currently baked patch IDs in insertion order."""
        return list(self._patches.keys())

    def _voted_step(self) -> np.ndarray:
        e0 = self.exp2_tmr[:, 0].astype(np.int16)
        e1 = self.exp2_tmr[:, 1].astype(np.int16)
        e2 = self.exp2_tmr[:, 2].astype(np.int16)
        voted = ((e0 & e1) | (e1 & e2) | (e0 & e2)).astype(np.int8)
        return np.power(2.0, voted.astype(np.float32) - 14.0)[:, None]

    def dequantize_weight(
        self,
        dtype: torch.dtype | None = None,
        device: torch.device | None = None,
    ) -> torch.Tensor:
        """Dequantize the current ``int16`` mantissa ledger into a floating-point weight tensor."""
        target_dtype = self.orig_dtype if dtype is None else dtype
        target_device = self.linear.weight.device if device is None else device
        step = self._voted_step()
        flat = (self._m_cur.astype(np.float32) * step).reshape(-1)[: self.n_elem]
        w = torch.from_numpy(flat.reshape(self.weight_shape))
        # Route via float16 lattice so FP16/FP32 views are deterministic functions of _m_cur
        w_fp16 = w.to(dtype=torch.float16)
        return w_fp16.to(device=target_device, dtype=target_dtype)

    @torch.no_grad()
    def _sync_linear_weight(self) -> None:
        w = self.dequantize_weight(dtype=self.orig_dtype, device=self.linear.weight.device)
        self.linear.weight.data.copy_(w)

    def quantize_delta(
        self,
        delta_w: torch.Tensor,
        nullspace_basis: torch.Tensor | None = None,
    ) -> np.ndarray:
        """Project optional protected nullspace directions and quantize ``delta_w`` to ``int16``.

        Args:
            delta_w: Weight update tensor of shape ``(out_features, in_features)``.
            nullspace_basis: Optional orthonormal protected input basis ``U_prot`` of shape
                ``(in_features, r)``. When provided, projects ``delta_w`` into ``null(U_prot^T)``
                via ``delta_w - (delta_w @ U_prot) @ U_prot^T``.

        Returns:
            Quantized ``int16`` delta array of shape ``(n_blocks, block_size)``.
        """
        if tuple(delta_w.shape) != self.weight_shape:
            raise ValueError(f"Expected delta_w shape {self.weight_shape}, got {tuple(delta_w.shape)}")
        dw = delta_w.detach().float()
        if nullspace_basis is not None and nullspace_basis.numel() > 0:
            u = nullspace_basis.detach().to(device=dw.device, dtype=torch.float32)
            if u.ndim != 2 or u.shape[0] != self.weight_shape[1]:
                raise ValueError(
                    f"Expected nullspace_basis shape ({self.weight_shape[1]}, r), got {tuple(u.shape)}"
                )
            # Re-orthonormalize via QR if basis is not already strictly orthonormal
            q_u, _ = torch.linalg.qr(u, mode="reduced")
            dw = dw - torch.matmul(torch.matmul(dw, q_u), q_u.T)

        arr = dw.cpu().numpy().reshape(-1)
        padded = np.pad(arr, (0, self.pad)) if self.pad else arr
        blocks = padded.reshape(self.n_blocks, self.block_size)
        step = self._voted_step()
        dm_i32 = np.rint(blocks / step).astype(np.int32)
        if self.strict_headroom and np.any(np.abs(dm_i32) > 32767):
            peak = int(np.max(np.abs(dm_i32)))
            raise OverflowError(
                f"Patch delta exceeds int16 block lattice range (peak={peak} > 32767); increase headroom_factor."
            )
        return np.clip(dm_i32, -32767, 32767).astype(np.int16)

    @torch.no_grad()
    def bake_patch(
        self,
        patch_id: str,
        delta_w: torch.Tensor,
        nullspace_basis: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        """Bake a named weight patch directly into the shared-exponent ``int16`` ledger.

        Args:
            patch_id: Unique string identifier for this patch.
            delta_w: Dense weight update of shape ``(out_features, in_features)``.
            nullspace_basis: Optional protected input basis ``(in_features, r)`` for interference-free
                nullspace projection.

        Returns:
            Metadata dictionary summarizing quantized patch norm and peak integer lattice usage.
        """
        if patch_id in self._patches:
            raise ValueError(f"Patch {patch_id!r} is already baked. Un-bake it before re-baking.")

        dm_i16 = self.quantize_delta(delta_w, nullspace_basis=nullspace_basis)
        sum_i32 = self._m_cur.astype(np.int32) + dm_i16.astype(np.int32)
        n_over = int(np.sum(np.abs(sum_i32) > 32767))
        if n_over > 0:
            if self.strict_headroom:
                peak = int(np.max(np.abs(sum_i32)))
                raise OverflowError(
                    f"Baking patch {patch_id!r} overflows signed int16 headroom ({n_over} elements, peak={peak} > 32767)."
                )
            self.overflow_events += n_over

        # Exact Abelian group addition in (Z / 2^16 Z)
        self._m_cur = (
            (self._m_cur.view(np.uint16).astype(np.uint32) + dm_i16.view(np.uint16).astype(np.uint32)) & 0xFFFF
        ).astype(np.uint16).view(np.int16)
        self._patches[patch_id] = dm_i16
        self.max_abs_grid_peak = max(self.max_abs_grid_peak, int(np.max(np.abs(self._m_cur.astype(np.int32)))))
        self._sync_linear_weight()
        return {
            "patch_id": patch_id,
            "nonzero_int16_entries": int(np.sum(dm_i16 != 0)),
            "max_abs_grid_peak": self.max_abs_grid_peak,
            "active_patch_count": len(self._patches),
        }

    @torch.no_grad()
    def unbake_patch(self, patch_id: str) -> None:
        """Subtract a previously baked patch in any arbitrary order (permutation-invariant).

        Args:
            patch_id: Identifier of a currently active patch.
        """
        if patch_id not in self._patches:
            raise KeyError(f"Patch {patch_id!r} is not currently baked.")
        dm_i16 = self._patches.pop(patch_id)
        self._m_cur = (
            (self._m_cur.view(np.uint16).astype(np.uint32) - dm_i16.view(np.uint16).astype(np.uint32)) & 0xFFFF
        ).astype(np.uint16).view(np.int16)
        self._sync_linear_weight()

    def verify_rollback_sha256(self) -> LedgerRollbackReport:
        """Verify bit-exact SHA-256 identity against the initial quantized weight ledger.

        Returns:
            ``LedgerRollbackReport`` with both ``int16`` and ``float16`` SHA-256 digests and
            corrupted-word counts (``0`` when all patches have been un-baked in any order).
        """
        sha_i16_cur = array_int16_sha256(self._m_cur)
        w_fp16_cur = self.dequantize_weight(dtype=torch.float16, device=torch.device("cpu"))
        sha_fp16_cur = tensor_fp16_sha256(w_fp16_cur)

        i16_diff = int(np.sum(self._m_cur != self._m_orig))
        cur_u16 = w_fp16_cur.numpy().view(np.uint16)
        orig_u16 = self._w_fp16_orig.numpy().view(np.uint16)
        fp16_diff = int(np.sum(cur_u16 != orig_u16))
        max_abs = float(np.max(np.abs(w_fp16_cur.float().numpy() - self._w_fp16_orig.float().numpy())))

        i16_ok = bool(sha_i16_cur == self.int16_sha256_orig and i16_diff == 0)
        fp16_ok = bool(sha_fp16_cur == self.fp16_sha256_orig and fp16_diff == 0)
        return LedgerRollbackReport(
            sha256_match=bool(i16_ok and fp16_ok),
            int16_sha256_match=i16_ok,
            fp16_sha256_match=fp16_ok,
            int16_sha256_orig=self.int16_sha256_orig,
            int16_sha256_current=sha_i16_cur,
            fp16_sha256_orig=self.fp16_sha256_orig,
            fp16_sha256_current=sha_fp16_cur,
            corrupted_int16_words=i16_diff,
            corrupted_fp16_words=fp16_diff,
            total_words=int(self.n_elem),
            corrupted_word_pct=round(100.0 * fp16_diff / float(max(1, self.n_elem)), 6),
            max_abs_diff=max_abs,
            active_patches=self.active_patches,
            overflow_events=int(self.overflow_events),
            max_abs_grid_peak=int(self.max_abs_grid_peak),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Execute the wrapped ``nn.Linear`` forward pass (zero runtime hook overhead)."""
        return self.linear(x)


def measure_naive_fp16_merge_drift(
    base_weight: torch.Tensor,
    deltas: Sequence[torch.Tensor],
    unbake_order: Sequence[int] | None = None,
) -> dict[str, Any]:
    """Contrast standard IEEE-754 ``float16`` merge/unmerge rounding drift against ``BFP16LinearLedger``.

    Applies ``w = (w + dw.half()).half()`` sequentially in ``float16`` and then subtracts each
    ``dw.half()`` in ``unbake_order``, returning the resulting bit-corruption statistics.

    Args:
        base_weight: Initial weight tensor.
        deltas: Sequence of patch tensors matching ``base_weight.shape``.
        unbake_order: Optional permutation of ``range(len(deltas))``.

    Returns:
        Dictionary with ``sha256_match``, ``corrupted_words``, ``corrupted_word_pct``, and ``max_abs_diff``.
    """
    w0 = base_weight.detach().cpu().to(torch.float16).clone()
    sha0 = tensor_fp16_sha256(w0)
    w = w0.clone()
    fp16_deltas = [d.detach().cpu().to(torch.float16) for d in deltas]
    for dw in fp16_deltas:
        w = (w + dw).to(torch.float16)
    order = list(reversed(range(len(fp16_deltas)))) if unbake_order is None else list(unbake_order)
    for idx in order:
        w = (w - fp16_deltas[idx]).to(torch.float16)

    sha1 = tensor_fp16_sha256(w)
    u0 = w0.numpy().view(np.uint16)
    u1 = w.numpy().view(np.uint16)
    n_diff = int(np.sum(u0 != u1))
    return {
        "sha256_match": bool(sha0 == sha1),
        "corrupted_words": n_diff,
        "total_words": int(u0.size),
        "corrupted_word_pct": round(100.0 * n_diff / float(max(1, u0.size)), 6),
        "max_abs_diff": float(np.max(np.abs(w.float().numpy() - w0.float().numpy()))),
    }
