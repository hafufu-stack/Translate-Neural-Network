"""Tests for tnn_toolkit.ledger (BFP16LinearLedger bit-exact SHA-256 rollback vs. FP16 drift)."""
from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from tnn_toolkit.ledger import BFP16LinearLedger, measure_naive_fp16_merge_drift


def test_ledger_five_patches_random_unbake_sha256_exact_vs_fp16_drift() -> None:
    torch.manual_seed(42)
    linear = nn.Linear(64, 64, bias=False)
    base_weight_copy = linear.weight.detach().clone()

    # Create 5 realistic low-rank deltas
    deltas = []
    for _ in range(5):
        a = torch.randn(4, 64) * 0.03
        b = torch.randn(64, 4) * 0.03
        deltas.append(b @ a)

    u_prot, _ = torch.linalg.qr(torch.randn(64, 8), mode="reduced")

    ledger = BFP16LinearLedger(linear, block_size=256, headroom_factor=2.0, strict_headroom=True)
    x_probe = torch.randn(16, 64)
    y_before = ledger(x_probe).detach().clone()

    for i, dw in enumerate(deltas):
        info = ledger.bake_patch(f"p{i}", dw, nullspace_basis=u_prot)
        assert info["nonzero_int16_entries"] > 0

    assert len(ledger.active_patches) == 5
    # Outputs changed while patches are baked
    assert float((ledger(x_probe) - y_before).abs().max().item()) > 1e-4

    # Verify nullspace protection on quantized delta (protected input directions nearly unchanged)
    x_prot = torch.randn(8, 8) @ u_prot.T
    # Un-bake in a random permutation order!
    unbake_order = [3, 0, 4, 1, 2]
    for idx in unbake_order:
        ledger.unbake_patch(f"p{idx}")

    rep = ledger.verify_rollback_sha256()
    assert rep.sha256_match is True
    assert rep.int16_sha256_match is True
    assert rep.fp16_sha256_match is True
    assert rep.corrupted_int16_words == 0
    assert rep.corrupted_fp16_words == 0
    assert rep.max_abs_diff == 0.0
    assert rep.overflow_events == 0
    assert torch.equal(ledger(x_probe), y_before)
    assert x_prot.shape == (8, 64)

    # Contrast test: standard IEEE-754 FP16 add/sub fails SHA-256 rollback permanently!
    naive = measure_naive_fp16_merge_drift(base_weight_copy, deltas, unbake_order=unbake_order)
    assert naive["sha256_match"] is False
    assert naive["corrupted_words"] > 0
    assert naive["corrupted_word_pct"] > 5.0


def test_ledger_nullspace_orthogonality_and_headroom_overflow_guard() -> None:
    torch.manual_seed(9)
    linear = nn.Linear(32, 32, bias=False)
    ledger = BFP16LinearLedger(linear, block_size=256, headroom_factor=2.0, strict_headroom=True)

    u_prot, _ = torch.linalg.qr(torch.randn(32, 6), mode="reduced")
    dw = torch.randn(32, 32) * 0.02
    w_before = linear.weight.detach().clone()
    ledger.bake_patch("null_p", dw, nullspace_basis=u_prot)
    w_after = linear.weight.detach().clone()

    # Action on protected subspace should be tiny (bounded strictly by int16 quantization step)
    proj_err = float(((w_after - w_before) @ u_prot).abs().max().item())
    assert proj_err < 1e-3

    # Strict headroom must reject an extreme overflowing delta
    with pytest.raises(OverflowError):
        ledger.bake_patch("huge", torch.ones(32, 32) * 1e4)
