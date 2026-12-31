"""Tests for tnn_toolkit.shield (HGv4 Gate-2 & Exp 86C guard, BFP16-TMR+MSB4) and CLI."""
from __future__ import annotations

import json
import subprocess
import sys

import pytest
import torch
import torch.nn as nn

import tnn_toolkit
from tnn_toolkit.sanity import check_zero_intervention_identity
from tnn_toolkit.shield import BFP16MemoryShield, LiquidRepairGuard


def _make_correlated_traces(
    proj: torch.Tensor,
    n_seq: int = 80,
    t_len: int = 12,
    seed: int = 0,
) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    lat = torch.randn(n_seq, t_len, proj.shape[0], generator=g)
    return lat @ proj + 0.03 * torch.randn(n_seq, t_len, proj.shape[1], generator=g)


def test_hgv4_gate2_intact_identity_exp86c_guard_and_stealth_repair() -> None:
    g_proj = torch.Generator().manual_seed(99)
    proj = torch.randn(4, 16, generator=g_proj) * 0.7
    clean_val = _make_correlated_traces(proj, n_seq=80, t_len=12, seed=1)
    clean_test = _make_correlated_traces(proj, n_seq=20, t_len=12, seed=2)

    guard = LiquidRepairGuard(n_units=16)
    cal = guard.fit(clean_val)
    assert cal["tau_trip"] >= 0.05

    # Gate 2: intact clean traces pass through without modification (max_abs_diff == 0.0)
    g2 = check_zero_intervention_identity(
        lambda: clean_test,
        lambda: guard.repair(clean_test),
        atol=1e-5,
        raise_on_fail=True,
    )
    assert g2.passed

    # Stateful step() over clean sequence must also preserve exact intact outputs (zero Exp 86C bug)
    guard.reset_state()
    step_outs = [guard.step(clean_test[:, t, :]) for t in range(clean_test.shape[1])]
    stacked = torch.stack(step_outs, dim=1)
    assert float((stacked - clean_test).abs().max().item()) == 0.0

    # Exp 86C regression guard: pre-shifted history[:, 0] == h_t MUST raise RuntimeError!
    bad_hist = torch.zeros(clean_test.shape[0], 4, 16)
    bad_hist[:, 0, :] = clean_test[:, 1, :].clone()
    with pytest.raises(RuntimeError, match="Exp 86C"):
        guard.step_with_history(clean_test[:, 1, :], bad_hist, step_idx=1, check_history_order=True)

    # In-range stealth corruption (sign flip on 4 of 16 correlated units, staying inside [q_lo, q_hi])
    corrupted = clean_test.clone()
    corrupted[:, :, :4] = -corrupted[:, :, :4]
    repaired, rep = guard.repair(corrupted, return_report=True)
    mse_before = float((corrupted - clean_test).pow(2).mean().item())
    mse_after = float((repaired - clean_test).pow(2).mean().item())
    assert rep.gate_triggered is True
    assert mse_after < mse_before


def test_bfp16_memory_shield_single_bit_and_burst_recovery() -> None:
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32))
    orig_w0 = model[0].weight.detach().clone()

    shield = BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")
    n_bytes, ov_pct = shield.footprint_bytes()
    assert n_bytes > 0
    # +3.71% overhead over 16-bit (far smaller than +12.5% BF16-SECDED)
    assert 3.0 < ov_pct < 5.0

    # Deterministic 1-bit flip in EVERY TMR block exponent and EVERY 64-bit MSB4 ECC word -> 0.0 error!
    det = shield.verify_deterministic_single_bit_recovery()
    assert det.max_abs_weight_err == 0.0
    assert det.nan_inf_count == 0
    assert det.tmr_exponent_flips_corrected == shield.n_blocks
    assert det.msb4_single_bit_flips_corrected > 0

    # Spatial burst MCU-4: 0 NaN/Inf explosions and strictly bounded error
    mcu = shield.inject_bit_flips(hazard="mcu4", rate=2e-3, seed=7, apply_to_module=True)
    assert mcu.nan_inf_count == 0
    assert mcu.max_abs_weight_err < 2.0

    # Restore recovers exact original weights bit-for-bit
    shield.restore()
    assert torch.equal(model[0].weight, orig_w0)


def test_manifest_and_cli_info_json() -> None:
    spec = tnn_toolkit.manifest()
    assert spec["package"] == "tnn-toolkit"
    assert spec["import_name"] == "tnn_toolkit"
    assert set(spec["modules"].keys()) == {
        "tnn_toolkit.sanity",
        "tnn_toolkit.geonet",
        "tnn_toolkit.ledger",
        "tnn_toolkit.rescue",
        "tnn_toolkit.shield",
    }
    assert "spatial_coordinate_three_boundary_law" in spec

    proc = subprocess.run(
        [sys.executable, "-m", "tnn_toolkit", "info", "--json"],
        capture_output=True,
        text=True,
        check=True,
    )
    cli_json = json.loads(proc.stdout)
    assert cli_json["version"] == tnn_toolkit.__version__
    assert cli_json["modules"].keys() == spec["modules"].keys()
    assert tnn_toolkit.__version__ == "0.9.0"
    assert spec["monograph_doi"] == "https://doi.org/10.5281/zenodo.25128516"
