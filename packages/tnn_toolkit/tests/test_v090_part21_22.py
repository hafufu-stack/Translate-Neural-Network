"""Deterministic CPU unit tests for tnn-toolkit v0.9.0 (Part XXI-XXII, Exp 96B & 109-112)."""
from __future__ import annotations

import json

import pytest
import torch
import torch.nn as nn

from tnn_toolkit.geonet import (
    BlueprintFreeCMAESHealer,
    CoarseToFineSchedule,
    GeoNet,
    Int4CoordCartridge,
    SE3Int8Cartridge,
    SpatialBottleneckEraser,
    pairwise_sqdist,
    rodrigues_so3,
    symmetric_rbf_nhsic,
)
from tnn_toolkit.sanity import (
    DEFAULT_ZERO_PRIOR_DISCLOSURE,
    PlacedPriorLedger,
    check_perturbation_symmetry,
    check_storage_prior_symmetry,
    evaluate_preregistered_criterion,
)


def test_gate4_perturbation_symmetry_pass_and_fail() -> None:
    fair_spec = {
        "Embodied_GeoNet": {"has_task_observation": True, "perturbed_target": "shared_physical_state"},
        "Body_Dense_XYZ": {"has_task_observation": True, "perturbed_target": "shared_physical_state"},
    }
    rep_ok = check_perturbation_symmetry(fair_spec, raise_on_fail=True)
    assert rep_ok.passed is True
    assert rep_ok.violations == []
    assert json.loads(rep_ok.to_json())["passed"] is True

    # Auxiliary-bus fault or missing posture observation must fail Gate 4
    asym_spec = {
        "Embodied_GeoNet": {"has_task_observation": True, "perturbed_target": "auxiliary_bus"},
        "Unlinked_Control": {"has_task_observation": False, "perturbed_target": "none"},
    }
    rep_bad = check_perturbation_symmetry(asym_spec, raise_on_fail=False)
    assert rep_bad.passed is False
    assert len(rep_bad.violations) >= 2
    with pytest.raises(AssertionError, match="Gate 4"):
        check_perturbation_symmetry(asym_spec, raise_on_fail=True)


def test_gate5_placed_prior_ledger_forbids_bare_0b_prior() -> None:
    with pytest.raises(ValueError, match="Bare '0 B prior'"):
        PlacedPriorLedger(method_name="BadLabel", inductive_bias="0 B prior")

    geo_se3 = PlacedPriorLedger.from_counts(
        method_name="GeoLoRA_SE3_Int8",
        n_cartridge_floats=6,
        quantized_bytes=10,
        n_placed_coords_3d=16,
    )
    route_lora = PlacedPriorLedger.from_counts(
        method_name="RouteLoRA_r1_Int8",
        n_cartridge_floats=28,
        quantized_bytes=32,
        n_placed_coords_3d=16,
    )
    assert geo_se3.placed_prior_bytes == 192  # 16 * 12 B
    assert geo_se3.bytes_per_task_fp16 == 12
    assert geo_se3.bytes_per_task_fp32 == 24

    rep_ok = check_storage_prior_symmetry({"geo": geo_se3, "route": route_lora}, raise_on_fail=True)
    assert rep_ok.passed is True

    # Overwrite-only baseline against per-task cartridge fails Gate 5
    overwrite_bad = {
        "geo": geo_se3,
        "seq_overwrite": {
            "allows_per_task_cartridge": False,
            "task_id_mode": "task_id_free",
            "bytes_per_task_fp16": 0,
            "bytes_per_task_fp32": 0,
            "placed_prior_bytes": 192,
        },
    }
    rep_bad = check_storage_prior_symmetry(overwrite_bad, raise_on_fail=False)
    assert rep_bad.passed is False
    assert len(rep_bad.violations) >= 2


def test_gate5_zero_placed_prior_default_disclosure() -> None:
    entry = PlacedPriorLedger.from_counts("GeoNet_SelfSep", n_cartridge_floats=0, n_placed_coords_3d=0)
    assert entry.placed_prior_bytes == 0
    assert entry.inductive_bias == DEFAULT_ZERO_PRIOR_DISCLOSURE


def test_evaluate_preregistered_criterion_pass_and_fail() -> None:
    scores_pass = [0.99, 0.98, 1.00, 0.96, 0.97, 0.95, 0.99, 1.00, 0.82, 0.97]
    rep = evaluate_preregistered_criterion(
        scores_pass, threshold=0.95, min_pass_count=8, criterion_name="Exp109B_C2"
    )
    assert rep.passed is True
    assert rep.n_passed == 9
    assert rep.n_seeds == 10

    scores_fail = [0.70, 0.66, 0.68, 0.52, 0.55, 0.49, 0.61, 0.58, 0.60, 0.51]
    rep_f = evaluate_preregistered_criterion(
        scores_fail, threshold=0.65, min_pass_count=8, criterion_name="Exp109A_C1"
    )
    assert rep_f.passed is False
    assert rep_f.n_passed == 3

    # Lower-is-better adversarial leakage criterion
    leak_scores = [0.26, 0.28, 0.25, 0.29, 0.27, 0.30, 0.24, 0.28, 0.35, 0.27]
    rep_low = evaluate_preregistered_criterion(
        leak_scores, threshold=0.31, min_pass_count=8, higher_is_better=False, criterion_name="LeakCap"
    )
    assert rep_low.passed is True
    assert rep_low.n_passed == 9


def test_coarse_to_fine_schedule_transitions() -> None:
    sched = CoarseToFineSchedule(
        sigma_start=2.0,
        sigma_end=0.6,
        anneal_fraction=0.70,
        tau_start=1.8,
        tau_end=0.05,
        soft_phase_fraction=0.60,
        mode="geometric",
    )
    assert sched.sigma_at(0, 1000) == pytest.approx(2.0)
    assert sched.sigma_at(700, 1000) == pytest.approx(0.6)
    assert sched.sigma_at(1000, 1000) == pytest.approx(0.6)
    assert 0.6 < sched.sigma_at(350, 1000) < 2.0
    assert sched.plug_mode_at(100, 1000, eval_mode=False) == "soft"
    assert sched.plug_mode_at(650, 1000, eval_mode=False) == "det_st"
    assert sched.plug_mode_at(100, 1000, eval_mode=True) == "hard"


def test_rodrigues_so3_orthogonality_and_zero_limit_grad() -> None:
    for vec in ([0.0, 0.0, 0.0], [1e-7, -2e-7, 1.5e-7], [0.7, -1.1, 0.4]):
        w = torch.tensor(vec, dtype=torch.float32, requires_grad=True)
        rot = rodrigues_so3(w)
        eye = torch.eye(3)
        assert torch.allclose(rot.T @ rot, eye, atol=1e-5)
        assert float(torch.linalg.det(rot).item()) == pytest.approx(1.0, abs=1e-5)
        loss = (rot * torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)).sum()
        loss.backward()
        assert w.grad is not None and bool(torch.isfinite(w.grad).all().item())


def test_se3_int8_cartridge_exact_10_bytes_and_distance_invariance() -> None:
    torch.manual_seed(110)
    host = GeoNet(n_elements=12, d_hidden=8, t_steps=2, n_inputs=2, n_outputs=1, vocab_size=5)
    cart = SE3Int8Cartridge.from_pose(
        translation=[1.25, -0.80, 0.45],
        axis_angle=[0.35, -0.60, 0.90],
        module=host,
    )
    raw = cart.to_bytes()
    assert cart.n_bytes == 10
    assert len(raw) == 10

    reloaded = SE3Int8Cartridge.from_bytes(raw, reference_weight_sha256=cart.reference_weight_sha256)
    assert reloaded.verify_zero_weight_drift(host) is True

    # Rigid SE(3) docking preserves all internal pairwise squared distances (Exp 96C / 110)
    p_dock, q_dock = reloaded.apply_pair(host.pos.detach(), host.qout.detach())
    d_orig = pairwise_sqdist(host.pos.detach(), host.pos.detach())
    d_dock = pairwise_sqdist(p_dock, p_dock)
    assert torch.allclose(d_orig, d_dock, atol=1e-5)
    assert q_dock.shape == host.qout.shape

    # Perturbing a neural weight must flip verify_zero_weight_drift to False
    with torch.no_grad():
        host.msg.weight[0, 0] += 1e-3
    assert reloaded.verify_zero_weight_drift(host) is False


def test_se3_int8_cartridge_fit_rigid_dock_zero_weight_drift() -> None:
    torch.manual_seed(1102)
    host = nn.Linear(8, 8)
    base_pos = torch.tensor([[-0.5, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.6, 0.0]])
    base_qout = torch.tensor([[0.0, 0.2, 0.1]])
    true_rot = rodrigues_so3(torch.tensor([0.0, 0.0, 0.8]))
    piv = base_pos.mean(dim=0, keepdim=True)
    target_pos = (base_pos - piv) @ true_rot.T + piv + torch.tensor([[1.1, -0.7, 0.3]])
    target_qout = (base_qout - piv) @ true_rot.T + piv + torch.tensor([[1.1, -0.7, 0.3]])

    cart = SE3Int8Cartridge.fit_rigid_dock(
        loss_fn=lambda p, q: (p - target_pos).pow(2).mean() + (q - target_qout).pow(2).mean(),
        base_pos=base_pos,
        base_qout=base_qout,
        steps=220,
        lr=4e-2,
        module=host,
    )
    assert len(cart.to_bytes()) == 10
    assert cart.verify_zero_weight_drift(host) is True
    p_hat, q_hat = cart.apply_pair(base_pos, base_qout)
    assert float((p_hat - target_pos).abs().max().item()) < 0.05
    assert float((q_hat - target_qout).abs().max().item()) < 0.05


def test_int4_coord_cartridge_exact_exp110_byte_counts_19b_and_28b() -> None:
    torch.manual_seed(1103)
    host = GeoNet(n_elements=6, d_hidden=8, t_steps=2, n_inputs=2, n_outputs=1)

    # CompactAddTile6: (6, 3) + (1, 3) = 21 floats -> ceil(21/2) + 8 = 19 bytes!
    pos6 = torch.randn(6, 3) * 1.2
    qout1 = torch.randn(1, 3) * 1.2
    c6 = Int4CoordCartridge.from_tensors([pos6, qout1], module=host)
    b6 = c6.to_bytes()
    assert c6.n_bytes == 19
    assert len(b6) == 19
    c6_rt = Int4CoordCartridge.from_bytes(b6, shapes=[(6, 3), (1, 3)], reference_weight_sha256=c6.reference_weight_sha256)
    rec_pos6, rec_q1 = c6_rt.dequantize()
    assert rec_pos6.shape == (6, 3) and rec_q1.shape == (1, 3)
    step6 = float((torch.cat([pos6.flatten(), qout1.flatten()]).max() - torch.cat([pos6.flatten(), qout1.flatten()]).min()).item()) / 15.0
    assert float((rec_pos6 - pos6).abs().max().item()) <= 0.51 * step6 + 1e-5
    assert c6_rt.verify_zero_weight_drift(host) is True

    # AddTile12: (12, 3) + (1, 3) = 39 floats -> ceil(39/2) + 8 = 28 bytes!
    pos12 = torch.randn(12, 3)
    c12 = Int4CoordCartridge.from_tensors([pos12, qout1], module=host)
    assert c12.n_bytes == 28
    assert len(c12.to_bytes()) == 28


def test_blueprint_free_cmaes_healer_task_guided_zero_grad_recovery() -> None:
    torch.manual_seed(111)
    # 10-element 1-task modular circuit: train clean circuit, then sever relay cluster
    net = GeoNet(
        n_elements=10,
        d_hidden=12,
        t_steps=3,
        n_inputs=2,
        n_outputs=1,
        vocab_size=3,
        sigma=0.45,
        box=1.5,
    )
    pairs = torch.cartesian_prod(torch.arange(3), torch.arange(3))
    y = ((pairs[:, 0] + pairs[:, 1]) % 3)[:, None]
    fit_info = net.fit_task(pairs, y, steps=320, lr=1.5e-2, lam=0.01, seed=111)
    assert fit_info["min_acc"] >= 0.88

    # Move input & output ports close along +x=[1.2, 0, 0] vs [-1.2, 0, 0], delete middle bridge,
    # and displace surviving elements far away at y=+1.4 so wounded circuit is disconnected!
    with torch.no_grad():
        net.qin.data.copy_(torch.tensor([[-0.35, 0.0, 0.0], [0.35, 0.0, 0.0]]))
        net.qout.data.copy_(torch.tensor([[0.0, 0.0, 0.0]]))
        alive = torch.ones(10)
        alive[:4] = 0.0  # Permanent deletion of 4 elements
        # Surviving 6 elements stranded out of range at (1.45, 1.45, 1.45)
        net.pos.data[4:].fill_(1.45)

    healer = BlueprintFreeCMAESHealer(
        generations=30,
        popsize=24,
        sigma0=0.65,
        cma_variant="full",
        seed=111,
    )
    rep = healer.heal(
        model=net,
        alive=alive,
        x_probe=pairs,
        y_probe=y,
        x_eval=pairs,
        y_eval=y,
    )
    assert rep.backward_calls == 0
    assert rep.zero_weight_drift is True
    assert rep.weight_sha256_before == rep.weight_sha256_after
    assert rep.gate2_identity_max_diff <= 1e-5
    assert rep.post_heal_acc is not None and rep.pre_heal_acc is not None
    assert rep.post_heal_acc > rep.pre_heal_acc
    assert rep.post_heal_acc >= 0.88


def test_blueprint_free_cmaes_healer_sep_zero_label_mode() -> None:
    torch.manual_seed(1112)
    net = GeoNet(n_elements=8, d_hidden=8, t_steps=2, n_inputs=2, n_outputs=1, vocab_size=3, sigma=0.5, box=1.5)
    with torch.no_grad():
        net.qin.data.copy_(torch.tensor([[-0.3, 0.0, 0.0], [0.3, 0.0, 0.0]]))
        net.qout.data.copy_(torch.tensor([[0.0, 0.0, 0.0]]))
        net.pos.data.fill_(1.45)
    alive = torch.tensor([0.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0])
    x_unlabeled = torch.cartesian_prod(torch.arange(3), torch.arange(3))

    healer = BlueprintFreeCMAESHealer(generations=18, popsize=16, sigma0=0.6, cma_variant="sep", seed=7)
    rep = healer.heal(model=net, alive=alive, x_probe=x_unlabeled, y_probe=None)
    assert rep.mode == "zero_label"
    assert rep.cma_variant == "sep"
    assert rep.backward_calls == 0
    assert rep.zero_weight_drift is True
    # Surviving nodes moved inward toward the active input-output pathway
    surv_dist = net.pos.data[2:].norm(dim=-1).min().item()
    assert surv_dist < 1.2


def test_symmetric_rbf_nhsic_symmetry_scale_invariance_and_nonlinear_detection() -> None:
    g = torch.Generator().manual_seed(112)
    r0 = torch.randn(256, 4, generator=g)
    # Pure quadratic dependence (zero linear correlation, mirroring UCI-HAR energy leakage vs LEACE)
    r1_quad = r0.pow(2) - 1.0
    r1_indep = torch.randn(256, 4, generator=g)

    nh_01, xc_01 = symmetric_rbf_nhsic(r0, r1_quad)
    nh_10, xc_10 = symmetric_rbf_nhsic(r1_quad, r0)
    assert float((nh_01 - nh_10).abs().item()) < 1e-6
    assert float((xc_01 - xc_10).abs().item()) < 1e-6

    # Scale invariance: affine rescaling leaves normalized RBF-nHSIC invariant
    nh_scaled, _ = symmetric_rbf_nhsic(r0 * 10.0 + 3.0, r1_quad * 5.0 - 2.0)
    assert float((nh_01 - nh_scaled).abs().item()) < 1e-3

    # Linear cross-covariance is near zero on y = x^2 - 1, yet RBF-nHSIC detects strong dependence
    assert float(xc_01.item()) < 0.05
    nh_indep, _ = symmetric_rbf_nhsic(r0, r1_indep)
    assert float(nh_01.item()) > float(nh_indep.item()) + 0.15


def test_spatial_bottleneck_eraser_4pct_localization_and_zero_grad_excision() -> None:
    torch.manual_seed(1120)
    g = torch.Generator().manual_seed(1120)
    n_samples = 240
    y_erase = torch.randint(0, 2, (n_samples,), generator=g)
    y_keep = torch.randint(0, 2, (n_samples,), generator=g)

    # Disjoint orthogonal subspaces + nonlinear sin distortion on concept 0
    v_e = torch.zeros(n_samples, 12)
    v_e[:, 0] = (2.0 * y_erase.float() - 1.0) * 2.0
    v_e[:, 1] = torch.sin(v_e[:, 0])
    v_k = torch.zeros(n_samples, 12)
    v_k[:, 6] = (2.0 * y_keep.float() - 1.0) * 2.0
    x_all = v_e + v_k + 0.15 * torch.randn(n_samples, 12, generator=g)

    x_tr, ye_tr, yk_tr = x_all[:160], y_erase[:160], y_keep[:160]
    x_va, ye_va, yk_va = x_all[160:200], y_erase[160:200], y_keep[160:200]
    x_te, ye_te, yk_te = x_all[200:], y_erase[200:], y_keep[200:]

    eraser = SpatialBottleneckEraser(
        d_in=12,
        n_elements=16,
        d_hidden=16,
        n_in_ports=4,
        t_steps=3,
        n_classes=2,
    )
    assert eraser.placed_prior_disclosure == DEFAULT_ZERO_PRIOR_DISCLOSURE
    stats = eraser.fit_bottleneck(x_tr, ye_tr, yk_tr, steps=220, batch_size=64, use_hsic=True, seed=0)
    assert stats["erase_train_acc"] >= 0.90
    assert stats["keep_train_acc"] >= 0.90

    cid, n_probes = eraser.localize_concept_4pct(x_va, ye_va, yk_va, probe_fraction=0.20, min_probes=8)
    assert cid == 0
    assert n_probes == 8

    rep = eraser.excise_concept(
        cluster_id=cid,
        shift_distance=20.0,
        x_eval=x_te,
        y_erase_eval=ye_te,
        y_keep_eval=yk_te,
        probe_count=n_probes,
    )
    assert rep.backward_calls_at_erasure == 0
    assert rep.zero_weight_drift is True
    assert rep.weight_sha256_before == rep.weight_sha256_after
    assert rep.gate2_identity_max_diff <= 1e-5
    assert rep.clean_erase_acc is not None and rep.post_erase_acc is not None
    assert rep.post_erase_acc < rep.clean_erase_acc - 0.25
    assert rep.keep_retention is not None and rep.keep_retention >= 0.90

    z_exp = eraser.export_features(x_te)
    assert z_exp.shape == (40, 32)
    # Excised socket 0 decays cleanly to near-zero norm while socket 1 remains active
    assert float(z_exp[:, :16].abs().max().item()) < 1e-4
    assert float(z_exp[:, 16:].abs().max().item()) > 0.1

    eraser.reset_excision()
    z_restored = eraser.export_features(x_te)
    assert float(z_restored[:, :16].abs().max().item()) > 0.1
