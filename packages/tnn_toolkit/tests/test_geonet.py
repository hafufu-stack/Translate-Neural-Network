"""Tests for tnn_toolkit.geonet (GeoNet, boundaries, DynamicGeoNet patching, offline HTML)."""
from __future__ import annotations

from pathlib import Path
import torch
import torch.nn.functional as F

from tnn_toolkit.geonet import (
    DynamicGeoNet,
    GeoNet,
    aggregate_dissociation_reports,
    evaluate_dissociation,
    export_3d_html,
    interchange_intervention,
    pairwise_sqdist,
    patch_trajectory,
    voronoi_pathway_ablation,
)
from tnn_toolkit.sanity import check_zero_intervention_identity


def test_boundary_modes_sphere_and_periodic() -> None:
    torch.manual_seed(11)
    # Sphere boundary must keep L2 radius <= box everywhere
    net_sph = GeoNet(n_elements=16, d_hidden=8, t_steps=3, n_inputs=4, n_outputs=2, vocab_size=3, box=1.2, boundary="sphere")
    with torch.no_grad():
        net_sph.pos.data.mul_(5.0)
        net_sph.project_boundary_()
        radii = torch.linalg.vector_norm(net_sph.pos, dim=-1)
        assert float(radii.max().item()) <= 1.2 + 1e-5

    # Periodic torus minimum-image distance across opposite faces (-1.4 vs +1.4 with period 3.0 => delta=0.2)
    a = torch.tensor([[-1.4, 0.0, 0.0]])
    b = torch.tensor([[1.4, 0.0, 0.0]])
    d2_per = pairwise_sqdist(a, b, boundary="periodic", box=1.5)
    assert abs(float(d2_per.item()) - 0.04) < 1e-5

    net_per = GeoNet(n_elements=12, d_hidden=8, t_steps=3, n_inputs=4, n_outputs=2, vocab_size=3, box=1.5, boundary="periodic")
    x = torch.randint(0, 3, (10, 4))
    out = net_per(x)
    assert out.shape == (10, 2, 3) and torch.isfinite(out).all()


def test_geonet_small_two_task_dissociation_voronoi_and_html(tmp_path: Path) -> None:
    torch.manual_seed(101)
    p = 2
    x = torch.cartesian_prod(*[torch.arange(p)] * 4)  # 16 exact tuples: independent 2-way XOR
    y = torch.stack([x[:, 0] ^ x[:, 1], x[:, 2] ^ x[:, 3]], dim=1)

    model = GeoNet(
        n_elements=20,
        d_hidden=14,
        t_steps=4,
        n_inputs=4,
        n_outputs=2,
        vocab_size=p,
        boundary="sphere",
    )
    stats = model.fit_task(x, y, steps=450, lr=2e-2, lam=0.04, batch_size=16, seed=101)
    assert stats["min_acc"] >= 0.95

    # Gate 2: alive=ones must match intact forward
    g2 = check_zero_intervention_identity(
        lambda: model(x),
        lambda: model(x, alive=torch.ones(model.n_elements)),
        atol=1e-5,
        raise_on_fail=True,
    )
    assert g2.passed

    rep = evaluate_dissociation(model, x, y, k=2, n_perm=40, min_acc=0.95, seed=101)
    assert rep.solved is True
    assert rep.ddi_solved is not None
    assert rep.effective_ddi_zero_unsolved == rep.ddi_solved
    assert "warning" in rep.morans_i_reference
    assert rep.ddi_raw > 0.15

    agg = aggregate_dissociation_reports([rep])
    assert agg["n_solved"] == 1 and agg["mean_ddi_solved"] == rep.ddi_solved

    vor = voronoi_pathway_ablation(model, x, y)
    assert sum(vor.region_counts) == model.n_elements
    assert len(vor.drop_matrix) == 2

    # MIB interchange intervention: empty swap -> 0 diff; full swap -> matches source 100%
    x_src = torch.roll(x, shifts=7, dims=0)
    ic_null = interchange_intervention(model, x, x_src, element_indices=[])
    assert ic_null.logit_shift_l2 == 0.0
    ic_full = interchange_intervention(model, x, x_src, element_indices=list(range(model.n_elements)))
    assert ic_full.match_source_rate == 1.0

    # Offline zero-CDN HTML export
    html_file = export_3d_html(model, tmp_path / "geonet_test.html", cluster_labels=rep.cluster_labels)
    content = html_file.read_text(encoding="utf-8")
    assert "<canvas" in content
    assert "http://" not in content.lower()
    assert "https://" not in content.lower()


def test_dynamic_geonet_trajectory_patching_and_html(tmp_path: Path) -> None:
    torch.manual_seed(202)
    p = 2
    x_base = torch.cartesian_prod(*[torch.arange(p)] * 4)  # 16 exact tuples
    ya = (x_base[:, 0] ^ x_base[:, 1])  # XOR of A inputs
    yb = (x_base[:, 2] ^ x_base[:, 3])  # XOR of B inputs
    x_all = torch.cat([x_base, x_base], dim=0)  # 32
    c_all = torch.cat([torch.zeros(len(x_base), dtype=torch.long), torch.ones(len(x_base), dtype=torch.long)])
    y_orig = torch.cat([ya, yb])
    y_opp = torch.cat([yb, ya])

    # Pure-geometric mode: context c ONLY drives 3D trajectory, NEVER enters GRUCell!
    dyn = DynamicGeoNet(
        mode="pure_geometric",
        n_elements=16,
        d_hidden=12,
        t_steps=4,
        n_inputs=4,
        n_contexts=2,
        vocab_size=p,
        boundary="sphere",
        v_hidden=24,
    )
    opt = torch.optim.Adam(dyn.parameters(), lr=2e-2)
    for step in range(350):
        logits, wire, repel = dyn(x_all, context=c_all, return_aux=True)
        loss = F.cross_entropy(logits, y_orig) + 0.02 * wire + repel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(dyn.parameters(), 1.0)
        opt.step()
        dyn.project_boundary_()

    dyn.eval()
    # Gate 2: overriding with own trajectory gives zero prediction change
    own_traj = dyn.compute_trajectories()
    rep_id = patch_trajectory(dyn, x_all, own_traj, context=c_all, target_y_orig=y_orig, target_y_patched=y_orig)
    assert rep_id.prediction_change_rate == 0.0
    assert rep_id.base_acc_orig is not None and rep_id.base_acc_orig >= 0.95

    # Counterfactual trajectory swap flips computed function from y_orig to y_opp at ~100%
    rep_swap = patch_trajectory(dyn, x_all, "swap", context=c_all, target_y_orig=y_orig, target_y_patched=y_opp)
    assert rep_swap.patched_acc_target is not None and rep_swap.patched_acc_target >= 0.95
    assert rep_swap.prediction_change_rate > 0.35

    # Dynamic animated HTML export (zero external URLs)
    html_dyn = export_3d_html(dyn, tmp_path / "dyn_geonet_test.html")
    txt = html_dyn.read_text(encoding="utf-8")
    assert "http://" not in txt.lower() and "https://" not in txt.lower()
    assert "Context 0" in txt and "Context 1" in txt
