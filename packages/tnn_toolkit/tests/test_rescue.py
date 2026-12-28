"""Tests for tnn_toolkit.rescue (4-type deficit probe, Type-2 self-rescue, continuous depth)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tnn_toolkit.rescue import (
    ContinuousDepthProbe,
    ExactDeltaHook,
    build_orthonormal_basis,
    diagnose_layer_deficits,
)


class _MiniSuppressedStack(nn.Module):
    """4-layer frozen model with clean class features at layers 0-2 suppressed at layer 3."""

    def __init__(self, d: int = 16, n_classes: int = 4, tuple_outputs: bool = False) -> None:
        super().__init__()
        self.tuple_outputs = tuple_outputs
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(), nn.Linear(d, d, bias=False)])
        self.head = nn.Linear(d, n_classes, bias=False)
        with torch.no_grad():
            w_sup = torch.eye(d)
            w_sup[:n_classes, :n_classes] = 0.0  # erase class coordinates at final layer -> Type-2!
            self.layers[3].weight.copy_(w_sup)
            self.head.weight.zero_()
            self.head.weight[:n_classes, :n_classes] = torch.eye(n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


class _TupleBlock(nn.Module):
    def __init__(self, mod: nn.Module) -> None:
        super().__init__()
        self.mod = mod

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
        return (self.mod(x), None)


def _make_suppressed_data(seed: int = 0, d: int = 16, n_cls: int = 4):
    g = torch.Generator().manual_seed(seed)
    y_tr = torch.arange(n_cls).repeat(25)
    y_ev = torch.arange(n_cls).repeat(15)
    x_tr = torch.randn(len(y_tr), d, generator=g) * 0.1
    x_ev = torch.randn(len(y_ev), d, generator=g) * 0.1
    # Place distinct task bias in dims 4..7 so domain gate distinguishes task vs general prose
    x_tr[:, 4:8] += 2.0
    x_ev[:, 4:8] += 2.0
    x_tr[torch.arange(len(y_tr)), y_tr] += 3.0
    x_ev[torch.arange(len(y_ev)), y_ev] += 3.0
    x_general = torch.randn(60, d, generator=g) * 0.5
    x_general[:, 4:8] -= 2.0
    return x_tr, y_tr, x_ev, y_ev, x_general


def test_type2_diagnosis_and_donor_free_exact_delta_self_rescue() -> None:
    torch.manual_seed(0)
    d, n_cls = 16, 4
    model = _MiniSuppressedStack(d=d, n_classes=n_cls).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    x_tr, y_tr, x_ev, y_ev, x_gen = _make_suppressed_data(seed=0, d=d, n_cls=n_cls)
    diag = diagnose_layer_deficits(model.layers, model, x_tr, y_tr, x_ev, y_ev, num_classes=n_cls)
    assert diag.deficit_type == "Type-2_OutputSuppressed"
    assert diag.final_acc < 0.45
    assert diag.peak_probe_acc >= 0.95
    assert diag.peak_layer < 3

    # Build orthonormal register basis & attach donor-free Type-2 self-rescue hook
    u_basis, ortho_err = build_orthonormal_basis(x_tr, y_tr, rank=4)
    assert ortho_err < 1e-5
    hook = ExactDeltaHook(
        d_source=d,
        d_target=d,
        rank=4,
        source_layer=diag.peak_layer,
        target_layer=3,
        use_domain_gate=True,
    )
    hook.set_basis(u_basis)
    with torch.no_grad():
        h_task_l3 = model.layers[3](x_tr)
        h_gen_l3 = model.layers[3](x_gen)
    hook.calibrate_gate(h_task_l3, h_gen_l3)

    opt = torch.optim.Adam(hook.translator.parameters(), lr=5e-2)
    with hook.attached(model.layers):
        for _ in range(80):
            loss = F.cross_entropy(model(x_tr), y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        rescued_acc = float((model(x_ev).argmax(-1) == y_ev).float().mean().item())
        out_gen_hooked = model(x_gen).detach()

    out_gen_clean = model(x_gen).detach()
    assert rescued_acc >= 0.95
    # HGv4 domain gate keeps out-of-domain general inputs practically untouched!
    assert float((out_gen_hooked - out_gen_clean).abs().max().item()) < 0.05


def test_continuous_depth_probe_gradient_migration_and_hf_tuple_compat() -> None:
    torch.manual_seed(5)
    d, n_cls = 16, 4
    base = _MiniSuppressedStack(d=d, n_classes=n_cls).eval()
    for p in base.parameters():
        p.requires_grad_(False)

    # Wrap blocks to return HF-style (Tensor, None) tuples on 3D sequence (B, S=3, D)
    hf_layers = nn.ModuleList([_TupleBlock(m) for m in base.layers])

    def hf_forward(x_seq: torch.Tensor) -> torch.Tensor:
        h = x_seq
        for blk in hf_layers:
            h = blk(h)[0]
        return base.head(h[:, -1, :])

    x_tr, y_tr, x_ev, y_ev, _ = _make_suppressed_data(seed=5, d=d, n_cls=n_cls)
    x_tr_3d = x_tr.unsqueeze(1).repeat(1, 3, 1)
    x_ev_3d = x_ev.unsqueeze(1).repeat(1, 3, 1)

    probe = ContinuousDepthProbe(d_model=d, n_layers=4, mode="dual_wormhole", n_tiles=1, rank=8, sigma_z=1.2)
    z_r0, z_w0 = probe.get_depths()
    z_r_init, z_w_init = float(z_r0.item()), float(z_w0.item())

    opt = torch.optim.Adam(probe.parameters(), lr=5e-2)
    with probe.attached(hf_layers):
        for step in range(90):
            probe.set_temperature(max(0.45, 1.2 - 0.75 * (step / 89.0)))
            logits = hf_forward(x_tr_3d)
            loss = F.cross_entropy(logits, y_tr)
            opt.zero_grad()
            loss.backward()
            assert probe.alpha_read.grad is not None and probe.alpha_jump.grad is not None
            opt.step()

        z_r1, z_w1 = probe.get_depths()
        assert float(z_r1.item()) <= float(z_w1.item()) + 1e-6
        assert abs(float(z_r1.item()) - z_r_init) + abs(float(z_w1.item()) - z_w_init) > 0.05

        snap_rep = probe.snap_to_discrete_layers()
        acc_snapped = float((hf_forward(x_ev_3d).argmax(-1) == y_ev).float().mean().item())

    assert len(snap_rep.snapped_pairs) == 1
    assert snap_rep.snapped_pairs[0][0] <= snap_rep.snapped_pairs[0][1]
    assert acc_snapped >= 0.90
