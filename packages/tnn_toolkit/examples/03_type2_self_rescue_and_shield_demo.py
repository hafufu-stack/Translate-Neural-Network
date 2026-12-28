"""Minimal Demo 3: Type-2 output suppression diagnosis/self-rescue, continuous depth, and fault shields."""
from __future__ import annotations

import torch
import torch.nn as nn

from tnn_toolkit.rescue import ContinuousDepthProbe, ExactDeltaHook, build_orthonormal_basis, diagnose_layer_deficits
from tnn_toolkit.shield import BFP16MemoryShield, LiquidRepairGuard


class TinySuppressedModel(nn.Module):
    """4-layer residual MLP where layer 1 holds clean signal but layer 3 suppresses it (Type-2)."""

    def __init__(self, d: int = 16, n_classes: int = 4) -> None:
        super().__init__()
        self.embed = nn.Linear(d, d, bias=False)
        self.layers = nn.ModuleList([nn.Identity(), nn.Identity(), nn.Identity(), nn.Linear(d, d, bias=False)])
        self.head = nn.Linear(d, n_classes, bias=False)
        with torch.no_grad():
            self.embed.weight.copy_(torch.eye(d))
            # Layer 3 zeroes out the first 4 signal coordinates (Type-2 late suppression!)
            w_sup = torch.eye(d)
            w_sup[:4, :4] = 0.0
            self.layers[3].weight.copy_(w_sup)
            self.head.weight.zero_()
            self.head.weight[:n_classes, :n_classes] = torch.eye(n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.embed(x)
        for layer in self.layers:
            h = layer(h)
        return self.head(h)


def main() -> None:
    torch.manual_seed(7)
    d, n_cls = 16, 4
    model = TinySuppressedModel(d=d, n_classes=n_cls).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    y_tr = torch.arange(n_cls).repeat(25)
    y_ev = torch.arange(n_cls).repeat(15)
    x_tr = torch.zeros(len(y_tr), d)
    x_ev = torch.zeros(len(y_ev), d)
    x_tr[torch.arange(len(y_tr)), y_tr] = 3.0
    x_ev[torch.arange(len(y_ev)), y_ev] = 3.0
    x_tr += 0.1 * torch.randn_like(x_tr)
    x_ev += 0.1 * torch.randn_like(x_ev)

    diag = diagnose_layer_deficits(model.layers, model, x_tr, y_tr, x_ev, y_ev, num_classes=n_cls)
    print(f"Diagnosis: {diag.deficit_type} | final_acc={diag.final_acc:.3f}, peak_layer={diag.peak_layer} ({diag.peak_probe_acc:.3f})")

    # Donor-free Type-2 self-rescue bypassing layer 1 -> layer 3
    u_basis, ortho_err = build_orthonormal_basis(x_tr, y_tr, rank=4)
    hook = ExactDeltaHook(d_source=d, d_target=d, rank=4, source_layer=diag.peak_layer, target_layer=3, use_domain_gate=False)
    hook.set_basis(u_basis)
    opt = torch.optim.Adam(hook.translator.parameters(), lr=5e-2)
    with hook.attached(model.layers):
        for _ in range(80):
            loss = nn.functional.cross_entropy(model(x_tr), y_tr)
            opt.zero_grad()
            loss.backward()
            opt.step()
        rescued_acc = float((model(x_ev).argmax(-1) == y_ev).float().mean().item())
    print(f"ExactDeltaHook Type-2 self-rescue: ortho_err={ortho_err:.2e}, acc {diag.final_acc:.3f} -> {rescued_acc:.3f}")

    # Continuous-depth wormhole probe
    probe = ContinuousDepthProbe(d_model=d, n_layers=len(model.layers), mode="dual_wormhole", rank=8)
    z0_r, z0_w = probe.get_depths()
    print(f"ContinuousDepthProbe init depths: z_read={z0_r.tolist()}, z_write={z0_w.tolist()}")

    # Shield demo
    guard = LiquidRepairGuard(n_units=d)
    guard.fit(x_tr.unsqueeze(1).repeat(1, 6, 1))
    shield = BFP16MemoryShield.from_module(model, block_size=256, mode="bfp16_tmr_msb4")
    s_rep = shield.verify_deterministic_single_bit_recovery()
    print(f"BFP16MemoryShield deterministic 1-bit recovery: max_err={s_rep.max_abs_weight_err}, corrected_tmr={s_rep.tmr_exponent_flips_corrected}, corrected_msb4={s_rep.msb4_single_bit_flips_corrected}")


if __name__ == "__main__":
    main()
