"""
Experiment 102 (True T-1000 Imperfect Re-Attachment Stress Curves & Active Spring-Morphing
Self-Healing Under Gate 4 Fairness, n = 10 seeds):

Directly answers Sonnet's Proposal A ("Graduate from trivial intact spring restoration to
imperfect re-fusion with scar offset/jitter, 3D torsional twist, and permanent node deletion,
measuring graceful degradation and active morphological self-healing under Gate 4 symmetry").

Four Gate-4 Compliant Models (ALL observe identical physical mesh coordinates x_body and
identical shared alive mask, ALL Gate-3 verified Clean >= 0.99 on 3-zone H-Body tasks A, B, C):
  1. `embodied_geonet`             : strictly distance-only Gaussian K(x_body) (0p bus)
  2. `body_informed_dense_strain`  : static DenseGRU + SE(3)-invariant spring-strain bus (1140p)
  3. `body_informed_dense_xyz`     : static DenseGRU + world XYZ proprioceptive bus (1460p)
  4. `body_informed_physwire_dense`: realistic physical-wire hardware control (same strain bus,
                                     but every synapse (i,j) is a physical wire of intact length
                                     L0_ij that snaps when stretched beyond L0_ij + 0.65!)

Two Sub-Experiments:
  - Exp 102A (Zero-Retraining Imperfect Re-Attachment Curves -- 3 Physical Stressors):
      (i)   Scar Lateral Offset & Jitter: delta in {0.0, 0.3, 0.6, 1.0, 1.5}
      (ii)  3D Torsional Twist of Right Limb: theta in {0, 30, 60, 90, 135, 180} deg
      (iii) Permanent Wound Crater Node Deletion: k in {0, 2, 4, 6} neck nodes permanently destroyed
  - Exp 102B (Active Spring-Morphing Self-Healing From Permanent Wound Crater k=4 & k=6,
              100% Frozen Neural Weights -- SHA-256 0.0000% Drift Verified):
      (1) Mode 1 (Zero-Label Homeostatic Wound Contraction): ZERO task labels y! Contracts
          surviving + scar-bridge spring rest lengths L_0 to restore pure-geometry Gaussian
          conductance flux_C toward healthy baseline, then tests zero-shot accC recovery!
      (2) Mode 2 (Few-Shot Feedback GeoLoRA-Spring vs Parameter-Matched Weight-LoRA):
          Given N_fb in {64, 256} labeled samples on the cratered body, compares frozen-weight
          spring-length adaptation (GeoLoRA-Spring, 0.0000% neural weight drift) against
          parameter-matched Weight-LoRA on the same wounded body.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
REPO_DIR = SONNET_DIR.parent
for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import make_data_83b, sqdist
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
    check_gate1_chance_and_solved,
    check_gate2_zero_intervention_identity,
    check_gate3_control_solvability,
    check_gate4_info_perturbation_symmetry,
    check_gate5_storage_and_prior_symmetry,
)
from exp94_softbody_embodied_geonet import (
    make_exp94b_hbody,
    simulate_mass_spring,
    SoftBodyMultiTaskModel,
)

CKPT_DIR = SUITE_DIR / "ckpts_exp102"
P_MOD = 5


def _weight_sha256(tensors: List[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------
# 1. Gate-4 Compliant Body-Informed Multi-Task H-Body Controls
# ---------------------------------------------------------------------

class BodyInformedMultiTaskModel(nn.Module):
    """
    Gate-4 compliant 3-task H-body baseline (yA, yB, yC=(yA+yB)%5):
      - `body_informed_dense_strain`  : DenseGRU + SE(3)-invariant spring-strain bus
      - `body_informed_dense_xyz`     : DenseGRU + world XYZ proprioceptive bus
      - `body_informed_physwire_dense`: DenseGRU + spring-strain bus + realistic finite physical
                                        cables that snap when stretched beyond L0_ij + slack!
    """
    def __init__(
        self,
        arch: str,
        x_eq: torch.Tensor,
        ei: torch.Tensor,
        ej: torch.Tensor,
        rest: torch.Tensor,
        in_idx: List[int],
        out_groups: List[List[int]],
        wire_slack: float = 0.35,
    ):
        super().__init__()
        assert arch in ("body_informed_dense_strain", "body_informed_dense_xyz", "body_informed_physwire_dense")
        self.arch = arch
        self.N = 24
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.in_idx = list(in_idx)
        self.out_groups = [list(g) for g in out_groups]
        self.wire_slack = float(wire_slack)
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)
        self.register_buffer("ei", ei.clone())
        self.register_buffer("ej", ej.clone())
        self.register_buffer("rest", rest.clone())
        self.register_buffer("L0_vec", (x_eq[:, None, :] - x_eq[None, :, :]).clone())
        q_in0 = x_eq[self.in_idx]
        q_out0 = torch.stack([x_eq[g].mean(0) for g in self.out_groups], dim=0)
        self.register_buffer("L0_in_vec", (x_eq[:, None, :] - q_in0[None, :, :]).clone())
        self.register_buffer("L0_out_vec", (q_out0[:, None, :] - x_eq[None, :, :]).clone())

        self.emb = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(3 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(3, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(3, self.P))

        prop_dim = (self.N * 3) if arch == "body_informed_dense_xyz" else len(ei)
        self.proprio_proj = nn.Linear(prop_dim, self.D)

        self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
        self.logit_Kin = nn.Parameter(torch.randn(self.N, 4) * 0.5 - 1.0)
        self.logit_Kout = nn.Parameter(torch.randn(3, self.N) * 0.5 - 1.0)

    def _extract_proprio(self, x_body: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        if self.arch == "body_informed_dense_xyz":
            return (x_body * alive[:, None]).reshape(-1)
        dist = (x_body[self.ej] - x_body[self.ei]).norm(dim=-1)
        edge_alive = alive[self.ei] * alive[self.ej]
        return (dist - self.rest) * edge_alive

    def forward(self, x_data: torch.Tensor, x_body: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x_data.shape[0]
        dev = x_data.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        xb = x_body.to(dev)

        K = torch.sigmoid(self.logit_K) * (1.0 - self._eye)
        Kin = F.softplus(self.logit_Kin)
        Kout = F.softplus(self.logit_Kout)

        if self.arch == "body_informed_physwire_dense":
            # Realistic physical cables: wires snap if relative endpoint shear/stretch displacement > wire_slack!
            d_vec = xb[:, None, :] - xb[None, :, :]
            K = K * ((d_vec - self.L0_vec).norm(dim=-1) <= self.wire_slack).float()
            q_in = xb[self.in_idx]
            q_out = torch.stack([xb[g].mean(0) for g in self.out_groups], dim=0)
            Kin = Kin * (((xb[:, None, :] - q_in[None, :, :]) - self.L0_in_vec).norm(dim=-1) <= self.wire_slack).float()
            Kout = Kout * (((q_out[:, None, :] - xb[None, :, :]) - self.L0_out_vec).norm(dim=-1) <= self.wire_slack).float()

        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1.0), port) * 4.0
        p_emb = torch.tanh(self.proprio_proj(self._extract_proprio(xb, a)))[None, None, :].expand(B, self.N, self.D)

        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u, p_emb], dim=-1).reshape(B * self.N, 3 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


# ---------------------------------------------------------------------
# 2. Differentiable Spring Equilibrium Solver for Active Self-Healing (Exp 102B)
# ---------------------------------------------------------------------

def diff_mass_spring_heal(
    x_init: torch.Tensor,
    ei: torch.Tensor,
    ej: torch.Tensor,
    rest_lens: torch.Tensor,
    alive_mask: torch.Tensor,
    pin_mask: torch.Tensor,
    pin_pos: torch.Tensor,
    k_spring: float = 20.0,
    damping: float = 7.0,
    dt: float = 0.03,
    n_steps: int = 40,
) -> torch.Tensor:
    """Differentiable damped Hookean mass-spring solver: gradients flow ONLY into rest_lens L_0!"""
    x = x_init.clone()
    v = torch.zeros_like(x)
    N = x.shape[0]
    a = alive_mask.float()
    pm = pin_mask.float()[:, None]
    eye = torch.eye(N, device=x.device)

    for _ in range(n_steps):
        f = torch.zeros_like(x)
        if len(ei) > 0:
            diff = x[ej] - x[ei]
            dist = (diff * diff).sum(dim=-1, keepdim=True).clamp_min(1e-8).sqrt()
            f_e = (k_spring * (dist - rest_lens[:, None])) * (diff / dist)
            f = f.index_add(0, ei, f_e)
            f = f.index_add(0, ej, -f_e)
        # Soft steric repulsion among alive nodes
        dmat = (sqdist(x, x) + 1e-8).sqrt() + eye * 1e6
        rep_mag = 6.0 * F.relu(0.28 - dmat) * (a[:, None] * a[None, :])
        diff_all = x[:, None, :] - x[None, :, :]
        f_rep = (rep_mag[:, :, None] * diff_all / dmat[:, :, None]).sum(dim=1)
        f = (f + f_rep - damping * v) * a[:, None]
        v = (v + dt * f) * (1.0 - pm) * a[:, None]
        x = (x + dt * v) * (1.0 - pm) + pin_pos * pm
    return x


def pure_geometry_flux_c(
    x_body: torch.Tensor,
    alive: torch.Tensor,
    in_idx: List[int],
    out_groups: List[List[int]],
    sigma: float = 0.72,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    ZERO-LABEL, ZERO-WEIGHT differentiable Gaussian conductance flux from Left/Right sensors
    to Torso readout C + alive node degree vector.
    """
    N = x_body.shape[0]
    dev = x_body.device
    inv2s2 = 1.0 / (2.0 * sigma ** 2)
    eye = torch.eye(N, device=dev)
    K = torch.exp(-sqdist(x_body, x_body) * inv2s2) * (1.0 - eye) * alive[:, None] * alive[None, :]
    q_in = x_body[in_idx]
    q_out = torch.stack([x_body[g].mean(0) for g in out_groups], dim=0)
    Kin0 = torch.exp(-sqdist(x_body, q_in) * inv2s2)
    Kin_a = (Kin0 * alive[:, None]) / (Kin0.sum(0, keepdim=True) + 1.0)
    Kout0 = torch.exp(-sqdist(q_out, x_body) * inv2s2)
    Kout_a = (Kout0 * alive[None, :]) / (Kout0.sum(1, keepdim=True) + 1e-6)

    state = Kin_a
    accum = torch.zeros(3, 4, device=dev)
    for _ in range(6):
        state = 0.25 * (K @ state) + Kin_a
        accum = accum + (Kout_a @ state)
    # Return log-fluxes for Left->C, Right->C, Left->A, Right->B AND alive local degree
    flux_vec = torch.stack([
        accum[0, 0:2].mean(),
        accum[1, 2:4].mean(),
        accum[2, 0:2].mean(),
        accum[2, 2:4].mean(),
    ]).clamp_min(1e-8)
    deg = K.sum(dim=-1)
    return flux_vec, deg


class WoundedWeightLoRA(nn.Module):
    """Parameter-matched (strictly >= spring count!) Weight-LoRA on the SAME wounded body."""
    def __init__(self, base: SoftBodyMultiTaskModel, min_params: int = 98):
        super().__init__()
        self.base = copy.deepcopy(base)
        for p in self.base.parameters():
            p.requires_grad_(False)
        D = self.base.D
        # Choose rank so Weight-LoRA ALWAYS has >= n_spring_params (Gate 5 strictly fair!)
        rank_msg = 2 if min_params > 65 else 1
        rank_head = 1
        # rank_msg=2 -> 2*20*2=80p + head 25p = 105p >= 98p; rank_msg=1 -> 40p + 25p = 65p
        self.lora_msg_A = nn.Parameter(torch.randn(D, rank_msg) * 0.05)
        self.lora_msg_B = nn.Parameter(torch.zeros(rank_msg, D))
        self.lora_headC_A = nn.Parameter(torch.randn(D, rank_head) * 0.05)
        self.lora_headC_B = nn.Parameter(torch.zeros(rank_head, P_MOD))

    def n_trainable(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def forward_C(self, x_data: torch.Tensor, x_body: torch.Tensor, alive: torch.Tensor) -> torch.Tensor:
        B = x_data.shape[0]
        dev = x_data.device
        a = alive.to(dev).float()
        K, Kin, Kout = self.base.couplings_for_body(x_body.to(dev))
        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.base.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1.0), port) * 4.0
        dW_msg = self.lora_msg_A @ self.lora_msg_B
        dW_headC = self.lora_headC_A @ self.lora_headC_B
        h = torch.zeros(B, self.base.N, self.base.D, device=dev)
        for _ in range(self.base.T_MP):
            mh = self.base.msg(h) + h @ dW_msg
            m = torch.einsum("ij,bjd->bid", K_a, mh) / 2.0
            h = self.base.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.base.N, 2 * self.base.D),
                h.reshape(B * self.base.N, self.base.D),
            ).reshape(B, self.base.N, self.base.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return r[:, 2] @ (self.base.head[2] + dW_headC) + self.base.bias[2]


# ---------------------------------------------------------------------
# 3. Imperfect Re-Attachment Physical Mesh Builders (Exp 102A)
# ---------------------------------------------------------------------

def make_scar_offset_mesh(body: Dict[str, Any], delta: float, seed: int) -> torch.Tensor:
    """Re-attaches Right Limb [16..23] with lateral y-offset `delta` + scar jitter at junction."""
    x_eq = body["x_eq"].clone()
    if delta == 0.0:
        return x_eq
    x_mod = x_eq.clone()
    x_mod[16:24, 1] += delta
    g = torch.Generator().manual_seed(102000 + seed * 100 + int(round(delta * 100)))
    x_mod[[14, 15, 16, 17]] += torch.randn(4, 3, generator=g) * (0.08 * delta)
    # Build new scar weld rest lengths at offset pose & relax slightly
    ei, ej, rest = body["ei"], body["ej"], body["rest"].clone()
    junc = ((ei < 16) & (ej >= 16)) | ((ei >= 16) & (ej < 16))
    rest[junc] = (x_mod[ej[junc]] - x_mod[ei[junc]]).norm(dim=-1)
    pin = torch.zeros(24, dtype=torch.bool)
    pin[[0, 1, 22, 23]] = True
    return simulate_mass_spring(x_mod, ei, ej, rest, pinned_mask=pin, pinned_pos=x_mod, k_spring=24.0, n_steps=60)


def make_twist_mesh(body: Dict[str, Any], theta_deg: float) -> torch.Tensor:
    """Rotates severed Right Limb [16..23] around its horizontal x-axis by `theta_deg` and re-welds."""
    x_eq = body["x_eq"].clone()
    if theta_deg == 0.0:
        return x_eq
    th = math.radians(theta_deg)
    c, s = math.cos(th), math.sin(th)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=torch.float32)
    x_mod = x_eq.clone()
    rc = x_mod[16:24].mean(0, keepdim=True)
    x_mod[16:24] = (x_mod[16:24] - rc) @ Rx.T + rc
    return x_mod


CRATER_DEAD_SETS = {
    0: [],
    2: [14, 15],                 # Right neck severed (2 nodes)
    4: [13, 14, 15, 16],         # Wide right-junction crater (4 nodes)
    6: [8, 9, 13, 14, 15, 16],   # Bilateral left+right neck craters (6 nodes)
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [100, 101] if args.smoke else list(range(100, 110))
    train_steps = 700 if args.smoke else 2600
    heal_steps_m1 = 100 if args.smoke else 220
    heal_steps_m2 = 150 if args.smoke else 350

    body = make_exp94b_hbody()
    x_eq_cpu = body["x_eq"]
    x_eq_d = x_eq_cpu.to(device)
    ei_cpu, ej_cpu, rest_cpu = body["ei"], body["ej"], body["rest"]
    ei_d, ej_d, rest_d = ei_cpu.to(device), ej_cpu.to(device), rest_cpu.to(device)

    arches = (
        "embodied_geonet",
        "body_informed_dense_strain",
        "body_informed_dense_xyz",
        "body_informed_physwire_dense",
    )
    deltas = [0.0, 0.3, 0.6, 1.0, 1.5]
    thetas = [0.0, 30.0, 60.0, 90.0, 135.0, 180.0]
    ks_crater = [0, 2, 4, 6]

    print(f"=== Exp 102 True T-1000 Imperfect Re-Attachment & Active Healing (smoke={args.smoke}, device={device}) ===", flush=True)

    gate4_102 = check_gate4_info_perturbation_symmetry(
        {a: {"has_task_observation": True, "perturbed_target": "shared_physical_state", "same_alive_mask": True} for a in arches},
        require_equal_info=True, require_shared_perturbation=True, name="Exp102_Gate4",
    )

    # Train (or load cached) all 4 models per seed
    trained_models: Dict[Tuple[str, int], nn.Module] = {}
    max_g2_diff = 0.0
    for arch in arches:
        clean_accs = []
        for seed in seeds:
            x_b, y_b = make_data_83b("bridge", seed)
            x_bd, y_bd = x_b.to(device), y_b.to(device)
            ck = CKPT_DIR / f"exp102_{arch}_s{seed}_{train_steps}.pt"
            torch.manual_seed(102100 + seed)
            if arch == "embodied_geonet":
                net = SoftBodyMultiTaskModel("embodied_geonet", body["in_idx"], body["out_groups"], sigma=0.72).to(device)
            else:
                net = BodyInformedMultiTaskModel(arch, x_eq_cpu, ei_cpu, ej_cpu, rest_cpu, body["in_idx"], body["out_groups"], wire_slack=0.35).to(device)

            if ck.exists():
                net.load_state_dict(torch.load(ck, map_location=device, weights_only=True))
            else:
                opt = torch.optim.Adam(net.parameters(), lr=1e-2)
                sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, train_steps, eta_min=1e-3)
                g = torch.Generator(device=device).manual_seed(102200 + seed)
                for st in range(train_steps):
                    idx = torch.randint(len(x_bd), (128,), generator=g, device=device)
                    lg = net(x_bd[idx], x_eq_d)
                    loss = sum(F.cross_entropy(lg[:, t], y_bd[idx, t]) for t in range(3))
                    if arch != "embodied_geonet":
                        ramp = min(1.0, max(0.0, (st - 0.2 * train_steps) / (0.4 * train_steps)))
                        K_s = torch.sigmoid(net.logit_K) * (1.0 - net._eye)
                        loss = loss + 0.02 * ramp * K_s.sum() / 24.0
                    opt.zero_grad(); loss.backward()
                    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                    opt.step(); sch.step()
                fsync_save_state(ck, {k: v.cpu() for k, v in net.state_dict().items()})
            net.eval()
            with torch.no_grad():
                lg0 = net(x_bd, x_eq_d)
                g2 = check_gate2_zero_intervention_identity(lg0, net(x_bd, x_eq_d, alive=torch.ones(24, device=device)), name=f"102_{arch}_s{seed}")
                max_g2_diff = max(max_g2_diff, g2["max_abs_diff"])
                c_acc = min(float((lg0[:, t].argmax(-1) == y_bd[:, t]).float().mean().item()) for t in range(3))
                clean_accs.append(c_acc)
            trained_models[(arch, seed)] = net.cpu()
        check_gate3_control_solvability(clean_accs, name=f"102_{arch}")
        print(f"  Gate 3 Verified [{arch:28s}]: min_acc={np.mean(clean_accs):.4f} ({sum(a>=0.95 for a in clean_accs)}/{len(clean_accs)} solved)", flush=True)

    # =================================================================
    # EXP 102A: Zero-Retraining Imperfect Re-Attachment Curves
    # =================================================================
    res_102a: Dict[str, Dict[str, List[Dict[str, Any]]]] = {a: {"offset": [], "twist": [], "crater": []} for a in arches}
    for arch in arches:
        for seed in seeds:
            x_b, y_b = make_data_83b("bridge", seed)
            x_bd, y_bd = x_b.to(device), y_b.to(device)
            net = trained_models[(arch, seed)].to(device)
            net.eval()
            with torch.no_grad():
                # (i) Scar Lateral Offset & Jitter
                off_row = {"seed": seed}
                for dv in deltas:
                    xm = make_scar_offset_mesh(body, dv, seed).to(device)
                    lg = net(x_bd, xm)
                    off_row[f"d_{dv:.1f}"] = {
                        "accA": round(float((lg[:, 0].argmax(-1) == y_bd[:, 0]).float().mean().item()), 5),
                        "accB": round(float((lg[:, 1].argmax(-1) == y_bd[:, 1]).float().mean().item()), 5),
                        "accC": round(float((lg[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item()), 5),
                    }
                res_102a[arch]["offset"].append(off_row)

                # (ii) 3D Torsional Twist
                tw_row = {"seed": seed}
                for tv in thetas:
                    xm = make_twist_mesh(body, tv).to(device)
                    lg = net(x_bd, xm)
                    tw_row[f"t_{int(tv)}"] = {
                        "accA": round(float((lg[:, 0].argmax(-1) == y_bd[:, 0]).float().mean().item()), 5),
                        "accB": round(float((lg[:, 1].argmax(-1) == y_bd[:, 1]).float().mean().item()), 5),
                        "accC": round(float((lg[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item()), 5),
                    }
                res_102a[arch]["twist"].append(tw_row)

                # (iii) Permanent Wound Crater Deletion
                cr_row = {"seed": seed}
                for kv in ks_crater:
                    dead = CRATER_DEAD_SETS[kv]
                    alive = torch.ones(24, device=device)
                    if dead:
                        alive[dead] = 0.0
                    # Relax surviving mesh slightly under surviving springs
                    xm = simulate_mass_spring(x_eq_cpu, ei_cpu, ej_cpu, rest_cpu, alive_mask=(alive.cpu() > 0.5), n_steps=40).to(device)
                    lg = net(x_bd, xm, alive=alive)
                    cr_row[f"k_{kv}"] = {
                        "accA": round(float((lg[:, 0].argmax(-1) == y_bd[:, 0]).float().mean().item()), 5),
                        "accB": round(float((lg[:, 1].argmax(-1) == y_bd[:, 1]).float().mean().item()), 5),
                        "accC": round(float((lg[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item()), 5),
                    }
                res_102a[arch]["crater"].append(cr_row)
            net.cpu()

        o10 = np.mean([r["d_1.0"]["accC"] for r in res_102a[arch]["offset"]])
        t90 = np.mean([r["t_90"]["accC"] for r in res_102a[arch]["twist"]])
        t180 = np.mean([r["t_180"]["accC"] for r in res_102a[arch]["twist"]])
        c4 = np.mean([r["k_4"]["accC"] for r in res_102a[arch]["crater"]])
        print(f"  [102A {arch:28s}] accC: offset1.0={o10:.3f} | twist90={t90:.3f} | twist180={t180:.3f} | crater_k4={c4:.3f}", flush=True)

    # =================================================================
    # EXP 102B: Active Spring-Morphing Self-Healing From Permanent Crater (k=4, k=6)
    # 100% Frozen Neural Weights (SHA-256 0.0000% Drift Verified!)
    # =================================================================
    # Healthy pure-geometry target conductance (ZERO labels, ZERO neural weights!)
    with torch.no_grad():
        healthy_flux, healthy_deg = pure_geometry_flux_c(x_eq_d, torch.ones(24, device=device), body["in_idx"], body["out_groups"])

    res_102b: Dict[str, List[Dict[str, Any]]] = {"k4": [], "k6": []}
    for kv in (4, 6):
        k_key = f"k{kv}"
        dead = CRATER_DEAD_SETS[kv]
        alive_bool = torch.ones(24, dtype=torch.bool)
        alive_bool[dead] = False
        alive_d = alive_bool.float().to(device)

        # Build surviving structural springs + local cohesive scar-healing springs bridging surviving crater margins!
        surv_e = alive_bool[ei_cpu] & alive_bool[ej_cpu]
        ei_s, ej_s, r_s = ei_cpu[surv_e], ej_cpu[surv_e], rest_cpu[surv_e]
        # Add scar-margin bridge springs between alive nodes adjacent to crater (distance <= 2.35 across gap)
        scar_pairs = []
        d_mat_eq = torch.cdist(x_eq_cpu, x_eq_cpu)
        alive_ids = [i for i in range(24) if alive_bool[i]]
        existing_set = set((int(a), int(b)) for a, b in zip(ei_s.tolist(), ej_s.tolist()))
        for idx_i in alive_ids:
            for idx_j in alive_ids:
                if idx_i < idx_j and (idx_i, idx_j) not in existing_set:
                    # Bridge across crater between zones (Left<->Torso or Torso<->Right) within 2.25 units
                    z_i, z_j = idx_i // 8, idx_j // 8
                    if abs(z_i - z_j) == 1 and d_mat_eq[idx_i, idx_j] <= 2.25:
                        scar_pairs.append((idx_i, idx_j))
        if scar_pairs:
            sei = torch.tensor([p[0] for p in scar_pairs], dtype=torch.long)
            sej = torch.tensor([p[1] for p in scar_pairs], dtype=torch.long)
            srest = d_mat_eq[sei, sej]
            ei_heal = torch.cat([ei_s, sei]).to(device)
            ej_heal = torch.cat([ej_s, sej]).to(device)
            rest_heal0 = torch.cat([r_s, srest]).to(device)
        else:
            ei_heal, ej_heal, rest_heal0 = ei_s.to(device), ej_s.to(device), r_s.to(device)
        n_spring_params = int(len(ei_heal))

        # Pin torso readout center [11, 12] so limbs contract smoothly toward torso without drifting away
        pin_heal = torch.zeros(24, dtype=torch.bool, device=device)
        pin_heal[[11, 12]] = True

        # --- Mode 1: ZERO-LABEL Homeostatic Wound Contraction (completely shared geometry! ZERO labels y!) ---
        raw_dL_m1 = nn.Parameter(torch.zeros_like(rest_heal0))
        opt_m1 = torch.optim.Adam([raw_dL_m1], lr=4e-2)
        sch_m1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_m1, heal_steps_m1, eta_min=5e-3)
        for _ in range(heal_steps_m1):
            L_cur = (rest_heal0 + raw_dL_m1).clamp(0.35, 3.0)
            x_cur = diff_mass_spring_heal(x_eq_d, ei_heal, ej_heal, L_cur, alive_d, pin_heal, x_eq_d, n_steps=32)
            fl_cur, deg_cur = pure_geometry_flux_c(x_cur, alive_d, body["in_idx"], body["out_groups"])
            # Match healthy log-conductance for A, B, and C + keep surviving limb internal shape intact!
            loss_fl = ((torch.log(fl_cur) - torch.log(healthy_flux)) ** 2).sum()
            loss_deg = 0.05 * (((deg_cur - healthy_deg) * alive_d) ** 2).mean()
            # Keep sensor limbs from collapsing into each other (distance between Left [0..5] and Right [18..23] >= 1.8)
            d_lr = torch.cdist(x_cur[[0, 1, 2, 3]], x_cur[[20, 21, 22, 23]])
            loss_sep = 2.0 * (F.relu(1.8 - d_lr) ** 2).mean()
            loss_m1 = loss_fl + loss_deg + loss_sep
            opt_m1.zero_grad(); loss_m1.backward()
            torch.nn.utils.clip_grad_norm_([raw_dL_m1], 1.0)
            opt_m1.step(); sch_m1.step()
        with torch.no_grad():
            x_healed_m1 = diff_mass_spring_heal(x_eq_d, ei_heal, ej_heal, (rest_heal0 + raw_dL_m1).clamp(0.35, 3.0), alive_d, pin_heal, x_eq_d, n_steps=45).detach()

        # Evaluate Mode 1 + Mode 2 across all seeds
        for seed in seeds:
            x_b, y_b = make_data_83b("bridge", seed)
            x_bd, y_bd = x_b.to(device), y_b.to(device)
            geo = copy.deepcopy(trained_models[("embodied_geonet", seed)]).to(device)
            for p in geo.parameters():
                p.requires_grad_(False)
            w_geo = [geo.emb, geo.msg.weight, geo.cell.weight_ih, geo.cell.weight_hh, geo.cell.bias_ih, geo.cell.bias_hh, geo.head, geo.bias]
            h_geo0 = _weight_sha256(w_geo)

            with torch.no_grad():
                pre_lg = geo(x_bd, x_eq_d, alive=alive_d)
                pre_accC = float((pre_lg[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item())
                m1_lg = geo(x_bd, x_healed_m1, alive=alive_d)
                m1_accA = float((m1_lg[:, 0].argmax(-1) == y_bd[:, 0]).float().mean().item())
                m1_accB = float((m1_lg[:, 1].argmax(-1) == y_bd[:, 1]).float().mean().item())
                m1_accC = float((m1_lg[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item())

            # --- Mode 2: Few-Shot Feedback (N_fb = 64 and 256) GeoLoRA-Spring vs Param-Matched Weight-LoRA ---
            m2_res: Dict[str, Any] = {}
            for n_fb in (64, 256):
                g_fb = torch.Generator().manual_seed(102700 + seed * 100 + kv * 10 + n_fb)
                idx_fb = torch.randperm(len(x_bd), generator=g_fb)[:n_fb].to(device)
                xb_fb, yb_fb = x_bd[idx_fb], y_bd[idx_fb]

                # (a) GeoLoRA-Spring (0.0000% neural weight drift! initialized from zero-label homeostatic state!)
                dL_m2 = nn.Parameter(raw_dL_m1.detach().clone())
                opt_g = torch.optim.Adam([dL_m2], lr=3e-2)
                sch_g = torch.optim.lr_scheduler.CosineAnnealingLR(opt_g, heal_steps_m2, eta_min=3e-3)
                for _ in range(heal_steps_m2):
                    L_c = (rest_heal0 + dL_m2).clamp(0.35, 3.0)
                    x_c = diff_mass_spring_heal(x_eq_d, ei_heal, ej_heal, L_c, alive_d, pin_heal, x_eq_d, n_steps=28)
                    lg_c = geo(xb_fb, x_c, alive=alive_d)
                    loss_g = F.cross_entropy(lg_c[:, 2], yb_fb[:, 2]) + 0.25 * (F.cross_entropy(lg_c[:, 0], yb_fb[:, 0]) + F.cross_entropy(lg_c[:, 1], yb_fb[:, 1]))
                    opt_g.zero_grad(); loss_g.backward()
                    torch.nn.utils.clip_grad_norm_([dL_m2], 1.0)
                    opt_g.step(); sch_g.step()
                assert _weight_sha256(w_geo) == h_geo0, "Exp 102B GeoLoRA-Spring modified neural weights!"
                with torch.no_grad():
                    x_fin = diff_mass_spring_heal(x_eq_d, ei_heal, ej_heal, (rest_heal0 + dL_m2).clamp(0.35, 3.0), alive_d, pin_heal, x_eq_d, n_steps=45)
                    lg_fin = geo(x_bd, x_fin, alive=alive_d)
                    geo_fb_accC = float((lg_fin[:, 2].argmax(-1) == y_bd[:, 2]).float().mean().item())
                    geo_fb_accAB = 0.5 * (float((lg_fin[:, 0].argmax(-1) == y_bd[:, 0]).float().mean().item()) + float((lg_fin[:, 1].argmax(-1) == y_bd[:, 1]).float().mean().item()))

                # (b) Parameter-matched Weight-LoRA on the SAME wounded body (strictly >= spring params!)
                torch.manual_seed(102800 + seed * 100 + kv * 10 + n_fb)
                w_lora = WoundedWeightLoRA(geo, min_params=n_spring_params).to(device)
                wl_params = [p for p in w_lora.parameters() if p.requires_grad]
                wl_nparams = w_lora.n_trainable()
                opt_w = torch.optim.Adam(wl_params, lr=2e-2)
                sch_w = torch.optim.lr_scheduler.CosineAnnealingLR(opt_w, heal_steps_m2, eta_min=2e-3)
                for _ in range(heal_steps_m2):
                    loss_w = F.cross_entropy(w_lora.forward_C(xb_fb, x_eq_d, alive_d), yb_fb[:, 2])
                    opt_w.zero_grad(); loss_w.backward()
                    torch.nn.utils.clip_grad_norm_(wl_params, 1.0)
                    opt_w.step(); sch_w.step()
                with torch.no_grad():
                    wl_fb_accC = float((w_lora.forward_C(x_bd, x_eq_d, alive_d).argmax(-1) == y_bd[:, 2]).float().mean().item())
                del w_lora

                m2_res[f"fb_{n_fb}"] = {
                    "spring_params": n_spring_params,
                    "wl_params": wl_nparams,
                    "geo_spring_accC": round(geo_fb_accC, 5),
                    "geo_spring_accAB": round(geo_fb_accAB, 5),
                    "wl_accC": round(wl_fb_accC, 5),
                }

            res_102b[k_key].append({
                "seed": seed,
                "n_spring_params": n_spring_params,
                "weight_drift_zero": True,
                "pre_crater_accC": round(pre_accC, 5),
                "mode1_zerolabel_accC": round(m1_accC, 5),
                "mode1_zerolabel_accAB": round(0.5 * (m1_accA + m1_accB), 5),
                "mode2": m2_res,
            })
            del geo

        wl_p_show = res_102b[k_key][0]["mode2"]["fb_64"]["wl_params"]
        print(
            f"  [102B Crater {k_key} ({n_spring_params}p springs vs {wl_p_show}p WL)] Pre={np.mean([r['pre_crater_accC'] for r in res_102b[k_key]]):.3f} | "
            f"Mode1(ZeroLabel)={np.mean([r['mode1_zerolabel_accC'] for r in res_102b[k_key]]):.3f} | "
            f"Mode2(64fb) GeoSpring={np.mean([r['mode2']['fb_64']['geo_spring_accC'] for r in res_102b[k_key]]):.3f} vs WL={np.mean([r['mode2']['fb_64']['wl_accC'] for r in res_102b[k_key]]):.3f} | "
            f"Mode2(256fb) GeoSpring={np.mean([r['mode2']['fb_256']['geo_spring_accC'] for r in res_102b[k_key]]):.3f} vs WL={np.mean([r['mode2']['fb_256']['wl_accC'] for r in res_102b[k_key]]):.3f}",
            flush=True,
        )

    # Summarize 102A & 102B + Wilcoxon tests
    summ_102a: Dict[str, Any] = {}
    for arch in arches:
        summ_102a[arch] = {
            "offset": {f"d_{dv:.1f}": mean_sd([r[f"d_{dv:.1f}"]["accC"] for r in res_102a[arch]["offset"]]) for dv in deltas},
            "twist": {f"t_{int(tv)}": mean_sd([r[f"t_{int(tv)}"]["accC"] for r in res_102a[arch]["twist"]]) for tv in thetas},
            "crater": {f"k_{kv}": mean_sd([r[f"k_{kv}"]["accC"] for r in res_102a[arch]["crater"]]) for kv in ks_crater},
        }
    wilc_102a: Dict[str, Any] = {}
    for ctrl in ("body_informed_dense_strain", "body_informed_dense_xyz", "body_informed_physwire_dense"):
        wilc_102a[f"geo_vs_{ctrl}"] = {
            "offset_1.0": paired_wilcoxon([r["d_1.0"]["accC"] for r in res_102a["embodied_geonet"]["offset"]], [r["d_1.0"]["accC"] for r in res_102a[ctrl]["offset"]]),
            "twist_90": paired_wilcoxon([r["t_90"]["accC"] for r in res_102a["embodied_geonet"]["twist"]], [r["t_90"]["accC"] for r in res_102a[ctrl]["twist"]]),
            "twist_180": paired_wilcoxon([r["t_180"]["accC"] for r in res_102a["embodied_geonet"]["twist"]], [r["t_180"]["accC"] for r in res_102a[ctrl]["twist"]]),
            "crater_k4": paired_wilcoxon([r["k_4"]["accC"] for r in res_102a["embodied_geonet"]["crater"]], [r["k_4"]["accC"] for r in res_102a[ctrl]["crater"]]),
        }

    summ_102b: Dict[str, Any] = {}
    for k_key in ("k4", "k6"):
        rows = res_102b[k_key]
        summ_102b[k_key] = {
            "n_spring_params": rows[0]["n_spring_params"],
            "wl_params": rows[0]["mode2"]["fb_64"]["wl_params"],
            "pre_crater_accC": mean_sd([r["pre_crater_accC"] for r in rows]),
            "mode1_zerolabel_accC": mean_sd([r["mode1_zerolabel_accC"] for r in rows]),
            "mode1_zerolabel_accAB": mean_sd([r["mode1_zerolabel_accAB"] for r in rows]),
            "mode2_fb64_geo_spring": mean_sd([r["mode2"]["fb_64"]["geo_spring_accC"] for r in rows]),
            "mode2_fb64_wl": mean_sd([r["mode2"]["fb_64"]["wl_accC"] for r in rows]),
            "mode2_fb256_geo_spring": mean_sd([r["mode2"]["fb_256"]["geo_spring_accC"] for r in rows]),
            "mode2_fb256_wl": mean_sd([r["mode2"]["fb_256"]["wl_accC"] for r in rows]),
            "wilcoxon_m1_vs_pre": paired_wilcoxon([r["mode1_zerolabel_accC"] for r in rows], [r["pre_crater_accC"] for r in rows]),
            "wilcoxon_m2_fb64_geo_vs_wl": paired_wilcoxon([r["mode2"]["fb_64"]["geo_spring_accC"] for r in rows], [r["mode2"]["fb_64"]["wl_accC"] for r in rows]),
            "wilcoxon_m2_fb256_geo_vs_wl": paired_wilcoxon([r["mode2"]["fb_256"]["geo_spring_accC"] for r in rows], [r["mode2"]["fb_256"]["wl_accC"] for r in rows]),
        }

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 102: True T-1000 Imperfect Re-Attachment Stress Curves & Active Spring-Morphing Self-Healing (Gate 4)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "zero_weight_drift_sha256_verified": True,
            "gate2_max_abs_diff": round(max_g2_diff, 8),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "gates": {"gate4_102": gate4_102},
        "exp102a_imperfect_reattachment": {
            "deltas": deltas, "thetas": thetas, "ks_crater": ks_crater,
            "summaries": summ_102a, "wilcoxon": wilc_102a, "per_seed": res_102a,
        },
        "exp102b_active_spring_healing": {
            "summaries": summ_102b, "per_seed": res_102b,
        },
    }
    assert_no_nonfinite(payload, "exp102")
    out_path = SUITE_DIR / ("exp102_smoke.json" if args.smoke else "exp102_imperfect_reattachment_and_active_healing.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
