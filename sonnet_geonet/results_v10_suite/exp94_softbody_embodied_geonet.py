"""
Experiment 94 (Proposal C): Embodied Soft-Body Mass-Spring GeoNet --
Physical Deformation-Driven Polymorphic Switching, Pure-Geometry A-Priori Lesion Prediction,
and Cohesive-Spring Zero-Retraining Elastic Self-Healing (n = 10 seeds).

Strict Physical Identity:
  Every neural element i in {0..N-1} is physically co-located on mass node i of a 3D
  Hookean mass-spring soft-body simulator (`x_i === p_i`). Neural coupling weights are strictly
  distance-only Gaussian proximity K_{ij} = exp(-||x_i - x_j||^2 / (2 * sigma^2)) with ONE
  shared GRUCell and ZERO content attention (q^T k).

Two Verification Axes:
  - Exp 94A (Posture-Driven Polymorphic Circuit Switching, ZERO context bit into GRU):
      External mechanical compression/extension deforms the mass-spring soft body between
      Posture 0 (Limb A contracted toward core, Limb B extended -> reflex y = T_A[a1, a2]) and
      Posture 1 (Limb B contracted toward core, Limb A extended -> reflex y = T_B[b1, b2]).
      Compares `Embodied-GeoNet` (no context input!) vs `Body-Unlinked-DenseGRU` and
      `Body-Unlinked-LowRank-ReLU` (same N=24 elements, static wiring independent of body shape),
      plus Posture-Swap Counterfactual function flip rate.
  - Exp 94B (Pure-Geometry A-Priori Lesion Prediction & Cohesive Elastic Self-Healing):
      3-zone H-shaped soft robot (Left Limb: yA, Right Limb: yB, Central Torso Bridge: yC = (yA+yB)%5)
      subjected to K_cuts = 12 localized physical cuts (severing springs + removing 4-6 adjacent masses).
      BEFORE running any neural inference, computes a ZERO-WEIGHT pure-geometry conductance
      attenuation score S_geom(cut, func) strictly from pre-cut physical mesh coordinates {x_i}
      and port locations, and scores its prediction of actual neural accuracy drops Delta_Acc(cut, func)
      via Top-1 accuracy, Spearman rho, and binary damage ROC-AUC against `Body-Unlinked-DenseGRU`
      and `Body-Unlinked-LowRank-ReLU` (which lose the EXACT same mass indices under each cut!).
      Finally tests physical bisection (tearing Right Limb off Torso via Verlet physics) followed
      by cohesive attractive-spring re-attachment (zero retraining) vs severed control.
"""
import argparse
import gc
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

from src.tnn_v18_whitebox.geonet_extended import make_data_83b, make_data_84, sqdist
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    spearman_corr,
    roc_auc_binary,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
)

CKPT_DIR = SUITE_DIR / "ckpts_exp94"
P_MOD = 5


# ---------------------------------------------------------------------
# 1. 3D Hookean Mass-Spring Soft-Body Physics Engine (Symplectic Verlet)
# ---------------------------------------------------------------------

def build_springs_within_radius(x0: torch.Tensor, max_dist: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Builds structural + shear springs for all pairs within rest distance <= max_dist."""
    N = x0.shape[0]
    d = torch.cdist(x0, x0)
    idx_i, idx_j = torch.where((d > 1e-5) & (d <= max_dist))
    keep = idx_i < idx_j
    ei, ej = idx_i[keep], idx_j[keep]
    rest = d[ei, ej]
    return ei, ej, rest


@torch.no_grad()
def simulate_mass_spring(
    x_init: torch.Tensor,
    ei: torch.Tensor,
    ej: torch.Tensor,
    rest: torch.Tensor,
    ext_force: Optional[torch.Tensor] = None,
    pinned_mask: Optional[torch.Tensor] = None,
    pinned_pos: Optional[torch.Tensor] = None,
    alive_mask: Optional[torch.Tensor] = None,
    k_spring: float = 24.0,
    damping: float = 6.0,
    dt: float = 0.025,
    n_steps: int = 160,
) -> torch.Tensor:
    """
    Deterministic semi-implicit Euler / damped Hookean spring simulator.
    Returns equilibrium 3D mass positions (N, 3).
    """
    x = x_init.clone().float()
    v = torch.zeros_like(x)
    N = x.shape[0]
    alive = torch.ones(N, dtype=torch.bool) if alive_mask is None else alive_mask.bool()
    # Keep only springs whose both endpoints are alive
    if len(ei) > 0:
        valid_e = alive[ei] & alive[ej]
        ei_v, ej_v, rest_v = ei[valid_e], ej[valid_e], rest[valid_e]
    else:
        ei_v, ej_v, rest_v = ei, ej, rest

    for _ in range(n_steps):
        f = torch.zeros_like(x)
        if ext_force is not None:
            f = f + ext_force
        if len(ei_v) > 0:
            diff = x[ej_v] - x[ei_v]  # (E, 3)
            dist = diff.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            dir_v = diff / dist
            f_mag = k_spring * (dist - rest_v[:, None])
            f_e = f_mag * dir_v
            f.index_add_(0, ei_v, f_e)
            f.index_add_(0, ej_v, -f_e)
        # Soft short-range steric repulsion between non-bonded alive masses
        dmat = torch.cdist(x, x) + torch.eye(N) * 1e9
        close = (dmat < 0.25) & alive[:, None] & alive[None, :]
        if close.any():
            ci, cj = torch.where(close)
            dd = x[ci] - x[cj]
            dn = dd.norm(dim=-1, keepdim=True).clamp_min(1e-5)
            f_rep = 8.0 * (0.25 - dn) * (dd / dn)
            f.index_add_(0, ci, f_rep)
        f = f - damping * v
        v = v + dt * f
        x = x + dt * v
        if pinned_mask is not None and pinned_pos is not None:
            pm = pinned_mask.bool()
            x[pm] = pinned_pos[pm]
            v[pm] = 0.0
        x[~alive] = x_init[~alive]
        v[~alive] = 0.0
    return x


def make_exp94a_postures() -> Dict[str, Any]:
    """
    24-mass soft body (8 Core masses [0..7], 8 Limb-A masses [8..15], 8 Limb-B masses [16..23]).
    External mechanical forces deform the spring body into two equilibrium postures:
      - Posture 0: Limb A pulled tightly against core (sensors 0,1 coupled), Limb B stretched out.
      - Posture 1: Limb B pulled tightly against core (sensors 2,3 coupled), Limb A stretched out.
    """
    # Rest configuration: 3-module linear bar (8 masses each, 2 rows x 4 cols)
    core = torch.tensor([[x, y, 0.0] for x in (-0.45, -0.15, 0.15, 0.45) for y in (-0.18, 0.18)], dtype=torch.float32)
    limbA = torch.tensor([[x, y, 0.0] for x in (-1.65, -1.35, -1.05, -0.75) for y in (-0.18, 0.18)], dtype=torch.float32)
    limbB = torch.tensor([[x, y, 0.0] for x in (0.75, 1.05, 1.35, 1.65) for y in (-0.18, 0.18)], dtype=torch.float32)
    x_rest = torch.cat([core, limbA, limbB], dim=0)  # (24, 3)
    ei, ej, rest = build_springs_within_radius(x_rest, max_dist=0.52)

    # Pin central spine anchor masses (2, 3, 4, 5) to prevent rigid drift
    pin_mask = torch.zeros(24, dtype=torch.bool)
    pin_mask[2:6] = True

    # Posture 0: Compress Limb A inward (+x force on Limb A) and stretch Limb B far outward (+x force on Limb B)
    f0 = torch.zeros(24, 3)
    f0[8:16, 0] = 6.5    # pull Limb A close into core
    f0[16:24, 0] = 16.0  # stretch Limb B far away from core
    x_p0 = simulate_mass_spring(x_rest, ei, ej, rest, ext_force=f0, pinned_mask=pin_mask, pinned_pos=x_rest, k_spring=14.0, n_steps=200)

    # Posture 1: Stretch Limb A far outward (-x) and pull Limb B inward (-x)
    f1 = torch.zeros(24, 3)
    f1[8:16, 0] = -16.0  # stretch Limb A far away
    f1[16:24, 0] = -6.5  # pull Limb B close into core
    x_p1 = simulate_mass_spring(x_rest, ei, ej, rest, ext_force=f1, pinned_mask=pin_mask, pinned_pos=x_rest, k_spring=14.0, n_steps=200)

    # Verify physical separation asymmetry from actual physics equilibrium
    core_c0 = x_p0[:8].mean(0)
    core_c1 = x_p1[:8].mean(0)
    dA_p0 = float((x_p0[8:16].mean(0) - core_c0).norm().item())
    dB_p0 = float((x_p0[16:24].mean(0) - core_c0).norm().item())
    dA_p1 = float((x_p1[8:16].mean(0) - core_c1).norm().item())
    dB_p1 = float((x_p1[16:24].mean(0) - core_c1).norm().item())
    assert dB_p0 > dA_p0 + 1.0 and dA_p1 > dB_p1 + 1.0, f"Weak posture separation: p0=({dA_p0},{dB_p0}) p1=({dA_p1},{dB_p1})"

    return {
        "x_rest": x_rest,
        "x_p0": x_p0,
        "x_p1": x_p1,
        "ei": ei,
        "ej": ej,
        "rest": rest,
        # Sensor mass indices: s0=8, s1=9 (Limb A); s2=22, s3=23 (Limb B); motor readout at core center (2..5)
        "in_idx": [8, 9, 22, 23],
        "out_idx": [2, 3, 4, 5],
        "geom_stats": {"dA_p0": round(dA_p0, 3), "dB_p0": round(dB_p0, 3), "dA_p1": round(dA_p1, 3), "dB_p1": round(dB_p1, 3)},
    }


def make_exp94b_hbody() -> Dict[str, Any]:
    """
    24-mass 3-Zone Soft-Body Robot for A-Priori Lesion Prediction & Cohesive Self-Healing:
      - Left Limb  [0..7]  : x in [-2.35, -1.45], y in [-0.30, +0.30] -> sensors (a1=0, a2=1), motor A (6,7)
      - Torso      [8..15] : x in [-0.55, +0.55], y in [-0.30, +0.30] -> bridge motor C (11,12)
      - Right Limb [16..23]: x in [+1.45, +2.35], y in [-0.30, +0.30] -> sensors (b1=22, b2=23), motor B (16,17)
    Connected by physical structural + shear springs across junctions (6,7)-(8,9) and (14,15)-(16,17).
    """
    left = torch.tensor([[x, y, 0.0] for x in (-2.35, -2.05, -1.75, -1.45) for y in (-0.25, 0.25)], dtype=torch.float32)
    torso = torch.tensor([[x, y, 0.0] for x in (-0.55, -0.18, 0.18, 0.55) for y in (-0.25, 0.25)], dtype=torch.float32)
    right = torch.tensor([[x, y, 0.0] for x in (1.45, 1.75, 2.05, 2.35) for y in (-0.25, 0.25)], dtype=torch.float32)
    x_init = torch.cat([left, torso, right], dim=0)  # (24, 3)

    # Intra-zone dense springs (<= 0.65) + inter-zone junction springs (6,7)-(8,9) and (14,15)-(16,17)
    ei_l, ej_l, r_l = build_springs_within_radius(x_init, max_dist=0.65)
    junc_pairs = [(6, 8), (6, 9), (7, 8), (7, 9), (14, 16), (14, 17), (15, 16), (15, 17)]
    jei = torch.tensor([p[0] for p in junc_pairs], dtype=torch.long)
    jej = torch.tensor([p[1] for p in junc_pairs], dtype=torch.long)
    jrest = (x_init[jei] - x_init[jej]).norm(dim=-1)

    ei = torch.cat([ei_l, jei])
    ej = torch.cat([ej_l, jej])
    rest = torch.cat([r_l, jrest])

    # Relax to mechanical equilibrium (already at rest lengths -> exact equilibrium!)
    x_eq = simulate_mass_spring(x_init, ei, ej, rest, n_steps=40)

    # Define K_cuts = 12 localized physical cuts spanning Left Limb (4), Torso Bridge (4), Right Limb (4)
    # Each cut removes 4-6 physically contiguous masses (and severs their springs!)
    cuts = [
        {"name": "L_outer_tip", "zone": "Left", "dead_idx": [0, 1, 2, 3]},
        {"name": "L_upper_flank", "zone": "Left", "dead_idx": [0, 2, 4, 6]},
        {"name": "L_mid_band", "zone": "Left", "dead_idx": [2, 3, 4, 5]},
        {"name": "L_inner_root", "zone": "Left", "dead_idx": [4, 5, 6, 7]},
        {"name": "C_left_neck", "zone": "Torso", "dead_idx": [8, 9, 10, 11]},
        {"name": "C_core_center", "zone": "Torso", "dead_idx": [10, 11, 12, 13]},
        {"name": "C_right_neck", "zone": "Torso", "dead_idx": [12, 13, 14, 15]},
        {"name": "C_full_bridge", "zone": "Torso", "dead_idx": [8, 9, 10, 11, 12, 13]},
        {"name": "R_inner_root", "zone": "Right", "dead_idx": [16, 17, 18, 19]},
        {"name": "R_mid_band", "zone": "Right", "dead_idx": [18, 19, 20, 21]},
        {"name": "R_upper_flank", "zone": "Right", "dead_idx": [16, 18, 20, 22]},
        {"name": "R_outer_tip", "zone": "Right", "dead_idx": [20, 21, 22, 23]},
    ]
    return {
        "x_eq": x_eq,
        "ei": ei,
        "ej": ej,
        "rest": rest,
        "in_idx": [0, 1, 22, 23],              # a1=0, a2=1, b1=22, b2=23
        "out_groups": [[6, 7], [16, 17], [11, 12]],  # outA=(6,7), outB=(16,17), outC=(11,12)
        "cuts": cuts,
    }


# ---------------------------------------------------------------------
# 2. Embodied Soft-Body Models (GeoNet vs Body-Unlinked DenseGRU & LowRank-ReLU)
# ---------------------------------------------------------------------

class SoftBodySwitchModel(nn.Module):
    """
    Exp 94A: N=24 mass-hosted elements, ZERO context bit into GRU!
      - embodied_geonet     : K(X_phys), Kin(X_phys), Kout(X_phys) strictly from physical mass coordinates
      - unlinked_dense      : static learnable K, Kin, Kout (ignores body deformation)
      - unlinked_lowrank_relu: static ReLU(U U^T + b) (ignores body deformation)
    """
    def __init__(self, arch: str, in_idx: List[int], out_idx: List[int], sigma: float = 0.72):
        super().__init__()
        assert arch in ("embodied_geonet", "unlinked_dense", "unlinked_lowrank_relu")
        self.arch = arch
        self.N = 24
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.sigma = float(sigma)
        self.in_idx = list(in_idx)
        self.out_idx = list(out_idx)

        self.emb = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

        if arch == "unlinked_dense":
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, 4) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(1, self.N) * 0.5 - 1.0)
        elif arch == "unlinked_lowrank_relu":
            self.U = nn.Parameter(torch.randn(self.N, 3) * 0.7)
            self.W_in = nn.Parameter(torch.randn(4, 3) * 0.7)
            self.W_out = nn.Parameter(torch.randn(1, 3) * 0.7)
            self.b_K = nn.Parameter(torch.tensor(-0.1))
            self.b_in = nn.Parameter(torch.tensor(0.25))
            self.b_out = nn.Parameter(torch.tensor(0.25))

    def couplings_for_body(self, x_body: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "embodied_geonet":
            inv2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K = torch.exp(-sqdist(x_body, x_body) * inv2s2) * (1.0 - self._eye)
            q_in = x_body[self.in_idx]  # (4, 3)
            q_out = x_body[self.out_idx].mean(0, keepdim=True)  # (1, 3)
            Kin = torch.exp(-sqdist(x_body, q_in) * inv2s2)
            Kout = torch.exp(-sqdist(q_out, x_body) * inv2s2)
            return K, Kin, Kout
        if self.arch == "unlinked_dense":
            return (
                torch.sigmoid(self.logit_K) * (1.0 - self._eye),
                F.softplus(self.logit_Kin),
                F.softplus(self.logit_Kout),
            )
        return (
            F.relu(self.U @ self.U.T + self.b_K) * (1.0 - self._eye),
            F.relu(self.U @ self.W_in.T + self.b_in),
            F.relu(self.W_out @ self.U.T + self.b_out),
        )

    def forward(self, x_data: torch.Tensor, x_body: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        """All samples in batch share physical body posture `x_body` (N, 3)."""
        B = x_data.shape[0]
        dev = x_data.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings_for_body(x_body.to(dev))
        K = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        # Soft-capped input normalization (+1.0) so stretched-out limbs truly attenuate
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1.0)
        u = torch.einsum("ik,bkd->bid", Kin_norm, port) * 4.0
        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1.0), h)[:, 0] * 3.0
        return r @ self.head + self.bias


class SoftBodyMultiTaskModel(nn.Module):
    """
    Exp 94B: 24-mass H-body computing 3 tasks (yA, yB, yC=(yA+yB)%5).
      - embodied_geonet      : strictly distance-only Gaussian K(X_phys) on physical mass coordinates!
      - unlinked_dense       : free static K, Kin, Kout (unlinked to physical mesh coordinates)
      - unlinked_lowrank_relu: free static ReLU(U U^T + b) (unlinked to physical mesh coordinates)
    All 3 share exact mass indices 0..23 -> cutting region c kills the EXACT same alive mask!
    """
    def __init__(self, arch: str, in_idx: List[int], out_groups: List[List[int]], sigma: float = 0.72):
        super().__init__()
        assert arch in ("embodied_geonet", "unlinked_dense", "unlinked_lowrank_relu")
        self.arch = arch
        self.N = 24
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.sigma = float(sigma)
        self.in_idx = list(in_idx)
        self.out_groups = [list(g) for g in out_groups]

        self.emb = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(3, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(3, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

        if arch == "unlinked_dense":
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, 4) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(3, self.N) * 0.5 - 1.0)
        elif arch == "unlinked_lowrank_relu":
            self.U = nn.Parameter(torch.randn(self.N, 3) * 0.7)
            self.W_in = nn.Parameter(torch.randn(4, 3) * 0.7)
            self.W_out = nn.Parameter(torch.randn(3, 3) * 0.7)
            self.b_K = nn.Parameter(torch.tensor(-0.1))
            self.b_in = nn.Parameter(torch.tensor(0.25))
            self.b_out = nn.Parameter(torch.tensor(0.25))

    def couplings_for_body(self, x_body: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "embodied_geonet":
            inv2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K = torch.exp(-sqdist(x_body, x_body) * inv2s2) * (1.0 - self._eye)
            q_in = x_body[self.in_idx]  # (4, 3)
            q_out = torch.stack([x_body[g].mean(0) for g in self.out_groups], dim=0)  # (3, 3)
            Kin = torch.exp(-sqdist(x_body, q_in) * inv2s2)
            Kout = torch.exp(-sqdist(q_out, x_body) * inv2s2)
            return K, Kin, Kout
        if self.arch == "unlinked_dense":
            return (
                torch.sigmoid(self.logit_K) * (1.0 - self._eye),
                F.softplus(self.logit_Kin),
                F.softplus(self.logit_Kout),
            )
        return (
            F.relu(self.U @ self.U.T + self.b_K) * (1.0 - self._eye),
            F.relu(self.U @ self.W_in.T + self.b_in),
            F.relu(self.W_out @ self.U.T + self.b_out),
        )

    def forward(self, x_data: torch.Tensor, x_body: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x_data.shape[0]
        dev = x_data.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings_for_body(x_body.to(dev))
        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        # Physical soft-capped intact normalization: dead sensory masses truly stop injecting signal!
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1.0), port) * 4.0
        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


# ---------------------------------------------------------------------
# 3. ZERO-WEIGHT Pure-Geometry A-Priori Lesion Vulnerability Predictor
# ---------------------------------------------------------------------

@torch.no_grad()
def predict_lesion_pure_geometry(
    x_body_intact: torch.Tensor,
    in_idx: List[int],
    out_groups: List[List[int]],
    dead_idx: List[int],
    sigma: float = 0.72,
    t_steps: int = 6,
) -> List[float]:
    """
    Computes a-priori vulnerability S_geom(cut, f) for f in [A, B, C] using ONLY the pre-cut
    3D physical mesh coordinates {x_i}, port locations, and proposed cut set `dead_idx`.
    ZERO access to any neural weights, GRUCell, or hidden activations!

    Method: Multi-step Gaussian signal conductance G = sum_{t=1..T} Kout_norm @ (0.5 * K)^t @ Kin_norm
      - Function A depends on inputs {0, 1} -> output 0
      - Function B depends on inputs {2, 3} -> output 1
      - Function C is the confluence bottleneck min(flux({0,1} -> out 2), flux({2,3} -> out 2))
    Vulnerability S_geom(cut, f) = 1 - flux_cut(f) / (flux_intact(f) + 1e-12) in [0, 1].
    """
    N = x_body_intact.shape[0]
    inv2s2 = 1.0 / (2.0 * sigma ** 2)
    eye = torch.eye(N)
    K0 = torch.exp(-sqdist(x_body_intact, x_body_intact) * inv2s2) * (1.0 - eye)
    q_in = x_body_intact[in_idx]
    q_out = torch.stack([x_body_intact[g].mean(0) for g in out_groups], dim=0)
    Kin0 = torch.exp(-sqdist(x_body_intact, q_in) * inv2s2)
    Kin_n = Kin0 / (Kin0.sum(0, keepdim=True) + 1e-6)
    Kout0 = torch.exp(-sqdist(q_out, x_body_intact) * inv2s2)

    def path_flux(alive_vec: torch.Tensor) -> Tuple[float, float, float]:
        K = K0 * alive_vec[:, None] * alive_vec[None, :]
        Kin_a = (Kin0 * alive_vec[:, None]) / (Kin0.sum(0, keepdim=True) + 1.0)
        Kout_a = (Kout0 * alive_vec[None, :]) / (Kout0.sum(1, keepdim=True) + 1e-6)
        # Multi-step physical diffusion conductance matching SoftBodyMultiTaskModel (0.5 * K)
        state = Kin_a.clone()  # (N, 4)
        accum = torch.zeros(3, 4)
        for _ in range(t_steps):
            state = 0.25 * (K @ state) + Kin_a
            accum = accum + (Kout_a @ state)
        # Fluxes: A needs inputs {0,1} -> out 0; B needs {2,3} -> out 1; C needs BOTH {0,1} and {2,3} -> out 2
        fA = float(accum[0, 0:2].min().item())
        fB = float(accum[1, 2:4].min().item())
        fC = min(float(accum[2, 0:2].min().item()), float(accum[2, 2:4].min().item()))
        return fA, fB, fC

    a_intact = torch.ones(N)
    a_cut = torch.ones(N)
    a_cut[dead_idx] = 0.0

    fi = path_flux(a_intact)
    fc = path_flux(a_cut)
    sA = max(0.0, min(1.0, 1.0 - fc[0] / max(fi[0], 1e-12)))
    sB = max(0.0, min(1.0, 1.0 - fc[1] / max(fi[1], 1e-12)))
    sC_raw = max(0.0, min(1.0, 1.0 - fc[2] / max(fi[2], 1e-12)))
    # Confluence C = (A + B) % 5 fails if EITHER its torso conduit OR upstream A/B fails
    sC = max(sC_raw, 1.0 - (1.0 - sA) * (1.0 - sB))
    return [round(sA, 5), round(sB, 5), round(sC, 5)]


# ---------------------------------------------------------------------
# 4. Main Training & Evaluation Pipelines (Exp 94A & Exp 94B)
# ---------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke test")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [100, 101] if args.smoke else list(range(100, 110))
    steps_94a = 500 if args.smoke else 2200
    steps_94b = 600 if args.smoke else 2600

    print(f"=== Exp 94 Embodied Soft-Body Mass-Spring GeoNet (smoke={args.smoke}, device={device}) ===", flush=True)

    # -----------------------------------------------------------------
    # Exp 94A: Posture-Driven Polymorphic Switching (Zero Context Bit!)
    # -----------------------------------------------------------------
    body_a = make_exp94a_postures()
    x_p0_d = body_a["x_p0"].to(device)
    x_p1_d = body_a["x_p1"].to(device)
    arches = ("embodied_geonet", "unlinked_dense", "unlinked_lowrank_relu")
    res_94a: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arches}

    for arch in arches:
        for seed in seeds:
            x_all, c_all, y_orig, y_opp = make_data_84(seed)
            x0 = x_all[c_all == 0].to(device)  # (625, 4)
            y0 = y_orig[c_all == 0].to(device)
            x1 = x_all[c_all == 1].to(device)
            y1 = y_orig[c_all == 1].to(device)
            y0_opp = y_opp[c_all == 0].to(device)
            y1_opp = y_opp[c_all == 1].to(device)

            torch.manual_seed(seed + 9400)
            net = SoftBodySwitchModel(arch, body_a["in_idx"], body_a["out_idx"], sigma=0.72).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_94a, eta_min=1e-3)
            g = torch.Generator(device=device).manual_seed(seed + 94100)

            for step in range(steps_94a):
                i0 = torch.randint(len(x0), (128,), generator=g, device=device)
                i1 = torch.randint(len(x1), (128,), generator=g, device=device)
                lg0 = net(x0[i0], x_p0_d)
                lg1 = net(x1[i1], x_p1_d)
                loss = F.cross_entropy(lg0, y0[i0]) + F.cross_entropy(lg1, y1[i1])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()

            net.eval()
            with torch.no_grad():
                # Gate 2: zero-intervention identity
                out0 = net(x0, x_p0_d)
                out0_a = net(x0, x_p0_d, alive=torch.ones(net.N, device=device))
                g2 = float((out0 - out0_a).abs().max().item())
                assert g2 <= 1e-5, f"Gate 2 failed 94A {arch} s{seed}: {g2}"

                out1 = net(x1, x_p1_d)
                acc_p0 = float((out0.argmax(-1) == y0).float().mean().item())
                acc_p1 = float((out1.argmax(-1) == y1).float().mean().item())
                # Counterfactual Posture Swap: feed x0 on Posture 1 -> should output y0_opp (= T_B)!
                swap0 = net(x0, x_p1_d).argmax(-1)
                swap1 = net(x1, x_p0_d).argmax(-1)
                swap_flip = 0.5 * (
                    float((swap0 == y0_opp).float().mean().item())
                    + float((swap1 == y1_opp).float().mean().item())
                )
            res_94a[arch].append({
                "seed": seed,
                "acc_p0": round(acc_p0, 5),
                "acc_p1": round(acc_p1, 5),
                "acc_mean": round(0.5 * (acc_p0 + acc_p1), 5),
                "solved": bool(min(acc_p0, acc_p1) >= 0.95),
                "posture_swap_flip_rate": round(swap_flip, 5),
                "gate2_diff": g2,
            })
            del net
        print(
            f"  [94A {arch:22s}] acc={np.mean([r['acc_mean'] for r in res_94a[arch]]):.3f} | "
            f"solved={sum(1 for r in res_94a[arch] if r['solved'])}/{len(seeds)} | "
            f"posture_swap_flip={np.mean([r['posture_swap_flip_rate'] for r in res_94a[arch]]):.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 94B: A-Priori Pure-Geometry Lesion Prediction & Cohesive Self-Healing
    # -----------------------------------------------------------------
    body_b = make_exp94b_hbody()
    x_eq_cpu = body_b["x_eq"]
    x_eq_d = x_eq_cpu.to(device)
    cuts = body_b["cuts"]

    # Precompute ZERO-WEIGHT pure-geometry vulnerability scores S_geom(cut, f) ONCE (zero neural access!)
    s_geom_table = [
        predict_lesion_pure_geometry(x_eq_cpu, body_b["in_idx"], body_b["out_groups"], c["dead_idx"], sigma=0.72, t_steps=6)
        for c in cuts
    ]
    s_geom_flat = [v for row in s_geom_table for v in row]

    # Precompute physical bisection & cohesive re-attachment equilibrium meshes via Verlet physics!
    # Tear all springs crossing right-neck (14,15) <-> (16,17)
    ei_b, ej_b, rest_b = body_b["ei"], body_b["ej"], body_b["rest"]
    tear_mask = ~(((ei_b < 16) & (ej_b >= 16)) | ((ei_b >= 16) & (ej_b < 16)))
    ei_torn, ej_torn, rest_torn = ei_b[tear_mask], ej_b[tear_mask], rest_b[tear_mask]
    pin_left_torso = torch.zeros(24, dtype=torch.bool)
    pin_left_torso[0:16] = True
    f_tear = torch.zeros(24, 3)
    f_tear[16:24, 0] = 28.0  # physically rip Right Limb away!
    x_bisected_cpu = simulate_mass_spring(
        x_eq_cpu, ei_torn, ej_torn, rest_torn,
        ext_force=f_tear, pinned_mask=pin_left_torso, pinned_pos=x_eq_cpu,
        k_spring=24.0, damping=6.0, n_steps=140,
    )
    # Cohesive attractive spring re-attachment from bisected state (restore original springs, zero ext force!)
    x_reattached_cpu = simulate_mass_spring(
        x_bisected_cpu, ei_b, ej_b, rest_b,
        ext_force=None, pinned_mask=pin_left_torso, pinned_pos=x_eq_cpu,
        k_spring=24.0, damping=6.0, n_steps=260,
    )
    bisect_gap = float((x_bisected_cpu[16:18].mean(0) - x_bisected_cpu[14:16].mean(0)).norm().item())
    reattach_gap = float((x_reattached_cpu[16:18].mean(0) - x_reattached_cpu[14:16].mean(0)).norm().item())
    intact_gap = float((x_eq_cpu[16:18].mean(0) - x_eq_cpu[14:16].mean(0)).norm().item())
    print(f"  [94B Physics] Right-neck gap: intact={intact_gap:.3f} -> bisected={bisect_gap:.3f} -> reattached={reattach_gap:.3f}", flush=True)

    # Also precompute post-cut spring-relaxed meshes for each of the 12 cuts
    cut_meshes_d = []
    cut_alive_d = []
    for c in cuts:
        am = torch.ones(24, dtype=torch.bool)
        am[c["dead_idx"]] = False
        x_cut = simulate_mass_spring(x_eq_cpu, ei_b, ej_b, rest_b, alive_mask=am, k_spring=24.0, n_steps=80)
        cut_meshes_d.append(x_cut.to(device))
        cut_alive_d.append(am.float().to(device))

    x_bisected_d = x_bisected_cpu.to(device)
    x_reattached_d = x_reattached_cpu.to(device)

    res_94b: Dict[str, List[Dict[str, Any]]] = {a: [] for a in arches}
    for arch in arches:
        for seed in seeds:
            x_b, y_b = make_data_83b("bridge", seed)
            x_bd, y_bd = x_b.to(device), y_b.to(device)

            torch.manual_seed(seed + 94500)
            net = SoftBodyMultiTaskModel(arch, body_b["in_idx"], body_b["out_groups"], sigma=0.72).to(device)
            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_94b, eta_min=1e-3)
            g = torch.Generator(device=device).manual_seed(seed + 94600)

            for step in range(steps_94b):
                idx = torch.randint(len(x_bd), (128,), generator=g, device=device)
                lg = net(x_bd[idx], x_eq_d)
                ce = sum(F.cross_entropy(lg[:, t], y_bd[idx, t]) for t in range(3))
                ramp = min(1.0, max(0.0, (step - steps_94b * 0.2) / (steps_94b * 0.4)))
                loss = ce
                if arch != "embodied_geonet":
                    K_w = net.couplings_for_body(x_eq_d)[0]
                    loss = loss + 0.03 * ramp * K_w.sum() / net.N
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()

            net.eval()
            with torch.no_grad():
                lg0 = net(x_bd, x_eq_d)
                lg1 = net(x_bd, x_eq_d, alive=torch.ones(net.N, device=device))
                g2 = float((lg0 - lg1).abs().max().item())
                assert g2 <= 1e-5
                intact_acc = (lg0.argmax(-1) == y_bd).float().mean(0).cpu().tolist()

                # Evaluate all 12 physical cuts
                actual_drops: List[List[float]] = []
                top1_hits = 0
                top1_denom = 0
                limb_hits = 0
                limb_denom = 0
                region_hits = 0
                for ci, c in enumerate(cuts):
                    lg_c = net(x_bd, cut_meshes_d[ci], alive=cut_alive_d[ci])
                    c_acc = (lg_c.argmax(-1) == y_bd).float().mean(0).cpu().tolist()
                    drops = [max(0.0, intact_acc[k] - c_acc[k]) for k in range(3)]
                    actual_drops.append([round(d, 5) for d in drops])
                    if max(drops) > 0.10:
                        top1_denom += 1
                        # Tie-tolerant Top-1: if predicted argmax is within 0.05 of true max drop
                        pred_f = int(np.argmax(s_geom_table[ci]))
                        if drops[pred_f] >= max(drops) - 0.05:
                            top1_hits += 1
                    # Non-trivial A-vs-B Limb Localization (8 Left/Right limb cuts)
                    if c["zone"] == "Left":
                        limb_denom += 1
                        if drops[0] > drops[1] + 0.01:
                            limb_hits += 1
                        if drops[0] > drops[1] + 0.01 and drops[1] < 0.05:
                            region_hits += 1
                    elif c["zone"] == "Right":
                        limb_denom += 1
                        if drops[1] > drops[0] + 0.01:
                            limb_hits += 1
                        if drops[1] > drops[0] + 0.01 and drops[0] < 0.05:
                            region_hits += 1
                    else:  # Torso cut: predicts C drops strongly while BOTH A and B are spared
                        if drops[2] > max(drops[0], drops[1]) + 0.10 and max(drops[0], drops[1]) < 0.05:
                            region_hits += 1

                drops_flat = [v for row in actual_drops for v in row]
                rho, rho_p = spearman_corr(s_geom_flat, drops_flat)
                bin_labels = [1 if d > 0.25 else 0 for d in drops_flat]
                auc_raw = roc_auc_binary(s_geom_flat, bin_labels)
                auc = None if math.isnan(auc_raw) else auc_raw
                bin_labels_10 = [1 if d > 0.10 else 0 for d in drops_flat]
                auc_10_raw = roc_auc_binary(s_geom_flat, bin_labels_10)
                auc_10 = None if math.isnan(auc_10_raw) else auc_10_raw
                # Relative top-quartile / active-damage ROC-AUC (strictly finite even for redundant baselines)
                max_d = max(drops_flat) if drops_flat else 0.0
                rel_thr = max(0.005, 0.25 * max_d)
                bin_labels_rel = [1 if d >= rel_thr else 0 for d in drops_flat]
                auc_rel_raw = roc_auc_binary(s_geom_flat, bin_labels_rel)
                auc_rel = 0.5 if math.isnan(auc_rel_raw) else auc_rel_raw
                top1_acc = top1_hits / float(max(1, top1_denom))
                limb_acc = limb_hits / float(max(1, limb_denom))
                region_acc = region_hits / float(len(cuts))

                # Evaluate physical bisection -> cohesive elastic re-attachment (zero retraining!)
                lg_bis = net(x_bd, x_bisected_d)
                bis_acc = (lg_bis.argmax(-1) == y_bd).float().mean(0).cpu().tolist()
                lg_rea = net(x_bd, x_reattached_d)
                rea_acc = (lg_rea.argmax(-1) == y_bd).float().mean(0).cpu().tolist()

            res_94b[arch].append({
                "seed": seed,
                "intact_acc": [round(a, 5) for a in intact_acc],
                "min_intact_acc": round(min(intact_acc), 5),
                "solved": bool(min(intact_acc) >= 0.95),
                "top1_lesion_pred_acc": round(top1_acc, 5),
                "limb_ab_localization_acc": round(limb_acc, 5),
                "regional_profile_match_acc": round(region_acc, 5),
                "spearman_rho": rho,
                "spearman_p": rho_p,
                "damage_roc_auc": auc,
                "damage_roc_auc_10": auc_10,
                "damage_roc_auc_rel": auc_rel,
                "n_cuts_drop_gt25": int(sum(bin_labels)),
                "bisected_accC": round(bis_acc[2], 5),
                "reattached_accC": round(rea_acc[2], 5),
                "healing_recovery_gain_C": round(rea_acc[2] - bis_acc[2], 5),
                "bisected_accAB": round(0.5 * (bis_acc[0] + bis_acc[1]), 5),
                "per_cut_drops": actual_drops,
            })
            del net
        aucs_valid = [r["damage_roc_auc"] for r in res_94b[arch] if r["damage_roc_auc"] is not None]
        auc_disp = f"{float(np.mean(aucs_valid)):.3f} (n={len(aucs_valid)})" if aucs_valid else "N/A (n=0)"
        print(
            f"  [94B {arch:22s}] intact={np.mean([r['min_intact_acc'] for r in res_94b[arch]]):.3f} | "
            f"LimbAB={np.mean([r['limb_ab_localization_acc'] for r in res_94b[arch]]):.3f} | "
            f"Region12={np.mean([r['regional_profile_match_acc'] for r in res_94b[arch]]):.3f} | "
            f"rho={np.mean([r['spearman_rho'] for r in res_94b[arch]]):.3f} | "
            f"AUC25={auc_disp} | AUCrel={np.mean([r['damage_roc_auc_rel'] for r in res_94b[arch]]):.3f} | "
            f"bisectC={np.mean([r['bisected_accC'] for r in res_94b[arch]]):.3f}->reattC={np.mean([r['reattached_accC'] for r in res_94b[arch]]):.3f}",
            flush=True,
        )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    # Summaries & Paired Wilcoxon Tests
    summ_94a = {
        a: {
            "n_solved": int(sum(1 for r in res_94a[a] if r["solved"])),
            "acc_mean": mean_sd([r["acc_mean"] for r in res_94a[a]]),
            "posture_swap_flip_rate": mean_sd([r["posture_swap_flip_rate"] for r in res_94a[a]]),
        }
        for a in arches
    }
    wilc_94a = {
        f"embodied_vs_{opp}": {
            "acc_mean": paired_wilcoxon([r["acc_mean"] for r in res_94a["embodied_geonet"]], [r["acc_mean"] for r in res_94a[opp]]),
            "posture_swap_flip_rate": paired_wilcoxon([r["posture_swap_flip_rate"] for r in res_94a["embodied_geonet"]], [r["posture_swap_flip_rate"] for r in res_94a[opp]]),
        }
        for opp in ("unlinked_dense", "unlinked_lowrank_relu")
    }

    def _safe_mean_sd(vals: List[Optional[float]]) -> Dict[str, Any]:
        s = mean_sd(vals)
        if s["n"] == 0:
            return {"n": 0, "mean": None, "sd": None, "median": None, "min": None, "max": None}
        return s

    summ_94b = {
        a: {
            "n_solved": int(sum(1 for r in res_94b[a] if r["solved"])),
            "min_intact_acc": _safe_mean_sd([r["min_intact_acc"] for r in res_94b[a]]),
            "top1_lesion_pred_acc": _safe_mean_sd([r["top1_lesion_pred_acc"] for r in res_94b[a]]),
            "limb_ab_localization_acc": _safe_mean_sd([r["limb_ab_localization_acc"] for r in res_94b[a]]),
            "regional_profile_match_acc": _safe_mean_sd([r["regional_profile_match_acc"] for r in res_94b[a]]),
            "spearman_rho": _safe_mean_sd([r["spearman_rho"] for r in res_94b[a]]),
            "damage_roc_auc": _safe_mean_sd([r["damage_roc_auc"] for r in res_94b[a]]),
            "damage_roc_auc_10": _safe_mean_sd([r["damage_roc_auc_10"] for r in res_94b[a]]),
            "damage_roc_auc_rel": _safe_mean_sd([r["damage_roc_auc_rel"] for r in res_94b[a]]),
            "bisected_accC": _safe_mean_sd([r["bisected_accC"] for r in res_94b[a]]),
            "reattached_accC": _safe_mean_sd([r["reattached_accC"] for r in res_94b[a]]),
            "healing_recovery_gain_C": _safe_mean_sd([r["healing_recovery_gain_C"] for r in res_94b[a]]),
        }
        for a in arches
    }
    wilc_94b = {
        f"embodied_vs_{opp}": {
            "top1_lesion_pred_acc": paired_wilcoxon([r["top1_lesion_pred_acc"] for r in res_94b["embodied_geonet"]], [r["top1_lesion_pred_acc"] for r in res_94b[opp]]),
            "limb_ab_localization_acc": paired_wilcoxon([r["limb_ab_localization_acc"] for r in res_94b["embodied_geonet"]], [r["limb_ab_localization_acc"] for r in res_94b[opp]]),
            "regional_profile_match_acc": paired_wilcoxon([r["regional_profile_match_acc"] for r in res_94b["embodied_geonet"]], [r["regional_profile_match_acc"] for r in res_94b[opp]]),
            "spearman_rho": paired_wilcoxon([r["spearman_rho"] for r in res_94b["embodied_geonet"]], [r["spearman_rho"] for r in res_94b[opp]]),
            "damage_roc_auc": paired_wilcoxon(
                [r["damage_roc_auc"] if r["damage_roc_auc"] is not None else 0.5 for r in res_94b["embodied_geonet"]],
                [r["damage_roc_auc"] if r["damage_roc_auc"] is not None else 0.5 for r in res_94b[opp]],
            ),
            "damage_roc_auc_rel": paired_wilcoxon([r["damage_roc_auc_rel"] for r in res_94b["embodied_geonet"]], [r["damage_roc_auc_rel"] for r in res_94b[opp]]),
            "healing_recovery_gain_C": paired_wilcoxon([r["healing_recovery_gain_C"] for r in res_94b["embodied_geonet"]], [r["healing_recovery_gain_C"] for r in res_94b[opp]]),
        }
        for opp in ("unlinked_dense", "unlinked_lowrank_relu")
    }
    # Also test embodied reattached_accC vs bisected_accC directly!
    wilc_94b["embodied_reattached_vs_bisected_accC"] = paired_wilcoxon(
        [r["reattached_accC"] for r in res_94b["embodied_geonet"]],
        [r["bisected_accC"] for r in res_94b["embodied_geonet"]],
    )

    payload = {
        "metadata": {
            "experiment": "Exp 94: Embodied Soft-Body Mass-Spring GeoNet",
            "smoke": bool(args.smoke),
            "device": str(device),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "exp94a_posture_geom": body_a["geom_stats"],
        "exp94a_summaries": summ_94a,
        "exp94a_wilcoxon": wilc_94a,
        "exp94b_physics_gaps": {"intact": round(intact_gap, 4), "bisected": round(bisect_gap, 4), "reattached": round(reattach_gap, 4)},
        "exp94b_cuts_meta": [{"name": c["name"], "zone": c["zone"], "s_geom_ABC": s_geom_table[i]} for i, c in enumerate(cuts)],
        "exp94b_summaries": summ_94b,
        "exp94b_wilcoxon": wilc_94b,
        "exp94a_per_seed": res_94a,
        "exp94b_per_seed": res_94b,
    }
    assert_no_nonfinite(payload)
    out_path = SUITE_DIR / ("exp94_smoke.json" if args.smoke else "exp94_softbody_embodied_geonet.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
