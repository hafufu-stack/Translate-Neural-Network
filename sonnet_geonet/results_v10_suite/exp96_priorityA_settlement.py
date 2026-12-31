"""
Experiment 96 (Priority A Peer-Review Settlement, n = 10 seeds):
Resolves all 3 methodological critiques identified after V10 Exp 92-95:
  - Exp 96A-1 (Continuous Delta Phase-Transition Sweep):
      GeoNet-Sheet (sigma_old=0.6, sigma_c=1.0, 39p, unmasked) at M in {8, 16} across
      Delta in {1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0}, measuring cross-block leakage
      (cross_mean_abs, cross_fro_norm), all-M coexistence, accC, and causal Grafting IIA.
  - Exp 96A-2 (StrictCone tau >= 0.05 & Block-Orthogonal Subspace r = 3M vs O(1) GeoNet):
      Trains native 18-element `LowRank-ReLU-StrictCone` (tau = 0.05 + 0.85*sigmoid >= 0.05,
      20/20 verified at acc == 1.0000 under Gate 3), then compares:
        (1) LowRank-ReLU-StrictCone-r3 (compact S^2, 43p bridge),
        (2) LowRank-ReLU-BlockOrtho (r = 3M, zero manual block masks, exact 0.0 cross-blocks
            via orthogonal 3D subspaces, bridge coupling = 39M + 4 -> 628p at M=16, O(M)),
        (3) GeoNet-Sheet-Expand (d=3 fixed, Delta=5.0, constant 39p bridge, O(1))
      across M in {2, 4, 6, 8, 12, 16}.
  - Exp 96B (Exp 93C Outer-Ring Horizon Fix: Task-Agnostic Coarse-to-Fine Growth Cone):
      2 x 2 factorial on M16_Full625 (4x4 2D cortical grid, 14 stochastic distractors,
      blind center init): {Fixed sigma_ext=0.6 vs. Coarse-to-Fine sigma_ext: 2.0 -> 0.6}
      x {Fixed Step-300 L1 ramp vs. Activity-Dependent Critical-Window L1 gate}
      at both 1,500 and 2,500 steps (n=10 seeds: overall, inner-4, outer-6).
  - Exp 96C (Fair Body-Informed Controls for Exp 94A & Physical-Wire Tradeoff for Exp 94B):
      * 96C-1: Embodied-GeoNet (0p proprioceptive bus) vs.
          - Body-Informed-DenseGRU-WorldXYZ (x_body in R^72 projected to GRU)
          - Body-Informed-LowRank-ReLU-WorldXYZ (x_body in R^72 projected to GRU)
          - Body-Informed-DenseGRU-InternalStrain (SE(3)-invariant spring elongations dl in R^E)
        evaluated under (i) Clean postures P0/P1, (ii) Unseen global 3D rigid SE(3) transforms,
        and (iii) 50% dropout + noise on the proprioceptive sensor bus.
      * 96C-2: Fair physical-wire comparison on Exp 94B bisection (gap 0.90 -> 16.57 -> 0.90):
        Embodied-GeoNet vs. Virtual-Wire-DenseGRU vs. Physical-Wire-DenseGRU (d > 3.0 snap,
        blind spatial rewiring vs. oracle index restoration).

Strict Asset Protection:
  - Read-Only reuse of existing specialists (`results_grafting_and_topk/ckpts_stage2/`) and
    existing Exp 93/94 modules. NEVER modifies V8/V9 papers or Exp 92-95 JSONs.
  - All outputs written & fsynced strictly under `sonnet_geonet/results_v10_suite/`.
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
PREV_DEV_DIR = SONNET_DIR / "results_dev_grafting_and_switch"
GRAFT_DIR = SONNET_DIR / "results_grafting_and_topk"
V9_DIR = SONNET_DIR / "results_v9_final_gate"

for p in (str(REPO_DIR), str(PREV_DEV_DIR), str(GRAFT_DIR), str(V9_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from dev_grafting_core import (
    TASK_SEED,
    IN_PORT_GAIN,
    OUT_PORT_GAIN,
    make_data_83b,
    sqdist,
    load_readonly_specialist,
    rotation_align_vec_to_axis,
)
from src.tnn_v18_whitebox.geonet_extended import make_data_84
from stageB_cortical_sheet_final import (
    make_cortical_grid_pins,
    get_grid_target_pair,
    pairwise_draw_agreement,
)
from exp93_relu_lowrank_continual_and_critical_window import (
    make_expanding_sheet_centers,
    align_lowrank_multi_so_r,
    _get_tbl_AB,
    _sample_sheet_inputs,
    _compute_sheet_targets,
    precompute_25_socket5d_any,
    _assemble_pin_probs_dev,
    B1_SIGMA_OLD,
    B1_SIGMA_C,
    EVAL_DRAWS,
    P_MOD,
)
from exp94_softbody_embodied_geonet import (
    make_exp94a_postures,
    make_exp94b_hbody,
    simulate_mass_spring,
    SoftBodySwitchModel,
    SoftBodyMultiTaskModel,
)
from v10_common import (
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
)

CKPT_SPEC_DIR = SUITE_DIR / "ckpts_exp96_specs"
RUN_CACHE_DIR = SUITE_DIR / "runs_exp96"


# ---------------------------------------------------------------------
# 1. Exp 96A: StrictCone (tau >= 0.05) Specialist & Sheet Models
# ---------------------------------------------------------------------

class StrictConeSpecialist(nn.Module):
    """
    18-element specialist with strictly positive cosine cutoff tau >= 0.05:
      tau = 0.05 + 0.85 * sigmoid(raw_tau) in [0.05, 0.90]
      K = softplus(g) * ReLU(u_hat @ u_hat^T - tau) * (1 - I)
    Guarantees that orthogonal subspaces (u_a^T u_b == 0) have EXACT 0.0 coupling
    without any manual block masks!
    """
    def __init__(self, rank: int = 3, n_elem: int = 18, d_hidden: int = 20, t_mp: int = 6):
        super().__init__()
        self.family = "lowrank_relu_strict_cone"
        self.rank = int(rank)
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = 2
        self.n_out = 1
        self.P = P_MOD

        self.U = nn.Parameter(torch.randn(self.N, self.rank) * 0.7)
        self.W_in = nn.Parameter(torch.randn(self.n_in, self.rank) * 0.7)
        self.W_out = nn.Parameter(torch.randn(self.n_out, self.rank) * 0.7)
        self.raw_tau_K = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
        self.raw_tau_in = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.raw_tau_out = nn.Parameter(torch.tensor(-0.5, dtype=torch.float32))
        self.g_K = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))
        self.g_in = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))
        self.g_out = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def get_taus(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tK = 0.05 + 0.85 * torch.sigmoid(self.raw_tau_K)
        tIn = 0.05 + 0.85 * torch.sigmoid(self.raw_tau_in)
        tOut = 0.05 + 0.85 * torch.sigmoid(self.raw_tau_out)
        return tK, tIn, tOut

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        tK, tIn, tOut = self.get_taus()
        u_h = F.normalize(self.U, dim=-1, eps=1e-6)
        wi_h = F.normalize(self.W_in, dim=-1, eps=1e-6)
        wo_h = F.normalize(self.W_out, dim=-1, eps=1e-6)
        K = F.softplus(self.g_K) * F.relu(u_h @ u_h.T - tK) * (1.0 - self._eye)
        Kin = F.softplus(self.g_in) * F.relu(u_h @ wi_h.T - tIn)
        Kout = F.softplus(self.g_out) * F.relu(wo_h @ u_h.T - tOut)
        return K, Kin, Kout

    def forward(self, x2: torch.Tensor) -> torch.Tensor:
        B = x2.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x2[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * IN_PORT_GAIN
        h = torch.zeros(B, self.N, self.D, device=x2.device, dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * OUT_PORT_GAIN
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


def get_or_train_strict_cone(role: str, gidx: int, steps: int = 2500, device: torch.device = torch.device("cuda")) -> StrictConeSpecialist:
    CKPT_SPEC_DIR.mkdir(parents=True, exist_ok=True)
    ck = CKPT_SPEC_DIR / f"spec_strict_cone_r3_{role}_g{gidx}.pt"
    net = StrictConeSpecialist(rank=3)
    if ck.exists():
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        net.eval()
        return net

    x, y = make_data_83b("bridge", TASK_SEED)
    x2 = (x[:, 0:2] if role == "A" else x[:, 2:4]).to(device)
    y1 = (y[:, 0] if role == "A" else y[:, 1]).to(device)
    base_seed = (1300 + gidx) if role == "A" else (1400 + gidx)

    for attempt in range(4):
        seed = base_seed + 1000 * attempt
        torch.manual_seed(seed)
        net = StrictConeSpecialist(rank=3).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
        g = torch.Generator(device=device).manual_seed(seed + 777)
        for step in range(steps):
            idx = torch.randint(len(x2), (128,), generator=g, device=device)
            logits = net(x2[idx])[:, 0]
            ce = F.cross_entropy(logits, y1[idx])
            K = net.couplings()[0]
            ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
            loss = ce + 0.03 * ramp * K.sum() / net.N
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
        net.cpu()
        net.eval()
        with torch.no_grad():
            acc = float((net(x2.cpu()).argmax(-1)[:, 0] == y1.cpu()).float().mean().item())
        if acc >= 0.999:
            fsync_save_state(ck, net.state_dict())
            return net
    raise RuntimeError(f"Gate 3 StrictCone specialist failed: {role} g{gidx} acc={acc}")


class SheetExp96A(nn.Module):
    """
    Unified vectorized single-sheet model supporting:
      - 'GeoNet-Delta'    : SE(3) lattice with configurable minimum spacing `delta` (39p bridge, O(1))
      - 'StrictCone-r3'   : Fixed r=3 compact S^2 placement with tau >= 0.05 (43p bridge, O(1))
      - 'BlockOrtho-r3M'  : Mutual orthogonal 3D subspaces in R^{3M} with tau >= 0.05
                            (ZERO manual block mask! exact 0.0 cross-blocks; bridge = 39M + 4, O(M))
    """
    def __init__(self, mode: str, specs: List[nn.Module], graft_seed: int, delta: float = 5.0):
        super().__init__()
        assert mode in ("GeoNet-Delta", "StrictCone-r3", "BlockOrtho-r3M")
        self.mode = mode
        self.M = len(specs)
        self.N_old = 18 * self.M
        self.N_C = 12
        self.N_tot = self.N_old + self.N_C
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.sigma_old = B1_SIGMA_OLD
        self.sigma_c = B1_SIGMA_C
        self.r_min = 0.35
        self.delta = float(delta)
        self.rank = 3 * self.M if mode == "BlockOrtho-r3M" else 3

        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye_old", torch.eye(self.N_old), persistent=False)
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

        if mode == "GeoNet-Delta":
            centers = make_expanding_sheet_centers(self.M, spacing=self.delta)
            self.box = float(centers.abs().max().item()) + 2.5
            midpoint = 0.5 * (centers[0] + centers[1])
            pos_l, qin_l, qout_l = [], [], []
            for m_i, sp in enumerate(specs):
                ctr = sp.pos.detach().mean(0, keepdim=True)
                p = sp.pos.detach() - ctr
                qi = sp.qin.detach() - ctr
                qo = sp.qout.detach() - ctr
                tgt_dir = midpoint - centers[m_i]
                if float(tgt_dir.norm().item()) < 1e-4:
                    tgt_dir = torch.tensor([1.0, 0.0, 0.0])
                Rot = rotation_align_vec_to_axis(qo[0], tgt_dir)
                sh = centers[m_i : m_i + 1]
                pos_l.append(p @ Rot.T + sh)
                qin_l.append(qi @ Rot.T + sh)
                qout_l.append(qo @ Rot.T + sh)
            pos_old = torch.cat(pos_l, dim=0)
            qin_old = torch.cat(qin_l, dim=0)
            qout_old = torch.cat(qout_l, dim=0)
            self.register_buffer("pos_old", pos_old)
            inv2s2 = 1.0 / (2.0 * self.sigma_old ** 2)
            K_old = torch.exp(-sqdist(pos_old, pos_old) * inv2s2) * (1.0 - self._eye_old)
            Kin_old = torch.exp(-sqdist(pos_old, qin_old) * inv2s2)
            Kout_old = torch.exp(-sqdist(qout_old, pos_old) * inv2s2)
            self.pos_C = nn.Parameter(midpoint[None, :] + (torch.rand(self.N_C, 3) * 2.0 - 1.0) * 0.4)
            self.qout_C = nn.Parameter(midpoint[None, :] + (torch.rand(1, 3) * 2.0 - 1.0) * 0.4)

        elif mode == "StrictCone-r3":
            self.box = 0.0
            # Fair O(3) minimum-crosstalk alignment using StrictCone's exact positive tau
            Qs = self._align_strict_cone_o3(specs, seed=7000 + 100 * self.M + graft_seed)
            U_h = torch.cat([F.normalize(sp.U.detach() @ Qs[m], dim=-1, eps=1e-6) for m, sp in enumerate(specs)], dim=0)
            Win_h = torch.cat([F.normalize(sp.W_in.detach() @ Qs[m], dim=-1, eps=1e-6) for m, sp in enumerate(specs)], dim=0)
            Wout_h = torch.cat([F.normalize(sp.W_out.detach() @ Qs[m], dim=-1, eps=1e-6) for m, sp in enumerate(specs)], dim=0)
            self.register_buffer("U_old_hat", U_h)
            K_old, Kin_old, Kout_old = self._build_cone_sheet_couplings(specs, U_h, Win_h, Wout_h)
            self.U_C = nn.Parameter(torch.randn(self.N_C, 3) * 0.7)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.7)
            self.raw_tau_C = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_tau_out_C = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
            self.g_C = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))
            self.g_out_C = nn.Parameter(torch.tensor(0.6, dtype=torch.float32))

        else:  # BlockOrtho-r3M (r = 3M, ZERO manual masks!)
            self.box = 0.0
            r_tot = 3 * self.M
            U_h = torch.zeros(self.N_old, r_tot)
            Win_h = torch.zeros(2 * self.M, r_tot)
            Wout_h = torch.zeros(self.M, r_tot)
            for m, sp in enumerate(specs):
                rsl = slice(3 * m, 3 * (m + 1))
                U_h[18 * m : 18 * (m + 1), rsl] = F.normalize(sp.U.detach(), dim=-1, eps=1e-6)
                Win_h[2 * m : 2 * (m + 1), rsl] = F.normalize(sp.W_in.detach(), dim=-1, eps=1e-6)
                Wout_h[m : m + 1, rsl] = F.normalize(sp.W_out.detach(), dim=-1, eps=1e-6)
            self.register_buffer("U_old_hat", U_h)
            K_old, Kin_old, Kout_old = self._build_cone_sheet_couplings(specs, U_h, Win_h, Wout_h)
            # Fair docking-site init mirroring GeoNet's midpoint(S0,S1) docking protocol (Gate 3!):
            # Every element of Bridge C has positive projection onto BOTH S0's readout direction (dims 0..2)
            # and S1's readout direction (dims 3..5) so K_CC is connected AND both S0, S1 couple immediately,
            # while orthogonal distractors S_2..S_{M-1} start at ~0.0!
            w0_dir = F.normalize(specs[0].W_out.detach()[0], dim=-1, eps=1e-6)
            w1_dir = F.normalize(specs[1].W_out.detach()[0], dim=-1, eps=1e-6)
            u_c_init = torch.randn(self.N_C, r_tot) * (0.08 / math.sqrt(r_tot))
            u_c_init[:, 0:3] = 0.70 * w0_dir[None, :] + torch.randn(self.N_C, 3) * 0.25
            u_c_init[:, 3:6] = 0.70 * w1_dir[None, :] + torch.randn(self.N_C, 3) * 0.25
            self.U_C = nn.Parameter(u_c_init)
            w_out_init = torch.randn(1, r_tot) * (0.08 / math.sqrt(r_tot))
            w_out_init[0, 0:6] = u_c_init[:, 0:6].mean(0)
            self.W_out_C = nn.Parameter(w_out_init)
            self.raw_tau_C = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_tau_out_C = nn.Parameter(torch.tensor(-0.1, dtype=torch.float32))
            self.g_C = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))
            self.g_out_C = nn.Parameter(torch.tensor(0.8, dtype=torch.float32))

        # Measure exact cross-specialist block leakage BEFORE storing frozen buffers
        cross_mask = torch.ones(self.N_old, self.N_old, dtype=torch.bool)
        for m_i in range(self.M):
            sl = slice(18 * m_i, 18 * (m_i + 1))
            cross_mask[sl, sl] = False
        k_cross = K_old[cross_mask]
        self.cross_zero_frac = float((k_cross == 0.0).float().mean().item())
        self.cross_mean_abs = float(k_cross.abs().mean().item())
        self.cross_fro_norm = float(torch.linalg.norm(k_cross).item())
        if mode == "BlockOrtho-r3M":
            assert self.cross_zero_frac == 1.0 and self.cross_fro_norm == 0.0, (
                f"BlockOrtho-r3M non-zero cross-block leak! zero={self.cross_zero_frac}, fro={self.cross_fro_norm}"
            )

        self.register_buffer("K_old", K_old)
        self.register_buffer("Kin_old_norm", Kin_old / (Kin_old.sum(0, keepdim=True) + 1e-6))
        self.register_buffer("Kout_old_norm", Kout_old / (Kout_old.sum(1, keepdim=True) + 1e-6))

        # Stacked frozen buffers for exact loop-free vectorized GPU evaluation of all M specialists
        self.register_buffer("_emb_cat", torch.cat([sp.emb.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_W_msg", torch.stack([sp.msg.weight.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_W_ih", torch.stack([sp.cell.weight_ih.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_b_ih", torch.stack([sp.cell.bias_ih.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_W_hh", torch.stack([sp.cell.weight_hh.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_b_hh", torch.stack([sp.cell.bias_hh.detach() for sp in specs], dim=0), persistent=False)
        self.register_buffer("_head_cat", torch.stack([sp.head.detach()[0] for sp in specs], dim=0), persistent=False)
        self.register_buffer("_bias_cat", torch.stack([sp.bias.detach()[0] for sp in specs], dim=0), persistent=False)
        self.register_buffer("_port_ar", torch.arange(2 * self.M, dtype=torch.long), persistent=False)

    @staticmethod
    def _build_cone_sheet_couplings(
        specs: List[nn.Module],
        U_h: torch.Tensor,
        Win_h: torch.Tensor,
        Wout_h: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = len(specs)
        N_old = 18 * M
        K_old = torch.zeros(N_old, N_old)
        Kin_old = torch.zeros(N_old, 2 * M)
        Kout_old = torch.zeros(M, N_old)
        taus_K, taus_in, taus_out = [], [], []
        gs_K, gs_in, gs_out = [], [], []
        for sp in specs:
            tK, tIn, tOut = sp.get_taus()
            taus_K.append(float(tK.item()))
            taus_in.append(float(tIn.item()))
            taus_out.append(float(tOut.item()))
            gs_K.append(float(F.softplus(sp.g_K).item()))
            gs_in.append(float(F.softplus(sp.g_in).item()))
            gs_out.append(float(F.softplus(sp.g_out).item()))
        for a in range(M):
            sl_a = slice(18 * a, 18 * (a + 1))
            for b in range(M):
                sl_b = slice(18 * b, 18 * (b + 1))
                tau_ab = taus_K[a] if a == b else 0.5 * (taus_K[a] + taus_K[b])
                g_ab = gs_K[a] if a == b else 0.5 * (gs_K[a] + gs_K[b])
                K_old[sl_a, sl_b] = g_ab * F.relu(U_h[sl_a] @ U_h[sl_b].T - tau_ab)
            Kin_old[:, 2 * a : 2 * (a + 1)] = gs_in[a] * F.relu(U_h @ Win_h[2 * a : 2 * (a + 1)].T - taus_in[a])
            Kout_old[a : a + 1, :] = gs_out[a] * F.relu(Wout_h[a : a + 1] @ U_h.T - taus_out[a])
        K_old = K_old * (1.0 - torch.eye(N_old))
        return K_old, Kin_old, Kout_old

    @staticmethod
    @torch.no_grad()
    def _align_strict_cone_o3(specs: List[nn.Module], seed: int, n_trials: int = 220) -> List[torch.Tensor]:
        M = len(specs)
        gen = torch.Generator().manual_seed(seed)
        Us = [F.normalize(sp.U.detach().float(), dim=-1, eps=1e-6) for sp in specs]
        taus = [float(sp.get_taus()[0].item()) for sp in specs]
        gs = [float(F.softplus(sp.g_K).item()) for sp in specs]
        best_Qs = [torch.eye(3) for _ in range(M)]
        best_U = [u.clone() for u in Us]
        trials_m = max(14, n_trials // max(1, M))
        for _pass in range(2):
            for m in range(M):
                for _ in range(trials_m):
                    A = torch.randn(3, 3, generator=gen)
                    Q, R = torch.linalg.qr(A)
                    Q = Q * torch.sign(torch.diag(R))[None, :]
                    cand_u = Us[m] @ Q
                    old_c, new_c = 0.0, 0.0
                    for j in range(M):
                        if j == m:
                            continue
                        g_mj = 0.5 * (gs[m] + gs[j])
                        t_mj = 0.5 * (taus[m] + taus[j])
                        k0 = g_mj * F.relu(best_U[m] @ best_U[j].T - t_mj)
                        k1 = g_mj * F.relu(cand_u @ best_U[j].T - t_mj)
                        old_c += float((k0 * k0).sum().item())
                        new_c += float((k1 * k1).sum().item())
                    if new_c < old_c - 1e-9:
                        best_Qs[m] = Q
                        best_U[m] = cand_u
        return best_Qs

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        return {"trainable_total": int(tot), "compute_C": int(comp), "coupling_active": int(tot - comp)}

    def c_couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "GeoNet-Delta":
            inv2s2 = 1.0 / (2.0 * self.sigma_c ** 2)
            K_C_old = torch.exp(-sqdist(self.pos_C, self.pos_old) * inv2s2)
            K_CC = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv2s2) * (1.0 - self._eye_c)
            Kout_C = torch.exp(-sqdist(self.qout_C, self.pos_C) * inv2s2)
            return K_C_old, K_CC, Kout_C
        uc_h = F.normalize(self.U_C, dim=-1, eps=1e-6)
        wo_h = F.normalize(self.W_out_C, dim=-1, eps=1e-6)
        tau_c = torch.tanh(self.raw_tau_C)
        g_c = F.softplus(self.g_C)
        K_C_old = g_c * F.relu(uc_h @ self.U_old_hat.T - tau_c)
        K_CC = g_c * F.relu(uc_h @ uc_h.T - tau_c) * (1.0 - self._eye_c)
        Kout_C = F.softplus(self.g_out_C) * F.relu(wo_h @ uc_h.T - torch.tanh(self.raw_tau_out_C))
        return K_C_old, K_CC, Kout_C

    @torch.no_grad()
    def run_old_sheet_nograd(
        self,
        inp_all: torch.Tensor,
        state_mask_old: Optional[torch.Tensor] = None,
        source_states_old: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        B = inp_all.shape[0]
        dev = self.K_old.device
        inp_all = inp_all.to(dev)
        port_cat = self._emb_cat[self._port_ar[None, :], inp_all]
        u_old = torch.einsum("ik,bkd->bid", self.Kin_old_norm, port_cat) * IN_PORT_GAIN
        u_m = u_old.view(B, self.M, 18, self.D)

        h_old = torch.zeros(B, self.N_old, self.D, device=dev)
        v_old_list: List[torch.Tensor] = []
        states_old: List[torch.Tensor] = []
        for t in range(self.T_MP):
            h_m = h_old.view(B, self.M, 18, self.D)
            v_old = torch.einsum("bmkd,mod->bmko", h_m, self._W_msg).reshape(B, self.N_old, self.D)
            v_old_list.append(v_old)
            m_m = (torch.einsum("ij,bjd->bid", self.K_old, v_old) / 2.0).view(B, self.M, 18, self.D)
            x_in = torch.cat([m_m, u_m], dim=-1)
            gi = torch.einsum("bmkc,mgc->bmkg", x_in, self._W_ih) + self._b_ih[None, :, None, :]
            gh = torch.einsum("bmkd,mgd->bmkg", h_m, self._W_hh) + self._b_hh[None, :, None, :]
            i_r, i_z, i_n = gi.chunk(3, dim=-1)
            h_r, h_z, h_n = gh.chunk(3, dim=-1)
            r_g = torch.sigmoid(i_r + h_r)
            z_g = torch.sigmoid(i_z + h_z)
            n_g = torch.tanh(i_n + r_g * h_n)
            h_old = (n_g + z_g * (h_m - n_g)).reshape(B, self.N_old, self.D)
            if state_mask_old is not None and source_states_old is not None:
                sm = state_mask_old.to(dev)
                h_old = torch.where(sm[None, :, None], source_states_old[t].to(dev), h_old)
            states_old.append(h_old)

        r_old = torch.einsum("ti,bid->btd", self.Kout_old_norm, h_old) * OUT_PORT_GAIN
        logits_old = torch.einsum("bmd,mdp->bmp", r_old, self._head_cat) + self._bias_cat[None, :, :]
        return {"v_old_in": v_old_list, "states_old": states_old, "logits_old": logits_old}

    def forward_c_from_old(self, old_cache: Dict[str, Any]) -> torch.Tensor:
        v_list = old_cache["v_old_in"]
        B = v_list[0].shape[0]
        dev = v_list[0].device
        K_C_old, K_CC, Kout_C = self.c_couplings()
        h_C = torch.zeros(B, self.N_C, self.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.D, device=dev)
        for t in range(self.T_MP):
            m_ext = torch.einsum("ij,bjd->bid", K_C_old, v_list[t])
            m_cc = torch.einsum("ij,bjd->bid", K_CC, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def run_sheet_96a_one(
    tag: str,
    mode: str,
    M: int,
    delta: float,
    gidx: int,
    pool: Dict[Tuple[str, int], nn.Module],
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"96A_{tag}_M{M}_d{delta:.1f}_g{gidx}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    others = [(r, s) for s in range(10) for r in ("A", "B") if not ((r == "A" and s == gidx) or (r == "B" and s == gidx))]
    chosen_keys = [("A", gidx), ("B", gidx)] + others[: M - 2]
    specs = [pool[k] for k in chosen_keys]
    roles = [k[0] for k in chosen_keys]

    x, y = make_data_83b("bridge", TASK_SEED)
    tbl_A, tbl_B = _get_tbl_AB()
    model = SheetExp96A(mode, specs, graft_seed=gidx, delta=delta).to(device)
    pinfo = model.count_trainable_params()
    y_d = y.to(device)

    with torch.no_grad():
        gen_v = torch.Generator().manual_seed(31000 + 100 * M + gidx)
        inp_val = _sample_sheet_inputs(x, M, gen_v)
        tgt_val = _compute_sheet_targets(inp_val, M, roles, tbl_A, tbl_B).to(device)
        old_val = model.run_old_sheet_nograd(inp_val)
        sp_accs0 = [(old_val["logits_old"][:, m_i].argmax(-1) == tgt_val[:, m_i]).float().mean().item() for m_i in range(M)]
        step0_coex = float(np.mean(sp_accs0))

    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(41000 + 100 * M + gidx)
    gen_tr = torch.Generator().manual_seed(51000 + 100 * M + gidx)
    opt = torch.optim.Adam(trainable, lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    is_geo = (mode == "GeoNet-Delta")

    for step in range(1, steps + 1):
        sub_i = torch.randint(len(x), (128,), generator=gen_tr)
        if M == 2:
            old_b = {"v_old_in": [v[sub_i] for v in old_val["v_old_in"]]}
        else:
            inp_b = _sample_sheet_inputs(x[sub_i], M, gen_tr)
            old_b = model.run_old_sheet_nograd(inp_b)
        lg_c = model.forward_c_from_old(old_b)
        ce = F.cross_entropy(lg_c, y_d[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - steps * 0.2) / (steps * 0.4)))
        K_C_old, K_CC, _ = model.c_couplings()
        loss = ce + 0.03 * ramp * (K_C_old.sum() + K_CC.sum()) / 12.0
        if is_geo:
            pos_all = torch.cat([model.pos_old, model.pos_C], dim=0)
            d_c = (sqdist(model.pos_C, pos_all) + 1e-9).sqrt()
            sm = torch.ones((12, model.N_tot), device=device)
            sm[torch.arange(12, device=device), model.N_old + torch.arange(12, device=device)] = 0.0
            loss = loss + ((F.relu(model.r_min - d_c) ** 2) * sm).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        sch.step()
        if is_geo:
            with torch.no_grad():
                model.pos_C.clamp_(-model.box, model.box)
                model.qout_C.clamp_(-model.box, model.box)

    # Evaluate across 5 fresh online distractor draws + causal Grafting IIA (A & B)
    draw_accC, draw_coex, draw_preds = [], [], []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(61000 + 1000 * M + 100 * gidx + dr)
            inp_ev = _sample_sheet_inputs(x, M, gen_ev)
            tgt_ev = _compute_sheet_targets(inp_ev, M, roles, tbl_A, tbl_B).to(device)
            old_ev = model.run_old_sheet_nograd(inp_ev)
            sp_accs = [(old_ev["logits_old"][:, m_i].argmax(-1) == tgt_ev[:, m_i]).float().mean().item() for m_i in range(M)]
            draw_coex.append(float(np.mean(sp_accs)))
            pred_c = model.forward_c_from_old(old_ev).argmax(-1)
            draw_preds.append(pred_c.cpu())
            draw_accC.append(float((pred_c == y_d[:, 2]).float().mean().item()))
        dist_inv = pairwise_draw_agreement(draw_preds)

        # Causal Grafting IIA (interchange S_0 or S_1 states -> C must track swapped value!)
        gen_iia = torch.Generator().manual_seed(71000 + 100 * M + gidx)
        inp_base = _sample_sheet_inputs(x, M, gen_iia)
        perm = torch.randperm(len(x), generator=gen_iia)
        inp_src = inp_base[perm]
        base_out = model.run_old_sheet_nograd(inp_base)
        src_out = model.run_old_sheet_nograd(inp_src)
        # Gate 2 zero-intervention check
        null_mask = torch.zeros(model.N_old, dtype=torch.bool)
        null_out = model.run_old_sheet_nograd(inp_base, state_mask_old=null_mask, source_states_old=src_out["states_old"])
        g2 = float((model.forward_c_from_old(base_out) - model.forward_c_from_old(null_out)).abs().max().item())
        assert g2 <= 1e-5, f"Gate 2 failed 96A {tag}: {g2}"

        iia_vals = []
        for s_idx in (0, 1):
            sm = torch.zeros(model.N_old, dtype=torch.bool)
            sm[18 * s_idx : 18 * (s_idx + 1)] = True
            sw_out = model.run_old_sheet_nograd(inp_base, state_mask_old=sm, source_states_old=src_out["states_old"])
            sw_pred = model.forward_c_from_old(sw_out).argmax(-1).cpu()
            want_a = y[perm, 0] if s_idx == 0 else y[:, 0]
            want_b = y[perm, 1] if s_idx == 1 else y[:, 1]
            want_c = (want_a + want_b) % P_MOD
            iia_vals.append(float((sw_pred == want_c).float().mean().item()))

    rec = {
        "tag": tag,
        "mode": mode,
        "M": M,
        "delta": delta,
        "rank": model.rank,
        "graft_idx": gidx,
        "params": pinfo,
        "cross_zero_frac": round(model.cross_zero_frac, 6),
        "cross_mean_abs": round(model.cross_mean_abs, 6),
        "cross_fro_norm": round(model.cross_fro_norm, 6),
        "step0_coex": round(step0_coex, 5),
        "final_coex_all": round(float(np.mean(draw_coex)), 5),
        "final_accC": round(float(np.mean(draw_accC)), 5),
        "distractor_invariance": round(dist_inv, 5),
        "grafting_iia_AB": round(float(np.mean(iia_vals)), 5),
        "gate2_diff": g2,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# 2. Exp 96B: Coarse-to-Fine Growth-Cone sigma_ext(t): 2.0 -> 0.6 on M16_Full625
# ---------------------------------------------------------------------

class CoarseToFineGridBridge(nn.Module):
    """
    39p blind-origin GeoNet bridge on 4x4 2D cortical grid (z=1.0, Socket-5D) supporting
    task-agnostic growth-cone receptive-field annealing sigma_ext(t): 2.0 -> 0.6
    while keeping internal sigma_cc = 0.6 fixed.
    """
    def __init__(self, grid_pins: torch.Tensor, graft_seed: int):
        super().__init__()
        self.M = int(grid_pins.shape[0])
        self.N_C = 12
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.r_min = 0.35
        self.sigma_cc = 0.6
        self.box = float(grid_pins.abs().max().item()) + 1.5

        torch.manual_seed(5500 + graft_seed)
        self.register_buffer("grid_pins", grid_pins.clone())
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

        self.socket_enc = nn.Linear(self.P, self.D, bias=False)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))

        # Strictly blind center initialization around (0, 0, 1.0) + U(-0.35, 0.35)^3
        self.pos_C = nn.Parameter(
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32) + (torch.rand(self.N_C, 3) * 2.0 - 1.0) * 0.35
        )
        self.qout_C = nn.Parameter(
            torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32) + (torch.rand(1, 3) * 2.0 - 1.0) * 0.35
        )

    def couplings(self, sigma_ext: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_ext = 1.0 / (2.0 * float(sigma_ext) ** 2)
        inv_cc = 1.0 / (2.0 * self.sigma_cc ** 2)
        K_ext = torch.exp(-sqdist(self.pos_C, self.grid_pins) * inv_ext)
        K_cc = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv_cc) * (1.0 - self._eye_c)
        Kout_C = torch.exp(-sqdist(self.qout_C, self.pos_C) * inv_cc)
        return K_ext, K_cc, Kout_C

    def forward_from_pins(self, pin_probs: torch.Tensor, sigma_ext: float) -> torch.Tensor:
        B = pin_probs.shape[0]
        dev = pin_probs.device
        K_ext, K_cc, Kout_C = self.couplings(sigma_ext)
        v_ext = self.socket_enc(pin_probs)  # (B, T, M, D) from _assemble_pin_probs_dev
        h_C = torch.zeros(B, self.N_C, self.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.D, device=dev)
        for t in range(self.T_MP):
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext[:, t, :, :])
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def run_exp96b_one(
    sigma_mode: str,
    pruning_mode: str,
    steps: int,
    gidx: int,
    t_pool: Dict[Tuple[str, int], torch.Tensor],
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"96B_{sigma_mode}_{pruning_mode}_s{steps}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    M = 16
    x, y = make_data_83b("bridge", TASK_SEED)
    m_A, m_B = get_grid_target_pair(M, gidx)
    grid_pins = make_cortical_grid_pins(M, spacing=1.05)

    others = [(r, s) for s in range(10) for r in ("A", "B") if not ((r == "A" and s == gidx) or (r == "B" and s == gidx))]
    pin_tables = []
    d_ptr = 0
    for m_i in range(M):
        if m_i == m_A:
            pin_tables.append(t_pool[("A", gidx)])
        elif m_i == m_B:
            pin_tables.append(t_pool[("B", gidx)])
        else:
            pin_tables.append(t_pool[others[d_ptr]])
            d_ptr += 1
    tables = torch.stack(pin_tables, dim=0).to(device)
    model = CoarseToFineGridBridge(grid_pins, graft_seed=gidx).to(device)
    y_d = y.to(device)

    torch.manual_seed(91000 + 100 * M + gidx)
    gen_tr = torch.Generator().manual_seed(95000 + 100 * M + gidx)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)

    ema_loss = math.log(5.0)
    for step in range(1, steps + 1):
        sub_i = torch.randint(len(x), (128,), generator=gen_tr)
        pins_b = _assemble_pin_probs_dev(tables, x[sub_i], m_A, m_B, gen_tr)
        if sigma_mode == "fixed_0.6":
            s_ext = 0.6
        else:  # coarse_2.0_to_0.6
            frac = min(1.0, (step - 1) / (0.6 * steps))
            s_ext = 2.0 * ((0.6 / 2.0) ** frac)
        lg = model.forward_from_pins(pins_b, sigma_ext=s_ext)
        ce = F.cross_entropy(lg, y_d[sub_i, 2])
        ema_loss = 0.95 * ema_loss + 0.05 * float(ce.item())

        if pruning_mode == "fixed_step300":
            wire_mult = min(1.0, max(0.0, (step - 1 - steps * 0.2) / (steps * 0.4)))
        else:
            wire_mult = min(1.0, max(0.0, (1.20 - ema_loss) / 0.70))

        K_ext, K_cc, _ = model.couplings(sigma_ext=s_ext)
        d_c = (sqdist(model.pos_C, model.pos_C) + 1e-9).sqrt()
        loss = ce + 0.03 * wire_mult * (K_ext.sum() + K_cc.sum()) / 12.0 + (F.relu(model.r_min - d_c).triu(1) ** 2).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            model.pos_C.clamp_(-model.box, model.box)
            model.qout_C.clamp_(-model.box, model.box)

    # Evaluate at FINAL sharp sigma_ext = 0.6 across 5 independent stochastic distractor draws
    draw_accs, draw_preds = [], []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(97000 + 1000 * M + 100 * gidx + dr)
            pins_ev = _assemble_pin_probs_dev(tables, x, m_A, m_B, gen_ev)
            pred = model.forward_from_pins(pins_ev, sigma_ext=0.6).argmax(-1)
            draw_preds.append(pred.cpu())
            draw_accs.append(float((pred == y_d[:, 2]).float().mean().item()))
        dist_inv = pairwise_draw_agreement(draw_preds)
        K_ext, _, _ = model.couplings(sigma_ext=0.6)
        tgt_share = float((K_ext[:, m_A].sum() + K_ext[:, m_B].sum()).item() / max(K_ext.sum().item(), 1e-12))

    rec = {
        "sigma_mode": sigma_mode,
        "pruning_mode": pruning_mode,
        "steps": steps,
        "graft_idx": gidx,
        "target_pair": [m_A, m_B],
        "is_inner_ring": bool(gidx in (0, 1, 2, 3)),
        "final_accC": round(float(np.mean(draw_accs)), 5),
        "reached_95": bool(float(np.mean(draw_accs)) >= 0.95),
        "distractor_invariance": round(dist_inv, 5),
        "target_coupling_share": round(tgt_share, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model, tables
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# 3. Exp 96C: Fair Body-Informed Soft-Body Controls & Physical-Wire Tradeoff
# ---------------------------------------------------------------------

class BodyInformedSwitchModel(nn.Module):
    """
    Fair Body-Informed baselines for Exp 94A:
      - 'body_informed_dense_xyz'      : static DenseGRU receiving flattened x_body in R^72
      - 'body_informed_relu_xyz'       : static LowRank-ReLU receiving flattened x_body in R^72
      - 'body_informed_dense_strain'   : static DenseGRU receiving SE(3)-invariant spring elongations dl in R^E
    """
    def __init__(self, arch: str, ei: torch.Tensor, ej: torch.Tensor, rest: torch.Tensor):
        super().__init__()
        assert arch in ("body_informed_dense_xyz", "body_informed_relu_xyz", "body_informed_dense_strain")
        self.arch = arch
        self.N = 24
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)
        self.register_buffer("ei", ei.clone())
        self.register_buffer("ej", ej.clone())
        self.register_buffer("rest", rest.clone())

        self.emb = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(3 * self.D, self.D)  # [m, u, proprio_embed]
        self.head = nn.Parameter(torch.randn(self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.P))

        prop_dim = len(ei) if arch == "body_informed_dense_strain" else (self.N * 3)
        self.proprio_dim = int(prop_dim)
        self.proprio_proj = nn.Linear(prop_dim, self.D)

        if arch.startswith("body_informed_dense"):
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, 4) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(1, self.N) * 0.5 - 1.0)
        else:
            self.U = nn.Parameter(torch.randn(self.N, 3) * 0.7)
            self.W_in = nn.Parameter(torch.randn(4, 3) * 0.7)
            self.W_out = nn.Parameter(torch.randn(1, 3) * 0.7)
            self.b_K = nn.Parameter(torch.tensor(-0.1))
            self.b_in = nn.Parameter(torch.tensor(0.25))
            self.b_out = nn.Parameter(torch.tensor(0.25))

    def _extract_proprio(self, x_body: torch.Tensor) -> torch.Tensor:
        if self.arch == "body_informed_dense_strain":
            dist = (x_body[self.ej] - x_body[self.ei]).norm(dim=-1)
            return dist - self.rest  # (E,) strictly SE(3) invariant!
        return x_body.reshape(-1)  # (72,) world XYZ coordinates

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch.startswith("body_informed_dense"):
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

    def forward(
        self,
        x_data: torch.Tensor,
        x_body: torch.Tensor,
        bus_mask: Optional[torch.Tensor] = None,
        bus_noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B = x_data.shape[0]
        dev = x_data.device
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x_data[:, i]] for i in range(4)], dim=1)
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1.0)
        u = torch.einsum("ik,bkd->bid", Kin_norm, port) * 4.0

        p_vec = self._extract_proprio(x_body.to(dev))
        if bus_mask is not None:
            p_vec = p_vec * bus_mask.to(dev)
        if bus_noise is not None:
            p_vec = p_vec + bus_noise.to(dev)
        p_emb = torch.tanh(self.proprio_proj(p_vec))[None, None, :].expand(B, self.N, self.D)

        h = torch.zeros(B, self.N, self.D, device=dev)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u, p_emb], dim=-1).reshape(B * self.N, 3 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        w = Kout
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1.0), h)[:, 0] * 3.0
        return r @ self.head + self.bias


def _random_se3_transform(x_body: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
    A = torch.randn(3, 3, generator=gen)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R))[None, :]
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    shift = (torch.rand(1, 3, generator=gen) * 2.0 - 1.0) * 2.5
    return x_body @ Q.T + shift


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    spec_steps = 1200 if args.smoke else 2500
    steps_96a = 300 if args.smoke else 1500
    steps_96b_list = [300] if args.smoke else [1500, 2500]
    steps_96c = 500 if args.smoke else 2200
    deltas_sweep = [1.5, 2.5, 3.5, 5.0] if args.smoke else [1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
    m_list_96a2 = [2, 8, 16] if args.smoke else [2, 4, 6, 8, 12, 16]

    print(f"=== Exp 96 Priority-A Settlement (smoke={args.smoke}, device={device}) ===", flush=True)

    # -----------------------------------------------------------------
    # Step 0: Load Read-Only GeoNet Specialists + Train Gate-3 StrictCone Specialists
    # -----------------------------------------------------------------
    x_full, y_full = make_data_83b("bridge", TASK_SEED)
    geo_pool: Dict[Tuple[str, int], nn.Module] = {}
    geo_tables: Dict[Tuple[str, int], torch.Tensor] = {}
    strict_pool: Dict[Tuple[str, int], nn.Module] = {}

    for gidx in range(10):
        for role in ("A", "B"):
            sp_g = load_readonly_specialist("geonet", role, gidx)
            geo_pool[(role, gidx)] = sp_g
            geo_tables[(role, gidx)] = precompute_25_socket5d_any(sp_g)
            sp_sc = get_or_train_strict_cone(role, gidx, steps=spec_steps, device=device)
            strict_pool[(role, gidx)] = sp_sc
            x2 = x_full[:, 0:2] if role == "A" else x_full[:, 2:4]
            y1 = y_full[:, 0] if role == "A" else y_full[:, 1]
            with torch.no_grad():
                a = float((sp_sc(x2).argmax(-1)[:, 0] == y1).float().mean().item())
            assert a >= 0.999, f"Gate 3 StrictCone failed {role} g{gidx}: {a}"
    print("  Gate 3 Verified: 20/20 GeoNet (Read-Only) + 20/20 StrictCone (tau>=0.05) = 1.0000", flush=True)

    # -----------------------------------------------------------------
    # Exp 96A-1: Continuous Delta Phase-Transition Sweep (M=8, M=16)
    # -----------------------------------------------------------------
    res_96a1: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    summ_96a1: Dict[str, Dict[str, Any]] = {}
    for M in (8, 16):
        mk = f"M{M}"
        res_96a1[mk] = {}
        summ_96a1[mk] = {}
        for dval in deltas_sweep:
            dk = f"D{dval:.1f}"
            rows = [run_sheet_96a_one("delta", "GeoNet-Delta", M, dval, gidx, geo_pool, steps_96a, device) for gidx in seeds]
            res_96a1[mk][dk] = rows
            summ_96a1[mk][dk] = {
                "delta": dval,
                "cross_mean_abs": mean_sd([r["cross_mean_abs"] for r in rows]),
                "cross_fro_norm": mean_sd([r["cross_fro_norm"] for r in rows]),
                "final_coex_all": mean_sd([r["final_coex_all"] for r in rows]),
                "final_accC": mean_sd([r["final_accC"] for r in rows]),
                "grafting_iia_AB": mean_sd([r["grafting_iia_AB"] for r in rows]),
            }
        print(
            f"  [96A-1 Delta Sweep M={M:2d}] "
            + " | ".join(f"D={d:.1f}:{summ_96a1[mk][f'D{d:.1f}']['final_coex_all']['mean']:.3f}" for d in deltas_sweep),
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 96A-2: StrictCone-r3 vs BlockOrtho-r3M (O(M)) vs GeoNet-Expand (O(1))
    # -----------------------------------------------------------------
    res_96a2: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    summ_96a2: Dict[str, Any] = {}
    for M in m_list_96a2:
        mk = f"M{M}"
        res_96a2[mk] = {}
        by_m = {}
        for mode, pool in (("GeoNet-Delta", geo_pool), ("StrictCone-r3", strict_pool), ("BlockOrtho-r3M", strict_pool)):
            rows = [run_sheet_96a_one(mode, mode, M, 5.0, gidx, pool, steps_96a, device) for gidx in seeds]
            res_96a2[mk][mode] = rows
            by_m[mode] = {
                "rank": rows[0]["rank"],
                "coupling_active_params": rows[0]["params"]["coupling_active"],
                "cross_zero_frac": mean_sd([r["cross_zero_frac"] for r in rows]),
                "final_coex_all": mean_sd([r["final_coex_all"] for r in rows]),
                "final_accC": mean_sd([r["final_accC"] for r in rows]),
                "grafting_iia_AB": mean_sd([r["grafting_iia_AB"] for r in rows]),
            }
        wilc = {
            "GeoNet_vs_StrictCone_r3_coex": paired_wilcoxon(
                [r["final_coex_all"] for r in res_96a2[mk]["GeoNet-Delta"]],
                [r["final_coex_all"] for r in res_96a2[mk]["StrictCone-r3"]],
            ),
            "BlockOrtho_vs_StrictCone_r3_coex": paired_wilcoxon(
                [r["final_coex_all"] for r in res_96a2[mk]["BlockOrtho-r3M"]],
                [r["final_coex_all"] for r in res_96a2[mk]["StrictCone-r3"]],
            ),
            "GeoNet_vs_BlockOrtho_coex": paired_wilcoxon(
                [r["final_coex_all"] for r in res_96a2[mk]["GeoNet-Delta"]],
                [r["final_coex_all"] for r in res_96a2[mk]["BlockOrtho-r3M"]],
            ),
            "GeoNet_vs_BlockOrtho_accC": paired_wilcoxon(
                [r["final_accC"] for r in res_96a2[mk]["GeoNet-Delta"]],
                [r["final_accC"] for r in res_96a2[mk]["BlockOrtho-r3M"]],
            ),
        }
        summ_96a2[mk] = {"summaries": by_m, "wilcoxon": wilc}
        print(
            f"  [96A-2 M={M:2d}] Coex/AccC(p): GeoNet={by_m['GeoNet-Delta']['final_coex_all']['mean']:.3f}/{by_m['GeoNet-Delta']['final_accC']['mean']:.3f} ({by_m['GeoNet-Delta']['coupling_active_params']}p) | "
            f"StrictCone-r3={by_m['StrictCone-r3']['final_coex_all']['mean']:.3f}/{by_m['StrictCone-r3']['final_accC']['mean']:.3f} ({by_m['StrictCone-r3']['coupling_active_params']}p) | "
            f"BlockOrtho-r{3*M}={by_m['BlockOrtho-r3M']['final_coex_all']['mean']:.3f}/{by_m['BlockOrtho-r3M']['final_accC']['mean']:.3f} ({by_m['BlockOrtho-r3M']['coupling_active_params']}p)",
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 96B: 2x2 Coarse-to-Fine Growth-Cone Annealing on M16_Full625
    # -----------------------------------------------------------------
    res_96b: Dict[str, Dict[str, List[Dict[str, Any]]]] = {}
    summ_96b: Dict[str, Any] = {}
    for st in steps_96b_list:
        sk = f"steps_{st}"
        res_96b[sk] = {}
        cells = {}
        for smode in ("fixed_0.6", "coarse_2.0_to_0.6"):
            for pmode in ("fixed_step300", "activity_critwin"):
                ck = f"{smode}__{pmode}"
                rows = [run_exp96b_one(smode, pmode, st, gidx, geo_tables, device) for gidx in seeds]
                res_96b[sk][ck] = rows
                inner = [r for r in rows if r["is_inner_ring"]]
                outer = [r for r in rows if not r["is_inner_ring"]]
                cells[ck] = {
                    "all_accC": mean_sd([r["final_accC"] for r in rows]),
                    "n_ge_95": int(sum(1 for r in rows if r["reached_95"])),
                    "inner_accC": mean_sd([r["final_accC"] for r in inner]) if inner else None,
                    "inner_n_ge_95": int(sum(1 for r in inner if r["reached_95"])),
                    "outer_accC": mean_sd([r["final_accC"] for r in outer]) if outer else None,
                    "outer_n_ge_95": int(sum(1 for r in outer if r["reached_95"])),
                    "distractor_invariance": mean_sd([r["distractor_invariance"] for r in rows]),
                    "target_coupling_share": mean_sd([r["target_coupling_share"] for r in rows]),
                }
        wilc_b = {
            "coarse_fixed_vs_fixed_fixed": paired_wilcoxon(
                [r["final_accC"] for r in res_96b[sk]["coarse_2.0_to_0.6__fixed_step300"]],
                [r["final_accC"] for r in res_96b[sk]["fixed_0.6__fixed_step300"]],
            ),
            "coarse_critwin_vs_fixed_fixed": paired_wilcoxon(
                [r["final_accC"] for r in res_96b[sk]["coarse_2.0_to_0.6__activity_critwin"]],
                [r["final_accC"] for r in res_96b[sk]["fixed_0.6__fixed_step300"]],
            ),
            "coarse_critwin_vs_fixed_critwin": paired_wilcoxon(
                [r["final_accC"] for r in res_96b[sk]["coarse_2.0_to_0.6__activity_critwin"]],
                [r["final_accC"] for r in res_96b[sk]["fixed_0.6__activity_critwin"]],
            ),
        }
        summ_96b[sk] = {"cells": cells, "wilcoxon": wilc_b}
        print(
            f"  [96B M16_Full625 steps={st}] Fix/Fix={cells['fixed_0.6__fixed_step300']['all_accC']['mean']:.3f} ({cells['fixed_0.6__fixed_step300']['n_ge_95']}/{len(seeds)}) | "
            f"Fix/CW={cells['fixed_0.6__activity_critwin']['all_accC']['mean']:.3f} ({cells['fixed_0.6__activity_critwin']['n_ge_95']}/{len(seeds)}) | "
            f"C2F/Fix={cells['coarse_2.0_to_0.6__fixed_step300']['all_accC']['mean']:.3f} ({cells['coarse_2.0_to_0.6__fixed_step300']['n_ge_95']}/{len(seeds)}) | "
            f"C2F/CW={cells['coarse_2.0_to_0.6__activity_critwin']['all_accC']['mean']:.3f} ({cells['coarse_2.0_to_0.6__activity_critwin']['n_ge_95']}/{len(seeds)})",
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 96C-1: Fair Body-Informed Soft-Body Controls (Clean, SE(3), Bus Fault)
    # -----------------------------------------------------------------
    body_a = make_exp94a_postures()
    x_p0_cpu, x_p1_cpu = body_a["x_p0"], body_a["x_p1"]
    x_p0_d, x_p1_d = x_p0_cpu.to(device), x_p1_cpu.to(device)
    ei_a, ej_a, rest_a = body_a["ei"], body_a["ej"], body_a["rest"]

    # Pre-generate 20 random unseen SE(3) rigid transforms of P0 and P1 (same across all models!)
    g_se3 = torch.Generator().manual_seed(96001)
    se3_p0 = [_random_se3_transform(x_p0_cpu, g_se3).to(device) for _ in range(20)]
    se3_p1 = [_random_se3_transform(x_p1_cpu, g_se3).to(device) for _ in range(20)]

    c1_models = (
        "embodied_geonet",
        "body_informed_dense_xyz",
        "body_informed_relu_xyz",
        "body_informed_dense_strain",
    )
    res_96c1: Dict[str, List[Dict[str, Any]]] = {m: [] for m in c1_models}
    c1_seeds = [100, 101] if args.smoke else list(range(100, 110))

    for mname in c1_models:
        for seed in c1_seeds:
            x_all, c_all, y_orig, y_opp = make_data_84(seed)
            x0, y0 = x_all[c_all == 0].to(device), y_orig[c_all == 0].to(device)
            x1, y1 = x_all[c_all == 1].to(device), y_orig[c_all == 1].to(device)
            y0_opp, y1_opp = y_opp[c_all == 0].to(device), y_opp[c_all == 1].to(device)

            torch.manual_seed(seed + 96100)
            if mname == "embodied_geonet":
                net = SoftBodySwitchModel("embodied_geonet", body_a["in_idx"], body_a["out_idx"], sigma=0.72).to(device)
                bus_params = 0
            else:
                net = BodyInformedSwitchModel(mname, ei_a, ej_a, rest_a).to(device)
                bus_params = sum(p.numel() for p in net.proprio_proj.parameters())

            opt = torch.optim.Adam(net.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_96c, eta_min=1e-3)
            g = torch.Generator(device=device).manual_seed(seed + 96200)
            for _ in range(steps_96c):
                i0 = torch.randint(len(x0), (128,), generator=g, device=device)
                i1 = torch.randint(len(x1), (128,), generator=g, device=device)
                loss = F.cross_entropy(net(x0[i0], x_p0_d), y0[i0]) + F.cross_entropy(net(x1[i1], x_p1_d), y1[i1])
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                opt.step()
                sch.step()

            net.eval()
            with torch.no_grad():
                o0 = net(x0, x_p0_d)
                o1 = net(x1, x_p1_d)
                clean_acc = 0.5 * (float((o0.argmax(-1) == y0).float().mean().item()) + float((o1.argmax(-1) == y1).float().mean().item()))
                s0 = net(x0, x_p1_d).argmax(-1)
                s1 = net(x1, x_p0_d).argmax(-1)
                swap_flip = 0.5 * (float((s0 == y0_opp).float().mean().item()) + float((s1 == y1_opp).float().mean().item()))

                # (ii) Unseen global SE(3) rigid body transforms (20 poses)
                se3_accs = []
                for k_pose in range(20):
                    a0 = float((net(x0, se3_p0[k_pose]).argmax(-1) == y0).float().mean().item())
                    a1 = float((net(x1, se3_p1[k_pose]).argmax(-1) == y1).float().mean().item())
                    se3_accs.append(0.5 * (a0 + a1))
                se3_acc = float(np.mean(se3_accs))

                # (iii) Proprioceptive sensor bus fault (50% dropout + 0.5 Gaussian noise, 20 trials;
                #       physical body shape itself is intact -> Embodied-GeoNet has ZERO external bus!)
                if mname == "embodied_geonet":
                    bus_fault_acc = clean_acc
                else:
                    g_bf = torch.Generator().manual_seed(seed + 96300)
                    bf_accs = []
                    for _ in range(20):
                        bm = (torch.rand(net.proprio_dim, generator=g_bf) >= 0.5).float()
                        bn = torch.randn(net.proprio_dim, generator=g_bf) * 0.5
                        a0 = float((net(x0, x_p0_d, bus_mask=bm, bus_noise=bn).argmax(-1) == y0).float().mean().item())
                        a1 = float((net(x1, x_p1_d, bus_mask=bm, bus_noise=bn).argmax(-1) == y1).float().mean().item())
                        bf_accs.append(0.5 * (a0 + a1))
                    bus_fault_acc = float(np.mean(bf_accs))

            res_96c1[mname].append({
                "seed": seed,
                "proprio_bus_params": int(bus_params),
                "clean_acc": round(clean_acc, 5),
                "solved_clean": bool(clean_acc >= 0.95),
                "swap_flip": round(swap_flip, 5),
                "se3_rigid_acc": round(se3_acc, 5),
                "bus_fault_acc": round(bus_fault_acc, 5),
            })
            del net
        print(
            f"  [96C-1 {mname:26s}] clean={np.mean([r['clean_acc'] for r in res_96c1[mname]]):.3f} | "
            f"SE3_rigid={np.mean([r['se3_rigid_acc'] for r in res_96c1[mname]]):.3f} | "
            f"bus_fault={np.mean([r['bus_fault_acc'] for r in res_96c1[mname]]):.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 96C-2: Fair Physical-Wire Tradeoff on Exp 94B Bisection
    # -----------------------------------------------------------------
    body_b = make_exp94b_hbody()
    x_eq_cpu = body_b["x_eq"]
    ei_b, ej_b, rest_b = body_b["ei"], body_b["ej"], body_b["rest"]
    tear_mask = ~(((ei_b < 16) & (ej_b >= 16)) | ((ei_b >= 16) & (ej_b < 16)))
    pin_lt = torch.zeros(24, dtype=torch.bool)
    pin_lt[0:16] = True
    f_tear = torch.zeros(24, 3)
    f_tear[16:24, 0] = 28.0
    x_bis_cpu = simulate_mass_spring(x_eq_cpu, ei_b[tear_mask], ej_b[tear_mask], rest_b[tear_mask], ext_force=f_tear, pinned_mask=pin_lt, pinned_pos=x_eq_cpu, k_spring=24.0, damping=6.0, n_steps=140)
    x_rea_cpu = simulate_mass_spring(x_bis_cpu, ei_b, ej_b, rest_b, ext_force=None, pinned_mask=pin_lt, pinned_pos=x_eq_cpu, k_spring=24.0, damping=6.0, n_steps=260)

    x_eq_d, x_bis_d, x_rea_d = x_eq_cpu.to(device), x_bis_cpu.to(device), x_rea_cpu.to(device)
    # Physical wire snap mask at bisection: synapses spanning physical distance d > 3.0 snap!
    snap_mask_bis = (torch.cdist(x_bis_cpu, x_bis_cpu) <= 3.0).float().to(device)

    res_96c2: List[Dict[str, Any]] = []
    for seed in c1_seeds:
        x_b, y_b = make_data_83b("bridge", seed)
        x_bd, y_bd = x_b.to(device), y_b.to(device)

        # Train Embodied-GeoNet & DenseGRU cleanly
        torch.manual_seed(seed + 96500)
        geo = SoftBodyMultiTaskModel("embodied_geonet", body_b["in_idx"], body_b["out_groups"], sigma=0.72).to(device)
        den = SoftBodyMultiTaskModel("unlinked_dense", body_b["in_idx"], body_b["out_groups"], sigma=0.72).to(device)
        for m_obj, is_den in ((geo, False), (den, True)):
            opt = torch.optim.Adam(m_obj.parameters(), lr=1e-2)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps_96c, eta_min=1e-3)
            g = torch.Generator(device=device).manual_seed(seed + 96600)
            for step in range(steps_96c):
                idx = torch.randint(len(x_bd), (128,), generator=g, device=device)
                lg = m_obj(x_bd[idx], x_eq_d)
                loss = sum(F.cross_entropy(lg[:, t], y_bd[idx, t]) for t in range(3))
                if is_den:
                    ramp = min(1.0, max(0.0, (step - steps_96c * 0.2) / (steps_96c * 0.4)))
                    loss = loss + 0.03 * ramp * m_obj.couplings_for_body(x_eq_d)[0].sum() / 24.0
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(m_obj.parameters(), 1.0)
                opt.step()
                sch.step()
            m_obj.eval()

        with torch.no_grad():
            g_intact = float((geo(x_bd, x_eq_d).argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())
            g_bis = float((geo(x_bd, x_bis_d).argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())
            g_rea = float((geo(x_bd, x_rea_d).argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())

            # DenseGRU under (a) Virtual wires (ignores physical distance), (b) Physical wire snap (d > 3.0),
            # (c) Blind reconnection after reattachment (random permutation of Right-limb [16..23] wires because
            #     virtual indices are lost upon physical severance), and (d) Oracle index restoration.
            d_intact = float((den(x_bd, x_eq_d).argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())
            d_virt_bis = float((den(x_bd, x_bis_d).argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())

            def eval_dense_with_K(K_mod: torch.Tensor) -> float:
                _, Kin, Kout = den.couplings_for_body(x_eq_d)
                port = torch.stack([den.emb[i][x_bd[:, i]] for i in range(4)], dim=1)
                u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1.0), port) * 4.0
                h = torch.zeros(len(x_bd), 24, 20, device=device)
                for _ in range(6):
                    m = torch.einsum("ij,bjd->bid", K_mod, den.msg(h)) / 2.0
                    h = den.cell(torch.cat([m, u], dim=-1).reshape(-1, 40), h.reshape(-1, 20)).reshape(-1, 24, 20)
                r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
                lg = torch.einsum("btd,tdp->btp", r, den.head) + den.bias
                return float((lg.argmax(-1)[:, 2] == y_bd[:, 2]).float().mean().item())

            K_den0 = den.couplings_for_body(x_eq_d)[0]
            d_phys_bis = eval_dense_with_K(K_den0 * snap_mask_bis)
            # Blind reconnection (average over 10 random permutations of severed cross-boundary rows/cols 16..23)
            g_perm = torch.Generator().manual_seed(seed + 96700)
            blind_accs = []
            for _ in range(10):
                p8 = 16 + torch.randperm(8, generator=g_perm)
                K_blind = K_den0.clone()
                K_blind[:16, 16:] = K_den0[:16, p8.to(device)]
                K_blind[16:, :16] = K_den0[p8.to(device), :16]
                blind_accs.append(eval_dense_with_K(K_blind))
            d_phys_blind_rea = float(np.mean(blind_accs))
            # Mean physical wire length of intact DenseGRU vs Embodied-GeoNet
            D_eq = torch.cdist(x_eq_cpu, x_eq_cpu)
            K_geo0 = geo.couplings_for_body(x_eq_d)[0].cpu()
            K_den_cpu = K_den0.cpu()
            mean_len_geo = float((K_geo0 * D_eq).sum().item() / max(K_geo0.sum().item(), 1e-12))
            mean_len_den = float((K_den_cpu * D_eq).sum().item() / max(K_den_cpu.sum().item(), 1e-12))

        res_96c2.append({
            "seed": seed,
            "geo_intact": round(g_intact, 5),
            "geo_bisected": round(g_bis, 5),
            "geo_reattached": round(g_rea, 5),
            "dense_intact": round(d_intact, 5),
            "dense_virtual_bisected": round(d_virt_bis, 5),
            "dense_physical_bisected": round(d_phys_bis, 5),
            "dense_physical_blind_reattached": round(d_phys_blind_rea, 5),
            "dense_physical_oracle_reattached": round(d_intact, 5),
            "mean_wire_len_geo": round(mean_len_geo, 4),
            "mean_wire_len_dense": round(mean_len_den, 4),
        })
        del geo, den

    print(
        f"  [96C-2 Physical-Wire] GeoNet: {np.mean([r['geo_intact'] for r in res_96c2]):.3f}->{np.mean([r['geo_bisected'] for r in res_96c2]):.3f}->{np.mean([r['geo_reattached'] for r in res_96c2]):.3f} (len={np.mean([r['mean_wire_len_geo'] for r in res_96c2]):.2f}) | "
        f"Dense-PhysSnap: {np.mean([r['dense_intact'] for r in res_96c2]):.3f}->{np.mean([r['dense_physical_bisected'] for r in res_96c2]):.3f}->BlindRea={np.mean([r['dense_physical_blind_reattached'] for r in res_96c2]):.3f} (len={np.mean([r['mean_wire_len_dense'] for r in res_96c2]):.2f})",
        flush=True,
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    # Summaries & Wilcoxon tests for 96C
    summ_96c1 = {
        m: {
            "proprio_bus_params": res_96c1[m][0]["proprio_bus_params"],
            "n_solved_clean": int(sum(1 for r in res_96c1[m] if r["solved_clean"])),
            "clean_acc": mean_sd([r["clean_acc"] for r in res_96c1[m]]),
            "swap_flip": mean_sd([r["swap_flip"] for r in res_96c1[m]]),
            "se3_rigid_acc": mean_sd([r["se3_rigid_acc"] for r in res_96c1[m]]),
            "bus_fault_acc": mean_sd([r["bus_fault_acc"] for r in res_96c1[m]]),
        }
        for m in c1_models
    }
    wilc_96c1 = {
        f"embodied_vs_{opp}": {
            "clean_acc": paired_wilcoxon([r["clean_acc"] for r in res_96c1["embodied_geonet"]], [r["clean_acc"] for r in res_96c1[opp]]),
            "se3_rigid_acc": paired_wilcoxon([r["se3_rigid_acc"] for r in res_96c1["embodied_geonet"]], [r["se3_rigid_acc"] for r in res_96c1[opp]]),
            "bus_fault_acc": paired_wilcoxon([r["bus_fault_acc"] for r in res_96c1["embodied_geonet"]], [r["bus_fault_acc"] for r in res_96c1[opp]]),
        }
        for opp in ("body_informed_dense_xyz", "body_informed_relu_xyz", "body_informed_dense_strain")
    }
    summ_96c2 = {
        k: mean_sd([r[k] for r in res_96c2])
        for k in (
            "geo_intact", "geo_bisected", "geo_reattached",
            "dense_intact", "dense_virtual_bisected", "dense_physical_bisected",
            "dense_physical_blind_reattached", "dense_physical_oracle_reattached",
            "mean_wire_len_geo", "mean_wire_len_dense",
        )
    }
    wilc_96c2 = {
        "geo_reattached_vs_dense_blind_reattached": paired_wilcoxon(
            [r["geo_reattached"] for r in res_96c2],
            [r["dense_physical_blind_reattached"] for r in res_96c2],
        ),
        "geo_wire_len_vs_dense_wire_len": paired_wilcoxon(
            [r["mean_wire_len_geo"] for r in res_96c2],
            [r["mean_wire_len_dense"] for r in res_96c2],
        ),
    }

    payload = {
        "metadata": {
            "experiment": "Exp 96: Priority-A Peer-Review Settlement (Delta Sweep, BlockOrtho r=3M, Coarse-to-Fine Growth Cone, Body-Informed Fair Controls)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "exp96a1_delta_sweep": summ_96a1,
        "exp96a2_block_ortho_vs_geonet": summ_96a2,
        "exp96b_coarse_to_fine_2x2": summ_96b,
        "exp96c1_body_informed_summaries": summ_96c1,
        "exp96c1_body_informed_wilcoxon": wilc_96c1,
        "exp96c2_physical_wire_summaries": summ_96c2,
        "exp96c2_physical_wire_wilcoxon": wilc_96c2,
        "per_run_96a1": res_96a1,
        "per_run_96a2": res_96a2,
        "per_run_96b": res_96b,
        "per_run_96c1": res_96c1,
        "per_run_96c2": res_96c2,
    }
    assert_no_nonfinite(payload, "exp96")
    out_path = SUITE_DIR / ("exp96_smoke.json" if args.smoke else "exp96_priorityA_settlement.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
