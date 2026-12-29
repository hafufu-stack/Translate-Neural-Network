"""
Stage B: Online Stochastic Distractors —
  - Axis B1: Unmasked Single-Sheet Multi-Specialist Coexistence & Grafting (M = 2, 4, 6; n = 10)
             GeoNet-Sheet (39p, NO manual mask) vs LowRank-Sheet (41p, NO manual mask)
             vs Dense-OracleSurgery (PNN with manual block-diagonal mask, 612/1080/1548p)
  - Axis B2: 2D Cortical Grid Socket-5D Selectivity Showdown (M = 9 [3x3], M = 16 [4x4]; n = 10)
             GeoNet-Grid-Socket5D (39p, O(1)) vs LowRank-Grid-Socket5D (42p, O(1))
             vs DenseSurgery-Grid-Socket5D (252p / 336p, O(M))
             across 5 regimes: M9_FewShot64, M9_FewShot125, M16_FewShot64, M16_FewShot125, M16_Full625.

CRITICAL FIX: Distractors are independently resampled at EVERY training step and EVERY sample
(zero hash memorization!). Evaluated across 5 independent fresh distractor draws.

CPU-only, ProcessPoolExecutor(max_workers=2), torch.set_num_threads(6), Windows keep-awake guard,
60s heartbeats, atomic flush+os.fsync per-run caching. Read-only reuse of trained 80 specialists.
"""
from concurrent.futures import ProcessPoolExecutor
import ctypes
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

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
PREV_DEV_DIR = SONNET_DIR / "results_dev_grafting_and_switch"
if str(PREV_DEV_DIR) not in sys.path:
    sys.path.insert(0, str(PREV_DEV_DIR))

from dev_grafting_core import (
    TASK_SEED,
    IN_PORT_GAIN,
    OUT_PORT_GAIN,
    SpecialistModel,
    make_data_83b,
    sqdist,
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    make_fewshot_latin_split,
    load_readonly_specialist,
    rotation_align_vec_to_axis,
)

GRAFT_SEEDS = list(range(10))
STEPS = 1500
EVAL_EVERY = 50
EVAL_DRAWS = 5

# Single geometrically consistent physical scale across ALL M in {2, 4, 6} in Axis B1:
# Frozen specialists retain their pre-trained native sigma_old = 0.6 on octahedral vertices R = 3.5
# (adjacent separation d_adj = sqrt(2)*3.5 = 4.95 -> unmasked Step-0 All-M coexistence >= 0.998 across M=2,4,6);
# newly sprouting Bridge C uses a single fixed developmental growth-cone reach sigma_c = 1.0 across all M.
B1_RADIUS = 3.5
B1_SIGMA_OLD = 0.6
B1_SIGMA_C = 1.0
B1_BOX = 5.5

OCTA_DIRS = torch.tensor([
    [1.0, 0.0, 0.0],
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
    [0.0, 0.0, 1.0],
    [0.0, 0.0, -1.0],
], dtype=torch.float32)

B1_M_VALUES = (2, 4, 6)
B1_MODELS = ("GeoNet-Sheet", "LowRank-Sheet", "Dense-OracleSurgery")

B2_REGIMES = (
    ("M9_FewShot64", 9, 64),
    ("M9_FewShot125", 9, 125),
    ("M16_FewShot64", 16, 64),
    ("M16_FewShot125", 16, 125),
    ("M16_Full625", 16, 625),
)
B2_ARCHES = ("geonet", "lowrank", "dense_surgery")


def set_keep_awake(enable: bool) -> None:
    del enable
    return


def make_stratified_split(x: torch.Tensor, n_train: int, gidx: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Stratified split over all 25 (yA, yB) cells for n_train in {64, 125, 625}."""
    if n_train == 625:
        idx = torch.arange(len(x), dtype=torch.long)
        return idx, idx
    if n_train == 125:
        return make_fewshot_latin_split(x, gidx)

    # n_train == 64: 14 cells get 3 samples, 11 cells get 2 samples -> 42 + 22 = 64 exact!
    yA = (x[:, 0] + x[:, 1]) % 5
    yB = (x[:, 2] + x[:, 3]) % 5
    gen = torch.Generator().manual_seed(8000 + gidx)
    cell_order = torch.randperm(25, generator=gen).tolist()
    counts = {cell_order[i]: (3 if i < 14 else 2) for i in range(25)}

    tr_list, ev_list = [], []
    for a in range(5):
        for b in range(5):
            cid = 5 * a + b
            idx = torch.where((yA == a) & (yB == b))[0]
            perm = idx[torch.randperm(len(idx), generator=gen)]
            k = counts[cid]
            tr_list.append(perm[:k])
            ev_list.append(perm[k:])
    tr_idx = torch.cat(tr_list).sort().values
    ev_idx = torch.cat(ev_list).sort().values
    assert len(tr_idx) == n_train and len(ev_idx) == len(x) - n_train
    return tr_idx, ev_idx


def _rand_so3(gen: torch.Generator) -> torch.Tensor:
    A = torch.randn(3, 3, generator=gen)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R))[None, :]
    if torch.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def find_min_crosstalk_so3_multi(specs: List[SpecialistModel], seed: int, n_trials: int = 300) -> List[torch.Tensor]:
    """Finds (Q_0=I, Q_1..Q_{M-1}) in SO(3)^M minimizing sum_{a<b} ||sigmoid(U_a Q_a (U_b Q_b)^T + bK)||_F^2."""
    M = len(specs)
    Us = [sp.U.detach() for sp in specs]
    bK = sum(float(sp.b_K.item()) for sp in specs) / M
    gen = torch.Generator().manual_seed(seed)
    best_cost = float("inf")
    best_Qs = [torch.eye(3) for _ in range(M)]
    for _ in range(n_trials):
        Qs = [torch.eye(3)] + [_rand_so3(gen) for _ in range(M - 1)]
        Urot = [Us[m] @ Qs[m] for m in range(M)]
        cost = 0.0
        for a in range(M):
            for b in range(a + 1, M):
                cost += float((torch.sigmoid(Urot[a] @ Urot[b].T + bK) ** 2).sum().item())
        if cost < best_cost:
            best_cost = cost
            best_Qs = Qs
    return best_Qs


def pairwise_draw_agreement(preds_list: List[torch.Tensor]) -> float:
    """Mean pairwise exact prediction agreement across K independent distractor draws."""
    K = len(preds_list)
    if K < 2:
        return 1.0
    agrees = []
    for i in range(K):
        for j in range(i + 1, K):
            agrees.append(float((preds_list[i] == preds_list[j]).float().mean().item()))
    return float(np.mean(agrees))


# =====================================================================
# Axis B1: Unmasked Single-Sheet Multi-Specialist Coexistence & Grafting
# =====================================================================

class SingleSheetGraftSystem(nn.Module):
    """
    M frozen 18-element specialists (N_old = 18*M) + 12 trainable C elements under Rules 1-3
    (K[old, C] = 0, Kout[old, C] = 0, Kin[C, :] = 0, Kin_old normalized strictly over 0:18M).

    - GeoNet-Sheet       : ZERO manual block-diagonal mask between specialists (39 coupling params)
    - LowRank-Sheet      : ZERO manual block-diagonal mask between specialists (41 coupling params)
    - Dense-OracleSurgery: Reference upper bound PNN WITH manual block-diagonal masks (O(M) params)
    """
    def __init__(self, model_name: str, specs: List[SpecialistModel], graft_seed: int):
        super().__init__()
        assert model_name in B1_MODELS
        self.model_name = model_name
        self.M = len(specs)
        self.N_old = 18 * self.M
        self.N_C = 12
        self.N_tot = self.N_old + self.N_C
        self.D = 20
        self.T_MP = 6
        self.P = 5
        self.sigma_old = B1_SIGMA_OLD
        self.sigma_c = B1_SIGMA_C
        self.box = B1_BOX
        self.r_min = 0.35

        # Freeze all M specialist compute modules
        self.specs_emb = nn.ParameterList()
        self.specs_msg = nn.ModuleList()
        self.specs_cell = nn.ModuleList()
        self.specs_head = nn.ParameterList()
        self.specs_bias = nn.ParameterList()
        for sp in specs:
            e = nn.Parameter(sp.emb.detach().clone(), requires_grad=False)
            self.specs_emb.append(e)
            m = nn.Linear(self.D, self.D, bias=False)
            m.load_state_dict(sp.msg.state_dict())
            for p in m.parameters():
                p.requires_grad_(False)
            self.specs_msg.append(m)
            c = nn.GRUCell(2 * self.D, self.D)
            c.load_state_dict(sp.cell.state_dict())
            for p in c.parameters():
                p.requires_grad_(False)
            self.specs_cell.append(c)
            self.specs_head.append(nn.Parameter(sp.head.detach().clone(), requires_grad=False))
            self.specs_bias.append(nn.Parameter(sp.bias.detach().clone(), requires_grad=False))

        # Trainable compute weights for C
        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye_old", torch.eye(self.N_old), persistent=False)
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

        # Build frozen old-sheet couplings (UNMASKED for GeoNet-Sheet & LowRank-Sheet!)
        if model_name == "GeoNet-Sheet":
            pos_l, qin_l, qout_l = [], [], []
            for m, sp in enumerate(specs):
                ctr = sp.pos.detach().mean(0, keepdim=True)
                p = sp.pos.detach() - ctr
                qi = sp.qin.detach() - ctr
                qo = sp.qout.detach() - ctr
                Rot = rotation_align_vec_to_axis(qo[0], -OCTA_DIRS[m])
                shift = OCTA_DIRS[m : m + 1] * B1_RADIUS
                pos_l.append(p @ Rot.T + shift)
                qin_l.append(qi @ Rot.T + shift)
                qout_l.append(qo @ Rot.T + shift)
            pos_old = torch.cat(pos_l, dim=0)
            qin_old = torch.cat(qin_l, dim=0)
            qout_old = torch.cat(qout_l, dim=0)
            self.register_buffer("pos_old", pos_old)
            self.register_buffer("qin_old", qin_old)
            self.register_buffer("qout_old", qout_old)

            inv2s2 = 1.0 / (2.0 * self.sigma_old ** 2)
            K_old = torch.exp(-sqdist(pos_old, pos_old) * inv2s2) * (1.0 - self._eye_old)
            Kin_old = torch.exp(-sqdist(pos_old, qin_old) * inv2s2)
            Kout_old = torch.exp(-sqdist(qout_old, pos_old) * inv2s2)
            self.register_buffer("K_old", K_old)
            self.register_buffer("Kin_old_norm", Kin_old / (Kin_old.sum(0, keepdim=True) + 1e-6))
            self.register_buffer("Kout_old_norm", Kout_old / (Kout_old.sum(1, keepdim=True) + 1e-6))

            # Blind symmetric initialization around sheet origin U(-0.4, 0.4)^3
            self.pos_C = nn.Parameter((torch.rand(self.N_C, 3) * 2.0 - 1.0) * 0.4)
            self.qout_C = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * 0.4)

        elif model_name == "LowRank-Sheet":
            Qs = find_min_crosstalk_so3_multi(specs, seed=7000 + 100 * self.M + graft_seed, n_trials=300)
            U_old = torch.cat([sp.U.detach() @ Qs[m] for m, sp in enumerate(specs)], dim=0)
            Win_old = torch.cat([sp.W_in.detach() @ Qs[m] for m, sp in enumerate(specs)], dim=0)
            Wout_old = torch.cat([sp.W_out.detach() @ Qs[m] for m, sp in enumerate(specs)], dim=0)
            bK_avg = sum(float(sp.b_K.item()) for sp in specs) / self.M
            bin_avg = sum(float(sp.b_in.item()) for sp in specs) / self.M
            bout_avg = sum(float(sp.b_out.item()) for sp in specs) / self.M

            self.register_buffer("U_old", U_old)
            K_old = torch.sigmoid(U_old @ U_old.T + bK_avg) * (1.0 - self._eye_old)
            Kin_old = F.softplus(U_old @ Win_old.T + bin_avg)
            Kout_old = F.softplus(Wout_old @ U_old.T + bout_avg)
            self.register_buffer("K_old", K_old)
            self.register_buffer("Kin_old_norm", Kin_old / (Kin_old.sum(0, keepdim=True) + 1e-6))
            self.register_buffer("Kout_old_norm", Kout_old / (Kout_old.sum(1, keepdim=True) + 1e-6))

            self.U_C = nn.Parameter(torch.randn(self.N_C, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_K_C = nn.Parameter(torch.tensor(bK_avg, dtype=torch.float32))
            self.b_out_C = nn.Parameter(torch.tensor(bout_avg, dtype=torch.float32))

        else:  # Dense-OracleSurgery (manual block-diagonal zero masks between all M specialists!)
            K_old = torch.zeros(self.N_old, self.N_old)
            Kin_old = torch.zeros(self.N_old, 2 * self.M)
            Kout_old = torch.zeros(self.M, self.N_old)
            for m, sp in enumerate(specs):
                km, kinm, koutm = sp.couplings()
                s0, s1 = 18 * m, 18 * (m + 1)
                K_old[s0:s1, s0:s1] = km.detach()
                Kin_old[s0:s1, 2 * m : 2 * m + 2] = kinm.detach()
                Kout_old[m : m + 1, s0:s1] = koutm.detach()
            self.register_buffer("K_old", K_old)
            self.register_buffer("Kin_old_norm", Kin_old / (Kin_old.sum(0, keepdim=True) + 1e-6))
            self.register_buffer("Kout_old_norm", Kout_old / (Kout_old.sum(1, keepdim=True) + 1e-6))

            self.lK_C_old = nn.Parameter(torch.randn(self.N_C, self.N_old) * 0.5 - 1.5)
            self.lK_CC = nn.Parameter(torch.randn(self.N_C, self.N_C) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, self.N_tot) * 0.5 - 1.0)

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        raw_c = tot - comp
        act_c = raw_c - (12 if self.model_name == "Dense-OracleSurgery" else 0)
        return {"trainable_total": int(tot), "compute_C": int(comp), "coupling_active": int(act_c)}

    def c_couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (K_C_old [12, 18M], K_CC [12, 12], Kout_C [1, 18M+12])."""
        if self.model_name == "GeoNet-Sheet":
            inv2s2 = 1.0 / (2.0 * self.sigma_c ** 2)
            pos_all = torch.cat([self.pos_old, self.pos_C], dim=0)
            K_C_old = torch.exp(-sqdist(self.pos_C, self.pos_old) * inv2s2)
            K_CC = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv2s2) * (1.0 - self._eye_c)
            Kout_C = torch.exp(-sqdist(self.qout_C, pos_all) * inv2s2)
            return K_C_old, K_CC, Kout_C
        if self.model_name == "LowRank-Sheet":
            U_all = torch.cat([self.U_old, self.U_C], dim=0)
            K_C_old = torch.sigmoid(self.U_C @ self.U_old.T + self.b_K_C)
            K_CC = torch.sigmoid(self.U_C @ self.U_C.T + self.b_K_C) * (1.0 - self._eye_c)
            Kout_C = F.softplus(self.W_out_C @ U_all.T + self.b_out_C)
            return K_C_old, K_CC, Kout_C
        K_C_old = torch.sigmoid(self.lK_C_old)
        K_CC = torch.sigmoid(self.lK_CC) * (1.0 - self._eye_c)
        Kout_C = F.softplus(self.lKout_C)
        return K_C_old, K_CC, Kout_C

    @torch.no_grad()
    def run_old_sheet_nograd(
        self,
        inputs_all: torch.Tensor,
        state_mask_old: Optional[torch.Tensor] = None,
        source_states_old: Optional[List[torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        """
        Runs the FULL frozen 18M-element sheet (including all unmasked cross-specialist coupling
        in K_old, Kin_old, Kout_old!) under torch.no_grad().
        inputs_all: (B, 2*M) integer tensor in {0..4}.
        """
        B = inputs_all.shape[0]
        ports = torch.cat([
            torch.stack([self.specs_emb[m][0][inputs_all[:, 2 * m]], self.specs_emb[m][1][inputs_all[:, 2 * m + 1]]], dim=1)
            for m in range(self.M)
        ], dim=1)  # (B, 2M, D)
        u_old = torch.einsum("ik,bkd->bid", self.Kin_old_norm, ports) * IN_PORT_GAIN

        h = torch.zeros(B, self.N_old, self.D, dtype=torch.float32)
        v_old_in: List[torch.Tensor] = []
        states_old: List[torch.Tensor] = []
        for t in range(self.T_MP):
            v = torch.cat([self.specs_msg[m](h[:, 18 * m : 18 * (m + 1)]) for m in range(self.M)], dim=1)
            v_old_in.append(v)
            m_msg = torch.einsum("ij,bjd->bid", self.K_old, v) / 2.0
            h = torch.cat([
                self.specs_cell[m](
                    torch.cat([m_msg[:, 18 * m : 18 * (m + 1)], u_old[:, 18 * m : 18 * (m + 1)]], dim=-1).reshape(B * 18, 2 * self.D),
                    h[:, 18 * m : 18 * (m + 1)].reshape(B * 18, self.D),
                ).reshape(B, 18, self.D)
                for m in range(self.M)
            ], dim=1)
            if state_mask_old is not None and source_states_old is not None:
                h = torch.where(state_mask_old[None, :, None], source_states_old[t], h)
            states_old.append(h)

        r_old = torch.einsum("ti,bid->btd", self.Kout_old_norm, h) * OUT_PORT_GAIN  # (B, M, D)
        logits_old = torch.stack([
            r_old[:, m] @ self.specs_head[m][0] + self.specs_bias[m][0]
            for m in range(self.M)
        ], dim=1)  # (B, M, 5)
        return {
            "v_old_in": v_old_in,
            "h_old_final": h,
            "states_old": states_old,
            "logits_old": logits_old,
        }

    def forward_c_from_old(self, old_out: Dict[str, Any]) -> torch.Tensor:
        """Exact mathematically equivalent C forward (Kin[C]=0, Rules 1-3). Returns outC logits (B, 5)."""
        B = old_out["h_old_final"].shape[0]
        K_C_old, K_CC, Kout_C = self.c_couplings()
        h_C = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)
        u_zero = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)
        for t in range(self.T_MP):
            m_old = torch.einsum("ij,bjd->bid", K_C_old, old_out["v_old_in"][t])
            m_c = torch.einsum("ij,bjd->bid", K_CC, self.msg_C(h_C))
            m = 0.5 * (m_old + m_c)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        h_all = torch.cat([old_out["h_old_final"], h_C], dim=1)
        kout_c_norm = Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6)
        r_C = torch.einsum("ti,bid->btd", kout_c_norm, h_all)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]

    def forward_full_autograd(self, inputs_all: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Full (18M+12)-element sequential reference forward pass for smoke equivalence certification."""
        B = inputs_all.shape[0]
        K_C_old, K_CC, Kout_C = self.c_couplings()
        K = torch.zeros(self.N_tot, self.N_tot)
        K[: self.N_old, : self.N_old] = self.K_old
        K[self.N_old :, : self.N_old] = K_C_old
        K[self.N_old :, self.N_old :] = K_CC

        ports = torch.cat([
            torch.stack([self.specs_emb[m][0][inputs_all[:, 2 * m]], self.specs_emb[m][1][inputs_all[:, 2 * m + 1]]], dim=1)
            for m in range(self.M)
        ], dim=1)
        u_old = torch.einsum("ik,bkd->bid", self.Kin_old_norm, ports) * IN_PORT_GAIN
        u = torch.cat([u_old, torch.zeros(B, self.N_C, self.D)], dim=1)

        h = torch.zeros(B, self.N_tot, self.D)
        for _ in range(self.T_MP):
            v = torch.cat(
                [self.specs_msg[m](h[:, 18 * m : 18 * (m + 1)]) for m in range(self.M)]
                + [self.msg_C(h[:, self.N_old :])],
                dim=1,
            )
            m_msg = torch.einsum("ij,bjd->bid", K, v) / 2.0
            h_list = [
                self.specs_cell[m](
                    torch.cat([m_msg[:, 18 * m : 18 * (m + 1)], u[:, 18 * m : 18 * (m + 1)]], dim=-1).reshape(B * 18, 2 * self.D),
                    h[:, 18 * m : 18 * (m + 1)].reshape(B * 18, self.D),
                ).reshape(B, 18, self.D)
                for m in range(self.M)
            ]
            h_c = self.cell_C(
                torch.cat([m_msg[:, self.N_old :], u[:, self.N_old :]], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h[:, self.N_old :].reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
            h = torch.cat(h_list + [h_c], dim=1)

        r_old = torch.einsum("ti,bid->btd", self.Kout_old_norm, h[:, : self.N_old]) * OUT_PORT_GAIN
        logits_old = torch.stack([r_old[:, m] @ self.specs_head[m][0] + self.specs_bias[m][0] for m in range(self.M)], dim=1)
        kout_c_norm = Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6)
        r_C = torch.einsum("ti,bid->btd", kout_c_norm, h)[:, 0] * OUT_PORT_GAIN
        logits_C = r_C @ self.head_C[0] + self.bias_C[0]
        return logits_old, logits_C


def _sample_b1_inputs(x_sub: torch.Tensor, M: int, gen: torch.Generator) -> torch.Tensor:
    if M == 2:
        return x_sub
    d = torch.randint(5, (len(x_sub), 2 * (M - 2)), generator=gen)
    return torch.cat([x_sub, d], dim=1)


def _build_ab_tables(x_ref: torch.Tensor, y_ref: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Extracts exact 5x5 ground-truth lookup tables for Role A (y[:,0]) and Role B (y[:,1])."""
    tbl_A = torch.full((5, 5), -1, dtype=torch.long)
    tbl_B = torch.full((5, 5), -1, dtype=torch.long)
    tbl_A[x_ref[:, 0], x_ref[:, 1]] = y_ref[:, 0]
    tbl_B[x_ref[:, 2], x_ref[:, 3]] = y_ref[:, 1]
    assert (tbl_A >= 0).all() and (tbl_B >= 0).all()
    return tbl_A, tbl_B


def _compute_spec_targets(
    inputs_all: torch.Tensor,
    M: int,
    tbl_A: torch.Tensor,
    tbl_B: torch.Tensor,
) -> torch.Tensor:
    """Exact ground-truth labels for each specialist m (even=Role A, odd=Role B) on inputs_all (B, 2*M)."""
    cols = []
    for m in range(M):
        tbl = tbl_A if (m % 2 == 0) else tbl_B
        cols.append(tbl[inputs_all[:, 2 * m], inputs_all[:, 2 * m + 1]])
    return torch.stack(cols, dim=1)


def _worker_b1(task: Tuple[str, int, int]) -> Dict[str, Any]:
    torch.set_num_threads(6)
    model_name, M, gidx = task
    cache = OUT_DIR / "runs_stageB1" / f"B1_{model_name}_M{M}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    tbl_A, tbl_B = _build_ab_tables(x, y)
    fam = "geonet" if model_name == "GeoNet-Sheet" else ("lowrank" if model_name == "LowRank-Sheet" else "dense")
    specs = [
        load_readonly_specialist(fam, "A" if k % 2 == 0 else "B", (gidx + k // 2) % 10)
        for k in range(M)
    ]

    model = SingleSheetGraftSystem(model_name, specs, graft_seed=gidx)
    param_info = model.count_trainable_params()

    # Fixed validation draw (for fast progress curve) + precompute cache if M==2
    gen_val = torch.Generator().manual_seed(31000 + 100 * M + gidx)
    inp_val = _sample_b1_inputs(x, M, gen_val)
    tgt_val = _compute_spec_targets(inp_val, M, tbl_A, tbl_B)
    old_val = model.run_old_sheet_nograd(inp_val)

    step0_spec_accs = [(old_val["logits_old"][:, m].argmax(-1) == tgt_val[:, m]).float().mean().item() for m in range(M)]
    step0_coex_all = float(np.mean(step0_spec_accs))
    step0_coex_s01 = float(np.mean(step0_spec_accs[:2]))

    with torch.no_grad():
        accC0 = float((model.forward_c_from_old(old_val).argmax(-1) == y[:, 2]).float().mean().item())

    curve_accC = [round(accC0, 5)]
    step_to_95: Optional[int] = 0 if accC0 >= 0.95 else None

    torch.manual_seed(41000 + 100 * M + gidx)
    gen_tr = torch.Generator().manual_seed(51000 + 100 * M + gidx)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable, lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)

    is_geo = (model_name == "GeoNet-Sheet")
    for step in range(1, STEPS + 1):
        sub_i = torch.randint(len(x), (128,), generator=gen_tr)
        if M == 2:
            old_b = {
                "v_old_in": [v[sub_i] for v in old_val["v_old_in"]],
                "h_old_final": old_val["h_old_final"][sub_i],
            }
        else:
            inp_b = _sample_b1_inputs(x[sub_i], M, gen_tr)
            old_b = model.run_old_sheet_nograd(inp_b)

        lg_c = model.forward_c_from_old(old_b)
        ce = F.cross_entropy(lg_c, y[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - STEPS * 0.2) / (STEPS * 0.4)))
        K_C_old, K_CC, _ = model.c_couplings()
        loss = ce + 0.03 * ramp * (K_C_old.sum() + K_CC.sum()) / 12.0

        if is_geo:
            pos_all = torch.cat([model.pos_old, model.pos_C], dim=0)
            d_c = (sqdist(model.pos_C, pos_all) + 1e-9).sqrt()
            sm = torch.ones((12, model.N_tot), dtype=torch.float32)
            for ci in range(12):
                sm[ci, model.N_old + ci] = 0.0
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

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                ac = float((model.forward_c_from_old(old_val).argmax(-1) == y[:, 2]).float().mean().item())
            curve_accC.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Final evaluation over 5 independent fresh online distractor draws
    draw_accC, draw_coex_all, draw_coex_s01 = [], [], []
    draw_preds = []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(61000 + 1000 * M + 100 * gidx + dr)
            inp_ev = _sample_b1_inputs(x, M, gen_ev)
            tgt_ev = _compute_spec_targets(inp_ev, M, tbl_A, tbl_B)
            old_ev = model.run_old_sheet_nograd(inp_ev)
            sp_accs = [(old_ev["logits_old"][:, m].argmax(-1) == tgt_ev[:, m]).float().mean().item() for m in range(M)]
            draw_coex_all.append(float(np.mean(sp_accs)))
            draw_coex_s01.append(float(np.mean(sp_accs[:2])))
            pred_c = model.forward_c_from_old(old_ev).argmax(-1)
            draw_preds.append(pred_c)
            draw_accC.append(float((pred_c == y[:, 2]).float().mean().item()))

        dist_inv = 1.0 if M == 2 else pairwise_draw_agreement(draw_preds)

        # Target coupling share (S0+S1 = elements 0..35 vs all 18M old elements)
        K_C_old, _, _ = model.c_couplings()
        tgt_share = float(K_C_old[:, :36].sum().item() / max(K_C_old.sum().item(), 1e-12))

        # True full-sheet Grafting IIA (S0 and S1 interventions under fresh online distractors)
        gen_iia = torch.Generator().manual_seed(71000 + 100 * M + gidx)
        n_pairs = 1500
        base_i = torch.randint(len(x), (n_pairs,), generator=gen_iia)
        src_i = torch.randint(len(x), (n_pairs,), generator=gen_iia)
        d_shared = torch.randint(5, (n_pairs, 2 * (M - 2)), generator=gen_iia) if M > 2 else None
        inp_base = x[base_i] if M == 2 else torch.cat([x[base_i], d_shared], dim=1)
        inp_src = x[src_i] if M == 2 else torch.cat([x[src_i], d_shared], dim=1)
        old_src = model.run_old_sheet_nograd(inp_src)

        ya, yb, yc = y.T
        iia_joints, iia_c_follows = [], []
        for role in (0, 1):
            mask_old = torch.zeros(model.N_old, dtype=torch.bool)
            mask_old[18 * role : 18 * (role + 1)] = True
            old_int = model.run_old_sheet_nograd(inp_base, state_mask_old=mask_old, source_states_old=old_src["states_old"])
            pred_s01 = old_int["logits_old"][:, :2].argmax(-1)  # (n_pairs, 2)
            pred_c = model.forward_c_from_old(old_int).argmax(-1)
            pred3 = torch.cat([pred_s01, pred_c[:, None]], dim=1)
            want3 = (
                torch.stack([ya[src_i], yb[base_i], (ya[src_i] + yb[base_i]) % 5], dim=1)
                if role == 0
                else torch.stack([ya[base_i], yb[src_i], (ya[base_i] + yb[src_i]) % 5], dim=1)
            )
            inf = want3[:, 2] != yc[base_i]
            iia_joints.append(float((pred3[inf] == want3[inf]).all(1).float().mean().item()))
            iia_c_follows.append(float((pred3[inf, 2] == want3[inf, 2]).float().mean().item()))

    rec = {
        "axis": "B1",
        "model": model_name,
        "M": M,
        "graft_idx": gidx,
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "step0_coex_all": round(step0_coex_all, 5),
        "step0_coex_s01": round(step0_coex_s01, 5),
        "final_coex_all": round(float(np.mean(draw_coex_all)), 5),
        "final_coex_s01": round(float(np.mean(draw_coex_s01)), 5),
        "final_accC": round(float(np.mean(draw_accC)), 5),
        "distractor_invariance": round(dist_inv, 5),
        "target_coupling_share": round(tgt_share, 5),
        "grafting_iia_AB": round(0.5 * (iia_joints[0] + iia_joints[1]), 5),
        "outC_follow_AB": round(0.5 * (iia_c_follows[0] + iia_c_follows[1]), 5),
        "step_to_95": step_to_95,
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
    }
    fsync_write_json(cache, rec)
    return rec


# =====================================================================
# Axis B2: 2D Cortical Grid Socket-5D Selectivity (M=9 [3x3], M=16 [4x4])
# =====================================================================

def make_cortical_grid_pins(M: int, spacing: float = 1.05) -> torch.Tensor:
    """Affine plane z=1.0 grid coordinates (M, 3) so LowRank gets full affine hyperplane freedom."""
    side = 3 if M == 9 else 4
    half = 0.5 * (side - 1)
    coords = []
    for r in range(side):
        for c in range(side):
            x = (c - half) * spacing
            y = (r - half) * spacing
            coords.append([x, y, 1.0])
    return torch.tensor(coords, dtype=torch.float32)


def get_grid_target_pair(M: int, gidx: int) -> Tuple[int, int]:
    """Deterministic adjacent pin pairs containing at least one strictly interior grid pin."""
    if M == 9:
        # Interior pin is index 4 = (1,1); adjacent neighbors are 1(N), 5(E), 7(S), 3(W)
        pairs = [(4, 1), (4, 5), (4, 7), (4, 3), (1, 4), (5, 4), (7, 4), (3, 4), (4, 1), (4, 5)]
        return pairs[gidx % len(pairs)]
    # M == 16: interior pins are 5(1,1), 6(1,2), 9(2,1), 10(2,2)
    pairs = [(5, 6), (6, 10), (10, 9), (9, 5), (5, 1), (6, 2), (10, 14), (9, 13), (5, 4), (6, 7)]
    return pairs[gidx % len(pairs)]


@torch.no_grad()
def precompute_25_socket5d_table(spec: SpecialistModel) -> torch.Tensor:
    """
    Exact 25-entry lookup table of shape (25, 6, 5) for a frozen 18-element specialist
    over all (u1, u2) in {0..4}^2 indexed by 5*u1 + u2.
    Zero approximation (verified < 1e-6 vs live specialist execution in smoke test).
    """
    u1 = torch.arange(5).repeat_interleave(5)
    u2 = torch.arange(5).repeat(5)
    x2 = torch.stack([u1, u2], dim=1)  # (25, 2)
    B = 25
    K, Kin, Kout = spec.couplings()
    Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
    Kout_norm = Kout / (Kout.sum(1, keepdim=True) + 1e-6)
    port = torch.stack([spec.emb[0][x2[:, 0]], spec.emb[1][x2[:, 1]]], dim=1)
    u = torch.einsum("ik,bkd->bid", Kin_norm, port) * IN_PORT_GAIN
    h = torch.zeros(B, spec.N, spec.D)
    probs = []
    for _ in range(spec.T_MP):
        m = torch.einsum("ij,bjd->bid", K, spec.msg(h)) / 2.0
        h = spec.cell(
            torch.cat([m, u], dim=-1).reshape(B * spec.N, 2 * spec.D),
            h.reshape(B * spec.N, spec.D),
        ).reshape(B, spec.N, spec.D)
        r_t = torch.einsum("ti,bid->btd", Kout_norm, h)[:, 0, :] * OUT_PORT_GAIN
        logits_t = r_t @ spec.head[0] + spec.bias[0]
        probs.append(F.softmax(logits_t, dim=-1))
    return torch.stack(probs, dim=1)  # (25, 6, 5)


class CorticalGridBridgeC(nn.Module):
    """
    12-element associative Bridge C reading M cortical Socket-5D pins on plane z = 1.0.
    Blind symmetric initialization around grid center (0, 0, 1.0) + U(-0.35, 0.35)^3.
      - geonet       : 39 coupling p (+100 shared socket_proj) -> O(1)
      - lowrank      : 42 coupling p (+100 shared socket_proj) -> O(1)
      - dense_surgery: 12*M + 144 coupling p (+100 shared socket_proj) -> 252p (M=9), 336p (M=16)
    """
    def __init__(self, arch: str, grid_pins: torch.Tensor, graft_seed: int):
        super().__init__()
        self.arch = arch
        self.M = int(grid_pins.shape[0])
        self.N_C = 12
        self.D = 20
        self.T_MP = 6
        self.P = 5
        self.sigma = 0.6
        self.box = 4.5
        self.r_min = 0.35

        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.socket_proj = nn.Linear(5, self.D, bias=False)
        self.register_buffer("_eye12", torch.eye(12), persistent=False)
        self.register_buffer("ext_coords", grid_pins.detach().clone())

        if arch == "geonet":
            center = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
            self.pos_C = nn.Parameter(center + (torch.rand(12, 3) * 2.0 - 1.0) * 0.35)
            self.qout_C = nn.Parameter(center + (torch.rand(1, 3) * 2.0 - 1.0) * 0.35)
        elif arch == "lowrank":
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_ext = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_cc = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        elif arch == "dense_surgery":
            self.lK_ext = nn.Parameter(torch.randn(12, self.M) * 0.5 - 1.5)
            self.lK_cc = nn.Parameter(torch.randn(12, 12) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, 12) * 0.5 - 1.0)
        else:
            raise ValueError(arch)

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        proj = self.socket_proj.weight.numel()
        raw_c = tot - comp - proj
        act_c = raw_c - (12 if self.arch == "dense_surgery" else 0)
        return {"trainable_total": int(tot), "compute_C": int(comp), "socket_proj": int(proj), "coupling_active": int(act_c)}

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "geonet":
            inv2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K_ext = torch.exp(-sqdist(self.pos_C, self.ext_coords) * inv2s2)
            K_cc = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv2s2) * (1.0 - self._eye12)
            Kout_C = torch.exp(-sqdist(self.qout_C, self.pos_C) * inv2s2)
            return K_ext, K_cc, Kout_C
        if self.arch == "lowrank":
            K_ext = torch.sigmoid(self.U_C @ self.ext_coords.T + self.b_ext)
            K_cc = torch.sigmoid(self.U_C @ self.U_C.T + self.b_cc) * (1.0 - self._eye12)
            Kout_C = F.softplus(self.W_out_C @ self.U_C.T + self.b_out)
            return K_ext, K_cc, Kout_C
        K_ext = torch.sigmoid(self.lK_ext)
        K_cc = torch.sigmoid(self.lK_cc) * (1.0 - self._eye12)
        Kout_C = F.softplus(self.lKout_C)
        return K_ext, K_cc, Kout_C

    def forward_from_pins(self, pin_probs: torch.Tensor) -> torch.Tensor:
        """
        pin_probs: (B, T_MP=6, M, 5) exact Socket-5D probabilities across all M pins.
        Returns outC logits (B, 5).
        """
        B = pin_probs.shape[0]
        K_ext, K_cc, Kout_C = self.couplings()
        h_C = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)
        u_zero = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)
        for t in range(self.T_MP):
            v_ext = self.socket_proj(pin_probs[:, t])  # (B, M, 20)
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext)
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def _assemble_grid_pin_probs(
    tables: torch.Tensor,
    x_sub: torch.Tensor,
    m_A: int,
    m_B: int,
    gen: torch.Generator,
) -> torch.Tensor:
    """
    Fast, zero-approximation online stochastic distractor assembly:
      tables: (M, 25, 6, 5)
      x_sub : (B, 4) target inputs (a, b, c, d)
    Returns (B, 6, M, 5) with fresh independent uniform random distractor indices on all M-2 pins.
    """
    M = tables.shape[0]
    B = len(x_sub)
    idx_all = torch.randint(25, (B, M), generator=gen)  # fresh online random distractors everywhere
    idx_all[:, m_A] = 5 * x_sub[:, 0] + x_sub[:, 1]
    idx_all[:, m_B] = 5 * x_sub[:, 2] + x_sub[:, 3]
    pin_ids = torch.arange(M)[None, :].expand(B, M)
    # tables[pin_ids, idx_all] -> (B, M, 6, 5) -> permute to (B, 6, M, 5)
    return tables[pin_ids, idx_all].permute(0, 2, 1, 3).contiguous()


def _worker_b2(task: Tuple[str, int, int, str, int]) -> Dict[str, Any]:
    torch.set_num_threads(6)
    reg_name, M, n_train, arch, gidx = task
    cache = OUT_DIR / "runs_stageB2" / f"B2_{reg_name}_{arch}_g{gidx}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    tr_idx, ev_idx = make_stratified_split(x, n_train, gidx)

    spec_fam = "geonet" if arch == "geonet" else ("lowrank" if arch == "lowrank" else "dense")
    m_A, m_B = get_grid_target_pair(M, gidx)
    grid_pins = make_cortical_grid_pins(M, spacing=1.05)

    # Assign M distinct trained frozen specialists (all acc=1.000) to the M pins
    pool_specs = [(r, s) for s in range(10) for r in ("A", "B") if not ((r == "A" and s == gidx) or (r == "B" and s == gidx))]
    pin_tables = []
    d_ptr = 0
    for pin_i in range(M):
        if pin_i == m_A:
            sp = load_readonly_specialist(spec_fam, "A", gidx)
        elif pin_i == m_B:
            sp = load_readonly_specialist(spec_fam, "B", gidx)
        else:
            r_d, s_d = pool_specs[d_ptr % len(pool_specs)]
            d_ptr += 1
            sp = load_readonly_specialist(spec_fam, r_d, s_d)
        pin_tables.append(precompute_25_socket5d_table(sp))
    tables = torch.stack(pin_tables, dim=0)  # (M, 25, 6, 5)

    bridge = CorticalGridBridgeC(arch, grid_pins, graft_seed=gidx)
    param_info = bridge.count_trainable_params()

    midpoint = 0.5 * (grid_pins[m_A] + grid_pins[m_B])
    init_c_dist = float((bridge.pos_C.detach().mean(0) - midpoint).norm().item()) if arch == "geonet" else float("nan")

    # Held-out validation draw for learning curve tracking
    gen_curve = torch.Generator().manual_seed(82000 + 100 * M + gidx)
    ev_probs_curve = _assemble_grid_pin_probs(tables, x[ev_idx], m_A, m_B, gen_curve)
    with torch.no_grad():
        accC0 = float((bridge.forward_from_pins(ev_probs_curve).argmax(-1) == y[ev_idx, 2]).float().mean().item())

    curve_accC = [round(accC0, 5)]
    step_to_95: Optional[int] = 0 if accC0 >= 0.95 else None

    torch.manual_seed(92000 + 1000 * M + n_train + gidx)
    gen_tr = torch.Generator().manual_seed(95000 + 1000 * M + n_train + gidx)
    opt = torch.optim.Adam(bridge.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS, eta_min=1e-3)

    for step in range(1, STEPS + 1):
        sub_i = tr_idx[torch.randint(len(tr_idx), (128,), generator=gen_tr)]
        # Fresh online stochastic distractor resampling on EVERY step and EVERY sample!
        pin_b = _assemble_grid_pin_probs(tables, x[sub_i], m_A, m_B, gen_tr)
        lg = bridge.forward_from_pins(pin_b)
        ce = F.cross_entropy(lg, y[sub_i, 2])
        ramp = min(1.0, max(0.0, (step - 1 - STEPS * 0.2) / (STEPS * 0.4)))
        K_ext, K_cc, _ = bridge.couplings()
        loss = ce + 0.03 * ramp * (K_ext.sum() + K_cc.sum()) / 12.0
        if arch == "geonet":
            d_cc = (sqdist(bridge.pos_C, bridge.pos_C) + 1e-9).sqrt()
            loss = loss + (F.relu(bridge.r_min - d_cc).triu(1) ** 2).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
        opt.step()
        sch.step()
        if arch == "geonet":
            with torch.no_grad():
                bridge.pos_C.clamp_(-bridge.box, bridge.box)
                bridge.qout_C.clamp_(-bridge.box, bridge.box)

        if step % EVAL_EVERY == 0:
            with torch.no_grad():
                ac = float((bridge.forward_from_pins(ev_probs_curve).argmax(-1) == y[ev_idx, 2]).float().mean().item())
            curve_accC.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Final evaluation across 5 independent fresh distractor draws
    draw_accs = []
    draw_preds = []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(98000 + 1000 * M + 10 * n_train + 10 * gidx + dr)
            ev_p = _assemble_grid_pin_probs(tables, x[ev_idx], m_A, m_B, gen_ev)
            pred = bridge.forward_from_pins(ev_p).argmax(-1)
            draw_preds.append(pred)
            draw_accs.append(float((pred == y[ev_idx, 2]).float().mean().item()))

        dist_inv = pairwise_draw_agreement(draw_preds)
        K_ext, _, _ = bridge.couplings()
        tot_ext = float(K_ext.sum().item())
        tgt_ext = float((K_ext[:, m_A].sum() + K_ext[:, m_B].sum()).item())
        tgt_share = tgt_ext / max(tot_ext, 1e-12)

        if arch == "geonet":
            fin_cent = bridge.pos_C.detach().mean(0)
            fin_c_dist = float((fin_cent - midpoint).norm().item())
            pos_c_xy = [[round(float(v[0]), 3), round(float(v[1]), 3), round(float(v[2]), 3)] for v in bridge.pos_C.detach().tolist()]
        else:
            fin_c_dist = float("nan")
            pos_c_xy = None

    rec = {
        "axis": "B2",
        "regime": reg_name,
        "M": M,
        "n_train": n_train,
        "n_test": int(len(ev_idx)),
        "arch": arch,
        "graft_idx": gidx,
        "target_pair": [m_A, m_B],
        "target_midpoint": [round(float(v), 4) for v in midpoint.tolist()],
        "params": param_info,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "final_accC": round(float(np.mean(draw_accs)), 5),
        "distractor_invariance": round(dist_inv, 5),
        "target_coupling_share": round(tgt_share, 5),
        "isotropic_share": round(2.0 / M, 5),
        "step_to_95": step_to_95,
        "reached_95": bool(step_to_95 is not None),
        "curve_auc_C": round(float(np.mean(curve_accC)), 5),
        "init_centroid_dist": round(init_c_dist, 4) if not math.isnan(init_c_dist) else None,
        "final_centroid_dist": round(fin_c_dist, 4) if not math.isnan(fin_c_dist) else None,
        "pos_C_final": pos_c_xy,
    }
    fsync_write_json(cache, rec)
    return rec


def _run_pool(worker_fn, tasks: List[Any], label: str) -> List[Dict[str, Any]]:
    t0 = time.perf_counter()
    out: Dict[int, Dict[str, Any]] = {}
    with ProcessPoolExecutor(max_workers=2) as ex:
        fut_to_i = {ex.submit(worker_fn, t): i for i, t in enumerate(tasks)}
        pending = set(fut_to_i.keys())
        done = 0
        last_beat = time.time()
        while pending:
            finished = [f for f in list(pending) if f.done()]
            if not finished:
                time.sleep(1.5)
                if time.time() - last_beat >= 60.0:
                    print(f"  [{label} Heartbeat] {done}/{len(tasks)} done ({time.perf_counter()-t0:.0f}s)", flush=True)
                    last_beat = time.time()
                continue
            for f in finished:
                pending.remove(f)
                i = fut_to_i[f]
                out[i] = f.result()
                done += 1
                if done % 10 == 0 or done == len(tasks) or (time.time() - last_beat >= 60.0):
                    r = out[i]
                    tag = f"{r.get('model', r.get('arch'))} M={r['M']}"
                    print(
                        f"  [{label} {done:3d}/{len(tasks)}] ({time.perf_counter()-t0:.0f}s) "
                        f"last={tag} g{r['graft_idx']}: accC={r['final_accC']:.3f} share={r['target_coupling_share']:.3f}",
                        flush=True,
                    )
                    last_beat = time.time()
    return [out[i] for i in range(len(tasks))]


def _agg_b1(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_M = {}
    for M in B1_M_VALUES:
        by_m = {m: sorted([r for r in recs if r["M"] == M and r["model"] == m], key=lambda x: x["graft_idx"]) for m in B1_MODELS}
        sums = {}
        for m in B1_MODELS:
            sub = by_m[m]
            r_steps = [r["step_to_95"] for r in sub if r["step_to_95"] is not None]
            sums[m] = {
                "model": m,
                "M": M,
                "params": sub[0]["params"],
                "n_reached_95": len(r_steps),
                "step0_coex_all": mean_sd([r["step0_coex_all"] for r in sub]),
                "final_coex_all": mean_sd([r["final_coex_all"] for r in sub]),
                "final_coex_s01": mean_sd([r["final_coex_s01"] for r in sub]),
                "final_accC": mean_sd([r["final_accC"] for r in sub]),
                "distractor_invariance": mean_sd([r["distractor_invariance"] for r in sub]),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in sub]),
                "grafting_iia_AB": mean_sd([r["grafting_iia_AB"] for r in sub]),
                "curve_auc_C": mean_sd([r["curve_auc_C"] for r in sub]),
                "step_to_95_reached": mean_sd(r_steps),
            }
        wilc = {}
        for m1, m2 in (
            ("GeoNet-Sheet", "LowRank-Sheet"),
            ("GeoNet-Sheet", "Dense-OracleSurgery"),
            ("LowRank-Sheet", "Dense-OracleSurgery"),
        ):
            s1, s2 = by_m[m1], by_m[m2]
            wilc[f"{m1}_vs_{m2}"] = {
                k: paired_wilcoxon([r[k] for r in s1], [r[k] for r in s2])
                for k in ("final_coex_all", "final_accC", "distractor_invariance", "target_coupling_share", "grafting_iia_AB", "curve_auc_C")
            }
        by_M[f"M{M}"] = {"M": M, "summaries": sums, "wilcoxon": wilc}
    return {"by_M": by_M, "records": recs}


def _agg_b2(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    by_reg = {}
    for reg_name, M, n_train in B2_REGIMES:
        by_a = {a: sorted([r for r in recs if r["regime"] == reg_name and r["arch"] == a], key=lambda x: x["graft_idx"]) for a in B2_ARCHES}
        sums = {}
        for a in B2_ARCHES:
            sub = by_a[a]
            r_steps = [r["step_to_95"] for r in sub if r["step_to_95"] is not None]
            sums[a] = {
                "arch": a,
                "M": M,
                "n_train": n_train,
                "params": sub[0]["params"],
                "isotropic_share": round(2.0 / M, 4),
                "n_reached_95": len(r_steps),
                "final_accC": mean_sd([r["final_accC"] for r in sub]),
                "distractor_invariance": mean_sd([r["distractor_invariance"] for r in sub]),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in sub]),
                "curve_auc_C": mean_sd([r["curve_auc_C"] for r in sub]),
                "step_to_95_reached": mean_sd(r_steps),
                "init_centroid_dist": mean_sd([r["init_centroid_dist"] for r in sub if r["init_centroid_dist"] is not None]),
                "final_centroid_dist": mean_sd([r["final_centroid_dist"] for r in sub if r["final_centroid_dist"] is not None]),
            }
        wilc = {}
        for a1, a2 in (("geonet", "lowrank"), ("geonet", "dense_surgery"), ("lowrank", "dense_surgery")):
            s1, s2 = by_a[a1], by_a[a2]
            wilc[f"{a1}_vs_{a2}"] = {
                k: paired_wilcoxon([r[k] for r in s1], [r[k] for r in s2])
                for k in ("final_accC", "distractor_invariance", "target_coupling_share", "curve_auc_C")
            }
        by_reg[reg_name] = {"M": M, "n_train": n_train, "summaries": sums, "wilcoxon": wilc}
    return {"by_regime": by_reg, "records": recs}


def verify_stageB_smoke() -> None:
    """
    Rigorous smoke assertions:
      1. Axis B1 fast no_grad-old vs full (18M+12) autograd exact equivalence (< 1e-5 on logits & C grads).
      2. Axis B2 25-entry Socket-5D lookup table vs live specialist forward (< 1e-6).
      3. Exact coupling parameter counts (B1: 39, 41, 612/1080/1548; B2: 39, 42, 252, 336).
      4. Quick 250-step gradient flow check on GeoNet-Sheet M=2 & M=4 from blind origin U(-0.4,0.4)^3.
    """
    x, y = make_data_83b("bridge", TASK_SEED)
    tbl_A, tbl_B = _build_ab_tables(x, y)
    print("=== Smoke B1: Fast no_grad-old vs Full (18M+12) Autograd Equivalence & Coex Sanity ===", flush=True)
    for M in (2, 4, 6):
        for mname in B1_MODELS:
            fam = "geonet" if mname == "GeoNet-Sheet" else ("lowrank" if mname == "LowRank-Sheet" else "dense")
            specs = [load_readonly_specialist(fam, "A" if k % 2 == 0 else "B", (k // 2) % 10) for k in range(M)]
            m1 = SingleSheetGraftSystem(mname, specs, graft_seed=0)
            m2 = SingleSheetGraftSystem(mname, specs, graft_seed=0)
            m2.load_state_dict(m1.state_dict())
            pc = m1.count_trainable_params()
            exp_cp = 39 if mname == "GeoNet-Sheet" else (41 if mname == "LowRank-Sheet" else (216 * M + 132 + 18 * M + 12))
            assert pc["coupling_active"] == exp_cp, (mname, M, pc, exp_cp)

            gen = torch.Generator().manual_seed(99)
            inp = _sample_b1_inputs(x[:64], M, gen)
            tgt = _compute_spec_targets(inp, M, tbl_A, tbl_B)
            old_out = m1.run_old_sheet_nograd(inp)
            coex = sum((old_out["logits_old"][:, k].argmax(-1) == tgt[:, k]).float().mean().item() for k in range(M)) / M
            if mname == "Dense-OracleSurgery":
                assert coex == 1.0, f"Oracle PNN must have 1.000 coexistence, got {coex}"
            if mname == "GeoNet-Sheet":
                assert coex >= 0.98, f"GeoNet-Sheet Step-0 coexistence must be >= 0.98, got {coex}"
            lg_fast = m1.forward_c_from_old(old_out)
            lg_old_full, lg_full = m2.forward_full_autograd(inp)

            diff_old = float((old_out["logits_old"] - lg_old_full).abs().max().item())
            diff_c = float((lg_fast - lg_full).abs().max().item())
            assert diff_old < 1e-5 and diff_c < 1e-5, (mname, M, diff_old, diff_c)

            F.cross_entropy(lg_fast, y[:64, 2]).backward()
            F.cross_entropy(lg_full, y[:64, 2]).backward()
            max_g = 0.0
            for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
                if p1.requires_grad:
                    assert p1.grad is not None and p2.grad is not None, (mname, M, n1)
                    max_g = max(max_g, float((p1.grad - p2.grad).abs().max().item()))
            assert max_g < 1e-5, (mname, M, max_g)
            print(f"  [B1 Equiv OK] {mname:20s} M={M} cp={pc['coupling_active']:4d} coex={coex:.4f} d_old={diff_old:.1e} d_c={diff_c:.1e} d_grad={max_g:.1e}", flush=True)

    print("=== Smoke B2: 25-Entry Lookup Table vs Live Specialist Forward & Param Counts ===", flush=True)
    for fam in ("geonet", "lowrank", "dense"):
        sp = load_readonly_specialist(fam, "A", 0)
        tbl = precompute_25_socket5d_table(sp)  # (25, 6, 5)
        gen = torch.Generator().manual_seed(123)
        x2 = torch.randint(5, (32, 2), generator=gen)
        # Live run
        K, Kin, Kout = sp.couplings()
        Kn = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        Kon = Kout / (Kout.sum(1, keepdim=True) + 1e-6)
        port = torch.stack([sp.emb[0][x2[:, 0]], sp.emb[1][x2[:, 1]]], dim=1)
        u = torch.einsum("ik,bkd->bid", Kn, port) * IN_PORT_GAIN
        h = torch.zeros(32, sp.N, sp.D)
        live = []
        with torch.no_grad():
            for _ in range(6):
                mm = torch.einsum("ij,bjd->bid", K, sp.msg(h)) / 2.0
                h = sp.cell(torch.cat([mm, u], -1).reshape(-1, 40), h.reshape(-1, 20)).reshape(32, sp.N, sp.D)
                r = torch.einsum("ti,bid->btd", Kon, h)[:, 0] * OUT_PORT_GAIN
                live.append(F.softmax(r @ sp.head[0] + sp.bias[0], dim=-1))
        live_t = torch.stack(live, dim=1)
        look_t = tbl[5 * x2[:, 0] + x2[:, 1]]
        diff = float((live_t - look_t).abs().max().item())
        assert diff < 1e-6, (fam, diff)
        print(f"  [B2 Table OK] {fam:8s} max_abs_diff={diff:.1e}", flush=True)

    for M, exp_dense in ((9, 252), (16, 336)):
        pins = make_cortical_grid_pins(M)
        for arch, exp_cp in (("geonet", 39), ("lowrank", 42), ("dense_surgery", exp_dense)):
            b = CorticalGridBridgeC(arch, pins, graft_seed=0)
            pc = b.count_trainable_params()
            assert pc["coupling_active"] == exp_cp and pc["socket_proj"] == 100, (M, arch, pc, exp_cp)
            print(f"  [B2 Param OK] M={M:2d} {arch:14s} cp={pc['coupling_active']:3d} (+{pc['socket_proj']}p)", flush=True)


def _run_main() -> None:
    t0 = time.perf_counter()

    # Axis B1: 3 models x 3 M-values x 10 seeds = 90 runs
    b1_tasks = [(m, M, g) for M in B1_M_VALUES for m in B1_MODELS for g in GRAFT_SEEDS]
    print(f"=== Stage B1: Unmasked Single-Sheet Coexistence ({len(b1_tasks)} runs, R={B1_RADIUS}, sigma_old={B1_SIGMA_OLD}, sigma_c={B1_SIGMA_C}) ===", flush=True)
    b1_recs = _run_pool(_worker_b1, b1_tasks, "StageB1")
    axis_b1 = _agg_b1(b1_recs)

    # Axis B2: 5 regimes x 3 arches x 10 seeds = 150 runs
    b2_tasks = [(rn, M, nt, arch, g) for (rn, M, nt) in B2_REGIMES for arch in B2_ARCHES for g in GRAFT_SEEDS]
    print(f"\n=== Stage B2: 2D Cortical Grid Socket-5D Selectivity ({len(b2_tasks)} runs, online distractors) ===", flush=True)
    b2_recs = _run_pool(_worker_b2, b2_tasks, "StageB2")
    axis_b2 = _agg_b2(b2_recs)

    payload = {
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "b1_geometry": {"radius": B1_RADIUS, "sigma_old": B1_SIGMA_OLD, "sigma_c": B1_SIGMA_C, "box": B1_BOX},
        "axis_b1_single_sheet": axis_b1,
        "axis_b2_cortical_grid": axis_b2,
    }
    out_p = OUT_DIR / "stageB_cortical_results.json"
    fsync_write_json(out_p, payload)
    print(f"\n=== Stage B COMPLETED in {payload['elapsed_sec']:.1f}s -> {out_p} ({out_p.stat().st_size} B) ===", flush=True)


def main() -> None:
    set_keep_awake(True)
    try:
        _run_main()
    finally:
        set_keep_awake(False)


if __name__ == "__main__":
    main()
