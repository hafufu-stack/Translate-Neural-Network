"""
Stage 2 Architecture Primitives for Post-Hoc Module Grafting ("Adding New Capabilities Afterward").

Unified physical locality gain convention across ALL Stage 2 models (Specialists, Grafted, From-Scratch):
  - IN_PORT_GAIN  = 2.0  (constant per input port after Kin column-normalization)
  - OUT_PORT_GAIN = 3.0  (constant per output port after Kout row-normalization)

Supports:
  - 18-element Specialist networks (A: 2 inputs -> 1 output yA; B: 2 inputs -> 1 output yB) across
    4 families: GeoNet, GeoNet-TopK6, LowRankGRU (rank=3), DenseGRU.
  - 48-element Heterogeneous Grafted Systems (18 frozen A + 18 frozen B + 12 trainable C):
      1. GeoNet-Graft-SE3          (39 trainable coupling params)
      2. GeoNet-Graft-TransOnly    (39 trainable coupling params)
      3. GeoNet-TopK8-Graft-SE3    (39 trainable coupling params, 384 active K edges, top-8 Kin)
      4. LowRankGRU-Native-Graft   (42 trainable coupling params, SO(3)-optimal interference reduction)
      5. DenseGRU-Native-Graft     (1,092 trainable coupling params, no manual surgery)
      6. DenseGRU-Surgery-Graft    (660 trainable coupling params, hand-crafted perfect isolation)
  - 48-element From-Scratch baselines (GeoNet-Scratch-48, DenseGRU-Scratch-48) with same gains (2.0 / 3.0).
"""
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_DIR = SONNET_DIR.parent
PLANAB_DIR = SONNET_DIR / "results_planAB_transplant"

for p in (str(REPO_DIR), str(PLANAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import sqdist

IN_PORT_GAIN: float = 2.0
OUT_PORT_GAIN: float = 3.0


# ---------------------------------------------------------------------
# SE(3) & SO(3) Exact Rigid-Body Alignment Utilities
# ---------------------------------------------------------------------

@torch.no_grad()
def rotation_align_vec_to_axis(v: torch.Tensor, target_axis: torch.Tensor) -> torch.Tensor:
    """
    Returns exact proper rotation matrix R in SO(3) (det=+1, R^T R = I) such that
    R @ (v / ||v||) == target_axis / ||target_axis||.
    """
    v = v.detach().float()
    t = target_axis.detach().float()
    vn = float(v.norm().item())
    if vn < 1e-8:
        return torch.eye(3, dtype=torch.float32)
    a = v / vn
    b = t / t.norm()
    dot = float(torch.dot(a, b).clamp(-1.0, 1.0).item())
    if dot > 1.0 - 1e-6:
        return torch.eye(3, dtype=torch.float32)
    if dot < -1.0 + 1e-6:
        # 180-degree proper rotation around an axis orthogonal to a
        ortho = torch.tensor([0.0, 1.0, 0.0]) if abs(float(a[1])) < 0.9 else torch.tensor([0.0, 0.0, 1.0])
        axis = torch.linalg.cross(a, ortho)
        axis = axis / axis.norm()
        # R = 2 * axis * axis^T - I (exact 180-deg rotation in SO(3), det = +1)
        return 2.0 * torch.outer(axis, axis) - torch.eye(3)
    k = torch.linalg.cross(a, b)
    s = float(k.norm().item())
    k = k / s
    K_mat = torch.tensor([
        [0.0, -k[2], k[1]],
        [k[2], 0.0, -k[0]],
        [-k[1], k[0], 0.0],
    ], dtype=torch.float32)
    R = torch.eye(3) + s * K_mat + (1.0 - dot) * (K_mat @ K_mat)
    assert torch.allclose(R.T @ R, torch.eye(3), atol=1e-5)
    assert abs(float(torch.linalg.det(R).item()) - 1.0) < 1e-5
    return R


@torch.no_grad()
def find_min_interference_so3_lowrank(
    U_A: torch.Tensor,
    U_B: torch.Tensor,
    b_K_avg: float,
    seed: int = 0,
) -> torch.Tensor:
    """
    Finds Q* in SO(3) rotating U_B -> U_B @ Q* to minimize cross-block coupling energy
    ||sigmoid(U_A @ (U_B Q)^T + b_K_avg)||_F^2 + ||sigmoid((U_B Q) @ U_A^T + b_K_avg)||_F^2.
    Multi-start random SO(3) search (200 starts) + projected gradient refinement on SO(3).
    """
    g = torch.Generator().manual_seed(seed)
    UA = U_A.detach().float()
    UB = U_B.detach().float()

    def project_so3(M: torch.Tensor) -> torch.Tensor:
        u, _, vh = torch.linalg.svd(M)
        Q = u @ vh
        if float(torch.linalg.det(Q).item()) < 0:
            u[:, -1] *= -1.0
            Q = u @ vh
        return Q

    def energy(Q: torch.Tensor) -> torch.Tensor:
        UB_r = UB @ Q
        kab = torch.sigmoid(UA @ UB_r.T + b_K_avg)
        return 2.0 * (kab * kab).sum()  # symmetric since (UA @ UB_r.T)^T == UB_r @ UA.T

    best_Q = torch.eye(3)
    best_e = float(energy(best_Q).item())
    for _ in range(200):
        Q = project_so3(torch.randn(3, 3, generator=g))
        e = float(energy(Q).item())
        if e < best_e:
            best_e = e
            best_Q = Q.clone()

    # Local projected gradient descent refinement on SO(3)
    Q_var = best_Q.clone().detach()
    with torch.enable_grad():
        for _ in range(60):
            Q_var.requires_grad_(True)
            loss = energy(Q_var)
            loss.backward()
            with torch.no_grad():
                Q_next = project_so3(Q_var - 0.05 * Q_var.grad)
                e_next = float(energy(Q_next).item())
                if e_next < best_e:
                    best_e = e_next
                    best_Q = Q_next.clone()
                Q_var = Q_next.detach()
    assert torch.allclose(best_Q.T @ best_Q, torch.eye(3), atol=1e-4)
    return best_Q


# ---------------------------------------------------------------------
# 18-Element Specialist Models (Unified Constant Port Gains: 2.0 / 3.0)
# ---------------------------------------------------------------------

class SpecialistModel(nn.Module):
    """
    18-element specialist trained on 2 inputs -> 1 output (yA or yB).
    Supports family in {'geonet', 'geonet_topk', 'lowrank', 'dense'}.
    Uses constant IN_PORT_GAIN=2.0 and OUT_PORT_GAIN=3.0 so frozen dynamics stay invariant under grafting.
    """
    def __init__(
        self,
        family: str,
        n_elem: int = 18,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 2,
        n_out: int = 1,
        p_mod: int = 5,
        sigma: float = 0.6,
        r_min: float = 0.35,
        box: float = 1.5,
        top_k: int = 6,
        rank: int = 3,
    ):
        super().__init__()
        self.family = family
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)
        self.top_k = int(top_k)
        self.rank = int(rank)

        if family in ("geonet", "geonet_topk"):
            self.pos = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.2)
            self.qin = nn.Parameter((torch.rand(self.n_in, 3) * 2.0 - 1.0) * 1.2)
            self.qout = nn.Parameter((torch.rand(self.n_out, 3) * 2.0 - 1.0) * 1.2)
        elif family == "lowrank":
            self.U = nn.Parameter(torch.randn(self.N, self.rank) * 0.5)
            self.W_in = nn.Parameter(torch.randn(self.n_in, self.rank) * 0.5)
            self.W_out = nn.Parameter(torch.randn(self.n_out, self.rank) * 0.5)
            self.b_K = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_in = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        elif family == "dense":
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, self.n_in) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(self.n_out, self.N) * 0.5 - 1.0)
        else:
            raise ValueError(family)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.family in ("geonet", "geonet_topk"):
            inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
            d2 = sqdist(self.pos, self.pos)
            K = torch.exp(-d2 * inv_2s2) * (1.0 - self._eye)
            if self.family == "geonet_topk":
                d2_m = d2 + self._eye * 1e9
                _, idx = torch.topk(d2_m, k=self.top_k, dim=1, largest=False)
                mask = torch.zeros_like(K)
                mask.scatter_(1, idx, 1.0)
                K = K * mask
            Kin = torch.exp(-sqdist(self.pos, self.qin) * inv_2s2)
            Kout = torch.exp(-sqdist(self.qout, self.pos) * inv_2s2)
            return K, Kin, Kout
        if self.family == "lowrank":
            K = torch.sigmoid(self.U @ self.U.T + self.b_K) * (1.0 - self._eye)
            Kin = F.softplus(self.U @ self.W_in.T + self.b_in)
            Kout = F.softplus(self.W_out @ self.U.T + self.b_out)
            return K, Kin, Kout
        K = torch.sigmoid(self.logit_K) * (1.0 - self._eye)
        Kin = F.softplus(self.logit_Kin)
        Kout = F.softplus(self.logit_Kout)
        return K, Kin, Kout

    def forward(self, x2: torch.Tensor) -> torch.Tensor:
        B = x2.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x2[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * IN_PORT_GAIN
        h = x2.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * OUT_PORT_GAIN
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


def train_specialist(net: SpecialistModel, x2: torch.Tensor, y1: torch.Tensor, steps: int = 2500, batch: int = 128, lam: float = 0.03) -> None:
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x2), (batch,))
        logits = net(x2[idx])  # (B, 1, 5)
        ce = F.cross_entropy(logits[:, 0], y1[idx])
        K = net.couplings()[0]
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / net.N
        if net.family in ("geonet", "geonet_topk"):
            d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            loss = loss + (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        if net.family in ("geonet", "geonet_topk"):
            with torch.no_grad():
                for q in (net.pos, net.qin, net.qout):
                    q.clamp_(-net.box, net.box)


# ---------------------------------------------------------------------
# 48-Element Post-Hoc Grafted System (18 Frozen A + 18 Frozen B + 12 Trainable C)
# ---------------------------------------------------------------------

class GraftedSystem(nn.Module):
    """
    Heterogeneous 48-element system combining:
      - Frozen Specialist A (indices 0..17,  inputs 0:2, output 0)
      - Frozen Specialist B (indices 18..35, inputs 2:4, output 1)
      - Trainable Bridge C  (indices 36..47, output 2, 4,225 shared compute params)

    mode in {
      'GeoNet-Graft-SE3',        # 39 trainable coupling params
      'GeoNet-Graft-TransOnly',  # 39 trainable coupling params
      'GeoNet-TopK8-Graft-SE3',  # 39 trainable coupling params, top-8 K and top-8 Kin
      'LowRankGRU-Native-Graft', # 42 trainable coupling params, SO(3) min-interference
      'DenseGRU-Native-Graft',   # 1,092 trainable coupling params, no hand-crafted zero-mask
      'DenseGRU-Surgery-Graft',  # 660 trainable coupling params, hand-crafted perfect isolation
    }
    """
    def __init__(
        self,
        mode: str,
        spec_A: SpecialistModel,
        spec_B: SpecialistModel,
        graft_seed: int,
        n_c: int = 12,
        sigma: float = 0.6,
        box: float = 3.5,
        r_min: float = 0.35,
    ):
        super().__init__()
        self.mode = mode
        self.N_A = spec_A.N
        self.N_B = spec_B.N
        self.N_C = int(n_c)
        self.N = self.N_A + self.N_B + self.N_C  # 48
        self.D = spec_A.D                        # 20
        self.T_MP = spec_A.T_MP                  # 6
        self.n_in = 4
        self.n_out = 3
        self.P = 5
        self.sigma = float(sigma)
        self.box = float(box)
        self.r_min = float(r_min)

        # ---- Deep-copy & FREEZE A and B compute modules ----
        self.emb_A = nn.Parameter(spec_A.emb.detach().clone(), requires_grad=False)
        self.emb_B = nn.Parameter(spec_B.emb.detach().clone(), requires_grad=False)
        self.head_A = nn.Parameter(spec_A.head.detach().clone(), requires_grad=False)
        self.bias_A = nn.Parameter(spec_A.bias.detach().clone(), requires_grad=False)
        self.head_B = nn.Parameter(spec_B.head.detach().clone(), requires_grad=False)
        self.bias_B = nn.Parameter(spec_B.bias.detach().clone(), requires_grad=False)

        self.msg_A = nn.Linear(self.D, self.D, bias=False)
        self.msg_A.load_state_dict(spec_A.msg.state_dict())
        self.cell_A = nn.GRUCell(2 * self.D, self.D)
        self.cell_A.load_state_dict(spec_A.cell.state_dict())

        self.msg_B = nn.Linear(self.D, self.D, bias=False)
        self.msg_B.load_state_dict(spec_B.msg.state_dict())
        self.cell_B = nn.GRUCell(2 * self.D, self.D)
        self.cell_B.load_state_dict(spec_B.cell.state_dict())

        for mod in (self.msg_A, self.cell_A, self.msg_B, self.cell_B):
            for p in mod.parameters():
                p.requires_grad_(False)

        # ---- Trainable Bridge C compute modules (EXACT 4,225 params, identical across all 6 modes) ----
        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

        # ---- Mode-specific coupling architecture ----
        if mode in ("GeoNet-Graft-SE3", "GeoNet-Graft-TransOnly", "GeoNet-TopK8-Graft-SE3"):
            with torch.no_grad():
                cA = spec_A.pos.detach().mean(0, keepdim=True)
                pA = spec_A.pos.detach() - cA
                qiA = spec_A.qin.detach() - cA
                qoA = spec_A.qout.detach() - cA

                cB = spec_B.pos.detach().mean(0, keepdim=True)
                pB = spec_B.pos.detach() - cB
                qiB = spec_B.qin.detach() - cB
                qoB = spec_B.qout.detach() - cB

                if mode in ("GeoNet-Graft-SE3", "GeoNet-TopK8-Graft-SE3"):
                    RA = rotation_align_vec_to_axis(qoA[0], torch.tensor([1.0, 0.0, 0.0]))
                    RB = rotation_align_vec_to_axis(qoB[0], torch.tensor([-1.0, 0.0, 0.0]))
                    pA_r = pA @ RA.T
                    qiA_r = qiA @ RA.T
                    qoA_r = qoA @ RA.T
                    pB_r = pB @ RB.T
                    qiB_r = qiB @ RB.T
                    qoB_r = qoB @ RB.T
                    # Verify exact SE(3) pairwise distance invariance
                    assert torch.allclose(sqdist(pA_r, pA_r), sqdist(spec_A.pos.detach(), spec_A.pos.detach()), atol=1e-4)
                    assert torch.allclose(sqdist(pB_r, pB_r), sqdist(spec_B.pos.detach(), spec_B.pos.detach()), atol=1e-4)
                    pA, qiA, qoA = pA_r, qiA_r, qoA_r
                    pB, qiB, qoB = pB_r, qiB_r, qoB_r

                shiftA = torch.tensor([[-1.8, 0.0, 0.0]])
                shiftB = torch.tensor([[1.8, 0.0, 0.0]])
                self.register_buffer("pos_AB", torch.cat([pA + shiftA, pB + shiftB], dim=0))
                self.register_buffer("qin_AB", torch.cat([qiA + shiftA, qiB + shiftB], dim=0))
                self.register_buffer("qout_AB", torch.cat([qoA + shiftA, qoB + shiftB], dim=0))

            # 39 trainable coupling params: pos_C (12x3=36) + qout_C (1x3=3)
            self.pos_C = nn.Parameter((torch.rand(self.N_C, 3) * 2.0 - 1.0) * 0.5)
            self.qout_C = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * 0.5)

        elif mode == "LowRankGRU-Native-Graft":
            with torch.no_grad():
                UA = spec_A.U.detach().clone()
                WiA = spec_A.W_in.detach().clone()
                WoA = spec_A.W_out.detach().clone()
                bKA = float(spec_A.b_K.item())
                bInA = float(spec_A.b_in.item())
                bOutA = float(spec_A.b_out.item())

                UB = spec_B.U.detach().clone()
                WiB = spec_B.W_in.detach().clone()
                WoB = spec_B.W_out.detach().clone()
                bKB = float(spec_B.b_K.item())
                bInB = float(spec_B.b_in.item())
                bOutB = float(spec_B.b_out.item())

                bK_avg = 0.5 * (bKA + bKB)
                Q_opt = find_min_interference_so3_lowrank(UA, UB, bK_avg, seed=6000 + graft_seed)
                UB_r = UB @ Q_opt
                WiB_r = WiB @ Q_opt
                WoB_r = WoB @ Q_opt
                # Exact inner-product invariance within B
                assert torch.allclose(UB_r @ UB_r.T, UB @ UB.T, atol=1e-4)

                self.register_buffer("U_AB", torch.cat([UA, UB_r], dim=0))
                self.register_buffer("W_in_AB", torch.cat([WiA, WiB_r], dim=0))
                self.register_buffer("W_out_AB", torch.cat([WoA, WoB_r], dim=0))
                self.bKA, self.bKB, self.bK_avg = bKA, bKB, bK_avg
                self.bInA, self.bInB = bInA, bInB
                self.bOutA, self.bOutB = bOutA, bOutB

            # 42 trainable coupling params: U_C(12x3=36) + W_out_C(1x3=3) + b_K_C, b_in_C, b_out_C (3)
            self.U_C = nn.Parameter(torch.randn(self.N_C, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_K_C = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_in_C = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
            self.b_out_C = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        elif mode in ("DenseGRU-Native-Graft", "DenseGRU-Surgery-Graft"):
            with torch.no_grad():
                g_init = torch.Generator().manual_seed(7000 + graft_seed)
                # Frozen A/B base blocks
                lK_AA = spec_A.logit_K.detach().clone()
                lK_BB = spec_B.logit_K.detach().clone()
                lKin_A = spec_A.logit_Kin.detach().clone()    # (18, 2)
                lKin_B = spec_B.logit_Kin.detach().clone()    # (18, 2)
                lKout_A = spec_A.logit_Kout.detach().clone()  # (1, 18)
                lKout_B = spec_B.logit_Kout.detach().clone()  # (1, 18)

                self.register_buffer("lK_AA", lK_AA)
                self.register_buffer("lK_BB", lK_BB)
                self.register_buffer("lKin_A", lKin_A)
                self.register_buffer("lKin_B", lKin_B)
                self.register_buffer("lKout_A", lKout_A)
                self.register_buffer("lKout_B", lKout_B)

                if mode == "DenseGRU-Native-Graft":
                    # Standard random init for unseen cross blocks (NO hand-crafted zero mask!)
                    self.register_buffer("lK_AB", torch.randn(18, 18, generator=g_init) * 0.5 - 1.5)
                    self.register_buffer("lK_BA", torch.randn(18, 18, generator=g_init) * 0.5 - 1.5)
                    self.register_buffer("lKin_A_fromB", torch.randn(18, 2, generator=g_init) * 0.5 - 1.0)
                    self.register_buffer("lKin_B_fromA", torch.randn(18, 2, generator=g_init) * 0.5 - 1.0)
                    self.register_buffer("lKout_A_rest", torch.randn(1, 30, generator=g_init) * 0.5 - 1.0)
                    self.register_buffer("lKout_B_rest", torch.randn(1, 30, generator=g_init) * 0.5 - 1.0)

            # Trainable C coupling parameters:
            # Surgery: lK_CA(216) + lK_CB(216) + lK_CC(144->132 active) + lKin_C(48) + lKout_C(48) = 660 active
            # Native : Surgery(660) + lK_AC(216) + lK_BC(216) = 1,092 active
            self.lK_C_rows = nn.Parameter(torch.randn(12, 48) * 0.5 - 1.5)
            self.lKin_C = nn.Parameter(torch.randn(12, 4) * 0.5 - 1.0)
            self.lKout_C = nn.Parameter(torch.randn(1, 48) * 0.5 - 1.0)
            if mode == "DenseGRU-Native-Graft":
                self.lK_AB_to_C = nn.Parameter(torch.randn(36, 12) * 0.5 - 1.5)
            else:
                self.lK_AB_to_C = None
        else:
            raise ValueError(mode)

    def count_trainable_params(self) -> Dict[str, int]:
        total_tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        compute_c = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        coupling_raw = total_tr - compute_c
        # For DenseGRU graft modes, diagonal of 12x12 lK_CC block is masked out (12 entries)
        coupling_active = coupling_raw - (12 if "DenseGRU" in self.mode else 0)
        return {
            "trainable_total": int(total_tr),
            "trainable_compute_C": int(compute_c),
            "trainable_coupling_raw": int(coupling_raw),
            "trainable_coupling_active": int(coupling_active),
        }

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode in ("GeoNet-Graft-SE3", "GeoNet-Graft-TransOnly", "GeoNet-TopK8-Graft-SE3"):
            pos = torch.cat([self.pos_AB, self.pos_C], dim=0)    # (48, 3)
            qin = self.qin_AB                                     # (4, 3)
            qout = torch.cat([self.qout_AB, self.qout_C], dim=0)  # (3, 3)
            inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
            d2 = sqdist(pos, pos)
            K = torch.exp(-d2 * inv_2s2) * (1.0 - self._eye)
            d2_in = sqdist(pos, qin)
            Kin = torch.exp(-d2_in * inv_2s2)
            if self.mode == "GeoNet-TopK8-Graft-SE3":
                d2_m = d2 + self._eye * 1e9
                _, idx_k = torch.topk(d2_m, k=8, dim=1, largest=False)
                mk = torch.zeros_like(K)
                mk.scatter_(1, idx_k, 1.0)
                K = K * mk
                # Top-8 closest elements per input port
                _, idx_in = torch.topk(d2_in, k=8, dim=0, largest=False)
                min_m = torch.zeros_like(Kin)
                min_m.scatter_(0, idx_in, 1.0)
                Kin = Kin * min_m
            Kout = torch.exp(-sqdist(qout, pos) * inv_2s2)
            return K, Kin, Kout

        if self.mode == "LowRankGRU-Native-Graft":
            U = torch.cat([self.U_AB, self.U_C], dim=0)           # (48, 3)
            W_in = self.W_in_AB                                    # (4, 3)
            W_out = torch.cat([self.W_out_AB, self.W_out_C], dim=0)  # (3, 3)

            raw_K = U @ U.T
            # Construct block bias tensor cleanly without in-place autograd issues
            rowA = torch.cat([
                raw_K[0:18, 0:18] + self.bKA,
                raw_K[0:18, 18:36] + self.bK_avg,
                raw_K[0:18, 36:48] + self.b_K_C,
            ], dim=1)
            rowB = torch.cat([
                raw_K[18:36, 0:18] + self.bK_avg,
                raw_K[18:36, 18:36] + self.bKB,
                raw_K[18:36, 36:48] + self.b_K_C,
            ], dim=1)
            rowC = raw_K[36:48, :] + self.b_K_C
            K = torch.sigmoid(torch.cat([rowA, rowB, rowC], dim=0)) * (1.0 - self._eye)

            raw_in = U @ W_in.T
            Kin = F.softplus(torch.cat([
                raw_in[0:18, :] + self.bInA,
                raw_in[18:36, :] + self.bInB,
                raw_in[36:48, :] + self.b_in_C,
            ], dim=0))

            raw_out = W_out @ U.T
            Kout = F.softplus(torch.cat([
                raw_out[0:1, :] + self.bOutA,
                raw_out[1:2, :] + self.bOutB,
                raw_out[2:3, :] + self.b_out_C,
            ], dim=0))
            return K, Kin, Kout

        if self.mode == "DenseGRU-Native-Graft":
            rowA = torch.cat([self.lK_AA, self.lK_AB, self.lK_AB_to_C[0:18]], dim=1)
            rowB = torch.cat([self.lK_BA, self.lK_BB, self.lK_AB_to_C[18:36]], dim=1)
            K = torch.sigmoid(torch.cat([rowA, rowB, self.lK_C_rows], dim=0)) * (1.0 - self._eye)

            kinA = torch.cat([self.lKin_A, self.lKin_A_fromB], dim=1)
            kinB = torch.cat([self.lKin_B_fromA, self.lKin_B], dim=1)
            Kin = F.softplus(torch.cat([kinA, kinB, self.lKin_C], dim=0))

            koutA = torch.cat([self.lKout_A, self.lKout_A_rest], dim=1)
            koutB = torch.cat([self.lKout_B_rest[:, 0:18], self.lKout_B, self.lKout_B_rest[:, 18:30]], dim=1)
            Kout = F.softplus(torch.cat([koutA, koutB, self.lKout_C], dim=0))
            return K, Kin, Kout

        # DenseGRU-Surgery-Graft (manual exact-zero isolation of A, B, and C->A/B backflow!)
        eye18 = torch.eye(18, device=self.lK_AA.device)
        eye12 = torch.eye(12, device=self.lK_AA.device)
        z18_18 = torch.zeros(18, 18, device=self.lK_AA.device)
        z18_12 = torch.zeros(18, 12, device=self.lK_AA.device)
        kAA = torch.sigmoid(self.lK_AA) * (1.0 - eye18)
        kBB = torch.sigmoid(self.lK_BB) * (1.0 - eye18)
        kC_full = torch.sigmoid(self.lK_C_rows)
        kC_masked = torch.cat([kC_full[:, 0:36], kC_full[:, 36:48] * (1.0 - eye12)], dim=1)
        K = torch.cat([
            torch.cat([kAA, z18_18, z18_12], dim=1),
            torch.cat([z18_18, kBB, z18_12], dim=1),
            kC_masked,
        ], dim=0)

        z18_2 = torch.zeros(18, 2, device=self.lK_AA.device)
        Kin = torch.cat([
            torch.cat([F.softplus(self.lKin_A), z18_2], dim=1),
            torch.cat([z18_2, F.softplus(self.lKin_B)], dim=1),
            F.softplus(self.lKin_C),
        ], dim=0)

        z1_18 = torch.zeros(1, 18, device=self.lK_AA.device)
        z1_12 = torch.zeros(1, 12, device=self.lK_AA.device)
        Kout = torch.cat([
            torch.cat([F.softplus(self.lKout_A), z1_18, z1_12], dim=1),
            torch.cat([z1_18, F.softplus(self.lKout_B), z1_12], dim=1),
            F.softplus(self.lKout_C),
        ], dim=0)
        return K, Kin, Kout

    def forward_with_hooks(
        self,
        x: torch.Tensor,
        kin_mask: Optional[torch.Tensor] = None,
        state_mask: Optional[torch.Tensor] = None,
        source_states: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        B = x.shape[0]
        K, Kin, Kout = self.couplings()
        Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
        if kin_mask is not None:
            Kin_norm = Kin_norm * kin_mask

        port = torch.cat([
            torch.stack([self.emb_A[i][x[:, i]] for i in range(2)], dim=1),
            torch.stack([self.emb_B[i][x[:, 2 + i]] for i in range(2)], dim=1),
        ], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin_norm, port) * IN_PORT_GAIN

        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        states: List[torch.Tensor] = []
        for t in range(self.T_MP):
            v = torch.cat([
                self.msg_A(h[:, 0:18]),
                self.msg_B(h[:, 18:36]),
                self.msg_C(h[:, 36:48]),
            ], dim=1)
            m = torch.einsum("ij,bjd->bid", K, v) / 2.0
            hA = self.cell_A(
                torch.cat([m[:, 0:18], u[:, 0:18]], -1).reshape(B * 18, 2 * self.D),
                h[:, 0:18].reshape(B * 18, self.D),
            ).reshape(B, 18, self.D)
            hB = self.cell_B(
                torch.cat([m[:, 18:36], u[:, 18:36]], -1).reshape(B * 18, 2 * self.D),
                h[:, 18:36].reshape(B * 18, self.D),
            ).reshape(B, 18, self.D)
            hC = self.cell_C(
                torch.cat([m[:, 36:48], u[:, 36:48]], -1).reshape(B * 12, 2 * self.D),
                h[:, 36:48].reshape(B * 12, self.D),
            ).reshape(B, 12, self.D)
            h = torch.cat([hA, hB, hC], dim=1)
            if state_mask is not None and source_states is not None:
                h = torch.where(state_mask[None, :, None], source_states[t], h)
            states.append(h)

        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * OUT_PORT_GAIN
        outA = torch.einsum("bd,dp->bp", r[:, 0], self.head_A[0]) + self.bias_A[0]
        outB = torch.einsum("bd,dp->bp", r[:, 1], self.head_B[0]) + self.bias_B[0]
        outC = torch.einsum("bd,dp->bp", r[:, 2], self.head_C[0]) + self.bias_C[0]
        return torch.stack([outA, outB, outC], dim=1), states

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_with_hooks(x)[0]


# ---------------------------------------------------------------------
# 48-Element From-Scratch Baselines (Exact Constant Port Gains 2.0 / 3.0)
# ---------------------------------------------------------------------

class ScratchBaseline48(nn.Module):
    """48-element from-scratch GeoNet or DenseGRU using exact same IN_PORT_GAIN=2.0, OUT_PORT_GAIN=3.0."""
    def __init__(self, arch: str, n_elem: int = 48, d_hidden: int = 20, t_mp: int = 6):
        super().__init__()
        self.arch = arch
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = 4
        self.n_out = 3
        self.P = 5
        self.sigma = 0.6
        self.r_min = 0.35
        self.box = 1.5

        if arch == "geonet":
            self.pos = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.2)
            self.qin = nn.Parameter((torch.rand(self.n_in, 3) * 2.0 - 1.0) * 1.2)
            self.qout = nn.Parameter((torch.rand(self.n_out, 3) * 2.0 - 1.0) * 1.2)
        elif arch == "dense":
            self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
            self.logit_Kin = nn.Parameter(torch.randn(self.N, self.n_in) * 0.5 - 1.0)
            self.logit_Kout = nn.Parameter(torch.randn(self.n_out, self.N) * 0.5 - 1.0)
        else:
            raise ValueError(arch)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "geonet":
            inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K = torch.exp(-sqdist(self.pos, self.pos) * inv_2s2) * (1.0 - self._eye)
            Kin = torch.exp(-sqdist(self.pos, self.qin) * inv_2s2)
            Kout = torch.exp(-sqdist(self.qout, self.pos) * inv_2s2)
            return K, Kin, Kout
        K = torch.sigmoid(self.logit_K) * (1.0 - self._eye)
        Kin = F.softplus(self.logit_Kin)
        Kout = F.softplus(self.logit_Kout)
        return K, Kin, Kout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * IN_PORT_GAIN
        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * OUT_PORT_GAIN
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias
