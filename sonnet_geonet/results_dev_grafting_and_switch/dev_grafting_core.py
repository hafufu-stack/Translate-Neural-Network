"""
Core developmental-growth, socket-bottleneck, and 6-specialist octahedron grafting primitives
for Stages 2, 3, and 4.

Implements the universal 3-rule Developmental Causal Growth protocol:
  Rule 1: K[old, new] = 0          (no backflow into frozen older modules)
  Rule 2: Kout[old, new] = 0       (older output ports read strictly from older modules)
  Rule 3: Homeostatic input gain   (old ports normalize strictly over old elements -> u_old invariant)

Includes BOTH:
  - Exact full sequential forward_with_hooks() (for smoke verification, Grafting IIA, and Kin[C]=0 cut)
  - Fast mathematically equivalent precomputed-old forward_fast() (certified atol < 1e-5 on BOTH
    output logits AND every trainable C parameter gradient before full execution!)
"""
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_DIR = SONNET_DIR.parent
PLANAB_DIR = SONNET_DIR / "results_planAB_transplant"
GRAFT_DIR = SONNET_DIR / "results_grafting_and_topk"

for p in (str(REPO_DIR), str(PLANAB_DIR), str(GRAFT_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import make_data_83b, sqdist, fsync_write_json, fsync_write_text, mean_sd, paired_wilcoxon
from grafting_models import (
    IN_PORT_GAIN,
    OUT_PORT_GAIN,
    SpecialistModel,
    rotation_align_vec_to_axis,
    find_min_interference_so3_lowrank,
)
from stage2_grafting_suite import make_fewshot_latin_split

SPEC_CKPT_DIR = GRAFT_DIR / "ckpts_stage2"
TASK_SEED = 2026


def load_readonly_specialist(family: str, role: str, gidx: int) -> SpecialistModel:
    net = SpecialistModel(family, n_elem=18, d_hidden=20, t_mp=6, n_in=2, n_out=1, top_k=6, rank=3)
    ckpt = SPEC_CKPT_DIR / f"spec_{family}_{role}_g{gidx}.pt"
    assert ckpt.exists(), f"Missing read-only specialist: {ckpt}"
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True))
    net.eval()
    return net


# ---------------------------------------------------------------------
# Stage 2: Unidirectional Developmental Growth Grafting (48 elements)
# ---------------------------------------------------------------------

class DevGraftedSystem(nn.Module):
    """
    Universal Developmental Growth Grafting (18 frozen A + 18 frozen B + 12 trainable C = 48).
    Supports 8 Stage-2 modes:
      - GeoNet-Dev-TransOnly       (39p, shift=+-3.0, box=5.0, raw Kin_full_norm[C] allowed, u_old invariant)
      - GeoNet-Dev-TransOnly-Assoc (39p, shift=+-3.0, box=5.0, Kin[C]=0)
      - GeoNet-Dev-SE3             (39p, shift=+-2.5, box=4.5, qout inward, raw Kin_full_norm[C], u_old invariant)
      - GeoNet-Dev-SE3-Assoc       (39p, shift=+-2.5, box=4.5, qout inward, Kin[C]=0)
      - LowRank-Dev                (42p, SO(3) min-interference, raw Kin_full_norm[C], u_old invariant)
      - LowRank-Dev-Assoc          (42p, SO(3) min-interference, Kin[C]=0)
      - DenseGRU-Surgery-Homeo     (660p, PNN + Rule 3 u_old invariant + raw Kin_full_norm[C])
      - DenseGRU-Surgery-Assoc     (612p, PNN + Rule 3 u_old invariant + Kin[C]=0)
    """
    def __init__(self, mode: str, spec_A: SpecialistModel, spec_B: SpecialistModel, graft_seed: int):
        super().__init__()
        self.mode = mode
        self.is_assoc = mode.endswith("-Assoc")
        self.N_A, self.N_B, self.N_C = 18, 18, 12
        self.N = 48
        self.D = 20
        self.T_MP = 6
        self.P = 5
        self.sigma = 0.6
        self.r_min = 0.35

        # Frozen A & B compute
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

        for m in (self.msg_A, self.cell_A, self.msg_B, self.cell_B):
            for p in m.parameters():
                p.requires_grad_(False)

        # Identical Bridge C compute initialization across all 8 models (4,225 params)
        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye48", torch.eye(48), persistent=False)
        self.register_buffer("_eye12", torch.eye(12), persistent=False)

        if mode.startswith("GeoNet-Dev-"):
            is_se3 = "SE3" in mode
            shift_val = 2.5 if is_se3 else 3.0
            self.box = 4.5 if is_se3 else 5.0
            with torch.no_grad():
                cA = spec_A.pos.detach().mean(0, keepdim=True)
                pA, qiA, qoA = spec_A.pos.detach() - cA, spec_A.qin.detach() - cA, spec_A.qout.detach() - cA
                cB = spec_B.pos.detach().mean(0, keepdim=True)
                pB, qiB, qoB = spec_B.pos.detach() - cB, spec_B.qin.detach() - cB, spec_B.qout.detach() - cB
                if is_se3:
                    RA = rotation_align_vec_to_axis(qoA[0], torch.tensor([1.0, 0.0, 0.0]))
                    RB = rotation_align_vec_to_axis(qoB[0], torch.tensor([-1.0, 0.0, 0.0]))
                    pA, qiA, qoA = pA @ RA.T, qiA @ RA.T, qoA @ RA.T
                    pB, qiB, qoB = pB @ RB.T, qiB @ RB.T, qoB @ RB.T
                sA = torch.tensor([[-shift_val, 0.0, 0.0]])
                sB = torch.tensor([[shift_val, 0.0, 0.0]])
                self.register_buffer("pos_AB", torch.cat([pA + sA, pB + sB], dim=0))
                self.register_buffer("qin_AB", torch.cat([qiA + sA, qiB + sB], dim=0))
                self.register_buffer("qout_AB", torch.cat([qoA + sA, qoB + sB], dim=0))
            self.pos_C = nn.Parameter((torch.rand(12, 3) * 2.0 - 1.0) * 0.5)
            self.qout_C = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * 0.5)

        elif mode.startswith("LowRank-Dev"):
            self.box = 0.0
            with torch.no_grad():
                UA, WiA, WoA = spec_A.U.detach().clone(), spec_A.W_in.detach().clone(), spec_A.W_out.detach().clone()
                UB, WiB, WoB = spec_B.U.detach().clone(), spec_B.W_in.detach().clone(), spec_B.W_out.detach().clone()
                self.bKA, self.bKB = float(spec_A.b_K.item()), float(spec_B.b_K.item())
                self.bK_avg = 0.5 * (self.bKA + self.bKB)
                self.bInA, self.bInB = float(spec_A.b_in.item()), float(spec_B.b_in.item())
                self.bOutA, self.bOutB = float(spec_A.b_out.item()), float(spec_B.b_out.item())
                Q = find_min_interference_so3_lowrank(UA, UB, self.bK_avg, seed=6000 + graft_seed)
                self.register_buffer("U_AB", torch.cat([UA, UB @ Q], dim=0))
                self.register_buffer("W_in_AB", torch.cat([WiA, WiB @ Q], dim=0))
                self.register_buffer("W_out_AB", torch.cat([WoA, WoB @ Q], dim=0))
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_K_C = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_in_C = None if self.is_assoc else nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
            self.b_out_C = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        elif mode.startswith("DenseGRU-Surgery-"):
            self.box = 0.0
            self.register_buffer("lK_AA", spec_A.logit_K.detach().clone())
            self.register_buffer("lK_BB", spec_B.logit_K.detach().clone())
            self.register_buffer("lKin_A", spec_A.logit_Kin.detach().clone())
            self.register_buffer("lKin_B", spec_B.logit_Kin.detach().clone())
            self.register_buffer("lKout_A", spec_A.logit_Kout.detach().clone())
            self.register_buffer("lKout_B", spec_B.logit_Kout.detach().clone())
            self.lK_C_rows = nn.Parameter(torch.randn(12, 48) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, 48) * 0.5 - 1.0)
            if not self.is_assoc:
                self.lKin_C = nn.Parameter(torch.randn(12, 4) * 0.5 - 1.0)
            else:
                self.lKin_C = None
        else:
            raise ValueError(mode)

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        raw_c = tot - comp
        act_c = raw_c - (12 if self.mode.startswith("DenseGRU-") else 0)
        return {"trainable_total": int(tot), "compute_C": int(comp), "coupling_active": int(act_c)}

    def couplings_raw(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (K, Kin, Kout) with Rules 1 & 2 already enforced (K[old,new]=0, Kout[old,new]=0)."""
        dev = self._eye48.device
        z36_12 = torch.zeros(36, 12, device=dev)
        z2_12 = torch.zeros(2, 12, device=dev)

        if self.mode.startswith("GeoNet-Dev-"):
            pos = torch.cat([self.pos_AB, self.pos_C], dim=0)
            inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K_old = torch.exp(-sqdist(self.pos_AB, self.pos_AB) * inv_2s2) * (1.0 - torch.eye(36, device=dev))
            K_C_old = torch.exp(-sqdist(self.pos_C, self.pos_AB) * inv_2s2)
            K_C_C = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv_2s2) * (1.0 - self._eye12)
            K = torch.cat([
                torch.cat([K_old, z36_12], dim=1),
                torch.cat([K_C_old, K_C_C], dim=1),
            ], dim=0)

            Kin_old = torch.exp(-sqdist(self.pos_AB, self.qin_AB) * inv_2s2)
            Kin_C = torch.zeros(12, 4, device=dev) if self.is_assoc else torch.exp(-sqdist(self.pos_C, self.qin_AB) * inv_2s2)
            Kin = torch.cat([Kin_old, Kin_C], dim=0)

            Kout_old = torch.exp(-sqdist(self.qout_AB, self.pos_AB) * inv_2s2)
            Kout_C = torch.exp(-sqdist(self.qout_C, pos) * inv_2s2)
            Kout = torch.cat([torch.cat([Kout_old, z2_12], dim=1), Kout_C], dim=0)
            return K, Kin, Kout

        if self.mode.startswith("LowRank-Dev"):
            U = torch.cat([self.U_AB, self.U_C], dim=0)
            raw_old = self.U_AB @ self.U_AB.T
            rA = torch.cat([raw_old[0:18, 0:18] + self.bKA, raw_old[0:18, 18:36] + self.bK_avg], dim=1)
            rB = torch.cat([raw_old[18:36, 0:18] + self.bK_avg, raw_old[18:36, 18:36] + self.bKB], dim=1)
            K_old = torch.sigmoid(torch.cat([rA, rB], dim=0)) * (1.0 - torch.eye(36, device=dev))
            K_C = torch.sigmoid(self.U_C @ U.T + self.b_K_C)
            K_C = torch.cat([K_C[:, 0:36], K_C[:, 36:48] * (1.0 - self._eye12)], dim=1)
            K = torch.cat([torch.cat([K_old, z36_12], dim=1), K_C], dim=0)

            raw_in_old = self.U_AB @ self.W_in_AB.T
            Kin_old = F.softplus(torch.cat([raw_in_old[0:18] + self.bInA, raw_in_old[18:36] + self.bInB], dim=0))
            Kin_C = torch.zeros(12, 4, device=dev) if self.is_assoc else F.softplus(self.U_C @ self.W_in_AB.T + self.b_in_C)
            Kin = torch.cat([Kin_old, Kin_C], dim=0)

            raw_out_old = self.W_out_AB @ self.U_AB.T
            Kout_old = F.softplus(torch.cat([raw_out_old[0:1] + self.bOutA, raw_out_old[1:2] + self.bOutB], dim=0))
            Kout_C = F.softplus(self.W_out_C @ U.T + self.b_out_C)
            Kout = torch.cat([torch.cat([Kout_old, z2_12], dim=1), Kout_C], dim=0)
            return K, Kin, Kout

        # DenseGRU-Surgery-{Homeo, Assoc}
        eye18 = torch.eye(18, device=dev)
        z18_18 = torch.zeros(18, 18, device=dev)
        K_old = torch.cat([
            torch.cat([torch.sigmoid(self.lK_AA) * (1.0 - eye18), z18_18], dim=1),
            torch.cat([z18_18, torch.sigmoid(self.lK_BB) * (1.0 - eye18)], dim=1),
        ], dim=0)
        K_C = torch.sigmoid(self.lK_C_rows)
        K_C = torch.cat([K_C[:, 0:36], K_C[:, 36:48] * (1.0 - self._eye12)], dim=1)
        K = torch.cat([torch.cat([K_old, z36_12], dim=1), K_C], dim=0)

        z18_2 = torch.zeros(18, 2, device=dev)
        Kin_old = torch.cat([
            torch.cat([F.softplus(self.lKin_A), z18_2], dim=1),
            torch.cat([z18_2, F.softplus(self.lKin_B)], dim=1),
        ], dim=0)
        Kin_C = torch.zeros(12, 4, device=dev) if self.is_assoc else F.softplus(self.lKin_C)
        Kin = torch.cat([Kin_old, Kin_C], dim=0)

        z1_18 = torch.zeros(1, 18, device=dev)
        Kout_old = torch.cat([
            torch.cat([F.softplus(self.lKout_A), z1_18], dim=1),
            torch.cat([z1_18, F.softplus(self.lKout_B)], dim=1),
        ], dim=0)
        Kout_C = F.softplus(self.lKout_C)
        Kout = torch.cat([torch.cat([Kout_old, z2_12], dim=1), Kout_C], dim=0)
        return K, Kin, Kout

    def compute_homeostatic_kin_norm(self, Kin: torch.Tensor) -> torch.Tensor:
        """
        Rule 3 (Homeostatic Input Gain Preservation):
          - Rows 0..35 (old modules): normalized strictly by old sum Kin[0:36].sum(0) -> u_old INVARIANT!
          - Rows 36..47 (new module C): Kin[36:48] / (Kin.sum(0) + 1e-6) (zero if -Assoc).
        """
        kin_old_norm = Kin[0:36] / (Kin[0:36].sum(0, keepdim=True) + 1e-6)
        kin_c_norm = Kin[36:48] / (Kin.sum(0, keepdim=True) + 1e-6)
        return torch.cat([kin_old_norm, kin_c_norm], dim=0)

    def forward_with_hooks(
        self,
        x: torch.Tensor,
        kin_mask: Optional[torch.Tensor] = None,
        state_mask: Optional[torch.Tensor] = None,
        source_states: Optional[List[torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Full 48-element sequential forward pass (reference for smoke test, IIA, and bypass cut)."""
        B = x.shape[0]
        K, Kin, Kout = self.couplings_raw()
        Kin_norm = self.compute_homeostatic_kin_norm(Kin)
        if kin_mask is not None:
            Kin_norm = Kin_norm * kin_mask

        port = torch.cat([
            torch.stack([self.emb_A[i][x[:, i]] for i in range(2)], dim=1),
            torch.stack([self.emb_B[i][x[:, 2 + i]] for i in range(2)], dim=1),
        ], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin_norm, port) * IN_PORT_GAIN

        h = x.new_zeros((B, 48, self.D), dtype=torch.float32)
        states: List[torch.Tensor] = []
        for t in range(self.T_MP):
            v = torch.cat([
                self.msg_A(h[:, 0:18]),
                self.msg_B(h[:, 18:36]),
                self.msg_C(h[:, 36:48]),
            ], dim=1)
            m = torch.einsum("ij,bjd->bid", K, v) / 2.0
            hA = self.cell_A(torch.cat([m[:, 0:18], u[:, 0:18]], -1).reshape(B * 18, 2 * self.D), h[:, 0:18].reshape(B * 18, self.D)).reshape(B, 18, self.D)
            hB = self.cell_B(torch.cat([m[:, 18:36], u[:, 18:36]], -1).reshape(B * 18, 2 * self.D), h[:, 18:36].reshape(B * 18, self.D)).reshape(B, 18, self.D)
            hC = self.cell_C(torch.cat([m[:, 36:48], u[:, 36:48]], -1).reshape(B * 12, 2 * self.D), h[:, 36:48].reshape(B * 12, self.D)).reshape(B, 12, self.D)
            h = torch.cat([hA, hB, hC], dim=1)
            if state_mask is not None and source_states is not None:
                h = torch.where(state_mask[None, :, None], source_states[t], h)
            states.append(h)

        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * OUT_PORT_GAIN
        outA = torch.einsum("bd,dp->bp", r[:, 0], self.head_A[0]) + self.bias_A[0]
        outB = torch.einsum("bd,dp->bp", r[:, 1], self.head_B[0]) + self.bias_B[0]
        outC = torch.einsum("bd,dp->bp", r[:, 2], self.head_C[0]) + self.bias_C[0]
        return torch.stack([outA, outB, outC], dim=1), states

    @torch.no_grad()
    def precompute_old_cache(self, x_all: torch.Tensor) -> Dict[str, Any]:
        """
        Precomputes constant frozen trajectories (h_old^(t), v_old^(t), outA, outB, port)
        on all 625 inputs. Exact under Rules 1-3 (certified < 1e-5 in smoke test).
        """
        logits_full, states_full = self.forward_with_hooks(x_all)
        port_all = torch.cat([
            torch.stack([self.emb_A[i][x_all[:, i]] for i in range(2)], dim=1),
            torch.stack([self.emb_B[i][x_all[:, 2 + i]] for i in range(2)], dim=1),
        ], dim=1)
        # v_old_pre[t] is v_old fed INTO step t (so at t=0 it is msg(zeros), at t>=1 it is msg(states[t-1]))
        B = len(x_all)
        v_old_in = []
        h_prev = torch.zeros(B, 36, self.D)
        for t in range(self.T_MP):
            v_t = torch.cat([self.msg_A(h_prev[:, 0:18]), self.msg_B(h_prev[:, 18:36])], dim=1)
            v_old_in.append(v_t)
            h_prev = states_full[t][:, 0:36]
        return {
            "v_old_in": v_old_in,                         # list of 6 tensors (625, 36, 20)
            "h_old_final": states_full[-1][:, 0:36],      # (625, 36, 20)
            "outAB": logits_full[:, 0:2].clone(),         # (625, 2, 5)
            "port_all": port_all,                         # (625, 4, 20)
        }

    def forward_fast_from_cache(self, idx: torch.Tensor, cache: Dict[str, Any]) -> torch.Tensor:
        """Exact mathematically equivalent forward pass executing ONLY the 12 C elements."""
        B = len(idx)
        K, Kin, Kout = self.couplings_raw()
        K_C_old = K[36:48, 0:36]
        K_C_C = K[36:48, 36:48]

        if self.is_assoc:
            u_C = torch.zeros(B, 12, self.D, dtype=torch.float32)
        else:
            kin_c_norm = Kin[36:48] / (Kin.sum(0, keepdim=True) + 1e-6)
            u_C = torch.einsum("ik,bkd->bid", kin_c_norm, cache["port_all"][idx]) * IN_PORT_GAIN

        h_C = torch.zeros(B, 12, self.D, dtype=torch.float32)
        for t in range(self.T_MP):
            m_old = torch.einsum("ij,bjd->bid", K_C_old, cache["v_old_in"][t][idx])
            m_c = torch.einsum("ij,bjd->bid", K_C_C, self.msg_C(h_C))
            m = 0.5 * (m_old + m_c)
            h_C = self.cell_C(
                torch.cat([m, u_C], dim=-1).reshape(B * 12, 2 * self.D),
                h_C.reshape(B * 12, self.D),
            ).reshape(B, 12, self.D)

        h_final = torch.cat([cache["h_old_final"][idx], h_C], dim=1)  # (B, 48, 20)
        kout_c_norm = Kout[2:3] / (Kout[2:3].sum(1, keepdim=True) + 1e-6)
        r_C = torch.einsum("ti,bid->btd", kout_c_norm, h_final)[:, 0] * OUT_PORT_GAIN
        outC = torch.einsum("bd,dp->bp", r_C, self.head_C[0]) + self.bias_C[0]
        return torch.cat([cache["outAB"][idx], outC[:, None, :]], dim=1)


# ---------------------------------------------------------------------
# Stage 3 & Stage 4: Relay Socket & Multi-Specialist Octahedron Grafting
# ---------------------------------------------------------------------

@torch.no_grad()
def precompute_specialist_outputs_and_sockets(
    spec: SpecialistModel,
    x2: torch.Tensor,
) -> Dict[str, Any]:
    """
    Runs a single frozen 18-element specialist on x2 (B, 2) and extracts:
      - v_full_in : list of T_MP tensors (B, 18, 20) [messages emitted by all 18 elements into step t]
      - prob_5d   : list of T_MP tensors (B, 5)      [softmax readout at output port into step t]
      - msg_20d   : list of T_MP tensors (B, 20)     [msg(r^(t-1)) pooled 20D readout into step t]
      - acc_logits: (B, 5) final output logits of specialist
    Note: Aligns step timing with message passing (at step t=0, h=0 -> r=0; at step t>=1, h=states[t-1]).
    Wait: for Socket pins, using h^(t) after specialist step t (states[t]) gives non-zero signal even at t=0
    OR using h^(t-1) mirrors exact synchronous MP! Using states[t] (post-step t readout of frozen specialist)
    means at t=0..5 the pin broadcasts the specialist's live step-t readout r_m^(t) directly as specified:
      p_m^(t) = softmax(r_m^(t) W_head + b), v_20d^(t) = msg_m(r_m^(t)).
    """
    B = x2.shape[0]
    K, Kin, Kout = spec.couplings()
    Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)
    Kout_norm = Kout / (Kout.sum(1, keepdim=True) + 1e-6)  # (1, 18)
    port = torch.stack([spec.emb[i][x2[:, i]] for i in range(2)], dim=1)
    u = torch.einsum("ik,bkd->bid", Kin_norm, port) * IN_PORT_GAIN

    h = torch.zeros(B, spec.N, spec.D)
    v_full_states: List[torch.Tensor] = []
    prob_5d_steps: List[torch.Tensor] = []
    msg_20d_steps: List[torch.Tensor] = []
    for t in range(spec.T_MP):
        m = torch.einsum("ij,bjd->bid", K, spec.msg(h)) / 2.0
        h = spec.cell(
            torch.cat([m, u], dim=-1).reshape(B * spec.N, 2 * spec.D),
            h.reshape(B * spec.N, spec.D),
        ).reshape(B, spec.N, spec.D)
        v_full_states.append(spec.msg(h))  # (B, 18, 20)
        r_t = torch.einsum("ti,bid->btd", Kout_norm, h)[:, 0, :] * OUT_PORT_GAIN  # (B, 20)
        logits_t = r_t @ spec.head[0] + spec.bias[0]  # (B, 5)
        prob_5d_steps.append(F.softmax(logits_t, dim=-1))
        msg_20d_steps.append(spec.msg(r_t))

    return {
        "v_full_states": v_full_states,  # list[6] of (B, 18, 20)
        "prob_5d_steps": prob_5d_steps,  # list[6] of (B, 5)
        "msg_20d_steps": msg_20d_steps,  # list[6] of (B, 20)
        "final_logits": logits_t,        # (B, 5)
    }


def build_octahedron_layout(
    specs: List[SpecialistModel],
    arch_family: str,
    radius: float = 2.4,
) -> Dict[str, Any]:
    """
    Places 6 frozen specialists symmetrically on the 6 vertices of a regular octahedron:
      v0=(+R,0,0), v1=(0,+R,0), v2=(-R,0,0), v3=(0,-R,0), v4=(0,0,+R), v5=(0,0,-R)
    Each specialist's qout is SE(3)-rotated toward the origin (-v_m / ||v_m||).
    For LowRank, aligns each specialist's W_out_m along the same 6 octahedral axes in R^3.
    """
    dirs = torch.tensor([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [-1.0, 0.0, 0.0],
        [0.0, -1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 0.0, -1.0],
    ], dtype=torch.float32)

    if arch_family == "geonet":
        pos_list, pin_list = [], []
        for m, sp in enumerate(specs):
            c = sp.pos.detach().mean(0, keepdim=True)
            p = sp.pos.detach() - c
            qo = sp.qout.detach() - c
            # Rotate qout to point inward (-dirs[m])
            R = rotation_align_vec_to_axis(qo[0], -dirs[m])
            p_r = p @ R.T + dirs[m : m + 1] * radius
            qo_r = qo @ R.T + dirs[m : m + 1] * radius
            pos_list.append(p_r)
            pin_list.append(qo_r)
        return {
            "elem_coords": torch.cat(pos_list, dim=0),   # (108, 3)
            "pin_coords": torch.cat(pin_list, dim=0),    # (6, 3)
        }
    elif arch_family == "lowrank":
        u_list, wout_list = [], []
        for m, sp in enumerate(specs):
            U = sp.U.detach().clone()
            Wo = sp.W_out.detach().clone()
            R = rotation_align_vec_to_axis(Wo[0], dirs[m])
            u_list.append(U @ R.T)
            wout_list.append(Wo @ R.T)
        return {
            "elem_coords": torch.cat(u_list, dim=0),     # (108, 3)
            "pin_coords": torch.cat(wout_list, dim=0),   # (6, 3)
        }
    return {"elem_coords": None, "pin_coords": None}


class AssociativeBridgeC(nn.Module):
    """
    Unified 12-element associative Bridge C for Stage 3 (2 sockets: 5D / 20D) and
    Stage 4 (6-specialist octahedron: FullState-108 or Socket-5D 6 pins).

    Kin[C, :] = 0 strictly; outC is read ONLY from the 12 C elements (Kout_C: 1 x 12).
    Supports:
      - arch in {'geonet', 'lowrank', 'dense_surgery'}
      - interface in {'socket_5d', 'socket_20d', 'full_state'}
    """
    def __init__(
        self,
        arch: str,
        interface: str,
        n_ext: int,
        graft_seed: int,
        ext_coords: Optional[torch.Tensor] = None,
        init_box_c: float = 0.5,
        box: float = 4.5,
        sigma: float = 0.6,
        r_min: float = 0.35,
    ):
        super().__init__()
        self.arch = arch
        self.interface = interface
        self.n_ext = int(n_ext)
        self.N_C = 12
        self.D = 20
        self.T_MP = 6
        self.P = 5
        self.box = float(box)
        self.sigma = float(sigma)
        self.r_min = float(r_min)

        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye12", torch.eye(12), persistent=False)

        if interface == "socket_5d":
            # Shared 5 -> 20 socket projection (100 params, identical across all models & pins!)
            self.socket_proj = nn.Linear(5, self.D, bias=False)
        else:
            self.socket_proj = None

        if arch == "geonet":
            assert ext_coords is not None and ext_coords.shape == (n_ext, 3)
            self.register_buffer("ext_coords", ext_coords.detach().clone())
            self.pos_C = nn.Parameter((torch.rand(12, 3) * 2.0 - 1.0) * init_box_c)
            self.qout_C = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * init_box_c)
        elif arch == "lowrank":
            assert ext_coords is not None and ext_coords.shape == (n_ext, 3)
            self.register_buffer("ext_coords", ext_coords.detach().clone())
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_ext = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_cc = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        elif arch == "dense_surgery":
            self.lK_ext = nn.Parameter(torch.randn(12, n_ext) * 0.5 - 1.5)
            self.lK_cc = nn.Parameter(torch.randn(12, 12) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, 12) * 0.5 - 1.0)
        else:
            raise ValueError(arch)

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        proj = self.socket_proj.weight.numel() if self.socket_proj is not None else 0
        raw_c = tot - comp - proj
        act_c = raw_c - (12 if self.arch == "dense_surgery" else 0)
        return {"trainable_total": int(tot), "compute_C": int(comp), "socket_proj": int(proj), "coupling_active": int(act_c)}

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (K_ext [12, n_ext], K_cc [12, 12], Kout_C [1, 12])."""
        if self.arch == "geonet":
            inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K_ext = torch.exp(-sqdist(self.pos_C, self.ext_coords) * inv_2s2)
            K_cc = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv_2s2) * (1.0 - self._eye12)
            Kout_C = torch.exp(-sqdist(self.qout_C, self.pos_C) * inv_2s2)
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

    def forward_from_ext(self, ext_seq: List[torch.Tensor]) -> torch.Tensor:
        """
        ext_seq: list of T_MP=6 tensors:
          - if socket_5d : each (B, n_ext, 5)
          - else         : each (B, n_ext, 20)
        Returns outC logits (B, 5).
        """
        B = ext_seq[0].shape[0]
        K_ext, K_cc, Kout_C = self.couplings()
        h_C = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)
        u_zero = torch.zeros(B, self.N_C, self.D, dtype=torch.float32)

        for t in range(self.T_MP):
            v_ext = self.socket_proj(ext_seq[t]) if self.socket_proj is not None else ext_seq[t]
            m_ext = torch.einsum("ip,bpd->bid", K_ext, v_ext)
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)

        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return torch.einsum("bd,dp->bp", r_C, self.head_C[0]) + self.bias_C[0]


def verify_stage2_fast_equivalence() -> None:
    """
    Automated smoke assertion verifying:
      1. Fast precomputed forward_fast_from_cache matches full 48-element forward_with_hooks
         to atol=1e-5 on BOTH logits AND every trainable C parameter gradient across ALL 8 modes!
      2. Exact trainable coupling parameter counts match specifications (39, 42, 660, 612).
    """
    x, y = make_data_83b("bridge", TASK_SEED)
    idx = torch.arange(32)
    mode_specs = [
        ("GeoNet-Dev-TransOnly", "geonet", 39),
        ("GeoNet-Dev-TransOnly-Assoc", "geonet", 39),
        ("GeoNet-Dev-SE3", "geonet", 39),
        ("GeoNet-Dev-SE3-Assoc", "geonet", 39),
        ("LowRank-Dev", "lowrank", 42),
        ("LowRank-Dev-Assoc", "lowrank", 41),
        ("DenseGRU-Surgery-Homeo", "dense", 660),
        ("DenseGRU-Surgery-Assoc", "dense", 612),
    ]
    for mode, fam, exp_cp in mode_specs:
        sA = load_readonly_specialist(fam, "A", 0)
        sB = load_readonly_specialist(fam, "B", 0)
        m1 = DevGraftedSystem(mode, sA, sB, graft_seed=0)
        m2 = DevGraftedSystem(mode, sA, sB, graft_seed=0)
        m2.load_state_dict(m1.state_dict())
        pc = m1.count_trainable_params()
        assert pc["coupling_active"] == exp_cp, (mode, pc, exp_cp)
        assert pc["compute_C"] == 4225, (mode, pc)

        cache = m2.precompute_old_cache(x)
        lg_full, _ = m1.forward_with_hooks(x[idx])
        lg_fast = m2.forward_fast_from_cache(idx, cache)
        max_lg = float((lg_full - lg_fast).abs().max().item())
        assert max_lg < 1e-5, f"{mode} logit mismatch: {max_lg}"

        F.cross_entropy(lg_full[:, 2], y[idx, 2]).backward()
        F.cross_entropy(lg_fast[:, 2], y[idx, 2]).backward()
        max_gr = 0.0
        for (n1, p1), (n2, p2) in zip(m1.named_parameters(), m2.named_parameters()):
            if p1.requires_grad:
                assert p1.grad is not None and p2.grad is not None, (mode, n1)
                max_gr = max(max_gr, float((p1.grad - p2.grad).abs().max().item()))
        assert max_gr < 1e-5, f"{mode} grad mismatch: {max_gr}"
        acc0 = (lg_full.argmax(-1) == y[idx]).float().mean(0).tolist()
        print(f"  [Equiv OK] {mode:28s} cp={pc['coupling_active']:3d} max_logit_diff={max_lg:.1e} max_grad_diff={max_gr:.1e} step0_accAB={acc0[0]:.2f}/{acc0[1]:.2f}", flush=True)
