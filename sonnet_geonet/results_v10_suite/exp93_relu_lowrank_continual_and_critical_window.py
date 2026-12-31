"""
Experiment 93 (Critique 1 + Proposal B + Extra Proposal E):
  - Native Zero-Cutoff `LowRank-ReLU-Bilinear` and `LowRank-ReLU-SphereCone` Specialists (Gate 3)
  - Exp 93A: Unmasked Single-Sheet Continual Scaling (M = 2 -> 4 -> 6 -> 8 -> 12 -> 16)
             with per-step online stochastic distractors + Rank-Sweep Diagnostic (r = 3, 6, 12, 16)
  - Exp 93B: 2D Cortical Grid z=1.0 Socket-5D FewShot-125 vs LowRank-ReLU (M=9, M=16)
             testing the affine half-space convex-hull barrier on interior target pairs
  - Exp 93C: Activity-Dependent Critical-Window Synaptic Pruning vs Fixed Step-300 Ramp
             on M16_Full625 across GeoNet, LowRank-ReLU-Bilinear, LowRank-ReLU-SphereCone & DenseSurgery

Strict Asset Protection:
  - Reuses Read-Only GeoNet / LowRank-Sigmoid / Dense 18-element specialists from
    `sonnet_geonet/results_grafting_and_topk/ckpts_stage2/`.
  - Trains native LowRank-ReLU-Bilinear and LowRank-ReLU-SphereCone 18-element specialists
    from scratch under identical training budget and asserts 100.0% standalone accuracy (Gate 3).
  - All new checkpoints and outputs written & fsynced strictly under `results_v10_suite/`.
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
    SpecialistModel,
    make_data_83b,
    sqdist,
    make_fewshot_latin_split,
    load_readonly_specialist,
    rotation_align_vec_to_axis,
)
from stageB_cortical_sheet_final import (
    make_cortical_grid_pins,
    get_grid_target_pair,
    pairwise_draw_agreement,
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

CKPT_SPEC_DIR = SUITE_DIR / "ckpts_exp93_specs"
RUN_CACHE_DIR = SUITE_DIR / "runs_exp93"
B1_SIGMA_OLD = 0.6
B1_SIGMA_C = 1.0
EVAL_DRAWS = 5
P_MOD = 5


# ---------------------------------------------------------------------
# 1. Native Zero-Cutoff LowRank-ReLU Specialist Models (Gate 3 Fair Pool)
# ---------------------------------------------------------------------

class ReLULowRankSpecialist(nn.Module):
    """
    18-element specialist trained natively with exact-zero-cutoff ReLU low-rank couplings:
      - family == 'lowrank_relu_bilin':
            K    = ReLU(U @ U^T + b_K) * (1 - I)
            Kin  = ReLU(U @ W_in^T + b_in)
            Kout = ReLU(W_out @ U^T + b_out)
      - family == 'lowrank_relu_cone':
            u_hat    = normalize(U)  on S^{r-1}
            K        = softplus(g_K)   * ReLU(u_hat @ u_hat^T    - tanh(tau_K))   * (1 - I)
            Kin      = softplus(g_in)  * ReLU(u_hat @ win_hat^T  - tanh(tau_in))
            Kout     = softplus(g_out) * ReLU(wout_hat @ u_hat^T - tanh(tau_out))
    """
    def __init__(self, family: str, rank: int = 3, n_elem: int = 18, d_hidden: int = 20, t_mp: int = 6):
        super().__init__()
        assert family in ("lowrank_relu_bilin", "lowrank_relu_cone")
        self.family = family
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

        if family == "lowrank_relu_bilin":
            self.b_K = nn.Parameter(torch.tensor(-0.1, dtype=torch.float32))
            self.b_in = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        else:
            self.raw_tau_K = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_tau_in = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
            self.raw_tau_out = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
            self.g_K = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.g_in = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.g_out = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.family == "lowrank_relu_bilin":
            K = F.relu(self.U @ self.U.T + self.b_K) * (1.0 - self._eye)
            Kin = F.relu(self.U @ self.W_in.T + self.b_in)
            Kout = F.relu(self.W_out @ self.U.T + self.b_out)
            return K, Kin, Kout
        u_h = F.normalize(self.U, dim=-1, eps=1e-6)
        wi_h = F.normalize(self.W_in, dim=-1, eps=1e-6)
        wo_h = F.normalize(self.W_out, dim=-1, eps=1e-6)
        K = F.softplus(self.g_K) * F.relu(u_h @ u_h.T - torch.tanh(self.raw_tau_K)) * (1.0 - self._eye)
        Kin = F.softplus(self.g_in) * F.relu(u_h @ wi_h.T - torch.tanh(self.raw_tau_in))
        Kout = F.softplus(self.g_out) * F.relu(wo_h @ u_h.T - torch.tanh(self.raw_tau_out))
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


def get_or_train_relu_specialist(
    family: str,
    role: str,
    gidx: int,
    rank: int = 3,
    steps: int = 2500,
    device: torch.device = torch.device("cpu"),
) -> ReLULowRankSpecialist:
    CKPT_SPEC_DIR.mkdir(parents=True, exist_ok=True)
    ck = CKPT_SPEC_DIR / f"spec_{family}_r{rank}_{role}_g{gidx}.pt"
    net = ReLULowRankSpecialist(family=family, rank=rank)
    if ck.exists():
        net.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        net.eval()
        return net

    x, y = make_data_83b("bridge", TASK_SEED)
    x2 = (x[:, 0:2] if role == "A" else x[:, 2:4]).to(device)
    y1 = (y[:, 0] if role == "A" else y[:, 1]).to(device)
    base_seed = (300 + gidx) if role == "A" else (400 + gidx)

    for attempt in range(4):
        seed = base_seed + 1000 * attempt + 17 * rank
        torch.manual_seed(seed)
        net = ReLULowRankSpecialist(family=family, rank=rank).to(device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
        g = torch.Generator(device=device).manual_seed(seed + 555)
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
    raise RuntimeError(f"Failed Gate 3 native specialist convergence for {family} r={rank} {role} g{gidx}: acc={acc}")


def load_any_specialist(family: str, role: str, gidx: int, rank: int = 3, steps: int = 2500, device: torch.device = torch.device("cpu")) -> nn.Module:
    if family in ("geonet", "lowrank", "dense"):
        return load_readonly_specialist(family, role, gidx)
    return get_or_train_relu_specialist(family, role, gidx, rank=rank, steps=steps, device=device)


# ---------------------------------------------------------------------
# 2. Geometric Placement Helpers (SE(3) Lattice, Fixed Sphere, SO(r) Min-Crosstalk)
# ---------------------------------------------------------------------

def fibonacci_sphere(n: int) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.float32) + 0.5
    phi = torch.acos(1.0 - 2.0 * i / float(n))
    th = math.pi * (1.0 + 5.0 ** 0.5) * i
    return torch.stack([phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos()], dim=1)


def make_expanding_sheet_centers(M: int, spacing: float = 3.5) -> torch.Tensor:
    """
    2D cortical sheet lattice in SE(3) with strict minimum separation >= spacing (3.5):
      - S_0 at (-1.75, 0, 0), S_1 at (+1.75, 0, 0) -> midpoint at (0, 0, 0), dist = 3.5
      - Additional specialists S_2..S_{M-1} expand outward on grid points ((ix+0.5)*3.5, iy*3.5, 0)
        so S_0 and S_1 remain strictly symmetric around origin while all M modules maintain
        pairwise distance >= 3.5!
    """
    pts = [[-0.5 * spacing, 0.0, 0.0], [0.5 * spacing, 0.0, 0.0]]
    cands = []
    for ix in range(-3, 4):
        for iy in range(-3, 4):
            x = (ix + 0.5) * spacing
            y = iy * spacing
            if abs(x - (-0.5 * spacing)) < 1e-4 and abs(y) < 1e-4:
                continue
            if abs(x - (0.5 * spacing)) < 1e-4 and abs(y) < 1e-4:
                continue
            cands.append((x * x + y * y, abs(y), x, y))
    cands.sort()
    for _, _, x, y in cands[: max(0, M - 2)]:
        pts.append([x, y, 0.0])
    out = torch.tensor(pts[:M], dtype=torch.float32)
    # Verify minimum pairwise separation >= spacing - 1e-4
    if M >= 2:
        d = torch.cdist(out, out) + torch.eye(M) * 1e9
        assert float(d.min().item()) >= spacing - 1e-3, f"Lattice spacing violated: {d.min().item()}"
    return out


def make_fixed_sphere_centers(M: int, radius: float = 3.5) -> torch.Tensor:
    """Fixed-volume sphere packing control of radius R = 3.5 (S_0, S_1 adjacent on equator)."""
    if M == 2:
        return torch.tensor([[radius, 0.0, 0.0], [0.0, radius, 0.0]], dtype=torch.float32)
    pts = fibonacci_sphere(M) * radius
    # Put S_0 and S_1 at the two closest points (or first two) rotated so they are near (+x, +y)
    d = torch.cdist(pts, pts) + torch.eye(M) * 1e9
    # Pick point 0 and its nearest neighbor as S_0, S_1
    j_near = int(d[0].argmin().item())
    order = [0, j_near] + [k for k in range(M) if k not in (0, j_near)]
    return pts[order]


def _rand_so_r(r: int, gen: torch.Generator) -> torch.Tensor:
    """Haar-uniform orthogonal matrix in O(r) (both rotations and reflections for Gate 3 fairness)."""
    A = torch.randn(r, r, generator=gen)
    Q, R = torch.linalg.qr(A)
    Q = Q * torch.sign(torch.diag(R))[None, :]
    return Q


@torch.no_grad()
def align_lowrank_multi_so_r(
    specs: List[nn.Module],
    family: str,
    seed: int,
    n_trials: int = 200,
) -> List[torch.Tensor]:
    """
    Fair zero-handicap SO(r)^M placement for LowRank-ReLU-Bilinear, LowRank-ReLU-SphereCone,
    and LowRank-Sigmoid:
      - First aligns each specialist's mean vector to maximally separated Fibonacci directions
        on S^{r-1} (for r==3 exact Fibonacci sphere; for r>3 orthogonal frame / repulsion directions).
      - Then refines with random SO(r) perturbations to minimize exact cross-block coupling energy
        under the model's OWN native coupling kernel (ReLU-Bilinear, ReLU-SphereCone, or Sigmoid)!
    """
    M = len(specs)
    r = int(specs[0].rank)
    gen = torch.Generator().manual_seed(seed)

    # Extract normalized or raw U matrices and kernel params
    Us = [sp.U.detach().float() for sp in specs]
    if family == "lowrank_relu_cone":
        Us_eval = [F.normalize(u, dim=-1, eps=1e-6) for u in Us]
        taus = [float(torch.tanh(sp.raw_tau_K).item()) for sp in specs]
        gs = [float(F.softplus(sp.g_K).item()) for sp in specs]
    elif family == "lowrank_relu_bilin":
        Us_eval = Us
        bKs = [float(sp.b_K.item()) for sp in specs]
    else:
        Us_eval = Us
        bKs = [float(sp.b_K.item()) for sp in specs]

    def cross_energy(U_rots: List[torch.Tensor]) -> float:
        tot = 0.0
        for a in range(M):
            for b in range(a + 1, M):
                dot = U_rots[a] @ U_rots[b].T
                if family == "lowrank_relu_cone":
                    tau_ab = 0.5 * (taus[a] + taus[b])
                    g_ab = 0.5 * (gs[a] + gs[b])
                    k = g_ab * F.relu(dot - tau_ab)
                elif family == "lowrank_relu_bilin":
                    k = F.relu(dot + 0.5 * (bKs[a] + bKs[b]))
                else:
                    k = torch.sigmoid(dot + 0.5 * (bKs[a] + bKs[b]))
                tot += float((k * k).sum().item())
        return tot

    # Start 1: Fibonacci / orthogonal axis alignment (especially strong for SphereCone & ReLU!)
    if r == 3:
        targets = fibonacci_sphere(M)
        Qs_fib = []
        for m in range(M):
            mean_v = Us_eval[m].mean(0)
            if float(mean_v.norm().item()) < 1e-6:
                Qs_fib.append(torch.eye(3))
            else:
                R = rotation_align_vec_to_axis(mean_v, targets[m])
                # Note: U_rot = U @ Q, so row-vec v_new = v @ R.T -> Q = R.T
                Qs_fib.append(R.T)
    else:
        # For r > 3, construct M maximally separated unit directions on S^{r-1}
        dirs = []
        if M <= r:
            I_r = torch.eye(r)
            dirs = [I_r[m] for m in range(M)]
        else:
            # Coordinate axes +/- e_k first (gives 2r mutually orthogonal/antipodal cones!)
            I_r = torch.eye(r)
            for k in range(r):
                dirs.append(I_r[k])
                if len(dirs) < M:
                    dirs.append(-I_r[k])
            while len(dirs) < M:
                v = torch.randn(r, generator=gen)
                dirs.append(v / v.norm())
        Qs_fib = []
        for m in range(M):
            mean_v = Us_eval[m].mean(0)
            if float(mean_v.norm().item()) < 1e-6:
                Qs_fib.append(torch.eye(r))
            else:
                a = mean_v / mean_v.norm()
                b = dirs[m] / dirs[m].norm()
                # Householder / minimal rotation in span(a, b) mapping a -> b
                c_dot = float(torch.dot(a, b).clamp(-1.0, 1.0).item())
                if c_dot > 1.0 - 1e-6:
                    R = torch.eye(r)
                elif c_dot < -1.0 + 1e-6:
                    # Pick orthogonal unit vector
                    e = torch.zeros(r)
                    e[int(a.abs().argmin().item())] = 1.0
                    u = e - torch.dot(e, a) * a
                    u = u / u.norm()
                    R = torch.eye(r) - 2.0 * torch.outer(a, a) - 2.0 * torch.outer(u, u)
                else:
                    u = b - c_dot * a
                    u = u / u.norm()
                    s_sin = math.sqrt(max(0.0, 1.0 - c_dot * c_dot))
                    R = (
                        torch.eye(r)
                        + (c_dot - 1.0) * (torch.outer(a, a) + torch.outer(u, u))
                        + s_sin * (torch.outer(u, a) - torch.outer(a, u))
                    )
                Qs_fib.append(R.T)

    best_Qs = [q.clone() for q in Qs_fib]
    best_U = [Us_eval[m] @ best_Qs[m] for m in range(M)]
    best_e = cross_energy(best_U)

    # Coordinate-wise greedy SO(r) refinement (minimizing pairwise crosstalk of each specialist m)
    trials_per_m = max(12, n_trials // max(1, M))
    for _pass in range(2):
        for m in range(M):
            for _ in range(trials_per_m):
                cand_Q = _rand_so_r(r, gen)
                cand_u = Us_eval[m] @ cand_Q
                # Compute only terms involving m
                old_c = 0.0
                new_c = 0.0
                for j in range(M):
                    if j == m:
                        continue
                    for tag, um in ((0, best_U[m]), (1, cand_u)):
                        dot = um @ best_U[j].T
                        if family == "lowrank_relu_cone":
                            k = 0.5 * (gs[m] + gs[j]) * F.relu(dot - 0.5 * (taus[m] + taus[j]))
                        elif family == "lowrank_relu_bilin":
                            k = F.relu(dot + 0.5 * (bKs[m] + bKs[j]))
                        else:
                            k = torch.sigmoid(dot + 0.5 * (bKs[m] + bKs[j]))
                        val = float((k * k).sum().item())
                        if tag == 0:
                            old_c += val
                        else:
                            new_c += val
                if new_c < old_c - 1e-9:
                    best_Qs[m] = cand_Q
                    best_U[m] = cand_u
                    best_e += (new_c - old_c)
    return best_Qs


# ---------------------------------------------------------------------
# 3. Exp 93A: Unmasked Single-Sheet Multi-Specialist Continual Scaling
# ---------------------------------------------------------------------

SHEET_MODELS = (
    "GeoNet-Sheet-Expand",
    "GeoNet-Sheet-FixedBox",
    "LowRank-ReLU-Bilinear-Sheet",
    "LowRank-ReLU-SphereCone-Sheet",
    "LowRank-Sigmoid-Sheet",
    "Dense-OracleSurgery",
)


class SingleSheetV10(nn.Module):
    """
    M frozen 18-element specialists (N_old = 18*M) + 12 trainable C elements under Rules 1-3.
    Rules 1-3 guarantee ZERO retrograde backflow from C into the M frozen specialists, so
    All-M coexistence accuracy directly measures unmasked cross-specialist crosstalk resistance!
    """
    def __init__(self, model_name: str, specs: List[nn.Module], graft_seed: int):
        super().__init__()
        self.model_name = model_name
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
        self.rank = int(getattr(specs[0], "rank", 3))

        self.specs_emb = nn.ParameterList()
        self.specs_msg = nn.ModuleList()
        self.specs_cell = nn.ModuleList()
        self.specs_head = nn.ParameterList()
        self.specs_bias = nn.ParameterList()
        for sp in specs:
            self.specs_emb.append(nn.Parameter(sp.emb.detach().clone(), requires_grad=False))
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

        torch.manual_seed(5000 + graft_seed)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        self.register_buffer("_eye_old", torch.eye(self.N_old), persistent=False)
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

        if model_name in ("GeoNet-Sheet-Expand", "GeoNet-Sheet-FixedBox"):
            centers = (
                make_expanding_sheet_centers(self.M, spacing=5.0)
                if model_name == "GeoNet-Sheet-Expand"
                else make_fixed_sphere_centers(self.M, radius=3.5)
            )
            self.box = float(centers.abs().max().item()) + 2.5
            midpoint = 0.5 * (centers[0] + centers[1])
            pos_l, qin_l, qout_l = [], [], []
            for m_i, sp in enumerate(specs):
                ctr = sp.pos.detach().mean(0, keepdim=True)
                p = sp.pos.detach() - ctr
                qi = sp.qin.detach() - ctr
                qo = sp.qout.detach() - ctr
                # Align qout inward toward midpoint (engineered SE(3) docking protocol)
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
            self.register_buffer("qin_old", qin_old)
            self.register_buffer("qout_old", qout_old)

            inv2s2 = 1.0 / (2.0 * self.sigma_old ** 2)
            K_old = torch.exp(-sqdist(pos_old, pos_old) * inv2s2) * (1.0 - self._eye_old)
            Kin_old = torch.exp(-sqdist(pos_old, qin_old) * inv2s2)
            Kout_old = torch.exp(-sqdist(qout_old, pos_old) * inv2s2)

            # Blind origin initialization around midpoint (0, 0, 0) + U(-0.4, 0.4)^3
            self.pos_C = nn.Parameter(midpoint[None, :] + (torch.rand(self.N_C, 3) * 2.0 - 1.0) * 0.4)
            self.qout_C = nn.Parameter(midpoint[None, :] + (torch.rand(1, 3) * 2.0 - 1.0) * 0.4)

        elif model_name in ("LowRank-ReLU-Bilinear-Sheet", "LowRank-ReLU-SphereCone-Sheet", "LowRank-Sigmoid-Sheet"):
            self.box = 0.0
            fam = (
                "lowrank_relu_bilin" if model_name == "LowRank-ReLU-Bilinear-Sheet"
                else ("lowrank_relu_cone" if model_name == "LowRank-ReLU-SphereCone-Sheet" else "lowrank")
            )
            Qs = align_lowrank_multi_so_r(specs, fam, seed=7000 + 100 * self.M + graft_seed, n_trials=240)
            U_l, Wi_l, Wo_l = [], [], []
            for m_i, sp in enumerate(specs):
                U_l.append(sp.U.detach() @ Qs[m_i])
                Wi_l.append(sp.W_in.detach() @ Qs[m_i])
                Wo_l.append(sp.W_out.detach() @ Qs[m_i])
            U_old = torch.cat(U_l, dim=0)
            Win_old = torch.cat(Wi_l, dim=0)
            Wout_old = torch.cat(Wo_l, dim=0)
            self.register_buffer("U_old", U_old)

            K_old = torch.zeros(self.N_old, self.N_old)
            Kin_old = torch.zeros(self.N_old, 2 * self.M)
            Kout_old = torch.zeros(self.M, self.N_old)

            if fam == "lowrank_relu_cone":
                U_h = F.normalize(U_old, dim=-1, eps=1e-6)
                Win_h = F.normalize(Win_old, dim=-1, eps=1e-6)
                Wout_h = F.normalize(Wout_old, dim=-1, eps=1e-6)
                self.register_buffer("U_old_hat", U_h)
                taus_K = [float(torch.tanh(sp.raw_tau_K).item()) for sp in specs]
                gs_K = [float(F.softplus(sp.g_K).item()) for sp in specs]
                taus_in = [float(torch.tanh(sp.raw_tau_in).item()) for sp in specs]
                gs_in = [float(F.softplus(sp.g_in).item()) for sp in specs]
                taus_out = [float(torch.tanh(sp.raw_tau_out).item()) for sp in specs]
                gs_out = [float(F.softplus(sp.g_out).item()) for sp in specs]
                for a in range(self.M):
                    sl_a = slice(18 * a, 18 * (a + 1))
                    for b in range(self.M):
                        sl_b = slice(18 * b, 18 * (b + 1))
                        tau_ab = taus_K[a] if a == b else 0.5 * (taus_K[a] + taus_K[b])
                        g_ab = gs_K[a] if a == b else 0.5 * (gs_K[a] + gs_K[b])
                        K_old[sl_a, sl_b] = g_ab * F.relu(U_h[sl_a] @ U_h[sl_b].T - tau_ab)
                    Kin_old[:, 2 * a : 2 * (a + 1)] = gs_in[a] * F.relu(U_h @ Win_h[2 * a : 2 * (a + 1)].T - taus_in[a])
                    Kout_old[a : a + 1, :] = gs_out[a] * F.relu(Wout_h[a : a + 1] @ U_h.T - taus_out[a])
                K_old = K_old * (1.0 - self._eye_old)
                # Trainable Bridge C parameters (3*12 + 3 + 4 = 43p for r=3)
                self.U_C = nn.Parameter(torch.randn(self.N_C, self.rank) * 0.7)
                self.W_out_C = nn.Parameter(torch.randn(1, self.rank) * 0.7)
                self.raw_tau_C = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
                self.raw_tau_out_C = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
                self.g_C = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
                self.g_out_C = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

            elif fam == "lowrank_relu_bilin":
                bKs = [float(sp.b_K.item()) for sp in specs]
                bIns = [float(sp.b_in.item()) for sp in specs]
                bOuts = [float(sp.b_out.item()) for sp in specs]
                for a in range(self.M):
                    sl_a = slice(18 * a, 18 * (a + 1))
                    for b in range(self.M):
                        sl_b = slice(18 * b, 18 * (b + 1))
                        b_ab = bKs[a] if a == b else 0.5 * (bKs[a] + bKs[b])
                        K_old[sl_a, sl_b] = F.relu(U_old[sl_a] @ U_old[sl_b].T + b_ab)
                    Kin_old[:, 2 * a : 2 * (a + 1)] = F.relu(U_old @ Win_old[2 * a : 2 * (a + 1)].T + bIns[a])
                    Kout_old[a : a + 1, :] = F.relu(Wout_old[a : a + 1] @ U_old.T + bOuts[a])
                K_old = K_old * (1.0 - self._eye_old)
                # 3*12 + 3 + 2 = 41p
                self.U_C = nn.Parameter(torch.randn(self.N_C, self.rank) * 0.7)
                self.W_out_C = nn.Parameter(torch.randn(1, self.rank) * 0.7)
                self.b_K_C = nn.Parameter(torch.tensor(-0.1, dtype=torch.float32))
                self.b_out_C = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

            else:  # LowRank-Sigmoid
                bKs = [float(sp.b_K.item()) for sp in specs]
                bIns = [float(sp.b_in.item()) for sp in specs]
                bOuts = [float(sp.b_out.item()) for sp in specs]
                for a in range(self.M):
                    sl_a = slice(18 * a, 18 * (a + 1))
                    for b in range(self.M):
                        sl_b = slice(18 * b, 18 * (b + 1))
                        b_ab = bKs[a] if a == b else 0.5 * (bKs[a] + bKs[b])
                        K_old[sl_a, sl_b] = torch.sigmoid(U_old[sl_a] @ U_old[sl_b].T + b_ab)
                    Kin_old[:, 2 * a : 2 * (a + 1)] = F.softplus(U_old @ Win_old[2 * a : 2 * (a + 1)].T + bIns[a])
                    Kout_old[a : a + 1, :] = F.softplus(Wout_old[a : a + 1] @ U_old.T + bOuts[a])
                K_old = K_old * (1.0 - self._eye_old)
                self.U_C = nn.Parameter(torch.randn(self.N_C, self.rank) * 0.5)
                self.W_out_C = nn.Parameter(torch.randn(1, self.rank) * 0.5)
                self.b_K_C = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
                self.b_out_C = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        else:  # Dense-OracleSurgery (manual block-diagonal zero masks between all M specialists!)
            self.box = 0.0
            K_old = torch.zeros(self.N_old, self.N_old)
            Kin_old = torch.zeros(self.N_old, 2 * self.M)
            Kout_old = torch.zeros(self.M, self.N_old)
            for m_i, sp in enumerate(specs):
                k_m, ki_m, ko_m = sp.couplings()
                sl = slice(18 * m_i, 18 * (m_i + 1))
                K_old[sl, sl] = k_m.detach()
                Kin_old[sl, 2 * m_i : 2 * (m_i + 1)] = ki_m.detach()
                Kout_old[m_i : m_i + 1, sl] = ko_m.detach()
            self.lK_C_old = nn.Parameter(torch.randn(self.N_C, self.N_old) * 0.5 - 1.5)
            self.lK_CC = nn.Parameter(torch.randn(self.N_C, self.N_C) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, self.N_C) * 0.5 - 1.0)

        # Measure exact cross-specialist block statistics BEFORE storing frozen buffers
        cross_mask = torch.ones(self.N_old, self.N_old, dtype=torch.bool)
        for m_i in range(self.M):
            sl = slice(18 * m_i, 18 * (m_i + 1))
            cross_mask[sl, sl] = False
        k_cross = K_old[cross_mask]
        self.cross_zero_frac = float((k_cross == 0.0).float().mean().item())
        self.cross_mean_abs = float(k_cross.abs().mean().item())
        self.cross_fro_norm = float(torch.linalg.norm(k_cross).item())

        self.register_buffer("K_old", K_old)
        self.register_buffer("Kin_old_norm", Kin_old / (Kin_old.sum(0, keepdim=True) + 1e-6))
        self.register_buffer("Kout_old_norm", Kout_old / (Kout_old.sum(1, keepdim=True) + 1e-6))

        # Stacked frozen buffers for exact loop-free vectorized GPU evaluation of all M specialists
        self.register_buffer("_emb_cat", torch.cat([sp.emb.detach() for sp in specs], dim=0), persistent=False)  # (2M, P, D)
        self.register_buffer("_W_msg", torch.stack([sp.msg.weight.detach() for sp in specs], dim=0), persistent=False)  # (M, D, D)
        self.register_buffer("_W_ih", torch.stack([sp.cell.weight_ih.detach() for sp in specs], dim=0), persistent=False)  # (M, 3D, 2D)
        self.register_buffer("_b_ih", torch.stack([sp.cell.bias_ih.detach() for sp in specs], dim=0), persistent=False)  # (M, 3D)
        self.register_buffer("_W_hh", torch.stack([sp.cell.weight_hh.detach() for sp in specs], dim=0), persistent=False)  # (M, 3D, D)
        self.register_buffer("_b_hh", torch.stack([sp.cell.bias_hh.detach() for sp in specs], dim=0), persistent=False)  # (M, 3D)
        self.register_buffer("_head_cat", torch.stack([sp.head.detach()[0] for sp in specs], dim=0), persistent=False)  # (M, D, P)
        self.register_buffer("_bias_cat", torch.stack([sp.bias.detach()[0] for sp in specs], dim=0), persistent=False)  # (M, P)
        self.register_buffer("_port_ar", torch.arange(2 * self.M, dtype=torch.long), persistent=False)

    def count_trainable_params(self) -> Dict[str, int]:
        tot = sum(p.numel() for p in self.parameters() if p.requires_grad)
        comp = sum(p.numel() for m in (self.msg_C, self.cell_C) for p in m.parameters()) + self.head_C.numel() + self.bias_C.numel()
        raw_c = tot - comp
        act_c = raw_c - (12 if self.model_name == "Dense-OracleSurgery" else 0)
        return {"trainable_total": int(tot), "compute_C": int(comp), "coupling_active": int(act_c)}

    def c_couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.model_name in ("GeoNet-Sheet-Expand", "GeoNet-Sheet-FixedBox"):
            inv2s2 = 1.0 / (2.0 * self.sigma_c ** 2)
            K_C_old = torch.exp(-sqdist(self.pos_C, self.pos_old) * inv2s2)
            K_CC = torch.exp(-sqdist(self.pos_C, self.pos_C) * inv2s2) * (1.0 - self._eye_c)
            Kout_C = torch.exp(-sqdist(self.qout_C, self.pos_C) * inv2s2)
            return K_C_old, K_CC, Kout_C
        if self.model_name == "LowRank-ReLU-SphereCone-Sheet":
            uc_h = F.normalize(self.U_C, dim=-1, eps=1e-6)
            wo_h = F.normalize(self.W_out_C, dim=-1, eps=1e-6)
            tau_c = torch.tanh(self.raw_tau_C)
            g_c = F.softplus(self.g_C)
            K_C_old = g_c * F.relu(uc_h @ self.U_old_hat.T - tau_c)
            K_CC = g_c * F.relu(uc_h @ uc_h.T - tau_c) * (1.0 - self._eye_c)
            Kout_C = F.softplus(self.g_out_C) * F.relu(wo_h @ uc_h.T - torch.tanh(self.raw_tau_out_C))
            return K_C_old, K_CC, Kout_C
        if self.model_name == "LowRank-ReLU-Bilinear-Sheet":
            K_C_old = F.relu(self.U_C @ self.U_old.T + self.b_K_C)
            K_CC = F.relu(self.U_C @ self.U_C.T + self.b_K_C) * (1.0 - self._eye_c)
            Kout_C = F.relu(self.W_out_C @ self.U_C.T + self.b_out_C)
            return K_C_old, K_CC, Kout_C
        if self.model_name == "LowRank-Sigmoid-Sheet":
            K_C_old = torch.sigmoid(self.U_C @ self.U_old.T + self.b_K_C)
            K_CC = torch.sigmoid(self.U_C @ self.U_C.T + self.b_K_C) * (1.0 - self._eye_c)
            Kout_C = F.softplus(self.W_out_C @ self.U_C.T + self.b_out_C)
            return K_C_old, K_CC, Kout_C
        K_C_old = torch.sigmoid(self.lK_C_old)
        K_CC = torch.sigmoid(self.lK_CC) * (1.0 - self._eye_c)
        Kout_C = F.softplus(self.lKout_C)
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
        port_cat = self._emb_cat[self._port_ar[None, :], inp_all]  # (B, 2M, D)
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
            x_in = torch.cat([m_m, u_m], dim=-1)  # (B, M, 18, 2D)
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


def _get_tbl_AB() -> Tuple[torch.Tensor, torch.Tensor]:
    x, y = make_data_83b("bridge", TASK_SEED)
    tbl_A = torch.zeros(5, 5, dtype=torch.long)
    tbl_B = torch.zeros(5, 5, dtype=torch.long)
    for i in range(len(x)):
        tbl_A[int(x[i, 0]), int(x[i, 1])] = int(y[i, 0])
        tbl_B[int(x[i, 2]), int(x[i, 3])] = int(y[i, 1])
    return tbl_A, tbl_B


def _sample_sheet_inputs(x_sub: torch.Tensor, M: int, gen: torch.Generator) -> torch.Tensor:
    if M == 2:
        return x_sub
    d_in = torch.randint(5, (len(x_sub), 2 * (M - 2)), generator=gen)
    return torch.cat([x_sub, d_in], dim=1)


def _compute_sheet_targets(inp_all: torch.Tensor, M: int, roles: List[str], tbl_A: torch.Tensor, tbl_B: torch.Tensor) -> torch.Tensor:
    tgts = []
    for m_i in range(M):
        t = tbl_A if roles[m_i] == "A" else tbl_B
        tgts.append(t[inp_all[:, 2 * m_i], inp_all[:, 2 * m_i + 1]])
    return torch.stack(tgts, dim=1)


def run_exp93a_one(
    model_name: str,
    M: int,
    gidx: int,
    spec_pools: Dict[str, Dict[Tuple[str, int], nn.Module]],
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"93A_{model_name}_M{M}_g{gidx}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    fam = (
        "geonet" if model_name.startswith("GeoNet-")
        else ("lowrank_relu_bilin" if model_name == "LowRank-ReLU-Bilinear-Sheet"
              else ("lowrank_relu_cone" if model_name == "LowRank-ReLU-SphereCone-Sheet"
                    else ("lowrank" if model_name == "LowRank-Sigmoid-Sheet" else "dense")))
    )
    pool = spec_pools[fam]
    # Pick M distinct trained specialists: S_0 = (A, gidx), S_1 = (B, gidx), rest distinct from pool (20 total!)
    others = [(r, s) for s in range(10) for r in ("A", "B") if not ((r == "A" and s == gidx) or (r == "B" and s == gidx))]
    chosen_keys = [("A", gidx), ("B", gidx)] + others[: M - 2]
    specs = [pool[k] for k in chosen_keys]
    roles = [k[0] for k in chosen_keys]

    x, y = make_data_83b("bridge", TASK_SEED)
    tbl_A, tbl_B = _get_tbl_AB()

    model = SingleSheetV10(model_name, specs, graft_seed=gidx).to(device)
    param_info = model.count_trainable_params()
    y_d = y.to(device)

    with torch.no_grad():
        gen_v = torch.Generator().manual_seed(31000 + 100 * M + gidx)
        inp_val = _sample_sheet_inputs(x, M, gen_v)
        tgt_val = _compute_sheet_targets(inp_val, M, roles, tbl_A, tbl_B).to(device)
        old_val = model.run_old_sheet_nograd(inp_val)
        sp_accs0 = [(old_val["logits_old"][:, m_i].argmax(-1) == tgt_val[:, m_i]).float().mean().item() for m_i in range(M)]
        step0_coex_all = float(np.mean(sp_accs0))
        step0_coex_s01 = float(np.mean(sp_accs0[:2]))

    trainable = [p for p in model.parameters() if p.requires_grad]
    torch.manual_seed(41000 + 100 * M + gidx)
    gen_tr = torch.Generator().manual_seed(51000 + 100 * M + gidx)
    opt = torch.optim.Adam(trainable, lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    is_geo = model_name.startswith("GeoNet-")

    # For fast training on GPU under per-step online distractors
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

    # Evaluate over 5 independent fresh online distractor draws
    draw_accC, draw_coex_all, draw_coex_s01, draw_preds = [], [], [], []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(61000 + 1000 * M + 100 * gidx + dr)
            inp_ev = _sample_sheet_inputs(x, M, gen_ev)
            tgt_ev = _compute_sheet_targets(inp_ev, M, roles, tbl_A, tbl_B).to(device)
            old_ev = model.run_old_sheet_nograd(inp_ev)
            sp_accs = [(old_ev["logits_old"][:, m_i].argmax(-1) == tgt_ev[:, m_i]).float().mean().item() for m_i in range(M)]
            draw_coex_all.append(float(np.mean(sp_accs)))
            draw_coex_s01.append(float(np.mean(sp_accs[:2])))
            pred_c = model.forward_c_from_old(old_ev).argmax(-1)
            draw_preds.append(pred_c.cpu())
            draw_accC.append(float((pred_c == y_d[:, 2]).float().mean().item()))

        dist_inv = 1.0 if M == 2 else pairwise_draw_agreement(draw_preds)
        K_C_old, _, _ = model.c_couplings()
        tgt_share = float(K_C_old[:, :36].sum().item() / max(K_C_old.sum().item(), 1e-12))

        # Grafting IIA (S0, S1) under fresh online distractors
        gen_iia = torch.Generator().manual_seed(71000 + 100 * M + gidx)
        n_pairs = 1500
        base_i = torch.randint(len(x), (n_pairs,), generator=gen_iia)
        src_i = torch.randint(len(x), (n_pairs,), generator=gen_iia)
        d_sh = torch.randint(5, (n_pairs, 2 * (M - 2)), generator=gen_iia) if M > 2 else None
        inp_base = x[base_i] if M == 2 else torch.cat([x[base_i], d_sh], dim=1)
        inp_src = x[src_i] if M == 2 else torch.cat([x[src_i], d_sh], dim=1)
        old_src = model.run_old_sheet_nograd(inp_src)

        ya, yb, yc = y.T
        iia_joints = []
        for role_idx in (0, 1):
            mask_old = torch.zeros(model.N_old, dtype=torch.bool)
            mask_old[18 * role_idx : 18 * (role_idx + 1)] = True
            old_int = model.run_old_sheet_nograd(inp_base, state_mask_old=mask_old, source_states_old=old_src["states_old"])
            pred_s01 = old_int["logits_old"][:, :2].argmax(-1).cpu()
            pred_c = model.forward_c_from_old(old_int).argmax(-1).cpu()
            pred3 = torch.cat([pred_s01, pred_c[:, None]], dim=1)
            want3 = (
                torch.stack([ya[src_i], yb[base_i], (ya[src_i] + yb[base_i]) % 5], dim=1)
                if role_idx == 0
                else torch.stack([ya[base_i], yb[src_i], (ya[base_i] + yb[src_i]) % 5], dim=1)
            )
            inf = want3[:, 2] != yc[base_i]
            iia_joints.append(float((pred3[inf] == want3[inf]).all(1).float().mean().item()))

    rec = {
        "subexp": "93A",
        "model": model_name,
        "M": M,
        "graft_idx": gidx,
        "params": param_info,
        "cross_zero_frac": round(model.cross_zero_frac, 5),
        "cross_mean_abs": round(model.cross_mean_abs, 5),
        "step0_coex_all": round(step0_coex_all, 5),
        "final_coex_all": round(float(np.mean(draw_coex_all)), 5),
        "final_coex_s01": round(float(np.mean(draw_coex_s01)), 5),
        "final_accC": round(float(np.mean(draw_accC)), 5),
        "distractor_invariance": round(dist_inv, 5),
        "target_coupling_share": round(tgt_share, 5),
        "grafting_iia_AB": round(0.5 * (iia_joints[0] + iia_joints[1]), 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model, old_val, old_src
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# 4. Exp 93B & 93C: 2D Cortical Grid Socket-5D + Activity-Dependent Critical Window
# ---------------------------------------------------------------------

@torch.no_grad()
def precompute_25_socket5d_any(spec: nn.Module) -> torch.Tensor:
    u1 = torch.arange(5).repeat_interleave(5)
    u2 = torch.arange(5).repeat(5)
    x2 = torch.stack([u1, u2], dim=1)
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


class CorticalGridBridgeV10(nn.Module):
    """
    Extends CorticalGridBridgeC to include exact-zero-cutoff LowRank-ReLU-Bilinear and
    LowRank-ReLU-SphereCone on the z = 1.0 affine cortical plane!
    """
    def __init__(self, arch: str, grid_pins: torch.Tensor, graft_seed: int):
        super().__init__()
        assert arch in ("geonet", "lowrank_relu_bilin", "lowrank_relu_cone", "lowrank_sigmoid", "dense_surgery")
        self.arch = arch
        self.M = int(grid_pins.shape[0])
        self.N_C = 12
        self.D = 20
        self.T_MP = 6
        self.P = P_MOD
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
        self.register_buffer("ext_coords_hat", F.normalize(grid_pins.detach().clone(), dim=-1, eps=1e-6))

        if arch == "geonet":
            center = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32)
            self.pos_C = nn.Parameter(center + (torch.rand(12, 3) * 2.0 - 1.0) * 0.35)
            self.qout_C = nn.Parameter(center + (torch.rand(1, 3) * 2.0 - 1.0) * 0.35)
        elif arch == "lowrank_relu_bilin":
            # Initialize positive bias so gradients flow immediately at Step 0, learnable negative cut
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_ext = nn.Parameter(torch.tensor(0.2, dtype=torch.float32))
            self.b_cc = nn.Parameter(torch.tensor(0.1, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))
        elif arch == "lowrank_relu_cone":
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5 + torch.tensor([[0.0, 0.0, 0.6]]))
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5 + torch.tensor([[0.0, 0.0, 0.6]]))
            self.raw_tau_ext = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_tau_cc = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
            self.raw_tau_out = nn.Parameter(torch.tensor(-0.2, dtype=torch.float32))
            self.g_ext = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.g_cc = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
            self.g_out = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))
        elif arch == "lowrank_sigmoid":
            self.U_C = nn.Parameter(torch.randn(12, 3) * 0.5)
            self.W_out_C = nn.Parameter(torch.randn(1, 3) * 0.5)
            self.b_ext = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_cc = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
            self.b_out = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        else:
            self.lK_ext = nn.Parameter(torch.randn(12, self.M) * 0.5 - 1.5)
            self.lK_cc = nn.Parameter(torch.randn(12, 12) * 0.5 - 1.5)
            self.lKout_C = nn.Parameter(torch.randn(1, 12) * 0.5 - 1.0)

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
        if self.arch == "lowrank_relu_bilin":
            K_ext = F.relu(self.U_C @ self.ext_coords.T + self.b_ext)
            K_cc = F.relu(self.U_C @ self.U_C.T + self.b_cc) * (1.0 - self._eye12)
            Kout_C = F.relu(self.W_out_C @ self.U_C.T + self.b_out)
            return K_ext, K_cc, Kout_C
        if self.arch == "lowrank_relu_cone":
            uc_h = F.normalize(self.U_C, dim=-1, eps=1e-6)
            wo_h = F.normalize(self.W_out_C, dim=-1, eps=1e-6)
            K_ext = F.softplus(self.g_ext) * F.relu(uc_h @ self.ext_coords_hat.T - torch.tanh(self.raw_tau_ext))
            K_cc = F.softplus(self.g_cc) * F.relu(uc_h @ uc_h.T - torch.tanh(self.raw_tau_cc)) * (1.0 - self._eye12)
            Kout_C = F.softplus(self.g_out) * F.relu(wo_h @ uc_h.T - torch.tanh(self.raw_tau_out))
            return K_ext, K_cc, Kout_C
        if self.arch == "lowrank_sigmoid":
            K_ext = torch.sigmoid(self.U_C @ self.ext_coords.T + self.b_ext)
            K_cc = torch.sigmoid(self.U_C @ self.U_C.T + self.b_cc) * (1.0 - self._eye12)
            Kout_C = F.softplus(self.W_out_C @ self.U_C.T + self.b_out)
            return K_ext, K_cc, Kout_C
        K_ext = torch.sigmoid(self.lK_ext)
        K_cc = torch.sigmoid(self.lK_cc) * (1.0 - self._eye12)
        Kout_C = F.softplus(self.lKout_C)
        return K_ext, K_cc, Kout_C

    def forward_from_pins(self, pin_probs: torch.Tensor) -> torch.Tensor:
        B = pin_probs.shape[0]
        dev = pin_probs.device
        K_ext, K_cc, Kout_C = self.couplings()
        h_C = torch.zeros(B, self.N_C, self.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.D, device=dev)
        for t in range(self.T_MP):
            v_ext = self.socket_proj(pin_probs[:, t])
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext)
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            m = 0.5 * (m_ext + m_cc)
            h_C = self.cell_C(
                torch.cat([m, u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def _assemble_pin_probs_dev(tables: torch.Tensor, x_sub: torch.Tensor, m_A: int, m_B: int, gen: torch.Generator) -> torch.Tensor:
    M = tables.shape[0]
    B = len(x_sub)
    dev = tables.device
    idx_all = torch.randint(25, (B, M), generator=gen).to(dev)
    idx_all[:, m_A] = (5 * x_sub[:, 0] + x_sub[:, 1]).to(dev)
    idx_all[:, m_B] = (5 * x_sub[:, 2] + x_sub[:, 3]).to(dev)
    pin_ids = torch.arange(M, device=dev)[None, :].expand(B, M)
    return tables[pin_ids, idx_all].permute(0, 2, 1, 3).contiguous()


def run_grid_one(
    subexp: str,
    reg_name: str,
    M: int,
    n_train: int,
    arch: str,
    pruning_mode: str,
    gidx: int,
    spec_tables_pool: Dict[str, Dict[Tuple[str, int], torch.Tensor]],
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"{subexp}_{reg_name}_{arch}_{pruning_mode}_g{gidx}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x, y = make_data_83b("bridge", TASK_SEED)
    if n_train == 625:
        tr_idx = torch.arange(len(x), dtype=torch.long)
        ev_idx = tr_idx
    else:
        tr_idx, ev_idx = make_fewshot_latin_split(x, gidx)

    fam = (
        "geonet" if arch == "geonet"
        else ("lowrank_relu_bilin" if arch == "lowrank_relu_bilin"
              else ("lowrank_relu_cone" if arch == "lowrank_relu_cone"
                    else ("lowrank" if arch == "lowrank_sigmoid" else "dense")))
    )
    t_pool = spec_tables_pool[fam]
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
    tables = torch.stack(pin_tables, dim=0).to(device)  # (M, 25, 6, 5)

    model = CorticalGridBridgeV10(arch, grid_pins, graft_seed=gidx).to(device)
    param_info = model.count_trainable_params()
    y_d = y.to(device)

    gen_val = torch.Generator().manual_seed(81000 + 100 * M + gidx)
    pins_val = _assemble_pin_probs_dev(tables, x[ev_idx], m_A, m_B, gen_val)
    with torch.no_grad():
        acc0 = float((model.forward_from_pins(pins_val).argmax(-1) == y_d[ev_idx, 2]).float().mean().item())
    curve = [round(acc0, 5)]
    step_to_95 = 0 if acc0 >= 0.95 else None

    torch.manual_seed(91000 + 100 * M + gidx)
    gen_tr = torch.Generator().manual_seed(95000 + 100 * M + gidx)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    is_geo = (arch == "geonet")

    # Activity-dependent critical-window pruning state
    ema_loss = math.log(5.0)
    first_gate_open_step: Optional[int] = None

    for step in range(1, steps + 1):
        sub_pos = torch.randint(len(tr_idx), (128,), generator=gen_tr)
        sub_i = tr_idx[sub_pos]
        pins_b = _assemble_pin_probs_dev(tables, x[sub_i], m_A, m_B, gen_tr)
        lg = model.forward_from_pins(pins_b)
        ce = F.cross_entropy(lg, y_d[sub_i, 2])
        ema_loss = 0.95 * ema_loss + 0.05 * float(ce.item())

        if pruning_mode == "fixed_step300":
            wire_mult = min(1.0, max(0.0, (step - 1 - steps * 0.2) / (steps * 0.4)))
        elif pruning_mode == "activity_critwin":
            # Strictly task-agnostic activity-dependent gate: opens ONLY as EMA loss drops below 1.20 < ln(5)
            wire_mult = min(1.0, max(0.0, (1.20 - ema_loss) / 0.70))
            if first_gate_open_step is None and wire_mult > 0.05:
                first_gate_open_step = step
        else:
            raise ValueError(pruning_mode)

        K_ext, K_cc, _ = model.couplings()
        loss = ce + 0.03 * wire_mult * (K_ext.sum() + K_cc.sum()) / 12.0
        if is_geo:
            d_c = (sqdist(model.pos_C, model.pos_C) + 1e-9).sqrt()
            loss = loss + (F.relu(model.r_min - d_c).triu(1) ** 2).sum() / 12.0
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sch.step()
        if is_geo:
            with torch.no_grad():
                model.pos_C.clamp_(-model.box, model.box)
                model.qout_C.clamp_(-model.box, model.box)

        if step % 50 == 0:
            with torch.no_grad():
                ac = float((model.forward_from_pins(pins_val).argmax(-1) == y_d[ev_idx, 2]).float().mean().item())
            curve.append(round(ac, 5))
            if step_to_95 is None and ac >= 0.95:
                step_to_95 = step

    # Evaluate across 5 fresh online distractor draws
    draw_accs, draw_preds = [], []
    with torch.no_grad():
        for dr in range(EVAL_DRAWS):
            gen_ev = torch.Generator().manual_seed(97000 + 1000 * M + 100 * gidx + dr)
            pins_ev = _assemble_pin_probs_dev(tables, x[ev_idx], m_A, m_B, gen_ev)
            pred = model.forward_from_pins(pins_ev).argmax(-1)
            draw_preds.append(pred.cpu())
            draw_accs.append(float((pred == y_d[ev_idx, 2]).float().mean().item()))
        dist_inv = pairwise_draw_agreement(draw_preds)
        K_ext, _, _ = model.couplings()
        tgt_share = float((K_ext[:, m_A].sum() + K_ext[:, m_B].sum()).item() / max(K_ext.sum().item(), 1e-12))
        ext_zero_frac = float((K_ext == 0.0).float().mean().item())

    is_interior_pair = (M == 16 and gidx in (0, 1, 2)) or (M == 9)
    is_inner_ring = (M == 16 and gidx in (0, 1, 2, 3))

    rec = {
        "subexp": subexp,
        "regime": reg_name,
        "M": M,
        "n_train": n_train,
        "arch": arch,
        "pruning_mode": pruning_mode,
        "graft_idx": gidx,
        "target_pair": [m_A, m_B],
        "is_interior_pair": bool(is_interior_pair),
        "is_inner_ring": bool(is_inner_ring),
        "params": param_info,
        "final_accC": round(float(np.mean(draw_accs)), 5),
        "distractor_invariance": round(dist_inv, 5),
        "target_coupling_share": round(tgt_share, 5),
        "ext_zero_frac": round(ext_zero_frac, 5),
        "curve_auc": round(float(np.mean(curve)), 5),
        "step_to_95": step_to_95,
        "reached_95": bool(step_to_95 is not None),
        "first_gate_open_step": first_gate_open_step,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    del model, tables, pins_val
    fsync_write_json(cache, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cpu")
    args = ap.parse_args()

    t_all = time.perf_counter()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    m_list = [2, 6, 16] if args.smoke else [2, 4, 6, 8, 12, 16]
    spec_steps = 1200 if args.smoke else 2500
    train_steps = 300 if args.smoke else 1500
    rank_sweep_seeds = [0, 1] if args.smoke else list(range(5))

    print(f"=== Exp 93 LowRank-ReLU, M=2..16 Sheet & Critical Window (smoke={args.smoke}, device={device}) ===", flush=True)

    # -----------------------------------------------------------------
    # Step 0: Prepare Native Gate-3 Fair Specialist Pools (20 per family -> acc == 1.000)
    # -----------------------------------------------------------------
    spec_pools: Dict[str, Dict[Tuple[str, int], nn.Module]] = {}
    spec_tables_pool: Dict[str, Dict[Tuple[str, int], torch.Tensor]] = {}
    x_full, y_full = make_data_83b("bridge", TASK_SEED)

    for fam in ("geonet", "lowrank", "dense", "lowrank_relu_bilin", "lowrank_relu_cone"):
        spec_pools[fam] = {}
        spec_tables_pool[fam] = {}
        accs = []
        for gidx in range(10):
            for role in ("A", "B"):
                sp = load_any_specialist(fam, role, gidx, rank=3, steps=spec_steps, device=device)
                spec_pools[fam][(role, gidx)] = sp
                x2 = x_full[:, 0:2] if role == "A" else x_full[:, 2:4]
                y1 = y_full[:, 0] if role == "A" else y_full[:, 1]
                with torch.no_grad():
                    a = float((sp(x2).argmax(-1)[:, 0] == y1).float().mean().item())
                assert a >= 0.999, f"Gate 3 specialist failed: {fam} {role} g{gidx} acc={a}"
                accs.append(a)
                spec_tables_pool[fam][(role, gidx)] = precompute_25_socket5d_any(sp)
        print(f"  Gate 3 Specialist Pool [{fam:18s}]: 20/20 verified, mean acc = {np.mean(accs):.4f}", flush=True)

    # -----------------------------------------------------------------
    # Exp 93A: Unmasked Single-Sheet Continual Scaling M = 2 -> 16
    # -----------------------------------------------------------------
    res_93a: Dict[str, Dict[str, List[Dict[str, Any]]]] = {f"M{M}": {mn: [] for mn in SHEET_MODELS} for M in m_list}
    for M in m_list:
        for mn in SHEET_MODELS:
            for gidx in seeds:
                rec = run_exp93a_one(mn, M, gidx, spec_pools, steps=train_steps, device=device)
                res_93a[f"M{M}"][mn].append(rec)
        print(
            f"  [93A M={M:2d}] Coex: GeoExp={np.mean([r['final_coex_all'] for r in res_93a[f'M{M}']['GeoNet-Sheet-Expand']]):.3f} | "
            f"GeoBox={np.mean([r['final_coex_all'] for r in res_93a[f'M{M}']['GeoNet-Sheet-FixedBox']]):.3f} | "
            f"ReLU-Bilin={np.mean([r['final_coex_all'] for r in res_93a[f'M{M}']['LowRank-ReLU-Bilinear-Sheet']]):.3f} | "
            f"ReLU-Cone={np.mean([r['final_coex_all'] for r in res_93a[f'M{M}']['LowRank-ReLU-SphereCone-Sheet']]):.3f} | "
            f"Sigmoid={np.mean([r['final_coex_all'] for r in res_93a[f'M{M}']['LowRank-Sigmoid-Sheet']]):.3f}",
            flush=True,
        )

    # Rank-Sweep Auxiliary Diagnostic at M=16 for LowRank-ReLU-SphereCone (r in {3, 6, 12, 16})
    rank_diag: Dict[str, Any] = {}
    tbl_A, tbl_B = _get_tbl_AB()
    for r_val in (3, 6, 12, 16):
        r_pool: Dict[Tuple[str, int], nn.Module] = {}
        for gidx in range(10):
            for role in ("A", "B"):
                if r_val == 3:
                    r_pool[(role, gidx)] = spec_pools["lowrank_relu_cone"][(role, gidx)]
                else:
                    r_pool[(role, gidx)] = get_or_train_relu_specialist("lowrank_relu_cone", role, gidx, rank=r_val, steps=spec_steps, device=device)
        coex_list, zero_list = [], []
        for gidx in rank_sweep_seeds:
            others = [(r, s) for s in range(10) for r in ("A", "B") if not ((r == "A" and s == gidx) or (r == "B" and s == gidx))]
            chosen = [("A", gidx), ("B", gidx)] + others[:14]
            specs_r = [r_pool[k] for k in chosen]
            roles_r = [k[0] for k in chosen]
            sh = SingleSheetV10("LowRank-ReLU-SphereCone-Sheet", specs_r, graft_seed=gidx).to(device)
            with torch.no_grad():
                gen_ev = torch.Generator().manual_seed(77000 + 100 * r_val + gidx)
                inp_ev = _sample_sheet_inputs(x_full, 16, gen_ev)
                tgt_ev = _compute_sheet_targets(inp_ev, 16, roles_r, tbl_A, tbl_B).to(device)
                old_ev = sh.run_old_sheet_nograd(inp_ev)
                accs_m = [(old_ev["logits_old"][:, m_i].argmax(-1) == tgt_ev[:, m_i]).float().mean().item() for m_i in range(16)]
            coex_list.append(float(np.mean(accs_m)))
            zero_list.append(float(sh.cross_zero_frac))
            del sh
        rank_diag[f"r{r_val}"] = {
            "rank": r_val,
            "bridge_coupling_params": int(13 * r_val + 4),
            "M16_unmasked_coex": mean_sd(coex_list),
            "cross_zero_frac": mean_sd(zero_list),
        }
        print(f"  [93A Rank-Sweep M=16 SphereCone r={r_val:2d}] coex={rank_diag[f'r{r_val}']['M16_unmasked_coex']['mean']:.3f}, zero_frac={rank_diag[f'r{r_val}']['cross_zero_frac']['mean']:.3f}", flush=True)

    # -----------------------------------------------------------------
    # Exp 93B: 2D Cortical Grid z=1.0 Socket-5D FewShot-125 vs LowRank-ReLU
    # -----------------------------------------------------------------
    b_arches = ("geonet", "lowrank_relu_bilin", "lowrank_relu_cone", "lowrank_sigmoid", "dense_surgery")
    b_regimes = (("M9_FewShot125", 9, 125), ("M16_FewShot125", 16, 125))
    res_93b: Dict[str, Dict[str, List[Dict[str, Any]]]] = {rn: {a: [] for a in b_arches} for rn, _, _ in b_regimes}
    for rn, M, ntr in b_regimes:
        for arch in b_arches:
            for gidx in seeds:
                rec = run_grid_one("93B", rn, M, ntr, arch, "fixed_step300", gidx, spec_tables_pool, steps=train_steps, device=device)
                res_93b[rn][arch].append(rec)
        print(
            f"  [93B {rn}] accC: Geo={np.mean([r['final_accC'] for r in res_93b[rn]['geonet']]):.3f} | "
            f"ReLU-Bilin={np.mean([r['final_accC'] for r in res_93b[rn]['lowrank_relu_bilin']]):.3f} | "
            f"ReLU-Cone={np.mean([r['final_accC'] for r in res_93b[rn]['lowrank_relu_cone']]):.3f} | "
            f"Sigmoid={np.mean([r['final_accC'] for r in res_93b[rn]['lowrank_sigmoid']]):.3f} | "
            f"Dense={np.mean([r['final_accC'] for r in res_93b[rn]['dense_surgery']]):.3f}",
            flush=True,
        )

    # -----------------------------------------------------------------
    # Exp 93C: Activity-Dependent Critical-Window Pruning on M16_Full625
    # -----------------------------------------------------------------
    c_arches = ("geonet", "lowrank_relu_bilin", "lowrank_relu_cone", "dense_surgery")
    res_93c: Dict[str, Dict[str, List[Dict[str, Any]]]] = {pm: {a: [] for a in c_arches} for pm in ("fixed_step300", "activity_critwin")}
    for pm in ("fixed_step300", "activity_critwin"):
        for arch in c_arches:
            for gidx in seeds:
                rec = run_grid_one("93C", "M16_Full625", 16, 625, arch, pm, gidx, spec_tables_pool, steps=train_steps, device=device)
                res_93c[pm][arch].append(rec)
        print(
            f"  [93C M16_Full625 {pm:16s}] accC: "
            + " | ".join(f"{a}={np.mean([r['final_accC'] for r in res_93c[pm][a]]):.3f}" for a in c_arches),
            flush=True,
        )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    # -----------------------------------------------------------------
    # Summaries & Wilcoxon Tests
    # -----------------------------------------------------------------
    summ_93a: Dict[str, Any] = {}
    for M in m_list:
        mk = f"M{M}"
        by_m = {}
        for mn in SHEET_MODELS:
            arr = res_93a[mk][mn]
            by_m[mn] = {
                "params": arr[0]["params"],
                "cross_zero_frac": mean_sd([r["cross_zero_frac"] for r in arr]),
                "final_coex_all": mean_sd([r["final_coex_all"] for r in arr]),
                "final_accC": mean_sd([r["final_accC"] for r in arr]),
                "distractor_invariance": mean_sd([r["distractor_invariance"] for r in arr]),
                "grafting_iia_AB": mean_sd([r["grafting_iia_AB"] for r in arr]),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in arr]),
            }
        wilc_m = {}
        for opp in ("GeoNet-Sheet-FixedBox", "LowRank-ReLU-Bilinear-Sheet", "LowRank-ReLU-SphereCone-Sheet", "LowRank-Sigmoid-Sheet", "Dense-OracleSurgery"):
            wilc_m[f"GeoExp_vs_{opp}"] = {
                "final_coex_all": paired_wilcoxon([r["final_coex_all"] for r in res_93a[mk]["GeoNet-Sheet-Expand"]], [r["final_coex_all"] for r in res_93a[mk][opp]]),
                "final_accC": paired_wilcoxon([r["final_accC"] for r in res_93a[mk]["GeoNet-Sheet-Expand"]], [r["final_accC"] for r in res_93a[mk][opp]]),
                "grafting_iia_AB": paired_wilcoxon([r["grafting_iia_AB"] for r in res_93a[mk]["GeoNet-Sheet-Expand"]], [r["grafting_iia_AB"] for r in res_93a[mk][opp]]),
            }
        summ_93a[mk] = {"summaries": by_m, "wilcoxon": wilc_m}

    # Multi-bridge cumulative coupling parameters at M=16 for B = 1..8 bridges
    cum_bridge_params_M16 = {
        "bridges": list(range(1, 9)),
        "GeoNet_O1": [39 * b for b in range(1, 9)],
        "LowRank_ReLU_Bilin": [41 * b for b in range(1, 9)],
        "LowRank_ReLU_Cone_r3": [43 * b for b in range(1, 9)],
        "Dense_OracleSurgery_OM": [(12 * 18 * 16 + 132 + 12) * b for b in range(1, 9)],
    }

    summ_93b: Dict[str, Any] = {}
    for rn, _, _ in b_regimes:
        by_a = {}
        for a in b_arches:
            arr = res_93b[rn][a]
            int_arr = [r for r in arr if r["is_interior_pair"]]
            out_arr = [r for r in arr if not r["is_interior_pair"]]
            by_a[a] = {
                "params": arr[0]["params"],
                "final_accC": mean_sd([r["final_accC"] for r in arr]),
                "n_ge_95": int(sum(1 for r in arr if r["final_accC"] >= 0.95)),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in arr]),
                "ext_zero_frac": mean_sd([r["ext_zero_frac"] for r in arr]),
                "curve_auc": mean_sd([r["curve_auc"] for r in arr]),
                "interior_pair_accC": mean_sd([r["final_accC"] for r in int_arr]),
                "outer_pair_accC": mean_sd([r["final_accC"] for r in out_arr]) if out_arr else None,
            }
        wilc_b = {}
        for opp in ("lowrank_relu_bilin", "lowrank_relu_cone", "lowrank_sigmoid", "dense_surgery"):
            wilc_b[f"geonet_vs_{opp}"] = {
                "final_accC": paired_wilcoxon([r["final_accC"] for r in res_93b[rn]["geonet"]], [r["final_accC"] for r in res_93b[rn][opp]]),
                "target_coupling_share": paired_wilcoxon([r["target_coupling_share"] for r in res_93b[rn]["geonet"]], [r["target_coupling_share"] for r in res_93b[rn][opp]]),
                "curve_auc": paired_wilcoxon([r["curve_auc"] for r in res_93b[rn]["geonet"]], [r["curve_auc"] for r in res_93b[rn][opp]]),
            }
        summ_93b[rn] = {"summaries": by_a, "wilcoxon": wilc_b}

    summ_93c: Dict[str, Any] = {"by_pruning_mode": {}, "wilcoxon_activity_vs_fixed": {}}
    for pm in ("fixed_step300", "activity_critwin"):
        summ_93c["by_pruning_mode"][pm] = {}
        for a in c_arches:
            arr = res_93c[pm][a]
            inner = [r for r in arr if r["is_inner_ring"]]
            outer = [r for r in arr if not r["is_inner_ring"]]
            summ_93c["by_pruning_mode"][pm][a] = {
                "all_accC": mean_sd([r["final_accC"] for r in arr]),
                "n_ge_95": int(sum(1 for r in arr if r["final_accC"] >= 0.95)),
                "inner_ring_accC": mean_sd([r["final_accC"] for r in inner]),
                "inner_n_ge_95": int(sum(1 for r in inner if r["final_accC"] >= 0.95)),
                "outer_ring_accC": mean_sd([r["final_accC"] for r in outer]),
                "outer_n_ge_95": int(sum(1 for r in outer if r["final_accC"] >= 0.95)),
                "target_coupling_share": mean_sd([r["target_coupling_share"] for r in arr]),
                "curve_auc": mean_sd([r["curve_auc"] for r in arr]),
            }
    for a in c_arches:
        summ_93c["wilcoxon_activity_vs_fixed"][a] = {
            "all_accC": paired_wilcoxon([r["final_accC"] for r in res_93c["activity_critwin"][a]], [r["final_accC"] for r in res_93c["fixed_step300"][a]]),
            "target_coupling_share": paired_wilcoxon([r["target_coupling_share"] for r in res_93c["activity_critwin"][a]], [r["target_coupling_share"] for r in res_93c["fixed_step300"][a]]),
        }

    payload = {
        "metadata": {
            "experiment": "Exp 93: LowRank-ReLU Fair Showdown, M=2..16 Single-Sheet Continual Scaling & Activity-Dependent Critical-Window Pruning",
            "smoke": bool(args.smoke),
            "device": str(device),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "exp93a_continual_sheet": summ_93a,
        "exp93a_rank_sweep_M16": rank_diag,
        "exp93a_cumulative_bridge_params_M16": cum_bridge_params_M16,
        "exp93b_cortical_grid_relu": summ_93b,
        "exp93c_critical_window_pruning": summ_93c,
        "per_run_93a": res_93a,
        "per_run_93b": res_93b,
        "per_run_93c": res_93c,
    }
    assert_no_nonfinite(payload)
    out_path = SUITE_DIR / ("exp93_smoke.json" if args.smoke else "exp93_relu_lowrank_continual_and_critical_window.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
