"""
Extended Distance-Only GeoNet Architectures for Part XIX (Experiments 83 & 84):
  1. Exp 83A: GeoNet3Way (N=48, D=20, T_MP=5, 6 input ports, 3 output ports)
     + generalized 3-way Triple Dissociation Index (DDI_3) via pure-position k-means (k=3)
  2. Exp 83B: GeoNetBridge (N=48, D=20, T_MP=6, 4 input ports, 3 output ports)
     + hierarchical confluence y_C = (y_A + y_B) % 5 over nonlinear tables T_A, T_B
     + spatial betweenness (detour ratio, midpoint distance ratio, symmetry, bridge score)
     + pure-3D-coordinate Directed Pathway Lesion (Voronoi & k-means DBDS)
  3. Exp 84: DynamicGeoNetSuite (M1_PureGeometric_Switch, M2_Dual_Mobile_GeoNet, M3_Static_GeoNet_Control)
     + parameter-matched (~5,170 +/- 1.0%), strictly distance-only Gaussian K(t) + single shared GRUCell
     + ZERO content-based attention (q^T k) anywhere
     + 3D Trajectory Counterfactual Patching (Trajectory Swap, Freeze P(0), Norm-Matched Random Drift)
"""
import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

P_MOD: int = 5
SIGMA_DEF: float = 0.6
R_MIN_DEF: float = 0.35
BOX_DEF: float = 1.5


def sqdist(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Pairwise squared Euclidean distance. Supports (N,3),(M,3) or (B,N,3),(B,M,3)."""
    if a.dim() == 2 and b.dim() == 2:
        return ((a[:, None, :] - b[None, :, :]) ** 2).sum(-1)
    if a.dim() == 3 and b.dim() == 3:
        return ((a[:, :, None, :] - b[:, None, :, :]) ** 2).sum(-1)
    raise ValueError(f"Unsupported shapes for sqdist: {a.shape}, {b.shape}")


def make_balanced_nonlinear_table(p: int, seed: int) -> torch.Tensor:
    """Deterministic balanced random lookup table Z_p x Z_p -> Z_p (exact p occurrences per class)."""
    g = torch.Generator().manual_seed(int(seed))
    balanced = torch.arange(p * p, dtype=torch.long) % p
    return balanced[torch.randperm(p * p, generator=g)].view(p, p)


def kmeans_nd(X: torch.Tensor, k: int, n_init: int = 25, max_iter: int = 60) -> torch.Tensor:
    """Deterministic pure-coordinate k-means clustering (zero task/weight info)."""
    X = X.detach().cpu().float()
    n = X.shape[0]
    best_inertia: Optional[float] = None
    best_z: Optional[torch.Tensor] = None
    for s in range(n_init):
        g = torch.Generator().manual_seed(s)
        perm = torch.randperm(n, generator=g)
        c = X[perm[:k]].clone()
        z = torch.zeros(n, dtype=torch.long)
        for _ in range(max_iter):
            z_new = torch.cdist(X, c).argmin(1)
            if torch.equal(z_new, z):
                break
            z = z_new
            for j in range(k):
                mask = (z == j)
                if mask.any():
                    c[j] = X[mask].mean(0)
                else:
                    # Re-seed empty cluster deterministically to farthest point from current centers
                    dmin = torch.cdist(X, c).min(1).values
                    c[j] = X[dmin.argmax()]
        inertia = float(((X - c[z]) ** 2).sum().item())
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_z = z.clone()
    assert best_z is not None
    return best_z


# =====================================================================
# Experiment 83A: GeoNet3Way (3 independent tasks, k=3 Triple Dissociation)
# =====================================================================

def make_data_83a(cond: str, seed: int, eval_size: int = 1250) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns (x_all, y_all, x_eval_sub, y_eval_sub) for 83A (6 inputs in Z_5, 3 outputs in Z_5).
    Full space has 5^6 = 15,625 tuples. `x_eval_sub` is a fixed balanced 1,250-sample subset
    (exact 50 samples per (a1,a2), exact 50 per (b1,b2), exact 50 per (c1,c2) -> 20% exact chance).
    """
    x_all = torch.cartesian_prod(*[torch.arange(P_MOD, dtype=torch.long)] * 6)  # (15625, 6)
    a1, a2, b1, b2, c1, c2 = x_all.T
    if cond == "shared3":
        ya = (a1 + a2) % P_MOD
        yb = (a1 - a2) % P_MOD
        yc = (a1 + 2 * a2) % P_MOD
    elif cond in ("indep3", "frozen3"):
        ya = (a1 + a2) % P_MOD
        yb = (b1 - b2) % P_MOD
        yc = (c1 + 2 * c2) % P_MOD
    else:
        raise ValueError(f"Unknown 83A cond: {cond}")
    y_all = torch.stack([ya, yb, yc], dim=1)

    # Balanced deterministic subset for fast 500-permutation DDI_3 evaluation
    g = torch.Generator().manual_seed(7000 + int(seed))
    # Build exact 50x25 = 1250 balanced combinations across all three pairs
    n_rep = max(1, eval_size // (P_MOD * P_MOD))
    pairs = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD))  # (25, 2)
    pa = pairs.repeat(n_rep, 1)[torch.randperm(25 * n_rep, generator=g)]
    pb = pairs.repeat(n_rep, 1)[torch.randperm(25 * n_rep, generator=g)]
    pc = pairs.repeat(n_rep, 1)[torch.randperm(25 * n_rep, generator=g)]
    x_sub = torch.cat([pa, pb, pc], dim=1).long()
    sa1, sa2, sb1, sb2, sc1, sc2 = x_sub.T
    if cond == "shared3":
        y_sub = torch.stack([(sa1 + sa2) % P_MOD, (sa1 - sa2) % P_MOD, (sa1 + 2 * sa2) % P_MOD], dim=1)
    else:
        y_sub = torch.stack([(sa1 + sa2) % P_MOD, (sb1 - sb2) % P_MOD, (sc1 + 2 * sc2) % P_MOD], dim=1)
    return x_all, y_all, x_sub, y_sub


class GeoNetMultiPort(nn.Module):
    """
    Exact distance-only Gaussian GeoNet generalized to arbitrary (N, D, T_MP, n_in, n_out).
    Strictly ONE shared GRUCell across all N elements, ZERO content attention (q^T k).
    """
    coupling_mode: str = "distance_gaussian_only"

    def __init__(
        self,
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 5,
        n_in: int = 6,
        n_out: int = 3,
        p_mod: int = P_MOD,
        sigma: float = SIGMA_DEF,
        r_min: float = R_MIN_DEF,
        box: float = BOX_DEF,
        frozen_geometry: bool = False,
    ):
        super().__init__()
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)

        self.pos = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.2)
        self.qin = nn.Parameter((torch.rand(self.n_in, 3) * 2.0 - 1.0) * 1.2)
        self.qout = nn.Parameter((torch.rand(self.n_out, 3) * 2.0 - 1.0) * 1.2)
        if frozen_geometry:
            for q in (self.pos, self.qin, self.qout):
                q.requires_grad_(False)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
        k_ee = torch.exp(-sqdist(self.pos, self.pos) * inv_2s2) * (1.0 - self._eye)
        k_in = torch.exp(-sqdist(self.pos, self.qin) * inv_2s2)
        k_out = torch.exp(-sqdist(self.qout, self.pos) * inv_2s2)
        return k_ee, k_in, k_out

    def forward(self, x: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x.shape[0]
        a = torch.ones(self.N, device=x.device, dtype=torch.float32) if alive is None else alive.to(x.device).float()
        K, Kin, Kout = self.couplings()
        K = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_in)], dim=1)  # (B, n_in, D)
        in_scale = float(self.n_in)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * in_scale
        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias  # (B, n_out, P)


@torch.no_grad()
def eval_acc_multi(net: nn.Module, x: torch.Tensor, y: torch.Tensor, alive: Optional[torch.Tensor] = None, chunk: int = 2048) -> torch.Tensor:
    preds = []
    for i in range(0, x.shape[0], chunk):
        lg = net(x[i : i + chunk], alive=alive)
        preds.append(lg.argmax(-1))
    pred = torch.cat(preds, dim=0)
    return (pred == y).float().mean(0)


@torch.no_grad()
def eval_ce_multi(net: nn.Module, x: torch.Tensor, y: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
    lg = net(x, alive=alive)
    return torch.stack([F.cross_entropy(lg[:, t], y[:, t]) for t in range(y.shape[1])])


def compute_ddi3(
    net: GeoNetMultiPort,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    base_acc: torch.Tensor,
) -> Tuple[float, Tuple[int, int, int], List[List[float]]]:
    """
    Generalized 3-way Triple Dissociation Index:
      DDI_3 = max_{pi in S_3} (1/3) sum_{k=0}^2 (Delta_{S_k}(task_{pi(k)}) - 0.5 * sum_{m != pi(k)} Delta_{S_k}(task_m))
    """
    drops: List[torch.Tensor] = []
    for k in range(3):
        alive_k = (z.to(x.device) != k).float()
        drops.append(base_acc - eval_acc_multi(net, x, y, alive=alive_k))
    best_val = -1e9
    best_perm = (0, 1, 2)
    for perm in itertools.permutations((0, 1, 2)):
        s = 0.0
        for k in range(3):
            t_on = perm[k]
            t_off = [m for m in (0, 1, 2) if m != t_on]
            s += float(drops[k][t_on].item()) - 0.5 * (float(drops[k][t_off[0]].item()) + float(drops[k][t_off[1]].item()))
        val = s / 3.0
        if val > best_val:
            best_val = val
            best_perm = perm
    return float(best_val), best_perm, [[float(v) for v in d.tolist()] for d in drops]


# =====================================================================
# Experiment 83B: Hierarchical Confluence Bridge Circuit
# =====================================================================

def make_data_83b(cond: str, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Full 5^4 = 625 exact dataset for 83B:
      y_A = T_A[a1, a2], y_B = T_B[b1, b2] (seed-fixed balanced random nonlinear tables)
      - bridge / frozen_bridge: y_C = (y_A + y_B) % 5  (true hierarchical confluence!)
      - unbridged_ctrl:         y_C = T_C[a1, a2]      (depends ONLY on A-side inputs!)
    """
    x = torch.cartesian_prod(*[torch.arange(P_MOD, dtype=torch.long)] * 4)
    a1, a2, b1, b2 = x.T
    ta = make_balanced_nonlinear_table(P_MOD, 3000 + int(seed))
    tb = make_balanced_nonlinear_table(P_MOD, 4000 + int(seed))
    tc = make_balanced_nonlinear_table(P_MOD, 5000 + int(seed))
    ya = ta[a1, a2]
    yb = tb[b1, b2]
    if cond in ("bridge", "frozen_bridge"):
        yc = (ya + yb) % P_MOD
    elif cond == "unbridged_ctrl":
        yc = tc[a1, a2]
    else:
        raise ValueError(f"Unknown 83B cond: {cond}")
    return x, torch.stack([ya, yb, yc], dim=1)


def compute_betweenness_metrics(qa: np.ndarray, qb: np.ndarray, qc: np.ndarray) -> Dict[str, float]:
    """
    Computes spatial betweenness metrics for triangle (A, B, C):
      - detour_ratio = (||C - A|| + ||C - B||) / ||A - B||   (>= 1.0; 1.0 on segment [A,B])
      - midpoint_dist_ratio = ||C - (A+B)/2|| / (0.5 * ||A - B||)  (0.0 at midpoint; 1.0 at endpoint A or B!)
      - symmetry_index = 1 - |dCA - dCB| / (dCA + dCB)  (1.0 equidistant; 0.0 clinging to endpoint)
      - bridge_betweenness_score = symmetry_index / detour_ratio  (1.0 ONLY at true centered midpoint bridge!)
    """
    d_ab = float(np.linalg.norm(qa - qb))
    d_ca = float(np.linalg.norm(qc - qa))
    d_cb = float(np.linalg.norm(qc - qb))
    mid = 0.5 * (qa + qb)
    d_mid = float(np.linalg.norm(qc - mid))

    detour = (d_ca + d_cb) / max(1e-6, d_ab)
    mid_ratio = d_mid / max(1e-6, 0.5 * d_ab)
    sym = 1.0 - abs(d_ca - d_cb) / max(1e-6, d_ca + d_cb)
    bridge_score = sym / max(1.0, detour)
    return {
        "d_ab": round(d_ab, 5),
        "d_ca": round(d_ca, 5),
        "d_cb": round(d_cb, 5),
        "detour_ratio": round(detour, 5),
        "midpoint_dist_ratio": round(mid_ratio, 5),
        "symmetry_index": round(sym, 5),
        "bridge_betweenness_score": round(bridge_score, 5),
    }


def compute_directed_bridge_lesion(
    net: GeoNetMultiPort,
    x: torch.Tensor,
    y: torch.Tensor,
    base_acc: torch.Tensor,
    region_labels: torch.Tensor,
) -> Dict[str, Any]:
    """
    Evaluates directed pathway lesion for 3 geometric regions (0=A-region, 1=B-region, 2=C-bridge):
      - Region 0 (A-island) lesion: expected to collapse A and C, leave B intact
      - Region 1 (B-island) lesion: expected to collapse B and C, leave A intact
      - Region 2 (C-bridge) lesion: expected to collapse ONLY C, leave A and B intact!
    """
    drops: Dict[str, List[float]] = {}
    counts: Dict[str, int] = {}
    for idx, name in enumerate(("A", "B", "C")):
        mask = (region_labels == idx)
        counts[name] = int(mask.sum().item())
        alive = (~mask).to(x.device).float()
        d = base_acc - eval_acc_multi(net, x, y, alive=alive)
        drops[name] = [round(float(v), 5) for v in d.tolist()]

    dA = drops["A"]
    dB = drops["B"]
    dC = drops["C"]
    a_pathway = 0.5 * (dA[0] + dA[2]) - dA[1]
    b_pathway = 0.5 * (dB[1] + dB[2]) - dB[0]
    c_bridge_sel = dC[2] - 0.5 * (dC[0] + dC[1])
    dbds = (a_pathway + b_pathway + c_bridge_sel) / 3.0
    return {
        "counts": counts,
        "drops": drops,
        "a_pathway_score": round(float(a_pathway), 5),
        "b_pathway_score": round(float(b_pathway), 5),
        "c_bridge_selectivity": round(float(c_bridge_sel), 5),
        "dbds": round(float(dbds), 5),
    }


# =====================================================================
# Experiment 84: Inference-Time Dynamic Morphing White-Box Switchboard
# =====================================================================

EXP84_TARGET_PARAMS: int = 5220


def make_data_84(seed: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exact 1,250-sample context-switching switchboard:
      inputs: x_data = (a1, a2, b1, b2) in Z_5^4, context c in {0, 1}
      y_orig: T_A[a1, a2] if c == 0 else T_B[b1, b2]
      y_opp:  T_B[b1, b2] if c == 0 else T_A[a1, a2]  (exact target for Trajectory Swap!)
    """
    x_base = torch.cartesian_prod(*[torch.arange(P_MOD, dtype=torch.long)] * 4)  # (625, 4)
    ta = make_balanced_nonlinear_table(P_MOD, 8400 + int(seed))
    tb = make_balanced_nonlinear_table(P_MOD, 8500 + int(seed))
    ya = ta[x_base[:, 0], x_base[:, 1]]
    yb = tb[x_base[:, 2], x_base[:, 3]]

    x_all = torch.cat([x_base, x_base], dim=0)  # (1250, 4)
    c_all = torch.cat([torch.zeros(len(x_base), dtype=torch.long), torch.ones(len(x_base), dtype=torch.long)], dim=0)
    y_orig = torch.cat([ya, yb], dim=0)
    y_opp = torch.cat([yb, ya], dim=0)
    return x_all, c_all, y_orig, y_opp


class DynamicGeoNetSwitch(nn.Module):
    """
    Parameter-matched (~5,170 +/- 1.0%) distance-only Gaussian GeoNet switchboard with 3 clean modes:
      - M1_PureGeometric_Switch: context c drives ONLY shared 3D velocity field v_net(p_i(t), c, t);
                                 c NEVER enters emb, u, msg, GRUCell, or head!
      - M2_Dual_Mobile_GeoNet:   context c drives BOTH v_net AND a 5th input port into GRUCell.
      - M3_Static_GeoNet_Control: strictly static 3D coordinates at inference (Delta p == 0);
                                  context c enters via 5th input port; D=21 matches param budget.

    Soft-capped distance normalization Kin / (Kin.sum(dim=N) + 1.0) ensures physically disconnected
    ports truly attenuate to ~0 when mobile relays move away, while docked ports transmit cleanly.
    """
    coupling_mode: str = "distance_gaussian_only"

    def __init__(
        self,
        mode: str,
        n_elem: int = 32,
        t_mp: int = 6,
        p_mod: int = P_MOD,
        sigma: float = SIGMA_DEF,
        r_min: float = R_MIN_DEF,
        box: float = BOX_DEF,
        step_scale: float = 0.65,
    ):
        super().__init__()
        if mode not in ("M1_PureGeometric_Switch", "M2_Dual_Mobile_GeoNet", "M3_Static_GeoNet_Control"):
            raise ValueError(f"Unknown mode: {mode}")
        self.mode = mode
        self.N = int(n_elem)
        self.T_MP = int(t_mp)
        self.P = int(p_mod)
        self.sigma = float(sigma)
        self.r_min = float(r_min)
        self.box = float(box)
        self.step_scale = float(step_scale)

        self.use_motion = mode in ("M1_PureGeometric_Switch", "M2_Dual_Mobile_GeoNet")
        self.use_ctx_port = mode in ("M2_Dual_Mobile_GeoNet", "M3_Static_GeoNet_Control")

        # Parameter-matched hidden widths (all within +/-0.1% of 5,220 params!)
        if mode == "M1_PureGeometric_Switch":
            self.D = 20
            h_v = 48
        elif mode == "M2_Dual_Mobile_GeoNet":
            self.D = 20
            h_v = 44
        else:  # M3_Static_GeoNet_Control (slightly wider D=21 -> zero handicap!)
            self.D = 21
            h_v = 0

        self.pos0 = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.1)
        self.qin_data = nn.Parameter((torch.rand(4, 3) * 2.0 - 1.0) * 1.2)
        if self.use_ctx_port:
            self.qin_ctx = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * 1.2)
            self.emb_ctx = nn.Parameter(torch.randn(2, self.D) * 0.5)
        else:
            self.qin_ctx = None
            self.emb_ctx = None

        self.qout = nn.Parameter((torch.rand(1, 3) * 2.0 - 1.0) * 1.2)
        self.emb_data = nn.Parameter(torch.randn(4, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.P))

        if self.use_motion:
            # Shared physical velocity field over 3D coordinates (no per-element weights!)
            # Input: [x, y, z, c_onehot(2), t_norm(1)] -> dim 6 -> h_v -> 3
            self.v_net = nn.Sequential(
                nn.Linear(6, h_v),
                nn.Tanh(),
                nn.Linear(h_v, 3),
            )
            # Mild initial velocity scale for smooth early optimization
            nn.init.uniform_(self.v_net[2].weight, -0.15, 0.15)
            nn.init.zeros_(self.v_net[2].bias)
        else:
            self.v_net = None

        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def compute_context_trajectories(self) -> torch.Tensor:
        """
        Computes exact deterministic 3D coordinate trajectories for both contexts c in {0, 1}.
        Returns tensor of shape (2, T_MP, N, 3) clamped to [-box, box].
        """
        device = self.pos0.device
        if not self.use_motion or self.v_net is None:
            p_static = self.pos0.unsqueeze(0).unsqueeze(0).expand(2, self.T_MP, self.N, 3)
            return p_static

        # Batch both contexts c=0 and c=1 together: (2, N, 3)
        p = self.pos0.unsqueeze(0).expand(2, self.N, 3).clone()
        c_oh = torch.tensor([[1.0, 0.0], [0.0, 1.0]], device=device).unsqueeze(1).expand(2, self.N, 2)
        frames: List[torch.Tensor] = []
        for t in range(self.T_MP):
            t_feat = torch.full((2, self.N, 1), float(t) / float(max(1, self.T_MP - 1)), device=device)
            v_in = torch.cat([p, c_oh, t_feat], dim=-1)  # (2, N, 6)
            dp = self.step_scale * torch.tanh(self.v_net(v_in))
            p = (p + dp).clamp(-self.box, self.box)
            frames.append(p)
        return torch.stack(frames, dim=1)  # (2, T_MP, N, 3)

    def forward(
        self,
        x_data: torch.Tensor,
        c: torch.Tensor,
        alive: Optional[torch.Tensor] = None,
        traj_override: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ):
        """
        x_data: (B, 4) in Z_5
        c:      (B,) in {0, 1}
        alive:  optional (N,) float mask in {0, 1}
        traj_override: optional (2, T_MP, N, 3) or (B, T_MP, N, 3) trajectory override for causal patching!
        """
        B = x_data.shape[0]
        device = x_data.device
        a = torch.ones(self.N, device=device, dtype=torch.float32) if alive is None else alive.to(device).float()

        if traj_override is None:
            ctx_traj = self.compute_context_trajectories()  # (2, T_MP, N, 3)
            use_ctx_index = True
        elif traj_override.dim() == 4 and traj_override.shape[0] == 2 and B != 2:
            ctx_traj = traj_override.to(device)
            use_ctx_index = True
        elif traj_override.dim() == 4 and traj_override.shape[0] == B:
            ctx_traj = traj_override.to(device)
            use_ctx_index = False
        elif traj_override.dim() == 4 and traj_override.shape[0] == 2 and B == 2:
            ctx_traj = traj_override.to(device)
            use_ctx_index = True
        else:
            raise ValueError(f"Invalid traj_override shape: {traj_override.shape} for B={B}")

        inv_2s2 = 1.0 / (2.0 * self.sigma ** 2)
        port_data = torch.stack([self.emb_data[i][x_data[:, i]] for i in range(4)], dim=1)  # (B, 4, D)
        if self.use_ctx_port and self.emb_ctx is not None and self.qin_ctx is not None:
            port_ctx = self.emb_ctx[c].unsqueeze(1)  # (B, 1, D)
            ports = torch.cat([port_data, port_ctx], dim=1)  # (B, 5, D)
            qin_all = torch.cat([self.qin_data, self.qin_ctx], dim=0)  # (5, 3)
            in_scale = 5.0
        else:
            ports = port_data  # (B, 4, D)  -- context c NEVER enters GRU input in M1!
            qin_all = self.qin_data  # (4, 3)
            in_scale = 4.0

        h = x_data.new_zeros((B, self.N, self.D), dtype=torch.float32)
        wire_accum = torch.zeros((), device=device)
        repel_accum = torch.zeros((), device=device)
        qout_1 = self.qout  # (1, 3)

        if use_ctx_index:
            # Fast batched computation: only 2 distinct 3D geometries (c=0 and c=1) per step!
            qin_2 = qin_all.unsqueeze(0).expand(2, -1, 3)
            qout_2 = qout_1.unsqueeze(0).expand(2, -1, 3)
            K_all = torch.exp(-sqdist(ctx_traj.reshape(2 * self.T_MP, self.N, 3),
                                      ctx_traj.reshape(2 * self.T_MP, self.N, 3)) * inv_2s2)
            K_all = K_all.view(2, self.T_MP, self.N, self.N) * (1.0 - self._eye)[None, None]
            K_all_masked = K_all * a[None, None, :, None] * a[None, None, None, :]

            # Wiring cost & repulsion averaged across contexts & steps
            wire_accum = K_all.sum(dim=(-1, -2)).mean() / float(self.N)
            d_all = (sqdist(ctx_traj.reshape(2 * self.T_MP, self.N, 3),
                            ctx_traj.reshape(2 * self.T_MP, self.N, 3)) + 1e-9).sqrt().view(2, self.T_MP, self.N, self.N)
            repel_triu = (F.relu(self.r_min - d_all).triu(diagonal=1) ** 2).sum(dim=(-1, -2)).mean() / float(self.N)
            repel_accum = repel_triu

            for t in range(self.T_MP):
                p_t = ctx_traj[:, t]  # (2, N, 3)
                K_t = K_all_masked[:, t]  # (2, N, N)
                Kin_t = torch.exp(-sqdist(p_t, qin_2) * inv_2s2)  # (2, N, n_in)
                Kin_norm = Kin_t / (Kin_t.sum(dim=1, keepdim=True) + 1.0)  # soft-capped physical unplugging!

                K_b = K_t[c]        # (B, N, N)
                Kin_b = Kin_norm[c] # (B, N, n_in)
                u = torch.einsum("bik,bkd->bid", Kin_b, ports) * in_scale
                m = torch.einsum("bij,bjd->bid", K_b, self.msg(h)) / 2.0
                h = self.cell(
                    torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                    h.reshape(B * self.N, self.D),
                ).reshape(B, self.N, self.D) * a[None, :, None]

            p_last = ctx_traj[:, -1]  # (2, N, 3)
            Kout_2 = torch.exp(-sqdist(qout_2, p_last) * inv_2s2).squeeze(1) * a[None, :]  # (2, N)
            w_b = Kout_2[c]  # (B, N)
        else:
            # General per-sample trajectory path (e.g. per-sample Norm-Matched Random Drift)
            qin_b = qin_all.unsqueeze(0).expand(B, -1, 3)
            qout_b = qout_1.unsqueeze(0).expand(B, -1, 3)
            for t in range(self.T_MP):
                p_t = ctx_traj[:, t]  # (B, N, 3)
                d2 = sqdist(p_t, p_t)
                K_t = torch.exp(-d2 * inv_2s2) * (1.0 - self._eye)[None]
                wire_accum = wire_accum + K_t.sum(dim=(-1, -2)).mean() / float(self.N)
                d_t = (d2 + 1e-9).sqrt()
                repel_accum = repel_accum + (F.relu(self.r_min - d_t).triu(diagonal=1) ** 2).sum(dim=(-1, -2)).mean() / float(self.N)
                K_t = K_t * a[None, :, None] * a[None, None, :]
                Kin_t = torch.exp(-sqdist(p_t, qin_b) * inv_2s2)
                Kin_norm = Kin_t / (Kin_t.sum(dim=1, keepdim=True) + 1.0)
                u = torch.einsum("bik,bkd->bid", Kin_norm, ports) * in_scale
                m = torch.einsum("bij,bjd->bid", K_t, self.msg(h)) / 2.0
                h = self.cell(
                    torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                    h.reshape(B * self.N, self.D),
                ).reshape(B, self.N, self.D) * a[None, :, None]
            wire_accum = wire_accum / float(self.T_MP)
            repel_accum = repel_accum / float(self.T_MP)
            p_last = ctx_traj[:, -1]
            w_b = torch.exp(-sqdist(qout_b, p_last) * inv_2s2).squeeze(1) * a[None, :]

        r = torch.einsum("bi,bid->bd", w_b / (w_b.sum(dim=1, keepdim=True) + 1.0), h) * 3.0
        logits = r @ self.head + self.bias  # (B, P)
        if return_aux:
            return logits, wire_accum, repel_accum
        return logits
