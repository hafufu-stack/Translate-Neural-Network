"""
Shared core module for Plan A (Causal Bypass Cut) & Plan B (Cross-Network Functional Module Transplantation).
CPU-only, strictly self-contained inside sonnet_geonet/results_planAB_transplant/.
"""
import itertools
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon, mannwhitneyu as scipy_mwu, spearmanr as scipy_spearman
except Exception:
    scipy_wilcoxon = None
    scipy_mwu = None
    scipy_spearman = None

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OUT_DIR = Path(__file__).resolve().parent
SONNET_DIR = OUT_DIR.parent
REPO_DIR = SONNET_DIR.parent
BASE_DIR = SONNET_DIR / "results_10seed"

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, kmeans_nd, sqdist


# ---------------------------------------------------------------------
# Atomic Disk Persistence (flush + os.fsync)
# ---------------------------------------------------------------------

def fsync_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fsync_write_json(path: Path, payload: Any) -> None:
    fsync_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def fsync_save_state(path: Path, state_dict: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state_dict, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


# ---------------------------------------------------------------------
# Non-Spatial Control Model: DenseGRU (free coupling matrices, zero 3D geometry)
# ---------------------------------------------------------------------

class DenseGRU(nn.Module):
    """
    Non-spatial counterpart to GeoNetMultiPort:
      - Zero 3D coordinates (pos, qin, qout) and zero repulsion penalty.
      - Free learnable parameters:
          logit_K    (N, N)    -> K    = sigmoid(logit_K) * (1 - I)
          logit_Kin  (N, n_in) -> Kin  = softplus(logit_Kin)
          logit_Kout (n_out,N) -> Kout = softplus(logit_Kout)
      - Identical message-passing equation, emb, msg, cell (shared GRUCell), head, bias,
        and L1 coupling cost lam * ramp * K.sum() / N as GeoNetMultiPort.
    """
    def __init__(
        self,
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 4,
        n_out: int = 3,
        p_mod: int = 5,
    ):
        super().__init__()
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)

        # Match initial coupling magnitude to GeoNet's Gaussian couplings (~0.15-0.30, well-conditioned)
        self.logit_K = nn.Parameter(torch.randn(self.N, self.N) * 0.5 - 1.5)
        self.logit_Kin = nn.Parameter(torch.randn(self.N, self.n_in) * 0.5 - 1.0)
        self.logit_Kout = nn.Parameter(torch.randn(self.n_out, self.N) * 0.5 - 1.0)

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = torch.sigmoid(self.logit_K) * (1.0 - self._eye)
        Kin = F.softplus(self.logit_Kin)
        Kout = F.softplus(self.logit_Kout)
        return K, Kin, Kout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        K, Kin, Kout = self.couplings()
        port = torch.stack([self.emb[i][x[:, i]] for i in range(self.n_in)], dim=1)
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * float(self.n_in)
        h = x.new_zeros((B, self.N, self.D), dtype=torch.float32)
        for _ in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D)
        r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias


def train_geonet_baseline(net: GeoNetMultiPort, x: torch.Tensor, y: torch.Tensor, steps: int = 3500, batch: int = 128, lam: float = 0.03) -> None:
    """Exact baseline GeoNet training (identical to iia_bridge.py)."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))
        K = net.couplings()[0]
        d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / net.N + repel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)


def train_dense_gru(net: DenseGRU, x: torch.Tensor, y: torch.Tensor, steps: int = 3500, batch: int = 128, lam: float = 0.03) -> None:
    """Exact matched training loop for DenseGRU (identical LR schedule, batch, and L1 coupling cost)."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))
        K = net.couplings()[0]
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / net.N
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()


# ---------------------------------------------------------------------
# Unified Forward with Post-Normalization Kin Mask & State Replacement
# ---------------------------------------------------------------------

@torch.no_grad()
def run_net_masked(
    net: nn.Module,
    x: torch.Tensor,
    kin_mask: Optional[torch.Tensor] = None,
    state_mask: Optional[torch.Tensor] = None,
    replacement_states: Optional[List[torch.Tensor]] = None,
) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    """
    Unified CPU forward pass for both GeoNetMultiPort and DenseGRU.
      - kin_mask: optional (N, n_in) float multiplier applied AFTER column-normalizing Kin
                  (prevents gain-renormalization artifacts when cutting bypass connections).
      - state_mask: optional (N,) bool mask of recipient elements whose hidden states are overwritten.
      - replacement_states:
          * either list of T_MP tensors of shape (B, N, D) (full-network source states), OR
          * list of T_MP tensors of shape (B, n_target, D) where n_target == state_mask.sum()
            (mapped donor module states for cross-network transplantation!).
    """
    B = x.shape[0]
    K, Kin, Kout = net.couplings()
    Kin_norm = Kin / (Kin.sum(0, keepdim=True) + 1e-6)  # (N, n_in)
    if kin_mask is not None:
        Kin_norm = Kin_norm * kin_mask
    port = torch.stack([net.emb[i][x[:, i]] for i in range(net.n_in)], dim=1)
    u = torch.einsum("ik,bkd->bid", Kin_norm, port) * float(net.n_in)

    h = torch.zeros(B, net.N, net.D)
    states: List[torch.Tensor] = []
    for t in range(net.T_MP):
        m = torch.einsum("ij,bjd->bid", K, net.msg(h)) / 2.0
        h = net.cell(
            torch.cat([m, u], dim=-1).reshape(B * net.N, 2 * net.D),
            h.reshape(B * net.N, net.D),
        ).reshape(B, net.N, net.D)
        if state_mask is not None and replacement_states is not None:
            rep_t = replacement_states[t]
            if rep_t.shape[1] == net.N:
                h = torch.where(state_mask[None, :, None], rep_t, h)
            else:
                h = h.clone()
                h[:, state_mask, :] = rep_t
        states.append(h)

    r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
    logits = torch.einsum("btd,tdp->btp", r, net.head) + net.bias
    return logits, states


# ---------------------------------------------------------------------
# Decomposed IIA (Same-Network & Under Optional Kin Mask)
# ---------------------------------------------------------------------

@torch.no_grad()
def iia_decomposed(
    net: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    regions: Sequence[torch.Tensor],
    kin_mask: Optional[torch.Tensor] = None,
    n_pairs: int = 2000,
    seed: int = 0,
    subset_indices: Optional[torch.Tensor] = None,
) -> Dict[str, Any]:
    """
    Evaluates joint IIA and per-output decomposed match rates (outA, outB, outC, outC_base).
    If subset_indices is provided, BOTH base and src are sampled exclusively from subset_indices.
    """
    g = torch.Generator().manual_seed(seed)
    if subset_indices is None:
        base = torch.randint(len(x), (n_pairs,), generator=g)
        src = torch.randint(len(x), (n_pairs,), generator=g)
    else:
        pool = subset_indices.long()
        base = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
        src = pool[torch.randint(len(pool), (n_pairs,), generator=g)]

    _, src_states = run_net_masked(net, x[src], kin_mask=kin_mask)
    ya, yb, yc = y.T

    joint: List[float] = []
    per_role: Dict[str, Dict[str, float]] = {}
    for role, (rname, mask) in enumerate(zip(("A", "B", "C"), regions)):
        pred = run_net_masked(
            net, x[base], kin_mask=kin_mask, state_mask=mask, replacement_states=src_states
        )[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], dim=1)
        elif role == 1:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], dim=1)
        else:
            want = torch.stack([ya[base], yb[base], yc[src]], dim=1)
        inf = want[:, 2] != yc[base]
        p_inf = pred[inf]
        w_inf = want[inf]
        j_acc = float((p_inf == w_inf).all(1).float().mean().item())
        joint.append(j_acc)
        per_role[rname] = {
            "joint": j_acc,
            "outA_want": float((p_inf[:, 0] == w_inf[:, 0]).float().mean().item()),
            "outB_want": float((p_inf[:, 1] == w_inf[:, 1]).float().mean().item()),
            "outC_want": float((p_inf[:, 2] == w_inf[:, 2]).float().mean().item()),
            "outA_base": float((p_inf[:, 0] == ya[base][inf]).float().mean().item()),
            "outB_base": float((p_inf[:, 1] == yb[base][inf]).float().mean().item()),
            "outC_base": float((p_inf[:, 2] == yc[base][inf]).float().mean().item()),
            "n_informative": int(inf.sum().item()),
        }
    return {"joint": joint, "macro": float(sum(joint) / 3.0), "per_role": per_role}


def best_assignment_decomposed(
    net: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    groups: Sequence[torch.Tensor],
    kin_mask: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, Any], List[int]]:
    table = {}
    for g_idx in range(3):
        dec = iia_decomposed(net, x, y, [groups[g_idx]] * 3, kin_mask=kin_mask)
        for role in range(3):
            table[(g_idx, role)] = dec["joint"][role]
    best_perm = list(
        max(
            itertools.permutations(range(3)),
            key=lambda p: sum(table[(p[r], r)] for r in range(3)),
        )
    )
    final_dec = iia_decomposed(net, x, y, [groups[best_perm[r]] for r in range(3)], kin_mask=kin_mask)
    return final_dec, best_perm


# ---------------------------------------------------------------------
# Plan 4: Zero-Supervision Functional CKA Clustering + Kout Auto-Labeling
# ---------------------------------------------------------------------

def weighted_kmeans(
    X: torch.Tensor,
    weights: torch.Tensor,
    k: int = 3,
    n_starts: int = 32,
    max_iter: int = 100,
) -> torch.Tensor:
    """Deterministic variance-weighted k-means with non-empty cluster guarantee."""
    X = X.detach().cpu().float()
    w = weights.detach().cpu().float().clamp(min=0.0)
    if float(w.sum().item()) <= 1e-12:
        w = torch.ones_like(w)
    w = w / w.sum()
    N = X.shape[0]

    active_idx = torch.where(w >= 0.05 * w.mean())[0]
    if len(active_idx) < k:
        active_idx = torch.arange(N)

    best_obj = None
    best_z = None
    for s in range(n_starts):
        g = torch.Generator().manual_seed(s)
        perm = active_idx[torch.randperm(len(active_idx), generator=g)]
        c = X[perm[:k]].clone()
        z = torch.full((N,), -1, dtype=torch.long)
        empty = False
        for _ in range(max_iter):
            z_new = torch.cdist(X, c).argmin(1)
            counts = torch.bincount(z_new, minlength=k)
            w_mass = torch.stack([w[z_new == j].sum() for j in range(k)])
            if int((counts == 0).sum().item()) > 0 or float(w_mass.min().item()) <= 1e-12:
                empty = True
                break
            if torch.equal(z_new, z):
                break
            z = z_new
            for j in range(k):
                m = z == j
                wj = w[m]
                c[j] = (X[m] * wj[:, None]).sum(0) / (wj.sum() + 1e-12)
        if empty:
            continue
        for j in range(k):
            m = z == j
            wj = w[m]
            c[j] = (X[m] * wj[:, None]).sum(0) / (wj.sum() + 1e-12)
        obj = float((w * ((X - c[z]) ** 2).sum(1)).sum().item())
        if best_obj is None or obj < best_obj:
            best_obj = obj
            best_z = z.clone()

    if best_z is None:
        best_z = kmeans_nd(X, k, n_init=32, max_iter=100)
    return best_z


@torch.no_grad()
def func_cka_auto_partition(
    net: nn.Module,
    x: torch.Tensor,
    states: Optional[List[torch.Tensor]] = None,
) -> Dict[str, Any]:
    """
    Zero-Supervision Functional Module Discovery (`func_cka_auto`):
      1. Compute exact linear CKA similarity matrix S (N x N) strictly from hidden states h(x)
         across all inputs (ZERO coordinates, ZERO ports, ZERO labels).
      2. Cluster elements into 3 groups via variance-weighted k-means on L2-normalized rows of S.
      3. Automatically assign clusters -> roles [A, B, C] WITHOUT looking at IIA or input port maps:
         M[o, g] = Kout_norm[o, cluster == g].sum(), pick perm p* maximizing trace(M[:, p]).
    """
    if states is None:
        _, states = run_net_masked(net, x)

    H_all = torch.cat(states, dim=-1).float()  # (B, N, T*D)
    B, N, _ = H_all.shape
    H_c = H_all - H_all.mean(dim=0, keepdim=True)
    Hn = H_c.permute(1, 0, 2).contiguous()  # (N, B, F)
    node_var = (Hn * Hn).mean(dim=(1, 2))   # (N,)

    gram_self = torch.einsum("nbf,nbg->nfg", Hn, Hn)
    self_norm = torch.linalg.norm(gram_self.reshape(N, -1), dim=1)

    S = torch.zeros((N, N), dtype=torch.float32)
    for i in range(N):
        cross = torch.einsum("bf,mbg->mfg", Hn[i], Hn[i:])
        num = (cross * cross).sum(dim=(1, 2))
        denom = self_norm[i] * self_norm[i:] + 1e-12
        vals = num / denom
        S[i, i:] = vals
        S[i:, i] = vals
    S = 0.5 * (S + S.T)
    S.clamp_(min=0.0, max=1.0)

    S_row = S / (S.norm(dim=1, keepdim=True) + 1e-12)
    raw_clusters = weighted_kmeans(S_row, node_var, k=3, n_starts=32, max_iter=100)

    # Automatic role assignment strictly from Kout_norm (3 x N)
    _, _, Kout = net.couplings()
    Kout_norm = Kout.detach().float()
    Kout_norm = Kout_norm / (Kout_norm.sum(1, keepdim=True) + 1e-6)  # (3, N)

    M = torch.zeros((3, 3), dtype=torch.float32)
    for o in range(3):
        for g in range(3):
            M[o, g] = Kout_norm[o, raw_clusters == g].sum()

    auto_perm = list(
        max(
            itertools.permutations(range(3)),
            key=lambda p: float(M[0, p[0]] + M[1, p[1]] + M[2, p[2]]),
        )
    )
    # Build role_labels in [0=A, 1=B, 2=C]
    role_labels = torch.zeros(N, dtype=torch.long)
    for role in range(3):
        role_labels[raw_clusters == auto_perm[role]] = role

    diag_sum = float(M[0, auto_perm[0]] + M[1, auto_perm[1]] + M[2, auto_perm[2]])
    return {
        "raw_clusters": raw_clusters,
        "role_labels": role_labels,
        "auto_perm": auto_perm,
        "kout_mass_matrix": [[round(float(v), 4) for v in row] for row in M.tolist()],
        "kout_diag_purity": round(diag_sum / 3.0, 4),
        "sizes_ABC": [int((role_labels == r).sum().item()) for r in range(3)],
    }


# ---------------------------------------------------------------------
# Stage 2: Stratified Pair Split & SVD-Accelerated Group-CV Ridge Mapper
# ---------------------------------------------------------------------

def make_stratified_pair_split(
    x: torch.Tensor,
    y: torch.Tensor,
    role: int,
    split_seed: int,
    n_cal_per_class: int = 3,
) -> Dict[str, Any]:
    """
    Stratified split of the 25 input pairs for role 0=(a1,a2) or role 1=(b1,b2):
      - Exact 3 pairs per class (15 pairs -> 375 samples) for Calibration (Ridge fitting + 3-fold group-CV)
      - Exact 2 pairs per class (10 pairs -> 250 samples) for Held-out Test (NEVER seen during Ridge fitting!)
    Also creates 3 stratified group-CV folds inside Calibration (5 pairs / 125 samples per fold, 1 pair per class).
    """
    assert role in (0, 1)
    pair_ids = x[:, 0] * 5 + x[:, 1] if role == 0 else x[:, 2] * 5 + x[:, 3]  # 0..24
    target_y = y[:, role]  # 0..4

    g = torch.Generator().manual_seed(split_seed)
    cal_pairs: List[int] = []
    test_pairs: List[int] = []
    cv_fold_pairs: List[List[int]] = [[], [], []]  # 3 stratified folds inside Calibration

    for c in range(5):
        # Find the exact 5 pairs whose target class == c
        pairs_c = sorted({int(pair_ids[i].item()) for i in range(len(x)) if int(target_y[i].item()) == c})
        assert len(pairs_c) == 5, f"Expected 5 balanced pairs for class {c}, got {len(pairs_c)}"
        perm = torch.randperm(5, generator=g).tolist()
        shuffled = [pairs_c[i] for i in perm]
        cal_c = shuffled[:n_cal_per_class]
        test_c = shuffled[n_cal_per_class:]
        cal_pairs.extend(cal_c)
        test_pairs.extend(test_c)
        for fold_idx in range(n_cal_per_class):
            cv_fold_pairs[fold_idx].append(cal_c[fold_idx])

    cal_set = set(cal_pairs)
    test_set = set(test_pairs)
    assert len(cal_set & test_set) == 0 and len(cal_set) == 15 and len(test_set) == 10

    cal_idx = torch.tensor([i for i in range(len(x)) if int(pair_ids[i].item()) in cal_set], dtype=torch.long)
    test_idx = torch.tensor([i for i in range(len(x)) if int(pair_ids[i].item()) in test_set], dtype=torch.long)
    assert len(cal_idx) == 375 and len(test_idx) == 250

    cv_folds = []
    for f_pairs in cv_fold_pairs:
        f_set = set(f_pairs)
        val_mask = torch.tensor([int(pair_ids[i].item()) in f_set for i in cal_idx.tolist()], dtype=torch.bool)
        tr_mask = ~val_mask
        cv_folds.append((torch.where(tr_mask)[0], torch.where(val_mask)[0]))

    return {
        "role": role,
        "cal_pairs": sorted(cal_pairs),
        "test_pairs": sorted(test_pairs),
        "cal_idx": cal_idx,
        "test_idx": test_idx,
        "cv_folds": cv_folds,
    }


@torch.no_grad()
def fit_ridge_group_cv_svd(
    Z_x_cal: torch.Tensor,
    Z_y_cal: torch.Tensor,
    cv_folds: List[Tuple[torch.Tensor, torch.Tensor]],
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Fits centered Ridge regression Z_y ≈ (Z_x - mu_x) @ W + mu_y strictly on Calibration split,
    selecting alpha via 3-fold group-CV over input pairs using fast exact SVD.
    Returns (W, mu_x, mu_y, best_alpha).
    """
    X = Z_x_cal.float()
    Y = Z_y_cal.float()

    val_mse = {float(a): 0.0 for a in alphas}
    for tr_i, va_i in cv_folds:
        Xtr, Ytr = X[tr_i], Y[tr_i]
        Xva, Yva = X[va_i], Y[va_i]
        mx = Xtr.mean(0, keepdim=True)
        my = Ytr.mean(0, keepdim=True)
        Xc = Xtr - mx
        Yc = Ytr - my
        Xva_c = Xva - mx
        Yva_c = Yva - my

        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        UtY = U.T @ Yc  # (r, d_y)
        Xva_V = Xva_c @ Vh.T  # (n_va, r)

        for a in alphas:
            filt = S / (S * S + float(a))
            pred_c = Xva_V @ (filt[:, None] * UtY)
            mse = float(((Yva_c - pred_c) ** 2).mean().item())
            val_mse[float(a)] += mse / len(cv_folds)

    best_alpha = min(val_mse, key=val_mse.get)

    # Final refit on all Calibration samples
    mu_x = X.mean(0, keepdim=True)
    mu_y = Y.mean(0, keepdim=True)
    Xc = X - mu_x
    Yc = Y - mu_y
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    filt = S / (S * S + best_alpha)
    W = Vh.T @ (filt[:, None] * (U.T @ Yc))  # (d_x, d_y)
    return W, mu_x, mu_y, float(best_alpha)


@torch.no_grad()
def evaluate_cross_network_transplant(
    donor: nn.Module,
    recipient: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    donor_mask: torch.Tensor,
    recipient_mask: torch.Tensor,
    role: int,
    split_info: Dict[str, Any],
    donor_states_all: Optional[List[torch.Tensor]] = None,
    recip_states_all: Optional[List[torch.Tensor]] = None,
    n_pairs: int = 2000,
    eval_seed: int = 0,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> Dict[str, Any]:
    """
    Fits per-step centered Ridge maps W^(t): donor[donor_mask] -> recipient[recipient_mask]
    strictly on split_info['cal_idx'], then evaluates Transplant IIA on BOTH:
      - Held-out Test split (split_info['test_idx'] ONLY — primary, anti-memorization gate)
      - Calibration split (split_info['cal_idx'] ONLY — overfitting diagnostic)
    """
    assert role in (0, 1)
    if donor_states_all is None:
        _, donor_states_all = run_net_masked(donor, x)
    if recip_states_all is None:
        _, recip_states_all = run_net_masked(recipient, x)

    cal_idx = split_info["cal_idx"]
    test_idx = split_info["test_idx"]
    cv_folds = split_info["cv_folds"]

    n_rec = int(recipient_mask.sum().item())
    D = recipient.D
    T_MP = recipient.T_MP
    assert int(donor_mask.sum().item()) > 0 and n_rec > 0

    maps = []
    chosen_alphas = []
    test_r2_steps = []
    for t in range(T_MP):
        Zx_all = donor_states_all[t][:, donor_mask, :].reshape(len(x), -1)
        Zy_all = recip_states_all[t][:, recipient_mask, :].reshape(len(x), -1)
        W, mx, my, a_star = fit_ridge_group_cv_svd(Zx_all[cal_idx], Zy_all[cal_idx], cv_folds, alphas=alphas)
        maps.append((W, mx, my))
        chosen_alphas.append(a_star)

        # Held-out state prediction R^2 diagnostic
        pred_test = (Zx_all[test_idx] - mx) @ W + my
        true_test = Zy_all[test_idx]
        ss_res = float(((true_test - pred_test) ** 2).sum().item())
        ss_tot = float(((true_test - true_test.mean(0, keepdim=True)) ** 2).sum().item())
        test_r2_steps.append(round(1.0 - ss_res / max(ss_tot, 1e-12), 4))

    ya, yb, yc = y.T

    def eval_on_pool(pool: torch.Tensor, seed_offset: int) -> Dict[str, Any]:
        g = torch.Generator().manual_seed(eval_seed + seed_offset)
        base = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
        src = pool[torch.randint(len(pool), (n_pairs,), generator=g)]

        rep_states = []
        for t in range(T_MP):
            W, mx, my = maps[t]
            Zx_src = donor_states_all[t][src][:, donor_mask, :].reshape(n_pairs, -1)
            Zy_hat = ((Zx_src - mx) @ W + my).reshape(n_pairs, n_rec, D)
            rep_states.append(Zy_hat)

        pred = run_net_masked(
            recipient, x[base], state_mask=recipient_mask, replacement_states=rep_states
        )[0].argmax(-1)

        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], dim=1)
        else:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], dim=1)

        inf = want[:, 2] != yc[base]
        p_inf = pred[inf]
        w_inf = want[inf]
        return {
            "joint": float((p_inf == w_inf).all(1).float().mean().item()),
            "outA_want": float((p_inf[:, 0] == w_inf[:, 0]).float().mean().item()),
            "outB_want": float((p_inf[:, 1] == w_inf[:, 1]).float().mean().item()),
            "outC_want": float((p_inf[:, 2] == w_inf[:, 2]).float().mean().item()),
            "outC_base": float((p_inf[:, 2] == yc[base][inf]).float().mean().item()),
            "n_informative": int(inf.sum().item()),
        }

    return {
        "heldout_test": eval_on_pool(test_idx, seed_offset=0),
        "calibration": eval_on_pool(cal_idx, seed_offset=1000),
        "chosen_alphas": chosen_alphas,
        "heldout_state_r2_mean": round(float(np.mean(test_r2_steps)), 4),
        "heldout_state_r2_steps": test_r2_steps,
        "n_donor_elems": int(donor_mask.sum().item()),
        "n_recip_elems": n_rec,
    }


# ---------------------------------------------------------------------
# Statistics Helpers
# ---------------------------------------------------------------------

def mean_sd(vals: Sequence[float]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if not math.isnan(float(v))]
    n = len(clean)
    if n == 0:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    arr = np.array(clean, dtype=np.float64)
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "sd": float(np.std(arr, ddof=1)) if n >= 2 else 0.0,
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def paired_wilcoxon(x_vals: Sequence[float], y_vals: Sequence[float]) -> Dict[str, Any]:
    x = np.array(x_vals, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)
    diff = x - y
    n = int(len(diff))
    n_pos = int(np.sum(diff > 1e-12))
    n_neg = int(np.sum(diff < -1e-12))
    n_zero = n - n_pos - n_neg
    d_mean = float(np.mean(diff)) if n > 0 else float("nan")
    d_sd = float(np.std(diff, ddof=1)) if n >= 2 else 0.0
    if n == 0 or (n_pos == 0 and n_neg == 0):
        return {"n": n, "n_pos": n_pos, "n_neg": n_neg, "n_zero": n_zero, "delta_mean": d_mean, "delta_sd": d_sd, "statistic": 0.0, "p_value": 1.0}
    res = scipy_wilcoxon(diff, zero_method="wilcox", alternative="two-sided")
    return {
        "n": n,
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_zero": n_zero,
        "delta_mean": d_mean,
        "delta_sd": d_sd,
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def mannwhitney_test(g1: Sequence[float], g2: Sequence[float]) -> Dict[str, Any]:
    a = np.array(g1, dtype=np.float64)
    b = np.array(g2, dtype=np.float64)
    res = scipy_mwu(a, b, alternative="two-sided")
    return {
        "n1": int(len(a)),
        "n2": int(len(b)),
        "mean1": float(np.mean(a)),
        "mean2": float(np.mean(b)),
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
    }


def spearman_corr(x_vals: Sequence[float], y_vals: Sequence[float]) -> Dict[str, Any]:
    r, p = scipy_spearman(x_vals, y_vals)
    return {"rho": float(r), "p_value": float(p), "n": int(len(x_vals))}
