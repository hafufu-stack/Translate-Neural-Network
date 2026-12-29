"""
Models and mapping/probe primitives for Plan 1 + Plan 2 Fair Showdown.
Strictly self-contained inside sonnet_geonet/results_plan12_fair_showdown/.
Imports read-only helpers from results_planAB_transplant/core_planAB.py without modifying it.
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
BASE10_DIR = SONNET_DIR / "results_10seed"

for p in (str(REPO_DIR), str(PLANAB_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from core_planAB import (
    GeoNetMultiPort,
    DenseGRU,
    make_data_83b,
    sqdist,
    run_net_masked,
    iia_decomposed,
    func_cka_auto_partition,
    make_stratified_pair_split,
    fit_ridge_group_cv_svd,
    evaluate_cross_network_transplant,
    fsync_write_text,
    fsync_write_json,
    fsync_save_state,
    mean_sd,
    paired_wilcoxon,
)


# ---------------------------------------------------------------------
# Plan 2 Candidate Architectures: GeoNetSparse (S1/S2/S3) & LowRankGRUMatched
# ---------------------------------------------------------------------

SPARSE_CANDIDATES: Dict[str, Dict[str, Any]] = {
    "S1_Wide_LearnSigma": {
        "box": 3.5,
        "learn_sigma": True,
        "init_sigma": 0.6,
        "sigma_min": 0.20,
        "sigma_max": 1.20,
        "cutoff_tau": 0.0,
        "port_tether": 0.0,
        "lam_K": 0.03,
        "lam_port_ratio": 0.25,
        "coupling_params": 168,
    },
    "S2_Wide_Cutoff_LearnSigma": {
        "box": 3.5,
        "learn_sigma": True,
        "init_sigma": 0.6,
        "sigma_min": 0.20,
        "sigma_max": 1.20,
        "cutoff_tau": 0.05,
        "port_tether": 1e-3,
        "lam_K": 0.03,
        "lam_port_ratio": 0.25,
        "coupling_params": 168,
    },
    "S3_Wide_Cutoff_Fixed045": {
        "box": 3.5,
        "learn_sigma": False,
        "init_sigma": 0.45,
        "sigma_min": 0.20,
        "sigma_max": 1.20,
        "cutoff_tau": 0.05,
        "port_tether": 1e-3,
        "lam_K": 0.03,
        "lam_port_ratio": 0.25,
        "coupling_params": 165,
    },
}


class GeoNetSparse(nn.Module):
    """
    Task-agnostic, completely symmetric sparse 3D Euclidean GeoNet supporting:
      - Expanded bounding box (box = 3.5; init still in [-1.2, 1.2]^3 to prevent Step-0 collapse)
      - Optional learnable scalar sigmas (log_sigma_K, log_sigma_in, log_sigma_out) clamped to [0.20, 1.20]
      - Optional SPH-style finite-cutoff compact-support kernel:
          g(d, sigma) = relu(exp(-d^2 / (2*sigma^2)) - tau) / (1 - tau)
      - Exact same shared GRUCell, emb, msg, head, bias, and message-passing equations as GeoNetMultiPort.
    """
    def __init__(
        self,
        cfg: Dict[str, Any],
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 4,
        n_out: int = 3,
        p_mod: int = 5,
        r_min: float = 0.35,
    ):
        super().__init__()
        self.cfg = dict(cfg)
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.r_min = float(r_min)
        self.box = float(cfg["box"])
        self.learn_sigma = bool(cfg["learn_sigma"])
        self.init_sigma = float(cfg["init_sigma"])
        self.sigma_min = float(cfg["sigma_min"])
        self.sigma_max = float(cfg["sigma_max"])
        self.cutoff_tau = float(cfg["cutoff_tau"])

        # Same initial coordinate distribution as GeoNetMultiPort ([-1.2, 1.2]^3)
        self.pos = nn.Parameter((torch.rand(self.N, 3) * 2.0 - 1.0) * 1.2)
        self.qin = nn.Parameter((torch.rand(self.n_in, 3) * 2.0 - 1.0) * 1.2)
        self.qout = nn.Parameter((torch.rand(self.n_out, 3) * 2.0 - 1.0) * 1.2)

        if self.learn_sigma:
            init_ls = math.log(self.init_sigma)
            self.log_sigma_K = nn.Parameter(torch.tensor(init_ls, dtype=torch.float32))
            self.log_sigma_in = nn.Parameter(torch.tensor(init_ls, dtype=torch.float32))
            self.log_sigma_out = nn.Parameter(torch.tensor(init_ls, dtype=torch.float32))
        else:
            self.log_sigma_K = None
            self.log_sigma_in = None
            self.log_sigma_out = None

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def sigmas(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.learn_sigma:
            sK = self.log_sigma_K.exp().clamp(self.sigma_min, self.sigma_max)
            sIn = self.log_sigma_in.exp().clamp(self.sigma_min, self.sigma_max)
            sOut = self.log_sigma_out.exp().clamp(self.sigma_min, self.sigma_max)
            return sK, sIn, sOut
        s = torch.tensor(self.init_sigma, dtype=torch.float32, device=self.pos.device)
        return s, s, s

    def _kernel(self, d2: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        g = torch.exp(-d2 / (2.0 * sigma * sigma))
        if self.cutoff_tau > 0.0:
            tau = self.cutoff_tau
            g = F.relu(g - tau) / (1.0 - tau)
        return g

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        sK, sIn, sOut = self.sigmas()
        k_ee = self._kernel(sqdist(self.pos, self.pos), sK) * (1.0 - self._eye)
        k_in = self._kernel(sqdist(self.pos, self.qin), sIn)
        k_out = self._kernel(sqdist(self.qout, self.pos), sOut)
        return k_ee, k_in, k_out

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


def train_geonet_sparse(net: GeoNetSparse, x: torch.Tensor, y: torch.Tensor, steps: int = 3500, batch: int = 128) -> None:
    """Strictly symmetric, task-agnostic training loop for GeoNetSparse (S1/S2/S3)."""
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    lam = float(net.cfg["lam_K"])
    pr = float(net.cfg["lam_port_ratio"])
    tether = float(net.cfg["port_tether"])
    ls_min = math.log(net.sigma_min)
    ls_max = math.log(net.sigma_max)

    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))

        K, Kin, Kout = net.couplings()
        d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))

        wire_cost = K.sum() / net.N + pr * (Kin.sum() / net.n_in + Kout.sum() / net.n_out)
        loss = ce + lam * ramp * wire_cost + repel

        if tether > 0.0:
            # Gentle symmetric nearest-cell tether so compact-cutoff ports never lose all gradient
            d2_in = sqdist(net.pos, net.qin)      # (N, n_in)
            d2_out = sqdist(net.qout, net.pos)    # (n_out, N)
            loss = loss + tether * (d2_in.min(0).values.mean() + d2_out.min(1).values.mean())

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)
            if net.learn_sigma:
                net.log_sigma_K.clamp_(ls_min, ls_max)
                net.log_sigma_in.clamp_(ls_min, ls_max)
                net.log_sigma_out.clamp_(ls_min, ls_max)


class LowRankGRUMatched(nn.Module):
    """
    Non-spatial low-rank coupling control matching GeoNet-Sparse's EXACT 168 coupling parameters:
      - U (48, 3) = 144, W_in (4, 3) = 12, W_out (3, 3) = 9, b_K, b_in, b_out = 3  -> 168 params total.
      - Non-metric inner-product couplings (ZERO Euclidean distance, ZERO spatial repulsion):
          K    = sigmoid(U @ U.T + b_K) * (1 - I)
          Kin  = softplus(U @ W_in.T + b_in)
          Kout = softplus(W_out @ U.T + b_out)
      - Identical message-passing core & DenseGRU L1 coupling cost (lam * ramp * K.sum() / N).
    """
    def __init__(
        self,
        n_elem: int = 48,
        d_hidden: int = 20,
        t_mp: int = 6,
        n_in: int = 4,
        n_out: int = 3,
        p_mod: int = 5,
        rank: int = 3,
    ):
        super().__init__()
        self.N = int(n_elem)
        self.D = int(d_hidden)
        self.T_MP = int(t_mp)
        self.n_in = int(n_in)
        self.n_out = int(n_out)
        self.P = int(p_mod)
        self.rank = int(rank)

        self.U = nn.Parameter(torch.randn(self.N, self.rank) * 0.5)
        self.W_in = nn.Parameter(torch.randn(self.n_in, self.rank) * 0.5)
        self.W_out = nn.Parameter(torch.randn(self.n_out, self.rank) * 0.5)
        self.b_K = nn.Parameter(torch.tensor(-1.5, dtype=torch.float32))
        self.b_in = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.b_out = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))

        self.emb = nn.Parameter(torch.randn(self.n_in, self.P, self.D) * 0.5)
        self.msg = nn.Linear(self.D, self.D, bias=False)
        self.cell = nn.GRUCell(2 * self.D, self.D)
        self.head = nn.Parameter(torch.randn(self.n_out, self.D, self.P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(self.n_out, self.P))
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = torch.sigmoid(self.U @ self.U.T + self.b_K) * (1.0 - self._eye)
        Kin = F.softplus(self.U @ self.W_in.T + self.b_in)
        Kout = F.softplus(self.W_out @ self.U.T + self.b_out)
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


def train_lowrank_gru(net: LowRankGRUMatched, x: torch.Tensor, y: torch.Tensor, steps: int = 3500, batch: int = 128, lam: float = 0.03) -> None:
    """Exact DenseGRU training rule for LowRankGRUMatched."""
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


def count_model_params(net: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in net.parameters())
    if isinstance(net, GeoNetMultiPort):
        coupling = net.pos.numel() + net.qin.numel() + net.qout.numel()
        active_coupling = coupling
    elif isinstance(net, GeoNetSparse):
        coupling = net.pos.numel() + net.qin.numel() + net.qout.numel()
        if net.learn_sigma:
            coupling += 3
        active_coupling = coupling
    elif isinstance(net, LowRankGRUMatched):
        coupling = net.U.numel() + net.W_in.numel() + net.W_out.numel() + 3
        active_coupling = coupling
    elif isinstance(net, DenseGRU):
        coupling = net.logit_K.numel() + net.logit_Kin.numel() + net.logit_Kout.numel()
        active_coupling = coupling - net.N  # diagonal of logit_K masked out
    else:
        coupling = 0
        active_coupling = 0
    return {"total_params": int(total), "coupling_params_raw": int(coupling), "coupling_params_active": int(active_coupling)}


# ---------------------------------------------------------------------
# Phase 1 Helpers: Bottleneck Ridge Maps & Per-Timestep Linear Probes
# ---------------------------------------------------------------------

def sample_disjoint_mask(target_mask: torch.Tensor, seed: int) -> torch.Tensor:
    """
    Size-matched random subset strictly from ~target_mask (guaranteed 0% overlap with target_mask).
    If fewer than |target_mask| elements exist outside target_mask, returns all of ~target_mask.
    """
    n_want = int(target_mask.sum().item())
    outside = torch.where(~target_mask)[0]
    m = torch.zeros_like(target_mask, dtype=torch.bool)
    if len(outside) <= n_want:
        m[outside] = True
        return m
    g = torch.Generator().manual_seed(seed)
    chosen = outside[torch.randperm(len(outside), generator=g)[:n_want]]
    m[chosen] = True
    assert int((m & target_mask).sum().item()) == 0
    return m


def sample_any_mask(target_mask: torch.Tensor, seed: int) -> torch.Tensor:
    """Size-matched random subset from all N elements (comparable to legacy Ctrl 3b)."""
    N = len(target_mask)
    n_want = int(target_mask.sum().item())
    g = torch.Generator().manual_seed(seed)
    chosen = torch.randperm(N, generator=g)[:n_want]
    m = torch.zeros_like(target_mask, dtype=torch.bool)
    m[chosen] = True
    return m


@torch.no_grad()
def fit_rrr_rank_group_cv(
    Z_x_cal: torch.Tensor,
    Z_y_cal: torch.Tensor,
    cv_folds: List[Tuple[torch.Tensor, torch.Tensor]],
    rank: int = 5,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]:
    """
    Exact Reduced-Rank Ridge Regression (rank <= r) with 3-fold group-CV on Calibration split ONLY.
    For Ridge solution W_ridge, computes optimal rank-r projection via SVD of Y_hat_cal = Xc @ W_ridge:
      W_rrr = W_ridge @ Q_r @ Q_r^T.
    """
    X = Z_x_cal.float()
    Y = Z_y_cal.float()

    def solve_rrr(Xtr: torch.Tensor, Ytr: torch.Tensor, alpha: float) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mx = Xtr.mean(0, keepdim=True)
        my = Ytr.mean(0, keepdim=True)
        Xc = Xtr - mx
        Yc = Ytr - my
        U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
        filt = S / (S * S + alpha)
        W_r = Vh.T @ (filt[:, None] * (U.T @ Yc))
        Y_hat = Xc @ W_r
        _, _, Vh_y = torch.linalg.svd(Y_hat, full_matrices=False)
        r_eff = min(rank, Vh_y.shape[0])
        Q = Vh_y[:r_eff].T  # (d_y, r_eff)
        W_rrr = (W_r @ Q) @ Q.T
        return W_rrr, mx, my

    val_mse = {float(a): 0.0 for a in alphas}
    for tr_i, va_i in cv_folds:
        Xtr, Ytr = X[tr_i], Y[tr_i]
        Xva, Yva = X[va_i], Y[va_i]
        for a in alphas:
            W_rrr, mx, my = solve_rrr(Xtr, Ytr, float(a))
            pred = (Xva - mx) @ W_rrr + my
            val_mse[float(a)] += float(((Yva - pred) ** 2).mean().item()) / len(cv_folds)

    best_alpha = min(val_mse, key=val_mse.get)
    W_final, mx_f, my_f = solve_rrr(X, Y, best_alpha)
    return W_final, mx_f, my_f, float(best_alpha)


@torch.no_grad()
def evaluate_transplant_bottleneck(
    donor: nn.Module,
    recipient: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    donor_mask: torch.Tensor,
    recipient_mask: torch.Tensor,
    role: int,
    split_info: Dict[str, Any],
    mode: str,  # "rank5_rrr" or "time_shared"
    donor_states_all: List[torch.Tensor],
    recip_states_all: List[torch.Tensor],
    n_pairs: int = 2000,
    eval_seed: int = 0,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> Dict[str, Any]:
    """
    Evaluates cross-network transplantation under DOF-restricted linear maps:
      - "rank5_rrr"   : Per-step Reduced-Rank Ridge (rank <= 5)
      - "time_shared" : ONE single linear map W_shared shared across all T_MP=6 steps
    Strictly fit on Calibration split (group-CV by input pair), evaluated on Held-out Test split.
    """
    cal_idx = split_info["cal_idx"]
    test_idx = split_info["test_idx"]
    cv_folds = split_info["cv_folds"]
    n_rec = int(recipient_mask.sum().item())
    D = recipient.D
    T_MP = recipient.T_MP

    maps = []
    if mode == "rank5_rrr":
        for t in range(T_MP):
            Zx = donor_states_all[t][cal_idx][:, donor_mask, :].reshape(len(cal_idx), -1)
            Zy = recip_states_all[t][cal_idx][:, recipient_mask, :].reshape(len(cal_idx), -1)
            W, mx, my, _ = fit_rrr_rank_group_cv(Zx, Zy, cv_folds, rank=5, alphas=alphas)
            maps.append((W, mx, my))
    elif mode == "time_shared":
        # Stack all T_MP steps along sample axis; group-CV keeps all 6 steps of each pair in same fold
        B_cal = len(cal_idx)
        Zx_stack = torch.cat(
            [donor_states_all[t][cal_idx][:, donor_mask, :].reshape(B_cal, -1) for t in range(T_MP)], dim=0
        )
        Zy_stack = torch.cat(
            [recip_states_all[t][cal_idx][:, recipient_mask, :].reshape(B_cal, -1) for t in range(T_MP)], dim=0
        )
        stacked_folds = []
        for tr_i, va_i in cv_folds:
            tr_all = torch.cat([tr_i + t * B_cal for t in range(T_MP)], dim=0)
            va_all = torch.cat([va_i + t * B_cal for t in range(T_MP)], dim=0)
            stacked_folds.append((tr_all, va_all))
        W_s, mx_s, my_s, _ = fit_ridge_group_cv_svd(Zx_stack, Zy_stack, stacked_folds, alphas=alphas)
        maps = [(W_s, mx_s, my_s)] * T_MP
    else:
        raise ValueError(mode)

    ya, yb, yc = y.T

    def eval_pool(pool: torch.Tensor, offset: int) -> float:
        g = torch.Generator().manual_seed(eval_seed + offset)
        base = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
        src = pool[torch.randint(len(pool), (n_pairs,), generator=g)]
        rep_states = []
        for t in range(T_MP):
            W, mx, my = maps[t]
            Zx_src = donor_states_all[t][src][:, donor_mask, :].reshape(n_pairs, -1)
            rep_states.append(((Zx_src - mx) @ W + my).reshape(n_pairs, n_rec, D))
        pred = run_net_masked(recipient, x[base], state_mask=recipient_mask, replacement_states=rep_states)[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], dim=1)
        else:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], dim=1)
        inf = want[:, 2] != yc[base]
        return float((pred[inf] == want[inf]).all(1).float().mean().item())

    return {"heldout_test": eval_pool(test_idx, 0), "calibration": eval_pool(cal_idx, 1000)}


@torch.no_grad()
def linear_probe_heldout_acc(
    H_feat: torch.Tensor,
    target_cls: torch.Tensor,
    split_info: Dict[str, Any],
    n_classes: int = 5,
    alphas: Sequence[float] = (0.1, 1.0, 10.0, 100.0),
) -> float:
    """
    5-class linear Ridge probe fit strictly on Calibration pairs (3-fold group-CV for alpha),
    evaluated on Held-out Unseen Test pairs (chance = 0.20).
    """
    cal_idx = split_info["cal_idx"]
    test_idx = split_info["test_idx"]
    cv_folds = split_info["cv_folds"]

    Y_oh = F.one_hot(target_cls.long(), num_classes=n_classes).float()
    W, mx, my, _ = fit_ridge_group_cv_svd(H_feat[cal_idx], Y_oh[cal_idx], cv_folds, alphas=alphas)
    logits_test = (H_feat[test_idx] - mx) @ W + my
    return float((logits_test.argmax(-1) == target_cls[test_idx]).float().mean().item())


def adjusted_rand_index(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.int64)
    b = np.asarray(b, dtype=np.int64)
    n = len(a)
    if n < 2:
        return 1.0
    ua, ub = np.unique(a), np.unique(b)
    cont = np.zeros((len(ua), len(ub)), dtype=np.int64)
    for i, va in enumerate(ua):
        for j, vb in enumerate(ub):
            cont[i, j] = int(np.sum((a == va) & (b == vb)))
    c2 = lambda v: v * (v - 1) / 2.0
    sc, sa, sb, tot = float(c2(cont).sum()), float(c2(cont.sum(1)).sum()), float(c2(cont.sum(0)).sum()), float(c2(n))
    exp_i = (sa * sb) / max(tot, 1e-12)
    denom = 0.5 * (sa + sb) - exp_i
    if abs(denom) < 1e-12:
        return 1.0 if abs(sc - exp_i) < 1e-12 else 0.0
    return float((sc - exp_i) / denom)
