"""
Experiment 105 (Peer-Review Critiques #1 & #2 Definitive Settlement, n = 10 seeds):
  - Exp 105A-1 (M=8, N=8, T=8, V_max=0.45 Factor Decomposition: Optimizer x Policy x Open-Loop TDM):
      Cleanly separates what drove Exp 103B's 10/10 = 1.000 breakthrough on M=8, N=8:
        1. `ES_x_Waypoint_ContextCond`      : 192p ball-confined context-conditioned waypoints + GPU-ES
        2. `ES_x_Waypoint_OpenLoop_Blind`   : 192p context-BLIND fixed time-division scan P(t) + GPU-ES
                                              (tests whether N*T = 64 >= 2M = 16 allows open-loop TDM!)
        3. `GumbelST_x_Waypoint_ContextCond`: IDENTICAL 192p waypoint policy trained via Gumbel-ST
        4. `REINFORCE_x_Waypoint_ContextCond`: IDENTICAL 192p waypoint policy trained via REINFORCE
        5. `ES_x_ClosedLoop_MLP`            : Full SwitchBoardV10 vel MLP (16.5Kp) evolved via GPU-ES + SGD
        6. Read-Only References: Exp 95 `GumbelST_x_ClosedLoop_MLP` (0.530) & Exp 103B `REINFORCE_x_ClosedLoop_MLP` (0.228).

  - Exp 105A-2 (Pigeonhole Regime N*T < 2M: M=8, N=2, T in {4, 6}):
      With only N = 2 elements and 2M = 16 ports:
        * Static-Oracle Ceiling = (1 + 7 * 0.2) / 8 = 0.300
        * Open-Loop Context-Blind Information-Theoretic Ceiling (even with infinite speed!):
            - T = 4 (max 8 plugs <= 4 pairs): <= (4 + 4 * 0.2) / 8 = 0.600
            - T = 6 (max 12 plugs <= 6 pairs): <= (6 + 2 * 0.2) / 8 = 0.800
      Compares `Static-Oracle` vs `OpenLoop-Blind-ES` vs `ContextSteered-Active-ES` vs `ContextSteered-GumbelST`
      under strict hard argmax, ||p_t|| <= 1.0, ||dp|| <= 0.45, ZERO oracle port info.

  - Exp 105B (Exp 101B Gate-3 Solvability Fix -- Undifferentiated 4-Task Soup, N=64, 0 B placed coordinate prior):
      All 6 models start undifferentiated with 0 B placed coordinate prior (GeoNet & BIMT carry a
      geometric steric-repulsion inductive bias, explicitly disclosed under Gate 5):
        1. `GeoNet-Soup-FixedSigma`    (sigma = 0.6)
        2. `GeoNet-Soup-CoarseToFine`  (sigma: 1.4 -> 0.55 + symmetric output-port repulsion)
        3. `DenseGRU-L1-Soup`          (same L1 wiring sparsity; evaluated by BOTH Index-4 & Spectral-4 split)
        4. `LowRank-SoftCone-r8`       (Gate-3 solvable r=8 ReLU low-rank with positive init bias)
        5. `LowRank-SoftCone-r16`      (Gate-3 solvable r=16 ReLU low-rank with positive init bias)
        6. `BIMT-SpatialMLP-Control`   (Liu et al. 2024 distance-weighted L1 edge cost + greedy 3D swaps)
      Strictly compares SOLVED seeds (min_acc >= 0.95, Gate 1 & Gate 3 verified) on:
        (i)   4-way spatial/spectral/embedding DDI_4 + permutation p-value,
        (ii)  Zero-weight isolated 4-module accuracy (Iso4Mod),
        (iii) 4%-probe (25 queries/module) pure-Python decompilation exact match & counterfactual IIA.
"""
import argparse
import gc
import itertools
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
for p in (str(REPO_DIR), str(SONNET_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

import switch_budget as sb
from src.tnn_v18_whitebox.geonet_extended import sqdist
from exp95_switchboard_m8_ior_and_phasediagram import SwitchBoardV10, _batch_on_device
from exp103_switchboard_m8_bc_and_gpu_es import HybridESWaypointSwitch, eval_switch_strict
from v10_common import (
    fsync_write_json,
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

RUN_CACHE_DIR = SUITE_DIR / "runs_exp105"
P_MOD, D_DIM, SIGMA = sb.P, sb.D, sb.SIGMA
V_MAX = 0.45


# ---------------------------------------------------------------------
# 1. Zero-Oracle Multi-Slot Predictive Fitness on GPU (Works for ANY N, T, M!)
# ---------------------------------------------------------------------

@torch.no_grad()
def zero_oracle_multislot_fitness_gpu(
    x_eval: torch.Tensor,      # (M, B_ev, 2M) long in 0..4
    y_eval: torch.Tensor,      # (M, B_ev) long in 0..4
    plug_slots: torch.Tensor,  # (P_pop, M, S_slots) long port indices in 0..2M-1
    M: int,
    diversity_weight: float = 0.06,
) -> torch.Tensor:
    """
    100% Zero-Oracle predictive fitness evaluator across S_slots visited port slots!
    For each candidate k and context c, tests all unordered pairs (u, v) of visited slots
    via a 25-cell empirical Bayes classifier fitted on first half of B_ev and scored on the
    DISJOINT second half (zero overfitting, zero port-ID oracle!).
    Returns tensor of shape (P_pop, M).
    """
    P_pop, M_in, S = plug_slots.shape
    assert M_in == M
    dev = plug_slots.device
    B_ev = x_eval.shape[1]
    B_tr = B_ev // 2

    # Gather observed symbols: (P_pop, M, B_ev, S)
    slots_flat = plug_slots.permute(1, 0, 2).reshape(M, P_pop * S)  # (M, P*S)
    x_obs = torch.gather(x_eval, 2, slots_flat[:, None, :].expand(M, B_ev, P_pop * S))
    x_obs = x_obs.view(M, B_ev, P_pop, S).permute(2, 0, 1, 3)

    x_tr, x_va = x_obs[:, :, :B_tr, :], x_obs[:, :, B_tr:, :]
    y_tr, y_va = y_eval[:, :B_tr], y_eval[:, B_tr:]

    pair_i, pair_j = torch.triu_indices(S, S, offset=1, device=dev)
    n_pairs = len(pair_i)
    # Chunk over pairs if large to keep peak VRAM tiny (< 1 GB)
    best_val_acc = torch.zeros(P_pop, M, device=dev, dtype=torch.float32)
    chunk_sz = 64
    for p0 in range(0, n_pairs, chunk_sz):
        pi = pair_i[p0:p0 + chunk_sz]
        pj = pair_j[p0:p0 + chunk_sz]
        c_sz = len(pi)
        code_tr = x_tr[:, :, :, pi] * P_MOD + x_tr[:, :, :, pj]  # (P, M, B_tr, c_sz)
        code_va = x_va[:, :, :, pi] * P_MOD + x_va[:, :, :, pj]
        flat_tr = (code_tr * P_MOD + y_tr[None, :, :, None]).permute(0, 1, 3, 2)  # (P, M, c_sz, B_tr)
        counts = torch.zeros(P_pop, M, c_sz, 125, device=dev, dtype=torch.float32)
        counts.scatter_add_(3, flat_tr, torch.ones_like(flat_tr, dtype=torch.float32))
        pred_tbl = counts.view(P_pop, M, c_sz, 25, 5).argmax(dim=-1)  # (P, M, c_sz, 25)
        preds_va = torch.gather(pred_tbl, 3, code_va.permute(0, 1, 3, 2))
        acc_c = (preds_va == y_va[None, :, None, :]).float().mean(dim=-1)  # (P, M, c_sz)
        best_val_acc = torch.maximum(best_val_acc, acc_c.max(dim=-1).values)

    # Unsupervised port diversity tie-breaker (ZERO oracle port IDs!)
    oh = F.one_hot(plug_slots, 2 * M).float()
    n_dist = (oh.sum(dim=2) > 0.5).float().sum(dim=-1) / float(min(S, 2 * M))
    return best_val_acc + diversity_weight * n_dist


# ---------------------------------------------------------------------
# 2. Exp 105A Models: Waypoint (Context-Cond & Open-Loop Context-Blind) & ES-MLP
# ---------------------------------------------------------------------

class ContextCondWaypointNet(nn.Module):
    """
    Identical compact ball-confined waypoint policy (M x N x 3 = 192p for M=8,N=8; 48p for M=8,N=2)
    usable with ES, Gumbel-ST, OR REINFORCE so optimizer comparison holds policy 100% FIXED!
    """
    def __init__(self, M: int, N: int, seed: int, T: int = 8, v_max: float = V_MAX):
        super().__init__()
        self.M, self.N, self.T, self.v_max = int(M), int(N), int(T), float(v_max)
        self.t_ret = 2 if self.T == 4 else max(3, self.T // 2)

        g = torch.Generator().manual_seed(1234 + seed)
        self.register_buffer("ports", sb.sphere(2 * self.M)[torch.randperm(2 * self.M, generator=g)])
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

        self.pos0 = nn.Parameter(torch.zeros(self.N, 3))
        self.wp_out = nn.Parameter(torch.randn(self.M, self.N, 3) * 0.45)

        self.val = nn.Parameter(torch.randn(P_MOD, D_DIM) * 0.5)
        self.pid = nn.Parameter(torch.randn(2 * self.M, D_DIM) * 0.5)
        self.ctx = nn.Parameter(torch.randn(self.M, D_DIM) * 0.5)
        self.msg = nn.Linear(D_DIM, D_DIM, bias=False)
        self.cell = nn.GRUCell(4 * D_DIM, D_DIM)
        self.head = nn.Sequential(nn.Linear(D_DIM, 96), nn.SiLU(), nn.Linear(96, P_MOD))

    @staticmethod
    def _confine_ball(p: torch.Tensor) -> torch.Tensor:
        return p / p.norm(dim=-1, keepdim=True).clamp_min(1.0)

    def rollout_policy(
        self,
        wp_out: torch.Tensor,
        pos0: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """Differentiable or no-grad physical rollout strictly enforcing ||v||<=V_MAX & ||p||<=1."""
        p0 = self.pos0 if pos0 is None else pos0
        lead = wp_out.shape[:-2]
        p = self._confine_ball(p0).view(*([1] * len(lead)), self.N, 3).expand(*lead, self.N, 3).clone()
        wo = self._confine_ball(wp_out)
        wi = torch.zeros_like(wo)
        p_list, idx_list = [], []
        max_disp = 0.0
        for t in range(self.T):
            d2 = ((p[..., None, :] - self.ports) ** 2).sum(-1)
            idx_list.append(d2.argmin(-1))
            p_list.append(p)
            goal = wo if t < self.t_ret else wi
            dp = goal - p
            v = dp * (self.v_max / dp.norm(dim=-1, keepdim=True).clamp_min(self.v_max))
            p_next = self._confine_ball(p + v)
            with torch.no_grad():
                md = float((p_next - p).norm(dim=-1).max().item())
                if md > max_disp:
                    max_disp = md
            p = p_next
        p_seq = torch.stack(p_list, dim=-3)
        plug_idx = torch.stack(idx_list, dim=-2)
        with torch.no_grad():
            max_norm = float(p_seq.norm(dim=-1).max().item())
        return p_seq, plug_idx, max_disp, max_norm

    def forward_core(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        p_seq_b: torch.Tensor,
        tau: float = 0.05,
        noise: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Runs GRU/msg/head along physical trajectory `p_seq_b (B, T, N, 3)` with hard or Gumbel-ST plugging."""
        B, N = x.shape[0], self.N
        inv_2s2 = 1.0 / (2.0 * SIGMA ** 2)
        ex = self.val[x] + self.pid[None]
        cx = self.ctx[c][:, None].expand(B, N, D_DIM)
        h = ex.new_zeros(B, N, D_DIM)
        hard_list = []
        for t in range(self.T):
            p = p_seq_b[:, t]
            lg = -((p[:, :, None] - self.ports[None, None]) ** 2).sum(-1) / tau
            if noise:
                lg_n = lg - torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1.0 - 1e-9)))
                hard = F.one_hot(lg_n.argmax(-1), 2 * self.M).float()
                soft = lg_n.softmax(-1)
                pi = hard - soft.detach() + soft
            else:
                hard = F.one_hot(lg.argmax(-1), 2 * self.M).float()
                pi = hard
            hard_list.append(hard)
            u = pi @ ex
            K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) * inv_2s2) * (1.0 - self._eye)
            m = (K / (K.sum(-1, keepdim=True) + 1.0)) @ self.msg(h)
            h = self.cell(
                torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D_DIM),
                h.reshape(B * N, D_DIM),
            ).reshape(B, N, D_DIM)
        w = torch.softmax(-(p_seq_b[:, -1] ** 2).sum(-1) * inv_2s2, 1)
        out = self.head((w[..., None] * h).sum(1))
        return out, torch.stack(hard_list, dim=1)  # (B, P), (B, T, N, 2M)


class OpenLoopBlindWaypointNet(nn.Module):
    """
    Context-BLIND Open-Loop TDM Waypoint Switchboard:
      - Motion policy receives ZERO context `c`! Every episode follows the EXACT SAME
        time-division trajectory schedule `wp_sched (T, N, 3)` (192p for N=8, T=8 -- EXACT
        parameter match to ContextCondWaypointNet!), strictly obeying ||v|| <= V_MAX & ||p|| <= 1.0.
      - Only the shared GRUCell/Readout receives `ctx[c]` to filter the scanned port stream.
    """
    def __init__(self, M: int, N: int, seed: int, T: int = 8, v_max: float = V_MAX):
        super().__init__()
        self.M, self.N, self.T, self.v_max = int(M), int(N), int(T), float(v_max)
        g = torch.Generator().manual_seed(1234 + seed)
        self.register_buffer("ports", sb.sphere(2 * self.M)[torch.randperm(2 * self.M, generator=g)])
        self.register_buffer("_eye", torch.eye(self.N), persistent=False)

        # Open-loop context-blind schedule: wp_sched[t, i] in R^3 (t=0..T-1)
        self.wp_sched = nn.Parameter(torch.randn(self.T, self.N, 3) * 0.65, requires_grad=False)

        self.val = nn.Parameter(torch.randn(P_MOD, D_DIM) * 0.5)
        self.pid = nn.Parameter(torch.randn(2 * self.M, D_DIM) * 0.5)
        self.ctx = nn.Parameter(torch.randn(self.M, D_DIM) * 0.5)
        self.msg = nn.Linear(D_DIM, D_DIM, bias=False)
        self.cell = nn.GRUCell(4 * D_DIM, D_DIM)
        self.head = nn.Sequential(nn.Linear(D_DIM, 96), nn.SiLU(), nn.Linear(96, P_MOD))

    @staticmethod
    def _confine_ball(p: torch.Tensor) -> torch.Tensor:
        return p / p.norm(dim=-1, keepdim=True).clamp_min(1.0)

    def rollout_openloop(self, wp_sched: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, float, float]:
        """
        Rolls out context-blind schedule wp_sched of shape (*, T, N, 3).
        t=0 starts at confined wp_sched[..., 0, :, :] (valid initial pos0 inside unit ball!),
        then steps toward wp_sched[..., t, :, :] with ||dp|| <= V_MAX and ||p|| <= 1.0,
        returning toward origin on the final 2 steps when T >= 6 so elements fuse cleanly!
        """
        ws = self._confine_ball(wp_sched)
        p = ws[..., 0, :, :].clone()
        p_list, idx_list = [], []
        max_disp = 0.0
        for t in range(self.T):
            d2 = ((p[..., None, :] - self.ports) ** 2).sum(-1)
            idx_list.append(d2.argmin(-1))
            p_list.append(p)
            if t + 1 < self.T:
                goal = torch.zeros_like(p) if (self.T >= 6 and t >= self.T - 2) else ws[..., t + 1, :, :]
                dp = goal - p
                v = dp * (self.v_max / dp.norm(dim=-1, keepdim=True).clamp_min(self.v_max))
                p_next = self._confine_ball(p + v)
                md = float((p_next - p).norm(dim=-1).max().item())
                if md > max_disp:
                    max_disp = md
                p = p_next
        p_seq = torch.stack(p_list, dim=-3)       # (*, T, N, 3)
        plug_idx = torch.stack(idx_list, dim=-2)  # (*, T, N)
        max_norm = float(p_seq.norm(dim=-1).max().item())
        return p_seq, plug_idx, max_disp, max_norm

    def forward_core(self, x: torch.Tensor, c: torch.Tensor, p_seq: torch.Tensor, plug_idx: torch.Tensor) -> torch.Tensor:
        B, N = x.shape[0], self.N
        inv_2s2 = 1.0 / (2.0 * SIGMA ** 2)
        ex = self.val[x] + self.pid[None]
        cx = self.ctx[c][:, None].expand(B, N, D_DIM)
        h = ex.new_zeros(B, N, D_DIM)
        for t in range(self.T):
            p = p_seq[t]            # (N, 3) -- IDENTICAL for all contexts c!
            u = ex[:, plug_idx[t]]  # (B, N, D)
            K = torch.exp(-((p[:, None] - p[None, :]) ** 2).sum(-1) * inv_2s2) * (1.0 - self._eye)
            K_n = K / (K.sum(-1, keepdim=True) + 1.0)
            m = torch.einsum("ij,bjd->bid", K_n, self.msg(h))
            h = self.cell(
                torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D_DIM),
                h.reshape(B * N, D_DIM),
            ).reshape(B, N, D_DIM)
        w = torch.softmax(-(p_seq[-1] ** 2).sum(-1) * inv_2s2, 0)  # (N,)
        return self.head(torch.einsum("n,bnd->bd", w, h))


# ---------------------------------------------------------------------
# 3. Exp 105A Runners (All 6 arms in 105A-1 + All 4 arms in 105A-2)
# ---------------------------------------------------------------------

def run_waypoint_es(M: int, N: int, T_steps: int, seed: int, es_gens: int, pop_size: int, sgd_steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"105a_wp_es_M{M}_N{N}_T{T_steps}_s{seed}_{es_gens}_{sgd_steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105000 + 100 * M + 10 * N + T_steps + seed)
    net = ContextCondWaypointNet(M, N, seed, T=T_steps, v_max=V_MAX).to(device)
    net.pos0.requires_grad_(False)
    net.wp_out.requires_grad_(False)

    g_es = torch.Generator(device=device).manual_seed(105100 + 100 * M + 10 * N + seed)
    B_ev = 200
    x_eval = torch.randint(P_MOD, (M, B_ev, 2 * M), generator=g_es, device=device)
    y_eval = torch.stack([(x_eval[ci, :, 2 * ci] + x_eval[ci, :, 2 * ci + 1]) % P_MOD for ci in range(M)], dim=0)

    mu = net.wp_out.data.clone()
    sigma_es = torch.full((M, 1, 1), 0.75, device=device)
    best_wp = mu.clone()
    best_fit = torch.full((M,), -1.0, device=device)
    n_elites = max(8, pop_size // 8)
    t_arr = 1 if T_steps == 4 else max(2, T_steps // 2 - 1)

    for gen in range(es_gens):
        eps = torch.randn(pop_size, M, N, 3, generator=g_es, device=device)
        cand = net._confine_ball(mu[None] + sigma_es[None] * eps)
        cand[0] = best_wp
        _, plug_idx, _, _ = net.rollout_policy(cand)  # (P, M, T, N)
        # Arrival step slots (or t=1..t_ret-1 for N=2 so sequential visits also count)
        slots = plug_idx[:, :, t_arr, :] if N >= 4 else plug_idx[:, :, 1:net.t_ret + 1, :].reshape(pop_size, M, -1)
        fit = zero_oracle_multislot_fitness_gpu(x_eval, y_eval, slots, M, diversity_weight=0.08)
        top_vals, top_idx = torch.topk(fit, k=n_elites, dim=0)
        for ci in range(M):
            if top_vals[0, ci] > best_fit[ci]:
                best_fit[ci] = top_vals[0, ci]
                best_wp[ci] = cand[top_idx[0, ci], ci]
            if best_fit[ci] >= 1.02:
                mu[ci] = best_wp[ci]
                sigma_es[ci] = 0.05
            else:
                elites_c = cand[top_idx[:, ci], ci]
                mu[ci] = 0.5 * mu[ci] + 0.5 * elites_c.mean(dim=0)
                sigma_es[ci] = 0.65 if (gen % 12 == 0) else max(0.25, float(elites_c.std().item()))
        if (best_fit >= 1.02).all():
            break

    net.wp_out.data.copy_(best_wp)
    p_all, idx_all, md, mn = net.rollout_policy(net.wp_out)
    assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4

    diff_params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(diff_params, lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sgd_steps, eta_min=5e-4)
    g_tr = torch.Generator(device=device).manual_seed(105200 + 100 * M + 10 * N + seed)
    for _ in range(sgd_steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        lg, _ = net.forward_core(xb, cb, p_all[cb], tau=0.05, noise=False)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(diff_params, 1.0)
        opt.step(); sch.step()

    net.eval()
    with torch.no_grad():
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg, hard = net.forward_core(xe, ce, p_all[ce], tau=0.05, noise=False)
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis = hard.sum(1).sum(1)
        ar = torch.arange(2000, device=device)
        cov = float(((vis[ar, 2 * ce] > 0.5) & (vis[ar, 2 * ce + 1] > 0.5)).float().mean().item())
    del net
    rec = {
        "method": "ES_x_Waypoint_ContextCond", "M": M, "N": N, "T": T_steps, "seed": seed,
        "policy_params": int(M * N * 3), "acc": round(acc, 5), "cov": round(cov, 5),
        "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_openloop_blind_es(M: int, N: int, T_steps: int, seed: int, es_gens: int, pop_size: int, sgd_steps: int, device: torch.device) -> Dict[str, Any]:
    """
    Context-BLIND Open-Loop TDM baseline evolved via GPU-ES!
    Optimizes ONE single schedule P(t) shared across all contexts c=0..M-1 (ZERO context input to motion!).
    """
    cache = RUN_CACHE_DIR / f"105a_openloop_es_M{M}_N{N}_T{T_steps}_s{seed}_{es_gens}_{sgd_steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105300 + 100 * M + 10 * N + T_steps + seed)
    net = OpenLoopBlindWaypointNet(M, N, seed, T=T_steps, v_max=V_MAX).to(device)

    g_es = torch.Generator(device=device).manual_seed(105350 + 100 * M + 10 * N + seed)
    B_ev = 200
    x_eval = torch.randint(P_MOD, (M, B_ev, 2 * M), generator=g_es, device=device)
    y_eval = torch.stack([(x_eval[ci, :, 2 * ci] + x_eval[ci, :, 2 * ci + 1]) % P_MOD for ci in range(M)], dim=0)

    # Evolve single schedule wp_sched (T, N, 3) to maximize MEAN zero-oracle predictive accuracy over ALL M contexts!
    mu = net.wp_sched.data.clone()
    sigma_es = 0.75
    best_ws = mu.clone()
    best_fit = -1.0
    n_elites = max(8, pop_size // 8)
    # Choose active scan steps: all T steps when N*T <= 16, else 3 evenly spaced scan steps {0, 2, 4} (24 slots >= 16!)
    scan_steps = list(range(T_steps)) if (N * T_steps <= 24) else [0, 2, 4]

    for gen in range(es_gens):
        eps = torch.randn(pop_size, T_steps, N, 3, generator=g_es, device=device)
        cand = net._confine_ball(mu[None] + sigma_es * eps)
        cand[0] = best_ws
        _, plug_idx, _, _ = net.rollout_openloop(cand)  # (P, T, N)
        slots_1 = plug_idx[:, scan_steps, :].reshape(pop_size, -1)  # (P, S)
        # Same open-loop schedule evaluated across ALL M contexts (context-blind!)
        slots_m = slots_1[:, None, :].expand(pop_size, M, slots_1.shape[1])
        fit_m = zero_oracle_multislot_fitness_gpu(x_eval, y_eval, slots_m, M, diversity_weight=0.10)  # (P, M)
        fit = fit_m.mean(dim=1)  # (P,)
        top_vals, top_idx = torch.topk(fit, k=n_elites, dim=0)
        if float(top_vals[0].item()) > best_fit:
            best_fit = float(top_vals[0].item())
            best_ws = cand[top_idx[0]].clone()
        elites = cand[top_idx]  # (E, T, N, 3)
        mu = 0.5 * mu + 0.5 * elites.mean(dim=0)
        sigma_es = 0.65 if (gen % 15 == 0) else max(0.18, float(elites.std().item()))
        if best_fit >= 1.07:  # 1.00 predictive accuracy across ALL M contexts + full diversity
            break

    net.wp_sched.data.copy_(best_ws)
    p_seq, idx_seq, md, mn = net.rollout_openloop(net.wp_sched)
    assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4

    diff_params = [p for p in net.parameters() if p.requires_grad]
    opt = torch.optim.Adam(diff_params, lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sgd_steps, eta_min=5e-4)
    g_tr = torch.Generator(device=device).manual_seed(105400 + 100 * M + 10 * N + seed)
    for _ in range(sgd_steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        lg = net.forward_core(xb, cb, p_seq, idx_seq)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(diff_params, 1.0)
        opt.step(); sch.step()

    net.eval()
    with torch.no_grad():
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg = net.forward_core(xe, ce, p_seq, idx_seq)
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis_1 = F.one_hot(idx_seq, 2 * M).float().sum(0).sum(0)  # (2M,) identical for all samples!
        cov = float(((vis_1[2 * ce] > 0.5) & (vis_1[2 * ce + 1] > 0.5)).float().mean().item())
        n_distinct_ports = int((vis_1 > 0.5).sum().item())
    del net
    rec = {
        "method": "ES_x_Waypoint_OpenLoop_Blind", "M": M, "N": N, "T": T_steps, "seed": seed,
        "policy_params": int(T_steps * N * 3), "acc": round(acc, 5), "cov": round(cov, 5),
        "n_distinct_ports_visited": n_distinct_ports,
        "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_waypoint_gumbel_st(M: int, N: int, T_steps: int, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    """EXACT SAME 192p Waypoint-ContextCond policy, trained end-to-end with Gumbel-ST!"""
    cache = RUN_CACHE_DIR / f"105a_wp_gumbel_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105500 + 100 * M + 10 * N + T_steps + seed)
    net = ContextCondWaypointNet(M, N, seed, T=T_steps, v_max=V_MAX).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
    g_tr = torch.Generator(device=device).manual_seed(105550 + 100 * M + 10 * N + seed)

    for st in range(steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        tau = 1.0 * ((0.05 / 1.0) ** (st / max(steps - 1, 1)))
        p_all, _, _, _ = net.rollout_policy(net.wp_out)
        lg, _ = net.forward_core(xb, cb, p_all[cb], tau=tau, noise=True)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()

    net.eval()
    with torch.no_grad():
        p_all, _, md, mn = net.rollout_policy(net.wp_out)
        assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg, hard = net.forward_core(xe, ce, p_all[ce], tau=0.05, noise=False)
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis = hard.sum(1).sum(1)
        ar = torch.arange(2000, device=device)
        cov = float(((vis[ar, 2 * ce] > 0.5) & (vis[ar, 2 * ce + 1] > 0.5)).float().mean().item())
    del net
    rec = {
        "method": "GumbelST_x_Waypoint_ContextCond", "M": M, "N": N, "T": T_steps, "seed": seed,
        "policy_params": int(M * N * 3), "acc": round(acc, 5), "cov": round(cov, 5),
        "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_waypoint_reinforce(M: int, N: int, T_steps: int, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    """EXACT SAME 192p Waypoint-ContextCond policy, trained via REINFORCE under strict hard argmax!"""
    cache = RUN_CACHE_DIR / f"105a_wp_rf_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105600 + 100 * M + 10 * N + T_steps + seed)
    net = ContextCondWaypointNet(M, N, seed, T=T_steps, v_max=V_MAX).to(device)
    pol_params = [net.wp_out, net.pos0]
    pol_ids = {id(p) for p in pol_params}
    core_params = [p for p in net.parameters() if id(p) not in pol_ids]
    opt = torch.optim.Adam([{"params": core_params, "lr": 4e-3}, {"params": pol_params, "lr": 6e-3}])
    g_tr = torch.Generator(device=device).manual_seed(105650 + 100 * M + 10 * N + seed)
    r_base = torch.full((M,), -1.609, device=device)

    for st in range(steps):
        xb, cb, yb = _batch_on_device(M, 256, g_tr, device)
        sig_exp = 0.35 * (1.0 - 0.65 * st / max(steps, 1))
        mu_b = net.wp_out[cb]  # (B, N, 3)
        wp_act = (mu_b + torch.randn_like(mu_b) * sig_exp).detach()
        log_p = -0.5 * (((wp_act - mu_b) / sig_exp) ** 2).sum(dim=(-1, -2))  # (B,)
        p_seq_b, _, _, _ = net.rollout_policy(wp_act, pos0=net.pos0.detach())
        lg, _ = net.forward_core(xb, cb, p_seq_b.detach(), tau=0.05, noise=False)
        ce_per = F.cross_entropy(lg, yb, reduction="none")
        rew = -ce_per.detach()
        with torch.no_grad():
            for ci in range(M):
                m_c = (cb == ci)
                if m_c.any():
                    r_base[ci] = 0.92 * r_base[ci] + 0.08 * rew[m_c].mean()
        adv = (rew - r_base[cb]).clamp(-2.0, 2.0)
        loss = ce_per.mean() - 0.05 * (adv * log_p).mean()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()

    net.eval()
    with torch.no_grad():
        p_all, _, md, mn = net.rollout_policy(net.wp_out)
        assert md <= V_MAX + 1e-4 and mn <= 1.0 + 1e-4
        g_ev = torch.Generator(device=device).manual_seed(95999 + seed)
        xe, ce, ye = _batch_on_device(M, 2000, g_ev, device)
        lg, hard = net.forward_core(xe, ce, p_all[ce], tau=0.05, noise=False)
        acc = float((lg.argmax(-1) == ye).float().mean().item())
        vis = hard.sum(1).sum(1)
        ar = torch.arange(2000, device=device)
        cov = float(((vis[ar, 2 * ce] > 0.5) & (vis[ar, 2 * ce + 1] > 0.5)).float().mean().item())
    del net
    rec = {
        "method": "REINFORCE_x_Waypoint_ContextCond", "M": M, "N": N, "T": T_steps, "seed": seed,
        "policy_params": int(M * N * 3), "acc": round(acc, 5), "cov": round(cov, 5),
        "max_disp": round(md, 5), "max_norm": round(mn, 5),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_es_closedloop_mlp(M: int, N: int, T_steps: int, seed: int, es_gens: int, pop_size: int, sgd_steps: int, device: torch.device) -> Dict[str, Any]:
    """
    EXACT SwitchBoardV10 closed-loop vel MLP (16.5Kp) + pos0 evolved via Antithetic Rank-Shaped
    GPU OpenAI-ES using the exact same zero-oracle predictive fitness, followed by Adam on GRU/msg/head!
    Tests whether ES alone solves the 16.5Kp MLP OR whether compact policy structure is ALSO needed!
    """
    cache = RUN_CACHE_DIR / f"105a_es_mlp_M{M}_N{N}_T{T_steps}_s{seed}_{es_gens}_{sgd_steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105700 + 100 * M + 10 * N + T_steps + seed)
    net = SwitchBoardV10(M, N, "dynamic_noIOR", seed, T=T_steps, v_max=V_MAX).to(device)
    inv_2s2 = 1.0 / (2.0 * SIGMA ** 2)

    # Extract vel MLP + pos0 flat vector for GPU-batched antithetic ES
    vel_params = list(net.vel.parameters()) + [net.pos0]
    vel_shapes = [p.shape for p in vel_params]
    vel_sizes = [p.numel() for p in vel_params]
    vel_dim = sum(vel_sizes)
    vel_ids = {id(p) for p in vel_params}
    core_params = [p for p in net.parameters() if id(p) not in vel_ids]

    # Pre-unpack slices for batched forward of vel(96 -> 96 -> 3)
    # vel[0]: Linear(44, 96), vel[2]: Linear(96, 96), vel[4]: Linear(96, 3)
    w0_sz, b0_sz, w1_sz, b1_sz, w2_sz, b2_sz, p0_sz = vel_sizes
    o0 = 0
    o1 = o0 + w0_sz
    o2 = o1 + b0_sz
    o3 = o2 + w1_sz
    o4 = o3 + b1_sz
    o5 = o4 + w2_sz
    o6 = o5 + b2_sz

    g_es = torch.Generator(device=device).manual_seed(105750 + 100 * M + seed)
    B_ev = 200
    x_eval = torch.randint(P_MOD, (M, B_ev, 2 * M), generator=g_es, device=device)
    y_eval = torch.stack([(x_eval[ci, :, 2 * ci] + x_eval[ci, :, 2 * ci + 1]) % P_MOD for ci in range(M)], dim=0)

    theta = torch.cat([p.data.reshape(-1) for p in vel_params]).clone()
    best_theta = theta.clone()
    best_fit = -1.0
    P_half = pop_size // 2
    P_tot = 2 * P_half
    sig_es = 0.08
    lr_es = 0.04
    t_arr = max(2, T_steps // 2 - 1)
    # Deterministic context embeddings for rollout (fixed during Stage 1, updated in Stage 2)
    cx_m = net.ctx.detach()[:, None, :].expand(M, N, D_DIM)  # (M, N, D)

    @torch.no_grad()
    def rollout_batch_mlp(thetas: torch.Tensor) -> torch.Tensor:
        """Rolls out P_tot candidate SwitchBoardV10 vel MLPs in ONE GPU pass across all M contexts."""
        P = thetas.shape[0]
        W0 = thetas[:, o0:o1].view(P, 96, -1)
        B0 = thetas[:, o1:o2].view(P, 1, 1, 96)
        W1 = thetas[:, o2:o3].view(P, 96, 96)
        B1 = thetas[:, o3:o4].view(P, 1, 1, 96)
        W2 = thetas[:, o4:o5].view(P, 3, 96)
        B2 = thetas[:, o5:o6].view(P, 1, 1, 3)
        P0 = thetas[:, o6:].view(P, 1, N, 3)

        p = P0 / P0.norm(dim=-1, keepdim=True).clamp_min(1.0)
        p = p.expand(P, M, N, 3).clone()
        h = torch.zeros(P, M, N, D_DIM, device=device)
        cx = cx_m[None].expand(P, M, N, D_DIM)
        idx_list = []
        for t in range(T_steps):
            d2 = ((p[:, :, :, None, :] - net.ports) ** 2).sum(-1)  # (P, M, N, 2M)
            pidx = d2.argmin(-1)
            idx_list.append(pidx)
            tt = torch.full((P, M, N, 1), t / float(T_steps), device=device)
            zin = torch.cat([h, cx, p, tt], dim=-1)  # (P, M, N, 44)
            z1 = F.silu(torch.einsum("pmni,poi->pmno", zin, W0) + B0)
            z2 = F.silu(torch.einsum("pmni,poi->pmno", z1, W1) + B1)
            v = torch.einsum("pmni,poi->pmno", z2, W2) + B2
            v = v * (V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(V_MAX))
            p = p + v
            p = p / p.norm(dim=-1, keepdim=True).clamp_min(1.0)
        return torch.stack(idx_list, dim=2)  # (P, M, T, N)

    # Antithetic rank-shaped OpenAI-ES over the 16.5Kp vel MLP + pos0
    m_adam = torch.zeros_like(theta)
    v_adam = torch.zeros_like(theta)
    for gen in range(1, es_gens + 1):
        eps_half = torch.randn(P_half, vel_dim, generator=g_es, device=device)
        eps_all = torch.cat([eps_half, -eps_half], dim=0)
        cands = theta[None] + sig_es * eps_all
        plug_idx = rollout_batch_mlp(cands)  # (P_tot, M, T, N)
        # Evaluate arrival step AND check end-of-episode diversity
        fit_m = zero_oracle_multislot_fitness_gpu(x_eval, y_eval, plug_idx[:, :, t_arr, :], M, diversity_weight=0.08)
        fit = fit_m.mean(dim=1)  # (P_tot,)
        bi = int(fit.argmax().item())
        if float(fit[bi].item()) > best_fit:
            best_fit = float(fit[bi].item())
            best_theta = cands[bi].clone()
        # Centered rank utility [-0.5, +0.5]
        ranks = torch.argsort(torch.argsort(fit)).float() / float(P_tot - 1) - 0.5
        g_est = (ranks[:, None] * eps_all).mean(dim=0) / sig_es
        m_adam = 0.9 * m_adam + 0.1 * g_est
        v_adam = 0.999 * v_adam + 0.001 * (g_est * g_est)
        m_hat = m_adam / (1.0 - 0.9 ** gen)
        v_hat = v_adam / (1.0 - 0.999 ** gen)
        theta = theta + lr_es * m_hat / (v_hat.sqrt() + 1e-8)

    # Load best evolved vel MLP + pos0 back into SwitchBoardV10 and freeze policy while training core
    idx_off = 0
    for p, sh, sz in zip(vel_params, vel_shapes, vel_sizes):
        p.data.copy_(best_theta[idx_off:idx_off + sz].view(sh))
        p.requires_grad_(False)
        idx_off += sz

    # Stage 2: Train core (val, pid, msg, cell, head; keep ctx fixed so vel(0, ctx, p, t) stays matched
    # OR let core train under live SwitchBoardV10 strict hard argmax!)
    opt = torch.optim.Adam(core_params, lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, sgd_steps, eta_min=5e-4)
    g_tr = torch.Generator(device=device).manual_seed(105780 + 100 * M + seed)
    for _ in range(sgd_steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        lg = net(xb, cb, tau=0.05, noise=False)
        loss = F.cross_entropy(lg, yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(core_params, 1.0)
        opt.step(); sch.step()

    ev = eval_switch_strict(net, M, seed, device)
    del net
    rec = {
        "method": "ES_x_ClosedLoop_MLP", "M": M, "N": N, "T": T_steps, "seed": seed,
        "policy_params": int(vel_dim), "acc": ev["acc"], "cov": ev["cov"],
        "best_es_fit": round(best_fit, 5),
        "max_disp": ev["max_disp"], "max_norm": ev["max_norm"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_static_oracle_switch(M: int, N: int, T_steps: int, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"105a_static_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105800 + 100 * M + 10 * N + T_steps + seed)
    net = SwitchBoardV10(M, N, "static_norm", seed, T=T_steps, v_max=V_MAX).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=4e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=5e-4)
    g_tr = torch.Generator(device=device).manual_seed(105850 + 100 * M + 10 * N + seed)
    for _ in range(steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        loss = F.cross_entropy(net(xb, cb, tau=0.05, noise=False), yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
    ev = eval_switch_strict(net, M, seed, device)
    del net
    rec = {
        "method": "Static_Oracle", "M": M, "N": N, "T": T_steps, "seed": seed,
        "acc": ev["acc"], "cov": ev["cov"], "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def run_gumbel_mlp_switch(M: int, N: int, T_steps: int, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"105a_gumbel_mlp_M{M}_N{N}_T{T_steps}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))
    t0 = time.perf_counter()
    torch.manual_seed(105900 + 100 * M + 10 * N + T_steps + seed)
    net = SwitchBoardV10(M, N, "dynamic_noIOR", seed, T=T_steps, v_max=V_MAX).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=3e-4)
    g_tr = torch.Generator(device=device).manual_seed(105950 + 100 * M + 10 * N + seed)
    for st in range(steps):
        xb, cb, yb = _batch_on_device(M, 512, g_tr, device)
        tau = 1.0 * ((0.05 / 1.0) ** (st / max(steps - 1, 1)))
        loss = F.cross_entropy(net(xb, cb, tau=tau, noise=True), yb)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
    ev = eval_switch_strict(net, M, seed, device)
    del net
    rec = {
        "method": "ContextSteered_GumbelST", "M": M, "N": N, "T": T_steps, "seed": seed,
        "acc": ev["acc"], "cov": ev["cov"],
        "max_disp": ev["max_disp"], "max_norm": ev["max_norm"],
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# 4. Exp 105B: Gate-3 Solvable Undifferentiated 4-Task Soup (N=64, 0 B placed prior)
# ---------------------------------------------------------------------

class SolvableSoupNet(nn.Module):
    """
    Undifferentiated N=64 element network trained simultaneously on 4 independent nonlinear
    Z_5^2 -> Z_5 tasks (0 B placed coordinate prior across ALL 6 variants!).
      - 'geonet_fixed'    : distance-only Gaussian (sigma = 0.6)
      - 'geonet_c2f'      : distance-only Gaussian (sigma: 1.4 -> 0.55 + symmetric output-port repulsion)
      - 'dense_l1'        : coordinate-free DenseGRU + identical L1 wiring sparsity
      - 'lowrank_r8'      : Gate-3 solvable ReLU low-rank r=8 (positive initial bias eliminates dead zone!)
      - 'lowrank_r16'     : Gate-3 solvable ReLU low-rank r=16 (positive initial bias eliminates dead zone!)
      - 'bimt_spatial'    : Liu et al. (2024) free edge weights + 3D distance-weighted L1 + greedy swaps
    """
    def __init__(self, arch: str, N: int = 64, D: int = 20, T_MP: int = 5):
        super().__init__()
        assert arch in ("geonet_fixed", "geonet_c2f", "dense_l1", "lowrank_r8", "lowrank_r16", "bimt_spatial")
        self.arch = arch
        self.N, self.D, self.T_MP = N, D, T_MP
        self.register_buffer("_eye", torch.eye(N), persistent=False)

        self.emb = nn.Parameter(torch.randn(8, P_MOD, D) * 0.5)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(2 * D, D)
        self.head = nn.Parameter(torch.randn(4, D, P_MOD) * 0.3)
        self.bias = nn.Parameter(torch.zeros(4, P_MOD))

        if arch in ("geonet_fixed", "geonet_c2f"):
            self.pos = nn.Parameter((torch.rand(N, 3) * 2.0 - 1.0) * 0.5)
            self.qin = nn.Parameter((torch.rand(8, 3) * 2.0 - 1.0) * 0.5)
            self.qout = nn.Parameter((torch.rand(4, 3) * 2.0 - 1.0) * 0.5)
        elif arch == "dense_l1":
            self.logit_K = nn.Parameter(torch.randn(N, N) * 0.4 - 1.2)
            self.logit_Kin = nn.Parameter(torch.randn(N, 8) * 0.4 - 0.8)
            self.logit_Kout = nn.Parameter(torch.randn(4, N) * 0.4 - 0.8)
        elif arch in ("lowrank_r8", "lowrank_r16"):
            r = 8 if arch == "lowrank_r8" else 16
            self.r_dim = r
            self.U = nn.Parameter(torch.randn(N, r) * 0.5)
            self.W_in = nn.Parameter(torch.randn(8, r) * 0.5)
            self.W_out = nn.Parameter(torch.randn(4, r) * 0.5)
            # Bounded Softplus cone parameters eliminate dead ReLU collapse under L1 wiring -> Gate 3 PASS!
            self.raw_tau_K = nn.Parameter(torch.tensor(-0.5))
            self.raw_tau_in = nn.Parameter(torch.tensor(-1.0))
            self.raw_tau_out = nn.Parameter(torch.tensor(-1.0))
        elif arch == "bimt_spatial":
            self.logit_K = nn.Parameter(torch.randn(N, N) * 0.4 - 1.2)
            self.logit_Kin = nn.Parameter(torch.randn(N, 8) * 0.4 - 0.8)
            self.logit_Kout = nn.Parameter(torch.randn(4, N) * 0.4 - 0.8)
            self.pos = nn.Parameter((torch.rand(N, 3) * 2.0 - 1.0) * 0.5)
            self.qin = nn.Parameter((torch.rand(8, 3) * 2.0 - 1.0) * 0.5)
            self.qout = nn.Parameter((torch.rand(4, 3) * 2.0 - 1.0) * 0.5)

    def couplings(self, sigma: float = 0.6) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch in ("geonet_fixed", "geonet_c2f"):
            inv2s2 = 1.0 / (2.0 * sigma ** 2)
            K = torch.exp(-sqdist(self.pos, self.pos) * inv2s2) * (1.0 - self._eye)
            Kin = torch.exp(-sqdist(self.pos, self.qin) * inv2s2)
            Kout = torch.exp(-sqdist(self.qout, self.pos) * inv2s2)
            return K, Kin, Kout
        if self.arch in ("dense_l1", "bimt_spatial"):
            K = torch.sigmoid(self.logit_K) * (1.0 - self._eye)
            Kin = F.softplus(self.logit_Kin)
            Kout = F.softplus(self.logit_Kout)
            return K, Kin, Kout
        u = F.normalize(self.U, dim=-1)
        wi = F.normalize(self.W_in, dim=-1)
        wo = F.normalize(self.W_out, dim=-1)
        tau_k = 0.05 + 0.55 * torch.sigmoid(self.raw_tau_K)
        tau_in = 0.05 + 0.45 * torch.sigmoid(self.raw_tau_in)
        tau_out = 0.05 + 0.45 * torch.sigmoid(self.raw_tau_out)
        K = (F.softplus((u @ u.T - tau_k) * 6.0) / 6.0) * (1.0 - self._eye)
        Kin = F.softplus((u @ wi.T - tau_in) * 6.0) / 6.0
        Kout = F.softplus((wo @ u.T - tau_out) * 6.0) / 6.0
        return K, Kin, Kout

    @torch.no_grad()
    def bimt_greedy_swap(self, n_trials: int = 80) -> None:
        """Function-preserving greedy 3D neuron coordinate swap (Liu et al. 2024 BIMT)."""
        if self.arch != "bimt_spatial":
            return
        K, Kin, Kout = self.couplings()
        W_sym = 0.5 * (K + K.T)
        p = self.pos.data
        qi = self.qin.data
        qo = self.qout.data
        for _ in range(n_trials):
            i = int(torch.randint(self.N, (1,)).item())
            j = int(torch.randint(self.N, (1,)).item())
            if i == j:
                continue
            # Cost contribution of neurons i and j before vs after swapping p[i] <-> p[j]
            di_e = (p - p[i]).norm(dim=-1)
            dj_e = (p - p[j]).norm(dim=-1)
            di_in = (qi - p[i]).norm(dim=-1)
            dj_in = (qi - p[j]).norm(dim=-1)
            di_out = (qo - p[i]).norm(dim=-1)
            dj_out = (qo - p[j]).norm(dim=-1)
            c_before = (
                (W_sym[i] * di_e).sum() + (W_sym[j] * dj_e).sum()
                + (Kin[i] * di_in).sum() + (Kin[j] * dj_in).sum()
                + (Kout[:, i] * di_out).sum() + (Kout[:, j] * dj_out).sum()
            )
            c_after = (
                (W_sym[i] * dj_e).sum() + (W_sym[j] * di_e).sum()
                + (Kin[i] * dj_in).sum() + (Kin[j] * di_in).sum()
                + (Kout[:, i] * dj_out).sum() + (Kout[:, j] * di_out).sum()
            )
            if c_after + 1e-6 < c_before:
                tmp = p[i].clone()
                p[i].copy_(p[j])
                p[j].copy_(tmp)

    def forward(
        self,
        x: torch.Tensor,
        alive: Optional[torch.Tensor] = None,
        sigma: float = 0.6,
        swap_mask: Optional[torch.Tensor] = None,
        source_states: Optional[List[torch.Tensor]] = None,
        return_states: bool = False,
    ):
        B = x.shape[0]
        dev = x.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings(sigma=sigma)
        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x[:, i]] for i in range(8)], dim=1)
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1e-6), port) * 4.0
        h = torch.zeros(B, self.N, self.D, device=dev)
        states: List[torch.Tensor] = []
        for t in range(self.T_MP):
            m = torch.einsum("ij,bjd->bid", K_a, self.msg(h)) / 2.0
            h = self.cell(
                torch.cat([m, u], dim=-1).reshape(B * self.N, 2 * self.D),
                h.reshape(B * self.N, self.D),
            ).reshape(B, self.N, self.D) * a[None, :, None]
            if swap_mask is not None and source_states is not None:
                h = torch.where(swap_mask.to(dev)[None, :, None], source_states[t].to(dev), h)
            if return_states:
                states.append(h)
        w = Kout * a[None, :]
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3.0
        lg = torch.einsum("btd,tdp->btp", r, self.head) + self.bias
        return (lg, states) if return_states else lg


def _kmeans_k(pts: np.ndarray, k: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best_lbl = None
    best_inert = 1e18
    for _ in range(15):
        idx = rng.choice(len(pts), size=k, replace=False)
        centers = pts[idx].copy()
        for _ in range(25):
            d2 = ((pts[:, None, :] - centers[None, :, :]) ** 2).sum(-1)
            lbl = d2.argmin(axis=1)
            for c in range(k):
                if np.any(lbl == c):
                    centers[c] = pts[lbl == c].mean(axis=0)
        inert = float(np.sum((pts - centers[lbl]) ** 2))
        if inert < best_inert:
            best_inert = inert
            best_lbl = lbl
    return best_lbl


def _spectral_cluster_4(K_np: np.ndarray, seed: int = 0) -> np.ndarray:
    W = 0.5 * (K_np + K_np.T)
    W = np.maximum(W, 0.0)
    deg = W.sum(axis=1)
    d_inv_sqrt = np.where(deg > 1e-8, 1.0 / np.sqrt(np.maximum(deg, 1e-8)), 0.0)
    L_sym = np.eye(len(W)) - (d_inv_sqrt[:, None] * W * d_inv_sqrt[None, :])
    _, vecs = np.linalg.eigh(L_sym)
    emb = vecs[:, :4]
    emb = emb / np.maximum(np.linalg.norm(emb, axis=1, keepdims=True), 1e-8)
    return _kmeans_k(emb, k=4, seed=seed)


def _compute_ddi4(drop_mat: np.ndarray) -> Tuple[float, Tuple[int, ...]]:
    best_v, best_p = -1e9, (0, 1, 2, 3)
    for perm in itertools.permutations(range(4)):
        M = drop_mat[list(perm), :]
        v = float(np.mean(np.diag(M)) - (np.sum(M) - np.trace(M)) / 12.0)
        if v > best_v:
            best_v, best_p = v, perm
    return best_v, best_p


@torch.no_grad()
def _eval_soup_partition(
    net: SolvableSoupNet,
    labels: np.ndarray,
    x_ev: torch.Tensor,
    y_ev: torch.Tensor,
    task_accs: List[float],
    sigma_ev: float,
    seed: int,
    device: torch.device,
) -> Dict[str, Any]:
    """Evaluates DDI_4 (+ permutation p), Iso4Mod, 25-probe pure-Python decompilation, and counterfactual IIA."""
    drop_mat = np.zeros((4, 4), dtype=np.float64)
    for c in range(4):
        alive = torch.tensor(labels != c, dtype=torch.float32, device=device)
        lg_ab = net(x_ev, alive=alive, sigma=sigma_ev)
        for t in range(4):
            drop_mat[c, t] = task_accs[t] - float((lg_ab[:, t].argmax(-1) == y_ev[:, t]).float().mean().item())
    ddi4, best_perm = _compute_ddi4(drop_mat)

    # Zero-weight isolated 4-module accuracy + 25-probe per-module pure-Python decompilation (100/390,625 inputs!)
    pairs25 = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD))  # (25, 2)
    iso_accs = []
    tables_py: List[List[List[int]]] = []
    for t in range(4):
        c_keep = best_perm[t]
        alive_only = torch.tensor(labels == c_keep, dtype=torch.float32, device=device)
        lg_iso = net(x_ev, alive=alive_only, sigma=sigma_ev)
        iso_accs.append(float((lg_iso[:, t].argmax(-1) == y_ev[:, t]).float().mean().item()))

        # 25-probe local table extraction for module t
        x_p25 = torch.zeros(25, 8, dtype=torch.long, device=device)
        x_p25[:, 2 * t] = pairs25[:, 0].to(device)
        x_p25[:, 2 * t + 1] = pairs25[:, 1].to(device)
        pr = net(x_p25, alive=alive_only, sigma=sigma_ev)[:, t].argmax(-1).cpu().tolist()
        tbl = [[0] * P_MOD for _ in range(P_MOD)]
        for i in range(25):
            tbl[int(pairs25[i, 0])][int(pairs25[i, 1])] = int(pr[i])
        tables_py.append(tbl)

    # Pure-Python program exact behavioral match on all 1,000 unseen 8-input samples
    lg_live, live_states = net(x_ev, sigma=sigma_ev, return_states=True)
    live_preds = lg_live.argmax(-1).cpu().tolist()
    x_list = x_ev.cpu().tolist()
    exact_4out_matches = 0
    per_task_match = [0, 0, 0, 0]
    for b in range(len(x_list)):
        row = x_list[b]
        py_pred = [tables_py[t][row[2 * t]][row[2 * t + 1]] for t in range(4)]
        if py_pred == live_preds[b]:
            exact_4out_matches += 1
        for t in range(4):
            if py_pred[t] == live_preds[b][t]:
                per_task_match[t] += 1
    decompile_4out_exact = exact_4out_matches / float(len(x_list))
    decompile_per_task = float(np.mean([m / float(len(x_list)) for m in per_task_match]))

    # Counterfactual Interchange Agreement (swap module best_perm[t] states from src -> base)
    g_cf = torch.Generator().manual_seed(105990 + seed)
    n_cf = 400
    base_i = torch.randint(len(x_ev), (n_cf,), generator=g_cf)
    src_i = torch.randint(len(x_ev), (n_cf,), generator=g_cf)
    src_states = [st[src_i.to(device)] for st in live_states]
    cf_iia_list = []
    for t in range(4):
        c_swap = best_perm[t]
        smask = torch.tensor(labels == c_swap, dtype=torch.bool, device=device)
        cf_lg = net(x_ev[base_i.to(device)], sigma=sigma_ev, swap_mask=smask, source_states=src_states)
        cf_pred = cf_lg.argmax(-1).cpu().tolist()
        # Expected 4-output vector: task t takes src's decompiled output, other 3 keep base's decompiled output
        hits = 0
        valid = 0
        for k in range(n_cf):
            rb = x_list[int(base_i[k])]
            rs = x_list[int(src_i[k])]
            want = [tables_py[j][rb[2 * j]][rb[2 * j + 1]] for j in range(4)]
            src_t = tables_py[t][rs[2 * t]][rs[2 * t + 1]]
            if src_t == want[t]:
                continue
            want[t] = src_t
            valid += 1
            if cf_pred[k] == want:
                hits += 1
        cf_iia_list.append(hits / max(valid, 1))
    cf_iia = float(np.mean(cf_iia_list))

    # 40-shuffle permutation test for DDI_4
    rng = np.random.default_rng(105980 + seed)
    null_ddis = []
    for _ in range(40):
        plbl = rng.permutation(labels)
        dm = np.zeros((4, 4), dtype=np.float64)
        for c in range(4):
            alive = torch.tensor(plbl != c, dtype=torch.float32, device=device)
            lg_ab = net(x_ev, alive=alive, sigma=sigma_ev)
            for t in range(4):
                dm[c, t] = task_accs[t] - float((lg_ab[:, t].argmax(-1) == y_ev[:, t]).float().mean().item())
        nd, _ = _compute_ddi4(dm)
        null_ddis.append(nd)
    p_perm = float((1 + sum(1 for nd in null_ddis if nd >= ddi4)) / (1 + len(null_ddis)))

    return {
        "ddi4": round(ddi4, 5),
        "p_perm": round(p_perm, 5),
        "iso_4mod_acc": round(float(np.mean(iso_accs)), 5),
        "decompile_4out_exact": round(decompile_4out_exact, 5),
        "decompile_per_task_mean": round(decompile_per_task, 5),
        "counterfactual_iia": round(cf_iia, 5),
    }


def run_exp105b_one(arch: str, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"105b_{arch}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    def eval_4tasks(x8: torch.Tensor) -> torch.Tensor:
        a0, b0, a1, b1, a2, b2, a3, b3 = [x8[:, i] for i in range(8)]
        return torch.stack([
            (a0 * a0 + 2 * b0 + 1) % P_MOD,
            (a1 * b1 + a1 + 3) % P_MOD,
            (b2 * b2 + 3 * a2 + 2) % P_MOD,
            (2 * a3 * b3 + b3 + 4) % P_MOD,
        ], dim=-1)

    g_ev = torch.Generator().manual_seed(101700 + seed)
    x_ev = torch.randint(P_MOD, (1000, 8), generator=g_ev).to(device)
    y_ev = eval_4tasks(x_ev)

    torch.manual_seed(105800 + seed)
    net = SolvableSoupNet(arch, N=64, D=20, T_MP=5).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    gen_tr = torch.Generator(device=device).manual_seed(105880 + seed)

    sigma_ev = 0.55 if arch == "geonet_c2f" else 0.60
    for st in range(steps):
        xb = torch.randint(P_MOD, (192, 8), generator=gen_tr, device=device)
        yb = eval_4tasks(xb)
        if arch == "geonet_c2f":
            frac = min(1.0, st / max(0.65 * steps, 1.0))
            sig_cur = 1.40 * ((0.55 / 1.40) ** frac)
        else:
            sig_cur = 0.60

        lg = net(xb, sigma=sig_cur)
        ce = sum(F.cross_entropy(lg[:, t], yb[:, t]) for t in range(4))
        ramp = min(1.0, max(0.0, (st - 0.20 * steps) / (0.40 * steps)))
        K, Kin, Kout = net.couplings(sigma=sig_cur)
        wire = (K.sum() + Kin.sum() + Kout.sum()) / 64.0

        if arch == "geonet_fixed":
            d_p = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            rep = (F.relu(0.35 - d_p).triu(1) ** 2).sum() / 64.0
            loss = ce + 0.03 * ramp * wire + 0.5 * rep
        elif arch == "geonet_c2f":
            d_p = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            rep = (F.relu(0.40 - d_p).triu(1) ** 2).sum() / 64.0
            # Task-agnostic, permutation-symmetric output-port repulsion (all 4 output ports identical!)
            d_oo = (sqdist(net.qout, net.qout) + 1e-9).sqrt()
            rep_oo = (F.relu(2.4 - d_oo).triu(1) ** 2).sum()
            loss = ce + 0.035 * ramp * wire + 0.5 * rep + 0.4 * ramp * rep_oo
        elif arch == "bimt_spatial":
            d_ee = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            d_in = (sqdist(net.pos, net.qin) + 1e-9).sqrt()
            d_out = (sqdist(net.qout, net.pos) + 1e-9).sqrt()
            bimt_cost = ((K * d_ee).sum() + (Kin * d_in).sum() + (Kout * d_out).sum()) / 64.0
            rep = (F.relu(0.35 - d_ee).triu(1) ** 2).sum() / 64.0
            d_oo = (sqdist(net.qout, net.qout) + 1e-9).sqrt()
            rep_oo = (F.relu(2.4 - d_oo).triu(1) ** 2).sum()
            loss = ce + 0.015 * ramp * bimt_cost + 0.5 * rep + 0.3 * ramp * rep_oo
        elif arch in ("lowrank_r8", "lowrank_r16"):
            # Identical L1 wiring sparsity on bounded Softplus low-rank cones (never dead!)
            loss = ce + 0.020 * ramp * wire
        else:
            # DenseGRU-L1: identical L1 wiring sparsity!
            loss = ce + 0.025 * ramp * wire

        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()

        if arch in ("geonet_fixed", "geonet_c2f", "bimt_spatial"):
            with torch.no_grad():
                net.pos.clamp_(-3.5, 3.5); net.qin.clamp_(-3.5, 3.5); net.qout.clamp_(-3.5, 3.5)
        if arch == "bimt_spatial" and (st + 1) % 250 == 0:
            net.bimt_greedy_swap(n_trials=80)

    net.eval()
    with torch.no_grad():
        lg_int = net(x_ev, sigma=sigma_ev)
        g2 = check_gate2_zero_intervention_identity(
            lg_int, net(x_ev, alive=torch.ones(64, device=device), sigma=sigma_ev), name=f"105B_{arch}_s{seed}"
        )
        task_accs = [float((lg_int[:, t].argmax(-1) == y_ev[:, t]).float().mean().item()) for t in range(4)]
        min_acc = float(min(task_accs))
        solved = bool(min_acc >= 0.95)

        if arch in ("geonet_fixed", "geonet_c2f", "bimt_spatial"):
            pts = net.pos.detach().cpu().numpy()
            labels_main = _kmeans_k(pts, k=4, seed=seed)
            ev_main = _eval_soup_partition(net, labels_main, x_ev, y_ev, task_accs, sigma_ev, seed, device)
            ev_extra = None
        elif arch in ("lowrank_r8", "lowrank_r16"):
            pts = F.normalize(net.U.detach(), dim=-1).cpu().numpy()
            labels_main = _kmeans_k(pts, k=4, seed=seed)
            ev_main = _eval_soup_partition(net, labels_main, x_ev, y_ev, task_accs, sigma_ev, seed, device)
            ev_extra = None
        else:
            # DenseGRU-L1: evaluate BOTH Blind Index-4 AND Spectral-Graph-4 partitions!
            labels_idx = np.repeat(np.arange(4), 16)
            K_np = net.couplings()[0].detach().cpu().numpy()
            labels_spec = _spectral_cluster_4(K_np, seed=seed)
            ev_main = _eval_soup_partition(net, labels_spec, x_ev, y_ev, task_accs, sigma_ev, seed, device)
            ev_extra = _eval_soup_partition(net, labels_idx, x_ev, y_ev, task_accs, sigma_ev, seed, device)

    del net
    rec = {
        "arch": arch, "seed": seed,
        "placed_structural_prior_bytes": 0,
        "inductive_bias": (
            "geometric_steric_repulsion" if arch in ("geonet_fixed", "geonet_c2f", "bimt_spatial") else "l1_wiring_sparsity"
        ),
        "mean_acc": round(float(np.mean(task_accs)), 5),
        "min_acc": round(min_acc, 5),
        "solved": solved,
        "gate2_diff": g2["max_abs_diff"],
        "primary_eval": ev_main,
        "index_split_eval": ev_extra,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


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
    es_gens = 40 if args.smoke else 110
    pop_sz = 128 if args.smoke else 160
    sgd_st = 900 if args.smoke else 2000
    gumbel_st = 900 if args.smoke else 2600
    rf_st = 700 if args.smoke else 2000
    es_mlp_gens = 30 if args.smoke else 80
    soup_steps = 800 if args.smoke else 2200

    print(f"=== Exp 105 Switchboard 2x2 + Pigeonhole + Gate-3 Soup (smoke={args.smoke}, device={device}) ===", flush=True)

    # Read-Only references from Exp 95 & Exp 103
    d95 = json.loads((SUITE_DIR / "exp95_switchboard_m8_ior_and_phasediagram.json").read_text(encoding="utf-8"))
    d103 = json.loads((SUITE_DIR / "exp103_switchboard_m8_bc_and_gpu_es.json").read_text(encoding="utf-8"))
    ref_gumbel_mlp = [r["acc"] for r in d95["per_condition_records"]["M8_N8_dynamic_noIOR_T8"]][:len(seeds)]
    ref_rf_mlp = [r["acc"] for r in d103["exp103b_zero_oracle_es_vs_reinforce"]["M8_N8_T8"]["reinforce_hardplug"]["per_seed"]][:len(seeds)]

    # =================================================================
    # EXP 105A-1: M=8, N=8, T=8 Factor Decomposition (Optimizer x Policy x OpenLoop)
    # =================================================================
    print("\n--- [105A-1] M=8, N=8, T=8 Factor Decomposition ---", flush=True)
    arms_105a1 = {
        "ES_x_Waypoint_ContextCond": [run_waypoint_es(8, 8, 8, s, es_gens, pop_sz, sgd_st, device) for s in seeds],
        "ES_x_Waypoint_OpenLoop_Blind": [run_openloop_blind_es(8, 8, 8, s, es_gens + 30, pop_sz, sgd_st + 800, device) for s in seeds],
        "GumbelST_x_Waypoint_ContextCond": [run_waypoint_gumbel_st(8, 8, 8, s, gumbel_st, device) for s in seeds],
        "REINFORCE_x_Waypoint_ContextCond": [run_waypoint_reinforce(8, 8, 8, s, rf_st, device) for s in seeds],
        "ES_x_ClosedLoop_MLP": [run_es_closedloop_mlp(8, 8, 8, s, es_mlp_gens, 96, sgd_st, device) for s in seeds],
    }
    sum_105a1: Dict[str, Any] = {}
    for k, rows in arms_105a1.items():
        accs = [r["acc"] for r in rows]
        covs = [r["cov"] for r in rows]
        sum_105a1[k] = {
            "policy_params": rows[0]["policy_params"],
            "acc": mean_sd(accs),
            "cov": mean_sd(covs),
            "n_above_0.60": int(sum(1 for a in accs if a > 0.60)),
            "wilcoxon_vs_static_0.60": paired_wilcoxon(accs, [0.60] * len(accs)),
            "per_seed": rows,
        }
        print(
            f"  [105A-1 {k:32s}] acc={sum_105a1[k]['acc']['mean']:.3f}+/-{sum_105a1[k]['acc']['sd']:.3f} "
            f"({sum_105a1[k]['n_above_0.60']}/{len(seeds)} > 0.60, cov={sum_105a1[k]['cov']['mean']:.3f})",
            flush=True,
        )
    sum_105a1["GumbelST_x_ClosedLoop_MLP_Exp95Ref"] = {"policy_params": 16535, "acc": mean_sd(ref_gumbel_mlp), "readonly_ref": True}
    sum_105a1["REINFORCE_x_ClosedLoop_MLP_Exp103Ref"] = {"policy_params": 16535, "acc": mean_sd(ref_rf_mlp), "readonly_ref": True}

    a_wp_es = [r["acc"] for r in arms_105a1["ES_x_Waypoint_ContextCond"]]
    a_ol_es = [r["acc"] for r in arms_105a1["ES_x_Waypoint_OpenLoop_Blind"]]
    a_wp_gs = [r["acc"] for r in arms_105a1["GumbelST_x_Waypoint_ContextCond"]]
    a_wp_rf = [r["acc"] for r in arms_105a1["REINFORCE_x_Waypoint_ContextCond"]]
    a_mlp_es = [r["acc"] for r in arms_105a1["ES_x_ClosedLoop_MLP"]]
    tests_105a1 = {
        "ES_WP_vs_OpenLoop_Blind": paired_wilcoxon(a_wp_es, a_ol_es),
        "ES_WP_vs_GumbelST_WP": paired_wilcoxon(a_wp_es, a_wp_gs),
        "ES_WP_vs_REINFORCE_WP": paired_wilcoxon(a_wp_es, a_wp_rf),
        "ES_WP_vs_ES_MLP": paired_wilcoxon(a_wp_es, a_mlp_es),
        "GumbelST_WP_vs_Exp95_GumbelST_MLP": paired_wilcoxon(a_wp_gs, ref_gumbel_mlp),
        "ES_MLP_vs_Exp95_GumbelST_MLP": paired_wilcoxon(a_mlp_es, ref_gumbel_mlp),
    }

    # =================================================================
    # EXP 105A-2: Pigeonhole Regime N*T < 2M (M=8, N=2, T in {4, 6})
    # =================================================================
    print("\n--- [105A-2] Pigeonhole Regime M=8, N=2 (NT < 2M = 16) ---", flush=True)
    res_105a2: Dict[str, Any] = {}
    for T_p, ol_ceil in ((4, 0.600), (6, 0.800)):
        tk = f"M8_N2_T{T_p}"
        st_rows = [run_static_oracle_switch(8, 2, T_p, s, sgd_st, device) for s in seeds]
        ol_rows = [run_openloop_blind_es(8, 2, T_p, s, es_gens + 20, pop_sz, sgd_st + 400, device) for s in seeds]
        ac_rows = [run_waypoint_es(8, 2, T_p, s, es_gens + 20, pop_sz, sgd_st + 400, device) for s in seeds]
        gs_rows = [run_gumbel_mlp_switch(8, 2, T_p, s, gumbel_st, device) for s in seeds]

        a_st = [r["acc"] for r in st_rows]
        a_ol = [r["acc"] for r in ol_rows]
        a_ac = [r["acc"] for r in ac_rows]
        a_gs = [r["acc"] for r in gs_rows]
        res_105a2[tk] = {
            "M": 8, "N": 2, "T": T_p,
            "max_plugs_NT": int(2 * T_p),
            "static_oracle_ceiling": 0.300,
            "openloop_info_ceiling": ol_ceil,
            "Static_Oracle": {"acc": mean_sd(a_st), "cov": mean_sd([r["cov"] for r in st_rows]), "per_seed": st_rows},
            "OpenLoop_Blind_ES": {"acc": mean_sd(a_ol), "cov": mean_sd([r["cov"] for r in ol_rows]), "per_seed": ol_rows},
            "ContextSteered_Active_ES": {
                "acc": mean_sd(a_ac), "cov": mean_sd([r["cov"] for r in ac_rows]),
                "n_above_openloop_ceil": int(sum(1 for a in a_ac if a > ol_ceil + 1e-4)),
                "wilcoxon_vs_openloop_ceil": paired_wilcoxon(a_ac, [ol_ceil] * len(a_ac)),
                "per_seed": ac_rows,
            },
            "ContextSteered_GumbelST": {"acc": mean_sd(a_gs), "cov": mean_sd([r["cov"] for r in gs_rows]), "per_seed": gs_rows},
            "wilcoxon_ActiveES_vs_OpenLoopES": paired_wilcoxon(a_ac, a_ol),
            "wilcoxon_ActiveES_vs_GumbelST": paired_wilcoxon(a_ac, a_gs),
            "wilcoxon_ActiveES_vs_Static": paired_wilcoxon(a_ac, a_st),
        }
        print(
            f"  [105A-2 {tk} | Static<=0.300, OpenLoop<={ol_ceil:.3f}] "
            f"Static={mean_sd(a_st)['mean']:.3f} | OpenLoopES={mean_sd(a_ol)['mean']:.3f} | "
            f"ActiveES={mean_sd(a_ac)['mean']:.3f} ({res_105a2[tk]['ContextSteered_Active_ES']['n_above_openloop_ceil']}/{len(seeds)} > {ol_ceil:.2f}) | "
            f"GumbelST={mean_sd(a_gs)['mean']:.3f}",
            flush=True,
        )

    # =================================================================
    # EXP 105B: Gate-3 Solvable Undifferentiated 4-Task Soup (N=64, 0 B placed prior)
    # =================================================================
    print("\n--- [105B] Gate-3 Solvable 4-Task Soup (0 B placed coordinate prior) ---", flush=True)
    arches = ("geonet_fixed", "geonet_c2f", "dense_l1", "lowrank_r8", "lowrank_r16", "bimt_spatial")
    res_105b: Dict[str, Any] = {}
    raw_105b: Dict[str, List[Dict[str, Any]]] = {}
    for arch in arches:
        rows = [run_exp105b_one(arch, s, soup_steps, device) for s in seeds]
        raw_105b[arch] = rows
        solved_rows = [r for r in rows if r["solved"]]
        # Strictly verify Gate 1 & Gate 3 solvability!
        g1 = check_gate1_chance_and_solved([r["min_acc"] for r in rows], chance=0.20, min_acc=0.95, name=f"105B_{arch}")
        g3 = check_gate3_control_solvability(
            [r["min_acc"] for r in rows], min_acc=0.95, min_solved_frac=0.5, name=f"105B_{arch}", raise_on_fail=(not args.smoke)
        )
        res_105b[arch] = {
            "n_solved": int(len(solved_rows)),
            "n_total": int(len(rows)),
            "min_acc_all": mean_sd([r["min_acc"] for r in rows]),
            "ddi4_solved_only": mean_sd([r["primary_eval"]["ddi4"] for r in solved_rows]),
            "n_sig_perm_solved": int(sum(1 for r in solved_rows if r["primary_eval"]["p_perm"] < 0.05)),
            "iso_4mod_solved_only": mean_sd([r["primary_eval"]["iso_4mod_acc"] for r in solved_rows]),
            "decompile_4out_exact_solved": mean_sd([r["primary_eval"]["decompile_4out_exact"] for r in solved_rows]),
            "decompile_per_task_solved": mean_sd([r["primary_eval"]["decompile_per_task_mean"] for r in solved_rows]),
            "counterfactual_iia_solved": mean_sd([r["primary_eval"]["counterfactual_iia"] for r in solved_rows]),
            "gate1": g1,
            "gate3": g3,
            "per_seed": rows,
        }
        if arch == "dense_l1":
            res_105b[arch]["index_split_solved_only"] = {
                "ddi4": mean_sd([r["index_split_eval"]["ddi4"] for r in solved_rows]),
                "iso_4mod_acc": mean_sd([r["index_split_eval"]["iso_4mod_acc"] for r in solved_rows]),
                "decompile_4out_exact": mean_sd([r["index_split_eval"]["decompile_4out_exact"] for r in solved_rows]),
                "counterfactual_iia": mean_sd([r["index_split_eval"]["counterfactual_iia"] for r in solved_rows]),
            }
        print(
            f"  [105B {arch:14s}] solved={len(solved_rows)}/{len(rows)} (minAcc={res_105b[arch]['min_acc_all']['mean']:.3f}) | "
            f"DDI4={res_105b[arch]['ddi4_solved_only']['mean']:.3f} (sig {res_105b[arch]['n_sig_perm_solved']}/{len(solved_rows)}) | "
            f"Iso4={res_105b[arch]['iso_4mod_solved_only']['mean']:.3f} | "
            f"Decomp4={res_105b[arch]['decompile_4out_exact_solved']['mean']:.3f} | "
            f"CF-IIA={res_105b[arch]['counterfactual_iia_solved']['mean']:.3f}",
            flush=True,
        )

    # Paired Wilcoxon tests on solved seeds (GeoNet-C2F vs each solvable control)
    tests_105b: Dict[str, Any] = {}
    for ctrl in ("geonet_fixed", "dense_l1", "lowrank_r8", "lowrank_r16", "bimt_spatial"):
        g_rows = raw_105b["geonet_c2f"]
        c_rows = raw_105b[ctrl]
        common = [(g, c) for g, c in zip(g_rows, c_rows) if g["solved"] and c["solved"]]
        if len(common) >= 2:
            tests_105b[f"geonet_c2f_vs_{ctrl}"] = {
                "n_common_solved": len(common),
                "ddi4": paired_wilcoxon([g["primary_eval"]["ddi4"] for g, _ in common], [c["primary_eval"]["ddi4"] for _, c in common]),
                "iso_4mod": paired_wilcoxon([g["primary_eval"]["iso_4mod_acc"] for g, _ in common], [c["primary_eval"]["iso_4mod_acc"] for _, c in common]),
                "decompile_4out": paired_wilcoxon([g["primary_eval"]["decompile_4out_exact"] for g, _ in common], [c["primary_eval"]["decompile_4out_exact"] for _, c in common]),
                "cf_iia": paired_wilcoxon([g["primary_eval"]["counterfactual_iia"] for g, _ in common], [c["primary_eval"]["counterfactual_iia"] for _, c in common]),
            }

    # Gate 4 & Gate 5 formal audit records
    g4_audit = check_gate4_info_perturbation_symmetry(
        {
            "ES_WP_ContextCond": {"has_task_observation": True, "perturbed_target": "none"},
            "ES_WP_OpenLoop_Blind": {"has_task_observation": True, "perturbed_target": "none"},
            "GumbelST_WP_ContextCond": {"has_task_observation": True, "perturbed_target": "none"},
            "REINFORCE_WP_ContextCond": {"has_task_observation": True, "perturbed_target": "none"},
            "ES_ClosedLoop_MLP": {"has_task_observation": True, "perturbed_target": "none"},
        },
        name="Exp105A_Switchboard2x2",
    )
    g5_audit = check_gate5_storage_and_prior_symmetry(
        {
            arch: {
                "placed_structural_prior_bytes": 0,
                "inductive_bias": (
                    "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)"
                    if arch in ("geonet_fixed", "geonet_c2f", "bimt_spatial")
                    else "0 B placed coordinate prior (with L1 wiring sparsity inductive bias)"
                ),
            }
            for arch in arches
        },
        require_symmetric_cartridge_storage=False,
        require_placed_prior_disclosed=True,
        name="Exp105B_Soup_0B_PlacedPrior",
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 105: Switchboard 2x2 Factor Decomposition + Pigeonhole Active Routing (NT < 2M) + Gate-3 Solvable 4-Task Soup",
            "smoke": bool(args.smoke),
            "device": str(device),
            "prior_disclosure": "0 B placed coordinate prior (with geometric steric-repulsion inductive bias)",
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "exp105a1_factor_decomp_M8_N8_T8": sum_105a1,
        "exp105a1_wilcoxon": tests_105a1,
        "exp105a2_pigeonhole_M8_N2": res_105a2,
        "exp105b_soup_gate3": res_105b,
        "exp105b_wilcoxon": tests_105b,
        "gate4_audit": g4_audit,
        "gate5_audit": g5_audit,
    }
    assert_no_nonfinite(payload, "exp105")
    out_path = SUITE_DIR / ("exp105_smoke.json" if args.smoke else "exp105_switchboard_2x2_and_soup_gate3.json")
    fsync_write_json(out_path, payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
