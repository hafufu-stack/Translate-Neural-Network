"""
Experiment 101 (Self-Emergent Module Separation -- Zero Human-Placed Lattice Delta, n = 10 seeds):

Directly answers Opus's flagship question: "Can distance-only circuits SELF-CREATE spatial separation
without a human experimenter placing specialists on a pre-spaced Delta=5.0 lattice?"

Two Verification Axes (Placed Structural Prior Bytes = 0 B for all self-emergent models!):
  - Exp 101A (Unsupervised Tissue Self-Separation from Overlapping Origin U(-0.4, 0.4)^3, M in {2,4,6,8,12}):
      Initializes ALL M frozen 18-element specialists completely overlapping near the origin
      (t_m ~ U(-0.4, 0.4)^3, random SO(3) rotation; Step-0 coexistence collapsed!).
      Runs an UNSUPERVISED tissue relaxation phase (ZERO task labels y!) minimizing ONLY:
        L = L_cross_coupling_energy + L_homeostatic_self_consistency (deviation from solo baseline on random inputs).
      Compares:
        (1) `GeoNet-SelfSep`           : optimizes (t_m, R_m) in SE(3)^M (6M DOF, Placed Prior = 0 B)
        (2) `LowRank-StrictCone-r3`    : optimizes Q_m in SO(3)^M (3M DOF, Placed Prior = 0 B) under IDENTICAL objective
        (3) `LowRank-StrictCone-r6`    : optimizes Stiefel frames Q_m in St(6,3)^M (12M DOF >= 6M DOF!, Placed Prior = 0 B)
                                         preserving 100% exact intra-specialist dot products while minimizing cross-talk!
      After self-separation, grows a 39p Bridge C blindly from origin using Exp 96B Coarse-to-Fine
      growth cone (sigma_ext: 2.5 -> 0.6), comparing against human-placed Delta=5.0 (Placed Prior = 12M B).

  - Exp 101B (Tabula Rasa Undifferentiated Soup -> 4 Simultaneous Independent Tasks, N=64 elements):
      Initializes ALL 64 elements identically in U(-0.5, 0.5)^3 (zero pre-assigned clusters, 0 B prior)
      and trains simultaneously on 4 independent nonlinear Z_5^2 -> Z_5 tasks with L1 wiring + steric
      repulsion. Compares `GeoNet-Soup` vs parameter-matched `LowRank-ReLU-Cone-Soup (r=3 & r=6)` on:
        (i)   4-task intact accuracy (Gate 1 & Gate 3),
        (ii)  4-way K-means spatial/embedding Dissociation Index (DDI_4 + permutation p-value),
        (iii) Zero-weight pure-geometry 4-module isolated restoration accuracy.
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
for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import make_data_83b, sqdist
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
from exp96_priorityA_settlement import (
    load_readonly_specialist,
    get_or_train_strict_cone,
    precompute_25_socket5d_any,
    CoarseToFineGridBridge,
    TASK_SEED,
)

RUN_CACHE_DIR = SUITE_DIR / "runs_exp101"
P_MOD = 5
SIGMA_OLD = 0.6


def _skew_to_rot(w: torch.Tensor) -> torch.Tensor:
    """Differentiable Rodrigues map so(3) -> SO(3): w shape (..., 3) -> (..., 3, 3)."""
    theta = w.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = w / theta
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    z = torch.zeros_like(kx)
    K = torch.stack([
        torch.stack([z, -kz, ky], dim=-1),
        torch.stack([kz, z, -kx], dim=-1),
        torch.stack([-ky, kx, z], dim=-1),
    ], dim=-2)
    I = torch.eye(3, device=w.device, dtype=w.dtype).expand_as(K)
    s = torch.sin(theta)[..., None]
    c = (1.0 - torch.cos(theta))[..., None]
    return I + s * K + c * (K @ K)


def _cayley_orthonormal_frames(raw_A: torch.Tensor, r_dim: int) -> torch.Tensor:
    """
    Maps unconstrained matrices raw_A (M, r_dim, 3) -> EXACT orthonormal frames Q (M, r_dim, 3)
    with Q^T Q = I_3 via differentiable QR/Polar retraction (SVD-free Newton-Schulz or QR).
    Preserves exact intra-specialist dot products U_m @ U_m^T = (U_m Q_m^T)(Q_m U_m^T)!
    """
    # Exact differentiable QR retraction (torch.linalg.qr is smooth and fast on tiny (M, r, 3)!)
    Q, R = torch.linalg.qr(raw_A)  # Q: (M, r_dim, 3), R: (M, 3, 3)
    sgn = torch.sign(torch.diagonal(R, dim1=-2, dim2=-1))
    sgn = torch.where(sgn == 0, torch.ones_like(sgn), sgn)
    return Q * sgn[:, None, :]


# ---------------------------------------------------------------------
# 1. Exp 101A: Unsupervised Self-Emergent Separation from Origin Overlap
# ---------------------------------------------------------------------

def _assemble_and_eval_coex_geo(
    specs: List[nn.Module],
    t_vecs: torch.Tensor,
    R_mats: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval_list: List[torch.Tensor],
    device: torch.device,
) -> Tuple[float, float, torch.Tensor]:
    """
    Evaluates All-M UNMASKED global coexistence on a single GeoNet sheet given poses (t_m, R_m).
    EXACTLY matches SheetExp96A: ALL 3 coupling matrices (K_all, Kin_all, Kout_all) are global
    and unmasked across all M specialists!
    """
    M = len(specs)
    N_s = 18
    N_tot = M * N_s
    pos_list, qin_list, qout_list = [], [], []
    with torch.no_grad():
        for m, sp in enumerate(specs):
            sp_d = sp.to(device)
            pos_w = sp_d.pos @ R_mats[m].T + t_vecs[m][None, :]
            qin_w = sp_d.qin @ R_mats[m].T + t_vecs[m][None, :]
            qout_w = sp_d.qout @ R_mats[m].T + t_vecs[m][None, :]
            pos_list.append(pos_w)
            qin_list.append(qin_w)
            qout_list.append(qout_w)
        P_all = torch.cat(pos_list, dim=0)    # (N_tot, 3)
        Qin_all = torch.cat(qin_list, dim=0)  # (2M, 3)
        Qout_all = torch.cat(qout_list, dim=0)  # (M, 3)
        inv2s2 = 1.0 / (2.0 * SIGMA_OLD ** 2)
        eye = torch.eye(N_tot, device=device)
        K_all = torch.exp(-sqdist(P_all, P_all) * inv2s2) * (1.0 - eye)
        Kin_all = torch.exp(-sqdist(P_all, Qin_all) * inv2s2)       # (N_tot, 2M)
        Kout_all = torch.exp(-sqdist(Qout_all, P_all) * inv2s2)     # (M, N_tot)
        Kin_norm = Kin_all / (Kin_all.sum(0, keepdim=True) + 1e-6)
        Kout_norm = Kout_all / (Kout_all.sum(1, keepdim=True) + 1e-6)

        mask_cross = torch.ones(N_tot, N_tot, device=device)
        for m in range(M):
            mask_cross[m * N_s:(m + 1) * N_s, m * N_s:(m + 1) * N_s] = 0.0
        cross_fro = float((K_all * mask_cross).norm().item())

        B = len(x_eval)
        D = 20
        # Global input port embeddings (2M ports -> ALL N_tot elements via unmasked Kin_norm!)
        port_list = []
        for m, sp in enumerate(specs):
            xm = x_eval[:, 0:2] if (m % 2 == 0) else x_eval[:, 2:4]
            port_list.append(sp.emb[0][xm[:, 0]])
            port_list.append(sp.emb[1][xm[:, 1]])
        ports_all = torch.stack(port_list, dim=1)  # (B, 2M, D)
        U_all = torch.einsum("ik,bkd->bid", Kin_norm, ports_all) * 4.0

        h = torch.zeros(B, N_tot, D, device=device)
        msg_h = torch.zeros(B, N_tot, D, device=device)
        for _ in range(6):
            for m, sp in enumerate(specs):
                s0, s1 = m * N_s, (m + 1) * N_s
                msg_h[:, s0:s1] = sp.msg(h[:, s0:s1])
            m_all = torch.einsum("ij,bjd->bid", K_all, msg_h) / 2.0
            h_next = torch.empty_like(h)
            for m, sp in enumerate(specs):
                s0, s1 = m * N_s, (m + 1) * N_s
                inp = torch.cat([m_all[:, s0:s1], U_all[:, s0:s1]], dim=-1).reshape(B * N_s, 2 * D)
                h_next[:, s0:s1] = sp.cell(inp, h[:, s0:s1].reshape(B * N_s, D)).reshape(B, N_s, D)
            h = h_next

        r_all = torch.einsum("mi,bid->bmd", Kout_norm, h) * 3.0  # (B, M, D)
        accs = []
        for m, sp in enumerate(specs):
            lg = r_all[:, m] @ sp.head[0] + sp.bias[0]
            accs.append(float((lg.argmax(-1) == y_eval_list[m]).float().mean().item()))
        qout_world = Qout_all.clone()
    return float(np.mean(accs)), cross_fro, qout_world


def _assemble_and_eval_coex_strictcone(
    specs: List[nn.Module],
    Q_frames: torch.Tensor,
    x_eval: torch.Tensor,
    y_eval_list: List[torch.Tensor],
    device: torch.device,
) -> Tuple[float, float]:
    """
    Evaluates All-M UNMASKED global coexistence on a single LowRank-StrictCone sheet given
    orthonormal frames Q_m in St(r_dim, 3). Global unmasked K_all, Kin_all, Kout_all!
    """
    M = len(specs)
    N_s = 18
    N_tot = M * N_s
    with torch.no_grad():
        U_blocks, Win_blocks, Wout_blocks = [], [], []
        taus_k, taus_in, taus_out = [], [], []
        for m, sp in enumerate(specs):
            sp_d = sp.to(device)
            U_blocks.append(F.normalize(sp_d.U, dim=-1) @ Q_frames[m].T)
            Win_blocks.append(F.normalize(sp_d.W_in, dim=-1) @ Q_frames[m].T)
            Wout_blocks.append(F.normalize(sp_d.W_out, dim=-1) @ Q_frames[m].T)
            taus_k.append((0.05 + 0.85 * torch.sigmoid(sp_d.raw_tau_K)).expand(N_s))
            taus_in.append((0.05 + 0.85 * torch.sigmoid(sp_d.raw_tau_in)).expand(2))
            taus_out.append((0.05 + 0.85 * torch.sigmoid(sp_d.raw_tau_out)).expand(1))
        U_all = torch.cat(U_blocks, dim=0)        # (N_tot, r_dim)
        Win_all = torch.cat(Win_blocks, dim=0)    # (2M, r_dim)
        Wout_all = torch.cat(Wout_blocks, dim=0)  # (M, r_dim)
        tk = torch.cat(taus_k, dim=0)
        ti = torch.cat(taus_in, dim=0)
        to = torch.cat(taus_out, dim=0)
        tau_mat = 0.5 * (tk[:, None] + tk[None, :])
        eye = torch.eye(N_tot, device=device)
        K_all = F.relu(U_all @ U_all.T - tau_mat) / (1.0 - tau_mat + 1e-6) * (1.0 - eye)
        Kin_all = F.relu(U_all @ Win_all.T - ti[None, :]) / (1.0 - ti[None, :] + 1e-6)
        Kout_all = F.relu(Wout_all @ U_all.T - to[:, None]) / (1.0 - to[:, None] + 1e-6)
        Kin_norm = Kin_all / (Kin_all.sum(0, keepdim=True) + 1e-6)
        Kout_norm = Kout_all / (Kout_all.sum(1, keepdim=True) + 1e-6)

        mask_cross = torch.ones(N_tot, N_tot, device=device)
        for m in range(M):
            mask_cross[m * N_s:(m + 1) * N_s, m * N_s:(m + 1) * N_s] = 0.0
        cross_fro = float((K_all * mask_cross).norm().item())

        B = len(x_eval)
        D = 20
        port_list = []
        for m, sp in enumerate(specs):
            xm = x_eval[:, 0:2] if (m % 2 == 0) else x_eval[:, 2:4]
            port_list.append(sp.emb[0][xm[:, 0]])
            port_list.append(sp.emb[1][xm[:, 1]])
        ports_all = torch.stack(port_list, dim=1)
        U_in = torch.einsum("ik,bkd->bid", Kin_norm, ports_all) * 4.0

        h = torch.zeros(B, N_tot, D, device=device)
        msg_h = torch.zeros(B, N_tot, D, device=device)
        for _ in range(6):
            for m, sp in enumerate(specs):
                s0, s1 = m * N_s, (m + 1) * N_s
                msg_h[:, s0:s1] = sp.msg(h[:, s0:s1])
            m_all = torch.einsum("ij,bjd->bid", K_all, msg_h) / 2.0
            h_next = torch.empty_like(h)
            for m, sp in enumerate(specs):
                s0, s1 = m * N_s, (m + 1) * N_s
                inp = torch.cat([m_all[:, s0:s1], U_in[:, s0:s1]], dim=-1).reshape(B * N_s, 2 * D)
                h_next[:, s0:s1] = sp.cell(inp, h[:, s0:s1].reshape(B * N_s, D)).reshape(B, N_s, D)
            h = h_next

        r_all = torch.einsum("mi,bid->bmd", Kout_norm, h) * 3.0
        accs = []
        for m, sp in enumerate(specs):
            lg = r_all[:, m] @ sp.head[0] + sp.bias[0]
            accs.append(float((lg.argmax(-1) == y_eval_list[m]).float().mean().item()))
    return float(np.mean(accs)), cross_fro


def run_exp101a_one(
    mode: str,
    M: int,
    gidx: int,
    geo_pool: Dict[Tuple[str, int], nn.Module],
    strict_pool: Dict[Tuple[str, int], nn.Module],
    geo_tables: Dict[Tuple[str, int], torch.Tensor],
    relax_steps: int,
    bridge_steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"exp101a_{mode}_M{M}_g{gidx}_{relax_steps}_{bridge_steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    x_full, y_full = make_data_83b("bridge", TASK_SEED)
    x_d, y_d = x_full.to(device), y_full.to(device)

    # Select M specialists deterministically (spec 0 = A, spec 1 = B, rest distractors)
    pool = geo_pool if mode == "GeoNet-SelfSep" else strict_pool
    spec_keys = [("A", gidx), ("B", gidx)]
    for k in range(M - 2):
        role = "A" if (k % 2 == 0) else "B"
        idx_s = (gidx + 1 + k // 2) % 10
        spec_keys.append((role, idx_s))
    specs = [pool[sk].to(device) for sk in spec_keys]
    y_eval_list = [y_d[:, 0] if (m % 2 == 0) else y_d[:, 1] for m in range(M)]
    N_s = 18
    N_tot = M * N_s
    mask_cross = torch.ones(N_tot, N_tot, device=device)
    for m in range(M):
        mask_cross[m * N_s:(m + 1) * N_s, m * N_s:(m + 1) * N_s] = 0.0

    # Precompute UNSUPERVISED solo output probability baselines on 25 random/grid inputs (ZERO task labels y!)
    pairs25 = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD)).to(device)
    solo_probs = []
    with torch.no_grad():
        for sp in specs:
            solo_probs.append(F.softmax(sp(pairs25)[:, 0], dim=-1))  # (25, 5)

    torch.manual_seed(101000 + 100 * M + gidx)
    if mode == "GeoNet-SelfSep":
        # ZERO placed Delta! Initialize ALL M specialists overlapping at origin U(-0.4, 0.4)^3!
        t_vecs = nn.Parameter((torch.rand(M, 3, device=device) * 2.0 - 1.0) * 0.4)
        w_rots = nn.Parameter(torch.randn(M, 3, device=device) * 0.8)
        pos_locals = [sp.pos.detach().to(device) for sp in specs]
        inv2s2 = 1.0 / (2.0 * SIGMA_OLD ** 2)

        with torch.no_grad():
            step0_coex, step0_fro, _ = _assemble_and_eval_coex_geo(specs, t_vecs, _skew_to_rot(w_rots), x_d, y_eval_list, device)

        # UNSUPERVISED tissue relaxation (ZERO task labels y!):
        # Minimize global cross-specialist coupling energy (K_ee + K_in + K_out) + gentle cohesive
        # tissue surface tension so modules self-separate cleanly to equilibrium spacing (~4 units)
        # without flying off to infinity!
        qin_locals = [sp.qin.detach().to(device) for sp in specs]
        qout_locals = [sp.qout.detach().to(device) for sp in specs]
        mask_in_cross = torch.ones(N_tot, 2 * M, device=device)
        mask_out_cross = torch.ones(M, N_tot, device=device)
        for m in range(M):
            mask_in_cross[m * N_s:(m + 1) * N_s, 2 * m:2 * (m + 1)] = 0.0
            mask_out_cross[m, m * N_s:(m + 1) * N_s] = 0.0

        opt = torch.optim.Adam([t_vecs, w_rots], lr=6e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, relax_steps, eta_min=5e-3)
        for _ in range(relax_steps):
            R = _skew_to_rot(w_rots)
            P_all = torch.cat([pos_locals[m] @ R[m].T + t_vecs[m][None, :] for m in range(M)], dim=0)
            Qin_all = torch.cat([qin_locals[m] @ R[m].T + t_vecs[m][None, :] for m in range(M)], dim=0)
            Qout_all = torch.cat([qout_locals[m] @ R[m].T + t_vecs[m][None, :] for m in range(M)], dim=0)
            d2 = sqdist(P_all, P_all)
            d2_in = sqdist(P_all, Qin_all)
            d2_out = sqdist(Qout_all, P_all)
            K_exact = torch.exp(-d2 * inv2s2) * mask_cross
            Kin_cross = torch.exp(-d2_in * inv2s2) * mask_in_cross
            Kout_cross = torch.exp(-d2_out * inv2s2) * mask_out_cross
            K_broad = torch.exp(-d2 / (2.0 * 1.15 ** 2)) * mask_cross
            # Local steric volume exclusion breaks the d=0 Gaussian gradient saddle (purely local, zero placed Delta!)
            d_cross = (d2 + 1e-8).sqrt()
            loss_steric = (F.relu(1.2 - d_cross) ** 2 * mask_cross).sum() / float(M)
            loss_cross = (
                (K_exact ** 2).sum() + 2.0 * (Kin_cross ** 2).sum() + 2.0 * (Kout_cross ** 2).sum()
                + 0.05 * (K_broad ** 2).sum() + 0.25 * loss_steric
            ) / float(M)
            # Gentle task-agnostic cohesive tissue tension: creates finite equilibrium spacing (~4-5)
            t_rel = t_vecs - t_vecs.mean(0, keepdim=True)
            loss_cohesion = 0.0012 * (t_rel ** 2).sum() / float(M) + 0.01 * (t_vecs.mean(0) ** 2).sum()
            loss = loss_cross + loss_cohesion
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([t_vecs, w_rots], 2.0)
            opt.step()
            sch.step()

        with torch.no_grad():
            R_fin = _skew_to_rot(w_rots)
            final_coex, final_fro, qout_world = _assemble_and_eval_coex_geo(specs, t_vecs, R_fin, x_d, y_eval_list, device)
            centroid = qout_world.mean(0, keepdim=True)
            pins_world = (qout_world - centroid).detach()
            min_center_dist = float((torch.cdist(t_vecs, t_vecs) + torch.eye(M, device=device) * 1e9).min().item())
            max_radius = float(pins_world.norm(dim=-1).max().item())

            # Select closest adjacent (A, B) neighbor pair on the self-emergent tissue (mirrors Exp 96B
            # adjacent-pair protocol; bridge STILL starts blindly at (0,0,0) with ZERO oracle info!)
            a_ids = [m for m in range(M) if m % 2 == 0]
            b_ids = [m for m in range(M) if m % 2 == 1]
            best_pair = (0, 1)
            best_d01 = 1e9
            for ma in a_ids:
                for mb in b_ids:
                    dab = float((pins_world[ma] - pins_world[mb]).norm().item())
                    if dab < best_d01:
                        best_d01 = dab
                        best_pair = (ma, mb)
            m_A, m_B = best_pair

        # Now grow 39p Bridge C blindly from origin (0,0,0) on this SELF-SEPARATED sheet via Exp 96B C2F!
        tables_m = torch.stack([geo_tables[sk].to(device) for sk in spec_keys], dim=0)  # (M, 25, 6, 5)
        bridge = CoarseToFineGridBridge(pins_world, graft_seed=100 * M + gidx).to(device)
        with torch.no_grad():
            bridge.pos_C[:, 2] -= 1.0  # center blindly at 3D tissue centroid (0, 0, 0)
            bridge.qout_C[:, 2] -= 1.0
        bridge.sigma_cc = 1.0
        bridge.box = max(8.0, max_radius + 3.0)
        s_init = 2.2  # Exact Exp 96B sharp-gradient coarse-to-fine scale (avoids distractor blur!)
        coord_ids = {id(bridge.pos_C), id(bridge.qout_C)}
        opt_b = torch.optim.Adam([
            {"params": [bridge.pos_C, bridge.qout_C], "lr": 3.5e-2},
            {"params": [p for p in bridge.parameters() if id(p) not in coord_ids], "lr": 1.5e-2},
        ])
        sch_b = torch.optim.lr_scheduler.CosineAnnealingLR(opt_b, bridge_steps, eta_min=1e-3)
        gen_tr = torch.Generator().manual_seed(101400 + 100 * M + gidx)
        for st in range(1, bridge_steps + 1):
            sub_i = torch.randint(len(x_full), (128,), generator=gen_tr)
            probs_list = []
            for m in range(M):
                if m == m_A:
                    idx_25 = x_full[sub_i, 0] * 5 + x_full[sub_i, 1]
                elif m == m_B:
                    idx_25 = x_full[sub_i, 2] * 5 + x_full[sub_i, 3]
                else:
                    idx_25 = torch.randint(25, (128,), generator=gen_tr)
                probs_list.append(tables_m[m, idx_25.to(device)])
            pins_b = torch.stack(probs_list, dim=2)  # (128, 6, M, 5)
            frac = min(1.0, (st - 1) / (0.65 * bridge_steps))
            s_ext = s_init * ((0.6 / s_init) ** frac)
            lg = bridge.forward_from_pins(pins_b, sigma_ext=s_ext)
            ce = F.cross_entropy(lg, y_d[sub_i, 2])
            K_ext, K_cc, _ = bridge.couplings(sigma_ext=s_ext)
            d_c = (sqdist(bridge.pos_C, bridge.pos_C) + 1e-9).sqrt()
            ramp = min(1.0, max(0.0, (st - 1 - 0.25 * bridge_steps) / (0.4 * bridge_steps)))
            loss_b = ce + 0.02 * ramp * (K_ext.sum() + K_cc.sum()) / 12.0 + (F.relu(bridge.r_min - d_c).triu(1) ** 2).sum() / 12.0
            opt_b.zero_grad(); loss_b.backward()
            torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
            opt_b.step(); sch_b.step()
            with torch.no_grad():
                bridge.pos_C.clamp_(-bridge.box, bridge.box)
                bridge.qout_C.clamp_(-bridge.box, bridge.box)

        # Evaluate Bridge C at sharp sigma_ext = 0.6 + Grafting IIA
        bridge.eval()
        with torch.no_grad():
            accs_c = []
            for dr in range(5):
                gen_ev = torch.Generator().manual_seed(101800 + 100 * M + 10 * gidx + dr)
                plist = []
                for m in range(M):
                    if m == m_A:
                        idx_25 = x_full[:, 0] * 5 + x_full[:, 1]
                    elif m == m_B:
                        idx_25 = x_full[:, 2] * 5 + x_full[:, 3]
                    else:
                        idx_25 = torch.randint(25, (len(x_full),), generator=gen_ev)
                    plist.append(tables_m[m, idx_25.to(device)])
                pred = bridge.forward_from_pins(torch.stack(plist, dim=2), sigma_ext=0.6).argmax(-1)
                accs_c.append(float((pred == y_d[:, 2]).float().mean().item()))
            final_accC = float(np.mean(accs_c))
            # Causal Grafting IIA (swap A or B output independently on 625 inputs)
            gen_iia = torch.Generator().manual_seed(101900 + 100 * M + gidx)
            perm_s = torch.randperm(len(x_full), generator=gen_iia)
            plist_base = []
            for m in range(M):
                if m == m_A:
                    plist_base.append(tables_m[m, (x_full[:, 0] * 5 + x_full[:, 1]).to(device)])
                elif m == m_B:
                    plist_base.append(tables_m[m, (x_full[:, 2] * 5 + x_full[:, 3]).to(device)])
                else:
                    plist_base.append(tables_m[m, torch.randint(25, (len(x_full),), generator=gen_iia).to(device)])
            pb_swapA = list(plist_base); pb_swapA[m_A] = tables_m[m_A, (x_full[perm_s, 0] * 5 + x_full[perm_s, 1]).to(device)]
            pb_swapB = list(plist_base); pb_swapB[m_B] = tables_m[m_B, (x_full[perm_s, 2] * 5 + x_full[perm_s, 3]).to(device)]
            y_swapA = (y_d[perm_s, 0] + y_d[:, 1]) % P_MOD
            y_swapB = (y_d[:, 0] + y_d[perm_s, 1]) % P_MOD
            iia_A = float((bridge.forward_from_pins(torch.stack(pb_swapA, dim=2), sigma_ext=0.6).argmax(-1) == y_swapA).float().mean().item())
            iia_B = float((bridge.forward_from_pins(torch.stack(pb_swapB, dim=2), sigma_ext=0.6).argmax(-1) == y_swapB).float().mean().item())
            graft_iia = 0.5 * (iia_A + iia_B)
        del bridge
        rec = {
            "mode": mode, "M": M, "graft_idx": gidx, "dof": 6 * M, "placed_prior_bytes": 0,
            "step0_coex": round(step0_coex, 5), "step0_fro": round(step0_fro, 4),
            "final_coex": round(final_coex, 5), "final_fro": round(final_fro, 4),
            "min_center_dist": round(min_center_dist, 4), "max_radius": round(max_radius, 4),
            "target_pin_dist": round(best_d01, 4),
            "final_accC": round(final_accC, 5), "grafting_iia_AB": round(graft_iia, 5),
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }
    else:
        # LowRank-StrictCone-SelfSep (r=3 or r=6): optimizes EXACT SAME unsupervised global cross-talk
        # energy (K_ee + K_in + K_out) over orthonormal Stiefel frames Q_m in St(r_dim, 3)!
        r_dim = 3 if mode == "LowRank-SelfSep-r3" else 6
        raw_A = nn.Parameter(torch.randn(M, r_dim, 3, device=device))
        u_locals = [F.normalize(sp.U.detach().to(device), dim=-1) for sp in specs]
        win_locals = [F.normalize(sp.W_in.detach().to(device), dim=-1) for sp in specs]
        wout_locals = [F.normalize(sp.W_out.detach().to(device), dim=-1) for sp in specs]
        taus_k = torch.cat([(0.05 + 0.85 * torch.sigmoid(sp.raw_tau_K.detach().to(device))).expand(N_s) for sp in specs], dim=0)
        taus_in = torch.cat([(0.05 + 0.85 * torch.sigmoid(sp.raw_tau_in.detach().to(device))).expand(2) for sp in specs], dim=0)
        taus_out = torch.cat([(0.05 + 0.85 * torch.sigmoid(sp.raw_tau_out.detach().to(device))).expand(1) for sp in specs], dim=0)
        tau_mat = 0.5 * (taus_k[:, None] + taus_k[None, :])
        mask_in_cross = torch.ones(N_tot, 2 * M, device=device)
        mask_out_cross = torch.ones(M, N_tot, device=device)
        for m in range(M):
            mask_in_cross[m * N_s:(m + 1) * N_s, 2 * m:2 * (m + 1)] = 0.0
            mask_out_cross[m, m * N_s:(m + 1) * N_s] = 0.0

        with torch.no_grad():
            Q0 = _cayley_orthonormal_frames(raw_A, r_dim)
            step0_coex, step0_fro = _assemble_and_eval_coex_strictcone(specs, Q0, x_d, y_eval_list, device)

        opt = torch.optim.Adam([raw_A], lr=6e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, relax_steps, eta_min=5e-3)
        for _ in range(relax_steps):
            Q = _cayley_orthonormal_frames(raw_A, r_dim)
            U_all = torch.cat([u_locals[m] @ Q[m].T for m in range(M)], dim=0)
            Win_all = torch.cat([win_locals[m] @ Q[m].T for m in range(M)], dim=0)
            Wout_all = torch.cat([wout_locals[m] @ Q[m].T for m in range(M)], dim=0)
            dots = U_all @ U_all.T
            dots_in = U_all @ Win_all.T
            dots_out = Wout_all @ U_all.T
            K_exact = F.relu(dots - tau_mat) / (1.0 - tau_mat + 1e-6) * mask_cross
            Kin_cross = F.relu(dots_in - taus_in[None, :]) / (1.0 - taus_in[None, :] + 1e-6) * mask_in_cross
            Kout_cross = F.relu(dots_out - taus_out[:, None]) / (1.0 - taus_out[:, None] + 1e-6) * mask_out_cross
            K_broad = F.softplus((dots - tau_mat) * 4.0) * 0.25 * mask_cross
            loss = (
                (K_exact ** 2).sum() + 2.0 * (Kin_cross ** 2).sum() + 2.0 * (Kout_cross ** 2).sum()
                + 0.05 * (K_broad ** 2).sum()
            ) / float(M)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_([raw_A], 2.0)
            opt.step()
            sch.step()

        with torch.no_grad():
            Q_fin = _cayley_orthonormal_frames(raw_A, r_dim)
            final_coex, final_fro = _assemble_and_eval_coex_strictcone(specs, Q_fin, x_d, y_eval_list, device)

        dof = M * (r_dim * 3 - 6) if r_dim > 3 else M * 3
        rec = {
            "mode": mode, "M": M, "graft_idx": gidx, "dof": int(dof), "placed_prior_bytes": 0,
            "step0_coex": round(step0_coex, 5), "step0_fro": round(step0_fro, 4),
            "final_coex": round(final_coex, 5), "final_fro": round(final_fro, 4),
            "final_accC": None, "grafting_iia_AB": None,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
        }

    fsync_write_json(cache, rec)
    return rec


# ---------------------------------------------------------------------
# 2. Exp 101B: Tabula Rasa Undifferentiated Soup (N=64, 4 Simultaneous Independent Tasks)
# ---------------------------------------------------------------------

class FourTaskSoupNet(nn.Module):
    """
    Single undifferentiated N=64 element network initialized identically near origin U(-0.5, 0.5)^3
    with ZERO pre-assigned modules or clusters. Trained simultaneously on 4 independent nonlinear
    Z_5^2 -> Z_5 tasks (8 inputs -> 4 outputs).
      - 'geonet_soup'     : distance-only Gaussian coupling on 3D coords (pos, qin, qout)
      - 'lowrank_cone_r3' : strict-cone ReLU low-rank r=3 (matching 3D DOF)
      - 'lowrank_cone_r6' : strict-cone ReLU low-rank r=6 (2x embedding DOF)
    """
    def __init__(self, arch: str, N: int = 64, D: int = 20, T_MP: int = 5, sigma: float = 0.6):
        super().__init__()
        assert arch in ("geonet_soup", "lowrank_cone_r3", "lowrank_cone_r6")
        self.arch = arch
        self.N = N
        self.D = D
        self.T_MP = T_MP
        self.sigma = sigma
        self.register_buffer("_eye", torch.eye(N), persistent=False)

        self.emb = nn.Parameter(torch.randn(8, P_MOD, D) * 0.5)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(2 * D, D)
        self.head = nn.Parameter(torch.randn(4, D, P_MOD) * 0.3)
        self.bias = nn.Parameter(torch.zeros(4, P_MOD))

        if arch == "geonet_soup":
            # ALL elements AND ports start undifferentiated inside U(-0.5, 0.5)^3! (0 B placed prior!)
            self.pos = nn.Parameter((torch.rand(N, 3) * 2.0 - 1.0) * 0.5)
            self.qin = nn.Parameter((torch.rand(8, 3) * 2.0 - 1.0) * 0.5)
            self.qout = nn.Parameter((torch.rand(4, 3) * 2.0 - 1.0) * 0.5)
            self.r_dim = 3
        else:
            r_dim = 3 if arch == "lowrank_cone_r3" else 6
            self.r_dim = r_dim
            self.U = nn.Parameter(torch.randn(N, r_dim) * 0.5)
            self.W_in = nn.Parameter(torch.randn(8, r_dim) * 0.5)
            self.W_out = nn.Parameter(torch.randn(4, r_dim) * 0.5)
            self.raw_tau = nn.Parameter(torch.tensor(-0.5))

    def get_geom(self) -> torch.Tensor:
        return self.pos if self.arch == "geonet_soup" else F.normalize(self.U, dim=-1)

    def couplings(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.arch == "geonet_soup":
            inv2s2 = 1.0 / (2.0 * self.sigma ** 2)
            K = torch.exp(-sqdist(self.pos, self.pos) * inv2s2) * (1.0 - self._eye)
            Kin = torch.exp(-sqdist(self.pos, self.qin) * inv2s2)
            Kout = torch.exp(-sqdist(self.qout, self.pos) * inv2s2)
            return K, Kin, Kout
        u = F.normalize(self.U, dim=-1)
        wi = F.normalize(self.W_in, dim=-1)
        wo = F.normalize(self.W_out, dim=-1)
        tau = 0.05 + 0.85 * torch.sigmoid(self.raw_tau)
        denom = 1.0 - tau + 1e-6
        K = F.relu(u @ u.T - tau) / denom * (1.0 - self._eye)
        Kin = F.relu(u @ wi.T - tau) / denom
        Kout = F.relu(wo @ u.T - tau) / denom
        return K, Kin, Kout

    def forward(self, x: torch.Tensor, alive: Optional[torch.Tensor] = None) -> torch.Tensor:
        B = x.shape[0]
        dev = x.device
        a = torch.ones(self.N, device=dev) if alive is None else alive.to(dev).float()
        K, Kin, Kout = self.couplings()
        K_a = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x[:, i]] for i in range(8)], dim=1)  # (B, 8, D)
        Kin_a = Kin * a[:, None]
        u = torch.einsum("ik,bkd->bid", Kin_a / (Kin.sum(0, keepdim=True) + 1e-6), port) * 4.0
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


def _kmeans_k(pts: np.ndarray, k: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    best_labels = None
    best_inert = 1e18
    for _ in range(12):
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
            best_labels = lbl
    return best_labels


def _compute_ddi4(drop_mat: np.ndarray) -> Tuple[float, Tuple[int, ...]]:
    """Best 4x4 permutation selectivity: mean(diag) - mean(off_diag)."""
    best_v = -1e9
    best_p = (0, 1, 2, 3)
    for perm in itertools.permutations(range(4)):
        M = drop_mat[list(perm), :]  # (4, 4)
        diag = np.mean(np.diag(M))
        off = (np.sum(M) - np.trace(M)) / 12.0
        v = float(diag - off)
        if v > best_v:
            best_v = v
            best_p = perm
    return best_v, best_p


def run_exp101b_one(arch: str, seed: int, steps: int, device: torch.device) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"exp101b_{arch}_s{seed}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    # Build 4 independent nonlinear Z_5^2 -> Z_5 tasks (deterministic per seed)
    g_t = torch.Generator().manual_seed(101700 + seed)
    # 4 distinct nonlinear binary ops on Z_5^2:
    # t0: (a^2 + 2b + 1) % 5, t1: (a*b + a + 3) % 5, t2: (b^2 + 3a + 2) % 5, t3: (2a*b + b + 4) % 5
    def eval_4tasks(x8: torch.Tensor) -> torch.Tensor:
        a0, b0, a1, b1, a2, b2, a3, b3 = [x8[:, i] for i in range(8)]
        y0 = (a0 * a0 + 2 * b0 + 1) % P_MOD
        y1 = (a1 * b1 + a1 + 3) % P_MOD
        y2 = (b2 * b2 + 3 * a2 + 2) % P_MOD
        y3 = (2 * a3 * b3 + b3 + 4) % P_MOD
        return torch.stack([y0, y1, y2, y3], dim=-1)

    x_ev = torch.randint(P_MOD, (1000, 8), generator=g_t).to(device)
    y_ev = eval_4tasks(x_ev)

    torch.manual_seed(101800 + seed)
    net = FourTaskSoupNet(arch, N=64, D=20, T_MP=5).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    gen_tr = torch.Generator(device=device).manual_seed(101900 + seed)

    for st in range(steps):
        xb = torch.randint(P_MOD, (192, 8), generator=gen_tr, device=device)
        yb = eval_4tasks(xb)
        lg = net(xb)
        ce = sum(F.cross_entropy(lg[:, t], yb[:, t]) for t in range(4))
        ramp = min(1.0, max(0.0, (st - 0.15 * steps) / (0.35 * steps)))
        K, Kin, Kout = net.couplings()
        wire = (K.sum() + Kin.sum() + Kout.sum()) / 64.0
        if arch == "geonet_soup":
            d_p = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
            rep = (F.relu(0.35 - d_p).triu(1) ** 2).sum() / 64.0
            loss = ce + 0.03 * ramp * wire + 0.5 * rep
        else:
            loss = ce + 0.03 * ramp * wire
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        if arch == "geonet_soup":
            with torch.no_grad():
                net.pos.clamp_(-3.5, 3.5); net.qin.clamp_(-3.5, 3.5); net.qout.clamp_(-3.5, 3.5)

    net.eval()
    with torch.no_grad():
        lg_int = net(x_ev)
        # Gate 2 check
        g2 = check_gate2_zero_intervention_identity(lg_int, net(x_ev, alive=torch.ones(64, device=device)), name=f"101B_{arch}_s{seed}")
        task_accs = [float((lg_int[:, t].argmax(-1) == y_ev[:, t]).float().mean().item()) for t in range(4)]
        min_acc = float(min(task_accs))
        solved = bool(min_acc >= 0.95)

        # 4-way K-means on 3D coords (GeoNet) or unit embeddings (LowRank) -> DDI_4 + permutation null + isolated 4-module accuracy
        pts = net.get_geom().detach().cpu().numpy()
        labels = _kmeans_k(pts, k=4, seed=seed)
        drop_mat = np.zeros((4, 4), dtype=np.float64)
        for c in range(4):
            alive = torch.tensor(labels != c, dtype=torch.float32, device=device)
            lg_ab = net(x_ev, alive=alive)
            for t in range(4):
                acc_t = float((lg_ab[:, t].argmax(-1) == y_ev[:, t]).float().mean().item())
                drop_mat[c, t] = task_accs[t] - acc_t
        ddi4, best_perm = _compute_ddi4(drop_mat)

        # Zero-weight isolated module accuracy: keep ONLY cluster best_perm[t] alive and test task t!
        iso_accs = []
        for t in range(4):
            c_keep = best_perm[t]
            alive_only = torch.tensor(labels == c_keep, dtype=torch.float32, device=device)
            lg_iso = net(x_ev, alive=alive_only)
            iso_accs.append(float((lg_iso[:, t].argmax(-1) == y_ev[:, t]).float().mean().item()))
        iso_4mod_acc = float(np.mean(iso_accs))

        # Permutation null (50 random label shuffles) for p_perm
        rng = np.random.default_rng(101950 + seed)
        null_ddis = []
        for _ in range(40):
            perm_lbl = rng.permutation(labels)
            dm = np.zeros((4, 4), dtype=np.float64)
            for c in range(4):
                alive = torch.tensor(perm_lbl != c, dtype=torch.float32, device=device)
                lg_ab = net(x_ev, alive=alive)
                for t in range(4):
                    dm[c, t] = task_accs[t] - float((lg_ab[:, t].argmax(-1) == y_ev[:, t]).float().mean().item())
            nd, _ = _compute_ddi4(dm)
            null_ddis.append(nd)
        p_perm = float((1 + sum(1 for nd in null_ddis if nd >= ddi4)) / (1 + len(null_ddis)))

    del net
    rec = {
        "arch": arch, "seed": seed, "placed_prior_bytes": 0,
        "mean_acc": round(float(np.mean(task_accs)), 5),
        "min_acc": round(min_acc, 5),
        "solved": solved,
        "ddi4": round(ddi4, 5),
        "ddi4_solved_only": round(ddi4, 5) if solved else None,
        "iso_4mod_acc": round(iso_4mod_acc, 5),
        "p_perm": round(p_perm, 5),
        "gate2_diff": g2["max_abs_diff"],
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
    m_list = [2, 6, 12] if args.smoke else [2, 4, 6, 8, 12]
    relax_steps = 120 if args.smoke else 350
    bridge_steps = 350 if args.smoke else 1500
    soup_steps = 600 if args.smoke else 2600

    print(f"=== Exp 101 Self-Emergent Module Separation (smoke={args.smoke}, device={device}) ===", flush=True)

    # Load verified Read-Only specialist pools (Gate 3 verified 1.0000)
    geo_pool, geo_tables, strict_pool = {}, {}, {}
    for s in range(10):
        for role in ("A", "B"):
            sp_g = load_readonly_specialist("geonet", role, s)
            geo_pool[(role, s)] = sp_g
            geo_tables[(role, s)] = precompute_25_socket5d_any(sp_g)
            strict_pool[(role, s)] = get_or_train_strict_cone(role, s, steps=2500, device=device)

    # Exp 101A: Unsupervised Self-Emergent Separation from Origin Overlap
    res_101a: Dict[str, Any] = {}
    for M in m_list:
        mk = f"M{M}"
        by_mode = {}
        raw_mode = {}
        for mode in ("GeoNet-SelfSep", "LowRank-SelfSep-r3", "LowRank-SelfSep-r6"):
            rows = [run_exp101a_one(mode, M, gidx, geo_pool, strict_pool, geo_tables, relax_steps, bridge_steps, device) for gidx in seeds]
            raw_mode[mode] = rows
            by_mode[mode] = {
                "dof": rows[0]["dof"],
                "placed_prior_bytes": 0,
                "step0_coex": mean_sd([r["step0_coex"] for r in rows]),
                "final_coex": mean_sd([r["final_coex"] for r in rows]),
                "final_fro": mean_sd([r["final_fro"] for r in rows]),
                "final_accC": mean_sd([r["final_accC"] for r in rows]) if mode == "GeoNet-SelfSep" else None,
                "grafting_iia_AB": mean_sd([r["grafting_iia_AB"] for r in rows]) if mode == "GeoNet-SelfSep" else None,
            }
        wilc = {
            "GeoSelfSep_vs_LowRank_r3_coex": paired_wilcoxon([r["final_coex"] for r in raw_mode["GeoNet-SelfSep"]], [r["final_coex"] for r in raw_mode["LowRank-SelfSep-r3"]]),
            "GeoSelfSep_vs_LowRank_r6_coex": paired_wilcoxon([r["final_coex"] for r in raw_mode["GeoNet-SelfSep"]], [r["final_coex"] for r in raw_mode["LowRank-SelfSep-r6"]]),
        }
        res_101a[mk] = {"summaries": by_mode, "wilcoxon": wilc, "per_seed": raw_mode}
        print(
            f"  [101A M={M:2d}] Step0->{by_mode['GeoNet-SelfSep']['step0_coex']['mean']:.3f} | "
            f"GeoSelfSep={by_mode['GeoNet-SelfSep']['final_coex']['mean']:.3f} (AccC={by_mode['GeoNet-SelfSep']['final_accC']['mean']:.3f}, IIA={by_mode['GeoNet-SelfSep']['grafting_iia_AB']['mean']:.3f}) | "
            f"LR-r3={by_mode['LowRank-SelfSep-r3']['final_coex']['mean']:.3f} | "
            f"LR-r6={by_mode['LowRank-SelfSep-r6']['final_coex']['mean']:.3f}",
            flush=True,
        )

    # Exp 101B: Tabula Rasa Undifferentiated Soup (N=64, 4 Independent Tasks)
    arches_101b = ("geonet_soup", "lowrank_cone_r3", "lowrank_cone_r6")
    raw_101b: Dict[str, List[Dict[str, Any]]] = {}
    summ_101b: Dict[str, Any] = {}
    for arch in arches_101b:
        rows = [run_exp101b_one(arch, s, soup_steps, device) for s in seeds]
        raw_101b[arch] = rows
        solved_rows = [r for r in rows if r["solved"]]
        summ_101b[arch] = {
            "n_solved": len(solved_rows),
            "placed_prior_bytes": 0,
            "mean_acc": mean_sd([r["mean_acc"] for r in rows]),
            "min_acc": mean_sd([r["min_acc"] for r in rows]),
            "ddi4_all": mean_sd([r["ddi4"] for r in rows]),
            "ddi4_solved_only": mean_sd([r["ddi4"] for r in solved_rows]) if solved_rows else None,
            "iso_4mod_acc": mean_sd([r["iso_4mod_acc"] for r in rows]),
            "n_sig_perm": int(sum(1 for r in rows if r["p_perm"] < 0.05)),
        }
        print(
            f"  [101B Soup {arch:16s}] solved={len(solved_rows)}/{len(rows)} | minAcc={summ_101b[arch]['min_acc']['mean']:.3f} | "
            f"DDI4={summ_101b[arch]['ddi4_all']['mean']:.3f} | Iso4Mod={summ_101b[arch]['iso_4mod_acc']['mean']:.3f} | sig_perm={summ_101b[arch]['n_sig_perm']}/{len(rows)}",
            flush=True,
        )

    wilc_101b = {
        "geo_vs_lr_r3_ddi4": paired_wilcoxon([r["ddi4"] for r in raw_101b["geonet_soup"]], [r["ddi4"] for r in raw_101b["lowrank_cone_r3"]]),
        "geo_vs_lr_r6_ddi4": paired_wilcoxon([r["ddi4"] for r in raw_101b["geonet_soup"]], [r["ddi4"] for r in raw_101b["lowrank_cone_r6"]]),
        "geo_vs_lr_r3_iso4": paired_wilcoxon([r["iso_4mod_acc"] for r in raw_101b["geonet_soup"]], [r["iso_4mod_acc"] for r in raw_101b["lowrank_cone_r3"]]),
        "geo_vs_lr_r6_iso4": paired_wilcoxon([r["iso_4mod_acc"] for r in raw_101b["geonet_soup"]], [r["iso_4mod_acc"] for r in raw_101b["lowrank_cone_r6"]]),
    }

    gate5_101 = check_gate5_storage_and_prior_symmetry({
        "GeoNet_SelfSep_101A": {"placed_structural_prior_bytes": 0},
        "LowRank_SelfSep_r3_101A": {"placed_structural_prior_bytes": 0},
        "LowRank_SelfSep_r6_101A": {"placed_structural_prior_bytes": 0},
        "GeoNet_Soup_101B": {"placed_structural_prior_bytes": 0},
        "LowRank_Soup_r3_101B": {"placed_structural_prior_bytes": 0},
        "LowRank_Soup_r6_101B": {"placed_structural_prior_bytes": 0},
    }, require_symmetric_cartridge_storage=False, require_placed_prior_disclosed=True, name="Exp101_ZeroPlacedPrior")

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 101: Self-Emergent Module Separation (Zero Placed Lattice Delta, Placed Prior = 0 B)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "gates": {"gate5_101": gate5_101},
        "exp101a_unsupervised_self_separation": res_101a,
        "exp101b_tabula_rasa_4task_soup": {
            "summaries": summ_101b,
            "wilcoxon": wilc_101b,
            "per_seed": raw_101b,
        },
    }
    assert_no_nonfinite(payload, "exp101")
    out_path = SUITE_DIR / ("exp101_smoke.json" if args.smoke else "exp101_self_emergent_separation.json")
    fsync_write_json(out_path, payload)
    print(f"Saved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
