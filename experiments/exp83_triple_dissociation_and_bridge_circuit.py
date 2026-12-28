"""
Experiment 83 (Part XIX / Step 2):
  - (83A) Independent 3-Task Triple Dissociation (GeoNet3Way: N=48, D=20, T_MP=5, 6 in, 3 out)
          Generalized DDI_3 via pure-position k-means (k=3) vs. 500 size-matched random 3-splits.
  - (83B) Hierarchical Confluence "Bridge Circuit" (GeoNetBridge: N=48, D=20, T_MP=6, 4 in, 3 out)
          y_A = T_A[a1,a2], y_B = T_B[b1,b2] (balanced nonlinear tables), y_C = (y_A + y_B) % 5
          vs. unbridged_ctrl (y_C = T_C[a1,a2]) & frozen_bridge.
          White-box geometry verifications:
            (1) Spatial Betweenness (detour ratio, midpoint distance ratio, symmetry, bridge score)
            (2) Asymmetric Directed Pathway Lesion from pure 3D coordinates (DBDS + 500-perm test).

Enforces all 3 Sonnet Sanity Gates, strictly distance-only Gaussian coupling + single shared GRUCell
(zero q^T k attention), atomic per-(subexp, cond, seed) checkpoints, and offline zero-CDN 3D HTML viewer.
"""
import argparse
import concurrent.futures
import itertools
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    enable_offline_guard,
)
from src.tnn_v18_whitebox import (
    DEFAULT_CPU_WORKERS,
    FRESH_SEEDS_10,
    SMOKE_SEEDS,
    SOLVED_ACC_THRESH,
)
from src.tnn_v18_whitebox.geonet_extended import (
    GeoNetMultiPort,
    P_MOD,
    compute_betweenness_metrics,
    compute_ddi3,
    compute_directed_bridge_lesion,
    eval_acc_multi,
    eval_ce_multi,
    kmeans_nd,
    make_data_83a,
    make_data_83b,
    sqdist,
)
from src.tnn_v18_whitebox.whitebox_utils import (
    compute_trivial_baselines,
    configure_single_thread_cpu,
    free_cuda,
    paired_solved_contrast,
    probe_cuda_peak_vram_gb,
    sanitize_json,
    summarize_solved_metric,
    write_offline_3d_html,
)

EXP83_LOG = RESULTS_DIR / "exp83_triple_dissociation_and_bridge_circuit.log"
CONDS_83A = ["indep3", "shared3", "frozen3"]
CONDS_83B = ["bridge", "unbridged_ctrl", "frozen_bridge"]


def _train_multiport(
    net: GeoNetMultiPort,
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    steps: int,
    batch: int,
    lam: float,
) -> None:
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    n_out = y_train.shape[1]
    n_tot = x_train.shape[0]
    dev = x_train.device
    for step in range(steps):
        idx = torch.randint(n_tot, (batch,), device=dev)
        logits = net(x_train[idx])
        ce = sum(F.cross_entropy(logits[:, t], y_train[idx, t]) for t in range(n_out))
        K = net.couplings()[0]
        d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d).triu(1) ** 2).sum() / float(net.N)
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / float(net.N) + repel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)


def _worker_83a(args_tuple: Tuple[str, int, int, int, str, bool]) -> Dict[str, Any]:
    cond, seed, steps, n_null, ckpt_path_str, assert_offline = args_tuple
    if assert_offline:
        enable_offline_guard()
    configure_single_thread_cpu()
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        try:
            ex = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ex.get("steps") == steps and ex.get("seed") == seed and ex.get("cond") == cond and ex.get("n_null") == n_null:
                return ex
        except Exception:
            pass

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    x_all, y_all, x_sub, y_sub = make_data_83a(cond, seed, eval_size=1250)
    x_all, y_all = x_all.to(dev), y_all.to(dev)
    x_sub, y_sub = x_sub.to(dev), y_sub.to(dev)
    net = GeoNetMultiPort(
        n_elem=48, d_hidden=20, t_mp=5, n_in=6, n_out=3,
        frozen_geometry=(cond == "frozen3"),
    ).to(dev)
    _train_multiport(net, x_all, y_all, steps=steps, batch=192, lam=0.03)

    # Gate 2: zero-lesion identity check
    with torch.no_grad():
        lg_intact = net(x_sub)
        lg_ones = net(x_sub, alive=torch.ones(net.N, device=dev))
        g2_diff = float((lg_intact - lg_ones).abs().max().item())
        assert torch.allclose(lg_intact, lg_ones, atol=1e-5), f"83A Gate 2 failed: {g2_diff}"

    # Gate 1: exact full 15,625-sample intact accuracy
    acc_full = eval_acc_multi(net, x_all, y_all)
    acc_sub = eval_acc_multi(net, x_sub, y_sub)
    trivial = compute_trivial_baselines(y_all, num_classes=P_MOD)
    min_acc = float(acc_full.min().item())
    solved = bool(min_acc >= SOLVED_ACC_THRESH)

    # Pure-position k-means (k=3) + generalized DDI_3 vs n_null size-matched random 3-splits
    pos_cpu = net.pos.detach().cpu()
    z = kmeans_nd(pos_cpu, k=3, n_init=25)
    obs_ddi3, best_perm, drops_mat = compute_ddi3(net, x_sub, y_sub, z, acc_sub)
    g = torch.Generator().manual_seed(seed + 8301)
    null_vals = []
    for _ in range(n_null):
        z_rand = z[torch.randperm(net.N, generator=g)]
        v_null, _, _ = compute_ddi3(net, x_sub, y_sub, z_rand, acc_sub)
        null_vals.append(v_null)
    p_ddi3 = (1.0 + sum(1 for v in null_vals if v >= obs_ddi3 - 1e-9)) / float(1 + n_null)
    ddi3_null = float(np.mean(null_vals))

    # Single-element ablation effects (N, 3) on balanced subset
    base_ce = eval_ce_multi(net, x_sub, y_sub)
    eye = torch.eye(net.N, device=dev)
    eff = torch.stack([eval_ce_multi(net, x_sub, y_sub, alive=1.0 - eye[i]) - base_ce for i in range(net.N)]).cpu()
    eff = eff.clamp(min=0.0)
    n_used = int((eff.max(1).values > 0.01).sum().item())
    n_wall = int((pos_cpu.abs().max(1).values >= 1.499).sum().item())
    peak_vram_gb = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3) if dev.type == "cuda" else 0.0
    free_cuda()

    out = sanitize_json({
        "subexp": "83A",
        "cond": cond,
        "seed": int(seed),
        "steps": int(steps),
        "n_null": int(n_null),
        "coupling_mode": net.coupling_mode,
        "acc_a": round(float(acc_full[0].item()), 6),
        "acc_b": round(float(acc_full[1].item()), 6),
        "acc_c": round(float(acc_full[2].item()), 6),
        "acc_sub_min": round(float(acc_sub.min().item()), 6),
        "min_acc": round(min_acc, 6),
        "solved": solved,
        "beats_trivial": bool(min_acc > trivial["majority_acc_max"] + 0.20),
        "trivial_baselines": trivial,
        "gate2_max_abs_diff": g2_diff,
        "gate2_pass": bool(g2_diff <= 1e-5),
        "ddi3": round(float(obs_ddi3), 6),
        "ddi3_null": round(ddi3_null, 6),
        "ddi3_excess": round(float(obs_ddi3 - ddi3_null), 6),
        "p_ddi3": round(float(p_ddi3), 6),
        "p_ddi3_sig": bool(p_ddi3 < 0.05),
        "best_perm": [int(x) for x in best_perm],
        "cluster_drops": drops_mat,
        "cluster_sizes": [int((z == k).sum().item()) for k in range(3)],
        "n_used": n_used,
        "n_wall_evicted": n_wall,
        "pos": pos_cpu.tolist(),
        "qin": net.qin.detach().cpu().tolist(),
        "qout": net.qout.detach().cpu().tolist(),
        "effect": eff.tolist(),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "wall_sec": round(time.time() - t0, 2),
    })
    atomic_write_json(ckpt_path, out)
    return out


def _worker_83b(args_tuple: Tuple[str, int, int, int, str, bool]) -> Dict[str, Any]:
    cond, seed, steps, n_null, ckpt_path_str, assert_offline = args_tuple
    if assert_offline:
        enable_offline_guard()
    configure_single_thread_cpu()
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        try:
            ex = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if ex.get("steps") == steps and ex.get("seed") == seed and ex.get("cond") == cond and ex.get("n_null") == n_null:
                return ex
        except Exception:
            pass

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    x, y = make_data_83b(cond, seed)
    x, y = x.to(dev), y.to(dev)
    net = GeoNetMultiPort(
        n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3,
        frozen_geometry=(cond == "frozen_bridge"),
    ).to(dev)
    _train_multiport(net, x, y, steps=steps, batch=128, lam=0.03)

    # Gate 2: zero-lesion identity check
    with torch.no_grad():
        lg_intact = net(x)
        lg_ones = net(x, alive=torch.ones(net.N, device=dev))
        g2_diff = float((lg_intact - lg_ones).abs().max().item())
        assert torch.allclose(lg_intact, lg_ones, atol=1e-5), f"83B Gate 2 failed: {g2_diff}"

    base_acc = eval_acc_multi(net, x, y)
    trivial = compute_trivial_baselines(y, num_classes=P_MOD)
    min_acc = float(base_acc.min().item())
    solved = bool(min_acc >= SOLVED_ACC_THRESH)

    pos_cpu = net.pos.detach().cpu()
    qout_cpu = net.qout.detach().cpu()
    pos_np = pos_cpu.numpy()
    qout_np = qout_cpu.numpy()

    # Single-element ablation effects (N, 3)
    base_ce = eval_ce_multi(net, x, y)
    eye = torch.eye(net.N, device=dev)
    eff = torch.stack([eval_ce_multi(net, x, y, alive=1.0 - eye[i]) - base_ce for i in range(net.N)]).cpu().clamp(min=0.0)
    eff_np = eff.numpy()
    n_used = int((eff.max(1).values > 0.01).sum().item())
    n_wall = int((pos_cpu.abs().max(1).values >= 1.499).sum().item())

    # 1. Spatial Betweenness: (a) output ports qout[0], qout[1], qout[2]
    bw_port = compute_betweenness_metrics(qout_np[0], qout_np[1], qout_np[2])

    # (b) C-specialist element centroid vs A-specialist & B-specialist centroids
    #     (falls back cleanly to Voronoi region centroid if specialist set is empty)
    reg_voronoi = torch.cdist(pos_cpu, qout_cpu).argmin(1)  # PURE 3D geometry partition!
    def _spec_centroid(t_idx: int) -> np.ndarray:
        other = [m for m in (0, 1, 2) if m != t_idx]
        w = np.maximum(0.0, eff_np[:, t_idx] - 0.5 * (eff_np[:, other[0]] + eff_np[:, other[1]]))
        if w.sum() > 1e-4:
            return (pos_np * w[:, None]).sum(axis=0) / w.sum()
        mask = (reg_voronoi.numpy() == t_idx)
        return pos_np[mask].mean(axis=0) if mask.any() else qout_np[t_idx]

    cA, cB, cC = _spec_centroid(0), _spec_centroid(1), _spec_centroid(2)
    bw_elem = compute_betweenness_metrics(cA, cB, cC)

    # 2. Asymmetric Directed Pathway Lesion from pure 3D Voronoi coordinates
    les_vor = compute_directed_bridge_lesion(net, x, y, base_acc, reg_voronoi)
    g = torch.Generator().manual_seed(seed + 8302)
    null_dbds: List[float] = []
    null_csel: List[float] = []
    for _ in range(n_null):
        reg_rand = reg_voronoi[torch.randperm(net.N, generator=g)]
        lr = compute_directed_bridge_lesion(net, x, y, base_acc, reg_rand)
        null_dbds.append(lr["dbds"])
        null_csel.append(lr["c_bridge_selectivity"])
    p_dbds = (1.0 + sum(1 for v in null_dbds if v >= les_vor["dbds"] - 1e-9)) / float(1 + n_null)
    p_csel = (1.0 + sum(1 for v in null_csel if v >= les_vor["c_bridge_selectivity"] - 1e-9)) / float(1 + n_null)

    # Secondary cross-check: pure-element k=3 k-means (zero port coordinates!) best permutation DBDS
    z_km = kmeans_nd(pos_cpu, k=3, n_init=25)
    best_km_dbds = -1e9
    for perm in itertools.permutations((0, 1, 2)):
        mapped = torch.zeros_like(z_km)
        for src_k, dst_k in enumerate(perm):
            mapped[z_km == src_k] = dst_k
        lk = compute_directed_bridge_lesion(net, x, y, base_acc, mapped)
        if lk["dbds"] > best_km_dbds:
            best_km_dbds = lk["dbds"]
    peak_vram_gb = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3) if dev.type == "cuda" else 0.0
    free_cuda()

    out = sanitize_json({
        "subexp": "83B",
        "cond": cond,
        "seed": int(seed),
        "steps": int(steps),
        "n_null": int(n_null),
        "coupling_mode": net.coupling_mode,
        "acc_a": round(float(base_acc[0].item()), 6),
        "acc_b": round(float(base_acc[1].item()), 6),
        "acc_c": round(float(base_acc[2].item()), 6),
        "min_acc": round(min_acc, 6),
        "solved": solved,
        "beats_trivial": bool(min_acc > trivial["majority_acc_max"] + 0.20),
        "trivial_baselines": trivial,
        "gate2_max_abs_diff": g2_diff,
        "gate2_pass": bool(g2_diff <= 1e-5),
        # Port betweenness
        "port_detour_ratio": bw_port["detour_ratio"],
        "port_midpoint_dist_ratio": bw_port["midpoint_dist_ratio"],
        "port_symmetry_index": bw_port["symmetry_index"],
        "port_bridge_betweenness_score": bw_port["bridge_betweenness_score"],
        # Element-centroid betweenness
        "elem_detour_ratio": bw_elem["detour_ratio"],
        "elem_midpoint_dist_ratio": bw_elem["midpoint_dist_ratio"],
        "elem_symmetry_index": bw_elem["symmetry_index"],
        "elem_bridge_betweenness_score": bw_elem["bridge_betweenness_score"],
        # Directed pathway lesion (pure 3D Voronoi)
        "dbds": les_vor["dbds"],
        "dbds_null": round(float(np.mean(null_dbds)), 6),
        "p_dbds": round(float(p_dbds), 6),
        "p_dbds_sig": bool(p_dbds < 0.05),
        "a_pathway_score": les_vor["a_pathway_score"],
        "b_pathway_score": les_vor["b_pathway_score"],
        "c_bridge_selectivity": les_vor["c_bridge_selectivity"],
        "c_bridge_selectivity_null": round(float(np.mean(null_csel)), 6),
        "p_csel": round(float(p_csel), 6),
        "dbds_kmeans": round(float(best_km_dbds), 6),
        "voronoi_lesion": les_vor,
        "n_used": n_used,
        "n_wall_evicted": n_wall,
        "pos": pos_cpu.tolist(),
        "qin": net.qin.detach().cpu().tolist(),
        "qout": qout_cpu.tolist(),
        "effect": eff.tolist(),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "wall_sec": round(time.time() - t0, 2),
    })
    atomic_write_json(ckpt_path, out)
    return out


def _rgb3_hex(e: Sequence[float], emax: float) -> str:
    # Red = A, Blue = B, Green = C
    a = min(1.0, float(e[0]) / max(0.05, emax))
    b = min(1.0, float(e[1]) / max(0.05, emax))
    c = min(1.0, float(e[2]) / max(0.05, emax))
    m = max(a, b, c)
    base = 0.72 * (1.0 - m)
    r = min(1.0, base + 0.90 * a + 0.10 * c)
    g = min(1.0, base + 0.82 * c + 0.08 * b)
    bl = min(1.0, base + 0.90 * b + 0.08 * a)
    return f"#{int(r*255):02x}{int(g*255):02x}{int(bl*255):02x}"


def _build_plots_and_html(summary: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig = plt.figure(figsize=(15.5, 9.5))

    # Panel (a): 83A DDI_3 vs size-matched 500-split null
    ax1 = fig.add_subplot(2, 3, 1)
    xs3 = np.arange(len(CONDS_83A))
    c83a = {"indep3": "#d95f02", "shared3": "#1b9e77", "frozen3": "#666666"}
    means, sds, nulls = [], [], []
    for i, c in enumerate(CONDS_83A):
        recs = [r for r in summary["records_83a"][c] if r["solved"]]
        vals = [r["ddi3"] for r in recs]
        nvals = [r["ddi3_null"] for r in recs]
        means.append(float(np.mean(vals)) if vals else 0.0)
        sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        nulls.append(float(np.mean(nvals)) if nvals else 0.0)
        if vals:
            jit = np.linspace(-0.12, 0.12, len(vals))
            ax1.scatter(np.full(len(vals), i) + jit, vals, color=c83a[c], edgecolor="k", s=34, zorder=4)
    ax1.bar(xs3, means, yerr=sds, width=0.5, color=[c83a[c] for c in CONDS_83A], alpha=0.45, capsize=4, edgecolor="k")
    ax1.plot(xs3, nulls, "ks--", lw=1.2, ms=5, label="Random 3-split null")
    ax1.set_xticks(xs3); ax1.set_xticklabels(["Indep-3", "Shared-3", "Frozen-3"])
    ax1.set_ylabel("Position-only DDI_3 (solved seeds)")
    ax1.set_title("(a) 83A: Triple Dissociation Index (k=3)")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.3)

    # Panel (b): 83A Representative 3D layout (indep3)
    ax2 = fig.add_subplot(2, 3, 2, projection="3d")
    rep_a = next((r for r in summary["records_83a"]["indep3"] if r["solved"]), summary["records_83a"]["indep3"][0])
    pos = np.asarray(rep_a["pos"]); qin = np.asarray(rep_a["qin"]); qout = np.asarray(rep_a["qout"]); eff = np.asarray(rep_a["effect"])
    emax = max(0.05, float(eff.max()))
    cols = [_rgb3_hex(e, emax) for e in eff]
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / (2.0 * 0.6 ** 2))
    for m in range(len(pos)):
        for n in range(m + 1, len(pos)):
            if K[m, n] > 0.35:
                ax2.plot([pos[m, 0], pos[n, 0]], [pos[m, 1], pos[n, 1]], [pos[m, 2], pos[n, 2]], color="0.65", lw=0.5 * K[m, n], alpha=0.45)
    ax2.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=cols, s=36, edgecolors="k", lw=0.3, depthshade=False)
    p6 = ["a1", "a2", "b1", "b2", "c1", "c2"]
    p6_c = ["#e41a1c", "#e41a1c", "#377eb8", "#377eb8", "#2ca25f", "#2ca25f"]
    for k in range(6):
        ax2.scatter(*qin[k], marker="s", s=45, c=p6_c[k])
        ax2.text(qin[k, 0], qin[k, 1], qin[k, 2], " " + p6[k], fontsize=6.5)
    for k, (nm, col) in enumerate((("outA", "#e41a1c"), ("outB", "#377eb8"), ("outC", "#2ca25f"))):
        ax2.scatter(*qout[k], marker="*", s=145, c=col, edgecolors="k")
        ax2.text(qout[k, 0], qout[k, 1], qout[k, 2], " " + nm, fontsize=7.5)
    ax2.set_title(f"(b) 83A indep3 s{rep_a['seed']} (DDI3={rep_a['ddi3']:.2f}, p={rep_a['p_ddi3']:.3f})", fontsize=9.5)
    ax2.set_xlim(-1.6, 1.6); ax2.set_ylim(-1.6, 1.6); ax2.set_zlim(-1.6, 1.6)
    ax2.set_xticks([]); ax2.set_yticks([]); ax2.set_zticks([])

    # Panel (c): 83B Spatial Betweenness (Port Bridge Score & Midpoint Distance Ratio)
    ax3 = fig.add_subplot(2, 3, 3)
    c83b = {"bridge": "#2ca25f", "unbridged_ctrl": "#e66101", "frozen_bridge": "#666666"}
    bw_m = [summary["conditions_83b"][c]["port_bridge_betweenness_score"]["mean"] or 0.0 for c in CONDS_83B]
    bw_sd = [summary["conditions_83b"][c]["port_bridge_betweenness_score"]["sd"] or 0.0 for c in CONDS_83B]
    md_m = [summary["conditions_83b"][c]["port_midpoint_dist_ratio"]["mean"] or 0.0 for c in CONDS_83B]
    md_sd = [summary["conditions_83b"][c]["port_midpoint_dist_ratio"]["sd"] or 0.0 for c in CONDS_83B]
    w = 0.35
    ax3.bar(xs3 - w / 2, bw_m, yerr=bw_sd, width=w, color="#2ca25f", alpha=0.8, capsize=3, edgecolor="k", label="Bridge score (1.0=mid)")
    ax3.bar(xs3 + w / 2, md_m, yerr=md_sd, width=w, color="#756bb1", alpha=0.75, capsize=3, edgecolor="k", label="Midpoint dist ratio (0=mid)")
    ax3.set_xticks(xs3); ax3.set_xticklabels(["Bridge", "Unbridged", "Frozen"])
    ax3.set_ylabel("Geometric Ratio")
    ax3.set_title("(c) 83B: Spatial Bridge Betweenness")
    ax3.legend(fontsize=7.5, loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    # Panel (d): 83B Directed Pathway Lesion Matrix (Bridge condition solved mean!)
    ax4 = fig.add_subplot(2, 3, 4)
    br_solved = [r for r in summary["records_83b"]["bridge"] if r["solved"]]
    mat = np.zeros((3, 3))
    if br_solved:
        for r in br_solved:
            for ri, rk in enumerate(("A", "B", "C")):
                mat[ri] += np.asarray(r["voronoi_lesion"]["drops"][rk])
        mat /= float(len(br_solved))
    im = ax4.imshow(mat * 100.0, cmap="YlOrRd", vmin=0, vmax=80)
    for ri in range(3):
        for ci in range(3):
            v = mat[ri, ci] * 100.0
            ax4.text(ci, ri, f"{v:.1f}%", ha="center", va="center", color="white" if v > 42 else "black", fontsize=9.5, fontweight="bold")
    ax4.set_xticks([0, 1, 2]); ax4.set_xticklabels(["Task A", "Task B", "Task C\n(A+B)"])
    ax4.set_yticks([0, 1, 2]); ax4.set_yticklabels(["Lesion A-reg", "Lesion B-reg", "Lesion C-bridge"])
    ax4.set_title("(d) 83B Bridge: Directed Lesion Acc Drop (%)")
    plt.colorbar(im, ax=ax4, fraction=0.046, pad=0.04)

    # Panel (e): 83B DBDS & C-Bridge Selectivity across conditions
    ax5 = fig.add_subplot(2, 3, 5)
    db_m = [summary["conditions_83b"][c]["dbds"]["mean"] or 0.0 for c in CONDS_83B]
    db_sd = [summary["conditions_83b"][c]["dbds"]["sd"] or 0.0 for c in CONDS_83B]
    cs_m = [summary["conditions_83b"][c]["c_bridge_selectivity"]["mean"] or 0.0 for c in CONDS_83B]
    cs_sd = [summary["conditions_83b"][c]["c_bridge_selectivity"]["sd"] or 0.0 for c in CONDS_83B]
    ax5.bar(xs3 - w / 2, db_m, yerr=db_sd, width=w, color="#3182bd", alpha=0.85, capsize=3, edgecolor="k", label="DBDS (overall)")
    ax5.bar(xs3 + w / 2, cs_m, yerr=cs_sd, width=w, color="#e6550d", alpha=0.85, capsize=3, edgecolor="k", label="C-bridge selectivity")
    ax5.axhline(0.0, color="k", lw=0.8)
    ax5.set_xticks(xs3); ax5.set_xticklabels(["Bridge", "Unbridged", "Frozen"])
    ax5.set_ylabel("Accuracy-Drop Dissociation Score")
    ax5.set_title("(e) 83B: Directed Bridge Dissociation (DBDS)")
    ax5.legend(fontsize=7.5, loc="upper right")
    ax5.grid(axis="y", alpha=0.3)

    # Panel (f): 83B Representative 3D layout (bridge)
    ax6 = fig.add_subplot(2, 3, 6, projection="3d")
    rep_b = next((r for r in summary["records_83b"]["bridge"] if r["solved"]), summary["records_83b"]["bridge"][0])
    pos = np.asarray(rep_b["pos"]); qin = np.asarray(rep_b["qin"]); qout = np.asarray(rep_b["qout"]); eff = np.asarray(rep_b["effect"])
    emax = max(0.05, float(eff.max()))
    cols = [_rgb3_hex(e, emax) for e in eff]
    d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
    K = np.exp(-d2 / (2.0 * 0.6 ** 2))
    for m in range(len(pos)):
        for n in range(m + 1, len(pos)):
            if K[m, n] > 0.35:
                ax6.plot([pos[m, 0], pos[n, 0]], [pos[m, 1], pos[n, 1]], [pos[m, 2], pos[n, 2]], color="0.65", lw=0.5 * K[m, n], alpha=0.45)
    # Dashed A-B axis to visualize bridge alignment
    ax6.plot([qout[0, 0], qout[1, 0]], [qout[0, 1], qout[1, 1]], [qout[0, 2], qout[1, 2]], "k--", lw=1.2, alpha=0.7)
    ax6.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=cols, s=36, edgecolors="k", lw=0.3, depthshade=False)
    p4 = ["a1", "a2", "b1", "b2"]
    for k in range(4):
        ax6.scatter(*qin[k], marker="s", s=50, c="#e41a1c" if k < 2 else "#377eb8")
        ax6.text(qin[k, 0], qin[k, 1], qin[k, 2], " " + p4[k], fontsize=7)
    for k, (nm, col) in enumerate((("outA", "#e41a1c"), ("outB", "#377eb8"), ("outC(A+B)", "#2ca25f"))):
        ax6.scatter(*qout[k], marker="*", s=155, c=col, edgecolors="k")
        ax6.text(qout[k, 0], qout[k, 1], qout[k, 2], " " + nm, fontsize=7.5)
    ax6.set_title(f"(f) 83B bridge s{rep_b['seed']} (bw={rep_b['port_bridge_betweenness_score']:.2f}, DBDS={rep_b['dbds']:.2f})", fontsize=9.2)
    ax6.set_xlim(-1.6, 1.6); ax6.set_ylim(-1.6, 1.6); ax6.set_zlim(-1.6, 1.6)
    ax6.set_xticks([]); ax6.set_yticks([]); ax6.set_zticks([])

    fig.suptitle("Exp 83: 3-Way Triple Dissociation (83A) & Hierarchical Confluence Bridge Topology (83B)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp83_triple_dissociation_and_bridge_circuit.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp83_triple_dissociation_and_bridge_circuit.pdf")
    plt.close(fig)

    # Zero-CDN standalone 3D HTML viewer for all 6 conditions!
    scenes: List[Dict[str, Any]] = []
    for tag, cond_list, recs_map, port_lbls, port_cols in (
        ("83A", CONDS_83A, summary["records_83a"], ["a1", "a2", "b1", "b2", "c1", "c2"],
         ["#ef4444", "#ef4444", "#3b82f6", "#3b82f6", "#22c55e", "#22c55e"]),
        ("83B", CONDS_83B, summary["records_83b"], ["a1", "a2", "b1", "b2"],
         ["#ef4444", "#ef4444", "#3b82f6", "#3b82f6"]),
    ):
        for c in cond_list:
            recs = recs_map[c]
            rep = next((r for r in recs if r["solved"]), recs[0])
            pos = np.asarray(rep["pos"]); qin = np.asarray(rep["qin"]); qout = np.asarray(rep["qout"]); eff = np.asarray(rep["effect"])
            emax = max(0.05, float(eff.max()))
            pts = []
            for i in range(len(pos)):
                pts.append({
                    "x": round(float(pos[i, 0]), 4), "y": round(float(pos[i, 1]), 4), "z": round(float(pos[i, 2]), 4),
                    "color": _rgb3_hex(eff[i], emax), "size": 6.0, "shape": "circle", "label": "",
                    "tooltip": f"elem {i}\ndCE A={eff[i,0]:.3f}, B={eff[i,1]:.3f}, C={eff[i,2]:.3f}",
                })
            for k in range(len(port_lbls)):
                pts.append({
                    "x": round(float(qin[k, 0]), 4), "y": round(float(qin[k, 1]), 4), "z": round(float(qin[k, 2]), 4),
                    "color": port_cols[k], "size": 5.8, "shape": "square", "label": port_lbls[k],
                    "tooltip": f"input {port_lbls[k]}",
                })
            for k, (nm, col) in enumerate((("out A", "#ef4444"), ("out B", "#3b82f6"), ("out C", "#22c55e"))):
                pts.append({
                    "x": round(float(qout[k, 0]), 4), "y": round(float(qout[k, 1]), 4), "z": round(float(qout[k, 2]), 4),
                    "color": col, "size": 7.5, "shape": "star", "label": nm, "tooltip": nm,
                })
            d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
            K = np.exp(-d2 / (2.0 * 0.6 ** 2))
            edges = []
            for m in range(len(pos)):
                for n in range(m + 1, len(pos)):
                    if K[m, n] > 0.32:
                        edges.append([m, n, round(float(0.6 * K[m, n]), 3), round(float(1.5 * K[m, n]), 2), "#94a3b8"])
            if tag == "83A":
                cap = f"83A {c} s{rep['seed']} | acc={rep['acc_a']:.3f}/{rep['acc_b']:.3f}/{rep['acc_c']:.3f} | DDI_3={rep['ddi3']:.3f} (null={rep['ddi3_null']:.3f}, p={rep['p_ddi3']:.3f})"
            else:
                cap = f"83B {c} s{rep['seed']} | acc={rep['acc_a']:.3f}/{rep['acc_b']:.3f}/{rep['acc_c']:.3f} | detour={rep['port_detour_ratio']:.3f}, bw={rep['port_bridge_betweenness_score']:.3f}, DBDS={rep['dbds']:.3f} (p={rep['p_dbds']:.3f})"
            scenes.append({"name": f"{tag}: {c}", "caption": cap, "frames": [{"label": "final", "points": pts, "edges": edges}]})

    write_offline_3d_html(
        FIGURES_DIR / f"{pre}exp83_triple_dissociation_and_bridge_circuit.html",
        title="Exp 83: 3-Way Triple Dissociation (83A) & Confluence Bridge Circuit (83B)",
        subtitle="Red = Task A, Blue = Task B, Green = Task C (or A+B Bridge), Grey = Unused",
        scenes=scenes,
        box_half=1.5,
    )


def run_exp83(smoke: bool, assert_offline: bool, workers: int, plot: bool) -> Dict[str, Any]:
    if assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP83_LOG)
    pre = "smoke_" if smoke else ""
    seeds = SMOKE_SEEDS if smoke else FRESH_SEEDS_10
    steps_83a = 1500 if smoke else 3000
    steps_83b = 1800 if smoke else 3500
    n_null = 60 if smoke else 500
    ckpt_dir = RESULTS_DIR / f"{pre}exp83_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.log(f"=== START Exp 83 (smoke={smoke}, seeds={seeds}, steps=({steps_83a},{steps_83b}), n_null={n_null}, workers={workers}) ===", to_stdout=True)
    t0 = time.time()

    def _cuda_probe(dev):
        net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=6, n_out=3).to(dev)
        x = torch.zeros((256, 6), dtype=torch.long, device=dev)
        _ = net(x)
    peak_vram_gb, vram_ok = probe_cuda_peak_vram_gb(_cuda_probe)

    jobs_a = [(c, int(s), steps_83a, n_null, str(ckpt_dir / f"83a_{c}_s{s}.json"), assert_offline) for c in CONDS_83A for s in seeds]
    jobs_b = [(c, int(s), steps_83b, n_null, str(ckpt_dir / f"83b_{c}_s{s}.json"), assert_offline) for c in CONDS_83B for s in seeds]

    recs_83a: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDS_83A}
    recs_83b: Dict[str, List[Dict[str, Any]]] = {c: [] for c in CONDS_83B}

    max_w = max(1, min(int(workers), len(jobs_a) + len(jobs_b)))
    if max_w == 1:
        for j in jobs_a:
            r = _worker_83a(j); recs_83a[r["cond"]].append(r)
            logger.log(f"[83A] {r['cond']:8s} s={r['seed']} minAcc={r['min_acc']:.3f} solved={r['solved']} DDI3={r['ddi3']:.3f} (p={r['p_ddi3']:.3f}) [{r['wall_sec']:.1f}s]", to_stdout=True)
        for j in jobs_b:
            r = _worker_83b(j); recs_83b[r["cond"]].append(r)
            logger.log(f"[83B] {r['cond']:14s} s={r['seed']} minAcc={r['min_acc']:.3f} solved={r['solved']} bw={r['port_bridge_betweenness_score']:.3f} DBDS={r['dbds']:.3f} [{r['wall_sec']:.1f}s]", to_stdout=True)
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = {}
            for j in jobs_a:
                futs[ex.submit(_worker_83a, j)] = "83A"
            for j in jobs_b:
                futs[ex.submit(_worker_83b, j)] = "83B"
            for fut in concurrent.futures.as_completed(futs):
                tag = futs[fut]
                r = fut.result()
                if tag == "83A":
                    recs_83a[r["cond"]].append(r)
                    logger.log(f"[83A] {r['cond']:8s} s={r['seed']} minAcc={r['min_acc']:.3f} solved={r['solved']} DDI3={r['ddi3']:.3f} (p={r['p_ddi3']:.3f}) [{r['wall_sec']:.1f}s]", to_stdout=True)
                else:
                    recs_83b[r["cond"]].append(r)
                    logger.log(f"[83B] {r['cond']:14s} s={r['seed']} minAcc={r['min_acc']:.3f} solved={r['solved']} bw={r['port_bridge_betweenness_score']:.3f} DBDS={r['dbds']:.3f} [{r['wall_sec']:.1f}s]", to_stdout=True)

    for c in CONDS_83A:
        recs_83a[c].sort(key=lambda r: int(r["seed"]))
    for c in CONDS_83B:
        recs_83b[c].sort(key=lambda r: int(r["seed"]))

    # Summaries strictly over solved seeds (Gate 1)
    conds_83a_sum: Dict[str, Any] = {}
    map_83a: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for c in CONDS_83A:
        rs = recs_83a[c]
        map_83a[c] = {int(r["seed"]): r for r in rs}
        sol = [r for r in rs if r["solved"]]
        n_sig = sum(1 for r in sol if r["p_ddi3_sig"])
        conds_83a_sum[c] = {
            "n_total": len(rs), "n_solved": len(sol), "n_unsolved": len(rs) - len(sol),
            "unsolved_seeds": [int(r["seed"]) for r in rs if not r["solved"]],
            "solve_rate_pct": round(100.0 * len(sol) / max(1, len(rs)), 2),
            "p_ddi3_sig_count": int(n_sig),
            "p_ddi3_sig_rate_pct": round(100.0 * n_sig / max(1, len(sol)), 2) if sol else 0.0,
            "ddi3": summarize_solved_metric(rs, "ddi3"),
            "ddi3_null": summarize_solved_metric(rs, "ddi3_null"),
            "ddi3_excess": summarize_solved_metric(rs, "ddi3_excess"),
            "n_used": summarize_solved_metric(rs, "n_used"),
            "n_wall_evicted": summarize_solved_metric(rs, "n_wall_evicted"),
        }

    conds_83b_sum: Dict[str, Any] = {}
    map_83b: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for c in CONDS_83B:
        rs = recs_83b[c]
        map_83b[c] = {int(r["seed"]): r for r in rs}
        sol = [r for r in rs if r["solved"]]
        n_sig = sum(1 for r in sol if r["p_dbds_sig"])
        conds_83b_sum[c] = {
            "n_total": len(rs), "n_solved": len(sol), "n_unsolved": len(rs) - len(sol),
            "unsolved_seeds": [int(r["seed"]) for r in rs if not r["solved"]],
            "solve_rate_pct": round(100.0 * len(sol) / max(1, len(rs)), 2),
            "p_dbds_sig_count": int(n_sig),
            "p_dbds_sig_rate_pct": round(100.0 * n_sig / max(1, len(sol)), 2) if sol else 0.0,
            "port_detour_ratio": summarize_solved_metric(rs, "port_detour_ratio"),
            "port_midpoint_dist_ratio": summarize_solved_metric(rs, "port_midpoint_dist_ratio"),
            "port_symmetry_index": summarize_solved_metric(rs, "port_symmetry_index"),
            "port_bridge_betweenness_score": summarize_solved_metric(rs, "port_bridge_betweenness_score"),
            "elem_detour_ratio": summarize_solved_metric(rs, "elem_detour_ratio"),
            "elem_bridge_betweenness_score": summarize_solved_metric(rs, "elem_bridge_betweenness_score"),
            "dbds": summarize_solved_metric(rs, "dbds"),
            "dbds_null": summarize_solved_metric(rs, "dbds_null"),
            "dbds_kmeans": summarize_solved_metric(rs, "dbds_kmeans"),
            "a_pathway_score": summarize_solved_metric(rs, "a_pathway_score"),
            "b_pathway_score": summarize_solved_metric(rs, "b_pathway_score"),
            "c_bridge_selectivity": summarize_solved_metric(rs, "c_bridge_selectivity"),
            "n_used": summarize_solved_metric(rs, "n_used"),
            "n_wall_evicted": summarize_solved_metric(rs, "n_wall_evicted"),
        }

    contrasts: Dict[str, Dict[str, Any]] = {
        "83A_DDI3_indep3_vs_shared3": paired_solved_contrast(map_83a["indep3"], map_83a["shared3"], "ddi3", tost_margin=0.10),
        "83A_DDI3_indep3_vs_frozen3": paired_solved_contrast(map_83a["indep3"], map_83a["frozen3"], "ddi3", tost_margin=0.10),
        "83A_DDI3_indep3_vs_null": paired_solved_contrast(map_83a["indep3"], map_83a["indep3"], "ddi3", "ddi3_null", tost_margin=0.10),
        "83B_Betweenness_bridge_vs_unbridged": paired_solved_contrast(map_83b["bridge"], map_83b["unbridged_ctrl"], "port_bridge_betweenness_score", tost_margin=0.10),
        "83B_Betweenness_bridge_vs_frozen": paired_solved_contrast(map_83b["bridge"], map_83b["frozen_bridge"], "port_bridge_betweenness_score", tost_margin=0.10),
        "83B_MidDist_bridge_vs_unbridged": paired_solved_contrast(map_83b["bridge"], map_83b["unbridged_ctrl"], "port_midpoint_dist_ratio", tost_margin=0.10),
        "83B_DBDS_bridge_vs_frozen": paired_solved_contrast(map_83b["bridge"], map_83b["frozen_bridge"], "dbds", tost_margin=0.10),
        "83B_DBDS_bridge_vs_null": paired_solved_contrast(map_83b["bridge"], map_83b["bridge"], "dbds", "dbds_null", tost_margin=0.10),
        "83B_CBridgeSel_bridge_vs_frozen": paired_solved_contrast(map_83b["bridge"], map_83b["frozen_bridge"], "c_bridge_selectivity", tost_margin=0.10),
        "83B_CBridgeSel_bridge_vs_unbridged": paired_solved_contrast(map_83b["bridge"], map_83b["unbridged_ctrl"], "c_bridge_selectivity", tost_margin=0.10),
    }
    add_holm(contrasts, key="p_t", out_key="p_holm")

    all_recs = [r for c in CONDS_83A for r in recs_83a[c]] + [r for c in CONDS_83B for r in recs_83b[c]]
    worker_peak = max([float(r.get("peak_vram_gb", 0.0)) for r in all_recs] + [float(peak_vram_gb)])
    peak_vram_gb = round(worker_peak * max_w, 4) if torch.cuda.is_available() else 0.0
    vram_ok = (peak_vram_gb <= 4.0)
    gate1_pass = (
        conds_83a_sum["indep3"]["n_solved"] >= 1
        and conds_83a_sum["shared3"]["n_solved"] >= 1
        and conds_83b_sum["bridge"]["n_solved"] >= 1
        and conds_83b_sum["unbridged_ctrl"]["n_solved"] >= 1
        and all(r["beats_trivial"] for r in all_recs if r["solved"])
    )
    gate2_pass = all(bool(r["gate2_pass"]) for r in all_recs)
    min_train_ctrl = 1 if smoke else 7
    gate3_pass = (
        conds_83a_sum["shared3"]["n_solved"] >= min_train_ctrl
        and conds_83b_sum["unbridged_ctrl"]["n_solved"] >= min_train_ctrl
        and all(r["coupling_mode"] == "distance_gaussian_only" for r in all_recs)
    )

    out = sanitize_json({
        "experiment": "exp83_triple_dissociation_and_bridge_circuit",
        "smoke": bool(smoke),
        "offline_guard": bool(assert_offline),
        "seeds": [int(s) for s in seeds],
        "steps_83a": int(steps_83a),
        "steps_83b": int(steps_83b),
        "n_null": int(n_null),
        "max_peak_vram_gb": float(peak_vram_gb),
        "vram_ok": bool(vram_ok),
        "sanity_gates": {
            "gate1_trivial_and_unsolved_pass": bool(gate1_pass),
            "gate2_zero_lesion_identity_pass": bool(gate2_pass),
            "gate2_max_abs_diff": float(max(r["gate2_max_abs_diff"] for r in all_recs)),
            "gate3_fair_controls_and_no_qk_pass": bool(gate3_pass),
            "frozen3_n_solved": int(conds_83a_sum["frozen3"]["n_solved"]),
            "frozen_bridge_n_solved": int(conds_83b_sum["frozen_bridge"]["n_solved"]),
        },
        "conditions_83a": conds_83a_sum,
        "conditions_83b": conds_83b_sum,
        "contrasts": contrasts,
        "records_83a": recs_83a,
        "records_83b": recs_83b,
        "total_wall_sec": round(time.time() - t0, 2),
    })

    out_json = RESULTS_DIR / f"{pre}exp83_triple_dissociation_and_bridge_circuit.json"
    atomic_write_json(out_json, out)
    if plot:
        _build_plots_and_html(out, smoke=smoke)
    logger.log(
        f"=== DONE Exp 83 in {out['total_wall_sec']:.1f}s | gates=({gate1_pass},{gate2_pass},{gate3_pass}) "
        f"| 83A indep3 DDI3={conds_83a_sum['indep3']['ddi3']['mean']} | 83B bridge DBDS={conds_83b_sum['bridge']['dbds']['mean']} ===",
        to_stdout=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--workers", type=int, default=3 if torch.cuda.is_available() else DEFAULT_CPU_WORKERS)
    args = ap.parse_args()
    if args.run or args.smoke:
        run_exp83(smoke=args.smoke, assert_offline=args.assert_offline, workers=args.workers, plot=(args.plot or args.smoke))
    elif args.plot:
        out_json = RESULTS_DIR / "exp83_triple_dissociation_and_bridge_circuit.json"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        _build_plots_and_html(data, smoke=False)


if __name__ == "__main__":
    main()
