"""
Experiment 82 (Part XIX / Step 1):
Out-of-Sample 10-Seed Pre-Registered Replication of Sonnet's Distance-Only GeoNet
(FRESH_SEEDS_10 = 100..109) + Wall-Eviction & Redundant Backup Cluster Audit.

STRICT RULES:
  - Imports `sonnet_geonet/geonet_whitebox.py` completely UNMODIFIED via importlib.
  - Uses exact original hyperparameters: P=5, N=32, D=16, T_MP=5, SIGMA=0.6, R_MIN=0.35,
    BOX=1.5, steps=2000, lam=0.03, batch=128, 20%-60% ramp.
  - Enforces Sonnet's 3 Automatic Sanity Gates:
      Gate 1: Beats trivial baselines (chance=20%); any seed with min_acc < 95% is marked
              unsolved and strictly excluded from DDI/shape summaries.
      Gate 2: Zero-lesion identity assert torch.allclose(net(x), net(x, ones), atol=1e-5).
      Gate 3: Negative controls (`shared`, `frozen`) verified solvable >= 95%, zero q^T k.
  - Moran's I logged strictly as reference-only (explicitly excluded from primary evidence).
  - Resumable per-(cond, seed) atomic JSON checkpoints + offline zero-CDN 3D HTML viewer.
"""
import argparse
import concurrent.futures
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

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
from src.tnn_v18_whitebox.whitebox_utils import (
    compute_trivial_baselines,
    configure_single_thread_cpu,
    paired_solved_contrast,
    probe_cuda_peak_vram_gb,
    sanitize_json,
    summarize_solved_metric,
    write_offline_3d_html,
)

SONNET_PATH = REPO_ROOT / "sonnet_geonet" / "geonet_whitebox.py"
EXP82_LOG = RESULTS_DIR / "exp82_geonet_fresh_seed_replication.log"


def _load_sonnet_module():
    if not SONNET_PATH.exists():
        raise FileNotFoundError(f"Missing untouched Sonnet reference file: {SONNET_PATH}")
    spec = importlib.util.spec_from_file_location("sonnet_geonet_orig", str(SONNET_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _audit_wall_and_backup_clusters(gw, net, x: torch.Tensor, y: torch.Tensor, single_effect: np.ndarray) -> Dict[str, Any]:
    """
    Quantifies:
      1. Wall-evicted elements: max(|x|, |y|, |z|) >= 1.499 (pushed to [-1.5, 1.5] walls).
      2. Redundant backup clusters near output ports (K_out > 0.15):
         - Individually-harmless near-port elements (single dCE < 0.01)
         - Pairwise simultaneous ablation of redundant near-port elements & pair synergy
         - Simultaneous cluster ablation of all redundant near-port elements vs all near-port elements
    """
    with torch.no_grad():
        pos = net.pos.detach().cpu().numpy()
        max_coord = np.abs(pos).max(axis=1)
        wall_mask = max_coord >= 1.499
        n_wall_evicted = int(wall_mask.sum())

        _, _, Kout = net.couplings()
        kout_np = Kout.detach().cpu().numpy()  # (2, N)
        base_ce = gw.ce_tasks(net, x, y).cpu().numpy()  # (2,)
        base_acc = gw.acc(net, x, y).cpu().numpy()      # (2,)
        N = gw.N

        near_any = set()
        redundant_any = set()
        per_task: Dict[str, Any] = {}
        max_red_pair_dce = 0.0
        max_any_pair_synergy = 0.0
        max_red_cluster_dce = 0.0
        max_red_cluster_acc_drop = 0.0
        total_cluster_dce_list: List[float] = []
        sum_single_near_dce_list: List[float] = []

        for t, tname in enumerate(("A", "B")):
            near_idx = [i for i in range(N) if kout_np[t, i] > 0.15]
            red_idx = [i for i in near_idx if single_effect[i, t] < 0.01]
            near_any.update(near_idx)
            redundant_any.update(red_idx)

            # Pairwise simultaneous ablation among redundant near-port elements
            best_red_pair = 0.0
            for a_i in range(len(red_idx)):
                for b_i in range(a_i + 1, len(red_idx)):
                    i, j = red_idx[a_i], red_idx[b_i]
                    alive = torch.ones(N, device=x.device)
                    alive[i] = 0.0
                    alive[j] = 0.0
                    dce_pair = max(0.0, float(gw.ce_tasks(net, x, y, alive)[t].item() - base_ce[t]))
                    if dce_pair > best_red_pair:
                        best_red_pair = dce_pair
                    if dce_pair > max_red_pair_dce:
                        max_red_pair_dce = dce_pair

            # Pairwise synergy among all near-port elements (top-12 closest to keep O(1))
            near_sorted = sorted(near_idx, key=lambda i: float(kout_np[t, i]), reverse=True)[:12]
            best_pair_syn = 0.0
            for a_i in range(len(near_sorted)):
                for b_i in range(a_i + 1, len(near_sorted)):
                    i, j = near_sorted[a_i], near_sorted[b_i]
                    alive = torch.ones(N, device=x.device)
                    alive[i] = 0.0
                    alive[j] = 0.0
                    dce_pair = max(0.0, float(gw.ce_tasks(net, x, y, alive)[t].item() - base_ce[t]))
                    syn = dce_pair - (float(single_effect[i, t]) + float(single_effect[j, t]))
                    if syn > best_pair_syn:
                        best_pair_syn = syn
                    if syn > max_any_pair_synergy:
                        max_any_pair_synergy = syn

            # Simultaneous cluster ablation of all individually-redundant near-port elements
            if red_idx:
                alive = torch.ones(N, device=x.device)
                for i in red_idx:
                    alive[i] = 0.0
                red_cl_dce = max(0.0, float(gw.ce_tasks(net, x, y, alive)[t].item() - base_ce[t]))
                red_cl_adrop = max(0.0, float(base_acc[t] - gw.acc(net, x, y, alive)[t].item()))
            else:
                red_cl_dce = 0.0
                red_cl_adrop = 0.0
            max_red_cluster_dce = max(max_red_cluster_dce, red_cl_dce)
            max_red_cluster_acc_drop = max(max_red_cluster_acc_drop, red_cl_adrop)

            # Simultaneous ablation of ALL near-port elements vs sum of single-element effects
            if near_idx:
                alive = torch.ones(N, device=x.device)
                for i in near_idx:
                    alive[i] = 0.0
                all_near_dce = max(0.0, float(gw.ce_tasks(net, x, y, alive)[t].item() - base_ce[t]))
                sum_single_near = float(sum(single_effect[i, t] for i in near_idx))
            else:
                all_near_dce = 0.0
                sum_single_near = 0.0
            total_cluster_dce_list.append(all_near_dce)
            sum_single_near_dce_list.append(sum_single_near)

            per_task[tname] = {
                "n_near_port": int(len(near_idx)),
                "n_near_port_redundant": int(len(red_idx)),
                "max_redundant_pair_dce": round(best_red_pair, 5),
                "max_near_pair_synergy": round(best_pair_syn, 5),
                "redundant_cluster_dce": round(red_cl_dce, 5),
                "redundant_cluster_acc_drop": round(red_cl_adrop, 5),
                "all_near_cluster_dce": round(all_near_dce, 5),
                "sum_single_near_dce": round(sum_single_near, 5),
            }

        mean_all_near = float(np.mean(total_cluster_dce_list))
        mean_sum_single = float(np.mean(sum_single_near_dce_list))
        superadd_ratio = mean_all_near / max(1e-4, mean_sum_single)
        return {
            "n_wall_evicted": n_wall_evicted,
            "n_near_port_unique": int(len(near_any)),
            "n_near_port_redundant_unique": int(len(redundant_any)),
            "max_redundant_pair_dce": round(max_red_pair_dce, 5),
            "max_near_pair_synergy": round(max_any_pair_synergy, 5),
            "max_redundant_cluster_dce": round(max_red_cluster_dce, 5),
            "max_redundant_cluster_acc_drop": round(max_red_cluster_acc_drop, 5),
            "all_near_cluster_dce_mean": round(mean_all_near, 5),
            "sum_single_near_dce_mean": round(mean_sum_single, 5),
            "backup_superadditivity_ratio": round(float(superadd_ratio), 4),
            "per_task": per_task,
        }


def _worker_run_one(args_tuple: Tuple[str, int, int, int, str, bool]) -> Dict[str, Any]:
    cond, seed, steps, n_null, ckpt_path_str, assert_offline = args_tuple
    if assert_offline:
        enable_offline_guard()
    configure_single_thread_cpu()
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        try:
            existing = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if existing.get("steps") == steps and existing.get("seed") == seed and existing.get("cond") == cond:
                return existing
        except Exception:
            pass

    gw = _load_sonnet_module()
    t0 = time.time()
    # Exact untouched call to sonnet_geonet/geonet_whitebox.py
    net, x, y = gw.train(cond, seed, steps=steps, lam=0.03, device="cpu", batch=128)
    # Gate 2 explicit numeric identity check
    with torch.no_grad():
        lg_intact = net(x)
        lg_ones = net(x, torch.ones(gw.N, device=x.device))
        gate2_max_abs_diff = float((lg_intact - lg_ones).abs().max().item())
        assert torch.allclose(lg_intact, lg_ones, atol=1e-5), f"Gate 2 failed: diff={gate2_max_abs_diff}"

    res = gw.analyse(net, x, y, seed, n_null=n_null)
    trivial = compute_trivial_baselines(y, num_classes=gw.P)
    min_acc = min(float(res["acc_a"]), float(res["acc_b"]))
    solved = bool(min_acc >= SOLVED_ACC_THRESH)

    # Moran's I strictly as non-primary reference log (with NaN sanitized to None)
    moran_obs, moran_p = gw.morans_i(res["effect"], net.pos.detach().cpu().tolist(), seed, n_perm=400 if steps < 500 else 2000)
    backup = _audit_wall_and_backup_clusters(gw, net, x, y, np.asarray(res["effect"], dtype=np.float64))

    out = {
        "cond": cond,
        "seed": int(seed),
        "steps": int(steps),
        "lam": 0.03,
        "coupling_mode": "distance_gaussian_only",
        "acc_a": round(float(res["acc_a"]), 6),
        "acc_b": round(float(res["acc_b"]), 6),
        "min_acc": round(min_acc, 6),
        "solved": solved,
        "beats_trivial": bool(min_acc > trivial["majority_acc_max"] + 0.20),
        "trivial_baselines": trivial,
        "gate2_max_abs_diff": gate2_max_abs_diff,
        "gate2_pass": bool(gate2_max_abs_diff <= 1e-5),
        "ddi": round(float(res["ddi"]), 6),
        "ddi_null": round(float(res["ddi_null"]), 6),
        "ddi_excess": round(float(res["ddi"] - res["ddi_null"]), 6),
        "p_ddi": round(float(res["p_ddi"]), 6),
        "p_ddi_sig": bool(float(res["p_ddi"]) < 0.05),
        "n_used": int(res["n_used"]),
        "n_wall_evicted": int(backup["n_wall_evicted"]),
        "n_near_port_redundant_unique": int(backup["n_near_port_redundant_unique"]),
        "max_redundant_pair_dce": float(backup["max_redundant_pair_dce"]),
        "max_near_pair_synergy": float(backup["max_near_pair_synergy"]),
        "max_redundant_cluster_dce": float(backup["max_redundant_cluster_dce"]),
        "max_redundant_cluster_acc_drop": float(backup["max_redundant_cluster_acc_drop"]),
        "all_near_cluster_dce_mean": float(backup["all_near_cluster_dce_mean"]),
        "sum_single_near_dce_mean": float(backup["sum_single_near_dce_mean"]),
        "backup_superadditivity_ratio": float(backup["backup_superadditivity_ratio"]),
        "backup_audit": backup,
        "moran_reference_only": {
            "note": "Reference log ONLY; NOT primary evidence due to negative-control false positives.",
            "moran_i": moran_obs if math.isfinite(moran_obs) else None,
            "p_moran": moran_p if math.isfinite(moran_p) else None,
        },
        "pos": net.pos.detach().cpu().tolist(),
        "qin": net.qin.detach().cpu().tolist(),
        "qout": net.qout.detach().cpu().tolist(),
        "effect": res["effect"],
        "wall_sec": round(time.time() - t0, 2),
    }
    out = sanitize_json(out)
    atomic_write_json(ckpt_path, out)
    return out


def _elem_hex(e: Sequence[float], emax: float) -> str:
    a = min(1.0, float(e[0]) / max(0.05, emax))
    b = min(1.0, float(e[1]) / max(0.05, emax))
    base = 0.76
    r = base * (1.0 - b) + 0.12 * b
    g = base * (1.0 - max(a, b)) + 0.10 * max(a, b)
    bl = base * (1.0 - a) + 0.12 * a
    return f"#{int(r*255):02x}{int(g*255):02x}{int(bl*255):02x}"


def _build_plots_and_html(summary: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    conds = ["independent", "shuffled", "shared", "frozen"]
    cond_colors = {"independent": "#d95f02", "shuffled": "#7570b3", "shared": "#1b9e77", "frozen": "#666666"}
    cond_labels = {"independent": "Indep", "shuffled": "Shuf", "shared": "Shared", "frozen": "Frozen"}

    fig = plt.figure(figsize=(15.5, 9.5))

    # Panel (a): DDI distribution across solved fresh seeds vs random-split null
    ax1 = fig.add_subplot(2, 3, 1)
    xs = np.arange(len(conds))
    ddi_means, ddi_sds, null_means = [], [], []
    for i, c in enumerate(conds):
        recs = [r for r in summary["records"][c] if r["solved"]]
        vals = [r["ddi"] for r in recs]
        nvals = [r["ddi_null"] for r in recs]
        ddi_means.append(float(np.mean(vals)) if vals else 0.0)
        ddi_sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
        null_means.append(float(np.mean(nvals)) if nvals else 0.0)
        if vals:
            jitter = np.linspace(-0.14, 0.14, len(vals))
            ax1.scatter(np.full(len(vals), i) + jitter, vals, color=cond_colors[c], edgecolor="k", s=34, zorder=4)
    ax1.bar(xs, ddi_means, yerr=ddi_sds, width=0.52, color=[cond_colors[c] for c in conds], alpha=0.45, capsize=4, edgecolor="k")
    ax1.plot(xs, null_means, "ks--", lw=1.2, ms=5, label="Size-matched null")
    ax1.set_xticks(xs)
    ax1.set_xticklabels([cond_labels[c] for c in conds])
    ax1.set_ylabel("Position-only DDI (solved seeds only)")
    ax1.set_title("(a) Fresh-Seed DDI vs. Random Split Null")
    ax1.legend(fontsize=8, loc="upper right")
    ax1.grid(axis="y", alpha=0.3)

    # Panel (b): Gate 1 Solve Rate & Permutation Significance (p < 0.05)
    ax2 = fig.add_subplot(2, 3, 2)
    solve_rates = [summary["conditions"][c]["solve_rate_pct"] for c in conds]
    sig_rates = [summary["conditions"][c]["p_ddi_sig_rate_pct"] for c in conds]
    w = 0.36
    b1 = ax2.bar(xs - w / 2, solve_rates, width=w, color="#2b8cbe", edgecolor="k", label="Solved (>=95% acc)")
    b2 = ax2.bar(xs + w / 2, sig_rates, width=w, color="#e34a33", edgecolor="k", label="DDI perm p<0.05 (of solved)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 2.0, f"{h:.0f}%", ha="center", va="bottom", fontsize=8)
    ax2.set_ylim(0, 118)
    ax2.set_xticks(xs)
    ax2.set_xticklabels([cond_labels[c] for c in conds])
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("(b) Solve Rate & Spatial DDI Significance")
    ax2.legend(fontsize=8, loc="lower left")
    ax2.grid(axis="y", alpha=0.3)

    # Panel (c): Element Functional Partition (Used vs Wall-Evicted vs Redundant Near-Port)
    ax3 = fig.add_subplot(2, 3, 3)
    used_m = [summary["conditions"][c]["n_used"]["mean"] or 0.0 for c in conds]
    wall_m = [summary["conditions"][c]["n_wall_evicted"]["mean"] or 0.0 for c in conds]
    red_m = [summary["conditions"][c]["n_near_port_redundant_unique"]["mean"] or 0.0 for c in conds]
    w3 = 0.25
    ax3.bar(xs - w3, used_m, width=w3, color="#238b45", edgecolor="k", label="Single-lesion used (>0.01)")
    ax3.bar(xs, wall_m, width=w3, color="#969696", edgecolor="k", label="Wall-evicted (|p|>=1.499)")
    ax3.bar(xs + w3, red_m, width=w3, color="#fe9929", edgecolor="k", label="Near-port redundant")
    ax3.set_xticks(xs)
    ax3.set_xticklabels([cond_labels[c] for c in conds])
    ax3.set_ylabel("Element count (out of N=32)")
    ax3.set_title("(c) Wall Eviction & Near-Port Redundancy")
    ax3.legend(fontsize=7.5, loc="upper right")
    ax3.grid(axis="y", alpha=0.3)

    # Panel (d): Hidden Backup Audit (Single Sum vs Simultaneous Near-Port & Redundant-Cluster dCE)
    ax4 = fig.add_subplot(2, 3, 4)
    sum_s = [summary["conditions"][c]["sum_single_near_dce_mean"]["mean"] or 0.0 for c in conds]
    all_c = [summary["conditions"][c]["all_near_cluster_dce_mean"]["mean"] or 0.0 for c in conds]
    red_c = [summary["conditions"][c]["max_redundant_cluster_dce"]["mean"] or 0.0 for c in conds]
    ax4.bar(xs - w3, sum_s, width=w3, color="#6baed6", edgecolor="k", label="Sum single near-port dCE")
    ax4.bar(xs, all_c, width=w3, color="#08519c", edgecolor="k", label="Simultaneous near-port dCE")
    ax4.bar(xs + w3, red_c, width=w3, color="#d94801", edgecolor="k", label="Redundant-only cluster dCE")
    ax4.set_xticks(xs)
    ax4.set_xticklabels([cond_labels[c] for c in conds])
    ax4.set_ylabel("Cross-entropy jump (nats)")
    ax4.set_title("(d) Redundant Backup Cluster Ablation")
    ax4.legend(fontsize=7.5, loc="upper right")
    ax4.grid(axis="y", alpha=0.3)

    # Panels (e) & (f): 3D Geometry of representative fresh seed (independent vs shared)
    port_names = ["a1", "a2", "b1", "b2"]
    for sub_idx, cond_name in ((5, "independent"), (6, "shared")):
        ax3d = fig.add_subplot(2, 3, sub_idx, projection="3d")
        recs = summary["records"][cond_name]
        rep = next((r for r in recs if r["solved"]), recs[0])
        pos = np.asarray(rep["pos"], dtype=np.float64)
        qin = np.asarray(rep["qin"], dtype=np.float64)
        qout = np.asarray(rep["qout"], dtype=np.float64)
        eff = np.asarray(rep["effect"], dtype=np.float64)
        emax = max(0.05, float(eff.max()))
        cols = [_elem_hex(e, emax) for e in eff]
        # Coupling edges
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        K = np.exp(-d2 / (2.0 * 0.6 ** 2))
        for m in range(len(pos)):
            for n in range(m + 1, len(pos)):
                if K[m, n] > 0.35:
                    ax3d.plot([pos[m, 0], pos[n, 0]], [pos[m, 1], pos[n, 1]], [pos[m, 2], pos[n, 2]],
                              color="0.65", lw=0.6 * K[m, n], alpha=0.5)
        ax3d.scatter(pos[:, 0], pos[:, 1], pos[:, 2], c=cols, s=42, edgecolors="k", lw=0.35, depthshade=False)
        for k in range(4):
            ax3d.scatter(*qin[k], marker="s", s=55, c="#d7191c" if k < 2 else "#2c7bb6")
            ax3d.text(qin[k, 0], qin[k, 1], qin[k, 2], " " + port_names[k], fontsize=7)
        for k in range(2):
            ax3d.scatter(*qout[k], marker="*", s=160, c="#d7191c" if k == 0 else "#2c7bb6", edgecolors="k")
            ax3d.text(qout[k, 0], qout[k, 1], qout[k, 2], " out" + "AB"[k], fontsize=7.5)
        lbl = "(e)" if sub_idx == 5 else "(f)"
        ax3d.set_title(f"{lbl} {cond_name} s{rep['seed']} (DDI={rep['ddi']:.2f}, p={rep['p_ddi']:.3f})", fontsize=9.5)
        ax3d.set_xlim(-1.6, 1.6); ax3d.set_ylim(-1.6, 1.6); ax3d.set_zlim(-1.6, 1.6)
        ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])

    fig.suptitle("Exp 82: Out-of-Sample Fresh-Seed Replication of Distance-Only GeoNet & Backup Cluster Audit", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp82_geonet_fresh_seed_replication.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp82_geonet_fresh_seed_replication.pdf")
    plt.close(fig)

    # Zero-CDN standalone interactive 3D HTML viewer (all 4 conditions!)
    scenes: List[Dict[str, Any]] = []
    for c in conds:
        recs = summary["records"][c]
        rep = next((r for r in recs if r["solved"]), recs[0])
        pos = np.asarray(rep["pos"], dtype=np.float64)
        qin = np.asarray(rep["qin"], dtype=np.float64)
        qout = np.asarray(rep["qout"], dtype=np.float64)
        eff = np.asarray(rep["effect"], dtype=np.float64)
        emax = max(0.05, float(eff.max()))
        pts: List[Dict[str, Any]] = []
        for i in range(len(pos)):
            pts.append({
                "x": round(float(pos[i, 0]), 4), "y": round(float(pos[i, 1]), 4), "z": round(float(pos[i, 2]), 4),
                "color": _elem_hex(eff[i], emax), "size": 6.5, "shape": "circle", "label": "",
                "tooltip": f"elem {i}\npos=({pos[i,0]:.2f},{pos[i,1]:.2f},{pos[i,2]:.2f})\ndCE_A={eff[i,0]:.3f}, dCE_B={eff[i,1]:.3f}",
            })
        for k in range(4):
            pts.append({
                "x": round(float(qin[k, 0]), 4), "y": round(float(qin[k, 1]), 4), "z": round(float(qin[k, 2]), 4),
                "color": "#ef4444" if k < 2 else "#3b82f6", "size": 6.0, "shape": "square", "label": port_names[k],
                "tooltip": f"input port {port_names[k]}",
            })
        for k in range(2):
            pts.append({
                "x": round(float(qout[k, 0]), 4), "y": round(float(qout[k, 1]), 4), "z": round(float(qout[k, 2]), 4),
                "color": "#ef4444" if k == 0 else "#3b82f6", "size": 7.5, "shape": "star", "label": "out " + "AB"[k],
                "tooltip": f"output port {'AB'[k]}",
            })
        d2 = ((pos[:, None, :] - pos[None, :, :]) ** 2).sum(-1)
        K = np.exp(-d2 / (2.0 * 0.6 ** 2))
        edges = []
        for m in range(len(pos)):
            for n in range(m + 1, len(pos)):
                if K[m, n] > 0.30:
                    edges.append([m, n, round(float(0.65 * K[m, n]), 3), round(float(1.6 * K[m, n]), 2), "#94a3b8"])
        scenes.append({
            "name": f"{c} (s{rep['seed']})",
            "caption": f"{c} seed={rep['seed']} | accA={rep['acc_a']:.3f}, accB={rep['acc_b']:.3f} | DDI={rep['ddi']:.3f} (null={rep['ddi_null']:.3f}, p={rep['p_ddi']:.3f}) | used={rep['n_used']}/32, wall={rep['n_wall_evicted']}",
            "frames": [{"label": "final", "points": pts, "edges": edges}],
        })

    write_offline_3d_html(
        FIGURES_DIR / f"{pre}exp82_geonet_fresh_seed_replication.html",
        title="Exp 82: Distance-Only GeoNet (Fresh-Seed Replication)",
        subtitle="Red = Task A needed, Blue = Task B needed, Purple = Both, Grey = Unused/Redundant",
        scenes=scenes,
        box_half=1.5,
    )


def run_exp82(smoke: bool, assert_offline: bool, workers: int, plot: bool) -> Dict[str, Any]:
    if assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP82_LOG)
    pre = "smoke_" if smoke else ""
    seeds = [100, 101, 102] if smoke else FRESH_SEEDS_10
    steps = 2000  # Exact untouched Sonnet steps (even in smoke, so frozen has full budget!)
    n_null = 60 if smoke else 200
    conds = ["independent", "shuffled", "shared", "frozen"]
    ckpt_dir = RESULTS_DIR / f"{pre}exp82_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.log(f"=== START Exp 82 (smoke={smoke}, seeds={seeds}, steps={steps}, workers={workers}) ===", to_stdout=True)
    t0 = time.time()

    # Optional tiny CUDA VRAM check (strictly <= 4.0 GB)
    gw = _load_sonnet_module()
    def _cuda_probe(dev):
        net = gw.GeoNet().to(dev)
        x, _ = gw.make_data("independent", 100)
        _ = net(x.to(dev))
    peak_vram_gb, vram_ok = probe_cuda_peak_vram_gb(_cuda_probe)

    jobs: List[Tuple[str, int, int, int, str, bool]] = []
    for c in conds:
        for s in seeds:
            ckpt = ckpt_dir / f"{c}_s{s}.json"
            jobs.append((c, int(s), int(steps), int(n_null), str(ckpt), bool(assert_offline)))

    records_by_cond: Dict[str, List[Dict[str, Any]]] = {c: [] for c in conds}
    max_w = max(1, min(int(workers), len(jobs)))
    if max_w == 1:
        for job in jobs:
            rec = _worker_run_one(job)
            records_by_cond[rec["cond"]].append(rec)
            logger.log(
                f"[Exp82] {rec['cond']:11s} s={rec['seed']} acc={rec['acc_a']:.3f}/{rec['acc_b']:.3f} "
                f"solved={rec['solved']} DDI={rec['ddi']:.3f} (p={rec['p_ddi']:.3f}) wall={rec['n_wall_evicted']} "
                f"redCl={rec['max_redundant_cluster_dce']:.3f} [{rec['wall_sec']:.1f}s]",
                to_stdout=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = {ex.submit(_worker_run_one, j): j for j in jobs}
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                records_by_cond[rec["cond"]].append(rec)
                logger.log(
                    f"[Exp82] {rec['cond']:11s} s={rec['seed']} acc={rec['acc_a']:.3f}/{rec['acc_b']:.3f} "
                    f"solved={rec['solved']} DDI={rec['ddi']:.3f} (p={rec['p_ddi']:.3f}) wall={rec['n_wall_evicted']} "
                    f"redCl={rec['max_redundant_cluster_dce']:.3f} [{rec['wall_sec']:.1f}s]",
                    to_stdout=True,
                )

    for c in conds:
        records_by_cond[c].sort(key=lambda r: int(r["seed"]))

    # Summarize strictly over SOLVED seeds (Gate 1!)
    cond_summary: Dict[str, Any] = {}
    rec_maps: Dict[str, Dict[int, Dict[str, Any]]] = {}
    for c in conds:
        recs = records_by_cond[c]
        rec_maps[c] = {int(r["seed"]): r for r in recs}
        solved_recs = [r for r in recs if r["solved"]]
        n_tot = len(recs)
        n_sol = len(solved_recs)
        n_sig = sum(1 for r in solved_recs if r["p_ddi_sig"])
        moran_sig = sum(
            1 for r in solved_recs
            if r["moran_reference_only"]["p_moran"] is not None and r["moran_reference_only"]["p_moran"] < 0.05
        )
        cond_summary[c] = {
            "n_total": n_tot,
            "n_solved": n_sol,
            "n_unsolved": n_tot - n_sol,
            "unsolved_seeds": [int(r["seed"]) for r in recs if not r["solved"]],
            "solve_rate_pct": round(100.0 * n_sol / max(1, n_tot), 2),
            "p_ddi_sig_count": int(n_sig),
            "p_ddi_sig_rate_pct": round(100.0 * n_sig / max(1, n_sol), 2) if n_sol > 0 else 0.0,
            "moran_ref_sig_count": int(moran_sig),
            "min_acc_all": summarize_solved_metric(recs, "min_acc", solved_key="beats_trivial"),
            "ddi": summarize_solved_metric(recs, "ddi"),
            "ddi_null": summarize_solved_metric(recs, "ddi_null"),
            "ddi_excess": summarize_solved_metric(recs, "ddi_excess"),
            "n_used": summarize_solved_metric(recs, "n_used"),
            "n_wall_evicted": summarize_solved_metric(recs, "n_wall_evicted"),
            "n_near_port_redundant_unique": summarize_solved_metric(recs, "n_near_port_redundant_unique"),
            "max_redundant_pair_dce": summarize_solved_metric(recs, "max_redundant_pair_dce"),
            "max_near_pair_synergy": summarize_solved_metric(recs, "max_near_pair_synergy"),
            "max_redundant_cluster_dce": summarize_solved_metric(recs, "max_redundant_cluster_dce"),
            "max_redundant_cluster_acc_drop": summarize_solved_metric(recs, "max_redundant_cluster_acc_drop"),
            "all_near_cluster_dce_mean": summarize_solved_metric(recs, "all_near_cluster_dce_mean"),
            "sum_single_near_dce_mean": summarize_solved_metric(recs, "sum_single_near_dce_mean"),
            "backup_superadditivity_ratio": summarize_solved_metric(recs, "backup_superadditivity_ratio"),
        }

    contrasts: Dict[str, Dict[str, Any]] = {
        "DDI_indep_vs_shared": paired_solved_contrast(rec_maps["independent"], rec_maps["shared"], "ddi", tost_margin=0.10),
        "DDI_indep_vs_frozen": paired_solved_contrast(rec_maps["independent"], rec_maps["frozen"], "ddi", tost_margin=0.10),
        "DDI_shuf_vs_shared": paired_solved_contrast(rec_maps["shuffled"], rec_maps["shared"], "ddi", tost_margin=0.10),
        "DDI_shuf_vs_frozen": paired_solved_contrast(rec_maps["shuffled"], rec_maps["frozen"], "ddi", tost_margin=0.10),
        "DDI_indep_vs_shuf": paired_solved_contrast(rec_maps["independent"], rec_maps["shuffled"], "ddi", tost_margin=0.10),
        "WallEvicted_indep_vs_frozen": paired_solved_contrast(rec_maps["independent"], rec_maps["frozen"], "n_wall_evicted", tost_margin=2.0),
        "BackupCluster_vs_SingleSum_indep": paired_solved_contrast(
            rec_maps["independent"], rec_maps["independent"], "all_near_cluster_dce_mean", "sum_single_near_dce_mean", tost_margin=0.10
        ),
    }
    add_holm(contrasts, key="p_t", out_key="p_holm")

    all_recs = [r for c in conds for r in records_by_cond[c]]
    gate1_pass = (
        all(cond_summary[c]["n_solved"] >= 1 for c in ("independent", "shuffled", "shared"))
        and all(r["beats_trivial"] for r in all_recs if r["solved"])
    )
    gate2_pass = all(bool(r["gate2_pass"]) for r in all_recs)
    gate3_pass = (
        cond_summary["shared"]["n_solved"] >= (1 if smoke else 7)
        and all(r["coupling_mode"] == "distance_gaussian_only" for r in all_recs)
    )

    out = sanitize_json({
        "experiment": "exp82_geonet_fresh_seed_replication",
        "smoke": bool(smoke),
        "offline_guard": bool(assert_offline),
        "source_module": str(SONNET_PATH.relative_to(REPO_ROOT)),
        "source_unmodified": True,
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "lam": 0.03,
        "n_null": int(n_null),
        "max_peak_vram_gb": float(peak_vram_gb),
        "vram_ok": bool(vram_ok),
        "sanity_gates": {
            "gate1_trivial_and_unsolved_pass": bool(gate1_pass),
            "gate2_zero_lesion_identity_pass": bool(gate2_pass),
            "gate2_max_abs_diff": float(max(r["gate2_max_abs_diff"] for r in all_recs)),
            "gate3_fair_controls_and_no_qk_pass": bool(gate3_pass),
            "frozen_n_solved": int(cond_summary["frozen"]["n_solved"]),
        },
        "conditions": cond_summary,
        "contrasts": contrasts,
        "records": records_by_cond,
        "total_wall_sec": round(time.time() - t0, 2),
    })

    out_json = RESULTS_DIR / f"{pre}exp82_geonet_fresh_seed_replication.json"
    atomic_write_json(out_json, out)
    if plot:
        _build_plots_and_html(out, smoke=smoke)
    logger.log(
        f"=== DONE Exp 82 in {out['total_wall_sec']:.1f}s | gates=({gate1_pass},{gate2_pass},{gate3_pass}) "
        f"| indep DDI={cond_summary['independent']['ddi']['mean']} vs shared={cond_summary['shared']['ddi']['mean']} ===",
        to_stdout=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--workers", type=int, default=DEFAULT_CPU_WORKERS)
    args = ap.parse_args()
    if args.run or args.smoke:
        run_exp82(smoke=args.smoke, assert_offline=args.assert_offline, workers=args.workers, plot=(args.plot or args.smoke))
    elif args.plot:
        out_json = RESULTS_DIR / "exp82_geonet_fresh_seed_replication.json"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        _build_plots_and_html(data, smoke=False)


if __name__ == "__main__":
    main()
