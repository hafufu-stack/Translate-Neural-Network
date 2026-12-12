"""
Project TNN - Phase 6: 3D Spatial Morphology & Self-Healing Cuboid Visualization
================================================================================
Renders authentic 3D (x, y, z) geometry from trained TNN inference snapshots:
  - Stable Backbone S rendered as translucent 3D anisotropic cuboids (4-cell & 8-cell).
  - Mobile Morphers M rendered with 3D translation trajectories (t=0 -> T) and
    final 1/4/8-cell morphologies.
  - Direct 3D side-by-side comparison of Intact Routing, 30% Lesion Strike (t=1),
    and Autonomous Self-Healed Reconfiguration (t=8, zero weight retraining).
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import numpy as np
from adjustText import adjust_text

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"


def make_cuboid_faces(center: np.ndarray, half_extents: np.ndarray):
    """Build 6 quadrilateral faces of a 3D cuboid centered at `center` with semi-axes `half_extents`."""
    cx, cy, cz = center
    rx, ry, rz = half_extents
    v = np.array([
        [cx - rx, cy - ry, cz - rz],
        [cx + rx, cy - ry, cz - rz],
        [cx + rx, cy + ry, cz - rz],
        [cx - rx, cy + ry, cz - rz],
        [cx - rx, cy - ry, cz + rz],
        [cx + rx, cy - ry, cz + rz],
        [cx + rx, cy + ry, cz + rz],
        [cx - rx, cy + ry, cz + rz],
    ])
    return [
        [v[0], v[1], v[2], v[3]],
        [v[4], v[5], v[6], v[7]],
        [v[0], v[1], v[5], v[4]],
        [v[2], v[3], v[7], v[6]],
        [v[1], v[2], v[6], v[5]],
        [v[4], v[7], v[3], v[0]],
    ]


def draw_3d_scene(ax, pos_traj, rad_traj, adj_mat, alive_mask, step_idx, ns=8, title="", show_trajectories=True):
    """Render 3D cuboids for S and large M, spheres/trajectories for M, and strong virtual links."""
    p = pos_traj[step_idx]      # (N, 3)
    r = rad_traj[step_idx]      # (N, 3)
    n_tot = p.shape[0]
    scale_vis = 0.24  # visual scaling so 1/4/8-cell cuboids fit cleanly in [-3.5, 3.5]^3

    # 1. Draw strong virtual adjacency edges
    for i in range(n_tot):
        if alive_mask[i] < 0.5:
            continue
        for j in range(i + 1, n_tot):
            if alive_mask[j] < 0.5:
                continue
            w = adj_mat[i, j]
            if w > 0.36:
                col = "#2980B9" if (i < ns or j < ns) else "#F39C12"
                ax.plot([p[i, 0], p[j, 0]], [p[i, 1], p[j, 1]], [p[i, 2], p[j, 2]],
                        color=col, alpha=min(0.65, float(w) * 0.7), lw=0.9 + 1.1 * float(w))

    # 2. Draw Stable Backbone S as translucent dark-navy 3D cuboids (4/8-cell hubs)
    for i in range(ns):
        faces = make_cuboid_faces(p[i], r[i] * scale_vis)
        poly = Poly3DCollection(faces, alpha=0.34, facecolor="#2C3E50", edgecolor="#F1C40F", linewidths=0.9)
        ax.add_collection3d(poly)
    ax.scatter(p[:ns, 0], p[:ns, 1], p[:ns, 2], s=36, color="#2C3E50", edgecolors="#F1C40F", lw=0.9, label="Stable S (4/8-cell)")

    # 3. Draw Mobile Morphers M (alive vs lesioned)
    if show_trajectories and step_idx > 0:
        for i in range(ns, n_tot):
            if alive_mask[i] >= 0.5:
                tr = pos_traj[:step_idx + 1, i, :]
                ax.plot(tr[:, 0], tr[:, 1], tr[:, 2], "-", color="#E67E22", alpha=0.60, lw=1.2)

    alive_m = [i for i in range(ns, n_tot) if alive_mask[i] >= 0.5]
    dead_m = [i for i in range(ns, n_tot) if alive_mask[i] < 0.5]

    for i in alive_m:
        vol = float(r[i, 0] * r[i, 1] * r[i, 2])
        if vol >= 2.6:  # Draw expanded 4-cell / 8-cell mobile elements as orange/green cuboids!
            faces = make_cuboid_faces(p[i], r[i] * scale_vis)
            fcol = "#27AE60" if len(dead_m) > 0 else "#E67E22"
            poly = Poly3DCollection(faces, alpha=0.28, facecolor=fcol, edgecolor=fcol, linewidths=0.7)
            ax.add_collection3d(poly)

    if alive_m:
        vols_a = np.prod(r[alive_m], axis=-1)
        m_col = "#27AE60" if len(dead_m) > 0 and step_idx > 1 else "#E67E22"
        ax.scatter(p[alive_m, 0], p[alive_m, 1], p[alive_m, 2],
                   s=20.0 + vols_a * 14.0, color=m_col, alpha=0.92, edgecolors="k", lw=0.5,
                   label="Surviving M (size~vol)")

    if dead_m:
        ax.scatter(p[dead_m, 0], p[dead_m, 1], p[dead_m, 2],
                   s=55, marker="x", color="#C0392B", lw=1.8, label="Destroyed M (30%)")

    lim = 3.2
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(-lim, lim)
    ax.set_xlabel("X", fontsize=8, labelpad=-4)
    ax.set_ylabel("Y", fontsize=8, labelpad=-4)
    ax.set_zlabel("Z", fontsize=8, labelpad=-4)
    ax.tick_params(labelsize=7)
    ax.view_init(elev=22, azim=36)
    ax.set_title(title, fontsize=10, fontweight="bold", pad=8)
    ax.legend(loc="upper left", fontsize=7.2)


def run_phase6_visualization():
    print("=" * 72)
    print("Project TNN - Phase 6: Generating 3D Morphology & Synthesis Figures")
    print("=" * 72)

    snap_path = RESULTS_DIR / "phase5_3d_snapshots.npz"
    if not snap_path.exists():
        raise FileNotFoundError(f"Missing {snap_path}; run phase5_compression_lesion.py first.")

    snaps = np.load(snap_path)
    p2 = json.loads((RESULTS_DIR / "phase2_capacity_sweep.json").read_text(encoding="utf-8"))
    p4 = json.loads((RESULTS_DIR / "phase4_ablation.json").read_text(encoding="utf-8"))
    p5 = json.loads((RESULTS_DIR / "phase5_compression_lesion.json").read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(19, 11.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.34, wspace=0.26)

    # (0,0): Intact 3D TNN Architecture (t=8)
    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    draw_3d_scene(
        ax1,
        snaps["intact_pos"],
        snaps["intact_rad"],
        snaps["intact_adj"],
        snaps["intact_alive"],
        step_idx=snaps["intact_pos"].shape[0] - 1,
        ns=8,
        title="Intact 3D TNN Morphology (t=0 -> 8)\n(S: 4/8-cell cuboids; M: agile 3D orbits)",
        show_trajectories=True,
    )

    # (0,1): Immediate 30% Mobile Lesion Strike (t=1)
    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    # Reconstruct immediate post-strike sparse adjacency by masking dead nodes
    alive30 = snaps["lesion30_alive"]
    adj_hit = snaps["intact_adj"] * (alive30[:, None] * alive30[None, :])
    draw_3d_scene(
        ax2,
        snaps["lesion30_pos"],
        snaps["lesion30_rad"],
        adj_hit,
        alive30,
        step_idx=1,
        ns=8,
        title="30% Mobile Element Destruction (t=1 Strike)\n(Red X = severed elements; routing voids open)",
        show_trajectories=False,
    )

    # (0,2): Autonomous 3D Self-Healed State (t=8, Zero Retraining)
    ax3 = fig.add_subplot(gs[0, 2], projection="3d")
    draw_3d_scene(
        ax3,
        snaps["lesion30_pos"],
        snaps["lesion30_rad"],
        snaps["lesion30_adj"],
        alive30,
        step_idx=snaps["lesion30_pos"].shape[0] - 1,
        ns=8,
        title="Autonomous 3D Self-Healing (t=8, No Retrain)\n(Survivors migrate & expand to 4/8-cell green boxes)",
        show_trajectories=True,
    )

    # (1,0): 3D Cell Volume Distribution Comparison (Stable S vs Intact M vs Healed M)
    ax4 = fig.add_subplot(gs[1, 0])
    r_int = snaps["intact_rad"][-1]
    r_les = snaps["lesion30_rad"][-1]
    vol_s = np.prod(r_int[:8], axis=-1)
    vol_m_int = np.prod(r_int[8:], axis=-1)
    surv_idx = [i for i in range(8, 32) if alive30[i] >= 0.5]
    vol_m_heal = np.prod(r_les[surv_idx], axis=-1)

    groups = ["Stable Backbone S\n(Anchor Hubs)", "Mobile M\n(Intact 0% Loss)", "Surviving Mobile M\n(Healed 30% Loss)"]
    means_v = [float(np.mean(vol_s)), float(np.mean(vol_m_int)), float(np.mean(vol_m_heal))]
    stds_v = [float(np.std(vol_s)), float(np.std(vol_m_int)), float(np.std(vol_m_heal))]
    b4 = ax4.bar(groups, means_v, yerr=stds_v, capsize=4, color=["#2C3E50", "#E67E22", "#27AE60"],
                 alpha=0.88, edgecolor="k", width=0.52)
    ax4.set_ylabel("3D Anisotropic Cell Volume (r_x * r_y * r_z)")
    ax4.set_ylim(0, max(means_v) * 1.45)
    ax4.set_title("Quantitative 3D Cell Volume Role Differentiation\n(S forms large hubs; surviving M expands under lesion)")
    ax4.grid(axis="y", linestyle="--", alpha=0.35)
    t4 = [ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + stds_v[i] + 0.18, f"V={b.get_height():.2f}",
                   ha="center", fontsize=8.5, fontweight="bold") for i, b in enumerate(b4)]
    ax4.set_ylim(0, max([m + s for m, s in zip(means_v, stds_v)]) * 1.22)
    adjust_text(t4, ax=ax4)

    # (1,1): Hub-to-Mobile Virtual Connectivity Recovery Under 30% Lesion
    ax5 = fig.add_subplot(gs[1, 1])
    hub_deg_int = snaps["intact_adj"][:8, 8:].sum(axis=1)
    hub_deg_hit = adj_hit[:8, 8:].sum(axis=1)
    hub_deg_heal = snaps["lesion30_adj"][:8, 8:].sum(axis=1)
    x_h = np.arange(8)
    w = 0.26
    ax5.bar(x_h - w, hub_deg_int, width=w, color="#2980B9", alpha=0.88, edgecolor="k", label="Intact (t=8)")
    ax5.bar(x_h, hub_deg_hit, width=w, color="#C0392B", alpha=0.88, edgecolor="k", label="Immediate Strike (t=1)")
    ax5.bar(x_h + w, hub_deg_heal, width=w, color="#27AE60", alpha=0.88, edgecolor="k", label="Self-Healed (t=8)")
    ax5.set_xticks(x_h)
    ax5.set_xticklabels([f"S{i}" for i in range(8)])
    ax5.set_xlabel("Stable Backbone Hub Index")
    ax5.set_ylabel("Total S-M Virtual Adjacency Flux")
    ax5.set_title("Per-Hub Signal Coupling Loss & Morphological Recovery\n(Expansion & drift restore hub coupling flux)")
    ax5.legend(loc="upper right", fontsize=8)
    ax5.grid(axis="y", linestyle="--", alpha=0.35)

    # (1,2): Multi-Axis Synthesis Comparison (TNN vs Equal-Budget Static-MLP at ~8K)
    ax6 = fig.add_subplot(gs[1, 2])
    metrics_lbls = [
        "Dynamic Routing\n(~8K Budget)",
        "Mid-Stream\nRule Shift",
        "30% Lesion\nSurvival",
        "50% Lesion\nSurvival",
        "1/16x Teacher\nDistillation",
    ]
    ab_rows = {r["condition"]: r for r in p4["ablation_results"]}
    les = p5["self_healing_lesion"]
    dist_st = p5["teacher_to_tnn_distillation"]["students"]

    tnn_scores = [
        p2["results"]["TNN"]["8K"]["test_acc_mean"],
        ab_rows["TNN_Full"]["post_shift_acc_mean"],
        les["lesion_30pct"]["tnn_healed_at_tT"],
        les["lesion_50pct"]["tnn_healed_at_tT"],
        dist_st["TNN_Student_16x (~8K)"]["test_acc_mean"],
    ]
    ann_scores = [
        p2["results"]["Static-MLP"]["8K"]["test_acc_mean"],
        ab_rows["B0_Static_ANN"]["post_shift_acc_mean"],
        les["lesion_30pct"]["mlp_final_acc_mean"],
        les["lesion_50pct"]["mlp_final_acc_mean"],
        dist_st["MLP_Student_16x (~8K)"]["test_acc_mean"],
    ]
    xm = np.arange(len(metrics_lbls))
    wm = 0.35
    ax6.bar(xm - wm / 2, ann_scores, width=wm, color="#7F8C8D", alpha=0.88, edgecolor="k", label="Static-ANN (Equal Params)")
    ax6.bar(xm + wm / 2, tnn_scores, width=wm, color="#C0392B", alpha=0.90, edgecolor="k", label="TNN (Proposed)")
    ax6.set_xticks(xm)
    ax6.set_xticklabels(metrics_lbls, fontsize=7.8)
    ax6.set_ylabel("Test Accuracy (%) [3 Seeds]")
    ax6.set_ylim(0, 108)
    ax6.set_title("Cross-Phase Synthesis: TNN vs Iso-Parameter Static-ANN\n(Major wins in routing, healing & distillation; stream gap shown)")
    ax6.legend(loc="upper right", fontsize=8.2)
    ax6.grid(axis="y", linestyle="--", alpha=0.35)

    fig.suptitle("Project TNN - Phase 6: 3D Spatial Morphology, Cuboid Expansion & Cross-Phase Synthesis",
                 fontsize=14, fontweight="bold")
    p_res = RESULTS_DIR / "phase6_3d_morphology.png"
    p_fig = FIGURES_DIR / "exp12_tnn_phase6_3d_morphology.png"
    fig.savefig(p_res, dpi=160, bbox_inches="tight")
    fig.savefig(p_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Phase 6 3D figure -> {p_res} and {p_fig}")


if __name__ == "__main__":
    run_phase6_visualization()
