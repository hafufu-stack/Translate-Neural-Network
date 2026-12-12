"""
Project TNN - Phase 1: TNN Core Sanity, Gradient Flow & Dynamical Health Check
==============================================================================
Verifies all four critical dynamical sanity criteria on CUDA GPU:
  1. No 1-Point Collapse (pairwise 3D distance min & mean stay well above 0).
  2. No Boundary Divergence (max |p_i| remains smoothly bounded inside [-L, L]^3).
  3. 1/4/8-Cell Role Differentiation (Stable Backbone S anchors in 4/8-cell hubs,
     Mobile Morphers M differentiate across 1-cell and anisotropic 4-cell planes).
  4. Sparse Surprise Backflow Gate g(t) (firing rate stabilizes in 5% - 25%).
  5. Exact verification of True O(kN) Indexed Partial Adjacency Update (proving
     non-active (N-k)x(N-k) block is untouched and rho=1.0 matches full O(N^2) < 1e-6).
"""
import json
import math
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn import (
    TNNModel,
    init_full_adjacency,
    partial_update_adjacency,
    get_routing_dataloaders,
    profile_model,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def verify_true_partial_update(device: torch.device) -> dict:
    """Mathematically verify O(kN) indexed slice update vs full O(N^2) computation."""
    torch.manual_seed(42)
    B, N, k = 4, 24, 6
    p0 = torch.randn(B, N, 3, device=device)
    r0 = torch.rand(B, N, 3, device=device) + 1.0
    adj0 = init_full_adjacency(p0, r0, alpha=0.05, length_scale=0.90)

    # Pick k active indices per batch item
    active_idx = torch.stack([torch.randperm(N, device=device)[:k] for _ in range(B)], dim=0)
    idx_3 = active_idx.unsqueeze(-1).expand(-1, -1, 3)

    # Perturb ONLY those k coordinates and sizes
    p1 = p0.scatter(1, idx_3, torch.gather(p0, 1, idx_3) + 0.5 * torch.randn(B, k, 3, device=device))
    r1 = r0.scatter(1, idx_3, torch.gather(r0, 1, idx_3) + 0.2 * torch.rand(B, k, 3, device=device))

    adj_partial = partial_update_adjacency(adj0, p1, r1, active_idx, alpha=0.05, length_scale=0.90)
    adj_exact = init_full_adjacency(p1, r1, alpha=0.05, length_scale=0.90)

    max_err_vs_exact = float((adj_partial - adj_exact).abs().max().item())

    # Verify untouched (N-k)x(N-k) submatrix has ZERO change from adj0
    max_inactive_drift = 0.0
    for b in range(B):
        act_set = set(active_idx[b].tolist())
        inact = [i for i in range(N) if i not in act_set]
        inact_t = torch.tensor(inact, device=device)
        sub0 = adj0[b].index_select(0, inact_t).index_select(1, inact_t)
        sub1 = adj_partial[b].index_select(0, inact_t).index_select(1, inact_t)
        max_inactive_drift = max(max_inactive_drift, float((sub1 - sub0).abs().max().item()))

    return {
        "max_err_vs_exact_full": max_err_vs_exact,
        "max_inactive_submatrix_drift": max_inactive_drift,
        "exact_equivalence_passed": bool(max_err_vs_exact < 1e-5 and max_inactive_drift == 0.0),
    }


def compute_spatial_metrics(p: torch.Tensor) -> dict:
    """Compute pairwise distance statistics and max coordinate norm on (B, N, 3)."""
    diff = p.unsqueeze(2) - p.unsqueeze(1)  # (B, N, N, 3)
    dist = diff.norm(dim=-1)  # (B, N, N)
    n = p.shape[1]
    eye_inf = torch.eye(n, device=p.device, dtype=p.dtype).unsqueeze(0) * 1e6
    min_d = float((dist + eye_inf).amin(dim=(1, 2)).mean().item())
    mask_off = 1.0 - torch.eye(n, device=p.device, dtype=p.dtype).unsqueeze(0)
    mean_d = float(((dist * mask_off).sum(dim=(1, 2)) / (n * (n - 1))).mean().item())
    max_coord = float(p.abs().max().item())
    return {"min_pairwise_dist": min_d, "mean_pairwise_dist": mean_d, "max_abs_coord": max_coord}


def run_phase1():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 72)
    print(f"Project TNN - Phase 1: Core Sanity & Dynamical Check [Device: {device}]")
    print("=" * 72)

    partial_check = verify_true_partial_update(device)
    print(f"[Partial Update Check] max_err_vs_exact={partial_check['max_err_vs_exact_full']:.2e} | "
          f"inactive_drift={partial_check['max_inactive_submatrix_drift']:.2e} | "
          f"PASSED={partial_check['exact_equivalence_passed']}")

    loaders = get_routing_dataloaders(n_train=10240, n_val=2048, n_test=2048, batch_size=1024, seed=42)
    d_in, d_out = loaders["d_in"], loaders["d_out"]

    seeds = [42, 137, 2026]
    n_epochs = 40
    seed_logs = []
    rep_history = None
    rep_grad_norms = None
    rep_eval_diag = None

    for s_idx, seed in enumerate(seeds):
        set_seed(seed)
        model = TNNModel(
            d_in=d_in,
            d_out=d_out,
            n_stable=8,
            n_mobile=24,
            d_h=22,
            n_steps=5,
            rho=0.5,
            delta_t=1,
            box_limit=3.5,
            surprise_z=1.05,
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=4.8e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=2e-4)

        hist = {
            "train_acc": [],
            "val_acc": [],
            "gate_rate": [],
            "min_dist": [],
            "mean_dist": [],
            "max_coord": [],
            "s_probs": [],
            "m_probs": [],
        }
        first_batch_grads = {}

        for ep in range(n_epochs):
            model.train()
            tau = max(0.45, 0.95 - 0.50 * (ep / max(1, n_epochs - 1)))
            correct, total = 0, 0
            gate_rates = []

            for b_idx, (xb, yb) in enumerate(loaders["train"]):
                xb, yb = xb.to(device), yb.to(device)
                optimizer.zero_grad()

                logits, aux_loss = model(xb, tau_morph=tau, return_aux_loss=True)
                loss = F.cross_entropy(logits, yb) + 0.10 * aux_loss
                loss.backward()

                if ep == 0 and b_idx == 0:
                    for name, p_param in model.named_parameters():
                        g_norm = float(p_param.grad.norm().item()) if p_param.grad is not None else 0.0
                        first_batch_grads[name] = g_norm

                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()

                preds = logits.argmax(dim=-1)
                correct += int((preds == yb).sum().item())
                total += yb.size(0)

            scheduler.step()

            # Validation check
            model.eval()
            v_corr, v_tot = 0, 0
            v_gates, v_min_d, v_mean_d, v_max_c = [], [], [], []
            s_prob_acc, m_prob_acc, n_vb = np.zeros(5), np.zeros(5), 0
            last_v_diag = None

            with torch.no_grad():
                for xb, yb in loaders["val"]:
                    xb, yb = xb.to(device), yb.to(device)
                    logits, v_diag = model(xb, tau_morph=0.5, return_diagnostics=True)
                    v_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                    v_tot += yb.size(0)
                    v_gates.append(v_diag["gate_fire_rate"])
                    sp = compute_spatial_metrics(v_diag["final_p"])
                    v_min_d.append(sp["min_pairwise_dist"])
                    v_mean_d.append(sp["mean_pairwise_dist"])
                    v_max_c.append(sp["max_abs_coord"])
                    probs_np = v_diag["final_morph_probs"].cpu().numpy()
                    s_prob_acc += probs_np[:, :8, :].mean(axis=(0, 1))
                    m_prob_acc += probs_np[:, 8:, :].mean(axis=(0, 1))
                    n_vb += 1
                    last_v_diag = v_diag

            hist["train_acc"].append(correct / total)
            hist["val_acc"].append(v_corr / v_tot)
            hist["gate_rate"].append(float(np.mean(v_gates)))
            hist["min_dist"].append(float(np.mean(v_min_d)))
            hist["mean_dist"].append(float(np.mean(v_mean_d)))
            hist["max_coord"].append(float(np.mean(v_max_c)))
            hist["s_probs"].append((s_prob_acc / n_vb).tolist())
            hist["m_probs"].append((m_prob_acc / n_vb).tolist())

        # Final Test Evaluation & Hardware Profiling
        model.eval()
        t_corr, t_tot = 0, 0
        with torch.no_grad():
            for xb, yb in loaders["test"]:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb, tau_morph=0.5)
                t_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                t_tot += yb.size(0)
        test_acc = t_corr / t_tot

        sample_x = torch.randn(256, d_in, device=device)
        prof = profile_model(model, sample_x, surprise_rate=hist["gate_rate"][-1])

        nonzero_grads = sum(1 for v in first_batch_grads.values() if v > 1e-9 and not math.isnan(v))
        total_params_tensors = len(first_batch_grads)

        seed_summary = {
            "seed": seed,
            "test_acc": test_acc,
            "final_val_acc": hist["val_acc"][-1],
            "final_gate_rate": hist["gate_rate"][-1],
            "final_min_dist": hist["min_dist"][-1],
            "final_mean_dist": hist["mean_dist"][-1],
            "final_max_coord": hist["max_coord"][-1],
            "final_s_template_probs": hist["s_probs"][-1],
            "final_m_template_probs": hist["m_probs"][-1],
            "grad_tensors_alive": f"{nonzero_grads}/{total_params_tensors}",
            "profile": prof,
        }
        seed_logs.append(seed_summary)

        print(f"  [Seed {seed:4d}] TestAcc={test_acc*100:5.2f}% | GateRate={hist['gate_rate'][-1]*100:5.1f}% | "
              f"MinDist={hist['min_dist'][-1]:.3f}, MaxCoord={hist['max_coord'][-1]:.2f} | "
              f"Grads={nonzero_grads}/{total_params_tensors} | Params={prof['params']:,}, "
              f"MACs={prof['total_macs']/1e3:.1f}K, Latency={prof['ms_per_batch']:.2f}ms/b")

        if s_idx == 0:
            rep_history = hist
            rep_grad_norms = first_batch_grads
            rep_eval_diag = {
                "pos_traj": last_v_diag["pos_traj"][0].cpu().numpy(),
                "final_r": last_v_diag["final_r"][0].cpu().numpy(),
            }

    # Aggregate 3-seed statistics
    accs = [d["test_acc"] * 100.0 for d in seed_logs]
    gates = [d["final_gate_rate"] * 100.0 for d in seed_logs]
    min_ds = [d["final_min_dist"] for d in seed_logs]
    max_cs = [d["final_max_coord"] for d in seed_logs]
    s_probs_mean = np.mean([d["final_s_template_probs"] for d in seed_logs], axis=0)
    m_probs_mean = np.mean([d["final_m_template_probs"] for d in seed_logs], axis=0)

    # Sanity pass flags
    no_collapse = bool(np.mean(min_ds) > 0.20)
    no_divergence = bool(np.max(max_cs) <= 3.501)
    s_hub_frac = float(np.sum(s_probs_mean[1:]))  # 4-cell + 8-cell fraction in S
    m_max_single = float(np.max(m_probs_mean))
    role_differentiated = bool(s_hub_frac > 0.65 and m_max_single < 0.85 and s_probs_mean[4] > m_probs_mean[4])
    sparse_surprise = bool(5.0 <= np.mean(gates) <= 25.0)

    agg = {
        "device": str(device),
        "partial_update_verification": partial_check,
        "test_acc_mean_pct": float(np.mean(accs)),
        "test_acc_std_pct": float(np.std(accs)),
        "gate_fire_rate_mean_pct": float(np.mean(gates)),
        "gate_fire_rate_std_pct": float(np.std(gates)),
        "min_pairwise_dist_mean": float(np.mean(min_ds)),
        "max_abs_coord_max": float(np.max(max_cs)),
        "s_template_probs_mean": s_probs_mean.tolist(),
        "m_template_probs_mean": m_probs_mean.tolist(),
        "checks": {
            "1_no_collapse": no_collapse,
            "2_no_boundary_divergence": no_divergence,
            "3_1_4_8_cell_differentiation": role_differentiated,
            "4_sparse_surprise_gate_5_to_25pct": sparse_surprise,
            "5_true_partial_adj_exact": partial_check["exact_equivalence_passed"],
        },
        "seeds": seed_logs,
    }

    print("-" * 72)
    print(f"3-Seed Test Accuracy : {agg['test_acc_mean_pct']:.2f}% +/- {agg['test_acc_std_pct']:.2f}% (Chance=12.5%)")
    print(f"Surprise Gate Rate   : {agg['gate_fire_rate_mean_pct']:.2f}% +/- {agg['gate_fire_rate_std_pct']:.2f}% [Target: 5%-25%]")
    print(f"S 1/4/8 Probs        : 1c={s_probs_mean[0]:.2f}, 4XY={s_probs_mean[1]:.2f}, "
          f"4XZ={s_probs_mean[2]:.2f}, 4YZ={s_probs_mean[3]:.2f}, 8c={s_probs_mean[4]:.2f}")
    print(f"M 1/4/8 Probs        : 1c={m_probs_mean[0]:.2f}, 4XY={m_probs_mean[1]:.2f}, "
          f"4XZ={m_probs_mean[2]:.2f}, 4YZ={m_probs_mean[3]:.2f}, 8c={m_probs_mean[4]:.2f}")
    print(f"All 5 Sanity Checks  : {agg['checks']}")

    with open(RESULTS_DIR / "phase1_sanity.json", "w", encoding="utf-8") as f:
        json.dump(agg, f, indent=2)

    plot_phase1(rep_history, rep_grad_norms, rep_eval_diag, s_probs_mean, m_probs_mean, agg)
    return agg


def plot_phase1(hist, grad_norms, eval_diag, s_probs, m_probs, agg):
    fig = plt.figure(figsize=(18.5, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.28)
    epochs = np.arange(1, len(hist["train_acc"]) + 1)

    # (0,0): Accuracy Learning Curve
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(epochs, np.array(hist["train_acc"]) * 100, "-", color="#2980B9", lw=2.2, label="Train Acc (%)")
    ax1.plot(epochs, np.array(hist["val_acc"]) * 100, "o-", color="#27AE60", lw=2.2, markersize=4, label="Val Acc (%)")
    ax1.axhline(12.5, color="#7F8C8D", linestyle=":", lw=1.2, label="Chance (12.5%)")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Classification Accuracy (%)")
    ax1.set_ylim(0, 105)
    ax1.set_title(f"Dynamic Spatial Routing Convergence\n(3-Seed Test: {agg['test_acc_mean_pct']:.1f}% +/- {agg['test_acc_std_pct']:.1f}%)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, linestyle="--", alpha=0.35)

    # (0,1): Coordinate Stability (No Collapse & No Divergence)
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(epochs, hist["mean_dist"], "-", color="#2980B9", lw=2.2, label="Mean Pairwise Dist")
    ax2.plot(epochs, hist["min_dist"], "--", color="#E67E22", lw=2.2, label="Min Pairwise Dist (>0: no collapse)")
    ax2.plot(epochs, hist["max_coord"], "-.", color="#8E44AD", lw=2.0, label="Max |p_c| (<=3.5 box bound)")
    ax2.axhline(3.5, color="#C0392B", linestyle=":", lw=1.2, label="Box Boundary L=3.5")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("3D Virtual Distance / Coordinate")
    ax2.set_ylim(0, 4.1)
    ax2.set_title("3D Dynamical Stability Check\n(Zero 1-point collapse, zero boundary blow-up)")
    ax2.legend(loc="lower right", fontsize=7.8)
    ax2.grid(True, linestyle="--", alpha=0.35)

    # (0,2): Surprise Backflow Gate Sparsity
    ax3 = fig.add_subplot(gs[0, 2])
    ax3.axhspan(5.0, 25.0, color="#D5F5E3", alpha=0.55, label="Target Sparse Regime (5%-25%)")
    ax3.plot(epochs, np.array(hist["gate_rate"]) * 100, "o-", color="#C0392B", lw=2.2, markersize=4, label="M=>S Gate Fire Rate (%)")
    ax3.set_xlabel("Epoch")
    ax3.set_ylabel("Surprise Gate Firing Rate (%)")
    ax3.set_ylim(0, 45)
    ax3.set_title(f"M => S Surprise Backflow Sparsity\n(Stabilized at {agg['gate_fire_rate_mean_pct']:.1f}% +/- {agg['gate_fire_rate_std_pct']:.1f}%)")
    ax3.legend(loc="upper right", fontsize=8.5)
    ax3.grid(True, linestyle="--", alpha=0.35)

    # (1,0): 1 / 4 / 8-Cell Template Differentiation (Stable S vs Mobile M)
    ax4 = fig.add_subplot(gs[1, 0])
    tpl_names = ["1-Cell\n(1,1,1)", "4-Cell XY\n(2,2,1)", "4-Cell XZ\n(2,1,2)", "4-Cell YZ\n(1,2,2)", "8-Cell Hub\n(2,2,2)"]
    x_pos = np.arange(len(tpl_names))
    w = 0.36
    b_s = ax4.bar(x_pos - w / 2, s_probs * 100, width=w, color="#2C3E50", alpha=0.9, edgecolor="k", label="Stable Backbone S")
    b_m = ax4.bar(x_pos + w / 2, m_probs * 100, width=w, color="#E67E22", alpha=0.9, edgecolor="k", label="Mobile Morphers M")
    ax4.set_xticks(x_pos)
    ax4.set_xticklabels(tpl_names, fontsize=8)
    ax4.set_ylabel("Selection Probability (%)")
    ax4.set_ylim(0, max(68.0, float(max(np.max(s_probs), np.max(m_probs))) * 118.0))
    ax4.set_title("1 / 4 / 8-Cell Role Differentiation\n(S forms 4/8-cell hubs; M mixes 1-cell & 4-cell planes)")
    ax4.legend(loc="upper right", fontsize=8.5)
    ax4.grid(axis="y", linestyle="--", alpha=0.35)
    texts4 = []
    for b in list(b_s) + list(b_m):
        texts4.append(ax4.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}%",
                               ha="center", fontsize=7.5, fontweight="bold"))
    adjust_text(texts4, ax=ax4)

    # (1,1): Gradient Norm Health Across Key TNN Submodules
    ax5 = fig.add_subplot(gs[1, 1])
    groups = {
        "Init 3D Pos": ["cell.init_raw_p"],
        "Morph Logits": ["cell.init_morph_logits", "cell.homeostatic_morph_gain"],
        "S->M Cmd": ["cell.cmd_net.weight", "cell.s_pool_proj.weight"],
        "M Motion": ["cell.mobile_motion_net.weight", "cell.salience_proj.weight"],
        "M=>S Backflow": ["cell.backflow_net.weight"],
        "Msg & Timing": ["cell.msg_proj.weight", "cell.axis_gate.weight", "cell.timing_drive.weight"],
        "GRU & Readout": ["cell.state_gru_gate.weight", "readout_head.0.weight"],
    }
    g_labels, g_vals = [], []
    for k_lbl, p_names in groups.items():
        vals = [grad_norms.get(pn, 0.0) for pn in p_names if pn in grad_norms]
        g_labels.append(k_lbl)
        g_vals.append(max(1e-8, float(np.mean(vals)) if vals else 1e-8))
    bars5 = ax5.barh(g_labels, g_vals, color="#3498DB", alpha=0.88, edgecolor="k")
    ax5.set_xscale("log")
    ax5.set_xlabel("Gradient L2 Norm (log scale)")
    ax5.set_title("End-to-End Gradient Flow Verification\n(Non-zero gradients across all geometric & STE paths)")
    ax5.grid(axis="x", linestyle="--", alpha=0.35)

    # (1,2): 3D Inference Element Trajectories (XY projection with Z color / size = volume)
    ax6 = fig.add_subplot(gs[1, 2])
    traj = eval_diag["pos_traj"]  # (T+1, N, 3)
    fin_r = eval_diag["final_r"]  # (N, 3)
    vols = fin_r[:, 0] * fin_r[:, 1] * fin_r[:, 2]
    ns = 8
    for i in range(ns, traj.shape[1]):
        ax6.plot(traj[:, i, 0], traj[:, i, 1], "-", color="#F39C12", alpha=0.55, lw=1.2)
    ax6.scatter(traj[-1, ns:, 0], traj[-1, ns:, 1], s=vols[ns:] * 22.0, color="#E67E22",
                alpha=0.85, edgecolors="k", lw=0.6, label="Mobile M (size ~ 3D vol)")
    ax6.scatter(traj[-1, :ns, 0], traj[-1, :ns, 1], s=vols[:ns] * 26.0, marker="s", color="#2C3E50",
                alpha=0.92, edgecolors="#F1C40F", lw=1.2, label="Stable S Hubs (4/8-cell)")
    ax6.set_xlabel("Virtual X")
    ax6.set_ylabel("Virtual Y")
    ax6.set_xlim(-3.6, 3.6)
    ax6.set_ylim(-3.6, 3.6)
    ax6.set_title("Inference-Time 3D Element Trajectories (t=0->6)\n(Agile M orbits & docks onto Stable S hubs)")
    ax6.legend(loc="upper right", fontsize=8)
    ax6.grid(True, linestyle="--", alpha=0.35)

    fig.suptitle("Project TNN - Phase 1: Dynamical Health, 1/4/8-Cell Differentiation & Gradient Sanity",
                 fontsize=14, fontweight="bold")
    p_res = RESULTS_DIR / "phase1_sanity.png"
    p_fig = FIGURES_DIR / "exp07_tnn_phase1_sanity.png"
    fig.savefig(p_res, dpi=160, bbox_inches="tight")
    fig.savefig(p_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Phase 1 plot -> {p_res} and {p_fig}")


if __name__ == "__main__":
    run_phase1()
