"""
Experiment 84 (Part XIX / Step 3):
Inference-Time Dynamic Morphing White-Box Switchboard Beyond Static BIMT
+ 3D Trajectory Counterfactual Patching (Trajectory Swap, Freeze P(0), Norm-Matched Random Drift).

Models (Parameter-matched ~5,170 +/- 1.0%, strictly distance-only Gaussian K(t) + single shared GRUCell, zero q^T k):
  1. M1_PureGeometric_Switch: context c drives ONLY 3D physical velocity Delta p_i(t);
                              c NEVER enters GRU hidden inputs, embeddings, or readout!
  2. M2_Dual_Mobile_GeoNet:   context c drives BOTH 3D velocity Delta p_i(t) AND a 5th input port.
  3. M3_Static_GeoNet_Control: strictly static 3D coordinates (Delta p == 0), context c via 5th port (D=21).

Sweeps wiring cost lam in {0.01, 0.03, 0.08} across fresh seeds 100..109, measuring:
  - Solve rate (>=95% on BOTH c=0 and c=1), intact accuracy, wiring cost L_wire, 3D displacement
  - Counterfactual Trajectory Patching (keeping x and c port inputs fixed, intervening ONLY on P(t)):
      (i)  Trajectory Swap Patching P_c(t) <- P_{1-c}(t) -> Causal Trajectory Flip Accuracy (%)
      (ii) Frozen Initial Position P(t) == P(0) -> causal necessity drop
      (iii) Norm-Matched Random Direction Drift -> directional specificity
  - Generates an animated zero-CDN offline 3D HTML5 Canvas morphing viewer!
"""
import argparse
import concurrent.futures
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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
    assert_param_budget,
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
    DynamicGeoNetSwitch,
    EXP84_TARGET_PARAMS,
    P_MOD,
    make_data_84,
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

EXP84_LOG = RESULTS_DIR / "exp84_dynamic_inference_morphing_whitebox.log"
MODES_84 = ["M1_PureGeometric_Switch", "M2_Dual_Mobile_GeoNet", "M3_Static_GeoNet_Control"]
LAMBDAS_84 = [0.01, 0.03, 0.08]


def _make_norm_matched_random_traj(
    pos0: torch.Tensor,
    traj: torch.Tensor,
    box: float,
    seed: int,
) -> torch.Tensor:
    """
    Generates a norm-matched random-direction 3D trajectory starting from pos0:
    at each step t, each element moves by the EXACT same Euclidean step norm ||P_c(t) - P_c(t-1)||_2
    as in the learned trajectory `traj`, but along an independent random unit 3D vector.
    """
    g = torch.Generator().manual_seed(int(seed))
    dev = traj.device
    T_MP, N = traj.shape[1], traj.shape[2]
    prev = pos0.unsqueeze(0).expand(2, N, 3).clone()
    out_frames: List[torch.Tensor] = []
    cur = prev.clone()
    for t in range(T_MP):
        step_vec = traj[:, t] - prev
        step_norm = step_vec.norm(dim=-1, keepdim=True)  # (2, N, 1)
        rand_dir = torch.randn((2, N, 3), generator=g).to(dev)
        rand_dir = rand_dir / (rand_dir.norm(dim=-1, keepdim=True) + 1e-8)
        cur = (cur + step_norm * rand_dir).clamp(-box, box)
        out_frames.append(cur)
        prev = traj[:, t]
    return torch.stack(out_frames, dim=1)  # (2, T_MP, N, 3)


def _worker_84(args_tuple: Tuple[str, float, int, int, str, bool]) -> Dict[str, Any]:
    mode, lam, seed, steps, ckpt_path_str, assert_offline = args_tuple
    if assert_offline:
        enable_offline_guard()
    configure_single_thread_cpu()
    ckpt_path = Path(ckpt_path_str)
    if ckpt_path.exists():
        try:
            ex = json.loads(ckpt_path.read_text(encoding="utf-8"))
            if (
                ex.get("steps") == steps
                and ex.get("seed") == seed
                and ex.get("mode") == mode
                and abs(float(ex.get("lam", -1.0)) - float(lam)) < 1e-9
            ):
                return ex
        except Exception:
            pass

    t0 = time.time()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(seed)
    x, c, y, y_opp = make_data_84(seed)
    x, c, y, y_opp = x.to(dev), c.to(dev), y.to(dev), y_opp.to(dev)
    net = DynamicGeoNetSwitch(mode).to(dev)
    n_params, param_err_pct = assert_param_budget(net, EXP84_TARGET_PARAMS, tol_pct=1.0, name=mode)

    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    n_tot = len(x)
    for step in range(steps):
        idx = torch.randint(n_tot, (128,), device=dev)
        logits, wire, repel = net(x[idx], c[idx], return_aux=True)
        ce = F.cross_entropy(logits, y[idx])
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + float(lam) * ramp * wire + repel
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        sch.step()
        with torch.no_grad():
            net.pos0.clamp_(-net.box, net.box)
            net.qin_data.clamp_(-net.box, net.box)
            net.qout.clamp_(-net.box, net.box)
            if net.qin_ctx is not None:
                net.qin_ctx.clamp_(-net.box, net.box)

    with torch.no_grad():
        lg_intact, wire_val, _ = net(x, c, return_aux=True)
        traj = net.compute_context_trajectories()  # (2, T_MP, N, 3)

        # Gate 2: Zero-intervention & intact-trajectory identity check!
        lg_g2 = net(x, c, alive=torch.ones(net.N, device=dev), traj_override=traj)
        g2_diff = float((lg_intact - lg_g2).abs().max().item())
        assert torch.allclose(lg_intact, lg_g2, atol=1e-5), f"Exp84 Gate 2 failed: {g2_diff}"

        pred_intact = lg_intact.argmax(-1)
        acc_all = float((pred_intact == y).float().mean().item())
        acc_c0 = float((pred_intact[c == 0] == y[c == 0]).float().mean().item())
        acc_c1 = float((pred_intact[c == 1] == y[c == 1]).float().mean().item())
        min_acc = min(acc_c0, acc_c1)
        trivial = compute_trivial_baselines(y, num_classes=P_MOD)
        solved = bool(min_acc >= SOLVED_ACC_THRESH)

        # Counterfactual Intervention (i): Trajectory Swap Patching P_c(t) <- P_{1-c}(t)
        # Data x and context input port c remain COMPLETELY UNCHANGED!
        lg_swap = net(x, c, traj_override=traj[[1, 0]])
        pred_swap = lg_swap.argmax(-1)
        swap_orig_acc = float((pred_swap == y).float().mean().item())
        causal_flip_acc = float((pred_swap == y_opp).float().mean().item())

        # Counterfactual Intervention (ii): Frozen Initial Position P(t) == P(0)
        traj_freeze = net.pos0[None, None].expand(2, net.T_MP, net.N, 3)
        lg_freeze = net(x, c, traj_override=traj_freeze)
        freeze_acc = float((lg_freeze.argmax(-1) == y).float().mean().item())
        freeze_drop = acc_all - freeze_acc

        # Counterfactual Intervention (iii): Norm-Matched Random Direction Drift (5 deterministic draws)
        rn_origs, rn_flips = [], []
        for rs in range(5):
            tr_rn = _make_norm_matched_random_traj(net.pos0, traj, net.box, seed=9000 + seed * 10 + rs)
            lg_rn = net(x, c, traj_override=tr_rn)
            pr_rn = lg_rn.argmax(-1)
            rn_origs.append(float((pr_rn == y).float().mean().item()))
            rn_flips.append(float((pr_rn == y_opp).float().mean().item()))
        rand_norm_acc = float(np.mean(rn_origs))
        rand_norm_flip_acc = float(np.mean(rn_flips))

        # Geometric morphing descriptors
        mean_ctx_disp = float((traj[0, -1] - traj[1, -1]).norm(dim=-1).mean().item())
        max_ctx_disp = float((traj[0, -1] - traj[1, -1]).norm(dim=-1).max().item())
        mean_path_len = float((traj[:, 1:] - traj[:, :-1]).norm(dim=-1).sum(dim=1).mean().item())

        # Context coupling overlap cosine similarity across steps
        inv_2s2 = 1.0 / (2.0 * net.sigma ** 2)
        eye = torch.eye(net.N, device=dev)
        k0 = torch.exp(-sqdist(traj[0], traj[0]) * inv_2s2) * (1.0 - eye)[None]
        k1 = torch.exp(-sqdist(traj[1], traj[1]) * inv_2s2) * (1.0 - eye)[None]
        v0, v1 = k0.reshape(-1), k1.reshape(-1)
        coupling_overlap = float((v0 @ v1) / (v0.norm() * v1.norm() + 1e-8))
        peak_vram_gb = float(torch.cuda.max_memory_allocated()) / float(1024 ** 3) if dev.type == "cuda" else 0.0
    free_cuda()

    out = sanitize_json({
        "mode": mode,
        "lam": float(lam),
        "seed": int(seed),
        "steps": int(steps),
        "n_params": int(n_params),
        "param_err_pct": round(float(param_err_pct), 4),
        "coupling_mode": net.coupling_mode,
        "acc_all": round(acc_all, 6),
        "acc_c0": round(acc_c0, 6),
        "acc_c1": round(acc_c1, 6),
        "min_acc": round(min_acc, 6),
        "solved": solved,
        "beats_trivial": bool(min_acc > trivial["majority_acc_max"] + 0.20),
        "trivial_baselines": trivial,
        "gate2_max_abs_diff": g2_diff,
        "gate2_pass": bool(g2_diff <= 1e-5),
        "wire_cost": round(float(wire_val.item()), 6),
        "swap_orig_acc": round(swap_orig_acc, 6),
        "causal_flip_acc": round(causal_flip_acc, 6),
        "freeze_acc": round(freeze_acc, 6),
        "freeze_drop": round(freeze_drop, 6),
        "rand_norm_acc": round(rand_norm_acc, 6),
        "rand_norm_flip_acc": round(rand_norm_flip_acc, 6),
        "mean_ctx_disp": round(mean_ctx_disp, 5),
        "max_ctx_disp": round(max_ctx_disp, 5),
        "mean_path_len": round(mean_path_len, 5),
        "coupling_overlap": round(coupling_overlap, 5),
        "pos0": net.pos0.detach().cpu().tolist(),
        "traj": traj.detach().cpu().tolist(),
        "qin_data": net.qin_data.detach().cpu().tolist(),
        "qin_ctx": net.qin_ctx.detach().cpu().tolist() if net.qin_ctx is not None else None,
        "qout": net.qout.detach().cpu().tolist(),
        "peak_vram_gb": round(peak_vram_gb, 4),
        "wall_sec": round(time.time() - t0, 2),
    })
    atomic_write_json(ckpt_path, out)
    return out


def _lam_key(lam: float) -> str:
    return f"lam_{lam:.2f}"


def _build_plots_and_html(summary: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig = plt.figure(figsize=(15.5, 9.5))
    mode_short = {"M1_PureGeometric_Switch": "M1 PureGeom", "M2_Dual_Mobile_GeoNet": "M2 DualMobile", "M3_Static_GeoNet_Control": "M3 StaticCtrl"}
    mode_col = {"M1_PureGeometric_Switch": "#d95f02", "M2_Dual_Mobile_GeoNet": "#7570b3", "M3_Static_GeoNet_Control": "#1b9e77"}
    x_lam = np.arange(len(LAMBDAS_84))
    w = 0.25

    # Panel (a): Solve rate (%) across wiring costs lam
    ax1 = fig.add_subplot(2, 3, 1)
    for mi, m in enumerate(MODES_84):
        ys = [summary["grid"][_lam_key(l)][m]["solve_rate_pct"] for l in LAMBDAS_84]
        bars = ax1.bar(x_lam + (mi - 1) * w, ys, width=w, color=mode_col[m], edgecolor="k", label=mode_short[m])
        for b in bars:
            h = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.5)
    ax1.set_ylim(0, 118)
    ax1.set_xticks(x_lam); ax1.set_xticklabels([f"lam={l:.2f}" for l in LAMBDAS_84])
    ax1.set_ylabel("Solved Seeds (>=95% both ctx, %)")
    ax1.set_title("(a) Solve Rate vs. Wiring Penalty lam")
    ax1.legend(fontsize=7.5, loc="lower left")
    ax1.grid(axis="y", alpha=0.3)

    # Panel (b): Wiring Cost L_wire (solved seeds) vs lam
    ax2 = fig.add_subplot(2, 3, 2)
    for mi, m in enumerate(MODES_84):
        ys = [summary["grid"][_lam_key(l)][m]["wire_cost"]["mean"] or 0.0 for l in LAMBDAS_84]
        es = [summary["grid"][_lam_key(l)][m]["wire_cost"]["sd"] or 0.0 for l in LAMBDAS_84]
        ax2.errorbar(x_lam + (mi - 1) * 0.06, ys, yerr=es, marker="o", lw=1.8, capsize=3, color=mode_col[m], label=mode_short[m])
    ax2.set_xticks(x_lam); ax2.set_xticklabels([f"lam={l:.2f}" for l in LAMBDAS_84])
    ax2.set_ylabel("Time-Avg Wiring Cost L_wire (lower=sparser)")
    ax2.set_title("(b) Active Wiring Cost vs. Penalty lam")
    ax2.legend(fontsize=7.5)
    ax2.grid(alpha=0.3)

    # Panel (c): Counterfactual Trajectory Patching at lam=0.03 (solved seeds)
    ax3 = fig.add_subplot(2, 3, 3)
    g03 = summary["grid"][_lam_key(0.03)]
    metrics = [
        ("acc_all", "Intact", "#2b8cbe"),
        ("causal_flip_acc", "Swap->Opp (Flip)", "#e34a33"),
        ("freeze_acc", "Freeze P(0)", "#756bb1"),
        ("rand_norm_flip_acc", "RandNorm->Opp", "#969696"),
    ]
    xm = np.arange(len(MODES_84))
    wm = 0.19
    for ki, (mk, ml, mc) in enumerate(metrics):
        vals = [(g03[m][mk]["mean"] or 0.0) * 100.0 for m in MODES_84]
        sds = [(g03[m][mk]["sd"] or 0.0) * 100.0 for m in MODES_84]
        ax3.bar(xm + (ki - 1.5) * wm, vals, yerr=sds, width=wm, color=mc, edgecolor="k", capsize=2, label=ml)
    ax3.axhline(20.0, color="k", ls="--", lw=0.9, label="Chance (20%)")
    ax3.set_ylim(0, 128)
    ax3.set_xticks(xm); ax3.set_xticklabels([mode_short[m] for m in MODES_84], fontsize=8.5)
    ax3.set_ylabel("Accuracy (%)")
    ax3.set_title("(c) Trajectory Counterfactual Patching (lam=0.03)")
    ax3.legend(fontsize=7, ncol=2, loc="upper center")
    ax3.grid(axis="y", alpha=0.3)

    # Panel (d): Causal Trajectory Flip Acc vs lam (M1, M2, M3)
    ax4 = fig.add_subplot(2, 3, 4)
    for mi, m in enumerate(MODES_84):
        ys = [(summary["grid"][_lam_key(l)][m]["causal_flip_acc"]["mean"] or 0.0) * 100.0 for l in LAMBDAS_84]
        es = [(summary["grid"][_lam_key(l)][m]["causal_flip_acc"]["sd"] or 0.0) * 100.0 for l in LAMBDAS_84]
        ax4.errorbar(x_lam + (mi - 1) * 0.05, ys, yerr=es, marker="s", lw=1.8, capsize=3, color=mode_col[m], label=mode_short[m])
    ax4.axhline(20.0, color="k", ls="--", lw=0.9)
    ax4.set_ylim(0, 110)
    ax4.set_xticks(x_lam); ax4.set_xticklabels([f"lam={l:.2f}" for l in LAMBDAS_84])
    ax4.set_ylabel("Causal Trajectory Flip Acc (%)")
    ax4.set_title("(d) Spontaneous Physical Routing vs. lam")
    ax4.legend(fontsize=7.5)
    ax4.grid(alpha=0.3)

    # Panels (e) & (f): 3D Inference Morphing Trajectories for M1 and M2 at lam=0.03
    for sub_idx, mode_name in ((5, "M1_PureGeometric_Switch"), (6, "M2_Dual_Mobile_GeoNet")):
        ax3d = fig.add_subplot(2, 3, sub_idx, projection="3d")
        recs = summary["records"][_lam_key(0.03)][mode_name]
        rep = next((r for r in recs if r["solved"]), recs[0])
        pos0 = np.asarray(rep["pos0"])
        traj = np.asarray(rep["traj"])  # (2, T_MP, N, 3)
        qin = np.asarray(rep["qin_data"])
        qout = np.asarray(rep["qout"])[0]
        # Draw trajectories of top-10 most mobile elements (by final c=0 vs c=1 separation)
        seps = np.linalg.norm(traj[0, -1] - traj[1, -1], axis=-1)
        top_idx = np.argsort(seps)[::-1][:10]
        ax3d.scatter(pos0[:, 0], pos0[:, 1], pos0[:, 2], c="#bdbdbd", s=16, alpha=0.45)
        for i in top_idx:
            p0_path = np.vstack([pos0[i : i + 1], traj[0, :, i]])
            p1_path = np.vstack([pos0[i : i + 1], traj[1, :, i]])
            ax3d.plot(p0_path[:, 0], p0_path[:, 1], p0_path[:, 2], color="#e41a1c", lw=1.3, alpha=0.8)
            ax3d.plot(p1_path[:, 0], p1_path[:, 1], p1_path[:, 2], color="#377eb8", lw=1.3, alpha=0.8)
            ax3d.scatter(*p0_path[-1], c="#e41a1c", s=34, edgecolors="k", lw=0.3)
            ax3d.scatter(*p1_path[-1], c="#377eb8", s=34, edgecolors="k", lw=0.3)
        for k, nm in enumerate(("a1", "a2", "b1", "b2")):
            ax3d.scatter(*qin[k], marker="s", s=55, c="#e41a1c" if k < 2 else "#377eb8")
            ax3d.text(qin[k, 0], qin[k, 1], qin[k, 2], " " + nm, fontsize=7)
        ax3d.scatter(*qout, marker="*", s=180, c="#2ca25f", edgecolors="k")
        ax3d.text(qout[0], qout[1], qout[2], " out", fontsize=8)
        lbl = "(e)" if sub_idx == 5 else "(f)"
        ax3d.set_title(f"{lbl} {mode_short[mode_name]} s{rep['seed']} (Flip={rep['causal_flip_acc']*100:.1f}%, d={rep['mean_ctx_disp']:.2f})", fontsize=9.2)
        ax3d.set_xlim(-1.6, 1.6); ax3d.set_ylim(-1.6, 1.6); ax3d.set_zlim(-1.6, 1.6)
        ax3d.set_xticks([]); ax3d.set_yticks([]); ax3d.set_zticks([])

    fig.suptitle("Exp 84: Inference-Time 3D Dynamic Morphing Switchboard & Trajectory Counterfactual Patching", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp84_dynamic_inference_morphing_whitebox.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp84_dynamic_inference_morphing_whitebox.pdf")
    plt.close(fig)

    # Zero-CDN animated 3D HTML5 Canvas morphing viewer!
    scenes: List[Dict[str, Any]] = []
    for mode_name in MODES_84:
        recs = summary["records"][_lam_key(0.03)][mode_name]
        rep = next((r for r in recs if r["solved"]), recs[0])
        pos0 = np.asarray(rep["pos0"])
        traj = np.asarray(rep["traj"])  # (2, T_MP, N, 3)
        qin = np.asarray(rep["qin_data"])
        qout = np.asarray(rep["qout"])[0]
        qctx = np.asarray(rep["qin_ctx"])[0] if rep["qin_ctx"] is not None else None
        seps = np.linalg.norm(traj[0, -1] - traj[1, -1], axis=-1)
        sep_max = max(0.1, float(seps.max()))
        ctx_list = [0, 1] if mode_name != "M3_Static_GeoNet_Control" else [0]
        for ci in ctx_list:
            frames = []
            all_steps = [pos0] + [traj[ci, t] for t in range(traj.shape[1])]
            for t_idx, p_arr in enumerate(all_steps):
                pts = []
                for i in range(len(p_arr)):
                    mob = min(1.0, float(seps[i]) / sep_max)
                    if mode_name == "M3_Static_GeoNet_Control":
                        col = "#94a3b8"
                    elif ci == 0:
                        col = f"#{int(140 + 115*mob):02x}{int(140*(1-mob)+40):02x}{int(140*(1-mob)+40):02x}"
                    else:
                        col = f"#{int(140*(1-mob)+40):02x}{int(140*(1-mob)+90):02x}{int(140 + 115*mob):02x}"
                    pts.append({
                        "x": round(float(p_arr[i, 0]), 4), "y": round(float(p_arr[i, 1]), 4), "z": round(float(p_arr[i, 2]), 4),
                        "color": col, "size": 5.5 + 2.5 * mob, "shape": "circle", "label": "",
                        "tooltip": f"elem {i} (step t={t_idx})\nc0-c1 final sep={seps[i]:.2f}",
                    })
                for k, nm in enumerate(("a1", "a2", "b1", "b2")):
                    pts.append({
                        "x": round(float(qin[k, 0]), 4), "y": round(float(qin[k, 1]), 4), "z": round(float(qin[k, 2]), 4),
                        "color": "#ef4444" if k < 2 else "#3b82f6", "size": 6.0, "shape": "square", "label": nm, "tooltip": f"input {nm}",
                    })
                if qctx is not None:
                    pts.append({
                        "x": round(float(qctx[0]), 4), "y": round(float(qctx[1]), 4), "z": round(float(qctx[2]), 4),
                        "color": "#eab308", "size": 6.0, "shape": "square", "label": "ctx", "tooltip": "context port c",
                    })
                pts.append({
                    "x": round(float(qout[0]), 4), "y": round(float(qout[1]), 4), "z": round(float(qout[2]), 4),
                    "color": "#22c55e", "size": 8.0, "shape": "star", "label": "out", "tooltip": "output port",
                })
                d2 = ((p_arr[:, None, :] - p_arr[None, :, :]) ** 2).sum(-1)
                K = np.exp(-d2 / (2.0 * 0.6 ** 2))
                edges = []
                for m in range(len(p_arr)):
                    for n in range(m + 1, len(p_arr)):
                        if K[m, n] > 0.35:
                            edges.append([m, n, round(float(0.6 * K[m, n]), 3), round(float(1.5 * K[m, n]), 2), "#94a3b8"])
                frames.append({"label": f"t={t_idx} ({'rest' if t_idx == 0 else 'morph'})", "points": pts, "edges": edges})
            scenes.append({
                "name": f"{mode_short[mode_name]}" + (f" (c={ci})" if len(ctx_list) > 1 else " (static)"),
                "caption": f"{mode_name} lam=0.03 s{rep['seed']} | acc={rep['acc_all']*100:.1f}% | SwapFlip={rep['causal_flip_acc']*100:.1f}% | Freeze={rep['freeze_acc']*100:.1f}% | wire={rep['wire_cost']:.3f}",
                "frames": frames,
            })

    write_offline_3d_html(
        FIGURES_DIR / f"{pre}exp84_dynamic_inference_morphing_whitebox.html",
        title="Exp 84: Inference-Time 3D Dynamic Morphing Switchboard (Animated)",
        subtitle="Press Play or drag time slider t=0..6 to watch relay elements physically morph between c=0 (A) and c=1 (B).",
        scenes=scenes,
        box_half=1.5,
    )


def run_exp84(smoke: bool, assert_offline: bool, workers: int, plot: bool) -> Dict[str, Any]:
    if assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP84_LOG)
    pre = "smoke_" if smoke else ""
    seeds = SMOKE_SEEDS if smoke else FRESH_SEEDS_10
    steps = 1500 if smoke else 2500
    ckpt_dir = RESULTS_DIR / f"{pre}exp84_ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger.log(f"=== START Exp 84 (smoke={smoke}, seeds={seeds}, steps={steps}, lambdas={LAMBDAS_84}, workers={workers}) ===", to_stdout=True)
    t0 = time.time()

    def _cuda_probe(dev):
        net = DynamicGeoNetSwitch("M2_Dual_Mobile_GeoNet").to(dev)
        x, c, _, _ = make_data_84(100)
        _ = net(x[:256].to(dev), c[:256].to(dev))
    peak_vram_gb, vram_ok = probe_cuda_peak_vram_gb(_cuda_probe)

    jobs: List[Tuple[str, float, int, int, str, bool]] = []
    for lam in LAMBDAS_84:
        for mode in MODES_84:
            for s in seeds:
                ck = ckpt_dir / f"{mode}_{_lam_key(lam)}_s{s}.json"
                jobs.append((mode, float(lam), int(s), int(steps), str(ck), bool(assert_offline)))

    records: Dict[str, Dict[str, List[Dict[str, Any]]]] = {
        _lam_key(l): {m: [] for m in MODES_84} for l in LAMBDAS_84
    }

    max_w = max(1, min(int(workers), len(jobs)))
    if max_w == 1:
        for j in jobs:
            r = _worker_84(j)
            records[_lam_key(r["lam"])][r["mode"]].append(r)
            logger.log(
                f"[Exp84] {r['mode']:24s} lam={r['lam']:.2f} s={r['seed']} acc={r['acc_all']:.3f} "
                f"solved={r['solved']} flip={r['causal_flip_acc']:.3f} frz={r['freeze_acc']:.3f} wire={r['wire_cost']:.3f} [{r['wall_sec']:.1f}s]",
                to_stdout=True,
            )
    else:
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_w) as ex:
            futs = [ex.submit(_worker_84, j) for j in jobs]
            for fut in concurrent.futures.as_completed(futs):
                r = fut.result()
                records[_lam_key(r["lam"])][r["mode"]].append(r)
                logger.log(
                    f"[Exp84] {r['mode']:24s} lam={r['lam']:.2f} s={r['seed']} acc={r['acc_all']:.3f} "
                    f"solved={r['solved']} flip={r['causal_flip_acc']:.3f} frz={r['freeze_acc']:.3f} wire={r['wire_cost']:.3f} [{r['wall_sec']:.1f}s]",
                    to_stdout=True,
                )

    grid: Dict[str, Dict[str, Any]] = {}
    rec_maps: Dict[str, Dict[str, Dict[int, Dict[str, Any]]]] = {}
    for l in LAMBDAS_84:
        lk = _lam_key(l)
        grid[lk] = {}
        rec_maps[lk] = {}
        for m in MODES_84:
            rs = sorted(records[lk][m], key=lambda r: int(r["seed"]))
            records[lk][m] = rs
            rec_maps[lk][m] = {int(r["seed"]): r for r in rs}
            sol = [r for r in rs if r["solved"]]
            grid[lk][m] = {
                "n_params": int(rs[0]["n_params"]),
                "param_err_pct": float(rs[0]["param_err_pct"]),
                "n_total": len(rs),
                "n_solved": len(sol),
                "n_unsolved": len(rs) - len(sol),
                "unsolved_seeds": [int(r["seed"]) for r in rs if not r["solved"]],
                "solve_rate_pct": round(100.0 * len(sol) / max(1, len(rs)), 2),
                # All-seed intact accuracy reported transparently alongside solved-only metrics!
                "intact_acc_all_seeds_mean": round(float(np.mean([r["acc_all"] for r in rs])), 6),
                "intact_acc_all_seeds_sd": round(float(np.std([r["acc_all"] for r in rs], ddof=1)) if len(rs) > 1 else 0.0, 6),
                "acc_all": summarize_solved_metric(rs, "acc_all"),
                "wire_cost": summarize_solved_metric(rs, "wire_cost"),
                "swap_orig_acc": summarize_solved_metric(rs, "swap_orig_acc"),
                "causal_flip_acc": summarize_solved_metric(rs, "causal_flip_acc"),
                "freeze_acc": summarize_solved_metric(rs, "freeze_acc"),
                "freeze_drop": summarize_solved_metric(rs, "freeze_drop"),
                "rand_norm_acc": summarize_solved_metric(rs, "rand_norm_acc"),
                "rand_norm_flip_acc": summarize_solved_metric(rs, "rand_norm_flip_acc"),
                "mean_ctx_disp": summarize_solved_metric(rs, "mean_ctx_disp"),
                "coupling_overlap": summarize_solved_metric(rs, "coupling_overlap"),
            }

    k01, k03, k08 = _lam_key(0.01), _lam_key(0.03), _lam_key(0.08)
    m1, m2, m3 = MODES_84[0], MODES_84[1], MODES_84[2]
    contrasts: Dict[str, Dict[str, Any]] = {
        "M1_lam03_SwapFlip_vs_RandNormFlip": paired_solved_contrast(rec_maps[k03][m1], rec_maps[k03][m1], "causal_flip_acc", "rand_norm_flip_acc", tost_margin=0.05),
        "M1_lam03_Intact_vs_Freeze": paired_solved_contrast(rec_maps[k03][m1], rec_maps[k03][m1], "acc_all", "freeze_acc", tost_margin=0.05),
        "M2_lam03_SwapFlip_vs_M3Static": paired_solved_contrast(rec_maps[k03][m2], rec_maps[k03][m3], "causal_flip_acc", "causal_flip_acc", tost_margin=0.05),
        "M2_lam08_SwapFlip_vs_M2_lam01": paired_solved_contrast(rec_maps[k08][m2], rec_maps[k01][m2], "causal_flip_acc", "causal_flip_acc", tost_margin=0.05),
        "M1_lam03_Wire_vs_M3Static": paired_solved_contrast(rec_maps[k03][m1], rec_maps[k03][m3], "wire_cost", "wire_cost", tost_margin=0.20),
        "M2_lam08_AccAll_vs_M3Static": paired_solved_contrast(rec_maps[k08][m2], rec_maps[k08][m3], "acc_all", "acc_all", require_solved=False, tost_margin=0.02),
        "M1_lam08_AccAll_vs_M3Static": paired_solved_contrast(rec_maps[k08][m1], rec_maps[k08][m3], "acc_all", "acc_all", require_solved=False, tost_margin=0.02),
        "M2_lam03_Wire_vs_M3Static": paired_solved_contrast(rec_maps[k03][m2], rec_maps[k03][m3], "wire_cost", "wire_cost", tost_margin=0.20),
    }
    add_holm(contrasts, key="p_t", out_key="p_holm")

    all_recs = [r for lk in records.values() for rs in lk.values() for r in rs]
    worker_peak = max([float(r.get("peak_vram_gb", 0.0)) for r in all_recs] + [float(peak_vram_gb)])
    peak_vram_gb = round(worker_peak * max_w, 4) if torch.cuda.is_available() else 0.0
    vram_ok = (peak_vram_gb <= 4.0)
    max_param_err = max(float(r["param_err_pct"]) for r in all_recs)
    gate1_pass = all(grid[k03][m]["n_solved"] >= 1 for m in MODES_84) and all(
        r["beats_trivial"] for r in all_recs if r["solved"]
    )
    gate2_pass = all(bool(r["gate2_pass"]) for r in all_recs)
    gate3_pass = (
        grid[k03][m3]["n_solved"] >= (1 if smoke else 7)
        and max_param_err <= 1.0
        and all(r["coupling_mode"] == "distance_gaussian_only" for r in all_recs)
    )

    out = sanitize_json({
        "experiment": "exp84_dynamic_inference_morphing_whitebox",
        "smoke": bool(smoke),
        "offline_guard": bool(assert_offline),
        "seeds": [int(s) for s in seeds],
        "steps": int(steps),
        "lambdas": [float(l) for l in LAMBDAS_84],
        "target_params": EXP84_TARGET_PARAMS,
        "max_param_err_pct": round(max_param_err, 4),
        "max_peak_vram_gb": float(peak_vram_gb),
        "vram_ok": bool(vram_ok),
        "sanity_gates": {
            "gate1_trivial_and_unsolved_pass": bool(gate1_pass),
            "gate2_zero_lesion_identity_pass": bool(gate2_pass),
            "gate2_max_abs_diff": float(max(r["gate2_max_abs_diff"] for r in all_recs)),
            "gate3_fair_controls_and_no_qk_pass": bool(gate3_pass),
        },
        "grid": grid,
        "contrasts": contrasts,
        "records": records,
        "total_wall_sec": round(time.time() - t0, 2),
    })

    out_json = RESULTS_DIR / f"{pre}exp84_dynamic_inference_morphing_whitebox.json"
    atomic_write_json(out_json, out)
    if plot:
        _build_plots_and_html(out, smoke=smoke)
    logger.log(
        f"=== DONE Exp 84 in {out['total_wall_sec']:.1f}s | gates=({gate1_pass},{gate2_pass},{gate3_pass}) "
        f"| lam=0.03 Flip M1={grid[k03][m1]['causal_flip_acc']['mean']} M2={grid[k03][m2]['causal_flip_acc']['mean']} M3={grid[k03][m3]['causal_flip_acc']['mean']} ===",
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
        run_exp84(smoke=args.smoke, assert_offline=args.assert_offline, workers=args.workers, plot=(args.plot or args.smoke))
    elif args.plot:
        out_json = RESULTS_DIR / "exp84_dynamic_inference_morphing_whitebox.json"
        data = json.loads(out_json.read_text(encoding="utf-8"))
        _build_plots_and_html(data, smoke=False)


if __name__ == "__main__":
    main()
