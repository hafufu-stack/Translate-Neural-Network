"""
Experiment 70 (Part XVI: Soft-Body Inertial-Asymmetry Mitotic Fission & 3D Deformable Robot Slit Control):
  - (70A) Inertial-Asymmetry Mitotic Fission on EXACT SAME single checkpoint (`N = 4 -> 8 -> 16 -> 24`, ~64K +/- 1.0%, n=8):
      Trains one continuous-field TNN (`MitoticContinuousTNN70A`) mode-neutrally (50/50 symmetric/asymmetric mini-batches),
      then evaluates the EXACT SAME checkpoint across N = 4, 8, 16, 24 under:
        * `F1_Symmetric_Clone_Fission` (legacy Exp 44/48B symmetry lock)
        * `F2_Inertial_Asymmetry_Fission` (heavy Anchor m=0.90 + light Scout m=0.12 kicked into uncovered 3D voids)
  - (70B) Differentiable 3D Soft-Body Crawler Slit Passage & Mid-Episode 25% Actuator Severing (~64K +/- 1.0%, n=8):
      Trains cleanly (0% severing) via differentiable BPTT through `SoftBody3DSimulator`, then evaluates zero-retraining
      intact locomotion + narrow slit clearance + mid-episode 25% actuator severing survival across:
        * `B1_UniformInertia_Controller`
        * `B2_CoordFree_Set_Controller`
        * `B3_InertialAsym_Liquid3D_TNN`

VRAM Guard: probes single-batch peak VRAM, caps `max_workers <= 2`, strict offline (`--assert-offline`),
and runs bit-exact CUDA Graph verification after all workers exit.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v15.softbody_asymmetry_fission import (
    SoftBody3DSimulator,
    build_exp70a_model,
    build_exp70b_model,
    generate_multiscale_fission_task_70a,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP70_LOG = RESULTS_DIR / "exp70_softbody_inertial_asymmetry_fission.log"
TARGET_PARAMS_70 = 64000
N_LEVELS_70A = [4, 8, 16, 24]
VARIANTS_70B = [
    "B1_UniformInertia_Controller",
    "B2_CoordFree_Set_Controller",
    "B3_InertialAsym_Liquid3D_TNN",
]
SHORT_70B = {
    "B1_UniformInertia_Controller": "B1 Uniform",
    "B2_CoordFree_Set_Controller": "B2 CoordFree",
    "B3_InertialAsym_Liquid3D_TNN": "B3 AsymLiq3D",
}


def _run_70a_job(smoke: bool, logger: MarathonLogger) -> None:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    data = generate_multiscale_fission_task_70a()
    X_tr, y_tr = data["X_train"][: (256 if smoke else 2200)], data["y_train"][: (256 if smoke else 2200)]
    X_te, y_te = data["X_test"][: (128 if smoke else 512)], data["y_test"][: (128 if smoke else 512)]
    port_xyz = data["port_xyz"]
    epochs = 2 if smoke else 22

    m0, n_p, err = build_exp70a_model(port_xyz, TARGET_PARAMS_70)
    del m0

    def _one_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        set_seed(sd)
        model, _, _ = build_exp70a_model(port_xyz, TARGET_PARAMS_70)
        model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)

        step_i = 0
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                # Mode-neutral training: alternate symmetric & asymmetric fission equally across batches!
                f_mode = "asymmetric" if (step_i % 2 == 0) else "symmetric"
                n_cur = 16 if ((step_i // 2) % 2 == 0) else 8
                lg = model(xb, n_tiles=n_cur, fission_mode=f_mode)
                loss = F.cross_entropy(lg, yb)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    opt.step()
                step_i += 1
            sch.step()

        model.eval()
        res: Dict[str, Any] = {"F1_Symmetric": {}, "F2_Asymmetric": {}}
        with torch.no_grad():
            xt_d = X_te.to(DEVICE)
            for tag, fmode in (("F1_Symmetric", "symmetric"), ("F2_Asymmetric", "asymmetric")):
                for nt in N_LEVELS_70A:
                    preds = []
                    role_acc: Dict[str, List[float]] = {"role_div": [], "spatial_spread": [], "mass_std": []}
                    for st in range(0, xt_d.shape[0], 64):
                        lg, rinfo = model(xt_d[st : st + 64], n_tiles=nt, fission_mode=fmode, return_roles=True)
                        preds.append(lg.argmax(-1).cpu())
                        for rk in role_acc:
                            role_acc[rk].append(rinfo[rk])
                    acc = float((torch.cat(preds) == y_te).float().mean().item() * 100.0)
                    res[tag][str(nt)] = {
                        "acc": round(acc, 4),
                        "role_div": round(float(np.mean(role_acc["role_div"])), 4),
                        "spatial_spread": round(float(np.mean(role_acc["spatial_spread"])), 4),
                        "mass_std": round(float(np.mean(role_acc["mass_std"])), 4),
                    }
        del model
        free_cuda()
        return res

    run_resumable_seeds(
        ckpt_path=RESULTS_DIR / f"{pre}exp70a_mitotic_fission.json",
        meta={"variant": "MitoticContinuousTNN70A", "params": n_p, "param_err_pct": round(err, 4)},
        seeds=seeds,
        run_one_seed_fn=_one_seed,
        logger=logger,
        label="Exp70A/Mitotic",
    )


def _run_70b_job(variant: str, smoke: bool, logger: MarathonLogger) -> None:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_iters = 6 if smoke else 90
    n_steps = 20 if smoke else 36
    bsz = 16

    m0, n_p, err = build_exp70b_model(variant, TARGET_PARAMS_70)
    del m0

    def _one_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        set_seed(sd)
        sim = SoftBody3DSimulator().to(DEVICE)
        model, _, _ = build_exp70b_model(variant, TARGET_PARAMS_70)
        model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=4e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_iters))

        for _ in range(n_iters):
            model.train()
            opt.zero_grad(set_to_none=True)
            # Clean intact training ONLY (sever_frac = 0.0) through differentiable 3D mass-spring physics!
            fwd, _, _ = model.rollout(sim, batch_size=bsz, n_steps=n_steps, sever_frac=0.0, device=DEVICE, return_stats=True)
            loss = -fwd.mean()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sch.step()

        model.eval()
        with torch.no_grad():
            fwd_in, clr_in, info_in = model.rollout(sim, batch_size=32, n_steps=n_steps, sever_frac=0.0, device=DEVICE, return_stats=True)
            fwd_sv, clr_sv, _ = model.rollout(sim, batch_size=32, n_steps=n_steps, sever_frac=0.25, device=DEVICE, return_stats=True)
            d_in = float(fwd_in.mean().item())
            d_sv = float(fwd_sv.mean().item())
            ret = d_sv / max(0.05, abs(d_in)) * 100.0 if d_in > 0.05 else 0.0
        del model, sim
        free_cuda()
        return {
            "intact_fwd_dist": round(d_in, 4),
            "intact_slit_cleared_pct": round(float(clr_in.mean().item() * 100.0), 3),
            "severed25_fwd_dist": round(d_sv, 4),
            "severed25_slit_cleared_pct": round(float(clr_sv.mean().item() * 100.0), 3),
            "severed25_retention_pct": round(float(ret), 3),
            "inertia_std": info_in["inertia_std"],
            "min_height": info_in["min_height"],
        }

    run_resumable_seeds(
        ckpt_path=RESULTS_DIR / f"{pre}exp70b_{variant}.json",
        meta={"variant": variant, "params": n_p, "param_err_pct": round(err, 4)},
        seeds=seeds,
        run_one_seed_fn=_one_seed,
        logger=logger,
        label=f"Exp70B/{variant}",
    )


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8

    # 70A Aggregation
    raw_a = json.loads((RESULTS_DIR / f"{pre}exp70a_mitotic_fission.json").read_text(encoding="utf-8"))
    out_a: Dict[str, Any] = {"meta": raw_a["meta"], "F1_Symmetric": {}, "F2_Asymmetric": {}}
    vecs_a: Dict[str, Dict[int, List[float]]] = {"F1_Symmetric": {}, "F2_Asymmetric": {}}
    for tag in ("F1_Symmetric", "F2_Asymmetric"):
        for nt in N_LEVELS_70A:
            accs = [raw_a["seeds"][str(s)][tag][str(nt)]["acc"] for s in seeds]
            divs = [raw_a["seeds"][str(s)][tag][str(nt)]["role_div"] for s in seeds]
            sps = [raw_a["seeds"][str(s)][tag][str(nt)]["spatial_spread"] for s in seeds]
            vecs_a[tag][nt] = accs
            out_a[tag][str(nt)] = {
                "acc": describe_series(accs),
                "role_div": describe_series(divs),
                "spatial_spread": describe_series(sps),
            }
    ct_a = {
        "N24_F2Asym_vs_F1Sym": paired_test_v8(vecs_a["F2_Asymmetric"][24], vecs_a["F1_Symmetric"][24], tost_margin=1.0),
        "N16_F2Asym_vs_F1Sym": paired_test_v8(vecs_a["F2_Asymmetric"][16], vecs_a["F1_Symmetric"][16], tost_margin=1.0),
        "F2Asym_N24_vs_N4_Growth": paired_test_v8(vecs_a["F2_Asymmetric"][24], vecs_a["F2_Asymmetric"][4], tost_margin=1.0),
        "F1Sym_N24_vs_N4_Growth": paired_test_v8(vecs_a["F1_Symmetric"][24], vecs_a["F1_Symmetric"][4], tost_margin=1.0),
    }
    add_holm(ct_a)
    out_a["contrasts"] = ct_a

    # 70B Aggregation
    raw_b = {v: json.loads((RESULTS_DIR / f"{pre}exp70b_{v}.json").read_text(encoding="utf-8")) for v in VARIANTS_70B}
    models_b: Dict[str, Any] = {}
    vecs_b: Dict[str, Dict[str, List[float]]] = {}
    trained_metas: Dict[str, Any] = {"70A_MitoticContinuousTNN": raw_a["meta"]}
    for v in VARIANTS_70B:
        trained_metas[f"70B_{v}"] = raw_b[v]["meta"]
        sd = raw_b[v]["seeds"]
        vecs_b[v] = {
            "intact_dist": [sd[str(s)]["intact_fwd_dist"] for s in seeds],
            "severed_dist": [sd[str(s)]["severed25_fwd_dist"] for s in seeds],
            "intact_clr": [sd[str(s)]["intact_slit_cleared_pct"] for s in seeds],
            "severed_clr": [sd[str(s)]["severed25_slit_cleared_pct"] for s in seeds],
            "retention": [sd[str(s)]["severed25_retention_pct"] for s in seeds],
            "inertia_std": [sd[str(s)]["inertia_std"] for s in seeds],
        }
        models_b[v] = {
            "params": raw_b[v]["meta"]["params"],
            "param_err_pct": raw_b[v]["meta"]["param_err_pct"],
            "intact_fwd_dist": describe_series(vecs_b[v]["intact_dist"]),
            "severed25_fwd_dist": describe_series(vecs_b[v]["severed_dist"]),
            "intact_slit_cleared_pct": describe_series(vecs_b[v]["intact_clr"]),
            "severed25_slit_cleared_pct": describe_series(vecs_b[v]["severed_clr"]),
            "severed25_retention_pct": describe_series(vecs_b[v]["retention"]),
            "inertia_std": describe_series(vecs_b[v]["inertia_std"]),
        }
    ct_b = {
        "IntactDist_B3AsymLiq3D_vs_B1Uniform": paired_test_v8(vecs_b["B3_InertialAsym_Liquid3D_TNN"]["intact_dist"], vecs_b["B1_UniformInertia_Controller"]["intact_dist"], tost_margin=0.10),
        "IntactDist_B3AsymLiq3D_vs_B2CoordFree": paired_test_v8(vecs_b["B3_InertialAsym_Liquid3D_TNN"]["intact_dist"], vecs_b["B2_CoordFree_Set_Controller"]["intact_dist"], tost_margin=0.10),
        "Sever25Dist_B3AsymLiq3D_vs_B1Uniform": paired_test_v8(vecs_b["B3_InertialAsym_Liquid3D_TNN"]["severed_dist"], vecs_b["B1_UniformInertia_Controller"]["severed_dist"], tost_margin=0.10),
        "Sever25Dist_B3AsymLiq3D_vs_B2CoordFree": paired_test_v8(vecs_b["B3_InertialAsym_Liquid3D_TNN"]["severed_dist"], vecs_b["B2_CoordFree_Set_Controller"]["severed_dist"], tost_margin=0.10),
    }
    add_holm(ct_b)

    # Idle-GPU & Bit-Exact CUDA Graph verification
    free_cuda()
    data_a = generate_multiscale_fission_task_70a(n_train=32, n_val=16, n_test=16)
    m_a, _, _ = build_exp70a_model(data_a["port_xyz"], TARGET_PARAMS_70)
    m_a.to(DEVICE).eval()
    xa = data_a["X_test"][:16].to(DEVICE)
    idle_profile: Dict[str, Any] = {
        "70A_MitoticTNN_N24_Asym": profile_idle_gpu_model(m_a, xa, forward_fn=lambda mm, inp: mm(inp, n_tiles=24, fission_mode="asymmetric"), n_warmup=5, n_iters=20, try_cudagraph=True)
    }
    del m_a; free_cuda()

    sim_cg = SoftBody3DSimulator().to(DEVICE)
    dummy_b = torch.zeros((16, 1), device=DEVICE)
    for v in VARIANTS_70B:
        mb, _, _ = build_exp70b_model(v, TARGET_PARAMS_70)
        mb.to(DEVICE).eval()
        idle_profile[f"70B_{v}"] = profile_idle_gpu_model(
            mb, dummy_b, forward_fn=lambda mm, inp: mm.rollout(sim_cg, inp.shape[0], n_steps=16, sever_frac=0.0, device=inp.device, return_stats=False),
            n_warmup=5, n_iters=20, try_cudagraph=True,
        )
        del mb; free_cuda()
    del sim_cg; free_cuda()

    summary = {
        "experiment": "exp70_softbody_inertial_asymmetry_fission",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "trained_metas": trained_metas,
        "part_70a_fission": out_a,
        "part_70b_softbody": {"models": models_b, "contrasts": ct_b},
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp70_softbody_inertial_asymmetry_fission.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        # (a) 70A Single-Ckpt Variable-N Fission Scaling (F1 Sym vs F2 Asym)
        ax = axes[0, 0]
        xn = np.arange(len(N_LEVELS_70A))
        ax.errorbar(xn, [out_a["F1_Symmetric"][str(n)]["acc"]["mean"] for n in N_LEVELS_70A], yerr=[out_a["F1_Symmetric"][str(n)]["acc"]["sd"] for n in N_LEVELS_70A], marker="s", linewidth=2, capsize=3, color="#C44E52", label="F1 Symmetric Clone")
        ax.errorbar(xn, [out_a["F2_Asymmetric"][str(n)]["acc"]["mean"] for n in N_LEVELS_70A], yerr=[out_a["F2_Asymmetric"][str(n)]["acc"]["sd"] for n in N_LEVELS_70A], marker="o", linewidth=2.2, capsize=3, color="#2CA02C", label="F2 Inertial Asym Mitosis")
        ax.set_xticks(xn); ax.set_xticklabels([f"N={n}" for n in N_LEVELS_70A]); ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)"); ax.set_title("(a) 70A Same-Ckpt Variable-N Fission")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (b) 70A Role Differentiation & 3D Spatial Spread at N=24
        ax = axes[0, 1]
        x2 = np.arange(2)
        ax.bar(x2 - 0.18, [out_a["F1_Symmetric"]["24"]["role_div"]["mean"], out_a["F1_Symmetric"]["24"]["spatial_spread"]["mean"]], 0.34, color="#C44E52", label="F1 Symmetric")
        ax.bar(x2 + 0.18, [out_a["F2_Asymmetric"]["24"]["role_div"]["mean"], out_a["F2_Asymmetric"]["24"]["spatial_spread"]["mean"]], 0.34, color="#2CA02C", label="F2 Inertial Asym")
        ax.set_xticks(x2); ax.set_xticklabels(["Role Dissim", "3D Spread (r)"], fontsize=8.5)
        ax.set_ylabel("Index Value (N=24)"); ax.set_title("(b) 70A Symmetry-Breaking Geometry")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (c) 70A Fission Gain Delta (N=24 minus N=4)
        ax = axes[0, 2]
        g1 = out_a["F1_Symmetric"]["24"]["acc"]["mean"] - out_a["F1_Symmetric"]["4"]["acc"]["mean"]
        g2 = out_a["F2_Asymmetric"]["24"]["acc"]["mean"] - out_a["F2_Asymmetric"]["4"]["acc"]["mean"]
        ax.bar([0, 1], [g1, g2], color=["#C44E52", "#2CA02C"])
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["F1 Symmetric\n(N=4->24)", "F2 Inertial Asym\n(N=4->24)"])
        ax.set_ylabel("Accuracy Gain (pt)"); ax.set_title("(c) 70A Mitotic Scaling Gain")
        ax.grid(axis="y", alpha=0.3)

        # (d) 70B Soft-Body Crawler Distance (Intact vs 25% Actuator Severing)
        ax = axes[1, 0]
        x3 = np.arange(3)
        lbls = [SHORT_70B[v] for v in VARIANTS_70B]
        ax.bar(x3 - 0.18, [models_b[v]["intact_fwd_dist"]["mean"] for v in VARIANTS_70B], 0.34, color="#4C72B0", label="Intact Slit Crawl")
        ax.bar(x3 + 0.18, [models_b[v]["severed25_fwd_dist"]["mean"] for v in VARIANTS_70B], 0.34, color="#2CA02C", label="25% Actuators Severed")
        ax.set_xticks(x3); ax.set_xticklabels(lbls, fontsize=8.5); ax.set_ylabel("Forward Distance (+X)")
        ax.set_title("(d) 70B 3D Soft-Body Slit Locomotion")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (e) 70B Slit Clearance Rate & Post-Severing Retention
        ax = axes[1, 1]
        ax.bar(x3 - 0.18, [models_b[v]["intact_slit_cleared_pct"]["mean"] for v in VARIANTS_70B], 0.34, color="#8172B3", label="Intact Slit Cleared %")
        ax.bar(x3 + 0.18, [models_b[v]["severed25_retention_pct"]["mean"] for v in VARIANTS_70B], 0.34, color="#DD8452", label="Severed Dist Retention %")
        ax.set_xticks(x3); ax.set_xticklabels(lbls, fontsize=8.5); ax.set_ylim(0, 118)
        ax.set_ylabel("Rate (%)"); ax.set_title("(e) 70B Slit Passage & Severing Retention")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU Bit-Exact CUDA Graph Latency
        ax = axes[1, 2]
        pk = list(idle_profile.keys())
        ax.bar(np.arange(len(pk)), [idle_profile[k]["cudagraph_ms"] for k in pk], color=["#8172B3", "#4C72B0", "#DD8452", "#2CA02C"])
        ax.set_xticks(np.arange(len(pk))); ax.set_xticklabels(["70A N24", "B1 Unif", "B2 No3D", "B3 Liq3D"], fontsize=8)
        ax.set_ylabel("CUDA Graph Latency (ms)"); ax.set_title("(f) Bit-Exact CUDA Graph Verification")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 70: Soft-Body Inertial-Asymmetry Mitosis & 3D Deformable Robot Slit Control", fontsize=12.2, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp70_softbody_inertial_asymmetry_fission.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp70_softbody_inertial_asymmetry_fission.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp70 DONE] 70A N=24 F2={out_a['F2_Asymmetric']['24']['acc']['mean']:.2f}% vs F1={out_a['F1_Symmetric']['24']['acc']['mean']:.2f}% | "
        f"70B Sever25 B3={models_b['B3_InertialAsym_Liquid3D_TNN']['severed25_fwd_dist']['mean']:.3f} vs "
        f"B1={models_b['B1_UniformInertia_Controller']['severed25_fwd_dist']['mean']:.3f}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--worker-job", type=str, default="")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP70_LOG)

    if args.worker_job:
        if args.worker_job == "70A_Mitotic":
            _run_70a_job(smoke=args.smoke, logger=logger)
        else:
            _run_70b_job(variant=args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            data_a = generate_multiscale_fission_task_70a(n_train=32, n_val=16, n_test=16)
            m_probe, _, _ = build_exp70a_model(data_a["port_xyz"], TARGET_PARAMS_70)
            m_probe.to(DEVICE)
            loss = F.cross_entropy(
                m_probe(data_a["X_train"][:32].to(DEVICE), n_tiles=16, fission_mode="asymmetric"),
                data_a["y_train"][:32].to(DEVICE),
            )
            loss.backward()
            del m_probe

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp70")
        jobs = ["70A_Mitotic"] + list(VARIANTS_70B)
        if args.smoke:
            _run_70a_job(smoke=True, logger=logger)
            for v in VARIANTS_70B:
                _run_70b_job(variant=v, smoke=True, logger=logger)
        else:
            extra = ["--assert-offline"] if args.assert_offline else []
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", j] + extra for j in jobs],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )
        free_cuda()

    aggregate_and_plot(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
