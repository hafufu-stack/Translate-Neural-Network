"""
Experiment 75 (Part XVII / Project Mosaic):
Compute-Matched (Equal-FLOPs) Liquid Symbiosis — T-1000 "Organ" 3D Routing (`n=8` seeds).

Compares 7 strictly aligned systems on unseen test items across all 6 cognitive tasks:
  1. M1_Fast_Backbone_Single          : Fast lightweight backbone (`<= 0.6B`)
  2. M2_Largest_Single_Model          : Largest single model in pool (`Llama-3.2-3B`)
  3. M3_Confidence_Cascade_EqualFLOPs : Entropy cascade (`M1 -> M2`), matched to M6's EXACT mean FLOPs!
  4. M4_CoordFree_MLPRouter_EqualFLOPs: Parameter-matched (~64K) Coord-Free MLP router, matched to M6's EXACT mean FLOPs!
  5. M5_Full_Pool_SeqLogProb_Ensemble : Runs ALL pool models on every query and averages candidate log-probs
  6. M6_Mosaic_3D_Liquid_Symbiosis    : Born-White-Box 3D Deficit Atlas TNN (~64K) + Inertial-Asymmetry N=16
                                        + HGv4 Do-No-Harm deadband dispatching ONLY in deficit Voronoi basins!
  7. M7_Oracle_Upper_Bound            : Ideal per-query organ selection upper bound

Measures: Test Accuracy (%), % of Oracle Gap Closed (over M1 and M2), Mean GFLOPs & Real Latency (ms),
Do-No-Harm Backbone Regression Rate (%), and bit-exact CUDA Graphs (`max_abs_diff == 0.0`).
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

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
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
    set_seed,
)
from src.tnn_v16_mosaic import MOSAIC_CACHE_DIR
from src.tnn_v16_mosaic.liquid_symbiosis_router import (
    build_backbone_routing_features,
    calibrate_cost_aware_routing,
    evaluate_routing_choices,
    train_symbiosis_router_seed,
)
from src.tnn_v16_mosaic.mosaic_3d_atlas import build_exp73_atlas_model

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP75_LOG = RESULTS_DIR / "exp75_mosaic_liquid_symbiosis_routing.log"
TARGET_PARAMS_75 = 64000


def _cache_npz(short: str, smoke: bool) -> Path:
    pre = "smoke_" if smoke else ""
    return MOSAIC_CACHE_DIR / f"{pre}mosaic_{short.replace('/', '_').replace('.', '_')}.npz"


def run_exp75(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    epochs = 20 if smoke else 55

    e73_path = RESULTS_DIR / f"{pre}exp73_mosaic_3d_cognitive_deficit_atlas.json"
    if not e73_path.exists():
        raise FileNotFoundError(f"Run Exp 73 first! Missing {e73_path}")
    e73 = json.loads(e73_path.read_text(encoding="utf-8"))
    all_items = json.loads((MOSAIC_CACHE_DIR / f"{pre}mosaic_items.json").read_text(encoding="utf-8"))["items"]

    pool = e73["manifest"]["pool"]
    M = len(pool)
    bb_idx = int(e73["manifest"]["fast_backbone_idx"])
    largest_idx = int(e73["manifest"]["largest_model_idx"])
    bb_short = pool[bb_idx]["short"]
    lg_short = pool[largest_idx]["short"]

    tr_idx = np.array([i for i, it in enumerate(all_items) if it["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, it in enumerate(all_items) if it["split"] == "val"], dtype=np.int64)
    te_idx = np.array([i for i, it in enumerate(all_items) if it["split"] == "test"], dtype=np.int64)
    task_ids = np.array([int(it["task_id"]) for it in all_items], dtype=np.int64)
    y_true = np.array([int(it["correct_idx"]) for it in all_items], dtype=np.int64)

    n_items = len(all_items)
    correct_mat = np.zeros((n_items, M), dtype=np.bool_)
    cand_lp_all = np.zeros((n_items, M, 4), dtype=np.float32)
    gflops_vec = np.zeros((M,), dtype=np.float64)
    lat_ms_vec = np.zeros((M,), dtype=np.float64)

    for mi, sp in enumerate(pool):
        sh = sp["short"]
        dat = np.load(_cache_npz(sh, smoke))
        correct_mat[:, mi] = dat["correct_cand"].astype(np.bool_)
        cand_lp_all[:, mi, :] = dat["cand_logp"].astype(np.float32)
        gflops_vec[mi] = float(e73["models"][sh]["runtime"]["gflops_per_query"])
        lat_ms_vec[mi] = float(e73["models"][sh]["runtime"]["prompt_ms_per_item"])

    bb_dat = np.load(_cache_npz(bb_short, smoke))
    ent_bb = bb_dat["entropy"].astype(np.float32)
    mar_bb = bb_dat["margin"].astype(np.float32)
    feats, in_dim = build_backbone_routing_features(bb_dat["h_anchors"], ent_bb, mar_bb, tr_idx, pca_dim=24)

    correct_te = correct_mat[te_idx]
    N_te = len(te_idx)

    # Static deterministic baselines (M1, M2, M5, M7)
    m1_res = evaluate_routing_choices(np.full(N_te, bb_idx, dtype=np.int64), correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=False)
    m2_res = evaluate_routing_choices(np.full(N_te, largest_idx, dtype=np.int64), correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=False)

    # M5: Full-Pool Length-Normalized Sequence Log-Prob Ensemble (runs ALL M models on every query!)
    ens_lp_te = cand_lp_all[te_idx].mean(axis=1)  # (N_te, 4)
    ens_ok_te = (np.argmax(ens_lp_te, axis=-1) == y_true[te_idx])
    bb_ok_te = correct_te[:, bb_idx]
    or_ok_te = correct_te.any(axis=-1)
    m5_acc = float(ens_ok_te.mean() * 100.0)
    m5_res = {
        "acc_pct": round(m5_acc, 4),
        "oracle_gap_closed_vs_m1_pct": round((m5_acc - m1_res["acc_pct"]) / max(1e-5, or_ok_te.mean() * 100.0 - m1_res["acc_pct"]) * 100.0, 3),
        "oracle_gap_closed_vs_m2_pct": round((m5_acc - m2_res["acc_pct"]) / max(1e-5, or_ok_te.mean() * 100.0 - m2_res["acc_pct"]) * 100.0, 3),
        "mean_gflops": round(float(gflops_vec.sum()), 3),
        "mean_latency_ms": round(float(lat_ms_vec.sum()), 3),
        "flops_vs_m2_ratio": round(float(gflops_vec.sum() / max(1e-5, gflops_vec[largest_idx])), 4),
        "bb_regression_rate_pct": round(float((bb_ok_te & (~ens_ok_te)).sum() / max(1, int(bb_ok_te.sum())) * 100.0), 3),
        "bb_rescue_rate_pct": round(float(((~bb_ok_te) & ens_ok_te).sum() / max(1, int((~bb_ok_te).sum())) * 100.0), 3),
        "specialist_call_rate_pct": 100.0,
    }

    # M7: Oracle Upper Bound (picks cheapest solving model per query!)
    or_choice = np.full(N_te, bb_idx, dtype=np.int64)
    order_cheap = np.argsort(gflops_vec)
    for i in range(N_te):
        for mi in order_cheap:
            if correct_te[i, mi]:
                or_choice[i] = mi
                break
    m7_res = evaluate_routing_choices(or_choice, correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=False)

    # Learned Equal-FLOPs Routing Comparison across 8 seeds: M6 (Mosaic 3D + HGv4) vs M4 (CoordFree MLP) vs M3 (Confidence Cascade)!
    # Target budget: <= 0.72 * M2_Largest FLOPs (meaningfully cheaper than running the largest model alone!)
    target_gflops_budget = max(gflops_vec[bb_idx] * 1.35, 0.72 * gflops_vec[largest_idx])

    trained_metas: Dict[str, Any] = {}
    seed_sys: Dict[str, Dict[str, List[float]]] = {
        k: {"acc_pct": [], "gap_m1": [], "gap_m2": [], "mean_gflops": [], "mean_latency_ms": [], "reg_rate": [], "call_rate": []}
        for k in ("M3_Confidence_Cascade_EqualFLOPs", "M4_CoordFree_MLPRouter_EqualFLOPs", "M6_Mosaic_3D_Liquid_Symbiosis")
    }
    organ_dispatch_counts = np.zeros((M,), dtype=np.float64)

    for sd in seeds:
        set_seed(sd)
        # Train M6: Born-White-Box Mosaic 3D Atlas TNN (~64K) + HGv4 Do-No-Harm Deadband
        m6_mod, va_p6, te_p6, n6, e6 = train_symbiosis_router_seed(
            "Mosaic3D_Atlas_TNN", feats, correct_mat, task_ids, tr_idx, va_idx, te_idx,
            seed=sd, device=DEVICE, epochs=epochs, target_params=TARGET_PARAMS_75,
        )
        trained_metas["M6_Mosaic_3D_Liquid_Symbiosis"] = {"params": n6, "param_err_pct": round(e6, 4)}
        del m6_mod; free_cuda()

        # Calibrate HGv4 deadband threshold + cost Lagrange multiplier strictly on VALIDATION split!
        best_tau, best_val_u = 0.86, -1e9
        for tau_c in (0.76, 0.84, 0.90, 0.96):
            ch_v, lam_v = calibrate_cost_aware_routing(va_p6, bb_idx, gflops_vec, target_gflops_budget, use_hgv4_deadband=True, hgv4_tau_bb=tau_c)
            ev_v = evaluate_routing_choices(ch_v, correct_mat[va_idx], bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=True)
            # Maximize val accuracy minus light regression penalty (prefer active specialist symbiosis on ties!)
            u = ev_v["acc_pct"] - 0.15 * ev_v["bb_regression_rate_pct"] + 0.01 * ev_v["specialist_call_rate_pct"]
            if u > best_val_u:
                best_val_u, best_tau = u, tau_c
        _, lam6 = calibrate_cost_aware_routing(va_p6, bb_idx, gflops_vec, target_gflops_budget, use_hgv4_deadband=True, hgv4_tau_bb=best_tau)
        ch6_te, _ = calibrate_cost_aware_routing(te_p6, bb_idx, gflops_vec, target_gflops_budget, use_hgv4_deadband=True, hgv4_tau_bb=best_tau, fixed_lam=lam6)
        r6 = evaluate_routing_choices(ch6_te, correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=True)
        for ci in ch6_te:
            organ_dispatch_counts[int(ci)] += 1.0

        # Match M4 (Coord-Free MLP, exact same ~64K budget) to M6's EXACT realized mean FLOPs!
        m6_real_fl = r6["mean_gflops"]
        m4_mod, va_p4, te_p4, n4, e4 = train_symbiosis_router_seed(
            "CoordFree_MLP_Router", feats, correct_mat, task_ids, tr_idx, va_idx, te_idx,
            seed=sd, device=DEVICE, epochs=epochs, target_params=TARGET_PARAMS_75,
        )
        trained_metas["M4_CoordFree_MLPRouter_EqualFLOPs"] = {"params": n4, "param_err_pct": round(e4, 4)}
        del m4_mod; free_cuda()
        _, lam4 = calibrate_cost_aware_routing(va_p4, bb_idx, gflops_vec, m6_real_fl, use_hgv4_deadband=False)
        ch4_te, _ = calibrate_cost_aware_routing(te_p4, bb_idx, gflops_vec, m6_real_fl, use_hgv4_deadband=False, fixed_lam=lam4)
        r4 = evaluate_routing_choices(ch4_te, correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=True)

        # Match M3 (Confidence Cascade M1 -> M2) to M6's EXACT realized mean FLOPs!
        # Extra FLOPs budget per query available for escalating to M2:
        esc_frac = float(np.clip((m6_real_fl - gflops_vec[bb_idx]) / max(1e-5, gflops_vec[largest_idx]), 0.0, 1.0))
        ent_tau = float(np.quantile(ent_bb[va_idx], max(0.0, min(1.0, 1.0 - esc_frac))))
        ch3_te = np.where(ent_bb[te_idx] >= ent_tau, largest_idx, bb_idx)
        r3 = evaluate_routing_choices(ch3_te, correct_te, bb_idx, largest_idx, gflops_vec, lat_ms_vec, pay_bb_always=True)

        for tag, r in (("M3_Confidence_Cascade_EqualFLOPs", r3), ("M4_CoordFree_MLPRouter_EqualFLOPs", r4), ("M6_Mosaic_3D_Liquid_Symbiosis", r6)):
            seed_sys[tag]["acc_pct"].append(r["acc_pct"])
            seed_sys[tag]["gap_m1"].append(r["oracle_gap_closed_vs_m1_pct"])
            seed_sys[tag]["gap_m2"].append(r["oracle_gap_closed_vs_m2_pct"])
            seed_sys[tag]["mean_gflops"].append(r["mean_gflops"])
            seed_sys[tag]["mean_latency_ms"].append(r["mean_latency_ms"])
            seed_sys[tag]["reg_rate"].append(r["bb_regression_rate_pct"])
            seed_sys[tag]["call_rate"].append(r["specialist_call_rate_pct"])

    organ_dispatch_pct = {
        pool[mi]["short"]: round(float(organ_dispatch_counts[mi] / max(1.0, organ_dispatch_counts.sum()) * 100.0), 2)
        for mi in range(M)
    }

    contrasts = {
        "Acc_M6Symbiosis_vs_M1Backbone": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["acc_pct"], [m1_res["acc_pct"]] * len(seeds), tost_margin=1.0),
        "Acc_M6Symbiosis_vs_M2Largest": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["acc_pct"], [m2_res["acc_pct"]] * len(seeds), tost_margin=1.0),
        "Acc_M6Symbiosis_vs_M3CascadeEqualFLOPs": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["acc_pct"], seed_sys["M3_Confidence_Cascade_EqualFLOPs"]["acc_pct"], tost_margin=1.0),
        "Acc_M6Symbiosis_vs_M4MLPRouterEqualFLOPs": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["acc_pct"], seed_sys["M4_CoordFree_MLPRouter_EqualFLOPs"]["acc_pct"], tost_margin=1.0),
        "RegRate_M6Symbiosis_vs_M4MLPRouter": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["reg_rate"], seed_sys["M4_CoordFree_MLPRouter_EqualFLOPs"]["reg_rate"], tost_margin=1.0),
        "FLOPs_M6Symbiosis_vs_M2Largest": paired_test_v8(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]["mean_gflops"], [m2_res["mean_gflops"]] * len(seeds), tost_margin=5.0),
    }
    add_holm(contrasts)

    # Bit-exact CUDA Graph verification on M4 & M6 routers
    free_cuda()
    x_cg = torch.from_numpy(feats[te_idx[:16]]).to(DEVICE)
    idle_profile = {}
    for tag, var in (("M4_CoordFree_MLPRouter", "CoordFree_MLP_Router"), ("M6_Mosaic_3D_Liquid_Symbiosis", "Mosaic3D_Atlas_TNN")):
        mc, _, _ = build_exp73_atlas_model(var, in_dim, M, TARGET_PARAMS_75)
        mc.to(DEVICE).eval()
        idle_profile[tag] = profile_idle_gpu_model(mc, x_cg, forward_fn=lambda mm, inp: mm(inp)[0], n_warmup=5, n_iters=20, try_cudagraph=True)
        del mc; free_cuda()

    systems_out = {
        "M1_Fast_Backbone_Single": m1_res,
        "M2_Largest_Single_Model": m2_res,
        "M3_Confidence_Cascade_EqualFLOPs": {k: describe_series(seed_sys["M3_Confidence_Cascade_EqualFLOPs"][k]) for k in seed_sys["M3_Confidence_Cascade_EqualFLOPs"]},
        "M4_CoordFree_MLPRouter_EqualFLOPs": {k: describe_series(seed_sys["M4_CoordFree_MLPRouter_EqualFLOPs"][k]) for k in seed_sys["M4_CoordFree_MLPRouter_EqualFLOPs"]},
        "M5_Full_Pool_SeqLogProb_Ensemble": m5_res,
        "M6_Mosaic_3D_Liquid_Symbiosis": {k: describe_series(seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"][k]) for k in seed_sys["M6_Mosaic_3D_Liquid_Symbiosis"]},
        "M7_Oracle_Upper_Bound": m7_res,
    }

    summary = {
        "experiment": "exp75_mosaic_liquid_symbiosis_routing",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "fast_backbone": bb_short,
        "largest_model": lg_short,
        "target_gflops_budget": round(float(target_gflops_budget), 3),
        "trained_metas": trained_metas,
        "systems": systems_out,
        "m6_organ_dispatch_pct": organ_dispatch_pct,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp75_mosaic_liquid_symbiosis_routing.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8), dpi=300)
        # Helper to extract scalar mean from static or described system dict
        def _val(sk: str, mk: str) -> float:
            obj = systems_out[sk][mk]
            return float(obj["mean"]) if isinstance(obj, dict) else float(obj)

        # (a) Accuracy Across All 7 Systems
        ax = axes[0, 0]
        s_keys = [
            "M1_Fast_Backbone_Single", "M2_Largest_Single_Model",
            "M3_Confidence_Cascade_EqualFLOPs", "M4_CoordFree_MLPRouter_EqualFLOPs",
            "M5_Full_Pool_SeqLogProb_Ensemble", "M6_Mosaic_3D_Liquid_Symbiosis", "M7_Oracle_Upper_Bound",
        ]
        s_lbls = ["M1 Fast", "M2 Large", "M3 Casc", "M4 MLP", "M5 Ens", "M6 3D-Sym", "M7 Oracle"]
        s_cols = ["#7F7F7F", "#4C72B0", "#DD8452", "#E5A836", "#8172B3", "#2CA02C", "#1B9E77"]
        xs = np.arange(7)
        ax.bar(xs, [_val(k, "acc_pct") for k in s_keys], color=s_cols)
        ax.set_xticks(xs); ax.set_xticklabels(s_lbls, fontsize=7.6, rotation=15); ax.set_ylim(0, 108)
        ax.set_ylabel("Test Accuracy (%)"); ax.set_title("(a) 7-System Symbiosis Accuracy Comparison")
        ax.grid(axis="y", alpha=0.3)

        # (b) Accuracy vs Mean Compute (GFLOPs/query) Pareto Frontier
        ax = axes[0, 1]
        for k, lb, col, mk in zip(s_keys[:6], s_lbls[:6], s_cols[:6], ["o", "s", "^", "v", "D", "*"]):
            ax.scatter(_val(k, "mean_gflops"), _val(k, "acc_pct"), s=130 if mk == "*" else 85, color=col, marker=mk, label=lb, zorder=5)
        ax.set_xlabel("Mean Compute (GFLOPs / query, lower better)"); ax.set_ylabel("Test Accuracy (%, higher better)")
        ax.set_title("(b) Accuracy-Compute Pareto (Top-Left Ideal)")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (c) % of Oracle Gap Closed Over M1 Fast Backbone (Equal-FLOPs Band)
        ax = axes[0, 2]
        ek = ["M3_Confidence_Cascade_EqualFLOPs", "M4_CoordFree_MLPRouter_EqualFLOPs", "M6_Mosaic_3D_Liquid_Symbiosis"]
        ax.bar([0, 1, 2], [systems_out[k]["gap_m1"]["mean"] for k in ek], yerr=[systems_out[k]["gap_m1"]["sd"] for k in ek], capsize=3, color=["#DD8452", "#E5A836", "#2CA02C"])
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M3 Cascade\n(Eq-FLOPs)", "M4 MLP\n(Eq-FLOPs)", "M6 Mosaic3D\n(Eq-FLOPs)"], fontsize=8)
        ax.set_ylabel("Oracle Gap Closed vs M1 (%)"); ax.set_title("(c) Equal-FLOPs Oracle Gap Closure")
        ax.grid(axis="y", alpha=0.3)

        # (d) Do-No-Harm Backbone Regression Rate (%)
        ax = axes[1, 0]
        ax.bar([0, 1, 2], [systems_out[k]["reg_rate"]["mean"] for k in ek], color=["#DD8452", "#E5A836", "#2CA02C"])
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["M3 Cascade", "M4 MLP", "M6 Mosaic3D\n(+HGv4)"], fontsize=8)
        ax.set_ylabel("Regression Rate on M1-Right (%, lower better)"); ax.set_title("(d) Do-No-Harm Regression Protection")
        ax.grid(axis="y", alpha=0.3)

        # (e) M6 Liquid Symbiosis Organ Dispatch Distribution (%)
        ax = axes[1, 1]
        ok = list(organ_dispatch_pct.keys())
        ax.barh(np.arange(len(ok)), [organ_dispatch_pct[k] for k in ok], color="#4C72B0")
        ax.set_yticks(np.arange(len(ok))); ax.set_yticklabels(ok, fontsize=7.8)
        ax.set_xlabel("Test Queries Routed (%)"); ax.set_title("(e) M6 Organ Specialization Profile")
        ax.grid(axis="x", alpha=0.3)

        # (f) Real Measured Latency (ms/query) vs Largest Model M2
        ax = axes[1, 2]
        lk = ["M1_Fast_Backbone_Single", "M6_Mosaic_3D_Liquid_Symbiosis", "M2_Largest_Single_Model", "M5_Full_Pool_SeqLogProb_Ensemble"]
        ax.bar(np.arange(4), [_val(k, "mean_latency_ms") for k in lk], color=["#7F7F7F", "#2CA02C", "#4C72B0", "#8172B3"])
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["M1 Fast", "M6 Symb", "M2 Large", "M5 FullEns"], fontsize=8)
        ax.set_ylabel("Real FP16 Latency (ms/query)"); ax.set_title("(f) Real Wall-Clock Compute Cost")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(
            f"Exp 75: Compute-Matched Liquid Symbiosis | M6={systems_out['M6_Mosaic_3D_Liquid_Symbiosis']['acc_pct']['mean']:.1f}% ({systems_out['M6_Mosaic_3D_Liquid_Symbiosis']['mean_gflops']['mean']:.0f} GF) vs M2={m2_res['acc_pct']:.1f}% ({m2_res['mean_gflops']:.0f} GF)",
            fontsize=11.6, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp75_mosaic_liquid_symbiosis_routing.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp75_mosaic_liquid_symbiosis_routing.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp75 DONE] M1={m1_res['acc_pct']:.2f}% M2={m2_res['acc_pct']:.2f}% "
        f"M3_Casc={systems_out['M3_Confidence_Cascade_EqualFLOPs']['acc_pct']['mean']:.2f}% "
        f"M4_MLP={systems_out['M4_CoordFree_MLPRouter_EqualFLOPs']['acc_pct']['mean']:.2f}% "
        f"M6_3DSymb={systems_out['M6_Mosaic_3D_Liquid_Symbiosis']['acc_pct']['mean']:.2f}% "
        f"(GapM1={systems_out['M6_Mosaic_3D_Liquid_Symbiosis']['gap_m1']['mean']:.1f}%, "
        f"FLOPs={systems_out['M6_Mosaic_3D_Liquid_Symbiosis']['mean_gflops']['mean']:.1f} vs M2={m2_res['mean_gflops']:.1f}) "
        f"Oracle={m7_res['acc_pct']:.2f}%"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP75_LOG)
    run_exp75(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
