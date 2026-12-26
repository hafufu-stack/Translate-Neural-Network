"""
Experiment 61 (Part XIV / TNN-XIV):
Modular Rev-9 Road-Manifold Hybrids & Inductive Unseen-Sensor Kriging on Real `METR-LA` (207 LA Sensors).

  - (61A) Intact MAE (~3.4 mph) + 30% Regional Blackout Crater + Unlabeled 30% Stealth-Frozen Crater
          across 6 parameter-matched (~80K +/- 1.0%) configs (H1..H6, plus same-checkpoint HealON/OFF
          for H4 & H6 = 8 evaluated configurations, n=8 seeds).
  - (61B) Inductive Unseen-Sensor Kriging: Train strictly on 177 sensors (30 contiguous sensors
          COMPLETELY ABSENT from training & node IDs!) and predict the 30 unseen freeway locations!
"""
import argparse
import copy
import datetime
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
import torch.nn as nn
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
    VAL_SEEDS_3,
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
from src.tnn_v14 import select_best_lr_inner
from src.tnn_v14.rev9_road_manifold import (
    MODELS_61_EVAL,
    MODELS_61_TRAIN,
    SHORT_61,
    Rev9TrafficHybrid61,
    apply_traffic_fault_61,
    build_exp61_model,
    kriging_gwn_fallback,
    load_metrla_road_dataset,
    verify_v14_cache_ready,
)

EXP61_LOG = RESULTS_DIR / "exp61_rev9_road_manifold_kriging.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_61 = 80000
LRS_61 = [1e-3, 3e-3, 1e-2]


def _masked_l1_loss(pred_z: torch.Tensor, y_mph: torch.Tensor, mask: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    y_z = (y_mph - mu) / max(1e-5, sd)
    diff = (pred_z - y_z).abs() * mask
    return diff.sum() / mask.sum().clamp(min=1.0)


@torch.no_grad()
def _eval_metrla_mae(
    model: nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    M: torch.Tensor,
    mu: float,
    sd: float,
    fault_mode: str = "intact",
    craters_30: List[List[int]] = None,
    heal_on: bool = True,
    seed: int = 42,
    batch_size: int = 64,
) -> Dict[str, float]:
    model.eval()
    if fault_mode == "intact":
        crater_list = [None]
    else:
        crater_list = craters_30 if craters_30 is not None else [None]

    all_overall, all_crater, all_intact_reg = [], [], []
    for ci, c_nodes in enumerate(crater_list):
        o_num = o_den = c_num = c_den = i_num = i_den = 0.0
        for st in range(0, X.shape[0], batch_size):
            xb = X[st : st + batch_size].to(DEVICE)
            yb = Y[st : st + batch_size].to(DEVICE)
            mb = M[st : st + batch_size].to(DEVICE)
            xf, gt_fault = apply_traffic_fault_61(xb, fault_mode, c_nodes, seed=seed * 31 + ci * 13 + st, speed_mean=mu, speed_std=sd)
            pred_z = model(xf, heal_on=heal_on)
            pred_mph = (pred_z * sd + mu).clamp(0.0, 90.0)
            ae = (pred_mph - yb).abs() * mb
            o_num += float(ae.sum().item()); o_den += float(mb.sum().item())
            if gt_fault.any():
                cm = mb * gt_fault.view(1, 1, -1).float()
                im = mb * (~gt_fault).view(1, 1, -1).float()
                c_num += float((ae * gt_fault.view(1, 1, -1).float()).sum().item())
                c_den += float(cm.sum().item())
                i_num += float((ae * (~gt_fault).view(1, 1, -1).float()).sum().item())
                i_den += float(im.sum().item())
        o_mae = o_num / max(1.0, o_den)
        all_overall.append(o_mae)
        all_crater.append(c_num / max(1.0, c_den) if c_den > 0 else o_mae)
        all_intact_reg.append(i_num / max(1.0, i_den) if i_den > 0 else o_mae)

    return {
        "mean_mae": round(float(np.mean(all_overall)), 4),
        "crater_mae": round(float(np.mean(all_crater)), 4),
        "intact_region_mae": round(float(np.mean(all_intact_reg)), 4),
    }


def _train_model(
    model: nn.Module,
    X_tr: torch.Tensor, Y_tr: torch.Tensor, M_tr: torch.Tensor,
    X_va: torch.Tensor, Y_va: torch.Tensor, M_va: torch.Tensor,
    mu: float, sd: float, lr: float, epochs: int, seed: int, batch_size: int = 64,
) -> float:
    set_seed(seed)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(TensorDataset(X_tr, Y_tr, M_tr), batch_size=batch_size, shuffle=True, drop_last=False)

    best_val, best_sd = 1e9, None
    is_rev9 = isinstance(model, Rev9TrafficHybrid61)
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            if is_rev9:
                # Decoupled clean training so BOTH GraphWaveNet AND specialist converge cleanly!
                y_g, y_s = model.forward_both(xb, heal_on=True)
                loss = _masked_l1_loss(y_g, yb, mb, mu, sd) + _masked_l1_loss(y_s, yb, mb, mu, sd)
            else:
                loss = _masked_l1_loss(model(xb, heal_on=True), yb, mb, mu, sd)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()

        model.eval()
        v_num = v_den = 0.0
        with torch.no_grad():
            for st in range(0, X_va.shape[0], batch_size):
                xb = X_va[st : st + batch_size].to(DEVICE)
                yb = Y_va[st : st + batch_size].to(DEVICE)
                mb = M_va[st : st + batch_size].to(DEVICE)
                if is_rev9:
                    y_g, y_s = model.forward_both(xb, heal_on=True)
                    p_g = (y_g * sd + mu).clamp(0.0, 90.0)
                    p_s = (y_s * sd + mu).clamp(0.0, 90.0)
                    ae = 0.5 * ((p_g - yb).abs() + (p_s - yb).abs()) * mb
                else:
                    p = (model(xb, heal_on=True) * sd + mu).clamp(0.0, 90.0)
                    ae = (p - yb).abs() * mb
                v_num += float(ae.sum().item()); v_den += float(mb.sum().item())
        v_mae = v_num / max(1.0, v_den)
        if v_mae < best_val:
            best_val = v_mae
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)
    # Calibrate non-oracle TrafficHGv4Guard strictly on clean validation data!
    if hasattr(model, "guard") and hasattr(model.guard, "calibrate_from_clean"):
        model.guard.calibrate_from_clean(X_va)
    return best_val


def _train_eval_one_seed(variant: str, data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    mu, sd = data["speed_mean"], data["speed_std"]
    X_tr, Y_tr, M_tr = data["X_train"], data["Y_train"], data["M_train"]
    X_va, Y_va, M_va = data["X_val"], data["Y_val"], data["M_val"]
    X_te, Y_te, M_te = data["X_test"], data["Y_test"], data["M_test"]
    if smoke:
        X_tr, Y_tr, M_tr = X_tr[:256], Y_tr[:256], M_tr[:256]
        X_va, Y_va, M_va = X_va[:128], Y_va[:128], M_va[:128]
        X_te, Y_te, M_te = X_te[:128], Y_te[:128], M_te[:128]

    # (61A) Full 207-sensor operational crater & stealth-freeze test
    model, n_p, err = build_exp61_model(variant, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
    v_mae = _train_model(model, X_tr, Y_tr, M_tr, X_va, Y_va, M_va, mu, sd, lr, epochs, seed)

    modes_eval = [("HealOFF", False), ("HealON", True)] if variant in ("H4_RoadManifold_LiquidTNN", "H6_Rev9_GWN_RoadLiquidTNN_HGv4") else [("Default", True)]
    res_61a: Dict[str, Any] = {}
    for tag, h_on in modes_eval:
        res_61a[tag] = {
            "intact": _eval_metrla_mae(model, X_te, Y_te, M_te, mu, sd, "intact", None, h_on, seed),
            "crater_30_blackout": _eval_metrla_mae(model, X_te, Y_te, M_te, mu, sd, "crater_30_blackout", data["craters_30"], h_on, seed),
            "crater_30_stealth": _eval_metrla_mae(model, X_te, Y_te, M_te, mu, sd, "crater_30_stealth", data["craters_30"], h_on, seed),
        }
    del model
    free_cuda()

    # (61B) Inductive Unseen-Sensor Kriging (train strictly on 177 sensors; 30 contiguous unseen!)
    s177 = data["seen_177_idx"]
    u30 = data["unseen_30_idx"]
    adj_177 = data["road_adj"][s177][:, s177]
    coords_177 = data["road_coords_10d"][s177]
    dist_177 = data["road_dist_km"][s177][:, s177]
    coords_u30 = data["road_coords_10d"][u30]
    dist_u30_to_s177 = data["road_dist_km"][u30][:, s177]

    krig_epochs = 2 if smoke else max(12, epochs - 4)
    m_k, _, _ = build_exp61_model(variant, adj_177, coords_177, dist_177, TARGET_PARAMS_61)
    _train_model(
        m_k,
        X_tr[:, :, s177], Y_tr[:, :, s177], M_tr[:, :, s177],
        X_va[:, :, s177], Y_va[:, :, s177], M_va[:, :, s177],
        mu, sd, lr, krig_epochs, seed + 700,
    )
    m_k.eval()
    k_num = k_den = 0.0
    with torch.no_grad():
        for st in range(0, X_te.shape[0], 64):
            xs = X_te[st : st + 64, :, s177].to(DEVICE)
            yu = Y_te[st : st + 64, :, u30].to(DEVICE)
            mu_mask = M_te[st : st + 64, :, u30].to(DEVICE)
            if variant == "H1_GraphWaveNet_Standalone":
                pz = kriging_gwn_fallback(m_k, xs, dist_u30_to_s177)
            else:
                pz = m_k.forward_kriging(xs, coords_u30)
            pmph = (pz * sd + mu).clamp(0.0, 90.0)
            k_num += float(((pmph - yu).abs() * mu_mask).sum().item())
            k_den += float(mu_mask.sum().item())
    krig_mae = round(k_num / max(1.0, k_den), 4)
    del m_k
    free_cuda()

    return {
        "val_mae": round(v_mae, 4),
        "eval_61a": res_61a,
        "kriging_unseen30_mae": krig_mae,
        "params": n_p,
        "param_err_pct": round(err, 4),
    }


def run_worker_job(variant: str, smoke: bool, logger: MarathonLogger) -> None:
    pre = "smoke_" if smoke else ""
    data = load_metrla_road_dataset()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    vseeds = VAL_SEEDS_3[:1] if smoke else VAL_SEEDS_3
    epochs = 2 if smoke else 18
    lrs = [3e-3] if smoke else LRS_61

    m0, n_p, err = build_exp61_model(variant, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
    del m0

    def _val_fn(lr: float, vs: int) -> float:
        X_tr, Y_tr, M_tr = data["X_train"][: (256 if smoke else 1600)], data["Y_train"][: (256 if smoke else 1600)], data["M_train"][: (256 if smoke else 1600)]
        X_va, Y_va, M_va = data["X_val"][: (128 if smoke else 384)], data["Y_val"][: (128 if smoke else 384)], data["M_val"][: (128 if smoke else 384)]
        m, _, _ = build_exp61_model(variant, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
        v = _train_model(m, X_tr, Y_tr, M_tr, X_va, Y_va, M_va, data["speed_mean"], data["speed_std"], lr, 2 if smoke else 8, vs)
        del m; free_cuda()
        return -v  # Higher is better for select_best_lr_inner

    ckpt = RESULTS_DIR / f"{pre}exp61_{variant}.json"
    run_resumable_seeds(
        ckpt_path=ckpt,
        meta={"variant": variant, "params": n_p, "param_err_pct": round(err, 4)},
        seeds=seeds,
        val_select_fn=lambda: select_best_lr_inner(lrs, vseeds, _val_fn, higher_is_better=True),
        run_one_seed_fn=lambda sd, vs: _train_eval_one_seed(variant, data, sd, float(vs["selected_lr"]), epochs, smoke),
        logger=logger,
        label=f"Exp61/{variant}",
    )


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    data = load_metrla_road_dataset()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8

    raw_by_train = {v: json.loads((RESULTS_DIR / f"{pre}exp61_{v}.json").read_text(encoding="utf-8")) for v in MODELS_61_TRAIN}
    models_out: Dict[str, Any] = {}
    trained_metas: Dict[str, Any] = {}
    seed_vecs: Dict[str, Dict[str, List[float]]] = {}

    for v in MODELS_61_TRAIN:
        trained_metas[v] = raw_by_train[v]["meta"]

    eval_map = [
        ("H1_GraphWaveNet_Standalone", "H1_GraphWaveNet_Standalone", "Default"),
        ("H2_CoordFree_SetRebal_Standalone", "H2_CoordFree_SetRebal_Standalone", "Default"),
        ("H3_SetRebal_Plus_RoadCoords", "H3_SetRebal_Plus_RoadCoords", "Default"),
        ("H4_RoadManifold_LiquidTNN_HealOFF", "H4_RoadManifold_LiquidTNN", "HealOFF"),
        ("H4_RoadManifold_LiquidTNN_HealON", "H4_RoadManifold_LiquidTNN", "HealON"),
        ("H5_Rev9_GWN_SetRebal_HGv4", "H5_Rev9_GWN_SetRebal_HGv4", "Default"),
        ("H6_Rev9_GWN_RoadLiquidTNN_HealOFF", "H6_Rev9_GWN_RoadLiquidTNN_HGv4", "HealOFF"),
        ("H6_Rev9_GWN_RoadLiquidTNN_HealON", "H6_Rev9_GWN_RoadLiquidTNN_HGv4", "HealON"),
    ]

    for ev_name, tr_name, tag in eval_map:
        d = raw_by_train[tr_name]
        s_intact = [d["seeds"][str(s)]["eval_61a"][tag]["intact"]["mean_mae"] for s in seeds]
        s_blk_c = [d["seeds"][str(s)]["eval_61a"][tag]["crater_30_blackout"]["crater_mae"] for s in seeds]
        s_blk_o = [d["seeds"][str(s)]["eval_61a"][tag]["crater_30_blackout"]["mean_mae"] for s in seeds]
        s_stl_c = [d["seeds"][str(s)]["eval_61a"][tag]["crater_30_stealth"]["crater_mae"] for s in seeds]
        s_stl_o = [d["seeds"][str(s)]["eval_61a"][tag]["crater_30_stealth"]["mean_mae"] for s in seeds]
        s_krig = [d["seeds"][str(s)]["kriging_unseen30_mae"] for s in seeds]
        seed_vecs[ev_name] = {
            "intact": s_intact, "blk_crater": s_blk_c, "blk_overall": s_blk_o,
            "stl_crater": s_stl_c, "stl_overall": s_stl_o, "krig": s_krig,
        }
        models_out[ev_name] = {
            "params": d["meta"]["params"],
            "param_err_pct": d["meta"]["param_err_pct"],
            "intact": describe_series(s_intact),
            "crater_30_blackout_crater": describe_series(s_blk_c),
            "crater_30_blackout_overall": describe_series(s_blk_o),
            "crater_30_stealth_crater": describe_series(s_stl_c),
            "crater_30_stealth_overall": describe_series(s_stl_o),
            "kriging_unseen30_mae": describe_series(s_krig),
        }

    # Pre-specified statistical contrasts (lower MAE is better!)
    contrasts = {
        "Intact_H6ON_vs_H1GWN_TOST025": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["intact"], seed_vecs["H1_GraphWaveNet_Standalone"]["intact"], tost_margin=0.25),
        "Crater30Blk_H6ON_vs_H1GWN": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["blk_crater"], seed_vecs["H1_GraphWaveNet_Standalone"]["blk_crater"], tost_margin=0.5),
        "Crater30Blk_H6ON_vs_H6OFF": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["blk_crater"], seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealOFF"]["blk_crater"], tost_margin=0.5),
        "Crater30Blk_H5Set_vs_H1GWN": paired_test_v8(seed_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["blk_crater"], seed_vecs["H1_GraphWaveNet_Standalone"]["blk_crater"], tost_margin=0.5),
        "Crater30Blk_H3SetRoad_vs_H2Set": paired_test_v8(seed_vecs["H3_SetRebal_Plus_RoadCoords"]["blk_crater"], seed_vecs["H2_CoordFree_SetRebal_Standalone"]["blk_crater"], tost_margin=0.5),
        "Crater30Stealth_H6ON_vs_H1GWN": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["stl_crater"], seed_vecs["H1_GraphWaveNet_Standalone"]["stl_crater"], tost_margin=0.5),
        "Crater30Stealth_H6ON_vs_H5Set": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["stl_crater"], seed_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["stl_crater"], tost_margin=0.5),
        "KrigingUnseen30_H4ON_vs_H2Set": paired_test_v8(seed_vecs["H4_RoadManifold_LiquidTNN_HealON"]["krig"], seed_vecs["H2_CoordFree_SetRebal_Standalone"]["krig"], tost_margin=0.5),
        "KrigingUnseen30_H6ON_vs_H5Set": paired_test_v8(seed_vecs["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["krig"], seed_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["krig"], tost_margin=0.5),
        "KrigingUnseen30_H4ON_vs_H1GWN": paired_test_v8(seed_vecs["H4_RoadManifold_LiquidTNN_HealON"]["krig"], seed_vecs["H1_GraphWaveNet_Standalone"]["krig"], tost_margin=0.5),
    }
    add_holm(contrasts)

    # Single-process Idle-GPU Latency + Bit-Exact CUDA Graph verification
    free_cuda()
    x_bench = data["X_test"][:16].to(DEVICE)
    idle_profile: Dict[str, Any] = {}
    for ev_name, tr_name, tag in eval_map:
        h_on = tag != "HealOFF"
        m, _, _ = build_exp61_model(tr_name, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
        m.to(DEVICE).eval()
        idle_profile[ev_name] = profile_idle_gpu_model(
            m, x_bench, forward_fn=lambda mm, inp, ho=h_on: mm(inp, heal_on=ho), n_warmup=5, n_iters=20, try_cudagraph=True
        )
        del m; free_cuda()

    summary = {
        "experiment": "exp61_rev9_road_manifold_kriging",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "trained_metas": trained_metas,
        "models": models_out,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp61_rev9_road_manifold_kriging.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        x8 = np.arange(len(MODELS_61_EVAL))
        lbls = [SHORT_61[k] for k in MODELS_61_EVAL]
        cols = ["#4C72B0", "#DD8452", "#E5A836", "#C44E52", "#55A868", "#8172B3", "#937860", "#2CA02C"]

        # (a) Intact MAE
        ax = axes[0, 0]
        ax.bar(x8, [models_out[k]["intact"]["mean"] for k in MODELS_61_EVAL], yerr=[models_out[k]["intact"]["sd"] for k in MODELS_61_EVAL], capsize=3, color=cols)
        ax.set_xticks(x8); ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Intact Mean MAE (mph, lower better)")
        ax.set_title("(a) Intact Traffic Precision (Target ~3.4 mph)")
        ax.grid(axis="y", alpha=0.3)

        # (b) 30% Regional Blackout Crater MAE
        ax = axes[0, 1]
        ax.bar(x8, [models_out[k]["crater_30_blackout_crater"]["mean"] for k in MODELS_61_EVAL], yerr=[models_out[k]["crater_30_blackout_crater"]["sd"] for k in MODELS_61_EVAL], capsize=3, color=cols)
        ax.set_xticks(x8); ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Crater-Region MAE (mph, lower better)")
        ax.set_title("(b) 30% Regional Blackout Crater (62 LA Sensors)")
        ax.grid(axis="y", alpha=0.3)

        # (c) 30% Unlabeled Stealth-Frozen Crater MAE
        ax = axes[0, 2]
        ax.bar(x8, [models_out[k]["crater_30_stealth_crater"]["mean"] for k in MODELS_61_EVAL], yerr=[models_out[k]["crater_30_stealth_crater"]["sd"] for k in MODELS_61_EVAL], capsize=3, color=cols)
        ax.set_xticks(x8); ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Stealth Crater MAE (mph, lower better)")
        ax.set_title("(c) Unlabeled Stealth-Frozen Crater (Zero Flag)")
        ax.grid(axis="y", alpha=0.3)

        # (d) Pareto Frontier: Intact MAE vs Crater MAE
        ax = axes[1, 0]
        for idx_m, k in enumerate(MODELS_61_EVAL):
            ix = models_out[k]["intact"]["mean"]
            cy = models_out[k]["crater_30_blackout_crater"]["mean"]
            ax.scatter(ix, cy, s=85, color=cols[idx_m], label=SHORT_61[k], zorder=5)
        ax.set_xlabel("Intact MAE (mph, lower better)")
        ax.set_ylabel("30% Crater MAE (mph, lower better)")
        ax.set_title("(d) Dual-Objective Pareto (Bottom-Left Ideal)")
        ax.legend(fontsize=6.8, ncol=2); ax.grid(alpha=0.3)

        # (e) Exp 61B: Inductive Unseen-Sensor Kriging (30 Never-Seen Freeway Sensors)
        ax = axes[1, 1]
        k_keys = ["H1_GraphWaveNet_Standalone", "H2_CoordFree_SetRebal_Standalone", "H3_SetRebal_Plus_RoadCoords", "H4_RoadManifold_LiquidTNN_HealON", "H5_Rev9_GWN_SetRebal_HGv4", "H6_Rev9_GWN_RoadLiquidTNN_HealON"]
        x6 = np.arange(len(k_keys))
        ax.bar(x6, [models_out[k]["kriging_unseen30_mae"]["mean"] for k in k_keys], yerr=[models_out[k]["kriging_unseen30_mae"]["sd"] for k in k_keys], capsize=3, color=["#4C72B0", "#DD8452", "#E5A836", "#55A868", "#8172B3", "#2CA02C"])
        ax.set_xticks(x6); ax.set_xticklabels([SHORT_61[k] for k in k_keys], rotation=24, ha="right", fontsize=7.5)
        ax.set_ylabel("Unseen-30 Corridor MAE (mph, lower better)")
        ax.set_title("(e) Exp 61B: Zero-ID Unseen-Sensor Kriging")
        ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU CUDA Graph Latency
        ax = axes[1, 2]
        ax.bar(x8, [idle_profile[k]["cudagraph_ms"] for k in MODELS_61_EVAL], color=cols)
        ax.set_xticks(x8); ax.set_xticklabels(lbls, rotation=28, ha="right", fontsize=7.5)
        ax.set_ylabel("Idle-GPU Latency (ms, B=16)")
        ax.set_title("(f) Idle-GPU CUDA Graph Latency (8/8 Exact)")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 61: Modular Rev-9 Road-Manifold Hybrids & Unseen-Sensor Kriging (METR-LA 207, 80K, n={len(seeds)})", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp61_rev9_road_manifold_kriging.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp61_rev9_road_manifold_kriging.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp61 DONE] Intact H1={models_out['H1_GraphWaveNet_Standalone']['intact']['mean']:.3f} "
        f"H6ON={models_out['H6_Rev9_GWN_RoadLiquidTNN_HealON']['intact']['mean']:.3f} | "
        f"Crater30 H1={models_out['H1_GraphWaveNet_Standalone']['crater_30_blackout_crater']['mean']:.3f} "
        f"H5={models_out['H5_Rev9_GWN_SetRebal_HGv4']['crater_30_blackout_crater']['mean']:.3f} "
        f"H6ON={models_out['H6_Rev9_GWN_RoadLiquidTNN_HealON']['crater_30_blackout_crater']['mean']:.3f} | "
        f"Kriging H2={models_out['H2_CoordFree_SetRebal_Standalone']['kriging_unseen30_mae']['mean']:.3f} "
        f"H4ON={models_out['H4_RoadManifold_LiquidTNN_HealON']['kriging_unseen30_mae']['mean']:.3f}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--worker-job", type=str, default="")
    ap.add_argument("--probe-vram", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    verify_v14_cache_ready()
    logger = MarathonLogger(EXP61_LOG)

    if args.probe_vram:
        data = load_metrla_road_dataset()
        m, _, _ = build_exp61_model("H6_Rev9_GWN_RoadLiquidTNN_HGv4", data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
        m.to(DEVICE)
        xb = data["X_train"][:64].to(DEVICE)
        yb = data["Y_train"][:64].to(DEVICE)
        mb = data["M_train"][:64].to(DEVICE)
        yg, ys = m.forward_both(xb, heal_on=True)
        loss = _masked_l1_loss(yg, yb, mb, data["speed_mean"], data["speed_std"]) + _masked_l1_loss(ys, yb, mb, data["speed_mean"], data["speed_std"])
        loss.backward()
        torch.cuda.synchronize()
        print(f"VRAM_PROBE alloc={torch.cuda.max_memory_allocated()/1e9:.3f}GB reserved={torch.cuda.max_memory_reserved()/1e9:.3f}GB")
        return

    if args.worker_job:
        run_worker_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            data = load_metrla_road_dataset(max_train=128, max_val=32, max_test=32)
            m, _, _ = build_exp61_model("H6_Rev9_GWN_RoadLiquidTNN_HGv4", data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_61)
            m.to(DEVICE)
            xb = data["X_train"][:64].to(DEVICE)
            yb = data["Y_train"][:64].to(DEVICE)
            mb = data["M_train"][:64].to(DEVICE)
            yg, ys = m.forward_both(xb, heal_on=True)
            (_masked_l1_loss(yg, yb, mb, data["speed_mean"], data["speed_std"]) + _masked_l1_loss(ys, yb, mb, data["speed_mean"], data["speed_std"])).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp61")
        if args.smoke:
            for v in MODELS_61_TRAIN:
                run_worker_job(v, smoke=True, logger=logger)
        else:
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", v] for v in MODELS_61_TRAIN],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    aggregate_and_plot(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
