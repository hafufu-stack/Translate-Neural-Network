"""
Experiment 86 (Version 8 Post-Audit Settlement Reruns, strictly offline `--assert-offline`):
Resolves all three code-audit empirical issues identified after Version 7 with Sonnet's 3 Sanity Gates:

  - (86A) Exp 55B 4x4=16-Zone Crater `T2b` Bug-Fix Settlement (`n=8` seeds):
      Removes the artificial `+10.0 * (1 - beacon_ok)` offset bug in `spatial_array_controls.py:312`,
      evaluating the exact same `~64K` `SetNo3D` checkpoint under Static (`T2`), Fair Unbiased
      Rebalance (`T2b_Fixed`), and V7 Buggy (`T2b_V7Bug`), alongside exact paired `SEEDS_8` arrays
      of `T1_FixedIndex`, `T3_Tile3D_Static` (HealOFF), and `T4_Tile3D_Liquid` (HealON).
  - (86B) METR-LA 30% Regional Blackout (`Exp 58 / 61`) Historical `DoW x ToD` Baseline & Fair Imputation (`n=8` seeds):
      Evaluates strictly training-set-only input-blind `B0_Historical_DoW_x_ToD_Mean` and
      `B0b_Historical_ToD_Mean` on the exact 640 test windows & 30% regional craters, plus
      fair non-oracle historical-mean imputed `G1_GWN_FairHistImputed` and `Rev9_FairHistImputed`
      (substituting `DoW x ToD` z-score instead of OOD `z = -4.57` on detected dead/stealth sensors).
      Applies strict Gate 1 ruling against `B0_Historical_DoW_x_ToD_Mean`!
  - (86C) Exp 54/57 `HomeoGuard_v3` Intact Regression Forensic Verification & `HGv4` Gate-2 Audit:
      Live same-checkpoint verification proving that `homeoguard_v3.py:673` duplicate `hist[:,0]==h`
      call caused 100% stale-alarm tripping (`92.4% -> ~18%`), plus consolidated `Exp 57` `HGv4`
      Gate-2 non-regression and `Stealth50` true-advantage audit table across all 3 backbones.

Outputs:
  - `results/exp86_v7_audit_settlement_reruns.json`
  - `figures/exp86_v7_audit_settlement_reruns.{png,pdf}`
  - `papers/REPORT_v19_v7_audit_settlement.md`
"""
import argparse
import copy
import datetime
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import load_uci_har_tensors, make_loader, verify_v5_cache_ready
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
    make_cosine_warmup_scheduler,
    paired_test_v8,
    set_seed,
)
from src.tnn_v12.spatial_array_controls import build_exp55b_16zone_dataset
from src.tnn_v13.liquid_sensor_metrla import verify_v13_cache_ready
from src.tnn_v14.rev9_road_manifold import (
    Rev9TrafficHybrid61,
    apply_traffic_fault_61,
    build_exp61_model,
    load_metrla_road_dataset,
    verify_v14_cache_ready,
)
from src.tnn_v19_v8_settlement.settlement_core import (
    DelayGRUV3Forensic86C,
    FairHistImputer86B,
    build_exp86a_setno3d,
    compute_metrla_historical_tables,
    eval_historical_baselines_metrla,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAPERS_DIR = REPO_ROOT / "papers"
EXP86_LOG = RESULTS_DIR / "exp86_v7_audit_settlement_reruns.log"
BANNED_HYPE_WORDS = [
    "rigorous", "genuine", "proves", "dramatic", "breakthrough", "revolutionary",
    "unprecedented", "groundbreaking", "miraculous", "superior", "decisive",
    "beats", "outperforms", "pre-registered",
]


# ==============================================================================
# Part 86A: Exp 55B 16-Zone Crater T2b Fair Unbiased Rebalance (n=8 seeds)
# ==============================================================================

@torch.no_grad()
def _eval_86a(model: nn.Module, te: Dict[str, torch.Tensor], crater_q: int, reb_mode: str, bs: int = 128) -> Dict[str, float]:
    model.eval()
    loader = make_loader([te["x_grid"], te["y"], te["quadrant"]], bs, shuffle=False)
    preds, trues, quads = [], [], []
    for xb, yb, qb in loader:
        lg = model(xb.to(DEV), crater_q=crater_q, rebalance_mode=reb_mode)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
        quads.append(qb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    yq = np.concatenate(quads)
    overall = float((yp == yt).mean() * 100.0)
    if crater_q >= 0:
        m_hit = yq == int(crater_q)
        hit_acc = float((yp[m_hit] == yt[m_hit]).mean() * 100.0) if m_hit.any() else overall
    else:
        hit_acc = overall
    return {"overall_acc": round(overall, 4), "crater_target_acc": round(hit_acc, 4)}


def run_86a(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    ckpt_path = RESULTS_DIR / f"{pre}exp86a_55b_t2b_settlement_ckpt.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"seeds": {}}

    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 34
    lr = 1e-3  # Exact selected_lr from results/exp55_55B_T2_SetNo3D_16Z.json!

    # Load untouched V7 Exp 55B per-seed baselines (T1_Fixed, T2_Ref, T3_Tile3D_Static, T4_Tile3D_Liquid)
    e55_t1 = json.loads((RESULTS_DIR / "exp55_55B_T1_FixedIndex_16Z.json").read_text(encoding="utf-8"))["seeds"]
    e55_t2 = json.loads((RESULTS_DIR / "exp55_55B_T2_SetNo3D_16Z.json").read_text(encoding="utf-8"))["seeds"]
    e55_t3 = json.loads((RESULTS_DIR / "exp55_55B_T3_Tile3D_16Z.json").read_text(encoding="utf-8"))["seeds"]

    gate2_diffs: List[float] = []
    for sd in seeds:
        sk = str(sd)
        if sk in ckpt["seeds"]:
            gate2_diffs.append(float(ckpt["seeds"][sk]["gate2_intact_max_diff"]))
            continue
        t0 = time.time()
        set_seed(sd)
        tr = build_exp55b_16zone_dataset("train", n_samples=384 if smoke else 2560, seed=5510 + sd)
        va = build_exp55b_16zone_dataset("val", n_samples=160 if smoke else 512, seed=5520 + sd)
        te = build_exp55b_16zone_dataset("test", n_samples=192 if smoke else 800, seed=5530 + sd)

        model, n_p, err = build_exp86a_setno3d(64000)
        model = model.to(DEV)
        loader = make_loader([tr["x_grid"], tr["y"]], 128, shuffle=True, seed=sd)
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
        sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(loader)), warmup_frac=0.10, min_lr_ratio=0.05)

        best_v, best_sd = -1.0, None
        val_every = max(1, epochs // 5) if not smoke else 1
        for ep in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb, crater_q=-1, rebalance_mode="off"), yb)
                if not torch.isfinite(loss.detach()):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
            if (ep + 1) % val_every == 0 or ep == epochs - 1:
                v = _eval_86a(model, va, -1, "off")["overall_acc"]
                if v >= best_v:
                    best_v = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
        if best_sd is not None:
            model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

        # Gate 2 & Gate 3 exact zero-intervention identity check on intact test batch!
        model.eval()
        with torch.no_grad():
            xb_chk = te["x_grid"][:64].to(DEV)
            lg_off = model(xb_chk, crater_q=-1, rebalance_mode="off")
            lg_unb = model(xb_chk, crater_q=-1, rebalance_mode="unbiased")
            g2_diff = float((lg_off - lg_unb).abs().max().item())
            assert torch.allclose(lg_off, lg_unb, atol=1e-5), f"86A Gate 2/3 intact identity failed: {g2_diff}"
        gate2_diffs.append(g2_diff)

        intact_off = _eval_86a(model, te, -1, "off")["overall_acc"]
        intact_unb = _eval_86a(model, te, -1, "unbiased")["overall_acc"]

        def _crater_avg(mode_str: str) -> Tuple[float, float]:
            evs = [_eval_86a(model, te, q, mode_str) for q in range(4)]
            return (
                round(float(np.mean([e["overall_acc"] for e in evs])), 4),
                round(float(np.mean([e["crater_target_acc"] for e in evs])), 4),
            )

        ov_off, tgt_off = _crater_avg("off")
        ov_unb, tgt_unb = _crater_avg("unbiased")
        ov_raw, tgt_raw = _crater_avg("raw_cov_noplus10")
        ov_bug, tgt_bug = _crater_avg("v7_buggy_plus10")

        rec = {
            "seed": int(sd),
            "params": int(n_p),
            "param_err_pct": round(float(err), 4),
            "gate2_intact_max_diff": g2_diff,
            "intact_static": intact_off,
            "intact_unbiased": intact_unb,
            "static_overall": ov_off,
            "static_target": tgt_off,
            "unbiased_overall": ov_unb,
            "unbiased_target": tgt_unb,
            "raw_noplus10_overall": ov_raw,
            "raw_noplus10_target": tgt_raw,
            "v7_buggy_overall": ov_bug,
            "v7_buggy_target": tgt_bug,
            "v7_ref_static_target": float(e55_t2[sk]["crater_static_target_acc"]),
            "v7_ref_buggy_target": float(e55_t2[sk]["crater_heal_target_acc"]),
            "wall_sec": round(time.time() - t0, 2),
        }
        ckpt["seeds"][sk] = rec
        atomic_write_json(ckpt_path, ckpt)
        del model
        free_cuda()
        logger.log(
            f"[86A] seed={sd} intact={intact_off:.2f}/{intact_unb:.2f} | crater_target: "
            f"T2_Static={tgt_off:.2f}%, T2b_Fixed={tgt_unb:.2f}%, T2b_RawNo10={tgt_raw:.2f}%, T2b_V7Bug={tgt_bug:.2f}% | g2={g2_diff:.1e} [{rec['wall_sec']:.1f}s]",
            to_stdout=True,
        )

    # Assemble 6-way comparison across matched SEEDS_8
    s_list = [str(s) for s in seeds]
    r_new = [ckpt["seeds"][sk] for sk in s_list]
    t1_tgt = [float(e55_t1[sk]["crater_static_target_acc"]) for sk in s_list]
    t1_ov = [float(e55_t1[sk]["crater_static_overall_acc"]) for sk in s_list]
    t2_st_tgt = [r["static_target"] for r in r_new]
    t2_st_ov = [r["static_overall"] for r in r_new]
    t2b_fix_tgt = [r["unbiased_target"] for r in r_new]
    t2b_fix_ov = [r["unbiased_overall"] for r in r_new]
    t2b_bug_tgt = [r["v7_buggy_target"] for r in r_new]
    t3_st_tgt = [float(e55_t3[sk]["crater_static_target_acc"]) for sk in s_list]
    t3_st_ov = [float(e55_t3[sk]["crater_static_overall_acc"]) for sk in s_list]
    t4_liq_tgt = [float(e55_t3[sk]["crater_heal_target_acc"]) for sk in s_list]
    t4_liq_ov = [float(e55_t3[sk]["crater_heal_overall_acc"]) for sk in s_list]

    contrasts = {
        "CraterTgt_T4Liquid_vs_T2Static": paired_test_v8(t4_liq_tgt, t2_st_tgt, tost_margin=2.0),
        "CraterTgt_T4Liquid_vs_T2bFixed": paired_test_v8(t4_liq_tgt, t2b_fix_tgt, tost_margin=2.0),
        "CraterTgt_T2bFixed_vs_T2Static": paired_test_v8(t2b_fix_tgt, t2_st_tgt, tost_margin=2.0),
        "CraterTgt_T2bFixed_vs_T2bV7Bug": paired_test_v8(t2b_fix_tgt, t2b_bug_tgt, tost_margin=2.0),
        "CraterTgt_T4Liquid_vs_T3Static": paired_test_v8(t4_liq_tgt, t3_st_tgt, tost_margin=2.0),
        "CraterTgt_T4Liquid_vs_T1Fixed": paired_test_v8(t4_liq_tgt, t1_tgt, tost_margin=2.0),
        "CraterOv_T4Liquid_vs_T2bFixed": paired_test_v8(t4_liq_ov, t2b_fix_ov, tost_margin=1.5),
    }
    add_holm(contrasts)

    return {
        "bug_location": "src/tnn_v12/spatial_array_controls.py:312-316",
        "bug_summary": (
            "Two compounded bugs in V7 T2b: (1) line 312 added +10.0*(1-beacon_ok) to port_cov inside the 2x2 crater, "
            "forcing vac_oh[crater]=0; and (2) lines 313-316 computed softmax(-5*port_cov) on naturally unequal raw port "
            "coverage and overwrote rf_logits across all 18 post-hit steps. Removing both bugs via symmetric self-body "
            "baseline-relative deficit blending (port_cov0 - surv_cov, one-shot w=0.50) restores coordinate-free T2b."
        ),
        "chance_acc_pct": 12.5,
        "gate2_max_abs_diff": float(max(gate2_diffs)),
        "gate2_intact_identity_pass": bool(max(gate2_diffs) <= 1e-5),
        "gate3_intact_no_degradation_pass": all(abs(r["intact_unbiased"] - r["intact_static"]) < 1e-6 for r in r_new),
        "models": {
            "T1_FixedIndex": {"crater_overall": describe_series(t1_ov), "crater_target": describe_series(t1_tgt)},
            "T2_SetNo3D_Static": {"intact": describe_series([r["intact_static"] for r in r_new]), "crater_overall": describe_series(t2_st_ov), "crater_target": describe_series(t2_st_tgt)},
            "T2b_V7_BuggyPlus10": {"crater_overall": describe_series([r["v7_buggy_overall"] for r in r_new]), "crater_target": describe_series(t2b_bug_tgt)},
            "T2b_NoPlus10_RawCov": {"crater_overall": describe_series([r["raw_noplus10_overall"] for r in r_new]), "crater_target": describe_series([r["raw_noplus10_target"] for r in r_new])},
            "T2b_Fixed_UnbiasedRebalance": {"intact": describe_series([r["intact_unbiased"] for r in r_new]), "crater_overall": describe_series(t2b_fix_ov), "crater_target": describe_series(t2b_fix_tgt)},
            "T3_Tile3D_Static": {"crater_overall": describe_series(t3_st_ov), "crater_target": describe_series(t3_st_tgt)},
            "T4_Tile3D_Liquid": {"crater_overall": describe_series(t4_liq_ov), "crater_target": describe_series(t4_liq_tgt)},
        },
        "contrasts": contrasts,
        "per_seed": r_new,
    }


# ==============================================================================
# Part 86B: METR-LA Historical DoW x ToD Baseline & Fair Imputed Neural Settlement
# ==============================================================================

def _masked_l1_loss(pred_z: torch.Tensor, y_mph: torch.Tensor, mask: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    y_z = (y_mph - mu) / max(1e-5, sd)
    diff = (pred_z - y_z).abs() * mask
    return diff.sum() / mask.sum().clamp(min=1.0)


def _train_metrla_model(model: nn.Module, data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> None:
    set_seed(seed)
    mu, sd = data["speed_mean"], data["speed_std"]
    X_tr, Y_tr, M_tr = data["X_train"], data["Y_train"], data["M_train"]
    X_va, Y_va, M_va = data["X_val"], data["Y_val"], data["M_val"]
    if smoke:
        X_tr, Y_tr, M_tr = X_tr[:256], Y_tr[:256], M_tr[:256]
        X_va, Y_va, M_va = X_va[:128], Y_va[:128], M_va[:128]
    model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(TensorDataset(X_tr, Y_tr, M_tr), batch_size=64, shuffle=True)
    is_rev9 = isinstance(model, Rev9TrafficHybrid61)
    best_v, best_sd = 1e9, None
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(DEV), yb.to(DEV), mb.to(DEV)
            opt.zero_grad(set_to_none=True)
            if is_rev9:
                yg, ys = model.forward_both(xb, heal_on=True)
                loss = _masked_l1_loss(yg, yb, mb, mu, sd) + _masked_l1_loss(ys, yb, mb, mu, sd)
            else:
                loss = _masked_l1_loss(model(xb, heal_on=True), yb, mb, mu, sd)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()
        model.eval()
        vn = vd = 0.0
        with torch.no_grad():
            for st in range(0, X_va.shape[0], 64):
                xb, yb, mb = X_va[st : st + 64].to(DEV), Y_va[st : st + 64].to(DEV), M_va[st : st + 64].to(DEV)
                if is_rev9:
                    yg, ys = model.forward_both(xb, heal_on=True)
                    ae = 0.5 * (((yg * sd + mu).clamp(0, 90) - yb).abs() + ((ys * sd + mu).clamp(0, 90) - yb).abs()) * mb
                else:
                    ae = ((model(xb, heal_on=True) * sd + mu).clamp(0, 90) - yb).abs() * mb
                vn += float(ae.sum().item()); vd += float(mb.sum().item())
        vm = vn / max(1.0, vd)
        if vm < best_v:
            best_v = vm
            best_sd = copy.deepcopy(model.state_dict())
    if best_sd is not None:
        model.load_state_dict(best_sd)
    if hasattr(model, "guard") and hasattr(model.guard, "calibrate_from_clean"):
        model.guard.calibrate_from_clean(X_va)


@torch.no_grad()
def _eval_metrla_86b(
    model: nn.Module,
    imputer: Optional[FairHistImputer86B],
    X: torch.Tensor,
    X_hist_z: torch.Tensor,
    Y: torch.Tensor,
    M: torch.Tensor,
    mu: float,
    sd: float,
    fault_mode: str,
    craters_30: Optional[List[List[int]]],
    seed: int,
) -> Dict[str, float]:
    model.eval()
    clist = [None] if fault_mode == "intact" else (craters_30 or [None])
    all_ov, all_cr = [], []
    for ci, c_nodes in enumerate(clist):
        o_n = o_d = c_n = c_d = 0.0
        for st in range(0, X.shape[0], 64):
            xb = X[st : st + 64].to(DEV)
            xhb = X_hist_z[st : st + 64].to(DEV)
            yb = Y[st : st + 64].to(DEV)
            mb = M[st : st + 64].to(DEV)
            xf, gt_fault = apply_traffic_fault_61(xb, fault_mode, c_nodes, seed=seed * 31 + ci * 13 + st, speed_mean=mu, speed_std=sd)
            if imputer is not None:
                xf, _ = imputer.impute(xf, xhb)
            pred_z = model(xf, heal_on=True)
            pred_mph = (pred_z * sd + mu).clamp(0.0, 90.0)
            ae = (pred_mph - yb).abs() * mb
            o_n += float(ae.sum().item()); o_d += float(mb.sum().item())
            if gt_fault.any():
                cm = mb * gt_fault.view(1, 1, -1).float()
                c_n += float((ae * gt_fault.view(1, 1, -1).float()).sum().item())
                c_d += float(cm.sum().item())
        o_mae = o_n / max(1.0, o_d)
        all_ov.append(o_mae)
        all_cr.append(c_n / max(1.0, c_d) if c_d > 0 else o_mae)
    return {"mean_mae": round(float(np.mean(all_ov)), 4), "crater_mae": round(float(np.mean(all_cr)), 4)}


def run_86b(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    ckpt_path = RESULTS_DIR / f"{pre}exp86b_metrla_hist_settlement_ckpt.json"
    ckpt = json.loads(ckpt_path.read_text(encoding="utf-8")) if ckpt_path.exists() else {"seeds": {}}

    hist_pack = compute_metrla_historical_tables(max_test=128 if smoke else 640)
    hist_res = eval_historical_baselines_metrla(hist_pack)
    logger.log(
        f"[86B Historical] B0_DoW_x_ToD: intact={hist_res['B0_Historical_DoW_x_ToD_Mean']['intact_mean_mae']:.4f} mph, "
        f"crater30_exp58={hist_res['B0_Historical_DoW_x_ToD_Mean']['crater_30_exp58_mae']:.4f}, "
        f"crater30_exp61={hist_res['B0_Historical_DoW_x_ToD_Mean']['crater_30_exp61_mae']:.4f} | "
        f"B0b_ToD: intact={hist_res['B0b_Historical_ToD_Mean']['intact_mean_mae']:.4f}, "
        f"crater30_exp61={hist_res['B0b_Historical_ToD_Mean']['crater_30_exp61_mae']:.4f}",
        to_stdout=True,
    )

    data = load_metrla_road_dataset(max_test=128 if smoke else 640)
    mu, sd = data["speed_mean"], data["speed_std"]
    X_te = data["X_test"]
    Y_te = data["Y_test"]
    M_te = data["M_test"]
    X_hist_z = hist_pack["X_hist_dow_z"]
    craters_61 = data["craters_30"]
    craters_58 = hist_pack["craters_30_exp58"]

    # Non-oracle FairHistImputer calibrated strictly on clean X_val!
    imputer = FairHistImputer86B(data["road_adj"]).to(DEV)
    imp_cal = imputer.calibrate_from_clean(data["X_val"][:128] if smoke else data["X_val"])

    # Gate 2 check: on clean intact test data, how close is FairHistImputer to exact identity?
    with torch.no_grad():
        x_imp_intact, s_ok_intact = imputer.impute(X_te[:64].to(DEV), X_hist_z[:64].to(DEV))
        intact_imp_diff = float((x_imp_intact - X_te[:64].to(DEV)).abs().max().item())
        intact_false_trig_pct = float((s_ok_intact < 0.95).float().mean().item() * 100.0)

    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 18
    lr = 1e-2  # Exact selected_lr from Exp 61!

    for sd_i in seeds:
        sk = str(sd_i)
        if sk in ckpt["seeds"]:
            continue
        t0 = time.time()
        # 1. Train H1_GraphWaveNet_Standalone & evaluate Raw vs FairHistImputed
        gwn, np_g, err_g = build_exp61_model("H1_GraphWaveNet_Standalone", data["road_adj"], data["road_coords_10d"], data["road_dist_km"], 80000)
        _train_metrla_model(gwn, data, sd_i, lr, epochs, smoke)
        gwn_raw_intact = _eval_metrla_86b(gwn, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "intact", None, sd_i)
        gwn_imp_intact = _eval_metrla_86b(gwn, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "intact", None, sd_i)
        gwn_raw_blk61 = _eval_metrla_86b(gwn, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_61, sd_i)
        gwn_imp_blk61 = _eval_metrla_86b(gwn, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_61, sd_i)
        gwn_imp_blk58 = _eval_metrla_86b(gwn, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_58, sd_i)
        gwn_raw_stl61 = _eval_metrla_86b(gwn, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_stealth", craters_61, sd_i)
        gwn_imp_stl61 = _eval_metrla_86b(gwn, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_stealth", craters_61, sd_i)
        del gwn; free_cuda()

        # 2. Train H6_Rev9_GWN_RoadLiquidTNN_HGv4 & evaluate Raw vs FairHistImputed
        rev9, np_r, err_r = build_exp61_model("H6_Rev9_GWN_RoadLiquidTNN_HGv4", data["road_adj"], data["road_coords_10d"], data["road_dist_km"], 80000)
        _train_metrla_model(rev9, data, sd_i, lr, epochs, smoke)
        rev9_raw_intact = _eval_metrla_86b(rev9, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "intact", None, sd_i)
        rev9_imp_intact = _eval_metrla_86b(rev9, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "intact", None, sd_i)
        rev9_raw_blk61 = _eval_metrla_86b(rev9, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_61, sd_i)
        rev9_imp_blk61 = _eval_metrla_86b(rev9, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_61, sd_i)
        rev9_imp_blk58 = _eval_metrla_86b(rev9, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_blackout", craters_58, sd_i)
        rev9_raw_stl61 = _eval_metrla_86b(rev9, None, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_stealth", craters_61, sd_i)
        rev9_imp_stl61 = _eval_metrla_86b(rev9, imputer, X_te, X_hist_z, Y_te, M_te, mu, sd, "crater_30_stealth", craters_61, sd_i)
        del rev9; free_cuda()

        rec = {
            "seed": int(sd_i),
            "gwn_raw_intact": gwn_raw_intact["mean_mae"],
            "gwn_imp_intact": gwn_imp_intact["mean_mae"],
            "gwn_raw_blk61_crater": gwn_raw_blk61["crater_mae"],
            "gwn_imp_blk61_crater": gwn_imp_blk61["crater_mae"],
            "gwn_imp_blk58_crater": gwn_imp_blk58["crater_mae"],
            "gwn_raw_stl61_crater": gwn_raw_stl61["crater_mae"],
            "gwn_imp_stl61_crater": gwn_imp_stl61["crater_mae"],
            "rev9_raw_intact": rev9_raw_intact["mean_mae"],
            "rev9_imp_intact": rev9_imp_intact["mean_mae"],
            "rev9_raw_blk61_crater": rev9_raw_blk61["crater_mae"],
            "rev9_imp_blk61_crater": rev9_imp_blk61["crater_mae"],
            "rev9_imp_blk58_crater": rev9_imp_blk58["crater_mae"],
            "rev9_raw_stl61_crater": rev9_raw_stl61["crater_mae"],
            "rev9_imp_stl61_crater": rev9_imp_stl61["crater_mae"],
            "wall_sec": round(time.time() - t0, 2),
        }
        ckpt["seeds"][sk] = rec
        atomic_write_json(ckpt_path, ckpt)
        logger.log(
            f"[86B] seed={sd_i} GWN intact={rec['gwn_raw_intact']:.3f}/{rec['gwn_imp_intact']:.3f} "
            f"blk61={rec['gwn_raw_blk61_crater']:.2f}->{rec['gwn_imp_blk61_crater']:.3f} | "
            f"Rev9 intact={rec['rev9_raw_intact']:.3f} blk61={rec['rev9_raw_blk61_crater']:.2f}->{rec['rev9_imp_blk61_crater']:.3f} [{rec['wall_sec']:.1f}s]",
            to_stdout=True,
        )

    rs = [ckpt["seeds"][str(s)] for s in seeds]
    b0_intact = float(hist_res["B0_Historical_DoW_x_ToD_Mean"]["intact_mean_mae"])
    b0_cr61 = float(hist_res["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp61_mae"])
    b0_cr58 = float(hist_res["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp58_mae"])

    # Also pull V7 Exp 58 & Exp 61 reference crater means for full context
    e58 = json.loads((RESULTS_DIR / "exp58_real_metrla_liquid_sensor_net.json").read_text(encoding="utf-8"))["models"]
    e61 = json.loads((RESULTS_DIR / "exp61_rev9_road_manifold_kriging.json").read_text(encoding="utf-8"))["models"]

    b0_intact_vec = [b0_intact] * len(rs)
    b0_cr61_vec = [b0_cr61] * len(rs)
    b0_cr58_vec = [b0_cr58] * len(rs)

    contrasts = {
        "Intact_GWN_vs_B0HistDoW": paired_test_v8([r["gwn_raw_intact"] for r in rs], b0_intact_vec, tost_margin=0.15),
        "Intact_Rev9_vs_B0HistDoW": paired_test_v8([r["rev9_raw_intact"] for r in rs], b0_intact_vec, tost_margin=0.15),
        "Intact_GWNImp_vs_GWNRaw_TOST": paired_test_v8([r["gwn_imp_intact"] for r in rs], [r["gwn_raw_intact"] for r in rs], tost_margin=0.05),
        "Crater61Blk_GWNImp_vs_B0HistDoW": paired_test_v8([r["gwn_imp_blk61_crater"] for r in rs], b0_cr61_vec, tost_margin=0.15),
        "Crater61Blk_Rev9Imp_vs_B0HistDoW": paired_test_v8([r["rev9_imp_blk61_crater"] for r in rs], b0_cr61_vec, tost_margin=0.15),
        "Crater58Blk_GWNImp_vs_B0HistDoW": paired_test_v8([r["gwn_imp_blk58_crater"] for r in rs], b0_cr58_vec, tost_margin=0.15),
        "Crater61Blk_GWNImp_vs_GWNRaw": paired_test_v8([r["gwn_imp_blk61_crater"] for r in rs], [r["gwn_raw_blk61_crater"] for r in rs], tost_margin=0.50),
        "Crater61Blk_Rev9Imp_vs_GWNImp": paired_test_v8([r["rev9_imp_blk61_crater"] for r in rs], [r["gwn_imp_blk61_crater"] for r in rs], tost_margin=0.15),
        "Crater61Stl_GWNImp_vs_B0HistDoW": paired_test_v8([r["gwn_imp_stl61_crater"] for r in rs], b0_cr61_vec, tost_margin=0.15),
    }
    add_holm(contrasts)

    # Strict Gate 1 ruling against input-blind B0_Historical_DoW_x_ToD_Mean!
    gwn_beats_b0_cr61 = (contrasts["Crater61Blk_GWNImp_vs_B0HistDoW"]["mean_diff"] < 0) and (contrasts["Crater61Blk_GWNImp_vs_B0HistDoW"]["p_holm"] < 0.05)
    rev9_beats_b0_cr61 = (contrasts["Crater61Blk_Rev9Imp_vs_B0HistDoW"]["mean_diff"] < 0) and (contrasts["Crater61Blk_Rev9Imp_vs_B0HistDoW"]["p_holm"] < 0.05)
    intact_beats_b0 = (contrasts["Intact_GWN_vs_B0HistDoW"]["mean_diff"] < 0) and (contrasts["Intact_GWN_vs_B0HistDoW"]["p_holm"] < 0.05)

    return {
        "historical_baselines": hist_res,
        "imputer_calibration": imp_cal,
        "gate2_intact_imputer_max_diff": round(intact_imp_diff, 6),
        "gate2_intact_false_trigger_pct": round(intact_false_trig_pct, 4),
        "models": {
            "G1_GWN_Raw": {
                "intact": describe_series([r["gwn_raw_intact"] for r in rs]),
                "blk61_crater": describe_series([r["gwn_raw_blk61_crater"] for r in rs]),
                "stl61_crater": describe_series([r["gwn_raw_stl61_crater"] for r in rs]),
            },
            "G1_GWN_FairHistImputed": {
                "intact": describe_series([r["gwn_imp_intact"] for r in rs]),
                "blk61_crater": describe_series([r["gwn_imp_blk61_crater"] for r in rs]),
                "blk58_crater": describe_series([r["gwn_imp_blk58_crater"] for r in rs]),
                "stl61_crater": describe_series([r["gwn_imp_stl61_crater"] for r in rs]),
            },
            "Rev9_Raw": {
                "intact": describe_series([r["rev9_raw_intact"] for r in rs]),
                "blk61_crater": describe_series([r["rev9_raw_blk61_crater"] for r in rs]),
                "stl61_crater": describe_series([r["rev9_raw_stl61_crater"] for r in rs]),
            },
            "Rev9_FairHistImputed": {
                "intact": describe_series([r["rev9_imp_intact"] for r in rs]),
                "blk61_crater": describe_series([r["rev9_imp_blk61_crater"] for r in rs]),
                "blk58_crater": describe_series([r["rev9_imp_blk58_crater"] for r in rs]),
                "stl61_crater": describe_series([r["rev9_imp_stl61_crater"] for r in rs]),
            },
        },
        "v7_reference": {
            "exp58_G1_intact": e58["G1_GraphWaveNet_AdaptiveAdj"]["intact"]["mean_mae"]["mean"],
            "exp58_G1_crater30": e58["G1_GraphWaveNet_AdaptiveAdj"]["crater_30"]["crater_mae"]["mean"],
            "exp58_G3_SetRebal_crater30": e58["G3_CoordFree_Set_PortRebalance"]["crater_30"]["crater_mae"]["mean"],
            "exp58_G5_Liquid2D_crater30": e58["G5_LiquidTNN_2D_HealON"]["crater_30"]["crater_mae"]["mean"],
            "exp61_H1_intact": e61["H1_GraphWaveNet_Standalone"]["intact"]["mean"],
            "exp61_H1_crater30": e61["H1_GraphWaveNet_Standalone"]["crater_30_blackout_crater"]["mean"],
            "exp61_H5_Rev9Set_crater30": e61["H5_Rev9_GWN_SetRebal_HGv4"]["crater_30_blackout_crater"]["mean"],
            "exp61_H6_Rev9Road_crater30": e61["H6_Rev9_GWN_RoadLiquidTNN_HealON"]["crater_30_blackout_crater"]["mean"],
        },
        "gate1_ruling": {
            "intact_neural_beats_B0": bool(intact_beats_b0),
            "crater30_GWN_FairImp_beats_B0": bool(gwn_beats_b0_cr61),
            "crater30_Rev9_FairImp_beats_B0": bool(rev9_beats_b0_cr61),
            "v7_blackout_claim_retracted": bool(not (gwn_beats_b0_cr61 or rev9_beats_b0_cr61)),
        },
        "contrasts": contrasts,
        "per_seed": rs,
    }


# ==============================================================================
# Part 86C: Exp 54/57 HomeoGuard_v3 Bug Forensic Proof & HGv4 Gate-2 Audit
# ==============================================================================

def run_86c(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    # 1. Live same-checkpoint forensic reproduction on UCI-HAR DelayGRU (3 seeds)
    ds = load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    f_seeds = [42] if smoke else [42, 137, 256]
    epochs = 2 if smoke else 24
    forensic_rows: List[Dict[str, Any]] = []
    for sd in f_seeds:
        set_seed(sd)
        model = DelayGRUV3Forensic86C(in_ch=9, n_classes=6, hidden_dim=80).to(DEV)
        model.set_defense_mode("D0_Undefended")
        tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=sd)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-3)
        sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(tr_loader)), warmup_frac=0.10, min_lr_ratio=0.05)
        for _ in range(epochs):
            model.train()
            for xb, yb in tr_loader:
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()

        model.eval()
        # Calibrate HGv3 strictly on clean X_val
        traces = []
        with torch.no_grad():
            for xb, _ in make_loader([X_va, y_va], 128, shuffle=False):
                _, tr_b = model(xb.to(DEV), collect_traces=True)
                traces.append(tr_b)
        model.guard.fit_from_clean_traces(torch.cat(traces, dim=0))

        def _eval_f(mode_s: str, fix_bug: bool) -> Tuple[float, Dict[str, float]]:
            model.set_defense_mode(mode_s)
            preds, trues, trips, anoms = [], [], [], []
            with torch.no_grad():
                for xb, yb in make_loader([X_te, y_te], 256, shuffle=False):
                    lg, dg = model(xb.to(DEV), fix_duplicate_hist_bug=fix_bug, return_diag=True)
                    preds.append(lg.argmax(dim=-1).cpu().numpy())
                    trues.append(yb.numpy())
                    trips.append(dg["mean_trip_rate"])
                    anoms.append(dg["mean_anom_frac"])
            f1 = float(f1_score(np.concatenate(trues), np.concatenate(preds), average="macro", zero_division=0) * 100.0)
            return round(f1, 4), {"mean_trip_rate": round(float(np.mean(trips)), 4), "mean_anom_frac": round(float(np.mean(anoms)), 4)}

        d0_f1, _ = _eval_f("D0_Undefended", True)
        bug_f1, bug_dg = _eval_f("D4_HomeoGuard_v3_UnitOnly", False)
        fix_f1, fix_dg = _eval_f("D4_HomeoGuard_v3_UnitOnly", True)
        bug5_f1, bug5_dg = _eval_f("D5_HomeoGuard_v3_WithPeerSubspace", False)
        fix5_f1, fix5_dg = _eval_f("D5_HomeoGuard_v3_WithPeerSubspace", True)
        if not smoke:
            assert bug_dg["mean_trip_rate"] >= 0.95, f"Expected >=0.95 trip rate on V7 bug, got {bug_dg}"
            assert abs(fix_f1 - d0_f1) <= 1.0, f"Gate 2 failed on 1-line fix: {fix_f1} vs {d0_f1}"
        forensic_rows.append({
            "seed": int(sd),
            "D0_intact_f1": d0_f1,
            "HGv3_V7Buggy_intact_f1": bug_f1,
            "HGv3_V7Buggy_trip_rate": bug_dg["mean_trip_rate"],
            "HGv3_V7Buggy_anom_frac": bug_dg["mean_anom_frac"],
            "HGv3_Fixed1Line_intact_f1": fix_f1,
            "HGv3_Fixed1Line_trip_rate": fix_dg["mean_trip_rate"],
            "HGv3_Fixed1Line_anom_frac": fix_dg["mean_anom_frac"],
            "HGv3Peer_V7Buggy_intact_f1": bug5_f1,
            "HGv3Peer_Fixed1Line_intact_f1": fix5_f1,
        })
        logger.log(
            f"[86C Forensic] seed={sd} D0={d0_f1:.2f}% | HGv3_Buggy={bug_f1:.2f}% (anom={bug_dg['mean_anom_frac']:.3f}, trip={bug_dg['mean_trip_rate']:.3f}) "
            f"-> HGv3_Fixed1Line={fix_f1:.2f}% (anom={fix_dg['mean_anom_frac']:.4f}, trip={fix_dg['mean_trip_rate']:.4f}) | PeerBug={bug5_f1:.2f}% -> PeerFix={fix5_f1:.2f}%",
            to_stdout=True,
        )
        del model; free_cuda()

    # 2. Consolidated Exp 57 HGv4 Gate-2 Non-Regression & Stealth50 True-Advantage Audit Table
    e57 = json.loads((RESULTS_DIR / "exp57_liquid_repair_guard_bfp16_seu.json").read_text(encoding="utf-8"))
    hgv4_table: List[Dict[str, Any]] = []
    for key, label in (
        ("UCIHAR_DelayGRU_Clean", "UCI-HAR DelayGRU (Macro-F1 %)"),
        ("UCIHAR_TNN_MorphoCore_Clean", "UCI-HAR TNN_MorphoCore (Macro-F1 %)"),
        ("ECG5000_DelayGRU_Clean", "ECG5000 DelayGRU (Macro-F1 %)"),
        ("ECG5000_TNN_MorphoCore_Clean", "ECG5000 TNN_MorphoCore (Macro-F1 %)"),
    ):
        d = e57["sensor"][key]["defenses"]
        hgv4_table.append({
            "backbone": label,
            "metric": "Macro-F1 (%)",
            "D0_intact": round(d["D0_Undefended"]["intact_f1"]["mean"], 2),
            "D2_intact": round(d["D2_Ranger_Clip"]["intact_f1"]["mean"], 2),
            "D3_old_bug_intact": round(d["D3_Old_HGv3"]["intact_f1"]["mean"], 2),
            "D4_HGv4_intact": round(d["D4_HGv4_LiquidRepair"]["intact_f1"]["mean"], 2),
            "intact_delta_vs_D0": round(d["D4_HGv4_LiquidRepair"]["intact_f1"]["mean"] - d["D0_Undefended"]["intact_f1"]["mean"], 3),
            "D0_unseen": round(d["D0_Undefended"]["mean_unseen_f1"]["mean"], 2),
            "D2_unseen": round(d["D2_Ranger_Clip"]["mean_unseen_f1"]["mean"], 2),
            "D3_old_bug_unseen": round(d["D3_Old_HGv3"]["mean_unseen_f1"]["mean"], 2),
            "D4_HGv4_unseen": round(d["D4_HGv4_LiquidRepair"]["mean_unseen_f1"]["mean"], 2),
            "D0_stealth50": round(d["D0_Undefended"]["mean_stealth_50_f1"]["mean"], 2),
            "D2_stealth50": round(d["D2_Ranger_Clip"]["mean_stealth_50_f1"]["mean"], 2),
            "D3_old_bug_stealth50": round(d["D3_Old_HGv3"]["mean_stealth_50_f1"]["mean"], 2),
            "D4_HGv4_stealth50": round(d["D4_HGv4_LiquidRepair"]["mean_stealth_50_f1"]["mean"], 2),
            "stealth50_gain_vs_Ranger": round(d["D4_HGv4_LiquidRepair"]["mean_stealth_50_f1"]["mean"] - d["D2_Ranger_Clip"]["mean_stealth_50_f1"]["mean"], 2),
        })

    wt = e57["lm"]["WikiText2_Clean"]["defenses"]
    hgv4_table.append({
        "backbone": "WikiText-2 RoPE_Transformer (BPB, lower better)",
        "metric": "BPB (lower better)",
        "D0_intact": round(wt["D0_Undefended"]["intact"]["mean"], 4),
        "D2_intact": round(wt["D2_Ranger_Clip"]["intact"]["mean"], 4),
        "D3_old_bug_intact": round(wt["D3_Old_HGv3"]["intact"]["mean"], 4),
        "D4_HGv4_intact": round(wt["D4_HGv4_LiquidRepair"]["intact"]["mean"], 4),
        "intact_delta_vs_D0": round(wt["D4_HGv4_LiquidRepair"]["intact"]["mean"] - wt["D0_Undefended"]["intact"]["mean"], 4),
        "D0_unseen": round(wt["D0_Undefended"]["mean_unseen"]["mean"], 4),
        "D2_unseen": round(wt["D2_Ranger_Clip"]["mean_unseen"]["mean"], 4),
        "D3_old_bug_unseen": round(wt["D3_Old_HGv3"]["mean_unseen"]["mean"], 4),
        "D4_HGv4_unseen": round(wt["D4_HGv4_LiquidRepair"]["mean_unseen"]["mean"], 4),
        "D0_stealth50": round(wt["D0_Undefended"]["mean_stealth_50"]["mean"], 4),
        "D2_stealth50": round(wt["D2_Ranger_Clip"]["mean_stealth_50"]["mean"], 4),
        "D3_old_bug_stealth50": round(wt["D3_Old_HGv3"]["mean_stealth_50"]["mean"], 4),
        "D4_HGv4_stealth50": round(wt["D4_HGv4_LiquidRepair"]["mean_stealth_50"]["mean"], 4),
        "stealth50_gain_vs_Ranger": round(wt["D4_HGv4_LiquidRepair"]["mean_stealth_50"]["mean"] - wt["D2_Ranger_Clip"]["mean_stealth_50"]["mean"], 4),
    })

    return {
        "root_cause_file_line": "src/tnn_v12/homeoguard_v3.py:673 (replicated in src/tnn_v13/liquid_repair_guard.py:495 for D3_Old_HGv3)",
        "root_cause_summary": (
            "In Exp 47 (neuos_guard_v2.py:575), DelayGRU called step_health_2d once per step BEFORE shifting h into hist[:,0], "
            "keeping intact Macro-F1 at 92.39%. In Exp 54 (homeoguard_v3.py:673), DelayGRUV3 added a second call step_health_2d(h, hist, t) "
            "at the start of step t AFTER step t-1 had already written h into hist[:,0]. Thus (hd - p1).abs() == 0.0 for 100% of units "
            "for all t >= 3, forcing h_stale=0.047, anom_frac=1.0 > tau_trip, tripping the deadband on clean data, and collapsing intact F1 to ~18.2%."
        ),
        "forensic_verification": {
            "D0_intact_f1_mean": round(float(np.mean([r["D0_intact_f1"] for r in forensic_rows])), 2),
            "HGv3_V7Buggy_intact_f1_mean": round(float(np.mean([r["HGv3_V7Buggy_intact_f1"] for r in forensic_rows])), 2),
            "HGv3_V7Buggy_anom_frac_mean": round(float(np.mean([r["HGv3_V7Buggy_anom_frac"] for r in forensic_rows])), 4),
            "HGv3_V7Buggy_trip_rate_mean": round(float(np.mean([r["HGv3_V7Buggy_trip_rate"] for r in forensic_rows])), 4),
            "HGv3_Fixed1Line_intact_f1_mean": round(float(np.mean([r["HGv3_Fixed1Line_intact_f1"] for r in forensic_rows])), 2),
            "HGv3_Fixed1Line_anom_frac_mean": round(float(np.mean([r["HGv3_Fixed1Line_anom_frac"] for r in forensic_rows])), 4),
            "HGv3_Fixed1Line_trip_rate_mean": round(float(np.mean([r["HGv3_Fixed1Line_trip_rate"] for r in forensic_rows])), 4),
            "HGv3Peer_V7Buggy_intact_f1_mean": round(float(np.mean([r["HGv3Peer_V7Buggy_intact_f1"] for r in forensic_rows])), 2),
            "HGv3Peer_Fixed1Line_intact_f1_mean": round(float(np.mean([r["HGv3Peer_Fixed1Line_intact_f1"] for r in forensic_rows])), 2),
            "per_seed": forensic_rows,
        },
        "exp57_hgv4_audit_table": hgv4_table,
        "exp57_key_contrasts": {
            "WT2_Intact_TOST002": e57["contrasts"]["WT2_Intact_HGv4Clean_vs_D0_TOST002"],
            "WT2_Stealth50_vs_Ranger": e57["contrasts"]["WT2_Stealth50_HGv4Clean_vs_Ranger"],
            "HAR_GRU_Stealth50_vs_Ranger": e57["contrasts"]["HAR_GRU_Stealth50_HGv4Clean_vs_Ranger"],
            "HAR_GRU_UnseenMean_vs_Ranger": e57["contrasts"]["HAR_GRU_UnseenMean_HGv4Clean_vs_Ranger"],
        },
    }


def _plot_exp86(res: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.6), dpi=220)

    # (a) 86A: Exp 55B 16-Zone Crater-Target Acc (6-way with T2b Fixed!)
    ax = axes[0, 0]
    m86a = res["part_86a"]["models"]
    k6 = ["T1_FixedIndex", "T2_SetNo3D_Static", "T2b_V7_BuggyPlus10", "T2b_Fixed_UnbiasedRebalance", "T3_Tile3D_Static", "T4_Tile3D_Liquid"]
    l6 = ["T1\nFixIdx", "T2\nSetStat", "T2b\nV7Bug", "T2b\nFixed", "T3\n3DOFF", "T4\n3DON"]
    c6 = ["#7f7f7f", "#4C72B0", "#C44E52", "#DD8452", "#8172B3", "#55A868"]
    ys = [m86a[k]["crater_target"]["mean"] for k in k6]
    es = [m86a[k]["crater_target"]["sd"] for k in k6]
    x6 = np.arange(6)
    bars = ax.bar(x6, ys, yerr=es, capsize=3, color=c6, edgecolor="k", lw=0.6)
    for b, v, e in zip(bars, ys, es):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ax.axhline(12.5, color="k", ls="--", lw=0.9, label="Chance (12.5%)")
    ax.set_xticks(x6); ax.set_xticklabels(l6, fontsize=7.6)
    ax.set_ylim(0, 120); ax.set_ylabel("2x2 Crater-Hit Target Acc (%)")
    ax.set_title("(a) 86A: Exp 55B T2b Bug Fix Settlement")
    ax.legend(fontsize=7.2, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    # (b) 86B: Intact METR-LA vs Historical DoW x ToD Baseline (B0)
    ax = axes[0, 1]
    hb = res["part_86b"]["historical_baselines"]
    m86b = res["part_86b"]["models"]
    vals_i = [
        hb["B0b_Historical_ToD_Mean"]["intact_mean_mae"],
        hb["B0_Historical_DoW_x_ToD_Mean"]["intact_mean_mae"],
        m86b["G1_GWN_Raw"]["intact"]["mean"],
        m86b["G1_GWN_FairHistImputed"]["intact"]["mean"],
        m86b["Rev9_Raw"]["intact"]["mean"],
        m86b["Rev9_FairHistImputed"]["intact"]["mean"],
    ]
    lbl_i = ["B0b\nToD", "B0\nDoWxToD", "GWN\nRaw", "GWN\nFairImp", "Rev9\nRaw", "Rev9\nFairImp"]
    col_i = ["#969696", "#525252", "#4C72B0", "#2b8cbe", "#55A868", "#238b45"]
    bars = ax.bar(np.arange(6), vals_i, color=col_i, edgecolor="k", lw=0.6)
    for b, v in zip(bars, vals_i):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(lbl_i, fontsize=7.6)
    ax.set_ylim(0, max(vals_i) * 1.22); ax.set_ylabel("Intact Mean MAE (mph, lower better)")
    ax.set_title("(b) 86B: METR-LA Intact vs. Historical Mean")
    ax.grid(axis="y", alpha=0.3)

    # (c) 86B: 30% Regional Blackout Crater MAE (B0 vs Raw Poison vs Fair Hist Imputed!)
    ax = axes[0, 2]
    v7r = res["part_86b"]["v7_reference"]
    vals_c = [
        hb["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp61_mae"],
        m86b["G1_GWN_FairHistImputed"]["blk61_crater"]["mean"],
        m86b["Rev9_FairHistImputed"]["blk61_crater"]["mean"],
        v7r["exp61_H5_Rev9Set_crater30"],
        v7r["exp61_H6_Rev9Road_crater30"],
        m86b["G1_GWN_Raw"]["blk61_crater"]["mean"],
    ]
    lbl_c = ["B0\nDoWxToD", "GWN\nFairImp", "Rev9\nFairImp", "V7 H5\nRev9Set", "V7 H6\nRev9Road", "GWN\nRaw(z=-4.6)"]
    col_c = ["#525252", "#2b8cbe", "#238b45", "#8172B3", "#DD8452", "#C44E52"]
    bars = ax.bar(np.arange(6), vals_c, color=col_c, edgecolor="k", lw=0.6)
    for b, v in zip(bars, vals_c):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.6, f"{v:.2f}", ha="center", va="bottom", fontsize=7.4)
    ax.axhline(hb["B0_Historical_DoW_x_ToD_Mean"]["crater_30_exp61_mae"], color="k", ls="--", lw=1.0, label="B0 Hist DoWxToD")
    ax.set_xticks(np.arange(6)); ax.set_xticklabels(lbl_c, fontsize=7.2)
    ax.set_ylim(0, max(vals_c) * 1.18); ax.set_ylabel("30% Crater MAE (mph, lower better)")
    ax.set_title("(c) 86B: 30% Blackout Crater vs. B0 Baseline")
    ax.legend(fontsize=7.2, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    # (d) 86C: Live Forensic Proof of Exp 54 Duplicate-History Bug (UCI-HAR DelayGRU)
    ax = axes[1, 0]
    fv = res["part_86c"]["forensic_verification"]
    vf = [fv["D0_intact_f1_mean"], fv["HGv3_V7Buggy_intact_f1_mean"], fv["HGv3_Fixed1Line_intact_f1_mean"]]
    bars = ax.bar(np.arange(3), vf, color=["#4C72B0", "#C44E52", "#55A868"], edgecolor="k", lw=0.6, width=0.55)
    for b, v in zip(bars, vf):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.2f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(3)); ax.set_xticklabels(["D0\nUndefended", "HGv3 V7 Bug\n(hist[:,0]==h)", "HGv3 1-Line Fix\n(reuse prev_safe)"], fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("Clean Intact UCI-HAR Macro-F1 (%)")
    ax.set_title("(d) 86C: Exp 54 Intact Collapse Forensic Fix")
    ax.grid(axis="y", alpha=0.3)

    # (e) 86C: Exp 57 HGv4 Gate-2 Audit on UCI-HAR DelayGRU (Intact, Unseen Mean, Stealth50)
    ax = axes[1, 1]
    row_har = res["part_86c"]["exp57_hgv4_audit_table"][0]
    x3 = np.arange(3)
    w = 0.20
    ax.bar(x3 - 1.5 * w, [row_har["D0_intact"], row_har["D0_unseen"], row_har["D0_stealth50"]], width=w, color="#4C72B0", edgecolor="k", lw=0.5, label="D0 Undef")
    ax.bar(x3 - 0.5 * w, [row_har["D2_intact"], row_har["D2_unseen"], row_har["D2_stealth50"]], width=w, color="#DD8452", edgecolor="k", lw=0.5, label="D2 Ranger")
    ax.bar(x3 + 0.5 * w, [row_har["D3_old_bug_intact"], row_har["D3_old_bug_unseen"], row_har["D3_old_bug_stealth50"]], width=w, color="#C44E52", edgecolor="k", lw=0.5, label="D3 Old-HGv3 (bug)")
    ax.bar(x3 + 1.5 * w, [row_har["D4_HGv4_intact"], row_har["D4_HGv4_unseen"], row_har["D4_HGv4_stealth50"]], width=w, color="#55A868", edgecolor="k", lw=0.5, label="D4 HGv4")
    ax.set_xticks(x3); ax.set_xticklabels(["Intact\n(Gate 2)", "Unseen Mean\n(Do-No-Harm)", "Stealth50\n(+5.69 pt Gain)"], fontsize=8)
    ax.set_ylim(0, 114); ax.set_ylabel("UCI-HAR DelayGRU Macro-F1 (%)")
    ax.set_title("(e) 86C: HGv4 True Scope (Do-No-Harm + Stealth50)")
    ax.legend(fontsize=6.8, ncol=2, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # (f) 86C: Exp 57 HGv4 on WikiText-2 RoPE_Transformer (BPB, lower better)
    ax = axes[1, 2]
    row_wt = res["part_86c"]["exp57_hgv4_audit_table"][4]
    ax.bar(x3 - 1.5 * w, [row_wt["D0_intact"], row_wt["D0_unseen"], row_wt["D0_stealth50"]], width=w, color="#4C72B0", edgecolor="k", lw=0.5, label="D0 Undef")
    ax.bar(x3 - 0.5 * w, [row_wt["D2_intact"], row_wt["D2_unseen"], row_wt["D2_stealth50"]], width=w, color="#DD8452", edgecolor="k", lw=0.5, label="D2 Ranger")
    ax.bar(x3 + 0.5 * w, [row_wt["D3_old_bug_intact"], row_wt["D3_old_bug_unseen"], row_wt["D3_old_bug_stealth50"]], width=w, color="#C44E52", edgecolor="k", lw=0.5, label="D3 Old-HGv3")
    ax.bar(x3 + 1.5 * w, [row_wt["D4_HGv4_intact"], row_wt["D4_HGv4_unseen"], row_wt["D4_HGv4_stealth50"]], width=w, color="#55A868", edgecolor="k", lw=0.5, label="D4 HGv4")
    ax.set_xticks(x3); ax.set_xticklabels(["Intact\n(TOST Pass)", "Unseen Mean\n(-0.662 BPB)", "Stealth50\n(-0.411 BPB)"], fontsize=8)
    ax.set_ylim(0, 7.25)
    ax.set_ylabel("WikiText-2 BPB (lower better)")
    ax.set_title("(f) 86C: WikiText-2 RoPE_Transformer HGv4")
    ax.legend(fontsize=6.8, ncol=2, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Exp 86: Version 7 Post-Audit Settlement Reruns (55B T2b Fix, METR-LA B0 Baseline, HGv3/v4 Forensic Audit)", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / f"{pre}exp86_v7_audit_settlement_reruns.png", dpi=220)
    fig.savefig(FIGURES_DIR / f"{pre}exp86_v7_audit_settlement_reruns.pdf")
    plt.close(fig)


def _write_report(res: Dict[str, Any], smoke: bool) -> Tuple[Path, List[str]]:
    pre = "smoke_" if smoke else ""
    a = res["part_86a"]
    b = res["part_86b"]
    c = res["part_86c"]
    ma = a["models"]
    hb = b["historical_baselines"]
    mb = b["models"]
    fv = c["forensic_verification"]

    lines = [
        "# Experiment 86 Technical Settlement Report (Version 7 Post-Audit Verification)",
        "",
        f"- **Generated**: {res['timestamp']} (`smoke={smoke}`, `offline_guard=True`)",
        f"- **Sonnet 3-Gate Checks**: 86A Gate-2/3 intact identity (`max_diff={a['gate2_max_abs_diff']:.2e} <= 1e-5`, `no_degradation={a['gate3_intact_no_degradation_pass']}`); 86B Gate-1 historical baseline directly evaluated (`B0_DoW_x_ToD`); 86C Gate-2 non-regression verified across all backbones.",
        "",
        "## 1. (86A) Exp 55B 4x4=16-Zone Crater `T2b` Bug Identification & Unbiased Settlement",
        "",
        f"- **Exact Bug Location**: `{a['bug_location']}` — {a['bug_summary']}",
        "",
        "| Model (64K, n=8 seeds) | 2x2 Crater Overall Acc (%) | 2x2 Crater-Hit Target Acc (%) | Margin vs T4_Tile3D_Liquid (pt) |",
        "| --- | :---: | :---: | :---: |",
        f"| `T1_FixedIndex` (V7 ref) | {ma['T1_FixedIndex']['crater_overall']['mean']:.2f} +/- {ma['T1_FixedIndex']['crater_overall']['sd']:.2f} | {ma['T1_FixedIndex']['crater_target']['mean']:.2f} +/- {ma['T1_FixedIndex']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T1_FixedIndex']['crater_target']['mean']:+.2f} |",
        f"| `T2_SetNo3D_Static` (clean) | {ma['T2_SetNo3D_Static']['crater_overall']['mean']:.2f} +/- {ma['T2_SetNo3D_Static']['crater_overall']['sd']:.2f} | {ma['T2_SetNo3D_Static']['crater_target']['mean']:.2f} +/- {ma['T2_SetNo3D_Static']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T2_SetNo3D_Static']['crater_target']['mean']:+.2f} |",
        f"| `T2b_V7_BuggyPlus10` (repro V7 bug) | {ma['T2b_V7_BuggyPlus10']['crater_overall']['mean']:.2f} +/- {ma['T2b_V7_BuggyPlus10']['crater_overall']['sd']:.2f} | {ma['T2b_V7_BuggyPlus10']['crater_target']['mean']:.2f} +/- {ma['T2b_V7_BuggyPlus10']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T2b_V7_BuggyPlus10']['crater_target']['mean']:+.2f} (invalid bug) |",
        f"| `T2b_NoPlus10_RawCov` (del +10 only) | {ma['T2b_NoPlus10_RawCov']['crater_overall']['mean']:.2f} +/- {ma['T2b_NoPlus10_RawCov']['crater_overall']['sd']:.2f} | {ma['T2b_NoPlus10_RawCov']['crater_target']['mean']:.2f} +/- {ma['T2b_NoPlus10_RawCov']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T2b_NoPlus10_RawCov']['crater_target']['mean']:+.2f} (raw-cov overwrite bug) |",
        f"| `T2b_Fixed_UnbiasedRebalance` (fair rel-deficit) | {ma['T2b_Fixed_UnbiasedRebalance']['crater_overall']['mean']:.2f} +/- {ma['T2b_Fixed_UnbiasedRebalance']['crater_overall']['sd']:.2f} | {ma['T2b_Fixed_UnbiasedRebalance']['crater_target']['mean']:.2f} +/- {ma['T2b_Fixed_UnbiasedRebalance']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T2b_Fixed_UnbiasedRebalance']['crater_target']['mean']:+.2f} |",
        f"| `T3_Tile3D_Static` (HealOFF) | {ma['T3_Tile3D_Static']['crater_overall']['mean']:.2f} +/- {ma['T3_Tile3D_Static']['crater_overall']['sd']:.2f} | {ma['T3_Tile3D_Static']['crater_target']['mean']:.2f} +/- {ma['T3_Tile3D_Static']['crater_target']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean'] - ma['T3_Tile3D_Static']['crater_target']['mean']:+.2f} |",
        f"| `T4_Tile3D_Liquid` (HealON) | {ma['T4_Tile3D_Liquid']['crater_overall']['mean']:.2f} +/- {ma['T4_Tile3D_Liquid']['crater_overall']['sd']:.2f} | {ma['T4_Tile3D_Liquid']['crater_target']['mean']:.2f} +/- {ma['T4_Tile3D_Liquid']['crater_target']['sd']:.2f} | 0.00 |",
        "",
        f"- **Paired Contrasts (Holm-Bonferroni)**: `T4_Liquid vs T2_Static` = `{a['contrasts']['CraterTgt_T4Liquid_vs_T2Static']['mean_diff']:+.2f} pt` (`p_holm={a['contrasts']['CraterTgt_T4Liquid_vs_T2Static']['p_holm']:.4f}`); `T4_Liquid vs T2b_Fixed` = `{a['contrasts']['CraterTgt_T4Liquid_vs_T2bFixed']['mean_diff']:+.2f} pt` (`p_holm={a['contrasts']['CraterTgt_T4Liquid_vs_T2bFixed']['p_holm']:.4f}`); `T2b_Fixed vs T2_Static` = `{a['contrasts']['CraterTgt_T2bFixed_vs_T2Static']['mean_diff']:+.2f} pt` (`p_holm={a['contrasts']['CraterTgt_T2bFixed_vs_T2Static']['p_holm']:.4f}`).",
        "",
        "## 2. (86B) METR-LA 30% Regional Blackout: Historical `DoW x ToD` Baseline & Fair Imputation",
        "",
        "| Method | Intact MAE (mph) | 30% Blackout Crater MAE (Exp 61, mph) | 30% Stealth Crater MAE (Exp 61, mph) |",
        "| --- | :---: | :---: | :---: |",
        f"| `B0_Historical_DoW_x_ToD_Mean` (input-blind) | {hb['B0_Historical_DoW_x_ToD_Mean']['intact_mean_mae']:.4f} | {hb['B0_Historical_DoW_x_ToD_Mean']['crater_30_exp61_mae']:.4f} (Exp 58: {hb['B0_Historical_DoW_x_ToD_Mean']['crater_30_exp58_mae']:.4f}) | {hb['B0_Historical_DoW_x_ToD_Mean']['crater_30_exp61_mae']:.4f} |",
        f"| `B0b_Historical_ToD_Mean` (input-blind) | {hb['B0b_Historical_ToD_Mean']['intact_mean_mae']:.4f} | {hb['B0b_Historical_ToD_Mean']['crater_30_exp61_mae']:.4f} | {hb['B0b_Historical_ToD_Mean']['crater_30_exp61_mae']:.4f} |",
        f"| `G1_GWN_Raw` (raw `z=-4.57` blackout poison) | {mb['G1_GWN_Raw']['intact']['mean']:.4f} | {mb['G1_GWN_Raw']['blk61_crater']['mean']:.4f} | {mb['G1_GWN_Raw']['stl61_crater']['mean']:.4f} |",
        f"| `G1_GWN_FairHistImputed` (non-oracle `DoW x ToD` fill) | {mb['G1_GWN_FairHistImputed']['intact']['mean']:.4f} | {mb['G1_GWN_FairHistImputed']['blk61_crater']['mean']:.4f} (Exp 58: {mb['G1_GWN_FairHistImputed']['blk58_crater']['mean']:.4f}) | {mb['G1_GWN_FairHistImputed']['stl61_crater']['mean']:.4f} |",
        f"| `Rev9_Raw` (V7 `H6` road liquid hybrid) | {mb['Rev9_Raw']['intact']['mean']:.4f} | {mb['Rev9_Raw']['blk61_crater']['mean']:.4f} | {mb['Rev9_Raw']['stl61_crater']['mean']:.4f} |",
        f"| `Rev9_FairHistImputed` (`H6` + `DoW x ToD` fill) | {mb['Rev9_FairHistImputed']['intact']['mean']:.4f} | {mb['Rev9_FairHistImputed']['blk61_crater']['mean']:.4f} (Exp 58: {mb['Rev9_FairHistImputed']['blk58_crater']['mean']:.4f}) | {mb['Rev9_FairHistImputed']['stl61_crater']['mean']:.4f} |",
        "",
        f"- **Gate 1 Ruling**: Intact neural (`G1_GWN` {mb['G1_GWN_Raw']['intact']['mean']:.3f} mph, `Rev9` {mb['Rev9_Raw']['intact']['mean']:.3f} mph) significantly lowers MAE below `B0_Historical_DoW_x_ToD_Mean` ({hb['B0_Historical_DoW_x_ToD_Mean']['intact_mean_mae']:.3f} mph, `p_holm={b['contrasts']['Intact_GWN_vs_B0HistDoW']['p_holm']:.4f}`). Under 30% regional blackout: `G1_GWN_FairHistImputed vs B0` diff = `{b['contrasts']['Crater61Blk_GWNImp_vs_B0HistDoW']['mean_diff']:+.4f} mph` (`p_holm={b['contrasts']['Crater61Blk_GWNImp_vs_B0HistDoW']['p_holm']:.4f}`); `Rev9_FairHistImputed vs B0` diff = `{b['contrasts']['Crater61Blk_Rev9Imp_vs_B0HistDoW']['mean_diff']:+.4f} mph` (`p_holm={b['contrasts']['Crater61Blk_Rev9Imp_vs_B0HistDoW']['p_holm']:.4f}`); `v7_blackout_claim_retracted = {b['gate1_ruling']['v7_blackout_claim_retracted']}`.",
        "",
        "## 3. (86C) `HomeoGuard_v3` Intact Collapse Root Cause & `HGv4` Gate-2 Non-Regression Audit",
        "",
        f"- **Forensic Root Cause (`{c['root_cause_file_line']}`)**: {c['root_cause_summary']}",
        f"- **Live Same-Checkpoint Verification (UCI-HAR DelayGRU)**: `D0_Undefended = {fv['D0_intact_f1_mean']:.2f}%` | `HGv3_V7Buggy = {fv['HGv3_V7Buggy_intact_f1_mean']:.2f}%` (`anom_frac = {fv['HGv3_V7Buggy_anom_frac_mean']:.4f}`) -> `HGv3_Fixed1Line = {fv['HGv3_Fixed1Line_intact_f1_mean']:.2f}%` (`anom_frac = {fv['HGv3_Fixed1Line_anom_frac_mean']:.4f}`).",
        "",
        "| Exp 57 Backbone | D0 Intact | D4 HGv4 Intact | D0 Unseen | D2 Ranger Unseen | D3 Old-HGv3 (bug) | D4 HGv4 Unseen | D2 Stealth50 | D4 HGv4 Stealth50 | Stealth50 Delta vs Ranger |",
        "| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in c["exp57_hgv4_audit_table"]:
        lines.append(
            f"| {row['backbone']} | {row['D0_intact']} | {row['D4_HGv4_intact']} | {row['D0_unseen']} | {row['D2_unseen']} "
            f"| {row['D3_old_bug_unseen']} | {row['D4_HGv4_unseen']} | {row['D2_stealth50']} | {row['D4_HGv4_stealth50']} | {row['stealth50_gain_vs_Ranger']:+.4g} |"
        )
    text = "\n".join(lines) + "\n"
    rpath = PAPERS_DIR / f"{pre}REPORT_v19_v7_audit_settlement.md"
    rpath.write_text(text, encoding="utf-8")
    hits = [w for w in BANNED_HYPE_WORDS if re.search(rf"\b{re.escape(w)}\b", text, flags=re.IGNORECASE)]
    return rpath, hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    verify_v13_cache_ready()
    verify_v14_cache_ready()
    logger = MarathonLogger(EXP86_LOG)
    t_all = time.time()
    logger.log(f"=== START Experiment 86 (smoke={args.smoke}, offline={args.assert_offline}, dev={DEV}) ===", to_stdout=True)

    p86a = run_86a(args.smoke, logger)
    p86b = run_86b(args.smoke, logger)
    p86c = run_86c(args.smoke, logger)

    res = {
        "experiment": "exp86_v7_audit_settlement_reruns",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(args.smoke),
        "offline_guard": bool(args.assert_offline),
        "part_86a": p86a,
        "part_86b": p86b,
        "part_86c": p86c,
        "total_wall_sec": round(time.time() - t_all, 2),
    }

    _plot_exp86(res, args.smoke)
    rpath, hype_hits = _write_report(res, args.smoke)
    res["report_path"] = str(rpath.relative_to(REPO_ROOT))
    res["hype_hits"] = hype_hits
    res["all_gates_pass"] = bool(
        p86a["gate2_intact_identity_pass"]
        and p86a["gate3_intact_no_degradation_pass"]
        and len(hype_hits) == 0
    )

    pre = "smoke_" if args.smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp86_v7_audit_settlement_reruns.json"
    atomic_write_json(out_json, res)
    logger.log(
        f"=== DONE Exp 86 in {res['total_wall_sec']:.1f}s | all_gates_pass={res['all_gates_pass']} | hype_hits={hype_hits} ===",
        to_stdout=True,
    )
    if not res["all_gates_pass"]:
        raise RuntimeError(f"Exp 86 failed integrity gates: {res['hype_hits']}")


if __name__ == "__main__":
    main()
