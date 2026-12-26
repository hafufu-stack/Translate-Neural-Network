"""
Experiment 62 (Part XIV / TNN-XIV):
T-1000 Zero-Shot Cross-Body Transplantation (ZERO Retraining, ZERO Fine-Tuning, ~64K +/- 1.0%, n=8):
  - (62A) High-SNR 64ch 3D Scalp EEG (Eyes-Open vs Eyes-Closed, intact >= 85-95%) ->
          Zero-Shot Transplant onto 19ch Clinical 10-20, 8ch Commercial Wearable BCI, and
          16ch Unseen Intermediate Coordinates + 15-deg Rigid Tilt + Shuffled Channel Order!
  - (62B) Cross-Region & Cross-City Traffic Zero-Shot Transplantation:
          (1) METR-LA West (103 sensors) -> METR-LA East (104 sensors)
          (2) METR-LA (207 sensors, LA Dist 7) -> PeMS08 (170 sensors, San Bernardino Dist 8)
"""
import argparse
import copy
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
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
from src.tnn_v14.rev9_road_manifold import verify_v14_cache_ready
from src.tnn_v14.zeroshot_transplantation import (
    MODELS_62A_EVAL,
    MODELS_62A_TRAIN,
    MODELS_62B_EVAL,
    MODELS_62B_TRAIN,
    build_exp62a_model,
    build_exp62b_model,
    load_cross_city_traffic_62b,
    load_highsnr_eeg_62a,
)

EXP62_LOG = RESULTS_DIR / "exp62_zeroshot_crossbody_transplantation.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_62 = 64000
LRS_62 = [1e-3, 3e-3, 1e-2]


def _macro_f1_bin(preds: np.ndarray, targets: np.ndarray) -> float:
    f1s = []
    for c in (0, 1):
        tp = int(((preds == c) & (targets == c)).sum())
        fp = int(((preds == c) & (targets != c)).sum())
        fn = int(((preds != c) & (targets == c)).sum())
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return float(np.mean(f1s) * 100.0)


def _pad_to_64(x_sub: torch.Tensor, slot_indices: np.ndarray) -> torch.Tensor:
    B, T, _, Fdim = x_sub.shape
    out = x_sub.new_zeros((B, T, 64, Fdim))
    idx = torch.tensor(slot_indices, device=x_sub.device, dtype=torch.long)
    out[:, :, idx, :] = x_sub
    return out


def _train_62a_seed(variant: str, data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    set_seed(seed)
    X_tr, y_tr = data["X_train"], data["y_train"]
    X_va, y_va = data["X_val"], data["y_val"]
    X_te, y_te = data["X_test"], data["y_test"]
    coords_64 = data["coords_64"].to(DEVICE)

    model, n_p, err = build_exp62a_model(variant, data["adj_64"], data["coords_64"], TARGET_PARAMS_62)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=32, shuffle=True)

    best_va, best_sd = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            lg = model(xb, coords=coords_64, morph_on=True)
            loss = F.cross_entropy(lg, yb, label_smoothing=0.05)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()
        model.eval()
        with torch.no_grad():
            vp = model(X_va.to(DEVICE), coords=coords_64, morph_on=True).argmax(dim=-1).cpu().numpy()
            vf1 = _macro_f1_bin(vp, y_va.numpy())
        if vf1 > best_va:
            best_va = vf1
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    is_fixed = variant in ("X1_FixedChannel_3DGNN", "X2_FixedChannel_Transformer")
    idx19, idx8 = data["idx_19ch"], data["idx_8ch"]
    sh19, sh8 = data["shuf_19"], data["shuf_8"]
    # Prepare 4 zero-shot test arrays (for 19ch/8ch, shuffled channel order strips slot ordering on variable models;
    # fixed models receive known channel IDs for 19ch/8ch to be generous, and arbitrary 0..15 slots for unseen 16ch!)
    x64 = X_te.to(DEVICE)
    c64 = coords_64

    x19_var = X_te[:, :, idx19[sh19], :].to(DEVICE)
    c19_var = coords_64[idx19[sh19]]
    x19_fix = _pad_to_64(X_te[:, :, idx19, :].to(DEVICE), idx19)

    x8_var = X_te[:, :, idx8[sh8], :].to(DEVICE)
    c8_var = coords_64[idx8[sh8]]
    x8_fix = _pad_to_64(X_te[:, :, idx8, :].to(DEVICE), idx8)

    x16_un = data["X_unseen_test"].to(DEVICE)
    c16_un = data["unseen_rot15_shuf_coords"].to(DEVICE)
    x16_fix = _pad_to_64(x16_un, np.arange(16, dtype=np.int64))

    y_np = y_te.numpy()
    modes = [("Static", False), ("MorphON", True)] if variant == "X4_Liquid3D_Field_Base" else [("Default", False)]
    out_modes: Dict[str, Any] = {}
    with torch.no_grad():
        for tag, m_on in modes:
            def _sc(x_in, c_in):
                pr = model(x_in, coords=c_in, morph_on=m_on).argmax(dim=-1).cpu().numpy()
                return {
                    "acc": round(float((pr == y_np).mean() * 100.0), 4),
                    "f1": round(_macro_f1_bin(pr, y_np), 4),
                }
            out_modes[tag] = {
                "arr_64ch": _sc(x64, c64),
                "arr_19ch": _sc(x19_fix if is_fixed else x19_var, c64 if is_fixed else c19_var),
                "arr_8ch": _sc(x8_fix if is_fixed else x8_var, c64 if is_fixed else c8_var),
                "arr_16ch_unseen_rot15": _sc(x16_fix if is_fixed else x16_un, c64 if is_fixed else c16_un),
            }
    del model; free_cuda()
    return {"val_f1": round(best_va, 4), "modes": out_modes, "params": n_p, "param_err_pct": round(err, 4)}


def _masked_l1(pz: torch.Tensor, y_mph: torch.Tensor, m: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    yz = (y_mph - mu) / max(1e-5, sd)
    return ((pz - yz).abs() * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def _eval_62b_mae(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, M: torch.Tensor, coords: torch.Tensor, adj: torch.Tensor, mu: float, sd: float, morph_on: bool) -> float:
    model.eval()
    c_d, a_d = coords.to(DEVICE), adj.to(DEVICE)
    num = den = 0.0
    for st in range(0, X.shape[0], 64):
        xb = X[st : st + 64].to(DEVICE)
        yb = Y[st : st + 64].to(DEVICE)
        mb = M[st : st + 64].to(DEVICE)
        pmph = (model(xb, c_d, a_d, morph_on=morph_on) * sd + mu).clamp(0.0, 90.0)
        num += float(((pmph - yb).abs() * mb).sum().item())
        den += float(mb.sum().item())
    return round(num / max(1.0, den), 4)


def _train_62b_seed(variant: str, task_data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    set_seed(seed)
    X_tr, Y_tr, M_tr = task_data["X_train"], task_data["Y_train"], task_data["M_train"]
    X_va, Y_va, M_va = task_data["X_val"], task_data["Y_val"], task_data["M_val"]
    if smoke:
        X_tr, Y_tr, M_tr = X_tr[:192], Y_tr[:192], M_tr[:192]
        X_va, Y_va, M_va = X_va[:96], Y_va[:96], M_va[:96]
    src_c, src_a = task_data["src_coords"].to(DEVICE), task_data["src_adj"].to(DEVICE)
    mu_s, sd_s = task_data["src_mean"], task_data["src_std"]

    model, n_p, err = build_exp62b_model(variant, task_data["src_adj"], task_data["src_coords"], TARGET_PARAMS_62)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(TensorDataset(X_tr, Y_tr, M_tr), batch_size=64, shuffle=True)

    best_va, best_sd = 1e9, None
    for _ in range(epochs):
        model.train()
        for xb, yb, mb in loader:
            xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            loss = _masked_l1(model(xb, src_c, src_a, morph_on=True), yb, mb, mu_s, sd_s)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()
        v = _eval_62b_mae(model, X_va, Y_va, M_va, src_c, src_a, mu_s, sd_s, True)
        if v < best_va:
            best_va = v
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)

    Xs_te, Ys_te, Ms_te = task_data["X_src_test"][: (96 if smoke else 480)], task_data["Y_src_test"][: (96 if smoke else 480)], task_data["M_src_test"][: (96 if smoke else 480)]
    Xt_te, Yt_te, Mt_te = task_data["X_tgt_test"][: (96 if smoke else 480)], task_data["Y_tgt_test"][: (96 if smoke else 480)], task_data["M_tgt_test"][: (96 if smoke else 480)]
    modes = [("Static", False), ("MorphON", True)] if variant == "T3_LiquidField_Base" else [("Default", False)]
    out_modes: Dict[str, Any] = {}
    for tag, m_on in modes:
        out_modes[tag] = {
            "src_mae": _eval_62b_mae(model, Xs_te, Ys_te, Ms_te, task_data["src_coords"], task_data["src_adj"], mu_s, sd_s, m_on),
            "tgt_zeroshot_mae": _eval_62b_mae(model, Xt_te, Yt_te, Mt_te, task_data["tgt_coords"], task_data["tgt_adj"], task_data["tgt_mean"], task_data["tgt_std"], m_on),
        }
    del model; free_cuda()
    return {"val_mae": round(best_va, 4), "modes": out_modes, "params": n_p, "param_err_pct": round(err, 4)}


def run_worker_job(job_key: str, smoke: bool, logger: MarathonLogger) -> None:
    pre = "smoke_" if smoke else ""
    parts = job_key.split(":")
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    vseeds = VAL_SEEDS_3[:1] if smoke else VAL_SEEDS_3
    lrs = [3e-3] if smoke else LRS_62

    if parts[0] == "EEG":
        variant = parts[1]
        data = load_highsnr_eeg_62a()
        m0, n_p, err = build_exp62a_model(variant, data["adj_64"], data["coords_64"], TARGET_PARAMS_62)
        del m0
        epochs = 2 if smoke else 36

        def _vfn(lr: float, vs: int) -> float:
            r = _train_62a_seed(variant, data, vs, lr, 2 if smoke else 16, smoke)
            return float(r["val_f1"])

        run_resumable_seeds(
            ckpt_path=RESULTS_DIR / f"{pre}exp62_EEG_{variant}.json",
            meta={"sub": "62A_EEG", "variant": variant, "params": n_p, "param_err_pct": round(err, 4)},
            seeds=seeds,
            val_select_fn=lambda: select_best_lr_inner(lrs, vseeds, _vfn, higher_is_better=True),
            run_one_seed_fn=lambda sd, vs: _train_62a_seed(variant, data, sd, float(vs["selected_lr"]), epochs, smoke),
            logger=logger,
            label=f"Exp62A/{variant}",
        )
    elif parts[0] == "TRAFFIC":
        tname, variant = parts[1], parts[2]
        td = load_cross_city_traffic_62b()[tname]
        m0, n_p, err = build_exp62b_model(variant, td["src_adj"], td["src_coords"], TARGET_PARAMS_62)
        del m0
        epochs = 2 if smoke else 16

        def _vfn(lr: float, vs: int) -> float:
            r = _train_62b_seed(variant, td, vs, lr, 2 if smoke else 7, True if smoke else False)
            return -float(r["val_mae"])

        run_resumable_seeds(
            ckpt_path=RESULTS_DIR / f"{pre}exp62_TRAFFIC_{tname}_{variant}.json",
            meta={"sub": f"62B_{tname}", "variant": variant, "params": n_p, "param_err_pct": round(err, 4)},
            seeds=seeds,
            val_select_fn=lambda: select_best_lr_inner(lrs, vseeds, _vfn, higher_is_better=True),
            run_one_seed_fn=lambda sd, vs: _train_62b_seed(variant, td, sd, float(vs["selected_lr"]), epochs, smoke),
            logger=logger,
            label=f"Exp62B/{tname}/{variant}",
        )
    else:
        raise ValueError(job_key)


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    eeg_d = load_highsnr_eeg_62a()
    tr_d = load_cross_city_traffic_62b()

    trained_metas: Dict[str, Any] = {}
    # 62A EEG aggregation
    raw_a = {v: json.loads((RESULTS_DIR / f"{pre}exp62_EEG_{v}.json").read_text(encoding="utf-8")) for v in MODELS_62A_TRAIN}
    for v in MODELS_62A_TRAIN:
        trained_metas[f"62A/{v}"] = raw_a[v]["meta"]

    map_a = [
        ("X1_FixedChannel_3DGNN", "X1_FixedChannel_3DGNN", "Default"),
        ("X2_FixedChannel_Transformer", "X2_FixedChannel_Transformer", "Default"),
        ("X3_CoordFree_SetAttn", "X3_CoordFree_SetAttn", "Default"),
        ("X4_Liquid3D_Field_Static", "X4_Liquid3D_Field_Base", "Static"),
        ("X5_Liquid3D_Field_MorphON", "X4_Liquid3D_Field_Base", "MorphON"),
    ]
    eeg_out: Dict[str, Any] = {}
    eeg_vecs: Dict[str, Dict[str, List[float]]] = {}
    for ev, tr, tag in map_a:
        d = raw_a[tr]
        eeg_vecs[ev] = {}
        eeg_out[ev] = {"params": d["meta"]["params"], "param_err_pct": d["meta"]["param_err_pct"]}
        for arr_k in ("arr_64ch", "arr_19ch", "arr_8ch", "arr_16ch_unseen_rot15"):
            f1s = [d["seeds"][str(s)]["modes"][tag][arr_k]["f1"] for s in seeds]
            accs = [d["seeds"][str(s)]["modes"][tag][arr_k]["acc"] for s in seeds]
            eeg_vecs[ev][arr_k] = f1s
            eeg_out[ev][arr_k] = {"f1": describe_series(f1s), "acc": describe_series(accs)}

    # 62B Traffic aggregation
    map_b = [
        ("T1_FixedGraph_GWN_Fallback", "T1_FixedGraph_GWN_Fallback", "Default"),
        ("T2_CoordFree_SetAttn", "T2_CoordFree_SetAttn", "Default"),
        ("T3_LiquidField_Static", "T3_LiquidField_Base", "Static"),
        ("T4_LiquidField_MorphON", "T3_LiquidField_Base", "MorphON"),
    ]
    traffic_out: Dict[str, Any] = {}
    traffic_vecs: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    for tname in ("west_to_east", "la_to_pems08"):
        raw_b = {v: json.loads((RESULTS_DIR / f"{pre}exp62_TRAFFIC_{tname}_{v}.json").read_text(encoding="utf-8")) for v in MODELS_62B_TRAIN}
        for v in MODELS_62B_TRAIN:
            trained_metas[f"62B/{tname}/{v}"] = raw_b[v]["meta"]
        traffic_out[tname] = {}
        traffic_vecs[tname] = {}
        for ev, tr, tag in map_b:
            d = raw_b[tr]
            s_src = [d["seeds"][str(s)]["modes"][tag]["src_mae"] for s in seeds]
            s_tgt = [d["seeds"][str(s)]["modes"][tag]["tgt_zeroshot_mae"] for s in seeds]
            traffic_vecs[tname][ev] = {"src": s_src, "tgt": s_tgt}
            traffic_out[tname][ev] = {
                "params": d["meta"]["params"], "param_err_pct": d["meta"]["param_err_pct"],
                "src_mae": describe_series(s_src), "tgt_zeroshot_mae": describe_series(s_tgt),
            }

    contrasts = {
        "EEG_8ch_X5ON_vs_X1GNN": paired_test_v8(eeg_vecs["X5_Liquid3D_Field_MorphON"]["arr_8ch"], eeg_vecs["X1_FixedChannel_3DGNN"]["arr_8ch"], tost_margin=1.0),
        "EEG_8ch_X5ON_vs_X3Set": paired_test_v8(eeg_vecs["X5_Liquid3D_Field_MorphON"]["arr_8ch"], eeg_vecs["X3_CoordFree_SetAttn"]["arr_8ch"], tost_margin=1.0),
        "EEG_UnseenRot15_X5ON_vs_X1GNN": paired_test_v8(eeg_vecs["X5_Liquid3D_Field_MorphON"]["arr_16ch_unseen_rot15"], eeg_vecs["X1_FixedChannel_3DGNN"]["arr_16ch_unseen_rot15"], tost_margin=1.0),
        "EEG_UnseenRot15_X5ON_vs_X3Set": paired_test_v8(eeg_vecs["X5_Liquid3D_Field_MorphON"]["arr_16ch_unseen_rot15"], eeg_vecs["X3_CoordFree_SetAttn"]["arr_16ch_unseen_rot15"], tost_margin=1.0),
        "EEG_UnseenRot15_X5ON_vs_X4Static": paired_test_v8(eeg_vecs["X5_Liquid3D_Field_MorphON"]["arr_16ch_unseen_rot15"], eeg_vecs["X4_Liquid3D_Field_Static"]["arr_16ch_unseen_rot15"], tost_margin=1.0),
        "Traffic_West2East_T4ON_vs_T1GWN": paired_test_v8(traffic_vecs["west_to_east"]["T4_LiquidField_MorphON"]["tgt"], traffic_vecs["west_to_east"]["T1_FixedGraph_GWN_Fallback"]["tgt"], tost_margin=0.5),
        "Traffic_LA2PeMS08_T4ON_vs_T1GWN": paired_test_v8(traffic_vecs["la_to_pems08"]["T4_LiquidField_MorphON"]["tgt"], traffic_vecs["la_to_pems08"]["T1_FixedGraph_GWN_Fallback"]["tgt"], tost_margin=0.5),
        "Traffic_LA2PeMS08_T4ON_vs_T2Set": paired_test_v8(traffic_vecs["la_to_pems08"]["T4_LiquidField_MorphON"]["tgt"], traffic_vecs["la_to_pems08"]["T2_CoordFree_SetAttn"]["tgt"], tost_margin=0.5),
    }
    add_holm(contrasts)

    # Idle-GPU & Bit-Exact CUDA Graph verification
    free_cuda()
    idle_profile: Dict[str, Any] = {}
    xe_b = eeg_d["X_test"][:16].to(DEVICE)
    ce_b = eeg_d["coords_64"].to(DEVICE)
    for ev, tr, tag in map_a:
        m, _, _ = build_exp62a_model(tr, eeg_d["adj_64"], eeg_d["coords_64"], TARGET_PARAMS_62)
        m.to(DEVICE).eval()
        m_on = tag == "MorphON"
        idle_profile[f"62A/{ev}"] = profile_idle_gpu_model(m, xe_b, forward_fn=lambda mm, inp, mo=m_on: mm(inp, coords=ce_b, morph_on=mo), n_warmup=5, n_iters=20, try_cudagraph=True)
        del m; free_cuda()

    td_la = tr_d["la_to_pems08"]
    xt_b = td_la["X_tgt_test"][:16].to(DEVICE)
    ct_b = td_la["tgt_coords"].to(DEVICE)
    at_b = td_la["tgt_adj"].to(DEVICE)
    for ev, tr, tag in map_b:
        m, _, _ = build_exp62b_model(tr, td_la["src_adj"], td_la["src_coords"], TARGET_PARAMS_62)
        m.to(DEVICE).eval()
        m_on = tag == "MorphON"
        idle_profile[f"62B/{ev}"] = profile_idle_gpu_model(m, xt_b, forward_fn=lambda mm, inp, mo=m_on: mm(inp, ct_b, at_b, morph_on=mo), n_warmup=5, n_iters=20, try_cudagraph=True)
        del m; free_cuda()

    summary = {
        "experiment": "exp62_zeroshot_crossbody_transplantation",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "trained_metas": trained_metas,
        "eeg_62a": eeg_out,
        "traffic_62b": traffic_out,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp62_zeroshot_crossbody_transplantation.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        x5 = np.arange(5)
        lbl_a = ["X1 3D-GNN", "X2 FixTF", "X3 SetAttn", "X4 Liq-Stat", "X5 Liq-Morph"]
        col_a = ["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#55A868"]

        for pi, (ak, ttl) in enumerate([
            ("arr_64ch", "(a) 62A EEG Intact 64ch (High-SNR Check)"),
            ("arr_8ch", "(b) 62A Zero-Shot -> 8ch Wearable BCI"),
            ("arr_16ch_unseen_rot15", "(c) 62A Zero-Shot -> 16ch Unseen+15deg+Shuf"),
        ]):
            ax = axes[0, pi]
            ax.bar(x5, [eeg_out[k][ak]["f1"]["mean"] for k in MODELS_62A_EVAL], yerr=[eeg_out[k][ak]["f1"]["sd"] for k in MODELS_62A_EVAL], capsize=3, color=col_a)
            ax.set_xticks(x5); ax.set_xticklabels(lbl_a, rotation=20, ha="right", fontsize=8)
            ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)"); ax.set_title(ttl); ax.grid(axis="y", alpha=0.3)

        # (d) 62A Cross-Array Trajectory across 64ch -> 19ch -> 8ch -> 16ch Unseen
        ax = axes[1, 0]
        arr_keys = ["arr_64ch", "arr_19ch", "arr_8ch", "arr_16ch_unseen_rot15"]
        for i_m, k in enumerate(MODELS_62A_EVAL):
            ax.plot(np.arange(4), [eeg_out[k][ak]["f1"]["mean"] for ak in arr_keys], marker="o", linewidth=2, color=col_a[i_m], label=lbl_a[i_m])
        ax.set_xticks(np.arange(4)); ax.set_xticklabels(["64ch", "19ch\n10-20", "8ch\nWear", "16ch\nUnseen+Rot"], fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)"); ax.set_title("(d) 62A Zero-Shot Degradation Profile")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (e) 62B: METR-LA West (103) -> East (104)
        ax = axes[1, 1]
        x4 = np.arange(4)
        lbl_b = ["T1 GWN-FB", "T2 SetAttn", "T3 Liq-Stat", "T4 Liq-Morph"]
        col_b = ["#4C72B0", "#DD8452", "#C44E52", "#55A868"]
        w2e = traffic_out["west_to_east"]
        ax.bar(x4 - 0.18, [w2e[k]["src_mae"]["mean"] for k in MODELS_62B_EVAL], 0.35, color="#8DA0CB", label="Src West (103)")
        ax.bar(x4 + 0.18, [w2e[k]["tgt_zeroshot_mae"]["mean"] for k in MODELS_62B_EVAL], 0.35, color=col_b, label="Zero-Shot East (104)")
        ax.set_xticks(x4); ax.set_xticklabels(lbl_b, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("MAE (mph, lower better)"); ax.set_title("(e) 62B: LA West (103) -> LA East (104)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) 62B: LA (207) -> PeMS08 San Bernardino (170) Cross-City
        ax = axes[1, 2]
        l2p = traffic_out["la_to_pems08"]
        ax.bar(x4 - 0.18, [l2p[k]["src_mae"]["mean"] for k in MODELS_62B_EVAL], 0.35, color="#8DA0CB", label="Src LA (207)")
        ax.bar(x4 + 0.18, [l2p[k]["tgt_zeroshot_mae"]["mean"] for k in MODELS_62B_EVAL], 0.35, color=col_b, label="Zero-Shot PeMS08 (170)")
        ax.set_xticks(x4); ax.set_xticklabels(lbl_b, rotation=18, ha="right", fontsize=8)
        ax.set_ylabel("MAE (mph, lower better)"); ax.set_title("(f) 62B: Cross-City LA (207) -> PeMS08 (170)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 62: T-1000 Zero-Shot Cross-Body Transplantation (EEG 3D & Cross-City Traffic, 64K, n={len(seeds)})", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp62_zeroshot_crossbody_transplantation.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp62_zeroshot_crossbody_transplantation.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp62 DONE] EEG 64ch X5={eeg_out['X5_Liquid3D_Field_MorphON']['arr_64ch']['f1']['mean']:.2f}% | "
        f"UnseenRot15 X1={eeg_out['X1_FixedChannel_3DGNN']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}% "
        f"X3={eeg_out['X3_CoordFree_SetAttn']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}% "
        f"X5={eeg_out['X5_Liquid3D_Field_MorphON']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}% | "
        f"LA->PeMS08 T1={traffic_out['la_to_pems08']['T1_FixedGraph_GWN_Fallback']['tgt_zeroshot_mae']['mean']:.3f} "
        f"T4={traffic_out['la_to_pems08']['T4_LiquidField_MorphON']['tgt_zeroshot_mae']['mean']:.3f}"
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
    logger = MarathonLogger(EXP62_LOG)

    if args.probe_vram:
        td = load_cross_city_traffic_62b()["la_to_pems08"]
        m, _, _ = build_exp62b_model("T3_LiquidField_Base", td["src_adj"], td["src_coords"], TARGET_PARAMS_62)
        m.to(DEVICE)
        xb = td["X_train"][:64].to(DEVICE)
        yb = td["Y_train"][:64].to(DEVICE)
        mb = td["M_train"][:64].to(DEVICE)
        loss = _masked_l1(m(xb, td["src_coords"].to(DEVICE), td["src_adj"].to(DEVICE), True), yb, mb, td["src_mean"], td["src_std"])
        loss.backward()
        torch.cuda.synchronize()
        print(f"VRAM_PROBE alloc={torch.cuda.max_memory_allocated()/1e9:.3f}GB reserved={torch.cuda.max_memory_reserved()/1e9:.3f}GB")
        return

    if args.worker_job:
        run_worker_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    all_jobs = [f"EEG:{v}" for v in MODELS_62A_TRAIN] + [f"TRAFFIC:{t}:{v}" for t in ("west_to_east", "la_to_pems08") for v in MODELS_62B_TRAIN]
    if args.run:
        def _probe():
            td = load_cross_city_traffic_62b(max_train=128, max_val=32, max_test=32)["la_to_pems08"]
            m, _, _ = build_exp62b_model("T3_LiquidField_Base", td["src_adj"], td["src_coords"], TARGET_PARAMS_62)
            m.to(DEVICE)
            xb = td["X_train"][:64].to(DEVICE)
            yb = td["Y_train"][:64].to(DEVICE)
            mb = td["M_train"][:64].to(DEVICE)
            _masked_l1(m(xb, td["src_coords"].to(DEVICE), td["src_adj"].to(DEVICE), True), yb, mb, td["src_mean"], td["src_std"]).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp62")
        if args.smoke:
            for jk in all_jobs:
                run_worker_job(jk, smoke=True, logger=logger)
        else:
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", jk] for jk in all_jobs],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    aggregate_and_plot(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
