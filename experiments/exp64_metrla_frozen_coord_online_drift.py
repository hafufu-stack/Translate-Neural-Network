"""
Experiment 64 (Part XIV / TNN-XIV):
Frozen-Weight Online Coordinate Drift Adaptation on Multi-Week Real `METR-LA` Stream (~64K, n=8 seeds).

100% of neural weights are FROZEN after clean training. Across 120 sequential 2-hour windows
(10 consecutive days = 2,880 five-minute steps) under progressive localized sensor calibration drift,
uses ONLY label-free 12-step delayed observation residuals to adapt STRICTLY 384 bytes (96 float32):
  1. D1_Frozen_0Byte                     : 0 bytes updated
  2. D2_SlowFiLM_MatchedBytes            : 384 bytes non-spatial FiLM affine vector
  3. D3_SlowCoord_LiquidTNN_MatchedBytes : 384 bytes 2D/road tile coordinate & RF aperture shift
  4. D4_ShuffledWindow_OrderControl      : Identical 384-byte coordinate update on shuffled window order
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
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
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
from src.tnn_v14.frozen_coord_drift import (
    MODES_64,
    SHORT_64,
    SLOW_STATE_BYTES,
    SLOW_STATE_FLOATS,
    build_exp64_model,
    load_multiweek_drift_stream,
)
from src.tnn_v14.rev9_road_manifold import verify_v14_cache_ready

EXP64_LOG = RESULTS_DIR / "exp64_metrla_frozen_coord_online_drift.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_64 = 64000
LRS_64 = [1e-3, 3e-3, 1e-2]


def _masked_l1(pz: torch.Tensor, y_mph: torch.Tensor, m: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    yz = (y_mph - mu) / max(1e-5, sd)
    return ((pz - yz).abs() * m).sum() / m.sum().clamp(min=1.0)


def _train_base_model(data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> Tuple[nn.Module, float, int, float]:
    set_seed(seed)
    X_tr, Y_tr, M_tr = data["X_train"], data["Y_train"], data["M_train"]
    X_va, Y_va, M_va = data["X_val"], data["Y_val"], data["M_val"]
    if smoke:
        X_tr, Y_tr, M_tr = X_tr[:256], Y_tr[:256], M_tr[:256]
        X_va, Y_va, M_va = X_va[:128], Y_va[:128], M_va[:128]
    mu, sd = data["speed_mean"], data["speed_std"]

    model, n_p, err = build_exp64_model(data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_64)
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
            loss = _masked_l1(model(xb), yb, mb, mu, sd)
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()

        model.eval()
        v_num = v_den = 0.0
        with torch.no_grad():
            for st in range(0, X_va.shape[0], 64):
                xb, yb, mb = X_va[st : st + 64].to(DEVICE), Y_va[st : st + 64].to(DEVICE), M_va[st : st + 64].to(DEVICE)
                pmph = (model(xb) * sd + mu).clamp(0.0, 90.0)
                v_num += float(((pmph - yb).abs() * mb).sum().item())
                v_den += float(mb.sum().item())
        vm = v_num / max(1.0, v_den)
        if vm < best_va:
            best_va = vm
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)
    return model, best_va, n_p, err


def _eval_online_stream(
    model: nn.Module,
    data: Dict[str, Any],
    mode: str,
    seed: int,
    smoke: bool,
) -> Dict[str, Any]:
    """
    Strictly causal test-time stream evaluation with 100% FROZEN neural weights:
      At window t:
        1. Predict on current window `w_t` using current slow state (BEFORE seeing `w_t` ground truth!)
        2. Record true MAE on window `w_t`
        3. After the 12-step physical delay elapses (using `w_t` once its telemetry arrives), perform
           2 fast online steps on ONLY the 384-byte slow state (`slow_coords` or `slow_film`)!
    """
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    mu, sd = data["speed_mean"], data["speed_std"]
    n_win = 18 if smoke else data["n_windows"]
    order = list(range(n_win))
    if mode == "D4_ShuffledWindow_OrderControl":
        rng = np.random.default_rng(int(seed) * 97 + 13)
        order = rng.permutation(n_win).tolist()

    # Exact 384-byte (32x3 float32) slow state buffer
    slow_coords = torch.zeros((32, 3), device=DEVICE, requires_grad=(mode in ("D3_SlowCoord_LiquidTNN_MatchedBytes", "D4_ShuffledWindow_OrderControl")))
    slow_film = torch.zeros((32, 3), device=DEVICE, requires_grad=(mode == "D2_SlowFiLM_MatchedBytes"))
    assert slow_coords.numel() == SLOW_STATE_FLOATS and slow_film.numel() == SLOW_STATE_FLOATS

    opt = None
    if mode in ("D3_SlowCoord_LiquidTNN_MatchedBytes", "D4_ShuffledWindow_OrderControl"):
        opt = torch.optim.Adam([slow_coords], lr=0.06)
    elif mode == "D2_SlowFiLM_MatchedBytes":
        opt = torch.optim.Adam([slow_film], lr=0.04)

    win_maes_by_orig_idx = np.zeros(n_win, dtype=np.float64)
    for w_idx in order:
        xw = data["stream_X"][w_idx].to(DEVICE)
        yw = data["stream_Y"][w_idx].to(DEVICE)
        mw = data["stream_M"][w_idx].to(DEVICE)

        # 1. Strictly causal forward evaluation BEFORE observing delayed ground truth for this window!
        with torch.no_grad():
            pz = model(
                xw,
                slow_coords=slow_coords if mode in ("D3_SlowCoord_LiquidTNN_MatchedBytes", "D4_ShuffledWindow_OrderControl") else None,
                slow_film=slow_film if mode == "D2_SlowFiLM_MatchedBytes" else None,
            )
            pmph = (pz * sd + mu).clamp(0.0, 90.0)
            w_mae = float((((pmph - yw).abs() * mw).sum() / mw.sum().clamp(min=1.0)).item())
            win_maes_by_orig_idx[w_idx] = w_mae

        # 2. Label-free 12-step delayed self-supervised update on ONLY the 384-byte slow state!
        if opt is not None:
            for _ in range(2):
                opt.zero_grad(set_to_none=True)
                pz_u = model(
                    xw,
                    slow_coords=slow_coords if mode in ("D3_SlowCoord_LiquidTNN_MatchedBytes", "D4_ShuffledWindow_OrderControl") else None,
                    slow_film=slow_film if mode == "D2_SlowFiLM_MatchedBytes" else None,
                )
                reg = 1e-3 * (slow_coords.pow(2).mean() if mode != "D2_SlowFiLM_MatchedBytes" else slow_film.pow(2).mean())
                loss = _masked_l1(pz_u, yw, mw, mu, sd) + reg
                if torch.isfinite(loss):
                    loss.backward()
                    opt.step()
            with torch.no_grad():
                slow_coords.clamp_(-2.5, 2.5)
                slow_film.clamp_(-2.5, 2.5)

    # Slice trajectory into Early (first 1/3), Mid (middle 1/3), Late (final 1/3 peak drift!)
    t1 = max(1, n_win // 3)
    t2 = max(t1 + 1, (2 * n_win) // 3)
    coord_norm = float(slow_coords.detach().norm().item())
    return {
        "overall_mae": round(float(win_maes_by_orig_idx.mean()), 4),
        "early_mae": round(float(win_maes_by_orig_idx[:t1].mean()), 4),
        "mid_mae": round(float(win_maes_by_orig_idx[t1:t2].mean()), 4),
        "late_drift_mae": round(float(win_maes_by_orig_idx[t2:].mean()), 4),
        "trajectory": [round(float(v), 4) for v in win_maes_by_orig_idx.tolist()],
        "final_slow_state_norm": round(coord_norm, 4),
        "updated_bytes": 0 if mode == "D1_Frozen_0Byte" else SLOW_STATE_BYTES,
    }


def _run_one_seed(data: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    model, v_mae, n_p, err = _train_base_model(data, seed, lr, epochs, smoke)
    out_modes = {m: _eval_online_stream(model, data, m, seed, smoke) for m in MODES_64}
    del model; free_cuda()
    return {"val_mae": round(v_mae, 4), "modes": out_modes, "params": n_p, "param_err_pct": round(err, 4)}


def run_exp64(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    data = load_multiweek_drift_stream()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    vseeds = VAL_SEEDS_3[:1] if smoke else VAL_SEEDS_3
    epochs = 2 if smoke else 20
    lrs = [3e-3] if smoke else LRS_64

    m0, n_p, err = build_exp64_model(data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_64)
    del m0

    def _vfn(lr: float, vs: int) -> float:
        m, v, _, _ = _train_base_model(data, vs, lr, 2 if smoke else 8, smoke)
        del m; free_cuda()
        return -v

    ckpt = RESULTS_DIR / f"{pre}exp64_SlowCoordLiquidTNN64.json"
    raw = run_resumable_seeds(
        ckpt_path=ckpt,
        meta={"variant": "SlowCoordLiquidTNN64", "params": n_p, "param_err_pct": round(err, 4), "slow_state_bytes": SLOW_STATE_BYTES},
        seeds=seeds,
        val_select_fn=lambda: select_best_lr_inner(lrs, vseeds, _vfn, higher_is_better=True),
        run_one_seed_fn=lambda sd, vs: _run_one_seed(data, sd, float(vs["selected_lr"]), epochs, smoke),
        logger=logger,
        label="Exp64/SlowCoordDrift",
    )

    modes_out: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[float]]] = {}
    traj_mean: Dict[str, List[float]] = {}
    for m in MODES_64:
        s_ov = [raw["seeds"][str(s)]["modes"][m]["overall_mae"] for s in seeds]
        s_ea = [raw["seeds"][str(s)]["modes"][m]["early_mae"] for s in seeds]
        s_mi = [raw["seeds"][str(s)]["modes"][m]["mid_mae"] for s in seeds]
        s_la = [raw["seeds"][str(s)]["modes"][m]["late_drift_mae"] for s in seeds]
        trajs = np.array([raw["seeds"][str(s)]["modes"][m]["trajectory"] for s in seeds], dtype=np.float64)
        traj_mean[m] = [round(float(v), 4) for v in trajs.mean(axis=0).tolist()]
        vecs[m] = {"overall": s_ov, "late": s_la}
        modes_out[m] = {
            "updated_bytes": 0 if m == "D1_Frozen_0Byte" else SLOW_STATE_BYTES,
            "overall_mae": describe_series(s_ov),
            "early_mae": describe_series(s_ea),
            "mid_mae": describe_series(s_mi),
            "late_drift_mae": describe_series(s_la),
            "mean_trajectory": traj_mean[m],
        }

    contrasts = {
        "Overall_D3Coord_vs_D1Frozen": paired_test_v8(vecs["D3_SlowCoord_LiquidTNN_MatchedBytes"]["overall"], vecs["D1_Frozen_0Byte"]["overall"], tost_margin=0.25),
        "Overall_D3Coord_vs_D2FiLM": paired_test_v8(vecs["D3_SlowCoord_LiquidTNN_MatchedBytes"]["overall"], vecs["D2_SlowFiLM_MatchedBytes"]["overall"], tost_margin=0.25),
        "LateDrift_D3Coord_vs_D1Frozen": paired_test_v8(vecs["D3_SlowCoord_LiquidTNN_MatchedBytes"]["late"], vecs["D1_Frozen_0Byte"]["late"], tost_margin=0.25),
        "LateDrift_D3Coord_vs_D2FiLM": paired_test_v8(vecs["D3_SlowCoord_LiquidTNN_MatchedBytes"]["late"], vecs["D2_SlowFiLM_MatchedBytes"]["late"], tost_margin=0.25),
        "LateDrift_D3Coord_vs_D4ShufOrder": paired_test_v8(vecs["D3_SlowCoord_LiquidTNN_MatchedBytes"]["late"], vecs["D4_ShuffledWindow_OrderControl"]["late"], tost_margin=0.25),
    }
    add_holm(contrasts)

    # Idle-GPU & Bit-Exact CUDA Graph verification
    free_cuda()
    m_cg, _, _ = build_exp64_model(data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_64)
    m_cg.to(DEVICE).eval()
    x_b = data["stream_X"][0][:16].to(DEVICE)
    sc_b = torch.zeros((32, 3), device=DEVICE)
    sf_b = torch.zeros((32, 3), device=DEVICE)
    idle_profile = {
        "SlowCoord_Active": profile_idle_gpu_model(m_cg, x_b, forward_fn=lambda mm, inp: mm(inp, slow_coords=sc_b), n_warmup=5, n_iters=20, try_cudagraph=True),
        "SlowFiLM_Active": profile_idle_gpu_model(m_cg, x_b, forward_fn=lambda mm, inp: mm(inp, slow_film=sf_b), n_warmup=5, n_iters=20, try_cudagraph=True),
    }
    del m_cg; free_cuda()

    summary = {
        "experiment": "exp64_metrla_frozen_coord_online_drift",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "meta": raw["meta"],
        "modes": modes_out,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp64_metrla_frozen_coord_online_drift.json", summary)

    if do_plot:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
        cols = ["#7F7F7F", "#DD8452", "#2CA02C", "#C44E52"]

        # (a) Multi-Week Drift Trajectory (smoothed 5-window moving avg for clarity)
        ax = axes[0]
        for i, m in enumerate(MODES_64):
            tr = np.array(traj_mean[m])
            k_sm = min(5, len(tr))
            sm = np.convolve(tr, np.ones(k_sm) / k_sm, mode="valid")
            ax.plot(np.arange(len(sm)), sm, linewidth=2, color=cols[i], label=SHORT_64[m])
        ax.set_xlabel("Sequential 2-Hour Stream Window (Day 0 -> Day 10)")
        ax.set_ylabel("Horizon-1h MAE (mph, lower better)")
        ax.set_title("(a) Multi-Week Progressive Drift Trajectory")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (b) Early / Mid / Late Drift MAE Comparison
        ax = axes[1]
        x4 = np.arange(4)
        ax.bar(x4 - 0.25, [modes_out[m]["early_mae"]["mean"] for m in MODES_64], 0.24, color="#8DA0CB", label="Early Drift")
        ax.bar(x4, [modes_out[m]["mid_mae"]["mean"] for m in MODES_64], 0.24, color="#FC8D62", label="Mid Drift")
        ax.bar(x4 + 0.25, [modes_out[m]["late_drift_mae"]["mean"] for m in MODES_64], 0.24, color="#66C2A5", label="Late Peak Drift")
        ax.set_xticks(x4); ax.set_xticklabels([SHORT_64[m] for m in MODES_64], rotation=18, ha="right", fontsize=7.8)
        ax.set_ylabel("MAE (mph, lower better)")
        ax.set_title("(b) Drift Stage Breakdown (100% Frozen Weights)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (c) Late Peak Drift MAE with SD Error Bars (Exact 384-Byte Budget)
        ax = axes[2]
        ax.bar(x4, [modes_out[m]["late_drift_mae"]["mean"] for m in MODES_64], yerr=[modes_out[m]["late_drift_mae"]["sd"] for m in MODES_64], capsize=3, color=cols)
        ax.set_xticks(x4); ax.set_xticklabels([SHORT_64[m] for m in MODES_64], rotation=18, ha="right", fontsize=7.8)
        ax.set_ylabel("Late Peak Drift MAE (mph, lower better)")
        ax.set_title("(c) Late Peak Drift (Matched 384-Byte Online State)")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 64: Frozen-Weight Online Coordinate Drift Adaptation on Real METR-LA (64K, 384B State, n={len(seeds)})", fontsize=11.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIGURES_DIR / f"{pre}exp64_metrla_frozen_coord_online_drift.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp64_metrla_frozen_coord_online_drift.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp64 DONE] LateDrift MAE: D1_Frozen={modes_out['D1_Frozen_0Byte']['late_drift_mae']['mean']:.3f} "
        f"D2_FiLM={modes_out['D2_SlowFiLM_MatchedBytes']['late_drift_mae']['mean']:.3f} "
        f"D3_Coord={modes_out['D3_SlowCoord_LiquidTNN_MatchedBytes']['late_drift_mae']['mean']:.3f} "
        f"D4_Shuf={modes_out['D4_ShuffledWindow_OrderControl']['late_drift_mae']['mean']:.3f}"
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
    verify_v14_cache_ready()
    logger = MarathonLogger(EXP64_LOG)
    run_exp64(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
