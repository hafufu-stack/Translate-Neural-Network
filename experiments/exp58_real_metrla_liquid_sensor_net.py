"""
Experiment 58 (Part XIII / TNN-XIII): Real-World 2D Traffic Sensor Network (`METR-LA`, 207 LA
Highway Sensors with Real Lat/Lon Coordinates, ~80K +/- 1.0%, n=8 seeds).

Short-Term Forecasting (12 steps -> 15/30/60 min ahead) & Zero-Retraining Fault Tests:
  - Intact (MAE 15/30/60m, Mean MAE, RMSE, Congestion Anomaly F1 [< 45 mph])
  - Regional Crater Blackout 20% (41 contiguous LA sensors, 4 hubs avg) -> Overall & Crater-Region MAE
  - Regional Crater Blackout 30% (62 contiguous LA sensors, 4 hubs avg) -> Overall & Crater-Region MAE
  - Random 25% Sensor Dropout
  - Progressive Drift/Degradation

Models:
  1. G1_GraphWaveNet_AdaptiveAdj   (real distance adj + learned adaptive adj + Dilated TCN)
  2. G2_SpatialMasked_Transformer  (2D lat/lon Fourier pos + Spatial Self-Attention)
  3. G3_CoordFree_Set_PortRebalance(zero 2D space + non-oracle port coverage rebalancing)
  4. G4_LiquidTNN_2D_HealOFF       (2D continuous-field tiles, frozen during blackout)
  5. G5_LiquidTNN_2D_HealON        (SAME ckpt as G4 + non-oracle 2D liquid crater inflow & interpolation)
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import make_loader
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
    make_cosine_warmup_scheduler,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v13.liquid_sensor_metrla import (
    MODELS_58_EVAL,
    MODELS_58_TRAIN,
    SHORT_58,
    apply_metrla_fault,
    build_exp58_model,
    load_metrla_windows,
    verify_v13_cache_ready,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP58_LOG = RESULTS_DIR / "exp58_real_metrla_liquid_sensor_net.log"
PROTOCOL_TAG = "exp58_v13_metrla_liquid_2d_v1"
TARGET_PARAMS = 80000


def ckpt_path_for(variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp58" if smoke else "exp58"
    return RESULTS_DIR / f"{pre}_{variant}.json"


@torch.no_grad()
def _eval_metrla(
    model: torch.nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    M: torch.Tensor,
    mu: float,
    sd: float,
    fault_mode: str = "intact",
    crater_nodes: Optional[List[int]] = None,
    heal_on: bool = False,
    seed: int = 42,
    bs: int = 64,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, Y, M], bs, shuffle=False)
    sum_abs = np.zeros(3, dtype=np.float64)
    sum_sq = np.zeros(3, dtype=np.float64)
    sum_cnt = np.zeros(3, dtype=np.float64)
    c_abs, c_cnt = 0.0, 0.0
    cong_p, cong_t = [], []

    for bi, (xb, yb, mb) in enumerate(loader):
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        mb = mb.to(DEV, non_blocking=True)
        xc, gt_mask = apply_metrla_fault(xb, fault_mode, crater_nodes=crater_nodes, seed=seed + bi * 17, speed_mean=mu, speed_std=sd)
        pred_z = model(xc, heal_on=heal_on)  # (B, 3, 207) normalized
        pred_mph = (pred_z * sd + mu).clamp(0.0, 85.0)
        err = (pred_mph - yb).abs() * mb
        sq = ((pred_mph - yb) ** 2) * mb
        sum_abs += err.sum(dim=(0, 2)).cpu().numpy()
        sum_sq += sq.sum(dim=(0, 2)).cpu().numpy()
        sum_cnt += mb.sum(dim=(0, 2)).cpu().numpy()

        if gt_mask.any():
            cm = mb * gt_mask.view(1, 1, -1).float()
            c_abs += float((err * gt_mask.view(1, 1, -1).float()).sum().item())
            c_cnt += float(cm.sum().item())

        # Congestion anomaly detection (real speed < 45 mph on valid sensors)
        v_flat = (mb > 0.5).cpu().numpy()
        if v_flat.any():
            cong_p.append((pred_mph.cpu().numpy()[v_flat] < 45.0).astype(np.int32))
            cong_t.append((yb.cpu().numpy()[v_flat] < 45.0).astype(np.int32))

    maes = sum_abs / np.maximum(1.0, sum_cnt)
    rmse = math.sqrt(float(sum_sq.sum() / max(1.0, sum_cnt.sum())))
    mean_mae = float(sum_abs.sum() / max(1.0, sum_cnt.sum()))
    crater_mae = float(c_abs / max(1.0, c_cnt)) if c_cnt > 0 else mean_mae
    cf1 = float(f1_score(np.concatenate(cong_t), np.concatenate(cong_p), zero_division=0) * 100.0) if cong_t else 0.0
    return {
        "mae_15m": round(float(maes[0]), 4),
        "mae_30m": round(float(maes[1]), 4),
        "mae_60m": round(float(maes[2]), 4),
        "mean_mae": round(mean_mae, 4),
        "rmse": round(rmse, 4),
        "crater_mae": round(crater_mae, 4),
        "congestion_f1": round(cf1, 4),
    }


def _eval_suite(model: torch.nn.Module, ds: Dict[str, Any], seed: int, heal_on: bool) -> Dict[str, Any]:
    X_te, Y_te, M_te = ds["X_test"], ds["Y_test"], ds["M_test"]
    mu, sd = ds["speed_mean"], ds["speed_std"]
    res: Dict[str, Any] = {}
    res["intact"] = _eval_metrla(model, X_te, Y_te, M_te, mu, sd, "intact", heal_on=heal_on, seed=seed)

    # Average across all 4 geographically separated LA regional craters!
    for key, clist in (("crater_20", ds["craters_20"]), ("crater_30", ds["craters_30"])):
        evs = [_eval_metrla(model, X_te, Y_te, M_te, mu, sd, key, crater_nodes=cn, heal_on=heal_on, seed=seed + hi) for hi, cn in enumerate(clist)]
        res[key] = {mk: round(float(np.mean([e[mk] for e in evs])), 4) for mk in evs[0].keys()}

    res["random_25"] = _eval_metrla(model, X_te, Y_te, M_te, mu, sd, "random_25", heal_on=heal_on, seed=seed + 100)
    res["progressive_drift"] = _eval_metrla(model, X_te, Y_te, M_te, mu, sd, "progressive_drift", heal_on=heal_on, seed=seed + 200)
    return res


def train_eval_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_metrla_windows(
        max_train=256 if smoke else 3600,
        max_val=96 if smoke else 512,
        max_test=128 if smoke else 640,
    )
    mu, sd = ds["speed_mean"], ds["speed_std"]
    model, n_p, err = build_exp58_model(variant, adj=ds["adj"], coords_norm=ds["coords_norm"], target_params=TARGET_PARAMS)
    model = model.to(DEV)

    tr_loader = make_loader([ds["X_train"], ds["Y_train"], ds["M_train"]], 64, shuffle=True, seed=seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(tr_loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_val, best_sd = 1e9, None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb, mb in tr_loader:
            xb, yb, mb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True), mb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            pred_z = model(xb, heal_on=False)
            tgt_z = (yb - mu) / max(1e-5, sd)
            loss = (F.smooth_l1_loss(pred_z, tgt_z, reduction="none", beta=0.5) * mb).sum() / mb.sum().clamp(min=1.0)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_metrla(model, ds["X_val"], ds["Y_val"], ds["M_val"], mu, sd, "intact", heal_on=False)["mean_mae"]
            if v <= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_mae": round(float(best_val), 4)}
    if eval_full:
        if variant == "G4_LiquidTNN_2D_Base":
            out["evals"] = {
                "G4_LiquidTNN_2D_HealOFF": _eval_suite(model, ds, seed, heal_on=False),
                "G5_LiquidTNN_2D_HealON": _eval_suite(model, ds, seed, heal_on=True),
            }
        else:
            out["evals"] = {variant: _eval_suite(model, ds, seed, heal_on=(variant == "G3_CoordFree_Set_PortRebalance"))}

    del model
    free_cuda()
    return out


def run_single_job(variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 26
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    ds = load_metrla_windows(max_train=64, max_val=32, max_test=32)
    m_tmp, n_p, err = build_exp58_model(variant, adj=ds["adj"], coords_norm=ds["coords_norm"], target_params=TARGET_PARAMS)
    del m_tmp
    meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds), "n_sensors": 207}

    def _vs():
        grid, best_lr, best_v = {}, lrs[0], 1e9
        for lr in lrs:
            r = train_eval_seed(variant, 101, lr, val_epochs, smoke, False)
            grid[f"{lr:.0e}"] = r["val_mae"]
            if r["val_mae"] < best_v:
                best_v, best_lr = r["val_mae"], lr
        return {"selected_lr": float(best_lr), "val_grid_mae": grid}

    return run_resumable_seeds(
        ckpt_path=ckpt_path_for(variant, smoke), meta=meta, seeds=seeds, val_select_fn=_vs,
        run_one_seed_fn=lambda sd, vs: train_eval_seed(variant, sd, float(vs["selected_lr"]), epochs, smoke, True),
        logger=logger, label=f"Exp58/{variant}",
    )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    ds = load_metrla_windows(max_train=32, max_val=32, max_test=32)
    x_d = ds["X_test"][:16].to(DEV)
    prof: Dict[str, Any] = {}
    for v in MODELS_58_TRAIN:
        m, n_p, err = build_exp58_model(v, adj=ds["adj"], coords_norm=ds["coords_norm"], target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        if v == "G4_LiquidTNN_2D_Base":
            for nm, ho in (("G4_LiquidTNN_2D_HealOFF", False), ("G5_LiquidTNN_2D_HealON", True)):
                p = profile_idle_gpu_model(m, x_d, forward_fn=lambda mod, x, flag=ho: mod(x, heal_on=flag), n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
                p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
                prof[nm] = p
                logger.log(f"[Exp58 IdleGPU] {nm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        else:
            p = profile_idle_gpu_model(m, x_d, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
            p["params"] = int(n_p); p["param_err_pct"] = round(err, 4)
            prof[v] = p
            logger.log(f"[Exp58 IdleGPU] {v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    s8 = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp58_real_metrla_liquid_sensor_net",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "models": {},
        "contrasts": {},
    }

    raw_by_eval: Dict[str, List[Dict[str, Any]]] = {m: [] for m in MODELS_58_EVAL}
    metas: Dict[str, Any] = {}
    for tv in MODELS_58_TRAIN:
        d = json.loads(ckpt_path_for(tv, smoke).read_text(encoding="utf-8"))
        metas[tv] = d["meta"]
        for s in s8:
            for em, ev in d["seeds"][str(s)]["evals"].items():
                raw_by_eval[em].append(ev)

    summary["trained_metas"] = metas
    regimes = ["intact", "crater_20", "crater_30", "random_25", "progressive_drift"]
    for em in MODELS_58_EVAL:
        rs = raw_by_eval[em]
        m_out: Dict[str, Any] = {}
        for rk in regimes:
            m_out[rk] = {
                mk: describe_series([r[rk][mk] for r in rs])
                for mk in ("mae_15m", "mae_30m", "mae_60m", "mean_mae", "rmse", "crater_mae", "congestion_f1")
            }
        summary["models"][em] = m_out

    def _arr(em: str, rk: str, mk: str) -> List[float]:
        return [r[rk][mk] for r in raw_by_eval[em]]

    # Lower MAE is better!
    ct = {
        "Crater30_CraterMAE_G5ON_vs_G4OFF": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_30", "crater_mae"), _arr("G4_LiquidTNN_2D_HealOFF", "crater_30", "crater_mae"), tost_margin=0.20),
        "Crater30_CraterMAE_G5ON_vs_G1GWN": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_30", "crater_mae"), _arr("G1_GraphWaveNet_AdaptiveAdj", "crater_30", "crater_mae"), tost_margin=0.20),
        "Crater30_CraterMAE_G5ON_vs_G2SpatTF": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_30", "crater_mae"), _arr("G2_SpatialMasked_Transformer", "crater_30", "crater_mae"), tost_margin=0.20),
        "Crater30_CraterMAE_G5ON_vs_G3SetReb": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_30", "crater_mae"), _arr("G3_CoordFree_Set_PortRebalance", "crater_30", "crater_mae"), tost_margin=0.20),
        "Crater20_CraterMAE_G5ON_vs_G1GWN": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_20", "crater_mae"), _arr("G1_GraphWaveNet_AdaptiveAdj", "crater_20", "crater_mae"), tost_margin=0.20),
        "Crater30_OverallMAE_G5ON_vs_G1GWN": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "crater_30", "mean_mae"), _arr("G1_GraphWaveNet_AdaptiveAdj", "crater_30", "mean_mae"), tost_margin=0.15),
        "Random25_CraterMAE_G5ON_vs_G1GWN": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "random_25", "crater_mae"), _arr("G1_GraphWaveNet_AdaptiveAdj", "random_25", "crater_mae"), tost_margin=0.20),
        "ProgDrift_OverallMAE_G5ON_vs_G1GWN": paired_test_v8(_arr("G5_LiquidTNN_2D_HealON", "progressive_drift", "mean_mae"), _arr("G1_GraphWaveNet_AdaptiveAdj", "progressive_drift", "mean_mae"), tost_margin=0.15),
    }
    add_holm(ct)
    summary["contrasts"] = ct
    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp58_real_metrla_liquid_sensor_net.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=300)
        cols = ["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#55A868"]
        x5 = np.arange(5)
        lbls = [SHORT_58[m] for m in MODELS_58_EVAL]

        def _bar(ax, rk, mk, ylab, title):
            ys = [summary["models"][m][rk][mk]["mean"] for m in MODELS_58_EVAL]
            es = [summary["models"][m][rk][mk]["sd"] for m in MODELS_58_EVAL]
            bars = ax.bar(x5, ys, yerr=es, capsize=3, color=cols)
            for b, v in zip(bars, ys):
                ax.text(b.get_x() + b.get_width() / 2, v + 0.15, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)
            ax.set_xticks(x5); ax.set_xticklabels(lbls, fontsize=7.6, rotation=12)
            ax.set_ylabel(ylab); ax.set_title(title); ax.grid(axis="y", alpha=0.3)

        _bar(axes[0, 0], "intact", "mean_mae", "Mean MAE (mph, lower better)", "(a) Intact METR-LA (207 LA Sensors)")
        _bar(axes[0, 1], "crater_20", "crater_mae", "Crater-Region MAE (mph)", "(b) 20% Regional Crater (41 Sensors Dark)")
        _bar(axes[0, 2], "crater_30", "crater_mae", "Crater-Region MAE (mph)", "(c) 30% Regional Crater (62 Sensors Dark)")
        _bar(axes[1, 0], "random_25", "crater_mae", "Dropped-Node MAE (mph)", "(d) Random 25% Sensor Dropout")
        _bar(axes[1, 1], "progressive_drift", "mean_mae", "Overall MAE (mph)", "(e) Progressive Degradation & Drift")

        # (f) Real LA 207-sensor geographic map with 30% Regional Crater visualization
        ax = axes[1, 2]
        d_raw = np.load(Path(REPO_ROOT) / "data" / "real_spatial_v13" / "metr_la_207.npz")
        ll = d_raw["latlon"]
        ds_tmp = load_metrla_windows(max_train=32, max_val=32, max_test=32)
        c0 = set(ds_tmp["craters_30"][0])
        is_c = np.array([i in c0 for i in range(207)])
        ax.scatter(ll[~is_c, 1], ll[~is_c, 0], s=14, c="#4C72B0", alpha=0.8, label="Healthy LA Sensors (145)")
        ax.scatter(ll[is_c, 1], ll[is_c, 0], s=26, c="#C44E52", marker="x", label="30% Crater Example (62)")
        ax.set_xlabel("Longitude (deg)"); ax.set_ylabel("Latitude (deg)")
        ax.set_title("(f) Real METR-LA Physical Sensor Map (207)")
        ax.legend(fontsize=7.3); ax.grid(alpha=0.3)

        fig.suptitle("Exp 58: Real-World METR-LA 2D Liquid Sensor Network (207 Real Lat/Lon Sensors, 80K, n=8)", fontsize=12.2, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp58_real_metrla_liquid_sensor_net.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp58_real_metrla_liquid_sensor_net.pdf")
        plt.close(fig)

    logger.log(f"[Exp58 DONE] Wrote {out_json.name}")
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
    verify_v13_cache_ready()
    logger = MarathonLogger(EXP58_LOG)

    if args.worker_job:
        run_single_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            ds = load_metrla_windows(max_train=64, max_val=32, max_test=32)
            m, _, _ = build_exp58_model("G2_SpatialMasked_Transformer", ds["adj"], ds["coords_norm"], TARGET_PARAMS)
            m = m.to(DEV)
            x = ds["X_train"][:64].to(DEV)
            m(x).pow(2).mean().backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp58")
        if args.smoke:
            for v in MODELS_58_TRAIN:
                run_single_job(v, smoke=True, logger=logger)
        else:
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", v] for v in MODELS_58_TRAIN],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
