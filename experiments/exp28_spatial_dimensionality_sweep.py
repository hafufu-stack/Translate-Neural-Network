"""
Exp 28 (TNN-VI): Spatial Dimensionality Sweep (D in {0, 1, 2, 3, 6} + Free-NxN)
Across 8K & 24K Parameter Budgets (60 Epochs, 3 Val + 10 Test Seeds).

Protocol:
  - Budgets: 8,000 (+/- 1.0%) and 24,000 (+/- 1.0%) parameters
  - Benchmark: Composite Showdown Stream (get_showdown_stream_loaders, T=20, L_buf=12, d_in=16, d_out=4)
  - 6 Spatial Dimension Conditions (using TNN-VI stochastic wave architecture):
      1. D0_NoSpace_FixedMultiTap   (0D: fixed 4-tap ring readout {1,3,6,10}, no spatial coords)
      2. D1_1D_Line                 (1D coordinate line [-L,L]^1 with dynamic motion & steric crowding)
      3. D2_2D_Plane                (2D plane [-L,L]^2)
      4. D3_3D_Space                (3D space [-L,L]^3)
      5. D6_6D_Hyperspace           (6D hyperspace [-L,L]^6)
      6. DFree_NxN_Unconstrained    (unconstrained learnable N x N delay matrix without metric geometry)
  - Evaluations per trained 10-seed checkpoint:
      (i) Intact stream metrics: overall, pre, shock, post, lag2, lag5, lag9, train_acc, gen_gap
      (ii) Zero-retraining mid-inference 30% & 50% element destruction (t >= 4, 5 paired masks/seed):
           M1_P0 (Mask ON, motion OFF) vs M1_P1 (Mask ON, motion ON) vs M1_P1_TD (+ thermal dispersion)
  - Paired tests vs D3_3D_Space (Holm-Bonferroni p_holm, Wilcoxon, Pitman-Morgan, Cohen's dz, TOST +/- 1.0 pt)
  - Resumable checkpoints: results/exp28_<scale>_<dim>.json
  - Summary JSON: results/exp28_spatial_dimensionality_sweep.json
  - 2x3 Figure: figures/exp28_spatial_dimensionality_sweep.png

Usage:
  python experiments/exp28_spatial_dimensionality_sweep.py --smoke
  python experiments/exp28_spatial_dimensionality_sweep.py --run --plot
"""
import argparse
import gc
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn_v5 import (
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_10seed,
    paired_test_v5,
    set_seed,
    train_model_v5,
)
from src.tnn_v5.stats_v5 import run_condition_resumable
from src.tnn_v6 import (
    DIM_MODES_V6,
    CUDAGraphV6Wrapper,
    build_tnn_v6,
    count_params,
    get_showdown_stream_loaders,
    model_macs,
)

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "v5_v6_marathon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGETS: List[Tuple[str, int]] = [("8K", 8000), ("24K", 24000)]

CONDS: List[str] = [
    "D0_NoSpace_FixedMultiTap",
    "D1_1D_Line",
    "D2_2D_Plane",
    "D3_3D_Space",
    "D6_6D_Hyperspace",
    "DFree_NxN_Unconstrained",
]

COND_TO_DIM_KEY: Dict[str, str] = {
    "D0_NoSpace_FixedMultiTap": "D0_FixedMultiTap",
    "D1_1D_Line": "D1_Dynamic1D",
    "D2_2D_Plane": "D2_Dynamic2D",
    "D3_3D_Space": "D3_Dynamic3D",
    "D6_6D_Hyperspace": "D6_Dynamic6D",
    "DFree_NxN_Unconstrained": "Free_NxN",
}

SHORT: Dict[str, str] = {
    "D0_NoSpace_FixedMultiTap": "0D",
    "D1_1D_Line": "1D",
    "D2_2D_Plane": "2D",
    "D3_3D_Space": "3D",
    "D6_6D_Hyperspace": "6D",
    "DFree_NxN_Unconstrained": "Free",
}

COLS: Dict[str, str] = {
    "0D": "#7F8C8D",
    "1D": "#D35400",
    "2D": "#2980B9",
    "3D": "#C0392B",
    "6D": "#8E44AD",
    "Free": "#16A085",
}

REF_COND = "D3_3D_Space"
OTHER_CONDS: List[str] = [c for c in CONDS if c != REF_COND]

LESION_STEP: int = 4
LESION_FRACS: Tuple[float, ...] = (0.30, 0.50)
N_LESION_MASKS: int = 5
THERMAL_DISP_SIGMA: float = 0.25

LESION_MODES: List[Tuple[str, bool, bool, float]] = [
    ("M1_P0", True, False, 0.0),
    ("M1_P1", True, True, 0.0),
    ("M1_P1_TD", True, True, THERMAL_DISP_SIGMA),
]

GEOM_PARAM_SUBSTRS = (
    "tap_logits",
    "raw_p0",
    "raw_speed",
    "ml0",
    "motion_head",
    "mob_raw",
    "raw_delta",
    "delta_qk",
)

_LOADER_CACHE: Optional[Dict[str, Any]] = None


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_loaders() -> Dict[str, Any]:
    global _LOADER_CACHE
    if _LOADER_CACHE is None:
        _LOADER_CACHE = get_showdown_stream_loaders(batch_size=512)
    return _LOADER_CACHE


def make_model(cond: str, target: int, sigma_0: float) -> torch.nn.Module:
    ld = get_loaders()
    dim_key = COND_TO_DIM_KEY[cond]
    s0 = float(sigma_0) if DIM_MODES_V6[dim_key]["has_sigma"] else 0.0
    return build_tnn_v6(
        cond_or_dim=dim_key,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        l_buf=int(ld["l_buf"]),
        sigma_0=s0,
    ).to(DEV)


def inspect_param_breakdown(model: torch.nn.Module) -> Dict[str, Any]:
    total = count_params(model)
    geom = 0
    for name, p in model.named_parameters():
        if p.requires_grad and any(sub in name for sub in GEOM_PARAM_SUBSTRS):
            geom += int(p.numel())
    core = model.core
    ro_hidden = int(core.ro_head[0].out_features)
    return {
        "total_params": int(total),
        "geom_params": int(geom),
        "geom_share_pct": float(100.0 * geom / max(1, total)),
        "n_elements": int(core.N),
        "d_h": int(core.dh),
        "d_r": int(core.d_r),
        "ro_hidden": ro_hidden,
    }


@torch.no_grad()
def eval_stream_val(model: torch.nn.Module, ld: Dict[str, Any]) -> float:
    model.eval()
    ok = None
    tot = 0
    for xb, yb in ld["val"]:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    return float(acc[2:].mean())


@torch.no_grad()
def eval_stream_split(
    model: torch.nn.Module,
    loader,
    lag_tensor: Optional[torch.Tensor],
    shift: int,
    lags: Sequence[int],
) -> Dict[str, Any]:
    model.eval()
    ok = None
    tot = 0
    preds = []
    for xb, yb in loader:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)

    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    res: Dict[str, Any] = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
        "acc_per_t": [float(v) for v in acc.tolist()],
    }
    if lag_tensor is not None:
        correct = torch.cat(preds, 0)
        lag_idx = lag_tensor.to(correct.device)
        for li, lag in enumerate(lags):
            m_post = lag_idx[:, shift + 2:] == li
            res[f"lag{lag}"] = float(correct[:, shift + 2:][m_post].mean().item() * 100.0) if m_post.any() else float("nan")
            m_all = lag_idx[:, 2:] == li
            res[f"lag{lag}_all"] = float(correct[:, 2:][m_all].mean().item() * 100.0) if m_all.any() else float("nan")
    return res


@torch.no_grad()
def eval_lesion_grid(
    model: torch.nn.Module,
    ld: Dict[str, Any],
    seed: int,
    intact_overall: float,
    intact_post_lesion: float,
) -> Dict[str, float]:
    """
    Zero-retraining mid-inference 30% & 50% element destruction at t >= LESION_STEP
    across exact same-checkpoint toggling: M1_P0 vs M1_P1 vs M1_P1_TD.
    Uses 5 deterministic lesion masks per trained seed (identical across all 3 modes).
    """
    model.eval()
    shift = int(ld["shift"])
    lag_idx = ld["test_lags"].to(DEV)
    m_lag9_post = lag_idx[:, shift + 2:] == 2
    out_metrics: Dict[str, float] = {}

    for frac in LESION_FRACS:
        lpct = int(round(frac * 100))
        by_mode: Dict[str, Dict[str, List[float]]] = {
            mname: {"overall": [], "post_lesion": [], "shock": [], "post": [], "lag9": []}
            for mname, _, _, _ in LESION_MODES
        }

        for k in range(N_LESION_MASKS):
            lseed = 9000 + int(seed) * 10 + k
            for mname, use_mask, use_motion, td_sig in LESION_MODES:
                ok = None
                tot = 0
                preds = []
                for b_idx, (xb, yb) in enumerate(ld["test"]):
                    if td_sig > 0.0:
                        set_seed(95000 + int(seed) * 1000 + lpct * 10 + k + b_idx * 100000)
                    out = model(
                        xb,
                        return_sequence=True,
                        lesion_frac=float(frac),
                        lesion_step=LESION_STEP,
                        lesion_seed=lseed,
                        mask_dead_senders=use_mask,
                        motion_after_lesion=use_motion,
                        thermal_dispersion_sigma=float(td_sig),
                    )
                    c = (out.argmax(-1) == yb).float()
                    ok = c.sum(0) if ok is None else ok + c.sum(0)
                    tot += yb.size(0)
                    preds.append(c)

                acc = (ok / max(1, tot) * 100.0).cpu().numpy()
                correct = torch.cat(preds, 0)
                by_mode[mname]["overall"].append(float(acc[2:].mean()))
                by_mode[mname]["post_lesion"].append(float(acc[LESION_STEP:].mean()))
                by_mode[mname]["shock"].append(float(acc[shift:shift + 2].mean()))
                by_mode[mname]["post"].append(float(acc[shift + 2:].mean()))
                lag9_v = float(correct[:, shift + 2:][m_lag9_post].mean().item() * 100.0) if m_lag9_post.any() else float("nan")
                by_mode[mname]["lag9"].append(lag9_v)

        for mname, _, _, _ in LESION_MODES:
            for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
                out_metrics[f"L{lpct}_{mname}_{mk}"] = float(np.mean(by_mode[mname][mk]))
            out_metrics[f"L{lpct}_{mname}_retention"] = float(
                100.0 * out_metrics[f"L{lpct}_{mname}_overall"] / max(1e-6, intact_overall)
            )
            out_metrics[f"L{lpct}_{mname}_post_lesion_retention"] = float(
                100.0 * out_metrics[f"L{lpct}_{mname}_post_lesion"] / max(1e-6, intact_post_lesion)
            )

        for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
            p0 = out_metrics[f"L{lpct}_M1_P0_{mk}"]
            p1 = out_metrics[f"L{lpct}_M1_P1_{mk}"]
            td = out_metrics[f"L{lpct}_M1_P1_TD_{mk}"]
            out_metrics[f"L{lpct}_reroute_gain_{mk}"] = float(p1 - p0)
            out_metrics[f"L{lpct}_td_vs_p1_{mk}"] = float(td - p1)
            out_metrics[f"L{lpct}_td_vs_p0_{mk}"] = float(td - p0)

    return out_metrics


@torch.no_grad()
def measure_delay_stats(model: torch.nn.Module, ld: Dict[str, Any]) -> Dict[str, float]:
    model.eval()
    core = model.core
    xb, _ = next(iter(ld["test"]))
    xb = xb[: min(256, xb.shape[0])]
    B, T, _ = xb.shape
    N = core.N

    if core.pos_mode == "fixed_multitap":
        alpha_tap = F.softmax(core.tap_logits, dim=-1)  # (N, 4)
        taps = torch.tensor(core.fixed_taps, device=xb.device, dtype=alpha_tap.dtype)
        elem_delay = (alpha_tap * taps.unsqueeze(0)).sum(-1)  # (N,)
        return {
            "mean_delay": float(elem_delay.mean().item()),
            "delay_spread": float(elem_delay.std(unbiased=False).item()),
            "delay_span": float((elem_delay.max() - elem_delay.min()).item()),
        }

    st = core.init_state(B)
    ext_all = core.encode(xb)
    off_mask = ~torch.eye(N, dtype=torch.bool, device=xb.device)
    mean_list: List[float] = []
    spread_list: List[float] = []
    span_list: List[float] = []

    for t in range(T):
        st = core.step(st, ext_all[:, t], t_step=t)
        if core.has_geom:
            p = core.box * torch.tanh(st["rawp"] / core.box)
            _, delta = core._delays_from_p(p, st["ml"])
        else:
            hn = core.norm(st["h"])
            dq, dk = core.delta_qk(hn).chunk(2, dim=-1)
            mod = torch.bmm(dq, dk.transpose(1, 2)) / 2.0
            raw_d = core.raw_delta.unsqueeze(0) + 0.5 * mod
            delta = (core.l_buf - 1.001) * torch.sigmoid(raw_d)
        delta_off = delta[:, off_mask]
        mean_list.append(float(delta_off.mean().item()))
        spread_list.append(float(delta_off.std(dim=-1).mean().item()))
        span_list.append(float((delta_off.max(dim=-1).values - delta_off.min(dim=-1).values).mean().item()))

    return {
        "mean_delay": float(np.mean(mean_list)),
        "delay_spread": float(np.mean(spread_list)),
        "delay_span": float(np.mean(span_list)),
    }


def fit_one(
    cond: str,
    target: int,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[torch.nn.Module, float, List[float]]:
    ld = get_loaders()
    set_seed(seed)
    model = make_model(cond=cond, target=target, sigma_0=sigma_0)
    d_out = int(ld["d_out"])

    def loss_fn(m, xb, yb):
        out = m(xb, return_sequence=True)
        return F.cross_entropy(out[:, 2:].reshape(-1, d_out), yb[:, 2:].reshape(-1))

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m):
            s = eval_stream_val(m, ld)
            val_traj.append(s)
            return s
    else:
        val_fn = lambda m: eval_stream_val(m, ld)

    best_val = train_model_v5(
        model=model,
        loader=ld["train"],
        lr=lr,
        epochs=epochs,
        loss_fn=loss_fn,
        val_fn=val_fn,
        val_every=val_every,
    )
    return model, float(best_val), val_traj


def evaluate_seed(
    scale_tag: str,
    target: int,
    cond: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    ld = get_loaders()
    model, best_val, val_traj = fit_one(
        cond=cond,
        target=target,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )
    shift = int(ld["shift"])
    test_res = eval_stream_split(model, ld["test"], ld["test_lags"], shift=shift, lags=ld["lags"])
    train_res = eval_stream_split(model, ld["train"], None, shift=shift, lags=ld["lags"])

    rec: Dict[str, Any] = dict(test_res)
    rec["intact_post_lesion"] = float(np.mean(test_res["acc_per_t"][LESION_STEP:]))
    rec["train_acc"] = float(train_res["overall"])
    rec["train_post"] = float(train_res["post"])
    rec["gen_gap"] = float(train_res["overall"] - test_res["overall"])
    rec["gen_gap_post"] = float(train_res["post"] - test_res["post"])
    rec["val"] = float(best_val)
    rec["val_traj"] = val_traj

    rec.update(measure_delay_stats(model, ld))
    rec.update(
        eval_lesion_grid(
            model=model,
            ld=ld,
            seed=seed,
            intact_overall=float(test_res["overall"]),
            intact_post_lesion=float(rec["intact_post_lesion"]),
        )
    )
    del model
    free_cuda()
    return rec


def verify_cudagraph_dims(logger: MarathonLogger) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if not torch.cuda.is_available():
        logger.log("[cudagraph] CUDA not available; skipping CUDAGraph check", to_stdout=True)
        return {"cuda_available": False}

    ld = get_loaders()
    xb, _ = next(iter(ld["test"]))
    xb = xb[:32].contiguous()
    for scale_tag, target in BUDGETS:
        for cond in CONDS:
            m = make_model(cond, target, 0.35).eval()
            with torch.no_grad():
                y_ref = m(xb, return_sequence=True).clone()
            cg = CUDAGraphV6Wrapper(m, xb, return_sequence=True)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            key = f"{scale_tag}_{SHORT[cond]}"
            out[key] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0)}
            assert diff == 0.0, f"CUDAGraph non-exact on {key}: diff={diff}"
            del cg, m, y_ref, y_cg
            free_cuda()
    logger.log("[cudagraph] All 12 (scale x dim) configurations bit-exact (max_abs_diff=0.0)", to_stdout=True)
    return out


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP28 SMOKE TEST START (8K & 24K, 2 epochs, all 6 dims)", to_stdout=True)
    cg_res = verify_cudagraph_dims(logger)
    assert all(v["bit_exact"] for k, v in cg_res.items() if isinstance(v, dict))

    for scale_tag, target in BUDGETS:
        for cond in CONDS:
            probe = make_model(cond, target, 0.35)
            info = inspect_param_breakdown(probe)
            macs = model_macs(probe, T=20, per_step_readout=True)
            del probe
            free_cuda()
            err = abs(info["total_params"] - target) / float(target)
            assert err <= 0.01, f"Budget error {scale_tag}/{cond}: {info['total_params']} ({err:.4f})"

            t0 = time.time()
            rec = evaluate_seed(scale_tag, target, cond, lr=1e-2, sigma_0=0.35, seed=42, epochs=2, val_every=2)
            dt = time.time() - t0
            for k in ("overall", "lag9", "train_acc", "gen_gap", "L30_M1_P0_overall", "L30_M1_P1_overall", "L50_M1_P1_TD_overall"):
                assert math.isfinite(rec[k]), f"Non-finite {k} on {scale_tag}/{cond}"
            if cond in ("D0_NoSpace_FixedMultiTap", "DFree_NxN_Unconstrained"):
                assert abs(rec["L30_reroute_gain_overall"]) < 1e-6
                assert abs(rec["L50_reroute_gain_overall"]) < 1e-6
            logger.log(
                f"  [smoke {scale_tag}] {SHORT[cond]:4s} params={info['total_params']} "
                f"geom={info['geom_share_pct']:.2f}% dh={info['d_h']} ro={info['ro_hidden']} "
                f"ov={rec['overall']:.2f} gap={rec['gen_gap']:+.2f} "
                f"L30_P1={rec['L30_M1_P1_overall']:.2f} (gain={rec['L30_reroute_gain_overall']:+.2f}) "
                f"macs={macs:.0f} ({dt:.2f}s)",
                to_stdout=True,
            )
    logger.log("EXP28 SMOKE TEST PASS", to_stdout=True)


def run_all(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logger.log("=== Exp 28 START (8K & 24K x 6 dims, 60 epochs, 3 val + 10 test seeds) ===", to_stdout=True)
    verify_cudagraph_dims(logger)

    for scale_tag, target in BUDGETS:
        for cond in CONDS:
            ckpt = RESULTS / f"exp28_{scale_tag}_{cond}.json"
            probe = make_model(cond, target, 0.35)
            info = inspect_param_breakdown(probe)
            macs = model_macs(probe, T=20, per_step_readout=True)
            del probe
            free_cuda()

            n_params = info["total_params"]
            assert abs(n_params - target) / float(target) <= 0.01, f"Param mismatch: {n_params} vs {target}"
            dim_key = COND_TO_DIM_KEY[cond]
            dim_cfg = DIM_MODES_V6[dim_key]
            has_sigma = bool(dim_cfg["has_sigma"])
            meta = {
                "scale": scale_tag,
                "budget_target": int(target),
                "cond": cond,
                "dim_key": dim_key,
                "spatial_dim": int(dim_cfg["spatial_dim"]),
                "pos_mode": str(dim_cfg["pos_mode"]),
                "params": int(n_params),
                "geom_params": int(info["geom_params"]),
                "geom_share_pct": float(info["geom_share_pct"]),
                "n_elements": int(info["n_elements"]),
                "d_h": int(info["d_h"]),
                "d_r": int(info["d_r"]),
                "ro_hidden": int(info["ro_hidden"]),
                "macs": float(macs),
                "epochs": DEFAULT_EPOCHS,
                "val_every": DEFAULT_VAL_EVERY,
                "lesion_step": LESION_STEP,
                "lesion_fracs": list(LESION_FRACS),
                "n_lesion_masks": N_LESION_MASKS,
                "thermal_disp_sigma": THERMAL_DISP_SIGMA,
            }
            run_condition_resumable(
                ckpt_path=ckpt,
                val_fn=lambda lr, s0, vs, cd=cond, tg=target: fit_one(
                    cd, tg, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False
                )[1],
                test_fn=lambda lr, s0, sd, st=scale_tag, tg=target, cd=cond: evaluate_seed(
                    st, tg, cd, lr, s0, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY
                ),
                has_sigma=has_sigma,
                cond_name=f"{scale_tag}/{SHORT[cond]}",
                meta=meta,
                val_seeds=VAL_SEEDS,
                test_seeds=SEEDS_10,
                lr_grid=LR_GRID,
                sigma0_grid=SIGMA0_GRID,
                default_sigma0=0.35,
                logger=logger,
                summary_metric="overall",
            )
    logger.log("=== Exp 28 RUN COMPLETE ===", to_stdout=True)


def _metric_keys() -> List[str]:
    keys = [
        "overall",
        "pre",
        "shock",
        "post",
        "lag2",
        "lag5",
        "lag9",
        "lag2_all",
        "lag5_all",
        "lag9_all",
        "intact_post_lesion",
        "train_acc",
        "train_post",
        "gen_gap",
        "gen_gap_post",
        "val",
        "mean_delay",
        "delay_spread",
        "delay_span",
    ]
    for lpct in (30, 50):
        for mname, _, _, _ in LESION_MODES:
            for mk in ("overall", "post_lesion", "shock", "post", "lag9", "retention", "post_lesion_retention"):
                keys.append(f"L{lpct}_{mname}_{mk}")
        for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
            keys.append(f"L{lpct}_reroute_gain_{mk}")
            keys.append(f"L{lpct}_td_vs_p1_{mk}")
            keys.append(f"L{lpct}_td_vs_p0_{mk}")
    return keys


def aggregate(logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for scale_tag, _ in BUDGETS:
        for cond in CONDS:
            p = RESULTS / f"exp28_{scale_tag}_{cond}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                raw[(scale_tag, cond)] = json.load(f)

    cg_res = verify_cudagraph_dims(logger) if logger is not None else {}
    metrics = _metric_keys()

    scales_out: Dict[str, Any] = {}
    for scale_tag, target in BUDGETS:
        per_seed: Dict[str, Dict[str, List[float]]] = {}
        desc: Dict[str, Dict[str, Dict[str, float]]] = {}
        hparams: Dict[str, Dict[str, Any]] = {}
        val_trajs: Dict[str, Dict[str, Any]] = {}
        acc_t_mean: Dict[str, List[float]] = {}

        for cond in CONDS:
            st = raw[(scale_tag, cond)]
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
            per_seed[cond] = {m: [float(r[m]) for r in seeds_sorted] for m in metrics}
            desc[cond] = {m: describe_10seed(per_seed[cond][m]) for m in metrics}
            meta = st["meta"]
            hparams[cond] = {
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_obj": float(st["best_obj"]),
                "params": int(meta["params"]),
                "geom_params": int(meta["geom_params"]),
                "geom_share_pct": float(meta["geom_share_pct"]),
                "n_elements": int(meta["n_elements"]),
                "d_h": int(meta["d_h"]),
                "d_r": int(meta["d_r"]),
                "ro_hidden": int(meta["ro_hidden"]),
                "macs": float(meta["macs"]),
                "val_configs": st["val_configs"],
            }
            traj_mat = np.array([r["val_traj"] for r in seeds_sorted], dtype=np.float64)
            val_trajs[cond] = {
                "epochs": list(range(DEFAULT_VAL_EVERY, DEFAULT_EPOCHS + 1, DEFAULT_VAL_EVERY)),
                "mean": traj_mat.mean(axis=0).tolist(),
                "sd": (traj_mat.std(axis=0, ddof=1) if traj_mat.shape[0] > 1 else np.zeros(traj_mat.shape[1])).tolist(),
            }
            acc_t_mat = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
            acc_t_mean[cond] = acc_t_mat.mean(axis=0).tolist()

        # Paired tests: D - D3 (5 comparisons per metric family -> Holm-Bonferroni)
        tests_vs_d3: Dict[str, Dict[str, Any]] = {}
        for m in metrics:
            fam: Dict[str, Dict[str, Any]] = {}
            for cond in OTHER_CONDS:
                res = paired_test_v5(per_seed[cond][m], per_seed[REF_COND][m], tost_margin=1.0)
                res["label"] = f"{SHORT[cond]} - 3D"
                res["a"] = cond
                res["b"] = REF_COND
                fam[cond] = res
            add_holm(fam, key="p_t", out_key="p_holm")
            add_holm(fam, key="p_pm", out_key="p_pm_holm")
            tests_vs_d3[m] = fam

        # Identify peak dimension per key metric honestly
        peaks = {}
        for pm in ("overall", "lag9", "L30_M1_P1_overall", "L30_M1_P1_TD_overall", "L50_M1_P1_overall", "L50_M1_P1_TD_overall", "L30_reroute_gain_post_lesion", "L50_reroute_gain_post_lesion"):
            best_c = max(CONDS, key=lambda c: desc[c][pm]["mean"])
            peaks[pm] = {
                "best_cond": best_c,
                "best_short": SHORT[best_c],
                "mean": desc[best_c][pm]["mean"],
                "sd": desc[best_c][pm]["sd"],
            }
        min_gap_c = min(CONDS, key=lambda c: desc[c]["gen_gap"]["mean"])
        peaks["min_gen_gap"] = {
            "best_cond": min_gap_c,
            "best_short": SHORT[min_gap_c],
            "mean": desc[min_gap_c]["gen_gap"]["mean"],
            "sd": desc[min_gap_c]["gen_gap"]["sd"],
        }

        scales_out[scale_tag] = {
            "budget_target": int(target),
            "metrics": metrics,
            "hparams": hparams,
            "per_seed": per_seed,
            "desc": desc,
            "tests_vs_d3": tests_vs_d3,
            "peaks": peaks,
            "val_trajs": val_trajs,
            "acc_per_t_mean": acc_t_mean,
        }

    summary = {
        "experiment": "exp28_spatial_dimensionality_sweep",
        "benchmark": "composite_showdown_stream",
        "budgets": [{"tag": t, "target": int(n)} for t, n in BUDGETS],
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "conditions": CONDS,
        "ref_cond": REF_COND,
        "lesion_step": LESION_STEP,
        "lesion_fracs": list(LESION_FRACS),
        "n_lesion_masks": N_LESION_MASKS,
        "thermal_disp_sigma": THERMAL_DISP_SIGMA,
        "cudagraph_dims": cg_res,
        "scales": scales_out,
    }
    atomic_write_json(RESULTS / "exp28_spatial_dimensionality_sweep.json", summary)
    if logger is not None:
        logger.log("Saved results/exp28_spatial_dimensionality_sweep.json", to_stdout=True)
    return summary


def _sig_star(p_holm: float) -> str:
    if p_holm < 0.001:
        return "***"
    if p_holm < 0.01:
        return "**"
    if p_holm < 0.05:
        return "*"
    return ""


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.2,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.2,
    })

    fig = plt.figure(figsize=(20.0, 11.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33)
    x = np.arange(len(CONDS))
    labels = [SHORT[c] for c in CONDS]
    cols_list = [COLS[SHORT[c]] for c in CONDS]

    s8 = summary["scales"]["8K"]
    s24 = summary["scales"]["24K"]

    # (a) Intact overall & long-lag (lag9) accuracy across dimensions (8K & 24K)
    ax = fig.add_subplot(gs[0, 0])
    w = 0.19
    m8_ov = [s8["desc"][c]["overall"]["mean"] for c in CONDS]
    sd8_ov = [s8["desc"][c]["overall"]["sd"] for c in CONDS]
    m8_l9 = [s8["desc"][c]["lag9"]["mean"] for c in CONDS]
    sd8_l9 = [s8["desc"][c]["lag9"]["sd"] for c in CONDS]
    m24_ov = [s24["desc"][c]["overall"]["mean"] for c in CONDS]
    sd24_ov = [s24["desc"][c]["overall"]["sd"] for c in CONDS]
    m24_l9 = [s24["desc"][c]["lag9"]["mean"] for c in CONDS]
    sd24_l9 = [s24["desc"][c]["lag9"]["sd"] for c in CONDS]

    ax.bar(x - 1.5 * w, m8_ov, w, yerr=sd8_ov, color=cols_list, edgecolor="k", capsize=2, alpha=0.52, label="8K Overall")
    ax.bar(x - 0.5 * w, m8_l9, w, yerr=sd8_l9, color=cols_list, edgecolor="k", capsize=2, alpha=0.35, hatch="//", label="8K Lag-9")
    ax.bar(x + 0.5 * w, m24_ov, w, yerr=sd24_ov, color=cols_list, edgecolor="k", capsize=2, alpha=0.95, label="24K Overall")
    ax.bar(x + 1.5 * w, m24_l9, w, yerr=sd24_l9, color=cols_list, edgecolor="k", capsize=2, alpha=0.72, hatch="..", label="24K Lag-9")

    lo_a = min(min(m8_ov), min(m8_l9), min(m24_ov), min(m24_l9))
    ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9)
    ax.set_ylim(max(0.0, lo_a - 10.0), 113.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("(a) Intact Overall & Lag-9 Accuracy vs Dimension", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=7.6, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (b) 30% & 50% zero-retraining destruction survival across dimensions (8K & 24K)
    ax = fig.add_subplot(gs[0, 1])
    curves_b = [
        ("24K L30 (M1_P1_TD)", s24, "L30_M1_P1_TD_overall", "#2980B9", "-o"),
        ("24K L50 (M1_P1_TD)", s24, "L50_M1_P1_TD_overall", "#C0392B", "-s"),
        ("8K L30 (M1_P1_TD)", s8, "L30_M1_P1_TD_overall", "#2980B9", "--^"),
        ("8K L50 (M1_P1_TD)", s8, "L50_M1_P1_TD_overall", "#C0392B", "--v"),
    ]
    lo_b = 100.0
    for clab, sdata, mkey, col, fmt in curves_b:
        mns = np.array([sdata["desc"][c][mkey]["mean"] for c in CONDS], dtype=float)
        ses = np.array([sdata["desc"][c][mkey]["sd"] for c in CONDS], dtype=float) / math.sqrt(len(SEEDS_10))
        lo_b = min(lo_b, float((mns - ses).min()))
        ax.errorbar(x, mns, yerr=ses, fmt=fmt, ms=5.0, lw=1.8 if "24K" in clab else 1.4, capsize=3, color=col, label=clab)
    # Also show 24K intact reference as faint line
    m24_int = [s24["desc"][c]["overall"]["mean"] for c in CONDS]
    ax.plot(x, m24_int, ":", color="#7F8C8D", lw=1.3, label="24K Intact Ref")
    ax.set_ylim(max(0.0, lo_b - 6.0), 103.0)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Survival Accuracy (%, mean +/- SE)")
    ax.set_title("(b) Zero-Retraining 30% & 50% Lesion Survival", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.5, framealpha=0.94, ncol=2)
    ax.grid(ls="--", alpha=0.35)

    # (c) Isolated same-checkpoint post-lesion rerouting gain (M1_P1 - M1_P0)
    ax = fig.add_subplot(gs[0, 2])
    bw = 0.20
    specs_c = [
        ("8K L30", s8, "L30_reroute_gain_post_lesion", -1.5 * bw, "#3498DB", 0.55),
        ("8K L50", s8, "L50_reroute_gain_post_lesion", -0.5 * bw, "#E67E22", 0.55),
        ("24K L30", s24, "L30_reroute_gain_post_lesion", +0.5 * bw, "#2980B9", 0.92),
        ("24K L50", s24, "L50_reroute_gain_post_lesion", +1.5 * bw, "#C0392B", 0.92),
    ]
    lo_c, hi_c = 0.0, 0.0
    for clab, sdata, mkey, xoff, col, alp in specs_c:
        mns = [sdata["desc"][c][mkey]["mean"] for c in CONDS]
        ses = [sdata["desc"][c][mkey]["sd"] / math.sqrt(len(SEEDS_10)) for c in CONDS]
        lo_c = min(lo_c, min(m - s for m, s in zip(mns, ses)))
        hi_c = max(hi_c, max(m + s for m, s in zip(mns, ses)))
        ax.bar(x + xoff, mns, bw, yerr=ses, color=col, edgecolor="k", capsize=2, alpha=alp, label=clab)
    # Overlay 24K L50 M1_P1_TD - M1_P0 as diamond markers
    td_gain_24_50 = [s24["desc"][c]["L50_td_vs_p0_post_lesion"]["mean"] for c in CONDS]
    ax.scatter(x + 1.5 * bw, td_gain_24_50, marker="D", s=26, color="#F1C40F", edgecolor="k", zorder=5, label="24K L50 (+TD)")
    hi_c = max(hi_c, max(td_gain_24_50))
    lo_c = min(lo_c, min(td_gain_24_50))
    ax.axhline(0.0, color="k", lw=0.9)
    pad_c = max(0.5, 0.20 * (hi_c - lo_c + 1e-3))
    ax.set_ylim(lo_c - pad_c, hi_c + pad_c)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Post-Lesion Gain M1_P1 - M1_P0 (pt)")
    ax.set_title("(c) Isolated Spatial Rerouting Gain (t >= 4)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (d) Train-test generalization gap across dimensions (8K & 24K)
    ax = fig.add_subplot(gs[1, 0])
    w_d = 0.35
    g8_m = [s8["desc"][c]["gen_gap"]["mean"] for c in CONDS]
    g8_s = [s8["desc"][c]["gen_gap"]["sd"] for c in CONDS]
    g24_m = [s24["desc"][c]["gen_gap"]["mean"] for c in CONDS]
    g24_s = [s24["desc"][c]["gen_gap"]["sd"] for c in CONDS]
    ax.bar(x - w_d / 2, g8_m, w_d, yerr=g8_s, color=cols_list, edgecolor="k", capsize=3, alpha=0.52, hatch="//", label="8K (Train - Test)")
    ax.bar(x + w_d / 2, g24_m, w_d, yerr=g24_s, color=cols_list, edgecolor="k", capsize=3, alpha=0.92, label="24K (Train - Test)")
    for i, c in enumerate(CONDS):
        v8 = s8["per_seed"][c]["gen_gap"]
        v24 = s24["per_seed"][c]["gen_gap"]
        ax.scatter(np.full(len(v8), i - w_d / 2), v8, s=9, color="#2C3E50", alpha=0.55, zorder=4)
        ax.scatter(np.full(len(v24), i + w_d / 2), v24, s=9, color="k", alpha=0.65, zorder=4)
    ax.axhline(0.0, color="k", lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.set_ylabel("Train - Test Gap (pt)")
    ax.set_title("(d) Train-Test Generalization Gap (Overfitting Audit)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (e) Geometry parameter share (%) vs readout/hidden width tradeoff at fixed budget
    ax = fig.add_subplot(gs[1, 1])
    gs8 = [s8["hparams"][c]["geom_share_pct"] for c in CONDS]
    gs24 = [s24["hparams"][c]["geom_share_pct"] for c in CONDS]
    ro8 = [s8["hparams"][c]["ro_hidden"] for c in CONDS]
    ro24 = [s24["hparams"][c]["ro_hidden"] for c in CONDS]
    dh8 = s8["hparams"][REF_COND]["d_h"]
    dh24 = s24["hparams"][REF_COND]["d_h"]

    w_e = 0.34
    ax.bar(x - w_e / 2, gs8, w_e, color="#5DADE2", edgecolor="k", alpha=0.82, label="8K Geom Share (%)")
    ax.bar(x + w_e / 2, gs24, w_e, color="#1F618D", edgecolor="k", alpha=0.88, label="24K Geom Share (%)")
    ax.set_ylabel("Delay / Geometry Param Share (%)")
    ax.set_ylim(0.0, max(max(gs8), max(gs24)) * 1.50)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontweight="bold")
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(x, ro8, "--o", color="#E67E22", lw=1.8, ms=5.2, label=f"8K ro_hidden (core d_h={dh8})")
    ax2.plot(x, ro24, "-s", color="#C0392B", lw=1.8, ms=5.2, label=f"24K ro_hidden (core d_h={dh24})")
    ax2.set_ylabel("Readout Hidden Width (ro_hidden)")
    ax2.set_ylim(0.0, max(max(ro8), max(ro24)) * 1.42)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", ncol=2, fontsize=7.1, framealpha=0.95)
    ax.set_title("(e) Geom Param Share (%) vs Width Tradeoff", fontweight="bold")

    # (f) Paired differences vs 3D (D - D3) with 95% CIs, Holm stars, and +/- 1.0 pt TOST band
    ax = fig.add_subplot(gs[1, 2])
    ys = np.arange(len(OTHER_CONDS))[::-1].astype(float) * 2.25
    ax.axvspan(-1.0, 1.0, color="#D5F5E3", alpha=0.70, zorder=0, label="TOST +/-1.0 pt")
    ax.axvline(0.0, color="k", lw=0.9, ls="-", zorder=1)

    forest_specs = [
        ("24K Intact Overall", s24, "overall", "#2C3E50", "o", +0.57),
        ("8K Intact Overall", s8, "overall", "#2980B9", "s", +0.19),
        ("24K L50 (M1_P1_TD)", s24, "L50_M1_P1_TD_overall", "#C0392B", "^", -0.19),
        ("8K L50 (M1_P1_TD)", s8, "L50_M1_P1_TD_overall", "#E67E22", "D", -0.57),
    ]
    texts = []
    for flab, sdata, mkey, col, fmt, yoff in forest_specs:
        for ri, cond in enumerate(OTHER_CONDS):
            tr = sdata["tests_vs_d3"][mkey][cond]
            diff = float(tr["mean_diff"])
            lo, hi = tr["ci95"] if tr["ci95"] else (diff, diff)
            yy = ys[ri] + yoff
            ax.errorbar(
                diff,
                yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt=fmt,
                ms=4.1,
                lw=1.25,
                capsize=2.1,
                color=col,
                label=flab if ri == 0 else None,
                zorder=3,
            )
            star = _sig_star(float(tr["p_holm"]))
            texts.append(
                ax.text(
                    diff,
                    yy + 0.05,
                    f"{diff:+.2f}{star}",
                    fontsize=6.6,
                    color=col,
                    ha="center",
                    va="bottom",
                    fontweight="bold" if star else "normal",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.90),
                    zorder=5,
                )
            )
    ax.set_yticks(ys)
    ax.set_yticklabels([f"{SHORT[c]} - 3D" for c in OTHER_CONDS], fontweight="bold", fontsize=8.8)
    ax.set_ylim(-1.05, ys[0] + 1.15)
    ax.set_xlim(-62.0, 17.5)
    ax.set_xlabel("Paired Difference D - D3 (pt, 95% CI)")
    ax.set_title("(f) Paired Contrasts vs 3D (* p_holm<0.05)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0, framealpha=0.95)
    ax.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(
        texts,
        ax=ax,
        only_move={"texts": "x"},
        expand=(1.10, 1.05),
        force_text=(0.35, 0.0),
    )

    fig.suptitle(
        "Exp 28 (TNN-VI): Spatial Dimensionality Sweep (0D, 1D, 2D, 3D, 6D, Free-NxN) Under Matched Budgets (8K & 24K, 10 Seeds)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp28_spatial_dimensionality_sweep.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    for scale_tag, _ in BUDGETS:
        sd = summary["scales"][scale_tag]
        print(f"\n==================== SCALE {scale_tag} ====================")
        for c in CONDS:
            hp = sd["hparams"][c]
            d_ov = sd["desc"][c]["overall"]
            d_l9 = sd["desc"][c]["lag9"]
            d_gap = sd["desc"][c]["gen_gap"]
            d_l30 = sd["desc"][c]["L30_M1_P1_TD_overall"]
            d_l50 = sd["desc"][c]["L50_M1_P1_TD_overall"]
            g30 = sd["desc"][c]["L30_reroute_gain_post_lesion"]
            g50 = sd["desc"][c]["L50_reroute_gain_post_lesion"]
            print(
                f"  {SHORT[c]:4s} params={hp['params']} geom={hp['geom_share_pct']:.2f}% dh={hp['d_h']} ro={hp['ro_hidden']} "
                f"lr*={hp['best_lr']:.0e} s0*={hp['best_sigma0']:.2f} | "
                f"ov={d_ov['mean']:.2f}+/-{d_ov['sd']:.2f} lag9={d_l9['mean']:.2f}+/-{d_l9['sd']:.2f} "
                f"gap={d_gap['mean']:+.2f} | L30_TD={d_l30['mean']:.2f} L50_TD={d_l50['mean']:.2f} "
                f"reroute30={g30['mean']:+.2f} reroute50={g50['mean']:+.2f}"
            )
        print("  Peaks:", {k: f"{v['best_short']}={v['mean']:.2f}" for k, v in sd["peaks"].items()})
        for m in ("overall", "lag9", "gen_gap", "L30_M1_P1_TD_overall", "L50_M1_P1_TD_overall", "L30_reroute_gain_post_lesion", "L50_reroute_gain_post_lesion"):
            print(f"  Paired vs 3D [{m}]:")
            for c in OTHER_CONDS:
                tr = sd["tests_vs_d3"][m][c]
                print(
                    f"    {SHORT[c]:4s}-3D: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} "
                    f"p_holm={tr['p_holm']:.4f} p_w={tr['p_wilcoxon']:.4f} dz={tr['cohen_dz']:+.2f} "
                    f"p_tost={tr['p_tost']:.4f} sd_ratio={tr['sd_ratio']:.3f} p_pm={tr['p_pm']:.4f}"
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification & CUDAGraph check")
    ap.add_argument("--run", action="store_true", help="Run full resumable 10-seed experiment")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 figure")
    args = ap.parse_args()

    if not (args.smoke or args.run or args.plot):
        args.run = True
        args.plot = True

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return
    if args.run:
        run_all(logger)
    if args.plot:
        summary = aggregate(logger)
        plot_results(summary)
        print_summary(summary)


if __name__ == "__main__":
    main()
