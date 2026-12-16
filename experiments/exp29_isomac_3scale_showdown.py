"""
Exp 29 (TNN-VI): 3-Scale Iso-MAC Showdown (8.0K, 24.0K, 64.0K) Across 8 Architectures
(60 Epochs, 3 Val + 10 Test Seeds, 3-Factor Lesion Decomposition, Rev9 Wake Profile,
and Idle-GPU CUDA Graph Latency Benchmark).

Protocol:
  - Scales (all parameter-matched within +/- 1.0%):
      s1_8K  (target =  8,000)
      s3_24K (target = 24,000)
      s4_64K (target = 64,000)
  - 8 Architectures (src/tnn_v6/factory_v6.py):
      1. M1_Pure_Static_GRU
      2. M2_MultiTap_Delay_GRU_Ctrl
      3. M3_IsoMAC_Dilated_TCN          (params +/- 1% AND MACs >= M7)
      4. M4_IsoMAC_Causal_Transformer   (params +/- 1% AND MACs >= M7)
      5. M5_Pure_TNN_VI_StochasticWave
      6. M6_Hybrid_TX_V_Stochastic
      7. M7_Hybrid_TX_VI_StochasticWave
      8. M8_Hybrid_Rev9_VI_Predicated   (lesion-invariant gate + static-shape CUDAGraph)
  - Benchmark: Composite Showdown Stream (get_showdown_stream_loaders, T=20, L_buf=12, d_in=16, d_out=4)
  - Evaluations per trained 10-seed checkpoint:
      (i)  Intact stream: overall, pre, shock (t=10..11), post (t=12..19), lag2, lag5, lag9, train_acc, gen_gap
      (ii) Zero-retraining mid-inference 30% & 50% destruction at t=4 (5 paired masks/seed)
      (iii) On M5..M8: exact same-checkpoint 3-factor decomposition
            M0_P0_T0 -> M1_P0_T0 -> M1_P1_T0 -> M1_P1_T1
      (iv) On M8: per-token wake rate profile intact vs 30%/50% lesion + predicated active vs dense MACs
  - Idle-GPU Wall-Clock Latency Benchmark (batch=256, T=20): Eager vs CUDAGraph + max_abs_diff
  - Resumable checkpoints: results/exp29_<scale>_<model>.json
  - Latency JSON: results/exp29_latency.json
  - Summary JSON: results/exp29_isomac_3scale_showdown.json
  - 2x3 Figure: figures/exp29_isomac_3scale_showdown.png

Usage:
  python experiments/exp29_isomac_3scale_showdown.py --smoke
  python experiments/exp29_isomac_3scale_showdown.py --run --latency --plot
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
    EXP29_MODELS,
    CUDAGraphV6Wrapper,
    build_exp29_model,
    count_params,
    get_showdown_stream_loaders,
    model_macs,
    rev9_macs_breakdown,
    sub_share_v6,
    time_ms,
)

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "v5_v6_marathon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

SCALES: List[Tuple[str, int]] = [
    ("s1_8K", 8000),
    ("s3_24K", 24000),
    ("s4_64K", 64000),
]

SCALE_SHORT: Dict[str, str] = {
    "s1_8K": "8K",
    "s3_24K": "24K",
    "s4_64K": "64K",
}

MODELS: List[str] = list(EXP29_MODELS)

HAS_SIGMA_MAP: Dict[str, bool] = {
    "M1_Pure_Static_GRU": False,
    "M2_MultiTap_Delay_GRU_Ctrl": False,
    "M3_IsoMAC_Dilated_TCN": False,
    "M4_IsoMAC_Causal_Transformer": False,
    "M5_Pure_TNN_VI_StochasticWave": True,
    "M6_Hybrid_TX_V_Stochastic": True,
    "M7_Hybrid_TX_VI_StochasticWave": True,
    "M8_Hybrid_Rev9_VI_Predicated": True,
}

TNN_HYBRID_MODELS = (
    "M5_Pure_TNN_VI_StochasticWave",
    "M6_Hybrid_TX_V_Stochastic",
    "M7_Hybrid_TX_VI_StochasticWave",
    "M8_Hybrid_Rev9_VI_Predicated",
)

SHORT: Dict[str, str] = {
    "M1_Pure_Static_GRU": "M1 GRU",
    "M2_MultiTap_Delay_GRU_Ctrl": "M2 DelayGRU",
    "M3_IsoMAC_Dilated_TCN": "M3 IsoTCN",
    "M4_IsoMAC_Causal_Transformer": "M4 IsoTF",
    "M5_Pure_TNN_VI_StochasticWave": "M5 PureTNN",
    "M6_Hybrid_TX_V_Stochastic": "M6 HybV",
    "M7_Hybrid_TX_VI_StochasticWave": "M7 HybVI",
    "M8_Hybrid_Rev9_VI_Predicated": "M8 Rev9VI",
}

COLS: Dict[str, str] = {
    "M1_Pure_Static_GRU": "#7F8C8D",
    "M2_MultiTap_Delay_GRU_Ctrl": "#95A5A6",
    "M3_IsoMAC_Dilated_TCN": "#2980B9",
    "M4_IsoMAC_Causal_Transformer": "#8E44AD",
    "M5_Pure_TNN_VI_StochasticWave": "#16A085",
    "M6_Hybrid_TX_V_Stochastic": "#E67E22",
    "M7_Hybrid_TX_VI_StochasticWave": "#C0392B",
    "M8_Hybrid_Rev9_VI_Predicated": "#D4AC0D",
}

REF_MODELS: List[str] = [
    "M7_Hybrid_TX_VI_StochasticWave",
    "M8_Hybrid_Rev9_VI_Predicated",
]

COMP_MODELS: List[str] = [
    "M1_Pure_Static_GRU",
    "M2_MultiTap_Delay_GRU_Ctrl",
    "M3_IsoMAC_Dilated_TCN",
    "M4_IsoMAC_Causal_Transformer",
    "M5_Pure_TNN_VI_StochasticWave",
    "M6_Hybrid_TX_V_Stochastic",
]

LESION_STEP: int = 4
LESION_FRACS: Tuple[float, ...] = (0.30, 0.50)
N_LESION_MASKS: int = 5
THERMAL_DISP_SIGMA: float = 0.25

DECOMP_MODES: List[Tuple[str, bool, bool, float]] = [
    ("M0_P0_T0", False, False, 0.0),
    ("M1_P0_T0", True, False, 0.0),
    ("M1_P1_T0", True, True, 0.0),
    ("M1_P1_T1", True, True, THERMAL_DISP_SIGMA),
]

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


def make_model(model_name: str, target: int, sigma_0: float) -> torch.nn.Module:
    ld = get_loaders()
    s0 = float(sigma_0) if HAS_SIGMA_MAP[model_name] else 0.0
    return build_exp29_model(
        model_name=model_name,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        T=int(ld["T"]),
        l_buf=int(ld["l_buf"]),
        sigma_0=s0,
        per_step_readout=True,
    ).to(DEV)


def inspect_model_meta(model_name: str, scale_tag: str, target: int) -> Dict[str, Any]:
    ld = get_loaders()
    T = int(ld["T"])
    m7_ref = build_exp29_model(
        "M7_Hybrid_TX_VI_StochasticWave",
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        T=T,
        l_buf=int(ld["l_buf"]),
        per_step_readout=True,
    )
    m7_macs = float(model_macs(m7_ref, T=T, per_step_readout=True))
    del m7_ref

    m = build_exp29_model(
        model_name,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        T=T,
        l_buf=int(ld["l_buf"]),
        per_step_readout=True,
    )
    n_params = int(count_params(m))
    macs = float(model_macs(m, T=T, per_step_readout=True))
    meta: Dict[str, Any] = {
        "scale": scale_tag,
        "budget_target": int(target),
        "model": model_name,
        "short": SHORT[model_name],
        "has_sigma": bool(HAS_SIGMA_MAP[model_name]),
        "params": n_params,
        "param_err_pct": float(100.0 * (n_params - target) / float(target)),
        "macs": macs,
        "mac_ratio_vs_m7": float(macs / max(1.0, m7_macs)),
        "m7_ref_macs": m7_macs,
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "lesion_step": LESION_STEP,
        "lesion_fracs": list(LESION_FRACS),
        "n_lesion_masks": N_LESION_MASKS,
        "thermal_disp_sigma": THERMAL_DISP_SIGMA,
    }
    if model_name == "M3_IsoMAC_Dilated_TCN":
        meta["channels"] = int(m.C)
        meta["n_repeats"] = int(m.n_repeats)
    elif model_name == "M4_IsoMAC_Causal_Transformer":
        meta["d_model"] = int(m.dm)
        meta["n_heads"] = int(m.nh)
        meta["loops"] = int(m.L)
    elif hasattr(m, "kind"):
        meta["sub_share"] = float(sub_share_v6(m))
        meta["He"] = int(m.He)
        meta["n_elements"] = int(m.core.N)
        meta["d_h"] = int(m.core.dh)
    elif hasattr(m, "core"):
        meta["n_elements"] = int(m.core.N)
        meta["d_h"] = int(m.core.dh)
    del m
    free_cuda()
    return meta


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
    track_wake: bool = False,
) -> Dict[str, Any]:
    model.eval()
    ok = None
    tot = 0
    preds = []
    wake_sum = None
    for xb, yb in loader:
        out = model(xb, return_sequence=True)
        bsz = int(yb.size(0))
        if track_wake and getattr(model, "last_wake", None) is not None:
            w = model.last_wake.detach().double() * float(bsz)
            wake_sum = w if wake_sum is None else wake_sum + w
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += bsz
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
    if track_wake and wake_sum is not None:
        wp = (wake_sum / max(1, tot)).cpu().numpy()
        res["wake_per_t"] = [float(v) for v in wp.tolist()]
    return res


@torch.no_grad()
def eval_lesion_suite(
    model: torch.nn.Module,
    model_name: str,
    ld: Dict[str, Any],
    seed: int,
    intact_overall: float,
    intact_post_lesion: float,
    intact_wake_post: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Evaluates zero-retraining mid-inference 30% & 50% destruction at t >= LESION_STEP
    across 5 deterministic masks per seed.
    - For M1..M4: single standard lesion pass per mask.
    - For M5..M8: exact same-checkpoint 4-stage 3-factor decomposition:
      M0_P0_T0 -> M1_P0_T0 -> M1_P1_T0 -> M1_P1_T1.
    - For M8: also records per-token wake rate under 30% & 50% lesion (M1_P1_T1).
    """
    model.eval()
    shift = int(ld["shift"])
    T = int(ld["T"])
    lag_idx = ld["test_lags"].to(DEV)
    m_lag9_post = lag_idx[:, shift + 2:] == 2
    is_tnn = model_name in TNN_HYBRID_MODELS
    is_rev9 = model_name == "M8_Hybrid_Rev9_VI_Predicated"
    out: Dict[str, Any] = {}

    modes = DECOMP_MODES if is_tnn else [("STD", True, True, 0.0)]

    for frac in LESION_FRACS:
        lpct = int(round(frac * 100))
        by_mode: Dict[str, Dict[str, List[float]]] = {
            mname: {"overall": [], "post_lesion": [], "shock": [], "post": [], "lag9": []}
            for mname, _, _, _ in modes
        }
        wake_acc = np.zeros(T, dtype=np.float64) if is_rev9 else None
        wake_tot = 0

        for k in range(N_LESION_MASKS):
            lseed = 9000 + int(seed) * 10 + k
            for mname, use_mask, use_motion, td_sig in modes:
                ok = None
                tot = 0
                preds = []
                for b_idx, (xb, yb) in enumerate(ld["test"]):
                    if td_sig > 0.0:
                        set_seed(95000 + int(seed) * 1000 + lpct * 10 + k + b_idx * 100000)
                    kwargs: Dict[str, Any] = dict(
                        return_sequence=True,
                        lesion_frac=float(frac),
                        lesion_step=LESION_STEP,
                        lesion_seed=lseed,
                    )
                    if is_tnn:
                        kwargs["mask_dead_senders"] = use_mask
                        kwargs["motion_after_lesion"] = use_motion
                        kwargs["thermal_dispersion_sigma"] = float(td_sig)
                    logits = model(xb, **kwargs)
                    bsz = int(yb.size(0))
                    if is_rev9 and mname == "M1_P1_T1" and getattr(model, "last_wake", None) is not None:
                        wake_acc += model.last_wake.detach().cpu().numpy() * float(bsz)
                        wake_tot += bsz
                    c = (logits.argmax(-1) == yb).float()
                    ok = c.sum(0) if ok is None else ok + c.sum(0)
                    tot += bsz
                    preds.append(c)

                acc = (ok / max(1, tot) * 100.0).cpu().numpy()
                correct = torch.cat(preds, 0)
                by_mode[mname]["overall"].append(float(acc[2:].mean()))
                by_mode[mname]["post_lesion"].append(float(acc[LESION_STEP:].mean()))
                by_mode[mname]["shock"].append(float(acc[shift:shift + 2].mean()))
                by_mode[mname]["post"].append(float(acc[shift + 2:].mean()))
                lag9_v = float(correct[:, shift + 2:][m_lag9_post].mean().item() * 100.0) if m_lag9_post.any() else float("nan")
                by_mode[mname]["lag9"].append(lag9_v)

        if is_tnn:
            for mname, _, _, _ in DECOMP_MODES:
                for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
                    out[f"L{lpct}_{mname}_{mk}"] = float(np.mean(by_mode[mname][mk]))
                out[f"L{lpct}_{mname}_retention"] = float(
                    100.0 * out[f"L{lpct}_{mname}_overall"] / max(1e-6, intact_overall)
                )
                out[f"L{lpct}_{mname}_post_lesion_retention"] = float(
                    100.0 * out[f"L{lpct}_{mname}_post_lesion"] / max(1e-6, intact_post_lesion)
                )

            for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
                m0 = out[f"L{lpct}_M0_P0_T0_{mk}"]
                m1 = out[f"L{lpct}_M1_P0_T0_{mk}"]
                p1 = out[f"L{lpct}_M1_P1_T0_{mk}"]
                t1 = out[f"L{lpct}_M1_P1_T1_{mk}"]
                out[f"L{lpct}_gain_mask_{mk}"] = float(m1 - m0)
                out[f"L{lpct}_gain_motion_{mk}"] = float(p1 - m1)
                out[f"L{lpct}_gain_thermal_{mk}"] = float(t1 - p1)
                out[f"L{lpct}_gain_total_{mk}"] = float(t1 - m0)

            out[f"les{lpct}"] = float(out[f"L{lpct}_M1_P1_T1_overall"])
            out[f"les{lpct}_p1t0"] = float(out[f"L{lpct}_M1_P1_T0_overall"])
            out[f"les{lpct}_post_lesion"] = float(out[f"L{lpct}_M1_P1_T1_post_lesion"])
            out[f"les{lpct}_shock"] = float(out[f"L{lpct}_M1_P1_T1_shock"])
            out[f"les{lpct}_post"] = float(out[f"L{lpct}_M1_P1_T1_post"])
            out[f"les{lpct}_lag9"] = float(out[f"L{lpct}_M1_P1_T1_lag9"])
            out[f"les{lpct}_retention"] = float(out[f"L{lpct}_M1_P1_T1_retention"])
            out[f"les{lpct}_post_lesion_retention"] = float(out[f"L{lpct}_M1_P1_T1_post_lesion_retention"])
        else:
            for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
                val = float(np.mean(by_mode["STD"][mk]))
                out[f"L{lpct}_{mk}"] = val
            out[f"L{lpct}_retention"] = float(100.0 * out[f"L{lpct}_overall"] / max(1e-6, intact_overall))
            out[f"L{lpct}_post_lesion_retention"] = float(
                100.0 * out[f"L{lpct}_post_lesion"] / max(1e-6, intact_post_lesion)
            )
            out[f"les{lpct}"] = float(out[f"L{lpct}_overall"])
            out[f"les{lpct}_post_lesion"] = float(out[f"L{lpct}_post_lesion"])
            out[f"les{lpct}_shock"] = float(out[f"L{lpct}_shock"])
            out[f"les{lpct}_post"] = float(out[f"L{lpct}_post"])
            out[f"les{lpct}_lag9"] = float(out[f"L{lpct}_lag9"])
            out[f"les{lpct}_retention"] = float(out[f"L{lpct}_retention"])
            out[f"les{lpct}_post_lesion_retention"] = float(out[f"L{lpct}_post_lesion_retention"])

        if is_rev9 and wake_acc is not None and wake_tot > 0:
            wp = wake_acc / float(wake_tot)
            out[f"wake_les{lpct}_per_t"] = [float(v) for v in wp.tolist()]
            out[f"wake_les{lpct}_mean"] = float(wp.mean())
            out[f"wake_les{lpct}_pre"] = float(wp[:LESION_STEP].mean())
            out[f"wake_les{lpct}_post"] = float(wp[LESION_STEP:].mean())
            out[f"wake_les{lpct}_shock"] = float(wp[shift:shift + 2].mean())
            if intact_wake_post is not None:
                out[f"wake_les{lpct}_post_delta"] = float(out[f"wake_les{lpct}_post"] - intact_wake_post)
            active_m = float(model_macs(model, T=T, per_step_readout=True, wake_rate=out[f"wake_les{lpct}_mean"]))
            dense_m = float(model_macs(model, T=T, per_step_readout=True, wake_rate=1.0))
            out[f"active_macs_les{lpct}"] = active_m
            out[f"mac_saving_pct_les{lpct}"] = float(100.0 * (1.0 - active_m / max(1.0, dense_m)))

    return out


def fit_one(
    model_name: str,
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
    model = make_model(model_name=model_name, target=target, sigma_0=sigma_0)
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
    model_name: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    ld = get_loaders()
    T = int(ld["T"])
    shift = int(ld["shift"])
    is_rev9 = model_name == "M8_Hybrid_Rev9_VI_Predicated"

    model, best_val, val_traj = fit_one(
        model_name=model_name,
        target=target,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )
    test_res = eval_stream_split(model, ld["test"], ld["test_lags"], shift=shift, lags=ld["lags"], track_wake=is_rev9)
    train_res = eval_stream_split(model, ld["train"], None, shift=shift, lags=ld["lags"], track_wake=False)

    rec: Dict[str, Any] = dict(test_res)
    rec["intact_post_lesion"] = float(np.mean(test_res["acc_per_t"][LESION_STEP:]))
    rec["train_acc"] = float(train_res["overall"])
    rec["train_post"] = float(train_res["post"])
    rec["gen_gap"] = float(train_res["overall"] - test_res["overall"])
    rec["gen_gap_post"] = float(train_res["post"] - test_res["post"])
    rec["val"] = float(best_val)
    rec["val_traj"] = val_traj

    intact_wake_post = None
    if is_rev9 and "wake_per_t" in test_res:
        wp = np.asarray(test_res["wake_per_t"], dtype=np.float64)
        rec["wake_intact_per_t"] = rec.pop("wake_per_t")
        rec["wake_intact_mean"] = float(wp.mean())
        rec["wake_intact_pre"] = float(wp[:LESION_STEP].mean())
        rec["wake_intact_post"] = float(wp[LESION_STEP:].mean())
        rec["wake_intact_shock"] = float(wp[shift:shift + 2].mean())
        intact_wake_post = rec["wake_intact_post"]
        active_m = float(model_macs(model, T=T, per_step_readout=True, wake_rate=rec["wake_intact_mean"]))
        dense_m = float(model_macs(model, T=T, per_step_readout=True, wake_rate=1.0))
        rec["active_macs_intact"] = active_m
        rec["dense_macs"] = dense_m
        rec["mac_saving_pct_intact"] = float(100.0 * (1.0 - active_m / max(1.0, dense_m)))

    rec.update(
        eval_lesion_suite(
            model=model,
            model_name=model_name,
            ld=ld,
            seed=seed,
            intact_overall=float(test_res["overall"]),
            intact_post_lesion=float(rec["intact_post_lesion"]),
            intact_wake_post=intact_wake_post,
        )
    )
    del model
    free_cuda()
    return rec


def benchmark_latency(
    logger: Optional[MarathonLogger] = None,
    batch_size: int = 256,
    T: int = 20,
    n_warmup: int = 20,
    n_iters: int = 100,
    save_json: bool = True,
) -> Dict[str, Any]:
    """
    Idle-GPU wall-clock latency benchmark (batch=256, T=20) across all 8 models x 3 scales:
    PyTorch Eager ms/batch, CUDAGraph ms/batch, speedup, and max_abs_diff.
    """
    if not torch.cuda.is_available():
        msg = "[latency] CUDA not available; skipping latency benchmark"
        if logger:
            logger.log(msg, to_stdout=True)
        return {"cuda_available": False}

    ld = get_loaders()
    d_in = int(ld["d_in"])
    d_out = int(ld["d_out"])
    l_buf = int(ld["l_buf"])
    set_seed(0)
    xb = torch.randn(batch_size, T, d_in, device=DEV)

    out: Dict[str, Any] = {
        "cuda_available": True,
        "gpu_name": torch.cuda.get_device_name(0),
        "batch_size": int(batch_size),
        "T": int(T),
        "n_warmup": int(n_warmup),
        "n_iters": int(n_iters),
        "scales": {},
    }

    for scale_tag, target in SCALES:
        scale_res: Dict[str, Any] = {}
        for mname in MODELS:
            set_seed(0)
            m = build_exp29_model(
                mname, d_in=d_in, d_out=d_out, target=target, T=T, l_buf=l_buf, per_step_readout=True
            ).to(DEV)
            if hasattr(m, "kind") and m.kind == "rev9_vi":
                m.train()
                with torch.no_grad():
                    for _ in range(3):
                        m(xb, return_sequence=True)
            m.eval()

            with torch.no_grad():
                y_ref = m(xb, return_sequence=True).clone()
            eager_ms = time_ms(lambda inp, _m=m: _m(inp, return_sequence=True), xb, n_warmup=n_warmup, n_iters=n_iters)

            cg = CUDAGraphV6Wrapper(m, xb, return_sequence=True)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            cg_ms = time_ms(cg, xb, n_warmup=n_warmup, n_iters=n_iters)

            assert diff < 1e-6, f"CUDAGraph mismatch on {scale_tag}/{mname}: max_abs_diff={diff}"

            rec = {
                "params": int(count_params(m)),
                "macs": float(model_macs(m, T=T, per_step_readout=True)),
                "eager_ms": float(eager_ms),
                "cudagraph_ms": float(cg_ms),
                "speedup": float(eager_ms / max(1e-9, cg_ms)),
                "max_abs_diff": diff,
                "bit_exact": bool(diff == 0.0),
            }
            if hasattr(m, "kind") and m.kind == "rev9_vi":
                bd = rev9_macs_breakdown(m, T=T, per_step_readout=True)
                rec["rev9_wake_rate"] = float(bd["wake_rate"])
                rec["rev9_active_macs"] = float(bd["active_macs"])
                rec["rev9_dense_macs"] = float(bd["dense_macs"])

            scale_res[mname] = rec
            if logger:
                logger.log(
                    f"[latency {scale_tag}] {SHORT[mname]:12s} eager={eager_ms:.3f}ms "
                    f"cg={cg_ms:.3f}ms ({rec['speedup']:.2f}x) diff={diff:.1e}",
                    to_stdout=True,
                )
            del cg, m, y_ref, y_cg
            free_cuda()
        out["scales"][scale_tag] = scale_res

    if save_json:
        atomic_write_json(RESULTS / "exp29_latency.json", out)
        if logger:
            logger.log("Saved results/exp29_latency.json", to_stdout=True)
    return out


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP29 SMOKE TEST START (3 scales x 8 models, 2 epochs + CUDAGraph + 3-factor + Rev9 wake)", to_stdout=True)
    lat = benchmark_latency(logger=logger, batch_size=256, T=20, n_warmup=3, n_iters=10, save_json=False)
    if lat.get("cuda_available"):
        for scale_tag, _ in SCALES:
            for mname in MODELS:
                assert lat["scales"][scale_tag][mname]["bit_exact"], f"Non-exact CUDAGraph on {scale_tag}/{mname}"

    # Verify M8 CUDAGraph under 30% lesion as well
    if torch.cuda.is_available():
        ld = get_loaders()
        xb, _ = next(iter(ld["test"]))
        xb = xb[:64].contiguous()
        for scale_tag, target in SCALES:
            m8 = make_model("M8_Hybrid_Rev9_VI_Predicated", target, 0.35).eval()
            with torch.no_grad():
                y_ref = m8(xb, return_sequence=True, lesion_frac=0.30, lesion_step=4, lesion_seed=9000).clone()
            cg = CUDAGraphV6Wrapper(m8, xb, return_sequence=True, lesion_frac=0.30, lesion_step=4, lesion_seed=9000)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            assert diff == 0.0, f"M8 lesioned CUDAGraph non-exact on {scale_tag}: {diff}"
            del cg, m8, y_ref, y_cg
            free_cuda()
        logger.log("[smoke] M8 lesioned (30%) CUDAGraph bit-exact across all 3 scales (diff=0.0)", to_stdout=True)

    for scale_tag, target in SCALES:
        for mname in MODELS:
            meta = inspect_model_meta(mname, scale_tag, target)
            assert abs(meta["param_err_pct"]) <= 1.0, f"Budget error {scale_tag}/{mname}: {meta}"
            if mname in ("M3_IsoMAC_Dilated_TCN", "M4_IsoMAC_Causal_Transformer"):
                assert 1.00 <= meta["mac_ratio_vs_m7"] <= 1.25, f"Iso-MAC error {scale_tag}/{mname}: {meta}"

            t0 = time.time()
            rec = evaluate_seed(scale_tag, target, mname, lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2)
            dt = time.time() - t0
            for k in ("overall", "shock", "lag9", "les30", "les50", "gen_gap"):
                assert math.isfinite(rec[k]), f"Non-finite {k} on {scale_tag}/{mname}"
            extra = ""
            if mname in TNN_HYBRID_MODELS:
                # Check decomposition additivity
                s_check = (
                    rec["L30_gain_mask_overall"]
                    + rec["L30_gain_motion_overall"]
                    + rec["L30_gain_thermal_overall"]
                    - rec["L30_gain_total_overall"]
                )
                assert abs(s_check) < 1e-6
                extra += f" decomp30=({rec['L30_gain_mask_overall']:+.1f}/{rec['L30_gain_motion_overall']:+.1f}/{rec['L30_gain_thermal_overall']:+.1f})"
            if mname == "M8_Hybrid_Rev9_VI_Predicated":
                assert len(rec["wake_intact_per_t"]) == 20
                assert len(rec["wake_les30_per_t"]) == 20
                extra += f" wake(int={rec['wake_intact_post']:.2f},L30={rec['wake_les30_post']:.2f})"
            logger.log(
                f"  [smoke {scale_tag}] {SHORT[mname]:11s} p={meta['params']:5d} mac={meta['macs']:9,.0f} "
                f"ov={rec['overall']:.2f} L30={rec['les30']:.2f} L50={rec['les50']:.2f}{extra} ({dt:.2f}s)",
                to_stdout=True,
            )
    logger.log("EXP29 SMOKE TEST PASS", to_stdout=True)


def run_all(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logger.log("=== Exp 29 START (3 scales x 8 models, 60 epochs, 3 val + 10 test seeds) ===", to_stdout=True)

    for scale_tag, target in SCALES:
        for mname in MODELS:
            ckpt = RESULTS / f"exp29_{scale_tag}_{mname}.json"
            meta = inspect_model_meta(mname, scale_tag, target)
            assert abs(meta["param_err_pct"]) <= 1.0
            run_condition_resumable(
                ckpt_path=ckpt,
                val_fn=lambda lr, s0, vs, mn=mname, tg=target: fit_one(
                    mn, tg, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False
                )[1],
                test_fn=lambda lr, s0, sd, st=scale_tag, tg=target, mn=mname: evaluate_seed(
                    st, tg, mn, lr, s0, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY
                ),
                has_sigma=HAS_SIGMA_MAP[mname],
                cond_name=f"{scale_tag}/{SHORT[mname]}",
                meta=meta,
                val_seeds=VAL_SEEDS,
                test_seeds=SEEDS_10,
                lr_grid=LR_GRID,
                sigma0_grid=SIGMA0_GRID,
                default_sigma0=0.35,
                logger=logger,
                summary_metric="overall",
            )
    logger.log("=== Exp 29 TRAINING & EVAL COMPLETE ===", to_stdout=True)


def _common_metrics() -> List[str]:
    return [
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
        "les30",
        "les30_post_lesion",
        "les30_shock",
        "les30_post",
        "les30_lag9",
        "les30_retention",
        "les30_post_lesion_retention",
        "les50",
        "les50_post_lesion",
        "les50_shock",
        "les50_post",
        "les50_lag9",
        "les50_retention",
        "les50_post_lesion_retention",
    ]


def _decomp_metrics() -> List[str]:
    keys: List[str] = ["les30_p1t0", "les50_p1t0"]
    for lpct in (30, 50):
        for mname, _, _, _ in DECOMP_MODES:
            for mk in ("overall", "post_lesion", "shock", "post", "lag9", "retention", "post_lesion_retention"):
                keys.append(f"L{lpct}_{mname}_{mk}")
        for mk in ("overall", "post_lesion", "shock", "post", "lag9"):
            keys.append(f"L{lpct}_gain_mask_{mk}")
            keys.append(f"L{lpct}_gain_motion_{mk}")
            keys.append(f"L{lpct}_gain_thermal_{mk}")
            keys.append(f"L{lpct}_gain_total_{mk}")
    return keys


def _rev9_metrics() -> List[str]:
    return [
        "wake_intact_mean",
        "wake_intact_pre",
        "wake_intact_post",
        "wake_intact_shock",
        "active_macs_intact",
        "dense_macs",
        "mac_saving_pct_intact",
        "wake_les30_mean",
        "wake_les30_pre",
        "wake_les30_post",
        "wake_les30_shock",
        "wake_les30_post_delta",
        "active_macs_les30",
        "mac_saving_pct_les30",
        "wake_les50_mean",
        "wake_les50_pre",
        "wake_les50_post",
        "wake_les50_shock",
        "wake_les50_post_delta",
        "active_macs_les50",
        "mac_saving_pct_les50",
    ]


def aggregate(logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for scale_tag, _ in SCALES:
        for mname in MODELS:
            p = RESULTS / f"exp29_{scale_tag}_{mname}.json"
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                raw[(scale_tag, mname)] = json.load(f)

    lat_path = RESULTS / "exp29_latency.json"
    if lat_path.exists():
        with open(lat_path, "r", encoding="utf-8") as f:
            latency_data = json.load(f)
    else:
        latency_data = benchmark_latency(logger=logger, save_json=True)

    common_m = _common_metrics()
    decomp_m = _decomp_metrics()
    rev9_m = _rev9_metrics()
    stat_metrics = ["overall", "shock", "post", "lag9", "les30", "les50", "les30_post_lesion", "les50_post_lesion", "gen_gap"]

    scales_out: Dict[str, Any] = {}
    for scale_tag, target in SCALES:
        per_seed: Dict[str, Dict[str, List[float]]] = {}
        desc: Dict[str, Dict[str, Dict[str, float]]] = {}
        hparams: Dict[str, Dict[str, Any]] = {}
        val_trajs: Dict[str, Dict[str, Any]] = {}
        acc_t_mean: Dict[str, List[float]] = {}
        rev9_wake_profiles: Dict[str, Any] = {}

        for mname in MODELS:
            st = raw[(scale_tag, mname)]
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
            m_list = list(common_m)
            if mname in TNN_HYBRID_MODELS:
                m_list += decomp_m
            if mname == "M8_Hybrid_Rev9_VI_Predicated":
                m_list += rev9_m

            per_seed[mname] = {m: [float(r[m]) for r in seeds_sorted] for m in m_list}
            desc[mname] = {m: describe_10seed(per_seed[mname][m]) for m in m_list}

            meta = st["meta"]
            hp = dict(meta)
            hp.update({
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_obj": float(st["best_obj"]),
                "val_configs": st["val_configs"],
            })
            if latency_data.get("cuda_available") and scale_tag in latency_data.get("scales", {}):
                hp["latency"] = latency_data["scales"][scale_tag].get(mname, {})
            hparams[mname] = hp

            traj_mat = np.array([r["val_traj"] for r in seeds_sorted], dtype=np.float64)
            val_trajs[mname] = {
                "epochs": list(range(DEFAULT_VAL_EVERY, DEFAULT_EPOCHS + 1, DEFAULT_VAL_EVERY)),
                "mean": traj_mat.mean(axis=0).tolist(),
                "sd": (traj_mat.std(axis=0, ddof=1) if traj_mat.shape[0] > 1 else np.zeros(traj_mat.shape[1])).tolist(),
            }
            acc_t_mat = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
            acc_t_mean[mname] = acc_t_mat.mean(axis=0).tolist()

            if mname == "M8_Hybrid_Rev9_VI_Predicated":
                for tag in ("intact", "les30", "les50"):
                    key_pt = f"wake_{tag}_per_t"
                    mat = np.array([r[key_pt] for r in seeds_sorted], dtype=np.float64)
                    rev9_wake_profiles[tag] = {
                        "mean": mat.mean(axis=0).tolist(),
                        "sd": (mat.std(axis=0, ddof=1) if mat.shape[0] > 1 else np.zeros(mat.shape[1])).tolist(),
                    }

        # Paired statistical families: M7 vs competitors and M8 vs competitors (Holm across 6 competitors)
        paired_families: Dict[str, Dict[str, Dict[str, Any]]] = {}
        for ref in REF_MODELS:
            paired_families[ref] = {}
            for m in stat_metrics:
                fam: Dict[str, Dict[str, Any]] = {}
                for comp in COMP_MODELS:
                    res = paired_test_v5(per_seed[ref][m], per_seed[comp][m], tost_margin=1.0)
                    res["label"] = f"{SHORT[ref]} - {SHORT[comp]}"
                    res["ref"] = ref
                    res["comp"] = comp
                    fam[comp] = res
                add_holm(fam, key="p_t", out_key="p_holm")
                add_holm(fam, key="p_pm", out_key="p_pm_holm")
                paired_families[ref][m] = fam

        # Direct comparison M8 vs M7
        m8_vs_m7: Dict[str, Any] = {}
        for m in stat_metrics:
            res = paired_test_v5(
                per_seed["M8_Hybrid_Rev9_VI_Predicated"][m],
                per_seed["M7_Hybrid_TX_VI_StochasticWave"][m],
                tost_margin=1.0,
            )
            res["label"] = "M8 Rev9VI - M7 HybVI"
            m8_vs_m7[m] = res

        # One-sample paired checks on 3-factor decomposition (motion gain & thermal gain) for M5..M8
        decomp_tests: Dict[str, Any] = {}
        for mname in TNN_HYBRID_MODELS:
            decomp_tests[mname] = {}
            for lpct in (30, 50):
                decomp_tests[mname][f"L{lpct}"] = {
                    "motion_overall": paired_test_v5(
                        per_seed[mname][f"L{lpct}_M1_P1_T0_overall"],
                        per_seed[mname][f"L{lpct}_M1_P0_T0_overall"],
                        tost_margin=1.0,
                    ),
                    "motion_post_lesion": paired_test_v5(
                        per_seed[mname][f"L{lpct}_M1_P1_T0_post_lesion"],
                        per_seed[mname][f"L{lpct}_M1_P0_T0_post_lesion"],
                        tost_margin=1.0,
                    ),
                    "thermal_overall": paired_test_v5(
                        per_seed[mname][f"L{lpct}_M1_P1_T1_overall"],
                        per_seed[mname][f"L{lpct}_M1_P1_T0_overall"],
                        tost_margin=1.0,
                    ),
                    "thermal_post_lesion": paired_test_v5(
                        per_seed[mname][f"L{lpct}_M1_P1_T1_post_lesion"],
                        per_seed[mname][f"L{lpct}_M1_P1_T0_post_lesion"],
                        tost_margin=1.0,
                    ),
                }

        # Honest rankings across all 8 architectures per key metric
        rankings: Dict[str, List[Dict[str, Any]]] = {}
        for rm in ("overall", "shock", "post", "lag9", "les30", "les50", "les30_post_lesion", "les50_post_lesion"):
            ordered = sorted(MODELS, key=lambda mn: desc[mn][rm]["mean"], reverse=True)
            rankings[rm] = [
                {
                    "rank": idx + 1,
                    "model": mn,
                    "short": SHORT[mn],
                    "mean": desc[mn][rm]["mean"],
                    "sd": desc[mn][rm]["sd"],
                }
                for idx, mn in enumerate(ordered)
            ]
        # Lowest SD & lowest gen_gap
        rankings["lowest_overall_sd"] = [
            {
                "rank": idx + 1,
                "model": mn,
                "short": SHORT[mn],
                "sd": desc[mn]["overall"]["sd"],
                "mean": desc[mn]["overall"]["mean"],
            }
            for idx, mn in enumerate(sorted(MODELS, key=lambda mn: desc[mn]["overall"]["sd"]))
        ]
        rankings["lowest_gen_gap"] = [
            {
                "rank": idx + 1,
                "model": mn,
                "short": SHORT[mn],
                "gen_gap": desc[mn]["gen_gap"]["mean"],
                "overall": desc[mn]["overall"]["mean"],
            }
            for idx, mn in enumerate(sorted(MODELS, key=lambda mn: abs(desc[mn]["gen_gap"]["mean"])))
        ]

        scales_out[scale_tag] = {
            "budget_target": int(target),
            "hparams": hparams,
            "per_seed": per_seed,
            "desc": desc,
            "paired_families": paired_families,
            "m8_vs_m7": m8_vs_m7,
            "decomp_tests": decomp_tests,
            "rankings": rankings,
            "val_trajs": val_trajs,
            "acc_per_t_mean": acc_t_mean,
            "rev9_wake_profiles": rev9_wake_profiles,
        }

    summary = {
        "experiment": "exp29_isomac_3scale_showdown",
        "benchmark": "composite_showdown_stream",
        "scales_list": [{"tag": t, "target": int(n)} for t, n in SCALES],
        "models": MODELS,
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "lesion_step": LESION_STEP,
        "lesion_fracs": list(LESION_FRACS),
        "n_lesion_masks": N_LESION_MASKS,
        "thermal_disp_sigma": THERMAL_DISP_SIGMA,
        "latency": latency_data,
        "scales": scales_out,
    }
    atomic_write_json(RESULTS / "exp29_isomac_3scale_showdown.json", summary)
    if logger:
        logger.log("Saved results/exp29_isomac_3scale_showdown.json", to_stdout=True)
    return summary


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8.8,
        "axes.titlesize": 10.0,
        "axes.labelsize": 8.8,
    })

    fig = plt.figure(figsize=(21.0, 12.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.30)

    scale_tags = [t for t, _ in SCALES]
    scale_labels = [SCALE_SHORT[t] for t in scale_tags]
    sx = np.arange(len(SCALES))
    mx = np.arange(len(MODELS))
    m_shorts = [SHORT[m] for m in MODELS]
    m_cols = [COLS[m] for m in MODELS]
    n_seeds = float(len(SEEDS_10))

    s8 = summary["scales"]["s1_8K"]
    s24 = summary["scales"]["s3_24K"]
    s64 = summary["scales"]["s4_64K"]

    # (a) Intact overall scaling curve across 8K -> 24K -> 64K for all 8 architectures
    ax = fig.add_subplot(gs[0, 0])
    markers = ["o", "s", "^", "D", "v", "P", "*", "X"]
    lo_a = 100.0
    for mi, mname in enumerate(MODELS):
        mns = np.array([summary["scales"][st]["desc"][mname]["overall"]["mean"] for st in scale_tags], dtype=float)
        ses = np.array([summary["scales"][st]["desc"][mname]["overall"]["sd"] for st in scale_tags], dtype=float) / math.sqrt(n_seeds)
        lo_a = min(lo_a, float((mns - ses).min()))
        lw = 2.2 if mname in REF_MODELS else 1.5
        ms = 7.2 if mname in REF_MODELS else 5.2
        ls = "-" if mname in ("M5_Pure_TNN_VI_StochasticWave", "M6_Hybrid_TX_V_Stochastic", "M7_Hybrid_TX_VI_StochasticWave", "M8_Hybrid_Rev9_VI_Predicated") else "--"
        ax.errorbar(
            sx, mns, yerr=ses, fmt=f"{ls}{markers[mi]}", color=COLS[mname],
            lw=lw, ms=ms, capsize=3, label=SHORT[mname], zorder=4 if mname in REF_MODELS else 3,
        )
    ax.set_xticks(sx)
    ax.set_xticklabels(["8.0K", "24.0K", "64.0K"], fontweight="bold")
    ax.set_ylim(max(0.0, lo_a - 6.0), 102.0)
    ax.set_xlabel("Matched Parameter Budget (+/- 1%)")
    ax.set_ylabel("Intact Overall Accuracy (%, mean +/- SE)")
    ax.set_title("(a) Intact Overall Scaling (8K -> 24K -> 64K)", fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (b) 24K & 64K breakdown of shock & lag9 accuracy across all 8 architectures
    ax = fig.add_subplot(gs[0, 1])
    w = 0.19
    b_specs = [
        ("24K Shock", s24, "shock", -1.5 * w, 0.50, "//"),
        ("24K Lag-9", s24, "lag9", -0.5 * w, 0.50, ".."),
        ("64K Shock", s64, "shock", +0.5 * w, 0.92, None),
        ("64K Lag-9", s64, "lag9", +1.5 * w, 0.92, "xx"),
    ]
    lo_b = 100.0
    for blab, sdata, mkey, xoff, alp, hat in b_specs:
        mns = [sdata["desc"][m][mkey]["mean"] for m in MODELS]
        ses = [sdata["desc"][m][mkey]["sd"] / math.sqrt(n_seeds) for m in MODELS]
        lo_b = min(lo_b, min(m - s for m, s in zip(mns, ses)))
        ax.bar(
            mx + xoff, mns, w, yerr=ses, color=m_cols, edgecolor="k",
            capsize=1.8, alpha=alp, hatch=hat, label=blab,
        )
    ax.set_xticks(mx)
    ax.set_xticklabels(m_shorts, rotation=24, ha="right", fontsize=8.0, fontweight="bold")
    ax.set_ylim(max(0.0, lo_b - 8.0), 108.0)
    ax.set_ylabel("Accuracy (%, mean +/- SE)")
    ax.set_title("(b) 24K & 64K Switch-Shock (t=10..11) & Lag-9 Breakdown", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=7.4, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (c) Zero-retraining 30% & 50% destruction accuracy across scales (8K, 24K, 64K)
    ax = fig.add_subplot(gs[0, 2])
    bw = 0.25
    c_bars = [
        ("8K L30", s8, "les30", -bw, "#5DADE2", 0.72),
        ("24K L30", s24, "les30", 0.0, "#2980B9", 0.88),
        ("64K L30", s64, "les30", +bw, "#1B4F72", 0.95),
    ]
    c_marks = [
        ("8K L50", s8, "les50", -bw, "v", "#F5B041"),
        ("24K L50", s24, "les50", 0.0, "s", "#E67E22"),
        ("64K L50", s64, "les50", +bw, "D", "#C0392B"),
    ]
    lo_c = 100.0
    for clab, sdata, mkey, xoff, col, alp in c_bars:
        mns = [sdata["desc"][m][mkey]["mean"] for m in MODELS]
        ses = [sdata["desc"][m][mkey]["sd"] / math.sqrt(n_seeds) for m in MODELS]
        lo_c = min(lo_c, min(m - s for m, s in zip(mns, ses)))
        ax.bar(mx + xoff, mns, bw, yerr=ses, color=col, edgecolor="k", capsize=1.8, alpha=alp, label=clab, zorder=2)
    for mlab, sdata, mkey, xoff, mk, col in c_marks:
        mns = [sdata["desc"][m][mkey]["mean"] for m in MODELS]
        lo_c = min(lo_c, min(mns))
        ax.scatter(mx + xoff, mns, marker=mk, s=30, color=col, edgecolor="k", linewidths=0.7, label=mlab, zorder=5)
    ax.set_xticks(mx)
    ax.set_xticklabels(m_shorts, rotation=24, ha="right", fontsize=8.0, fontweight="bold")
    ax.set_ylim(max(0.0, lo_c - 8.0), 104.0)
    ax.set_ylabel("Survival Accuracy (%, t >= 4 lesion)")
    ax.set_title("(c) Zero-Retraining 30% (Bars) & 50% (Markers) Destruction", fontweight="bold")
    ax.legend(loc="upper left", ncol=2, fontsize=7.2, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (d) Same-checkpoint Mask + 3D Motion + Thermal Dispersion additive decomposition under 30% loss
    ax = fig.add_subplot(gs[1, 0])
    dx = np.arange(len(TNN_HYBRID_MODELS))
    dw = 0.25
    d_scales = [("s1_8K", -dw, "8K"), ("s3_24K", 0.0, "24K"), ("s4_64K", +dw, "64K")]
    lo_d = 100.0
    for si, (stag, xoff, slabel) in enumerate(d_scales):
        sd = summary["scales"][stag]
        base = np.array([sd["desc"][m]["L30_M0_P0_T0_overall"]["mean"] for m in TNN_HYBRID_MODELS])
        g_mask = np.array([sd["desc"][m]["L30_gain_mask_overall"]["mean"] for m in TNN_HYBRID_MODELS])
        g_mot = np.array([sd["desc"][m]["L30_gain_motion_overall"]["mean"] for m in TNN_HYBRID_MODELS])
        g_th = np.array([sd["desc"][m]["L30_gain_thermal_overall"]["mean"] for m in TNN_HYBRID_MODELS])
        lo_d = min(lo_d, float(base.min()))

        ax.bar(dx + xoff, base, dw, color="#BDC3C7", edgecolor="k", lw=0.7, label="Base (M0_P0_T0)" if si == 0 else None)
        bot1 = base
        ax.bar(dx + xoff, np.maximum(0.0, g_mask), dw, bottom=bot1, color="#3498DB", edgecolor="k", lw=0.7, label="+Mask (M1)" if si == 0 else None)
        bot2 = bot1 + np.maximum(0.0, g_mask)
        ax.bar(dx + xoff, np.maximum(0.0, g_mot), dw, bottom=bot2, color="#27AE60", edgecolor="k", lw=0.7, label="+3D Motion (P1)" if si == 0 else None)
        bot3 = bot2 + np.maximum(0.0, g_mot)
        ax.bar(dx + xoff, np.maximum(0.0, g_th), dw, bottom=bot3, color="#E74C3C", edgecolor="k", lw=0.7, label="+Thermal (T1)" if si == 0 else None)
        final_v = base + g_mask + g_mot + g_th
        for j in range(len(TNN_HYBRID_MODELS)):
            ax.text(dx[j] + xoff, final_v[j] + 0.8, slabel, ha="center", va="bottom", fontsize=6.8, fontweight="bold")
    ax.set_xticks(dx)
    ax.set_xticklabels([SHORT[m] for m in TNN_HYBRID_MODELS], fontsize=8.4, fontweight="bold")
    ax.set_ylim(max(0.0, lo_d - 8.0), 104.0)
    ax.set_ylabel("30%-Lesion Overall Accuracy (%)")
    ax.set_title("(d) 3-Factor Same-Checkpoint Decomposition (L30)", fontweight="bold")
    ax.legend(loc="upper right", ncol=2, fontsize=7.4, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (e) M8_Hybrid_Rev9_VI_Predicated intact vs 30%-lesioned per-token wake profile
    ax = fig.add_subplot(gs[1, 1])
    t_steps = np.arange(20)
    e_cols = {"s1_8K": "#2980B9", "s3_24K": "#27AE60", "s4_64K": "#C0392B"}
    for stag in scale_tags:
        wp_int = np.asarray(summary["scales"][stag]["rev9_wake_profiles"]["intact"]["mean"], dtype=float)
        wp_l30 = np.asarray(summary["scales"][stag]["rev9_wake_profiles"]["les30"]["mean"], dtype=float)
        sl = SCALE_SHORT[stag]
        col = e_cols[stag]
        ax.plot(t_steps, wp_int, "--o", ms=3.5, lw=1.4, color=col, alpha=0.75, label=f"{sl} Intact")
        ax.plot(t_steps, wp_l30, "-s", ms=3.8, lw=1.9, color=col, label=f"{sl} L30 Lesion")
    ax.axvline(LESION_STEP, color="#C0392B", ls=":", lw=1.3, label="Lesion onset (t=4)")
    ax.axvline(10, color="#7F8C8D", ls="-.", lw=1.1, label="Switch shock (t=10)")
    ax.set_xlim(-0.3, 19.3)
    ax.set_ylim(-0.04, 1.22)
    ax.set_xticks(range(0, 20, 2))
    ax.set_xlabel("Time Step t")
    ax.set_ylabel("Per-Token Wake Rate")
    ax.set_title("(e) M8 Rev9-VI Per-Token Wake Rate (Intact vs 30% Lesion)", fontweight="bold")
    ax.legend(loc="upper right", ncol=3, fontsize=6.8, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (f) Idle-GPU CUDA Graph latency (ms/batch, log scale) vs Intact & L30 accuracy at 24K & 64K
    ax = fig.add_subplot(gs[1, 2])
    lat_scales = summary.get("latency", {}).get("scales", {})
    texts = []
    xs_all, ys_all = [], []
    if lat_scales:
        for stag, mk_int, mk_l30, alp, lbl_sfx in [
            ("s3_24K", "o", "D", 0.55, "24K"),
            ("s4_64K", "o", "^", 0.95, "64K"),
        ]:
            sd = summary["scales"][stag]
            lsd = lat_scales.get(stag, {})
            for mname in MODELS:
                if mname not in lsd:
                    continue
                cg_ms = float(lsd[mname]["cudagraph_ms"])
                acc_int = float(sd["desc"][mname]["overall"]["mean"])
                acc_l30 = float(sd["desc"][mname]["les30"]["mean"])
                col = COLS[mname]
                ax.plot([cg_ms, cg_ms], [acc_l30, acc_int], color=col, lw=1.1, alpha=alp * 0.7, zorder=2)
                ax.scatter(
                    cg_ms, acc_int, marker=mk_int, s=55 if stag == "s4_64K" else 36,
                    color=col, edgecolor="k", alpha=alp, zorder=4,
                    label=f"{lbl_sfx} Intact" if mname == MODELS[0] else None,
                )
                ax.scatter(
                    cg_ms, acc_l30, marker=mk_l30, s=46 if stag == "s4_64K" else 30,
                    color=col, edgecolor="k", alpha=alp, zorder=4,
                    label=f"{lbl_sfx} L30" if mname == MODELS[0] else None,
                )
                xs_all.extend([cg_ms, cg_ms])
                ys_all.extend([acc_int, acc_l30])
                if stag == "s4_64K":
                    texts.append(
                        ax.text(
                            cg_ms * 1.05, acc_int + 1.2, f"{SHORT[mname].split()[0]} (64K)",
                            fontsize=7.2, fontweight="bold", color=col,
                            bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.90),
                            zorder=6,
                        )
                    )
                else:
                    texts.append(
                        ax.text(
                            cg_ms * 0.92, acc_l30 - 1.5, f"{SHORT[mname].split()[0]} (24K L30)",
                            fontsize=6.4, color=col, alpha=0.95,
                            bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.88),
                            zorder=5,
                        )
                    )
        ax.set_xscale("log")
        if ys_all:
            ax.set_ylim(max(0.0, min(ys_all) - 10.0), min(105.0, max(ys_all) + 7.0))
        if xs_all:
            ax.set_xlim(min(xs_all) * 0.56, max(xs_all) * 1.85)
        adjust_text(
            texts,
            ax=ax,
            x=xs_all,
            y=ys_all,
            arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.65, alpha=0.80),
            expand=(1.35, 1.48),
            force_text=(0.75, 0.85),
            force_static=(0.35, 0.45),
        )
    ax.set_xlabel("Idle-GPU CUDA Graph Latency (ms/batch, B=256, T=20, log)")
    ax.set_ylabel("Accuracy (%) [Circle=Intact, Triangle/Diamond=L30]")
    ax.set_title("(f) CUDA Graph Latency vs Accuracy Pareto (24K & 64K)", fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=7.2, framealpha=0.95)
    ax.grid(True, which="both", ls="--", alpha=0.32)

    fig.suptitle(
        "Exp 29 (TNN-VI): 3-Scale Iso-MAC Showdown (8K, 24K, 64K) Across 8 Architectures (10 Seeds, 3-Factor Lesion, Rev9 Wake, CUDA Graph)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp29_isomac_3scale_showdown.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    for stag, _ in SCALES:
        sd = summary["scales"][stag]
        print(f"\n==================== SCALE {stag} ====================")
        for mn in MODELS:
            hp = sd["hparams"][mn]
            d = sd["desc"][mn]
            lat = hp.get("latency", {})
            lat_s = f"cg={lat['cudagraph_ms']:.3f}ms" if "cudagraph_ms" in lat else "cg=N/A"
            print(
                f"  {SHORT[mn]:12s} p={hp['params']:5d} mac={hp['macs']:9,.0f} ({hp['mac_ratio_vs_m7']:.2f}x) "
                f"lr*={hp['best_lr']:.0e} s0*={hp['best_sigma0']:.2f} {lat_s} | "
                f"ov={d['overall']['mean']:.2f}+/-{d['overall']['sd']:.2f} "
                f"shk={d['shock']['mean']:.2f} lag9={d['lag9']['mean']:.2f} "
                f"L30={d['les30']['mean']:.2f} L50={d['les50']['mean']:.2f} gap={d['gen_gap']['mean']:+.2f}"
            )
            if mn in TNN_HYBRID_MODELS:
                print(
                    f"    3-factor L30: M0={d['L30_M0_P0_T0_overall']['mean']:.2f} "
                    f"+Mask={d['L30_gain_mask_overall']['mean']:+.2f} "
                    f"+Mot={d['L30_gain_motion_overall']['mean']:+.2f} "
                    f"+Therm={d['L30_gain_thermal_overall']['mean']:+.2f} -> {d['les30']['mean']:.2f}"
                )
            if mn == "M8_Hybrid_Rev9_VI_Predicated":
                print(
                    f"    Rev9 wake: intact={d['wake_intact_mean']['mean']:.3f} (post={d['wake_intact_post']['mean']:.3f}) "
                    f"L30={d['wake_les30_mean']['mean']:.3f} (post={d['wake_les30_post']['mean']:.3f}, delta={d['wake_les30_post_delta']['mean']:+.3f}) "
                    f"activeMAC_int={d['active_macs_intact']['mean']:,.0f} ({d['mac_saving_pct_intact']['mean']:.1f}% saved)"
                )
        for rm in ("overall", "shock", "lag9", "les30", "les50"):
            top3 = ", ".join(f"{r['short']}={r['mean']:.2f}" for r in sd["rankings"][rm][:3])
            print(f"  Top3 [{rm}]: {top3}")
        for ref in REF_MODELS:
            for m in ("overall", "shock", "lag9", "les30", "les50"):
                print(f"  Paired {SHORT[ref]} vs Competitors [{m}]:")
                for comp in COMP_MODELS:
                    tr = sd["paired_families"][ref][m][comp]
                    print(
                        f"    vs {SHORT[comp]:12s}: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} "
                        f"p_holm={tr['p_holm']:.4f} p_w={tr['p_wilcoxon']:.4f} dz={tr['cohen_dz']:+.2f} "
                        f"p_tost={tr['p_tost']:.4f} sd_ratio={tr['sd_ratio']:.3f} p_pm={tr['p_pm']:.4f}"
                    )
        print("  Direct M8 vs M7:")
        for m in ("overall", "shock", "lag9", "les30", "les50"):
            tr = sd["m8_vs_m7"][m]
            print(
                f"    [{m:6s}]: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} p_w={tr['p_wilcoxon']:.4f} "
                f"dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f} p_pm={tr['p_pm']:.4f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification across all 3 scales x 8 models")
    ap.add_argument("--run", action="store_true", help="Run full resumable 10-seed experiment")
    ap.add_argument("--latency", action="store_true", help="Run idle-GPU latency benchmark (batch=256, T=20)")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 figure")
    args = ap.parse_args()

    if not (args.smoke or args.run or args.latency or args.plot):
        args.run = True
        args.latency = True
        args.plot = True

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return
    if args.run:
        run_all(logger)
    if args.latency:
        benchmark_latency(logger=logger, save_json=True)
    if args.plot:
        summary = aggregate(logger)
        plot_results(summary)
        print_summary(summary)


if __name__ == "__main__":
    main()
