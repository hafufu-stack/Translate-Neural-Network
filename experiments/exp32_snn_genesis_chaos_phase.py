"""
Exp 32 (TNN-VII): SNN-Genesis Surprise-Gated Chaotic Phase Transitions
vs Always-Crystal, Always-Liquid, Deterministic Unfreeze, and White-Gaussian Controls
(8K & 24K, 60 Epochs, 3 Val + 10 Test Seeds).

Protocol:
  - Budgets: 8,000 (+/- 1.0%) and 24,000 (+/- 1.0%) parameters
  - 5 Conditions (src/tnn_v7/spinor_chaos_core.py):
      1. G1_AlwaysStatic_Crystal            (has_sigma=False)
      2. G2_AlwaysDynamic_Liquid            (has_sigma=True)
      3. G3_SurprisePhase_DetUnfreeze_NoChaos (has_sigma=False)
      4. G4_SurprisePhase_WhiteGaussian_Ctrl (has_sigma=True)
      5. G5_SurprisePhase_SNNGenesis_Chaos  (has_sigma=True)
  - Task (src/tnn_v7/benchmarks_v7.py):
      - Composite Rule-Shock & Multi-Lag Spinor-Wave Stream (T=24, shift=12, L_buf=14, d_in=16, d_out=4)
  - Evaluations per test seed:
      - Intact overall (t>=2), pre-shock (t=4..11), shock adaptation (t=12..15), post-shock (t=16..23)
      - Zero-retraining 30% & 50% element destruction at t=4 (averaged across 5 paired masks)
      - Same-checkpoint 4-stage lesion decomposition on G5:
          Frozen Crystal / Mask Only -> +Det Surprise Unfreeze -> +White Gaussian Kick -> +Correlated SNN-Genesis Chaos
      - Per-timestep crystal-to-liquid wake profile g_liq(t) (intact shock vs t=4 lesion)
      - Chaotic oscillator empirical ACF(1..5)
  - VRAM-Capped Parallel Multi-Process GPU Training + Strict Single-Process Idle-GPU Pass:
      - 8K: probe_single_batch_vram(..., vram_budget_gb=12.0, hard_max_workers=3)
      - 24K: probe_single_batch_vram(..., vram_budget_gb=12.0, hard_max_workers=2) (max_workers=2 strictly)
      - Live nvidia-smi guard max_dedicated_vram_gb=12.4
      - Idle-GPU pass AFTER all parallel workers exit: CUDAGraph bit-exact check + Eager/CG ms/batch + Peak VRAM

Usage:
  python experiments/exp32_snn_genesis_chaos_phase.py --smoke
  python experiments/exp32_snn_genesis_chaos_phase.py --single-job 8K G5_SurprisePhase_SNNGenesis_Chaos
  python experiments/exp32_snn_genesis_chaos_phase.py --run --plot
"""
import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn_v7 import (
    CONDITIONS_V7_G,
    CUDAGraphV7Wrapper,
    DEFAULT_CLIP,
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    DEFAULT_WD,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_exp32_model,
    count_params,
    describe_10seed,
    free_cuda,
    get_exp32_shock_loaders,
    get_windows_avail_commit_gb,
    measure_peak_vram_mb,
    model_macs_v7,
    paired_test_v7,
    probe_single_batch_vram,
    run_condition_resumable,
    run_job_queue_parallel,
    set_seed,
    time_ms,
)

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "exp32_chaos_phase.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGETS: List[Tuple[str, int]] = [("8K", 8000), ("24K", 24000)]
BUDGET_MAP: Dict[str, int] = dict(BUDGETS)

CONDS: List[str] = [
    "G1_AlwaysStatic_Crystal",
    "G2_AlwaysDynamic_Liquid",
    "G3_SurprisePhase_DetUnfreeze_NoChaos",
    "G4_SurprisePhase_WhiteGaussian_Ctrl",
    "G5_SurprisePhase_SNNGenesis_Chaos",
]

SHORT: Dict[str, str] = {
    "G1_AlwaysStatic_Crystal": "G1",
    "G2_AlwaysDynamic_Liquid": "G2",
    "G3_SurprisePhase_DetUnfreeze_NoChaos": "G3",
    "G4_SurprisePhase_WhiteGaussian_Ctrl": "G4",
    "G5_SurprisePhase_SNNGenesis_Chaos": "G5",
}

SHORT_LABEL: Dict[str, str] = {
    "G1_AlwaysStatic_Crystal": "G1 Crystal",
    "G2_AlwaysDynamic_Liquid": "G2 Liquid",
    "G3_SurprisePhase_DetUnfreeze_NoChaos": "G3 DetUnf",
    "G4_SurprisePhase_WhiteGaussian_Ctrl": "G4 Gauss",
    "G5_SurprisePhase_SNNGenesis_Chaos": "G5 SNN-Chaos",
}

COLS: Dict[str, str] = {
    "G1": "#7F8C8D",
    "G2": "#2980B9",
    "G3": "#E67E22",
    "G4": "#8E44AD",
    "G5": "#C0392B",
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("G5_SurprisePhase_SNNGenesis_Chaos", "G1_AlwaysStatic_Crystal", "G5 vs G1"),
    ("G5_SurprisePhase_SNNGenesis_Chaos", "G2_AlwaysDynamic_Liquid", "G5 vs G2"),
    ("G5_SurprisePhase_SNNGenesis_Chaos", "G3_SurprisePhase_DetUnfreeze_NoChaos", "G5 vs G3"),
    ("G5_SurprisePhase_SNNGenesis_Chaos", "G4_SurprisePhase_WhiteGaussian_Ctrl", "G5 vs G4"),
    ("G4_SurprisePhase_WhiteGaussian_Ctrl", "G3_SurprisePhase_DetUnfreeze_NoChaos", "G4 vs G3"),
    ("G3_SurprisePhase_DetUnfreeze_NoChaos", "G1_AlwaysStatic_Crystal", "G3 vs G1"),
]

LESION_SEEDS: Tuple[int, ...] = (999, 1001, 1002, 1003, 1004)
LESION_STEP: int = 4

DECOMP_STAGES: List[Tuple[str, str]] = [
    ("S1_FrozenCrystal_MaskOnly", "1. Frozen\nCrystal"),
    ("S2_DetSurpriseUnfreeze", "2. +Det\nUnfreeze"),
    ("S3_WhiteGaussianKick", "3. +White\nGauss"),
    ("S4_SNNGenesisChaos", "4. +SNN\nChaos"),
]

METRICS: List[str] = [
    "overall",
    "pre",
    "shock",
    "post",
    "lesion30_overall",
    "lesion30_post",
    "lesion30_post_shock",
    "lesion50_overall",
    "lesion50_post",
    "lesion50_post_shock",
    "g_liq_pre",
    "g_liq_shock",
    "g_liq_post",
    "g_liq_lesion30",
    "g_liq_lesion50",
    "mean_delay",
    "delay_spread",
]

_LOADER_CACHE: Optional[Dict[str, Any]] = None


def get_loaders() -> Dict[str, Any]:
    global _LOADER_CACHE
    if _LOADER_CACHE is None:
        _LOADER_CACHE = get_exp32_shock_loaders(batch_size=512)
    return _LOADER_CACHE


def make_model(cond: str, target: int, sigma_0: Optional[float] = None) -> nn.Module:
    ld = get_loaders()
    s0 = float(sigma_0) if (sigma_0 is not None and CONDITIONS_V7_G[cond]["has_sigma"]) else None
    return build_exp32_model(
        cond=cond,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        l_buf=int(ld["l_buf"]),
        sigma_0=s0,
    ).to(DEV)


def train_model_v7(
    model: nn.Module,
    loader,
    lr: float,
    epochs: int,
    loss_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor], torch.Tensor],
    val_fn: Callable[[nn.Module], float],
    val_every: int = DEFAULT_VAL_EVERY,
    wd: float = DEFAULT_WD,
    clip: float = DEFAULT_CLIP,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    best = -1e9
    best_sd = None
    diverged = False
    has_set_epoch = hasattr(model, "set_epoch")

    for ep in range(epochs):
        if has_set_epoch:
            model.set_epoch(ep, epochs)
        model.train()
        last_loss = None
        for xb, yb in loader:
            xb = xb.to(DEV, non_blocking=True)
            yb = yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model, xb, yb)
            last_loss = loss
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
        if diverged or (last_loss is not None and not torch.isfinite(last_loss.detach())):
            diverged = True
            break
        sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            model.eval()
            with torch.no_grad():
                s = float(val_fn(model))
            if math.isfinite(s) and s >= best:
                best = s
                best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    elif diverged:
        best = -1e6
    if has_set_epoch:
        model.set_epoch(epochs, epochs)
    model.eval()
    return best


@torch.no_grad()
def eval_stream_val(model: nn.Module, ld: Dict[str, Any]) -> float:
    model.eval()
    ok = None
    tot = 0
    for xb, yb in ld["val"]:
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    return float(acc[2:].mean())


@torch.no_grad()
def _eval_test_pass(
    model: nn.Module,
    ld: Dict[str, Any],
    lesion_frac: float = 0.0,
    lesion_seed: int = 999,
    reconfig_on: bool = True,
    freeze_geom: bool = False,
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    ok = None
    tot = 0
    gate_sum = None
    for xb, yb in ld["test"]:
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        out = model(
            xb,
            return_sequence=True,
            lesion_frac=float(lesion_frac),
            lesion_step=LESION_STEP,
            lesion_seed=int(lesion_seed),
            reconfig_on=bool(reconfig_on),
            freeze_geom=bool(freeze_geom),
        )
        c = (out.argmax(-1) == yb).float()
        bs = int(yb.size(0))
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        g_t = model.last_gate_traj.detach().float() * float(bs)
        gate_sum = g_t if gate_sum is None else gate_sum + g_t
        tot += bs
    acc_t = (ok / max(1, tot) * 100.0).cpu().numpy()
    g_t_avg = (gate_sum / max(1, tot)).cpu().numpy()
    return acc_t, g_t_avg


@torch.no_grad()
def _eval_lesion_avg(
    model: nn.Module,
    ld: Dict[str, Any],
    seed: int,
    lesion_frac: float,
    reconfig_on: bool = True,
    freeze_geom: bool = False,
    stage_tag: int = 0,
) -> Dict[str, Any]:
    acc_runs = []
    gate_runs = []
    for li, ls in enumerate(LESION_SEEDS):
        set_seed(int(seed) * 10000 + int(round(lesion_frac * 100)) * 100 + stage_tag * 17 + li)
        acc_t, g_t = _eval_test_pass(
            model,
            ld,
            lesion_frac=lesion_frac,
            lesion_seed=ls,
            reconfig_on=reconfig_on,
            freeze_geom=freeze_geom,
        )
        acc_runs.append(acc_t)
        gate_runs.append(g_t)
    acc_mean = np.mean(acc_runs, axis=0)
    gate_mean = np.mean(gate_runs, axis=0)
    return {
        "overall": float(acc_mean[2:].mean()),
        "post_lesion": float(acc_mean[LESION_STEP:].mean()),
        "post_shock": float(acc_mean[int(ld["shift"]) + 4:].mean()),
        "g_liq_mean": float(gate_mean[LESION_STEP:].mean()),
        "acc_per_t": [float(v) for v in acc_mean.tolist()],
        "g_liq_per_t": [float(v) for v in gate_mean.tolist()],
    }


def _compute_acf_1_to_5(z_seq: torch.Tensor) -> List[float]:
    """Computes empirical temporal autocorrelation ACF(tau) for tau=1..5 on (B, T, N, 3)."""
    zc = z_seq - z_seq.mean()
    acfs: List[float] = []
    for tau in range(1, 6):
        a = zc[:, :-tau]
        b = zc[:, tau:]
        denom = torch.sqrt((a.pow(2).sum()) * (b.pow(2).sum())).clamp(min=1e-12)
        acfs.append(float((a * b).sum() / denom))
    return acfs


@torch.no_grad()
def measure_dynamics_and_acf(model: nn.Module, ld: Dict[str, Any], cond: str, seed: int) -> Dict[str, Any]:
    model.eval()
    xb, _ = next(iter(ld["test"]))
    xb = xb[: min(256, xb.shape[0])].to(DEV)
    core = model.core
    B, T, _ = xb.shape
    st = core.init_state(B)
    ext_all = core.encode(xb)
    N = core.N
    off_mask = ~torch.eye(N, dtype=torch.bool, device=xb.device)

    mean_list: List[float] = []
    spread_list: List[float] = []
    z_seq_list: List[torch.Tensor] = []

    for t in range(T):
        st = core.step(st, ext_all[:, t], t_step=t)
        p = core.box * torch.tanh(st["rawp"] / core.box)
        _, delta = core._delays_from_p(p, st["ml"])
        delta_off = delta[:, off_mask]
        mean_list.append(float(delta_off.mean().item()))
        spread_list.append(float(delta_off.std(dim=-1).mean().item()))
        z_seq_list.append(st["z_chaos"])

    z_seq = torch.stack(z_seq_list, dim=1)  # (B, T, N, 3)
    chaos_acf = _compute_acf_1_to_5(z_seq)

    if cond == "G5_SurprisePhase_SNNGenesis_Chaos":
        kick_acf = list(chaos_acf)
    elif cond in ("G2_AlwaysDynamic_Liquid", "G4_SurprisePhase_WhiteGaussian_Ctrl"):
        set_seed(int(seed) * 100 + 77)
        kick_acf = _compute_acf_1_to_5(torch.randn_like(z_seq))
    else:
        kick_acf = [0.0] * 5

    return {
        "mean_delay": float(np.mean(mean_list)),
        "delay_spread": float(np.mean(spread_list)),
        "chaos_acf_1_5": chaos_acf,
        "kick_acf_1_5": kick_acf,
    }


@torch.no_grad()
def eval_4stage_lesion_decomp(model: nn.Module, ld: Dict[str, Any], seed: int) -> Dict[str, Any]:
    """
    Same-checkpoint 4-stage lesion decomposition on a trained G5 model at t=4 (30% & 50% destruction):
      S1: Frozen Crystal / Mask Only (reconfig_on=True, freeze_geom=True)
      S2: +Det Surprise Unfreeze       (reconfig_on=True, freeze_geom=False, phase_mode="surprise_det")
      S3: +White Gaussian Kick         (reconfig_on=True, freeze_geom=False, phase_mode="surprise_gauss")
      S4: +Correlated SNN-Genesis Chaos(reconfig_on=True, freeze_geom=False, phase_mode="surprise_chaos")
    Also records S0_RawMask_NoReconfig (reconfig_on=False, freeze_geom=True) in JSON for reference.
    """
    core = model.core
    orig_phase = core.phase_mode
    out: Dict[str, Any] = {}
    try:
        for frac, ftag in ((0.30, "L30"), (0.50, "L50")):
            f_rec: Dict[str, Any] = {}
            core.phase_mode = orig_phase
            f_rec["S0_RawMask_NoReconfig"] = _eval_lesion_avg(
                model, ld, seed, frac, reconfig_on=False, freeze_geom=True, stage_tag=0
            )["post_lesion"]
            f_rec["S1_FrozenCrystal_MaskOnly"] = _eval_lesion_avg(
                model, ld, seed, frac, reconfig_on=True, freeze_geom=True, stage_tag=1
            )["post_lesion"]
            core.phase_mode = "surprise_det"
            f_rec["S2_DetSurpriseUnfreeze"] = _eval_lesion_avg(
                model, ld, seed, frac, reconfig_on=True, freeze_geom=False, stage_tag=2
            )["post_lesion"]
            core.phase_mode = "surprise_gauss"
            f_rec["S3_WhiteGaussianKick"] = _eval_lesion_avg(
                model, ld, seed, frac, reconfig_on=True, freeze_geom=False, stage_tag=3
            )["post_lesion"]
            core.phase_mode = "surprise_chaos"
            f_rec["S4_SNNGenesisChaos"] = _eval_lesion_avg(
                model, ld, seed, frac, reconfig_on=True, freeze_geom=False, stage_tag=4
            )["post_lesion"]
            out[ftag] = f_rec
    finally:
        core.phase_mode = orig_phase
    return out


def fit_one(
    cond: str,
    target: int,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[nn.Module, float, List[float]]:
    ld = get_loaders()
    set_seed(seed)
    model = make_model(cond=cond, target=target, sigma_0=sigma_0)
    d_out = int(ld["d_out"])

    def loss_fn(m: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        out = m(xb, return_sequence=True)
        return F.cross_entropy(out[:, 2:].reshape(-1, d_out), yb[:, 2:].reshape(-1))

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m: nn.Module) -> float:
            s = float(eval_stream_val(m, ld))
            val_traj.append(s)
            return s
    else:
        def val_fn(m: nn.Module) -> float:
            return float(eval_stream_val(m, ld))

    best_val = train_model_v7(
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
    shift = int(ld["shift"])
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

    set_seed(int(seed) * 10000 + 1)
    acc_t, g_shock = _eval_test_pass(model, ld, lesion_frac=0.0)

    l30 = _eval_lesion_avg(model, ld, seed, lesion_frac=0.30, reconfig_on=True, freeze_geom=False, stage_tag=10)
    l50 = _eval_lesion_avg(model, ld, seed, lesion_frac=0.50, reconfig_on=True, freeze_geom=False, stage_tag=20)
    dyn = measure_dynamics_and_acf(model, ld, cond, seed)

    rec: Dict[str, Any] = {
        "overall": float(acc_t[2:].mean()),
        "pre": float(acc_t[4:shift].mean()),
        "shock": float(acc_t[shift:shift + 4].mean()),      # t = 12..15 adaptation window
        "post": float(acc_t[shift + 4:].mean()),            # t = 16..23 post-shock
        "acc_per_t": [float(v) for v in acc_t.tolist()],
        "g_liq_shock_per_t": [float(v) for v in g_shock.tolist()],
        "g_liq_pre": float(g_shock[2:shift].mean()),
        "g_liq_shock": float(g_shock[shift:shift + 4].mean()),
        "g_liq_post": float(g_shock[shift + 4:].mean()),
        "lesion30_overall": l30["overall"],
        "lesion30_post": l30["post_lesion"],
        "lesion30_post_shock": l30["post_shock"],
        "lesion30_acc_per_t": l30["acc_per_t"],
        "g_liq_lesion30": l30["g_liq_mean"],
        "g_liq_lesion30_per_t": l30["g_liq_per_t"],
        "lesion50_overall": l50["overall"],
        "lesion50_post": l50["post_lesion"],
        "lesion50_post_shock": l50["post_shock"],
        "lesion50_acc_per_t": l50["acc_per_t"],
        "g_liq_lesion50": l50["g_liq_mean"],
        "g_liq_lesion50_per_t": l50["g_liq_per_t"],
        "val": float(best_val),
        "val_traj": val_traj,
    }
    rec.update(dyn)
    if cond == "G5_SurprisePhase_SNNGenesis_Chaos":
        rec["lesion_decomp"] = eval_4stage_lesion_decomp(model, ld, seed)

    del model
    free_cuda()
    return rec


def ckpt_path_for(scale_tag: str, cond: str) -> Path:
    return RESULTS / f"exp32_{scale_tag}_{cond}.json"


def run_single_job(scale_tag: str, cond: str, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    assert scale_tag in BUDGET_MAP, f"Unknown scale: {scale_tag}"
    assert cond in CONDS, f"Unknown cond: {cond}"

    target = BUDGET_MAP[scale_tag]
    ld = get_loaders()
    has_sigma = bool(CONDITIONS_V7_G[cond]["has_sigma"])
    probe = make_model(cond=cond, target=target, sigma_0=0.35 if has_sigma else None)
    n_params = count_params(probe)
    macs = model_macs_v7(probe, T=int(ld["T"]), per_step_readout=True)
    del probe
    free_cuda()

    err = abs(n_params - target) / float(target)
    assert err <= 0.01, f"Param budget mismatch for {scale_tag}/{cond}: {n_params} vs {target}"

    meta = {
        "scale": scale_tag,
        "budget_target": int(target),
        "cond": cond,
        "params": int(n_params),
        "macs": float(macs),
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "l_buf": int(ld["l_buf"]),
        "T": int(ld["T"]),
        "shift": int(ld["shift"]),
        "lesion_step": LESION_STEP,
        "lesion_seeds": list(LESION_SEEDS),
        "primary_metric": "overall",
    }
    log = logger if logger is not None else MarathonLogger(LOG_PATH)
    return run_condition_resumable(
        ckpt_path=ckpt_path_for(scale_tag, cond),
        val_fn=lambda lr, s0, vs: fit_one(cond, target, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False)[1],
        test_fn=lambda lr, s0, sd: evaluate_seed(scale_tag, target, cond, lr, s0, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY),
        has_sigma=has_sigma,
        cond_name=f"{scale_tag}/{SHORT[cond]}",
        meta=meta,
        val_seeds=VAL_SEEDS,
        test_seeds=SEEDS_10,
        lr_grid=LR_GRID,
        sigma0_grid=SIGMA0_GRID,
        default_sigma0=0.35,
        higher_is_better=True,
        logger=log,
        summary_metric="overall",
    )


def run_smoke_worker(scale_tag: str, cond: str, out_json: Path) -> None:
    t0 = time.time()
    target = BUDGET_MAP[scale_tag]
    rec = evaluate_seed(scale_tag, target, cond, lr=1e-2, sigma_0=0.35, seed=42, epochs=2, val_every=2)
    payload = {
        "scale": scale_tag,
        "cond": cond,
        "overall": float(rec["overall"]),
        "lesion30_post": float(rec["lesion30_post"]),
        "lesion50_post": float(rec["lesion50_post"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(out_json, payload)
    print(
        f"[smoke-worker] {scale_tag}/{SHORT[cond]} overall={payload['overall']:.2f} "
        f"L30={payload['lesion30_post']:.2f} L50={payload['lesion50_post']:.2f} ({payload['elapsed_sec']:.2f}s)"
    )


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP32 SMOKE TEST START (10 param budgets + 2-ep G5 eval + 4-stage decomp + 2-worker parallel test)", to_stdout=True)

    for scale_tag, target in BUDGETS:
        ld = get_loaders()
        for cond in CONDS:
            m = make_model(cond, target, sigma_0=0.35)
            n_p = count_params(m)
            mac = model_macs_v7(m, T=int(ld["T"]), per_step_readout=True)
            del m
            err = abs(n_p - target) / float(target)
            assert err <= 0.01, f"Budget error {scale_tag}/{cond}: {n_p} ({err:.4f})"
            assert mac > 0.0
    free_cuda()
    logger.log("  [smoke] All 10 parameter budgets within +/-1.0% OK", to_stdout=True)

    t0 = time.time()
    rec = evaluate_seed(
        "8K",
        8000,
        "G5_SurprisePhase_SNNGenesis_Chaos",
        lr=1e-2,
        sigma_0=0.35,
        seed=42,
        epochs=2,
        val_every=2,
    )
    assert math.isfinite(rec["overall"]) and math.isfinite(rec["lesion30_post"]) and math.isfinite(rec["lesion50_post"])
    assert len(rec["acc_per_t"]) == 24 and len(rec["g_liq_shock_per_t"]) == 24
    assert len(rec["chaos_acf_1_5"]) == 5 and 0.20 <= rec["chaos_acf_1_5"][0] <= 0.90
    assert "lesion_decomp" in rec and "L30" in rec["lesion_decomp"] and "L50" in rec["lesion_decomp"]
    logger.log(
        f"  [smoke] 8K/G5 2-ep: overall={rec['overall']:.2f}% L30={rec['lesion30_post']:.2f}% "
        f"L50={rec['lesion50_post']:.2f}% ACF(1)={rec['chaos_acf_1_5'][0]:.3f} ({time.time() - t0:.2f}s)",
        to_stdout=True,
    )

    smoke_a = RESULTS / "_smoke_exp32_a.json"
    smoke_b = RESULTS / "_smoke_exp32_b.json"
    for p in (smoke_a, smoke_b):
        if p.exists():
            p.unlink()

    try:
        jobs = [
            ["--smoke-worker", "8K", "G4_SurprisePhase_WhiteGaussian_Ctrl", "--smoke-out", str(smoke_a)],
            ["--smoke-worker", "8K", "G5_SurprisePhase_SNNGenesis_Chaos", "--smoke-out", str(smoke_b)],
        ]
        res_pool = run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=jobs,
            max_workers=2,
            min_avail_commit_gb=2.0,
            logger=logger,
        )
        assert len(res_pool) == 2 and smoke_a.exists() and smoke_b.exists()
        with open(smoke_a, "r", encoding="utf-8") as f:
            da = json.load(f)
        with open(smoke_b, "r", encoding="utf-8") as f:
            db = json.load(f)
        assert math.isfinite(da["overall"]) and math.isfinite(db["overall"])
        logger.log(
            f"  [smoke] parallel dispatcher OK: G4={da['overall']:.2f}% G5={db['overall']:.2f}%",
            to_stdout=True,
        )
    finally:
        for p in (smoke_a, smoke_b):
            if p.exists():
                p.unlink()

    logger.log("EXP32 SMOKE TEST PASS", to_stdout=True)


def _probe_exp32_scale_vram(scale_tag: str, hard_max: int, logger: MarathonLogger) -> Dict[str, Any]:
    target = BUDGET_MAP[scale_tag]
    ld = get_loaders()
    xb, yb = next(iter(ld["train"]))

    def _step() -> None:
        m = make_model("G5_SurprisePhase_SNNGenesis_Chaos", target, sigma_0=0.35)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x_d = xb.to(DEV, non_blocking=True)
        y_d = yb.to(DEV, non_blocking=True)
        out = m(x_d, return_sequence=True)
        loss = F.cross_entropy(out[:, 2:].reshape(-1, int(ld["d_out"])), y_d[:, 2:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        del m, opt, out, loss, x_d, y_d

    return probe_single_batch_vram(
        probe_fn=_step,
        vram_budget_gb=12.0,
        hard_max_workers=hard_max,
        logger=logger,
        label=f"Exp32-{scale_tag}",
    )


def run_parallel_training(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    avail_gb = get_windows_avail_commit_gb()
    logger.log(
        f"=== Exp 32 Step 1: VRAM-Capped Parallel GPU Training (avail_commit={avail_gb:.2f} GB, cap<=12.5 GB) ===",
        to_stdout=True,
    )

    for scale_tag, _ in BUDGETS:
        jobs: List[List[str]] = []
        skipped = 0
        for cond in CONDS:
            p = ckpt_path_for(scale_tag, cond)
            if p.exists():
                try:
                    with open(p, "r", encoding="utf-8") as f:
                        st = json.load(f)
                    if st.get("completed") and len(st.get("seeds", [])) >= len(SEEDS_10):
                        skipped += 1
                        continue
                except Exception:
                    pass
            jobs.append(["--single-job", scale_tag, cond])

        logger.log(
            f"[Exp 32 {scale_tag}] Pending jobs: {len(jobs)} / 5 (skipped complete: {skipped})",
            to_stdout=True,
        )
        if not jobs:
            continue

        # 8K: max_workers <= 3; 24K: strictly max_workers = 2 (enforced via 12.0 GB probe + 12.4 GB live guard)
        hard_max = 2 if scale_tag == "24K" else 3
        probe_info = _probe_exp32_scale_vram(scale_tag, hard_max=hard_max, logger=logger)
        run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=jobs,
            max_workers=min(hard_max, int(probe_info["max_workers"])),
            min_avail_commit_gb=2.8,
            max_dedicated_vram_gb=12.4,
            est_worker_vram_gb=float(probe_info["est_worker_vram_gb"]),
            logger=logger,
        )
    free_cuda()
    logger.log("=== Exp 32 Step 1 Complete ===", to_stdout=True)


@torch.no_grad()
def run_idle_gpu_benchmark_pass(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Step 2: Strict Single-Process Idle-GPU Pass AFTER all parallel workers have exited.
    Verifies CUDAGraph bit-exact replay (max_abs_diff == 0.0 on G1..G5) and measures uncontested
    Eager & CUDA Graph ms/batch + Peak VRAM (MB) across G1..G5 (8K & 24K).
    """
    free_cuda()
    logger.log("=== Exp 32 Step 2: Strict Single-Process Idle-GPU Latency & CUDAGraph Pass ===", to_stdout=True)

    if not torch.cuda.is_available():
        logger.log("[idle-gpu] CUDA unavailable; skipping GPU timing", to_stdout=True)
        return {"cuda_available": False}

    ld = get_loaders()
    xb, _ = next(iter(ld["test"]))
    xb = xb[:256].to(DEV).contiguous()
    bench_out: Dict[str, Any] = {"cuda_available": True, "batch_size": 256, "T": int(ld["T"]), "scales": {}}

    for scale_tag, target in BUDGETS:
        scale_rec: Dict[str, Any] = {}
        for cond in CONDS:
            m = make_model(cond, target, sigma_0=0.35).eval()
            eager_ms = time_ms(m, xb, n_warmup=5, n_iters=20, return_sequence=True)
            vram_mb = measure_peak_vram_mb(m, xb, return_sequence=True)

            y_ref = m(xb, return_sequence=True).clone()
            cg = CUDAGraphV7Wrapper(m, xb, return_sequence=True)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            cg_ms = time_ms(cg, xb, n_warmup=5, n_iters=20)
            bit_exact = bool(diff == 0.0)
            assert bit_exact, f"CUDAGraph non-exact on {scale_tag}/{cond}: max_abs_diff={diff}"

            scale_rec[cond] = {
                "params": int(count_params(m)),
                "eager_ms_per_batch": round(float(eager_ms), 4),
                "cudagraph_ms_per_batch": round(float(cg_ms), 4),
                "speedup_x": round(float(eager_ms / max(1e-6, cg_ms)), 3),
                "peak_vram_mb": round(float(vram_mb), 3),
                "cudagraph_max_abs_diff": diff,
                "cudagraph_bit_exact": bit_exact,
            }
            logger.log(
                f"  [idle-gpu {scale_tag}] {SHORT[cond]}: eager={eager_ms:.3f}ms cg={cg_ms:.3f}ms "
                f"({eager_ms / max(1e-6, cg_ms):.2f}x) vram={vram_mb:.1f}MB diff={diff:.1e}",
                to_stdout=True,
            )
            del cg, m, y_ref, y_cg
            free_cuda()

        # Also verify G5 CUDAGraph bit-exactness under 30% t=4 lesion (where g_liq=1 triggers SNN-Genesis chaos)
        m5 = make_model("G5_SurprisePhase_SNNGenesis_Chaos", target, sigma_0=0.35).eval()
        kw_les = dict(return_sequence=True, lesion_frac=0.30, lesion_step=LESION_STEP, lesion_seed=999, reconfig_on=True)
        y_ref_l = m5(xb, **kw_les).clone()
        cg_l = CUDAGraphV7Wrapper(m5, xb, **kw_les)
        y_cg_l = cg_l(xb).clone()
        diff_l = float((y_ref_l - y_cg_l).abs().max().item())
        assert diff_l == 0.0, f"G5 Lesion CUDAGraph non-exact on {scale_tag}: diff={diff_l}"
        scale_rec["G5_lesion30_cudagraph_check"] = {"max_abs_diff": diff_l, "bit_exact": True}
        del cg_l, m5, y_ref_l, y_cg_l
        free_cuda()

        bench_out["scales"][scale_tag] = scale_rec

    logger.log("[idle-gpu] All Idle-GPU latency and CUDAGraph bit-exact checks PASS", to_stdout=True)
    return bench_out


def aggregate(logger: Optional[MarathonLogger] = None, idle_gpu_bench: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for scale_tag, _ in BUDGETS:
        for cond in CONDS:
            p = ckpt_path_for(scale_tag, cond)
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                st = json.load(f)
            assert len(st.get("seeds", [])) == len(SEEDS_10), f"Incomplete seeds in {p}"
            raw[(scale_tag, cond)] = st

    if idle_gpu_bench is None:
        prev_sum = RESULTS / "exp32_snn_genesis_chaos_phase.json"
        if prev_sum.exists():
            try:
                with open(prev_sum, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if "idle_gpu_benchmark" in old:
                    idle_gpu_bench = old["idle_gpu_benchmark"]
            except Exception:
                idle_gpu_bench = None
    if idle_gpu_bench is None:
        idle_gpu_bench = run_idle_gpu_benchmark_pass(logger if logger is not None else MarathonLogger(LOG_PATH))

    scales_out: Dict[str, Any] = {}
    for scale_tag, target in BUDGETS:
        per_seed: Dict[str, Dict[str, List[float]]] = {}
        desc: Dict[str, Dict[str, Dict[str, float]]] = {}
        hparams: Dict[str, Dict[str, Any]] = {}
        val_trajs: Dict[str, Dict[str, Any]] = {}
        trajectories: Dict[str, Dict[str, Any]] = {}
        acf_curves: Dict[str, Dict[str, Any]] = {}
        decomp_summary: Dict[str, Any] = {}

        for cond in CONDS:
            st = raw[(scale_tag, cond)]
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
            per_seed[cond] = {m: [float(r[m]) for r in seeds_sorted] for m in METRICS}
            desc[cond] = {m: describe_10seed(per_seed[cond][m]) for m in METRICS}
            hparams[cond] = {
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_obj": float(st["best_obj"]),
                "params": int(st["meta"]["params"]),
                "macs": float(st["meta"]["macs"]),
                "val_configs": st["val_configs"],
            }
            traj_mat = np.array([r["val_traj"] for r in seeds_sorted], dtype=np.float64)
            val_trajs[cond] = {
                "epochs": list(range(DEFAULT_VAL_EVERY, DEFAULT_EPOCHS + 1, DEFAULT_VAL_EVERY)),
                "mean": traj_mat.mean(axis=0).tolist(),
                "sd": (traj_mat.std(axis=0, ddof=1) if traj_mat.shape[0] > 1 else np.zeros(traj_mat.shape[1])).tolist(),
            }

            acc_mat = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
            l30_mat = np.array([r["lesion30_acc_per_t"] for r in seeds_sorted], dtype=np.float64)
            l50_mat = np.array([r["lesion50_acc_per_t"] for r in seeds_sorted], dtype=np.float64)
            g_sh_mat = np.array([r["g_liq_shock_per_t"] for r in seeds_sorted], dtype=np.float64)
            g_l30_mat = np.array([r["g_liq_lesion30_per_t"] for r in seeds_sorted], dtype=np.float64)
            g_l50_mat = np.array([r["g_liq_lesion50_per_t"] for r in seeds_sorted], dtype=np.float64)
            trajectories[cond] = {
                "acc_mean": acc_mat.mean(0).tolist(),
                "acc_sd": acc_mat.std(0, ddof=1).tolist(),
                "l30_acc_mean": l30_mat.mean(0).tolist(),
                "l30_acc_sd": l30_mat.std(0, ddof=1).tolist(),
                "l50_acc_mean": l50_mat.mean(0).tolist(),
                "l50_acc_sd": l50_mat.std(0, ddof=1).tolist(),
                "g_liq_shock_mean": g_sh_mat.mean(0).tolist(),
                "g_liq_shock_sd": g_sh_mat.std(0, ddof=1).tolist(),
                "g_liq_l30_mean": g_l30_mat.mean(0).tolist(),
                "g_liq_l30_sd": g_l30_mat.std(0, ddof=1).tolist(),
                "g_liq_l50_mean": g_l50_mat.mean(0).tolist(),
                "g_liq_l50_sd": g_l50_mat.std(0, ddof=1).tolist(),
            }

            c_acf = np.array([r["chaos_acf_1_5"] for r in seeds_sorted], dtype=np.float64)
            k_acf = np.array([r["kick_acf_1_5"] for r in seeds_sorted], dtype=np.float64)
            acf_curves[cond] = {
                "lags": [1, 2, 3, 4, 5],
                "chaos_acf_mean": c_acf.mean(0).tolist(),
                "chaos_acf_sd": c_acf.std(0, ddof=1).tolist(),
                "kick_acf_mean": k_acf.mean(0).tolist(),
                "kick_acf_sd": k_acf.std(0, ddof=1).tolist(),
            }

            if cond == "G5_SurprisePhase_SNNGenesis_Chaos":
                all_stages = ["S0_RawMask_NoReconfig"] + [k for k, _ in DECOMP_STAGES]
                for ftag in ("L30", "L50"):
                    per_st = {sk: [float(r["lesion_decomp"][ftag][sk]) for r in seeds_sorted] for sk in all_stages}
                    desc_st = {sk: describe_10seed(per_st[sk]) for sk in all_stages}
                    st_pairs = [
                        ("S2_DetSurpriseUnfreeze", "S1_FrozenCrystal_MaskOnly", "DetUnf vs Crystal"),
                        ("S3_WhiteGaussianKick", "S2_DetSurpriseUnfreeze", "Gauss vs DetUnf"),
                        ("S4_SNNGenesisChaos", "S3_WhiteGaussianKick", "SNNChaos vs Gauss"),
                        ("S4_SNNGenesisChaos", "S1_FrozenCrystal_MaskOnly", "SNNChaos vs Crystal"),
                        ("S4_SNNGenesisChaos", "S2_DetSurpriseUnfreeze", "SNNChaos vs DetUnf"),
                    ]
                    fam_st: Dict[str, Any] = {}
                    for sa, sb, slb in st_pairs:
                        tr = paired_test_v7(per_st[sa], per_st[sb], tost_margin=1.0)
                        tr["label"] = slb
                        fam_st[f"{sa}__vs__{sb}"] = tr
                    add_holm(fam_st, key="p_t", out_key="p_holm")
                    add_holm(fam_st, key="p_pm", out_key="p_pm_holm")
                    decomp_summary[ftag] = {
                        "per_seed": per_st,
                        "desc": desc_st,
                        "tests": fam_st,
                    }

        tests: Dict[str, Dict[str, Any]] = {}
        for m in METRICS:
            fam: Dict[str, Dict[str, Any]] = {}
            margin = 0.05 if m.startswith("g_liq") else 1.0
            for a, b, label in CONTRASTS:
                res = paired_test_v7(per_seed[a][m], per_seed[b][m], tost_margin=margin)
                res["label"] = label
                res["a"] = a
                res["b"] = b
                fam[f"{a}__vs__{b}"] = res
            add_holm(fam, key="p_t", out_key="p_holm")
            add_holm(fam, key="p_pm", out_key="p_pm_holm")
            tests[m] = fam

        scales_out[scale_tag] = {
            "budget_target": int(target),
            "primary_metric": "overall",
            "metrics": METRICS,
            "hparams": hparams,
            "per_seed": per_seed,
            "desc": desc,
            "tests": tests,
            "val_trajs": val_trajs,
            "trajectories": trajectories,
            "acf_curves": acf_curves,
            "g5_lesion_decomp": decomp_summary,
        }

    summary = {
        "experiment": "exp32_snn_genesis_chaos_phase",
        "budgets": [{"tag": t, "target": int(n)} for t, n in BUDGETS],
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "conditions": CONDS,
        "contrasts": [{"a": a, "b": b, "label": lb} for a, b, lb in CONTRASTS],
        "idle_gpu_benchmark": idle_gpu_bench,
        "scales": scales_out,
    }
    atomic_write_json(RESULTS / "exp32_snn_genesis_chaos_phase.json", summary)
    if logger is not None:
        logger.log("Saved results/exp32_snn_genesis_chaos_phase.json", to_stdout=True)
    return summary


def _sig_star(p_val: float) -> str:
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.0,
        "axes.titlesize": 10.0,
        "axes.labelsize": 9.0,
    })

    fig = plt.figure(figsize=(20.6, 12.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33)
    n_s = float(len(SEEDS_10))

    # (a) Intact overall accuracy vs 30%/50% destruction survival Pareto (8K & 24K)
    ax_a = fig.add_subplot(gs[0, 0])
    pareto_texts = []
    all_x, all_y = [], []
    pts_x, pts_y = [], []
    for scale_tag, is_24 in (("8K", False), ("24K", True)):
        sd = summary["scales"][scale_tag]["desc"]
        for c in CONDS:
            col = COLS[SHORT[c]]
            xi = float(sd[c]["overall"]["mean"])
            y30 = float(sd[c]["lesion30_post"]["mean"])
            y50 = float(sd[c]["lesion50_post"]["mean"])
            ymid = 0.5 * (y30 + y50)
            all_x.append(xi)
            all_y.extend([y30, y50])
            pts_x.extend([xi, xi])
            pts_y.extend([y30, y50])

            ax_a.plot([xi, xi], [y50, y30], color=col, lw=1.7 if is_24 else 1.2, ls="-" if is_24 else "--", alpha=0.82, zorder=2)
            ax_a.scatter(
                xi, y30,
                marker="o", s=56 if is_24 else 42,
                color=col if is_24 else "white",
                edgecolor=col, linewidths=1.6, zorder=4,
            )
            ax_a.scatter(
                xi, y50,
                marker="^", s=56 if is_24 else 42,
                color=col if is_24 else "white",
                edgecolor=col, linewidths=1.6, zorder=4,
            )
            pareto_texts.append(
                ax_a.text(
                    xi, ymid,
                    f"{scale_tag} {SHORT[c]}",
                    fontsize=7.3,
                    color=col,
                    fontweight="bold" if is_24 else "normal",
                    bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.86),
                    zorder=5,
                )
            )

    # Legend handles for markers/scales
    ax_a.scatter([], [], marker="o", s=46, color="#34495E", label="24K L30 (filled)")
    ax_a.scatter([], [], marker="^", s=46, color="#34495E", label="24K L50 (filled)")
    ax_a.scatter([], [], marker="o", s=42, color="white", edgecolor="#34495E", linewidths=1.5, label="8K L30 (open)")
    ax_a.scatter([], [], marker="^", s=42, color="white", edgecolor="#34495E", linewidths=1.5, label="8K L50 (open)")
    x_lo, x_hi = min(all_x), max(all_x)
    y_lo, y_hi = min(all_y), max(all_y)
    ax_a.set_xlim(max(0.0, x_lo - 5.0), min(102.0, x_hi + 5.5))
    ax_a.set_ylim(max(0.0, y_lo - 6.5), min(102.0, y_hi + 5.5))
    ax_a.set_xlabel("Intact Overall Accuracy (%, t>=2)")
    ax_a.set_ylabel("Post-Destruction Survival Accuracy (%, t>=4)")
    ax_a.set_title("(a) Intact vs 30%/50% Destruction Survival Pareto", fontweight="bold")
    ax_a.legend(loc="lower right", fontsize=7.2, ncol=2, framealpha=0.94)
    ax_a.grid(ls="--", alpha=0.35)
    adjust_text(
        pareto_texts,
        x=pts_x,
        y=pts_y,
        ax=ax_a,
        expand=(1.25, 1.28),
        force_text=(0.70, 0.70),
        force_points=(0.45, 0.45),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.6, alpha=0.75),
    )

    # (b) Rule-shock (t=12) per-timestep adaptation trajectory (t=8..23, 24K)
    ax_b = fig.add_subplot(gs[0, 1])
    traj24 = summary["scales"]["24K"]["trajectories"]
    ts_b = np.arange(8, 24)
    b_texts = []
    min_b = 100.0
    for c, fmt in [
        ("G1_AlwaysStatic_Crystal", ":v"),
        ("G2_AlwaysDynamic_Liquid", "--s"),
        ("G3_SurprisePhase_DetUnfreeze_NoChaos", "-.^"),
        ("G4_SurprisePhase_WhiteGaussian_Ctrl", "-D"),
        ("G5_SurprisePhase_SNNGenesis_Chaos", "-o"),
    ]:
        col = COLS[SHORT[c]]
        mn = np.array(traj24[c]["acc_mean"][8:], dtype=float)
        se = np.array(traj24[c]["acc_sd"][8:], dtype=float) / math.sqrt(n_s)
        min_b = min(min_b, float((mn - se).min()))
        ax_b.plot(ts_b, mn, fmt, ms=3.8, lw=1.8, color=col, label=SHORT_LABEL[c], zorder=4)
        ax_b.fill_between(ts_b, np.clip(mn - se, 0.0, 100.0), np.clip(mn + se, 0.0, 100.0), color=col, alpha=0.12, zorder=2)
        b_texts.append(
            ax_b.text(
                23.18, float(mn[-1]),
                f"{SHORT[c]}:{mn[-1]:.1f}",
                fontsize=7.2, color=col, fontweight="bold", va="center",
            )
        )
    ax_b.axvline(12.0, color="#2C3E50", ls="--", lw=1.1, zorder=3)
    ax_b.axvspan(12.0, 15.0, color="#F39C12", alpha=0.10, zorder=1)
    ax_b.text(12.15, 98.5, "Shock t=12", fontsize=7.5, color="#2C3E50", fontweight="bold", va="top")
    ax_b.set_xlim(7.7, 25.4)
    ax_b.set_ylim(max(0.0, min_b - 6.0), 102.0)
    ax_b.set_xticks(range(8, 24, 2))
    ax_b.set_xlabel("Timestep t (Rule/Lag/Polarity Shock at t=12)")
    ax_b.set_ylabel("Accuracy (%, 24K Mean +/- SE)")
    ax_b.set_title("(b) Rule-Shock Adaptation Trajectory (24K, t=8..23)", fontweight="bold")
    ax_b.legend(loc="lower left", fontsize=7.1, framealpha=0.94)
    ax_b.grid(ls="--", alpha=0.35)
    adjust_text(
        b_texts,
        ax=ax_b,
        only_move={"texts": "y"},
        expand=(1.02, 1.15),
        force_text=(0.0, 0.35),
    )

    # (c) Crystal <-> Liquid wake rate g_liq(t) & chaos oscillator ACF(tau)
    sub_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.52)
    ax_c1 = fig.add_subplot(sub_c[0, 0])
    ax_c2 = fig.add_subplot(sub_c[1, 0])

    ts_all = np.arange(0, 24)
    g5_t = traj24["G5_SurprisePhase_SNNGenesis_Chaos"]
    g3_t = traj24["G3_SurprisePhase_DetUnfreeze_NoChaos"]
    g4_t = traj24["G4_SurprisePhase_WhiteGaussian_Ctrl"]
    for arr_key, lbl, col, ls in [
        ("g_liq_shock_mean", "G5 Intact Shock", COLS["G5"], "-"),
        ("g_liq_l30_mean", "G5 Lesion 30% (t=4)", "#E74C3C", "--"),
        ("g_liq_l50_mean", "G5 Lesion 50% (t=4)", "#7B241C", ":"),
    ]:
        mn = np.array(g5_t[arr_key], dtype=float)
        ax_c1.plot(ts_all, mn, ls=ls, lw=1.8, color=col, label=lbl)
    ax_c1.plot(ts_all, np.array(g3_t["g_liq_shock_mean"], dtype=float), ls="-.", lw=1.3, color=COLS["G3"], label="G3 Intact")
    ax_c1.plot(ts_all, np.array(g4_t["g_liq_shock_mean"], dtype=float), ls=":", lw=1.3, color=COLS["G4"], label="G4 Intact")
    ax_c1.axvline(4.0, color="#7F8C8D", ls=":", lw=1.0)
    ax_c1.axvline(12.0, color="#2C3E50", ls="--", lw=1.0)
    ax_c1.set_xlim(0, 23)
    ax_c1.set_ylim(-0.04, 1.08)
    ax_c1.set_ylabel("g_liq(t)")
    ax_c1.set_title("(c1) Crystal <-> Liquid Wake Rate g_liq(t) (24K)", fontweight="bold", fontsize=9.2)
    ax_c1.legend(loc="upper right", ncol=2, fontsize=6.5, framealpha=0.92)
    ax_c1.grid(ls="--", alpha=0.35)

    acf24 = summary["scales"]["24K"]["acf_curves"]
    lags = np.array([1, 2, 3, 4, 5], dtype=float)
    g5_acf_m = np.array(acf24["G5_SurprisePhase_SNNGenesis_Chaos"]["kick_acf_mean"], dtype=float)
    g5_acf_s = np.array(acf24["G5_SurprisePhase_SNNGenesis_Chaos"]["kick_acf_sd"], dtype=float)
    g4_acf_m = np.array(acf24["G4_SurprisePhase_WhiteGaussian_Ctrl"]["kick_acf_mean"], dtype=float)
    g4_acf_s = np.array(acf24["G4_SurprisePhase_WhiteGaussian_Ctrl"]["kick_acf_sd"], dtype=float)
    ax_c2.axhspan(0.30, 0.80, color="#FDEBD0", alpha=0.55, label="Target ACF(1) [0.30, 0.80]")
    ax_c2.errorbar(lags - 0.06, g5_acf_m, yerr=g5_acf_s, fmt="-o", ms=4.5, lw=1.8, capsize=2.5, color=COLS["G5"], label="G5 SNN-Genesis Chaos")
    ax_c2.errorbar(lags + 0.06, g4_acf_m, yerr=g4_acf_s, fmt="--s", ms=4.2, lw=1.6, capsize=2.5, color=COLS["G4"], label="G4 White Gaussian")
    ax_c2.axhline(0.0, color="#7F8C8D", ls=":", lw=0.9)
    ax_c2.set_xticks([1, 2, 3, 4, 5])
    ax_c2.set_xlabel("Lag tau (steps)")
    ax_c2.set_ylabel("ACF(tau)")
    ax_c2.set_ylim(-0.15, 0.90)
    ax_c2.set_title("(c2) Kick Temporal Autocorrelation ACF(1..5)", fontweight="bold", fontsize=9.2)
    ax_c2.legend(loc="upper right", fontsize=6.6, framealpha=0.92)
    ax_c2.grid(ls="--", alpha=0.35)

    # (d) Same-checkpoint 4-stage post-lesion factor decomposition
    ax_d = fig.add_subplot(gs[1, 0])
    xd = np.arange(len(DECOMP_STAGES))
    wd = 0.19
    series_d = [
        ("8K", "L30", "8K L30 (30%)", "#5DADE2", "//", -1.5 * wd),
        ("8K", "L50", "8K L50 (50%)", "#2E86C1", "\\\\", -0.5 * wd),
        ("24K", "L30", "24K L30 (30%)", "#E74C3C", "", +0.5 * wd),
        ("24K", "L50", "24K L50 (50%)", "#922B21", "", +1.5 * wd),
    ]
    lo_d = 100.0
    hi_d = 0.0
    for skey, ftag, lbl, col, hatch, xoff in series_d:
        dd = summary["scales"][skey]["g5_lesion_decomp"][ftag]["desc"]
        means = [float(dd[st_key]["mean"]) for st_key, _ in DECOMP_STAGES]
        sds = [float(dd[st_key]["sd"]) for st_key, _ in DECOMP_STAGES]
        lo_d = min(lo_d, min(m - s for m, s in zip(means, sds)))
        hi_d = max(hi_d, max(m + s for m, s in zip(means, sds)))
        bars = ax_d.bar(
            xd + xoff, means, wd, yerr=sds, capsize=2.0,
            color=col, edgecolor="k", hatch=hatch, alpha=0.88, label=lbl,
        )
        for bi, b in enumerate(bars):
            ax_d.text(
                b.get_x() + b.get_width() * 0.5,
                means[bi] + sds[bi] + 0.8,
                f"{means[bi]:.1f}",
                ha="center", va="bottom", fontsize=6.4, fontweight="bold",
            )
    ax_d.set_xticks(xd)
    ax_d.set_xticklabels([lb for _, lb in DECOMP_STAGES], fontsize=8.2, fontweight="bold")
    ax_d.set_ylim(max(0.0, lo_d - 8.0), min(105.0, hi_d + 8.0))
    ax_d.set_ylabel("Post-Lesion Accuracy (%, t>=4)")
    ax_d.set_title("(d) G5 Same-Checkpoint 4-Stage Lesion Decomposition", fontweight="bold")
    ax_d.legend(loc="lower right", ncol=2, fontsize=7.0, framealpha=0.94)
    ax_d.grid(axis="y", ls="--", alpha=0.35)

    # (e) Pitman-Morgan inter-seed SD comparison (G1..G5)
    ax_e = fig.add_subplot(gs[1, 1])
    xe = np.arange(len(CONDS))
    we = 0.25
    sd_specs = [
        ("24K", "overall", "24K Intact SD", "#34495E", -we),
        ("24K", "lesion30_post", "24K L30 SD", "#E67E22", 0.0),
        ("24K", "lesion50_post", "24K L50 SD", "#C0392B", +we),
    ]
    max_sd = 0.0
    for skey, mkey, lbl, col, xoff in sd_specs:
        d_sc = summary["scales"][skey]["desc"]
        t_sc = summary["scales"][skey]["tests"][mkey]
        sds = [float(d_sc[c][mkey]["sd"]) for c in CONDS]
        max_sd = max(max_sd, max(sds))
        bars = ax_e.bar(xe + xoff, sds, we, color=col, edgecolor="k", alpha=0.86, label=lbl)
        for ci, c in enumerate(CONDS):
            star = ""
            if c != "G5_SurprisePhase_SNNGenesis_Chaos":
                ckey = f"G5_SurprisePhase_SNNGenesis_Chaos__vs__{c}"
                if ckey in t_sc:
                    star = _sig_star(float(t_sc[ckey]["p_pm_holm"]))
            ax_e.text(
                bars[ci].get_x() + bars[ci].get_width() * 0.5,
                sds[ci] + 0.15,
                f"{sds[ci]:.1f}{star}",
                ha="center", va="bottom", fontsize=6.4,
                fontweight="bold" if star else "normal",
            )
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax_e.set_ylim(0.0, max(5.0, max_sd * 1.25))
    ax_e.set_ylabel("Inter-Seed SD across 10 Seeds (pt)")
    ax_e.set_title("(e) Pitman-Morgan Inter-Seed SD (24K; * p_pm_holm<0.05 vs G5)", fontweight="bold", fontsize=9.6)
    ax_e.legend(loc="upper right", fontsize=7.2, framealpha=0.94)
    ax_e.grid(axis="y", ls="--", alpha=0.35)

    # (f) Paired Holm-adjusted forest plot
    ax_f = fig.add_subplot(gs[1, 2])
    forest_rows = [
        ("G5 - G1 (Intact)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G1_AlwaysStatic_Crystal", "overall", True),
        ("G5 - G2 (Intact)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G2_AlwaysDynamic_Liquid", "overall", False),
        ("G5 - G1 (L30)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G1_AlwaysStatic_Crystal", "lesion30_post", False),
        ("G5 - G1 (L50)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G1_AlwaysStatic_Crystal", "lesion50_post", False),
        ("G5 - G4 (L30)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G4_SurprisePhase_WhiteGaussian_Ctrl", "lesion30_post", False),
        ("G5 - G4 (L50)", "G5_SurprisePhase_SNNGenesis_Chaos__vs__G4_SurprisePhase_WhiteGaussian_Ctrl", "lesion50_post", False),
    ]
    ys = np.arange(len(forest_rows))[::-1].astype(float) * 1.8
    ax_f.axvspan(-1.0, 1.0, color="#D5F5E3", alpha=0.70, zorder=1, label="TOST +/-1.0 pt band")
    ax_f.axvline(0.0, color="k", lw=0.9, zorder=2)

    f_texts = []
    min_x, max_x = -4.0, 4.0
    for ri, (rlab, ckey, mkey, is_tost_row) in enumerate(forest_rows):
        for skey, col, yoff, va_txt, dy_txt, lbl_s in [
            ("8K", "#2980B9", +0.34, "bottom", +0.06, "8K params"),
            ("24K", "#C0392B", -0.34, "top", -0.06, "24K params"),
        ]:
            tr = summary["scales"][skey]["tests"][mkey][ckey]
            diff = float(tr["mean_diff"])
            lo, hi = tr["ci95"] if tr["ci95"] else (diff, diff)
            min_x = min(min_x, lo - 2.0)
            max_x = max(max_x, hi + 2.0)
            yy = ys[ri] + yoff
            ax_f.errorbar(
                diff, yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o", ms=4.2, lw=1.4, capsize=2.3, color=col,
                label=lbl_s if ri == 0 else None, zorder=4,
            )
            star = _sig_star(float(tr["p_holm"]))
            eq_tag = " [eq]" if (is_tost_row and float(tr["p_tost"]) < 0.05) else ""
            f_texts.append(
                ax_f.text(
                    diff, yy + dy_txt,
                    f"{diff:+.2f}{star}{eq_tag}",
                    fontsize=6.7, color=col, ha="center", va=va_txt,
                    fontweight="bold" if (star or eq_tag) else "normal",
                    bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.82),
                    zorder=5,
                )
            )

    ax_f.set_yticks(ys)
    ax_f.set_yticklabels([r[0] for r in forest_rows], fontweight="bold", fontsize=8.4)
    ax_f.set_xlim(min_x - 2.5, max_x + 2.5)
    ax_f.set_ylim(-1.25, ys[0] + 1.05)
    ax_f.set_xlabel("Paired Accuracy Difference (pt, 95% CI)")
    ax_f.set_title("(f) Paired Holm-Adjusted Effects (* p_holm<0.05, [eq] TOST)", fontweight="bold")
    ax_f.legend(loc="lower left", fontsize=7.0, framealpha=0.94)
    ax_f.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(
        f_texts,
        ax=ax_f,
        only_move={"texts": "x"},
        expand=(1.08, 1.02),
        force_text=(0.35, 0.0),
    )

    fig.suptitle(
        "Exp 32 (TNN-VII): SNN-Genesis Surprise-Gated Chaotic Phase Transitions & Destruction Survival (8K & 24K, 10 Seeds)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp32_snn_genesis_chaos_phase.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    for scale_tag, _ in BUDGETS:
        sd = summary["scales"][scale_tag]
        print(f"\n==================== SCALE {scale_tag} ====================")
        for c in CONDS:
            hp = sd["hparams"][c]
            d_ov = sd["desc"][c]["overall"]
            d_sh = sd["desc"][c]["shock"]
            d_30 = sd["desc"][c]["lesion30_post"]
            d_50 = sd["desc"][c]["lesion50_post"]
            print(
                f"  {SHORT[c]} params={hp['params']} macs={hp['macs']:.0f} lr*={hp['best_lr']:.0e} "
                f"s0*={hp['best_sigma0']:.2f} | intact={d_ov['mean']:.2f}+/-{d_ov['sd']:.2f} "
                f"shock={d_sh['mean']:.2f}+/-{d_sh['sd']:.2f} "
                f"L30={d_30['mean']:.2f}+/-{d_30['sd']:.2f} "
                f"L50={d_50['mean']:.2f}+/-{d_50['sd']:.2f}"
            )
        for mkey in ("overall", "shock", "lesion30_post", "lesion50_post"):
            print(f"  Contrasts ({mkey}):")
            for a, b, lb in CONTRASTS:
                tr = sd["tests"][mkey][f"{a}__vs__{b}"]
                print(
                    f"    {lb:9s}: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} p_holm={tr['p_holm']:.4f} "
                    f"p_w={tr['p_wilcoxon']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f} "
                    f"sd_ratio={tr['sd_ratio']:.3f} p_pm={tr['p_pm']:.4f} p_pm_h={tr['p_pm_holm']:.4f}"
                )
        for ftag in ("L30", "L50"):
            dc = sd["g5_lesion_decomp"][ftag]
            print(f"  G5 4-Stage Decomp ({ftag}): " + ", ".join(
                f"{lb}={dc['desc'][sk]['mean']:.2f}+/-{dc['desc'][sk]['sd']:.2f}"
                for sk, lb in DECOMP_STAGES
            ))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification & parallel dispatcher test")
    ap.add_argument("--single-job", nargs=2, metavar=("SCALE", "COND"), help="Run 1 (scale, cond) job")
    ap.add_argument("--smoke-worker", nargs=2, metavar=("SCALE", "COND"), help=argparse.SUPPRESS)
    ap.add_argument("--smoke-out", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Run full parallel 10-job GPU experiment + Idle-GPU pass")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 300-DPI figure")
    args = ap.parse_args()

    if args.smoke_worker:
        run_smoke_worker(args.smoke_worker[0], args.smoke_worker[1], Path(args.smoke_out))
        return

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], logger=logger)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    idle_bench = None
    if args.run:
        run_parallel_training(logger)
        idle_bench = run_idle_gpu_benchmark_pass(logger)
        summary = aggregate(logger=logger, idle_gpu_bench=idle_bench)
        if args.plot:
            plot_results(summary)
        print_summary(summary)
        return

    if args.plot:
        summary = aggregate(logger=logger)
        plot_results(summary)
        print_summary(summary)


if __name__ == "__main__":
    main()
