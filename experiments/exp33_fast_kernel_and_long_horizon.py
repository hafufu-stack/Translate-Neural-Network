"""
Exp 33 (TNN-VII): HBM-Free Fast Kernel Scaling & Long-Horizon Sequence / 4-Bit Delay SR
(Auto-VRAM-Probed Parallel Long-Horizon Training + Strict Single-Process Idle-GPU Pass).

Protocol:
  - Step 1 (Auto-VRAM-Probed Parallel Multi-Process GPU Training for Part 33B):
      * Tasks:
          - RA: Bicubic 14x14=196 Scanline Digits with t in [70, 100] burst occlusion (T=196, d_in=10, d_out=10, L_buf=32)
          - RB: 12-Channel Spectral/Radon Digit Trajectory with dropout t in [48, 80] (T=128, d_in=12, d_out=10, L_buf=32)
      * Single-process 1-batch forward+backward VRAM probe before worker pool:
          probe_single_batch_vram(..., vram_budget_gb=12.0, hard_max_workers=2)
      * 3 distinct 24,000 +/- 1.0% param base models trained across RA & RB (6 parallel jobs):
          - R1_IsoMAC_Causal_Transformer
          - R2_MultiTap_Delay_GRU
          - R3_TNN_VII_FP32
      * Inside R3_TNN_VII_FP32 worker job: after selecting (lr*, sigma_0*) on VAL_SEEDS=[101, 202, 303],
        sweeps optimal 4-bit dither scale sigma_dither* in {0.08, 0.16, 0.28, 0.45} on VAL_SEEDS
        and evaluates zero-retraining on the exact same 10 trained R3 test-seed checkpoints:
          - R4_TNN_VII_4BitDelay_NoDither
          - R5_TNN_VII_4BitDelay_GaussianSR
          - R6_TNN_VII_4BitDelay_ChaosSR
        recording intact accuracy and mid-stream (t=40) zero-retraining 30% destruction survival.
  - Step 2 (Strict Single-Process Idle-GPU Pass after all Step 1 workers exit & free_cuda()):
      * Part 33A (results/exp33a_kernel_benchmark.json):
          Unfused_PyTorch_2Tap_Gather vs SlotFactorized_TensorCore_SpinorGather (and CudaInline_Fused if available;
          logs WSL Triton & inline CUDA probe status transparently) across N in {16, 32, 64, 128, 256}
          and T in {20, 128} (batch=256, d_h=32, B_freq=4, warmup + 30 CUDA-event iters, dedicated VRAM cap).
      * Part 33B Idle-GPU CUDA Graph Latency Pass:
          Uncontested Eager & CUDA Graph ms/batch + bit-exactness checks for R1..R6 on RA & RB.
  - Output:
      * results/exp33b_<task>_<model>.json (12 independent files)
      * results/exp33a_kernel_benchmark.json
      * results/exp33_fast_kernel_and_long_horizon.json
      * figures/exp33_fast_kernel_long_horizon.png (2 rows x 3 cols, 300 DPI, adjustText)

Usage:
  python experiments/exp33_fast_kernel_and_long_horizon.py --smoke
  python experiments/exp33_fast_kernel_and_long_horizon.py --single-job RA R3_TNN_VII_FP32
  python experiments/exp33_fast_kernel_and_long_horizon.py --run --plot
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
    CUDAGraphV7Wrapper,
    CudaFusedRegisterSpinorGather,
    DEFAULT_CLIP,
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    DEFAULT_WD,
    EXP33B_MODELS,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    SlotFactorizedSpinorGather,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_exp33b_model,
    count_params,
    describe_10seed,
    free_cuda,
    get_task_ra_loaders,
    get_task_rb_loaders,
    get_windows_avail_commit_gb,
    measure_peak_vram_mb,
    model_macs_v7,
    paired_test_v7,
    probe_and_build_cuda_fused_gather,
    probe_single_batch_vram,
    run_condition_resumable,
    run_job_queue_parallel,
    set_seed,
    time_ms,
    unfused_2tap_spinor_gather,
)

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "exp33_fast_kernel_long_horizon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGET_TARGET = 24000
L_BUF_LONG = 32
LESION_STEP = 40
LESION_FRAC = 0.30
LESION_SEEDS: Tuple[int, ...] = (999, 1001, 1002, 1003, 1004)
DITHER_SIGMA_GRID: Tuple[float, ...] = (0.08, 0.16, 0.28, 0.45)

TASKS: List[str] = ["RA", "RB"]
TASK_TITLES: Dict[str, str] = {
    "RA": "Task R-A: 14x14 Scanline (T=196, Occluded)",
    "RB": "Task R-B: 12-Ch Spectral Stream (T=128)",
}

BASE_MODELS: List[str] = [
    "R1_IsoMAC_Causal_Transformer",
    "R2_MultiTap_Delay_GRU",
    "R3_TNN_VII_FP32",
]

ALL_MODELS: List[str] = list(EXP33B_MODELS)
DERIVED_QUANT_MODELS: List[Tuple[str, str]] = [
    ("R4_TNN_VII_4BitDelay_NoDither", "4bit_nodither"),
    ("R5_TNN_VII_4BitDelay_GaussianSR", "4bit_gaussian_sr"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "4bit_chaos_sr"),
]

SHORT: Dict[str, str] = {
    "R1_IsoMAC_Causal_Transformer": "R1",
    "R2_MultiTap_Delay_GRU": "R2",
    "R3_TNN_VII_FP32": "R3",
    "R4_TNN_VII_4BitDelay_NoDither": "R4",
    "R5_TNN_VII_4BitDelay_GaussianSR": "R5",
    "R6_TNN_VII_4BitDelay_ChaosSR": "R6",
}

SHORT_LABEL: Dict[str, str] = {
    "R1_IsoMAC_Causal_Transformer": "R1 CausalTF",
    "R2_MultiTap_Delay_GRU": "R2 DelayGRU",
    "R3_TNN_VII_FP32": "R3 TNN-VII FP32",
    "R4_TNN_VII_4BitDelay_NoDither": "R4 4b-NoDith",
    "R5_TNN_VII_4BitDelay_GaussianSR": "R5 4b-GaussSR",
    "R6_TNN_VII_4BitDelay_ChaosSR": "R6 4b-ChaosSR",
}

COLS: Dict[str, str] = {
    "R1": "#7F8C8D",
    "R2": "#2980B9",
    "R3": "#27AE60",
    "R4": "#E67E22",
    "R5": "#8E44AD",
    "R6": "#C0392B",
}

CONTRASTS_ARCH: List[Tuple[str, str, str]] = [
    ("R3_TNN_VII_FP32", "R1_IsoMAC_Causal_Transformer", "R3 vs R1"),
    ("R3_TNN_VII_FP32", "R2_MultiTap_Delay_GRU", "R3 vs R2"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "R1_IsoMAC_Causal_Transformer", "R6 vs R1"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "R2_MultiTap_Delay_GRU", "R6 vs R2"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "R3_TNN_VII_FP32", "R6 vs R3"),
]

CONTRASTS_QUANT: List[Tuple[str, str, str]] = [
    ("R4_TNN_VII_4BitDelay_NoDither", "R3_TNN_VII_FP32", "R4 - R3 (4b Drop)"),
    ("R5_TNN_VII_4BitDelay_GaussianSR", "R4_TNN_VII_4BitDelay_NoDither", "R5 - R4 (Gauss SR)"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "R4_TNN_VII_4BitDelay_NoDither", "R6 - R4 (Chaos SR)"),
    ("R6_TNN_VII_4BitDelay_ChaosSR", "R5_TNN_VII_4BitDelay_GaussianSR", "R6 - R5 (Chaos vs Gauss)"),
]

PART33A_NS: List[int] = [16, 32, 64, 128, 256]
PART33A_TS: List[Tuple[int, int]] = [(20, 12), (128, 32)]  # (T, l_buf)

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}


def get_loaders(task_name: str) -> Dict[str, Any]:
    if task_name in _LOADER_CACHE:
        return _LOADER_CACHE[task_name]
    if task_name == "RA":
        ld = get_task_ra_loaders(batch_size=128)
    elif task_name == "RB":
        ld = get_task_rb_loaders(batch_size=128)
    else:
        raise ValueError(f"Unknown Exp 33B task: {task_name}")
    _LOADER_CACHE[task_name] = ld
    return ld


def make_model(
    task_name: str,
    model_name: str,
    sigma_0: float = 0.35,
    quant_mode: Optional[str] = None,
) -> nn.Module:
    ld = get_loaders(task_name)
    return build_exp33b_model(
        model_name=model_name,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=BUDGET_TARGET,
        T=int(ld["T"]),
        l_buf=int(ld["l_buf"]),
        sigma_0=float(sigma_0),
        quant_mode=quant_mode,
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
def eval_cls_acc(
    model: nn.Module,
    loader,
    lesion_frac: float = 0.0,
    lesion_step: int = LESION_STEP,
    lesion_seed: int = 999,
    quant_mode: Optional[str] = None,
    dither_sigma: float = 0.0,
) -> float:
    model.eval()
    correct = 0
    total = 0
    for xb, yb in loader:
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        kw: Dict[str, Any] = dict(
            return_sequence=False,
            lesion_frac=float(lesion_frac),
            lesion_step=int(lesion_step),
            lesion_seed=int(lesion_seed),
        )
        if quant_mode is not None:
            kw["quant_mode"] = quant_mode
            kw["dither_sigma"] = float(dither_sigma)
        logits = model(xb, **kw)
        pred = logits.argmax(dim=-1)
        correct += int((pred == yb).sum().item())
        total += int(yb.numel())
    return 100.0 * float(correct) / float(max(1, total))


def eval_lesion30_avg(
    model: nn.Module,
    loader,
    base_seed: int,
    quant_mode: Optional[str] = None,
    dither_sigma: float = 0.0,
) -> float:
    accs = []
    for k, ls in enumerate(LESION_SEEDS):
        set_seed(int(base_seed) * 10000 + 50 + k)
        accs.append(
            eval_cls_acc(
                model,
                loader,
                lesion_frac=LESION_FRAC,
                lesion_step=LESION_STEP,
                lesion_seed=int(ls),
                quant_mode=quant_mode,
                dither_sigma=dither_sigma,
            )
        )
    return float(np.mean(accs))


def fit_one(
    task_name: str,
    model_name: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[nn.Module, float, List[float]]:
    ld = get_loaders(task_name)
    set_seed(seed)
    model = make_model(task_name, model_name, sigma_0=sigma_0)

    def loss_fn(m: nn.Module, xb: torch.Tensor, yb: torch.Tensor) -> torch.Tensor:
        logits = m(xb, return_sequence=False)
        return F.cross_entropy(logits, yb)

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m: nn.Module) -> float:
            s = eval_cls_acc(m, ld["val"], lesion_frac=0.0)
            val_traj.append(s)
            return s
    else:
        def val_fn(m: nn.Module) -> float:
            return eval_cls_acc(m, ld["val"], lesion_frac=0.0)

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


def select_dither_scales_3seed(
    task_name: str,
    lr: float,
    sigma_0: float,
    val_seeds: Sequence[int] = VAL_SEEDS,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    cached_val_sds: Optional[Dict[Tuple[float, float, int], Dict[str, torch.Tensor]]] = None,
    logger: Optional[MarathonLogger] = None,
) -> Dict[str, Any]:
    """
    Uses the 3 validation R3_TNN_VII_FP32 checkpoints for (lr, sigma_0, val_seeds) and sweeps
    4-bit dither scale sigma_dither in {0.08, 0.16, 0.28, 0.45} for Gaussian SR (R5)
    and SNN-Chaos SR (R6) without retraining.
    """
    ld = get_loaders(task_name)
    val_models: List[Tuple[int, nn.Module]] = []
    for vs in val_seeds:
        key = (float(lr), float(sigma_0), int(vs))
        if cached_val_sds is not None and key in cached_val_sds:
            m = make_model(task_name, "R3_TNN_VII_FP32", sigma_0=float(sigma_0))
            m.load_state_dict({k: v.to(DEV) for k, v in cached_val_sds[key].items()})
            if hasattr(m, "set_epoch"):
                m.set_epoch(epochs, epochs)
        else:
            m, _, _ = fit_one(
                task_name=task_name,
                model_name="R3_TNN_VII_FP32",
                lr=lr,
                sigma_0=sigma_0,
                seed=int(vs),
                epochs=epochs,
                val_every=val_every,
                track_traj=False,
            )
        m.eval()
        val_models.append((int(vs), m))

    nodith_scores: List[float] = []
    for vs, m in val_models:
        set_seed(vs * 1000 + 1)
        nodith_scores.append(eval_cls_acc(m, ld["val"], quant_mode="4bit_nodither", dither_sigma=0.0))

    sweep: Dict[str, Dict[str, Any]] = {"4bit_gaussian_sr": {}, "4bit_chaos_sr": {}}
    best_by_mode: Dict[str, Tuple[float, float]] = {}

    for qm in ("4bit_gaussian_sr", "4bit_chaos_sr"):
        best_obj = -1e9
        best_sd = float(DITHER_SIGMA_GRID[0])
        for ds in DITHER_SIGMA_GRID:
            scores = []
            for vs, m in val_models:
                set_seed(vs * 1000 + int(round(ds * 100)) + (10 if qm == "4bit_gaussian_sr" else 20))
                scores.append(eval_cls_acc(m, ld["val"], quant_mode=qm, dither_sigma=float(ds)))
            arr = np.asarray(scores, dtype=np.float64)
            mn = float(arr.mean())
            sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
            obj = mn - 0.25 * sd
            sweep[qm][f"{ds:.2f}"] = {
                "dither_sigma": float(ds),
                "val_scores": [float(x) for x in scores],
                "val_mean": mn,
                "val_sd": sd,
                "obj": obj,
            }
            if obj > best_obj:
                best_obj = obj
                best_sd = float(ds)
        best_by_mode[qm] = (best_sd, best_obj)

    for _, m in val_models:
        del m
    free_cuda()

    nd_arr = np.asarray(nodith_scores, dtype=np.float64)
    res = {
        "dither_grid": list(DITHER_SIGMA_GRID),
        "nodither_val_mean": float(nd_arr.mean()),
        "nodither_val_sd": float(nd_arr.std(ddof=1)) if len(nd_arr) > 1 else 0.0,
        "best_dither_r5_gaussian": float(best_by_mode["4bit_gaussian_sr"][0]),
        "best_dither_r6_chaos": float(best_by_mode["4bit_chaos_sr"][0]),
        "sweep": sweep,
    }
    if logger is not None:
        logger.log(
            f"[dither-val {task_name}] R4_nodith={res['nodither_val_mean']:.2f}% | "
            f"R5_gauss*={res['best_dither_r5_gaussian']:.2f} (obj={best_by_mode['4bit_gaussian_sr'][1]:.2f}) | "
            f"R6_chaos*={res['best_dither_r6_chaos']:.2f} (obj={best_by_mode['4bit_chaos_sr'][1]:.2f})",
            to_stdout=True,
        )
    return res


def ckpt_path_for(task_name: str, model_name: str) -> Path:
    return RESULTS / f"exp33b_{task_name}_{model_name}.json"


def _sync_derived_quant_ckpts(r3_state: Dict[str, Any], task_name: str) -> None:
    """Writes/updates independent checkpoint JSONs for R4, R5, R6 from R3_TNN_VII_FP32 records."""
    dither_info = r3_state.get("dither_val", {})
    r3_meta = dict(r3_state.get("meta", {}))
    r3_seeds = sorted(r3_state.get("seeds", []), key=lambda r: int(r["seed"]))

    spec_list = [
        ("R4_TNN_VII_4BitDelay_NoDither", "4bit_nodither", 0.0, "r4_nodither"),
        (
            "R5_TNN_VII_4BitDelay_GaussianSR",
            "4bit_gaussian_sr",
            float(dither_info.get("best_dither_r5_gaussian", 0.16)),
            "r5_gaussian_sr",
        ),
        (
            "R6_TNN_VII_4BitDelay_ChaosSR",
            "4bit_chaos_sr",
            float(dither_info.get("best_dither_r6_chaos", 0.16)),
            "r6_chaos_sr",
        ),
    ]
    for m_name, qm, d_sig, sub_key in spec_list:
        p = ckpt_path_for(task_name, m_name)
        meta = dict(r3_meta)
        meta["model"] = m_name
        meta["quant_mode"] = qm
        meta["dither_sigma"] = float(d_sig)
        meta["derived_from"] = "R3_TNN_VII_FP32"

        seeds_out = []
        for r in r3_seeds:
            if "quant_evals" not in r or sub_key not in r["quant_evals"]:
                continue
            qe = r["quant_evals"][sub_key]
            seeds_out.append(
                {
                    "seed": int(r["seed"]),
                    "lr": float(r["lr"]),
                    "sigma_0": float(r["sigma_0"]),
                    "quant_mode": qm,
                    "dither_sigma": float(d_sig),
                    "intact": float(qe["intact"]),
                    "lesion30": float(qe["lesion30"]),
                    "drop_l30": float(qe["intact"] - qe["lesion30"]),
                    "val": float(r["val"]),
                }
            )
        out_state = {
            "cond": f"{task_name}/{SHORT[m_name]}",
            "has_sigma": True,
            "higher_is_better": True,
            "meta": meta,
            "val_configs": r3_state.get("val_configs", {}),
            "dither_val": dither_info,
            "best_lr": r3_state.get("best_lr"),
            "best_sigma0": r3_state.get("best_sigma0"),
            "best_obj": r3_state.get("best_obj"),
            "best_dither_sigma": float(d_sig),
            "seeds": seeds_out,
            "completed": bool(r3_state.get("completed", False) and len(seeds_out) >= len(SEEDS_10)),
        }
        # Preserve any previously recorded idle_gpu latency if re-syncing
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    prev = json.load(f)
                if "idle_gpu" in prev:
                    out_state["idle_gpu"] = prev["idle_gpu"]
            except Exception:
                pass
        atomic_write_json(p, out_state)


def evaluate_seed_base(
    task_name: str,
    model_name: str,
    lr: float,
    sigma_0: float,
    seed: int,
    dither_r5: float = 0.16,
    dither_r6: float = 0.16,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    ld = get_loaders(task_name)
    model, best_val, val_traj = fit_one(
        task_name=task_name,
        model_name=model_name,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )

    set_seed(int(seed) * 10000 + 1)
    intact_acc = eval_cls_acc(model, ld["test"], lesion_frac=0.0)
    l30_acc = eval_lesion30_avg(model, ld["test"], seed)

    rec: Dict[str, Any] = {
        "intact": float(intact_acc),
        "lesion30": float(l30_acc),
        "drop_l30": float(intact_acc - l30_acc),
        "val": float(best_val),
        "val_traj": val_traj,
    }

    if model_name == "R3_TNN_VII_FP32":
        q_evals: Dict[str, Dict[str, float]] = {}
        for sub_key, qm, d_sig, offset in [
            ("r4_nodither", "4bit_nodither", 0.0, 100),
            ("r5_gaussian_sr", "4bit_gaussian_sr", float(dither_r5), 200),
            ("r6_chaos_sr", "4bit_chaos_sr", float(dither_r6), 300),
        ]:
            set_seed(int(seed) * 10000 + offset)
            q_intact = eval_cls_acc(model, ld["test"], lesion_frac=0.0, quant_mode=qm, dither_sigma=d_sig)
            q_l30 = eval_lesion30_avg(model, ld["test"], seed + offset, quant_mode=qm, dither_sigma=d_sig)
            q_evals[sub_key] = {
                "intact": float(q_intact),
                "lesion30": float(q_l30),
                "dither_sigma": float(d_sig),
            }
        rec["quant_evals"] = q_evals

    del model
    free_cuda()
    return rec


def run_single_job(task_name: str, model_name: str, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    assert task_name in TASKS, f"Unknown task: {task_name}"
    assert model_name in BASE_MODELS, f"Only base models run as jobs: {model_name}"

    ld = get_loaders(task_name)
    has_sigma = (model_name == "R3_TNN_VII_FP32")
    probe = make_model(task_name, model_name, sigma_0=0.35)
    n_params = count_params(probe)
    macs = model_macs_v7(probe, T=int(ld["T"]), per_step_readout=False)
    del probe
    free_cuda()

    err = abs(n_params - BUDGET_TARGET) / float(BUDGET_TARGET)
    assert err <= 0.01, f"Param budget mismatch for {task_name}/{model_name}: {n_params} vs {BUDGET_TARGET}"

    meta = {
        "task": task_name,
        "budget_target": int(BUDGET_TARGET),
        "model": model_name,
        "params": int(n_params),
        "macs": float(macs),
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "T": int(ld["T"]),
        "l_buf": int(ld["l_buf"]),
        "lesion_step": LESION_STEP,
        "lesion_frac": LESION_FRAC,
        "lesion_seeds": list(LESION_SEEDS),
        "primary_metric": "intact",
    }
    log = logger if logger is not None else MarathonLogger(LOG_PATH)
    ckpt = ckpt_path_for(task_name, model_name)

    if model_name != "R3_TNN_VII_FP32":
        return run_condition_resumable(
            ckpt_path=ckpt,
            val_fn=lambda lr, s0, vs: fit_one(task_name, model_name, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False)[1],
            test_fn=lambda lr, s0, sd: evaluate_seed_base(task_name, model_name, lr, s0, sd),
            has_sigma=False,
            cond_name=f"{task_name}/{SHORT[model_name]}",
            meta=meta,
            val_seeds=VAL_SEEDS,
            test_seeds=SEEDS_10,
            lr_grid=LR_GRID,
            sigma0_grid=SIGMA0_GRID,
            default_sigma0=0.35,
            higher_is_better=True,
            logger=log,
            summary_metric="intact",
        )

    # R3_TNN_VII_FP32: (1) 3-seed validation for (lr*, sigma0*), (2) 3-seed dither sweep for R5/R6, (3) 10-seed eval
    if ckpt.exists():
        with open(ckpt, "r", encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "cond": f"{task_name}/R3",
            "has_sigma": True,
            "higher_is_better": True,
            "meta": meta,
            "val_configs": {},
            "best_lr": None,
            "best_sigma0": None,
            "best_obj": None,
            "dither_val": None,
            "seeds": [],
            "completed": False,
        }

    if state.get("completed") and len(state.get("seeds", [])) >= len(SEEDS_10) and state.get("dither_val"):
        _sync_derived_quant_ckpts(state, task_name)
        log.log(f"[skip] {task_name}/R3..R6 ({ckpt.name})", to_stdout=True)
        return state

    state.setdefault("meta", {}).update(meta)

    from src.tnn_v7.stats_v7 import select_hparams_3seed

    def _on_cfg(k: str, rec: Dict[str, Any]) -> None:
        state["val_configs"][k] = rec
        atomic_write_json(ckpt, state)

    cached_val_sds: Dict[Tuple[float, float, int], Dict[str, torch.Tensor]] = {}

    def _val_r3(lr: float, s0: float, vs: int) -> float:
        m, bval, _ = fit_one(task_name, model_name, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False)
        cached_val_sds[(float(lr), float(s0), int(vs))] = {k: v.detach().cpu().clone() for k, v in m.state_dict().items()}
        del m
        free_cuda()
        return bval

    t0 = time.time()
    sel = select_hparams_3seed(
        run_fn=_val_r3,
        has_sigma=True,
        lr_grid=LR_GRID,
        sigma0_grid=SIGMA0_GRID,
        val_seeds=VAL_SEEDS,
        default_sigma0=0.35,
        higher_is_better=True,
        cached_configs=state.get("val_configs", {}),
        on_config_done=_on_cfg,
        logger=log,
        tag=f"{task_name}/R3",
    )
    state["val_configs"] = sel["configs"]
    state["best_lr"] = sel["best_lr"]
    state["best_sigma0"] = sel["best_sigma0"]
    state["best_obj"] = sel["best_obj"]
    atomic_write_json(ckpt, state)

    best_lr = float(state["best_lr"])
    best_s0 = float(state["best_sigma0"])

    if not state.get("dither_val"):
        state["dither_val"] = select_dither_scales_3seed(
            task_name=task_name,
            lr=best_lr,
            sigma_0=best_s0,
            val_seeds=VAL_SEEDS,
            epochs=DEFAULT_EPOCHS,
            val_every=DEFAULT_VAL_EVERY,
            cached_val_sds=cached_val_sds,
            logger=log,
        )
        atomic_write_json(ckpt, state)
    cached_val_sds.clear()

    d_r5 = float(state["dither_val"]["best_dither_r5_gaussian"])
    d_r6 = float(state["dither_val"]["best_dither_r6_chaos"])
    done_seeds = {int(r["seed"]) for r in state.get("seeds", [])}

    for seed in SEEDS_10:
        if int(seed) in done_seeds:
            continue
        rec = evaluate_seed_base(
            task_name=task_name,
            model_name=model_name,
            lr=best_lr,
            sigma_0=best_s0,
            seed=int(seed),
            dither_r5=d_r5,
            dither_r6=d_r6,
        )
        rec["seed"] = int(seed)
        rec["lr"] = best_lr
        rec["sigma_0"] = best_s0
        state["seeds"].append(rec)
        done_seeds.add(int(seed))
        atomic_write_json(ckpt, state)
        _sync_derived_quant_ckpts(state, task_name)
        free_cuda()
        q = rec["quant_evals"]
        log.log(
            f"[test {task_name}/R3..R6] seed={seed} R3={rec['intact']:.2f}% (L30={rec['lesion30']:.2f}%) | "
            f"R4={q['r4_nodither']['intact']:.2f}% R5={q['r5_gaussian_sr']['intact']:.2f}% "
            f"R6={q['r6_chaos_sr']['intact']:.2f}% (L30={q['r6_chaos_sr']['lesion30']:.2f}%)"
        )

    state["completed"] = True
    state["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(ckpt, state)
    _sync_derived_quant_ckpts(state, task_name)

    d3 = describe_10seed([float(r["intact"]) for r in state["seeds"]])
    d6 = describe_10seed([float(r["quant_evals"]["r6_chaos_sr"]["intact"]) for r in state["seeds"]])
    log.log(
        f"[done] {task_name}/R3..R6: lr*={best_lr:.0e} s0*={best_s0:.2f} d5*={d_r5:.2f} d6*={d_r6:.2f} | "
        f"R3={d3['mean']:.2f}+/-{d3['sd']:.2f}% R6={d6['mean']:.2f}+/-{d6['sd']:.2f}%",
        to_stdout=True,
    )
    return state


def _probe_exp33b_task_vram(task_name: str, logger: MarathonLogger) -> Dict[str, Any]:
    ld = get_loaders(task_name)
    xb, yb = next(iter(ld["train"]))

    def _step() -> None:
        m = make_model(task_name, "R3_TNN_VII_FP32", sigma_0=0.35)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
        x_d = xb.to(DEV, non_blocking=True)
        y_d = yb.to(DEV, non_blocking=True)
        out = m(x_d, return_sequence=False)
        loss = F.cross_entropy(out, y_d)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        del m, opt, out, loss, x_d, y_d

    return probe_single_batch_vram(
        probe_fn=_step,
        vram_budget_gb=12.0,
        hard_max_workers=2,
        logger=logger,
        label=f"Exp33B-{task_name}(T={ld['T']})",
    )


def run_parallel_training(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    avail_gb = get_windows_avail_commit_gb()
    logger.log(
        f"=== Exp 33 Step 1: Auto-VRAM-Probed Parallel Long-Horizon Training (avail_commit={avail_gb:.2f} GB, cap<=12.4 GB) ===",
        to_stdout=True,
    )

    # Order longest jobs (R3 on RA & RB) first so 2 parallel workers stay saturated without leaving a slot idle
    ordered_pairs: List[Tuple[str, str]] = [
        ("RA", "R3_TNN_VII_FP32"),
        ("RB", "R3_TNN_VII_FP32"),
        ("RA", "R1_IsoMAC_Causal_Transformer"),
        ("RB", "R1_IsoMAC_Causal_Transformer"),
        ("RA", "R2_MultiTap_Delay_GRU"),
        ("RB", "R2_MultiTap_Delay_GRU"),
    ]
    jobs: List[List[str]] = []
    skipped = 0
    pending_tasks = set()
    for task_name, m_name in ordered_pairs:
        p = ckpt_path_for(task_name, m_name)
        if p.exists():
            try:
                with open(p, "r", encoding="utf-8") as f:
                    st = json.load(f)
                if st.get("completed") and len(st.get("seeds", [])) >= len(SEEDS_10):
                    if m_name != "R3_TNN_VII_FP32" or st.get("dither_val"):
                        if m_name == "R3_TNN_VII_FP32":
                            _sync_derived_quant_ckpts(st, task_name)
                        skipped += 1
                        continue
            except Exception:
                pass
        jobs.append(["--single-job", task_name, m_name])
        pending_tasks.add(task_name)

    logger.log(
        f"[Exp 33B] Pending base jobs: {len(jobs)} / {len(ordered_pairs)} (skipped complete: {skipped})",
        to_stdout=True,
    )
    if jobs:
        probes = [_probe_exp33b_task_vram(t, logger=logger) for t in sorted(pending_tasks)]
        max_w = min(2, min(int(pr["max_workers"]) for pr in probes))
        est_vram = max(float(pr["est_worker_vram_gb"]) for pr in probes)
        run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=jobs,
            max_workers=max_w,
            min_avail_commit_gb=2.8,
            max_dedicated_vram_gb=12.4,
            est_worker_vram_gb=est_vram,
            logger=logger,
        )

    free_cuda()
    logger.log("=== Exp 33 Step 1 Complete ===", to_stdout=True)


# ------------------------------------------------------------------ Step 2: Strict Single-Process Idle-GPU Pass
def _capture_and_time_kernel(
    fn: Callable[[], Any],
    n_warmup: int = 5,
    n_iters: int = 30,
) -> Tuple[float, float, float, Any]:
    """Measures peak VRAM (MB), Eager ms/batch, and CUDA Graph ms/batch for a zero-arg callable."""
    vram_mb = measure_peak_vram_mb(fn)
    eager_ms = time_ms(fn, n_warmup=n_warmup, n_iters=n_iters)

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.no_grad(), torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.no_grad(), torch.cuda.graph(g):
        static_out = fn()
    cg_ms = time_ms(g.replay, n_warmup=n_warmup, n_iters=n_iters)
    out_cg = tuple(t.clone() for t in static_out) if isinstance(static_out, tuple) else static_out.clone()
    del g, static_out
    return float(vram_mb), float(eager_ms), float(cg_ms), out_cg


@torch.no_grad()
def run_part33a_idle_gpu_benchmark(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Part 33A (Strict Single-Process Idle-GPU):
    Benchmarks Unfused_PyTorch_2Tap_Gather vs SlotFactorized_TensorCore_SpinorGather
    (and CudaInline_Fused if available) across N in {16, 32, 64, 128, 256} and T in {20, 128}
    at batch=256, d_h=32, B_freq=4 with dedicated VRAM cap <= 12.48 GB (zero WDDM spillover).
    """
    free_cuda()
    logger.log("=== Exp 33 Step 2A: Idle-GPU Kernel Benchmark (Part 33A) ===", to_stdout=True)
    probe = probe_and_build_cuda_fused_gather(try_compile=True)
    probe_clean = {
        "has_wsl_triton": bool(probe["has_wsl_triton"]),
        "has_inline_cuda": bool(probe["has_inline_cuda"]),
        "reason": str(probe["reason"]),
    }
    logger.log(f"[33A probe] {probe_clean}", to_stdout=True)

    if not torch.cuda.is_available():
        out = {"cuda_available": False, "probe": probe_clean, "records": []}
        atomic_write_json(RESULTS / "exp33a_kernel_benchmark.json", out)
        return out

    # Enforce <= 12.48 GB per-process allocation cap so large (N, T) trigger clean OutOfMemoryError instead of WDDM spillover
    torch.cuda.set_per_process_memory_fraction(0.78, 0)

    B, dh, Bf = 256, 32, 4
    records: List[Dict[str, Any]] = []

    try:
        for T_val, l_buf in PART33A_TS:
            for N in PART33A_NS:
                set_seed(3300 + T_val * 10 + N)
                ring = torch.randn(B, l_buf, N, dh, device=DEV, dtype=torch.float32)
                delta = torch.rand(B, N, N, device=DEV, dtype=torch.float32) * (l_buf - 1.1)
                A = torch.softmax(torch.randn(B, N, N, device=DEV, dtype=torch.float32), dim=-1)
                w_far = torch.rand(B, N, N, device=DEV, dtype=torch.float32)
                omega = torch.tensor([0.4, 0.9, 1.6, 2.5], device=DEV, dtype=torch.float32)
                theta_p = torch.randn(N, Bf, device=DEV, dtype=torch.float32)
                eta = torch.full((Bf,), 0.03, device=DEV, dtype=torch.float32)

                rec: Dict[str, Any] = {
                    "T": int(T_val),
                    "l_buf": int(l_buf),
                    "N": int(N),
                    "batch": int(B),
                    "d_h": int(dh),
                    "B_freq": int(Bf),
                }

                # 1. Unfused_PyTorch_2Tap_Gather
                ref_out = None
                try:
                    def _run_unfused():
                        return unfused_2tap_spinor_gather(
                            ring, delta, A, w_far,
                            mode="complex_spinor", omega=omega, theta_phase=theta_p, eta_decohere=eta, B_freq=Bf,
                        )

                    ref_out = _run_unfused()
                    ref_clone = tuple(t.clone() for t in ref_out)
                    u_vram, u_eager, u_cg, u_cg_out = _capture_and_time_kernel(_run_unfused, n_warmup=5, n_iters=30)
                    u_cg_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref_clone, u_cg_out))
                    rec["unfused"] = {
                        "oom": False,
                        "peak_vram_mb": round(u_vram, 3),
                        "eager_ms": round(u_eager, 4),
                        "cudagraph_ms": round(u_cg, 4),
                        "speedup_cg_vs_eager_x": round(u_eager / max(1e-6, u_cg), 3),
                        "cudagraph_max_abs_diff": u_cg_diff,
                        "cudagraph_bit_exact": bool(u_cg_diff == 0.0),
                    }
                    ref_out = ref_clone
                    del u_cg_out
                except torch.cuda.OutOfMemoryError:
                    rec["unfused"] = {"oom": True, "reason": "OutOfMemoryError (>12.48 GB cap)"}
                free_cuda()

                # 2. SlotFactorized_TensorCore_SpinorGather
                slot_mod = SlotFactorizedSpinorGather(n_elements=N, l_buf=l_buf, B_freq=Bf).to(DEV).eval()
                try:
                    def _run_slot():
                        return slot_mod(
                            ring, delta, A, w_far,
                            mode="complex_spinor", omega=omega, theta_phase=theta_p, eta_decohere=eta,
                        )

                    s_ref = _run_slot()
                    s_clone = tuple(t.clone() for t in s_ref)
                    s_vram, s_eager, s_cg, s_cg_out = _capture_and_time_kernel(_run_slot, n_warmup=5, n_iters=30)
                    s_cg_diff = max(float((a - b).abs().max().item()) for a, b in zip(s_clone, s_cg_out))
                    fwd_diff_tf32 = (
                        max(float((a - b).abs().max().item()) for a, b in zip(ref_out, s_clone))
                        if ref_out is not None
                        else None
                    )
                    fwd_diff_fp32 = None
                    if ref_out is not None:
                        prev_prec = torch.get_float32_matmul_precision()
                        torch.set_float32_matmul_precision("highest")
                        s_fp32 = _run_slot()
                        fwd_diff_fp32 = max(float((a - b).abs().max().item()) for a, b in zip(ref_out, s_fp32))
                        torch.set_float32_matmul_precision(prev_prec)
                        del s_fp32
                    rec["slot_factorized"] = {
                        "oom": False,
                        "peak_vram_mb": round(s_vram, 3),
                        "eager_ms": round(s_eager, 4),
                        "cudagraph_ms": round(s_cg, 4),
                        "speedup_cg_vs_eager_x": round(s_eager / max(1e-6, s_cg), 3),
                        "fwd_max_abs_diff_vs_unfused": fwd_diff_fp32,
                        "fwd_max_abs_diff_tf32": fwd_diff_tf32,
                        "fwd_equiv_pass": (fwd_diff_fp32 < 1e-5) if fwd_diff_fp32 is not None else None,
                        "cudagraph_max_abs_diff": s_cg_diff,
                        "cudagraph_bit_exact": bool(s_cg_diff == 0.0),
                    }
                    if not rec["unfused"]["oom"]:
                        u_v = rec["unfused"]["peak_vram_mb"]
                        rec["vram_reduction_pct"] = round(100.0 * (u_v - s_vram) / max(1e-6, u_v), 2)
                        rec["speedup_cg_vs_unfused_cg_x"] = round(
                            rec["unfused"]["cudagraph_ms"] / max(1e-6, s_cg), 3
                        )
                    del s_clone, s_cg_out
                except torch.cuda.OutOfMemoryError:
                    rec["slot_factorized"] = {"oom": True, "reason": "OutOfMemoryError (>12.48 GB cap)"}
                del slot_mod
                free_cuda()

                # 3. Optional CudaInline_Fused (only if compiled)
                if probe_clean["has_inline_cuda"]:
                    cu_mod = CudaFusedRegisterSpinorGather(n_elements=N, l_buf=l_buf, B_freq=Bf, try_compile=True).to(DEV).eval()
                    try:
                        def _run_cu():
                            return cu_mod(
                                ring, delta, A, w_far,
                                mode="complex_spinor", omega=omega, theta_phase=theta_p, eta_decohere=eta,
                            )

                        c_ref = _run_cu()
                        c_clone = tuple(t.clone() for t in c_ref)
                        c_vram, c_eager, c_cg, c_cg_out = _capture_and_time_kernel(_run_cu, n_warmup=5, n_iters=30)
                        c_cg_diff = max(float((a - b).abs().max().item()) for a, b in zip(c_clone, c_cg_out))
                        c_fwd_diff = (
                            max(float((a - b).abs().max().item()) for a, b in zip(ref_out, c_clone))
                            if ref_out is not None
                            else None
                        )
                        rec["cuda_inline_fused"] = {
                            "oom": False,
                            "peak_vram_mb": round(c_vram, 3),
                            "eager_ms": round(c_eager, 4),
                            "cudagraph_ms": round(c_cg, 4),
                            "fwd_max_abs_diff_vs_unfused": c_fwd_diff,
                            "cudagraph_max_abs_diff": c_cg_diff,
                        }
                        del c_clone, c_cg_out
                    except torch.cuda.OutOfMemoryError:
                        rec["cuda_inline_fused"] = {"oom": True}
                    del cu_mod
                    free_cuda()

                records.append(rec)
                u_str = "OOM" if rec["unfused"]["oom"] else f"{rec['unfused']['peak_vram_mb']:.1f}MB/{rec['unfused']['cudagraph_ms']:.3f}ms"
                s_str = "OOM" if rec["slot_factorized"]["oom"] else f"{rec['slot_factorized']['peak_vram_mb']:.1f}MB/{rec['slot_factorized']['cudagraph_ms']:.3f}ms"
                logger.log(f"  [33A T={T_val} l={l_buf} N={N}] unfused={u_str} | slot={s_str}", to_stdout=True)

                del ring, delta, A, w_far, omega, theta_p, eta, ref_out
                free_cuda()
    finally:
        torch.cuda.set_per_process_memory_fraction(1.0, 0)

    out = {
        "cuda_available": True,
        "batch": int(B),
        "d_h": int(dh),
        "B_freq": int(Bf),
        "n_iters": 30,
        "vram_cap_gb": 12.48,
        "probe": probe_clean,
        "records": records,
    }
    atomic_write_json(RESULTS / "exp33a_kernel_benchmark.json", out)
    logger.log("Saved results/exp33a_kernel_benchmark.json", to_stdout=True)
    return out


@torch.no_grad()
def run_part33b_idle_gpu_latency(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Part 33B Idle-GPU CUDA Graph Latency Pass:
    Measures uncontested Eager & CUDA Graph ms/batch and verifies bit-exactness (max_abs_diff == 0.0)
    on deterministic models (R1, R2, R3, R4, R6) across RA (T=196) and RB (T=128), writing numbers
    back into each per-condition JSON.
    """
    free_cuda()
    logger.log("=== Exp 33 Step 2B: Idle-GPU Long-Horizon Model Latency & CUDAGraph Pass ===", to_stdout=True)
    if not torch.cuda.is_available():
        return {"cuda_available": False, "tasks": {}}

    bench_out: Dict[str, Any] = {"cuda_available": True, "batch_size": 128, "tasks": {}}

    for task_name in TASKS:
        ld = get_loaders(task_name)
        xb, _ = next(iter(ld["test"]))
        xb = xb[:128].to(DEV).contiguous()
        task_rec: Dict[str, Any] = {"T": int(ld["T"]), "models": {}}

        for m_name in ALL_MODELS:
            ckpt_p = ckpt_path_for(task_name, m_name)
            d_sig = 0.0
            if ckpt_p.exists():
                try:
                    with open(ckpt_p, "r", encoding="utf-8") as f:
                        st = json.load(f)
                    d_sig = float(st.get("best_dither_sigma", 0.16 if "SR" in m_name else 0.0))
                except Exception:
                    d_sig = 0.16 if "SR" in m_name else 0.0
            elif "SR" in m_name:
                d_sig = 0.16

            m = make_model(task_name, m_name, sigma_0=0.35).eval()
            kw: Dict[str, Any] = dict(return_sequence=False)
            if m_name in ("R4_TNN_VII_4BitDelay_NoDither", "R5_TNN_VII_4BitDelay_GaussianSR", "R6_TNN_VII_4BitDelay_ChaosSR"):
                kw["dither_sigma"] = float(d_sig)

            eager_ms = time_ms(m, xb, n_warmup=5, n_iters=25, **kw)
            vram_mb = measure_peak_vram_mb(m, xb, **kw)

            y_ref = m(xb, **kw).clone()
            cg = CUDAGraphV7Wrapper(m, xb, **kw)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            cg_ms = time_ms(cg, xb, n_warmup=5, n_iters=25)

            is_stochastic = (m_name == "R5_TNN_VII_4BitDelay_GaussianSR")
            bit_exact = bool(diff == 0.0)
            if not is_stochastic:
                assert bit_exact, f"CUDAGraph non-exact on {task_name}/{m_name}: diff={diff}"

            m_rec = {
                "params": int(count_params(m)),
                "macs": float(model_macs_v7(m, T=int(ld["T"]), per_step_readout=False)),
                "eager_ms_per_batch": round(float(eager_ms), 4),
                "cudagraph_ms_per_batch": round(float(cg_ms), 4),
                "speedup_x": round(float(eager_ms / max(1e-6, cg_ms)), 3),
                "peak_vram_mb": round(float(vram_mb), 3),
                "cudagraph_max_abs_diff": diff,
                "cudagraph_bit_exact": bit_exact,
                "stochastic_rng_in_forward": is_stochastic,
            }
            task_rec["models"][m_name] = m_rec
            logger.log(
                f"  [idle-gpu {task_name}] {SHORT[m_name]}: eager={eager_ms:.3f}ms cg={cg_ms:.3f}ms "
                f"({eager_ms / max(1e-6, cg_ms):.2f}x) vram={vram_mb:.1f}MB diff={diff:.1e}",
                to_stdout=True,
            )

            if ckpt_p.exists():
                try:
                    with open(ckpt_p, "r", encoding="utf-8") as f:
                        st_upd = json.load(f)
                    st_upd["idle_gpu"] = m_rec
                    atomic_write_json(ckpt_p, st_upd)
                except Exception:
                    pass

            del cg, m, y_ref, y_cg
            free_cuda()

        bench_out["tasks"][task_name] = task_rec

    logger.log("[idle-gpu 33B] All Idle-GPU latency and deterministic CUDAGraph checks PASS", to_stdout=True)
    return bench_out


def aggregate(
    logger: Optional[MarathonLogger] = None,
    idle_33a: Optional[Dict[str, Any]] = None,
    idle_33b: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(LOG_PATH)

    # Ensure R4/R5/R6 JSONs are synced from R3 if R3 exists
    for task_name in TASKS:
        r3_p = ckpt_path_for(task_name, "R3_TNN_VII_FP32")
        if r3_p.exists():
            with open(r3_p, "r", encoding="utf-8") as f:
                r3_st = json.load(f)
            _sync_derived_quant_ckpts(r3_st, task_name)

    if idle_33a is None:
        p33a = RESULTS / "exp33a_kernel_benchmark.json"
        if p33a.exists():
            with open(p33a, "r", encoding="utf-8") as f:
                idle_33a = json.load(f)
        else:
            idle_33a = run_part33a_idle_gpu_benchmark(log)

    if idle_33b is None:
        prev = RESULTS / "exp33_fast_kernel_and_long_horizon.json"
        if prev.exists():
            try:
                with open(prev, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if "idle_gpu_33b" in old:
                    idle_33b = old["idle_gpu_33b"]
            except Exception:
                idle_33b = None
    if idle_33b is None:
        idle_33b = run_part33b_idle_gpu_latency(log)

    tasks_out: Dict[str, Any] = {}
    for task_name in TASKS:
        raw: Dict[str, Dict[str, Any]] = {}
        for m_name in ALL_MODELS:
            p = ckpt_path_for(task_name, m_name)
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint: {p}")
            with open(p, "r", encoding="utf-8") as f:
                st = json.load(f)
            assert len(st.get("seeds", [])) >= len(SEEDS_10), f"Incomplete seeds in {p}"
            raw[m_name] = st

        per_seed: Dict[str, Dict[str, List[float]]] = {}
        desc: Dict[str, Dict[str, Dict[str, float]]] = {}
        hparams: Dict[str, Any] = {}

        for m_name in ALL_MODELS:
            st = raw[m_name]
            seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))[:len(SEEDS_10)]
            per_seed[m_name] = {
                mk: [float(r[mk]) for r in seeds_sorted]
                for mk in ("intact", "lesion30", "drop_l30")
            }
            desc[m_name] = {
                mk: describe_10seed(per_seed[m_name][mk])
                for mk in ("intact", "lesion30", "drop_l30")
            }
            hparams[m_name] = {
                "best_lr": float(st["best_lr"]),
                "best_sigma0": float(st["best_sigma0"]),
                "best_dither_sigma": float(st.get("best_dither_sigma", 0.0)),
                "params": int(st["meta"]["params"]),
                "macs": float(st["meta"]["macs"]),
                "dither_val": st.get("dither_val"),
            }

        tests: Dict[str, Dict[str, Any]] = {}
        for family_name, pairs in [("arch", CONTRASTS_ARCH), ("quant", CONTRASTS_QUANT)]:
            fam_out: Dict[str, Dict[str, Any]] = {}
            for mk in ("intact", "lesion30"):
                fam: Dict[str, Any] = {}
                for a, b, label in pairs:
                    tr = paired_test_v7(per_seed[a][mk], per_seed[b][mk], tost_margin=1.0)
                    tr["label"] = label
                    tr["a"] = a
                    tr["b"] = b
                    fam[f"{a}__vs__{b}"] = tr
                add_holm(fam, key="p_t", out_key="p_holm")
                add_holm(fam, key="p_pm", out_key="p_pm_holm")
                fam_out[mk] = fam
            tests[family_name] = fam_out

        tasks_out[task_name] = {
            "T": int(raw["R3_TNN_VII_FP32"]["meta"]["T"]),
            "l_buf": int(raw["R3_TNN_VII_FP32"]["meta"]["l_buf"]),
            "hparams": hparams,
            "per_seed": per_seed,
            "desc": desc,
            "tests": tests,
        }

    summary = {
        "experiment": "exp33_fast_kernel_and_long_horizon",
        "budget_target": BUDGET_TARGET,
        "epochs": DEFAULT_EPOCHS,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "models": ALL_MODELS,
        "idle_gpu_33a": idle_33a,
        "idle_gpu_33b": idle_33b,
        "tasks": tasks_out,
    }
    atomic_write_json(RESULTS / "exp33_fast_kernel_and_long_horizon.json", summary)
    log.log("Saved results/exp33_fast_kernel_and_long_horizon.json", to_stdout=True)
    return summary


# ------------------------------------------------------------------ Plotting (2 rows x 3 cols, 300 DPI, adjustText)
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

    fig = plt.figure(figsize=(20.6, 12.4))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.30)

    recs = summary["idle_gpu_33a"].get("records", [])
    ns = PART33A_NS
    x_idx = np.arange(len(ns))

    # (a) Idle-GPU CUDA Graph & Eager kernel latency scaling (N=16 -> 256)
    ax_a = fig.add_subplot(gs[0, 0])
    a_texts = []
    series_a = [
        (20, "unfused", "eager_ms", "Unfused Eager (T=20)", "#7F8C8D", ":v"),
        (20, "unfused", "cudagraph_ms", "Unfused CG (T=20)", "#34495E", "-s"),
        (20, "slot_factorized", "eager_ms", "SlotFact Eager (T=20)", "#E67E22", "--^"),
        (20, "slot_factorized", "cudagraph_ms", "SlotFact CG (T=20)", "#C0392B", "-o"),
        (128, "unfused", "cudagraph_ms", "Unfused CG (T=128)", "#2980B9", "-D"),
        (128, "slot_factorized", "cudagraph_ms", "SlotFact CG (T=128)", "#8E44AD", "-P"),
    ]
    for t_val, impl, field, lbl, col, fmt in series_a:
        xs, ys = [], []
        oom_ns = []
        for idx_n, n_val in enumerate(ns):
            match = [r for r in recs if r["T"] == t_val and r["N"] == n_val]
            if not match:
                continue
            sub = match[0].get(impl, {})
            if sub.get("oom", True):
                oom_ns.append(idx_n)
            else:
                xs.append(idx_n)
                ys.append(float(sub[field]))
        if xs:
            ax_a.plot(xs, ys, fmt, ms=4.5, lw=1.7, color=col, label=lbl, zorder=4)
            if oom_ns:
                a_texts.append(
                    ax_a.text(
                        xs[-1] + 0.10, ys[-1], f"OOM@{ns[oom_ns[0]]}",
                        fontsize=6.8, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.86),
                    )
                )
    ax_a.set_yscale("log")
    ax_a.set_xlim(-0.2, len(ns) - 0.35)
    ax_a.set_ylim(0.15, 220.0)
    ax_a.set_xticks(x_idx)
    ax_a.set_xticklabels([str(n) for n in ns], fontweight="bold")
    ax_a.set_xlabel("Network Elements N (batch=256, d_h=32)")
    ax_a.set_ylabel("Latency (ms/batch, log scale)")
    ax_a.set_title("(a) Idle-GPU Kernel Latency Scaling (Eager vs CUDAGraph)", fontweight="bold")
    ax_a.legend(loc="upper left", fontsize=6.7, framealpha=0.94)
    ax_a.grid(True, which="both", ls="--", alpha=0.32)
    if a_texts:
        adjust_text(
            a_texts, ax=ax_a,
            expand=(1.22, 1.35), force_text=(0.7, 0.7),
            arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.6, alpha=0.75),
        )

    # (b) Idle-GPU Peak VRAM (MB) scaling (N=16 -> 256)
    ax_b = fig.add_subplot(gs[0, 1])
    b_texts = []
    series_b = [
        (20, "unfused", "Unfused (T=20, l=12)", "#34495E", "-s"),
        (20, "slot_factorized", "SlotFact (T=20, l=12)", "#C0392B", "-o"),
        (128, "unfused", "Unfused (T=128, l=32)", "#2980B9", "--D"),
        (128, "slot_factorized", "SlotFact (T=128, l=32)", "#8E44AD", "--P"),
    ]
    for t_val, impl, lbl, col, fmt in series_b:
        xs, ys = [], []
        oom_ns = []
        for idx_n, n_val in enumerate(ns):
            match = [r for r in recs if r["T"] == t_val and r["N"] == n_val]
            if not match:
                continue
            sub = match[0].get(impl, {})
            if sub.get("oom", True):
                oom_ns.append(idx_n)
            else:
                xs.append(idx_n)
                ys.append(float(sub["peak_vram_mb"]))
        if xs:
            ax_b.plot(xs, ys, fmt, ms=4.8, lw=1.8, color=col, label=lbl, zorder=4)
            if oom_ns:
                b_texts.append(
                    ax_b.text(
                        xs[-1], ys[-1] * 0.85, f"OOM@{ns[oom_ns[0]]}",
                        fontsize=6.9, color=col, fontweight="bold",
                        bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.82),
                    )
                )
    ax_b.axhline(12480.0, color="#7B241C", ls=":", lw=1.3, label="12.48 GB VRAM Cap")
    ax_b.set_yscale("log")
    ax_b.set_xticks(x_idx)
    ax_b.set_xticklabels([str(n) for n in ns], fontweight="bold")
    ax_b.set_xlabel("Network Elements N (batch=256, d_h=32)")
    ax_b.set_ylabel("Peak Allocated VRAM (MB, log scale)")
    ax_b.set_title("(b) Idle-GPU Peak VRAM Scaling (<=12.48 GB Cap)", fontweight="bold")
    ax_b.legend(loc="upper left", fontsize=7.0, framealpha=0.94)
    ax_b.grid(True, which="both", ls="--", alpha=0.32)
    if b_texts:
        adjust_text(b_texts, ax=ax_b, expand=(1.15, 1.25), force_text=(0.5, 0.5))

    # (c) & (d) Task R-A and Task R-B: Intact & 30%-Destruction Accuracy (R1..R6)
    for ax_pos, task_name, panel_tag in [(gs[0, 2], "RA", "(c)"), (gs[1, 0], "RB", "(d)")]:
        ax = fig.add_subplot(ax_pos)
        td = summary["tasks"][task_name]["desc"]
        xm = np.arange(len(ALL_MODELS))
        w = 0.36
        int_m = [float(td[m]["intact"]["mean"]) for m in ALL_MODELS]
        int_s = [float(td[m]["intact"]["sd"]) for m in ALL_MODELS]
        l30_m = [float(td[m]["lesion30"]["mean"]) for m in ALL_MODELS]
        l30_s = [float(td[m]["lesion30"]["sd"]) for m in ALL_MODELS]
        bar_cols = [COLS[SHORT[m]] for m in ALL_MODELS]

        b1 = ax.bar(xm - w / 2, int_m, w, yerr=int_s, capsize=2.2, color=bar_cols, edgecolor="k", alpha=0.90, label="Intact")
        b2 = ax.bar(xm + w / 2, l30_m, w, yerr=l30_s, capsize=2.2, color=bar_cols, edgecolor="k", hatch="//", alpha=0.58, label="30% Lesion (t=40)")

        for bi in range(len(ALL_MODELS)):
            ax.text(b1[bi].get_x() + w / 2, int_m[bi] + int_s[bi] + 1.0, f"{int_m[bi]:.1f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold")
            ax.text(b2[bi].get_x() + w / 2, l30_m[bi] + l30_s[bi] + 1.0, f"{l30_m[bi]:.1f}", ha="center", va="bottom", fontsize=6.6)

        lo_y = min(min(m - s for m, s in zip(int_m, int_s)), min(m - s for m, s in zip(l30_m, l30_s)))
        hi_y = max(max(m + s for m, s in zip(int_m, int_s)), max(m + s for m, s in zip(l30_m, l30_s)))
        ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9, alpha=0.55)
        ax.set_ylim(max(0.0, lo_y - 10.0), max(106.0, min(126.0, hi_y + 8.0)))
        ax.set_xticks(xm)
        ax.set_xticklabels([SHORT[m] for m in ALL_MODELS], fontweight="bold")
        ax.set_ylabel("Classification Accuracy (%)")
        ax.set_title(f"{panel_tag} {TASK_TITLES[task_name]}", fontweight="bold")
        ax.legend(loc="lower right", fontsize=7.5, framealpha=0.94)
        ax.grid(axis="y", ls="--", alpha=0.35)

    # (e) 4-Bit Delay Quantization & Gaussian vs SNN-Chaos SR Dithering paired gain
    ax_e = fig.add_subplot(gs[1, 1])
    q_rows = [
        ("R5 - R4 (Intact)", "R5_TNN_VII_4BitDelay_GaussianSR__vs__R4_TNN_VII_4BitDelay_NoDither", "intact"),
        ("R6 - R4 (Intact)", "R6_TNN_VII_4BitDelay_ChaosSR__vs__R4_TNN_VII_4BitDelay_NoDither", "intact"),
        ("R6 - R5 (Intact)", "R6_TNN_VII_4BitDelay_ChaosSR__vs__R5_TNN_VII_4BitDelay_GaussianSR", "intact"),
        ("R5 - R4 (L30)", "R5_TNN_VII_4BitDelay_GaussianSR__vs__R4_TNN_VII_4BitDelay_NoDither", "lesion30"),
        ("R6 - R4 (L30)", "R6_TNN_VII_4BitDelay_ChaosSR__vs__R4_TNN_VII_4BitDelay_NoDither", "lesion30"),
        ("R6 - R5 (L30)", "R6_TNN_VII_4BitDelay_ChaosSR__vs__R5_TNN_VII_4BitDelay_GaussianSR", "lesion30"),
    ]
    xe = np.arange(len(q_rows))
    we = 0.34
    e_lo, e_hi = -2.0, 2.0
    for t_name, col, xoff, lbl in [("RA", "#2980B9", -we / 2, "Task R-A (T=196)"), ("RB", "#C0392B", +we / 2, "Task R-B (T=128)")]:
        tq = summary["tasks"][t_name]["tests"]["quant"]
        diffs, yerr_lo, yerr_hi, stars = [], [], [], []
        for _, ckey, mk in q_rows:
            tr = tq[mk][ckey]
            d = float(tr["mean_diff"])
            lo, hi = tr["ci95"] if tr["ci95"] else (d, d)
            diffs.append(d)
            yerr_lo.append(max(0.0, d - lo))
            yerr_hi.append(max(0.0, hi - d))
            stars.append(_sig_star(float(tr["p_holm"])))
            e_lo = min(e_lo, lo - 0.8)
            e_hi = max(e_hi, hi + 1.0)
        bars = ax_e.bar(xe + xoff, diffs, we, yerr=[yerr_lo, yerr_hi], capsize=2.3, color=col, edgecolor="k", alpha=0.84, label=lbl)
        for bi in range(len(q_rows)):
            yv = diffs[bi] + (yerr_hi[bi] + 0.15 if diffs[bi] >= 0 else -(yerr_lo[bi] + 0.15))
            va = "bottom" if diffs[bi] >= 0 else "top"
            ax_e.text(bars[bi].get_x() + we / 2, yv, f"{diffs[bi]:+.2f}{stars[bi]}", ha="center", va=va, fontsize=6.4, fontweight="bold")
    ax_e.axhline(0.0, color="k", lw=0.9)
    ax_e.set_xticks(xe)
    ax_e.set_xticklabels([r[0] for r in q_rows], rotation=18, ha="right", fontsize=7.6, fontweight="bold")
    ax_e.set_ylim(e_lo - 0.8, e_hi + 0.8)
    ax_e.set_ylabel("Paired Accuracy Gain (pt, 95% CI)")
    ax_e.set_title("(e) 4-Bit Delay Quantization & SR Dithering Paired Gain", fontweight="bold")
    ax_e.legend(loc="upper right", fontsize=7.3, framealpha=0.94)
    ax_e.grid(axis="y", ls="--", alpha=0.35)

    # (f) Long-horizon Idle-GPU CUDA Graph latency vs 30%-destruction survival Pareto (R1..R6)
    ax_f = fig.add_subplot(gs[1, 2])
    f_texts = []
    px, py = [], []
    for t_name, marker, is_filled in [("RA", "o", True), ("RB", "^", False)]:
        td = summary["tasks"][t_name]["desc"]
        ig = summary["idle_gpu_33b"]["tasks"][t_name]["models"]
        for m_name in ALL_MODELS:
            col = COLS[SHORT[m_name]]
            xi = float(ig[m_name]["cudagraph_ms_per_batch"])
            yi = float(td[m_name]["lesion30"]["mean"])
            px.append(xi)
            py.append(yi)
            ax_f.scatter(
                xi, yi,
                marker=marker, s=62 if is_filled else 54,
                color=col if is_filled else "white",
                edgecolor=col, linewidths=1.7, zorder=4,
            )
            f_texts.append(
                ax_f.text(
                    xi, yi, f"{t_name} {SHORT[m_name]}",
                    fontsize=7.2, color=col, fontweight="bold" if is_filled else "normal",
                    bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.84),
                    zorder=5,
                )
            )
    ax_f.scatter([], [], marker="o", s=50, color="#34495E", label="Task R-A (T=196, filled)")
    ax_f.scatter([], [], marker="^", s=50, color="white", edgecolor="#34495E", linewidths=1.5, label="Task R-B (T=128, open)")
    ax_f.set_xlim(max(0.0, min(px) * 0.75), max(px) * 1.18)
    ax_f.set_ylim(max(0.0, min(py) - 6.0), min(102.0, max(py) + 6.0))
    ax_f.set_xlabel("Idle-GPU CUDA Graph Latency (ms / 128-batch)")
    ax_f.set_ylabel("30%-Destruction Survival Accuracy (%, t=40)")
    ax_f.set_title("(f) Idle-GPU CUDAGraph Latency vs 30%-Destruction Pareto", fontweight="bold")
    ax_f.legend(loc="lower right", fontsize=7.3, framealpha=0.94)
    ax_f.grid(ls="--", alpha=0.35)
    adjust_text(
        f_texts, x=px, y=py, ax=ax_f,
        expand=(1.22, 1.25), force_text=(0.65, 0.65), force_points=(0.45, 0.45),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.6, alpha=0.75),
    )

    fig.suptitle(
        "Exp 33 (TNN-VII): HBM-Free Kernel Scaling & Long-Horizon Occluded / Spectral 4-Bit Delay SR (24K, 10 Seeds)",
        fontsize=12.4, fontweight="bold", y=0.985,
    )
    out_png = FIGS / "exp33_fast_kernel_long_horizon.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n==================== PART 33A KERNEL BENCHMARK ====================")
    print("Probe:", summary["idle_gpu_33a"].get("probe"))
    for r in summary["idle_gpu_33a"].get("records", []):
        u = r["unfused"]
        s = r["slot_factorized"]
        u_str = "OOM" if u.get("oom") else f"vram={u['peak_vram_mb']:.1f}MB cg={u['cudagraph_ms']:.3f}ms"
        s_str = "OOM" if s.get("oom") else f"vram={s['peak_vram_mb']:.1f}MB cg={s['cudagraph_ms']:.3f}ms diff={s.get('fwd_max_abs_diff_vs_unfused')}"
        print(f"  T={r['T']:3d} l={r['l_buf']:2d} N={r['N']:3d} | unfused=[{u_str}] | slot=[{s_str}]")

    for t_name in TASKS:
        td = summary["tasks"][t_name]
        ig = summary["idle_gpu_33b"]["tasks"][t_name]["models"]
        print(f"\n==================== PART 33B TASK {t_name} (T={td['T']}) ====================")
        for m_name in ALL_MODELS:
            hp = td["hparams"][m_name]
            d_i = td["desc"][m_name]["intact"]
            d_l = td["desc"][m_name]["lesion30"]
            g = ig[m_name]
            print(
                f"  {SHORT[m_name]} params={hp['params']} macs={hp['macs']/1e6:.2f}M lr*={hp['best_lr']:.0e} "
                f"dith*={hp['best_dither_sigma']:.2f} | intact={d_i['mean']:.2f}+/-{d_i['sd']:.2f}% "
                f"L30={d_l['mean']:.2f}+/-{d_l['sd']:.2f}% | cg={g['cudagraph_ms_per_batch']:.3f}ms"
            )
        for fam_name in ("arch", "quant"):
            for mk in ("intact", "lesion30"):
                print(f"  Contrasts ({fam_name}/{mk}):")
                for k, tr in td["tests"][fam_name][mk].items():
                    print(
                        f"    {tr['label']:24s}: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} "
                        f"p_holm={tr['p_holm']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f}"
                    )


# ------------------------------------------------------------------ Smoke Test
def run_smoke_worker(task_name: str, model_name: str, out_json: Path) -> None:
    t0 = time.time()
    rec = evaluate_seed_base(task_name, model_name, lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2)
    payload = {
        "task": task_name,
        "model": model_name,
        "intact": float(rec["intact"]),
        "lesion30": float(rec["lesion30"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(out_json, payload)
    print(f"[smoke-worker] {task_name}/{SHORT[model_name]} intact={payload['intact']:.2f}% L30={payload['lesion30']:.2f}%")


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP33 SMOKE TEST START (33A equiv + 33B param/MAC budgets + 2-ep R1/R3..R6 + 2-worker parallel)", to_stdout=True)

    # 1. Part 33A numerical equivalence & CUDAGraph check at N=16
    if torch.cuda.is_available():
        ring = torch.randn(32, 12, 16, 32, device=DEV)
        delta = torch.rand(32, 16, 16, device=DEV) * 10.5
        A = torch.softmax(torch.randn(32, 16, 16, device=DEV), dim=-1)
        wf = torch.rand(32, 16, 16, device=DEV)
        om = torch.tensor([0.4, 0.9, 1.6, 2.5], device=DEV)
        th = torch.randn(16, 4, device=DEV)
        et = torch.full((4,), 0.03, device=DEV)
        ref = unfused_2tap_spinor_gather(ring, delta, A, wf, "complex_spinor", om, th, et, 4)
        kern = SlotFactorizedSpinorGather(16, 12, 4).to(DEV).eval()
        prev_prec = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        got = kern(ring, delta, A, wf, "complex_spinor", om, th, et)
        torch.set_float32_matmul_precision(prev_prec)
        fwd_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref, got))
        assert fwd_diff < 1e-5, f"33A fwd_diff too large: {fwd_diff}"
        del ring, delta, A, wf, om, th, et, kern, ref, got
        free_cuda()
        logger.log(f"  [smoke] 33A SlotFactorized vs Unfused N=16 equiv OK (max_abs_diff={fwd_diff:.2e})", to_stdout=True)

    # 2. Check all 6 parameter budgets on RA and RB
    for t_name in TASKS:
        ld = get_loaders(t_name)
        mac_map = {}
        for m_name in BASE_MODELS:
            m = make_model(t_name, m_name, sigma_0=0.35)
            np_cnt = count_params(m)
            macs = model_macs_v7(m, T=int(ld["T"]), per_step_readout=False)
            del m
            err = abs(np_cnt - BUDGET_TARGET) / float(BUDGET_TARGET)
            assert err <= 0.01, f"Budget error {t_name}/{m_name}: {np_cnt}"
            mac_map[m_name] = macs
        ratio = mac_map["R1_IsoMAC_Causal_Transformer"] / mac_map["R3_TNN_VII_FP32"]
        assert 1.00 <= ratio <= 1.25, f"Iso-MAC ratio out of [1.00, 1.25] on {t_name}: {ratio:.3f}"
        logger.log(f"  [smoke] {t_name} params & Iso-MAC OK (R1/R3 MAC ratio={ratio:.3f}x)", to_stdout=True)
    free_cuda()

    # 3. 2-epoch R3 + R4/R5/R6 evaluation on RB (T=128)
    rec = evaluate_seed_base("RB", "R3_TNN_VII_FP32", lr=3e-3, sigma_0=0.35, seed=42, dither_r5=0.16, dither_r6=0.16, epochs=2, val_every=2)
    assert math.isfinite(rec["intact"]) and math.isfinite(rec["lesion30"])
    assert "quant_evals" in rec and len(rec["quant_evals"]) == 3
    logger.log(
        f"  [smoke] RB/R3 2-ep OK: R3={rec['intact']:.2f}% R6={rec['quant_evals']['r6_chaos_sr']['intact']:.2f}%",
        to_stdout=True,
    )

    # 4. 2-worker parallel dispatcher test
    smoke_a = RESULTS / "_smoke_exp33_a.json"
    smoke_b = RESULTS / "_smoke_exp33_b.json"
    for p in (smoke_a, smoke_b):
        if p.exists():
            p.unlink()
    try:
        jobs = [
            ["--smoke-worker", "RB", "R1_IsoMAC_Causal_Transformer", "--smoke-out", str(smoke_a)],
            ["--smoke-worker", "RB", "R2_MultiTap_Delay_GRU", "--smoke-out", str(smoke_b)],
        ]
        res_pool = run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=jobs,
            max_workers=2,
            min_avail_commit_gb=2.0,
            max_dedicated_vram_gb=12.4,
            logger=logger,
        )
        assert len(res_pool) == 2 and smoke_a.exists() and smoke_b.exists()
        logger.log("  [smoke] 2-worker parallel dispatcher OK", to_stdout=True)
    finally:
        for p in (smoke_a, smoke_b):
            if p.exists():
                p.unlink()

    logger.log("EXP33 SMOKE TEST PASS", to_stdout=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run smoke checks & 2-worker parallel dispatcher test")
    ap.add_argument("--single-job", nargs=2, metavar=("TASK", "MODEL"), help="Run 1 (task, base_model) job")
    ap.add_argument("--smoke-worker", nargs=2, metavar=("TASK", "MODEL"), help=argparse.SUPPRESS)
    ap.add_argument("--smoke-out", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Run Step 1 parallel training + Step 2 Idle-GPU 33A/33B passes")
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

    idle_33a = None
    idle_33b = None
    if args.run:
        run_parallel_training(logger)
        idle_33b = run_part33b_idle_gpu_latency(logger)
        idle_33a = run_part33a_idle_gpu_benchmark(logger)
        summary = aggregate(logger=logger, idle_33a=idle_33a, idle_33b=idle_33b)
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
