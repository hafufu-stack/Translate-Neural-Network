"""
Exp 34 (TNN-LLM): Streamlined Scratch Causal Micro-LLM Benchmark
  - Full Training & 30%-Destruction Comparison at 64K (+/- 1.0%) across LMA & LMB (LM1..LM6):
      * 20 epochs (max_steps_per_epoch=12; LMA batch_size=160, LMB batch_size=192)
      * Inner LR sweep: fixed sigma_0=0.35, LR_GRID_EXP34=[1e-3, 3e-3, 1e-2] x 1 validation seed [101]
      * Main test evaluation: common 5 seeds SEEDS_5=[42, 137, 256, 512, 777]
      * Auto-VRAM-probed multi-process parallel execution (<= 12.4 GB dedicated VRAM cap)
  - 256K (+/- 1.0%) Zero-Training Single-Process Idle-GPU Scaling Benchmark:
      * Exact O(1) vs O(T) active state/KV memory (KB) across T in {64, 128, 256, 512}
      * Uncontested Idle-GPU autoregressive throughput (tokens/sec), prefill latency (ms/batch),
        and peak generation VRAM (MB) scaling across 64K -> 256K (LM1..LM6).
  - Figure:
      * figures/exp34_tnn_autoregressive_micro_llm.png (2 rows x 3 cols, 300 DPI, adjustText).

Usage:
  python experiments/exp34_autoregressive_micro_llm.py --smoke
  python experiments/exp34_autoregressive_micro_llm.py --single-job 64K LMA LM6_ExoCortex_WindowGPT_TNN_VII_LM
  python experiments/exp34_autoregressive_micro_llm.py --run --plot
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
    DEFAULT_CLIP,
    DEFAULT_WD,
    EXP34_MODELS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_exp34_lm,
    count_params,
    describe_10seed,
    eval_mqar_metrics,
    free_cuda,
    get_task_lma_loaders,
    get_task_lmb_loaders,
    get_windows_avail_commit_gb,
    measure_peak_vram_mb,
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
LOG_PATH = RESULTS / "exp34_autoregressive_micro_llm.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_TAG = "exp34_lite_64k_train_256k_idle_5seed_20ep"
TRAIN_SCALES: List[Tuple[str, int]] = [("64K", 64000)]
IDLE_SCALES: List[Tuple[str, int]] = [("64K", 64000), ("256K", 256000)]
SCALE_MAP: Dict[str, int] = dict(IDLE_SCALES)

TASKS: List[str] = ["LMA", "LMB"]
ALL_MODELS: List[str] = list(EXP34_MODELS)

# Streamlined 5-seed protocol parameters
EXP34_EPOCHS: int = 20
EXP34_VAL_EVERY: int = 5
EXP34_MAX_STEPS_PER_EPOCH: int = 12
EXP34_LMA_BATCH: int = 160
EXP34_LMB_BATCH: int = 192
EXP34_FIXED_SIGMA0: float = 0.35
EXP34_LR_GRID: List[float] = [1e-3, 3e-3, 1e-2]
EXP34_VAL_SEEDS: List[int] = [101]
EXP34_TEST_SEEDS: List[int] = [42, 137, 256, 512, 777]

T_TRAIN = 128
EXTRAP_TS: Tuple[int, ...] = (128, 256, 512)
MEM_TS: Tuple[int, ...] = (64, 128, 256, 512)
LESION_STEP = 32
LESION_FRAC = 0.30
LESION_SEEDS: Tuple[int, ...] = (999, 1001, 1002)
GEN_CHARS = 96
IDLE_GEN_BATCH = 32
IDLE_GEN_PROMPT_LEN = 32
IDLE_GEN_NEW_TOKENS = 48

SHORT: Dict[str, str] = {
    "LM1_Pure_GRU_LM": "LM1",
    "LM2_MultiTap_Delay_GRU_LM": "LM2",
    "LM3_IsoMAC_Causal_GPT_RoPE": "LM3",
    "LM4_Windowed_GPT_RoPE": "LM4",
    "LM5_Pure_TNN_VII_LM": "LM5",
    "LM6_ExoCortex_WindowGPT_TNN_VII_LM": "LM6",
}

SHORT_LABEL: Dict[str, str] = {
    "LM1_Pure_GRU_LM": "LM1 PureGRU",
    "LM2_MultiTap_Delay_GRU_LM": "LM2 DelayGRU",
    "LM3_IsoMAC_Causal_GPT_RoPE": "LM3 IsoMAC GPT",
    "LM4_Windowed_GPT_RoPE": "LM4 Win16 GPT",
    "LM5_Pure_TNN_VII_LM": "LM5 Pure TNN-VII",
    "LM6_ExoCortex_WindowGPT_TNN_VII_LM": "LM6 ExoCortex",
}

COLS: Dict[str, str] = {
    "LM1": "#7F8C8D",
    "LM2": "#2980B9",
    "LM3": "#D35400",
    "LM4": "#8E44AD",
    "LM5": "#27AE60",
    "LM6": "#C0392B",
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("LM6_ExoCortex_WindowGPT_TNN_VII_LM", "LM3_IsoMAC_Causal_GPT_RoPE", "LM6 vs LM3 (IsoMAC GPT)"),
    ("LM6_ExoCortex_WindowGPT_TNN_VII_LM", "LM4_Windowed_GPT_RoPE", "LM6 vs LM4 (WinGPT)"),
    ("LM6_ExoCortex_WindowGPT_TNN_VII_LM", "LM2_MultiTap_Delay_GRU_LM", "LM6 vs LM2 (DelayGRU)"),
    ("LM5_Pure_TNN_VII_LM", "LM1_Pure_GRU_LM", "LM5 vs LM1 (Pure TNN vs GRU)"),
]

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}


def get_loaders(task_name: str) -> Dict[str, Any]:
    if task_name in _LOADER_CACHE:
        return _LOADER_CACHE[task_name]
    if task_name == "LMA":
        ld = get_task_lma_loaders(batch_size=EXP34_LMA_BATCH, seq_len=T_TRAIN)
    elif task_name == "LMB":
        ld = get_task_lmb_loaders(batch_size=EXP34_LMB_BATCH)
    else:
        raise ValueError(f"Unknown Exp 34 task: {task_name}")
    _LOADER_CACHE[task_name] = ld
    return ld


def make_model(scale_name: str, task_name: str, model_name: str, sigma_0: float = EXP34_FIXED_SIGMA0) -> nn.Module:
    ld = get_loaders(task_name)
    target = SCALE_MAP[scale_name]
    return build_exp34_lm(
        model_name=model_name,
        vocab_size=int(ld["vocab_size"]),
        target=int(target),
        T_ref=T_TRAIN,
        sigma_0=float(sigma_0),
        quant_mode="fp32",
    ).to(DEV)


def ckpt_path_for(scale_name: str, task_name: str, model_name: str) -> Path:
    return RESULTS / f"exp34_{scale_name}_{task_name}_{model_name}.json"


def _encode_prompt(text: str, stoi: Dict[str, int]) -> List[int]:
    fb = stoi.get(" ", 0)
    return [stoi.get(ch, fb) for ch in text]


def get_lma_heldout_prompts(ld: Dict[str, Any]) -> Dict[str, str]:
    """Extracts deterministic 32-char Python and English prompts from held-out LMA test split."""
    ts_x128 = ld["test_128"][0]
    itos = ld["itos"]
    full_test = "".join(itos[int(i)] for i in ts_x128.reshape(-1).tolist())

    py_idx = full_test.find("def ")
    if py_idx >= 0 and py_idx + 32 <= len(full_test):
        py_prompt = full_test[py_idx:py_idx + 32]
    else:
        py_prompt = full_test[:32]

    en_idx = full_test.find("Section ")
    if en_idx < 0:
        en_idx = full_test.find("In the ")
    if en_idx >= 0 and en_idx + 32 <= len(full_test):
        en_prompt = full_test[en_idx:en_idx + 32]
    else:
        en_prompt = full_test[-160:-128] if len(full_test) >= 160 else full_test[:32]

    return {"python": py_prompt, "english": en_prompt}


# ------------------------------------------------------------------ Training & Evaluation
def train_lm_v7(
    model: nn.Module,
    loader,
    lr: float,
    epochs: int,
    vocab_size: int,
    val_fn: Callable[[nn.Module], float],
    higher_is_better: bool,
    val_every: int = EXP34_VAL_EVERY,
    max_steps_per_epoch: int = EXP34_MAX_STEPS_PER_EPOCH,
    wd: float = DEFAULT_WD,
    clip: float = DEFAULT_CLIP,
) -> float:
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    best = -1e9 if higher_is_better else 1e9
    best_sd = None
    diverged = False
    has_set_epoch = hasattr(model, "set_epoch")

    for ep in range(epochs):
        if has_set_epoch:
            model.set_epoch(ep, epochs)
        model.train()
        last_loss = None
        for step_idx, (xb, yb) in enumerate(loader):
            if max_steps_per_epoch > 0 and step_idx >= max_steps_per_epoch:
                break
            xb = xb.to(DEV, non_blocking=True)
            yb = yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1))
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
            if math.isfinite(s):
                is_better = (s >= best) if higher_is_better else (s <= best)
                if is_better:
                    best = s
                    best_sd = {k: v.detach().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)
    elif diverged:
        best = -1e6 if higher_is_better else 1e6
    if has_set_epoch:
        model.set_epoch(epochs, epochs)
    model.eval()
    return float(best)


@torch.no_grad()
def eval_lma_bpb_tensor(
    model: nn.Module,
    x_tensor: torch.Tensor,
    y_tensor: torch.Tensor,
    vocab_size: int,
    batch_size: int = 64,
    lesion_frac: float = 0.0,
    lesion_step: int = LESION_STEP,
    lesion_seed: int = 999,
) -> Dict[str, float]:
    model.eval()
    n_tot = int(x_tensor.shape[0])
    total_nats = 0.0
    total_toks = 0
    post_nats = 0.0
    post_toks = 0
    for s in range(0, n_tot, batch_size):
        xb = x_tensor[s:s + batch_size].to(DEV, non_blocking=True)
        yb = y_tensor[s:s + batch_size].to(DEV, non_blocking=True)
        logits = model(xb, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed)
        total_nats += float(F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), reduction="sum").item())
        total_toks += int(yb.numel())
        if lesion_step < xb.shape[1]:
            post_nats += float(
                F.cross_entropy(
                    logits[:, lesion_step:, :].reshape(-1, vocab_size),
                    yb[:, lesion_step:].reshape(-1),
                    reduction="sum",
                ).item()
            )
            post_toks += int(yb[:, lesion_step:].numel())
    mean_nats = total_nats / float(max(1, total_toks))
    bpb = mean_nats / math.log(2.0)
    ppl = math.exp(min(20.0, mean_nats))
    post_bpb = (post_nats / float(max(1, post_toks))) / math.log(2.0) if post_toks > 0 else bpb
    return {"bpb": float(bpb), "ppl": float(ppl), "ce_nats": float(mean_nats), "post_bpb": float(post_bpb)}


@torch.no_grad()
def eval_lma_val_bpb(model: nn.Module, ld: Dict[str, Any]) -> float:
    vocab_size = int(ld["vocab_size"])
    total_nats = 0.0
    total_toks = 0
    for xb, yb in ld["val"]:
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        logits = model(xb)
        total_nats += float(F.cross_entropy(logits.reshape(-1, vocab_size), yb.reshape(-1), reduction="sum").item())
        total_toks += int(yb.numel())
    return float((total_nats / float(max(1, total_toks))) / math.log(2.0))


@torch.no_grad()
def eval_lmb_mqar(
    model: nn.Module,
    x_tensor: torch.Tensor,
    meta: Dict[str, torch.Tensor],
    batch_size: int = 256,
    lesion_frac: float = 0.0,
    lesion_step: int = LESION_STEP,
    lesion_seed: int = 999,
) -> Dict[str, float]:
    model.eval()
    logits_list = []
    n_tot = int(x_tensor.shape[0])
    for s in range(0, n_tot, batch_size):
        xb = x_tensor[s:s + batch_size].to(DEV, non_blocking=True)
        lg = model(xb, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed)
        logits_list.append(lg.cpu())
    logits_all = torch.cat(logits_list, dim=0)
    return eval_mqar_metrics(logits_all, meta)


def fit_one(
    scale_name: str,
    task_name: str,
    model_name: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = EXP34_EPOCHS,
    val_every: int = EXP34_VAL_EVERY,
    max_steps_per_epoch: int = EXP34_MAX_STEPS_PER_EPOCH,
    track_traj: bool = False,
) -> Tuple[nn.Module, float, List[float]]:
    ld = get_loaders(task_name)
    vocab_size = int(ld["vocab_size"])
    higher_is_better = (task_name == "LMB")
    set_seed(seed)
    model = make_model(scale_name, task_name, model_name, sigma_0=sigma_0)

    val_traj: List[float] = []

    def _raw_val(m: nn.Module) -> float:
        if task_name == "LMA":
            return eval_lma_val_bpb(m, ld)
        vm = ld["val_meta"]
        return float(eval_lmb_mqar(m, vm["x"], vm, batch_size=256)["latest_acc"])

    if track_traj:
        def val_fn(m: nn.Module) -> float:
            s = _raw_val(m)
            val_traj.append(s)
            return s
    else:
        val_fn = _raw_val

    best_val = train_lm_v7(
        model=model,
        loader=ld["train"],
        lr=lr,
        epochs=epochs,
        vocab_size=vocab_size,
        val_fn=val_fn,
        higher_is_better=higher_is_better,
        val_every=val_every,
        max_steps_per_epoch=max_steps_per_epoch,
    )
    return model, float(best_val), val_traj


def evaluate_seed(
    scale_name: str,
    task_name: str,
    model_name: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = EXP34_EPOCHS,
    val_every: int = EXP34_VAL_EVERY,
    max_steps_per_epoch: int = EXP34_MAX_STEPS_PER_EPOCH,
) -> Dict[str, Any]:
    ld = get_loaders(task_name)
    vocab_size = int(ld["vocab_size"])
    model, best_val, val_traj = fit_one(
        scale_name=scale_name,
        task_name=task_name,
        model_name=model_name,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        max_steps_per_epoch=max_steps_per_epoch,
        track_traj=True,
    )

    if task_name == "LMA":
        x128, y128 = ld["test_128"]
        x256, y256 = ld["test_256"]
        x512, y512 = ld["test_512"]
        m128 = eval_lma_bpb_tensor(model, x128, y128, vocab_size, batch_size=64)
        m256 = eval_lma_bpb_tensor(model, x256, y256, vocab_size, batch_size=32)
        m512 = eval_lma_bpb_tensor(model, x512, y512, vocab_size, batch_size=16)

        l30_post_vals: List[float] = []
        l30_full_vals: List[float] = []
        for k, ls in enumerate(LESION_SEEDS):
            set_seed(int(seed) * 10000 + 50 + k)
            r_les = eval_lma_bpb_tensor(
                model, x128, y128, vocab_size, batch_size=64,
                lesion_frac=LESION_FRAC, lesion_step=LESION_STEP, lesion_seed=int(ls),
            )
            l30_post_vals.append(float(r_les["post_bpb"]))
            l30_full_vals.append(float(r_les["bpb"]))

        mem_kb = {str(T_val): model.state_memory_kb(T_val, batch_size=1, dtype_bytes=4) for T_val in MEM_TS}

        rec: Dict[str, Any] = {
            "test_bpb_128": float(m128["bpb"]),
            "test_ppl_128": float(m128["ppl"]),
            "test_bpb_256": float(m256["bpb"]),
            "test_bpb_512": float(m512["bpb"]),
            "extrap_delta_512_128": float(m512["bpb"] - m128["bpb"]),
            "lesion30_bpb": float(np.mean(l30_post_vals)),
            "lesion30_full_bpb": float(np.mean(l30_full_vals)),
            "state_memory_kb": mem_kb,
            "val": float(best_val),
            "val_traj": val_traj,
        }

        if int(seed) == 42:
            prompts = get_lma_heldout_prompts(ld)
            stoi, itos = ld["stoi"], ld["itos"]
            samples: Dict[str, str] = {}
            for kind, p_str in prompts.items():
                p_ids = torch.tensor(_encode_prompt(p_str, stoi), dtype=torch.long, device=DEV)
                set_seed(42)
                gen_ids = model.generate(p_ids, max_new_tokens=GEN_CHARS, temperature=0.8)
                gen_text = "".join(itos.get(int(t), " ") for t in gen_ids.tolist())
                samples[kind] = gen_text
            rec["prompts"] = prompts
            rec["generated_samples_seed42"] = samples
    else:
        tm = ld["test_meta"]
        intact_m = eval_lmb_mqar(model, tm["x"], tm, batch_size=256)
        l30_latest, l30_ov, l30_stale = [], [], []
        for k, ls in enumerate(LESION_SEEDS):
            set_seed(int(seed) * 10000 + 50 + k)
            lm = eval_lmb_mqar(
                model, tm["x"], tm, batch_size=256,
                lesion_frac=LESION_FRAC, lesion_step=LESION_STEP, lesion_seed=int(ls),
            )
            l30_latest.append(float(lm["latest_acc"]))
            l30_ov.append(float(lm["overwrite_acc"]))
            l30_stale.append(float(lm["stale_echo_rate"]))

        rec = {
            "latest_acc": float(intact_m["latest_acc"]),
            "overwrite_acc": float(intact_m["overwrite_acc"]),
            "retained_acc": float(intact_m["retained_acc"]),
            "stale_echo_rate": float(intact_m["stale_echo_rate"]),
            "lesion30_latest_acc": float(np.mean(l30_latest)),
            "lesion30_overwrite_acc": float(np.mean(l30_ov)),
            "lesion30_stale_echo_rate": float(np.mean(l30_stale)),
            "drop_l30": float(intact_m["latest_acc"] - float(np.mean(l30_latest))),
            "val": float(best_val),
            "val_traj": val_traj,
        }

    del model
    free_cuda()
    return rec


def _ensure_matching_protocol_ckpt(ckpt_path: Path, logger: Optional[MarathonLogger] = None) -> None:
    """Replaces incomplete or older-protocol Exp 34 checkpoints (e.g. old 60-epoch incomplete 64K/LM5)."""
    if not ckpt_path.exists():
        return
    try:
        with open(ckpt_path, "r", encoding="utf-8") as f:
            st = json.load(f)
        if st.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG:
            return
    except Exception:
        pass
    if logger is not None:
        logger.log(f"[protocol-reset] Removing old-protocol checkpoint {ckpt_path.name}", to_stdout=True)
    ckpt_path.unlink(missing_ok=True)


def run_single_job(scale_name: str, task_name: str, model_name: str, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    assert scale_name == "64K", f"Training consolidated to 64K scale; got {scale_name}"
    assert task_name in TASKS, f"Unknown task: {task_name}"
    assert model_name in ALL_MODELS, f"Unknown model: {model_name}"

    target = SCALE_MAP[scale_name]
    ld = get_loaders(task_name)
    higher_is_better = (task_name == "LMB")
    summary_metric = "test_bpb_128" if task_name == "LMA" else "latest_acc"

    probe = make_model(scale_name, task_name, model_name, sigma_0=EXP34_FIXED_SIGMA0)
    n_params = count_params(probe)
    macs_128 = float(probe.analytical_macs_per_token(seq_len=T_TRAIN))
    mem_by_t = {str(t): probe.state_memory_kb(t, batch_size=1, dtype_bytes=4) for t in MEM_TS}
    del probe
    free_cuda()

    err = abs(n_params - target) / float(target)
    assert err <= 0.01, f"Param budget mismatch for {scale_name}/{task_name}/{model_name}: {n_params} vs {target}"

    meta = {
        "protocol_tag": PROTOCOL_TAG,
        "scale": scale_name,
        "budget_target": int(target),
        "task": task_name,
        "model": model_name,
        "vocab_size": int(ld["vocab_size"]),
        "params": int(n_params),
        "macs_per_token_128": macs_128,
        "state_memory_kb": mem_by_t,
        "epochs": EXP34_EPOCHS,
        "val_every": EXP34_VAL_EVERY,
        "max_steps_per_epoch": EXP34_MAX_STEPS_PER_EPOCH,
        "batch_size": EXP34_LMA_BATCH if task_name == "LMA" else EXP34_LMB_BATCH,
        "fixed_sigma0": EXP34_FIXED_SIGMA0,
        "lr_grid": list(EXP34_LR_GRID),
        "val_seeds": list(EXP34_VAL_SEEDS),
        "test_seeds": list(EXP34_TEST_SEEDS),
        "T_train": T_TRAIN,
        "lesion_step": LESION_STEP,
        "lesion_frac": LESION_FRAC,
        "lesion_seeds": list(LESION_SEEDS),
        "primary_metric": summary_metric,
    }
    log = logger if logger is not None else MarathonLogger(LOG_PATH)
    ckpt = ckpt_path_for(scale_name, task_name, model_name)
    _ensure_matching_protocol_ckpt(ckpt, logger=log)

    return run_condition_resumable(
        ckpt_path=ckpt,
        val_fn=lambda lr, _s0, vs: fit_one(
            scale_name, task_name, model_name, lr, EXP34_FIXED_SIGMA0, vs,
            EXP34_EPOCHS, EXP34_VAL_EVERY, EXP34_MAX_STEPS_PER_EPOCH, False,
        )[1],
        test_fn=lambda lr, _s0, sd: evaluate_seed(
            scale_name, task_name, model_name, lr, EXP34_FIXED_SIGMA0, sd,
            EXP34_EPOCHS, EXP34_VAL_EVERY, EXP34_MAX_STEPS_PER_EPOCH,
        ),
        has_sigma=False,  # sigma_0 fixed at 0.35 per streamlined protocol
        cond_name=f"{scale_name}/{task_name}/{SHORT[model_name]}",
        meta=meta,
        val_seeds=EXP34_VAL_SEEDS,
        test_seeds=EXP34_TEST_SEEDS,
        lr_grid=EXP34_LR_GRID,
        default_sigma0=EXP34_FIXED_SIGMA0,
        higher_is_better=higher_is_better,
        logger=log,
        summary_metric=summary_metric,
    )


def _probe_scale_vram(scale_name: str, logger: MarathonLogger) -> Dict[str, Any]:
    """Probes 1-batch forward+backward VRAM on LM5_Pure_TNN_VII_LM (T=128) for a scale."""
    ld = get_loaders("LMA")
    xb, yb = next(iter(ld["train"]))
    vocab_size = int(ld["vocab_size"])

    def _step() -> None:
        m = make_model(scale_name, "LMA", "LM5_Pure_TNN_VII_LM", sigma_0=EXP34_FIXED_SIGMA0)
        m.train()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
        x_d = xb.to(DEV, non_blocking=True)
        y_d = yb.to(DEV, non_blocking=True)
        logits = m(x_d)
        loss = F.cross_entropy(logits.reshape(-1, vocab_size), y_d.reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        del m, opt, logits, loss, x_d, y_d

    return probe_single_batch_vram(
        probe_fn=_step,
        vram_budget_gb=12.0,
        hard_max_workers=2,
        logger=logger,
        label=f"Exp34-{scale_name}-LM5(T=128)",
    )


def _is_ckpt_complete(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with open(path, "r", encoding="utf-8") as f:
            st = json.load(f)
        return bool(
            st.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG
            and st.get("completed")
            and len(st.get("seeds", [])) >= len(EXP34_TEST_SEEDS)
        )
    except Exception:
        return False


def run_parallel_training(logger: MarathonLogger) -> Dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    avail_gb = get_windows_avail_commit_gb()
    logger.log(
        f"=== Exp 34 Step 1: 64K Streamlined 5-Seed Parallel Training (20 ep, 12 steps/ep, avail_commit={avail_gb:.2f} GB, cap<=12.4 GB) ===",
        to_stdout=True,
    )

    # Longest jobs first (LM5/LM6 -> LM2 -> LM1 -> LM3 -> LM4)
    model_order = [
        "LM5_Pure_TNN_VII_LM",
        "LM6_ExoCortex_WindowGPT_TNN_VII_LM",
        "LM2_MultiTap_Delay_GRU_LM",
        "LM1_Pure_GRU_LM",
        "LM3_IsoMAC_Causal_GPT_RoPE",
        "LM4_Windowed_GPT_RoPE",
    ]
    probe_records: Dict[str, Any] = {}

    for scale_name, _ in TRAIN_SCALES:
        jobs: List[List[str]] = []
        skipped = 0
        for m_name in model_order:
            for t_name in TASKS:
                ckpt = ckpt_path_for(scale_name, t_name, m_name)
                _ensure_matching_protocol_ckpt(ckpt, logger=logger)
                if _is_ckpt_complete(ckpt):
                    skipped += 1
                    continue
                jobs.append(["--single-job", scale_name, t_name, m_name])

        logger.log(
            f"[Exp 34 {scale_name}] Pending jobs: {len(jobs)} / {len(model_order) * len(TASKS)} (skipped complete: {skipped})",
            to_stdout=True,
        )
        if jobs:
            pr = _probe_scale_vram(scale_name, logger=logger)
            probe_records[scale_name] = pr
            run_job_queue_parallel(
                script_path=Path(__file__),
                job_args_list=jobs,
                max_workers=int(pr["max_workers"]),
                min_avail_commit_gb=2.8,
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=float(pr["est_worker_vram_gb"]),
                logger=logger,
            )
            free_cuda()

    logger.log("=== Exp 34 Step 1 (64K Training) Complete; 256K Deferred to Idle-GPU Scaling Pass ===", to_stdout=True)
    return probe_records


# ------------------------------------------------------------------ Step 2: Strict Single-Process Idle-GPU Pass (64K & 256K)
@torch.no_grad()
def run_idle_gpu_throughput_pass(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Strict single-process Idle-GPU pass AFTER all parallel workers exit and free_cuda() runs.
    Measures across BOTH 64K and 256K scales (LM1..LM6):
      - O(1) vs O(T) active state/KV memory (KB at T in {64, 128, 256, 512})
      - Uncontested CUDA-synchronized autoregressive generation throughput (tokens/sec)
      - Forward prefill latency (ms/batch at B=32, T=128)
      - Peak generation VRAM (MB)
    """
    free_cuda()
    logger.log("=== Exp 34 Step 2: Strict Single-Process Idle-GPU Scaling Pass (64K & 256K) ===", to_stdout=True)
    ld = get_loaders("LMA")
    vocab_size = int(ld["vocab_size"])
    prompt_batch = ld["test_128"][0][:IDLE_GEN_BATCH, :IDLE_GEN_PROMPT_LEN].to(DEV).contiguous()
    prefill_batch = ld["test_128"][0][:IDLE_GEN_BATCH, :T_TRAIN].to(DEV).contiguous()
    total_new_tokens = int(IDLE_GEN_BATCH * IDLE_GEN_NEW_TOKENS)

    out: Dict[str, Any] = {
        "cuda_available": bool(torch.cuda.is_available()),
        "batch_size": IDLE_GEN_BATCH,
        "prompt_len": IDLE_GEN_PROMPT_LEN,
        "new_tokens": IDLE_GEN_NEW_TOKENS,
        "prefill_T": T_TRAIN,
        "scales": {},
    }

    for scale_name, _ in IDLE_SCALES:
        scale_rec: Dict[str, Any] = {}
        for m_name in ALL_MODELS:
            m = make_model(scale_name, "LMA", m_name, sigma_0=EXP34_FIXED_SIGMA0).eval()

            prefill_ms = float(time_ms(m, prefill_batch, n_warmup=3, n_iters=10))

            def _gen():
                return m.generate(prompt_batch, max_new_tokens=IDLE_GEN_NEW_TOKENS, temperature=0.0)

            peak_vram_mb = measure_peak_vram_mb(_gen)

            for _ in range(2):
                _gen()
            n_iters = 4
            if torch.cuda.is_available():
                torch.cuda.synchronize()
                s_ev = torch.cuda.Event(enable_timing=True)
                e_ev = torch.cuda.Event(enable_timing=True)
                s_ev.record()
                for _ in range(n_iters):
                    _gen()
                e_ev.record()
                torch.cuda.synchronize()
                elapsed_ms = float(s_ev.elapsed_time(e_ev) / float(n_iters))
            else:
                t0 = time.perf_counter()
                for _ in range(n_iters):
                    _gen()
                elapsed_ms = float((time.perf_counter() - t0) * 1000.0 / float(n_iters))

            toks_per_sec = float(total_new_tokens) / max(1e-6, elapsed_ms / 1000.0)
            ms_per_new_token_step = elapsed_ms / float(IDLE_GEN_NEW_TOKENS)
            mem_by_t = {str(T_val): m.state_memory_kb(T_val, batch_size=1, dtype_bytes=4) for T_val in MEM_TS}

            m_rec = {
                "params": int(count_params(m)),
                "macs_per_token_128": float(m.analytical_macs_per_token(seq_len=T_TRAIN)),
                "prefill_ms_per_32x128": round(prefill_ms, 3),
                "gen_ms_per_batch": round(elapsed_ms, 3),
                "gen_ms_per_step": round(ms_per_new_token_step, 3),
                "tokens_per_sec": round(toks_per_sec, 2),
                "peak_gen_vram_mb": round(float(peak_vram_mb), 3),
                "state_memory_kb": mem_by_t,
                "is_constant_o1_memory": bool(mem_by_t["512"]["is_constant_o1"]),
                "vocab_size": vocab_size,
            }
            scale_rec[m_name] = m_rec
            logger.log(
                f"  [idle-gpu {scale_name}] {SHORT[m_name]}: {toks_per_sec:.1f} tok/s "
                f"prefill={prefill_ms:.2f}ms mem64={mem_by_t['64']['theoretical_kb']:.2f}KB "
                f"mem512={mem_by_t['512']['theoretical_kb']:.2f}KB vram={peak_vram_mb:.1f}MB",
                to_stdout=True,
            )

            if scale_name == "64K":
                ckpt_lma = ckpt_path_for(scale_name, "LMA", m_name)
                if ckpt_lma.exists():
                    try:
                        with open(ckpt_lma, "r", encoding="utf-8") as f:
                            st_upd = json.load(f)
                        st_upd["idle_gpu"] = m_rec
                        atomic_write_json(ckpt_lma, st_upd)
                    except Exception:
                        pass

            del m
            free_cuda()

        out["scales"][scale_name] = scale_rec

    logger.log("[idle-gpu Exp34] 64K & 256K Throughput & O(1) State-Memory Scaling Pass PASS", to_stdout=True)
    return out


# ------------------------------------------------------------------ Aggregation & Statistical Suite
def aggregate(
    logger: Optional[MarathonLogger] = None,
    idle_gpu: Optional[Dict[str, Any]] = None,
    vram_probes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(LOG_PATH)

    if idle_gpu is None:
        prev = RESULTS / "exp34_autoregressive_micro_llm.json"
        if prev.exists():
            try:
                with open(prev, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if "idle_gpu" in old and "256K" in old["idle_gpu"].get("scales", {}):
                    idle_gpu = old["idle_gpu"]
            except Exception:
                idle_gpu = None
    if idle_gpu is None:
        idle_gpu = run_idle_gpu_throughput_pass(log)

    scales_out: Dict[str, Any] = {}
    for scale_name, target in TRAIN_SCALES:
        tasks_out: Dict[str, Any] = {}
        for task_name in TASKS:
            raw: Dict[str, Dict[str, Any]] = {}
            for m_name in ALL_MODELS:
                p = ckpt_path_for(scale_name, task_name, m_name)
                if not p.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {p}")
                with open(p, "r", encoding="utf-8") as f:
                    st = json.load(f)
                assert len(st.get("seeds", [])) >= len(EXP34_TEST_SEEDS), f"Incomplete seeds in {p}"
                raw[m_name] = st

            metrics_keys = (
                ("test_bpb_128", "test_ppl_128", "test_bpb_256", "test_bpb_512", "extrap_delta_512_128", "lesion30_bpb", "lesion30_full_bpb")
                if task_name == "LMA"
                else ("latest_acc", "overwrite_acc", "retained_acc", "stale_echo_rate", "lesion30_latest_acc", "lesion30_overwrite_acc", "drop_l30")
            )
            test_metrics = (
                ("test_bpb_128", "test_bpb_256", "test_bpb_512", "lesion30_bpb")
                if task_name == "LMA"
                else ("latest_acc", "overwrite_acc", "stale_echo_rate", "lesion30_latest_acc")
            )
            tost_margin = 0.02 if task_name == "LMA" else 1.0

            per_seed: Dict[str, Dict[str, List[float]]] = {}
            desc: Dict[str, Dict[str, Dict[str, float]]] = {}
            hparams: Dict[str, Any] = {}
            samples_seed42: Dict[str, Any] = {}

            seed_set = set(EXP34_TEST_SEEDS)
            for m_name in ALL_MODELS:
                st = raw[m_name]
                seeds_sorted = sorted(
                    [r for r in st["seeds"] if int(r["seed"]) in seed_set],
                    key=lambda r: int(r["seed"]),
                )[:len(EXP34_TEST_SEEDS)]
                per_seed[m_name] = {mk: [float(r[mk]) for r in seeds_sorted] for mk in metrics_keys}
                desc[m_name] = {mk: describe_10seed(per_seed[m_name][mk]) for mk in metrics_keys}
                hparams[m_name] = {
                    "best_lr": float(st["best_lr"]),
                    "best_sigma0": float(st["best_sigma0"]),
                    "params": int(st["meta"]["params"]),
                    "macs_per_token_128": float(st["meta"]["macs_per_token_128"]),
                    "state_memory_kb": st["meta"]["state_memory_kb"],
                }
                if task_name == "LMA":
                    s42 = [r for r in seeds_sorted if int(r["seed"]) == 42]
                    if s42 and "generated_samples_seed42" in s42[0]:
                        samples_seed42[m_name] = {
                            "prompts": s42[0].get("prompts"),
                            "samples": s42[0]["generated_samples_seed42"],
                        }

            tests: Dict[str, Dict[str, Any]] = {}
            for mk in test_metrics:
                fam: Dict[str, Any] = {}
                for a, b, label in CONTRASTS:
                    tr = paired_test_v7(per_seed[a][mk], per_seed[b][mk], tost_margin=tost_margin)
                    tr["label"] = label
                    tr["a"] = a
                    tr["b"] = b
                    fam[f"{a}__vs__{b}"] = tr
                add_holm(fam, key="p_t", out_key="p_holm")
                add_holm(fam, key="p_pm", out_key="p_pm_holm")
                tests[mk] = fam

            task_rec: Dict[str, Any] = {
                "hparams": hparams,
                "per_seed": per_seed,
                "desc": desc,
                "tests": tests,
            }
            if task_name == "LMA":
                task_rec["samples_seed42"] = samples_seed42
            tasks_out[task_name] = task_rec

        scales_out[scale_name] = {
            "mode": "trained_5seed",
            "budget_target": target,
            "tasks": tasks_out,
        }

    # Include 256K explicitly as zero-training Idle-GPU O(1) memory & throughput scaling record
    scales_out["256K"] = {
        "mode": "idle_gpu_memory_and_throughput_scaling_only",
        "budget_target": 256000,
        "idle_gpu_models": idle_gpu["scales"]["256K"],
    }

    summary = {
        "experiment": "exp34_autoregressive_micro_llm",
        "protocol_tag": PROTOCOL_TAG,
        "trained_scales": ["64K"],
        "idle_scaling_scales": ["64K", "256K"],
        "epochs": EXP34_EPOCHS,
        "max_steps_per_epoch": EXP34_MAX_STEPS_PER_EPOCH,
        "lma_batch_size": EXP34_LMA_BATCH,
        "lmb_batch_size": EXP34_LMB_BATCH,
        "fixed_sigma0": EXP34_FIXED_SIGMA0,
        "lr_grid": list(EXP34_LR_GRID),
        "val_seeds": list(EXP34_VAL_SEEDS),
        "test_seeds": list(EXP34_TEST_SEEDS),
        "n_test_seeds": len(EXP34_TEST_SEEDS),
        "T_train": T_TRAIN,
        "extrap_Ts": list(EXTRAP_TS),
        "mem_Ts": list(MEM_TS),
        "lesion_step": LESION_STEP,
        "lesion_frac": LESION_FRAC,
        "models": ALL_MODELS,
        "vram_probes": vram_probes,
        "idle_gpu": idle_gpu,
        "scales": scales_out,
    }
    atomic_write_json(RESULTS / "exp34_autoregressive_micro_llm.json", summary)
    log.log("Saved results/exp34_autoregressive_micro_llm.json", to_stdout=True)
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
        "font.size": 8.8,
        "axes.titlesize": 9.7,
        "axes.labelsize": 8.8,
    })

    fig = plt.figure(figsize=(21.8, 13.0))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.42)
    xm = np.arange(len(ALL_MODELS))
    short_ticks = [SHORT[m] for m in ALL_MODELS]
    bar_cols = [COLS[SHORT[m]] for m in ALL_MODELS]

    bpb64_d = summary["scales"]["64K"]["tasks"]["LMA"]["desc"]
    lmb64_d = summary["scales"]["64K"]["tasks"]["LMB"]["desc"]
    ig64 = summary["idle_gpu"]["scales"]["64K"]
    ig256 = summary["idle_gpu"]["scales"]["256K"]

    # (a) 64K LM-A Real English+Python Test BPB across T=128 (Trained) & Extrapolated T=256, T=512
    ax_a = fig.add_subplot(gs[0, 0])
    w3 = 0.26
    m128 = [float(bpb64_d[m]["test_bpb_128"]["mean"]) for m in ALL_MODELS]
    s128 = [float(bpb64_d[m]["test_bpb_128"]["sd"]) for m in ALL_MODELS]
    m256 = [float(bpb64_d[m]["test_bpb_256"]["mean"]) for m in ALL_MODELS]
    s256 = [float(bpb64_d[m]["test_bpb_256"]["sd"]) for m in ALL_MODELS]
    m512 = [float(bpb64_d[m]["test_bpb_512"]["mean"]) for m in ALL_MODELS]
    s512 = [float(bpb64_d[m]["test_bpb_512"]["sd"]) for m in ALL_MODELS]

    ba1 = ax_a.bar(xm - w3, m128, w3, yerr=s128, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.92, label="T=128 (In-Dist)")
    ba2 = ax_a.bar(xm, m256, w3, yerr=s256, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.62, hatch="//", label="T=256 (2x Extrap)")
    ba3 = ax_a.bar(xm + w3, m512, w3, yerr=s512, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.38, hatch="..", label="T=512 (4x Extrap)")
    for bi in range(len(ALL_MODELS)):
        ax_a.text(ba1[bi].get_x() + w3 / 2, m128[bi] + s128[bi] + 0.03, f"{m128[bi]:.2f}", ha="center", va="bottom", fontsize=6.1, fontweight="bold")
        ax_a.text(ba3[bi].get_x() + w3 / 2, m512[bi] + s512[bi] + 0.03, f"{m512[bi]:.2f}", ha="center", va="bottom", fontsize=6.0)
    hi_a = max(max(a + b for a, b in zip(m128, s128)), max(a + b for a, b in zip(m512, s512)))
    lo_a = min(min(a - b for a, b in zip(m128, s128)), min(a - b for a, b in zip(m512, s512)))
    ax_a.set_ylim(max(0.0, lo_a - 0.35), hi_a + 0.50)
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels(short_ticks, fontweight="bold")
    ax_a.set_ylabel("Held-Out Test BPB (lower is better)")
    ax_a.set_title("(a) 64K LM-A Test BPB & Context Extrapolation (T=128..512)", fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=7.0, framealpha=0.94)
    ax_a.grid(axis="y", ls="--", alpha=0.35)

    # (b) 256K O(1) vs O(T) Active State/KV Memory (T=64..512) & 64K->256K Idle-GPU Throughput Scaling
    gs_b = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 1], hspace=0.25)
    ax_b1 = fig.add_subplot(gs_b[0, 0])
    ax_b2 = fig.add_subplot(gs_b[1, 0])
    tx_mem = np.arange(len(MEM_TS))

    b1_texts = []
    for m_name in ALL_MODELS:
        col = COLS[SHORT[m_name]]
        mem_vals_256 = [float(ig256[m_name]["state_memory_kb"][str(T_v)]["theoretical_kb"]) for T_v in MEM_TS]
        ls = "--" if m_name == "LM3_IsoMAC_Causal_GPT_RoPE" else "-"
        mk_sym = "s" if m_name == "LM3_IsoMAC_Causal_GPT_RoPE" else "o"
        ax_b1.plot(tx_mem, mem_vals_256, marker=mk_sym, ls=ls, lw=1.8, ms=4.3, color=col, label=SHORT[m_name])
        b1_texts.append(
            ax_b1.text(
                tx_mem[-1], mem_vals_256[-1], f"{SHORT[m_name]}: {mem_vals_256[-1]:.0f}KB",
                fontsize=6.4, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.84),
            )
        )

    ax_b1.set_yscale("log")
    ax_b1.set_xlim(-0.2, 3.72)
    ax_b1.set_xticks(tx_mem)
    ax_b1.set_xticklabels([f"T={t}" for t in MEM_TS], fontsize=7.6, fontweight="bold")
    ax_b1.set_ylabel("256K State/KV (KB)")
    ax_b1.set_title("(b) 256K O(1) State Memory & 64K/256K Idle-GPU tok/s", fontweight="bold")
    ax_b1.grid(True, which="both", ls="--", alpha=0.30)
    adjust_text(
        b1_texts, ax=ax_b1, expand=(1.15, 1.25), force_text=(0.55, 0.55),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.5, alpha=0.75),
    )

    w2 = 0.36
    tok64 = [float(ig64[m]["tokens_per_sec"]) for m in ALL_MODELS]
    tok256 = [float(ig256[m]["tokens_per_sec"]) for m in ALL_MODELS]
    ax_b2.bar(xm - w2 / 2, tok64, w2, color=bar_cols, edgecolor="k", alpha=0.55, hatch="//", label="64K Idle tok/s")
    ax_b2.bar(xm + w2 / 2, tok256, w2, color=bar_cols, edgecolor="k", alpha=0.92, label="256K Idle tok/s")
    ax_b2.set_yscale("log")
    ax_b2.set_xticks(xm)
    ax_b2.set_xticklabels(short_ticks, fontweight="bold")
    ax_b2.set_ylabel("Idle tok/s (log)")
    ax_b2.legend(loc="upper right", fontsize=6.6, framealpha=0.93)
    ax_b2.grid(axis="y", which="both", ls="--", alpha=0.32)

    # (c) 64K LM-B Stateful MQAR-Overwrite Latest Acc, Overwrite Acc & Stale Echo Rate (%)
    ax_c = fig.add_subplot(gs[0, 2])
    acc64 = [float(lmb64_d[m]["latest_acc"]["mean"]) for m in ALL_MODELS]
    acc64_s = [float(lmb64_d[m]["latest_acc"]["sd"]) for m in ALL_MODELS]
    ov64 = [float(lmb64_d[m]["overwrite_acc"]["mean"]) for m in ALL_MODELS]
    ov64_s = [float(lmb64_d[m]["overwrite_acc"]["sd"]) for m in ALL_MODELS]
    stale64 = [float(lmb64_d[m]["stale_echo_rate"]["mean"]) for m in ALL_MODELS]
    stale64_s = [float(lmb64_d[m]["stale_echo_rate"]["sd"]) for m in ALL_MODELS]

    bc1 = ax_c.bar(xm - w3, acc64, w3, yerr=acc64_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.92, label="Latest Acc (%)")
    bc2 = ax_c.bar(xm, ov64, w3, yerr=ov64_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.52, hatch="//", label="Overwrite Acc (%)")
    bc3 = ax_c.bar(xm + w3, stale64, w3, yerr=stale64_s, capsize=2.0, color="#E67E22", edgecolor="k", hatch="xx", alpha=0.82, label="Stale Echo (%)")
    for bi in range(len(ALL_MODELS)):
        ax_c.text(bc1[bi].get_x() + w3 / 2, acc64[bi] + acc64_s[bi] + 1.2, f"{acc64[bi]:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
        ax_c.text(bc3[bi].get_x() + w3 / 2, stale64[bi] + stale64_s[bi] + 1.2, f"{stale64[bi]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#A04000")
    ax_c.set_ylim(0.0, 115.0)
    ax_c.set_xticks(xm)
    ax_c.set_xticklabels(short_ticks, fontweight="bold")
    ax_c.set_ylabel("Accuracy / Stale Echo Rate (%)")
    ax_c.set_title("(c) 64K LM-B MQAR-Overwrite Acc & Stale Echo (5 Seeds)", fontweight="bold")
    ax_c.legend(loc="upper right", fontsize=7.0, framealpha=0.94)
    ax_c.grid(axis="y", ls="--", alpha=0.35)

    # (d) 64K Mid-Decoding (t=32) 30%-Destruction Survival BPB (LM-A) & Survival Accuracy (LM-B)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.25)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    lma_int = [float(bpb64_d[m]["test_bpb_128"]["mean"]) for m in ALL_MODELS]
    lma_l30 = [float(bpb64_d[m]["lesion30_bpb"]["mean"]) for m in ALL_MODELS]
    lma_l30_s = [float(bpb64_d[m]["lesion30_bpb"]["sd"]) for m in ALL_MODELS]
    ax_d1.bar(xm - w2 / 2, lma_int, w2, color=bar_cols, edgecolor="k", alpha=0.45, label="Intact BPB")
    bd2 = ax_d1.bar(xm + w2 / 2, lma_l30, w2, yerr=lma_l30_s, capsize=2.0, color=bar_cols, edgecolor="k", hatch="//", alpha=0.90, label="30% Lesion BPB")
    for bi in range(len(ALL_MODELS)):
        ax_d1.text(bd2[bi].get_x() + w2 / 2, lma_l30[bi] + lma_l30_s[bi] + 0.05, f"{lma_l30[bi]:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_d1.set_xticks(xm)
    ax_d1.set_xticklabels([])
    ax_d1.set_ylabel("LM-A BPB")
    ax_d1.set_ylim(0.0, max(a + b for a, b in zip(lma_l30, lma_l30_s)) + 0.65)
    ax_d1.set_title("(d) 64K Mid-Decoding (t=32) 30%-Destruction Survival", fontweight="bold")
    ax_d1.legend(loc="upper right", fontsize=6.8, framealpha=0.94)
    ax_d1.grid(axis="y", ls="--", alpha=0.32)

    lmb_int = [float(lmb64_d[m]["latest_acc"]["mean"]) for m in ALL_MODELS]
    lmb_l30 = [float(lmb64_d[m]["lesion30_latest_acc"]["mean"]) for m in ALL_MODELS]
    lmb_l30_s = [float(lmb64_d[m]["lesion30_latest_acc"]["sd"]) for m in ALL_MODELS]
    ax_d2.bar(xm - w2 / 2, lmb_int, w2, color=bar_cols, edgecolor="k", alpha=0.45, label="Intact Acc (%)")
    bd4 = ax_d2.bar(xm + w2 / 2, lmb_l30, w2, yerr=lmb_l30_s, capsize=2.0, color=bar_cols, edgecolor="k", hatch="//", alpha=0.90, label="30% Lesion Acc (%)")
    for bi in range(len(ALL_MODELS)):
        ax_d2.text(bd4[bi].get_x() + w2 / 2, lmb_l30[bi] + lmb_l30_s[bi] + 1.2, f"{lmb_l30[bi]:.1f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_d2.set_xticks(xm)
    ax_d2.set_xticklabels(short_ticks, fontweight="bold")
    ax_d2.set_ylabel("LM-B Acc (%)")
    ax_d2.set_ylim(0.0, 115.0)
    ax_d2.legend(loc="upper right", fontsize=6.8, framealpha=0.94)
    ax_d2.grid(axis="y", ls="--", alpha=0.32)

    # (e) 64K Idle-GPU Throughput (tokens/sec) & Memory@512 vs 30%-Destruction Survival Pareto
    ax_e = fig.add_subplot(gs[1, 1])
    e_texts = []
    px, py = [], []
    for m_name in ALL_MODELS:
        col = COLS[SHORT[m_name]]
        tok_s = float(ig64[m_name]["tokens_per_sec"])
        mem512 = float(ig64[m_name]["state_memory_kb"]["512"]["theoretical_kb"])
        surv = float(lmb64_d[m_name]["lesion30_latest_acc"]["mean"])
        px.append(tok_s)
        py.append(surv)
        sz = max(48.0, min(260.0, 42.0 + 22.0 * math.sqrt(mem512)))
        ax_e.scatter(tok_s, surv, s=sz, color=col, edgecolor="k", linewidths=1.3, alpha=0.88, zorder=4)
        e_texts.append(
            ax_e.text(
                tok_s, surv + 4.0, f"{SHORT[m_name]}\n({mem512:.1f}KB)",
                fontsize=7.1, color=col, fontweight="bold",
                ha="right" if tok_s > 25000.0 else "center",
                va="bottom",
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85),
                zorder=5,
            )
        )
    ax_e.set_xscale("log")
    ax_e.set_xlim(min(px) * 0.52, max(px) * 2.0)
    ax_e.set_ylim(-5.0, 108.0)
    ax_e.set_xlabel("64K Idle-GPU Generation Throughput (tokens/sec, log scale)")
    ax_e.set_ylabel("64K LM-B 30%-Destruction Survival Acc (%, t=32)")
    ax_e.set_title("(e) 64K Idle-GPU tok/s & Mem@512 vs L30 Survival Pareto", fontweight="bold")
    ax_e.grid(True, which="both", ls="--", alpha=0.33)
    adjust_text(
        e_texts, x=px, y=py, ax=ax_e,
        expand=(1.25, 1.30), force_text=(0.75, 0.75), force_points=(0.5, 0.5),
        arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.7, alpha=0.8),
    )

    # (f) 64K Paired Holm-Adjusted Cohen's d_z Forest Plot (5 Seeds)
    ax_f = fig.add_subplot(gs[1, 2])
    tests_lma = summary["scales"]["64K"]["tasks"]["LMA"]["tests"]
    tests_lmb = summary["scales"]["64K"]["tasks"]["LMB"]["tests"]
    yf = np.arange(len(CONTRASTS))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    specs = [
        ("LMA Intact BPB Reduction", tests_lma["test_bpb_128"], -1.0, "#2980B9", "o"),
        ("LMA L30 BPB Reduction", tests_lma["lesion30_bpb"], -1.0, "#1B4F72", "s"),
        ("LMB Latest Acc Gain", tests_lmb["latest_acc"], +1.0, "#27AE60", "^"),
        ("LMB L30 Acc Gain", tests_lmb["lesion30_latest_acc"], +1.0, "#C0392B", "D"),
    ]
    f_texts = []
    all_x = [-1.0, 1.0]
    for (lbl, fam_dict, sign_mul, col, mk_sym), off in zip(specs, offsets):
        xs_pt, ys_pt = [], []
        for idx_c, (a, b, _) in enumerate(CONTRASTS):
            tr = fam_dict[f"{a}__vs__{b}"]
            dz = float(tr["cohen_dz"])
            if not math.isfinite(dz):
                dz = math.copysign(12.0, dz)
            dz_dir = float(np.clip(sign_mul * dz, -15.0, 15.0))
            star = _sig_star(float(tr["p_holm"]))
            xs_pt.append(dz_dir)
            ys_pt.append(yf[idx_c] + off)
            all_x.append(dz_dir)
            f_texts.append(
                ax_f.text(
                    dz_dir, yf[idx_c] + off, f"{dz_dir:+.2f}{star}",
                    fontsize=6.5, color=col, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.82),
                )
            )
        for xv, yv in zip(xs_pt, ys_pt):
            ax_f.plot([0.0, xv], [yv, yv], color=col, lw=1.3, alpha=0.75)
        ax_f.scatter(xs_pt, ys_pt, marker=mk_sym, s=42, color=col, edgecolor="k", linewidths=0.7, label=lbl, zorder=4)

    ax_f.axvline(0.0, color="k", lw=1.0, ls="--")
    ax_f.set_yticks(yf)
    ax_f.set_yticklabels([c[2] for c in CONTRASTS], fontsize=7.6, fontweight="bold")
    ax_f.invert_yaxis()
    ax_f.set_ylim(len(CONTRASTS) - 0.35, -0.60)
    x_pad = max(1.5, (max(all_x) - min(all_x)) * 0.18)
    ax_f.set_xlim(min(all_x) - x_pad, max(all_x) + x_pad)
    ax_f.set_xlabel("Directional Paired Cohen's d_z (+ favors first model, Holm *)")
    ax_f.set_title("(f) 64K Paired Holm-Adjusted Cohen's d_z Forest (5 Seeds)", fontweight="bold")
    ax_f.legend(loc="upper right", fontsize=6.4, framealpha=0.93)
    ax_f.grid(axis="x", ls="--", alpha=0.33)
    adjust_text(
        f_texts, ax=ax_f, expand=(1.12, 1.22), force_text=(0.45, 0.55),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.45, alpha=0.7),
    )

    fig.suptitle(
        "Exp 34 (TNN-LLM): 64K Scratch Micro-LMs (20 Epochs, 5 Seeds, T=128->512) & 256K Idle-GPU O(1) Scaling",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    out_png = FIGS / "exp34_tnn_autoregressive_micro_llm.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    ig64 = summary["idle_gpu"]["scales"]["64K"]
    ig256 = summary["idle_gpu"]["scales"]["256K"]
    print("\n==================== EXP 34 TRAINED SCALE 64K (5 SEEDS, 20 EPOCHS) ====================")
    for t_name in TASKS:
        td = summary["scales"]["64K"]["tasks"][t_name]
        print(f"--- Task {t_name} ---")
        for m_name in ALL_MODELS:
            hp = td["hparams"][m_name]
            g = ig64[m_name]
            if t_name == "LMA":
                b128 = td["desc"][m_name]["test_bpb_128"]
                b512 = td["desc"][m_name]["test_bpb_512"]
                l30 = td["desc"][m_name]["lesion30_bpb"]
                mem512 = g["state_memory_kb"]["512"]["theoretical_kb"]
                print(
                    f"  {SHORT[m_name]} p={hp['params']} mac={hp['macs_per_token_128']/1e3:.1f}K lr*={hp['best_lr']:.0e} "
                    f"| BPB128={b128['mean']:.3f}+/-{b128['sd']:.3f} BPB512={b512['mean']:.3f} "
                    f"L30={l30['mean']:.3f} | mem512={mem512:.1f}KB tok/s={g['tokens_per_sec']:.1f}"
                )
            else:
                la = td["desc"][m_name]["latest_acc"]
                oa = td["desc"][m_name]["overwrite_acc"]
                se = td["desc"][m_name]["stale_echo_rate"]
                l30 = td["desc"][m_name]["lesion30_latest_acc"]
                print(
                    f"  {SHORT[m_name]} p={hp['params']} lr*={hp['best_lr']:.0e} "
                    f"| Latest={la['mean']:.2f}+/-{la['sd']:.2f}% Overwrite={oa['mean']:.2f}% "
                    f"StaleEcho={se['mean']:.2f}% L30={l30['mean']:.2f}+/-{l30['sd']:.2f}%"
                )
        for mk, fam in td["tests"].items():
            print(f"  Contrasts ({t_name}/{mk}):")
            for _, tr in fam.items():
                print(
                    f"    {tr['label']:28s}: diff={tr['mean_diff']:+.4f} p_t={tr['p_t']:.4f} "
                    f"p_holm={tr['p_holm']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f}"
                )

    print("\n==================== EXP 34 256K IDLE-GPU O(1) MEMORY & THROUGHPUT SCALING ====================")
    for m_name in ALL_MODELS:
        g256 = ig256[m_name]
        mem64 = g256["state_memory_kb"]["64"]["theoretical_kb"]
        mem512 = g256["state_memory_kb"]["512"]["theoretical_kb"]
        print(
            f"  {SHORT[m_name]} p={g256['params']} mac={g256['macs_per_token_128']/1e3:.1f}K "
            f"| mem64={mem64:.2f}KB mem512={mem512:.2f}KB O(1)={g256['is_constant_o1_memory']} "
            f"| prefill={g256['prefill_ms_per_32x128']:.2f}ms tok/s={g256['tokens_per_sec']:.1f}"
        )


# ------------------------------------------------------------------ Smoke Test
def run_smoke_worker(scale_name: str, task_name: str, model_name: str, out_json: Path) -> None:
    t0 = time.time()
    rec = evaluate_seed(scale_name, task_name, model_name, lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2, max_steps_per_epoch=3)
    atomic_write_json(out_json, {"scale": scale_name, "task": task_name, "model": model_name, "elapsed_sec": round(time.time() - t0, 2), "rec": rec})
    print(f"[smoke-worker] {scale_name}/{task_name}/{SHORT[model_name]} OK")


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP34 LITE SMOKE TEST START (budgets + Iso-MAC + 64K VRAM probe + 2-ep LMA/LMB + 256K idle scaling + 2-worker parallel)", to_stdout=True)

    for scale_name, target in IDLE_SCALES:
        for t_name in TASKS:
            macs = {}
            for m_name in ALL_MODELS:
                m = make_model(scale_name, t_name, m_name, sigma_0=EXP34_FIXED_SIGMA0)
                np_cnt = count_params(m)
                macs[m_name] = float(m.analytical_macs_per_token(seq_len=T_TRAIN))
                del m
                err = abs(np_cnt - target) / float(target)
                assert err <= 0.01, f"Budget error {scale_name}/{t_name}/{m_name}: {np_cnt} vs {target}"
            ratio = macs["LM3_IsoMAC_Causal_GPT_RoPE"] / macs["LM6_ExoCortex_WindowGPT_TNN_VII_LM"]
            assert 1.00 <= ratio <= 1.25, f"Iso-MAC ratio out of [1.00, 1.25] on {scale_name}/{t_name}: {ratio:.3f}"
            logger.log(f"  [smoke] {scale_name}/{t_name} params & Iso-MAC OK (LM3/LM6={ratio:.3f}x)", to_stdout=True)
    free_cuda()

    pr64 = _probe_scale_vram("64K", logger=logger)
    assert pr64["max_workers"] >= 1

    r_lma = evaluate_seed("64K", "LMA", "LM6_ExoCortex_WindowGPT_TNN_VII_LM", lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2, max_steps_per_epoch=3)
    assert math.isfinite(r_lma["test_bpb_128"]) and math.isfinite(r_lma["test_bpb_512"]) and math.isfinite(r_lma["lesion30_bpb"])
    assert "generated_samples_seed42" in r_lma and len(r_lma["generated_samples_seed42"]["english"]) >= 32 + GEN_CHARS
    logger.log(f"  [smoke] 64K/LMA/LM6 2-ep OK: BPB128={r_lma['test_bpb_128']:.3f} BPB512={r_lma['test_bpb_512']:.3f} L30={r_lma['lesion30_bpb']:.3f}", to_stdout=True)

    r_lmb = evaluate_seed("64K", "LMB", "LM6_ExoCortex_WindowGPT_TNN_VII_LM", lr=3e-3, sigma_0=0.35, seed=42, epochs=2, val_every=2, max_steps_per_epoch=3)
    assert math.isfinite(r_lmb["latest_acc"]) and math.isfinite(r_lmb["stale_echo_rate"]) and math.isfinite(r_lmb["lesion30_latest_acc"])
    logger.log(f"  [smoke] 64K/LMB/LM6 2-ep OK: Latest={r_lmb['latest_acc']:.2f}% Stale={r_lmb['stale_echo_rate']:.2f}%", to_stdout=True)

    smoke_a = RESULTS / "_smoke_exp34_a.json"
    smoke_b = RESULTS / "_smoke_exp34_b.json"
    for p in (smoke_a, smoke_b):
        if p.exists():
            p.unlink()
    try:
        jobs = [
            ["--smoke-worker", "64K", "LMB", "LM3_IsoMAC_Causal_GPT_RoPE", "--smoke-out", str(smoke_a)],
            ["--smoke-worker", "64K", "LMB", "LM4_Windowed_GPT_RoPE", "--smoke-out", str(smoke_b)],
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

    logger.log("EXP34 LITE SMOKE TEST PASS", to_stdout=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run smoke checks & 2-worker parallel dispatcher test")
    ap.add_argument("--single-job", nargs=3, metavar=("SCALE", "TASK", "MODEL"), help="Run 1 (64K, task, model) job")
    ap.add_argument("--smoke-worker", nargs=3, metavar=("SCALE", "TASK", "MODEL"), help=argparse.SUPPRESS)
    ap.add_argument("--smoke-out", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Run Step 1 64K parallel training + Step 2 64K/256K Idle-GPU scaling pass")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 300-DPI figure")
    args = ap.parse_args()

    if args.smoke_worker:
        run_smoke_worker(args.smoke_worker[0], args.smoke_worker[1], args.smoke_worker[2], Path(args.smoke_out))
        return

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], args.single_job[2], logger=logger)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        vram_probes = run_parallel_training(logger)
        idle_gpu = run_idle_gpu_throughput_pass(logger)
        summary = aggregate(logger=logger, idle_gpu=idle_gpu, vram_probes=vram_probes)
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
