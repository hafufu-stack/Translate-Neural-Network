"""
Exp 35 (TNN-LLM): Streamlined 5-Seed Frozen Pretrained GPT-2 (124M) + 64K TNN-VII Liquid Sidecar
  - Protocol (Target Wall-Clock: ~1.5-2.5 Hours Total, <= 12.4 GB Dedicated VRAM Cap):
      * Common 5 test seeds: [42, 137, 256, 512, 777]
      * Slim inner validation: 1 seed [101], fixed sigma_0=0.35, 3-point LR grid:
          - P2 LoRA: [3e-4, 1e-3, 3e-3]
          - P3/P4/P5 Sidecars: [1e-3, 3e-3, 1e-2]
      * Identical token budget: 18 epochs x 576 episodes/epoch (10,368 narratives):
          - P2 LoRA: batch_size=32, max_steps_per_epoch=18 (32 x 18 = 576)
          - P3..P5 Sidecars: batch_size=48, max_steps_per_epoch=12 (48 x 12 = 576)
      * Validation objective: continuous language-modeling NLL / cross-entropy across
        all narrative tokens t=1..143 (higher_is_better=False).
  - Step 0: Single-process Window-32 bf16 hidden-state cache + P0/P1 zero-train baselines.
  - Step 1: Auto-VRAM-probed parallel training (P2 alone at max_workers=1, then P5/P4/P3
            sidecars at max_workers<=2 using chunked CE for <1.8 GB VRAM/worker), including:
      * Overall Narrative PPL & Continuous Filler-Prose PPL
      * Out-of-Window (Delta t > 32) Latest-Fact Acc, Overwrite Acc, Stale-Fact Echo Rate
      * Lag-Stratified Fact Accuracy Curve across Delta t in {16, 32, 48, 64, 96, 128}
      * Zero-retraining mid-stream (t=48) 30% & 50% lesion survival
      * P5 same-checkpoint 3-stage lesion decomposition (FrozenCrystal / DetMotion / Chaos)
      * P5 zero-retraining 4-bit quantized delay dithering (NoDither / GaussianSR / ChaosSR)
  - Step 2: Strict single-process Idle-GPU live O(1) KV-cache autoregressive decoding & latency pass,
            consolidation to results/exp35_pretrained_gpt2_liquid_sidecar.json, and _tmp_* cleanup.
  - Figure: figures/exp35_pretrained_gpt2_tnn_sidecar.png (2 rows x 3 cols, 300 DPI, adjustText).

Usage:
  python experiments/exp35_pretrained_gpt2_liquid_sidecar.py --smoke
  python experiments/exp35_pretrained_gpt2_liquid_sidecar.py --single-job P5_Window32_TNN_VII_Liquid_Sidecar
  python experiments/exp35_pretrained_gpt2_liquid_sidecar.py --run --plot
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

from src.tnn_v5.stochastic_core import make_alive_mask
from src.tnn_v7 import (
    DEFAULT_CLIP,
    DEFAULT_WD,
    EXP35_MODELS,
    GPT2WindowBackbone,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_exp35_model,
    build_exp35_sidecar,
    count_params,
    describe_10seed,
    free_cuda,
    get_exp35_gpt2_narrative_loaders,
    get_gpt2_tokenizer_offline,
    get_windows_avail_commit_gb,
    paired_test_v7,
    probe_single_batch_vram,
    run_condition_resumable,
    run_job_queue_parallel,
    set_seed,
)
from src.tnn_v7.llm_models import _truncate_gpt2_pkv

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "exp35_pretrained_gpt2_liquid_sidecar.log"
CACHE_PATH = RESULTS / "_tmp_gpt2_win32_cache.pt"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

PROTOCOL_TAG = "exp35_lite_5seed_18ep_lm_ce"
PARAM_TARGET = 64000
WINDOW_SIZE = 32
SEQ_LEN = 144

EXP35_EPOCHS: int = 18
EXP35_VAL_EVERY: int = 6
SIDECAR_BATCH_SIZE: int = 48
SIDECAR_MAX_STEPS: int = 12
LORA_BATCH_SIZE: int = 32
LORA_MAX_STEPS: int = 18
EXP35_FIXED_SIGMA0: float = 0.35

LR_GRID_LORA: List[float] = [3e-4, 1e-3, 3e-3]
LR_GRID_SIDECAR: List[float] = [1e-3, 3e-3, 1e-2]
EXP35_VAL_SEEDS: List[int] = [101]
EXP35_TEST_SEEDS: List[int] = [42, 137, 256, 512, 777]

LAG_GRID: Tuple[int, ...] = (16, 32, 48, 64, 96, 128)
LESION_STEP: int = 48
LESION_FRACS: Tuple[float, ...] = (0.30, 0.50)
LESION_SEEDS: Tuple[int, ...] = (999, 1001, 1002)
GEN_NEW_TOKENS: int = 20

SHORT: Dict[str, str] = {
    "P0_FullKV_GPT2_Ceiling": "P0",
    "P1_Window32_Frozen_GPT2": "P1",
    "P2_Window32_IsoParam_LoRA": "P2",
    "P3_Window32_GRU_Sidecar_Ctrl": "P3",
    "P4_Window32_0D_MultiTap_Sidecar_Ctrl": "P4",
    "P5_Window32_TNN_VII_Liquid_Sidecar": "P5",
}

SHORT_LABEL: Dict[str, str] = {
    "P0_FullKV_GPT2_Ceiling": "P0 FullKV GPT2",
    "P1_Window32_Frozen_GPT2": "P1 Win32 Frozen",
    "P2_Window32_IsoParam_LoRA": "P2 Win32 LoRA",
    "P3_Window32_GRU_Sidecar_Ctrl": "P3 GRU Sidecar",
    "P4_Window32_0D_MultiTap_Sidecar_Ctrl": "P4 0D-Tap Sidecar",
    "P5_Window32_TNN_VII_Liquid_Sidecar": "P5 TNN-VII Sidecar",
}

COLS: Dict[str, str] = {
    "P0": "#2C3E50",
    "P1": "#7F8C8D",
    "P2": "#D35400",
    "P3": "#2980B9",
    "P4": "#8E44AD",
    "P5": "#C0392B",
}

CONTRASTS_ALL: List[Tuple[str, str, str]] = [
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P1_Window32_Frozen_GPT2", "P5 vs P1 (Frozen Win32)"),
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P2_Window32_IsoParam_LoRA", "P5 vs P2 (IsoParam LoRA)"),
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P3_Window32_GRU_Sidecar_Ctrl", "P5 vs P3 (GRU Sidecar)"),
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5 vs P4 (0D-Tap Sidecar)"),
]

CONTRASTS_TRAINED: List[Tuple[str, str, str]] = [
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P2_Window32_IsoParam_LoRA", "P5 vs P2 (IsoParam LoRA)"),
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P3_Window32_GRU_Sidecar_Ctrl", "P5 vs P3 (GRU Sidecar)"),
    ("P5_Window32_TNN_VII_Liquid_Sidecar", "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5 vs P4 (0D-Tap Sidecar)"),
]


def ckpt_path_for(model_name: str) -> Path:
    return RESULTS / f"exp35_{model_name}.json"


def tmp_seed42_path_for(model_name: str) -> Path:
    return RESULTS / f"_tmp_exp35_seed42_{SHORT[model_name]}.pt"


# ------------------------------------------------------------------ Helpers: Chunked CE & Metrics
def _chunked_lm_loss_and_backward(
    h_tilde: torch.Tensor,
    input_ids: torch.Tensor,
    lm_head_w: torch.Tensor,
) -> float:
    """
    Computes exact mean cross-entropy over all tokens t=1..T-1 in 2 time chunks
    and runs backward through lm_head in-place per chunk so peak VRAM stays < 1.8 GB.
    """
    h_d = h_tilde.detach().requires_grad_(True)
    h_in = h_d[:, :-1, :]
    y_in = input_ids[:, 1:]
    T_pred = int(h_in.shape[1])
    mid = T_pred // 2
    n_tot = float(y_in.numel())
    total_nats = 0.0

    for s0, s1 in ((0, mid), (mid, T_pred)):
        lg_c = F.linear(h_in[:, s0:s1, :].to(lm_head_w.dtype), lm_head_w).float()
        loss_c = F.cross_entropy(lg_c.reshape(-1, lg_c.shape[-1]), y_in[:, s0:s1].reshape(-1), reduction="sum")
        total_nats += float(loss_c.detach().item())
        (loss_c / n_tot).backward()
        del lg_c, loss_c

    h_tilde.backward(h_d.grad)
    return total_nats / max(1.0, n_tot)


@torch.no_grad()
def _eval_hidden_batch_metrics(
    h_tilde: torch.Tensor,
    ep: Dict[str, torch.Tensor],
    lm_head_w: torch.Tensor,
    s0: int,
    s1: int,
    lesion_step: int = LESION_STEP,
) -> Dict[str, Any]:
    """Computes exact sum-nats (all, prose, post-lesion) and cloze logits for a slice [s0:s1]."""
    ids = ep["input_ids"][s0:s1].to(h_tilde.device)
    qp = ep["query_pos"][s0:s1].to(h_tilde.device)
    B, T = ids.shape
    h_in = h_tilde[:, :-1, :]
    y_in = ids[:, 1:]
    T_pred = T - 1
    mid = T_pred // 2

    t_in_grid = torch.arange(T_pred, device=h_tilde.device).unsqueeze(0)  # 0..T-2
    prose_mask = t_in_grid < qp.unsqueeze(1)  # predicts t=1..qp (excludes cloze target & trailing eos)
    post_mask = (t_in_grid >= lesion_step).expand(B, T_pred)  # predicts t >= lesion_step+1 from post-lesion states

    all_nats = 0.0
    prose_nats = 0.0
    prose_cnt = 0
    post_nats = 0.0
    post_cnt = 0

    for a, b in ((0, mid), (mid, T_pred)):
        lg_c = F.linear(h_in[:, a:b, :].to(lm_head_w.dtype), lm_head_w).float()
        ce_tok = F.cross_entropy(
            lg_c.reshape(-1, lg_c.shape[-1]), y_in[:, a:b].reshape(-1), reduction="none"
        ).view(B, b - a)
        all_nats += float(ce_tok.sum().item())

        pm = prose_mask[:, a:b]
        if pm.any():
            prose_nats += float(ce_tok[pm].sum().item())
            prose_cnt += int(pm.sum().item())

        qm = post_mask[:, a:b]
        if qm.any():
            post_nats += float(ce_tok[qm].sum().item())
            post_cnt += int(qm.sum().item())

    b_idx = torch.arange(B, device=h_tilde.device)
    q_lg = F.linear(h_tilde[b_idx, qp, :].to(lm_head_w.dtype), lm_head_w).float()
    preds = q_lg.argmax(dim=-1).cpu()

    return {
        "all_nats": all_nats,
        "all_toks": int(y_in.numel()),
        "prose_nats": prose_nats,
        "prose_toks": prose_cnt,
        "post_nats": post_nats,
        "post_toks": post_cnt,
        "preds": preds,
    }


def _summarize_episode_eval(
    preds_all: torch.Tensor,
    ep: Dict[str, torch.Tensor],
    all_nats: float,
    all_toks: int,
    prose_nats: float,
    prose_toks: int,
    post_nats: float,
    post_toks: int,
    oow_only: bool = True,
) -> Dict[str, float]:
    tg = ep["target_id"].cpu()
    st = ep["stale_id"].cpu()
    ov = ep["is_overwrite"].cpu().bool()
    lag = ep["lag_tokens"].cpu()
    sel = (lag > WINDOW_SIZE) if oow_only else torch.ones_like(lag, dtype=torch.bool)
    if not sel.any():
        sel = torch.ones_like(lag, dtype=torch.bool)

    sel_ov = sel & ov & (st >= 0)
    sel_ret = sel & (~ov)

    latest_acc = float((preds_all[sel] == tg[sel]).float().mean().item() * 100.0)
    ov_acc = float((preds_all[sel_ov] == tg[sel_ov]).float().mean().item() * 100.0) if sel_ov.any() else 0.0
    ret_acc = float((preds_all[sel_ret] == tg[sel_ret]).float().mean().item() * 100.0) if sel_ret.any() else 0.0
    stale_echo = float((preds_all[sel_ov] == st[sel_ov]).float().mean().item() * 100.0) if sel_ov.any() else 0.0

    ce_all = all_nats / float(max(1, all_toks))
    ce_prose = prose_nats / float(max(1, prose_toks))
    ce_post = post_nats / float(max(1, post_toks))
    return {
        "ce_all": float(ce_all),
        "narrative_ppl": float(math.exp(min(20.0, ce_all))),
        "ce_prose": float(ce_prose),
        "prose_ppl": float(math.exp(min(20.0, ce_prose))),
        "ce_post": float(ce_post),
        "post_ppl": float(math.exp(min(20.0, ce_post))),
        "latest_acc": latest_acc,
        "overwrite_acc": ov_acc,
        "retained_acc": ret_acc,
        "stale_echo_rate": stale_echo,
    }


@torch.no_grad()
def eval_sidecar_split(
    sidecar: nn.Module,
    h_cache: torch.Tensor,
    ep: Dict[str, torch.Tensor],
    lm_head_w: torch.Tensor,
    batch_size: int = 48,
    oow_only: bool = True,
    lesion_frac: float = 0.0,
    lesion_step: int = LESION_STEP,
    lesion_seed: int = 999,
    quant_mode: Optional[str] = None,
    reconfig_on: bool = True,
) -> Dict[str, float]:
    sidecar.eval()
    n = int(h_cache.shape[0])
    all_nats = prose_nats = post_nats = 0.0
    all_toks = prose_toks = post_toks = 0
    preds_list: List[torch.Tensor] = []

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        hb = h_cache[s0:s1].to(DEV, non_blocking=True).float()
        kw: Dict[str, Any] = {
            "lesion_frac": lesion_frac,
            "lesion_step": lesion_step,
            "lesion_seed": lesion_seed,
        }
        if quant_mode is not None:
            kw["quant_mode"] = quant_mode
        if hasattr(sidecar, "core"):
            kw["reconfig_on"] = reconfig_on
        ht = sidecar(hb, **kw)
        m = _eval_hidden_batch_metrics(ht, ep, lm_head_w, s0, s1, lesion_step=lesion_step)
        all_nats += m["all_nats"]
        all_toks += m["all_toks"]
        prose_nats += m["prose_nats"]
        prose_toks += m["prose_toks"]
        post_nats += m["post_nats"]
        post_toks += m["post_toks"]
        preds_list.append(m["preds"])

    return _summarize_episode_eval(
        torch.cat(preds_list, dim=0), ep,
        all_nats, all_toks, prose_nats, prose_toks, post_nats, post_toks,
        oow_only=oow_only,
    )


@torch.no_grad()
def eval_backbone_split(
    model_fn: Callable[[torch.Tensor], torch.Tensor],
    ep: Dict[str, torch.Tensor],
    batch_size: int = 32,
    oow_only: bool = True,
    lesion_step: int = LESION_STEP,
) -> Dict[str, float]:
    """Evaluates full-model logits (P0, P1, or P2 LoRA) in mini-batches without OOM."""
    ids_all = ep["input_ids"]
    qp_all = ep["query_pos"]
    n, T = ids_all.shape
    T_pred = T - 1
    t_in_grid = torch.arange(T_pred, device=DEV).unsqueeze(0)
    all_nats = prose_nats = post_nats = 0.0
    all_toks = prose_toks = post_toks = 0
    preds_list: List[torch.Tensor] = []

    for s0 in range(0, n, batch_size):
        s1 = min(n, s0 + batch_size)
        xb = ids_all[s0:s1].to(DEV, non_blocking=True)
        qpb = qp_all[s0:s1].to(DEV, non_blocking=True)
        lg = model_fn(xb)
        B = xb.shape[0]
        ce_tok = F.cross_entropy(
            lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1), reduction="none"
        ).view(B, T_pred)

        prose_mask = t_in_grid < qpb.unsqueeze(1)
        all_nats += float(ce_tok.sum().item())
        all_toks += int(B * T_pred)
        if prose_mask.any():
            prose_nats += float(ce_tok[prose_mask].sum().item())
            prose_toks += int(prose_mask.sum().item())
        if lesion_step < T_pred:
            post_nats += float(ce_tok[:, lesion_step:].sum().item())
            post_toks += int(B * (T_pred - lesion_step))

        b_idx = torch.arange(B, device=DEV)
        preds_list.append(lg[b_idx, qpb, :].argmax(dim=-1).cpu())

    return _summarize_episode_eval(
        torch.cat(preds_list, dim=0), ep,
        all_nats, all_toks, prose_nats, prose_toks, post_nats, post_toks,
        oow_only=oow_only,
    )


# ------------------------------------------------------------------ Step 0: Cache & Zero-Train P0/P1
def build_cache_and_zero_train_baselines(logger: MarathonLogger, force: bool = False) -> Dict[str, Any]:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p0_ckpt = ckpt_path_for("P0_FullKV_GPT2_Ceiling")
    p1_ckpt = ckpt_path_for("P1_Window32_Frozen_GPT2")

    if (not force) and CACHE_PATH.exists() and p0_ckpt.exists() and p1_ckpt.exists():
        try:
            with open(p0_ckpt, "r", encoding="utf-8") as f0, open(p1_ckpt, "r", encoding="utf-8") as f1:
                s0 = json.load(f0)
                s1 = json.load(f1)
            if s0.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG and s1.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG:
                logger.log("[Step 0] Reusing existing Window-32 cache & P0/P1 baselines", to_stdout=True)
                return {"P0": s0, "P1": s1}
        except Exception:
            pass

    logger.log("=== Exp 35 Step 0: Extracting Window-32 bf16 Hidden Cache & Evaluating P0/P1 ===", to_stdout=True)
    ld = get_exp35_gpt2_narrative_loaders(batch_size=32)
    bb = GPT2WindowBackbone(window=WINDOW_SIZE, device=DEV)
    bb.eval()

    @torch.no_grad()
    def _extract_split(ep: Dict[str, torch.Tensor], bs: int = 32) -> torch.Tensor:
        ids = ep["input_ids"]
        outs = []
        for s0 in range(0, ids.shape[0], bs):
            s1 = min(ids.shape[0], s0 + bs)
            h = bb.extract_win32_hidden(ids[s0:s1].to(DEV, non_blocking=True))
            outs.append(h.to(torch.bfloat16).cpu())
        return torch.cat(outs, dim=0).contiguous()

    t0 = time.time()
    cache_payload: Dict[str, Any] = {
        "vocab_size": int(bb.vocab_size),
        "lm_head_weight": bb.gpt2.lm_head.weight.detach().to(torch.bfloat16).cpu().contiguous(),
        "train_ep": ld["train"],
        "val_ep": ld["val"],
        "test_ep": ld["test"],
        "lag_probes_ep": ld["lag_probes"],
        "h_train": _extract_split(ld["train"]),
        "h_val": _extract_split(ld["val"]),
        "h_test": _extract_split(ld["test"]),
        "h_lag_probes": {int(lag): _extract_split(ep) for lag, ep in ld["lag_probes"].items()},
    }
    torch.save(cache_payload, CACHE_PATH)
    logger.log(
        f"[Step 0] Saved {CACHE_PATH.name} (train={tuple(cache_payload['h_train'].shape)}, "
        f"val={tuple(cache_payload['h_val'].shape)}, test={tuple(cache_payload['h_test'].shape)}) "
        f"in {time.time() - t0:.1f}s",
        to_stdout=True,
    )

    out_states: Dict[str, Any] = {}
    for m_name, fn in (
        ("P0_FullKV_GPT2_Ceiling", bb.forward_full_kv),
        ("P1_Window32_Frozen_GPT2", bb.forward_win32_logits),
    ):
        val_m = eval_backbone_split(fn, ld["val"], batch_size=32, oow_only=True)
        test_m = eval_backbone_split(fn, ld["test"], batch_size=32, oow_only=True)
        lag_curve = {}
        for lag in LAG_GRID:
            lm = eval_backbone_split(fn, ld["lag_probes"][lag], batch_size=32, oow_only=False)
            lag_curve[str(lag)] = {
                "latest_acc": lm["latest_acc"],
                "narrative_ppl": lm["narrative_ppl"],
                "ce_all": lm["ce_all"],
            }
        rec = {
            "seed": 0,
            "val": float(val_m["ce_all"]),
            "ce_all": float(test_m["ce_all"]),
            "narrative_ppl": float(test_m["narrative_ppl"]),
            "prose_ppl": float(test_m["prose_ppl"]),
            "post_ppl": float(test_m["post_ppl"]),
            "latest_acc": float(test_m["latest_acc"]),
            "overwrite_acc": float(test_m["overwrite_acc"]),
            "retained_acc": float(test_m["retained_acc"]),
            "stale_echo_rate": float(test_m["stale_echo_rate"]),
            "lag_curve": lag_curve,
        }
        # Replicate deterministic zero-train baseline across test seeds for paired tests
        seeds_rec = []
        for sd in EXP35_TEST_SEEDS:
            r_cp = dict(rec)
            r_cp["seed"] = int(sd)
            seeds_rec.append(r_cp)
        state = {
            "cond": SHORT[m_name],
            "has_sigma": False,
            "higher_is_better": False,
            "meta": {
                "protocol_tag": PROTOCOL_TAG,
                "model": m_name,
                "params": 0,
                "window": WINDOW_SIZE if m_name == "P1_Window32_Frozen_GPT2" else SEQ_LEN,
            },
            "val_configs": {},
            "best_lr": 0.0,
            "best_sigma0": 0.0,
            "best_obj": float(val_m["ce_all"]),
            "seeds": seeds_rec,
            "completed": True,
        }
        atomic_write_json(ckpt_path_for(m_name), state)
        out_states[SHORT[m_name]] = state
        logger.log(
            f"[Step 0] {SHORT[m_name]}: val_ce={val_m['ce_all']:.4f} test_ppl={test_m['narrative_ppl']:.2f} "
            f"prose_ppl={test_m['prose_ppl']:.2f} oow_acc={test_m['latest_acc']:.2f}%",
            to_stdout=True,
        )

    del bb, cache_payload
    free_cuda()
    return out_states


# ------------------------------------------------------------------ P2 LoRA Mid-Stream (t>=48) Lesion Wrapper
class _LoRAMidStreamLesionContext:
    """Temporarily masks 30% or 50% of LoRA delta channels for tokens t >= lesion_step during eval."""

    def __init__(self, p2_model: nn.Module, lesion_frac: float, lesion_step: int, lesion_seed: int):
        self.p2_model = p2_model
        self.lesion_frac = float(lesion_frac)
        self.lesion_step = int(lesion_step)
        self.lesion_seed = int(lesion_seed)
        self._orig_forwards: List[Tuple[nn.Module, Any]] = []

    def __enter__(self):
        if self.lesion_frac <= 0.0:
            return self
        for layer_idx, blk in enumerate(self.p2_model.gpt2.transformer.h):
            conv = blk.attn.c_attn
            orig_fwd = conv.forward
            self._orig_forwards.append((conv, orig_fwd))
            l_seed = self.lesion_seed + layer_idx * 13

            def _wrapped(x: torch.Tensor, _conv=conv, _lf=self.lesion_frac, _ls=self.lesion_step, _lseed=l_seed) -> torch.Tensor:
                out = _conv.base_conv(x)
                dq = ((x.float() @ _conv.lora_Aq) @ _conv.lora_Bq) * _conv.scale_q if _conv.r_q > 0 else torch.zeros_like(out[..., :_conv.nx], dtype=torch.float32)
                dk = torch.zeros_like(out[..., :_conv.nx], dtype=torch.float32)
                dv = ((x.float() @ _conv.lora_Av) @ _conv.lora_Bv) * _conv.scale_v if _conv.r_v > 0 else torch.zeros_like(out[..., :_conv.nx], dtype=torch.float32)
                B, T_cur, _ = x.shape
                if T_cur > _ls:
                    mq = make_alive_mask(B, _conv.nx, _lf, _lseed, x.device, torch.float32).unsqueeze(1)
                    mv = make_alive_mask(B, _conv.nx, _lf, _lseed + 1, x.device, torch.float32).unsqueeze(1)
                    dq = dq.clone()
                    dv = dv.clone()
                    dq[:, _ls:, :] = dq[:, _ls:, :] * mq
                    dv[:, _ls:, :] = dv[:, _ls:, :] * mv
                delta = torch.cat([dq, dk, dv], dim=-1).to(out.dtype)
                return out + delta

            conv.forward = _wrapped
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        for conv, orig_fwd in self._orig_forwards:
            conv.forward = orig_fwd
        self._orig_forwards.clear()


# ------------------------------------------------------------------ P5 3-Stage Same-Checkpoint Decomposition Context
class _P5StageContext:
    """Temporarily sets P5 TNNV7Core pos_mode / phase_mode for exact same-checkpoint lesion decomposition."""

    def __init__(self, sidecar: nn.Module, pos_mode: str, phase_mode: str):
        self.core = sidecar.core
        self.new_pos = pos_mode
        self.new_phase = phase_mode
        self.old_pos = self.core.pos_mode
        self.old_phase = self.core.phase_mode

    def __enter__(self):
        self.core.pos_mode = self.new_pos
        self.core.phase_mode = self.new_phase
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.core.pos_mode = self.old_pos
        self.core.phase_mode = self.old_phase


# ------------------------------------------------------------------ Training & Evaluation Workers
_MEM_CACHE: Dict[str, Any] = {}


def _load_win32_cache() -> Dict[str, Any]:
    if "payload" not in _MEM_CACHE:
        assert CACHE_PATH.exists(), f"Missing Window-32 cache: {CACHE_PATH}"
        _MEM_CACHE["payload"] = torch.load(CACHE_PATH, map_location="cpu", weights_only=False)
    return _MEM_CACHE["payload"]


def _sample_epoch_batches(n_total: int, batch_size: int, max_steps: int) -> List[torch.Tensor]:
    perm = torch.randperm(n_total)
    batches = []
    for st in range(max_steps):
        s0 = (st * batch_size) % n_total
        s1 = s0 + batch_size
        if s1 <= n_total:
            batches.append(perm[s0:s1])
        else:
            batches.append(torch.cat([perm[s0:], perm[:s1 - n_total]]))
    return batches


def train_and_eval_p2_lora(
    lr: float,
    seed: int,
    epochs: int = EXP35_EPOCHS,
    val_every: int = EXP35_VAL_EVERY,
    max_steps: int = LORA_MAX_STEPS,
    batch_size: int = LORA_BATCH_SIZE,
    full_eval: bool = False,
) -> Dict[str, Any]:
    ld = get_exp35_gpt2_narrative_loaders(batch_size=batch_size)
    tr, va = ld["train"], ld["val"]
    set_seed(seed)
    model = build_exp35_model("P2_Window32_IsoParam_LoRA", target=PARAM_TARGET, device=DEV)
    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=DEFAULT_WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val = 1e9
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    diverged = False
    val_traj: List[float] = []
    n_tr = int(tr["input_ids"].shape[0])

    for ep in range(epochs):
        model.train()
        batches = _sample_epoch_batches(n_tr, batch_size, max_steps)
        for idx in batches:
            xb = tr["input_ids"][idx].to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), xb[:, 1:].reshape(-1))
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable, DEFAULT_CLIP)
            opt.step()
        if diverged:
            break
        sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            model.eval()
            val_m = eval_backbone_split(model, va, batch_size=32, oow_only=True)
            vce = float(val_m["ce_all"])
            val_traj.append(vce)
            if math.isfinite(vce) and vce <= best_val:
                best_val = vce
                best_sd = {n: p.detach().cpu().clone() for n, p in model.named_parameters() if p.requires_grad}

    if best_sd is not None:
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n in best_sd:
                    p.copy_(best_sd[n].to(DEV))
    elif diverged:
        best_val = 1e6

    if not full_eval:
        del model, opt, sch
        free_cuda()
        return {"val": float(best_val), "val_traj": val_traj}

    model.eval()
    ts = ld["test"]
    test_m = eval_backbone_split(model, ts, batch_size=32, oow_only=True)

    lag_curve: Dict[str, Any] = {}
    for lag in LAG_GRID:
        lm = eval_backbone_split(model, ld["lag_probes"][lag], batch_size=32, oow_only=False)
        lag_curve[str(lag)] = {
            "latest_acc": lm["latest_acc"],
            "narrative_ppl": lm["narrative_ppl"],
            "ce_all": lm["ce_all"],
        }

    lesion_out: Dict[str, Any] = {}
    for frac in LESION_FRACS:
        l_ppl, l_post, l_prose, l_acc = [], [], [], []
        for k, ls in enumerate(LESION_SEEDS):
            with _LoRAMidStreamLesionContext(model, frac, LESION_STEP, int(ls) + int(seed) * 10 + k):
                rm = eval_backbone_split(model, ts, batch_size=32, oow_only=True)
            l_ppl.append(rm["narrative_ppl"])
            l_post.append(rm["post_ppl"])
            l_prose.append(rm["prose_ppl"])
            l_acc.append(rm["latest_acc"])
        tag = f"lesion{int(round(frac * 100))}"
        lesion_out[tag] = {
            "narrative_ppl": float(np.mean(l_ppl)),
            "post_ppl": float(np.mean(l_post)),
            "prose_ppl": float(np.mean(l_prose)),
            "latest_acc": float(np.mean(l_acc)),
        }

    if int(seed) == 42 and best_sd is not None:
        torch.save(best_sd, tmp_seed42_path_for("P2_Window32_IsoParam_LoRA"))

    del model, opt, sch
    free_cuda()
    return {
        "val": float(best_val),
        "val_traj": val_traj,
        "ce_all": float(test_m["ce_all"]),
        "narrative_ppl": float(test_m["narrative_ppl"]),
        "prose_ppl": float(test_m["prose_ppl"]),
        "post_ppl": float(test_m["post_ppl"]),
        "latest_acc": float(test_m["latest_acc"]),
        "overwrite_acc": float(test_m["overwrite_acc"]),
        "retained_acc": float(test_m["retained_acc"]),
        "stale_echo_rate": float(test_m["stale_echo_rate"]),
        "lag_curve": lag_curve,
        "lesion30_narrative_ppl": lesion_out["lesion30"]["narrative_ppl"],
        "lesion30_post_ppl": lesion_out["lesion30"]["post_ppl"],
        "lesion30_prose_ppl": lesion_out["lesion30"]["prose_ppl"],
        "lesion30_latest_acc": lesion_out["lesion30"]["latest_acc"],
        "lesion50_narrative_ppl": lesion_out["lesion50"]["narrative_ppl"],
        "lesion50_post_ppl": lesion_out["lesion50"]["post_ppl"],
        "lesion50_prose_ppl": lesion_out["lesion50"]["prose_ppl"],
        "lesion50_latest_acc": lesion_out["lesion50"]["latest_acc"],
    }


def train_and_eval_sidecar(
    model_name: str,
    lr: float,
    seed: int,
    epochs: int = EXP35_EPOCHS,
    val_every: int = EXP35_VAL_EVERY,
    max_steps: int = SIDECAR_MAX_STEPS,
    batch_size: int = SIDECAR_BATCH_SIZE,
    full_eval: bool = False,
) -> Dict[str, Any]:
    cache = _load_win32_cache()
    lm_w = cache["lm_head_weight"].to(DEV)
    h_tr, ep_tr = cache["h_train"], cache["train_ep"]
    h_va, ep_va = cache["h_val"], cache["val_ep"]

    set_seed(seed)
    sidecar = build_exp35_sidecar(
        model_name, target=PARAM_TARGET, sigma_0=EXP35_FIXED_SIGMA0, quant_mode="fp32"
    ).to(DEV)
    opt = torch.optim.AdamW(sidecar.parameters(), lr=lr, weight_decay=DEFAULT_WD)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)

    best_val = 1e9
    best_sd: Optional[Dict[str, torch.Tensor]] = None
    diverged = False
    val_traj: List[float] = []
    n_tr = int(h_tr.shape[0])
    has_set_epoch = hasattr(sidecar, "set_epoch")

    for ep in range(epochs):
        if has_set_epoch:
            sidecar.set_epoch(ep, epochs)
        sidecar.train()
        batches = _sample_epoch_batches(n_tr, batch_size, max_steps)
        for idx in batches:
            hb = h_tr[idx].to(DEV, non_blocking=True).float()
            yb = ep_tr["input_ids"][idx].to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            ht = sidecar(hb)
            if not torch.isfinite(ht).all():
                diverged = True
                break
            ce_val = _chunked_lm_loss_and_backward(ht, yb, lm_w)
            if not math.isfinite(ce_val):
                diverged = True
                break
            torch.nn.utils.clip_grad_norm_(sidecar.parameters(), DEFAULT_CLIP)
            opt.step()
        if diverged:
            break
        sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            sidecar.eval()
            val_m = eval_sidecar_split(sidecar, h_va, ep_va, lm_w, batch_size=batch_size, oow_only=True)
            vce = float(val_m["ce_all"])
            val_traj.append(vce)
            if math.isfinite(vce) and vce <= best_val:
                best_val = vce
                best_sd = {k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()}

    if best_sd is not None:
        sidecar.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    elif diverged:
        best_val = 1e6
    if has_set_epoch:
        sidecar.set_epoch(epochs, epochs)

    if not full_eval:
        del sidecar, opt, sch, lm_w
        free_cuda()
        return {"val": float(best_val), "val_traj": val_traj}

    sidecar.eval()
    h_ts, ep_ts = cache["h_test"], cache["test_ep"]
    test_m = eval_sidecar_split(sidecar, h_ts, ep_ts, lm_w, batch_size=batch_size, oow_only=True)

    lag_curve: Dict[str, Any] = {}
    for lag in LAG_GRID:
        lm = eval_sidecar_split(
            sidecar, cache["h_lag_probes"][lag], cache["lag_probes_ep"][lag], lm_w,
            batch_size=32, oow_only=False,
        )
        lag_curve[str(lag)] = {
            "latest_acc": lm["latest_acc"],
            "narrative_ppl": lm["narrative_ppl"],
            "ce_all": lm["ce_all"],
        }

    lesion_out: Dict[str, Any] = {}
    for frac in LESION_FRACS:
        l_ppl, l_post, l_prose, l_acc = [], [], [], []
        for k, ls in enumerate(LESION_SEEDS):
            rm = eval_sidecar_split(
                sidecar, h_ts, ep_ts, lm_w, batch_size=batch_size, oow_only=True,
                lesion_frac=frac, lesion_step=LESION_STEP, lesion_seed=int(ls) + int(seed) * 10 + k,
            )
            l_ppl.append(rm["narrative_ppl"])
            l_post.append(rm["post_ppl"])
            l_prose.append(rm["prose_ppl"])
            l_acc.append(rm["latest_acc"])
        tag = f"lesion{int(round(frac * 100))}"
        lesion_out[tag] = {
            "narrative_ppl": float(np.mean(l_ppl)),
            "post_ppl": float(np.mean(l_post)),
            "prose_ppl": float(np.mean(l_prose)),
            "latest_acc": float(np.mean(l_acc)),
        }

    rec: Dict[str, Any] = {
        "val": float(best_val),
        "val_traj": val_traj,
        "ce_all": float(test_m["ce_all"]),
        "narrative_ppl": float(test_m["narrative_ppl"]),
        "prose_ppl": float(test_m["prose_ppl"]),
        "post_ppl": float(test_m["post_ppl"]),
        "latest_acc": float(test_m["latest_acc"]),
        "overwrite_acc": float(test_m["overwrite_acc"]),
        "retained_acc": float(test_m["retained_acc"]),
        "stale_echo_rate": float(test_m["stale_echo_rate"]),
        "lag_curve": lag_curve,
        "lesion30_narrative_ppl": lesion_out["lesion30"]["narrative_ppl"],
        "lesion30_post_ppl": lesion_out["lesion30"]["post_ppl"],
        "lesion30_prose_ppl": lesion_out["lesion30"]["prose_ppl"],
        "lesion30_latest_acc": lesion_out["lesion30"]["latest_acc"],
        "lesion50_narrative_ppl": lesion_out["lesion50"]["narrative_ppl"],
        "lesion50_post_ppl": lesion_out["lesion50"]["post_ppl"],
        "lesion50_prose_ppl": lesion_out["lesion50"]["prose_ppl"],
        "lesion50_latest_acc": lesion_out["lesion50"]["latest_acc"],
    }

    # P5 same-checkpoint 3-stage lesion decomposition + 4-bit quantized delay dithering
    if model_name == "P5_Window32_TNN_VII_Liquid_Sidecar":
        decomp: Dict[str, Any] = {}
        stage_specs = (
            ("Stage1_MaskOnly_FrozenCrystal", "static", "surprise_chaos"),
            ("Stage2_DetSpinorMotion_NoChaos", "dynamic", "surprise_det"),
            ("Stage3_Full_SNNGenesis_Chaos", "dynamic", "surprise_chaos"),
        )
        for st_name, pm_pos, pm_phase in stage_specs:
            decomp[st_name] = {}
            with _P5StageContext(sidecar, pos_mode=pm_pos, phase_mode=pm_phase):
                for frac in LESION_FRACS:
                    s_ppl, s_post, s_acc = [], [], []
                    for k, ls in enumerate(LESION_SEEDS):
                        rm = eval_sidecar_split(
                            sidecar, h_ts, ep_ts, lm_w, batch_size=batch_size, oow_only=True,
                            lesion_frac=frac, lesion_step=LESION_STEP,
                            lesion_seed=int(ls) + int(seed) * 10 + k, reconfig_on=True,
                        )
                        s_ppl.append(rm["narrative_ppl"])
                        s_post.append(rm["post_ppl"])
                        s_acc.append(rm["latest_acc"])
                    decomp[st_name][f"L{int(round(frac * 100))}"] = {
                        "narrative_ppl": float(np.mean(s_ppl)),
                        "post_ppl": float(np.mean(s_post)),
                        "latest_acc": float(np.mean(s_acc)),
                    }
        rec["p5_stage_decomp"] = decomp

        quant_out: Dict[str, Any] = {
            "P5_FP32": {
                "narrative_ppl": float(test_m["narrative_ppl"]),
                "prose_ppl": float(test_m["prose_ppl"]),
                "latest_acc": float(test_m["latest_acc"]),
                "overwrite_acc": float(test_m["overwrite_acc"]),
            }
        }
        for q_label, q_mode in (
            ("P5_4Bit_NoDither", "4bit_nodither"),
            ("P5_4Bit_GaussianSR", "4bit_gaussian_sr"),
            ("P5_4Bit_ChaosSR", "4bit_chaos_sr"),
        ):
            if q_mode == "4bit_gaussian_sr":
                q_ppl, q_prose, q_acc, q_ov = [], [], [], []
                for k, ls in enumerate(LESION_SEEDS):
                    set_seed(int(seed) * 100 + 70 + k)
                    qm = eval_sidecar_split(
                        sidecar, h_ts, ep_ts, lm_w, batch_size=batch_size, oow_only=True,
                        quant_mode=q_mode,
                    )
                    q_ppl.append(qm["narrative_ppl"])
                    q_prose.append(qm["prose_ppl"])
                    q_acc.append(qm["latest_acc"])
                    q_ov.append(qm["overwrite_acc"])
                quant_out[q_label] = {
                    "narrative_ppl": float(np.mean(q_ppl)),
                    "prose_ppl": float(np.mean(q_prose)),
                    "latest_acc": float(np.mean(q_acc)),
                    "overwrite_acc": float(np.mean(q_ov)),
                }
            else:
                qm = eval_sidecar_split(
                    sidecar, h_ts, ep_ts, lm_w, batch_size=batch_size, oow_only=True,
                    quant_mode=q_mode,
                )
                quant_out[q_label] = {
                    "narrative_ppl": float(qm["narrative_ppl"]),
                    "prose_ppl": float(qm["prose_ppl"]),
                    "latest_acc": float(qm["latest_acc"]),
                    "overwrite_acc": float(qm["overwrite_acc"]),
                }
        rec["p5_quant_4bit"] = quant_out

    if int(seed) == 42:
        sd_save = best_sd if best_sd is not None else {k: v.detach().cpu().clone() for k, v in sidecar.state_dict().items()}
        torch.save(sd_save, tmp_seed42_path_for(model_name))

    del sidecar, opt, sch, lm_w
    free_cuda()
    return rec


def run_single_job(model_name: str, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    assert model_name in ("P2_Window32_IsoParam_LoRA", "P3_Window32_GRU_Sidecar_Ctrl",
                          "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5_Window32_TNN_VII_Liquid_Sidecar")
    log = logger if logger is not None else MarathonLogger(LOG_PATH)
    ckpt = ckpt_path_for(model_name)

    if ckpt.exists():
        try:
            with open(ckpt, "r", encoding="utf-8") as f:
                old = json.load(f)
            if old.get("meta", {}).get("protocol_tag") != PROTOCOL_TAG:
                log.log(f"[protocol-reset] Removing incompatible checkpoint {ckpt.name}", to_stdout=True)
                ckpt.unlink(missing_ok=True)
        except Exception:
            ckpt.unlink(missing_ok=True)

    is_lora = (model_name == "P2_Window32_IsoParam_LoRA")
    lr_grid = LR_GRID_LORA if is_lora else LR_GRID_SIDECAR
    if is_lora:
        m_probe = build_exp35_model(model_name, target=PARAM_TARGET, device=torch.device("cpu"))
        n_params = count_params(m_probe)
        del m_probe
    else:
        s_probe = build_exp35_sidecar(model_name, target=PARAM_TARGET)
        n_params = count_params(s_probe)
        del s_probe
    assert abs(n_params - PARAM_TARGET) / float(PARAM_TARGET) <= 0.01, f"Param budget fail {model_name}: {n_params}"

    meta = {
        "protocol_tag": PROTOCOL_TAG,
        "model": model_name,
        "params": int(n_params),
        "epochs": EXP35_EPOCHS,
        "val_every": EXP35_VAL_EVERY,
        "batch_size": LORA_BATCH_SIZE if is_lora else SIDECAR_BATCH_SIZE,
        "max_steps_per_epoch": LORA_MAX_STEPS if is_lora else SIDECAR_MAX_STEPS,
        "episodes_per_epoch": 576,
        "fixed_sigma0": EXP35_FIXED_SIGMA0,
        "lr_grid": list(lr_grid),
        "val_seeds": list(EXP35_VAL_SEEDS),
        "test_seeds": list(EXP35_TEST_SEEDS),
    }

    if is_lora:
        val_fn = lambda lr, _s0, vs: float(train_and_eval_p2_lora(lr, int(vs), full_eval=False)["val"])
        test_fn = lambda lr, _s0, sd: train_and_eval_p2_lora(lr, int(sd), full_eval=True)
    else:
        val_fn = lambda lr, _s0, vs: float(train_and_eval_sidecar(model_name, lr, int(vs), full_eval=False)["val"])
        test_fn = lambda lr, _s0, sd: train_and_eval_sidecar(model_name, lr, int(sd), full_eval=True)

    return run_condition_resumable(
        ckpt_path=ckpt,
        val_fn=val_fn,
        test_fn=test_fn,
        has_sigma=False,
        cond_name=SHORT[model_name],
        meta=meta,
        val_seeds=EXP35_VAL_SEEDS,
        test_seeds=EXP35_TEST_SEEDS,
        lr_grid=lr_grid,
        default_sigma0=EXP35_FIXED_SIGMA0,
        higher_is_better=False,
        logger=log,
        summary_metric="narrative_ppl",
    )


def _is_ckpt_complete(model_name: str) -> bool:
    p = ckpt_path_for(model_name)
    if not p.exists():
        return False
    try:
        with open(p, "r", encoding="utf-8") as f:
            st = json.load(f)
        return bool(
            st.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG
            and st.get("completed")
            and len(st.get("seeds", [])) >= len(EXP35_TEST_SEEDS)
            and tmp_seed42_path_for(model_name).exists()
        )
    except Exception:
        return False


def _probe_p2_vram(logger: MarathonLogger) -> Dict[str, Any]:
    ld = get_exp35_gpt2_narrative_loaders(batch_size=LORA_BATCH_SIZE)
    xb = ld["train"]["input_ids"][:LORA_BATCH_SIZE]

    def _step() -> None:
        m = build_exp35_model("P2_Window32_IsoParam_LoRA", target=PARAM_TARGET, device=DEV)
        m.train()
        ps = [p for p in m.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(ps, lr=1e-3)
        x_d = xb.to(DEV, non_blocking=True)
        lg = m(x_d)
        loss = F.cross_entropy(lg[:, :-1, :].reshape(-1, lg.shape[-1]), x_d[:, 1:].reshape(-1))
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        del m, opt, lg, loss, x_d

    return probe_single_batch_vram(
        probe_fn=_step, vram_budget_gb=12.0, hard_max_workers=1,
        logger=logger, label="Exp35-P2-LoRA(B=32)",
    )


def _probe_sidecar_vram(logger: MarathonLogger) -> Dict[str, Any]:
    cache = _load_win32_cache()
    lm_w = cache["lm_head_weight"]
    hb_cpu = cache["h_train"][:SIDECAR_BATCH_SIZE]
    yb_cpu = cache["train_ep"]["input_ids"][:SIDECAR_BATCH_SIZE]

    def _step() -> None:
        lw = lm_w.to(DEV)
        sc = build_exp35_sidecar("P5_Window32_TNN_VII_Liquid_Sidecar", target=PARAM_TARGET).to(DEV)
        sc.train()
        opt = torch.optim.AdamW(sc.parameters(), lr=3e-3)
        hb = hb_cpu.to(DEV).float()
        yb = yb_cpu.to(DEV)
        ht = sc(hb)
        _chunked_lm_loss_and_backward(ht, yb, lw)
        opt.step()
        opt.zero_grad(set_to_none=True)
        del sc, opt, lw, hb, yb, ht

    return probe_single_batch_vram(
        probe_fn=_step, vram_budget_gb=12.0, hard_max_workers=2,
        logger=logger, label="Exp35-P5-Sidecar(B=48,2chunk)",
    )


def run_parallel_training(logger: MarathonLogger) -> Dict[str, Any]:
    avail_gb = get_windows_avail_commit_gb()
    logger.log(
        f"=== Exp 35 Step 1: 5-Seed Parallel Training (18 ep, 576 eps/ep, avail_commit={avail_gb:.2f} GB, cap<=12.4 GB) ===",
        to_stdout=True,
    )
    vram_probes: Dict[str, Any] = {}

    if not _is_ckpt_complete("P2_Window32_IsoParam_LoRA"):
        pr_p2 = _probe_p2_vram(logger)
        vram_probes["P2_LoRA"] = pr_p2
        run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=[["--single-job", "P2_Window32_IsoParam_LoRA"]],
            max_workers=int(pr_p2["max_workers"]),
            min_avail_commit_gb=2.8,
            max_dedicated_vram_gb=12.4,
            est_worker_vram_gb=float(pr_p2["est_worker_vram_gb"]),
            logger=logger,
        )
        free_cuda()
    else:
        logger.log("[skip] P2_Window32_IsoParam_LoRA already complete", to_stdout=True)

    sidecar_order = [
        "P5_Window32_TNN_VII_Liquid_Sidecar",
        "P4_Window32_0D_MultiTap_Sidecar_Ctrl",
        "P3_Window32_GRU_Sidecar_Ctrl",
    ]
    pending_sidecars = [
        ["--single-job", m] for m in sidecar_order if not _is_ckpt_complete(m)
    ]
    if pending_sidecars:
        pr_side = _probe_sidecar_vram(logger)
        vram_probes["Sidecars"] = pr_side
        run_job_queue_parallel(
            script_path=Path(__file__),
            job_args_list=pending_sidecars,
            max_workers=int(pr_side["max_workers"]),
            min_avail_commit_gb=2.8,
            max_dedicated_vram_gb=12.4,
            est_worker_vram_gb=float(pr_side["est_worker_vram_gb"]),
            logger=logger,
        )
        free_cuda()
    else:
        logger.log("[skip] All P3/P4/P5 sidecars already complete", to_stdout=True)

    return vram_probes


# ------------------------------------------------------------------ Step 2: Strict Single-Process Idle-GPU Live Generation & Latency Pass
@torch.no_grad()
def _generate_sidecar_lesioned_win32(
    bb: GPT2WindowBackbone,
    sidecar: nn.Module,
    prompt_ids: torch.Tensor,
    max_new_tokens: int,
    lesion_frac: float = 0.50,
    lesion_step: int = LESION_STEP,
    lesion_seed: int = 999,
) -> torch.Tensor:
    """Live token-by-token Window-32 KV generation with mid-stream (t=48) sidecar lesioning."""
    was_1d = prompt_ids.dim() == 1
    seq = prompt_ids.unsqueeze(0) if was_1d else prompt_ids.clone()
    B, T0 = seq.shape
    dev = bb.device
    bb._set_window_mask(True)
    out_t = bb.gpt2.transformer(input_ids=seq, use_cache=True)
    h_prefill = out_t.last_hidden_state.float()
    pkv = _truncate_gpt2_pkv(out_t.past_key_values, bb.window - 1)
    h_tilde, st_sidecar = sidecar.run_sequence_with_state(
        h_prefill, lesion_frac=lesion_frac, lesion_step=lesion_step, lesion_seed=lesion_seed
    )
    logits = bb.logits_from_hidden(h_tilde[:, -1, :])

    cur_pos = T0
    for _ in range(max_new_tokens):
        nxt = logits.argmax(dim=-1, keepdim=True)
        seq = torch.cat([seq, nxt], dim=1)
        pos_ids = torch.full((B, 1), cur_pos % bb.gpt2.config.max_position_embeddings, device=dev, dtype=torch.long)
        out_t = bb.gpt2.transformer(input_ids=nxt, position_ids=pos_ids, past_key_values=pkv, use_cache=True)
        pkv = _truncate_gpt2_pkv(out_t.past_key_values, bb.window - 1)
        h_step, st_sidecar = sidecar.step_hidden(out_t.last_hidden_state.float()[:, 0], st_sidecar, t_step=cur_pos)
        logits = bb.logits_from_hidden(h_step)
        cur_pos += 1
    return seq.squeeze(0) if was_1d else seq


def _select_3_heldout_prompts(test_ep: Dict[str, torch.Tensor]) -> List[int]:
    """Selects 3 held-out test episodes (2 overwrite + 1 retained) all with lag_tokens > 45."""
    ov = test_ep["is_overwrite"].cpu().numpy()
    lag = test_ep["lag_tokens"].cpu().numpy()
    ov_idx = [int(i) for i in np.where((ov == 1) & (lag > 45))[0]]
    ret_idx = [int(i) for i in np.where((ov == 0) & (lag > 45))[0]]
    chosen = []
    if len(ov_idx) >= 2:
        chosen.extend([ov_idx[0], ov_idx[len(ov_idx) // 2]])
    if len(ret_idx) >= 1:
        chosen.append(ret_idx[0])
    for i in range(len(lag)):
        if len(chosen) >= 3:
            break
        if int(i) not in chosen and lag[i] > 45:
            chosen.append(int(i))
    return chosen[:3]


def _measure_decode_ms_per_tok(fn_gen: Callable[[], torch.Tensor], n_new: int = GEN_NEW_TOKENS) -> float:
    for _ in range(2):
        fn_gen()
    n_iters = 4
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(n_iters):
            fn_gen()
        e_ev.record()
        torch.cuda.synchronize()
        total_ms = float(s_ev.elapsed_time(e_ev) / float(n_iters))
    else:
        t0 = time.perf_counter()
        for _ in range(n_iters):
            fn_gen()
        total_ms = float((time.perf_counter() - t0) * 1000.0 / float(n_iters))
    return round(total_ms / float(max(1, n_new)), 3)


@torch.no_grad()
def run_idle_gpu_live_generation_pass(logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    logger.log("=== Exp 35 Step 2: Strict Single-Process Idle-GPU Live Decoding & Latency Pass ===", to_stdout=True)

    tok = get_gpt2_tokenizer_offline()
    ld = get_exp35_gpt2_narrative_loaders(batch_size=32)
    test_ep = ld["test"]
    prompt_indices = _select_3_heldout_prompts(test_ep)

    prompts_meta: List[Dict[str, Any]] = []
    prompt_tensors: List[torch.Tensor] = []
    for idx in prompt_indices:
        qp = int(test_ep["query_pos"][idx].item())
        p_ids = test_ep["input_ids"][idx, :qp + 1].to(DEV)
        tg_id = int(test_ep["target_id"][idx].item())
        st_id = int(test_ep["stale_id"][idx].item())
        prompt_tensors.append(p_ids)
        prompts_meta.append({
            "test_index": int(idx),
            "lag_tokens": int(test_ep["lag_tokens"][idx].item()),
            "is_overwrite": bool(test_ep["is_overwrite"][idx].item()),
            "prompt_len": int(p_ids.shape[0]),
            "prompt_text": tok.decode(p_ids.tolist()),
            "ground_truth_latest_city": tok.decode([tg_id]),
            "stale_city": tok.decode([st_id]) if st_id >= 0 else None,
        })

    bb = GPT2WindowBackbone(window=WINDOW_SIZE, device=DEV).eval()
    decode_latency_ms_per_tok: Dict[str, float] = {}
    gens_by_prompt: List[Dict[str, str]] = [{} for _ in prompt_indices]

    # P0 FullKV & P1 Window-32 Frozen
    for m_name, full_kv in (("P0_FullKV_GPT2_Ceiling", True), ("P1_Window32_Frozen_GPT2", False)):
        lbl = SHORT[m_name]
        decode_latency_ms_per_tok[m_name] = _measure_decode_ms_per_tok(
            lambda _fk=full_kv: bb.generate_win32_kv(prompt_tensors[0], GEN_NEW_TOKENS, sidecar=None, temperature=0.0, full_kv=_fk)
        )
        for pi, p_ids in enumerate(prompt_tensors):
            out_ids = bb.generate_win32_kv(p_ids, GEN_NEW_TOKENS, sidecar=None, temperature=0.0, full_kv=full_kv)
            gens_by_prompt[pi][lbl] = tok.decode(out_ids[p_ids.shape[0]:].tolist())
        logger.log(f"  [idle-gpu] {lbl}: {decode_latency_ms_per_tok[m_name]:.3f} ms/token", to_stdout=True)

    # P3, P4, P5 (Intact) & P5 (50% Lesioned at t=48)
    for m_name in ("P3_Window32_GRU_Sidecar_Ctrl", "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5_Window32_TNN_VII_Liquid_Sidecar"):
        lbl = SHORT[m_name]
        sc = build_exp35_sidecar(m_name, target=PARAM_TARGET, sigma_0=EXP35_FIXED_SIGMA0).to(DEV)
        sd_path = tmp_seed42_path_for(m_name)
        assert sd_path.exists(), f"Missing seed=42 weights: {sd_path}"
        sc.load_state_dict({k: v.to(DEV) for k, v in torch.load(sd_path, map_location="cpu", weights_only=True).items()})
        sc.eval()
        if hasattr(sc, "set_epoch"):
            sc.set_epoch(EXP35_EPOCHS, EXP35_EPOCHS)

        decode_latency_ms_per_tok[m_name] = _measure_decode_ms_per_tok(
            lambda _sc=sc: bb.generate_win32_kv(prompt_tensors[0], GEN_NEW_TOKENS, sidecar=_sc, temperature=0.0, full_kv=False)
        )
        for pi, p_ids in enumerate(prompt_tensors):
            out_ids = bb.generate_win32_kv(p_ids, GEN_NEW_TOKENS, sidecar=sc, temperature=0.0, full_kv=False)
            gens_by_prompt[pi][f"{lbl}_Intact" if lbl == "P5" else lbl] = tok.decode(out_ids[p_ids.shape[0]:].tolist())
            if lbl == "P5":
                out_les = _generate_sidecar_lesioned_win32(
                    bb, sc, p_ids, GEN_NEW_TOKENS, lesion_frac=0.50, lesion_step=LESION_STEP, lesion_seed=999
                )
                gens_by_prompt[pi]["P5_Lesion50"] = tok.decode(out_les[p_ids.shape[0]:].tolist())
        logger.log(f"  [idle-gpu] {lbl}: {decode_latency_ms_per_tok[m_name]:.3f} ms/token", to_stdout=True)
        del sc
        free_cuda()

    del bb
    free_cuda()

    # P2 LoRA live KV-truncated generation
    p2 = build_exp35_model("P2_Window32_IsoParam_LoRA", target=PARAM_TARGET, device=DEV).eval()
    sd_p2 = torch.load(tmp_seed42_path_for("P2_Window32_IsoParam_LoRA"), map_location="cpu", weights_only=True)
    with torch.no_grad():
        for n, p in p2.named_parameters():
            if n in sd_p2:
                p.copy_(sd_p2[n].to(DEV))
    bb_p2 = GPT2WindowBackbone(gpt2_model=p2.gpt2, window=WINDOW_SIZE, device=DEV).eval()
    decode_latency_ms_per_tok["P2_Window32_IsoParam_LoRA"] = _measure_decode_ms_per_tok(
        lambda: bb_p2.generate_win32_kv(prompt_tensors[0], GEN_NEW_TOKENS, sidecar=None, temperature=0.0, full_kv=False)
    )
    for pi, p_ids in enumerate(prompt_tensors):
        out_ids = bb_p2.generate_win32_kv(p_ids, GEN_NEW_TOKENS, sidecar=None, temperature=0.0, full_kv=False)
        gens_by_prompt[pi]["P2"] = tok.decode(out_ids[p_ids.shape[0]:].tolist())
    logger.log(
        f"  [idle-gpu] P2: {decode_latency_ms_per_tok['P2_Window32_IsoParam_LoRA']:.3f} ms/token",
        to_stdout=True,
    )
    del bb_p2, p2
    free_cuda()

    generation_examples = []
    for meta, g_dict in zip(prompts_meta, gens_by_prompt):
        rec = dict(meta)
        rec["continuations"] = g_dict
        generation_examples.append(rec)

    return {
        "decode_latency_ms_per_tok": decode_latency_ms_per_tok,
        "generation_examples": generation_examples,
    }


def cleanup_tmp_files(logger: Optional[MarathonLogger] = None) -> int:
    removed = 0
    for p in sorted(RESULTS.glob("_tmp_*.pt")):
        try:
            p.unlink()
            removed += 1
        except OSError:
            pass
    if logger is not None:
        logger.log(f"[cleanup] Removed {removed} temporary _tmp_*.pt files", to_stdout=True)
    return removed


# ------------------------------------------------------------------ Aggregation & Statistical Suite
def aggregate(
    logger: Optional[MarathonLogger] = None,
    idle_gpu: Optional[Dict[str, Any]] = None,
    vram_probes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(LOG_PATH)

    if idle_gpu is None:
        prev = RESULTS / "exp35_pretrained_gpt2_liquid_sidecar.json"
        if prev.exists():
            try:
                with open(prev, "r", encoding="utf-8") as f:
                    old = json.load(f)
                if "generation_examples" in old and "decode_latency_ms_per_tok" in old:
                    idle_gpu = {
                        "decode_latency_ms_per_tok": old["decode_latency_ms_per_tok"],
                        "generation_examples": old["generation_examples"],
                    }
            except Exception:
                idle_gpu = None
    if idle_gpu is None:
        idle_gpu = run_idle_gpu_live_generation_pass(log)

    raw: Dict[str, Dict[str, Any]] = {}
    for m_name in EXP35_MODELS:
        p = ckpt_path_for(m_name)
        if not p.exists():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        with open(p, "r", encoding="utf-8") as f:
            st = json.load(f)
        assert len(st.get("seeds", [])) >= len(EXP35_TEST_SEEDS), f"Incomplete seeds in {p}"
        raw[m_name] = st

    trained_models = [
        "P2_Window32_IsoParam_LoRA",
        "P3_Window32_GRU_Sidecar_Ctrl",
        "P4_Window32_0D_MultiTap_Sidecar_Ctrl",
        "P5_Window32_TNN_VII_Liquid_Sidecar",
    ]
    base_metrics = (
        "ce_all", "narrative_ppl", "prose_ppl", "post_ppl",
        "latest_acc", "overwrite_acc", "retained_acc", "stale_echo_rate",
    )
    lesion_metrics = (
        "lesion30_narrative_ppl", "lesion30_post_ppl", "lesion30_prose_ppl", "lesion30_latest_acc",
        "lesion50_narrative_ppl", "lesion50_post_ppl", "lesion50_prose_ppl", "lesion50_latest_acc",
    )

    per_seed: Dict[str, Dict[str, List[float]]] = {}
    desc: Dict[str, Dict[str, Dict[str, float]]] = {}
    lag_curves_desc: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    hparams: Dict[str, Any] = {}
    seed_set = set(EXP35_TEST_SEEDS)

    for m_name in EXP35_MODELS:
        st = raw[m_name]
        seeds_sorted = sorted(
            [r for r in st["seeds"] if int(r["seed"]) in seed_set],
            key=lambda r: int(r["seed"]),
        )[:len(EXP35_TEST_SEEDS)]

        mkeys = base_metrics + (lesion_metrics if m_name in trained_models else ())
        per_seed[m_name] = {mk: [float(r[mk]) for r in seeds_sorted] for mk in mkeys}
        desc[m_name] = {mk: describe_10seed(per_seed[m_name][mk]) for mk in mkeys}

        lag_d: Dict[str, Dict[str, Dict[str, float]]] = {}
        for lag in LAG_GRID:
            lk = str(lag)
            accs = [float(r["lag_curve"][lk]["latest_acc"]) for r in seeds_sorted]
            ppls = [float(r["lag_curve"][lk]["narrative_ppl"]) for r in seeds_sorted]
            lag_d[lk] = {"latest_acc": describe_10seed(accs), "narrative_ppl": describe_10seed(ppls)}
        lag_curves_desc[m_name] = lag_d

        hparams[m_name] = {
            "params": int(st["meta"]["params"]),
            "best_lr": float(st["best_lr"]),
            "best_sigma0": float(st["best_sigma0"]),
            "best_val_ce": float(st["best_obj"]),
        }

    # P5 3-stage decomposition & 4-bit quantization summaries
    p5_seeds = sorted(
        [r for r in raw["P5_Window32_TNN_VII_Liquid_Sidecar"]["seeds"] if int(r["seed"]) in seed_set],
        key=lambda r: int(r["seed"]),
    )[:len(EXP35_TEST_SEEDS)]
    stage_names = ("Stage1_MaskOnly_FrozenCrystal", "Stage2_DetSpinorMotion_NoChaos", "Stage3_Full_SNNGenesis_Chaos")
    p5_stage_per_seed: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    p5_stage_desc: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for sn in stage_names:
        p5_stage_per_seed[sn] = {}
        p5_stage_desc[sn] = {}
        for lk in ("L30", "L50"):
            p5_stage_per_seed[sn][lk] = {
                mk: [float(r["p5_stage_decomp"][sn][lk][mk]) for r in p5_seeds]
                for mk in ("narrative_ppl", "post_ppl", "latest_acc")
            }
            p5_stage_desc[sn][lk] = {
                mk: describe_10seed(p5_stage_per_seed[sn][lk][mk])
                for mk in ("narrative_ppl", "post_ppl", "latest_acc")
            }

    q_names = ("P5_FP32", "P5_4Bit_NoDither", "P5_4Bit_GaussianSR", "P5_4Bit_ChaosSR")
    p5_quant_per_seed: Dict[str, Dict[str, List[float]]] = {}
    p5_quant_desc: Dict[str, Dict[str, Dict[str, float]]] = {}
    for qn in q_names:
        p5_quant_per_seed[qn] = {
            mk: [float(r["p5_quant_4bit"][qn][mk]) for r in p5_seeds]
            for mk in ("narrative_ppl", "prose_ppl", "latest_acc", "overwrite_acc")
        }
        p5_quant_desc[qn] = {
            mk: describe_10seed(p5_quant_per_seed[qn][mk])
            for mk in ("narrative_ppl", "prose_ppl", "latest_acc", "overwrite_acc")
        }

    # Statistical contrasts (Holm-adjusted paired t, Wilcoxon, Cohen's dz, TOST, Pitman-Morgan)
    tests: Dict[str, Dict[str, Any]] = {}
    intact_specs = (
        ("ce_all", 0.02, CONTRASTS_ALL),
        ("narrative_ppl", 0.50, CONTRASTS_ALL),
        ("prose_ppl", 0.50, CONTRASTS_ALL),
        ("latest_acc", 1.0, CONTRASTS_ALL),
        ("overwrite_acc", 1.0, CONTRASTS_ALL),
        ("stale_echo_rate", 1.0, CONTRASTS_ALL),
        ("lesion30_narrative_ppl", 0.50, CONTRASTS_TRAINED),
        ("lesion30_latest_acc", 1.0, CONTRASTS_TRAINED),
        ("lesion50_narrative_ppl", 0.50, CONTRASTS_TRAINED),
        ("lesion50_latest_acc", 1.0, CONTRASTS_TRAINED),
    )
    for mk, margin, c_list in intact_specs:
        fam: Dict[str, Any] = {}
        for a, b, label in c_list:
            tr = paired_test_v7(per_seed[a][mk], per_seed[b][mk], tost_margin=margin)
            tr["label"] = label
            tr["a"] = a
            tr["b"] = b
            fam[f"{a}__vs__{b}"] = tr
        add_holm(fam, key="p_t", out_key="p_holm")
        add_holm(fam, key="p_pm", out_key="p_pm_holm")
        tests[mk] = fam

    # P5 4-bit dithering paired tests & 3-stage decomposition paired tests
    quant_tests: Dict[str, Any] = {}
    for q_a, q_b, lbl in (
        ("P5_4Bit_ChaosSR", "P5_4Bit_NoDither", "ChaosSR vs NoDither"),
        ("P5_4Bit_ChaosSR", "P5_4Bit_GaussianSR", "ChaosSR vs GaussianSR"),
        ("P5_4Bit_ChaosSR", "P5_FP32", "ChaosSR vs FP32"),
    ):
        for mk, margin in (("narrative_ppl", 0.50), ("latest_acc", 1.0)):
            tr = paired_test_v7(p5_quant_per_seed[q_a][mk], p5_quant_per_seed[q_b][mk], tost_margin=margin)
            tr["label"] = f"{lbl} ({mk})"
            quant_tests[f"{q_a}__vs__{q_b}__{mk}"] = tr
    add_holm(quant_tests, key="p_t", out_key="p_holm")

    stage_tests: Dict[str, Any] = {}
    for s_a, s_b, lbl in (
        ("Stage3_Full_SNNGenesis_Chaos", "Stage1_MaskOnly_FrozenCrystal", "Stage3 vs Stage1"),
        ("Stage3_Full_SNNGenesis_Chaos", "Stage2_DetSpinorMotion_NoChaos", "Stage3 vs Stage2"),
        ("Stage2_DetSpinorMotion_NoChaos", "Stage1_MaskOnly_FrozenCrystal", "Stage2 vs Stage1"),
    ):
        for lk in ("L30", "L50"):
            for mk, margin in (("narrative_ppl", 0.50), ("latest_acc", 1.0)):
                tr = paired_test_v7(p5_stage_per_seed[s_a][lk][mk], p5_stage_per_seed[s_b][lk][mk], tost_margin=margin)
                tr["label"] = f"{lbl} ({lk} {mk})"
                stage_tests[f"{s_a}__vs__{s_b}__{lk}__{mk}"] = tr
    add_holm(stage_tests, key="p_t", out_key="p_holm")

    summary = {
        "experiment": "exp35_pretrained_gpt2_liquid_sidecar",
        "protocol_tag": PROTOCOL_TAG,
        "param_target": PARAM_TARGET,
        "window_size": WINDOW_SIZE,
        "seq_len": SEQ_LEN,
        "epochs": EXP35_EPOCHS,
        "val_every": EXP35_VAL_EVERY,
        "episodes_per_epoch": 576,
        "lora_batch_size": LORA_BATCH_SIZE,
        "lora_max_steps": LORA_MAX_STEPS,
        "sidecar_batch_size": SIDECAR_BATCH_SIZE,
        "sidecar_max_steps": SIDECAR_MAX_STEPS,
        "fixed_sigma0": EXP35_FIXED_SIGMA0,
        "lr_grid_lora": list(LR_GRID_LORA),
        "lr_grid_sidecar": list(LR_GRID_SIDECAR),
        "val_seeds": list(EXP35_VAL_SEEDS),
        "test_seeds": list(EXP35_TEST_SEEDS),
        "n_test_seeds": len(EXP35_TEST_SEEDS),
        "lag_grid": list(LAG_GRID),
        "lesion_step": LESION_STEP,
        "lesion_fracs": list(LESION_FRACS),
        "models": list(EXP35_MODELS),
        "vram_probes": vram_probes,
        "hparams": hparams,
        "per_seed": per_seed,
        "desc": desc,
        "lag_curves": lag_curves_desc,
        "p5_stage_decomp": p5_stage_desc,
        "p5_quant_4bit": p5_quant_desc,
        "tests": tests,
        "quant_tests": quant_tests,
        "stage_tests": stage_tests,
        "decode_latency_ms_per_tok": idle_gpu["decode_latency_ms_per_tok"],
        "generation_examples": idle_gpu["generation_examples"],
    }
    atomic_write_json(RESULTS / "exp35_pretrained_gpt2_liquid_sidecar.json", summary)
    log.log("Saved results/exp35_pretrained_gpt2_liquid_sidecar.json", to_stdout=True)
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
        "font.size": 8.6,
        "axes.titlesize": 9.5,
        "axes.labelsize": 8.6,
    })

    fig = plt.figure(figsize=(21.8, 13.0))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.38)
    models = list(EXP35_MODELS)
    xm = np.arange(len(models))
    short_ticks = [SHORT[m] for m in models]
    bar_cols = [COLS[SHORT[m]] for m in models]
    d = summary["desc"]

    # (a) Cross-Window Narrative PPL & Continuous Prose PPL (P0..P5, 5 seeds)
    ax_a = fig.add_subplot(gs[0, 0])
    w2 = 0.36
    nar_m = [float(d[m]["narrative_ppl"]["mean"]) for m in models]
    nar_s = [float(d[m]["narrative_ppl"]["sd"]) for m in models]
    prs_m = [float(d[m]["prose_ppl"]["mean"]) for m in models]
    prs_s = [float(d[m]["prose_ppl"]["sd"]) for m in models]

    ba1 = ax_a.bar(xm - w2 / 2, nar_m, w2, yerr=nar_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.92, label="Overall Narrative PPL")
    ba2 = ax_a.bar(xm + w2 / 2, prs_m, w2, yerr=prs_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.52, hatch="//", label="Continuous Prose PPL")
    a_texts = []
    for bi in range(len(models)):
        val_txt = f"{nar_m[bi]:.2f}" if nar_m[bi] < 20.0 else f"{nar_m[bi]:.0f}"
        a_texts.append(
            ax_a.text(
                ba1[bi].get_x() + w2 / 2, nar_m[bi] * 1.12, val_txt,
                ha="center", va="bottom", fontsize=6.8, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.04", fc="white", ec="none", alpha=0.80),
            )
        )
    ax_a.set_yscale("log")
    ax_a.set_ylim(0.8, max(nar_m) * 4.2)
    ax_a.set_xticks(xm)
    ax_a.set_xticklabels(short_ticks, fontweight="bold")
    ax_a.set_ylabel("Perplexity (log scale, lower is better)")
    ax_a.set_title("(a) Cross-Window Narrative & Filler-Prose PPL (5 Seeds)", fontweight="bold")
    ax_a.legend(loc="upper right", fontsize=7.0, framealpha=0.94)
    ax_a.grid(axis="y", which="both", ls="--", alpha=0.33)
    adjust_text(a_texts, ax=ax_a, only_move={"points": "y", "text": "y"}, expand=(1.05, 1.15))

    # (b) Out-of-Window (Delta t > 32) Latest-Fact Acc, Overwrite Acc & Stale-Fact Echo Rate (%)
    ax_b = fig.add_subplot(gs[0, 1])
    w3 = 0.26
    la_m = [float(d[m]["latest_acc"]["mean"]) for m in models]
    la_s = [float(d[m]["latest_acc"]["sd"]) for m in models]
    ov_m = [float(d[m]["overwrite_acc"]["mean"]) for m in models]
    ov_s = [float(d[m]["overwrite_acc"]["sd"]) for m in models]
    se_m = [float(d[m]["stale_echo_rate"]["mean"]) for m in models]
    se_s = [float(d[m]["stale_echo_rate"]["sd"]) for m in models]

    bb1 = ax_b.bar(xm - w3, la_m, w3, yerr=la_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.92, label="OOW Latest Acc (%)")
    ax_b.bar(xm, ov_m, w3, yerr=ov_s, capsize=2.0, color=bar_cols, edgecolor="k", alpha=0.52, hatch="//", label="Overwrite Acc (%)")
    bb3 = ax_b.bar(xm + w3, se_m, w3, yerr=se_s, capsize=2.0, color="#E67E22", edgecolor="k", hatch="xx", alpha=0.82, label="Stale Echo Rate (%)")
    for bi in range(len(models)):
        ax_b.text(bb1[bi].get_x() + w3 / 2, la_m[bi] + la_s[bi] + 1.0, f"{la_m[bi]:.1f}", ha="center", va="bottom", fontsize=6.4, fontweight="bold")
        ax_b.text(bb3[bi].get_x() + w3 / 2, se_m[bi] + se_s[bi] + 1.0, f"{se_m[bi]:.1f}", ha="center", va="bottom", fontsize=6.1, color="#A04000")
    top_b = max(max(a + b for a, b in zip(la_m, la_s)), max(a + b for a, b in zip(se_m, se_s)), 20.0)
    ax_b.set_ylim(0.0, min(115.0, max(30.0, top_b * 1.28)))
    ax_b.set_xticks(xm)
    ax_b.set_xticklabels(short_ticks, fontweight="bold")
    ax_b.set_ylabel("Accuracy / Stale Echo Rate (%)")
    ax_b.set_title("(b) Out-of-Window (Lag > 32) Fact Acc & Stale Echo", fontweight="bold")
    ax_b.legend(loc="upper right", fontsize=6.9, framealpha=0.94)
    ax_b.grid(axis="y", ls="--", alpha=0.35)

    # (c) Lag-Distance Memory Retention Curve across Delta t = 16 -> 128 BPE tokens
    ax_c = fig.add_subplot(gs[0, 2])
    tx = np.arange(len(LAG_GRID))
    lag_c = summary["lag_curves"]
    c_texts = []
    px_c, py_c = [], []
    for m in models:
        col = COLS[SHORT[m]]
        ys = [float(lag_c[m][str(lag)]["latest_acc"]["mean"]) for lag in LAG_GRID]
        es = [float(lag_c[m][str(lag)]["latest_acc"]["sd"]) for lag in LAG_GRID]
        ls = "--" if m in ("P0_FullKV_GPT2_Ceiling", "P1_Window32_Frozen_GPT2") else "-"
        mk = "s" if m == "P5_Window32_TNN_VII_Liquid_Sidecar" else "o"
        ax_c.errorbar(tx, ys, yerr=es, capsize=2.2, marker=mk, ls=ls, lw=1.8, ms=4.5, color=col, label=SHORT[m])
        px_c.append(tx[-1])
        py_c.append(ys[-1])
        c_texts.append(
            ax_c.text(
                tx[-1], ys[-1], f"{SHORT[m]}: {ys[-1]:.1f}%",
                fontsize=6.5, color=col, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.84),
            )
        )
    ax_c.axvline(1.0, color="#7F8C8D", ls=":", lw=1.2)
    ax_c.axvspan(1.0, len(LAG_GRID) - 0.3, color="#F2F3F4", alpha=0.55, zorder=0)
    ax_c.set_xlim(-0.2, len(LAG_GRID) - 0.1)
    top_c = max(float(lag_c[m][str(lag)]["latest_acc"]["mean"]) + float(lag_c[m][str(lag)]["latest_acc"]["sd"]) for m in models for lag in LAG_GRID)
    ax_c.set_ylim(-2.0, min(108.0, max(30.0, top_c * 1.28)))
    ax_c.set_xticks(tx)
    ax_c.set_xticklabels([f"{l}" for l in LAG_GRID], fontweight="bold")
    ax_c.set_xlabel("Fact-to-Query Distance Delta t (GPT-2 BPE tokens; W=32 marked)")
    ax_c.set_ylabel("Cloze Fact Next-Token Accuracy (%)")
    ax_c.set_title("(c) Lag-Stratified Memory Retention (Delta t = 16 -> 128)", fontweight="bold")
    ax_c.grid(True, ls="--", alpha=0.33)
    adjust_text(
        c_texts, x=px_c, y=py_c, ax=ax_c, expand=(1.15, 1.25), force_text=(0.55, 0.55),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.5, alpha=0.75),
    )

    # (d) Zero-Retraining 30% & 50% Survival + P5 Same-Checkpoint 3-Stage Decomposition
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.32)
    ax_d1 = fig.add_subplot(gs_d[0, 0])
    ax_d2 = fig.add_subplot(gs_d[1, 0])

    tr_models = [
        "P2_Window32_IsoParam_LoRA",
        "P3_Window32_GRU_Sidecar_Ctrl",
        "P4_Window32_0D_MultiTap_Sidecar_Ctrl",
        "P5_Window32_TNN_VII_Liquid_Sidecar",
    ]
    xt = np.arange(len(tr_models))
    tr_cols = [COLS[SHORT[m]] for m in tr_models]
    p_int = [float(d[m]["narrative_ppl"]["mean"]) for m in tr_models]
    p_l30 = [float(d[m]["lesion30_narrative_ppl"]["mean"]) for m in tr_models]
    p_l30s = [float(d[m]["lesion30_narrative_ppl"]["sd"]) for m in tr_models]
    p_l50 = [float(d[m]["lesion50_narrative_ppl"]["mean"]) for m in tr_models]
    p_l50s = [float(d[m]["lesion50_narrative_ppl"]["sd"]) for m in tr_models]

    ax_d1.bar(xt - w3, p_int, w3, color=tr_cols, edgecolor="k", alpha=0.42, label="Intact PPL")
    ax_d1.bar(xt, p_l30, w3, yerr=p_l30s, capsize=1.8, color=tr_cols, edgecolor="k", hatch="//", alpha=0.78, label="30% Lesion PPL")
    bd3 = ax_d1.bar(xt + w3, p_l50, w3, yerr=p_l50s, capsize=1.8, color=tr_cols, edgecolor="k", hatch="xx", alpha=0.95, label="50% Lesion PPL")
    for bi in range(len(tr_models)):
        ax_d1.text(bd3[bi].get_x() + w3 / 2, p_l50[bi] + p_l50s[bi] + 0.05, f"{p_l50[bi]:.2f}", ha="center", va="bottom", fontsize=6.2, fontweight="bold")
    ax_d1.set_xticks(xt)
    ax_d1.set_xticklabels([SHORT[m] for m in tr_models], fontweight="bold")
    ax_d1.set_ylabel("Narrative PPL")
    ax_d1.set_ylim(0.0, max(a + b for a, b in zip(p_l50, p_l50s)) * 1.28)
    ax_d1.set_title("(d) Mid-Stream (t=48) 30%/50% Lesion & P5 3-Stage Decomp", fontweight="bold")
    ax_d1.legend(loc="upper right", fontsize=6.5, ncol=3, framealpha=0.93)
    ax_d1.grid(axis="y", ls="--", alpha=0.32)

    st_keys = ("Stage1_MaskOnly_FrozenCrystal", "Stage2_DetSpinorMotion_NoChaos", "Stage3_Full_SNNGenesis_Chaos")
    st_lbls = ["Stg1 FrozenCrystal", "Stg2 DetMotion", "Stg3 FullChaos"]
    xs = np.arange(len(st_keys))
    sd_dec = summary["p5_stage_decomp"]
    s30_m = [float(sd_dec[s]["L30"]["narrative_ppl"]["mean"]) for s in st_keys]
    s30_s = [float(sd_dec[s]["L30"]["narrative_ppl"]["sd"]) for s in st_keys]
    s50_m = [float(sd_dec[s]["L50"]["narrative_ppl"]["mean"]) for s in st_keys]
    s50_s = [float(sd_dec[s]["L50"]["narrative_ppl"]["sd"]) for s in st_keys]
    bs1 = ax_d2.bar(xs - w2 / 2, s30_m, w2, yerr=s30_s, capsize=2.0, color="#E74C3C", edgecolor="k", alpha=0.65, label="P5 L30 PPL")
    bs2 = ax_d2.bar(xs + w2 / 2, s50_m, w2, yerr=s50_s, capsize=2.0, color="#922B21", edgecolor="k", hatch="//", alpha=0.92, label="P5 L50 PPL")
    for bi in range(len(st_keys)):
        ax_d2.text(bs1[bi].get_x() + w2 / 2, s30_m[bi] + s30_s[bi] + 0.03, f"{s30_m[bi]:.2f}", ha="center", va="bottom", fontsize=6.3)
        ax_d2.text(bs2[bi].get_x() + w2 / 2, s50_m[bi] + s50_s[bi] + 0.03, f"{s50_m[bi]:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold")
    ax_d2.set_xticks(xs)
    ax_d2.set_xticklabels(st_lbls, fontweight="bold", fontsize=7.6)
    ax_d2.set_ylabel("P5 Stage PPL")
    ax_d2.set_ylim(0.0, max(a + b for a, b in zip(s50_m, s50_s)) * 1.48)
    ax_d2.legend(loc="upper left", ncol=2, fontsize=6.6, framealpha=0.93)
    ax_d2.grid(axis="y", ls="--", alpha=0.32)

    # (e) P5 FP32 vs 4-Bit Quantized Delay Sidecar (NoDither, GaussianSR, SNN-Chaos SR)
    ax_e = fig.add_subplot(gs[1, 1])
    q_keys = ("P5_FP32", "P5_4Bit_NoDither", "P5_4Bit_GaussianSR", "P5_4Bit_ChaosSR")
    q_lbls = ["P5 FP32", "4-Bit\nNoDither", "4-Bit\nGaussianSR", "4-Bit\nChaosSR"]
    q_cols = ["#2C3E50", "#7F8C8D", "#2980B9", "#C0392B"]
    xq = np.arange(len(q_keys))
    qd = summary["p5_quant_4bit"]
    qp_m = [float(qd[q]["narrative_ppl"]["mean"]) for q in q_keys]
    qp_med = [float(qd[q]["narrative_ppl"]["median"]) for q in q_keys]
    qr_m = [float(qd[q]["prose_ppl"]["mean"]) for q in q_keys]
    qr_med = [float(qd[q]["prose_ppl"]["median"]) for q in q_keys]

    be1 = ax_e.bar(xq - w2 / 2, qp_m, w2, color=q_cols, edgecolor="k", alpha=0.92, label="Mean Narrative PPL")
    be2 = ax_e.bar(xq + w2 / 2, qr_m, w2, color=q_cols, edgecolor="k", alpha=0.50, hatch="//", label="Mean Prose PPL")
    ax_e.scatter(xq - w2 / 2, qp_med, marker="D", s=34, color="#F1C40F", edgecolor="k", zorder=5, label="Median (5 Seeds)")
    ax_e.scatter(xq + w2 / 2, qr_med, marker="D", s=30, color="#F1C40F", edgecolor="k", zorder=5)
    e_texts = []
    for bi in range(len(q_keys)):
        s1 = f"{qp_m[bi]:.2f}" if qp_m[bi] < 20.0 else f"{qp_m[bi]:.0f}"
        s2 = f"{qr_m[bi]:.2f}" if qr_m[bi] < 20.0 else f"{qr_m[bi]:.0f}"
        ax_e.text(
            be1[bi].get_x() + w2 / 2, qp_m[bi] * 1.15, s1,
            ha="center", va="bottom", fontsize=6.6, fontweight="bold",
        )
        ax_e.text(
            be2[bi].get_x() + w2 / 2, qr_m[bi] * 1.15, s2,
            ha="center", va="bottom", fontsize=6.2,
        )
        if bi > 0:
            ax_e.text(
                xq[bi] - w2 / 2, qp_med[bi] * 1.55, f"med {qp_med[bi]:.2f}",
                ha="center", va="bottom", fontsize=6.0, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.88),
                zorder=6,
            )
    ax_e.set_yscale("log")
    ax_e.set_xticks(xq)
    ax_e.set_xticklabels(q_lbls, fontweight="bold")
    ax_e.set_ylabel("Perplexity (log scale, lower is better)")
    ax_e.set_ylim(0.8, max(max(qp_m), max(qr_m)) * 6.5)
    ax_e.set_title("(e) P5 FP32 vs 4-Bit Quantized Delay Dithering (5 Seeds)", fontweight="bold")
    ax_e.legend(loc="upper left", fontsize=6.8, framealpha=0.94)
    ax_e.grid(axis="y", which="both", ls="--", alpha=0.33)

    # (f) Paired Holm-adjusted Cohen's d_z Forest Plot (P5 vs P2/P3/P4, Intact & L30/L50)
    ax_f = fig.add_subplot(gs[1, 2])
    tests = summary["tests"]
    yf = np.arange(len(CONTRASTS_TRAINED))
    offsets = [-0.24, -0.08, 0.08, 0.24]
    specs = [
        ("Intact PPL Reduction", tests["narrative_ppl"], -1.0, "#2980B9", "o"),
        ("L30 PPL Reduction", tests["lesion30_narrative_ppl"], -1.0, "#1B4F72", "s"),
        ("L50 PPL Reduction", tests["lesion50_narrative_ppl"], -1.0, "#8E44AD", "^"),
        ("Intact OOW Acc Gain", tests["latest_acc"], +1.0, "#C0392B", "D"),
    ]
    f_texts = []
    all_x = [-1.0, 1.0]
    for (lbl, fam_dict, sign_mul, col, mk_sym), off in zip(specs, offsets):
        xs_pt, ys_pt = [], []
        for idx_c, (a, b, _) in enumerate(CONTRASTS_TRAINED):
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
    ax_f.set_yticklabels([c[2] for c in CONTRASTS_TRAINED], fontsize=7.6, fontweight="bold")
    ax_f.invert_yaxis()
    ax_f.set_ylim(len(CONTRASTS_TRAINED) - 0.35, -0.60)
    x_pad = max(1.5, (max(all_x) - min(all_x)) * 0.20)
    ax_f.set_xlim(min(all_x) - x_pad, max(all_x) + x_pad)
    ax_f.set_xlabel("Directional Paired Cohen's d_z (+ favors P5, Holm *)")
    ax_f.set_title("(f) Paired Holm-Adjusted Cohen's d_z Forest (5 Seeds)", fontweight="bold")
    ax_f.legend(loc="upper right", fontsize=6.4, framealpha=0.93)
    ax_f.grid(axis="x", ls="--", alpha=0.33)
    adjust_text(
        f_texts, ax=ax_f, expand=(1.12, 1.22), force_text=(0.45, 0.55),
        arrowprops=dict(arrowstyle="-", color="#95A5A6", lw=0.45, alpha=0.7),
    )

    fig.suptitle(
        "Exp 35 (TNN-LLM): Frozen GPT-2 (124M, W=32) + 64K TNN-VII Liquid Sidecar (5 Seeds, 18 Epochs)",
        fontsize=12.2, fontweight="bold", y=0.985,
    )
    out_png = FIGS / "exp35_pretrained_gpt2_tnn_sidecar.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    print("\n==================== EXP 35 GPT-2 124M + 64K SIDECAR (5 SEEDS, 18 EPOCHS) ====================")
    d = summary["desc"]
    lat = summary["decode_latency_ms_per_tok"]
    for m_name in EXP35_MODELS:
        hp = summary["hparams"][m_name]
        nppl = d[m_name]["narrative_ppl"]
        pppl = d[m_name]["prose_ppl"]
        la = d[m_name]["latest_acc"]
        se = d[m_name]["stale_echo_rate"]
        extra = ""
        if "lesion30_narrative_ppl" in d[m_name]:
            l30 = d[m_name]["lesion30_narrative_ppl"]
            l50 = d[m_name]["lesion50_narrative_ppl"]
            extra = f" | L30_PPL={l30['mean']:.2f} L50_PPL={l50['mean']:.2f}"
        print(
            f"  {SHORT[m_name]} p={hp['params']} lr*={hp['best_lr']:.0e} lat={lat.get(m_name, 0.0):.2f}ms/tok "
            f"| PPL={nppl['mean']:.2f}+/-{nppl['sd']:.2f} ProsePPL={pppl['mean']:.2f} "
            f"| OOW_Acc={la['mean']:.2f}+/-{la['sd']:.2f}% Stale={se['mean']:.2f}%{extra}"
        )

    for mk in ("ce_all", "narrative_ppl", "latest_acc", "lesion30_narrative_ppl", "lesion50_narrative_ppl"):
        print(f"  Contrasts ({mk}):")
        for _, tr in summary["tests"][mk].items():
            print(
                f"    {tr['label']:28s}: diff={tr['mean_diff']:+.4f} p_t={tr['p_t']:.4f} "
                f"p_holm={tr['p_holm']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f}"
            )

    print("  P5 4-Bit Quantization:")
    for qn, qd in summary["p5_quant_4bit"].items():
        print(f"    {qn:20s}: PPL={qd['narrative_ppl']['mean']:.3f}+/-{qd['narrative_ppl']['sd']:.3f} Acc={qd['latest_acc']['mean']:.2f}%")


# ------------------------------------------------------------------ Smoke Test
def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP35 SMOKE TEST START (budgets + cache round-trip + 2-ep P2/P5 + lesion/quant + live gen + cleanup)", to_stdout=True)

    # 1. Verify param budgets (64,000 +/- 1.0%)
    for m_name in ("P3_Window32_GRU_Sidecar_Ctrl", "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5_Window32_TNN_VII_Liquid_Sidecar"):
        sc = build_exp35_sidecar(m_name, target=PARAM_TARGET)
        n = count_params(sc)
        assert abs(n - PARAM_TARGET) / float(PARAM_TARGET) <= 0.01, f"Budget error {m_name}: {n}"
        logger.log(f"  [smoke] {SHORT[m_name]} sidecar params={n} (within +/-1.0%)", to_stdout=True)
        del sc
    p2_tmp = build_exp35_model("P2_Window32_IsoParam_LoRA", target=PARAM_TARGET, device=torch.device("cpu"))
    n_p2 = count_params(p2_tmp)
    assert abs(n_p2 - PARAM_TARGET) / float(PARAM_TARGET) <= 0.01, f"Budget error P2: {n_p2}"
    logger.log(f"  [smoke] P2 LoRA params={n_p2} (within +/-1.0%)", to_stdout=True)
    del p2_tmp
    free_cuda()

    # 2. Step 0 cache + P0/P1 baselines
    build_cache_and_zero_train_baselines(logger, force=True)
    assert CACHE_PATH.exists()
    pr_side = _probe_sidecar_vram(logger)
    pr_p2 = _probe_p2_vram(logger)
    assert pr_side["max_workers"] >= 1 and pr_p2["max_workers"] == 1

    # 3. 2-epoch, 2-step train + full eval on P5 & P2 (including L30/L50, 3-stage decomp, 4-bit dithering, seed=42 save)
    r_p5 = train_and_eval_sidecar(
        "P5_Window32_TNN_VII_Liquid_Sidecar", lr=3e-3, seed=42,
        epochs=2, val_every=2, max_steps=2, batch_size=SIDECAR_BATCH_SIZE, full_eval=True,
    )
    assert math.isfinite(r_p5["narrative_ppl"]) and "p5_stage_decomp" in r_p5 and "p5_quant_4bit" in r_p5
    logger.log(f"  [smoke] P5 2-ep OK: PPL={r_p5['narrative_ppl']:.2f} L50_PPL={r_p5['lesion50_narrative_ppl']:.2f}", to_stdout=True)

    r_p3 = train_and_eval_sidecar(
        "P3_Window32_GRU_Sidecar_Ctrl", lr=3e-3, seed=42,
        epochs=2, val_every=2, max_steps=2, batch_size=SIDECAR_BATCH_SIZE, full_eval=True,
    )
    r_p4 = train_and_eval_sidecar(
        "P4_Window32_0D_MultiTap_Sidecar_Ctrl", lr=3e-3, seed=42,
        epochs=2, val_every=2, max_steps=2, batch_size=SIDECAR_BATCH_SIZE, full_eval=True,
    )
    assert math.isfinite(r_p3["narrative_ppl"]) and math.isfinite(r_p4["narrative_ppl"])

    r_p2 = train_and_eval_p2_lora(
        lr=1e-3, seed=42, epochs=2, val_every=2, max_steps=2, batch_size=LORA_BATCH_SIZE, full_eval=True,
    )
    assert math.isfinite(r_p2["narrative_ppl"]) and math.isfinite(r_p2["lesion50_narrative_ppl"])
    logger.log(f"  [smoke] P2 2-ep OK: PPL={r_p2['narrative_ppl']:.2f} L50_PPL={r_p2['lesion50_narrative_ppl']:.2f}", to_stdout=True)

    # 4. Live generation + latency check
    ig = run_idle_gpu_live_generation_pass(logger)
    assert len(ig["generation_examples"]) == 3
    assert len(ig["decode_latency_ms_per_tok"]) == 6
    logger.log("  [smoke] Live Idle-GPU generation & latency pass OK", to_stdout=True)

    # 5. Cleanup temporary files (including smoke P0/P1 protocol reset before full run)
    cleanup_tmp_files(logger)
    for m_name in ("P0_FullKV_GPT2_Ceiling", "P1_Window32_Frozen_GPT2"):
        ckpt_path_for(m_name).unlink(missing_ok=True)
    assert len(list(RESULTS.glob("_tmp_*.pt"))) == 0
    logger.log("EXP35 SMOKE TEST PASS", to_stdout=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run smoke verification & cleanup")
    ap.add_argument("--single-job", type=str, default="", help="Run 1 condition (P2/P3/P4/P5)")
    ap.add_argument("--run", action="store_true", help="Run Step 0 cache + Step 1 parallel train + Step 2 Idle-GPU pass")
    ap.add_argument("--plot", action="store_true", help="Aggregate JSONs and generate 2x3 300-DPI figure")
    args = ap.parse_args()

    logger = MarathonLogger(LOG_PATH)
    if args.smoke:
        run_smoke(logger)
        return

    if args.single_job:
        run_single_job(args.single_job, logger=logger)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        build_cache_and_zero_train_baselines(logger, force=False)
        vram_probes = run_parallel_training(logger)
        idle_gpu = run_idle_gpu_live_generation_pass(logger)
        summary = aggregate(logger=logger, idle_gpu=idle_gpu, vram_probes=vram_probes)
        cleanup_tmp_files(logger)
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
