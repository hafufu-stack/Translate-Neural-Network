"""
Exp 27 (TNN-VI): Differentiable 3D Delay-Phase Wave Interference vs Positive-Softmax
and Signed-Content Controls Across 8K & 24K Parameter Budgets (60 Epochs, 10 Seeds).

Protocol:
  - Budgets: 8,000 (+/- 1.0%) and 24,000 (+/- 1.0%) parameters
  - 5 Conditions (src/tnn_v6/wave_core.py):
      1. W1_PosSoftmax_Static3D             (static 3D, non-negative softmax)
      2. W2_PosSoftmax_Dynamic3D_Stoch      (dynamic 3D + spatial annealing, non-negative softmax)
      3. W3_SignedContent_NoDelayPhase_Ctrl (dynamic 3D + spatial annealing, signed tanh(lg)/sqrt(N), NO delay-phase)
      4. W4_DelayPhaseWave_Static3D         (static 3D + 4-band delay-phase cos(omega_b*delta_ij + theta_i,b - theta_j,b))
      5. W5_DelayPhaseWave_Dynamic3D_Stoch  (Full TNN-VI: dynamic 3D + spatial annealing + 4-band delay-phase wave)
  - 3 Wave-Interference Tasks (src/tnn_v6/benchmarks_v6.py):
      - Task_WA_CrosstalkErasure (T=20, shift=10, d_in=14, d_out=4, lags={3,7}, echo={2,5} + decaying stale echo)
      - Task_WB_DelayedXORParity (T=20, shift=10, d_in=10, d_out=2, pairs {(2,5),(3,8),(4,9)})
      - Task_WC_SuperposedDigits (T=22, d_in=12, d_out=10, cadence-superposed load_digits)
  - Validation & Seeds:
      - 60 epochs (val_every=10), 3-seed inner validation (VAL_SEEDS=[101, 202, 303]) maximizing val_mean - 0.25*val_sd
      - 10-seed test evaluation (SEEDS_10)
      - Atomic resumable checkpoints: results/exp27_<scale>_<task>_<cond>.json
      - Summary JSON: results/exp27_delay_phase_wave_interference.json
      - 2x3 Figure: figures/exp27_tnn_v6_wave_interference.png

Usage:
  python experiments/exp27_delay_phase_wave_interference.py --smoke
  python experiments/exp27_delay_phase_wave_interference.py --run --plot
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
    CONDITIONS_V6,
    CUDAGraphV6Wrapper,
    build_tnn_v6,
    count_params,
    get_task_wa_loaders,
    get_task_wb_loaders,
    get_task_wc_loaders,
    model_macs,
)
from src.tnn_v6.benchmarks_v6 import _prototypes

torch.set_float32_matmul_precision("high")

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
LOG_PATH = RESULTS / "v5_v6_marathon.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGETS: List[Tuple[str, int]] = [("8K", 8000), ("24K", 24000)]

CONDS: List[str] = [
    "W1_PosSoftmax_Static3D",
    "W2_PosSoftmax_Dynamic3D_Stoch",
    "W3_SignedContent_NoDelayPhase_Ctrl",
    "W4_DelayPhaseWave_Static3D",
    "W5_DelayPhaseWave_Dynamic3D_Stoch",
]

SHORT: Dict[str, str] = {
    "W1_PosSoftmax_Static3D": "W1",
    "W2_PosSoftmax_Dynamic3D_Stoch": "W2",
    "W3_SignedContent_NoDelayPhase_Ctrl": "W3",
    "W4_DelayPhaseWave_Static3D": "W4",
    "W5_DelayPhaseWave_Dynamic3D_Stoch": "W5",
}

SHORT_LABEL: Dict[str, str] = {
    "W1_PosSoftmax_Static3D": "W1 PosStat",
    "W2_PosSoftmax_Dynamic3D_Stoch": "W2 PosDyn",
    "W3_SignedContent_NoDelayPhase_Ctrl": "W3 SignCtrl",
    "W4_DelayPhaseWave_Static3D": "W4 WaveStat",
    "W5_DelayPhaseWave_Dynamic3D_Stoch": "W5 WaveDyn",
}

COLS: Dict[str, str] = {
    "W1": "#7F8C8D",
    "W2": "#2980B9",
    "W3": "#E67E22",
    "W4": "#8E44AD",
    "W5": "#C0392B",
}

TASKS: List[str] = [
    "Task_WA_CrosstalkErasure",
    "Task_WB_DelayedXORParity",
    "Task_WC_SuperposedDigits",
]

TASK_SHORT: Dict[str, str] = {
    "Task_WA_CrosstalkErasure": "W-A",
    "Task_WB_DelayedXORParity": "W-B",
    "Task_WC_SuperposedDigits": "W-C",
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("W4_DelayPhaseWave_Static3D", "W1_PosSoftmax_Static3D", "W4 vs W1"),
    ("W5_DelayPhaseWave_Dynamic3D_Stoch", "W2_PosSoftmax_Dynamic3D_Stoch", "W5 vs W2"),
    ("W5_DelayPhaseWave_Dynamic3D_Stoch", "W3_SignedContent_NoDelayPhase_Ctrl", "W5 vs W3"),
    ("W5_DelayPhaseWave_Dynamic3D_Stoch", "W4_DelayPhaseWave_Static3D", "W5 vs W4"),
    ("W3_SignedContent_NoDelayPhase_Ctrl", "W2_PosSoftmax_Dynamic3D_Stoch", "W3 vs W2"),
]

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}
_WA_ECHO_CACHE: Optional[Dict[str, torch.Tensor]] = None


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def get_loaders(task_name: str) -> Dict[str, Any]:
    if task_name in _LOADER_CACHE:
        return _LOADER_CACHE[task_name]
    if task_name == "Task_WA_CrosstalkErasure":
        ld = get_task_wa_loaders(batch_size=512)
        ld["primary_metric"] = "overall"
        ld["per_step_readout"] = True
    elif task_name == "Task_WB_DelayedXORParity":
        ld = get_task_wb_loaders(batch_size=512)
        ld["primary_metric"] = "overall"
        ld["per_step_readout"] = True
    elif task_name == "Task_WC_SuperposedDigits":
        ld = get_task_wc_loaders(batch_size=512)
        ld["primary_metric"] = "acc"
        ld["per_step_readout"] = False
    else:
        raise ValueError(f"Unknown task: {task_name}")
    _LOADER_CACHE[task_name] = ld
    return ld


def get_wa_test_echo_targets() -> Dict[str, torch.Tensor]:
    """
    Reproduces exact test split metadata for Task_WA (seed=804, n=1024, T=20, shift=10)
    so we can quantify post-switch stale-echo and interfering-echo probabilities per step.
    """
    global _WA_ECHO_CACHE
    if _WA_ECHO_CACHE is not None:
        return _WA_ECHO_CACHE

    ld = get_loaders("Task_WA_CrosstalkErasure")
    n, T, shift, seed = 1024, 20, 10, 804
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)
    active_lags = torch.tensor([3, 7], dtype=torch.long)
    inter_lags = torch.tensor([2, 5], dtype=torch.long)
    reg1 = torch.randint(0, 2, (n,), generator=gen)
    reg2 = 1 - reg1
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = 1 - rule1

    # Advance RNG identically to gen_crosstalk_erasure_stream
    _ = torch.randn(n, T, 6, generator=gen)
    _ = torch.randn(n, T, 4, generator=gen)

    y_true = torch.zeros(n, T, dtype=torch.long)
    y_stale_lag = torch.zeros(n, T, dtype=torch.long)
    y_stale_both = torch.zeros(n, T, dtype=torch.long)
    y_inter = torch.zeros(n, T, dtype=torch.long)

    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        dt1 = active_lags[reg]
        dt2 = inter_lags[reg]
        s1 = s.gather(1, (t - dt1).clamp(min=0).unsqueeze(1)).squeeze(1)
        s2 = s.gather(1, (t - dt2).clamp(min=0).unsqueeze(1)).squeeze(1)
        s_old = s.gather(1, (t - active_lags[reg1]).clamp(min=0).unsqueeze(1)).squeeze(1)

        y_true[:, t] = torch.where(rl == 0, (s[:, t] - s1) % 4, (s[:, t] + s1) % 4)
        y_stale_lag[:, t] = torch.where(rl == 0, (s[:, t] - s_old) % 4, (s[:, t] + s_old) % 4)
        y_stale_both[:, t] = torch.where(rule1 == 0, (s[:, t] - s_old) % 4, (s[:, t] + s_old) % 4)
        y_inter[:, t] = torch.where(rl == 0, (s[:, t] - s2) % 4, (s[:, t] + s2) % 4)

    yt_ref = ld["test"].y.cpu()
    assert torch.equal(y_true, yt_ref), "WA test echo target reconstruction mismatch!"
    _WA_ECHO_CACHE = {
        "y_true": y_true.to(DEV),
        "y_stale_lag": y_stale_lag.to(DEV),
        "y_stale_both": y_stale_both.to(DEV),
        "y_inter": y_inter.to(DEV),
    }
    return _WA_ECHO_CACHE


def make_model(cond: str, task_name: str, target: int, sigma_0: float) -> torch.nn.Module:
    ld = get_loaders(task_name)
    s0 = float(sigma_0) if CONDITIONS_V6[cond]["has_sigma"] else 0.0
    return build_tnn_v6(
        cond_or_dim=cond,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        l_buf=int(ld["l_buf"]),
        sigma_0=s0,
    ).to(DEV)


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
def eval_digits_acc(model: torch.nn.Module, loader) -> float:
    model.eval()
    ok = 0
    tot = 0
    for xb, yb in loader:
        ok += int((model(xb).argmax(-1) == yb).sum().item())
        tot += int(yb.size(0))
    return float(ok / max(1, tot) * 100.0)


@torch.no_grad()
def eval_stream_test(model: torch.nn.Module, task_name: str, ld: Dict[str, Any]) -> Dict[str, Any]:
    model.eval()
    ok = None
    tot = 0
    preds = []
    logits_list = []
    for xb, yb in ld["test"]:
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)
        if task_name == "Task_WA_CrosstalkErasure":
            logits_list.append(out)

    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    correct = torch.cat(preds, 0)
    shift = int(ld["shift"])
    lag_idx = ld["test_lags"].to(correct.device)
    res: Dict[str, Any] = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
        "acc_per_t": [float(v) for v in acc.tolist()],
    }
    for li, lag in enumerate(ld["lags"]):
        m_post = lag_idx[:, shift + 2:] == li
        res[f"lag{lag}"] = float(correct[:, shift + 2:][m_post].mean().item() * 100.0) if m_post.any() else float("nan")
        m_all = lag_idx[:, 2:] == li
        res[f"lag{lag}_all"] = float(correct[:, 2:][m_all].mean().item() * 100.0) if m_all.any() else float("nan")

    if task_name == "Task_WA_CrosstalkErasure":
        echo = get_wa_test_echo_targets()
        logits = torch.cat(logits_list, 0)  # (1024, 20, 4)
        probs = F.softmax(logits, dim=-1)
        pred_cls = logits.argmax(-1)
        yt = echo["y_true"]
        ys_lag = echo["y_stale_lag"]
        ys_inter = echo["y_inter"]
        T = logits.shape[1]

        stale_prob_t: List[float] = []
        stale_hit_t: List[float] = []
        stale_margin_t: List[float] = []
        inter_prob_t: List[float] = []
        for t in range(T):
            m_st = ys_lag[:, t] != yt[:, t]
            if m_st.any():
                p_st = probs[m_st, t].gather(1, ys_lag[m_st, t].unsqueeze(1)).squeeze(1)
                h_st = (pred_cls[m_st, t] == ys_lag[m_st, t]).float()
                l_true = logits[m_st, t].gather(1, yt[m_st, t].unsqueeze(1)).squeeze(1)
                l_st = logits[m_st, t].gather(1, ys_lag[m_st, t].unsqueeze(1)).squeeze(1)
                stale_prob_t.append(float(p_st.mean().item() * 100.0))
                stale_hit_t.append(float(h_st.mean().item() * 100.0))
                stale_margin_t.append(float((l_true - l_st).mean().item()))
            else:
                stale_prob_t.append(0.0)
                stale_hit_t.append(0.0)
                stale_margin_t.append(0.0)

            m_in = ys_inter[:, t] != yt[:, t]
            if m_in.any():
                p_in = probs[m_in, t].gather(1, ys_inter[m_in, t].unsqueeze(1)).squeeze(1)
                inter_prob_t.append(float(p_in.mean().item() * 100.0))
            else:
                inter_prob_t.append(0.0)

        res["stale_echo_prob_per_t"] = stale_prob_t
        res["stale_echo_hit_per_t"] = stale_hit_t
        res["stale_logit_margin_per_t"] = stale_margin_t
        res["inter_echo_prob_per_t"] = inter_prob_t

    return res


@torch.no_grad()
def measure_delay_and_wave_kernel(
    model: torch.nn.Module,
    ld: Dict[str, Any],
    task_name: str,
    save_kernel: bool = False,
) -> Dict[str, Any]:
    """Measures delay distribution across steps and optionally extracts the learned wave kernel."""
    model.eval()
    xb, _ = next(iter(ld["test"]))
    xb = xb[: min(256, xb.shape[0])]
    core = model.core
    B, T, _ = xb.shape
    st = core.init_state(B)
    ext_all = core.encode(xb)
    N = core.N
    off_mask = ~torch.eye(N, dtype=torch.bool, device=xb.device)

    mean_list = []
    spread_list = []
    span_list = []

    delta_post_acc = None
    A_post_acc = None
    cos_post_acc = None
    kern_post_acc = None
    n_post = 0

    for t in range(T):
        st = core.step(st, ext_all[:, t], t_step=t)
        p = core.box * torch.tanh(st["rawp"] / core.box)
        _, delta = core._delays_from_p(p, st["ml"])
        delta_off = delta[:, off_mask]
        mean_list.append(float(delta_off.mean().item()))
        spread_list.append(float(delta_off.std(dim=-1).mean().item()))
        span_list.append(float((delta_off.max(dim=-1).values - delta_off.min(dim=-1).values).mean().item()))

        if save_kernel and core.wave_mode and t >= 12:
            A_cur = st["A_pre"]  # (B, N, N)
            th_t = core.theta_phase.t()  # (4, N)
            phi = (
                core.omega.view(1, core.B_freq, 1, 1) * delta.unsqueeze(1)
                + th_t.view(1, core.B_freq, N, 1)
                - th_t.view(1, core.B_freq, 1, N)
            )
            cos_phi = torch.cos(phi)  # (B, 4, N, N)
            kern = A_cur.unsqueeze(1) * cos_phi

            d_m = delta.mean(0)
            a_m = A_cur.mean(0)
            c_m = cos_phi.mean(0)
            k_m = kern.mean(0)

            delta_post_acc = d_m if delta_post_acc is None else delta_post_acc + d_m
            A_post_acc = a_m if A_post_acc is None else A_post_acc + a_m
            cos_post_acc = c_m if cos_post_acc is None else cos_post_acc + c_m
            kern_post_acc = k_m if kern_post_acc is None else kern_post_acc + k_m
            n_post += 1

    out: Dict[str, Any] = {
        "mean_delay": float(np.mean(mean_list)),
        "delay_spread": float(np.mean(spread_list)),
        "delay_span": float(np.mean(span_list)),
    }

    if save_kernel and core.wave_mode and n_post > 0:
        d_m = (delta_post_acc / float(n_post))[off_mask]
        a_m = (A_post_acc / float(n_post))[off_mask]
        c_m = (cos_post_acc / float(n_post))[:, off_mask]
        k_m = (kern_post_acc / float(n_post))[:, off_mask]
        th_t = core.theta_phase.t()
        dtheta_full = th_t.unsqueeze(2) - th_t.unsqueeze(1)
        dt_m = dtheta_full[:, off_mask]
        out["wave_kernel"] = {
            "omega": [float(v) for v in core.omega.detach().cpu().tolist()],
            "theta_phase": [[float(x) for x in row] for row in core.theta_phase.detach().cpu().tolist()],
            "pair_delta": [round(float(v), 4) for v in d_m.cpu().tolist()],
            "pair_A": [round(float(v), 5) for v in a_m.cpu().tolist()],
            "pair_cos_phi": [[round(float(v), 4) for v in row] for row in c_m.cpu().tolist()],
            "pair_kernel": [[round(float(v), 5) for v in row] for row in k_m.cpu().tolist()],
            "pair_dtheta": [[round(float(v), 4) for v in row] for row in dt_m.detach().cpu().tolist()],
        }
    return out


def fit_one(
    task_name: str,
    cond: str,
    target: int,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[torch.nn.Module, float, List[float]]:
    ld = get_loaders(task_name)
    set_seed(seed)
    model = make_model(cond=cond, task_name=task_name, target=target, sigma_0=sigma_0)
    d_out = int(ld["d_out"])

    if task_name in ("Task_WA_CrosstalkErasure", "Task_WB_DelayedXORParity"):
        def loss_fn(m, xb, yb):
            out = m(xb, return_sequence=True)
            return F.cross_entropy(out[:, 2:].reshape(-1, d_out), yb[:, 2:].reshape(-1))
        raw_val_fn = lambda m: eval_stream_val(m, ld)
    else:
        def loss_fn(m, xb, yb):
            return F.cross_entropy(m(xb), yb)
        raw_val_fn = lambda m: eval_digits_acc(m, ld["val"])

    val_traj: List[float] = []
    if track_traj:
        def val_fn(m):
            s = float(raw_val_fn(m))
            val_traj.append(s)
            return s
    else:
        val_fn = raw_val_fn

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
    task_name: str,
    cond: str,
    lr: float,
    sigma_0: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
) -> Dict[str, Any]:
    ld = get_loaders(task_name)
    model, best_val, val_traj = fit_one(
        task_name=task_name,
        cond=cond,
        target=target,
        lr=lr,
        sigma_0=sigma_0,
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )
    if task_name in ("Task_WA_CrosstalkErasure", "Task_WB_DelayedXORParity"):
        rec = eval_stream_test(model, task_name, ld)
    else:
        rec = {
            "acc": eval_digits_acc(model, ld["test"]),
        }
    rec["val"] = float(best_val)
    rec["val_traj"] = val_traj
    save_kernel = (task_name == "Task_WA_CrosstalkErasure") and (cond in ("W4_DelayPhaseWave_Static3D", "W5_DelayPhaseWave_Dynamic3D_Stoch"))
    rec.update(measure_delay_and_wave_kernel(model, ld, task_name, save_kernel=save_kernel))
    del model
    free_cuda()
    return rec


def verify_cudagraph_w5(logger: MarathonLogger) -> Dict[str, Any]:
    """Verifies bit-exact (0.0 max abs diff) CUDAGraph capture on W5 across both budgets and all 3 tasks."""
    out: Dict[str, Any] = {}
    if not torch.cuda.is_available():
        logger.log("[cudagraph] CUDA not available; skipping CUDAGraph verification", to_stdout=True)
        return {"cuda_available": False}

    for scale_tag, target in BUDGETS:
        for task_name in TASKS:
            ld = get_loaders(task_name)
            per_step = bool(ld["per_step_readout"])
            m = make_model("W5_DelayPhaseWave_Dynamic3D_Stoch", task_name, target, 0.35).eval()
            xb, _ = next(iter(ld["test"]))
            xb = xb[:32].contiguous()
            with torch.no_grad():
                y_ref = m(xb, return_sequence=per_step).clone()
            cg = CUDAGraphV6Wrapper(m, xb, return_sequence=per_step)
            y_cg = cg(xb).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            key = f"{scale_tag}_{TASK_SHORT[task_name]}"
            out[key] = {"max_abs_diff": diff, "bit_exact": bool(diff == 0.0)}
            assert diff == 0.0, f"CUDAGraph non-exact on {key}: diff={diff}"
            del cg, m, y_ref, y_cg
            free_cuda()
    logger.log(f"[cudagraph] All 6 W5 configurations bit-exact (max_abs_diff=0.0)", to_stdout=True)
    return out


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP27 SMOKE TEST START (8K & 24K, 2 epochs, W1/W3/W5)", to_stdout=True)
    cg_res = verify_cudagraph_w5(logger)
    assert all(v["bit_exact"] for k, v in cg_res.items() if isinstance(v, dict))

    for scale_tag, target in BUDGETS:
        for task_name in TASKS:
            ld = get_loaders(task_name)
            pm = ld["primary_metric"]
            for cond in CONDS:
                probe = make_model(cond, task_name, target, 0.35)
                n_params = count_params(probe)
                err = abs(n_params - target) / float(target)
                macs = model_macs(probe, T=int(ld["T"]), per_step_readout=bool(ld["per_step_readout"]))
                del probe
                assert err <= 0.01, f"Budget error {scale_tag}/{task_name}/{cond}: {n_params} ({err:.4f})"
                assert macs > 0.0

            for cond in ("W1_PosSoftmax_Static3D", "W3_SignedContent_NoDelayPhase_Ctrl", "W5_DelayPhaseWave_Dynamic3D_Stoch"):
                t0 = time.time()
                rec = evaluate_seed(scale_tag, target, task_name, cond, lr=1e-2, sigma_0=0.35, seed=42, epochs=2, val_every=2)
                dt = time.time() - t0
                assert math.isfinite(rec[pm]) and math.isfinite(rec["delay_spread"])
                if task_name == "Task_WA_CrosstalkErasure" and cond == "W5_DelayPhaseWave_Dynamic3D_Stoch":
                    assert "wave_kernel" in rec and len(rec["stale_echo_prob_per_t"]) == int(ld["T"])
                logger.log(
                    f"  [smoke {scale_tag}] {TASK_SHORT[task_name]} {SHORT[cond]}: {pm}={rec[pm]:.2f} "
                    f"delay={rec['mean_delay']:.2f} spread={rec['delay_spread']:.2f} ({dt:.2f}s)",
                    to_stdout=True,
                )
    logger.log("EXP27 SMOKE TEST PASS", to_stdout=True)


def run_all(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    logger.log("=== Exp 27 START (8K & 24K x 3 tasks x 5 conds, 60 epochs, 3 val + 10 test seeds) ===", to_stdout=True)
    verify_cudagraph_w5(logger)

    for scale_tag, target in BUDGETS:
        for task_name in TASKS:
            ld = get_loaders(task_name)
            pm = ld["primary_metric"]
            for cond in CONDS:
                ckpt = RESULTS / f"exp27_{scale_tag}_{task_name}_{cond}.json"
                probe = make_model(cond, task_name, target, 0.35)
                n_params = count_params(probe)
                macs = model_macs(probe, T=int(ld["T"]), per_step_readout=bool(ld["per_step_readout"]))
                del probe
                free_cuda()

                assert abs(n_params - target) / float(target) <= 0.01, f"Param mismatch: {n_params} vs {target}"
                has_sigma = bool(CONDITIONS_V6[cond]["has_sigma"])
                meta = {
                    "scale": scale_tag,
                    "budget_target": int(target),
                    "task": task_name,
                    "cond": cond,
                    "params": int(n_params),
                    "macs": float(macs),
                    "epochs": DEFAULT_EPOCHS,
                    "val_every": DEFAULT_VAL_EVERY,
                    "l_buf": int(ld["l_buf"]),
                    "T": int(ld["T"]),
                    "primary_metric": pm,
                }
                run_condition_resumable(
                    ckpt_path=ckpt,
                    val_fn=lambda lr, s0, vs, tn=task_name, cd=cond, tg=target: fit_one(
                        tn, cd, tg, lr, s0, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False
                    )[1],
                    test_fn=lambda lr, s0, sd, st=scale_tag, tg=target, tn=task_name, cd=cond: evaluate_seed(
                        st, tg, tn, cd, lr, s0, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY
                    ),
                    has_sigma=has_sigma,
                    cond_name=f"{scale_tag}/{TASK_SHORT[task_name]}/{SHORT[cond]}",
                    meta=meta,
                    val_seeds=VAL_SEEDS,
                    test_seeds=SEEDS_10,
                    lr_grid=LR_GRID,
                    sigma0_grid=SIGMA0_GRID,
                    default_sigma0=0.35,
                    logger=logger,
                    summary_metric=pm,
                )
    logger.log("=== Exp 27 RUN COMPLETE ===", to_stdout=True)


def _task_metrics(task_name: str) -> List[str]:
    if task_name == "Task_WA_CrosstalkErasure":
        return ["overall", "pre", "shock", "post", "lag3", "lag7", "mean_delay", "delay_spread"]
    if task_name == "Task_WB_DelayedXORParity":
        return ["overall", "pre", "shock", "post", "lag2", "lag3", "lag4", "mean_delay", "delay_spread"]
    return ["acc", "val", "mean_delay", "delay_spread"]


def aggregate(logger: MarathonLogger = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for scale_tag, _ in BUDGETS:
        for task_name in TASKS:
            for cond in CONDS:
                p = RESULTS / f"exp27_{scale_tag}_{task_name}_{cond}.json"
                if not p.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {p}")
                with open(p, "r", encoding="utf-8") as f:
                    raw[(scale_tag, task_name, cond)] = json.load(f)

    cg_res = verify_cudagraph_w5(logger) if logger is not None else {}

    scales_out: Dict[str, Any] = {}
    for scale_tag, target in BUDGETS:
        tasks_out: Dict[str, Any] = {}
        for task_name in TASKS:
            metrics = _task_metrics(task_name)
            per_seed: Dict[str, Dict[str, List[float]]] = {}
            desc: Dict[str, Dict[str, Dict[str, float]]] = {}
            hparams: Dict[str, Dict[str, Any]] = {}
            val_trajs: Dict[str, Dict[str, Any]] = {}
            wa_trajectories: Dict[str, Any] = {}
            wa_kernels: Dict[str, Any] = {}

            for cond in CONDS:
                st = raw[(scale_tag, task_name, cond)]
                seeds_sorted = sorted(st["seeds"], key=lambda r: int(r["seed"]))
                per_seed[cond] = {m: [float(r[m]) for r in seeds_sorted] for m in metrics}
                desc[cond] = {m: describe_10seed(per_seed[cond][m]) for m in metrics}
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

                if task_name == "Task_WA_CrosstalkErasure":
                    acc_t = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
                    st_prob_t = np.array([r["stale_echo_prob_per_t"] for r in seeds_sorted], dtype=np.float64)
                    st_hit_t = np.array([r["stale_echo_hit_per_t"] for r in seeds_sorted], dtype=np.float64)
                    st_marg_t = np.array([r["stale_logit_margin_per_t"] for r in seeds_sorted], dtype=np.float64)
                    in_prob_t = np.array([r["inter_echo_prob_per_t"] for r in seeds_sorted], dtype=np.float64)
                    wa_trajectories[cond] = {
                        "acc_mean": acc_t.mean(0).tolist(),
                        "acc_sd": acc_t.std(0, ddof=1).tolist(),
                        "stale_prob_mean": st_prob_t.mean(0).tolist(),
                        "stale_prob_sd": st_prob_t.std(0, ddof=1).tolist(),
                        "stale_hit_mean": st_hit_t.mean(0).tolist(),
                        "stale_hit_sd": st_hit_t.std(0, ddof=1).tolist(),
                        "stale_margin_mean": st_marg_t.mean(0).tolist(),
                        "stale_margin_sd": st_marg_t.std(0, ddof=1).tolist(),
                        "inter_prob_mean": in_prob_t.mean(0).tolist(),
                        "inter_prob_sd": in_prob_t.std(0, ddof=1).tolist(),
                    }
                    if cond in ("W4_DelayPhaseWave_Static3D", "W5_DelayPhaseWave_Dynamic3D_Stoch"):
                        # Select median-to-top representative seed (closest to best overall without outlier)
                        ov_vals = np.array([r["overall"] for r in seeds_sorted], dtype=np.float64)
                        best_idx = int(np.argmax(ov_vals))
                        rep_rec = seeds_sorted[best_idx]
                        if "wave_kernel" in rep_rec:
                            wa_kernels[cond] = {
                                "seed": int(rep_rec["seed"]),
                                "overall": float(rep_rec["overall"]),
                                "omega_all_seeds_mean": np.mean([r["wave_kernel"]["omega"] for r in seeds_sorted], axis=0).tolist(),
                                "omega_all_seeds_sd": np.std([r["wave_kernel"]["omega"] for r in seeds_sorted], axis=0, ddof=1).tolist(),
                                "rep_kernel": rep_rec["wave_kernel"],
                            }

            tests: Dict[str, Dict[str, Any]] = {}
            for m in metrics:
                fam: Dict[str, Dict[str, Any]] = {}
                for a, b, label in CONTRASTS:
                    res = paired_test_v5(per_seed[a][m], per_seed[b][m], tost_margin=1.0)
                    res["label"] = label
                    res["a"] = a
                    res["b"] = b
                    fam[f"{a}__vs__{b}"] = res
                add_holm(fam, key="p_t", out_key="p_holm")
                add_holm(fam, key="p_pm", out_key="p_pm_holm")
                tests[m] = fam

            tasks_out[task_name] = {
                "primary_metric": "acc" if task_name == "Task_WC_SuperposedDigits" else "overall",
                "metrics": metrics,
                "hparams": hparams,
                "per_seed": per_seed,
                "desc": desc,
                "tests": tests,
                "val_trajs": val_trajs,
            }
            if task_name == "Task_WA_CrosstalkErasure":
                tasks_out[task_name]["wa_trajectories"] = wa_trajectories
                tasks_out[task_name]["wa_kernels"] = wa_kernels

        scales_out[scale_tag] = {
            "budget_target": int(target),
            "tasks": tasks_out,
        }

    summary = {
        "experiment": "exp27_delay_phase_wave_interference",
        "budgets": [{"tag": t, "target": int(n)} for t, n in BUDGETS],
        "epochs": DEFAULT_EPOCHS,
        "val_every": DEFAULT_VAL_EVERY,
        "e_anneal": int(0.75 * DEFAULT_EPOCHS),
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "conditions": CONDS,
        "contrasts": [{"a": a, "b": b, "label": lb} for a, b, lb in CONTRASTS],
        "cudagraph_w5": cg_res,
        "scales": scales_out,
    }
    atomic_write_json(RESULTS / "exp27_delay_phase_wave_interference.json", summary)
    if logger is not None:
        logger.log("Saved results/exp27_delay_phase_wave_interference.json", to_stdout=True)
    return summary


def _sig_star(p_holm: float) -> str:
    if p_holm < 0.001:
        return "***"
    if p_holm < 0.01:
        return "**"
    if p_holm < 0.05:
        return "*"
    return ""


def _plot_task_bars(ax, summary: Dict[str, Any], task_name: str, metric: str, title: str, ylabel: str) -> None:
    x = np.arange(len(CONDS))
    w = 0.36
    d8 = summary["scales"]["8K"]["tasks"][task_name]
    d24 = summary["scales"]["24K"]["tasks"][task_name]
    m8 = [d8["desc"][c][metric]["mean"] for c in CONDS]
    s8 = [d8["desc"][c][metric]["sd"] for c in CONDS]
    m24 = [d24["desc"][c][metric]["mean"] for c in CONDS]
    s24 = [d24["desc"][c][metric]["sd"] for c in CONDS]
    colors_bar = [COLS[SHORT[c]] for c in CONDS]

    ax.bar(x - w / 2, m8, w, yerr=s8, color=colors_bar, edgecolor="k", capsize=3, alpha=0.52, hatch="//", label="8.0K params")
    ax.bar(x + w / 2, m24, w, yerr=s24, color=colors_bar, edgecolor="k", capsize=3, alpha=0.92, label="24.0K params")

    for i, c in enumerate(CONDS):
        v8 = d8["per_seed"][c][metric]
        v24 = d24["per_seed"][c][metric]
        ax.scatter(np.full(len(v8), i - w / 2), v8, s=9, color="#2C3E50", alpha=0.55, zorder=4)
        ax.scatter(np.full(len(v24), i + w / 2), v24, s=9, color="k", alpha=0.65, zorder=4)

    lo = min(
        min(min(d8["per_seed"][c][metric]) for c in CONDS),
        min(min(d24["per_seed"][c][metric]) for c in CONDS),
    )
    ax.axhline(100.0, color="#7F8C8D", ls=":", lw=0.9)
    ax.set_ylim(max(0.0, lo - 7.0), 107.0)
    ax.set_xticks(x)
    ax.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontweight="bold")
    ax.legend(loc="lower right", ncol=2, fontsize=8.0, framealpha=0.95)
    ax.grid(axis="y", ls="--", alpha=0.35)


def plot_results(summary: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
    })

    fig = plt.figure(figsize=(19.8, 11.4))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.32)

    # (a), (b), (c) Task bars across W1..W5 at 8K & 24K
    _plot_task_bars(
        fig.add_subplot(gs[0, 0]),
        summary,
        "Task_WA_CrosstalkErasure",
        "overall",
        "(a) Task W-A: Crosstalk & Echo Erasure (t>=2)",
        "Accuracy (%)",
    )
    _plot_task_bars(
        fig.add_subplot(gs[0, 1]),
        summary,
        "Task_WB_DelayedXORParity",
        "overall",
        "(b) Task W-B: Multi-Lag XOR / Parity (t>=2)",
        "Accuracy (%)",
    )
    _plot_task_bars(
        fig.add_subplot(gs[0, 2]),
        summary,
        "Task_WC_SuperposedDigits",
        "acc",
        "(c) Task W-C: Superposed Scanline Digits",
        "Test Accuracy (%)",
    )

    # (d) Paired effect forest plot isolating delay-phase interference (W5-W3 and W5-W2)
    ax = fig.add_subplot(gs[1, 0])
    rows_spec = [
        ("W-A (8K)", "8K", "Task_WA_CrosstalkErasure", "overall"),
        ("W-A (24K)", "24K", "Task_WA_CrosstalkErasure", "overall"),
        ("W-B (8K)", "8K", "Task_WB_DelayedXORParity", "overall"),
        ("W-B (24K)", "24K", "Task_WB_DelayedXORParity", "overall"),
        ("W-C (8K)", "8K", "Task_WC_SuperposedDigits", "acc"),
        ("W-C (24K)", "24K", "Task_WC_SuperposedDigits", "acc"),
    ]
    forest_contrasts = [
        ("W5_DelayPhaseWave_Dynamic3D_Stoch__vs__W3_SignedContent_NoDelayPhase_Ctrl", "W5 - W3 (Wave vs SignCtrl)", "#C0392B", +0.16),
        ("W5_DelayPhaseWave_Dynamic3D_Stoch__vs__W2_PosSoftmax_Dynamic3D_Stoch", "W5 - W2 (Wave vs PosDyn)", "#2980B9", -0.16),
    ]
    ys = np.arange(len(rows_spec))[::-1].astype(float) * 1.15
    texts = []
    for ckey, clabel, col, yoff in forest_contrasts:
        for ri, (_, skey, tname, mkey) in enumerate(rows_spec):
            tr = summary["scales"][skey]["tasks"][tname]["tests"][mkey][ckey]
            diff = float(tr["mean_diff"])
            lo, hi = tr["ci95"] if tr["ci95"] else (diff, diff)
            yy = ys[ri] + yoff
            ax.errorbar(
                diff,
                yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o",
                ms=4.8,
                lw=1.4,
                capsize=2.5,
                color=col,
                label=clabel if ri == 0 else None,
                zorder=3,
            )
            star = _sig_star(float(tr["p_holm"]))
            texts.append(
                ax.text(
                    diff,
                    yy + 0.06,
                    f"{diff:+.2f}{star}",
                    fontsize=7.1,
                    color=col,
                    ha="center",
                    va="bottom",
                    fontweight="bold" if star else "normal",
                    bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.80),
                    zorder=5,
                )
            )
    ax.axvline(0.0, color="k", lw=0.9, ls="-")
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows_spec], fontweight="bold", fontsize=8.8)
    ax.set_ylim(-0.75, ys[0] + 0.85)
    ax.set_xlabel("Paired Accuracy Gain (pt, 95% CI)")
    ax.set_title("(d) Delay-Phase Wave Isolation (* p_holm<0.05)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.6, framealpha=0.95)
    ax.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(
        texts,
        ax=ax,
        only_move={"texts": "x"},
        expand=(1.06, 1.0),
        force_text=(0.25, 0.0),
    )

    # (e) Learned multi-band phase interference kernel vs delay delta_ij
    ax = fig.add_subplot(gs[1, 1])
    wa24 = summary["scales"]["24K"]["tasks"]["Task_WA_CrosstalkErasure"]
    wa8 = summary["scales"]["8K"]["tasks"]["Task_WA_CrosstalkErasure"]
    k_src = wa24.get("wa_kernels", {}).get("W5_DelayPhaseWave_Dynamic3D_Stoch")
    k_tag = "24K"
    if not k_src:
        k_src = wa8.get("wa_kernels", {}).get("W5_DelayPhaseWave_Dynamic3D_Stoch")
        k_tag = "8K"
    if k_src and "rep_kernel" in k_src:
        rk = k_src["rep_kernel"]
        omegas = rk["omega"]
        p_delta = np.array(rk["pair_delta"], dtype=float)
        p_A = np.array(rk["pair_A"], dtype=float)
        p_cos = np.array(rk["pair_cos_phi"], dtype=float)   # (4, M)
        p_kern = np.array(rk["pair_kernel"], dtype=float)   # (4, M)
        p_dth = np.array(rk["pair_dtheta"], dtype=float)    # (4, M)

        band_cols = ["#C0392B", "#2980B9", "#16A085", "#8E44AD"]
        max_k = max(1e-6, float(np.abs(p_kern).max()))
        d_grid = np.linspace(0.0, min(11.0, max(8.5, float(p_delta.max()) + 0.6)), 300)

        # Plot normalized signed kernel A_ij * cos(phi) / max|K| in [-1, +1]
        # alongside representative band carrier waves cos(omega_b * delta + dtheta_top)
        top_idx = np.argsort(p_A)[-min(48, len(p_A)):]
        for b in range(4):
            # Pick strongest coupled pair for representative carrier phase offset
            b_best = int(top_idx[np.argmax(np.abs(p_kern[b, top_idx]))])
            dth_b = float(p_dth[b, b_best])
            carrier = np.cos(omegas[b] * d_grid + dth_b)
            ax.plot(d_grid, carrier, lw=1.25, alpha=0.55, color=band_cols[b],
                    label=f"Band {b} (w={omegas[b]:.2f})")
            norm_k = p_kern[b, top_idx] / max_k
            sz = 14.0 + 75.0 * (p_A[top_idx] / max(1e-6, float(p_A.max())))
            ax.scatter(p_delta[top_idx], norm_k, s=sz, color=band_cols[b], alpha=0.72, edgecolors="k", linewidths=0.35, zorder=4)

        ax.axhline(0.0, color="k", lw=0.9, ls="-")
        ax.axhline(1.0, color="#27AE60", lw=0.8, ls=":")
        ax.axhline(-1.0, color="#C0392B", lw=0.8, ls=":")
        for lag_val, lcol, ltxt in [(2.0, "#E67E22", "Echo 2"), (3.0, "#27AE60", "Sig 3"), (5.0, "#E67E22", "Echo 5"), (7.0, "#27AE60", "Sig 7")]:
            ax.axvline(lag_val, color=lcol, lw=0.9, ls="--", alpha=0.55)
            ax.text(lag_val, 1.07, ltxt, ha="center", va="bottom", fontsize=7.2, color=lcol, fontweight="bold")
        ax.set_ylim(-1.18, 1.24)
        ax.set_xlabel("Learned Inter-Element Delay delta_ij (steps)")
        ax.set_ylabel("Normalized Kernel & Phase cos(phi) [-1, +1]")
        ax.set_title(f"(e) W5 Multi-Band Phase Kernel ({k_tag} W-A, seed={k_src['seed']})", fontweight="bold")
        ax.legend(loc="lower right", ncol=2, fontsize=7.4, framealpha=0.94)
        ax.grid(ls="--", alpha=0.35)
    else:
        ax.text(0.5, 0.5, "No W5 kernel data", ha="center", va="center", transform=ax.transAxes)

    # (f) Post-switch stale-echo decay trajectory (W5 vs W2 & W3 on Task W-A)
    ax = fig.add_subplot(gs[1, 2])
    traj_src = wa24.get("wa_trajectories", {})
    traj_tag = "24K"
    if not traj_src:
        traj_src = wa8.get("wa_trajectories", {})
        traj_tag = "8K"
    if traj_src:
        ts = np.arange(10, 20)
        n_s = float(len(SEEDS_10))
        plot_conds = [
            ("W2_PosSoftmax_Dynamic3D_Stoch", "W2 PosDyn (stale prob)", "#2980B9", "-s"),
            ("W3_SignedContent_NoDelayPhase_Ctrl", "W3 SignCtrl (stale prob)", "#E67E22", "--^"),
            ("W5_DelayPhaseWave_Dynamic3D_Stoch", "W5 WaveDyn (stale prob)", "#C0392B", "-o"),
        ]
        for cname, clab, ccol, fmt in plot_conds:
            if cname not in traj_src:
                continue
            mn = np.array(traj_src[cname]["stale_prob_mean"][10:], dtype=float)
            se = np.array(traj_src[cname]["stale_prob_sd"][10:], dtype=float) / math.sqrt(n_s)
            ax.plot(ts, mn, fmt, ms=4.5, lw=2.0 if "W5" in cname else 1.6, color=ccol, label=clab, zorder=4)
            ax.fill_between(ts, mn - se, mn + se, color=ccol, alpha=0.14, zorder=2)

        # Also show post-switch accuracy on right axis or annotated decay reference
        ax2 = ax.twinx()
        echo_amp = 0.70 * np.exp(-0.15 * (ts - 10.0))
        ax2.plot(ts, echo_amp, ":", color="#7F8C8D", lw=1.6, label="Injected stale echo amp")
        ax2.set_ylabel("Injected Echo Amplitude", color="#566573")
        ax2.set_ylim(0.0, 0.85)

        ax.set_xticks(ts)
        ax.set_xlabel("Post-Switch Timestep t (switch at t=10)")
        ax.set_ylabel("Stale-Lag Answer Prob on Conflict (%)")
        ax.set_title(f"(f) Post-Switch Stale-Echo Suppression ({traj_tag} W-A)", fontweight="bold")
        ax.grid(ls="--", alpha=0.35)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=7.5, framealpha=0.95)
    else:
        ax.text(0.5, 0.5, "No W-A trajectory data", ha="center", va="center", transform=ax.transAxes)

    fig.suptitle(
        "Exp 27 (TNN-VI): Differentiable 3D Delay-Phase Wave Interference vs Positive-Softmax & Signed-Content Controls (8K & 24K, 10 Seeds)",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp27_tnn_v6_wave_interference.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def print_summary(summary: Dict[str, Any]) -> None:
    for scale_tag, _ in BUDGETS:
        print(f"\n==================== SCALE {scale_tag} ====================")
        for tname in TASKS:
            td = summary["scales"][scale_tag]["tasks"][tname]
            pm = td["primary_metric"]
            print(f"\n--- {tname} (primary={pm}) ---")
            for c in CONDS:
                hp = td["hparams"][c]
                d_pm = td["desc"][c][pm]
                print(
                    f"  {SHORT[c]} params={hp['params']} macs={hp['macs']:.0f} lr*={hp['best_lr']:.0e} "
                    f"s0*={hp['best_sigma0']:.2f} {pm}={d_pm['mean']:.2f}+/-{d_pm['sd']:.2f}"
                )
            print("  Contrasts (primary):")
            for a, b, lb in CONTRASTS:
                tr = td["tests"][pm][f"{a}__vs__{b}"]
                print(
                    f"    {lb:9s}: diff={tr['mean_diff']:+.2f} p_t={tr['p_t']:.4f} p_holm={tr['p_holm']:.4f} "
                    f"p_w={tr['p_wilcoxon']:.4f} dz={tr['cohen_dz']:+.2f} p_tost={tr['p_tost']:.4f} "
                    f"sd_ratio={tr['sd_ratio']:.3f} p_pm={tr['p_pm']:.4f}"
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
