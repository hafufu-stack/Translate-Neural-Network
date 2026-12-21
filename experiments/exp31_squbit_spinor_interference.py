"""
Exp 31 (TNN-VII): S-Qubit Complex Bloch Spinor & Born Quadratic Interference
vs Real Cosine Wave and Positive-Softmax Controls (8K & 24K, 60 Epochs, 10 Seeds).

Protocol:
  - Budgets: 8,000 (+/- 1.0%) and 24,000 (+/- 1.0%) parameters
  - 5 Conditions (src/tnn_v7/spinor_chaos_core.py):
      1. Q1_PosSoftmax_Static3D          (non-negative softmax routing)
      2. Q2_ClassicalCosWave_Static3D    (4-band real cos(phi) wave interference)
      3. Q3_UnitarySpinor_LinearReadout  (4-band unitary spinor e^{i phi}, no Born gate)
      4. Q4_SQubit_Spinor_Born_Static3D  (unitary spinor + decoherence e^{-eta delta} + Born gate)
      5. Q5_SQubit_ContextualPauli_Static3D (Q4 + context-conditioned local SU(2) Pauli rotation)
  - 3 Tasks (src/tnn_v7/benchmarks_v7.py):
      - QA: Multi-Hop Relay & Echo Cancellation (T=22, L_buf=12, d_in=14, d_out=4, shift=11)
      - QB: Deep Multi-Lag XOR Parity (T=22, L_buf=14, d_in=10, d_out=2, shift=11)
      - QC: CHSH Non-Commutative Contextual Binding (T=20, L_buf=12, d_in=10, d_out=2, shift=10)
  - Parallel Multi-Process GPU Execution + Strict Single-Process Idle-GPU Latency Pass:
      - Step 1: Parallel workers via run_job_queue_parallel (max_workers=4 if commit>=7.5GB else 3)
      - Step 2: Single-process Idle-GPU pass for CUDAGraph bit-exact check, Eager/CUDAGraph ms/batch,
        Peak VRAM (MB), consolidated summary JSON, and 2x3 figure.

Usage:
  python experiments/exp31_squbit_spinor_interference.py --smoke
  python experiments/exp31_squbit_spinor_interference.py --single-job 8K QA Q4_SQubit_Spinor_Born_Static3D
  python experiments/exp31_squbit_spinor_interference.py --run --plot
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
    CONDITIONS_V7_Q,
    CUDAGraphV7Wrapper,
    DEFAULT_CLIP,
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    DEFAULT_WD,
    LR_GRID,
    SEEDS_10,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    build_exp31_model,
    compute_chsh_score,
    count_params,
    describe_10seed,
    free_cuda,
    get_task_qa_loaders,
    get_task_qb_loaders,
    get_task_qc_loaders,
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
LOG_PATH = RESULTS / "exp31_squbit.log"
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BUDGETS: List[Tuple[str, int]] = [("8K", 8000), ("24K", 24000)]
BUDGET_MAP: Dict[str, int] = dict(BUDGETS)

TASKS: List[str] = ["QA", "QB", "QC"]

TASK_TITLES: Dict[str, str] = {
    "QA": "Task Q-A: Multi-Hop Relay & Echo Cancellation",
    "QB": "Task Q-B: Deep Multi-Lag XOR Parity",
    "QC": "Task Q-C: CHSH Contextual Binding",
}

CONDS: List[str] = [
    "Q1_PosSoftmax_Static3D",
    "Q2_ClassicalCosWave_Static3D",
    "Q3_UnitarySpinor_LinearReadout",
    "Q4_SQubit_Spinor_Born_Static3D",
    "Q5_SQubit_ContextualPauli_Static3D",
]

SHORT: Dict[str, str] = {
    "Q1_PosSoftmax_Static3D": "Q1",
    "Q2_ClassicalCosWave_Static3D": "Q2",
    "Q3_UnitarySpinor_LinearReadout": "Q3",
    "Q4_SQubit_Spinor_Born_Static3D": "Q4",
    "Q5_SQubit_ContextualPauli_Static3D": "Q5",
}

SHORT_LABEL: Dict[str, str] = {
    "Q1_PosSoftmax_Static3D": "Q1 PosSoft",
    "Q2_ClassicalCosWave_Static3D": "Q2 CosWave",
    "Q3_UnitarySpinor_LinearReadout": "Q3 SpinorLin",
    "Q4_SQubit_Spinor_Born_Static3D": "Q4 S-QubitBorn",
    "Q5_SQubit_ContextualPauli_Static3D": "Q5 CtxPauli",
}

COLS: Dict[str, str] = {
    "Q1": "#7F8C8D",
    "Q2": "#2980B9",
    "Q3": "#E67E22",
    "Q4": "#8E44AD",
    "Q5": "#C0392B",
}

CONTRASTS: List[Tuple[str, str, str]] = [
    ("Q4_SQubit_Spinor_Born_Static3D", "Q2_ClassicalCosWave_Static3D", "Q4 vs Q2"),
    ("Q5_SQubit_ContextualPauli_Static3D", "Q2_ClassicalCosWave_Static3D", "Q5 vs Q2"),
    ("Q4_SQubit_Spinor_Born_Static3D", "Q3_UnitarySpinor_LinearReadout", "Q4 vs Q3"),
    ("Q5_SQubit_ContextualPauli_Static3D", "Q4_SQubit_Spinor_Born_Static3D", "Q5 vs Q4"),
    ("Q4_SQubit_Spinor_Born_Static3D", "Q1_PosSoftmax_Static3D", "Q4 vs Q1"),
]

_LOADER_CACHE: Dict[str, Dict[str, Any]] = {}
_QA_ECHO_CACHE: Optional[Dict[str, torch.Tensor]] = None


def get_loaders(task_name: str) -> Dict[str, Any]:
    if task_name in _LOADER_CACHE:
        return _LOADER_CACHE[task_name]
    if task_name == "QA":
        ld = get_task_qa_loaders(batch_size=512)
        ld["regimes"] = ["reg0_2_3", "reg1_4_5"]
    elif task_name == "QB":
        ld = get_task_qb_loaders(batch_size=512)
        ld["regimes"] = ["pair0_2_6", "pair1_3_9", "pair2_4_11"]
    elif task_name == "QC":
        ld = get_task_qc_loaders(batch_size=512)
        ld["regimes"] = []
    else:
        raise ValueError(f"Unknown Exp 31 task: {task_name}")
    _LOADER_CACHE[task_name] = ld
    return ld


def get_qa_test_echo_targets() -> Dict[str, torch.Tensor]:
    """
    Reconstructs exact test split metadata for Task Q-A (seed=3104, n=1024, T=22, shift=11)
    to quantify post-switch stale-echo answer probability per timestep.
    """
    global _QA_ECHO_CACHE
    if _QA_ECHO_CACHE is not None:
        return _QA_ECHO_CACHE

    ld = get_loaders("QA")
    n, T, shift, seed = 1024, 22, 11, 3104
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    s = torch.randint(0, 4, (n, T), generator=gen)
    hop1_lags = torch.tensor([2, 4], dtype=torch.long)
    hop2_lags = torch.tensor([3, 5], dtype=torch.long)
    inter_lags = torch.tensor([3, 6], dtype=torch.long)

    reg1 = torch.randint(0, 2, (n,), generator=gen)
    reg2 = 1 - reg1
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = 1 - rule1

    u_new = torch.zeros(n, T, dtype=torch.long)
    u_old = torch.zeros(n, T, dtype=torch.long)
    y_true = torch.zeros(n, T, dtype=torch.long)
    y_stale_lag = torch.zeros(n, T, dtype=torch.long)
    y_stale_both = torch.zeros(n, T, dtype=torch.long)
    y_inter = torch.zeros(n, T, dtype=torch.long)

    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        d1 = hop1_lags[reg]
        d2 = hop2_lags[reg]
        di = inter_lags[reg]

        s1 = s.gather(1, (t - d1).clamp(min=0).unsqueeze(1)).squeeze(1)
        u_new[:, t] = (s[:, t] + s1) % 4
        u_del = u_new.gather(1, (t - d2).clamp(min=0).unsqueeze(1)).squeeze(1)
        y_true[:, t] = torch.where(rl == 0, (s[:, t] + u_del) % 4, (s[:, t] - u_del) % 4)

        s1_old = s.gather(1, (t - hop1_lags[reg1]).clamp(min=0).unsqueeze(1)).squeeze(1)
        u_old[:, t] = (s[:, t] + s1_old) % 4
        u_old_del = u_old.gather(1, (t - hop2_lags[reg1]).clamp(min=0).unsqueeze(1)).squeeze(1)
        y_stale_lag[:, t] = torch.where(rl == 0, (s[:, t] + u_old_del) % 4, (s[:, t] - u_old_del) % 4)
        y_stale_both[:, t] = torch.where(rule1 == 0, (s[:, t] + u_old_del) % 4, (s[:, t] - u_old_del) % 4)

        si = s.gather(1, (t - di).clamp(min=0).unsqueeze(1)).squeeze(1)
        y_inter[:, t] = torch.where(rl == 0, (s[:, t] + si) % 4, (s[:, t] - si) % 4)

    yt_ref = ld["test"].y.cpu()
    assert torch.equal(y_true, yt_ref), "QA test echo target reconstruction mismatch!"
    _QA_ECHO_CACHE = {
        "y_true": y_true.to(DEV),
        "y_stale_lag": y_stale_lag.to(DEV),
        "y_stale_both": y_stale_both.to(DEV),
        "y_inter": y_inter.to(DEV),
    }
    return _QA_ECHO_CACHE


def make_model(cond: str, task_name: str, target: int) -> nn.Module:
    ld = get_loaders(task_name)
    return build_exp31_model(
        cond=cond,
        d_in=int(ld["d_in"]),
        d_out=int(ld["d_out"]),
        target=int(target),
        l_buf=int(ld["l_buf"]),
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
def measure_spinor_coherence(model: nn.Module, ld: Dict[str, Any], max_hops: int = 6) -> Dict[str, Any]:
    """
    Measures multi-hop phase coherence preservation (hops k=1..max_hops) on the trained
    model's post-switch routing/phase operators (A, delta, omega, theta_phase, eta).

    - Q2 (cos_wave): real scalar propagation along dominant relay paths prod cos(phi_m)
      and full operator ||W_cos^k v_0|| / ||v_0||.
    - Q3/Q4/Q5 (complex_spinor): complex Bloch spinor propagation prod exp(-eta delta_m + i phi_m)
      and full complex operator ||W_spinor^k z_0|| / ||z_0||.
    - Q1 (pos_softmax): phase-blind non-negative baseline (phase modulation = 1.0, zero phase coding).
    """
    model.eval()
    xb, _ = next(iter(ld["test"]))
    xb = xb[: min(256, xb.shape[0])].to(DEV)
    core = model.core
    B, T, _ = xb.shape
    st = core.init_state(B)
    ext_all = core.encode(xb)
    ctx_all = core.encode_ctx(xb)
    N = core.N
    Bf = core.B_freq
    off_mask = ~torch.eye(N, dtype=torch.bool, device=xb.device)

    mean_list: List[float] = []
    spread_list: List[float] = []

    A_post = None
    delta_post = None
    n_post = 0
    post_start = max(2, int(ld["shift"]) + 2)

    for t in range(T):
        ctx_t = ctx_all[:, t] if ctx_all is not None else None
        st = core.step(st, ext_all[:, t], ctx_ang=ctx_t, t_step=t)
        p = core.box * torch.tanh(st["rawp"] / core.box)
        _, delta = core._delays_from_p(p, st["ml"])
        delta_off = delta[:, off_mask]
        mean_list.append(float(delta_off.mean().item()))
        spread_list.append(float(delta_off.std(dim=-1).mean().item()))

        if t >= post_start:
            A_cur = st["A_pre"]  # (B, N, N)
            A_post = A_cur if A_post is None else A_post + A_cur
            delta_post = delta if delta_post is None else delta_post + delta
            n_post += 1

    A_avg = A_post / float(max(1, n_post))         # (B, N, N)
    delta_avg = delta_post / float(max(1, n_post)) # (B, N, N)

    # Strongest sender j*(i) for each receiver i (allow all j to capture dominant relay graph)
    j_star = A_avg.argmax(dim=-1)  # (B, N)
    b_idx = torch.arange(B, device=DEV).unsqueeze(1).expand(B, N)

    relay_coh = [1.0]  # k=0 -> 1.0
    op_coh = [1.0]

    eta_vals = None
    omega_vals = None
    if core.gather_mode in ("cos_wave", "complex_spinor"):
        omega = core.omega.detach()  # (Bf,)
        omega_vals = [float(v) for v in omega.cpu().tolist()]
        th_t = core.theta_phase.detach().t()  # (Bf, N)
        phi = (
            omega.view(1, Bf, 1, 1) * delta_avg.unsqueeze(1)
            + th_t.view(1, Bf, N, 1)
            - th_t.view(1, Bf, 1, N)
        )  # (B, Bf, N, N)

        if core.gather_mode == "complex_spinor" and core.use_decohere:
            eta = F.softplus(core.eta_raw.detach())
            eta_vals = [float(v) for v in eta.cpu().tolist()]
            decay = torch.exp(-eta.view(1, Bf, 1, 1) * delta_avg.unsqueeze(1))
        else:
            eta_vals = [0.0] * Bf
            decay = torch.ones_like(phi)

        # Pick relay step phase & decay along j*(i): (B, Bf, N)
        phi_step = phi[b_idx.unsqueeze(1), torch.arange(Bf, device=DEV).view(1, Bf, 1), torch.arange(N, device=DEV).view(1, 1, N), j_star.unsqueeze(1)]
        dec_step = decay[b_idx.unsqueeze(1), torch.arange(Bf, device=DEV).view(1, Bf, 1), torch.arange(N, device=DEV).view(1, 1, N), j_star.unsqueeze(1)]

        if core.gather_mode == "cos_wave":
            # Real cosine projection loses quadrature; amplitude scales by cos(phi) each hop
            amp_cur = torch.ones(B, Bf, N, device=DEV)
            v_cur = torch.full((B, Bf, N, 1), 1.0 / math.sqrt(float(N)), device=DEV)
            W_real = A_avg.unsqueeze(1) * (decay * torch.cos(phi))
            for _hop in range(max_hops):
                amp_cur = amp_cur * (dec_step * torch.cos(phi_step))
                # RMS amplitude retention across bands and elements
                rms_relay = float(amp_cur.pow(2).mean().sqrt().item())
                relay_coh.append(rms_relay)
                v_cur = torch.matmul(W_real, v_cur)
                op_norm = float(v_cur.squeeze(-1).norm(dim=-1).mean().item())
                op_coh.append(op_norm)
        else:
            # Complex Bloch spinor retains (u, v) quadrature across hops: |z_k| = prod decay_m
            u_cur = torch.ones(B, Bf, N, device=DEV)
            v_cur = torch.zeros(B, Bf, N, device=DEV)
            c_s = dec_step * torch.cos(phi_step)
            s_s = dec_step * torch.sin(phi_step)

            zu = torch.full((B, Bf, N, 1), 1.0 / math.sqrt(float(N)), device=DEV)
            zv = torch.zeros(B, Bf, N, 1, device=DEV)
            W_re = A_avg.unsqueeze(1) * (decay * torch.cos(phi))
            W_im = A_avg.unsqueeze(1) * (decay * torch.sin(phi))

            for _hop in range(max_hops):
                u_next = c_s * u_cur - s_s * v_cur
                v_next = s_s * u_cur + c_s * v_cur
                u_cur, v_cur = u_next, v_next
                mod_relay = float((u_cur.pow(2) + v_cur.pow(2)).mean().sqrt().item())
                relay_coh.append(mod_relay)

                zu_next = torch.matmul(W_re, zu) - torch.matmul(W_im, zv)
                zv_next = torch.matmul(W_im, zu) + torch.matmul(W_re, zv)
                zu, zv = zu_next, zv_next
                op_norm = float((zu.squeeze(-1).pow(2) + zv.squeeze(-1).pow(2)).sum(dim=-1).sqrt().mean().item())
                op_coh.append(op_norm)
    else:
        # Q1 pos_softmax: phase-blind (zero phase encoding, purely non-negative routing)
        v_cur = torch.full((B, N, 1), 1.0 / math.sqrt(float(N)), device=DEV)
        for _hop in range(max_hops):
            relay_coh.append(1.0)
            v_cur = torch.bmm(A_avg, v_cur)
            op_coh.append(float(v_cur.squeeze(-1).norm(dim=-1).mean().item()))

    out: Dict[str, Any] = {
        "mean_delay": float(np.mean(mean_list)),
        "delay_spread": float(np.mean(spread_list)),
        "relay_coherence_k": [float(v) for v in relay_coh],
        "op_coherence_k": [float(v) for v in op_coh],
    }
    if omega_vals is not None:
        out["omega"] = omega_vals
    if eta_vals is not None:
        out["eta"] = eta_vals
        out["eta_mean"] = float(np.mean(eta_vals))
    return out


@torch.no_grad()
def eval_stream_test(model: nn.Module, task_name: str, ld: Dict[str, Any]) -> Dict[str, Any]:
    model.eval()
    ok = None
    tot = 0
    preds = []
    logits_list = []
    y_list = []
    for xb, yb in ld["test"]:
        xb = xb.to(DEV, non_blocking=True)
        yb = yb.to(DEV, non_blocking=True)
        out = model(xb, return_sequence=True)
        c = (out.argmax(-1) == yb).float()
        ok = c.sum(0) if ok is None else ok + c.sum(0)
        tot += yb.size(0)
        preds.append(c)
        logits_list.append(out)
        y_list.append(yb)

    acc = (ok / max(1, tot) * 100.0).cpu().numpy()
    correct = torch.cat(preds, 0)
    logits = torch.cat(logits_list, 0)
    y_all = torch.cat(y_list, 0)
    shift = int(ld["shift"])
    T = int(ld["T"])

    res: Dict[str, Any] = {
        "overall": float(acc[2:].mean()),
        "pre": float(acc[4:shift].mean()),
        "shock": float(acc[shift:shift + 2].mean()),
        "post": float(acc[shift + 2:].mean()),
        "acc_per_t": [float(v) for v in acc.tolist()],
    }

    if task_name in ("QA", "QB"):
        lag_idx = ld["test_lags"].to(correct.device)
        for li, rname in enumerate(ld["regimes"]):
            m_post = lag_idx[:, shift + 2:] == li
            res[f"{rname}_post"] = float(correct[:, shift + 2:][m_post].mean().item() * 100.0) if m_post.any() else float("nan")
            m_all = lag_idx[:, 2:] == li
            res[f"{rname}_all"] = float(correct[:, 2:][m_all].mean().item() * 100.0) if m_all.any() else float("nan")

    if task_name == "QA":
        echo = get_qa_test_echo_targets()
        probs = F.softmax(logits, dim=-1)
        pred_cls = logits.argmax(-1)
        yt = echo["y_true"]
        ys_lag = echo["y_stale_lag"]
        ys_inter = echo["y_inter"]

        stale_prob_t: List[float] = []
        stale_hit_t: List[float] = []
        inter_prob_t: List[float] = []
        for t in range(T):
            m_st = ys_lag[:, t] != yt[:, t]
            if m_st.any():
                p_st = probs[m_st, t].gather(1, ys_lag[m_st, t].unsqueeze(1)).squeeze(1)
                h_st = (pred_cls[m_st, t] == ys_lag[m_st, t]).float()
                stale_prob_t.append(float(p_st.mean().item() * 100.0))
                stale_hit_t.append(float(h_st.mean().item() * 100.0))
            else:
                stale_prob_t.append(0.0)
                stale_hit_t.append(0.0)

            m_in = ys_inter[:, t] != yt[:, t]
            if m_in.any():
                p_in = probs[m_in, t].gather(1, ys_inter[m_in, t].unsqueeze(1)).squeeze(1)
                inter_prob_t.append(float(p_in.mean().item() * 100.0))
            else:
                inter_prob_t.append(0.0)

        res["stale_echo_prob_per_t"] = stale_prob_t
        res["stale_echo_hit_per_t"] = stale_hit_t
        res["inter_echo_prob_per_t"] = inter_prob_t
        res["post_stale_prob"] = float(np.mean(stale_prob_t[shift:]))

    if task_name == "QC":
        ab_t = ld["test_ab"].to(DEV)
        res["acc_t8"] = float(acc[8:].mean())
        res["s_chsh"] = float(compute_chsh_score(logits, ab_t, y_all, start_t=8))
        # Per-timestep empirical CHSH score across t = 0..T-1
        chsh_per_t: List[float] = []
        for t in range(T):
            s_t = compute_chsh_score(logits[:, t:t + 1, :], ab_t[:, t:t + 1, :], y_all[:, t:t + 1], start_t=0)
            chsh_per_t.append(float(s_t))
        res["s_chsh_per_t"] = chsh_per_t

    return res


def fit_one(
    task_name: str,
    cond: str,
    target: int,
    lr: float,
    seed: int,
    epochs: int = DEFAULT_EPOCHS,
    val_every: int = DEFAULT_VAL_EVERY,
    track_traj: bool = False,
) -> Tuple[nn.Module, float, List[float]]:
    ld = get_loaders(task_name)
    set_seed(seed)
    model = make_model(cond=cond, task_name=task_name, target=target)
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
    task_name: str,
    cond: str,
    lr: float,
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
        seed=seed,
        epochs=epochs,
        val_every=val_every,
        track_traj=True,
    )
    rec = eval_stream_test(model, task_name, ld)
    rec["val"] = float(best_val)
    rec["val_traj"] = val_traj
    rec.update(measure_spinor_coherence(model, ld, max_hops=6))
    del model
    free_cuda()
    return rec


def ckpt_path_for(scale_tag: str, task_name: str, cond: str) -> Path:
    return RESULTS / f"exp31_{scale_tag}_{task_name}_{cond}.json"


def run_single_job(
    scale_tag: str,
    task_name: str,
    cond: str,
    logger: Optional[MarathonLogger] = None,
) -> Dict[str, Any]:
    assert scale_tag in BUDGET_MAP, f"Unknown scale: {scale_tag}"
    assert task_name in TASKS, f"Unknown task: {task_name}"
    assert cond in CONDS, f"Unknown cond: {cond}"

    target = BUDGET_MAP[scale_tag]
    ld = get_loaders(task_name)
    probe = make_model(cond=cond, task_name=task_name, target=target)
    n_params = count_params(probe)
    macs = model_macs_v7(probe, T=int(ld["T"]), per_step_readout=True)
    del probe
    free_cuda()

    err = abs(n_params - target) / float(target)
    assert err <= 0.01, f"Param budget mismatch for {scale_tag}/{task_name}/{cond}: {n_params} vs {target}"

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
        "primary_metric": "overall",
    }
    log = logger if logger is not None else MarathonLogger(LOG_PATH)
    return run_condition_resumable(
        ckpt_path=ckpt_path_for(scale_tag, task_name, cond),
        val_fn=lambda lr, _s0, vs: fit_one(task_name, cond, target, lr, vs, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY, False)[1],
        test_fn=lambda lr, _s0, sd: evaluate_seed(scale_tag, target, task_name, cond, lr, sd, DEFAULT_EPOCHS, DEFAULT_VAL_EVERY),
        has_sigma=False,
        cond_name=f"{scale_tag}/{task_name}/{SHORT[cond]}",
        meta=meta,
        val_seeds=VAL_SEEDS,
        test_seeds=SEEDS_10,
        lr_grid=LR_GRID,
        higher_is_better=True,
        logger=log,
        summary_metric="overall",
    )


def run_smoke_worker(scale_tag: str, task_name: str, cond: str, out_json: Path) -> None:
    """Internal worker used by --smoke to verify run_job_queue_parallel without touching main results."""
    t0 = time.time()
    target = BUDGET_MAP[scale_tag]
    rec = evaluate_seed(scale_tag, target, task_name, cond, lr=1e-2, seed=42, epochs=2, val_every=2)
    payload = {
        "scale": scale_tag,
        "task": task_name,
        "cond": cond,
        "overall": float(rec["overall"]),
        "elapsed_sec": round(time.time() - t0, 2),
    }
    atomic_write_json(out_json, payload)
    print(f"[smoke-worker] {scale_tag}/{task_name}/{SHORT[cond]} overall={payload['overall']:.2f} ({payload['elapsed_sec']:.2f}s)")


def run_smoke(logger: MarathonLogger) -> None:
    logger.log("EXP31 SMOKE TEST START (30 param budgets + 2-ep GPU run + 2-worker parallel test)", to_stdout=True)

    # 1. Verify all 30 parameter budgets (+/- 1.0%)
    for scale_tag, target in BUDGETS:
        for task_name in TASKS:
            ld = get_loaders(task_name)
            for cond in CONDS:
                m = make_model(cond, task_name, target)
                n_p = count_params(m)
                mac = model_macs_v7(m, T=int(ld["T"]), per_step_readout=True)
                del m
                err = abs(n_p - target) / float(target)
                assert err <= 0.01, f"Budget error {scale_tag}/{task_name}/{cond}: {n_p} ({err:.4f})"
                assert mac > 0.0
    free_cuda()
    logger.log("  [smoke] All 30 parameter budgets within +/-1.0% OK", to_stdout=True)

    # 2. Run 1 quick 2-epoch smoke job (8K QC Q5)
    t0 = time.time()
    rec = evaluate_seed("8K", 8000, "QC", "Q5_SQubit_ContextualPauli_Static3D", lr=1e-2, seed=42, epochs=2, val_every=2)
    assert math.isfinite(rec["overall"]) and math.isfinite(rec["s_chsh"])
    assert len(rec["relay_coherence_k"]) == 7 and len(rec["s_chsh_per_t"]) == 20
    logger.log(
        f"  [smoke] 8K/QC/Q5 2-ep: overall={rec['overall']:.2f}% S_CHSH={rec['s_chsh']:.3f} ({time.time() - t0:.2f}s)",
        to_stdout=True,
    )

    # 3. Verify run_job_queue_parallel on 2 tiny smoke jobs without touching main result files
    smoke_a = RESULTS / "_smoke_exp31_a.json"
    smoke_b = RESULTS / "_smoke_exp31_b.json"
    for p in (smoke_a, smoke_b):
        if p.exists():
            p.unlink()

    try:
        jobs = [
            ["--smoke-worker", "8K", "QA", "Q2_ClassicalCosWave_Static3D", "--smoke-out", str(smoke_a)],
            ["--smoke-worker", "8K", "QB", "Q4_SQubit_Spinor_Born_Static3D", "--smoke-out", str(smoke_b)],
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
            f"  [smoke] parallel dispatcher OK: A={da['overall']:.2f}% B={db['overall']:.2f}%",
            to_stdout=True,
        )
    finally:
        for p in (smoke_a, smoke_b):
            if p.exists():
                p.unlink()

    logger.log("EXP31 SMOKE TEST PASS", to_stdout=True)


def _probe_exp31_scale_vram(scale_tag: str, hard_max: int, logger: MarathonLogger) -> Dict[str, Any]:
    target = BUDGET_MAP[scale_tag]
    ld = get_loaders("QB")
    xb, yb = next(iter(ld["train"]))

    def _step() -> None:
        m = make_model("Q5_SQubit_ContextualPauli_Static3D", "QB", target)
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
        label=f"Exp31-{scale_tag}",
    )


def run_parallel_training(logger: MarathonLogger) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    avail_gb = get_windows_avail_commit_gb()
    logger.log(
        f"=== Exp 31 Step 1: VRAM-Capped Parallel GPU Training (avail_commit={avail_gb:.2f} GB, cap<=12.5 GB) ===",
        to_stdout=True,
    )

    for scale_tag, _ in BUDGETS:
        jobs: List[List[str]] = []
        skipped = 0
        for task_name in TASKS:
            for cond in CONDS:
                p = ckpt_path_for(scale_tag, task_name, cond)
                if p.exists():
                    try:
                        with open(p, "r", encoding="utf-8") as f:
                            st = json.load(f)
                        if st.get("completed") and len(st.get("seeds", [])) >= len(SEEDS_10):
                            skipped += 1
                            continue
                    except Exception:
                        pass
                jobs.append(["--single-job", scale_tag, task_name, cond])

        logger.log(
            f"[Exp 31 {scale_tag}] Pending jobs: {len(jobs)} / 15 (skipped complete: {skipped})",
            to_stdout=True,
        )
        if not jobs:
            continue

        # Enforce max_workers = 2 strictly on Exp 31 24K (and <= 3 on 8K), verified against 12.0 GB VRAM probe
        hard_max = 2 if scale_tag == "24K" else 3
        probe_info = _probe_exp31_scale_vram(scale_tag, hard_max=hard_max, logger=logger)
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
    logger.log("=== Exp 31 Step 1 Complete ===", to_stdout=True)


@torch.no_grad()
def run_idle_gpu_benchmark_pass(logger: MarathonLogger) -> Dict[str, Any]:
    """
    Step 2: Strict Single-Process Idle-GPU Pass AFTER all parallel workers have exited.
    Verifies CUDAGraph bit-exact replay (max_abs_diff == 0.0) and measures uncontested
    Eager & CUDA Graph ms/batch + Peak VRAM (MB) across Q1..Q5 (8K & 24K).
    """
    free_cuda()
    logger.log("=== Exp 31 Step 2: Strict Single-Process Idle-GPU Latency & CUDAGraph Pass ===", to_stdout=True)

    if not torch.cuda.is_available():
        logger.log("[idle-gpu] CUDA unavailable; skipping GPU timing", to_stdout=True)
        return {"cuda_available": False}

    # Measure on representative QC stream (B=256, T=20, d_in=10) and QA (B=256, T=22, d_in=14)
    bench_out: Dict[str, Any] = {"cuda_available": True, "batch_size": 256, "scales": {}}

    for scale_tag, target in BUDGETS:
        scale_rec: Dict[str, Any] = {}
        ld_qa = get_loaders("QA")
        xb_qa, _ = next(iter(ld_qa["test"]))
        xb_qa = xb_qa[:256].to(DEV).contiguous()

        for cond in CONDS:
            m = make_model(cond, "QA", target).eval()
            eager_ms = time_ms(m, xb_qa, n_warmup=5, n_iters=20, return_sequence=True)
            vram_mb = measure_peak_vram_mb(m, xb_qa, return_sequence=True)

            y_ref = m(xb_qa, return_sequence=True).clone()
            cg = CUDAGraphV7Wrapper(m, xb_qa, return_sequence=True)
            y_cg = cg(xb_qa).clone()
            diff = float((y_ref - y_cg).abs().max().item())
            cg_ms = time_ms(cg, xb_qa, n_warmup=5, n_iters=20)
            bit_exact = bool(diff == 0.0)
            assert bit_exact, f"CUDAGraph non-exact on {scale_tag}/QA/{cond}: max_abs_diff={diff}"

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
                f"  [idle-gpu {scale_tag} QA] {SHORT[cond]}: eager={eager_ms:.3f}ms cg={cg_ms:.3f}ms "
                f"({eager_ms / max(1e-6, cg_ms):.2f}x) vram={vram_mb:.1f}MB diff={diff:.1e}",
                to_stdout=True,
            )
            del cg, m, y_ref, y_cg
            free_cuda()
        bench_out["scales"][scale_tag] = scale_rec

    # Also verify CUDAGraph bit-exactness on Q4 & Q5 for QB and QC at both scales
    qc_cg: Dict[str, Any] = {}
    for scale_tag, target in BUDGETS:
        for tname in ("QB", "QC"):
            ld_t = get_loaders(tname)
            xb_t, _ = next(iter(ld_t["test"]))
            xb_t = xb_t[:256].to(DEV).contiguous()
            for cond in ("Q4_SQubit_Spinor_Born_Static3D", "Q5_SQubit_ContextualPauli_Static3D"):
                m = make_model(cond, tname, target).eval()
                y_ref = m(xb_t, return_sequence=True).clone()
                cg = CUDAGraphV7Wrapper(m, xb_t, return_sequence=True)
                y_cg = cg(xb_t).clone()
                diff = float((y_ref - y_cg).abs().max().item())
                assert diff == 0.0, f"CUDAGraph non-exact on {scale_tag}/{tname}/{cond}: diff={diff}"
                qc_cg[f"{scale_tag}_{tname}_{SHORT[cond]}"] = {"max_abs_diff": diff, "bit_exact": True}
                del cg, m, y_ref, y_cg
                free_cuda()
    bench_out["extra_cudagraph_checks"] = qc_cg
    logger.log("[idle-gpu] All Idle-GPU latency and CUDAGraph bit-exact checks PASS", to_stdout=True)
    return bench_out


def _task_metrics(task_name: str) -> List[str]:
    base = ["overall", "pre", "shock", "post", "mean_delay", "delay_spread"]
    if task_name == "QA":
        return base + ["reg0_2_3_post", "reg1_4_5_post", "post_stale_prob"]
    if task_name == "QB":
        return base + ["pair0_2_6_post", "pair1_3_9_post", "pair2_4_11_post"]
    return base + ["acc_t8", "s_chsh"]


def aggregate(logger: Optional[MarathonLogger] = None, idle_gpu_bench: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    raw: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for scale_tag, _ in BUDGETS:
        for task_name in TASKS:
            for cond in CONDS:
                p = ckpt_path_for(scale_tag, task_name, cond)
                if not p.exists():
                    raise FileNotFoundError(f"Missing checkpoint: {p}")
                with open(p, "r", encoding="utf-8") as f:
                    st = json.load(f)
                assert len(st.get("seeds", [])) == len(SEEDS_10), f"Incomplete seeds in {p}"
                raw[(scale_tag, task_name, cond)] = st

    if idle_gpu_bench is None:
        # Preserve existing idle_gpu benchmark if re-plotting, or run fresh idle-GPU pass
        prev_sum = RESULTS / "exp31_squbit_spinor_interference.json"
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
        tasks_out: Dict[str, Any] = {}
        for task_name in TASKS:
            metrics = _task_metrics(task_name)
            per_seed: Dict[str, Dict[str, List[float]]] = {}
            desc: Dict[str, Dict[str, Dict[str, float]]] = {}
            hparams: Dict[str, Dict[str, Any]] = {}
            val_trajs: Dict[str, Dict[str, Any]] = {}
            coherence_curves: Dict[str, Any] = {}
            qa_trajectories: Dict[str, Any] = {}
            qc_trajectories: Dict[str, Any] = {}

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

                rel_mat = np.array([r["relay_coherence_k"] for r in seeds_sorted], dtype=np.float64)
                op_mat = np.array([r["op_coherence_k"] for r in seeds_sorted], dtype=np.float64)
                coherence_curves[cond] = {
                    "hops": list(range(rel_mat.shape[1])),
                    "relay_mean": rel_mat.mean(axis=0).tolist(),
                    "relay_sd": rel_mat.std(axis=0, ddof=1).tolist(),
                    "op_mean": op_mat.mean(axis=0).tolist(),
                    "op_sd": op_mat.std(axis=0, ddof=1).tolist(),
                    "eta_mean": float(np.mean([r.get("eta_mean", 0.0) for r in seeds_sorted])),
                }

                if task_name == "QA":
                    acc_t = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
                    st_prob_t = np.array([r["stale_echo_prob_per_t"] for r in seeds_sorted], dtype=np.float64)
                    st_hit_t = np.array([r["stale_echo_hit_per_t"] for r in seeds_sorted], dtype=np.float64)
                    in_prob_t = np.array([r["inter_echo_prob_per_t"] for r in seeds_sorted], dtype=np.float64)
                    qa_trajectories[cond] = {
                        "acc_mean": acc_t.mean(0).tolist(),
                        "acc_sd": acc_t.std(0, ddof=1).tolist(),
                        "stale_prob_mean": st_prob_t.mean(0).tolist(),
                        "stale_prob_sd": st_prob_t.std(0, ddof=1).tolist(),
                        "stale_hit_mean": st_hit_t.mean(0).tolist(),
                        "stale_hit_sd": st_hit_t.std(0, ddof=1).tolist(),
                        "inter_prob_mean": in_prob_t.mean(0).tolist(),
                        "inter_prob_sd": in_prob_t.std(0, ddof=1).tolist(),
                    }

                if task_name == "QC":
                    acc_t = np.array([r["acc_per_t"] for r in seeds_sorted], dtype=np.float64)
                    chsh_t = np.array([r["s_chsh_per_t"] for r in seeds_sorted], dtype=np.float64)
                    qc_trajectories[cond] = {
                        "acc_mean": acc_t.mean(0).tolist(),
                        "acc_sd": acc_t.std(0, ddof=1).tolist(),
                        "s_chsh_mean": chsh_t.mean(0).tolist(),
                        "s_chsh_sd": chsh_t.std(0, ddof=1).tolist(),
                    }

            tests: Dict[str, Dict[str, Any]] = {}
            for m in metrics:
                fam: Dict[str, Dict[str, Any]] = {}
                margin = 0.04 if m == "s_chsh" else 1.0
                for a, b, label in CONTRASTS:
                    res = paired_test_v7(per_seed[a][m], per_seed[b][m], tost_margin=margin)
                    res["label"] = label
                    res["a"] = a
                    res["b"] = b
                    fam[f"{a}__vs__{b}"] = res
                add_holm(fam, key="p_t", out_key="p_holm")
                add_holm(fam, key="p_pm", out_key="p_pm_holm")
                tests[m] = fam

            tasks_out[task_name] = {
                "primary_metric": "overall",
                "metrics": metrics,
                "hparams": hparams,
                "per_seed": per_seed,
                "desc": desc,
                "tests": tests,
                "val_trajs": val_trajs,
                "coherence_curves": coherence_curves,
            }
            if task_name == "QA":
                tasks_out[task_name]["qa_trajectories"] = qa_trajectories
            if task_name == "QC":
                tasks_out[task_name]["qc_trajectories"] = qc_trajectories

        scales_out[scale_tag] = {
            "budget_target": int(target),
            "tasks": tasks_out,
        }

    summary = {
        "experiment": "exp31_squbit_spinor_interference",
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
    atomic_write_json(RESULTS / "exp31_squbit_spinor_interference.json", summary)
    if logger is not None:
        logger.log("Saved results/exp31_squbit_spinor_interference.json", to_stdout=True)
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

    fig = plt.figure(figsize=(20.2, 12.2))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.33)

    # (a) Task Q-A Multi-Hop Relay & Echo Cancellation
    _plot_task_bars(
        fig.add_subplot(gs[0, 0]),
        summary,
        "QA",
        "overall",
        "(a) Task Q-A: Multi-Hop Relay & Echo Cancellation (t>=2)",
        "Accuracy (%)",
    )

    # (b) Task Q-B Deep Multi-Lag XOR Parity
    _plot_task_bars(
        fig.add_subplot(gs[0, 1]),
        summary,
        "QB",
        "overall",
        "(b) Task Q-B: Deep Multi-Lag XOR Parity (t>=2)",
        "Accuracy (%)",
    )

    # (c) Task Q-C CHSH Non-Commutative Contextual Binding accuracy & S_CHSH
    ax_c = fig.add_subplot(gs[0, 2])
    x = np.arange(len(CONDS))
    w = 0.36
    d8c = summary["scales"]["8K"]["tasks"]["QC"]
    d24c = summary["scales"]["24K"]["tasks"]["QC"]
    m8c = [d8c["desc"][c]["overall"]["mean"] for c in CONDS]
    s8c = [d8c["desc"][c]["overall"]["sd"] for c in CONDS]
    m24c = [d24c["desc"][c]["overall"]["mean"] for c in CONDS]
    s24c = [d24c["desc"][c]["overall"]["sd"] for c in CONDS]
    colors_bar = [COLS[SHORT[c]] for c in CONDS]

    ax_c.bar(x - w / 2, m8c, w, yerr=s8c, color=colors_bar, edgecolor="k", capsize=3, alpha=0.50, hatch="//", label="Acc 8K")
    ax_c.bar(x + w / 2, m24c, w, yerr=s24c, color=colors_bar, edgecolor="k", capsize=3, alpha=0.90, label="Acc 24K")
    lo_c = min(min(m8c), min(m24c))
    ymin_c = max(40.0, lo_c - 10.0)
    ymax_c = 107.0
    ax_c.set_ylim(ymin_c, ymax_c)
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([SHORT[c] for c in CONDS], fontweight="bold")
    ax_c.set_ylabel("Accuracy (%, t>=2)")
    ax_c.set_title("(c) Task Q-C: CHSH Contextual Binding & S_CHSH", fontweight="bold")
    ax_c.grid(axis="y", ls="--", alpha=0.35)

    # Overlay S_CHSH on twin axis aligned so S_CHSH = (acc - 50) / 12.5 -> acc = 50 + 12.5 * S_CHSH
    ax_s = ax_c.twinx()
    s_lo = (ymin_c - 50.0) / 12.5
    s_hi = (ymax_c - 50.0) / 12.5
    ax_s.set_ylim(s_lo, s_hi)
    s8_vals = [d8c["desc"][c]["s_chsh"]["mean"] for c in CONDS]
    s24_vals = [d24c["desc"][c]["s_chsh"]["mean"] for c in CONDS]
    ax_s.scatter(x - w / 2, s8_vals, marker="D", s=34, color="#FFFFFF", edgecolor="#1B2631", linewidths=1.3, zorder=6, label="S_CHSH 8K")
    ax_s.scatter(x + w / 2, s24_vals, marker="*", s=78, color="#F1C40F", edgecolor="#1B2631", linewidths=0.9, zorder=6, label="S_CHSH 24K")
    ax_s.axhline(2.0, color="#34495E", ls="--", lw=1.0, alpha=0.75)
    ax_s.text(len(CONDS) - 0.52, 2.06, "S=2.0", fontsize=7.6, color="#34495E", fontweight="bold", ha="right")
    ax_s.set_ylabel("Empirical S_CHSH [0, 4]", color="#1B2631")

    h1, l1 = ax_c.get_legend_handles_labels()
    h2, l2 = ax_s.get_legend_handles_labels()
    ax_c.legend(h1 + h2, l1 + l2, loc="upper left", ncol=1, fontsize=7.0, framealpha=0.94)

    # (d) Paired Holm-adjusted forest plot
    ax_d = fig.add_subplot(gs[1, 0])
    rows_spec = [
        ("Q-A (8K)", "8K", "QA", "overall"),
        ("Q-A (24K)", "24K", "QA", "overall"),
        ("Q-B (8K)", "8K", "QB", "overall"),
        ("Q-B (24K)", "24K", "QB", "overall"),
        ("Q-C (8K)", "8K", "QC", "overall"),
        ("Q-C (24K)", "24K", "QC", "overall"),
    ]
    forest_contrasts = [
        ("Q4_SQubit_Spinor_Born_Static3D__vs__Q2_ClassicalCosWave_Static3D", "Q4 - Q2 (Born vs CosWave)", "#8E44AD", +0.52, "bottom", +0.05),
        ("Q5_SQubit_ContextualPauli_Static3D__vs__Q2_ClassicalCosWave_Static3D", "Q5 - Q2 (Pauli vs CosWave)", "#C0392B", +0.18, "bottom", +0.05),
        ("Q4_SQubit_Spinor_Born_Static3D__vs__Q3_UnitarySpinor_LinearReadout", "Q4 - Q3 (Born vs LinSpinor)", "#2980B9", -0.18, "top", -0.05),
        ("Q5_SQubit_ContextualPauli_Static3D__vs__Q4_SQubit_Spinor_Born_Static3D", "Q5 - Q4 (Pauli vs Born)", "#16A085", -0.52, "top", -0.05),
    ]
    ys = np.arange(len(rows_spec))[::-1].astype(float) * 1.95
    texts = []
    for ckey, clabel, col, yoff, t_va, t_dy in forest_contrasts:
        for ri, (_, skey, tname, mkey) in enumerate(rows_spec):
            tr = summary["scales"][skey]["tasks"][tname]["tests"][mkey][ckey]
            diff = float(tr["mean_diff"])
            lo, hi = tr["ci95"] if tr["ci95"] else (diff, diff)
            yy = ys[ri] + yoff
            ax_d.errorbar(
                diff,
                yy,
                xerr=[[max(0.0, diff - lo)], [max(0.0, hi - diff)]],
                fmt="o",
                ms=4.0,
                lw=1.3,
                capsize=2.2,
                color=col,
                label=clabel if ri == 0 else None,
                zorder=3,
            )
            star = _sig_star(float(tr["p_holm"]))
            texts.append(
                ax_d.text(
                    diff,
                    yy + t_dy,
                    f"{diff:+.2f}{star}",
                    fontsize=6.5,
                    color=col,
                    ha="center",
                    va=t_va,
                    fontweight="bold" if star else "normal",
                    bbox=dict(boxstyle="round,pad=0.03", fc="white", ec="none", alpha=0.82),
                    zorder=5,
                )
            )
    ax_d.axvline(0.0, color="k", lw=0.9, ls="-")
    ax_d.set_yticks(ys)
    ax_d.set_yticklabels([r[0] for r in rows_spec], fontweight="bold", fontsize=8.8)
    ax_d.set_xlim(-32.5, 16.5)
    ax_d.set_ylim(-1.05, ys[0] + 1.05)
    ax_d.set_xlabel("Paired Accuracy Difference (pt, 95% CI)")
    ax_d.set_title("(d) Paired Holm-Adjusted Effects (* p_holm<0.05)", fontweight="bold")
    ax_d.legend(loc="upper left", fontsize=7.0, framealpha=0.94)
    ax_d.grid(axis="x", ls="--", alpha=0.35)
    adjust_text(
        texts,
        ax=ax_d,
        only_move={"texts": "x"},
        expand=(1.08, 1.02),
        force_text=(0.35, 0.0),
    )

    # (e) Complex Bloch spinor multi-hop phase coherence preservation vs Q2 real cosine decay
    ax_e = fig.add_subplot(gs[1, 1])
    coh_src = summary["scales"]["24K"]["tasks"]["QA"]["coherence_curves"]
    coh_tag = "24K"
    plot_coh_conds = [
        ("Q2_ClassicalCosWave_Static3D", "Q2 Real cos(phi) decay", COLS["Q2"], "--s"),
        ("Q3_UnitarySpinor_LinearReadout", "Q3 Unitary Spinor (eta=0)", COLS["Q3"], "-.^"),
        ("Q4_SQubit_Spinor_Born_Static3D", "Q4 S-Qubit Spinor+Born", COLS["Q4"], "-o"),
        ("Q5_SQubit_ContextualPauli_Static3D", "Q5 Ctx-Pauli Spinor", COLS["Q5"], "-D"),
    ]
    n_s = float(len(SEEDS_10))
    coh_texts = []
    for cname, clab, col, fmt in plot_coh_conds:
        cc = coh_src[cname]
        hops = np.array(cc["hops"], dtype=float)
        mn = np.array(cc["relay_mean"], dtype=float)
        se = np.array(cc["relay_sd"], dtype=float) / math.sqrt(n_s)
        lbl = f"{clab} (eta={cc['eta_mean']:.3f})" if "Q4" in cname or "Q5" in cname else clab
        ax_e.plot(hops, mn, fmt, ms=4.8, lw=1.9, color=col, label=lbl, zorder=4)
        ax_e.fill_between(hops, np.clip(mn - se, 0.0, 1.1), np.clip(mn + se, 0.0, 1.1), color=col, alpha=0.14, zorder=2)
        coh_texts.append(
            ax_e.text(
                hops[-1] + 0.08,
                mn[-1],
                f"{SHORT[cname]}:{mn[-1]:.2f}",
                fontsize=7.3,
                color=col,
                fontweight="bold",
                va="center",
            )
        )
    ax_e.set_xlim(-0.1, 6.95)
    ax_e.set_ylim(0.0, 1.08)
    ax_e.set_xticks(range(7))
    ax_e.set_xlabel("Relay Hop Count k")
    ax_e.set_ylabel("Normalized Spinor / Wave Modulus")
    ax_e.set_title(f"(e) Multi-Hop Phase Coherence Preservation ({coh_tag} Q-A)", fontweight="bold")
    ax_e.legend(loc="lower left", fontsize=7.3, framealpha=0.94)
    ax_e.grid(ls="--", alpha=0.35)
    adjust_text(
        coh_texts,
        ax=ax_e,
        only_move={"texts": "y"},
        expand=(1.02, 1.12),
        force_text=(0.0, 0.35),
    )

    # (f) Post-switch stale-echo (Q-A) & contextual correlation S_CHSH(t) (Q-C) trajectory
    sub_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 2], hspace=0.52)
    ax_f1 = fig.add_subplot(sub_gs[0, 0])
    ax_f2 = fig.add_subplot(sub_gs[1, 0])

    qa_traj = summary["scales"]["24K"]["tasks"]["QA"]["qa_trajectories"]
    ts_qa = np.arange(11, 22)
    for cname, fmt in [
        ("Q1_PosSoftmax_Static3D", ":v"),
        ("Q2_ClassicalCosWave_Static3D", "--s"),
        ("Q3_UnitarySpinor_LinearReadout", "-.^"),
        ("Q4_SQubit_Spinor_Born_Static3D", "-o"),
        ("Q5_SQubit_ContextualPauli_Static3D", "-D"),
    ]:
        mn = np.array(qa_traj[cname]["stale_prob_mean"][11:], dtype=float)
        se = np.array(qa_traj[cname]["stale_prob_sd"][11:], dtype=float) / math.sqrt(n_s)
        ax_f1.plot(ts_qa, mn, fmt, ms=3.8, lw=1.6, color=COLS[SHORT[cname]], label=SHORT[cname])
        ax_f1.fill_between(ts_qa, mn - se, mn + se, color=COLS[SHORT[cname]], alpha=0.12)
    ax_f1.set_xticks(ts_qa)
    ax_f1.set_ylabel("Stale Prob (%)")
    ax_f1.set_title("(f1) Q-A Post-Switch Stale-Echo Prob (24K, switch t=11)", fontweight="bold", fontsize=9.2)
    ax_f1.legend(loc="upper right", ncol=5, fontsize=6.8, framealpha=0.92)
    ax_f1.grid(ls="--", alpha=0.35)

    qc_traj = summary["scales"]["24K"]["tasks"]["QC"]["qc_trajectories"]
    ts_qc = np.arange(8, 20)
    for cname, fmt in [
        ("Q1_PosSoftmax_Static3D", ":v"),
        ("Q2_ClassicalCosWave_Static3D", "--s"),
        ("Q3_UnitarySpinor_LinearReadout", "-.^"),
        ("Q4_SQubit_Spinor_Born_Static3D", "-o"),
        ("Q5_SQubit_ContextualPauli_Static3D", "-D"),
    ]:
        mn = np.array(qc_traj[cname]["s_chsh_mean"][8:], dtype=float)
        se = np.array(qc_traj[cname]["s_chsh_sd"][8:], dtype=float) / math.sqrt(n_s)
        ax_f2.plot(ts_qc, mn, fmt, ms=3.8, lw=1.6, color=COLS[SHORT[cname]], label=SHORT[cname])
        ax_f2.fill_between(ts_qc, mn - se, mn + se, color=COLS[SHORT[cname]], alpha=0.12)
    ax_f2.axhline(2.0, color="#34495E", ls="--", lw=0.9, alpha=0.75)
    ax_f2.axvline(10, color="#7F8C8D", ls=":", lw=1.0)
    ax_f2.set_xticks(ts_qc)
    ax_f2.set_xlabel("Timestep t (Q-C lag switch at t=10)")
    ax_f2.set_ylabel("S_CHSH(t)")
    ax_f2.set_ylim(-0.1, 4.35)
    ax_f2.set_title("(f2) Q-C Contextual Correlation S_CHSH(t) (24K, t>=8)", fontweight="bold", fontsize=9.2)
    ax_f2.grid(ls="--", alpha=0.35)

    fig.suptitle(
        "Exp 31 (TNN-VII): Quantum-Inspired Complex Bloch Spinor & Born Quadratic Interference (8K & 24K, 10 Seeds)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp31_tnn_v7_squbit_spinor.png"
    fig.savefig(out_png, dpi=300, bbox_inches="tight")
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
                extra = ""
                if tname == "QC":
                    d_ch = td["desc"][c]["s_chsh"]
                    extra = f" S_CHSH={d_ch['mean']:.3f}+/-{d_ch['sd']:.3f}"
                print(
                    f"  {SHORT[c]} params={hp['params']} macs={hp['macs']:.0f} lr*={hp['best_lr']:.0e} "
                    f"{pm}={d_pm['mean']:.2f}+/-{d_pm['sd']:.2f}{extra}"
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
    ap.add_argument("--smoke", action="store_true", help="Run 2-epoch smoke verification & parallel dispatcher test")
    ap.add_argument("--single-job", nargs=3, metavar=("SCALE", "TASK", "COND"), help="Run 1 (scale, task, cond) job")
    ap.add_argument("--smoke-worker", nargs=3, metavar=("SCALE", "TASK", "COND"), help=argparse.SUPPRESS)
    ap.add_argument("--smoke-out", type=str, default="", help=argparse.SUPPRESS)
    ap.add_argument("--run", action="store_true", help="Run full parallel 30-job GPU experiment + Idle-GPU pass")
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
