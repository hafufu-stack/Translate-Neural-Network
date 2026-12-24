"""
Experiment 43 (Part IX / TNN-X Verification Controls):
  (43A) 100-Epoch Survival Analysis (Online MQAR-Overwrite, T=128, n=8 seeds) comparing:
        C1_RoPE_Baseline, C2_Real_GatedDeltaNet_O1 (byte-matched real state, phi==0),
        C3_Complex_Phasor_Unified_O1 (B6 complex phase exact delta),
        C4_WaveFormer_3DOnly (no ln(1+Delta_t)), C5_WaveFormer_LagOnly_0D (no 3D dist)
        + Zero-Retraining ln(1+Delta_t) Clamp Audit on Noisy NIAH (T_train=128 -> T=128..1024, n=8 seeds),
          including C6_WaveFormer_Full_ClampProbe (full 3D + lag) & C5 (0D lag) Unclamped vs Clamped@128.
  (43B) Zero-Detection Confound Removal, Non-Zero Hardware Faults (Stuck-at-Zero, Stuck-at-Rail +2.0,
        Erratic Noise Storm N(0, 2.5^2)) & Macro-F1 Audit on ECG5000 & UCI-HAR (~24K +/- 1.0%, n=10 seeds):
        G1_DelayGRU_Raw, G2_DelayGRU_ZeroDetect_Rescaled, G3_VarDropGRU_Rescaled (p~U(0,0.6)),
        G4_TNN_Guard_ZeroDetect, G5_TNN_NeuOS_EntropyGuard (4-bit Chaos SR + zero/var/MAD-RMS health).
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import f1_score

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import (
    gen_wfb_noisy_niah,
    load_ecg5000_tensors,
    load_uci_har_tensors,
    make_loader,
    verify_v5_cache_ready,
)
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    SEEDS_10,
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
from src.tnn_v9.benchmarks_v9 import gen_a1_mqar_standard
from src.tnn_v10.exp43a_models import MODELS_43A, SHORT_43A, build_exp43a_matched
from src.tnn_v10.exp43b_neuos_guard import FAULT_MODES_43B, MODELS_43B, SHORT_43B, build_exp43b_matched

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP43_LOG = RESULTS_DIR / "exp43_v10_controls.log"
PROTOCOL_43A = "exp43a_v10_survival_clamp_v1"
PROTOCOL_43B = "exp43b_v10_neuos_guard_v1"
TARGET_43A = 128000
TARGET_43B = 24000
NIAH_LENS = [128, 256, 512, 768, 1024]
MODELS_43A_NIAH = list(MODELS_43A) + ["C6_WaveFormer_Full_ClampProbe"]
SHORT_43A_ALL = {**SHORT_43A, "C6_WaveFormer_Full_ClampProbe": "C6 WF-Full"}
TASKS_43B = ["ECG5000", "UCIHAR"]
SURV_THRESH = 90.0


def ckpt_43a(subtask: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp43a" if smoke else "exp43a"
    return RESULTS_DIR / f"{pre}_{subtask}_{variant}.json"


def ckpt_43b(dataset: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp43b" if smoke else "exp43b"
    return RESULTS_DIR / f"{pre}_{dataset}_{variant}.json"


# ==============================================================================
# Part 43A: 100-Epoch Survival Analysis & Zero-Retraining ln(1+Delta_t) Clamp
# ==============================================================================

@torch.no_grad()
def _eval_mqar_43a(model: torch.nn.Module, split: Dict[str, torch.Tensor], bs: int = 64) -> Dict[str, float]:
    model.eval()
    loader = make_loader([split["x"], split["y_target"], split["stale_target"], split["is_overwrite"]], bs, shuffle=False)
    tot_q = ok_l = tot_o = ok_o = stale_h = tot_r = ok_r = 0
    for xb, yb, sb, ob in loader:
        xb, yb, sb, ob = xb.to(DEV), yb.to(DEV), sb.to(DEV), ob.to(DEV)
        pred = model(xb).argmax(dim=-1)
        qm = yb != -100
        if qm.any():
            tot_q += int(qm.sum().item())
            ok_l += int((pred[qm] == yb[qm]).sum().item())
        om = qm & ob
        if om.any():
            tot_o += int(om.sum().item())
            ok_o += int((pred[om] == yb[om]).sum().item())
            stale_h += int((pred[om] == sb[om]).sum().item())
        rm = qm & (~ob)
        if rm.any():
            tot_r += int(rm.sum().item())
            ok_r += int((pred[rm] == yb[rm]).sum().item())
    return {
        "latest_acc": 100.0 * ok_l / max(1, tot_q),
        "overwrite_acc": 100.0 * ok_o / max(1, tot_o),
        "retained_acc": 100.0 * ok_r / max(1, tot_r),
        "stale_echo_rate": 100.0 * stale_h / max(1, tot_o),
    }


@torch.no_grad()
def _eval_niah_43a(
    model: torch.nn.Module,
    split: Dict[str, torch.Tensor],
    bs: int = 32,
    lag_clamp_max: Optional[float] = None,
) -> float:
    model.eval()
    loader = make_loader([split["x"], split["y"]], bs, shuffle=False)
    tot = ok = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEV), yb.to(DEV)
        pred = model(xb, return_last=True, lag_clamp_max=lag_clamp_max).argmax(dim=-1)
        tot += int(yb.numel())
        ok += int((pred == yb).sum().item())
    return 100.0 * ok / max(1, tot)


def train_eval_43a_survival(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp43a_matched(variant, vocab_size=64, out_dim=64, target_params=TARGET_43A, tie_embeddings=True)
    model = model.to(DEV)
    nev = 128 if smoke else 384
    val_sp = gen_a1_mqar_standard(nev, seed=9001)
    test_sp = gen_a1_mqar_standard(512 if not smoke else 128, seed=9901)

    bs = 64
    n_ep_seqs = 256 if smoke else 2048  # 32 steps/ep * 100 ep = 3,200 updates (204,800 unique online seqs!)
    steps_per_ep = math.ceil(n_ep_seqs / bs)
    total_steps = max(1, epochs * steps_per_ep)
    gamma_w_steps = max(1, int(round(0.10 * total_steps)))

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.05, min_lr_ratio=0.05)

    curve_latest: List[float] = []
    first_reach_90: Optional[int] = None
    best_val = -1.0
    best_sd = None
    global_step = 0
    diverged = False

    for ep in range(epochs):
        model.train()
        ep_sp = gen_a1_mqar_standard(n_ep_seqs, seed=seed * 10007 + ep * 131)
        loader = make_loader([ep_sp["x"], ep_sp["y_target"]], bs, shuffle=True, seed=seed + ep)
        for xb, yb in loader:
            w_sc = 0.25 + 0.75 * min(1.0, float(global_step) / float(gamma_w_steps))
            model.set_gamma_warmup(w_sc)
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb).reshape(-1, 64), yb.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            global_step += 1
        if diverged:
            break

        # Record full per-epoch survival curve (using held-out val split)
        eval_w_save = 0.25 + 0.75 * min(1.0, float(global_step) / float(gamma_w_steps))
        model.set_gamma_warmup(1.0 if ep >= int(0.10 * epochs) else eval_w_save)
        v_acc = _eval_mqar_43a(model, val_sp, bs=64)["latest_acc"]
        curve_latest.append(round(float(v_acc), 3))
        if first_reach_90 is None and v_acc >= SURV_THRESH:
            first_reach_90 = int(ep + 1)
        if v_acc >= best_val:
            best_val = v_acc
            best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    model.set_gamma_warmup(1.0)

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "diverged": bool(diverged),
        "val_best_acc": float(best_val),
        "reached_90": bool(first_reach_90 is not None),
        "time_to_90": int(first_reach_90) if first_reach_90 is not None else int(epochs + 1),
        "curve_latest": curve_latest,
    }
    if eval_test:
        te = _eval_mqar_43a(model, test_sp, bs=64)
        out.update(te)
        out["test_reached_90"] = bool(te["latest_acc"] >= SURV_THRESH)

    del model, opt, sch, best_sd
    free_cuda()
    return out


def train_eval_43a_niah_clamp(variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp43a_matched(variant, vocab_size=64, out_dim=16, target_params=TARGET_43A, tie_embeddings=False)
    model = model.to(DEV)
    ntr = 256 if smoke else 3072
    nev = 96 if smoke else 384
    tr_sp = gen_wfb_noisy_niah(ntr, seq_len=128, seed=seed * 17 + 2)
    va_sp = gen_wfb_noisy_niah(nev, seq_len=128, seed=9002)

    bs = 64
    loader = make_loader([tr_sp["x"], tr_sp["y"]], bs, shuffle=True, seed=seed)
    total_steps = max(1, epochs * len(loader))
    gamma_w_steps = max(1, int(round(0.15 * total_steps)))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 4) if not smoke else 1
    gstep = 0
    for ep in range(epochs):
        model.train()
        for xb, yb in loader:
            model.set_gamma_warmup(0.25 + 0.75 * min(1.0, float(gstep) / float(gamma_w_steps)))
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb, return_last=True), yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            gstep += 1
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            model.set_gamma_warmup(1.0)
            v = _eval_niah_43a(model, va_sp, bs=64)
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    model.set_gamma_warmup(1.0)

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_acc": float(best_val)
    }
    if eval_test:
        bs_map = {128: 64, 256: 32, 512: 16, 768: 8, 1024: 8}
        for idx, T_ev in enumerate(NIAH_LENS):
            sp_t = gen_wfb_noisy_niah(nev, seq_len=T_ev, seed=9902 + idx)
            acc_unc = _eval_niah_43a(model, sp_t, bs=bs_map[T_ev], lag_clamp_max=None)
            out[f"acc_unclamped_{T_ev}"] = float(acc_unc)
            # Zero-retraining same-checkpoint clamp test on models containing ln(1+Delta_t)
            if variant in ("C4_WaveFormer_3DOnly", "C5_WaveFormer_LagOnly_0D", "C6_WaveFormer_Full_ClampProbe"):
                acc_clp = _eval_niah_43a(model, sp_t, bs=bs_map[T_ev], lag_clamp_max=128.0)
                out[f"acc_clamped128_{T_ev}"] = float(acc_clp)
                out[f"clamp_gain_{T_ev}"] = float(acc_clp - acc_unc)

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_job_43a(subtask: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    lrs = [3e-3] if smoke else [1e-3, 3e-3]  # fast clean LR bracket (6e-3 degraded MQAR in Exp 37/42)
    epochs = 2 if smoke else (100 if subtask == "SURVIVAL" else 24)
    val_epochs = 2 if smoke else (25 if subtask == "SURVIVAL" else 12)

    vs, od, tie = (64, 64, True) if subtask == "SURVIVAL" else (64, 16, False)
    m_tmp, n_p, err = build_exp43a_matched(variant, vs, od, target_params=TARGET_43A, tie_embeddings=tie)
    m64, m1024 = round(m_tmp.state_memory_kb(64), 3), round(m_tmp.state_memory_kb(1024), 3)
    del m_tmp

    meta = {
        "protocol_tag": PROTOCOL_43A + ("_smoke" if smoke else ""),
        "subtask": subtask, "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4),
        "state_mem_kb_64": m64, "state_mem_kb_1024": m1024, "is_o1_constant": bool(abs(m1024 - m64) < 1e-6),
        "epochs": int(epochs), "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            if subtask == "SURVIVAL":
                r = train_eval_43a_survival(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
                sc = r["val_best_acc"]
            else:
                r = train_eval_43a_niah_clamp(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
                sc = r["val_acc"]
            grid[f"{lr:.0e}"] = round(float(sc), 4)
            if sc > best_v:
                best_v, best_lr = sc, lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        lr_star = float(val_info["selected"]["lr"])
        if subtask == "SURVIVAL":
            return train_eval_43a_survival(variant, seed=s, lr=lr_star, epochs=epochs, smoke=smoke)
        return train_eval_43a_niah_clamp(variant, seed=s, lr=lr_star, epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_43a(subtask, variant, smoke=smoke), meta, seeds, _run_seed, _val_select,
        logger=logger, label=f"Exp43A/{subtask}/{variant}",
    )


# ==============================================================================
# Part 43B: Non-Zero Hardware Faults (Zero / Rail +2.0 / Erratic Noise) & Macro-F1
# ==============================================================================

@torch.no_grad()
def _eval_43b(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    bs: int = 256,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(loader):
        xb = xb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 13)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": float((yp == yt).mean() * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
    }


def train_eval_43b_seed(dataset: str, variant: str, seed: int, lr: float, epochs: int, smoke: bool, eval_test: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_ecg5000_tensors(normalize=True) if dataset == "ECG5000" else load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    model, n_p, err = build_exp43b_matched(variant, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_43B)
    model = model.to(DEV)
    tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)

    if dataset == "ECG5000":
        counts = torch.bincount(y_tr, minlength=ds["n_classes"]).float().clamp(min=1.0)
        cw = (counts.sum() / counts).pow(0.35)
        cw = (cw / cw.mean()).to(DEV)
    else:
        cw = None

    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb), yb, weight=cw)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_43b(model, X_va, y_va)["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "val_acc": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }
    if eval_test:
        intact = _eval_43b(model, X_te, y_te)
        out["intact_acc"] = intact["acc"]
        out["intact_macro_f1"] = intact["macro_f1"]
        n_rep = 2 if smoke else 3
        faults: Dict[str, Dict[str, Dict[str, float]]] = {}
        for fm in FAULT_MODES_43B:
            faults[fm] = {}
            for sev in (0.30, 0.50):
                sk = f"{sev:.2f}"
                accs, f1s = [], []
                for r in range(n_rep):
                    res_r = _eval_43b(model, X_te, y_te, fault_mode=fm, fault_frac=sev, fault_seed=seed * 300 + r)
                    accs.append(res_r["acc"])
                    f1s.append(res_r["macro_f1"])
                faults[fm][sk] = {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}
        out["faults"] = faults
        out["mean_nonzero_30_acc"] = float(0.5 * (faults["stuck_at_rail"]["0.30"]["acc"] + faults["erratic_noise"]["0.30"]["acc"]))
        out["mean_nonzero_30_f1"] = float(0.5 * (faults["stuck_at_rail"]["0.30"]["macro_f1"] + faults["erratic_noise"]["0.30"]["macro_f1"]))
        out["mean_nonzero_50_acc"] = float(0.5 * (faults["stuck_at_rail"]["0.50"]["acc"] + faults["erratic_noise"]["0.50"]["acc"]))
        out["mean_nonzero_50_f1"] = float(0.5 * (faults["stuck_at_rail"]["0.50"]["macro_f1"] + faults["erratic_noise"]["0.50"]["macro_f1"]))
        out["mean_all3_50_acc"] = float(np.mean([faults[fm]["0.50"]["acc"] for fm in FAULT_MODES_43B]))
        out["mean_all3_50_f1"] = float(np.mean([faults[fm]["0.50"]["macro_f1"] for fm in FAULT_MODES_43B]))

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_job_43b(dataset: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    ds = load_ecg5000_tensors(normalize=True) if dataset == "ECG5000" else load_uci_har_tensors(normalize=True)
    seeds = [42, 137] if smoke else SEEDS_10
    epochs = 2 if smoke else 26
    val_epochs = 2 if smoke else 12
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    m_tmp, n_p, err = build_exp43b_matched(variant, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_43B)
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_43B + ("_smoke" if smoke else ""),
        "dataset": dataset, "variant": variant, "params": int(n_p), "param_err_pct": round(err, 4),
        "epochs": int(epochs), "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            r = train_eval_43b_seed(dataset, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            grid[f"{lr:.0e}"] = round(float(r["val_acc"]), 4)
            if r["val_acc"] > best_v:
                best_v, best_lr = r["val_acc"], lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        return train_eval_43b_seed(dataset, variant, seed=s, lr=float(val_info["selected"]["lr"]), epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_43b(dataset, variant, smoke=smoke), meta, seeds, _run_seed, _val_select,
        logger=logger, label=f"Exp43B/{dataset}/{variant}",
    )


def _logrank_two_sample(times_a: List[int], events_a: List[bool], times_b: List[int], events_b: List[bool]) -> Dict[str, float]:
    """Exact Mantel-Haenszel two-sample log-rank test for time-to-90% survival curves."""
    ta = np.asarray(times_a, dtype=np.float64)
    ea = np.asarray(events_a, dtype=np.bool_)
    tb = np.asarray(times_b, dtype=np.float64)
    eb = np.asarray(events_b, dtype=np.bool_)
    event_times = np.unique(np.concatenate([ta[ea], tb[eb]]))
    if len(event_times) == 0:
        return {"chi2": 0.0, "p_logrank": 1.0}
    O_a = 0.0
    E_a = 0.0
    V = 0.0
    for t in event_times:
        n_a = float((ta >= t).sum())
        n_b = float((tb >= t).sum())
        n_tot = n_a + n_b
        if n_tot <= 1.0:
            continue
        d_a = float(((ta == t) & ea).sum())
        d_b = float(((tb == t) & eb).sum())
        d_tot = d_a + d_b
        O_a += d_a
        E_a += d_tot * (n_a / n_tot)
        V += (n_a * n_b * d_tot * (n_tot - d_tot)) / (n_tot * n_tot * (n_tot - 1.0))
    if V <= 1e-12:
        return {"chi2": 0.0, "p_logrank": 1.0}
    chi2 = float(((O_a - E_a) ** 2) / V)
    p_val = float(stats.chi2.sf(chi2, df=1))
    return {"chi2": chi2, "p_logrank": p_val}


def run_idle_gpu_profile(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    logger.log("[Exp43] Running single-process Idle-GPU & CUDA Graph audit for 43A & 43B...", to_stdout=True)
    n_it = 5 if smoke else 20
    out: Dict[str, Any] = {"43A": {}, "43B": {}}
    sx_a = torch.randint(0, 256, (16, 256), device=DEV)
    for v in MODELS_43A_NIAH:
        m, np_, err = build_exp43a_matched(v, 256, 256, target_params=TARGET_43A, tie_embeddings=True)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sx_a, n_warmup=3, n_iters=n_it, try_cudagraph=True)
        mem64 = round(m.state_memory_kb(64), 3)
        mem1024 = round(m.state_memory_kb(1024), 3)
        out["43A"][v] = {
            "params": int(np_), "param_err_pct": round(err, 4),
            "state_mem_kb_64": mem64, "state_mem_kb_1024": mem1024,
            "is_o1_constant": bool(abs(mem1024 - mem64) < 1e-6), **prof,
        }
        del m
        free_cuda()

    sx_b = torch.randn(128, 128, 9, device=DEV)
    for v in MODELS_43B:
        m, np_, err = build_exp43b_matched(v, in_ch=9, n_classes=6, target_params=TARGET_43B)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sx_b, n_warmup=3, n_iters=n_it, try_cudagraph=True)
        out["43B"][v] = {"params": int(np_), "param_err_pct": round(err, 4), **prof}
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds_a = [42, 137] if smoke else SEEDS_8
    seeds_b = [42, 137] if smoke else SEEDS_10
    summary: Dict[str, Any] = {
        "experiment": "exp43_verification_controls",
        "protocol_43a": PROTOCOL_43A + ("_smoke" if smoke else ""),
        "protocol_43b": PROTOCOL_43B + ("_smoke" if smoke else ""),
        "part_43a": {"survival": {}, "niah_clamp": {}, "contrasts": {}, "logrank": {}},
        "part_43b": {"datasets": {}, "contrasts": {}},
        "idle_gpu_profile": idle_prof,
    }

    # --- 43A Survival ---
    for v in MODELS_43A:
        d = json.loads(ckpt_43a("SURVIVAL", v, smoke=smoke).read_text(encoding="utf-8"))
        rows = [d["seeds"][str(s)] for s in seeds_a]
        reach_cnt = sum(1 for r in rows if r["reached_90"])
        reach_times = [r["time_to_90"] for r in rows if r["reached_90"]]
        curves = np.array([r["curve_latest"] for r in rows], dtype=np.float64)
        summary["part_43a"]["survival"][v] = {
            "meta": d["meta"], "val_selection": d["val_selection"],
            "metrics": {
                "latest_acc": describe_series([r["latest_acc"] for r in rows]),
                "overwrite_acc": describe_series([r["overwrite_acc"] for r in rows]),
                "retained_acc": describe_series([r["retained_acc"] for r in rows]),
                "stale_echo_rate": describe_series([r["stale_echo_rate"] for r in rows]),
                "reach_90_count": int(reach_cnt),
                "reach_90_total": int(len(rows)),
                "reach_90_rate_pct": round(100.0 * reach_cnt / max(1, len(rows)), 2),
                "median_epoch_to_90": float(np.median(reach_times)) if reach_times else None,
                "mean_curve": [round(float(x), 3) for x in curves.mean(axis=0)],
                "sd_curve": [round(float(x), 3) for x in (curves.std(axis=0, ddof=1) if len(rows) > 1 else np.zeros(curves.shape[1]))],
            },
            "per_seed": {str(s): d["seeds"][str(s)] for s in seeds_a},
        }

    # --- 43A NIAH + Clamp ---
    for v in MODELS_43A_NIAH:
        d = json.loads(ckpt_43a("NIAH", v, smoke=smoke).read_text(encoding="utf-8"))
        rows = [d["seeds"][str(s)] for s in seeds_a]
        mm = {f"unclamped_{t}": describe_series([r[f"acc_unclamped_{t}"] for r in rows]) for t in NIAH_LENS}
        if f"acc_clamped128_{NIAH_LENS[-1]}" in rows[0]:
            for t in NIAH_LENS:
                mm[f"clamped128_{t}"] = describe_series([r[f"acc_clamped128_{t}"] for r in rows])
                mm[f"clamp_gain_{t}"] = describe_series([r[f"clamp_gain_{t}"] for r in rows])
        summary["part_43a"]["niah_clamp"][v] = {
            "meta": d["meta"], "val_selection": d["val_selection"], "metrics": mm,
            "per_seed": {str(s): d["seeds"][str(s)] for s in seeds_a},
        }

    def _v43a(sec: str, v: str, key: str) -> List[float]:
        return [summary["part_43a"][sec][v]["per_seed"][str(s)][key] for s in seeds_a]

    fam_surv = {
        "C3_vs_C2_ComplexVsReal": paired_test_v8(_v43a("survival", "C3_Complex_Phasor_Unified_O1", "latest_acc"), _v43a("survival", "C2_Real_GatedDeltaNet_O1", "latest_acc"), 1.0),
        "C3_vs_C1_RoPE": paired_test_v8(_v43a("survival", "C3_Complex_Phasor_Unified_O1", "latest_acc"), _v43a("survival", "C1_RoPE_Baseline", "latest_acc"), 1.0),
        "C2_vs_C1_RoPE": paired_test_v8(_v43a("survival", "C2_Real_GatedDeltaNet_O1", "latest_acc"), _v43a("survival", "C1_RoPE_Baseline", "latest_acc"), 1.0),
        "C4_3DOnly_vs_C5_LagOnly": paired_test_v8(_v43a("survival", "C4_WaveFormer_3DOnly", "latest_acc"), _v43a("survival", "C5_WaveFormer_LagOnly_0D", "latest_acc"), 1.0),
    }
    add_holm(fam_surv)
    summary["part_43a"]["contrasts"]["survival_latest"] = fam_surv

    for lbl, va, vb in [
        ("C3_vs_C2", "C3_Complex_Phasor_Unified_O1", "C2_Real_GatedDeltaNet_O1"),
        ("C3_vs_C1", "C3_Complex_Phasor_Unified_O1", "C1_RoPE_Baseline"),
        ("C2_vs_C1", "C2_Real_GatedDeltaNet_O1", "C1_RoPE_Baseline"),
        ("C4_vs_C5", "C4_WaveFormer_3DOnly", "C5_WaveFormer_LagOnly_0D"),
    ]:
        ra = summary["part_43a"]["survival"][va]["per_seed"]
        rb = summary["part_43a"]["survival"][vb]["per_seed"]
        summary["part_43a"]["logrank"][lbl] = _logrank_two_sample(
            [ra[str(s)]["time_to_90"] for s in seeds_a], [ra[str(s)]["reached_90"] for s in seeds_a],
            [rb[str(s)]["time_to_90"] for s in seeds_a], [rb[str(s)]["reached_90"] for s in seeds_a],
        )

    fam_clamp = {
        "C6_Full_Clamp128_vs_Unclamped_T1024": paired_test_v8(
            _v43a("niah_clamp", "C6_WaveFormer_Full_ClampProbe", "acc_clamped128_1024"),
            _v43a("niah_clamp", "C6_WaveFormer_Full_ClampProbe", "acc_unclamped_1024"), 1.0
        ),
        "C5_LagOnly_Clamp128_vs_Unclamped_T1024": paired_test_v8(
            _v43a("niah_clamp", "C5_WaveFormer_LagOnly_0D", "acc_clamped128_1024"),
            _v43a("niah_clamp", "C5_WaveFormer_LagOnly_0D", "acc_unclamped_1024"), 1.0
        ),
        "C3_Complex_vs_C2_Real_T1024": paired_test_v8(
            _v43a("niah_clamp", "C3_Complex_Phasor_Unified_O1", "acc_unclamped_1024"),
            _v43a("niah_clamp", "C2_Real_GatedDeltaNet_O1", "acc_unclamped_1024"), 1.0
        ),
        "C4_3DOnly_vs_C5_LagOnly_T1024": paired_test_v8(
            _v43a("niah_clamp", "C4_WaveFormer_3DOnly", "acc_unclamped_1024"),
            _v43a("niah_clamp", "C5_WaveFormer_LagOnly_0D", "acc_unclamped_1024"), 1.0
        ),
    }
    add_holm(fam_clamp)
    summary["part_43a"]["contrasts"]["niah_clamp_1024"] = fam_clamp

    # --- 43B Non-Zero Faults & Macro-F1 ---
    for ds_name in TASKS_43B:
        summary["part_43b"]["datasets"][ds_name] = {}
        for v in MODELS_43B:
            d = json.loads(ckpt_43b(ds_name, v, smoke=smoke).read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds_b]
            ms = {
                "intact_acc": describe_series([r["intact_acc"] for r in rows]),
                "intact_macro_f1": describe_series([r["intact_macro_f1"] for r in rows]),
                "mean_nonzero_30_acc": describe_series([r["mean_nonzero_30_acc"] for r in rows]),
                "mean_nonzero_30_f1": describe_series([r["mean_nonzero_30_f1"] for r in rows]),
                "mean_nonzero_50_acc": describe_series([r["mean_nonzero_50_acc"] for r in rows]),
                "mean_nonzero_50_f1": describe_series([r["mean_nonzero_50_f1"] for r in rows]),
                "mean_all3_50_acc": describe_series([r["mean_all3_50_acc"] for r in rows]),
                "mean_all3_50_f1": describe_series([r["mean_all3_50_f1"] for r in rows]),
                "faults": {
                    fm: {
                        sk: {
                            "acc": describe_series([r["faults"][fm][sk]["acc"] for r in rows]),
                            "macro_f1": describe_series([r["faults"][fm][sk]["macro_f1"] for r in rows]),
                        }
                        for sk in ("0.30", "0.50")
                    }
                    for fm in FAULT_MODES_43B
                },
            }
            summary["part_43b"]["datasets"][ds_name][v] = {
                "meta": d["meta"], "val_selection": d["val_selection"], "metrics": ms,
                "per_seed": {str(s): d["seeds"][str(s)] for s in seeds_b},
            }

        def _f43b(v: str, fm: str, sk: str, mkey: str) -> List[float]:
            return [summary["part_43b"]["datasets"][ds_name][v]["per_seed"][str(s)]["faults"][fm][sk][mkey] for s in seeds_b]

        for fm in FAULT_MODES_43B:
            for mkey in ("acc", "macro_f1"):
                fam = {
                    "G5_vs_G2_ZeroDetGRU": paired_test_v8(_f43b("G5_TNN_NeuOS_EntropyGuard", fm, "0.50", mkey), _f43b("G2_DelayGRU_ZeroDetect_Rescaled", fm, "0.50", mkey), 1.0),
                    "G5_vs_G3_VarDropGRU": paired_test_v8(_f43b("G5_TNN_NeuOS_EntropyGuard", fm, "0.50", mkey), _f43b("G3_VarDropGRU_Rescaled", fm, "0.50", mkey), 1.0),
                    "G5_vs_G4_ZeroDetTNN": paired_test_v8(_f43b("G5_TNN_NeuOS_EntropyGuard", fm, "0.50", mkey), _f43b("G4_TNN_Guard_ZeroDetect", fm, "0.50", mkey), 1.0),
                    "G2_vs_G1_ZeroDetGain": paired_test_v8(_f43b("G2_DelayGRU_ZeroDetect_Rescaled", fm, "0.50", mkey), _f43b("G1_DelayGRU_Raw", fm, "0.50", mkey), 1.0),
                }
                add_holm(fam)
                summary["part_43b"]["contrasts"][f"{ds_name}_{fm}_50_{mkey}"] = fam

    out_json = RESULTS_DIR / ("smoke_exp43_verification_controls.json" if smoke else "exp43_verification_controls.json")
    atomic_write_json(out_json, summary)

    # ==========================================================================
    # 6-Panel (2x3) Figure (PNG 300 DPI + PDF)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    cols5 = ["#4C72B0", "#DD8452", "#C44E52", "#55A868", "#8172B3"]

    # (a) 43A: 100-Epoch Online MQAR Survival Curves
    ax = axes[0, 0]
    for ci, v in enumerate(MODELS_43A):
        mm = summary["part_43a"]["survival"][v]["metrics"]
        ys = np.array(mm["mean_curve"])
        es = np.array(mm["sd_curve"])
        xs = np.arange(1, len(ys) + 1)
        ax.plot(xs, ys, lw=2.0, color=cols5[ci], label=f"{SHORT_43A[v]} ({mm['reach_90_count']}/{mm['reach_90_total']})")
        ax.fill_between(xs, np.clip(ys - es, 0, 100), np.clip(ys + es, 0, 100), color=cols5[ci], alpha=0.14)
    ax.axhline(SURV_THRESH, color="black", ls="--", lw=1.0, alpha=0.7)
    ax.set_xlabel("Training Epoch (100-Epoch Extended Horizon)")
    ax.set_ylabel("Validation Latest-Value Acc (%)")
    ax.set_title("(a) Exp 43A: 100-Ep MQAR Survival (Real vs Complex O(1))")
    ax.legend(fontsize=7.3, loc="lower right"); ax.grid(alpha=0.3)

    # (b) 43A: Zero-Retraining ln(1+Delta_t) Clamp on Noisy NIAH T=128..1024
    ax = axes[0, 1]
    clamp_series = [
        ("C2 RealDN-O1", "C2_Real_GatedDeltaNet_O1", "unclamped", "#DD8452", "-", "o"),
        ("C3 CplxPh-O1", "C3_Complex_Phasor_Unified_O1", "unclamped", "#C44E52", "-", "D"),
        ("C4 WF-3DOnly", "C4_WaveFormer_3DOnly", "unclamped", "#55A868", "--", "^"),
        ("C6 Full Unclamped", "C6_WaveFormer_Full_ClampProbe", "unclamped", "#4C72B0", ":", "s"),
        ("C6 Full Clamp@128", "C6_WaveFormer_Full_ClampProbe", "clamped128", "#1f77b4", "-", "s"),
        ("C5 0DLag Unclamped", "C5_WaveFormer_LagOnly_0D", "unclamped", "#8172B3", ":", "v"),
        ("C5 0DLag Clamp@128", "C5_WaveFormer_LagOnly_0D", "clamped128", "#6a3d9a", "-", "v"),
    ]
    for lbl, v, mode, col, ls, mk in clamp_series:
        mm = summary["part_43a"]["niah_clamp"][v]["metrics"]
        ys = [mm[f"{mode}_{t}"]["mean"] for t in NIAH_LENS]
        ax.plot(NIAH_LENS, ys, ls=ls, marker=mk, lw=1.8, color=col, label=lbl)
    ax.set_xticks(NIAH_LENS); ax.set_xlabel("Eval Length T (Train T=128)")
    ax.set_ylabel("NIAH Retrieval Acc (%)")
    ax.set_title("(b) Exp 43A: Zero-Retrain ln(1+dt) Clamp & O(1) Extrap")
    ax.legend(fontsize=6.8, loc="lower left", ncol=2); ax.grid(alpha=0.3)

    # (c) 43B: ECG5000 50%-Fault Accuracy across Zero / Rail(+2.0) / Erratic Noise
    ax = axes[0, 2]
    xp = np.arange(len(MODELS_43B))
    w = 0.25
    for fi, (fm, flbl, fcol) in enumerate([("stuck_at_zero", "Stuck-0", "#4C72B0"), ("stuck_at_rail", "Rail +2.0", "#DD8452"), ("erratic_noise", "Noise N(0,2.5)", "#C44E52")]):
        ys = [summary["part_43b"]["datasets"]["ECG5000"][v]["metrics"]["faults"][fm]["0.50"]["acc"]["mean"] for v in MODELS_43B]
        es = [summary["part_43b"]["datasets"]["ECG5000"][v]["metrics"]["faults"][fm]["0.50"]["acc"]["sd"] for v in MODELS_43B]
        ax.bar(xp + (fi - 1) * w, ys, w, yerr=es, capsize=2, color=fcol, label=flbl)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_43B[v] for v in MODELS_43B], fontsize=7.6, rotation=12)
    ax.set_ylabel("Test Accuracy (%)"); ax.set_ylim(0, 108)
    ax.set_title("(c) Exp 43B: ECG5000 50%-Fault Acc (Zero vs Non-Zero)")
    ax.legend(fontsize=7.3, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    # (d) 43B: ECG5000 50%-Fault Macro-F1 (class-imbalance sensitive!)
    ax = axes[1, 0]
    for fi, (fm, flbl, fcol) in enumerate([("stuck_at_zero", "Stuck-0", "#4C72B0"), ("stuck_at_rail", "Rail +2.0", "#DD8452"), ("erratic_noise", "Noise N(0,2.5)", "#C44E52")]):
        ys = [summary["part_43b"]["datasets"]["ECG5000"][v]["metrics"]["faults"][fm]["0.50"]["macro_f1"]["mean"] for v in MODELS_43B]
        es = [summary["part_43b"]["datasets"]["ECG5000"][v]["metrics"]["faults"][fm]["0.50"]["macro_f1"]["sd"] for v in MODELS_43B]
        ax.bar(xp + (fi - 1) * w, ys, w, yerr=es, capsize=2, color=fcol, label=flbl)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_43B[v] for v in MODELS_43B], fontsize=7.6, rotation=12)
    ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(0, 88)
    ax.set_title("(d) Exp 43B: ECG5000 50%-Fault Macro-F1 (Imbalance Audit)")
    ax.legend(fontsize=7.3, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    # (e) 43B: UCI-HAR 50%-Fault Macro-F1 across Zero / Rail(+2.0) / Erratic Noise
    ax = axes[1, 1]
    for fi, (fm, flbl, fcol) in enumerate([("stuck_at_zero", "Stuck-0", "#4C72B0"), ("stuck_at_rail", "Rail +2.0", "#DD8452"), ("erratic_noise", "Noise N(0,2.5)", "#C44E52")]):
        ys = [summary["part_43b"]["datasets"]["UCIHAR"][v]["metrics"]["faults"][fm]["0.50"]["macro_f1"]["mean"] for v in MODELS_43B]
        es = [summary["part_43b"]["datasets"]["UCIHAR"][v]["metrics"]["faults"][fm]["0.50"]["macro_f1"]["sd"] for v in MODELS_43B]
        ax.bar(xp + (fi - 1) * w, ys, w, yerr=es, capsize=2, color=fcol, label=flbl)
    ax.set_xticks(xp); ax.set_xticklabels([SHORT_43B[v] for v in MODELS_43B], fontsize=7.6, rotation=12)
    ax.set_ylabel("Macro-F1 (%)"); ax.set_ylim(0, 108)
    ax.set_title("(e) Exp 43B: UCI-HAR 50%-Fault Macro-F1 (Non-Zero Faults)")
    ax.legend(fontsize=7.3, loc="lower left"); ax.grid(axis="y", alpha=0.3)

    # (f) Paired Holm-Adjusted Contrasts (43A & 43B)
    ax = axes[1, 2]
    f_items = [
        ("43A Surv: C3 Cplx-C2 Real", summary["part_43a"]["contrasts"]["survival_latest"]["C3_vs_C2_ComplexVsReal"]),
        ("43A Clamp128 C6 T=1024", summary["part_43a"]["contrasts"]["niah_clamp_1024"]["C6_Full_Clamp128_vs_Unclamped_T1024"]),
        ("43A Clamp128 C5 T=1024", summary["part_43a"]["contrasts"]["niah_clamp_1024"]["C5_LagOnly_Clamp128_vs_Unclamped_T1024"]),
        ("43B ECG Rail50 F1: G5-G3", summary["part_43b"]["contrasts"]["ECG5000_stuck_at_rail_50_macro_f1"]["G5_vs_G3_VarDropGRU"]),
        ("43B ECG Noise50 F1: G5-G4", summary["part_43b"]["contrasts"]["ECG5000_erratic_noise_50_macro_f1"]["G5_vs_G4_ZeroDetTNN"]),
        ("43B HAR Rail50 F1: G5-G3", summary["part_43b"]["contrasts"]["UCIHAR_stuck_at_rail_50_macro_f1"]["G5_vs_G3_VarDropGRU"]),
        ("43B HAR Noise50 F1: G5-G2", summary["part_43b"]["contrasts"]["UCIHAR_erratic_noise_50_macro_f1"]["G5_vs_G2_ZeroDetGRU"]),
    ]
    yf = np.arange(len(f_items))
    for yi, (lbl, ct) in enumerate(f_items):
        dz = max(-6.0, min(6.0, ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.58, color=col, alpha=0.86)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.2)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.32)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in f_items], fontsize=7.3)
    ax.set_xlabel("Paired Cohen's d_z (+ favors proposal/clamp)")
    ax.set_title("(f) Exp 43 Holm-Adjusted Control Contrasts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 43 (TNN-X Controls): Real vs Complex DeltaNet Survival, Lag Clamp, and Non-Zero Fault Macro-F1", fontsize=12.0, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp43_verification_controls" if smoke else "exp43_verification_controls"
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)
    logger.log(f"[Exp43] Saved {out_json.name} and {stem}.png/.pdf", to_stdout=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=3, metavar=("PART", "SUBTASK", "VARIANT"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger(EXP43_LOG)

    if args.single_job:
        part, sub, var = args.single_job
        if part == "43A":
            run_job_43a(sub, var, smoke=args.smoke, logger=log)
        elif part == "43B":
            run_job_43b(sub, var, smoke=args.smoke, logger=log)
        else:
            raise ValueError(part)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_exp43a_matched("C3_Complex_Phasor_Unified_O1", 64, 64, target_params=TARGET_43A)
            m = m.to(DEV)
            xb = torch.randint(0, 64, (64, 128), device=DEV)
            yb = torch.randint(0, 64, (64, 128), device=DEV)
            F.cross_entropy(m(xb).reshape(-1, 64), yb.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp43")
        jobs: List[List[str]] = []
        s_a = [42, 137] if args.smoke else SEEDS_8
        s_b = [42, 137] if args.smoke else SEEDS_10

        for sub, mlist in [("SURVIVAL", MODELS_43A), ("NIAH", MODELS_43A_NIAH)]:
            for v in mlist:
                p = ckpt_43a(sub, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        done = d.get("meta", {}).get("protocol_tag") == (PROTOCOL_43A + ("_smoke" if args.smoke else "")) and len(d.get("seeds", {})) >= len(s_a)
                    except Exception:
                        pass
                if not done:
                    jobs.append(["--single-job", "43A", sub, v] + (["--smoke"] if args.smoke else []))

        for ds_name in TASKS_43B:
            for v in MODELS_43B:
                p = ckpt_43b(ds_name, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        done = d.get("meta", {}).get("protocol_tag") == (PROTOCOL_43B + ("_smoke" if args.smoke else "")) and len(d.get("seeds", {})) >= len(s_b)
                    except Exception:
                        pass
                if not done:
                    jobs.append(["--single-job", "43B", ds_name, v] + (["--smoke"] if args.smoke else []))

        if jobs:
            run_job_queue_parallel(
                Path(__file__), jobs, max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4, est_worker_vram_gb=vinfo["est_worker_vram_gb"], logger=log,
            )

    if args.plot:
        free_cuda()
        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
