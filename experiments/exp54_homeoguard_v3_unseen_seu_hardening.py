"""
Experiment 54 (Part XII / TNN-XII — V6 Peer-Review Settlement B):
  1. HomeoGuard_v3 (formerly NeuOS Guard) with auto-calibrated layer circuit-breaker deadband
     (tau_trip) eliminating intact WikiText-2 BPB regression (D4/D5 vs D0 within +/- 0.02 BPB TOST)
     while preserving full fault isolation!
  2. Three Unseen Adversarial Fault Modes (never seen during design/training):
       - unseen_gain_droop_025          : 0.25x amplitude droop (non-zero, in-range, non-zero variance)
       - unseen_intermittent_telegraph  : random toggling normal <-> opposite-sign in-range glitch
       - unseen_sign_flip_minus1        : exact -1.0x sign inversion (unit marginals 100% identical!)
     evaluated across BOTH `D4_HomeoGuard_v3_UnitOnly` and `D5_HomeoGuard_v3_WithPeerSubspace`
     (clean-covariance zero-diagonal peer predictor) to map detection boundaries honestly!
  3. SEU-Hardened Fixed-Point (int16) TNN (`TNN_SEU_Hardened`): protects ONLY <2% scalar wave &
     geometry registers (`omega, pos_init, inertia_logit, speed_logit, phase_init`) in bounded
     16-bit fixed-point (zero exponent bits) while 2D weight matrices still receive standard IEEE-754
     float32 bit flips at BER = {5e-5, 2e-4, 1e-3}.
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List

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

from src.tnn_v8.datasets_v8 import (
    load_ecg5000_tensors,
    load_uci_har_tensors,
    load_wikitext2_sequences,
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
from src.tnn_v12.homeoguard_v3 import (
    DEFENSE_MODES_V3,
    SEU_BERS_V3,
    SHORT_DEF_V3,
    UNSEEN_FAULT_MODES_V3,
    build_exp54_rope_lm,
    build_exp54_sensor_model,
    calibrate_model_guard_v3,
    inject_ieee754_weight_seu_v12,
    restore_weight_backups_v12,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP54_LOG = RESULTS_DIR / "exp54_homeoguard_v3_unseen_seu.log"
PROTOCOL_TAG = "exp54_v12_homeoguard_v3_seu_v1"
TARGET_SENSOR = 24000
TARGET_LM = 128000

SENSOR_JOBS = [
    ("SENSOR", "UCIHAR", "DelayGRU"),
    ("SENSOR", "UCIHAR", "TNN_FP32"),
    ("SENSOR", "UCIHAR", "TNN_SEU_Hardened"),
    ("SENSOR", "ECG5000", "DelayGRU"),
    ("SENSOR", "ECG5000", "TNN_FP32"),
    ("SENSOR", "ECG5000", "TNN_SEU_Hardened"),
]
LM_JOBS = [
    ("LM", "WikiText2", "RoPE_Transformer"),
    ("LM", "MQAR", "RoPE_Transformer"),
]


def ckpt_path_for(kind: str, task: str, backbone: str, smoke: bool = False) -> Path:
    pre = "smoke_exp54" if smoke else "exp54"
    return RESULTS_DIR / f"{pre}_{kind}_{task}_{backbone}.json"


@torch.no_grad()
def _eval_sensor(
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
        lg = model(xb.to(DEV, non_blocking=True), fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 19)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": round(float((yp == yt).mean() * 100.0), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 4),
    }


def train_eval_sensor_seed(
    dataset: str,
    backbone: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_full: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_ecg5000_tensors(normalize=True) if dataset == "ECG5000" else load_uci_har_tensors(normalize=True)
    X_tr, y_tr = ds["X_train"], ds["y_train"]
    X_va, y_va = ds["X_val"], ds["y_val"]
    X_te, y_te = ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    model, n_p, err = build_exp54_sensor_model(backbone, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_SENSOR)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    hard_names = model.get_int16_hardened_param_names() if hasattr(model, "get_int16_hardened_param_names") else ()
    hard_cnt, hard_pct = model.hardened_param_stats() if hasattr(model, "hardened_param_stats") else (0, 0.0)

    tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)
    va_loader = make_loader([X_va, y_va], 128, shuffle=False)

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
            v = _eval_sensor(model, X_va, y_va)["acc"]
            if v >= best_val:
                best_val = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "hardened_param_count": int(hard_cnt),
        "hardened_param_pct": float(hard_pct),
        "val_acc": round(float(best_val), 4),
    }

    if eval_full:
        cal_info = calibrate_model_guard_v3(model, va_loader, DEV, is_lm=False, max_batches=10)
        out["guard_cal"] = cal_info
        def_res: Dict[str, Any] = {}
        n_seu_rep = 1 if smoke else 3

        for dm in DEFENSE_MODES_V3:
            model.set_defense_mode(dm)
            d_r: Dict[str, Any] = {}
            d_r["intact"] = _eval_sensor(model, X_te, y_te)

            # Classic 50% faults
            rail = _eval_sensor(model, X_te, y_te, "rail_plus2", 0.50, seed * 101 + 1)
            spk = _eval_sensor(model, X_te, y_te, "spike_noise", 0.50, seed * 101 + 2)
            stk = _eval_sensor(model, X_te, y_te, "stealth_inrange_stuck", 0.50, seed * 101 + 3)
            drf = _eval_sensor(model, X_te, y_te, "stealth_drift_stale", 0.50, seed * 101 + 4)
            d_r["mean_oor_50_f1"] = round(0.5 * (rail["macro_f1"] + spk["macro_f1"]), 4)
            d_r["mean_stealth_50_f1"] = round(0.5 * (stk["macro_f1"] + drf["macro_f1"]), 4)

            # 3 Unseen Adversarial Faults (50%)
            unseen_f1s = []
            for ui, um in enumerate(UNSEEN_FAULT_MODES_V3):
                ur = _eval_sensor(model, X_te, y_te, um, 0.50, seed * 101 + 20 + ui)
                d_r[f"{um}_50"] = ur
                unseen_f1s.append(ur["macro_f1"])
            d_r["mean_unseen_50_f1"] = round(float(np.mean(unseen_f1s)), 4)

            # Physical SRAM SEU across BER = {5e-5, 2e-4, 1e-3}
            seu_by_ber: Dict[str, float] = {}
            for bi, ber in enumerate(SEU_BERS_V3):
                rep_f1s = []
                for rep in range(n_seu_rep):
                    bk = inject_ieee754_weight_seu_v12(
                        model, ber=ber, seed=seed * 997 + bi * 31 + rep * 7, hardened_int16_names=hard_names
                    )
                    ev = _eval_sensor(model, X_te, y_te)
                    rep_f1s.append(ev["macro_f1"])
                    restore_weight_backups_v12(model, bk)
                seu_by_ber[f"{ber:.0e}"] = round(float(np.mean(rep_f1s)), 4)
            d_r["seu_f1_by_ber"] = seu_by_ber
            d_r["mean_seu_f1"] = round(float(np.mean(list(seu_by_ber.values()))), 4)
            def_res[dm] = d_r

        out["defenses"] = def_res

    del model
    free_cuda()
    return out


# ==============================================================================
# RoPE Transformer (128K) on WikiText-2 & MQAR: Intact Deadband Parity + Unseen Faults
# ==============================================================================

@torch.no_grad()
def _eval_lm_wikitext(
    model: torch.nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    bs: int = 64,
) -> float:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    tot_loss, tot_tok = 0.0, 0
    for bi, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 13)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += int(yb.numel())
    return round(float((tot_loss / max(1, tot_tok)) / math.log(2.0)), 4)


@torch.no_grad()
def _eval_lm_mqar(
    model: torch.nn.Module,
    data: Dict[str, torch.Tensor],
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    bs: int = 128,
) -> float:
    model.eval()
    loader = make_loader([data["x"], data["y_target"]], bs, shuffle=False)
    corr, tot = 0, 0
    for bi, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(DEV), yb.to(DEV)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 13)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
        m = yb != -100
        if m.any():
            corr += int((lg.argmax(dim=-1)[m] == yb[m]).sum().item())
            tot += int(m.sum().item())
    return round(float(corr / max(1, tot) * 100.0), 4)


def train_eval_lm_seed(
    task: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_full: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    vocab = 256 if task == "WikiText2" else 64
    model, n_p, err = build_exp54_rope_lm(vocab_size=vocab, target_params=TARGET_LM)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    if task == "WikiText2":
        d = load_wikitext2_sequences(seq_len=256)
        n_tr = 256 if smoke else min(3072, d["x_train"].shape[0])
        n_va = 64 if smoke else min(384, d["x_val"].shape[0])
        n_te = 64 if smoke else min(384, d["x_test"].shape[0])
        X_tr, y_tr = d["x_train"][:n_tr], d["y_train"][:n_tr]
        X_va, y_va = d["x_val"][:n_va], d["y_val"][:n_va]
        X_te, y_te = d["x_test"][:n_te], d["y_test"][:n_te]
        tr_loader = make_loader([X_tr, y_tr], 64, shuffle=True, seed=seed)
        va_loader = make_loader([X_va, y_va], 64, shuffle=False)
        steps_per_ep = len(tr_loader)
    else:
        va_m = gen_a1_mqar_standard(192 if smoke else 512, seed=5411 + seed)
        te_m = gen_a1_mqar_standard(192 if smoke else 512, seed=5422 + seed)
        va_loader = make_loader([va_m["x"], va_m["y_target"]], 128, shuffle=False)
        steps_per_ep = 4 if smoke else 24

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * steps_per_ep), warmup_frac=0.10, min_lr_ratio=0.05)

    best_score = 1e9 if task == "WikiText2" else -1.0
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        if task == "WikiText2":
            for xb, yb in tr_loader:
                xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, vocab), yb.reshape(-1))
                if not torch.isfinite(loss.detach()):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()
        else:
            ep_d = gen_a1_mqar_standard(steps_per_ep * 128, seed=seed * 500 + ep * 17)
            for xb, yb in make_loader([ep_d["x"], ep_d["y_target"]], 128, shuffle=True, seed=seed + ep):
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad(set_to_none=True)
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, vocab), yb.reshape(-1), ignore_index=-100)
                if not torch.isfinite(loss.detach()):
                    break
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sch.step()

        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            if task == "WikiText2":
                v = _eval_lm_wikitext(model, X_va, y_va)
                if v <= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            else:
                v = _eval_lm_mqar(model, va_m)
                if v >= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "val_metric": round(float(best_score), 4),
    }

    if eval_full:
        cal_info = calibrate_model_guard_v3(model, va_loader, DEV, is_lm=True, max_batches=6)
        out["guard_cal"] = cal_info
        def_res: Dict[str, Any] = {}
        n_seu_rep = 1 if smoke else 2

        def _ev(fm: str = "none", ff: float = 0.0, fs: int = 0) -> float:
            if task == "WikiText2":
                return _eval_lm_wikitext(model, X_te, y_te, fm, ff, fs)
            return _eval_lm_mqar(model, te_m, fm, ff, fs)

        for dm in DEFENSE_MODES_V3:
            model.set_defense_mode(dm)
            d_r: Dict[str, Any] = {}
            d_r["intact"] = _ev()
            rail = _ev("rail_plus2", 0.50, seed * 101 + 1)
            spk = _ev("spike_noise", 0.50, seed * 101 + 2)
            stk = _ev("stealth_inrange_stuck", 0.50, seed * 101 + 3)
            drf = _ev("stealth_drift_stale", 0.50, seed * 101 + 4)
            d_r["mean_oor_50"] = round(0.5 * (rail + spk), 4)
            d_r["mean_stealth_50"] = round(0.5 * (stk + drf), 4)

            u_vals = []
            for ui, um in enumerate(UNSEEN_FAULT_MODES_V3):
                uv = _ev(um, 0.50, seed * 101 + 20 + ui)
                d_r[f"{um}_50"] = uv
                u_vals.append(uv)
            d_r["mean_unseen_50"] = round(float(np.mean(u_vals)), 4)

            seu_vals = {}
            for bi, ber in enumerate(SEU_BERS_V3):
                reps = []
                for rep in range(n_seu_rep):
                    bk = inject_ieee754_weight_seu_v12(model, ber=ber, seed=seed * 997 + bi * 31 + rep * 7)
                    reps.append(_ev())
                    restore_weight_backups_v12(model, bk)
                seu_vals[f"{ber:.0e}"] = round(float(np.mean(reps)), 4)
            d_r["seu_by_ber"] = seu_vals
            d_r["mean_seu"] = round(float(np.mean(list(seu_vals.values()))), 4)
            def_res[dm] = d_r

        out["defenses"] = def_res

    del model
    free_cuda()
    return out


def run_single_job(kind: str, task: str, backbone: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    if kind == "SENSOR":
        seeds = [42, 137] if smoke else SEEDS_10
        epochs = 2 if smoke else 26
        val_epochs = 2 if smoke else 12
        lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
        ds = load_ecg5000_tensors(normalize=True) if task == "ECG5000" else load_uci_har_tensors(normalize=True)
        m_tmp, n_p, err = build_exp54_sensor_model(backbone, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_SENSOR)
        hc, hp = m_tmp.hardened_param_stats() if hasattr(m_tmp, "hardened_param_stats") else (0, 0.0)
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "kind": kind, "task": task, "backbone": backbone,
            "params": int(n_p), "param_err_pct": round(err, 4),
            "hardened_param_count": int(hc), "hardened_param_pct": float(hp),
            "epochs": int(epochs), "n_seeds": len(seeds),
        }

        def _val_s() -> Dict[str, Any]:
            grid = {}
            best_lr, best_v = lrs[0], -1.0
            for lr in lrs:
                r = train_eval_sensor_seed(task, backbone, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
                grid[f"{lr:.0e}"] = r["val_acc"]
                if r["val_acc"] > best_v:
                    best_v, best_lr = r["val_acc"], lr
            return {"selected_lr": float(best_lr), "val_grid": grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(kind, task, backbone, smoke),
            meta=meta, seeds=seeds, val_select_fn=_val_s,
            run_one_seed_fn=lambda sd, vs: train_eval_sensor_seed(task, backbone, sd, float(vs["selected_lr"]), epochs, smoke, True),
            logger=logger, label=f"Exp54/{task}/{backbone}",
        )
    else:
        seeds = [42, 137] if smoke else SEEDS_8
        epochs = 2 if smoke else (24 if task == "WikiText2" else 28)
        val_epochs = 2 if smoke else 10
        lrs = [3e-3] if smoke else [1e-3, 3e-3]
        vocab = 256 if task == "WikiText2" else 64
        m_tmp, n_p, err = build_exp54_rope_lm(vocab_size=vocab, target_params=TARGET_LM)
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "kind": kind, "task": task, "backbone": backbone,
            "params": int(n_p), "param_err_pct": round(err, 4),
            "epochs": int(epochs), "n_seeds": len(seeds),
        }

        def _val_lm() -> Dict[str, Any]:
            grid = {}
            best_lr = lrs[0]
            best_v = 1e9 if task == "WikiText2" else -1.0
            for lr in lrs:
                r = train_eval_lm_seed(task, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
                grid[f"{lr:.0e}"] = r["val_metric"]
                better = (r["val_metric"] < best_v) if task == "WikiText2" else (r["val_metric"] > best_v)
                if better:
                    best_v, best_lr = r["val_metric"], lr
            return {"selected_lr": float(best_lr), "val_grid": grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(kind, task, backbone, smoke),
            meta=meta, seeds=seeds, val_select_fn=_val_lm,
            run_one_seed_fn=lambda sd, vs: train_eval_lm_seed(task, sd, float(vs["selected_lr"]), epochs, smoke, True),
            logger=logger, label=f"Exp54/LM/{task}",
        )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof: Dict[str, Any] = {}
    x_s = torch.randn((16, 128, 9), device=DEV)
    for bb in ("DelayGRU", "TNN_FP32", "TNN_SEU_Hardened"):
        m, n_p, err = build_exp54_sensor_model(bb, in_ch=9, n_classes=6, target_params=TARGET_SENSOR)
        m = m.to(DEV).eval()
        prof[bb] = {"params": int(n_p), "param_err_pct": round(err, 4), "per_defense": {}}
        for dm in ("D0_Undefended", "D2_Ranger_Clip", "D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace"):
            m.set_defense_mode(dm)
            p = profile_idle_gpu_model(m, x_s, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
            prof[bb]["per_defense"][dm] = p
            logger.log(f"[Exp54 IdleGPU] {bb}/{dm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m
        free_cuda()

    x_lm = torch.randint(0, 256, (1, 256), device=DEV)
    m, n_p, err = build_exp54_rope_lm(vocab_size=256, target_params=TARGET_LM)
    m = m.to(DEV).eval()
    prof["RoPE_Transformer"] = {"params": int(n_p), "param_err_pct": round(err, 4), "per_defense": {}}
    for dm in ("D0_Undefended", "D2_Ranger_Clip", "D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace"):
        m.set_defense_mode(dm)
        p = profile_idle_gpu_model(m, x_lm, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        prof["RoPE_Transformer"]["per_defense"][dm] = p
        logger.log(f"[Exp54 IdleGPU] RoPE/{dm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
    del m
    free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp54_homeoguard_v3_unseen_seu_hardening",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "sensor": {},
        "lm": {},
        "contrasts": {},
    }

    s_seeds = [42, 137] if smoke else SEEDS_10
    lm_seeds = [42, 137] if smoke else SEEDS_8
    s_cache: Dict[str, List[Dict[str, Any]]] = {}
    for _, task, bb in SENSOR_JOBS:
        key = f"{task}_{bb}"
        d = json.loads(ckpt_path_for("SENSOR", task, bb, smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in s_seeds]
        s_cache[key] = rs
        defs_agg = {}
        for dm in DEFENSE_MODES_V3:
            defs_agg[dm] = {
                "intact_f1": describe_series([r["defenses"][dm]["intact"]["macro_f1"] for r in rs]),
                "mean_oor_50_f1": describe_series([r["defenses"][dm]["mean_oor_50_f1"] for r in rs]),
                "mean_stealth_50_f1": describe_series([r["defenses"][dm]["mean_stealth_50_f1"] for r in rs]),
                "unseen_gain_droop_025_50_f1": describe_series([r["defenses"][dm]["unseen_gain_droop_025_50"]["macro_f1"] for r in rs]),
                "unseen_intermittent_telegraph_50_f1": describe_series([r["defenses"][dm]["unseen_intermittent_telegraph_50"]["macro_f1"] for r in rs]),
                "unseen_sign_flip_minus1_50_f1": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in rs]),
                "mean_unseen_50_f1": describe_series([r["defenses"][dm]["mean_unseen_50_f1"] for r in rs]),
                "mean_seu_f1": describe_series([r["defenses"][dm]["mean_seu_f1"] for r in rs]),
                "seu_by_ber": {
                    f"{ber:.0e}": describe_series([r["defenses"][dm]["seu_f1_by_ber"][f"{ber:.0e}"] for r in rs])
                    for ber in SEU_BERS_V3
                },
            }
        summary["sensor"][key] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": defs_agg}

    lm_cache: Dict[str, List[Dict[str, Any]]] = {}
    for _, task, bb in LM_JOBS:
        d = json.loads(ckpt_path_for("LM", task, bb, smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in lm_seeds]
        lm_cache[task] = rs
        defs_agg = {}
        for dm in DEFENSE_MODES_V3:
            defs_agg[dm] = {
                "intact": describe_series([r["defenses"][dm]["intact"] for r in rs]),
                "mean_oor_50": describe_series([r["defenses"][dm]["mean_oor_50"] for r in rs]),
                "mean_stealth_50": describe_series([r["defenses"][dm]["mean_stealth_50"] for r in rs]),
                "unseen_gain_droop_025_50": describe_series([r["defenses"][dm]["unseen_gain_droop_025_50"] for r in rs]),
                "unseen_intermittent_telegraph_50": describe_series([r["defenses"][dm]["unseen_intermittent_telegraph_50"] for r in rs]),
                "unseen_sign_flip_minus1_50": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_50"] for r in rs]),
                "mean_unseen_50": describe_series([r["defenses"][dm]["mean_unseen_50"] for r in rs]),
                "mean_seu": describe_series([r["defenses"][dm]["mean_seu"] for r in rs]),
            }
        summary["lm"][task] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": defs_agg}

    # Key Contrasts
    wt = lm_cache["WikiText2"]
    mq = lm_cache["MQAR"]
    ct_lm = {
        "WT2_Intact_D4v3Unit_vs_D0_TOST002": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["intact"] for r in wt], [r["defenses"]["D0_Undefended"]["intact"] for r in wt], tost_margin=0.02),
        "WT2_Intact_D5v3Peer_vs_D0_TOST002": paired_test_v8([r["defenses"]["D5_HomeoGuard_v3_WithPeerSubspace"]["intact"] for r in wt], [r["defenses"]["D0_Undefended"]["intact"] for r in wt], tost_margin=0.02),
        "WT2_Intact_D4v3Unit_vs_D3v2NoDB": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["intact"] for r in wt], [r["defenses"]["D3_HomeoGuard_v2_NoDeadband"]["intact"] for r in wt], tost_margin=0.02),
        "WT2_Stealth50_D4v3Unit_vs_D2Ranger": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_stealth_50"] for r in wt], [r["defenses"]["D2_Ranger_Clip"]["mean_stealth_50"] for r in wt], tost_margin=0.05),
        "WT2_SignFlip_D5Peer_vs_D4Unit": paired_test_v8([r["defenses"]["D5_HomeoGuard_v3_WithPeerSubspace"]["unseen_sign_flip_minus1_50"] for r in wt], [r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["unseen_sign_flip_minus1_50"] for r in wt], tost_margin=0.05),
        "MQAR_Stealth50_D4v3Unit_vs_D2Ranger": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_stealth_50"] for r in mq], [r["defenses"]["D2_Ranger_Clip"]["mean_stealth_50"] for r in mq], tost_margin=1.0),
    }
    add_holm(ct_lm)
    summary["contrasts"]["LM"] = ct_lm

    for ds_name in ("UCIHAR", "ECG5000"):
        gru = s_cache[f"{ds_name}_DelayGRU"]
        fp32 = s_cache[f"{ds_name}_TNN_FP32"]
        hard = s_cache[f"{ds_name}_TNN_SEU_Hardened"]
        ct_s = {
            "SEU_TNNHard_D4_vs_TNNFP32_D4": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"] for r in hard], [r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"] for r in fp32], tost_margin=1.5),
            "SEU_TNNHard_D4_vs_DelayGRU_D4": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"] for r in hard], [r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"] for r in gru], tost_margin=1.5),
            "Unseen_SignFlip_GRU_D5Peer_vs_D4Unit": paired_test_v8([r["defenses"]["D5_HomeoGuard_v3_WithPeerSubspace"]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in gru], [r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in gru], tost_margin=1.5),
            "Unseen_SignFlip_GRU_D5Peer_vs_D2Ranger": paired_test_v8([r["defenses"]["D5_HomeoGuard_v3_WithPeerSubspace"]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in gru], [r["defenses"]["D2_Ranger_Clip"]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in gru], tost_margin=1.5),
            "Unseen_Telegraph_GRU_D4_vs_D2Ranger": paired_test_v8([r["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["unseen_intermittent_telegraph_50"]["macro_f1"] for r in gru], [r["defenses"]["D2_Ranger_Clip"]["unseen_intermittent_telegraph_50"]["macro_f1"] for r in gru], tost_margin=1.5),
            "Unseen_GainDroop_GRU_D5Peer_vs_D2Ranger": paired_test_v8([r["defenses"]["D5_HomeoGuard_v3_WithPeerSubspace"]["unseen_gain_droop_025_50"]["macro_f1"] for r in gru], [r["defenses"]["D2_Ranger_Clip"]["unseen_gain_droop_025_50"]["macro_f1"] for r in gru], tost_margin=1.5),
        }
        add_holm(ct_s)
        summary["contrasts"][ds_name] = ct_s

    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp54_homeoguard_v3_unseen_seu_hardening.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=300)
        dcols = ["#7f7f7f", "#DD8452", "#C44E52", "#4C72B0", "#55A868"]

        # (a) WikiText-2 Intact BPB Regression Fix (D0 vs D3 v2 vs D4 v3-Unit vs D5 v3-Peer)
        ax = axes[0, 0]
        x = np.arange(len(DEFENSE_MODES_V3))
        ys = [summary["lm"]["WikiText2"]["defenses"][dm]["intact"]["mean"] for dm in DEFENSE_MODES_V3]
        es = [summary["lm"]["WikiText2"]["defenses"][dm]["intact"]["sd"] for dm in DEFENSE_MODES_V3]
        bars = ax.bar(x, ys, yerr=es, capsize=3, color=dcols)
        for b, v in zip(bars, ys):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.08, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels([SHORT_DEF_V3[dm] for dm in DEFENSE_MODES_V3], fontsize=7.5, rotation=12)
        ax.set_ylabel("Intact WikiText-2 BPB (lower better)")
        ax.set_title("(a) Deadband Fix: Intact WikiText-2 BPB")
        ax.grid(axis="y", alpha=0.3)

        # (b) WikiText-2 Faults: Stealth50, OOR50, Unseen Mean
        ax = axes[0, 1]
        reg = ["mean_oor_50", "mean_stealth_50", "mean_unseen_50"]
        xr = np.arange(3)
        w = 0.16
        for di, dm in enumerate(DEFENSE_MODES_V3):
            yv = [min(12.0, summary["lm"]["WikiText2"]["defenses"][dm][rk]["mean"]) for rk in reg]
            ax.bar(xr + (di - 2) * w, yv, w, color=dcols[di], label=SHORT_DEF_V3[dm])
        ax.set_xticks(xr); ax.set_xticklabels(["OOR50", "Stealth50", "Unseen50"], fontsize=8.5)
        ax.set_ylabel("WikiText-2 BPB (capped 12, lower better)")
        ax.set_title("(b) RoPE 128K Fault Isolation (BPB)")
        ax.legend(fontsize=6.8, loc="upper left"); ax.grid(axis="y", alpha=0.3)

        # (c) Unseen Adversarial Faults on UCI-HAR DelayGRU (D0 vs D2 vs D4 Unit vs D5 Peer)
        ax = axes[0, 2]
        uf = ["unseen_gain_droop_025_50_f1", "unseen_intermittent_telegraph_50_f1", "unseen_sign_flip_minus1_50_f1"]
        ul = ["GainDroop\n0.25x", "Telegraph\nBurst", "SignFlip\n-1.0x"]
        xu = np.arange(3)
        for di, dm in enumerate(["D0_Undefended", "D2_Ranger_Clip", "D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace"]):
            yv = [summary["sensor"]["UCIHAR_DelayGRU"]["defenses"][dm][uk]["mean"] for uk in uf]
            ax.bar(xu + (di - 1.5) * 0.19, yv, 0.19, color=dcols[[0, 1, 3, 4][di]], label=SHORT_DEF_V3[dm])
        ax.set_xticks(xu); ax.set_xticklabels(ul, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("(c) Unseen Faults: UCI-HAR DelayGRU (50%)")
        ax.legend(fontsize=7.0); ax.grid(axis="y", alpha=0.3)

        # (d) Unseen Adversarial Faults on ECG5000 DelayGRU
        ax = axes[1, 0]
        for di, dm in enumerate(["D0_Undefended", "D2_Ranger_Clip", "D4_HomeoGuard_v3_UnitOnly", "D5_HomeoGuard_v3_WithPeerSubspace"]):
            yv = [summary["sensor"]["ECG5000_DelayGRU"]["defenses"][dm][uk]["mean"] for uk in uf]
            ax.bar(xu + (di - 1.5) * 0.19, yv, 0.19, color=dcols[[0, 1, 3, 4][di]], label=SHORT_DEF_V3[dm])
        ax.set_xticks(xu); ax.set_xticklabels(ul, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("(d) Unseen Faults: ECG5000 DelayGRU (50%)")
        ax.legend(fontsize=7.0); ax.grid(axis="y", alpha=0.3)

        # (e) SRAM SEU Curve on UCI-HAR: DelayGRU vs TNN_FP32 vs TNN_SEU_Hardened (int16 <2%)
        ax = axes[1, 1]
        bx = np.arange(len(SEU_BERS_V3))
        bl = [f"{b:.0e}" for b in SEU_BERS_V3]
        for bb, col, mk in [("DelayGRU", "#4C72B0", "o"), ("TNN_FP32", "#C44E52", "s"), ("TNN_SEU_Hardened", "#55A868", "^")]:
            ys_b = [summary["sensor"][f"UCIHAR_{bb}"]["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["seu_by_ber"][b]["mean"] for b in bl]
            es_b = [summary["sensor"][f"UCIHAR_{bb}"]["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["seu_by_ber"][b]["sd"] for b in bl]
            ax.errorbar(bx, ys_b, yerr=es_b, marker=mk, capsize=3, color=col, label=f"{bb}+HGv3")
        ax.set_xticks(bx); ax.set_xticklabels(bl, fontsize=8.5)
        ax.set_ylim(0, 105); ax.set_xlabel("Physical SRAM Weight BER"); ax.set_ylabel("UCI-HAR Macro-F1 (%)")
        ax.set_title("(e) SEU-Hardened int16 TNN (<2% params) UCI-HAR")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (f) SRAM SEU Curve on ECG5000
        ax = axes[1, 2]
        for bb, col, mk in [("DelayGRU", "#4C72B0", "o"), ("TNN_FP32", "#C44E52", "s"), ("TNN_SEU_Hardened", "#55A868", "^")]:
            ys_b = [summary["sensor"][f"ECG5000_{bb}"]["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["seu_by_ber"][b]["mean"] for b in bl]
            es_b = [summary["sensor"][f"ECG5000_{bb}"]["defenses"]["D4_HomeoGuard_v3_UnitOnly"]["seu_by_ber"][b]["sd"] for b in bl]
            ax.errorbar(bx, ys_b, yerr=es_b, marker=mk, capsize=3, color=col, label=f"{bb}+HGv3")
        ax.set_xticks(bx); ax.set_xticklabels(bl, fontsize=8.5)
        ax.set_ylim(0, 105); ax.set_xlabel("Physical SRAM Weight BER"); ax.set_ylabel("ECG5000 Macro-F1 (%)")
        ax.set_title("(f) SEU-Hardened int16 TNN (<2% params) ECG5000")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        fig.suptitle("Exp 54: HomeoGuard_v3 (Deadband + Peer Subspace), Unseen Faults & int16 SEU Hardening", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp54_homeoguard_v3_unseen_seu_hardening.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp54_homeoguard_v3_unseen_seu_hardening.pdf")
        plt.close(fig)

    logger.log(f"[Exp54 DONE] Wrote {out_json.name}")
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
    verify_v5_cache_ready()
    logger = MarathonLogger(EXP54_LOG)

    if args.worker_job:
        kind, task, bb = args.worker_job.split(":", 2)
        run_single_job(kind, task, bb, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe() -> None:
            m, _, _ = build_exp54_rope_lm(vocab_size=256, target_params=TARGET_LM)
            m = m.to(DEV)
            x = torch.randint(0, 256, (64, 256), device=DEV)
            F.cross_entropy(m(x).reshape(-1, 256), x.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp54")

        jobs = [f"{k}:{t}:{b}" for (k, t, b) in (SENSOR_JOBS + LM_JOBS)]
        if args.smoke:
            for j in jobs:
                k, t, b = j.split(":", 2)
                run_single_job(k, t, b, smoke=True, logger=logger)
        else:
            job_args = [["--worker-job", j] for j in jobs]
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=job_args,
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
