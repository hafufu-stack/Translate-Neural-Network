"""
Experiment 47 (Part X / TNN-XI): Universal Plug-In NeuOS Guard v2 vs. Ranger Clip vs. ZeroDetect
Across 3 Clean-Trained Backbones & 5 Non-Oracle Hardware Fault Regimes.

Backbones (ZERO fault training; exact same clean checkpoint evaluated under D0..D3!):
  1. DelayGRU (~24K +/- 1.0%, n=10 seeds): ECG5000 & UCI-HAR
  2. TNN_MorphoCore (~24K +/- 1.0%, n=10 seeds): ECG5000 & UCI-HAR
  3. RoPE_Transformer (~128K +/- 1.0%, n=8 seeds): WikiText-2 (T=256) & Online MQAR-Overwrite (T=128)

Defense Modes (all non-oracle, 0 extra trainable parameters, calibrated ONLY on clean X_val):
  - D0_Undefended, D1_ZeroDetect_Rescale, D2_Ranger_Clip, D3_NeuOS_Guard_v2

Fault Regimes:
  - rail_plus2 (30% / 50%)
  - spike_noise N(0, 2.5^2) (30% / 50%)
  - stealth_inrange_stuck (clean q_75 per unit, invisible to ZeroDetect & Ranger!) (30% / 50%)
  - stealth_drift_stale (in-range slow sine drift + stale repeat freeze!) (30% / 50%)
  - sram_weight_seu (IEEE-754 float32 bit-flips at BER = 5e-5, 2e-4, 1e-3)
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
from src.tnn_v11.neuos_guard_v2 import (
    DEFENSE_MODES_47,
    FAULT_MODES_47,
    SEU_BERS_47,
    SHORT_DEF_47,
    build_exp47_sensor_model,
    build_exp47_transformer,
    inject_ieee754_weight_seu,
    restore_weight_backup,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP47_LOG = RESULTS_DIR / "exp47_universal_neuos_guard.log"
PROTOCOL_TAG = "exp47_v11_universal_neuos_v1"
TARGET_SENSOR = 24000
TARGET_LM = 128000

SENSOR_JOBS = [
    ("SENSOR", "ECG5000", "DelayGRU"),
    ("SENSOR", "ECG5000", "TNN_MorphoCore"),
    ("SENSOR", "UCIHAR", "DelayGRU"),
    ("SENSOR", "UCIHAR", "TNN_MorphoCore"),
]
LM_JOBS = [
    ("LM", "WikiText2", "RoPE_Transformer"),
    ("LM", "MQAR", "RoPE_Transformer"),
]


def ckpt_path_for(kind: str, task: str, backbone: str, smoke: bool = False) -> Path:
    pre = "smoke_exp47" if smoke else "exp47"
    return RESULTS_DIR / f"{pre}_{kind}_{task}_{backbone}.json"


# ==============================================================================
# Sensor Evaluation & Training (DelayGRU & TNN_MorphoCore, Clean-Trained Only)
# ==============================================================================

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
        xb = xb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 17)
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp = np.concatenate(preds)
    yt = np.concatenate(trues)
    return {
        "acc": float((yp == yt).mean() * 100.0),
        "macro_f1": float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0),
    }


def train_eval_sensor_seed(
    dataset: str,
    backbone: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_test: bool = True,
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

    model, n_p, err = build_exp47_sensor_model(backbone, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_SENSOR)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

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
        "seed": int(seed), "lr": float(lr), "val_acc": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }

    if eval_test:
        # Calibrate D2_Ranger & D3_NeuOS_v2 EXCLUSIVELY on clean X_val!
        model.calibrate_guard(va_loader, DEV)
        n_rep = 2 if smoke else 3
        defenses: Dict[str, Any] = {}

        for dmode in DEFENSE_MODES_47:
            model.set_defense_mode(dmode)
            intact = _eval_sensor(model, X_te, y_te)
            fault_res: Dict[str, Any] = {}
            for fm in FAULT_MODES_47:
                fault_res[fm] = {}
                for sev in (0.30, 0.50):
                    sk = f"{sev:.2f}"
                    accs, f1s = [], []
                    for r in range(n_rep):
                        rr = _eval_sensor(model, X_te, y_te, fault_mode=fm, fault_frac=sev, fault_seed=seed * 400 + r)
                        accs.append(rr["acc"])
                        f1s.append(rr["macro_f1"])
                    fault_res[fm][sk] = {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}

            # IEEE-754 SRAM Weight Bit-Flips (same exact bit-flip draws across D0..D3!)
            seu_res: Dict[str, Any] = {}
            for ber in SEU_BERS_47:
                bk = f"{ber:.0e}"
                accs, f1s = [], []
                for r in range(n_rep):
                    bkp = inject_ieee754_weight_seu(model, ber=ber, seed=seed * 900 + int(ber * 1e6) + r)
                    rr = _eval_sensor(model, X_te, y_te)
                    restore_weight_backup(model, bkp)
                    accs.append(rr["acc"])
                    f1s.append(rr["macro_f1"])
                seu_res[bk] = {"acc": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}

            mean_stealth_50_f1 = 0.5 * (
                fault_res["stealth_inrange_stuck"]["0.50"]["macro_f1"]
                + fault_res["stealth_drift_stale"]["0.50"]["macro_f1"]
            )
            mean_oor_50_f1 = 0.5 * (
                fault_res["rail_plus2"]["0.50"]["macro_f1"]
                + fault_res["spike_noise"]["0.50"]["macro_f1"]
            )
            mean_all4_50_f1 = 0.5 * (mean_stealth_50_f1 + mean_oor_50_f1)
            mean_seu_f1 = float(np.mean([seu_res[f"{b:.0e}"]["macro_f1"] for b in SEU_BERS_47]))

            defenses[dmode] = {
                "intact": intact,
                "faults": fault_res,
                "seu": seu_res,
                "mean_oor_50_f1": float(mean_oor_50_f1),
                "mean_stealth_50_f1": float(mean_stealth_50_f1),
                "mean_all4_50_f1": float(mean_all4_50_f1),
                "mean_seu_f1": float(mean_seu_f1),
            }
        out["defenses"] = defenses

    del model, opt, sch, best_sd
    free_cuda()
    return out


# ==============================================================================
# Transformer Evaluation & Training (RoPE_Transformer on WikiText-2 & MQAR)
# ==============================================================================

@torch.no_grad()
def _eval_wt2_bpb(
    model: torch.nn.Module,
    X: torch.Tensor,
    Y: torch.Tensor,
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    bs: int = 32,
) -> float:
    model.eval()
    loader = make_loader([X, Y], bs, shuffle=False)
    tot_loss = 0.0
    tot_tok = 0
    for bi, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 17)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg)).clamp(-50.0, 50.0)
        loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += int(yb.numel())
    bpb = (tot_loss / max(1, tot_tok)) / math.log(2.0)
    return float(min(30.0, bpb))


@torch.no_grad()
def _eval_mqar_acc(
    model: torch.nn.Module,
    split: Dict[str, torch.Tensor],
    fault_mode: str = "none",
    fault_frac: float = 0.0,
    fault_seed: int = 0,
    bs: int = 64,
) -> float:
    model.eval()
    loader = make_loader([split["x"], split["y_target"]], bs, shuffle=False)
    tot_q = ok_q = 0
    for bi, (xb, yb) in enumerate(loader):
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fault_mode, fault_frac=fault_frac, fault_seed=fault_seed + bi * 17)
        pred = lg.argmax(dim=-1)
        qm = yb != -100
        if qm.any():
            tot_q += int(qm.sum().item())
            ok_q += int((pred[qm] == yb[qm]).sum().item())
    return float(100.0 * ok_q / max(1, tot_q))


def train_eval_lm_seed(
    task: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_test: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    if task == "WikiText2":
        wt = load_wikitext2_sequences(
            seq_len=256,
            n_train=256 if smoke else 2400,
            n_val=64 if smoke else 256,
            n_test=64 if smoke else 256,
            seed=seed,
        )
        vocab_size = 256
        X_tr, Y_tr = wt["x_train"], wt["y_train"]
        X_va, Y_va = wt["x_val"], wt["y_val"]
        X_te, Y_te = wt["x_test"], wt["y_test"]
        tr_loader = make_loader([X_tr, Y_tr], 32, shuffle=True, seed=seed)
        va_loader = make_loader([X_va, Y_va], 32, shuffle=False)
    else:
        vocab_size = 64
        nev = 128 if smoke else 384
        va_sp = gen_a1_mqar_standard(nev, seed=9001)
        te_sp = gen_a1_mqar_standard(128 if smoke else 512, seed=9901)
        va_loader = make_loader([va_sp["x"], va_sp["y_target"]], 64, shuffle=False)
        n_ep_seqs = 256 if smoke else 1536

    model, n_p, err = build_exp47_transformer(vocab_size=vocab_size, target_params=TARGET_LM)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    steps_per_ep = len(tr_loader) if task == "WikiText2" else math.ceil(n_ep_seqs / 64)
    total_steps = max(1, epochs * steps_per_ep)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2 if task == "WikiText2" else 1e-4)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.08, min_lr_ratio=0.05)

    best_val = 1e9 if task == "WikiText2" else -1.0
    best_sd = None
    val_every = max(1, epochs // 4) if not smoke else 1

    for ep in range(epochs):
        model.train()
        if task == "WikiText2":
            cur_loader = tr_loader
        else:
            ep_sp = gen_a1_mqar_standard(n_ep_seqs, seed=seed * 10007 + ep * 131)
            cur_loader = make_loader([ep_sp["x"], ep_sp["y_target"]], 64, shuffle=True, seed=seed + ep)

        for xb, yb in cur_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)
            if task == "WikiText2":
                loss = F.cross_entropy(lg.reshape(-1, vocab_size), yb.reshape(-1))
            else:
                loss = F.cross_entropy(lg.reshape(-1, vocab_size), yb.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            if task == "WikiText2":
                v = _eval_wt2_bpb(model, X_va, Y_va)
                if v < best_val:
                    best_val = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            else:
                v = _eval_mqar_acc(model, va_sp)
                if v >= best_val:
                    best_val = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed), "lr": float(lr), "val_metric": float(best_val),
        "params": int(n_p), "param_err_pct": round(err, 4),
    }

    if eval_test:
        model.calibrate_guard(va_loader, DEV, max_batches=16)
        n_rep = 2 if smoke else 3
        defenses: Dict[str, Any] = {}

        def _eval_fn(fm="none", ff=0.0, fs=0) -> float:
            if task == "WikiText2":
                return _eval_wt2_bpb(model, X_te, Y_te, fault_mode=fm, fault_frac=ff, fault_seed=fs)
            return _eval_mqar_acc(model, te_sp, fault_mode=fm, fault_frac=ff, fault_seed=fs)

        for dmode in DEFENSE_MODES_47:
            model.set_defense_mode(dmode)
            intact = _eval_fn()
            fault_res: Dict[str, Any] = {}
            for fm in FAULT_MODES_47:
                fault_res[fm] = {}
                for sev in (0.30, 0.50):
                    sk = f"{sev:.2f}"
                    vals = [_eval_fn(fm=fm, ff=sev, fs=seed * 400 + r) for r in range(n_rep)]
                    fault_res[fm][sk] = float(np.mean(vals))

            seu_res: Dict[str, float] = {}
            for ber in SEU_BERS_47:
                bk = f"{ber:.0e}"
                vals = []
                for r in range(n_rep):
                    bkp = inject_ieee754_weight_seu(model, ber=ber, seed=seed * 900 + int(ber * 1e6) + r)
                    vals.append(_eval_fn())
                    restore_weight_backup(model, bkp)
                seu_res[bk] = float(np.mean(vals))

            mean_oor_50 = 0.5 * (fault_res["rail_plus2"]["0.50"] + fault_res["spike_noise"]["0.50"])
            mean_stealth_50 = 0.5 * (fault_res["stealth_inrange_stuck"]["0.50"] + fault_res["stealth_drift_stale"]["0.50"])
            mean_seu = float(np.mean([seu_res[f"{b:.0e}"] for b in SEU_BERS_47]))
            defenses[dmode] = {
                "intact": float(intact),
                "faults": fault_res,
                "seu": seu_res,
                "mean_oor_50": float(mean_oor_50),
                "mean_stealth_50": float(mean_stealth_50),
                "mean_seu": float(mean_seu),
            }
        out["defenses"] = defenses

    del model, opt, sch, best_sd
    free_cuda()
    return out


# ==============================================================================
# Resumable Single-Job Driver & Idle-GPU CUDA Graph Profiler
# ==============================================================================

def run_single_job(kind: str, task: str, backbone: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    if kind == "SENSOR":
        ds = load_ecg5000_tensors(normalize=True) if task == "ECG5000" else load_uci_har_tensors(normalize=True)
        seeds = [42, 137] if smoke else SEEDS_10
        epochs = 2 if smoke else 26
        val_epochs = 2 if smoke else 12
        lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
        m_tmp, n_p, err = build_exp47_sensor_model(backbone, ds["C"], ds["n_classes"], TARGET_SENSOR)
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "kind": kind, "task": task, "backbone": backbone,
            "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds),
        }

        def _val():
            grid = {}
            best_lr, best_v = lrs[0], -1.0
            for lr in lrs:
                r = train_eval_sensor_seed(task, backbone, 101, lr, val_epochs, smoke, eval_test=False)
                grid[f"{lr:.0e}"] = round(r["val_acc"], 4)
                if r["val_acc"] > best_v:
                    best_v, best_lr = r["val_acc"], lr
            return {"selected": {"lr": float(best_lr)}, "grid": grid}

        def _run_s(s: int, vi: Dict[str, Any]):
            return train_eval_sensor_seed(task, backbone, s, float(vi["selected"]["lr"]), epochs, smoke)

    else:
        seeds = [42, 137] if smoke else SEEDS_8
        epochs = 2 if smoke else (24 if task == "WikiText2" else 28)
        val_epochs = 2 if smoke else 10
        lrs = [3e-3] if smoke else [1e-3, 3e-3]
        vs = 256 if task == "WikiText2" else 64
        m_tmp, n_p, err = build_exp47_transformer(vs, TARGET_LM)
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "kind": kind, "task": task, "backbone": backbone,
            "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds),
        }

        def _val():
            grid = {}
            best_lr = lrs[0]
            best_v = 1e9 if task == "WikiText2" else -1.0
            for lr in lrs:
                r = train_eval_lm_seed(task, 101, lr, val_epochs, smoke, eval_test=False)
                grid[f"{lr:.0e}"] = round(r["val_metric"], 4)
                better = (r["val_metric"] < best_v) if task == "WikiText2" else (r["val_metric"] > best_v)
                if better:
                    best_v, best_lr = r["val_metric"], lr
            return {"selected": {"lr": float(best_lr)}, "grid": grid}

        def _run_s(s: int, vi: Dict[str, Any]):
            return train_eval_lm_seed(task, s, float(vi["selected"]["lr"]), epochs, smoke)

    return run_resumable_seeds(
        ckpt_path_for(kind, task, backbone, smoke=smoke), meta, seeds, _run_s, _val,
        logger=logger, label=f"Exp47/{task}/{backbone}",
    )


def run_idle_gpu_profile(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    logger.log("[Exp47] Running single-process Idle-GPU & CUDA Graph audit across all 3 backbones x D0/D2/D3...", to_stdout=True)
    n_it = 5 if smoke else 20
    out: Dict[str, Any] = {}

    # Sensor backbones (UCI-HAR shape 64 x 128 x 9)
    sx_s = torch.randn(64, 128, 9, device=DEV)
    for bb in ("DelayGRU", "TNN_MorphoCore"):
        m, np_, err = build_exp47_sensor_model(bb, 9, 6, TARGET_SENSOR)
        m = m.to(DEV).eval()
        per_d = {}
        for dm in ("D0_Undefended", "D2_Ranger_Clip", "D3_NeuOS_Guard_v2"):
            m.set_defense_mode(dm)
            prof = profile_idle_gpu_model(m, sx_s, n_warmup=3, n_iters=n_it, try_cudagraph=True)
            per_d[dm] = prof
            logger.log(f"  [Exp47-Idle] {bb:15s} {SHORT_DEF_47[dm]:10s}: CG={prof['cudagraph_ms']:.3f}ms (ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})", to_stdout=True)
        out[bb] = {"params": int(np_), "param_err_pct": round(err, 4), "per_defense": per_d}
        del m
        free_cuda()

    # RoPE Transformer (WikiText-2 shape 16 x 256)
    sx_lm = torch.randint(0, 256, (16, 256), device=DEV)
    m, np_, err = build_exp47_transformer(256, TARGET_LM)
    m = m.to(DEV).eval()
    per_d = {}
    for dm in ("D0_Undefended", "D2_Ranger_Clip", "D3_NeuOS_Guard_v2"):
        m.set_defense_mode(dm)
        prof = profile_idle_gpu_model(m, sx_lm, n_warmup=3, n_iters=n_it, try_cudagraph=True)
        per_d[dm] = prof
        logger.log(f"  [Exp47-Idle] RoPE_Transf     {SHORT_DEF_47[dm]:10s}: CG={prof['cudagraph_ms']:.3f}ms (ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']})", to_stdout=True)
    out["RoPE_Transformer"] = {"params": int(np_), "param_err_pct": round(err, 4), "per_defense": per_d}
    del m
    free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    s_sens = [42, 137] if smoke else SEEDS_10
    s_lm = [42, 137] if smoke else SEEDS_8

    summary: Dict[str, Any] = {
        "experiment": "exp47_universal_neuos_guard",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "sensor": {},
        "lm": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }

    # Aggregate Sensor Jobs
    for _, task, bb in SENSOR_JOBS:
        key = f"{task}_{bb}"
        d = json.loads(ckpt_path_for("SENSOR", task, bb, smoke=smoke).read_text(encoding="utf-8"))
        rows = [d["seeds"][str(s)] for s in s_sens]
        def_sum = {}
        for dm in DEFENSE_MODES_47:
            def_sum[dm] = {
                "intact_acc": describe_series([r["defenses"][dm]["intact"]["acc"] for r in rows]),
                "intact_f1": describe_series([r["defenses"][dm]["intact"]["macro_f1"] for r in rows]),
                "mean_oor_50_f1": describe_series([r["defenses"][dm]["mean_oor_50_f1"] for r in rows]),
                "mean_stealth_50_f1": describe_series([r["defenses"][dm]["mean_stealth_50_f1"] for r in rows]),
                "mean_all4_50_f1": describe_series([r["defenses"][dm]["mean_all4_50_f1"] for r in rows]),
                "mean_seu_f1": describe_series([r["defenses"][dm]["mean_seu_f1"] for r in rows]),
                "faults": {
                    fm: {
                        sk: {
                            "acc": describe_series([r["defenses"][dm]["faults"][fm][sk]["acc"] for r in rows]),
                            "macro_f1": describe_series([r["defenses"][dm]["faults"][fm][sk]["macro_f1"] for r in rows]),
                        }
                        for sk in ("0.30", "0.50")
                    }
                    for fm in FAULT_MODES_47
                },
                "seu": {
                    f"{b:.0e}": {
                        "acc": describe_series([r["defenses"][dm]["seu"][f"{b:.0e}"]["acc"] for r in rows]),
                        "macro_f1": describe_series([r["defenses"][dm]["seu"][f"{b:.0e}"]["macro_f1"] for r in rows]),
                    }
                    for b in SEU_BERS_47
                },
            }
        summary["sensor"][key] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": def_sum, "per_seed": {str(s): d["seeds"][str(s)] for s in s_sens}}

        # Paired same-checkpoint contrasts (D3 vs D2_Ranger, D3 vs D1, D2 vs D0, intact TOST)
        def _sv(dm: str, fn) -> List[float]:
            return [fn(d["seeds"][str(s)]["defenses"][dm]) for s in s_sens]

        fam = {
            "Intact_F1_D3_vs_D0": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["intact"]["macro_f1"]), _sv("D0_Undefended", lambda x: x["intact"]["macro_f1"]), 1.0),
            "OOR50_F1_D3_vs_D2_Ranger": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["mean_oor_50_f1"]), _sv("D2_Ranger_Clip", lambda x: x["mean_oor_50_f1"]), 1.0),
            "Stealth50_F1_D3_vs_D2_Ranger": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["mean_stealth_50_f1"]), _sv("D2_Ranger_Clip", lambda x: x["mean_stealth_50_f1"]), 1.0),
            "Stealth50_F1_D3_vs_D0": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["mean_stealth_50_f1"]), _sv("D0_Undefended", lambda x: x["mean_stealth_50_f1"]), 1.0),
            "SEU_F1_D3_vs_D2_Ranger": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["mean_seu_f1"]), _sv("D2_Ranger_Clip", lambda x: x["mean_seu_f1"]), 1.0),
            "SEU_F1_D3_vs_D0": paired_test_v8(_sv("D3_NeuOS_Guard_v2", lambda x: x["mean_seu_f1"]), _sv("D0_Undefended", lambda x: x["mean_seu_f1"]), 1.0),
        }
        add_holm(fam)
        summary["contrasts"][key] = fam

    # Cross-backbone comparison under D3_NeuOS_Guard_v2 (TNN vs DelayGRU with SAME universal guard!)
    for task in ("ECG5000", "UCIHAR"):
        r_tnn = summary["sensor"][f"{task}_TNN_MorphoCore"]["per_seed"]
        r_gru = summary["sensor"][f"{task}_DelayGRU"]["per_seed"]
        fam_bb = {
            "Stealth50_F1_TNN_D3_vs_GRU_D3": paired_test_v8(
                [r_tnn[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_stealth_50_f1"] for s in s_sens],
                [r_gru[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_stealth_50_f1"] for s in s_sens], 1.0,
            ),
            "OOR50_F1_TNN_D3_vs_GRU_D3": paired_test_v8(
                [r_tnn[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_oor_50_f1"] for s in s_sens],
                [r_gru[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_oor_50_f1"] for s in s_sens], 1.0,
            ),
            "SEU_F1_TNN_D3_vs_GRU_D3": paired_test_v8(
                [r_tnn[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_seu_f1"] for s in s_sens],
                [r_gru[str(s)]["defenses"]["D3_NeuOS_Guard_v2"]["mean_seu_f1"] for s in s_sens], 1.0,
            ),
        }
        add_holm(fam_bb)
        summary["contrasts"][f"{task}_Backbone_TNN_vs_GRU_under_D3"] = fam_bb

    # Aggregate LM Jobs (RoPE Transformer)
    for _, task, bb in LM_JOBS:
        d = json.loads(ckpt_path_for("LM", task, bb, smoke=smoke).read_text(encoding="utf-8"))
        rows = [d["seeds"][str(s)] for s in s_lm]
        def_sum = {}
        for dm in DEFENSE_MODES_47:
            def_sum[dm] = {
                "intact": describe_series([r["defenses"][dm]["intact"] for r in rows]),
                "mean_oor_50": describe_series([r["defenses"][dm]["mean_oor_50"] for r in rows]),
                "mean_stealth_50": describe_series([r["defenses"][dm]["mean_stealth_50"] for r in rows]),
                "mean_seu": describe_series([r["defenses"][dm]["mean_seu"] for r in rows]),
                "faults": {
                    fm: {sk: describe_series([r["defenses"][dm]["faults"][fm][sk] for r in rows]) for sk in ("0.30", "0.50")}
                    for fm in FAULT_MODES_47
                },
                "seu": {f"{b:.0e}": describe_series([r["defenses"][dm]["seu"][f"{b:.0e}"] for r in rows]) for b in SEU_BERS_47},
            }
        summary["lm"][task] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": def_sum, "per_seed": {str(s): d["seeds"][str(s)] for s in s_lm}}

        def _lv(dm: str, key: str) -> List[float]:
            return [d["seeds"][str(s)]["defenses"][dm][key] for s in s_lm]

        margin = 0.05 if task == "WikiText2" else 1.0
        fam_lm = {
            "Intact_D3_vs_D0": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "intact"), _lv("D0_Undefended", "intact"), margin),
            "OOR50_D3_vs_D2_Ranger": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "mean_oor_50"), _lv("D2_Ranger_Clip", "mean_oor_50"), margin),
            "Stealth50_D3_vs_D2_Ranger": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "mean_stealth_50"), _lv("D2_Ranger_Clip", "mean_stealth_50"), margin),
            "Stealth50_D3_vs_D0": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "mean_stealth_50"), _lv("D0_Undefended", "mean_stealth_50"), margin),
            "SEU_D3_vs_D2_Ranger": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "mean_seu"), _lv("D2_Ranger_Clip", "mean_seu"), margin),
            "SEU_D3_vs_D0": paired_test_v8(_lv("D3_NeuOS_Guard_v2", "mean_seu"), _lv("D0_Undefended", "mean_seu"), margin),
        }
        add_holm(fam_lm)
        summary["contrasts"][f"LM_{task}"] = fam_lm

    out_json = RESULTS_DIR / ("smoke_exp47_universal_neuos_guard.json" if smoke else "exp47_universal_neuos_guard.json")
    atomic_write_json(out_json, summary)

    # ==========================================================================
    # 6-Panel (2x3) Figure (PNG 300 DPI + PDF)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.8, 9.6), dpi=300)
    cols4 = ["#7f7f7f", "#4C72B0", "#DD8452", "#55A868"]
    xp = np.arange(4)

    # (a) UCI-HAR DelayGRU vs TNN_MorphoCore under 50% Stealth Faults (Macro-F1)
    ax = axes[0, 0]
    w = 0.20
    cats = ["GRU\nOOR50", "GRU\nStealth50", "TNN\nOOR50", "TNN\nStealth50"]
    for di, dm in enumerate(DEFENSE_MODES_47):
        ys = [
            summary["sensor"]["UCIHAR_DelayGRU"]["defenses"][dm]["mean_oor_50_f1"]["mean"],
            summary["sensor"]["UCIHAR_DelayGRU"]["defenses"][dm]["mean_stealth_50_f1"]["mean"],
            summary["sensor"]["UCIHAR_TNN_MorphoCore"]["defenses"][dm]["mean_oor_50_f1"]["mean"],
            summary["sensor"]["UCIHAR_TNN_MorphoCore"]["defenses"][dm]["mean_stealth_50_f1"]["mean"],
        ]
        ax.bar(xp + (di - 1.5) * w, ys, w, color=cols4[di], label=SHORT_DEF_47[dm])
    ax.set_xticks(xp); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(a) UCI-HAR: DelayGRU vs TNN Under Same Plug-In Guard")
    ax.legend(fontsize=7.2, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # (b) ECG5000 DelayGRU vs TNN_MorphoCore under 50% OOR & Stealth Faults (Macro-F1)
    ax = axes[0, 1]
    for di, dm in enumerate(DEFENSE_MODES_47):
        ys = [
            summary["sensor"]["ECG5000_DelayGRU"]["defenses"][dm]["mean_oor_50_f1"]["mean"],
            summary["sensor"]["ECG5000_DelayGRU"]["defenses"][dm]["mean_stealth_50_f1"]["mean"],
            summary["sensor"]["ECG5000_TNN_MorphoCore"]["defenses"][dm]["mean_oor_50_f1"]["mean"],
            summary["sensor"]["ECG5000_TNN_MorphoCore"]["defenses"][dm]["mean_stealth_50_f1"]["mean"],
        ]
        ax.bar(xp + (di - 1.5) * w, ys, w, color=cols4[di], label=SHORT_DEF_47[dm])
    ax.set_xticks(xp); ax.set_xticklabels(cats, fontsize=7.8)
    ax.set_ylim(0, 88); ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(b) ECG5000: Stealth In-Range Faults Break Ranger, Caught by D3")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # (c) IEEE-754 SRAM Weight Bit-Flip (SEU) Sweep on UCI-HAR DelayGRU & TNN
    ax = axes[0, 2]
    bers_x = np.arange(len(SEU_BERS_47))
    for di, dm in enumerate(DEFENSE_MODES_47):
        y_g = [summary["sensor"]["UCIHAR_DelayGRU"]["defenses"][dm]["seu"][f"{b:.0e}"]["macro_f1"]["mean"] for b in SEU_BERS_47]
        y_t = [summary["sensor"]["UCIHAR_TNN_MorphoCore"]["defenses"][dm]["seu"][f"{b:.0e}"]["macro_f1"]["mean"] for b in SEU_BERS_47]
        ax.plot(bers_x, y_g, marker="o", ls="-", lw=1.8, color=cols4[di], label=f"GRU {SHORT_DEF_47[dm]}")
        ax.plot(bers_x, y_t, marker="s", ls="--", lw=1.6, color=cols4[di])
    ax.set_xticks(bers_x); ax.set_xticklabels([f"{b:.0e}" for b in SEU_BERS_47])
    ax.set_xlabel("IEEE-754 Float32 Weight Bit-Error Rate (solid=GRU, dash=TNN)")
    ax.set_ylabel("UCI-HAR Macro-F1 (%)"); ax.set_ylim(0, 105)
    ax.set_title("(c) Physical SRAM Weight SEU Survival (Ranger vs NeuOSv2)")
    ax.legend(fontsize=6.9, loc="lower left"); ax.grid(alpha=0.3)

    # (d) RoPE Transformer (128K): WikiText-2 BPB (lower is better!)
    ax = axes[1, 0]
    lm_cats = ["Intact", "OOR50", "Stealth50", "SEU Mean"]
    for di, dm in enumerate(DEFENSE_MODES_47):
        ds_w = summary["lm"]["WikiText2"]["defenses"][dm]
        ys = [ds_w["intact"]["mean"], ds_w["mean_oor_50"]["mean"], ds_w["mean_stealth_50"]["mean"], ds_w["mean_seu"]["mean"]]
        ax.bar(xp + (di - 1.5) * w, ys, w, color=cols4[di], label=SHORT_DEF_47[dm])
    ax.set_xticks(xp); ax.set_xticklabels(lm_cats, fontsize=8.0)
    ax.set_ylabel("WikiText-2 Test BPB (lower better)")
    ax.set_title("(d) RoPE Transformer (128K): WikiText-2 Plug-In Defense")
    ax.legend(fontsize=7.2, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    # (e) RoPE Transformer (128K): MQAR Latest Accuracy (%)
    ax = axes[1, 1]
    for di, dm in enumerate(DEFENSE_MODES_47):
        ds_m = summary["lm"]["MQAR"]["defenses"][dm]
        ys = [ds_m["intact"]["mean"], ds_m["mean_oor_50"]["mean"], ds_m["mean_stealth_50"]["mean"], ds_m["mean_seu"]["mean"]]
        ax.bar(xp + (di - 1.5) * w, ys, w, color=cols4[di], label=SHORT_DEF_47[dm])
    ax.set_xticks(xp); ax.set_xticklabels(lm_cats, fontsize=8.0)
    ax.set_ylabel("MQAR Latest Accuracy (%)"); ax.set_ylim(0, 65)
    ax.set_title("(e) RoPE Transformer (128K): MQAR Plug-In Defense")
    ax.legend(fontsize=7.2, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # (f) Paired Holm-Adjusted Contrasts (D3 NeuOSv2 vs D2 Ranger)
    ax = axes[1, 2]
    c_items = [
        ("GRU HAR Stealth50: D3-D2", summary["contrasts"]["UCIHAR_DelayGRU"]["Stealth50_F1_D3_vs_D2_Ranger"], True),
        ("TNN HAR Stealth50: D3-D2", summary["contrasts"]["UCIHAR_TNN_MorphoCore"]["Stealth50_F1_D3_vs_D2_Ranger"], True),
        ("GRU ECG Stealth50: D3-D2", summary["contrasts"]["ECG5000_DelayGRU"]["Stealth50_F1_D3_vs_D2_Ranger"], True),
        ("TNN ECG Stealth50: D3-D2", summary["contrasts"]["ECG5000_TNN_MorphoCore"]["Stealth50_F1_D3_vs_D2_Ranger"], True),
        ("GRU HAR SEU: D3-D2", summary["contrasts"]["UCIHAR_DelayGRU"]["SEU_F1_D3_vs_D2_Ranger"], True),
        ("RoPE WT2 Stealth (dBPB): D2-D3", summary["contrasts"]["LM_WikiText2"]["Stealth50_D3_vs_D2_Ranger"], False),
        ("RoPE MQAR Stealth: D3-D2", summary["contrasts"]["LM_MQAR"]["Stealth50_D3_vs_D2_Ranger"], True),
    ]
    yf = np.arange(len(c_items))
    for yi, (lbl, ct, pos_good) in enumerate(c_items):
        dz = ct["cohen_dz"] if pos_good else -ct["cohen_dz"]
        dz_c = max(-6.0, min(6.0, dz))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz_c > 0) else ("#d62728" if (sig and dz_c < 0) else "#7f7f7f")
        ax.barh(yi, dz_c, height=0.56, color=col, alpha=0.86)
        ax.text(dz_c + (0.12 if dz_c >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz_c >= 0 else "right", fontsize=7.2)
    ax.axvline(0.0, color="black", lw=1.0, ls="--"); ax.margins(x=0.34)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in c_items], fontsize=7.2)
    ax.set_xlabel("Directional Cohen's d_z (+ favors D3 NeuOSv2 over D2 Ranger)")
    ax.set_title("(f) Exp 47 Holm-Adjusted Contrasts (D3 vs Ranger)")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 47 (TNN-XI): Universal Plug-In NeuOS Guard v2 vs. Ranger Clip Across 3 Clean-Trained Backbones & Stealth/SEU Faults", fontsize=11.6, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp47_universal_neuos_guard" if smoke else "exp47_universal_neuos_guard"
    fig.savefig(FIGURES_DIR / f"{stem}.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{stem}.pdf")
    plt.close(fig)
    logger.log(f"[Exp47] Saved {out_json.name} and {stem}.png/.pdf", to_stdout=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=3, metavar=("KIND", "TASK", "BACKBONE"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger(EXP47_LOG)

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], args.single_job[2], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = build_exp47_transformer(256, TARGET_LM)
            m = m.to(DEV)
            xb = torch.randint(0, 256, (32, 256), device=DEV)
            yb = torch.randint(0, 256, (32, 256), device=DEV)
            F.cross_entropy(m(xb).reshape(-1, 256), yb.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp47")
        jobs: List[List[str]] = []
        s_sens = [42, 137] if args.smoke else SEEDS_10
        s_lm = [42, 137] if args.smoke else SEEDS_8
        for kind, task, bb in SENSOR_JOBS + LM_JOBS:
            n_req = len(s_sens) if kind == "SENSOR" else len(s_lm)
            p = ckpt_path_for(kind, task, bb, smoke=args.smoke)
            done = False
            if p.exists():
                try:
                    d = json.loads(p.read_text(encoding="utf-8"))
                    done = d.get("meta", {}).get("protocol_tag") == (PROTOCOL_TAG + ("_smoke" if args.smoke else "")) and len(d.get("seeds", {})) >= n_req
                except Exception:
                    pass
            if not done:
                jobs.append(["--single-job", kind, task, bb] + (["--smoke"] if args.smoke else []))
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
