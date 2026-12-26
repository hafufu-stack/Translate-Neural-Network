"""
Experiment 57 (Part XIII / TNN-XIII):
  1. `LiquidRepairGuard (HGv4)`: Non-destructive shadow-carry protection + 2-pass robust
     cross-unit/cross-tile predictive imputation + Do-No-Harm counterfactual consistency gate.
     Clean-separated evaluation:
       - `CleanCal`: zero fault exposure during training (same ckpt: D0, D2_Ranger, D3_Old_HGv3, D4_HGv4)
       - `FaultImmunized`: generic random perturbation during training (D2_Immunized, D5_HGv4_Immunized)
     Across UCI-HAR & ECG5000 (DelayGRU, TNN_MorphoCore, 24K, n=10) and WikiText-2 (RoPE 128K, n=8):
       Intact (TOST), OOR50, Stealth50, and Unseen Faults (GainDroop 0.25x, Telegraph, SignFlip -1x 25% & 50%).
  2. Full-Tensor 100% Shared-Exponent `Full_BFP16_TMR` Physical SRAM SEU Shield (<100B TMR overhead):
     Compares `FP32_Raw` vs `Scalar_Int16_Legacy` (<2%) vs `Full_BFP16_TMR` (100%) on the exact
     same trained checkpoints across BER in {5e-5, 2e-4, 1e-3, 5e-3}.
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
from src.tnn_v12.homeoguard_v3 import restore_weight_backups_v12
from src.tnn_v13.liquid_repair_guard import (
    DEFENSE_MODES_V4,
    SEU_BERS_V4,
    SEU_MODES_V4,
    SHORT_DEF_V4,
    UNSEEN_FAULTS_V4,
    build_exp57_rope_lm,
    build_exp57_sensor_model,
    calibrate_model_hgv4,
    inject_seu_v13,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP57_LOG = RESULTS_DIR / "exp57_liquid_repair_guard_bfp16_seu.log"
PROTOCOL_TAG = "exp57_v13_hgv4_bfp16_seu_v1"
TARGET_SENSOR = 24000
TARGET_LM = 128000

SENSOR_JOBS = [
    ("SENSOR", "UCIHAR", "DelayGRU", "Clean"),
    ("SENSOR", "UCIHAR", "DelayGRU", "Immunized"),
    ("SENSOR", "UCIHAR", "TNN_MorphoCore", "Clean"),
    ("SENSOR", "UCIHAR", "TNN_MorphoCore", "Immunized"),
    ("SENSOR", "ECG5000", "DelayGRU", "Clean"),
    ("SENSOR", "ECG5000", "DelayGRU", "Immunized"),
    ("SENSOR", "ECG5000", "TNN_MorphoCore", "Clean"),
    ("SENSOR", "ECG5000", "TNN_MorphoCore", "Immunized"),
]
LM_JOBS = [
    ("LM", "WikiText2", "RoPE_Transformer", "Clean"),
    ("LM", "WikiText2", "RoPE_Transformer", "Immunized"),
]


def ckpt_path_for(kind: str, task: str, bb: str, regime: str, smoke: bool = False) -> Path:
    pre = "smoke_exp57" if smoke else "exp57"
    return RESULTS_DIR / f"{pre}_{kind}_{task}_{bb}_{regime}.json"


@torch.no_grad()
def _eval_sensor(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, fm: str = "none", ff: float = 0.0, fs: int = 0, bs: int = 256) -> Dict[str, float]:
    model.eval()
    preds, trues = [], []
    for bi, (xb, yb) in enumerate(make_loader([X, y], bs, shuffle=False)):
        lg = model(xb.to(DEV, non_blocking=True), fault_mode=fm, fault_frac=ff, fault_seed=fs + bi * 19)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
        preds.append(lg.argmax(dim=-1).cpu().numpy())
        trues.append(yb.numpy())
    yp, yt = np.concatenate(preds), np.concatenate(trues)
    return {
        "acc": round(float((yp == yt).mean() * 100.0), 4),
        "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0) * 100.0), 4),
    }


def train_eval_sensor_seed(dataset: str, bb: str, regime: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    ds = load_ecg5000_tensors(normalize=True) if dataset == "ECG5000" else load_uci_har_tensors(normalize=True)
    X_tr, y_tr, X_va, y_va, X_te, y_te = ds["X_train"], ds["y_train"], ds["X_val"], ds["y_val"], ds["X_test"], ds["y_test"]
    if smoke:
        X_tr, y_tr = X_tr[:384], y_tr[:384]
        X_va, y_va = X_va[:192], y_va[:192]
        X_te, y_te = X_te[:256], y_te[:256]

    is_imm = regime == "Immunized"
    model, n_p, err = build_exp57_sensor_model(bb, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_SENSOR, train_immunized=is_imm)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    tr_loader = make_loader([X_tr, y_tr], 128, shuffle=True, seed=seed)
    va_loader = make_loader([X_va, y_va], 128, shuffle=False)
    cw = None
    if dataset == "ECG5000":
        counts = torch.bincount(y_tr, minlength=ds["n_classes"]).float().clamp(min=1.0)
        cw = (counts.sum() / counts).pow(0.35)
        cw = (cw / cw.mean()).to(DEV)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(tr_loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = -1.0, None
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
            if v >= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_acc": round(float(best_v), 4)}
    if eval_full:
        out["guard_cal"] = calibrate_model_hgv4(model, va_loader, DEV, is_lm=False, max_batches=10)
        eval_modes = ["D2_Ranger_Clip", "D4_HGv4_LiquidRepair"] if is_imm else DEFENSE_MODES_V4
        def_res: Dict[str, Any] = {}
        for dm in eval_modes:
            model.set_defense_mode(dm)
            dr: Dict[str, Any] = {}
            dr["intact"] = _eval_sensor(model, X_te, y_te)
            rail = _eval_sensor(model, X_te, y_te, "rail_plus2", 0.50, seed * 101 + 1)
            spk = _eval_sensor(model, X_te, y_te, "spike_noise", 0.50, seed * 101 + 2)
            stk = _eval_sensor(model, X_te, y_te, "stealth_inrange_stuck", 0.50, seed * 101 + 3)
            drf = _eval_sensor(model, X_te, y_te, "stealth_drift_stale", 0.50, seed * 101 + 4)
            dr["mean_oor_50_f1"] = round(0.5 * (rail["macro_f1"] + spk["macro_f1"]), 4)
            dr["mean_stealth_50_f1"] = round(0.5 * (stk["macro_f1"] + drf["macro_f1"]), 4)
            u_f1s = []
            for ui, (um, ufrac) in enumerate(UNSEEN_FAULTS_V4):
                uk = f"{um}_{int(ufrac * 100)}"
                ur = _eval_sensor(model, X_te, y_te, um, ufrac, seed * 101 + 20 + ui)
                dr[uk] = ur
                u_f1s.append(ur["macro_f1"])
            dr["mean_unseen_f1"] = round(float(np.mean(u_f1s)), 4)
            def_res[dm] = dr
        out["defenses"] = def_res

        # Physical SRAM SEU Battery ONLY on Clean checkpoints (comparing FP32_Raw vs Scalar_Int16 vs Full_BFP16_TMR!)
        if not is_imm:
            model.set_defense_mode("D4_HGv4_LiquidRepair")
            sc_names = model.get_scalar_int16_names() if hasattr(model, "get_scalar_int16_names") else ()
            n_rep = 1 if smoke else 3
            seu_out: Dict[str, Any] = {}
            for sm in SEU_MODES_V4:
                by_ber: Dict[str, float] = {}
                meta_sm: Dict[str, Any] = {}
                for bi, ber in enumerate(SEU_BERS_V4):
                    reps = []
                    for rep in range(n_rep):
                        bk, sm_info = inject_seu_v13(model, ber=ber, seed=seed * 997 + bi * 31 + rep * 7, seu_mode=sm, scalar_int16_names=sc_names)
                        meta_sm = sm_info
                        reps.append(_eval_sensor(model, X_te, y_te)["macro_f1"])
                        restore_weight_backups_v12(model, bk)
                    by_ber[f"{ber:.0e}"] = round(float(np.mean(reps)), 4)
                seu_out[sm] = {"by_ber": by_ber, "mean_f1": round(float(np.mean(list(by_ber.values()))), 4), **meta_sm}
            out["seu_shield"] = seu_out

    del model
    free_cuda()
    return out


@torch.no_grad()
def _eval_lm_wt2(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, fm: str = "none", ff: float = 0.0, fs: int = 0, bs: int = 64) -> float:
    model.eval()
    tot_l, tot_t = 0.0, 0
    for bi, (xb, yb) in enumerate(make_loader([X, y], bs, shuffle=False)):
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(xb, fault_mode=fm, fault_frac=ff, fault_seed=fs + bi * 13)
        lg = torch.where(torch.isfinite(lg), lg, torch.zeros_like(lg))
        tot_l += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum").item())
        tot_t += int(yb.numel())
    return round(float((tot_l / max(1, tot_t)) / math.log(2.0)), 4)


def train_eval_lm_seed(regime: str, seed: int, lr: float, epochs: int, smoke: bool, eval_full: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    is_imm = regime == "Immunized"
    model, n_p, err = build_exp57_rope_lm(vocab_size=256, target_params=TARGET_LM, train_immunized=is_imm)
    model = model.to(DEV)
    model.set_defense_mode("D0_Undefended")

    d = load_wikitext2_sequences(seq_len=256)
    n_tr = 256 if smoke else min(3072, d["x_train"].shape[0])
    n_va = 64 if smoke else min(384, d["x_val"].shape[0])
    n_te = 64 if smoke else min(384, d["x_test"].shape[0])
    X_tr, y_tr = d["x_train"][:n_tr], d["y_train"][:n_tr]
    X_va, y_va = d["x_val"][:n_va], d["y_val"][:n_va]
    X_te, y_te = d["x_test"][:n_te], d["y_test"][:n_te]
    tr_loader = make_loader([X_tr, y_tr], 64, shuffle=True, seed=seed)
    va_loader = make_loader([X_va, y_va], 64, shuffle=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(tr_loader)), warmup_frac=0.10, min_lr_ratio=0.05)

    best_v, best_sd = 1e9, None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, yb in tr_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb).reshape(-1, 256), yb.reshape(-1))
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            v = _eval_lm_wt2(model, X_va, y_va)
            if v <= best_v:
                best_v = v
                best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_p), "param_err_pct": round(err, 4), "val_bpb": round(float(best_v), 4)}
    if eval_full:
        out["guard_cal"] = calibrate_model_hgv4(model, va_loader, DEV, is_lm=True, max_batches=6)
        eval_modes = ["D2_Ranger_Clip", "D4_HGv4_LiquidRepair"] if is_imm else DEFENSE_MODES_V4
        def_res: Dict[str, Any] = {}
        for dm in eval_modes:
            model.set_defense_mode(dm)
            dr: Dict[str, Any] = {}
            dr["intact"] = _eval_lm_wt2(model, X_te, y_te)
            dr["mean_oor_50"] = round(0.5 * (_eval_lm_wt2(model, X_te, y_te, "rail_plus2", 0.50, seed * 101 + 1) + _eval_lm_wt2(model, X_te, y_te, "spike_noise", 0.50, seed * 101 + 2)), 4)
            dr["mean_stealth_50"] = round(0.5 * (_eval_lm_wt2(model, X_te, y_te, "stealth_inrange_stuck", 0.50, seed * 101 + 3) + _eval_lm_wt2(model, X_te, y_te, "stealth_drift_stale", 0.50, seed * 101 + 4)), 4)
            uvs = []
            for ui, (um, ufrac) in enumerate(UNSEEN_FAULTS_V4):
                uk = f"{um}_{int(ufrac * 100)}"
                uv = _eval_lm_wt2(model, X_te, y_te, um, ufrac, seed * 101 + 20 + ui)
                dr[uk] = uv
                uvs.append(uv)
            dr["mean_unseen"] = round(float(np.mean(uvs)), 4)
            def_res[dm] = dr
        out["defenses"] = def_res

    del model
    free_cuda()
    return out


def run_single_job(kind: str, task: str, bb: str, regime: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    if kind == "SENSOR":
        seeds = [42, 137] if smoke else SEEDS_10
        epochs = 2 if smoke else 26
        val_epochs = 2 if smoke else 12
        lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]
        ds = load_ecg5000_tensors(normalize=True) if task == "ECG5000" else load_uci_har_tensors(normalize=True)
        m_tmp, n_p, err = build_exp57_sensor_model(bb, in_ch=ds["C"], n_classes=ds["n_classes"], target_params=TARGET_SENSOR)
        del m_tmp
        meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "kind": kind, "task": task, "backbone": bb, "regime": regime, "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds)}

        def _vs():
            grid, best_lr, best_v = {}, lrs[0], -1.0
            for lr in lrs:
                r = train_eval_sensor_seed(task, bb, regime, 101, lr, val_epochs, smoke, False)
                grid[f"{lr:.0e}"] = r["val_acc"]
                if r["val_acc"] > best_v:
                    best_v, best_lr = r["val_acc"], lr
            return {"selected_lr": float(best_lr), "val_grid": grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(kind, task, bb, regime, smoke), meta=meta, seeds=seeds, val_select_fn=_vs,
            run_one_seed_fn=lambda sd, vs: train_eval_sensor_seed(task, bb, regime, sd, float(vs["selected_lr"]), epochs, smoke, True),
            logger=logger, label=f"Exp57/{task}/{bb}/{regime}",
        )
    else:
        seeds = [42, 137] if smoke else SEEDS_8
        epochs = 2 if smoke else 24
        val_epochs = 2 if smoke else 10
        lrs = [3e-3] if smoke else [1e-3, 3e-3]
        m_tmp, n_p, err = build_exp57_rope_lm(vocab_size=256, target_params=TARGET_LM)
        del m_tmp
        meta = {"protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""), "kind": kind, "task": task, "backbone": bb, "regime": regime, "params": int(n_p), "param_err_pct": round(err, 4), "epochs": epochs, "n_seeds": len(seeds)}

        def _vs_lm():
            grid, best_lr, best_v = {}, lrs[0], 1e9
            for lr in lrs:
                r = train_eval_lm_seed(regime, 101, lr, val_epochs, smoke, False)
                grid[f"{lr:.0e}"] = r["val_bpb"]
                if r["val_bpb"] < best_v:
                    best_v, best_lr = r["val_bpb"], lr
            return {"selected_lr": float(best_lr), "val_grid": grid}

        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(kind, task, bb, regime, smoke), meta=meta, seeds=seeds, val_select_fn=_vs_lm,
            run_one_seed_fn=lambda sd, vs: train_eval_lm_seed(regime, sd, float(vs["selected_lr"]), epochs, smoke, True),
            logger=logger, label=f"Exp57/LM/{regime}",
        )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof: Dict[str, Any] = {}
    x_s = torch.randn((16, 128, 9), device=DEV)
    for bb in ("DelayGRU", "TNN_MorphoCore"):
        m, n_p, err = build_exp57_sensor_model(bb, in_ch=9, n_classes=6, target_params=TARGET_SENSOR)
        m = m.to(DEV).eval()
        prof[bb] = {"params": int(n_p), "param_err_pct": round(err, 4), "per_defense": {}}
        for dm in ("D0_Undefended", "D2_Ranger_Clip", "D4_HGv4_LiquidRepair"):
            m.set_defense_mode(dm)
            p = profile_idle_gpu_model(m, x_s, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
            prof[bb]["per_defense"][dm] = p
            logger.log(f"[Exp57 IdleGPU] {bb}/{dm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
        del m; free_cuda()

    x_lm = torch.randint(0, 256, (1, 256), device=DEV)
    m, n_p, err = build_exp57_rope_lm(vocab_size=256, target_params=TARGET_LM)
    m = m.to(DEV).eval()
    prof["RoPE_Transformer"] = {"params": int(n_p), "param_err_pct": round(err, 4), "per_defense": {}}
    for dm in ("D0_Undefended", "D2_Ranger_Clip", "D4_HGv4_LiquidRepair"):
        m.set_defense_mode(dm)
        p = profile_idle_gpu_model(m, x_lm, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        prof["RoPE_Transformer"]["per_defense"][dm] = p
        logger.log(f"[Exp57 IdleGPU] RoPE/{dm}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}")
    del m; free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    s10 = [42, 137] if smoke else SEEDS_10
    s8 = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp57_liquid_repair_guard_bfp16_seu",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "sensor": {},
        "lm": {},
        "contrasts": {},
    }

    scache: Dict[str, List[Dict[str, Any]]] = {}
    for _, task, bb, reg in SENSOR_JOBS:
        key = f"{task}_{bb}_{reg}"
        d = json.loads(ckpt_path_for("SENSOR", task, bb, reg, smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in s10]
        scache[key] = rs
        eval_modes = ["D2_Ranger_Clip", "D4_HGv4_LiquidRepair"] if reg == "Immunized" else DEFENSE_MODES_V4
        defs = {}
        for dm in eval_modes:
            defs[dm] = {
                "intact_f1": describe_series([r["defenses"][dm]["intact"]["macro_f1"] for r in rs]),
                "mean_oor_50_f1": describe_series([r["defenses"][dm]["mean_oor_50_f1"] for r in rs]),
                "mean_stealth_50_f1": describe_series([r["defenses"][dm]["mean_stealth_50_f1"] for r in rs]),
                "gain_droop_50_f1": describe_series([r["defenses"][dm]["unseen_gain_droop_025_50"]["macro_f1"] for r in rs]),
                "telegraph_50_f1": describe_series([r["defenses"][dm]["unseen_intermittent_telegraph_50"]["macro_f1"] for r in rs]),
                "signflip_25_f1": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_25"]["macro_f1"] for r in rs]),
                "signflip_50_f1": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_50"]["macro_f1"] for r in rs]),
                "mean_unseen_f1": describe_series([r["defenses"][dm]["mean_unseen_f1"] for r in rs]),
            }
        rec: Dict[str, Any] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": defs}
        if reg == "Clean":
            seu_agg = {}
            for sm in SEU_MODES_V4:
                seu_agg[sm] = {
                    "mean_f1": describe_series([r["seu_shield"][sm]["mean_f1"] for r in rs]),
                    "by_ber": {f"{b:.0e}": describe_series([r["seu_shield"][sm]["by_ber"][f"{b:.0e}"] for r in rs]) for b in SEU_BERS_V4},
                    "tmr_overhead_bytes": int(rs[0]["seu_shield"][sm]["tmr_overhead_bytes"]),
                    "protected_param_pct": float(rs[0]["seu_shield"][sm]["protected_param_pct"]),
                }
            rec["seu_shield"] = seu_agg
        summary["sensor"][key] = rec

    lcache: Dict[str, List[Dict[str, Any]]] = {}
    for _, task, bb, reg in LM_JOBS:
        key = f"{task}_{reg}"
        d = json.loads(ckpt_path_for("LM", task, bb, reg, smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in s8]
        lcache[key] = rs
        eval_modes = ["D2_Ranger_Clip", "D4_HGv4_LiquidRepair"] if reg == "Immunized" else DEFENSE_MODES_V4
        defs = {}
        for dm in eval_modes:
            defs[dm] = {
                "intact": describe_series([r["defenses"][dm]["intact"] for r in rs]),
                "mean_oor_50": describe_series([r["defenses"][dm]["mean_oor_50"] for r in rs]),
                "mean_stealth_50": describe_series([r["defenses"][dm]["mean_stealth_50"] for r in rs]),
                "gain_droop_50": describe_series([r["defenses"][dm]["unseen_gain_droop_025_50"] for r in rs]),
                "telegraph_50": describe_series([r["defenses"][dm]["unseen_intermittent_telegraph_50"] for r in rs]),
                "signflip_25": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_25"] for r in rs]),
                "signflip_50": describe_series([r["defenses"][dm]["unseen_sign_flip_minus1_50"] for r in rs]),
                "mean_unseen": describe_series([r["defenses"][dm]["mean_unseen"] for r in rs]),
            }
        summary["lm"][key] = {"meta": d["meta"], "val_selection": d["val_selection"], "defenses": defs}

    # Paired Statistical Contrasts
    ug = scache["UCIHAR_DelayGRU_Clean"]
    ug_imm = scache["UCIHAR_DelayGRU_Immunized"]
    ut = scache["UCIHAR_TNN_MorphoCore_Clean"]
    et = scache["ECG5000_TNN_MorphoCore_Clean"]
    wt = lcache["WikiText2_Clean"]

    ct = {
        "WT2_Intact_HGv4Clean_vs_D0_TOST002": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["intact"] for r in wt], [r["defenses"]["D0_Undefended"]["intact"] for r in wt], tost_margin=0.02),
        "WT2_Stealth50_HGv4Clean_vs_Ranger": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["mean_stealth_50"] for r in wt], [r["defenses"]["D2_Ranger_Clip"]["mean_stealth_50"] for r in wt], tost_margin=0.05),
        "HAR_GRU_UnseenMean_HGv4Clean_vs_OldHGv3": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["mean_unseen_f1"] for r in ug], [r["defenses"]["D3_Old_HGv3"]["mean_unseen_f1"] for r in ug], tost_margin=1.5),
        "HAR_GRU_UnseenMean_HGv4Clean_vs_Ranger": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["mean_unseen_f1"] for r in ug], [r["defenses"]["D2_Ranger_Clip"]["mean_unseen_f1"] for r in ug], tost_margin=1.5),
        "HAR_GRU_Stealth50_HGv4Clean_vs_Ranger": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["mean_stealth_50_f1"] for r in ug], [r["defenses"]["D2_Ranger_Clip"]["mean_stealth_50_f1"] for r in ug], tost_margin=1.5),
        "HAR_GRU_SignFlip25_HGv4Clean_vs_Ranger": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["unseen_sign_flip_minus1_25"]["macro_f1"] for r in ug], [r["defenses"]["D2_Ranger_Clip"]["unseen_sign_flip_minus1_25"]["macro_f1"] for r in ug], tost_margin=1.5),
        "HAR_GRU_UnseenMean_HGv4Imm_vs_RangerClean": paired_test_v8([r["defenses"]["D4_HGv4_LiquidRepair"]["mean_unseen_f1"] for r in ug_imm], [r["defenses"]["D2_Ranger_Clip"]["mean_unseen_f1"] for r in ug], tost_margin=1.5),
        "HAR_TNN_SEU_BFP16TMR_vs_FP32Raw": paired_test_v8([r["seu_shield"]["Full_BFP16_TMR"]["mean_f1"] for r in ut], [r["seu_shield"]["FP32_Raw"]["mean_f1"] for r in ut], tost_margin=1.5),
        "HAR_TNN_SEU_BFP16TMR_vs_ScalarInt16": paired_test_v8([r["seu_shield"]["Full_BFP16_TMR"]["mean_f1"] for r in ut], [r["seu_shield"]["Scalar_Int16_Legacy"]["mean_f1"] for r in ut], tost_margin=1.5),
        "HAR_GRU_SEU_BFP16TMR_vs_FP32Raw": paired_test_v8([r["seu_shield"]["Full_BFP16_TMR"]["mean_f1"] for r in ug], [r["seu_shield"]["FP32_Raw"]["mean_f1"] for r in ug], tost_margin=1.5),
        "ECG_TNN_SEU_BFP16TMR_vs_FP32Raw": paired_test_v8([r["seu_shield"]["Full_BFP16_TMR"]["mean_f1"] for r in et], [r["seu_shield"]["FP32_Raw"]["mean_f1"] for r in et], tost_margin=1.5),
    }
    add_holm(ct)
    summary["contrasts"] = ct
    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp57_liquid_repair_guard_bfp16_seu.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=300)
        cols = ["#7f7f7f", "#DD8452", "#C44E52", "#4C72B0", "#55A868"]

        # (a) UCI-HAR DelayGRU: Unseen Faults Breakthrough (D2 Ranger vs D3 Old-HGv3 vs D4 HGv4 Clean vs D5 HGv4 Imm)
        ax = axes[0, 0]
        ukeys = ["gain_droop_50_f1", "telegraph_50_f1", "signflip_25_f1", "signflip_50_f1"]
        ulbls = ["GainDroop\n0.25x", "Telegraph\n50%", "SignFlip\n25%", "SignFlip\n50%"]
        xu = np.arange(4); w = 0.19
        src_c = summary["sensor"]["UCIHAR_DelayGRU_Clean"]["defenses"]
        src_i = summary["sensor"]["UCIHAR_DelayGRU_Immunized"]["defenses"]
        series_a = [
            ("D2 Ranger", [src_c["D2_Ranger_Clip"][k]["mean"] for k in ukeys], "#DD8452"),
            ("D3 Old-HGv3", [src_c["D3_Old_HGv3"][k]["mean"] for k in ukeys], "#C44E52"),
            ("D4 HGv4 Clean", [src_c["D4_HGv4_LiquidRepair"][k]["mean"] for k in ukeys], "#4C72B0"),
            ("D5 HGv4 Imm", [src_i["D4_HGv4_LiquidRepair"][k]["mean"] for k in ukeys], "#55A868"),
        ]
        for i, (lb, ys, c) in enumerate(series_a):
            ax.bar(xu + (i - 1.5) * w, ys, w, color=c, label=lb)
        ax.set_xticks(xu); ax.set_xticklabels(ulbls, fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("(a) UCI-HAR DelayGRU: Unseen Adversarial Faults")
        ax.legend(fontsize=7.0, loc="lower left"); ax.grid(axis="y", alpha=0.3)

        # (b) UCI-HAR DelayGRU: Known Faults (Intact, OOR50, Stealth50)
        ax = axes[0, 1]
        kkeys = ["intact_f1", "mean_oor_50_f1", "mean_stealth_50_f1"]
        xk = np.arange(3)
        for i, (lb, ys, c) in enumerate([
            ("D0 Undef", [src_c["D0_Undefended"][k]["mean"] for k in kkeys], "#7f7f7f"),
            ("D2 Ranger", [src_c["D2_Ranger_Clip"][k]["mean"] for k in kkeys], "#DD8452"),
            ("D3 Old-HGv3", [src_c["D3_Old_HGv3"][k]["mean"] for k in kkeys], "#C44E52"),
            ("D4 HGv4 Clean", [src_c["D4_HGv4_LiquidRepair"][k]["mean"] for k in kkeys], "#4C72B0"),
        ]):
            ax.bar(xk + (i - 1.5) * w, ys, w, color=c, label=lb)
        ax.set_xticks(xk); ax.set_xticklabels(["Intact", "OOR50", "Stealth50"], fontsize=8.5)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("(b) UCI-HAR DelayGRU: Classic & Intact Parity")
        ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

        # (c) UCI-HAR TNN_MorphoCore: Unseen & Stealth Summary
        ax = axes[0, 2]
        tc = summary["sensor"]["UCIHAR_TNN_MorphoCore_Clean"]["defenses"]
        ck = ["intact_f1", "mean_stealth_50_f1", "mean_unseen_f1"]
        for i, (lb, dm, c) in enumerate([("D0 Undef", "D0_Undefended", "#7f7f7f"), ("D2 Ranger", "D2_Ranger_Clip", "#DD8452"), ("D3 Old-HGv3", "D3_Old_HGv3", "#C44E52"), ("D4 HGv4 Clean", "D4_HGv4_LiquidRepair", "#4C72B0")]):
            ax.bar(xk + (i - 1.5) * w, [tc[dm][k]["mean"] for k in ck], w, color=c, label=lb)
        ax.set_xticks(xk); ax.set_xticklabels(["Intact", "Stealth50", "UnseenMean"], fontsize=8.2)
        ax.set_ylim(0, 108); ax.set_ylabel("Macro-F1 (%)")
        ax.set_title("(c) UCI-HAR TNN_MorphoCore: 3D Neighbor Repair")
        ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

        # (d) RoPE Transformer 128K WikiText-2 BPB
        ax = axes[1, 0]
        wc = summary["lm"]["WikiText2_Clean"]["defenses"]
        wk = ["intact", "mean_oor_50", "mean_stealth_50", "mean_unseen"]
        xw = np.arange(4)
        for i, (lb, dm, c) in enumerate([("D0 Undef", "D0_Undefended", "#7f7f7f"), ("D2 Ranger", "D2_Ranger_Clip", "#DD8452"), ("D3 Old-HGv3", "D3_Old_HGv3", "#C44E52"), ("D4 HGv4 Clean", "D4_HGv4_LiquidRepair", "#4C72B0")]):
            ax.bar(xw + (i - 1.5) * w, [min(12.0, wc[dm][k]["mean"]) for k in wk], w, color=c, label=lb)
        ax.set_xticks(xw); ax.set_xticklabels(["Intact", "OOR50", "Stealth50", "Unseen"], fontsize=8)
        ax.set_ylabel("WikiText-2 BPB (capped 12, lower better)")
        ax.set_title("(d) RoPE 128K WikiText-2 Do-No-Harm Guard")
        ax.legend(fontsize=7.0); ax.grid(axis="y", alpha=0.3)

        # (e) Full_BFP16_TMR SEU Shield on UCI-HAR (TNN & DelayGRU)
        ax = axes[1, 1]
        bx = np.arange(len(SEU_BERS_V4))
        bl = [f"{b:.0e}" for b in SEU_BERS_V4]
        st_u = summary["sensor"]["UCIHAR_TNN_MorphoCore_Clean"]["seu_shield"]
        sg_u = summary["sensor"]["UCIHAR_DelayGRU_Clean"]["seu_shield"]
        for sm, lb, col, mk in [("FP32_Raw", "TNN FP32_Raw", "#C44E52", "s"), ("Scalar_Int16_Legacy", "TNN <2% int16", "#DD8452", "^"), ("Full_BFP16_TMR", "TNN Full-BFP16-TMR", "#55A868", "o")]:
            ax.errorbar(bx, [st_u[sm]["by_ber"][b]["mean"] for b in bl], yerr=[st_u[sm]["by_ber"][b]["sd"] for b in bl], marker=mk, capsize=3, color=col, label=lb)
        ax.plot(bx, [sg_u["Full_BFP16_TMR"]["by_ber"][b]["mean"] for b in bl], marker="D", ls="--", color="#4C72B0", label="GRU Full-BFP16-TMR")
        ax.set_xticks(bx); ax.set_xticklabels(bl, fontsize=8.5)
        ax.set_ylim(0, 105); ax.set_xlabel("Physical SRAM Weight BER"); ax.set_ylabel("UCI-HAR Macro-F1 (%)")
        ax.set_title("(e) 100% Full-Tensor BFP16-TMR SEU Shield (HAR)")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (f) Full_BFP16_TMR SEU Shield on ECG5000 (TNN & DelayGRU)
        ax = axes[1, 2]
        st_e = summary["sensor"]["ECG5000_TNN_MorphoCore_Clean"]["seu_shield"]
        sg_e = summary["sensor"]["ECG5000_DelayGRU_Clean"]["seu_shield"]
        for sm, lb, col, mk in [("FP32_Raw", "TNN FP32_Raw", "#C44E52", "s"), ("Scalar_Int16_Legacy", "TNN <2% int16", "#DD8452", "^"), ("Full_BFP16_TMR", "TNN Full-BFP16-TMR", "#55A868", "o")]:
            ax.errorbar(bx, [st_e[sm]["by_ber"][b]["mean"] for b in bl], yerr=[st_e[sm]["by_ber"][b]["sd"] for b in bl], marker=mk, capsize=3, color=col, label=lb)
        ax.plot(bx, [sg_e["Full_BFP16_TMR"]["by_ber"][b]["mean"] for b in bl], marker="D", ls="--", color="#4C72B0", label="GRU Full-BFP16-TMR")
        ax.set_xticks(bx); ax.set_xticklabels(bl, fontsize=8.5)
        ax.set_ylim(0, 105); ax.set_xlabel("Physical SRAM Weight BER"); ax.set_ylabel("ECG5000 Macro-F1 (%)")
        ax.set_title("(f) 100% Full-Tensor BFP16-TMR SEU Shield (ECG)")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        fig.suptitle("Exp 57: LiquidRepairGuard (HGv4) Do-No-Harm Imputation & 100% Full-Tensor BFP16-TMR SEU Shield", fontsize=12.2, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp57_liquid_repair_guard_bfp16_seu.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp57_liquid_repair_guard_bfp16_seu.pdf")
        plt.close(fig)

    logger.log(f"[Exp57 DONE] Wrote {out_json.name}")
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
    logger = MarathonLogger(EXP57_LOG)

    if args.worker_job:
        k, t, b, r = args.worker_job.split(":", 3)
        run_single_job(k, t, b, r, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            m, _, _ = build_exp57_rope_lm(256, TARGET_LM)
            m = m.to(DEV)
            x = torch.randint(0, 256, (64, 256), device=DEV)
            F.cross_entropy(m(x).reshape(-1, 256), x.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp57")
        jobs = [f"{k}:{t}:{b}:{r}" for (k, t, b, r) in (SENSOR_JOBS + LM_JOBS)]
        if args.smoke:
            for j in jobs:
                k, t, b, r = j.split(":", 3)
                run_single_job(k, t, b, r, smoke=True, logger=logger)
        else:
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", j] for j in jobs],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
