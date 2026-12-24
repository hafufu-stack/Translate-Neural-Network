"""
Experiment 42 (Part IX-A / TNN-IX — Cloud Pre-Scaling Verification):
WaveFormer Bimodality Cure (AntiSaddle) & Exact Single-Step Anti-Phase Delta O(1) Phasor Memory.

Compares 6 strictly parameter-matched (~128K +/- 1.0%) architectures:
  - B1_RoPE_Baseline            (tnn_v8 WF1 RoPE + SwiGLU ref)
  - B2_WaveFormer_v8_Ref        (tnn_v8 WF3 ref reproducing MQAR bimodality)
  - B3_WaveFormer_AntiSaddle    (WF3 + Causal Short-Conv + Multi-scale phase init + gamma warmup)
  - B4_O1Phasor_v8_Ref          (tnn_v8 WF4 ref with legacy 1/sqrt(L) + cap_8 memory)
  - B5_O1Phasor_ExactDelta      (B4 + Exact chunk-parallel WY complex anti-phase delta rule)
  - B6_O1Phasor_Unified_V6Cand  (B5 ExactDelta O(1) memory + B3 AntiSaddle — cloud scaling candidate)

Tasks (100% offline with --assert-offline):
  - A1: Online MQAR-Overwrite Standard (T=128, 4 keys / 2 overwrites, n=16 seeds -> bimodality & escape rate)
  - A2: Online MQAR-Overwrite Hard OOW (T=256, 6 keys / 3 overwrites, ALL writes/overwrites > W=32, n=8 seeds)
  - B : Noisy NIAH 8x Extrapolation (train T=128 -> eval T=128..1024, n=5 seeds -> non-regression)
  - C : Real WikiText-2 Natural Prose (T=256, n=5 seeds -> non-regression + O(1) state & CUDA Graph profile)
"""
import argparse
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_5,
    SEEDS_8,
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
from src.tnn_v9 import (
    MODELS_EXP42,
    SEEDS_16,
    SHORT_EXP42,
    build_waveformer_v9_matched,
    gen_a1_mqar_standard,
    gen_a2_mqar_hard_oow,
)
from src.tnn_v9.benchmarks_v9 import (
    gen_wfb_noisy_niah,
    load_wikitext2_sequences,
    make_loader,
    verify_v5_cache_ready,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PAPERS_DIR = REPO_ROOT / "papers"
EXP42_LOG = RESULTS_DIR / "exp42_bimodality_cure.log"
PROTOCOL_TAG = "exp42_v9_bimodality_exactdelta_v1"
TARGET_PARAMS = 128000
TASKS = ["A1", "A2", "B", "C"]
LR_GRID = [1e-3, 3e-3, 6e-3]
B_EVAL_LENS = [128, 256, 512, 768, 1024]
ESCAPE_THRESH = 80.0


def seeds_for_task(task: str, smoke: bool = False) -> List[int]:
    if smoke:
        return [42, 137]
    if task == "A1":
        return list(SEEDS_16)
    if task == "A2":
        return list(SEEDS_8)
    return list(SEEDS_5)


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    prefix = "smoke_exp42" if smoke else "exp42"
    return RESULTS_DIR / f"{prefix}_{task}_{variant}.json"


def _build_for_task(task: str, variant: str):
    if task in ("A1", "A2"):
        return build_waveformer_v9_matched(
            variant, vocab_size=64, out_dim=64, target_params=TARGET_PARAMS, tie_embeddings=True
        )
    if task == "B":
        return build_waveformer_v9_matched(
            variant, vocab_size=64, out_dim=16, target_params=TARGET_PARAMS, tie_embeddings=False
        )
    if task == "C":
        return build_waveformer_v9_matched(
            variant, vocab_size=256, out_dim=256, target_params=TARGET_PARAMS, tie_embeddings=True
        )
    raise ValueError(f"Unknown task: {task}")


def _get_task_data(task: str, seed: int, smoke: bool = False) -> Dict[str, Any]:
    if task == "A1":
        nev = 128 if smoke else 512
        return {
            "val": gen_a1_mqar_standard(nev, seed=9001),
            "test": gen_a1_mqar_standard(nev, seed=9901),
        }
    if task == "A2":
        nev = 128 if smoke else 512
        return {
            "val": gen_a2_mqar_hard_oow(nev, seed=9011),
            "test": gen_a2_mqar_hard_oow(nev, seed=9911),
        }
    if task == "B":
        ntr = 256 if smoke else 3072
        nev = 96 if smoke else 384
        out = {
            "train": gen_wfb_noisy_niah(ntr, seq_len=128, seed=seed * 17 + 2),
            "val": gen_wfb_noisy_niah(nev, seq_len=128, seed=9002),
        }
        for idx, T_ev in enumerate(B_EVAL_LENS):
            out[f"test_{T_ev}"] = gen_wfb_noisy_niah(nev, seq_len=T_ev, seed=9902 + idx)
        return out
    if task == "C":
        ntr = 256 if smoke else 3072
        nev = 128 if smoke else 512
        return load_wikitext2_sequences(seq_len=256, n_train=ntr, n_val=nev, n_test=nev, seed=seed * 17 + 3)
    raise ValueError(f"Unknown task: {task}")


@torch.no_grad()
def _eval_mqar(model: torch.nn.Module, split: Dict[str, torch.Tensor], bs: int = 48) -> Dict[str, float]:
    model.eval()
    loader = make_loader([split["x"], split["y_target"], split["stale_target"], split["is_overwrite"]], bs, shuffle=False)
    tot_q = ok_latest = tot_ovw = ok_ovw = stale_hits = tot_ret = ok_ret = 0
    for xb, yb, sb, ovwb in loader:
        xb, yb, sb, ovwb = xb.to(DEV), yb.to(DEV), sb.to(DEV), ovwb.to(DEV)
        lg = model(xb)
        pred = lg.argmax(dim=-1)
        qmask = yb != -100
        if qmask.any():
            tot_q += int(qmask.sum().item())
            ok_latest += int((pred[qmask] == yb[qmask]).sum().item())
        omask = qmask & ovwb
        if omask.any():
            tot_ovw += int(omask.sum().item())
            ok_ovw += int((pred[omask] == yb[omask]).sum().item())
            stale_hits += int((pred[omask] == sb[omask]).sum().item())
        rmask = qmask & (~ovwb)
        if rmask.any():
            tot_ret += int(rmask.sum().item())
            ok_ret += int((pred[rmask] == yb[rmask]).sum().item())
    return {
        "latest_acc": 100.0 * ok_latest / max(1, tot_q),
        "overwrite_acc": 100.0 * ok_ovw / max(1, tot_ovw),
        "retained_acc": 100.0 * ok_ret / max(1, tot_ret),
        "stale_echo_rate": 100.0 * stale_hits / max(1, tot_ovw),
    }


@torch.no_grad()
def _eval_niah(model: torch.nn.Module, split: Dict[str, torch.Tensor], bs: int = 32) -> Dict[str, float]:
    model.eval()
    loader = make_loader([split["x"], split["y"], split["decoy_y"]], bs, shuffle=False)
    tot = ok = decoy_hits = 0
    for xb, yb, db in loader:
        xb, yb, db = xb.to(DEV), yb.to(DEV), db.to(DEV)
        pred = model(xb, return_last=True).argmax(dim=-1)
        tot += int(yb.numel())
        ok += int((pred == yb).sum().item())
        decoy_hits += int((pred == db).sum().item())
    return {
        "acc": 100.0 * ok / max(1, tot),
        "decoy_error_rate": 100.0 * decoy_hits / max(1, tot),
    }


@torch.no_grad()
def _eval_wt2(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 48) -> Dict[str, float]:
    model.eval()
    loader = make_loader([x, y], bs, shuffle=False)
    tot_nats = 0.0
    tot_toks = 0
    for xb, yb in loader:
        xb, yb = xb.to(DEV), yb.to(DEV)
        lg = model(xb)
        loss_sum = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum")
        tot_nats += float(loss_sum.item())
        tot_toks += int(yb.numel())
    ce = tot_nats / max(1, tot_toks)
    bpb = ce / math.log(2.0)
    ppl = math.exp(min(20.0, ce))
    return {"ce": ce, "bpb": bpb, "ppl": ppl}


def train_and_eval_one_seed(
    task: str,
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool = False,
    eval_test: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    model, n_params, err_pct = _build_for_task(task, variant)
    model = model.to(DEV)
    data = _get_task_data(task, seed=seed, smoke=smoke)
    bs = 64 if task in ("A1", "B") else 48
    n_mqar_ep = 256 if smoke else 4096

    if task in ("A1", "A2"):
        steps_per_ep = math.ceil(n_mqar_ep / bs)
        tr_loader = None
    elif task == "B":
        tr_loader = make_loader([data["train"]["x"], data["train"]["y"]], bs, shuffle=True, seed=seed)
        steps_per_ep = len(tr_loader)
    else:
        tr_loader = make_loader([data["x_train"], data["y_train"]], bs, shuffle=True, seed=seed)
        steps_per_ep = len(tr_loader)

    total_steps = max(1, epochs * steps_per_ep)
    gamma_warmup_steps = max(1, int(round(0.15 * total_steps)))
    wd = 1e-4 if task in ("A1", "A2") else 1e-2
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_score = -1e9 if task in ("A1", "A2", "B") else 1e9
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    global_step = 0
    diverged = False

    for ep in range(epochs):
        model.train()
        if task == "A1":
            ep_sp = gen_a1_mqar_standard(n_mqar_ep, seed=seed * 10007 + ep * 131)
            cur_loader = make_loader([ep_sp["x"], ep_sp["y_target"]], bs, shuffle=True, seed=seed + ep)
        elif task == "A2":
            ep_sp = gen_a2_mqar_hard_oow(n_mqar_ep, seed=seed * 10009 + ep * 137)
            cur_loader = make_loader([ep_sp["x"], ep_sp["y_target"]], bs, shuffle=True, seed=seed + ep)
        else:
            cur_loader = tr_loader

        for xb, yb in cur_loader:
            # Gradual anti-phase interference release during first 15% of steps (B3 & B6 only; no-op elsewhere)
            w_scale = 0.25 + 0.75 * min(1.0, float(global_step) / float(gamma_warmup_steps))
            model.set_gamma_warmup(w_scale)

            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if task in ("A1", "A2"):
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), ignore_index=-100)
            elif task == "B":
                lg = model(xb, return_last=True)
                loss = F.cross_entropy(lg, yb)
            else:
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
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

        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            if ep == epochs - 1:
                model.set_gamma_warmup(1.0)
            if task in ("A1", "A2"):
                v = _eval_mqar(model, data["val"], bs=bs)["latest_acc"]
                if v >= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            elif task == "B":
                v = _eval_niah(model, data["val"], bs=64)["acc"]
                if v >= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            else:
                v = _eval_wt2(model, data["x_val"], data["y_val"], bs=48)["bpb"]
                if v <= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})
    model.set_gamma_warmup(1.0)

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
        "diverged": bool(diverged),
    }
    if task in ("A1", "A2"):
        out["val_latest_acc"] = float(best_score) if not diverged else 0.0
        if eval_test:
            res_te = _eval_mqar(model, data["test"], bs=bs)
            out.update(res_te)
            out["escaped_80"] = bool(res_te["latest_acc"] >= ESCAPE_THRESH)
    elif task == "B":
        out["val_acc"] = float(best_score) if not diverged else 0.0
        if eval_test:
            bs_map = {128: 64, 256: 32, 512: 16, 768: 8, 1024: 8}
            for T_ev in B_EVAL_LENS:
                res_t = _eval_niah(model, data[f"test_{T_ev}"], bs=bs_map[T_ev])
                out[f"acc_{T_ev}"] = res_t["acc"]
                if T_ev == 128:
                    out["decoy_err_128"] = res_t["decoy_error_rate"]
            out["extrap_drop_512"] = out["acc_512"] - out["acc_128"]
            out["extrap_drop_1024"] = out["acc_1024"] - out["acc_128"]
    else:
        out["val_bpb"] = float(best_score) if not diverged else 9.99
        if eval_test:
            out.update(_eval_wt2(model, data["x_test"], data["y_test"], bs=48))

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_single_job(task: str, variant: str, smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(EXP42_LOG)
    seeds = seeds_for_task(task, smoke=smoke)
    epochs_map = {"A1": 35, "A2": 35, "B": 26, "C": 28}
    val_epochs_map = {"A1": 16, "A2": 16, "B": 12, "C": 12}
    epochs = 2 if smoke else epochs_map[task]
    val_epochs = 2 if smoke else val_epochs_map[task]
    val_seeds = [101] if smoke else ([101, 202] if task == "A1" else [101])
    lrs = [3e-3] if smoke else LR_GRID

    m_tmp, n_params, err_pct = _build_for_task(task, variant)
    macs_256 = m_tmp.estimate_macs(256)
    dm = m_tmp.d_model
    dff = m_tmp.d_ff
    mem64 = round(m_tmp.state_memory_kb(64, batch_size=1), 3)
    mem1024 = round(m_tmp.state_memory_kb(1024, batch_size=1), 3)
    del m_tmp

    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "d_model": int(dm),
        "d_ff": int(dff),
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
        "macs_256": int(macs_256),
        "state_mem_kb_64": mem64,
        "state_mem_kb_1024": mem1024,
        "is_o1_constant": bool(abs(mem1024 - mem64) < 1e-6),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid_scores = {}
        best_lr = lrs[0]
        best_obj = -1e9 if task in ("A1", "A2", "B") else 1e9
        for lr in lrs:
            vals = []
            for vs in val_seeds:
                res = train_and_eval_one_seed(
                    task, variant, seed=vs, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False
                )
                sc = res["val_latest_acc"] if task in ("A1", "A2") else (res["val_acc"] if task == "B" else res["val_bpb"])
                vals.append(float(sc))
            mean_v = float(np.mean(vals))
            sd_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            # Stability-penalized objective (val_mean - 0.25 * val_sd for acc; + 0.25 * val_sd for BPB)
            obj = (mean_v - 0.25 * sd_v) if task in ("A1", "A2", "B") else (mean_v + 0.25 * sd_v)
            grid_scores[f"{lr:.0e}"] = {"mean": round(mean_v, 4), "sd": round(sd_v, 4), "obj": round(obj, 4)}
            is_better = (obj > best_obj) if task in ("A1", "A2", "B") else (obj < best_obj)
            if is_better:
                best_obj = obj
                best_lr = lr
        return {"selected": {"lr": float(best_lr)}, "val_seeds": list(val_seeds), "grid": grid_scores}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        lr_star = float(val_info["selected"]["lr"])
        return train_and_eval_one_seed(task, variant, seed=s, lr=lr_star, epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_path=ckpt_path_for(task, variant, smoke=smoke),
        meta=meta,
        seeds=seeds,
        run_one_seed_fn=_run_seed,
        val_select_fn=_val_select,
        logger=log,
        label=f"Exp42/{task}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(EXP42_LOG)
    log.log("[Exp42] Running single-process Idle-GPU timing, CUDAGraph & T=64..1024 O(1) audit...", to_stdout=True)
    out: Dict[str, Any] = {}
    lens = [64, 128, 256, 512, 1024]
    n_iters = 6 if smoke else 20
    for variant in MODELS_EXP42:
        # Profile on Task C (vocab=256, T=256) directly matching Exp 37 Idle-GPU spec
        model, n_params, err_pct = _build_for_task("C", variant)
        model = model.to(DEV).eval()
        sample_x = torch.randint(0, 256, (16, 256), device=DEV)
        prof = profile_idle_gpu_model(model, sample_x, n_warmup=3, n_iters=n_iters, try_cudagraph=True)
        mem_curve = {str(T): round(model.state_memory_kb(T, batch_size=1), 3) for T in lens}
        out[variant] = {
            "d_model": int(model.d_model),
            "d_ff": int(model.d_ff),
            "params": int(n_params),
            "param_err_pct": round(err_pct, 4),
            "macs_256": int(model.estimate_macs(256)),
            "state_mem_kb": mem_curve,
            "is_o1_constant": bool(abs(mem_curve["1024"] - mem_curve["64"]) < 1e-6),
            **prof,
        }
        log.log(
            f"  [Exp42-Idle] {SHORT_EXP42[variant]:10s}: CG={prof['cudagraph_ms']:.2f}ms "
            f"(ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']}) "
            f"tok/s={prof['tokens_per_sec']:.0f} mem64={mem_curve['64']}KB mem1024={mem_curve['1024']}KB "
            f"O1={out[variant]['is_o1_constant']}",
            to_stdout=True,
        )
        del model
        free_cuda()
    return out


def _scan_finite(obj: Any) -> Dict[str, int]:
    total = 0
    bad = 0

    def _walk(x: Any) -> None:
        nonlocal total, bad
        if isinstance(x, dict):
            for v in x.values():
                _walk(v)
        elif isinstance(x, list):
            for v in x:
                _walk(v)
        elif isinstance(x, float):
            total += 1
            if not math.isfinite(x):
                bad += 1

    _walk(obj)
    return {"total_floats": total, "non_finite": bad}


def _fisher_escape(vals_a: List[float], vals_b: List[float], thresh: float = ESCAPE_THRESH) -> Dict[str, Any]:
    ea = sum(1 for v in vals_a if v >= thresh)
    na = len(vals_a)
    eb = sum(1 for v in vals_b if v >= thresh)
    nb = len(vals_b)
    _, p_fisher = stats.fisher_exact([[ea, na - ea], [eb, nb - eb]], alternative="two-sided")
    return {
        "escaped_a": int(ea),
        "n_a": int(na),
        "rate_a_pct": round(100.0 * ea / max(1, na), 2),
        "escaped_b": int(eb),
        "n_b": int(nb),
        "rate_b_pct": round(100.0 * eb / max(1, nb), 2),
        "p_fisher": float(p_fisher),
    }


def aggregate_plot_and_report(
    idle_prof: Dict[str, Any],
    smoke: bool = False,
    logger: Optional[MarathonLogger] = None,
) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger(EXP42_LOG)
    summary: Dict[str, Any] = {
        "experiment": "exp42_waveformer_bimodality_cure",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "escape_threshold_pct": ESCAPE_THRESH,
        "tasks": {},
        "contrasts": {},
        "escape_fisher": {},
        "idle_gpu_profile": idle_prof,
    }

    max_param_err = 0.0
    n_configs = 0
    for task in TASKS:
        seeds = seeds_for_task(task, smoke=smoke)
        summary["tasks"][task] = {}
        for v in MODELS_EXP42:
            p = ckpt_path_for(task, v, smoke=smoke)
            d = json.loads(p.read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds]
            n_configs += 1
            max_param_err = max(max_param_err, float(d["meta"]["param_err_pct"]))
            if task in ("A1", "A2"):
                metrics = {
                    k: describe_series([r[k] for r in rows])
                    for k in ("latest_acc", "overwrite_acc", "retained_acc", "stale_echo_rate")
                }
                n_esc = sum(1 for r in rows if r["latest_acc"] >= ESCAPE_THRESH)
                metrics["escape_80"] = {
                    "count": int(n_esc),
                    "total": int(len(rows)),
                    "rate_pct": round(100.0 * n_esc / max(1, len(rows)), 2),
                }
            elif task == "B":
                mkeys = [f"acc_{t}" for t in B_EVAL_LENS] + ["decoy_err_128", "extrap_drop_512", "extrap_drop_1024"]
                metrics = {k: describe_series([r[k] for r in rows]) for k in mkeys}
            else:
                metrics = {k: describe_series([r[k] for r in rows]) for k in ("bpb", "ppl", "ce")}
            summary["tasks"][task][v] = {
                "meta": d["meta"],
                "val_selection": d["val_selection"],
                "metrics": metrics,
                "per_seed": {str(s): d["seeds"][str(s)] for s in seeds},
            }

    def _vals(task: str, v: str, key: str) -> List[float]:
        seeds = seeds_for_task(task, smoke=smoke)
        return [summary["tasks"][task][v]["per_seed"][str(s)][key] for s in seeds]

    families = {
        "A1_latest_acc": (1.0, [
            ("B3_vs_B2", _vals("A1", "B3_WaveFormer_AntiSaddle", "latest_acc"), _vals("A1", "B2_WaveFormer_v8_Ref", "latest_acc")),
            ("B3_vs_B1", _vals("A1", "B3_WaveFormer_AntiSaddle", "latest_acc"), _vals("A1", "B1_RoPE_Baseline", "latest_acc")),
            ("B5_vs_B4", _vals("A1", "B5_O1Phasor_ExactDelta", "latest_acc"), _vals("A1", "B4_O1Phasor_v8_Ref", "latest_acc")),
            ("B6_vs_B4", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A1", "B4_O1Phasor_v8_Ref", "latest_acc")),
            ("B6_vs_B5", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A1", "B5_O1Phasor_ExactDelta", "latest_acc")),
            ("B6_vs_B1", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A1", "B1_RoPE_Baseline", "latest_acc")),
            ("B6_vs_B2", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A1", "B2_WaveFormer_v8_Ref", "latest_acc")),
            ("B6_vs_B3", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A1", "B3_WaveFormer_AntiSaddle", "latest_acc")),
        ]),
        "A1_stale_echo": (1.0, [
            ("B3_vs_B2", _vals("A1", "B3_WaveFormer_AntiSaddle", "stale_echo_rate"), _vals("A1", "B2_WaveFormer_v8_Ref", "stale_echo_rate")),
            ("B5_vs_B4", _vals("A1", "B5_O1Phasor_ExactDelta", "stale_echo_rate"), _vals("A1", "B4_O1Phasor_v8_Ref", "stale_echo_rate")),
            ("B6_vs_B4", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "stale_echo_rate"), _vals("A1", "B4_O1Phasor_v8_Ref", "stale_echo_rate")),
            ("B6_vs_B1", _vals("A1", "B6_O1Phasor_Unified_V6Cand", "stale_echo_rate"), _vals("A1", "B1_RoPE_Baseline", "stale_echo_rate")),
        ]),
        "A2_hard_oow_latest": (1.0, [
            ("B3_vs_B2", _vals("A2", "B3_WaveFormer_AntiSaddle", "latest_acc"), _vals("A2", "B2_WaveFormer_v8_Ref", "latest_acc")),
            ("B5_vs_B4", _vals("A2", "B5_O1Phasor_ExactDelta", "latest_acc"), _vals("A2", "B4_O1Phasor_v8_Ref", "latest_acc")),
            ("B6_vs_B4", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A2", "B4_O1Phasor_v8_Ref", "latest_acc")),
            ("B6_vs_B5", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A2", "B5_O1Phasor_ExactDelta", "latest_acc")),
            ("B6_vs_B1", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A2", "B1_RoPE_Baseline", "latest_acc")),
            ("B6_vs_B2", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals("A2", "B2_WaveFormer_v8_Ref", "latest_acc")),
        ]),
        "A2_hard_oow_overwrite": (1.0, [
            ("B5_vs_B4", _vals("A2", "B5_O1Phasor_ExactDelta", "overwrite_acc"), _vals("A2", "B4_O1Phasor_v8_Ref", "overwrite_acc")),
            ("B6_vs_B4", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "overwrite_acc"), _vals("A2", "B4_O1Phasor_v8_Ref", "overwrite_acc")),
            ("B6_vs_B1", _vals("A2", "B6_O1Phasor_Unified_V6Cand", "overwrite_acc"), _vals("A2", "B1_RoPE_Baseline", "overwrite_acc")),
        ]),
        "B_niah_512": (1.0, [
            ("B6_vs_B4", _vals("B", "B6_O1Phasor_Unified_V6Cand", "acc_512"), _vals("B", "B4_O1Phasor_v8_Ref", "acc_512")),
            ("B6_vs_B1", _vals("B", "B6_O1Phasor_Unified_V6Cand", "acc_512"), _vals("B", "B1_RoPE_Baseline", "acc_512")),
            ("B5_vs_B4", _vals("B", "B5_O1Phasor_ExactDelta", "acc_512"), _vals("B", "B4_O1Phasor_v8_Ref", "acc_512")),
            ("B3_vs_B2", _vals("B", "B3_WaveFormer_AntiSaddle", "acc_512"), _vals("B", "B2_WaveFormer_v8_Ref", "acc_512")),
        ]),
        "B_niah_1024": (1.0, [
            ("B6_vs_B4", _vals("B", "B6_O1Phasor_Unified_V6Cand", "acc_1024"), _vals("B", "B4_O1Phasor_v8_Ref", "acc_1024")),
            ("B6_vs_B1", _vals("B", "B6_O1Phasor_Unified_V6Cand", "acc_1024"), _vals("B", "B1_RoPE_Baseline", "acc_1024")),
            ("B5_vs_B4", _vals("B", "B5_O1Phasor_ExactDelta", "acc_1024"), _vals("B", "B4_O1Phasor_v8_Ref", "acc_1024")),
            ("B3_vs_B2", _vals("B", "B3_WaveFormer_AntiSaddle", "acc_1024"), _vals("B", "B2_WaveFormer_v8_Ref", "acc_1024")),
        ]),
        "C_wikitext2_bpb": (0.02, [
            ("B3_vs_B2", _vals("C", "B3_WaveFormer_AntiSaddle", "bpb"), _vals("C", "B2_WaveFormer_v8_Ref", "bpb")),
            ("B3_vs_B1", _vals("C", "B3_WaveFormer_AntiSaddle", "bpb"), _vals("C", "B1_RoPE_Baseline", "bpb")),
            ("B5_vs_B4", _vals("C", "B5_O1Phasor_ExactDelta", "bpb"), _vals("C", "B4_O1Phasor_v8_Ref", "bpb")),
            ("B6_vs_B4", _vals("C", "B6_O1Phasor_Unified_V6Cand", "bpb"), _vals("C", "B4_O1Phasor_v8_Ref", "bpb")),
            ("B6_vs_B1", _vals("C", "B6_O1Phasor_Unified_V6Cand", "bpb"), _vals("C", "B1_RoPE_Baseline", "bpb")),
        ]),
    }
    for fam_name, (margin, pairs) in families.items():
        fam = {lbl: paired_test_v8(a, b, tost_margin=margin) for lbl, a, b in pairs}
        add_holm(fam)
        summary["contrasts"][fam_name] = fam

    for tname in ("A1", "A2"):
        summary["escape_fisher"][tname] = {
            "B3_vs_B2": _fisher_escape(_vals(tname, "B3_WaveFormer_AntiSaddle", "latest_acc"), _vals(tname, "B2_WaveFormer_v8_Ref", "latest_acc")),
            "B5_vs_B4": _fisher_escape(_vals(tname, "B5_O1Phasor_ExactDelta", "latest_acc"), _vals(tname, "B4_O1Phasor_v8_Ref", "latest_acc")),
            "B6_vs_B4": _fisher_escape(_vals(tname, "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals(tname, "B4_O1Phasor_v8_Ref", "latest_acc")),
            "B6_vs_B2": _fisher_escape(_vals(tname, "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals(tname, "B2_WaveFormer_v8_Ref", "latest_acc")),
            "B6_vs_B1": _fisher_escape(_vals(tname, "B6_O1Phasor_Unified_V6Cand", "latest_acc"), _vals(tname, "B1_RoPE_Baseline", "latest_acc")),
        }

    cg_ok_cnt = sum(1 for v in MODELS_EXP42 if idle_prof[v]["cudagraph_ok"] and idle_prof[v]["cudagraph_max_abs_diff"] == 0.0)
    o1_verified = all(idle_prof[v]["is_o1_constant"] for v in ("B4_O1Phasor_v8_Ref", "B5_O1Phasor_ExactDelta", "B6_O1Phasor_Unified_V6Cand"))
    fscan = _scan_finite(summary)
    summary["integrity"] = {
        "n_trained_configs": int(n_configs),
        "max_param_err_pct": round(max_param_err, 4),
        "param_budget_pass": bool(max_param_err <= 1.0),
        "total_floats_scanned": int(fscan["total_floats"]),
        "non_finite_count": int(fscan["non_finite"]),
        "cudagraph_bit_exact_count": int(cg_ok_cnt),
        "cudagraph_total": len(MODELS_EXP42),
        "o1_memory_verified": bool(o1_verified),
        "overall_pass": bool(
            max_param_err <= 1.0 and fscan["non_finite"] == 0 and cg_ok_cnt == len(MODELS_EXP42) and o1_verified
        ),
    }

    out_json = RESULTS_DIR / ("smoke_exp42_waveformer_bimodality_cure.json" if smoke else "exp42_waveformer_bimodality_cure.json")
    atomic_write_json(out_json, summary)

    # ==========================================================================
    # 6-Panel (2x3) Synthesis Figure (PNG 300 DPI + Vector PDF)
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#8172B3", "#CCB974", "#C44E52"]
    labels = [SHORT_EXP42[m] for m in MODELS_EXP42]
    x_pos = np.arange(len(MODELS_EXP42))
    rng_jit = np.random.default_rng(7)

    # (a) Task A1 (n=16): Bimodality distribution + escape rate (>=80%)
    ax = axes[0, 0]
    a1_means = [summary["tasks"]["A1"][m]["metrics"]["latest_acc"]["mean"] for m in MODELS_EXP42]
    a1_sds = [summary["tasks"]["A1"][m]["metrics"]["latest_acc"]["sd"] for m in MODELS_EXP42]
    ax.bar(x_pos, a1_means, width=0.58, yerr=a1_sds, capsize=3, color=colors, alpha=0.35, edgecolor=colors, lw=1.4)
    for ci, m in enumerate(MODELS_EXP42):
        ys = _vals("A1", m, "latest_acc")
        jit = rng_jit.uniform(-0.17, 0.17, size=len(ys))
        ax.scatter(np.full(len(ys), ci) + jit, ys, s=26, color=colors[ci], edgecolor="black", lw=0.4, zorder=4)
        esc = summary["tasks"]["A1"][m]["metrics"]["escape_80"]
        ax.text(ci, 104.5, f"{esc['count']}/{esc['total']}", ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.axhline(ESCAPE_THRESH, color="#222222", ls="--", lw=1.0, alpha=0.7, label="Escape threshold (80%)")
    ax.set_ylim(0, 116)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8.0, rotation=12)
    ax.set_ylabel("Latest-Value Accuracy (%)")
    ax.set_title(f"(a) Task A1 Online MQAR (T=128, n={len(seeds_for_task('A1', smoke))}) & Escape Count")
    ax.legend(fontsize=7.5, loc="lower right"); ax.grid(axis="y", alpha=0.3)

    # (b) Task A2 Hard OOW (T=256, all writes/overwrites > W=32)
    ax = axes[0, 1]
    w = 0.24
    lat2 = [summary["tasks"]["A2"][m]["metrics"]["latest_acc"]["mean"] for m in MODELS_EXP42]
    lat2_s = [summary["tasks"]["A2"][m]["metrics"]["latest_acc"]["sd"] for m in MODELS_EXP42]
    ovw2 = [summary["tasks"]["A2"][m]["metrics"]["overwrite_acc"]["mean"] for m in MODELS_EXP42]
    ret2 = [summary["tasks"]["A2"][m]["metrics"]["retained_acc"]["mean"] for m in MODELS_EXP42]
    ax.bar(x_pos - w, lat2, w, yerr=lat2_s, capsize=2, color="#4C72B0", label="Latest (%)")
    ax.bar(x_pos, ovw2, w, color="#55A868", label="Overwrite (%)")
    ax.bar(x_pos + w, ret2, w, color="#C44E52", alpha=0.85, label="Retained (>W=32)")
    ax.set_ylim(0, 112)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8.0, rotation=12)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(f"(b) Task A2 Hard OOW MQAR (T=256, >W=32, n={len(seeds_for_task('A2', smoke))})")
    ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    # (c) Task B: Noisy NIAH 8x Length Extrapolation (T=128..1024)
    ax = axes[0, 2]
    markers = ["o", "s", "^", "D", "v", "P"]
    for ci, m in enumerate(MODELS_EXP42):
        ys = [summary["tasks"]["B"][m]["metrics"][f"acc_{t}"]["mean"] for t in B_EVAL_LENS]
        es = [summary["tasks"]["B"][m]["metrics"][f"acc_{t}"]["sd"] for t in B_EVAL_LENS]
        ls = "-" if m.startswith(("B4", "B5", "B6")) else "--"
        ax.errorbar(B_EVAL_LENS, ys, yerr=es, marker=markers[ci], ls=ls, capsize=2.5, lw=1.9, color=colors[ci], label=SHORT_EXP42[m])
    ax.set_xticks(B_EVAL_LENS); ax.set_xlabel("Eval Length T (Train T=128)")
    ax.set_ylabel("Needle Retrieval Acc (%)")
    ax.set_title(f"(c) Task B: Noisy NIAH 8x Extrapolation (n={len(seeds_for_task('B', smoke))})")
    ax.legend(fontsize=7.3, loc="lower left", ncol=2); ax.grid(alpha=0.3)

    # (d) Task C: WikiText-2 Held-Out BPB Non-Regression
    ax = axes[1, 0]
    bpb_m = [summary["tasks"]["C"][m]["metrics"]["bpb"]["mean"] for m in MODELS_EXP42]
    bpb_s = [summary["tasks"]["C"][m]["metrics"]["bpb"]["sd"] for m in MODELS_EXP42]
    bars = ax.bar(x_pos, bpb_m, yerr=bpb_s, capsize=3.5, color=colors)
    for b, val, sd in zip(bars, bpb_m, bpb_s):
        ax.text(b.get_x() + b.get_width() / 2, val + sd + 0.04, f"{val:.3f}", ha="center", va="bottom", fontsize=7.8)
    lo_y = max(0.0, min(bpb_m) - 0.35)
    hi_y = max(v + s for v, s in zip(bpb_m, bpb_s)) + 0.25
    ax.set_ylim(lo_y, hi_y)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8.0, rotation=12)
    ax.set_ylabel("Held-Out Test BPB (lower better)")
    ax.set_title(f"(d) Task C: WikiText-2 Non-Regression (T=256, n={len(seeds_for_task('C', smoke))})")
    ax.grid(axis="y", alpha=0.3)

    # (e) Idle-GPU Speed vs Composite MQAR (A1+A2)/2 Pareto (O(1) vs O(T))
    ax = axes[1, 1]
    texts = []
    for ci, m in enumerate(MODELS_EXP42):
        tps = idle_prof[m]["tokens_per_sec"] / 1000.0
        comp_mqar = 0.5 * (
            summary["tasks"]["A1"][m]["metrics"]["latest_acc"]["mean"]
            + summary["tasks"]["A2"][m]["metrics"]["latest_acc"]["mean"]
        )
        mk = "D" if idle_prof[m]["is_o1_constant"] else "o"
        mem_tag = f"{idle_prof[m]['state_mem_kb']['1024']:.1f}KB O(1)" if idle_prof[m]["is_o1_constant"] else f"{idle_prof[m]['state_mem_kb']['1024']:.0f}KB O(T)"
        ax.scatter(tps, comp_mqar, s=115, marker=mk, color=colors[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(tps, comp_mqar, f" {SHORT_EXP42[m]}\n ({mem_tag})", fontsize=7.6))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU Throughput (k tok/s, T=256)")
    ax.set_ylabel("Mean MQAR Latest Acc: (A1 + A2) / 2 (%)")
    ax.set_title("(e) Speed vs Stateful Overwrite Pareto (Diamond = O(1))")
    ax.margins(0.24); ax.grid(alpha=0.3)

    # (f) Key Paired Contrasts Forest Plot (Holm-Adjusted)
    ax = axes[1, 2]
    forest = [
        ("A1: B3 AntiSad - B2 WF3", summary["contrasts"]["A1_latest_acc"]["B3_vs_B2"], 1.0),
        ("A1: B5 ExactD - B4 O1v8", summary["contrasts"]["A1_latest_acc"]["B5_vs_B4"], 1.0),
        ("A1: B6 Unified - B4 O1v8", summary["contrasts"]["A1_latest_acc"]["B6_vs_B4"], 1.0),
        ("A2: B5 ExactD - B4 O1v8", summary["contrasts"]["A2_hard_oow_latest"]["B5_vs_B4"], 1.0),
        ("A2: B6 Unified - B4 O1v8", summary["contrasts"]["A2_hard_oow_latest"]["B6_vs_B4"], 1.0),
        ("A2: B6 Unified - B1 RoPE", summary["contrasts"]["A2_hard_oow_latest"]["B6_vs_B1"], 1.0),
        ("B(1024): B6 - B1 RoPE", summary["contrasts"]["B_niah_1024"]["B6_vs_B1"], 1.0),
        ("C(BPB): B4 - B6 (+B6)", summary["contrasts"]["C_wikitext2_bpb"]["B6_vs_B4"], -1.0),
    ]
    y_f = np.arange(len(forest))
    for yi, (name, ct, pol) in enumerate(forest):
        dz = max(-6.0, min(6.0, pol * ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        c_bar = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.58, color=c_bar, alpha=0.86)
        ax.text(
            dz + (0.12 if dz >= 0 else -0.12),
            yi,
            f"p={ct['p_holm']:.3f}",
            va="center",
            ha="left" if dz >= 0 else "right",
            fontsize=7.3,
        )
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.32)
    ax.set_yticks(y_f); ax.set_yticklabels([x[0] for x in forest], fontsize=7.6)
    ax.set_xlabel("Directional Cohen's d_z (+ favors V9 upgrade)")
    ax.set_title("(f) Paired Holm-Adjusted Effect Sizes")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(
        "Experiment 42 (TNN-IX / Part IX-A): WaveFormer Bimodality Cure & Exact Anti-Phase Delta O(1) Memory (128K)",
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    stem = "smoke_exp42_waveformer_bimodality_cure" if smoke else "exp42_waveformer_bimodality_cure"
    fig_png = FIGURES_DIR / f"{stem}.png"
    fig_pdf = FIGURES_DIR / f"{stem}.pdf"
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_png, dpi=300)
    fig.savefig(fig_pdf)
    plt.close(fig)

    if not smoke:
        _write_markdown_report(summary)

    log.log(
        f"[Exp42] Saved {out_json.name}, {fig_png.name}, {fig_pdf.name} | integrity_pass={summary['integrity']['overall_pass']}",
        to_stdout=True,
    )
    return summary


def _write_markdown_report(summary: Dict[str, Any]) -> None:
    ig = summary["integrity"]
    idle = summary["idle_gpu_profile"]
    lines: List[str] = [
        "# Project TNN-IX (Part IX-A / Experiment 42): WaveFormer Bimodality Cure & Exact Anti-Phase Delta O(1) Memory Report",
        "",
        f"- **Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Protocol Tag:** `{summary['protocol_tag']}`",
        f"- **Target Parameter Budget:** `{summary['target_params']:,}` (+/- 1.0%; realized max error `{ig['max_param_err_pct']:.3f}%` across `{ig['n_trained_configs']}` trained configs)",
        f"- **Numerical & CUDA Graph Integrity:** `{ig['total_floats_scanned']:,}` floats scanned (`{ig['non_finite_count']}` NaN/Inf), `{ig['cudagraph_bit_exact_count']}/{ig['cudagraph_total']}` bit-exact CUDA Graphs (`max_abs_diff == 0.0`), strict $O(1)$ state verified (`{ig['o1_memory_verified']}`)",
        "",
        "---",
        "",
        "## 1. Architecture Summary & Single-Process Idle-GPU Audit (Task C, T=256)",
        "",
        "| Model | d_model | d_ff | Params (Err %) | State @64 (KB) | State @1024 (KB) | O(1)? | CG (ms) | CG Diff | Tok/s | Peak VRAM (MB) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_EXP42:
        p = idle[m]
        lines.append(
            f"| `{m}` | {p['d_model']} | {p['d_ff']} | {p['params']:,} ({p['param_err_pct']:.3f}%) | "
            f"{p['state_mem_kb']['64']:.3f} | {p['state_mem_kb']['1024']:.3f} | {p['is_o1_constant']} | "
            f"{p['cudagraph_ms']:.3f} | {p['cudagraph_max_abs_diff']} | {p['tokens_per_sec']:.0f} | {p['peak_vram_mb']:.1f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 2. Task A1: Online MQAR-Overwrite Standard (T=128, 4 Keys / 2 Overwrites, n=16 Seeds)",
        "",
        "| Model | lr* | Latest Acc (% Mean +/- SD) | Median (IQR) | Min / Max | Overwrite (%) | Retained (%) | Stale Echo (%) | Escape >=80% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_EXP42:
        tm = summary["tasks"]["A1"][m]
        mm = tm["metrics"]
        lr_s = tm["val_selection"]["selected"]["lr"]
        esc = mm["escape_80"]
        lines.append(
            f"| `{m}` | `{lr_s:.0e}` | **{mm['latest_acc']['mean']:.2f} +/- {mm['latest_acc']['sd']:.2f}** | "
            f"{mm['latest_acc']['median']:.2f} ({mm['latest_acc']['iqr']:.2f}) | "
            f"{mm['latest_acc']['min']:.2f} / {mm['latest_acc']['max']:.2f} | "
            f"{mm['overwrite_acc']['mean']:.2f} | {mm['retained_acc']['mean']:.2f} | "
            f"{mm['stale_echo_rate']['mean']:.2f} | **{esc['count']}/{esc['total']} ({esc['rate_pct']:.1f}%)** |"
        )

    lines += [
        "",
        "### Task A1 Per-Seed Latest Accuracy (%) Across All 16 Seeds",
        "",
        "| Model | Per-Seed Latest Acc (`SEEDS_16`) |",
        "| :--- | :--- |",
    ]
    for m in MODELS_EXP42:
        ps = summary["tasks"]["A1"][m]["per_seed"]
        svals = ", ".join(f"{s}:{ps[str(s)]['latest_acc']:.1f}" for s in SEEDS_16)
        lines.append(f"| `{SHORT_EXP42[m]}` | `{svals}` |")

    lines += [
        "",
        "---",
        "",
        "## 3. Task A2: Online MQAR-Overwrite Hard Out-of-Window (T=256, 6 Keys / 3 Overwrites, ALL Writes > W=32, n=8 Seeds)",
        "",
        "| Model | lr* | Latest Acc (% Mean +/- SD) | Median (IQR) | Overwrite (%) | Retained (%) | Stale Echo (%) | Escape >=80% |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_EXP42:
        tm = summary["tasks"]["A2"][m]
        mm = tm["metrics"]
        lr_s = tm["val_selection"]["selected"]["lr"]
        esc = mm["escape_80"]
        lines.append(
            f"| `{m}` | `{lr_s:.0e}` | **{mm['latest_acc']['mean']:.2f} +/- {mm['latest_acc']['sd']:.2f}** | "
            f"{mm['latest_acc']['median']:.2f} ({mm['latest_acc']['iqr']:.2f}) | "
            f"{mm['overwrite_acc']['mean']:.2f} | {mm['retained_acc']['mean']:.2f} | "
            f"{mm['stale_echo_rate']['mean']:.2f} | **{esc['count']}/{esc['total']} ({esc['rate_pct']:.1f}%)** |"
        )

    lines += [
        "",
        "---",
        "",
        "## 4. Non-Regression Checks: Task B (Noisy NIAH 8x Extrap, n=5) & Task C (WikiText-2 T=256, n=5)",
        "",
        "| Model | NIAH T=128 (%) | NIAH T=256 (%) | NIAH T=512 (%) | NIAH T=768 (%) | NIAH T=1024 (%) | WikiText-2 Test BPB (Mean +/- SD) | WT2 PPL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for m in MODELS_EXP42:
        mb = summary["tasks"]["B"][m]["metrics"]
        mc = summary["tasks"]["C"][m]["metrics"]
        lines.append(
            f"| `{m}` | {mb['acc_128']['mean']:.2f} | {mb['acc_256']['mean']:.2f} | "
            f"**{mb['acc_512']['mean']:.2f}** | {mb['acc_768']['mean']:.2f} | **{mb['acc_1024']['mean']:.2f}** | "
            f"**{mc['bpb']['mean']:.3f} +/- {mc['bpb']['sd']:.3f}** | {mc['ppl']['mean']:.2f} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Paired Statistical Contrasts (Holm-Bonferroni, Wilcoxon, TOST, Pitman-Morgan SD Ratio)",
        "",
        "| Family | Contrast | Mean A +/- SD | Mean B +/- SD | Diff (A-B) | p_holm | p_Wilc | p_TOST | d_z | SD Ratio (p_PM) | W/L/T |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fam_name, fam in summary["contrasts"].items():
        for lbl, ct in fam.items():
            lines.append(
                f"| `{fam_name}` | `{lbl}` | {ct['mean_a']:.3f} +/- {ct['sd_a']:.3f} | "
                f"{ct['mean_b']:.3f} +/- {ct['sd_b']:.3f} | {ct['mean_diff']:+.3f} | "
                f"{ct['p_holm']:.4f} | {ct['p_wilcoxon']:.4f} | {ct['p_tost']:.4f} | "
                f"{ct['cohen_dz']:+.2f} | {ct['sd_ratio']:.2f} ({ct['p_pm']:.4f}) | "
                f"{ct['wins_a']}/{ct['wins_b']}/{ct['ties']} |"
            )

    lines += [
        "",
        "### Escape-Rate (>=80%) Fisher Exact Tests",
        "",
        "| Task | Contrast | Escaped A | Escaped B | Fisher Exact Two-Sided p |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for tname, fdict in summary["escape_fisher"].items():
        for lbl, fe in fdict.items():
            lines.append(
                f"| `{tname}` | `{lbl}` | {fe['escaped_a']}/{fe['n_a']} ({fe['rate_a_pct']:.1f}%) | "
                f"{fe['escaped_b']}/{fe['n_b']} ({fe['rate_b_pct']:.1f}%) | {fe['p_fisher']:.4f} |"
            )

    b6_a1 = summary["tasks"]["A1"]["B6_O1Phasor_Unified_V6Cand"]["metrics"]
    b6_a2 = summary["tasks"]["A2"]["B6_O1Phasor_Unified_V6Cand"]["metrics"]
    b6_b = summary["tasks"]["B"]["B6_O1Phasor_Unified_V6Cand"]["metrics"]
    b6_c = summary["tasks"]["C"]["B6_O1Phasor_Unified_V6Cand"]["metrics"]
    b3_a1 = summary["tasks"]["A1"]["B3_WaveFormer_AntiSaddle"]["metrics"]
    b2_a1 = summary["tasks"]["A1"]["B2_WaveFormer_v8_Ref"]["metrics"]
    b4_a1 = summary["tasks"]["A1"]["B4_O1Phasor_v8_Ref"]["metrics"]
    b5_a1 = summary["tasks"]["A1"]["B5_O1Phasor_ExactDelta"]["metrics"]
    b4_a2 = summary["tasks"]["A2"]["B4_O1Phasor_v8_Ref"]["metrics"]
    b5_a2 = summary["tasks"]["A2"]["B5_O1Phasor_ExactDelta"]["metrics"]

    lines += [
        "",
        "---",
        "",
        "## 6. Cloud Scaling Go / No-Go Synthesis (10M-125M Preparation)",
        "",
        f"- **Bimodality Cure (`B3` vs `B2` on Task A1, n=16):** Escape rate moved from `{b2_a1['escape_80']['count']}/16` "
        f"({b2_a1['latest_acc']['mean']:.2f} +/- {b2_a1['latest_acc']['sd']:.2f}%) to `{b3_a1['escape_80']['count']}/16` "
        f"({b3_a1['latest_acc']['mean']:.2f} +/- {b3_a1['latest_acc']['sd']:.2f}%).",
        f"- **Exact Anti-Phase Delta Rule (`B5` vs `B4`):** Task A1 moved from `{b4_a1['latest_acc']['mean']:.2f}%` to `{b5_a1['latest_acc']['mean']:.2f}%`; "
        f"Task A2 Hard OOW (>W=32) moved from `{b4_a2['latest_acc']['mean']:.2f}%` to `{b5_a2['latest_acc']['mean']:.2f}%`.",
        f"- **Unified Cloud Candidate (`B6_O1Phasor_Unified_V6Cand`):** Task A1 `{b6_a1['latest_acc']['mean']:.2f} +/- {b6_a1['latest_acc']['sd']:.2f}%` "
        f"(escape `{b6_a1['escape_80']['count']}/16`), Task A2 Hard OOW `{b6_a2['latest_acc']['mean']:.2f} +/- {b6_a2['latest_acc']['sd']:.2f}%` "
        f"(escape `{b6_a2['escape_80']['count']}/8`), Task B NIAH 8x extrapolation `T=512: {b6_b['acc_512']['mean']:.2f}%`, "
        f"`T=1024: {b6_b['acc_1024']['mean']:.2f}%`, Task C WikiText-2 `{b6_c['bpb']['mean']:.3f}` BPB, "
        f"strict O(1) state `{idle['B6_O1Phasor_Unified_V6Cand']['state_mem_kb']['1024']:.3f} KB`, bit-exact CUDA Graph `{idle['B6_O1Phasor_Unified_V6Cand']['cudagraph_ms']:.3f} ms` (`diff=0.0`).",
        "",
    ]

    PAPERS_DIR.mkdir(parents=True, exist_ok=True)
    rep_path = PAPERS_DIR / "REPORT_v9_exp42_bimodality.md"
    rep_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--single-job", nargs=2, metavar=("TASK", "VARIANT"))
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    args = ap.parse_args()

    if args.assert_offline:
        enable_offline_guard()
    verify_v5_cache_ready()
    log = MarathonLogger(EXP42_LOG)

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = _build_for_task("A2", "B6_O1Phasor_Unified_V6Cand")
            m = m.to(DEV)
            xb = torch.randint(0, 64, (48, 256), device=DEV)
            yb = torch.randint(0, 64, (48, 256), device=DEV)
            loss = F.cross_entropy(m(xb).reshape(-1, 64), yb.reshape(-1))
            loss.backward()
            del m, xb, yb, loss

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp42")
        jobs: List[List[str]] = []
        # Order tasks A1 -> A2 -> B -> C; within each task put heaviest O(1) models first for clean 2-worker packing
        ordered_models = [
            "B4_O1Phasor_v8_Ref",
            "B6_O1Phasor_Unified_V6Cand",
            "B5_O1Phasor_ExactDelta",
            "B3_WaveFormer_AntiSaddle",
            "B2_WaveFormer_v8_Ref",
            "B1_RoPE_Baseline",
        ]
        for task in TASKS:
            for v in ordered_models:
                p = ckpt_path_for(task, v, smoke=args.smoke)
                target_seeds = seeds_for_task(task, smoke=args.smoke)
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if (
                            d.get("meta", {}).get("protocol_tag") == (PROTOCOL_TAG + ("_smoke" if args.smoke else ""))
                            and len(d.get("seeds", {})) >= len(target_seeds)
                        ):
                            continue
                    except Exception:
                        pass
                cmd = ["--single-job", task, v]
                if args.smoke:
                    cmd.append("--smoke")
                jobs.append(cmd)

        if jobs:
            run_job_queue_parallel(
                Path(__file__),
                jobs,
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=log,
            )

    if args.plot:
        free_cuda()
        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        summary = aggregate_plot_and_report(idle_prof, smoke=args.smoke, logger=log)
        if not summary["integrity"]["overall_pass"]:
            raise RuntimeError(f"Exp42 integrity check FAILED: {summary['integrity']}")


if __name__ == "__main__":
    main()
