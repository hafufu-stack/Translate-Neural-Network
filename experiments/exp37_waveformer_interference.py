"""
Experiment 37 (Part VIII / TNN-VIII, v2 Revised):
WaveFormer — Time-Parallel 3D Delay-Phase Interference Attention vs RoPE & Differential Transformer.

Models (~128K +/- 1.0% params):
  - WF1_Standard_RoPE_Transformer
  - WF2_Differential_Transformer
  - WF3_WaveFormer_Full
  - WF4_WaveFormer_O1_PhasorState (W=32 sliding window + O(1) anti-phase overwrite phasor state)

Tasks (8 common seeds, Cosine LR + 10% linear warmup, orthogonal/unit-bias init):
  - WFA (v2): Online Stateful MQAR-Overwrite (T=128, n_keys=4, n_overwrites=2, 12 keys/vals,
              fresh 4,096 seqs/epoch online generation preventing memorization plateau)
  - WFB (v2): Noisy Needle-in-a-Haystack (train T=128 -> eval T=128, 256, 512, 768, 1024 up to 8x extrap)
  - WFC (v1 preserved): Real WikiText-2 Natural Prose Byte LM (T=256, held-out Test BPB/PPL + T=64..1024 O(1) mem)
"""
import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from adjustText import adjust_text

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import (
    gen_wfa_mqar_overwrite,
    gen_wfb_noisy_niah,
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
from src.tnn_v8.waveformer import build_waveformer_matched

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# Preserve valid WFC (WikiText-2) v1 checkpoints while upgrading WFA & WFB to v2!
TASK_PROTOCOL_TAG = {
    "WFA": "exp37_v8_waveformer_8seed_v2",
    "WFB": "exp37_v8_waveformer_8seed_v2",
    "WFC": "exp37_v8_waveformer_8seed_v1",
}
TARGET_PARAMS = 128000
MODELS = [
    "WF1_Standard_RoPE_Transformer",
    "WF2_Differential_Transformer",
    "WF3_WaveFormer_Full",
    "WF4_WaveFormer_O1_PhasorState",
]
SHORT = {
    "WF1_Standard_RoPE_Transformer": "WF1 RoPE",
    "WF2_Differential_Transformer": "WF2 DiffTF",
    "WF3_WaveFormer_Full": "WF3 WaveF",
    "WF4_WaveFormer_O1_PhasorState": "WF4 O1-Phasor",
}
TASKS = ["WFA", "WFB", "WFC"]
LR_GRID = [1e-3, 3e-3, 6e-3]
WFA_CFG = {"seq_len": 128, "n_keys": 4, "n_overwrites": 2, "n_vocab_keys": 12, "n_vocab_vals": 12}
WFB_EVAL_LENS = [128, 256, 512, 768, 1024]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    prefix = "smoke_exp37" if smoke else "exp37"
    return RESULTS_DIR / f"{prefix}_{task}_{variant}.json"


def _build_for_task(task: str, variant: str):
    if task == "WFA":
        return build_waveformer_matched(variant, vocab_size=64, out_dim=64, target_params=TARGET_PARAMS, tie_embeddings=True)
    if task == "WFB":
        return build_waveformer_matched(variant, vocab_size=64, out_dim=16, target_params=TARGET_PARAMS, tie_embeddings=False)
    if task == "WFC":
        return build_waveformer_matched(variant, vocab_size=256, out_dim=256, target_params=TARGET_PARAMS, tie_embeddings=True)
    raise ValueError(task)


def _get_task_data(task: str, seed: int, smoke: bool = False) -> Dict[str, Any]:
    if task == "WFA":
        nev = 128 if smoke else 512
        return {
            "val": gen_wfa_mqar_overwrite(nev, seed=9001, **WFA_CFG),
            "test": gen_wfa_mqar_overwrite(nev, seed=9901, **WFA_CFG),
        }
    if task == "WFB":
        ntr = 256 if smoke else 3072
        nev = 96 if smoke else 384
        out = {
            "train": gen_wfb_noisy_niah(ntr, seq_len=128, seed=seed * 17 + 2),
            "val": gen_wfb_noisy_niah(nev, seq_len=128, seed=9002),
        }
        for idx, T_ev in enumerate(WFB_EVAL_LENS):
            out[f"test_{T_ev}"] = gen_wfb_noisy_niah(nev, seq_len=T_ev, seed=9902 + idx)
        return out
    if task == "WFC":
        ntr = 256 if smoke else 3072
        nev = 128 if smoke else 512
        return load_wikitext2_sequences(seq_len=256, n_train=ntr, n_val=nev, n_test=nev, seed=seed * 17 + 3)
    raise ValueError(task)


@torch.no_grad()
def _eval_wfa(model: torch.nn.Module, split: Dict[str, torch.Tensor], bs: int = 64) -> Dict[str, float]:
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
def _eval_wfb(model: torch.nn.Module, split: Dict[str, torch.Tensor], bs: int = 32) -> Dict[str, float]:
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
def _eval_wfc(model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor, bs: int = 64) -> Dict[str, float]:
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
    bs = 64 if task in ("WFA", "WFB") else 48
    n_wfa_ep = 256 if smoke else 4096

    if task == "WFA":
        steps_per_ep = math.ceil(n_wfa_ep / bs)
        tr_loader = None
    elif task == "WFB":
        tr_loader = make_loader([data["train"]["x"], data["train"]["y"]], bs, shuffle=True, seed=seed)
        steps_per_ep = len(tr_loader)
    else:
        tr_loader = make_loader([data["x_train"], data["y_train"]], bs, shuffle=True, seed=seed)
        steps_per_ep = len(tr_loader)

    total_steps = max(1, epochs * steps_per_ep)
    wd = 1e-4 if task == "WFA" else 1e-2
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_score = -1e9 if task in ("WFA", "WFB") else 1e9
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1

    for ep in range(epochs):
        model.train()
        diverged = False
        if task == "WFA":
            # Online generation every epoch: eliminates fixed-dataset memorization plateau
            ep_sp = gen_wfa_mqar_overwrite(n_wfa_ep, seed=seed * 10007 + ep * 131, **WFA_CFG)
            cur_loader = make_loader([ep_sp["x"], ep_sp["y_target"]], bs, shuffle=True, seed=seed + ep)
        else:
            cur_loader = tr_loader

        for xb, yb in cur_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            if task == "WFA":
                lg = model(xb)
                loss = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), ignore_index=-100)
            elif task == "WFB":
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
        if diverged:
            break

        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            if task == "WFA":
                v = _eval_wfa(model, data["val"])["latest_acc"]
                if v >= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            elif task == "WFB":
                v = _eval_wfb(model, data["val"], bs=64)["acc"]
                if v >= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            else:
                v = _eval_wfc(model, data["x_val"], data["y_val"])["bpb"]
                if v <= best_score:
                    best_score = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {"seed": int(seed), "lr": float(lr), "params": int(n_params), "param_err_pct": round(err_pct, 4)}
    if task == "WFA":
        out["val_latest_acc"] = float(best_score)
        if eval_test:
            out.update(_eval_wfa(model, data["test"]))
    elif task == "WFB":
        out["val_acc"] = float(best_score)
        if eval_test:
            bs_map = {128: 64, 256: 32, 512: 16, 768: 8, 1024: 8}
            for T_ev in WFB_EVAL_LENS:
                res_t = _eval_wfb(model, data[f"test_{T_ev}"], bs=bs_map[T_ev])
                out[f"acc_{T_ev}"] = res_t["acc"]
                if T_ev == 128:
                    out["decoy_err_128"] = res_t["decoy_error_rate"]
            out["extrap_drop_512"] = out["acc_512"] - out["acc_128"]
            out["extrap_drop_1024"] = out["acc_1024"] - out["acc_128"]
    else:
        out["val_bpb"] = float(best_score)
        if eval_test:
            out.update(_eval_wfc(model, data["x_test"], data["y_test"]))

    del model, opt, sch, best_sd
    free_cuda()
    return out


def run_single_job(task: str, variant: str, smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_8
    epochs_map = {"WFA": 35, "WFB": 26, "WFC": 28}
    epochs = 2 if smoke else epochs_map[task]
    val_epochs = 2 if smoke else (16 if task == "WFA" else 12)
    lrs = [3e-3] if smoke else LR_GRID

    m_tmp, n_params, err_pct = _build_for_task(task, variant)
    macs_256 = m_tmp.estimate_macs(256)
    del m_tmp

    meta = {
        "protocol_tag": TASK_PROTOCOL_TAG[task] + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
        "macs_256": int(macs_256),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid_scores = {}
        best_lr = lrs[0]
        best_val = -1e9 if task in ("WFA", "WFB") else 1e9
        for lr in lrs:
            res = train_and_eval_one_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            sc = res["val_latest_acc"] if task == "WFA" else (res["val_acc"] if task == "WFB" else res["val_bpb"])
            grid_scores[f"{lr:.0e}"] = round(float(sc), 4)
            is_better = (sc > best_val) if task in ("WFA", "WFB") else (sc < best_val)
            if is_better:
                best_val = sc
                best_lr = lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid_scores}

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
        label=f"Exp37/{task}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    log.log("[Exp37] Running single-process Idle-GPU timing, CUDAGraph & T=64..1024 O(1) scaling...", to_stdout=True)
    out: Dict[str, Any] = {}
    lens = [64, 128, 256, 512, 1024]
    n_iters = 5 if smoke else 20
    for variant in MODELS:
        model, n_params, err_pct = _build_for_task("WFC", variant)
        model = model.to(DEV).eval()
        sample_x = torch.randint(0, 256, (16, 256), device=DEV)
        prof = profile_idle_gpu_model(model, sample_x, n_warmup=3, n_iters=n_iters, try_cudagraph=True)
        mem_curve = {str(T): round(model.state_memory_kb(T, batch_size=1), 3) for T in lens}
        out[variant] = {
            "params": int(n_params),
            "param_err_pct": round(err_pct, 4),
            "macs_256": int(model.estimate_macs(256)),
            "state_mem_kb": mem_curve,
            "is_o1_constant": bool(abs(mem_curve["1024"] - mem_curve["64"]) < 1e-6),
            **prof,
        }
        log.log(
            f"  [Exp37-Idle] {SHORT[variant]}: CG={prof['cudagraph_ms']:.2f}ms (ok={prof['cudagraph_ok']}, "
            f"diff={prof['cudagraph_max_abs_diff']}) tok/s={prof['tokens_per_sec']:.0f} "
            f"mem64={mem_curve['64']}KB mem1024={mem_curve['1024']}KB",
            to_stdout=True,
        )
        del model
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_8
    summary: Dict[str, Any] = {
        "experiment": "exp37_waveformer_interference",
        "protocol_tag": "exp37_v8_waveformer_8seed_v2" + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "tasks": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }

    for task in TASKS:
        summary["tasks"][task] = {}
        for v in MODELS:
            p = ckpt_path_for(task, v, smoke=smoke)
            d = json.loads(p.read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds]
            if task == "WFA":
                metrics = {k: describe_series([r[k] for r in rows]) for k in ("latest_acc", "overwrite_acc", "retained_acc", "stale_echo_rate")}
            elif task == "WFB":
                mkeys = [f"acc_{t}" for t in WFB_EVAL_LENS] + ["decoy_err_128", "extrap_drop_512", "extrap_drop_1024"]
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
        return [summary["tasks"][task][v]["per_seed"][str(s)][key] for s in seeds]

    families = {
        "WFA_latest_acc": (1.0, [
            ("WF3_vs_WF1", _vals("WFA", "WF3_WaveFormer_Full", "latest_acc"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "latest_acc")),
            ("WF3_vs_WF2", _vals("WFA", "WF3_WaveFormer_Full", "latest_acc"), _vals("WFA", "WF2_Differential_Transformer", "latest_acc")),
            ("WF4_vs_WF1", _vals("WFA", "WF4_WaveFormer_O1_PhasorState", "latest_acc"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "latest_acc")),
            ("WF4_vs_WF2", _vals("WFA", "WF4_WaveFormer_O1_PhasorState", "latest_acc"), _vals("WFA", "WF2_Differential_Transformer", "latest_acc")),
        ]),
        "WFA_overwrite_acc": (1.0, [
            ("WF3_vs_WF1", _vals("WFA", "WF3_WaveFormer_Full", "overwrite_acc"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "overwrite_acc")),
            ("WF3_vs_WF2", _vals("WFA", "WF3_WaveFormer_Full", "overwrite_acc"), _vals("WFA", "WF2_Differential_Transformer", "overwrite_acc")),
            ("WF4_vs_WF1", _vals("WFA", "WF4_WaveFormer_O1_PhasorState", "overwrite_acc"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "overwrite_acc")),
        ]),
        "WFA_stale_echo": (1.0, [
            ("WF3_vs_WF1", _vals("WFA", "WF3_WaveFormer_Full", "stale_echo_rate"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "stale_echo_rate")),
            ("WF3_vs_WF2", _vals("WFA", "WF3_WaveFormer_Full", "stale_echo_rate"), _vals("WFA", "WF2_Differential_Transformer", "stale_echo_rate")),
            ("WF4_vs_WF1", _vals("WFA", "WF4_WaveFormer_O1_PhasorState", "stale_echo_rate"), _vals("WFA", "WF1_Standard_RoPE_Transformer", "stale_echo_rate")),
        ]),
        "WFB_extrap_512": (1.0, [
            ("WF4_vs_WF1", _vals("WFB", "WF4_WaveFormer_O1_PhasorState", "acc_512"), _vals("WFB", "WF1_Standard_RoPE_Transformer", "acc_512")),
            ("WF4_vs_WF2", _vals("WFB", "WF4_WaveFormer_O1_PhasorState", "acc_512"), _vals("WFB", "WF2_Differential_Transformer", "acc_512")),
            ("WF3_vs_WF2", _vals("WFB", "WF3_WaveFormer_Full", "acc_512"), _vals("WFB", "WF2_Differential_Transformer", "acc_512")),
        ]),
        "WFB_extrap_1024": (1.0, [
            ("WF4_vs_WF1", _vals("WFB", "WF4_WaveFormer_O1_PhasorState", "acc_1024"), _vals("WFB", "WF1_Standard_RoPE_Transformer", "acc_1024")),
            ("WF4_vs_WF2", _vals("WFB", "WF4_WaveFormer_O1_PhasorState", "acc_1024"), _vals("WFB", "WF2_Differential_Transformer", "acc_1024")),
            ("WF3_vs_WF1", _vals("WFB", "WF3_WaveFormer_Full", "acc_1024"), _vals("WFB", "WF1_Standard_RoPE_Transformer", "acc_1024")),
            ("WF3_vs_WF2", _vals("WFB", "WF3_WaveFormer_Full", "acc_1024"), _vals("WFB", "WF2_Differential_Transformer", "acc_1024")),
        ]),
        "WFC_wikitext2_bpb": (0.02, [
            ("WF3_vs_WF1", _vals("WFC", "WF3_WaveFormer_Full", "bpb"), _vals("WFC", "WF1_Standard_RoPE_Transformer", "bpb")),
            ("WF3_vs_WF2", _vals("WFC", "WF3_WaveFormer_Full", "bpb"), _vals("WFC", "WF2_Differential_Transformer", "bpb")),
            ("WF4_vs_WF1", _vals("WFC", "WF4_WaveFormer_O1_PhasorState", "bpb"), _vals("WFC", "WF1_Standard_RoPE_Transformer", "bpb")),
            ("WF4_vs_WF2", _vals("WFC", "WF4_WaveFormer_O1_PhasorState", "bpb"), _vals("WFC", "WF2_Differential_Transformer", "bpb")),
        ]),
    }
    for fam_name, (margin, pairs) in families.items():
        fam = {lbl: paired_test_v8(a, b, tost_margin=margin) for lbl, a, b in pairs}
        add_holm(fam)
        summary["contrasts"][fam_name] = fam

    out_json = RESULTS_DIR / ("smoke_exp37_waveformer_interference.json" if smoke else "exp37_waveformer_interference.json")
    atomic_write_json(out_json, summary)

    # 2x3 multi-panel figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    labels = [SHORT[m] for m in MODELS]
    x_pos = np.arange(len(MODELS))

    # (a) WF-A Online MQAR-Overwrite (Latest, Overwrite, Stale Echo)
    ax = axes[0, 0]
    lat_m = [summary["tasks"]["WFA"][m]["metrics"]["latest_acc"]["mean"] for m in MODELS]
    lat_s = [summary["tasks"]["WFA"][m]["metrics"]["latest_acc"]["sd"] for m in MODELS]
    ovw_m = [summary["tasks"]["WFA"][m]["metrics"]["overwrite_acc"]["mean"] for m in MODELS]
    ovw_s = [summary["tasks"]["WFA"][m]["metrics"]["overwrite_acc"]["sd"] for m in MODELS]
    stl_m = [summary["tasks"]["WFA"][m]["metrics"]["stale_echo_rate"]["mean"] for m in MODELS]
    stl_s = [summary["tasks"]["WFA"][m]["metrics"]["stale_echo_rate"]["sd"] for m in MODELS]
    w = 0.26
    ax.bar(x_pos - w, lat_m, w, yerr=lat_s, capsize=2.5, color="#4C72B0", label="Latest Acc (%)")
    ax.bar(x_pos, ovw_m, w, yerr=ovw_s, capsize=2.5, color="#55A868", label="Overwrite Acc (%)")
    ax.bar(x_pos + w, stl_m, w, yerr=stl_s, capsize=2.5, color="#C44E52", alpha=0.88, label="Stale Echo (%)")
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Percentage (%)"); ax.set_title("(a) Task WF-A: Online MQAR-Overwrite (T=128)")
    ax.legend(fontsize=7.5, loc="upper right"); ax.grid(axis="y", alpha=0.3)

    # (b) WF-B Long-Horizon Extrapolation (T=128 -> 256 -> 512 -> 768 -> 1024, 8x!)
    ax = axes[0, 1]
    for ci, m in enumerate(MODELS):
        ys = [summary["tasks"]["WFB"][m]["metrics"][f"acc_{t}"]["mean"] for t in WFB_EVAL_LENS]
        es = [summary["tasks"]["WFB"][m]["metrics"][f"acc_{t}"]["sd"] for t in WFB_EVAL_LENS]
        ax.errorbar(WFB_EVAL_LENS, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=colors[ci], label=SHORT[m])
    ax.set_xticks(WFB_EVAL_LENS); ax.set_xlabel("Evaluation Sequence Length T (Train T=128)")
    ax.set_ylabel("Needle Retrieval Acc (%)"); ax.set_title("(b) Task WF-B: Noisy NIAH up to 8x Extrap (T=1024)")
    ax.legend(fontsize=7.8, loc="lower left"); ax.grid(alpha=0.3)

    # (c) WF-C WikiText-2 Test BPB
    ax = axes[0, 2]
    bpb_m = [summary["tasks"]["WFC"][m]["metrics"]["bpb"]["mean"] for m in MODELS]
    bpb_s = [summary["tasks"]["WFC"][m]["metrics"]["bpb"]["sd"] for m in MODELS]
    bars = ax.bar(x_pos, bpb_m, yerr=bpb_s, capsize=4, color=colors)
    for b, val, sd in zip(bars, bpb_m, bpb_s):
        ax.text(b.get_x() + b.get_width() / 2, val + sd + 0.08, f"{val:.3f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylim(0, max(v + s for v, s in zip(bpb_m, bpb_s)) * 1.18)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Held-Out Test BPB (lower better)"); ax.set_title("(c) Task WF-C: WikiText-2 Natural Prose")
    ax.grid(axis="y", alpha=0.3)

    # (d) State Memory Scaling T=64..1024
    ax = axes[1, 0]
    mlens = [64, 128, 256, 512, 1024]
    for ci, m in enumerate(MODELS):
        ys = [idle_prof[m]["state_mem_kb"][str(t)] for t in mlens]
        ax.plot(mlens, ys, marker="s", lw=2.0, color=colors[ci], label=SHORT[m])
    ax.set_yscale("log"); ax.set_xticks(mlens)
    ax.set_xlabel("Context Length T"); ax.set_ylabel("KV / State Memory (KB, log)")
    ax.set_title("(d) Inference State Memory Scaling (O(1) vs O(T))")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)

    # (e) Idle-GPU Throughput vs 8x Extrapolation Pareto (adjustText)
    ax = axes[1, 1]
    texts = []
    for ci, m in enumerate(MODELS):
        tps = idle_prof[m]["tokens_per_sec"] / 1000.0
        a1024 = summary["tasks"]["WFB"][m]["metrics"]["acc_1024"]["mean"]
        ax.scatter(tps, a1024, s=115, color=colors[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(tps, a1024, f" {SHORT[m]}", fontsize=8.5))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU Throughput (k tok/s)"); ax.set_ylabel("8x Extrapolation Acc at T=1024 (%)")
    ax.set_title("(e) Speed vs 8x Length Extrapolation Pareto")
    ax.margins(0.22); ax.grid(alpha=0.3)

    # (f) Paired Holm-adjusted Forest Plot (Cohen dz)
    ax = axes[1, 2]
    forest_items = [
        ("WFA Latest: WF3-WF1", summary["contrasts"]["WFA_latest_acc"]["WF3_vs_WF1"], 1.0),
        ("WFA Overwrite: WF3-WF2", summary["contrasts"]["WFA_overwrite_acc"]["WF3_vs_WF2"], 1.0),
        ("WFB T=512: WF4-WF2", summary["contrasts"]["WFB_extrap_512"]["WF4_vs_WF2"], 1.0),
        ("WFB T=1024: WF4-WF1", summary["contrasts"]["WFB_extrap_1024"]["WF4_vs_WF1"], 1.0),
        ("WFC BPB: WF1-WF3", summary["contrasts"]["WFC_wikitext2_bpb"]["WF3_vs_WF1"], -1.0),
        ("WFC BPB: WF2-WF3", summary["contrasts"]["WFC_wikitext2_bpb"]["WF3_vs_WF2"], -1.0),
    ]
    y_f = np.arange(len(forest_items))
    for yi, (name, ct, pol) in enumerate(forest_items):
        dz = max(-5.5, min(5.5, pol * ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        c_dot = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.55, color=c_dot, alpha=0.85)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.5)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.34)
    ax.set_yticks(y_f); ax.set_yticklabels([x[0] for x in forest_items], fontsize=8)
    ax.set_xlabel("Directional Cohen's d_z (+ favors WaveFormer)")
    ax.set_title("(f) Paired Holm-Adjusted Contrasts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 37 (TNN-VIII v2): WaveFormer 3D Delay-Phase Attention vs RoPE & DiffTF (128K, 8 Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / ("smoke_exp37_waveformer_interference.png" if smoke else "exp37_waveformer_interference.png")
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    log.log(f"[Exp37] Saved summary {out_json.name} and figure {fig_path.name}", to_stdout=True)
    return summary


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
    log = MarathonLogger()

    if args.single_job:
        run_single_job(args.single_job[0], args.single_job[1], smoke=args.smoke, logger=log)
        return

    if not (args.run or args.plot):
        args.run = True
        args.plot = True

    if args.run:
        def _probe():
            m, _, _ = _build_for_task("WFB", "WF3_WaveFormer_Full")
            m = m.to(DEV)
            x = torch.randint(0, 64, (64, 128), device=DEV)
            y = torch.randint(0, 16, (64,), device=DEV)
            F.cross_entropy(m(x, return_last=True), y).backward()
            del m

        vp = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp37")
        seeds = [42, 137] if args.smoke else SEEDS_8
        jobs = []
        for task in TASKS:
            expected_tag = TASK_PROTOCOL_TAG[task] + ("_smoke" if args.smoke else "")
            for v in MODELS:
                p = ckpt_path_for(task, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if d.get("meta", {}).get("protocol_tag") == expected_tag:
                            done = all(str(s) in d.get("seeds", {}) for s in seeds)
                    except Exception:
                        pass
                if not done:
                    j = ["--single-job", task, v]
                    if args.smoke:
                        j.append("--smoke")
                    jobs.append(j)
        if jobs:
            if args.smoke:
                for j in jobs:
                    run_single_job(j[1], j[2], smoke=True, logger=log)
            else:
                run_job_queue_parallel(
                    Path(__file__),
                    jobs,
                    max_workers=vp["max_workers"],
                    max_dedicated_vram_gb=12.4,
                    est_worker_vram_gb=vp["est_worker_vram_gb"],
                    logger=log,
                )

        idle_prof = run_idle_gpu_profile(smoke=args.smoke, logger=log)
        if args.plot:
            aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)
    elif args.plot:
        out_json = RESULTS_DIR / ("smoke_exp37_waveformer_interference.json" if args.smoke else "exp37_waveformer_interference.json")
        idle_prof = json.loads(out_json.read_text(encoding="utf-8")).get("idle_gpu_profile") if out_json.exists() else run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
