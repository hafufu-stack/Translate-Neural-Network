"""
Experiment 53 (Part XII / TNN-XII — V6 Peer-Review Settlement A, ~128K +/- 1.0%, n=8 seeds):
  (53A-1) Conv {OFF, ON} x LR {1e-3, 3e-3} Factorial on Online MQAR-Overwrite (T=128, 50 epochs,
          n_seq_per_epoch=4096 explicitly logged in JSON metadata):
          - R1_RoPE_Plain, R2_RoPE_ShortConv, R3_WaveFormer_Plain, R4_WaveFormer_ShortConv,
            R5_Real_GatedDeltaNet_O1_SC (58.875 KB O(1))
  (53A-2) Hard Out-of-Window Task A2 (T=256, ALL writes/overwrites > W=32):
          Fair O(1) vs O(1) vs O(T) comparison at lr=3e-3:
          - R6_WinRoPE_W32_ShortConv_O1 (49.500 KB O(1))
          - R5_Real_GatedDeltaNet_O1_SC (58.875 KB O(1))
          - R2_RoPE_ShortConv           (O(T) full-context upper bound)
  (53B)   Full-Window WaveFormer T=1024 Noisy NIAH Degradation Mechanism Isolation (train T=128 ->
          zero-shot eval T=128..1024):
          - D1_RoPE_Ref            : standard convex softmax (sum_j W_ij = 1)
          - D2_WF_PostMult_Legacy  : post-mult A_ij * [(1-gamma) + gamma*cos(phi)] (sum != 1)
          - D3_WF_L1Norm_PostMod   : L1-normalized post-mod W_ij / (sum_j |W_ij| + eps)
          - D4_WF_LogitPhaseBias   : in-softmax logit bias softmax(q.k/sqrt(d) + beta*cos(phi)) (sum = 1!)
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import make_loader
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
from src.tnn_v9.benchmarks_v9 import (
    gen_a1_mqar_standard,
    gen_a2_mqar_hard_oow,
    gen_wfb_noisy_niah,
)
from src.tnn_v12.rope_dilution_controls import (
    MODELS_53A_FACTORIAL,
    MODELS_53A_OOW,
    MODELS_53B,
    build_exp53_model,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP53_LOG = RESULTS_DIR / "exp53_rope_shortconv_dilution.log"
PROTOCOL_TAG = "exp53_v12_rope_conv_dilution_v1"
TARGET_PARAMS = 128000
NIAH_LENGTHS = [128, 256, 512, 1024]

SHORT_53 = {
    "R1_RoPE_Plain": "R1 RoPE-Pl",
    "R2_RoPE_ShortConv": "R2 RoPE+SC",
    "R3_WaveFormer_Plain": "R3 WF-Pl",
    "R4_WaveFormer_ShortConv": "R4 WF+SC",
    "R5_Real_GatedDeltaNet_O1_SC": "R5 RealDN-O1",
    "R6_WinRoPE_W32_ShortConv_O1": "R6 WinRoPE-O1",
    "D1_RoPE_Ref": "D1 RoPE",
    "D2_WF_PostMult_Legacy": "D2 PostMult",
    "D3_WF_L1Norm_PostMod": "D3 L1Norm",
    "D4_WF_LogitPhaseBias": "D4 LogitBias",
}


def ckpt_path_for(job_id: str, smoke: bool = False) -> Path:
    pre = "smoke_exp53" if smoke else "exp53"
    safe = job_id.replace(":", "_").replace(".", "p")
    return RESULTS_DIR / f"{pre}_{safe}.json"


@torch.no_grad()
def _eval_mqar(model: torch.nn.Module, data: Dict[str, torch.Tensor], bs: int = 128) -> Dict[str, float]:
    model.eval()
    loader = make_loader([data["x"], data["y_target"], data["stale_target"], data["is_overwrite"]], bs, shuffle=False)
    tot_c, tot_n = 0, 0
    ov_c, ov_s, ov_n = 0, 0, 0
    for xb, yt, st, ov in loader:
        xb, yt, st, ov = xb.to(DEV), yt.to(DEV), st.to(DEV), ov.to(DEV)
        pred = model(xb).argmax(dim=-1)
        m = yt != -100
        if m.any():
            tot_c += int((pred[m] == yt[m]).sum().item())
            tot_n += int(m.sum().item())
        mo = m & ov
        if mo.any():
            ov_c += int((pred[mo] == yt[mo]).sum().item())
            ov_s += int((pred[mo] == st[mo]).sum().item())
            ov_n += int(mo.sum().item())
    return {
        "latest_acc": round(float(tot_c / max(1, tot_n) * 100.0), 4),
        "ovw_latest_acc": round(float(ov_c / max(1, ov_n) * 100.0), 4),
        "stale_err": round(float(ov_s / max(1, ov_n) * 100.0), 4),
    }


@torch.no_grad()
def _eval_niah(model: torch.nn.Module, seq_len: int, n_samples: int, seed: int, bs: int = 64) -> float:
    model.eval()
    d = gen_wfb_noisy_niah(n_samples=n_samples, seq_len=seq_len, n_decoys=4, seed=seed)
    corr, tot = 0, 0
    for xb, yb in make_loader([d["x"], d["y"]], bs, shuffle=False):
        xb, yb = xb.to(DEV), yb.to(DEV)
        lg = model(xb)[:, -1, 16:32]  # value tokens are 16..31 -> classes 0..15
        corr += int((lg.argmax(dim=-1) == yb).sum().item())
        tot += int(yb.numel())
    return round(float(corr / max(1, tot) * 100.0), 4)


def _train_mqar_seed(
    sub: str,
    variant: str,
    lr: float,
    seed: int,
    epochs: int,
    n_seq_per_epoch: int,
    smoke: bool,
) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp53_model(variant, vocab_size=64, target_params=TARGET_PARAMS)
    model = model.to(DEV)

    gen_fn = gen_a1_mqar_standard if sub == "53A1" else gen_a2_mqar_hard_oow
    te_data = gen_fn(192 if smoke else 640, seed=53990 + seed)
    bs = 128 if sub == "53A1" else 64
    steps_per_ep = max(1, n_seq_per_epoch // bs)
    total_steps = max(1, epochs * steps_per_ep)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.08, min_lr_ratio=0.05)

    curve: List[float] = []
    reach90_ep = -1
    best_eval: Dict[str, float] = {"latest_acc": -1.0, "ovw_latest_acc": 0.0, "stale_err": 100.0}

    for ep in range(epochs):
        # Smooth gamma warmup for WaveFormerAntiSaddleAttention during first 20% epochs
        g_scale = min(1.0, 0.25 + 0.75 * (ep / max(1.0, 0.20 * epochs)))
        for blk in model.blocks:
            if hasattr(blk["attn"], "gamma_warmup_scale"):
                blk["attn"].gamma_warmup_scale.fill_(g_scale)

        ep_d = gen_fn(n_seq_per_epoch, seed=seed * 1000 + ep * 31 + (1 if sub == "53A1" else 7))
        model.train()
        for xb, yt in make_loader([ep_d["x"], ep_d["y_target"]], bs, shuffle=True, seed=seed + ep):
            xb, yt = xb.to(DEV, non_blocking=True), yt.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)
            loss = F.cross_entropy(lg.reshape(-1, 64), yt.reshape(-1), ignore_index=-100)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

        ev = _eval_mqar(model, te_data, bs=bs)
        curve.append(ev["latest_acc"])
        if reach90_ep < 0 and ev["latest_acc"] >= 90.0:
            reach90_ep = ep + 1
        if ev["latest_acc"] >= best_eval["latest_acc"]:
            best_eval = ev

    final_ev = _eval_mqar(model, te_data, bs=bs)
    out = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "state_kb_1024": float(model.state_memory_kb(1024)),
        "n_seq_per_epoch": int(n_seq_per_epoch),
        "total_train_sequences": int(n_seq_per_epoch * epochs),
        "final_latest_acc": final_ev["latest_acc"],
        "best_latest_acc": best_eval["latest_acc"],
        "final_ovw_latest_acc": final_ev["ovw_latest_acc"],
        "final_stale_err": final_ev["stale_err"],
        "reach90_epoch": int(reach90_ep),
        "broke_90": bool(reach90_ep > 0),
        "epoch_curve": curve,
    }
    del model
    free_cuda()
    return out


def _train_niah_seed(variant: str, seed: int, lr: float, epochs: int, smoke: bool) -> Dict[str, Any]:
    set_seed(seed)
    model, n_p, err = build_exp53_model(variant, vocab_size=64, target_params=TARGET_PARAMS)
    model = model.to(DEV)

    n_seq_per_ep = 256 if smoke else 3072
    bs = 128
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * (n_seq_per_ep // bs)), warmup_frac=0.10, min_lr_ratio=0.05)

    for ep in range(epochs):
        ep_d = gen_wfb_noisy_niah(n_samples=n_seq_per_ep, seq_len=128, n_decoys=4, seed=seed * 700 + ep * 19)
        model.train()
        for xb, yb in make_loader([ep_d["x"], ep_d["y"]], bs, shuffle=True, seed=seed + ep):
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg = model(xb)[:, -1, 16:32]
            loss = F.cross_entropy(lg, yb)
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()

    n_eval = 96 if smoke else 384
    accs = {}
    for L in NIAH_LENGTHS:
        eval_bs = 32 if L >= 512 else 64
        accs[str(L)] = _eval_niah(model, seq_len=L, n_samples=n_eval, seed=53800 + seed + L, bs=eval_bs)

    out = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "state_kb_1024": float(model.state_memory_kb(1024)),
        "niah_acc": accs,
        "drop_128_to_1024": round(accs["128"] - accs["1024"], 4),
    }
    del model
    free_cuda()
    return out


def run_single_job(job_id: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    parts = job_id.split(":")
    sub = parts[0]

    if sub == "53A1":
        variant, lr_s = parts[1], parts[2]
        lr = float(lr_s)
        epochs = 2 if smoke else 50
        n_seq = 256 if smoke else 4096
        m_tmp, n_p, err = build_exp53_model(variant, vocab_size=64, target_params=TARGET_PARAMS)
        skb = float(m_tmp.state_memory_kb(1024))
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "sub": sub, "variant": variant, "lr": lr,
            "params": int(n_p), "param_err_pct": round(err, 4), "state_kb_1024": skb,
            "epochs": epochs, "n_seq_per_epoch": n_seq, "total_train_sequences": epochs * n_seq,
            "n_seeds": len(seeds),
        }
        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(job_id, smoke), meta=meta, seeds=seeds,
            val_select_fn=lambda: {"fixed_lr": lr},
            run_one_seed_fn=lambda sd, _: _train_mqar_seed("53A1", variant, lr, sd, epochs, n_seq, smoke),
            logger=logger, label=f"Exp53/{job_id}",
        )
    if sub == "53A2":
        variant = parts[1]
        lr = 3e-3
        epochs = 2 if smoke else 40
        n_seq = 256 if smoke else 4096
        m_tmp, n_p, err = build_exp53_model(variant, vocab_size=64, target_params=TARGET_PARAMS)
        skb = float(m_tmp.state_memory_kb(1024))
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "sub": sub, "variant": variant, "lr": lr,
            "params": int(n_p), "param_err_pct": round(err, 4), "state_kb_1024": skb,
            "epochs": epochs, "n_seq_per_epoch": n_seq, "total_train_sequences": epochs * n_seq,
            "n_seeds": len(seeds),
        }
        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(job_id, smoke), meta=meta, seeds=seeds,
            val_select_fn=lambda: {"fixed_lr": lr},
            run_one_seed_fn=lambda sd, _: _train_mqar_seed("53A2", variant, lr, sd, epochs, n_seq, smoke),
            logger=logger, label=f"Exp53/{job_id}",
        )
    if sub == "53B":
        variant = parts[1]
        lr = 3e-3
        epochs = 2 if smoke else 26
        m_tmp, n_p, err = build_exp53_model(variant, vocab_size=64, target_params=TARGET_PARAMS)
        skb = float(m_tmp.state_memory_kb(1024))
        del m_tmp
        meta = {
            "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
            "sub": sub, "variant": variant, "lr": lr,
            "params": int(n_p), "param_err_pct": round(err, 4), "state_kb_1024": skb,
            "epochs": epochs, "n_seeds": len(seeds),
        }
        return run_resumable_seeds(
            ckpt_path=ckpt_path_for(job_id, smoke), meta=meta, seeds=seeds,
            val_select_fn=lambda: {"fixed_lr": lr},
            run_one_seed_fn=lambda sd, _: _train_niah_seed(variant, sd, lr, epochs, smoke),
            logger=logger, label=f"Exp53/{job_id}",
        )
    raise ValueError(f"Unknown job_id: {job_id}")


def _all_jobs() -> List[str]:
    jobs = []
    for m in MODELS_53A_FACTORIAL:
        for lr_s in ("1e-3", "3e-3"):
            jobs.append(f"53A1:{m}:{lr_s}")
    for m in MODELS_53A_OOW:
        jobs.append(f"53A2:{m}")
    for m in MODELS_53B:
        jobs.append(f"53B:{m}")
    return jobs


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof = {}
    unique_variants = list(dict.fromkeys(MODELS_53A_FACTORIAL + MODELS_53A_OOW + MODELS_53B))
    x_d = torch.randint(0, 64, (1, 256), device=DEV)
    for v in unique_variants:
        m, n_p, err = build_exp53_model(v, vocab_size=64, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        p = profile_idle_gpu_model(m, x_d, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 16)
        p["params"] = int(n_p)
        p["param_err_pct"] = round(err, 4)
        p["state_kb_1024"] = float(m.state_memory_kb(1024))
        prof[v] = p
        logger.log(f"[Exp53 IdleGPU] {v}: cg={p['cudagraph_ms']:.3f}ms ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']} mem1024={p['state_kb_1024']}KB")
        del m
        free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp53_rope_shortconv_dilution_controls",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "part_53a1_factorial": {"cells": {}, "contrasts": {}},
        "part_53a2_oow": {"models": {}, "contrasts": {}},
        "part_53b_niah": {"models": {}, "contrasts": {}},
    }

    seeds_ord = [42, 137] if smoke else SEEDS_8
    # --- 53A-1 Factorial ---
    c53a1: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODELS_53A_FACTORIAL:
        for lr_s in ("1e-3", "3e-3"):
            jid = f"53A1:{m}:{lr_s}"
            d = json.loads(ckpt_path_for(jid, smoke).read_text(encoding="utf-8"))
            rs = [d["seeds"][str(s)] for s in seeds_ord]
            key = f"{m}__lr_{lr_s}"
            c53a1[key] = rs
            reaches = [r["reach90_epoch"] for r in rs if r["reach90_epoch"] > 0]
            summary["part_53a1_factorial"]["cells"][key] = {
                "meta": d["meta"],
                "final_latest_acc": describe_series([r["final_latest_acc"] for r in rs]),
                "best_latest_acc": describe_series([r["best_latest_acc"] for r in rs]),
                "final_stale_err": describe_series([r["final_stale_err"] for r in rs]),
                "breakout_count_90": int(len(reaches)),
                "n_seeds": int(len(rs)),
                "median_reach90_epoch": float(np.median(reaches)) if reaches else -1.0,
                "mean_epoch_curve": np.mean([r["epoch_curve"] for r in rs], axis=0).round(3).tolist(),
            }

    def _facc(m: str, lr_s: str) -> List[float]:
        return [r["final_latest_acc"] for r in c53a1[f"{m}__lr_{lr_s}"]]

    ct_a1 = {
        "LR3e3_RoPE_SC_vs_RoPE_Plain": paired_test_v8(_facc("R2_RoPE_ShortConv", "3e-3"), _facc("R1_RoPE_Plain", "3e-3"), tost_margin=2.0),
        "LR3e3_WF_Plain_vs_RoPE_Plain": paired_test_v8(_facc("R3_WaveFormer_Plain", "3e-3"), _facc("R1_RoPE_Plain", "3e-3"), tost_margin=2.0),
        "LR3e3_WF_SC_vs_RoPE_SC": paired_test_v8(_facc("R4_WaveFormer_ShortConv", "3e-3"), _facc("R2_RoPE_ShortConv", "3e-3"), tost_margin=2.0),
        "LR3e3_RealDN_O1_vs_RoPE_SC": paired_test_v8(_facc("R5_Real_GatedDeltaNet_O1_SC", "3e-3"), _facc("R2_RoPE_ShortConv", "3e-3"), tost_margin=2.0),
        "LR1e3_RoPE_SC_vs_RoPE_Plain": paired_test_v8(_facc("R2_RoPE_ShortConv", "1e-3"), _facc("R1_RoPE_Plain", "1e-3"), tost_margin=2.0),
        "LR1e3_WF_Plain_vs_RoPE_Plain": paired_test_v8(_facc("R3_WaveFormer_Plain", "1e-3"), _facc("R1_RoPE_Plain", "1e-3"), tost_margin=2.0),
    }
    add_holm(ct_a1)
    summary["part_53a1_factorial"]["contrasts"] = ct_a1

    # --- 53A-2 Hard OOW Task A2 ---
    c53a2: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODELS_53A_OOW:
        d = json.loads(ckpt_path_for(f"53A2:{m}", smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in seeds_ord]
        c53a2[m] = rs
        summary["part_53a2_oow"]["models"][m] = {
            "meta": d["meta"],
            "final_latest_acc": describe_series([r["final_latest_acc"] for r in rs]),
            "final_ovw_latest_acc": describe_series([r["final_ovw_latest_acc"] for r in rs]),
            "final_stale_err": describe_series([r["final_stale_err"] for r in rs]),
            "breakout_count_90": int(sum(1 for r in rs if r["broke_90"])),
        }
    ct_a2 = {
        "OOW_RealDN_O1_vs_WinRoPE_W32_O1": paired_test_v8(
            [r["final_latest_acc"] for r in c53a2["R5_Real_GatedDeltaNet_O1_SC"]],
            [r["final_latest_acc"] for r in c53a2["R6_WinRoPE_W32_ShortConv_O1"]],
            tost_margin=2.0,
        ),
        "OOW_RealDN_O1_vs_FullRoPE_SC_OT": paired_test_v8(
            [r["final_latest_acc"] for r in c53a2["R5_Real_GatedDeltaNet_O1_SC"]],
            [r["final_latest_acc"] for r in c53a2["R2_RoPE_ShortConv"]],
            tost_margin=2.0,
        ),
    }
    add_holm(ct_a2)
    summary["part_53a2_oow"]["contrasts"] = ct_a2

    # --- 53B T=1024 Dilution Mechanism ---
    c53b: Dict[str, List[Dict[str, Any]]] = {}
    for m in MODELS_53B:
        d = json.loads(ckpt_path_for(f"53B:{m}", smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in seeds_ord]
        c53b[m] = rs
        summary["part_53b_niah"]["models"][m] = {
            "meta": d["meta"],
            "by_len": {str(L): describe_series([r["niah_acc"][str(L)] for r in rs]) for L in NIAH_LENGTHS},
            "drop_128_to_1024": describe_series([r["drop_128_to_1024"] for r in rs]),
        }
    ct_b = {
        "NIAH1024_LogitBias_vs_PostMult": paired_test_v8([r["niah_acc"]["1024"] for r in c53b["D4_WF_LogitPhaseBias"]], [r["niah_acc"]["1024"] for r in c53b["D2_WF_PostMult_Legacy"]], tost_margin=2.0),
        "NIAH1024_L1Norm_vs_PostMult": paired_test_v8([r["niah_acc"]["1024"] for r in c53b["D3_WF_L1Norm_PostMod"]], [r["niah_acc"]["1024"] for r in c53b["D2_WF_PostMult_Legacy"]], tost_margin=2.0),
        "NIAH1024_LogitBias_vs_RoPE": paired_test_v8([r["niah_acc"]["1024"] for r in c53b["D4_WF_LogitPhaseBias"]], [r["niah_acc"]["1024"] for r in c53b["D1_RoPE_Ref"]], tost_margin=2.0),
        "NIAH1024_PostMult_vs_RoPE": paired_test_v8([r["niah_acc"]["1024"] for r in c53b["D2_WF_PostMult_Legacy"]], [r["niah_acc"]["1024"] for r in c53b["D1_RoPE_Ref"]], tost_margin=2.0),
    }
    add_holm(ct_b)
    summary["part_53b_niah"]["contrasts"] = ct_b

    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp53_rope_shortconv_dilution_controls.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.0, 9.8), dpi=300)
        cols5 = ["#7f7f7f", "#4C72B0", "#DD8452", "#8172B3", "#55A868"]
        x5 = np.arange(5)
        lbl5 = [SHORT_53[m] for m in MODELS_53A_FACTORIAL]

        # (a) 53A-1: Conv x LR Factorial Bar Chart (LR=1e-3 vs LR=3e-3)
        ax = axes[0, 0]
        y1 = [summary["part_53a1_factorial"]["cells"][f"{m}__lr_1e-3"]["final_latest_acc"]["mean"] for m in MODELS_53A_FACTORIAL]
        y3 = [summary["part_53a1_factorial"]["cells"][f"{m}__lr_3e-3"]["final_latest_acc"]["mean"] for m in MODELS_53A_FACTORIAL]
        ax.bar(x5 - 0.18, y1, 0.35, color="#9ecae1", label="LR=1e-3")
        ax.bar(x5 + 0.18, y3, 0.35, color="#3182bd", label="LR=3e-3")
        ax.axhline(90.0, color="green", ls="--", lw=0.9, label="90% Breakout")
        ax.set_xticks(x5); ax.set_xticklabels(lbl5, fontsize=7.5, rotation=15)
        ax.set_ylim(0, 108); ax.set_ylabel("MQAR T=128 Latest Acc (%)")
        ax.set_title("(a) 53A-1: Conv x LR Factorial (50 ep)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (b) 53A-1: Learning Curves at LR=3e-3
        ax = axes[0, 1]
        for mi, m in enumerate(MODELS_53A_FACTORIAL):
            cv = summary["part_53a1_factorial"]["cells"][f"{m}__lr_3e-3"]["mean_epoch_curve"]
            ax.plot(np.arange(1, len(cv) + 1), cv, color=cols5[mi], lw=1.8, label=SHORT_53[m])
        ax.axhline(90.0, color="black", ls="--", lw=0.8)
        ax.set_xlabel("Epoch (4,096 seq/ep)"); ax.set_ylabel("Latest Acc (%)")
        ax.set_ylim(0, 105); ax.set_title("(b) 53A-1: Convergence Trajectory (LR=3e-3)")
        ax.legend(fontsize=7.2, loc="lower right"); ax.grid(alpha=0.3)

        # (c) 53A-2: Hard OOW Task A2 (T=256, >W=32) Fair O(1) vs O(1) vs O(T)
        ax = axes[0, 2]
        x3 = np.arange(3)
        yo = [summary["part_53a2_oow"]["models"][m]["final_latest_acc"]["mean"] for m in MODELS_53A_OOW]
        eo = [summary["part_53a2_oow"]["models"][m]["final_latest_acc"]["sd"] for m in MODELS_53A_OOW]
        bars = ax.bar(x3, yo, yerr=eo, capsize=4, color=["#DD8452", "#55A868", "#4C72B0"])
        for b, v in zip(bars, yo):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.5)
        ax.set_xticks(x3); ax.set_xticklabels(["R6 WinRoPE\n(49.5KB O1)", "R5 RealDN\n(58.9KB O1)", "R2 FullRoPE\n(O(T) Ref)"], fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Hard OOW T=256 Latest Acc (%)")
        ax.set_title("(c) 53A-2: Fair O(1) vs O(1) vs O(T) (Writes >W=32)")
        ax.grid(axis="y", alpha=0.3)

        # (d) 53B: Zero-Shot NIAH Extrapolation Curves (T=128 -> 1024)
        ax = axes[1, 0]
        c4 = ["#4C72B0", "#C44E52", "#DD8452", "#55A868"]
        xl = np.arange(len(NIAH_LENGTHS))
        for mi, m in enumerate(MODELS_53B):
            ys = [summary["part_53b_niah"]["models"][m]["by_len"][str(L)]["mean"] for L in NIAH_LENGTHS]
            es = [summary["part_53b_niah"]["models"][m]["by_len"][str(L)]["sd"] for L in NIAH_LENGTHS]
            ax.errorbar(xl, ys, yerr=es, marker="o", capsize=3, color=c4[mi], label=SHORT_53[m])
        ax.set_xticks(xl); ax.set_xticklabels([f"T={L}" for L in NIAH_LENGTHS], fontsize=8.5)
        ax.set_ylim(0, 108); ax.set_ylabel("Noisy NIAH Accuracy (%)")
        ax.set_title("(d) 53B: T=1024 Dilution Mechanism Curves")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (e) 53B: T=1024 Direct Comparison Bar Chart
        ax = axes[1, 1]
        x4 = np.arange(4)
        y1024 = [summary["part_53b_niah"]["models"][m]["by_len"]["1024"]["mean"] for m in MODELS_53B]
        e1024 = [summary["part_53b_niah"]["models"][m]["by_len"]["1024"]["sd"] for m in MODELS_53B]
        bars = ax.bar(x4, y1024, yerr=e1024, capsize=4, color=c4)
        for b, v in zip(bars, y1024):
            ax.text(b.get_x() + b.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=8.2)
        ax.set_xticks(x4); ax.set_xticklabels([SHORT_53[m] for m in MODELS_53B], fontsize=8)
        ax.set_ylim(0, 108); ax.set_ylabel("Zero-Shot T=1024 NIAH Acc (%)")
        ax.set_title("(e) 53B: Non-Convex PostMult vs Convex LogitBias")
        ax.grid(axis="y", alpha=0.3)

        # (f) State Memory at T=1024 (KB) & Idle-GPU Latency
        ax = axes[1, 2]
        pm = ["R6_WinRoPE_W32_ShortConv_O1", "R5_Real_GatedDeltaNet_O1_SC", "R2_RoPE_ShortConv", "D4_WF_LogitPhaseBias"]
        kbs = [summary["idle_gpu_profile"][m]["state_kb_1024"] for m in pm]
        cgs = [summary["idle_gpu_profile"][m]["cudagraph_ms"] for m in pm]
        xp = np.arange(4)
        ax.bar(xp - 0.18, kbs, 0.35, color="#55A868", label="State KB @T=1024")
        ax2 = ax.twinx()
        ax2.bar(xp + 0.18, cgs, 0.35, color="#4C72B0", label="CUDA Graph ms")
        ax.set_xticks(xp); ax.set_xticklabels([SHORT_53[m] for m in pm], fontsize=7.5, rotation=12)
        ax.set_ylabel("State Memory @ T=1024 (KB)", color="#55A868")
        ax2.set_ylabel("Idle-GPU Latency @ T=256 (ms)", color="#4C72B0")
        ax.set_title("(f) State Memory Scaling & Idle Latency")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 53: Conv x LR Factorial (53A-1), Fair O(1) OOW (53A-2) & T=1024 Dilution (53B)", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp53_rope_shortconv_dilution_controls.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp53_rope_shortconv_dilution_controls.pdf")
        plt.close(fig)

    logger.log(f"[Exp53 DONE] Wrote {out_json.name}")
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
    logger = MarathonLogger(EXP53_LOG)

    if args.worker_job:
        run_single_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe() -> None:
            m, _, _ = build_exp53_model("D4_WF_LogitPhaseBias", vocab_size=64, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randint(0, 64, (64, 256), device=DEV)
            F.cross_entropy(m(x).reshape(-1, 64), x.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp53")

        jobs = _all_jobs()
        if args.smoke:
            for j in jobs:
                run_single_job(j, smoke=True, logger=logger)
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
