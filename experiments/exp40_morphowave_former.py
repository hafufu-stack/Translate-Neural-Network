"""
Experiment 40 (Part VIII / TNN-VIII, v2 Revised):
MorphoWave-Former Flagship (Non-Oracle A+B+C Unified Architecture) vs Standard RoPE,
Differential, and Switch-MoE Transformers across Graded Compound Hardware Fault Curves
& Pure SRAM BER Sweeps.

Key Fixes in v2:
  - Problem B2 fixed: MW4_MorphoWave_Former uses strictly intrinsic activation health
    (zero-activity fraction + log-RMS energy deviation vs embedding), ZERO oracle scalars!
  - Problem D fixed:
      (1) 4-tier graded compound hardware fault curve (Intact -> Tier1-Light -> Tier2-Mod -> Tier3-Severe)
          plus a 5-point pure SRAM BER sweep (0, 1e-5, 5e-5, 2e-4, 1e-3) exposing pre-collapse separation.
      (2) Online MQAR-Overwrite (T=128, n_keys=4, n_overwrites=2, 12 keys/vals, 4,096 fresh seqs/ep)
          eliminating the 26% fixed-sample plateau.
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
    load_wikitext2_sequences,
    make_loader,
    verify_v5_cache_ready,
)
from src.tnn_v8.morphowave_former import build_morphowave_matched
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.spatial_moe import compute_load_balance_stats
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_5,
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
from src.tnn_v8.tnn_guard import apply_sram_weight_bitflip, restore_weights

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
PROTOCOL_TAG = "exp40_v8_morphowave_5seed_v2"
TARGET_PARAMS = 160000
MODELS = [
    "MW1_Standard_RoPE_Transformer",
    "MW2_Differential_Transformer",
    "MW3_Switch_MoE_Transformer",
    "MW4_MorphoWave_Former",
]
SHORT = {
    "MW1_Standard_RoPE_Transformer": "MW1 RoPE",
    "MW2_Differential_Transformer": "MW2 DiffTF",
    "MW3_Switch_MoE_Transformer": "MW3 SwitchMoE",
    "MW4_MorphoWave_Former": "MW4 MorphoWave",
}
TASKS = ["MWA_WikiText2", "MWB_MQAR_Overwrite"]
LR_GRID = [1e-3, 3e-3, 6e-3]
MQAR_CFG = {"seq_len": 128, "n_keys": 4, "n_overwrites": 2, "n_vocab_keys": 12, "n_vocab_vals": 12}

# Graded compound fault tiers (from gentle pre-collapse to severe simultaneous stress)
COMPOUND_TIERS = [
    ("light",  {"head_drop": 0.00, "expert_crash": 0.125, "hidden_stuck": 0.05, "ber": 1e-5}),
    ("mod",    {"head_drop": 0.25, "expert_crash": 0.250, "hidden_stuck": 0.10, "ber": 1e-4}),
    ("severe", {"head_drop": 0.25, "expert_crash": 0.250, "hidden_stuck": 0.20, "ber": 5e-4}),
]
SRAM_SWEEP_BERS = [0.0, 1e-5, 5e-5, 2e-4, 1e-3]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    prefix = "smoke_exp40" if smoke else "exp40"
    return RESULTS_DIR / f"{prefix}_{task}_{variant}.json"


def _vocab_for(task: str) -> int:
    return 256 if task == "MWA_WikiText2" else 64


def _get_task_data(task: str, seed: int, smoke: bool = False) -> Dict[str, Any]:
    ntr = 256 if smoke else 3072
    nev = 128 if smoke else 512
    if task == "MWA_WikiText2":
        return load_wikitext2_sequences(seq_len=256, n_train=ntr, n_val=nev, n_test=nev, seed=seed * 23 + 5)
    if task == "MWB_MQAR_Overwrite":
        return {
            "val": gen_wfa_mqar_overwrite(nev, seed=9201, **MQAR_CFG),
            "test": gen_wfa_mqar_overwrite(nev, seed=9911, **MQAR_CFG),
        }
    raise ValueError(task)


@torch.no_grad()
def _eval_wt2(
    model: torch.nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    bs: int = 64,
    head_drop: float = 0.0,
    expert_crash: float = 0.0,
    hidden_stuck: float = 0.0,
    fault_seed: int = 0,
    collect_balance: bool = False,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([x, y], bs, shuffle=False)
    tot_nats = 0.0
    tot_ok = 0
    tot_toks = 0
    usage_accum: List[Optional[torch.Tensor]] = [None] * model.n_layers
    n_batches = 0

    for xb, yb in loader:
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        lg = model(
            xb,
            head_drop_frac=head_drop,
            expert_crash_frac=expert_crash,
            hidden_stuck_frac=hidden_stuck,
            fault_seed=fault_seed,
            return_aux=False,
        )
        loss_sum = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), reduction="sum")
        tot_nats += float(loss_sum.item())
        tot_ok += int((lg.argmax(dim=-1) == yb).sum().item())
        tot_toks += int(yb.numel())
        if collect_balance and model.variant in ("MW3_Switch_MoE_Transformer", "MW4_MorphoWave_Former"):
            for li, blk in enumerate(model.layers):
                u = blk["ffn"].last_usage
                if u is not None:
                    usage_accum[li] = u.clone() if usage_accum[li] is None else (usage_accum[li] + u)
            n_batches += 1

    ce = tot_nats / max(1, tot_toks)
    out = {
        "ce": ce,
        "bpb": ce / math.log(2.0),
        "ppl": math.exp(min(20.0, ce)),
        "acc": 100.0 * tot_ok / max(1, tot_toks),
    }
    if collect_balance:
        if model.variant in ("MW3_Switch_MoE_Transformer", "MW4_MorphoWave_Former") and n_batches > 0:
            ls = [compute_load_balance_stats(u / float(n_batches)) for u in usage_accum if u is not None]
            if ls:
                for k in ("norm_entropy", "gini", "dead_expert_pct"):
                    out[k] = float(sum(s[k] for s in ls) / len(ls))
            else:
                out.update({"norm_entropy": 0.0, "gini": 1.0, "dead_expert_pct": 100.0})
        else:
            out.update({"norm_entropy": 1.0, "gini": 0.0, "dead_expert_pct": 0.0})
    return out


@torch.no_grad()
def _eval_mqar(
    model: torch.nn.Module,
    split: Dict[str, torch.Tensor],
    bs: int = 64,
    head_drop: float = 0.0,
    expert_crash: float = 0.0,
    hidden_stuck: float = 0.0,
    fault_seed: int = 0,
) -> Dict[str, float]:
    model.eval()
    loader = make_loader([split["x"], split["y_target"], split["stale_target"], split["is_overwrite"]], bs, shuffle=False)
    tot_q = ok_lat = tot_ovw = ok_ovw = stale_hits = tot_ret = ok_ret = 0
    for xb, yb, sb, ovwb in loader:
        xb, yb, sb, ovwb = xb.to(DEV), yb.to(DEV), sb.to(DEV), ovwb.to(DEV)
        lg = model(
            xb,
            head_drop_frac=head_drop,
            expert_crash_frac=expert_crash,
            hidden_stuck_frac=hidden_stuck,
            fault_seed=fault_seed,
            return_aux=False,
        )
        pred = lg.argmax(dim=-1)
        qmask = yb != -100
        if qmask.any():
            tot_q += int(qmask.sum().item())
            ok_lat += int((pred[qmask] == yb[qmask]).sum().item())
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
        "latest_acc": 100.0 * ok_lat / max(1, tot_q),
        "overwrite_acc": 100.0 * ok_ovw / max(1, tot_ovw),
        "retained_acc": 100.0 * ok_ret / max(1, tot_ret),
        "stale_echo_rate": 100.0 * stale_hits / max(1, tot_ovw),
    }


def _eval_compound_suite(
    task: str,
    model: torch.nn.Module,
    data: Dict[str, Any],
    seed: int,
    smoke: bool,
) -> Dict[str, Any]:
    n_rep = 2 if smoke else 3
    if task == "MWA_WikiText2":
        intact = _eval_wt2(model, data["x_test"], data["y_test"], collect_balance=True)
        out: Dict[str, Any] = {
            "intact_bpb": intact["bpb"],
            "intact_ppl": intact["ppl"],
            "intact_acc": intact["acc"],
            "norm_entropy": intact["norm_entropy"],
            "gini": intact["gini"],
            "dead_expert_pct": intact["dead_expert_pct"],
            "sram_curve": {"0": intact["bpb"]},
        }
        for ti, (tname, cfg) in enumerate(COMPOUND_TIERS):
            rows = []
            for r in range(n_rep):
                bk = apply_sram_weight_bitflip(model, ber=cfg["ber"], seed=seed * 300 + ti * 31 + r)
                try:
                    rows.append(_eval_wt2(
                        model, data["x_test"], data["y_test"],
                        head_drop=cfg["head_drop"], expert_crash=cfg["expert_crash"],
                        hidden_stuck=cfg["hidden_stuck"], fault_seed=seed * 100 + ti * 17 + r,
                    ))
                finally:
                    restore_weights(model, bk)
            tbpb = float(np.mean([r["bpb"] for r in rows]))
            out[f"{tname}_bpb"] = tbpb
            out[f"{tname}_ppl"] = float(np.mean([r["ppl"] for r in rows]))
            out[f"{tname}_acc"] = float(np.mean([r["acc"] for r in rows]))
            out[f"delta_bpb_{tname}"] = tbpb - intact["bpb"]
        # Pure SRAM BER sweep (pre-collapse degradation curve)
        for bi, ber in enumerate(SRAM_SWEEP_BERS[1:]):
            vals = []
            for r in range(n_rep):
                bk = apply_sram_weight_bitflip(model, ber=ber, seed=seed * 600 + bi * 23 + r)
                try:
                    vals.append(_eval_wt2(model, data["x_test"], data["y_test"])["bpb"])
                finally:
                    restore_weights(model, bk)
            out["sram_curve"][f"{ber:.0e}"] = float(np.mean(vals))
        return out
    else:
        intact = _eval_mqar(model, data["test"])
        out = {
            "intact_latest_acc": intact["latest_acc"],
            "intact_overwrite_acc": intact["overwrite_acc"],
            "intact_retained_acc": intact["retained_acc"],
            "intact_stale_echo": intact["stale_echo_rate"],
            "sram_curve": {"0": intact["latest_acc"]},
        }
        for ti, (tname, cfg) in enumerate(COMPOUND_TIERS):
            rows = []
            for r in range(n_rep):
                bk = apply_sram_weight_bitflip(model, ber=cfg["ber"], seed=seed * 300 + ti * 31 + r)
                try:
                    rows.append(_eval_mqar(
                        model, data["test"],
                        head_drop=cfg["head_drop"], expert_crash=cfg["expert_crash"],
                        hidden_stuck=cfg["hidden_stuck"], fault_seed=seed * 100 + ti * 17 + r,
                    ))
                finally:
                    restore_weights(model, bk)
            out[f"{tname}_latest_acc"] = float(np.mean([r["latest_acc"] for r in rows]))
            out[f"{tname}_overwrite_acc"] = float(np.mean([r["overwrite_acc"] for r in rows]))
            out[f"{tname}_stale_echo"] = float(np.mean([r["stale_echo_rate"] for r in rows]))
        for bi, ber in enumerate(SRAM_SWEEP_BERS[1:]):
            vals = []
            for r in range(n_rep):
                bk = apply_sram_weight_bitflip(model, ber=ber, seed=seed * 600 + bi * 23 + r)
                try:
                    vals.append(_eval_mqar(model, data["test"])["latest_acc"])
                finally:
                    restore_weights(model, bk)
            out["sram_curve"][f"{ber:.0e}"] = float(np.mean(vals))
        return out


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
    model, n_params, err_pct = build_morphowave_matched(variant, vocab_size=_vocab_for(task), target_params=TARGET_PARAMS)
    model = model.to(DEV)
    data = _get_task_data(task, seed=seed, smoke=smoke)
    bs = 32 if task == "MWA_WikiText2" else 64
    n_mqar_ep = 256 if smoke else 4096

    if task == "MWA_WikiText2":
        tr_loader = make_loader([data["x_train"], data["y_train"]], bs, shuffle=True, seed=seed)
        steps_per_ep = len(tr_loader)
    else:
        tr_loader = None
        steps_per_ep = math.ceil(n_mqar_ep / bs)

    total_steps = max(1, epochs * steps_per_ep)
    wd = 1e-2 if task == "MWA_WikiText2" else 1e-4
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = 1e9 if task == "MWA_WikiText2" else -1e9
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1

    for ep in range(epochs):
        model.train()
        diverged = False
        if task == "MWB_MQAR_Overwrite":
            ep_sp = gen_wfa_mqar_overwrite(n_mqar_ep, seed=seed * 10009 + ep * 137, **MQAR_CFG)
            cur_loader = make_loader([ep_sp["x"], ep_sp["y_target"]], bs, shuffle=True, seed=seed + ep)
        else:
            cur_loader = tr_loader

        for xb, yb in cur_loader:
            xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            lg, aux = model(xb, return_aux=True)
            if task == "MWA_WikiText2":
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1))
            else:
                ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), yb.reshape(-1), ignore_index=-100)
            loss = ce + aux
            if not torch.isfinite(loss.detach()):
                diverged = True
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            model.step_steric_repulsion()
            sch.step()
        if diverged:
            break
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            if task == "MWA_WikiText2":
                v = _eval_wt2(model, data["x_val"], data["y_val"])["bpb"]
                if v <= best_val:
                    best_val = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}
            else:
                v = _eval_mqar(model, data["val"])["latest_acc"]
                if v >= best_val:
                    best_val = v
                    best_sd = {k: val.detach().cpu().clone() for k, val in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    res = _eval_compound_suite(task, model, data, seed=seed, smoke=smoke) if eval_test else {}
    res.update({
        "seed": int(seed),
        "lr": float(lr),
        "val_score": float(best_val),
        "params": int(n_params),
        "param_err_pct": round(err_pct, 4),
    })
    del model, opt, sch, best_sd
    free_cuda()
    return res


def run_single_job(task: str, variant: str, smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_5
    epochs = 2 if smoke else (30 if task == "MWA_WikiText2" else 35)
    val_epochs = 2 if smoke else (14 if task == "MWA_WikiText2" else 16)
    lrs = [3e-3] if smoke else LR_GRID

    m_tmp, n_p, err = build_morphowave_matched(variant, vocab_size=_vocab_for(task), target_params=TARGET_PARAMS)
    del m_tmp

    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr = lrs[0]
        best_v = 1e9 if task == "MWA_WikiText2" else -1e9
        for lr in lrs:
            r = train_and_eval_one_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_test=False)
            sc = r["val_score"]
            grid[f"{lr:.0e}"] = round(float(sc), 4)
            is_better = (sc < best_v) if task == "MWA_WikiText2" else (sc > best_v)
            if is_better:
                best_v, best_lr = sc, lr
        return {"selected": {"lr": float(best_lr)}, "grid": grid}

    def _run_seed(s: int, val_info: Dict[str, Any]) -> Dict[str, Any]:
        return train_and_eval_one_seed(task, variant, seed=s, lr=float(val_info["selected"]["lr"]), epochs=epochs, smoke=smoke)

    return run_resumable_seeds(
        ckpt_path=ckpt_path_for(task, variant, smoke=smoke),
        meta=meta,
        seeds=seeds,
        run_one_seed_fn=_run_seed,
        val_select_fn=_val_select,
        logger=log,
        label=f"Exp40/{task}/{variant}",
    )


def run_idle_gpu_profile(smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    log.log("[Exp40] Running single-process Idle-GPU timing, VRAM & CUDAGraph audit...", to_stdout=True)
    out: Dict[str, Any] = {}
    sample_x = torch.randint(0, 256, (16, 256), device=DEV)
    n_iters = 5 if smoke else 20
    for v in MODELS:
        m, n_p, err = build_morphowave_matched(v, vocab_size=256, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        prof = profile_idle_gpu_model(m, sample_x, n_warmup=3, n_iters=n_iters, try_cudagraph=True)
        out[v] = {"params": int(n_p), "param_err_pct": round(err, 4), **prof}
        log.log(
            f"  [Exp40-Idle] {SHORT[v]}: CG={prof['cudagraph_ms']:.3f}ms "
            f"(ok={prof['cudagraph_ok']}, diff={prof['cudagraph_max_abs_diff']}) "
            f"tok/s={prof['tokens_per_sec']:.0f} vram={prof['peak_vram_mb']:.1f}MB",
            to_stdout=True,
        )
        del m
        free_cuda()
    return out


def aggregate_and_plot(idle_prof: Dict[str, Any], smoke: bool = False, logger: Optional[MarathonLogger] = None) -> Dict[str, Any]:
    log = logger if logger is not None else MarathonLogger()
    seeds = [42, 137] if smoke else SEEDS_5
    summary: Dict[str, Any] = {
        "experiment": "exp40_morphowave_former",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "target_params": TARGET_PARAMS,
        "seeds": seeds,
        "tasks": {},
        "contrasts": {},
        "idle_gpu_profile": idle_prof,
    }

    keys_by_task = {
        "MWA_WikiText2": (
            "intact_bpb", "intact_ppl", "intact_acc", "norm_entropy", "gini", "dead_expert_pct",
            "light_bpb", "light_acc", "delta_bpb_light",
            "mod_bpb", "mod_acc", "delta_bpb_mod",
            "severe_bpb", "severe_acc", "delta_bpb_severe",
        ),
        "MWB_MQAR_Overwrite": (
            "intact_latest_acc", "intact_overwrite_acc", "intact_retained_acc", "intact_stale_echo",
            "light_latest_acc", "light_stale_echo",
            "mod_latest_acc", "mod_stale_echo",
            "severe_latest_acc", "severe_stale_echo",
        ),
    }
    ber_keys = ["0"] + [f"{b:.0e}" for b in SRAM_SWEEP_BERS[1:]]

    for task in TASKS:
        summary["tasks"][task] = {}
        for v in MODELS:
            d = json.loads(ckpt_path_for(task, v, smoke=smoke).read_text(encoding="utf-8"))
            rows = [d["seeds"][str(s)] for s in seeds]
            m_dict = {k: describe_series([r[k] for r in rows]) for k in keys_by_task[task]}
            m_dict["sram_curve"] = {bk: describe_series([r["sram_curve"][bk] for r in rows]) for bk in ber_keys}
            summary["tasks"][task][v] = {
                "meta": d["meta"],
                "val_selection": d["val_selection"],
                "metrics": m_dict,
                "per_seed": {str(s): d["seeds"][str(s)] for s in seeds},
            }

        def _vals(v: str, k: str) -> List[float]:
            return [summary["tasks"][task][v]["per_seed"][str(s)][k] for s in seeds]

        if task == "MWA_WikiText2":
            c_specs = [("intact_bpb", 0.02), ("light_bpb", 0.02), ("mod_bpb", 0.02), ("severe_bpb", 0.02)]
        else:
            c_specs = [("intact_latest_acc", 1.0), ("light_latest_acc", 1.0), ("mod_latest_acc", 1.0), ("severe_latest_acc", 1.0)]

        for mkey, margin in c_specs:
            fam = {
                "MW4_vs_MW1": paired_test_v8(_vals("MW4_MorphoWave_Former", mkey), _vals("MW1_Standard_RoPE_Transformer", mkey), margin),
                "MW4_vs_MW2": paired_test_v8(_vals("MW4_MorphoWave_Former", mkey), _vals("MW2_Differential_Transformer", mkey), margin),
                "MW4_vs_MW3": paired_test_v8(_vals("MW4_MorphoWave_Former", mkey), _vals("MW3_Switch_MoE_Transformer", mkey), margin),
            }
            add_holm(fam)
            summary["contrasts"][f"{task}_{mkey}"] = fam

    out_json = RESULTS_DIR / ("smoke_exp40_morphowave_former.json" if smoke else "exp40_morphowave_former.json")
    atomic_write_json(out_json, summary)

    # 2x3 figure
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 9.2), dpi=300)
    colors = ["#4C72B0", "#DD8452", "#8172B3", "#55A868"]
    x_pos = np.arange(len(MODELS))
    labels = [SHORT[m] for m in MODELS]
    tier_x = [0, 1, 2, 3]
    tier_lbls = ["Intact", "Light\n(1e-5)", "Moderate\n(1e-4)", "Severe\n(5e-4)"]

    # (a) WikiText-2 Graded Compound Degradation Curve
    ax = axes[0, 0]
    for ci, m in enumerate(MODELS):
        ys = [summary["tasks"]["MWA_WikiText2"][m]["metrics"][k]["mean"] for k in ("intact_bpb", "light_bpb", "mod_bpb", "severe_bpb")]
        es = [summary["tasks"]["MWA_WikiText2"][m]["metrics"][k]["sd"] for k in ("intact_bpb", "light_bpb", "mod_bpb", "severe_bpb")]
        ax.errorbar(tier_x, ys, yerr=es, marker="o", capsize=3, lw=2.0, color=colors[ci], label=SHORT[m])
    ax.set_xticks(tier_x); ax.set_xticklabels(tier_lbls, fontsize=8)
    ax.set_ylabel("Test BPB (lower better)"); ax.set_title("(a) WikiText-2 Graded Compound Fault Curve")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # (b) Online MQAR-Overwrite Graded Compound Curve
    ax = axes[0, 1]
    for ci, m in enumerate(MODELS):
        ys = [summary["tasks"]["MWB_MQAR_Overwrite"][m]["metrics"][k]["mean"] for k in ("intact_latest_acc", "light_latest_acc", "mod_latest_acc", "severe_latest_acc")]
        es = [summary["tasks"]["MWB_MQAR_Overwrite"][m]["metrics"][k]["sd"] for k in ("intact_latest_acc", "light_latest_acc", "mod_latest_acc", "severe_latest_acc")]
        ax.errorbar(tier_x, ys, yerr=es, marker="s", capsize=3, lw=2.0, color=colors[ci], label=SHORT[m])
    ax.set_xticks(tier_x); ax.set_xticklabels(tier_lbls, fontsize=8)
    ax.set_ylabel("Latest-Value Acc (%)"); ax.set_title("(b) Online MQAR-Overwrite Graded Fault Curve")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # (c) Pure SRAM BER Sweep on WikiText-2
    ax = axes[0, 2]
    bx = np.arange(len(ber_keys))
    for ci, m in enumerate(MODELS):
        ys = [summary["tasks"]["MWA_WikiText2"][m]["metrics"]["sram_curve"][bk]["mean"] for bk in ber_keys]
        es = [summary["tasks"]["MWA_WikiText2"][m]["metrics"]["sram_curve"][bk]["sd"] for bk in ber_keys]
        ax.errorbar(bx, ys, yerr=es, marker="^", capsize=3, lw=2.0, color=colors[ci], label=SHORT[m])
    ax.set_xticks(bx); ax.set_xticklabels(ber_keys, fontsize=8)
    ax.set_xlabel("SRAM Weight Bit-Error Rate (BER)")
    ax.set_ylabel("WikiText-2 Test BPB (lower better)"); ax.set_title("(c) Pure SRAM SEU Degradation Curve")
    ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # (d) Idle-GPU Throughput & Peak VRAM
    ax = axes[1, 0]
    tps_k = [idle_prof[m]["tokens_per_sec"] / 1000.0 for m in MODELS]
    bars = ax.bar(x_pos, tps_k, color=colors)
    for b, v, m in zip(bars, tps_k, MODELS):
        vr = idle_prof[m]["peak_vram_mb"]
        ax.text(b.get_x() + b.get_width() / 2, v + max(tps_k) * 0.02, f"{v:.0f}k\n({vr:.0f}MB)", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x_pos); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("Idle-GPU Throughput (k tok/s)"); ax.set_title("(d) Inference Speed & Peak VRAM (T=256)")
    ax.set_ylim(0, max(tps_k) * 1.24); ax.grid(axis="y", alpha=0.3)

    # (e) Speed vs Moderate Compound-Fault Survival Pareto
    ax = axes[1, 1]
    texts = []
    for ci, m in enumerate(MODELS):
        tps = idle_prof[m]["tokens_per_sec"] / 1000.0
        mod_bpb = summary["tasks"]["MWA_WikiText2"][m]["metrics"]["mod_bpb"]["mean"]
        ax.scatter(tps, mod_bpb, s=120, color=colors[ci], edgecolor="black", zorder=4)
        texts.append(ax.text(tps, mod_bpb, f" {SHORT[m]}", fontsize=8.5))
    try:
        adjust_text(texts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6))
    except Exception:
        pass
    ax.set_xlabel("Idle-GPU Throughput (k tok/s)"); ax.set_ylabel("WikiText-2 Moderate-Fault BPB (lower better)")
    ax.set_title("(e) Speed vs Moderate Compound-Fault Pareto"); ax.margins(0.22); ax.invert_yaxis(); ax.grid(alpha=0.3)

    # (f) Paired Holm Contrasts
    ax = axes[1, 2]
    items = [
        ("WT2 Intact: MW1-MW4", summary["contrasts"]["MWA_WikiText2_intact_bpb"]["MW4_vs_MW1"], -1.0),
        ("WT2 Light: MW3-MW4", summary["contrasts"]["MWA_WikiText2_light_bpb"]["MW4_vs_MW3"], -1.0),
        ("WT2 Mod: MW3-MW4", summary["contrasts"]["MWA_WikiText2_mod_bpb"]["MW4_vs_MW3"], -1.0),
        ("WT2 Severe: MW3-MW4", summary["contrasts"]["MWA_WikiText2_severe_bpb"]["MW4_vs_MW3"], -1.0),
        ("MQAR Mod: MW4-MW3", summary["contrasts"]["MWB_MQAR_Overwrite_mod_latest_acc"]["MW4_vs_MW3"], 1.0),
        ("MQAR Mod: MW4-MW1", summary["contrasts"]["MWB_MQAR_Overwrite_mod_latest_acc"]["MW4_vs_MW1"], 1.0),
    ]
    yf = np.arange(len(items))
    for yi, (nm, ct, pol) in enumerate(items):
        dz = max(-5.5, min(5.5, pol * ct["cohen_dz"]))
        sig = ct["p_holm"] < 0.05
        col = "#2ca02c" if (sig and dz > 0) else ("#d62728" if (sig and dz < 0) else "#7f7f7f")
        ax.barh(yi, dz, height=0.55, color=col, alpha=0.85)
        ax.text(dz + (0.12 if dz >= 0 else -0.12), yi, f"p={ct['p_holm']:.3f}", va="center", ha="left" if dz >= 0 else "right", fontsize=7.5)
    ax.axvline(0.0, color="black", lw=1.0, ls="--")
    ax.margins(x=0.34)
    ax.set_yticks(yf); ax.set_yticklabels([x[0] for x in items], fontsize=8)
    ax.set_xlabel("Directional Cohen's d_z (+ favors MW4 MorphoWave)")
    ax.set_title("(f) Flagship Paired Holm Contrasts (Non-Oracle)")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle("Experiment 40 (TNN-VIII v2): Non-Oracle MorphoWave-Former across Graded Fault Curves (160K, 5 Seeds)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig_path = FIGURES_DIR / ("smoke_exp40_morphowave_former.png" if smoke else "exp40_morphowave_former.png")
    fig.savefig(fig_path, dpi=300)
    plt.close(fig)
    log.log(f"[Exp40] Saved summary {out_json.name} and figure {fig_path.name}", to_stdout=True)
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
            m, _, _ = build_morphowave_matched("MW4_MorphoWave_Former", vocab_size=256, target_params=TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randint(0, 256, (32, 256), device=DEV)
            y = torch.randint(0, 256, (32, 256), device=DEV)
            lg, aux = m(x, return_aux=True)
            (F.cross_entropy(lg.reshape(-1, 256), y.reshape(-1)) + aux).backward()
            del m

        vp = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=log, label="Exp40")
        seeds = [42, 137] if args.smoke else SEEDS_5
        jobs = []
        for task in TASKS:
            for v in MODELS:
                p = ckpt_path_for(task, v, smoke=args.smoke)
                done = False
                if p.exists():
                    try:
                        d = json.loads(p.read_text(encoding="utf-8"))
                        if d.get("meta", {}).get("protocol_tag") == PROTOCOL_TAG + ("_smoke" if args.smoke else ""):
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
        out_json = RESULTS_DIR / ("smoke_exp40_morphowave_former.json" if args.smoke else "exp40_morphowave_former.json")
        idle_prof = json.loads(out_json.read_text(encoding="utf-8")).get("idle_gpu_profile") if out_json.exists() else run_idle_gpu_profile(smoke=args.smoke, logger=log)
        aggregate_and_plot(idle_prof, smoke=args.smoke, logger=log)


if __name__ == "__main__":
    main()
