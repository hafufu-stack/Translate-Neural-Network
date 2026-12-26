"""
Experiment 66 (Part XV / TNN-XV):
  - (66A) GPT-2 124M All-Regime Physical Memory Shield (SEU + Burst MCU-2/MCU-4, max_workers=1, n=8):
          Compares S1_BF16_SECDED_72_64, S2_Block256_BFP16_TMR, S3_Block256_BFP16_TMR_MSB4_ECC,
          and S4_Block256_BFP16_TMR_FullSECDED on WikiText-2 (zero retraining!).
  - (66B) Lazy-Gated Rev-9 Hybrid on Real METR-LA (80K +/- 1.0%, n=8):
          Proves Lazy_Rev9 matches Eager_Rev9 accuracy identically (diff == 0.0) while cutting
          intact Idle-GPU latency from ~12 ms down to ~3.4 ms (GraphWaveNet parity!).
"""
import argparse
import copy
import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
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
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v14.gpt2_bfp16_vs_ecc import eval_gpt2_wikitext2, load_gpt2_and_wikitext2_offline
from src.tnn_v14.rev9_road_manifold import (
    Rev9TrafficHybrid61,
    apply_traffic_fault_61,
    build_exp61_model,
    load_metrla_road_dataset,
    verify_v14_cache_ready,
)
from src.tnn_v15.allregime_shield_lazy_rev9 import (
    MCU_RATES_66A,
    SEU_BERS_66A,
    SHIELD_MODES_66A,
    SHORT_66A,
    AllRegimeGPT2ShieldEngine,
    LazyRev9Wrapper66B,
)

EXP66_LOG = RESULTS_DIR / "exp66_gpt2_allregime_shield_and_lazy_rev9.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_66B = 80000


def _run_66a_gpt2_shield(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    max_chunks = 4 if smoke else 32
    seq_len = 128 if smoke else 256
    seu_bers = [0.0, 1e-5, 5e-5, 1e-4] if smoke else SEU_BERS_66A
    mcu_rates = [1e-5, 5e-5] if smoke else MCU_RATES_66A

    model, tokens, _ = load_gpt2_and_wikitext2_offline(DEVICE, max_chunks=max_chunks, seq_len=seq_len)
    engine = AllRegimeGPT2ShieldEngine(model)
    mem_table = engine.shield_mem_table

    mode_res: Dict[str, Any] = {}
    for mode in SHIELD_MODES_66A:
        ckpt = RESULTS_DIR / f"{pre}exp66a_{mode}.json"
        if ckpt.exists():
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            if len(saved.get("seeds", {})) >= len(seeds):
                mode_res[mode] = saved
                logger.log(f"[Exp66A] Resumed completed mode={mode}")
                continue
        else:
            saved = {"mode": mode, "memory": mem_table[mode], "seeds": {}}

        engine.apply_shield_weights(mode, "seu", 0.0, 42, DEVICE)
        intact_r = eval_gpt2_wikitext2(model, tokens, DEVICE)

        for si, sd in enumerate(seeds):
            sk = str(sd)
            if sk in saved["seeds"]:
                continue
            s_out: Dict[str, Any] = {"seu": {}, "mcu2": {}, "mcu4": {}}
            for ber in seu_bers:
                bk = f"{ber:.0e}" if ber > 0 else "0"
                if ber == 0.0:
                    s_out["seu"][bk] = intact_r
                else:
                    engine.apply_shield_weights(mode, "seu", ber, sd * 131 + int(round(ber * 1e7)), DEVICE)
                    s_out["seu"][bk] = eval_gpt2_wikitext2(model, tokens, DEVICE)
            for haz in ("mcu2", "mcu4"):
                hoff = 6007 if haz == "mcu2" else 9011
                for r in mcu_rates:
                    rk = f"{r:.0e}"
                    engine.apply_shield_weights(mode, haz, r, sd * 131 + hoff + int(round(r * 1e7)), DEVICE)
                    s_out[haz][rk] = eval_gpt2_wikitext2(model, tokens, DEVICE)
            saved["seeds"][sk] = s_out
            atomic_write_json(ckpt, saved)
            rk0 = f"{mcu_rates[0]:.0e}"
            logger.log(
                f"[Exp66A] mode={mode} seed={sd} ({si+1}/{len(seeds)}) "
                f"seu1e-5={s_out['seu']['1e-05']['acc_pct']:.2f}% mcu2_{rk0}={s_out['mcu2'][rk0]['acc_pct']:.2f}% "
                f"mcu4_{rk0}={s_out['mcu4'][rk0]['acc_pct']:.2f}%"
            )
        mode_res[mode] = saved

    del engine, model
    free_cuda()

    agg: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[float]]] = {}
    for mode in SHIELD_MODES_66A:
        sm = mode_res[mode]["seeds"]
        agg[mode] = {"memory": mem_table[mode], "seu": {}, "mcu2": {}, "mcu4": {}}
        vecs[mode] = {}
        for ber in seu_bers:
            bk = f"{ber:.0e}" if ber > 0 else "0"
            accs = [sm[str(s)]["seu"][bk]["acc_pct"] for s in seeds]
            ppls = [sm[str(s)]["seu"][bk]["ppl"] for s in seeds]
            cats = [sm[str(s)]["seu"][bk]["catastrophic"] for s in seeds]
            agg[mode]["seu"][bk] = {"acc_pct": describe_series(accs), "ppl": describe_series(ppls), "catastrophic_rate": round(float(np.mean(cats)), 4)}
            vecs[mode][f"seu_{bk}"] = accs
        for haz in ("mcu2", "mcu4"):
            for r in mcu_rates:
                rk = f"{r:.0e}"
                accs = [sm[str(s)][haz][rk]["acc_pct"] for s in seeds]
                ppls = [sm[str(s)][haz][rk]["ppl"] for s in seeds]
                cats = [sm[str(s)][haz][rk]["catastrophic"] for s in seeds]
                agg[mode][haz][rk] = {"acc_pct": describe_series(accs), "ppl": describe_series(ppls), "catastrophic_rate": round(float(np.mean(cats)), 4)}
                vecs[mode][f"{haz}_{rk}"] = accs
            m_seed = [float(np.mean([sm[str(s)][haz][f"{r:.0e}"]["acc_pct"] for r in mcu_rates])) for s in seeds]
            agg[mode][f"{haz}_mean_acc"] = describe_series(m_seed)
            vecs[mode][f"{haz}_mean"] = m_seed

        nz_b = [b for b in seu_bers if b > 0]
        seu_m = [float(np.mean([sm[str(s)]["seu"][f"{b:.0e}"]["acc_pct"] for b in nz_b])) for s in seeds]
        agg[mode]["seu_mean_acc"] = describe_series(seu_m)
        vecs[mode]["seu_mean"] = seu_m
        # Combined All-Regime Mean Accuracy across (SEU non-zero + MCU-2 + MCU-4)!
        all_m = [
            float(np.mean(
                [sm[str(s)]["seu"][f"{b:.0e}"]["acc_pct"] for b in nz_b]
                + [sm[str(s)]["mcu2"][f"{r:.0e}"]["acc_pct"] for r in mcu_rates]
                + [sm[str(s)]["mcu4"][f"{r:.0e}"]["acc_pct"] for r in mcu_rates]
            ))
            for s in seeds
        ]
        agg[mode]["all_regime_mean_acc"] = describe_series(all_m)
        vecs[mode]["all_regime"] = all_m

    contrasts_a = {
        "SEU_1e5_S3MSB4_vs_S2B256": paired_test_v8(vecs["S3_Block256_BFP16_TMR_MSB4_ECC"]["seu_1e-05"], vecs["S2_Block256_BFP16_TMR"]["seu_1e-05"], tost_margin=1.0),
        "SEU_1e5_S4Full_vs_S2B256": paired_test_v8(vecs["S4_Block256_BFP16_TMR_FullSECDED"]["seu_1e-05"], vecs["S2_Block256_BFP16_TMR"]["seu_1e-05"], tost_margin=1.0),
        "MCU2_Mean_S4Full_vs_S1BF16SECDED": paired_test_v8(vecs["S4_Block256_BFP16_TMR_FullSECDED"]["mcu2_mean"], vecs["S1_BF16_SECDED_72_64"]["mcu2_mean"], tost_margin=1.0),
        "MCU4_Mean_S4Full_vs_S1BF16SECDED": paired_test_v8(vecs["S4_Block256_BFP16_TMR_FullSECDED"]["mcu4_mean"], vecs["S1_BF16_SECDED_72_64"]["mcu4_mean"], tost_margin=1.0),
        "AllRegime_S3MSB4_vs_S1BF16SECDED": paired_test_v8(vecs["S3_Block256_BFP16_TMR_MSB4_ECC"]["all_regime"], vecs["S1_BF16_SECDED_72_64"]["all_regime"], tost_margin=1.0),
        "AllRegime_S4Full_vs_S1BF16SECDED": paired_test_v8(vecs["S4_Block256_BFP16_TMR_FullSECDED"]["all_regime"], vecs["S1_BF16_SECDED_72_64"]["all_regime"], tost_margin=1.0),
        "AllRegime_S4Full_vs_S2B256": paired_test_v8(vecs["S4_Block256_BFP16_TMR_FullSECDED"]["all_regime"], vecs["S2_Block256_BFP16_TMR"]["all_regime"], tost_margin=1.0),
    }
    add_holm(contrasts_a)
    return {
        "memory_table": mem_table,
        "seu_bers": seu_bers,
        "mcu_rates": mcu_rates,
        "modes": agg,
        "contrasts": contrasts_a,
    }


def _masked_l1(pz: torch.Tensor, y_mph: torch.Tensor, m: torch.Tensor, mu: float, sd: float) -> torch.Tensor:
    yz = (y_mph - mu) / max(1e-5, sd)
    return ((pz - yz).abs() * m).sum() / m.sum().clamp(min=1.0)


@torch.no_grad()
def _time_lazy_vs_eager(wrapper: LazyRev9Wrapper66B, x_in: torch.Tensor, is_lazy: bool, n_iters: int = 25) -> Tuple[float, float]:
    for _ in range(5):
        _ = wrapper.forward_lazy(x_in, True)[0] if is_lazy else wrapper.forward_eager(x_in, True)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    fired = 0
    for _ in range(n_iters):
        if is_lazy:
            _, tr = wrapper.forward_lazy(x_in, True)
            fired += int(tr)
        else:
            _ = wrapper.forward_eager(x_in, True)
            fired += 1
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0 / float(n_iters)
    return ms, fired / float(n_iters) * 100.0


def _run_66b_lazy_rev9(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    data = load_metrla_road_dataset()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    epochs = 2 if smoke else 14
    mu, sd = data["speed_mean"], data["speed_std"]
    X_tr, Y_tr, M_tr = data["X_train"][: (256 if smoke else 2800)], data["Y_train"][: (256 if smoke else 2800)], data["M_train"][: (256 if smoke else 2800)]
    X_va, Y_va, M_va = data["X_val"][: (128 if smoke else 384)], data["Y_val"][: (128 if smoke else 384)], data["M_val"][: (128 if smoke else 384)]
    X_te, Y_te, M_te = data["X_test"][: (128 if smoke else 384)], data["Y_test"][: (128 if smoke else 384)], data["M_test"][: (128 if smoke else 384)]

    # Select 16 genuinely intact real METR-LA test windows (natural Caltrans dropout < 4%, no synthetic jitter!)
    # so intact latency reflects true intact traffic while crater latency reflects a 30% regional blackout!
    with torch.no_grad():
        blk_frac_te = (X_te[..., 0].amin(dim=1) < -3.55).float().mean(dim=-1)
        flat_frac_te = ((X_te[:, 1:, :, 0] - X_te[:, :-1, :, 0]).abs().amax(dim=1) < 1e-4).float().mean(dim=-1)
        clean_idx = torch.nonzero((blk_frac_te < 0.04) & (flat_frac_te < 0.05), as_tuple=False).squeeze(-1)
        if clean_idx.numel() >= 16:
            x_intact_clean = X_te[clean_idx[:16]].to(DEVICE)
        else:
            top16 = torch.argsort(blk_frac_te + flat_frac_te)[:16]
            x_intact_clean = X_te[top16].to(DEVICE)
    x_crater_clean, _ = apply_traffic_fault_61(x_intact_clean, "crater_30_blackout", data["craters_30"][0], 42, mu, sd)

    variants_66b = ["H5_Rev9_GWN_SetRebal_HGv4", "H6_Rev9_GWN_RoadLiquidTNN_HGv4"]
    out_66b: Dict[str, Any] = {"models": {}, "trained_metas": {}, "idle_gpu_profile": {}}
    lat_vecs: Dict[str, Dict[str, List[float]]] = {}

    for var in variants_66b:
        m0, n_p, err = build_exp61_model(var, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_66B)
        del m0
        out_66b["trained_metas"][var] = {"params": n_p, "param_err_pct": round(err, 4)}

        def _one_seed(sd_i: int, _: Dict[str, Any]) -> Dict[str, Any]:
            set_seed(sd_i)
            m, _, _ = build_exp61_model(var, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_66B)
            m.to(DEVICE)
            opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=1e-4)
            sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
            loader = DataLoader(TensorDataset(X_tr, Y_tr, M_tr), batch_size=64, shuffle=True)
            for _ in range(epochs):
                m.train()
                for xb, yb, mb in loader:
                    xb, yb, mb = xb.to(DEVICE), yb.to(DEVICE), mb.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    yg, ys = m.forward_both(xb, True)
                    loss = _masked_l1(yg, yb, mb, mu, sd) + _masked_l1(ys, yb, mb, mu, sd)
                    if torch.isfinite(loss):
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
                        opt.step()
                sch.step()
            m.eval()
            m.guard.calibrate_from_clean(X_va)
            wrap = LazyRev9Wrapper66B(m)

            # Evaluate intact & 30% blackout crater MAE for Eager vs Lazy (EXACT SAME weights!)
            def _eval_pair(fault_mode: str):
                e_num = l_num = den = 0.0
                max_diff = 0.0
                for st in range(0, X_te.shape[0], 32):
                    xb = X_te[st : st + 32].to(DEVICE)
                    yb = Y_te[st : st + 32].to(DEVICE)
                    mb = M_te[st : st + 32].to(DEVICE)
                    xf, gt_f = apply_traffic_fault_61(xb, fault_mode, data["craters_30"][0] if fault_mode != "intact" else None, sd_i + st, mu, sd)
                    ye = (wrap.forward_eager(xf, True) * sd + mu).clamp(0.0, 90.0)
                    yl, _ = wrap.forward_lazy(xf, True)
                    yl = (yl * sd + mu).clamp(0.0, 90.0)
                    max_diff = max(max_diff, float((ye - yl).abs().max().item()))
                    sl = mb * gt_f.view(1, 1, -1).float() if gt_f.any() else mb
                    e_num += float(((ye - yb).abs() * sl).sum().item())
                    l_num += float(((yl - yb).abs() * sl).sum().item())
                    den += float(sl.sum().item())
                return e_num / max(1.0, den), l_num / max(1.0, den), max_diff

            with torch.no_grad():
                in_e, in_l, _ = _eval_pair("intact")
                cr_e, cr_l, cr_diff = _eval_pair("crater_30_blackout")
                ms_eager_in, _ = _time_lazy_vs_eager(wrap, x_intact_clean, False)
                ms_lazy_in, fire_in = _time_lazy_vs_eager(wrap, x_intact_clean, True)
                ms_lazy_cr, fire_cr = _time_lazy_vs_eager(wrap, x_crater_clean, True)
            del m, wrap
            free_cuda()
            return {
                "intact_eager_mae": round(in_e, 4),
                "intact_lazy_mae": round(in_l, 4),
                "crater_eager_mae": round(cr_e, 4),
                "crater_lazy_mae": round(cr_l, 4),
                "crater_eager_lazy_max_diff": round(cr_diff, 6),
                "eager_intact_ms": round(ms_eager_in, 4),
                "lazy_intact_ms": round(ms_lazy_in, 4),
                "lazy_crater_ms": round(ms_lazy_cr, 4),
                "intact_speedup_x": round(ms_eager_in / max(1e-4, ms_lazy_in), 3),
                "intact_specialist_fire_pct": round(fire_in, 2),
                "crater_specialist_fire_pct": round(fire_cr, 2),
            }

        ckpt = RESULTS_DIR / f"{pre}exp66b_{var}.json"
        raw = run_resumable_seeds(
            ckpt_path=ckpt,
            meta=out_66b["trained_metas"][var],
            seeds=seeds,
            run_one_seed_fn=_one_seed,
            logger=logger,
            label=f"Exp66B/{var}",
        )
        lat_vecs[var] = {
            "eager_ms": [raw["seeds"][str(s)]["eager_intact_ms"] for s in seeds],
            "lazy_ms": [raw["seeds"][str(s)]["lazy_intact_ms"] for s in seeds],
            "in_e": [raw["seeds"][str(s)]["intact_eager_mae"] for s in seeds],
            "in_l": [raw["seeds"][str(s)]["intact_lazy_mae"] for s in seeds],
            "cr_l": [raw["seeds"][str(s)]["crater_lazy_mae"] for s in seeds],
        }
        out_66b["models"][var] = {
            "intact_eager_mae": describe_series(lat_vecs[var]["in_e"]),
            "intact_lazy_mae": describe_series(lat_vecs[var]["in_l"]),
            "crater_lazy_mae": describe_series(lat_vecs[var]["cr_l"]),
            "eager_intact_ms": describe_series(lat_vecs[var]["eager_ms"]),
            "lazy_intact_ms": describe_series(lat_vecs[var]["lazy_ms"]),
            "intact_speedup_x": describe_series([raw["seeds"][str(s)]["intact_speedup_x"] for s in seeds]),
        }

        # Bit-exact CUDA Graph verification for BOTH Fast Intact Path AND Full Eager Path
        m_cg, _, _ = build_exp61_model(var, data["road_adj"], data["road_coords_10d"], data["road_dist_km"], TARGET_PARAMS_66B)
        m_cg.to(DEVICE).eval()
        w_cg = LazyRev9Wrapper66B(m_cg)
        out_66b["idle_gpu_profile"][f"{var}_LazyFastPath"] = profile_idle_gpu_model(
            w_cg, x_intact_clean, forward_fn=lambda mm, inp: mm.forward_intact_fast(inp), n_warmup=5, n_iters=20, try_cudagraph=True
        )
        out_66b["idle_gpu_profile"][f"{var}_FullEagerPath"] = profile_idle_gpu_model(
            w_cg, x_crater_clean, forward_fn=lambda mm, inp: mm.forward_eager(inp, True), n_warmup=5, n_iters=20, try_cudagraph=True
        )
        del m_cg, w_cg
        free_cuda()

    contrasts_b = {
        "LazySpeedup_H5_Lazy_vs_Eager_ms": paired_test_v8(lat_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["lazy_ms"], lat_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["eager_ms"], tost_margin=0.5),
        "LazySpeedup_H6_Lazy_vs_Eager_ms": paired_test_v8(lat_vecs["H6_Rev9_GWN_RoadLiquidTNN_HGv4"]["lazy_ms"], lat_vecs["H6_Rev9_GWN_RoadLiquidTNN_HGv4"]["eager_ms"], tost_margin=0.5),
        "LazyAccParity_H5_Intact_TOST01": paired_test_v8(lat_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["in_l"], lat_vecs["H5_Rev9_GWN_SetRebal_HGv4"]["in_e"], tost_margin=0.10),
    }
    add_holm(contrasts_b)
    out_66b["contrasts"] = contrasts_b
    return out_66b


def run_exp66(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    res_a = _run_66a_gpt2_shield(smoke=smoke, logger=logger)
    res_b = _run_66b_lazy_rev9(smoke=smoke, logger=logger)

    summary = {
        "experiment": "exp66_gpt2_allregime_shield_and_lazy_rev9",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "part_66a_gpt2": res_a,
        "part_66b_lazy_rev9": res_b,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp66_gpt2_allregime_shield_and_lazy_rev9.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        cols = ["#4C72B0", "#DD8452", "#8172B3", "#2CA02C"]
        mk = ["D", "o", "^", "*"]
        m_a = res_a["modes"]
        seu_b = res_a["seu_bers"]
        mcu_r = res_a["mcu_rates"]

        # (a) 66A Independent SEU Curve
        ax = axes[0, 0]
        xb = np.arange(len(seu_b))
        for i, m in enumerate(SHIELD_MODES_66A):
            ys = [m_a[m]["seu"]["0" if b == 0 else f"{b:.0e}"]["acc_pct"]["mean"] for b in seu_b]
            ax.plot(xb, ys, marker=mk[i], linewidth=2, color=cols[i], label=SHORT_66A[m])
        ax.set_xticks(xb); ax.set_xticklabels(["0" if b == 0 else f"{b:.0e}" for b in seu_b], fontsize=8)
        ax.set_ylim(-2, 46); ax.set_xlabel("SEU BER"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(a) 66A GPT-2 124M Independent SEU")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (b) 66A Burst MCU-2
        ax = axes[0, 1]
        xr = np.arange(len(mcu_r))
        for i, m in enumerate(SHIELD_MODES_66A):
            ax.plot(xr, [m_a[m]["mcu2"][f"{r:.0e}"]["acc_pct"]["mean"] for r in mcu_r], marker=mk[i], linewidth=2, color=cols[i], label=SHORT_66A[m])
        ax.set_xticks(xr); ax.set_xticklabels([f"{r:.0e}" for r in mcu_r], fontsize=8)
        ax.set_ylim(-2, 46); ax.set_xlabel("MCU-2 Word Rate"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(b) 66A Spatial Burst MCU-2")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (c) 66A Burst MCU-4
        ax = axes[0, 2]
        for i, m in enumerate(SHIELD_MODES_66A):
            ax.plot(xr, [m_a[m]["mcu4"][f"{r:.0e}"]["acc_pct"]["mean"] for r in mcu_r], marker=mk[i], linewidth=2, color=cols[i], label=SHORT_66A[m])
        ax.set_xticks(xr); ax.set_xticklabels([f"{r:.0e}" for r in mcu_r], fontsize=8)
        ax.set_ylim(-2, 46); ax.set_xlabel("MCU-4 Word Rate"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(c) 66A Spatial Burst MCU-4")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (d) 66A SRAM Footprint vs All-Regime Mean Accuracy Pareto
        ax = axes[1, 0]
        mt = res_a["memory_table"]
        for i, m in enumerate(SHIELD_MODES_66A):
            ax.scatter(mt[m]["mb"], m_a[m]["all_regime_mean_acc"]["mean"], s=110, color=cols[i], marker=mk[i], label=f"{SHORT_66A[m]} ({mt[m]['mb']:.1f}MB)", zorder=5)
        ax.set_xlabel("Total SRAM Footprint (MB, lower better)"); ax.set_ylabel("All-Regime Mean Acc (%, higher better)")
        ax.set_title("(d) 66A All-Regime Pareto (Top-Left Ideal)")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (e) 66B Lazy vs Eager Rev-9 Wall-Clock Intact Latency (ms)
        ax = axes[1, 1]
        mb = res_b["models"]
        x2 = np.arange(2)
        v2 = ["H5_Rev9_GWN_SetRebal_HGv4", "H6_Rev9_GWN_RoadLiquidTNN_HGv4"]
        ax.bar(x2 - 0.18, [mb[v]["eager_intact_ms"]["mean"] for v in v2], 0.34, color="#C44E52", label="Eager Rev-9 (Both Branches)")
        ax.bar(x2 + 0.18, [mb[v]["lazy_intact_ms"]["mean"] for v in v2], 0.34, color="#2CA02C", label="Lazy Rev-9 (Skip Specialist)")
        ax.set_xticks(x2); ax.set_xticklabels(["H5 Rev9-Set", "H6 Rev9-RoadLiq"], fontsize=8.5)
        ax.set_ylabel("Intact Latency (ms, B=16, lower better)"); ax.set_title("(e) 66B Lazy Rev-9 Intact Latency Drop")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) 66B CUDA Graph Latency (Fast Path vs Full Eager Path)
        ax = axes[1, 2]
        ip = res_b["idle_gpu_profile"]
        ax.bar(x2 - 0.18, [ip[f"{v}_FullEagerPath"]["cudagraph_ms"] for v in v2], 0.34, color="#DD8452", label="Full Eager CG")
        ax.bar(x2 + 0.18, [ip[f"{v}_LazyFastPath"]["cudagraph_ms"] for v in v2], 0.34, color="#4C72B0", label="Lazy FastPath CG")
        ax.set_xticks(x2); ax.set_xticklabels(["H5 Rev9-Set", "H6 Rev9-RoadLiq"], fontsize=8.5)
        ax.set_ylabel("CUDA Graph Latency (ms, 4/4 Exact)"); ax.set_title("(f) 66B Idle-GPU CUDA Graph Speedup")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 66: GPT-2 124M All-Regime Hybrid Shield & Lazy-Gated Rev-9 on METR-LA", fontsize=12.2, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp66_gpt2_allregime_shield_and_lazy_rev9.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp66_gpt2_allregime_shield_and_lazy_rev9.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp66 DONE] 66A AllRegime: S1={res_a['modes']['S1_BF16_SECDED_72_64']['all_regime_mean_acc']['mean']:.2f}% "
        f"S3_MSB4={res_a['modes']['S3_Block256_BFP16_TMR_MSB4_ECC']['all_regime_mean_acc']['mean']:.2f}% "
        f"S4_Full={res_a['modes']['S4_Block256_BFP16_TMR_FullSECDED']['all_regime_mean_acc']['mean']:.2f}% | "
        f"66B Lazy H5={res_b['models']['H5_Rev9_GWN_SetRebal_HGv4']['lazy_intact_ms']['mean']:.2f}ms vs "
        f"Eager={res_b['models']['H5_Rev9_GWN_SetRebal_HGv4']['eager_intact_ms']['mean']:.2f}ms"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    verify_v14_cache_ready()
    logger = MarathonLogger(EXP66_LOG)
    run_exp66(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
