"""
Experiment 63 (Part XIV / TNN-XIV):
Real Pretrained LLM (`GPT-2 124M`) Physical SRAM Protection Audit:
  `BFP16-TMR` vs. `SECDED(72,64)` ECC & `BF16 Exponent-Parity` on WikiText-2 (n=8 fault seeds).

Strictly SINGLE-PROCESS (`max_workers=1`) for safe VRAM (~2.5 GB << 12.4 GB) with per-mode
atomic JSON checkpointing (`results/[smoke_]exp63_<mode>.json`) for full resumability!
"""
import argparse
import datetime
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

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
)
from src.tnn_v14.gpt2_bfp16_vs_ecc import (
    MCU_RATES_63,
    MEM_MODES_63,
    PPL_CAP,
    SEU_BERS_63,
    SHORT_63,
    GPT2BitFaultEngine,
    eval_gpt2_wikitext2,
    load_gpt2_and_wikitext2_offline,
)

EXP63_LOG = RESULTS_DIR / "exp63_gpt2_124m_bfp16_tmr_vs_ecc.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_exp63(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    max_chunks = 4 if smoke else 32
    seq_len = 128 if smoke else 256
    seu_bers = [0.0, 1e-4, 2e-3] if smoke else SEU_BERS_63
    mcu_rates = [1e-4, 2e-3] if smoke else MCU_RATES_63

    t0 = time.time()
    model, tokens, mem_table = load_gpt2_and_wikitext2_offline(DEVICE, max_chunks=max_chunks, seq_len=seq_len)
    engine = GPT2BitFaultEngine(model)
    logger.log(
        f"[Exp63] Loaded offline GPT-2 ({mem_table['n_params']:,} params, {mem_table['n_tensors']} tensors, "
        f"{mem_table['n_blocks_256']:,} blk256) | tokens={tuple(tokens.shape)} | prep={time.time()-t0:.1f}s"
    )

    mode_results: Dict[str, Any] = {}
    for mode in MEM_MODES_63:
        ckpt = RESULTS_DIR / f"{pre}exp63_{mode}.json"
        if ckpt.exists():
            saved = json.loads(ckpt.read_text(encoding="utf-8"))
            if len(saved.get("seeds", {})) >= len(seeds):
                mode_results[mode] = saved
                logger.log(f"[Exp63] Resumed completed mode={mode}")
                continue
        else:
            saved = {"mode": mode, "memory": mem_table[mode], "seeds": {}}

        t_m = time.time()
        # Evaluate deterministic BER=0.0 once for intact PPL/Acc baseline of this storage format
        engine.apply_corrupted_weights(mode, "seu", 0.0, 42, DEVICE)
        intact_res = eval_gpt2_wikitext2(model, tokens, DEVICE)

        for si, sd in enumerate(seeds):
            sk = str(sd)
            if sk in saved["seeds"]:
                continue
            s_out: Dict[str, Any] = {"seu": {}, "mcu2": {}, "mcu4": {}}
            for ber in seu_bers:
                bk = f"{ber:.0e}" if ber > 0 else "0"
                if ber == 0.0:
                    s_out["seu"][bk] = intact_res
                else:
                    engine.apply_corrupted_weights(mode, "seu", ber, sd * 101 + int(round(ber * 1e7)), DEVICE)
                    s_out["seu"][bk] = eval_gpt2_wikitext2(model, tokens, DEVICE)
            for haz in ("mcu2", "mcu4"):
                h_off = 5003 if haz == "mcu2" else 9007
                for r in mcu_rates:
                    rk = f"{r:.0e}"
                    engine.apply_corrupted_weights(mode, haz, r, sd * 101 + h_off + int(round(r * 1e7)), DEVICE)
                    s_out[haz][rk] = eval_gpt2_wikitext2(model, tokens, DEVICE)
            saved["seeds"][sk] = s_out
            atomic_write_json(ckpt, saved)
            logger.log(
                f"[Exp63] mode={mode} seed={sd} ({si+1}/{len(seeds)}) intact_ppl={intact_res['ppl']:.2f} "
                f"seu2e-3_acc={s_out['seu']['2e-03']['acc_pct']:.2f}% mcu4_2e-3_acc={s_out['mcu4']['2e-03']['acc_pct']:.2f}%"
            )
        mode_results[mode] = saved
        logger.log(f"[Exp63] Mode {mode} completed in {time.time()-t_m:.1f}s")

    # Release GPT-2 GPU memory cleanly
    del engine, model
    free_cuda()

    # Aggregate statistics across all fault seeds
    agg: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[float]]] = {}
    for mode in MEM_MODES_63:
        sd_map = mode_results[mode]["seeds"]
        agg[mode] = {"memory": mem_table[mode], "seu": {}, "mcu2": {}, "mcu4": {}}
        vecs[mode] = {}

        for ber in seu_bers:
            bk = f"{ber:.0e}" if ber > 0 else "0"
            ppls = [sd_map[str(s)]["seu"][bk]["ppl"] for s in seeds]
            accs = [sd_map[str(s)]["seu"][bk]["acc_pct"] for s in seeds]
            cats = [sd_map[str(s)]["seu"][bk]["catastrophic"] for s in seeds]
            agg[mode]["seu"][bk] = {"ppl": describe_series(ppls), "acc_pct": describe_series(accs), "catastrophic_rate": round(float(np.mean(cats)), 4)}
            vecs[mode][f"seu_{bk}_acc"] = accs
            vecs[mode][f"seu_{bk}_logppl"] = [math.log10(max(1.0, p)) for p in ppls]

        for haz in ("mcu2", "mcu4"):
            mean_acc_seed = []
            for r in mcu_rates:
                rk = f"{r:.0e}"
                ppls = [sd_map[str(s)][haz][rk]["ppl"] for s in seeds]
                accs = [sd_map[str(s)][haz][rk]["acc_pct"] for s in seeds]
                cats = [sd_map[str(s)][haz][rk]["catastrophic"] for s in seeds]
                agg[mode][haz][rk] = {"ppl": describe_series(ppls), "acc_pct": describe_series(accs), "catastrophic_rate": round(float(np.mean(cats)), 4)}
                vecs[mode][f"{haz}_{rk}_acc"] = accs
                vecs[mode][f"{haz}_{rk}_logppl"] = [math.log10(max(1.0, p)) for p in ppls]
            for s in seeds:
                mean_acc_seed.append(float(np.mean([sd_map[str(s)][haz][f"{r:.0e}"]["acc_pct"] for r in mcu_rates])))
            agg[mode][f"{haz}_mean_acc"] = describe_series(mean_acc_seed)
            vecs[mode][f"{haz}_mean_acc"] = mean_acc_seed

        # Mean non-zero SEU accuracy
        nz_bers = [b for b in seu_bers if b > 0]
        seu_mean_s = [float(np.mean([sd_map[str(s)]["seu"][f"{b:.0e}"]["acc_pct"] for b in nz_bers])) for s in seeds]
        agg[mode]["seu_mean_acc"] = describe_series(seu_mean_s)
        vecs[mode]["seu_mean_acc"] = seu_mean_s

    intact_fp32_ppl = agg["M1_FP32_Unprotected"]["seu"]["0"]["ppl"]["mean"]
    intact_b256_ppl = agg["M6_Block256_BFP16_TMR"]["seu"]["0"]["ppl"]["mean"]
    intact_b256_delta_ppl = round(intact_b256_ppl - intact_fp32_ppl, 4)

    contrasts = {
        "SEU_1e4_Acc_M6B256_vs_M4SECDED": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["seu_1e-04_acc"], vecs["M4_BF16_SECDED_72_64"]["seu_1e-04_acc"], tost_margin=1.0),
        "SEU_2e3_Acc_M6B256_vs_M4SECDED": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["seu_2e-03_acc"], vecs["M4_BF16_SECDED_72_64"]["seu_2e-03_acc"], tost_margin=1.0),
        "SEU_MeanAcc_M6B256_vs_M3ExpPar": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["seu_mean_acc"], vecs["M3_BF16_ExpParity_ZeroClamp"]["seu_mean_acc"], tost_margin=1.0),
        "MCU2_MeanAcc_M6B256_vs_M3ExpPar": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["mcu2_mean_acc"], vecs["M3_BF16_ExpParity_ZeroClamp"]["mcu2_mean_acc"], tost_margin=1.0),
        "MCU2_MeanAcc_M6B256_vs_M4SECDED": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["mcu2_mean_acc"], vecs["M4_BF16_SECDED_72_64"]["mcu2_mean_acc"], tost_margin=1.0),
        "MCU4_MeanAcc_M6B256_vs_M4SECDED": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["mcu4_mean_acc"], vecs["M4_BF16_SECDED_72_64"]["mcu4_mean_acc"], tost_margin=1.0),
        "MCU4_MeanAcc_M6B256_vs_M3ExpPar": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["mcu4_mean_acc"], vecs["M3_BF16_ExpParity_ZeroClamp"]["mcu4_mean_acc"], tost_margin=1.0),
        "MCU4_MeanAcc_M6B256_vs_M5Tensor": paired_test_v8(vecs["M6_Block256_BFP16_TMR"]["mcu4_mean_acc"], vecs["M5_PerTensor_BFP16_TMR"]["mcu4_mean_acc"], tost_margin=1.0),
    }
    add_holm(contrasts)

    summary = {
        "experiment": "exp63_gpt2_124m_bfp16_tmr_vs_ecc",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "memory_table": mem_table,
        "intact_fp32_ppl": intact_fp32_ppl,
        "intact_b256_ppl": intact_b256_ppl,
        "intact_b256_delta_ppl": intact_b256_delta_ppl,
        "modes": agg,
        "contrasts": contrasts,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp63_gpt2_124m_bfp16_tmr_vs_ecc.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        cols = ["#7F7F7F", "#C44E52", "#DD8452", "#4C72B0", "#8172B3", "#2CA02C"]
        mk = ["s", "v", "^", "D", "o", "*"]

        # (a) Independent SEU: Next-Token Accuracy vs BER
        ax = axes[0, 0]
        x_b = np.arange(len(seu_bers))
        for i, m in enumerate(MEM_MODES_63):
            ys = [agg[m]["seu"]["0" if b == 0 else f"{b:.0e}"]["acc_pct"]["mean"] for b in seu_bers]
            ax.plot(x_b, ys, marker=mk[i], linewidth=2, color=cols[i], label=SHORT_63[m])
        ax.set_xticks(x_b); ax.set_xticklabels(["0" if b == 0 else f"{b:.0e}" for b in seu_bers], fontsize=8)
        ax.set_ylim(-2, 48); ax.set_xlabel("Single-Bit SEU BER"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(a) GPT-2 124M Independent SEU Accuracy")
        ax.legend(fontsize=7.0); ax.grid(alpha=0.3)

        # (b) Spatial Burst MCU-2: Next-Token Accuracy vs Word Upset Rate
        ax = axes[0, 1]
        x_r = np.arange(len(mcu_rates))
        for i, m in enumerate(MEM_MODES_63):
            ys = [agg[m]["mcu2"][f"{r:.0e}"]["acc_pct"]["mean"] for r in mcu_rates]
            ax.plot(x_r, ys, marker=mk[i], linewidth=2, color=cols[i], label=SHORT_63[m])
        ax.set_xticks(x_r); ax.set_xticklabels([f"{r:.0e}" for r in mcu_rates], fontsize=8)
        ax.set_ylim(-2, 48); ax.set_xlabel("64-bit Word Upset Rate"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(b) Spatial Burst MCU-2 (2 Adjacent Bits)")
        ax.legend(fontsize=7.0); ax.grid(alpha=0.3)

        # (c) Spatial Burst MCU-4: Next-Token Accuracy vs Word Upset Rate
        ax = axes[0, 2]
        for i, m in enumerate(MEM_MODES_63):
            ys = [agg[m]["mcu4"][f"{r:.0e}"]["acc_pct"]["mean"] for r in mcu_rates]
            ax.plot(x_r, ys, marker=mk[i], linewidth=2, color=cols[i], label=SHORT_63[m])
        ax.set_xticks(x_r); ax.set_xticklabels([f"{r:.0e}" for r in mcu_rates], fontsize=8)
        ax.set_ylim(-2, 48); ax.set_xlabel("64-bit Word Upset Rate"); ax.set_ylabel("Next-Token Acc (%)")
        ax.set_title("(c) Spatial Burst MCU-4 (4 Adjacent Bits)")
        ax.legend(fontsize=7.0); ax.grid(alpha=0.3)

        # (d) Log10 PPL under MCU-4 (lower better; 6.0 = catastrophic NaN/Inf)
        ax = axes[1, 0]
        for i, m in enumerate(MEM_MODES_63):
            ys = [math.log10(max(1.0, agg[m]["mcu4"][f"{r:.0e}"]["ppl"]["mean"])) for r in mcu_rates]
            ax.plot(x_r, ys, marker=mk[i], linewidth=2, color=cols[i], label=SHORT_63[m])
        ax.set_xticks(x_r); ax.set_xticklabels([f"{r:.0e}" for r in mcu_rates], fontsize=8)
        ax.set_xlabel("64-bit Word Upset Rate"); ax.set_ylabel("log10(WikiText-2 PPL) (lower better)")
        ax.set_title("(d) MCU-4 Perplexity Survival (6.0 = Catastrophic)")
        ax.legend(fontsize=7.0); ax.grid(alpha=0.3)

        # (e) Total Memory Footprint (MB) vs MCU-4 Mean Accuracy Pareto
        ax = axes[1, 1]
        for i, m in enumerate(MEM_MODES_63):
            ax.scatter(mem_table[m]["mb"], agg[m]["mcu4_mean_acc"]["mean"], s=95, color=cols[i], marker=mk[i], label=SHORT_63[m], zorder=5)
        ax.set_xlabel("Total Model SRAM Footprint (MB, lower better)")
        ax.set_ylabel("MCU-4 Mean Next-Token Acc (%, higher better)")
        ax.set_title("(e) SRAM Footprint vs Burst Survival (Top-Left Ideal)")
        ax.legend(fontsize=7.2); ax.grid(alpha=0.3)

        # (f) Catastrophic NaN/Explosion Rate at MCU-4 2e-3 & SEU 2e-3
        ax = axes[1, 2]
        x6 = np.arange(6)
        ax.bar(x6 - 0.18, [agg[m]["seu"]["2e-03"]["catastrophic_rate"] * 100.0 for m in MEM_MODES_63], 0.35, color="#DD8452", label="SEU 2e-3")
        ax.bar(x6 + 0.18, [agg[m]["mcu4"]["2e-03"]["catastrophic_rate"] * 100.0 for m in MEM_MODES_63], 0.35, color="#C44E52", label="MCU-4 2e-3")
        ax.set_xticks(x6); ax.set_xticklabels([SHORT_63[m] for m in MEM_MODES_63], rotation=22, ha="right", fontsize=7.8)
        ax.set_ylim(0, 112); ax.set_ylabel("Catastrophic NaN/Inf Rate (%)")
        ax.set_title("(f) Catastrophic Explosion Rate (0% = Bounded)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 63: GPT-2 124M Physical Memory Protection — BFP16-TMR vs Hsiao SECDED(72,64) & ExpParity (n={len(seeds)})", fontsize=11.8, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp63_gpt2_124m_bfp16_tmr_vs_ecc.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp63_gpt2_124m_bfp16_tmr_vs_ecc.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp63 DONE] Intact PPL FP32={intact_fp32_ppl:.3f} B256={intact_b256_ppl:.3f} (delta={intact_b256_delta_ppl:+.4f}) | "
        f"MCU4 MeanAcc: M3={agg['M3_BF16_ExpParity_ZeroClamp']['mcu4_mean_acc']['mean']:.2f}% "
        f"M4_SECDED={agg['M4_BF16_SECDED_72_64']['mcu4_mean_acc']['mean']:.2f}% "
        f"M6_B256={agg['M6_Block256_BFP16_TMR']['mcu4_mean_acc']['mean']:.2f}%"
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
    logger = MarathonLogger(EXP63_LOG)
    run_exp63(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
