# -*- coding: utf-8 -*-
"""
Lightweight V8 title-only replot for Figure 78 from saved JSON:
  - Reads results/exp78_fictional_world_knowledge_transfer.json (read-only; zero LLM / torch load)
  - Preserves 100% of _plot_exp78 layout, colors, bars, error bars, and numeric annotations
  - Updates ONLY fig.suptitle to:
      "Exp 78: Zero-Prior Inference-Time Latent State Relay (Unseen Facts 31-60, Disjoint Target Vocab)"
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_JSON = REPO_ROOT / "results" / "exp78_fictional_world_knowledge_transfer.json"
FIG_PNG = REPO_ROOT / "figures" / "exp78_fictional_world_knowledge_transfer.png"
FIG_PDF = REPO_ROOT / "figures" / "exp78_fictional_world_knowledge_transfer.pdf"

CONDS_78 = [
    "T0_Base_Unmodified",
    "T1_NoDonor_SelfRescue",
    "T2_Shuffled_Donor",
    "T3_Linear_Procrustes_Bridge",
    "T4_TNN_ExactDelta_Bridge",
]


def main() -> None:
    res = json.loads(RESULTS_JSON.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    cols = ["#7F8C8D", "#95A5A6", "#C0392B", "#2980B9", "#1B9E77"]
    slabels = ["T0 Base", "T1 NoDon", "T2 Shuf", "T3 Proc", "T4 TNN"]
    x = np.arange(len(CONDS_78))

    r_keys = ["78A_SameFamily_Qwen05B", "78B1_CrossFamily_Llama1B", "78B2_CrossFamily_GPT2"]
    r_titles = ["78A Same-Family (Qwen->Qwen)", "78B1 Cross-Family (Qwen->Llama1B)", "78B2 Cross-Family (Qwen->GPT2)"]

    for col_i, (rk, rt) in enumerate(zip(r_keys, r_titles)):
        conds = res["recipients"][rk]["conditions"]
        # Row 0: Free-Gen Exact Match (%)
        ax = axes[0, col_i]
        mu = [conds[c]["freegen_pct"]["mean"] for c in CONDS_78]
        sd = [conds[c]["freegen_pct"]["sd"] for c in CONDS_78]
        ax.bar(x, mu, yerr=sd, capsize=3, color=cols, alpha=0.9)
        ax.axhline(
            res["donor_audit"]["eval_freegen_pct"],
            color="#2C3E50",
            ls="--",
            lw=1.0,
            label=f"Donor ({res['donor_audit']['eval_freegen_pct']:.0f}%)",
        )
        for i, v in enumerate(mu):
            ax.text(i, v + sd[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(slabels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Free-Gen Exact Match (%)")
        ax.set_ylim(0, 114)
        ax.set_title(f"{rt}\nFree-Generation (Unseen Facts 31-60)")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(axis="y", alpha=0.3)

        # Row 1: 4-Choice Sequence Log-Prob Acc (%)
        ax = axes[1, col_i]
        mu4 = [conds[c]["acc_4c_pct"]["mean"] for c in CONDS_78]
        sd4 = [conds[c]["acc_4c_pct"]["sd"] for c in CONDS_78]
        ax.bar(x, mu4, yerr=sd4, capsize=3, color=cols, alpha=0.9)
        ax.axhline(25.0, color="#7F8C8D", ls=":", lw=1.0, label="4-Way Chance (25%)")
        for i, v in enumerate(mu4):
            ax.text(i, v + sd4[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x)
        ax.set_xticklabels(slabels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("4-Choice Log-Prob Acc (%)")
        ax.set_ylim(0, 114)
        ax.set_title(f"{rt}\n4-Choice Log-Prob (Unseen Facts 31-60)")
        ax.legend(fontsize=7.5, loc="upper left")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Exp 78: Zero-Prior Inference-Time Latent State Relay (Unseen Facts 31-60, Disjoint Target Vocab)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PNG, dpi=180)
    fig.savefig(FIG_PDF)
    plt.close(fig)
    print(f"Replotted Figure 78: PNG={FIG_PNG.stat().st_size} bytes, PDF={FIG_PDF.stat().st_size} bytes")


if __name__ == "__main__":
    main()
