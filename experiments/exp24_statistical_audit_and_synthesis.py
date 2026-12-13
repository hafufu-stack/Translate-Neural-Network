"""
Exp 24 (TNN-IV Version 2): Cross-experiment 10-seed statistical audit, 2x2 lesion decomposition,
5-point LR bracketing summary, synthesis figure, and REPORT_v4.md generator.

Loads:
  - results/exp21_geometry_delay_disentangle.json
  - results/exp22_tuned_baselines_capacity.json
  - results/exp23_exo_liquid_hybrids.json
  - results/exp23_{s1,s2,s3}_{model}.json

Produces:
  - results/exp24_statistical_audit.json
  - figures/exp24_tnn_v4_statistical_synthesis.png  (2x3 layout, adjustText)
  - papers/REPORT_v4.md                             (exact JSON numbers, outcome-neutral prose)

Usage:
  python experiments/exp24_statistical_audit_and_synthesis.py
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from adjustText import adjust_text

from src.tnn_v4.stats_v4 import add_holm, describe_10seed, paired_test_10seed

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
PAPERS = PROJECT_ROOT / "papers"

EXP23_MODELS = [
    "Pure_Static_GRU",
    "Pure_Static_GRU_Dropout",
    "Dual_Gated_GRU_Control",
    "Pure_TNN_IV",
    "Hybrid_TX_Always",
    "Hybrid_Rev9_Surprise",
]

EXP23_SHORT = {
    "Pure_Static_GRU": "GRU",
    "Pure_Static_GRU_Dropout": "GRU-DO",
    "Dual_Gated_GRU_Control": "Dual-GRU",
    "Pure_TNN_IV": "TNN-IV",
    "Hybrid_TX_Always": "TX",
    "Hybrid_Rev9_Surprise": "Rev9",
}

EXP23_COLS = {
    "GRU": "#7F8C8D",
    "GRU-DO": "#95A5A6",
    "Dual-GRU": "#2980B9",
    "TNN-IV": "#8E44AD",
    "TX": "#27AE60",
    "Rev9": "#C0392B",
}

EXP23_EXT_PAIRS = [
    ("Hybrid_Rev9_Surprise", "Pure_Static_GRU"),
    ("Hybrid_Rev9_Surprise", "Pure_Static_GRU_Dropout"),
    ("Hybrid_Rev9_Surprise", "Dual_Gated_GRU_Control"),
    ("Hybrid_Rev9_Surprise", "Pure_TNN_IV"),
    ("Hybrid_Rev9_Surprise", "Hybrid_TX_Always"),
    ("Hybrid_TX_Always", "Dual_Gated_GRU_Control"),
    ("Hybrid_TX_Always", "Pure_Static_GRU"),
    ("Hybrid_TX_Always", "Pure_Static_GRU_Dropout"),
    ("Hybrid_TX_Always", "Pure_TNN_IV"),
    ("Pure_TNN_IV", "Pure_Static_GRU"),
    ("Pure_TNN_IV", "Pure_Static_GRU_Dropout"),
    ("Pure_TNN_IV", "Dual_Gated_GRU_Control"),
    ("Pure_Static_GRU_Dropout", "Pure_Static_GRU"),
]

HAS_TNN = ["Pure_TNN_IV", "Hybrid_TX_Always", "Hybrid_Rev9_Surprise"]
LR_KEYS_5 = ("3e-04", "1e-03", "3e-03", "1e-02", "3e-02")


def _load(name: str) -> Dict:
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required result file: {p}")
    return json.loads(p.read_text(encoding="utf-8"))


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _fmt_ci(ci) -> str:
    if not ci:
        return "[0.00, 0.00]"
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def _fmt_sweep(sw: Dict[str, float]) -> str:
    parts = []
    for k in LR_KEYS_5:
        if k in sw:
            parts.append(f"{k}:{sw[k]:.2f}")
    return ", ".join(parts)


def _fmt_macs(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.3f}M"
    return f"{val / 1e3:.1f}K"


def _sig_stars(p_holm: float) -> str:
    if p_holm < 0.01:
        return "**"
    if p_holm < 0.05:
        return "*"
    return ""


def _disp_m22(m: str) -> str:
    return m.replace("_IsoMAC", "_12Loop")


def compute_audit() -> Dict:
    d21 = _load("exp21_geometry_delay_disentangle.json")
    d22 = _load("exp22_tuned_baselines_capacity.json")
    d23 = _load("exp23_exo_liquid_hybrids.json")

    raw23 = {}
    for suite in ("s1", "s2", "s3"):
        for m in EXP23_MODELS:
            raw23[(suite, m)] = _load(f"exp23_{suite}_{m}.json")

    exp23_ext = {}
    mask_fam = {}
    motion_fam = {}
    motion_unmasked_fam = {}
    total_reconf_fam = {}
    cells_2x2 = {}

    for suite in ("s1", "s2", "s3"):
        cfg = d23["suites"][suite]
        mets = (
            ["overall", "shock", "post", "lag8", "les30_on", "les50_on"]
            if cfg["kind"] == "stream"
            else ["acc_standard", "acc_stretched", "les30_on"]
        )
        per_seed = {
            m: {k: [r[k] for r in raw23[(suite, m)]["seeds"]] for k in mets}
            for m in EXP23_MODELS
        }
        ext_tests = {}
        for k in mets:
            comp = {}
            for a, b in EXP23_EXT_PAIRS:
                comp[f"{a}__vs__{b}"] = paired_test_10seed(per_seed[a][k], per_seed[b][k])
            add_holm(comp)
            ext_tests[k] = comp
        exp23_ext[suite] = {
            "kind": cfg["kind"],
            "target": cfg["target"],
            "metrics": mets,
            "desc": cfg["desc"],
            "tests_primary9": cfg["tests"],
            "tests_exploratory13": ext_tests,
            "params": cfg["params"],
            "macs": cfg["macs"],
            "lr": cfg["lr"],
            "sweep": cfg["sweep"],
            "sub_share": cfg["sub_share"],
            "latency_eager": cfg["latency_eager"],
            "latency_graph": cfg["latency_graph"],
            "wake_mean": {m: raw23[(suite, m)].get("wake_mean") for m in EXP23_MODELS},
        }
        fracs = (30, 50) if cfg["kind"] == "stream" else (30,)
        for m in HAS_TNN:
            sds = raw23[(suite, m)]["seeds"]
            for frac in fracs:
                key = f"{suite}__{m}__les{frac}"
                m00 = [r[f"les{frac}_M0_P0"] for r in sds]
                m10 = [r[f"les{frac}_M1_P0"] for r in sds]
                m01 = [r[f"les{frac}_M0_P1"] for r in sds]
                m11 = [r[f"les{frac}_M1_P1"] for r in sds]
                cells_2x2[key] = {
                    "M0_P0": describe_10seed(m00),
                    "M1_P0": describe_10seed(m10),
                    "M0_P1": describe_10seed(m01),
                    "M1_P1": describe_10seed(m11),
                }
                mask_fam[key] = paired_test_10seed(m10, m00)
                motion_fam[key] = paired_test_10seed(m11, m10)
                motion_unmasked_fam[key] = paired_test_10seed(m01, m00)
                total_reconf_fam[key] = paired_test_10seed(m11, m00)

    add_holm(mask_fam)
    add_holm(motion_fam)
    add_holm(motion_unmasked_fam)
    add_holm(total_reconf_fam)

    # Count how many of 40 pairs peaked inside grid vs upper edge 3e-2
    lr_counts = {"3e-04": 0, "1e-03": 0, "3e-03": 0, "1e-02": 0, "3e-02": 0}
    for c in d21["conditions"]:
        lr_counts[f"{d21['lr_A'][c]:.0e}"] += 1
        lr_counts[f"{d21['lr_B'][c]:.0e}"] += 1
    for m in d22["models"]:
        lr_counts[f"{d22['lr_kv'][m]:.0e}"] += 1
        lr_counts[f"{d22['lr_dg'][m]:.0e}"] += 1
    for su in ("s1", "s2", "s3"):
        for m in EXP23_MODELS:
            lr_counts[f"{exp23_ext[su]['lr'][m]:.0e}"] += 1

    audit = {
        "seeds": d21["seeds"],
        "lr_grid": [3e-4, 1e-3, 3e-3, 1e-2, 3e-2],
        "lr_selection_counts": lr_counts,
        "exp21_composite_top": d21["best_tnn_v4_mode"],
        "exp22_23_tnn_mode": "C6_DynamicPos_MyelinatedDelay",
        "exp21": d21,
        "exp22": d22,
        "exp23_primary": d23,
        "exp23_ext": exp23_ext,
        "decomp_2x2": {
            "cells": cells_2x2,
            "mask_effect": mask_fam,
            "motion_given_mask": motion_fam,
            "motion_unmasked": motion_unmasked_fam,
            "total_on_minus_off": total_reconf_fam,
        },
    }
    (RESULTS / "exp24_statistical_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    return audit


def make_figure(audit: Dict) -> None:
    d21 = audit["exp21"]
    d22 = audit["exp22"]
    s1 = audit["exp23_ext"]["s1"]
    s2 = audit["exp23_ext"]["s2"]
    s3 = audit["exp23_ext"]["s3"]
    mask_fam = audit["decomp_2x2"]["mask_effect"]
    mot_fam = audit["decomp_2x2"]["motion_given_mask"]

    fig = plt.figure(figsize=(19, 10.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.44, wspace=0.38)

    # ------------------------------------------------------------------
    # Panel [0,0]: Horizontal Cohen's d_z across 11 primary tests
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 0])
    dz_items = [
        ("E21A lag9: C6-C5", d21["tests_A"]["lag9"]["C6_DynamicPos_MyelinatedDelay__vs__C5_StaticPos_MyelinatedDelay"]),
        ("E21A ovr: C5-C2", d21["tests_A"]["overall"]["C5_StaticPos_MyelinatedDelay__vs__C2_StaticPos_CoupledDelay"]),
        ("E21B std: C5-C1", d21["tests_B"]["acc_standard"]["C5_StaticPos_MyelinatedDelay__vs__C1_ContentAttn_NoDelay"]),
        ("E21B std: C6-C5", d21["tests_B"]["acc_standard"]["C6_DynamicPos_MyelinatedDelay__vs__C5_StaticPos_MyelinatedDelay"]),
        ("E22A M256: B5-B1", d22["kv_tests"]["256"]["retrieval_acc"]["B5_Best_TNN_IV__vs__B1_Tuned_ResMLP"]),
        ("E22B str: B5-B2", d22["dg_tests"]["acc_stretched"]["B5_Best_TNN_IV__vs__B2_Tuned_Static_GRU"]),
        ("E23s1 ovr: TX-GRU", s1["tests_primary9"]["overall"]["Hybrid_TX_Always__vs__Pure_Static_GRU"]),
        ("E23s1 ovr: TX-Dual", s1["tests_primary9"]["overall"]["Hybrid_TX_Always__vs__Dual_Gated_GRU_Control"]),
        ("E23s1 l30: TNN-GRU", s1["tests_primary9"]["les30_on"]["Pure_TNN_IV__vs__Pure_Static_GRU"]),
        ("E23s3 ovr: TX-GRU", s3["tests_primary9"]["overall"]["Hybrid_TX_Always__vs__Pure_Static_GRU"]),
        ("E23s3 l30: TNN-GRU", s3["tests_primary9"]["les30_on"]["Pure_TNN_IV__vs__Pure_Static_GRU"]),
    ]
    labels = [x[0] for x in dz_items]
    dz_vals = [float(np.clip(x[1]["cohen_dz"], -12.0, 12.0)) for x in dz_items]
    raw_dz = [x[1]["cohen_dz"] for x in dz_items]
    p_holms = [x[1]["p_holm"] for x in dz_items]
    wins = [x[1]["wins_a"] for x in dz_items]
    colors = ["#27AE60" if (v >= 0 and p < 0.05) else ("#C0392B" if (v < 0 and p < 0.05) else "#95A5A6")
              for v, p in zip(dz_vals, p_holms)]
    ys = np.arange(len(labels))
    ax.barh(ys, dz_vals, color=colors, edgecolor="k", height=0.68)
    ax.axvline(0.0, color="k", lw=1.0)
    ax.set_xlim(-21.0, 12.0)
    for i, (v, rv, p, w) in enumerate(zip(dz_vals, raw_dz, p_holms, wins)):
        star = _sig_stars(p)
        txt = f"{rv:+.2f} ({w}/10){star}"
        if v >= 0:
            ax.text(v + 0.3, i, txt, va="center", ha="left", fontsize=7.4)
        else:
            ax.text(v - 0.3, i, txt, va="center", ha="right", fontsize=7.4)
    ax.set_yticks(ys)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("Paired Cohen's d_z (clipped at +/-12 for display)")
    ax.set_title("(a) Cross-experiment effect sizes (* p_holm<0.05, ** <0.01)")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel [0,1]: Forest plot of C6 - C5 (3D motion vs static coords) + TOST
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 1])
    c6_c5_key = "C6_DynamicPos_MyelinatedDelay__vs__C5_StaticPos_MyelinatedDelay"
    f_items = [
        ("Task A: overall", d21["tests_A"]["overall"][c6_c5_key]),
        ("Task A: lag 2", d21["tests_A"]["lag2"][c6_c5_key]),
        ("Task A: lag 5", d21["tests_A"]["lag5"][c6_c5_key]),
        ("Task A: lag 9", d21["tests_A"]["lag9"][c6_c5_key]),
        ("Task B: standard", d21["tests_B"]["acc_standard"][c6_c5_key]),
        ("Task B: stretched", d21["tests_B"]["acc_stretched"][c6_c5_key]),
    ]
    ax.axvspan(-1.0, 1.0, color="#F9E79F", alpha=0.65, label="TOST +/-1.0 pt")
    ax.axvline(0.0, color="k", ls="--", lw=1.0)
    fy = np.arange(len(f_items))
    all_lo, all_hi = [], []
    for i, (lab, r) in enumerate(f_items):
        mu = r["mean_diff"]
        lo, hi = r["ci95"] if r["ci95"] else (mu, mu)
        all_lo.append(lo)
        all_hi.append(hi)
        col = "#27AE60" if (r["p_holm"] < 0.05 and mu > 0) else ("#C0392B" if (r["p_holm"] < 0.05 and mu < 0) else "#34495E")
        ax.errorbar(mu, i, xerr=[[mu - lo], [hi - mu]], fmt="o", color=col,
                    ecolor=col, elinewidth=2.0, capsize=4, markersize=6)
    x_lo = min(min(all_lo) - 5.0, -15.0)
    x_hi = max(max(all_hi) + 32.0, 38.0)
    ax.set_xlim(x_lo, x_hi)
    for i, (lab, r) in enumerate(f_items):
        hi = r["ci95"][1] if r["ci95"] else r["mean_diff"]
        ax.text(hi + 1.5, i, f"{r['mean_diff']:+.1f}pt pH={r['p_holm']:.3f}\npTOST={r['p_tost']:.2f}",
                va="center", ha="left", fontsize=7.2)
    ax.set_yticks(fy)
    ax.set_yticklabels([x[0] for x in f_items], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("Paired difference C6 - C5 (pt, 95% CI)")
    ax.set_title("(b) Runtime 3D motion vs static coords (Exp 21, 5-LR)")
    ax.legend(loc="lower left", fontsize=8)
    ax.grid(axis="x", ls="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel [0,2]: Deployable latency vs robustness (Exp 23 s1, 8K)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, 2])
    pts = []
    les_vals = []
    for m in EXP23_MODELS:
        sh = EXP23_SHORT[m]
        g_ms = s1["latency_graph"][m]
        e_ms = s1["latency_eager"][m]
        lat = g_ms if g_ms is not None else e_ms
        mode_tag = "G" if g_ms is not None else "E"
        les30 = s1["desc"][m]["les30_on"]["mean"]
        ovr = s1["desc"][m]["overall"]["mean"]
        les_vals.append(les30)
        ax.scatter(lat, les30, s=max(70, (ovr - 35.0) * 6.5), color=EXP23_COLS[sh],
                   edgecolors="k", linewidth=1.0, zorder=3)
        pts.append(ax.text(lat, les30, f"{sh}\novr {ovr:.1f}%\n{lat:.2f}ms ({mode_tag})", fontsize=7.5))
    ax.set_xscale("log")
    ax.set_xlim(0.14, 650.0)
    ax.set_ylim(min(les_vals) - 4.0, max(les_vals) + 6.0)
    adjust_text(pts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
                expand=(1.35, 1.45), force_text=(0.8, 1.0))
    ax.set_xlabel("Deployable idle-GPU latency ms/batch (log; G=Graph, E=Eager)")
    ax.set_ylabel("Accuracy under 30% destruction (%)")
    ax.set_title("(c) Deployable latency vs robustness (Exp 23 s1, 8K)")
    ax.grid(ls="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel [1,0]: Budget scaling 8K (s1) -> 24K (s3) across all 6 models
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(EXP23_MODELS))
    w = 0.19
    series = [
        ("8K overall", [s1["desc"][m]["overall"]["mean"] for m in EXP23_MODELS],
         [s1["desc"][m]["overall"]["sd"] for m in EXP23_MODELS], "#5DADE2", ""),
        ("24K overall", [s3["desc"][m]["overall"]["mean"] for m in EXP23_MODELS],
         [s3["desc"][m]["overall"]["sd"] for m in EXP23_MODELS], "#1F618D", ""),
        ("8K les30", [s1["desc"][m]["les30_on"]["mean"] for m in EXP23_MODELS],
         [s1["desc"][m]["les30_on"]["sd"] for m in EXP23_MODELS], "#F5B041", "//"),
        ("24K les30", [s3["desc"][m]["les30_on"]["mean"] for m in EXP23_MODELS],
         [s3["desc"][m]["les30_on"]["sd"] for m in EXP23_MODELS], "#B9770E", "//"),
    ]
    y_top = 80.0
    for j, (lab, mu, sd, col, ht) in enumerate(series):
        y_top = max(y_top, max(a + b for a, b in zip(mu, sd)))
        ax.bar(xs + (j - 1.5) * w, mu, w, yerr=sd, capsize=2, edgecolor="k",
               linewidth=0.7, color=col, hatch=ht, label=lab)
    ax.set_xticks(xs)
    ax.set_xticklabels([EXP23_SHORT[m] for m in EXP23_MODELS], fontsize=8.5)
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(25.0, min(105.0, y_top + 13.0))
    ax.set_title("(d) Parameter scaling: 8.0K (s1) vs 24.0K (s3)")
    ax.legend(fontsize=7.5, ncol=2, loc="upper left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel [1,1]: 2x2 Lesion Decomposition (Mask vs Pure 3D Motion|Mask)
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 1])
    regimes = [
        ("s1 30%", "s1", 30),
        ("s1 50%", "s1", 50),
        ("s2 30%", "s2", 30),
        ("s3 30%", "s3", 30),
        ("s3 50%", "s3", 50),
    ]
    rx = np.arange(len(regimes))
    rw = 0.19
    bars_cfg = [
        ("TNN Mask (M1P0-M0P0)", "Pure_TNN_IV", mask_fam, "#BB8FCE", "//"),
        ("TNN 3D Mot|Mask (M1P1-M1P0)", "Pure_TNN_IV", mot_fam, "#6C3483", ""),
        ("TX Mask (M1P0-M0P0)", "Hybrid_TX_Always", mask_fam, "#82E0AA", "//"),
        ("TX 3D Mot|Mask (M1P1-M1P0)", "Hybrid_TX_Always", mot_fam, "#1E8449", ""),
    ]
    ymax_e, ymin_e = 10.0, -2.0
    for j, (lab, mname, fam, col, ht) in enumerate(bars_cfg):
        mus, elos, ehis, phs = [], [], [], []
        for _, su, fr in regimes:
            r = fam[f"{su}__{mname}__les{fr}"]
            mu = r["mean_diff"]
            lo, hi = r["ci95"] if r["ci95"] else (mu, mu)
            mus.append(mu)
            elos.append(max(0.0, mu - lo))
            ehis.append(max(0.0, hi - mu))
            phs.append(r["p_holm"])
            ymax_e = max(ymax_e, hi)
            ymin_e = min(ymin_e, lo)
        xpos = rx + (j - 1.5) * rw
        ax.bar(xpos, mus, rw, yerr=[elos, ehis], capsize=2, color=col,
               edgecolor="k", linewidth=0.7, hatch=ht, label=lab)
        for xp, mu, eh, ph in zip(xpos, mus, ehis, phs):
            st = _sig_stars(ph)
            if st:
                ax.text(xp, mu + eh + 0.35, st, ha="center", va="bottom", fontsize=7.8, fontweight="bold")
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_ylim(ymin_e - 1.5, ymax_e + 4.8)
    ax.set_xticks(rx)
    ax.set_xticklabels([r[0] for r in regimes], fontsize=8.5)
    ax.set_ylabel("Paired gain (pt, 95% CI)")
    ax.set_title("(e) 2x2 lesion split: affinity mask vs runtime 3D motion")
    ax.legend(fontsize=6.8, ncol=1, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # ------------------------------------------------------------------
    # Panel [1,2]: 10-seed win-count heatmap across Exp 23 exploratory 13-pair family
    # ------------------------------------------------------------------
    ax = fig.add_subplot(gs[1, 2])
    hm_pairs = [
        ("TX vs GRU", "Hybrid_TX_Always__vs__Pure_Static_GRU"),
        ("TX vs Dual", "Hybrid_TX_Always__vs__Dual_Gated_GRU_Control"),
        ("TX vs GRU-DO", "Hybrid_TX_Always__vs__Pure_Static_GRU_Dropout"),
        ("TX vs TNN", "Hybrid_TX_Always__vs__Pure_TNN_IV"),
        ("TNN vs GRU", "Pure_TNN_IV__vs__Pure_Static_GRU"),
        ("TNN vs GRU-DO", "Pure_TNN_IV__vs__Pure_Static_GRU_Dropout"),
        ("Rev9 vs GRU", "Hybrid_Rev9_Surprise__vs__Pure_Static_GRU"),
        ("Rev9 vs Dual", "Hybrid_Rev9_Surprise__vs__Dual_Gated_GRU_Control"),
        ("Rev9 vs TX", "Hybrid_Rev9_Surprise__vs__Hybrid_TX_Always"),
        ("GRU-DO vs GRU", "Pure_Static_GRU_Dropout__vs__Pure_Static_GRU"),
    ]
    hm_cols = [
        ("s1 ovr", s1, "overall"),
        ("s1 shk", s1, "shock"),
        ("s1 l30", s1, "les30_on"),
        ("s1 l50", s1, "les50_on"),
        ("s2 str", s2, "acc_stretched"),
        ("s2 l30", s2, "les30_on"),
        ("s3 ovr", s3, "overall"),
        ("s3 l30", s3, "les30_on"),
    ]
    mat = np.zeros((len(hm_pairs), len(hm_cols)), dtype=np.float64)
    txt_mat = [["" for _ in hm_cols] for _ in hm_pairs]
    for r_idx, (_, pk) in enumerate(hm_pairs):
        for c_idx, (_, su_dict, met) in enumerate(hm_cols):
            res = su_dict["tests_exploratory13"][met][pk]
            w_cnt = res["wins_a"]
            mat[r_idx, c_idx] = w_cnt
            txt_mat[r_idx][c_idx] = f"{w_cnt}{_sig_stars(res['p_holm'])}"
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0, vmax=10, aspect="auto")
    for r_idx in range(len(hm_pairs)):
        for c_idx in range(len(hm_cols)):
            val = mat[r_idx, c_idx]
            tc = "white" if (val <= 1 or val >= 9) else "black"
            ax.text(c_idx, r_idx, txt_mat[r_idx][c_idx], ha="center", va="center",
                    fontsize=7.3, color=tc, fontweight="bold" if "*" in txt_mat[r_idx][c_idx] else "normal")
    ax.set_xticks(np.arange(len(hm_cols)))
    ax.set_xticklabels([c[0] for c in hm_cols], fontsize=7.6, rotation=28, ha="right")
    ax.set_yticks(np.arange(len(hm_pairs)))
    ax.set_yticklabels([p[0] for p in hm_pairs], fontsize=7.8)
    ax.set_title("(f) Exp 23 paired wins/10 (13-pair Holm *<0.05, **<0.01)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cbar.set_label("Wins / 10", fontsize=8)

    fig.suptitle(
        "Exp 24: 10-Seed Statistical Audit, 5-LR Bracketing, and 2x2 Lesion Decomposition (TNN-IV)",
        fontsize=14,
        fontweight="bold",
        y=0.985,
    )
    FIGS.mkdir(exist_ok=True)
    out_png = FIGS / "exp24_tnn_v4_statistical_synthesis.png"
    fig.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_png} ({out_png.stat().st_size} bytes)")


def _paired_md_table(tests_dict: Dict[str, Dict], ordered_keys: List[str] = None) -> List[str]:
    lines = [
        "| Comparison (A vs B) | Diff (pt) | 95% CI (pt) | t | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST (+/-1.0) | W/L/T |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    keys = ordered_keys if ordered_keys is not None else list(tests_dict.keys())
    for k in keys:
        r = tests_dict[k]
        label = _disp_m22(k.replace("__vs__", " vs "))
        lines.append(
            f"| `{label}` | {r['mean_diff']:+.2f} | {_fmt_ci(r['ci95'])} | {r['t_stat']:+.2f} | "
            f"{_fmt_p(r['p_t'])} | {_fmt_p(r['p_wilcoxon'])} | {_fmt_p(r['p_holm'])} | "
            f"{r['cohen_dz']:+.2f} | {_fmt_p(r['p_tost'])} | {r['wins_a']}/{r['wins_b']}/{r['ties']} |"
        )
    return lines


def generate_report(audit: Dict) -> None:
    d21 = audit["exp21"]
    d22 = audit["exp22"]
    s1 = audit["exp23_ext"]["s1"]
    s2 = audit["exp23_ext"]["s2"]
    s3 = audit["exp23_ext"]["s3"]
    cells = audit["decomp_2x2"]["cells"]
    mask_fam = audit["decomp_2x2"]["mask_effect"]
    mot_fam = audit["decomp_2x2"]["motion_given_mask"]
    tot_fam = audit["decomp_2x2"]["total_on_minus_off"]
    lrc = audit["lr_selection_counts"]

    interior_cnt = lrc["3e-04"] + lrc["1e-03"] + lrc["3e-03"] + lrc["1e-02"]
    edge_cnt = lrc["3e-02"]

    lines: List[str] = []
    lines.append("# Project TNN-IV (Version 2): 10-Seed Statistical Audit Report (Experiments 21--24)")
    lines.append("")
    lines.append("**Author**: Hiroto Funasaki (ORCID: 0009-0004-2517-0177)  ")
    lines.append("**Repository**: https://github.com/hafufu-stack/Translate-Neural-Network  ")
    lines.append("**Version 1 Preprint DOI**: https://doi.org/10.5281/zenodo.25128517 (Concept / Latest DOI: https://doi.org/10.5281/zenodo.25128516)  ")
    lines.append("")
    lines.append("## 0. Pre-Specified Evaluation Protocol and 5-Point LR Bracketing")
    lines.append("")
    lines.append("- **Seeds**: `SEEDS_10 = [42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]` ($n = 10$ per condition).")
    lines.append(f"- **5-point learning-rate sweep**: Independent seed-0 validation sweep over `{{3e-4, 1e-3, 3e-3, 1e-2, 3e-2}}` across all 40 model--task pairs (200 sweep runs). Across the 40 pairs, `{interior_cnt}/40` peaked in the grid interior (`3e-3`: `{lrc['3e-03']}`, `1e-2`: `{lrc['1e-02']}`, including all 6 conditions in Exp 21 Task B and all 12 models in Exp 23 suites `s1` and `s3`), while `{edge_cnt}/40` selected the upper grid point `3e-2`. Joint tuning across other hyperparameters (weight decay, batch size, scheduler) was not exhaustively searched.")
    lines.append("- **Parameter matching**: All models matched within `+/- 1.0%` of target parameter budgets (`8,000` params; `24,000` params in Exp 23 suite `s3`).")
    lines.append("- **Inference statistics**: Sample standard deviation (`ddof=1`), median and IQR, two-sided paired Student-$t$ test, Wilcoxon signed-rank test, Holm-Bonferroni adjustment (`p_holm`), paired Cohen's $d_z$, TOST equivalence test (`+/- 1.0` pt), and paired win/loss/tie counts (`W/L/T`). Primary test families are explicitly separated from exploratory 13-pair and stratified per-lag analyses.")
    lines.append("- **Prior-work positioning**: Exp 21 is explicitly contrasted with Wołczyk et al. (2019, `arXiv:1910.02776`) and Landsmeer et al. (2025, `arXiv:2512.10011`), which previously introduced low-dimensional Euclidean neuron coordinates with distance-proportional axonal conduction delays in SNNs.")
    lines.append("")

    # ------------------------------------------------------------------
    # Section 1: Exp 21
    # ------------------------------------------------------------------
    lines.append("## 1. Experiment 21: Six-Condition Disentanglement of Affinity, Delay, and 3D Motion")
    lines.append("")
    lines.append(f"Under the 5-point LR grid, Exp 21 composite top configuration is `{d21['best_tnn_v4_mode']}`; Experiments 22 (`B5`) and 23 (`Pure_TNN_IV`, `Hybrid_TX_Always`, `Hybrid_Rev9_Surprise`) keep `C6_DynamicPos_MyelinatedDelay` pinned so Exp 23's `2x2` lesion factorial evaluates live runtime 3D coordinate motion.")
    lines.append("")
    lines.append("### 1.1 Task A: Multi-Lag Non-Bilinear Symbolic Stream (Lags 2, 5, 9; T = 18; 10 Seeds)")
    lines.append("")
    lines.append("| Condition | Params | MACs | Selected lr* (5-Point Seed-0 Sweep) | Overall Mean +/- SD | Overall Med (IQR) | Lag 2 Mean +/- SD | Lag 5 Mean +/- SD | Lag 9 Mean +/- SD |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
    for c in d21["conditions"]:
        da = d21["desc_A"][c]
        lines.append(
            f"| `{c}` | {d21['params'][c]:,} | {_fmt_macs(d21['macs_A'][c])} | "
            f"`{d21['lr_A'][c]:.0e}` ({_fmt_sweep(d21['sweep_A'][c])}) | "
            f"{da['overall']['mean']:.2f} +/- {da['overall']['sd']:.2f} | "
            f"{da['overall']['median']:.2f} ({da['overall']['iqr']:.2f}) | "
            f"{da['lag2']['mean']:.2f} +/- {da['lag2']['sd']:.2f} | "
            f"{da['lag5']['mean']:.2f} +/- {da['lag5']['sd']:.2f} | "
            f"{da['lag9']['mean']:.2f} +/- {da['lag9']['sd']:.2f} |"
        )
    lines.append("")
    lines.append("#### Exp 21 Task A Primary Paired Tests (Overall)")
    lines.append("")
    lines.extend(_paired_md_table(d21["tests_A"]["overall"]))
    lines.append("")
    lines.append("#### Exp 21 Task A Stratified Per-Lag Tests (Long Lag, Delta T = 9)")
    lines.append("")
    lines.extend(_paired_md_table(d21["tests_A"]["lag9"]))
    lines.append("")

    lines.append("### 1.2 Task B: Handwritten Digits Scanline Stream (load_digits 8x8; T = 20; 10 Seeds)")
    lines.append("")
    lines.append("| Condition | Params | MACs | Selected lr* (5-Point Seed-0 Sweep) | Standard Mean +/- SD | Standard Med (IQR) | Stretched Mean +/- SD | Stretched Med (IQR) |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|")
    for c in d21["conditions"]:
        db = d21["desc_B"][c]
        lines.append(
            f"| `{c}` | {d21['params_B'][c]:,} | {_fmt_macs(d21['macs_B'][c])} | "
            f"`{d21['lr_B'][c]:.0e}` ({_fmt_sweep(d21['sweep_B'][c])}) | "
            f"{db['acc_standard']['mean']:.2f} +/- {db['acc_standard']['sd']:.2f} | "
            f"{db['acc_standard']['median']:.2f} ({db['acc_standard']['iqr']:.2f}) | "
            f"{db['acc_stretched']['mean']:.2f} +/- {db['acc_stretched']['sd']:.2f} | "
            f"{db['acc_stretched']['median']:.2f} ({db['acc_stretched']['iqr']:.2f}) |"
        )
    lines.append("")
    lines.append("#### Exp 21 Task B Primary Paired Tests (Standard Test)")
    lines.append("")
    lines.extend(_paired_md_table(d21["tests_B"]["acc_standard"]))
    lines.append("")
    lines.append("#### Exp 21 Task B Primary Paired Tests (Stretched Test)")
    lines.append("")
    lines.extend(_paired_md_table(d21["tests_B"]["acc_stretched"]))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 2: Exp 22
    # ------------------------------------------------------------------
    lines.append("## 2. Experiment 22: Compute-Aware and Weight-Shared Iterative Baselines")
    lines.append("")
    lines.append("### 2.1 Exp 22A: Fixed-Label Key-Value Associative Capacity (d_in = 24, d_out = 8, M in {16..256})")
    lines.append("")
    lines.append("| Model | Params | MACs | Selected lr* (5-Point Seed-0 Sweep, neg bit-err) | M=16 Acc (%) | M=64 Acc (%) | M=256 Acc (%) | M=256 Fano MI (bits) | M=256 bits/param | M=256 bits/1K MACs |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    for m in d22["models"]:
        d16 = d22["kv_desc"]["16"][m]["retrieval_acc"]
        d64 = d22["kv_desc"]["64"][m]["retrieval_acc"]
        d256 = d22["kv_desc"]["256"][m]
        lines.append(
            f"| `{_disp_m22(m)}` | {d22['params_kv'][m]:,} | {_fmt_macs(d22['macs_kv'][m])} | "
            f"`{d22['lr_kv'][m]:.0e}` ({_fmt_sweep(d22['sweep_kv'][m])}) | "
            f"{d16['mean']:.2f} +/- {d16['sd']:.2f} | "
            f"{d64['mean']:.2f} +/- {d64['sd']:.2f} | "
            f"{d256['retrieval_acc']['mean']:.2f} +/- {d256['retrieval_acc']['sd']:.2f} | "
            f"{d256['fano_mi_bits']['mean']:.3f} +/- {d256['fano_mi_bits']['sd']:.3f} | "
            f"{d256['bits_per_param']['mean']:.4f} | "
            f"{d256['bits_per_1k_macs']['mean']:.3f} |"
        )
    lines.append("")
    lines.append("#### Exp 22A Paired Statistical Tests at M = 256 (Retrieval Accuracy)")
    lines.append("")
    lines.extend(_paired_md_table(d22["kv_tests"]["256"]["retrieval_acc"]))
    lines.append("")

    lines.append("### 2.2 Exp 22B: Real-Data Digits Stream and Idle-GPU Latency (batch = 256, T = 20)")
    lines.append("")
    lines.append("| Model | Params | MACs | Selected lr* (5-Point Seed-0 Sweep) | Standard Mean +/- SD | Standard Med (IQR) | Stretched Mean +/- SD | Stretched Med (IQR) | Eager ms | Graph ms | Graph Max Diff |")
    lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
    for m in d22["models"]:
        dg = d22["dg_desc"][m]
        lat = d22["latency"][m]
        lines.append(
            f"| `{_disp_m22(m)}` | {d22['params_dg'][m]:,} | {_fmt_macs(d22['macs_dg'][m])} | "
            f"`{d22['lr_dg'][m]:.0e}` ({_fmt_sweep(d22['sweep_dg'][m])}) | "
            f"{dg['acc_standard']['mean']:.2f} +/- {dg['acc_standard']['sd']:.2f} | "
            f"{dg['acc_standard']['median']:.2f} ({dg['acc_standard']['iqr']:.2f}) | "
            f"{dg['acc_stretched']['mean']:.2f} +/- {dg['acc_stretched']['sd']:.2f} | "
            f"{dg['acc_stretched']['median']:.2f} ({dg['acc_stretched']['iqr']:.2f}) | "
            f"{lat['eager_ms']:.3f} | {lat['graph_ms']:.3f} | {lat['graph_diff']:.1e} |"
        )
    lines.append("")
    lines.append("#### Exp 22B Paired Statistical Tests (Standard Test)")
    lines.append("")
    lines.extend(_paired_md_table(d22["dg_tests"]["acc_standard"]))
    lines.append("")
    lines.append("#### Exp 22B Paired Statistical Tests (Stretched Test)")
    lines.append("")
    lines.extend(_paired_md_table(d22["dg_tests"]["acc_stretched"]))
    lines.append("")

    # ------------------------------------------------------------------
    # Section 3: Exp 23 (s1, s2, s3)
    # ------------------------------------------------------------------
    lines.append("## 3. Experiment 23: Exo-Liquid Hybrids and Zero-Retraining Destruction Controls")
    lines.append("")
    mac_ratio_s1 = s1["macs"]["Hybrid_TX_Always"] / s1["macs"]["Pure_Static_GRU"]
    mac_ratio_s3 = s3["macs"]["Hybrid_TX_Always"] / s3["macs"]["Pure_Static_GRU"]
    lat_ratio_s1 = s1["latency_graph"]["Hybrid_TX_Always"] / s1["latency_graph"]["Pure_Static_GRU"]
    lines.append(f"**Compute-cost disclosure**: Although `Hybrid_TX_Always` matches `Pure_Static_GRU` in parameter count (`8.0K` / `24.0K`), it incurs `{mac_ratio_s1:.2f}x` higher analytical MACs at 8.0K (`{_fmt_macs(s1['macs']['Hybrid_TX_Always'])}` vs `{_fmt_macs(s1['macs']['Pure_Static_GRU'])}`), `{mac_ratio_s3:.2f}x` higher MACs at 24.0K (`{_fmt_macs(s3['macs']['Hybrid_TX_Always'])}` vs `{_fmt_macs(s3['macs']['Pure_Static_GRU'])}`), and `{lat_ratio_s1:.1f}x` higher CUDA Graph latency at 8.0K (`{s1['latency_graph']['Hybrid_TX_Always']:.2f}` ms vs `{s1['latency_graph']['Pure_Static_GRU']:.2f}` ms).")
    lines.append("")

    for su_id, su_title, su_dict in [
        ("s1", "3.1 Suite s1: 8.0K Composite Rule+Lag Stream (Lags 2, 5, 8; T = 18)", s1),
        ("s2", "3.2 Suite s2: 8.0K Handwritten Digits Stream (T = 20)", s2),
        ("s3", "3.3 Suite s3: 24.0K Composite Rule+Lag Stream Scaling Check (T = 18)", s3),
    ]:
        lines.append(f"### {su_title}")
        lines.append("")
        if su_dict["kind"] == "stream":
            lines.append("| Model | Params (Sub%) | MACs | lr* (5-Point Sweep) | Eager / Graph ms | Overall Mean +/- SD | Shock Mean +/- SD | Post Mean +/- SD | Lag 8 Mean +/- SD | Les 30% Mean +/- SD | Les 50% Mean +/- SD |")
            lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|")
            for m in EXP23_MODELS:
                dm = su_dict["desc"][m]
                sub = su_dict["sub_share"][m]
                p_str = f"{su_dict['params'][m]:,}" + (f" ({sub*100:.1f}%)" if sub is not None else "")
                eg = su_dict["latency_eager"][m]
                gr = su_dict["latency_graph"][m]
                lat_str = f"{eg:.2f} / {gr:.2f}" if (eg is not None and gr is not None) else (
                    f"{eg:.2f} / N/A" if eg is not None else "--"
                )
                lines.append(
                    f"| `{m}` | {p_str} | {_fmt_macs(su_dict['macs'][m])} | "
                    f"`{su_dict['lr'][m]:.0e}` ({_fmt_sweep(su_dict['sweep'][m])}) | {lat_str} | "
                    f"{dm['overall']['mean']:.2f} +/- {dm['overall']['sd']:.2f} | "
                    f"{dm['shock']['mean']:.2f} +/- {dm['shock']['sd']:.2f} | "
                    f"{dm['post']['mean']:.2f} +/- {dm['post']['sd']:.2f} | "
                    f"{dm['lag8']['mean']:.2f} +/- {dm['lag8']['sd']:.2f} | "
                    f"{dm['les30_on']['mean']:.2f} +/- {dm['les30_on']['sd']:.2f} | "
                    f"{dm['les50_on']['mean']:.2f} +/- {dm['les50_on']['sd']:.2f} |"
                )
            lines.append("")
            lines.append(f"#### Suite {su_id}: Primary 9-Pair Family (Overall)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_primary9"]["overall"]))
            lines.append("")
            lines.append(f"#### Suite {su_id}: Exploratory 13-Pair Family (Overall)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_exploratory13"]["overall"]))
            lines.append("")
            lines.append(f"#### Suite {su_id}: Exploratory 13-Pair Family (30% Zero-Retraining Destruction)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_exploratory13"]["les30_on"]))
            lines.append("")
            lines.append(f"#### Suite {su_id}: Exploratory 13-Pair Family (50% Zero-Retraining Destruction)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_exploratory13"]["les50_on"]))
            lines.append("")
            if su_id == "s1":
                wk = audit["exp23_primary"]["rev9_wake"]
                lines.append(f"- **Rev9 Metabolic Sleep wake rate (`s1`)**: mean intact wake fraction = `{wk['mean_wake']*100:.2f}%` (analytical MACs = `{_fmt_macs(su_dict['macs']['Hybrid_Rev9_Surprise'])}`). Dynamic active-batch slicing via `torch.nonzero` blocks static `CUDAGraph` capture (`Graph = N/A`, `Eager = {su_dict['latency_eager']['Hybrid_Rev9_Surprise']:.2f} ms`).")
                lines.append("")
        else:
            lines.append("| Model | Params (Sub%) | MACs | lr* (5-Point Sweep) | Standard Mean +/- SD | Standard Med (IQR) | Stretched Mean +/- SD | Stretched Med (IQR) | Les 30% Mean +/- SD |")
            lines.append("|---|---:|---:|---|---:|---:|---:|---:|---:|")
            for m in EXP23_MODELS:
                dm = su_dict["desc"][m]
                sub = su_dict["sub_share"][m]
                p_str = f"{su_dict['params'][m]:,}" + (f" ({sub*100:.1f}%)" if sub is not None else "")
                lines.append(
                    f"| `{m}` | {p_str} | {_fmt_macs(su_dict['macs'][m])} | "
                    f"`{su_dict['lr'][m]:.0e}` ({_fmt_sweep(su_dict['sweep'][m])}) | "
                    f"{dm['acc_standard']['mean']:.2f} +/- {dm['acc_standard']['sd']:.2f} | "
                    f"{dm['acc_standard']['median']:.2f} ({dm['acc_standard']['iqr']:.2f}) | "
                    f"{dm['acc_stretched']['mean']:.2f} +/- {dm['acc_stretched']['sd']:.2f} | "
                    f"{dm['acc_stretched']['median']:.2f} ({dm['acc_stretched']['iqr']:.2f}) | "
                    f"{dm['les30_on']['mean']:.2f} +/- {dm['les30_on']['sd']:.2f} |"
                )
            lines.append("")
            lines.append("#### Suite s2: Exploratory 13-Pair Family (Stretched Test)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_exploratory13"]["acc_stretched"]))
            lines.append("")
            lines.append("#### Suite s2: Exploratory 13-Pair Family (30% Zero-Retraining Destruction)")
            lines.append("")
            lines.extend(_paired_md_table(su_dict["tests_exploratory13"]["les30_on"]))
            lines.append("")

    # ------------------------------------------------------------------
    # Section 4: Exact 2x2 Same-Checkpoint Lesion Decomposition
    # ------------------------------------------------------------------
    lines.append("## 4. Exact Same-Checkpoint 2x2 Lesion Decomposition (Mask ON/OFF x Runtime 3D Motion ON/OFF)")
    lines.append("")
    lines.append("All four inference cells (`M0_P0`: Mask OFF / Motion OFF; `M1_P0`: Mask ON / Motion OFF; `M0_P1`: Mask OFF / Motion ON; `M1_P1`: Mask ON / Motion ON) are evaluated on the exact same trained 10-seed checkpoints in memory, guaranteeing `(M1_P0 - M0_P0) + (M1_P1 - M1_P0) == (M1_P1 - M0_P0)` on every seed.")
    lines.append("")
    lines.append("### 4.1 2x2 Cell Means (Mean +/- SD, %)")
    lines.append("")
    lines.append("| Suite / Model / Lesion | M0_P0 (Mask OFF, Mot OFF) | M1_P0 (Mask ON, Mot OFF) | M0_P1 (Mask OFF, Mot ON) | M1_P1 (Mask ON, Mot ON) | Total ON - OFF (pt) |")
    lines.append("|---|---:|---:|---:|---:|---:|")
    for k in sorted(cells.keys()):
        c = cells[k]
        rt = tot_fam[k]
        lines.append(
            f"| `{k}` | {c['M0_P0']['mean']:.2f} +/- {c['M0_P0']['sd']:.2f} | "
            f"{c['M1_P0']['mean']:.2f} +/- {c['M1_P0']['sd']:.2f} | "
            f"{c['M0_P1']['mean']:.2f} +/- {c['M0_P1']['sd']:.2f} | "
            f"{c['M1_P1']['mean']:.2f} +/- {c['M1_P1']['sd']:.2f} | "
            f"{rt['mean_diff']:+.2f} (pH={_fmt_p(rt['p_holm'])}) |"
        )
    lines.append("")
    lines.append("### 4.2 Pure Pre-Softmax Affinity Masking Effect (`M1_P0 - M0_P0`, 15-Test Holm Family)")
    lines.append("")
    lines.extend(_paired_md_table(mask_fam, sorted(mask_fam.keys())))
    lines.append("")
    lines.append("### 4.3 Pure Post-Lesion Runtime 3D Motion Effect Given Masking (`M1_P1 - M1_P0`, 15-Test Holm Family)")
    lines.append("")
    lines.extend(_paired_md_table(mot_fam, sorted(mot_fam.keys())))
    lines.append("")

    PAPERS.mkdir(exist_ok=True)
    out_md = PAPERS / "REPORT_v4.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[saved] {out_md} ({out_md.stat().st_size} bytes)")


def main():
    audit = compute_audit()
    make_figure(audit)
    generate_report(audit)
    print("[Exp 24 V2 complete]")


if __name__ == "__main__":
    main()
