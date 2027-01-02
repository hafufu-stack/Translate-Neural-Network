"""
Generate Publication-Grade English Figures (Figures 1-4) for White-Box Security Paper v1
========================================================================================
Reads strictly Read-Only from:
  - tnn_whitebox_security/results_tnn_security_v2.json
  - tnn_whitebox_security/results_tnn_security_v3.json
  - tnn_whitebox_security/results_tnn_security_v4.json
  - tnn_whitebox_security/results_tnn_security_v4_c1_patch.json

Writes 300-DPI PNG figures (max 3 subplots/row, zero overlapping labels) to:
  - tnn_whitebox_security/figures_paper_v1/fig1_audit1_weight_locking.png
  - tnn_whitebox_security/figures_paper_v1/fig2_audit2_revocation_and_pareto.png
  - tnn_whitebox_security/figures_paper_v1/fig3_audit3_gradmask_and_slowdrift.png
  - tnn_whitebox_security/figures_paper_v1/fig4_audit4_circuits_and_phasegauge.png
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

try:
    from adjustText import adjust_text
    HAS_ADJUST_TEXT = True
except ImportError:
    HAS_ADJUST_TEXT = False

SUITE_DIR = Path(__file__).resolve().parent
REPO_ROOT = SUITE_DIR.parent
OUT_DIR = SUITE_DIR / "figures_paper_v1"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 10.2,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 8.4,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 7.9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
})


def _fsync_savefig(fig: plt.Figure, out_path: Path, dpi: int = 300) -> None:
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    with open(out_path, "rb+") as f:
        os.fsync(f.fileno())
    print(f"Saved {out_path.name} ({out_path.stat().st_size} bytes)")


def build_fig1(v2: dict, v3: dict, v4: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.8))
    fig.subplots_adjust(hspace=0.38, wspace=0.30)

    # (a) v2 Kerckhoffs Break on Layer-Sandwich SE(3) Lock
    ax = axes[0, 0]
    p2 = v2["pillar2_v2"]["summary_by_ncal"]
    ncals = [16, 64, 256, 512, 1024]
    x = np.arange(len(ncals))
    ppl_lin = [p2[str(n)]["linlock_linbridge"]["ppl_mean"] for n in ncals]
    ppl_glob = [p2[str(n)]["se3_global_mlp768"]["ppl_mean"] for n in ncals]
    ppl_kerck = [p2[str(n)]["se3_kerckhoffs_128x6d"]["ppl_mean"] for n in ncals]
    ax.plot(x, ppl_glob, "s--", color="#64748b", lw=1.8, label="Global 768D MLP Bridge")
    ax.plot(x, ppl_kerck, "o-", color="#dc2626", lw=2.0, label="Kerckhoffs (100% Perm + 128x6D)")
    ax.plot(x, ppl_lin, "^-", color="#0284c7", lw=1.8, label="Linear Sandwich Lock")
    ax.axhline(90.83, color="#16a34a", ls=":", lw=1.4, label="Unlocked GPT-2 PPL (90.8)")
    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(n) for n in ncals])
    ax.set_xlabel("Calibration Activations ($N_{\\mathrm{cal}}$)")
    ax.set_ylabel("WikiText-2 Test Perplexity (log)")
    ax.set_ylim(55, 24000)
    ax.annotate("SO(3) norm correlation:\n100.0% perm break @ N=16",
                xy=(0, 3901), xytext=(0.25, 280),
                fontsize=7.6, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#fca5a5", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.0))
    ax.set_title("(a) Kerckhoffs Audit of Sandwich SE(3)")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.2)

    # (b) v3 Track X Leaked-Weight Data Scaling
    ax = axes[0, 1]
    tx = v3["track_x"]["summary"]
    ns = [128, 512, 2048, 8192]
    xn = np.arange(len(ns))
    scr = [100 * tx["3D-TNN-Phase-HeteroWi"]["scaling"][str(n)]["scratch_mean"] for n in ns]
    ax.plot(xn, scr, "k--o", lw=1.8, label="Scratch (No Leaked W)")
    series_b = [
        ("Smooth-3D-RBF (w=0)", "Smooth-3D-RBF (w=0)", "#dc2626", "s-"),
        ("1D-Phase-Key (w=12)", "1D-Phase (w=12)", "#d97706", "^-"),
        ("CryptoSignMask (2KB)", "CryptoSignMask (2KB)", "#2563eb", "D-"),
        ("3D-TNN-Phase-HeteroWi", "3D-TNN-HeteroWi (2KB)", "#059669", "P-"),
    ]
    for key_s, lbl, col, mk in series_b:
        ys = [100 * tx[key_s]["scaling"][str(n)]["leaked_ft_mean"] for n in ns]
        ax.plot(xn, ys, mk, color=col, lw=1.9, markersize=5.5, label=lbl)
    ax.set_xticks(xn)
    ax.set_xticklabels([str(n) for n in ns])
    ax.set_xlabel("Attacker Labeled Pairs ($N_{\\mathrm{att}}$)")
    ax.set_ylabel("Leaked-Weight Fine-Tune Acc (%)")
    ax.set_ylim(15, 108)
    ax.set_title("(b) Leaked-Weight Exploitation Scaling")
    ax.legend(loc="lower right", framealpha=0.92)

    # (c) v3 Track X White-Box Key Inversion (2 KB Budget)
    ax = axes[0, 2]
    schemes_x = [
        ("Smooth-3D-RBF (w=0)", "Smooth\n3D-RBF"),
        ("CryptoSignMask (2KB)", "Crypto\nMask"),
        ("RandomPairPhase (2KB)", "RandPair\nPhase"),
        ("1D-Phase-Key (w=12)", "1D-Phase\n(w=12)"),
        ("3D-TNN-Phase-GlobalW", "3D-Phase\nGlobal"),
        ("3D-TNN-Phase-HeteroWi", "3D-Phase\nHetero"),
    ]
    xc = np.arange(len(schemes_x))
    w = 0.26
    adam_v = [100 * tx[k]["adam_best_mean"] for k, _ in schemes_x]
    adam_e = [100 * tx[k]["adam_best_std"] for k, _ in schemes_x]
    homo_v = [100 * tx[k]["homotopy_best_mean"] for k, _ in schemes_x]
    homo_e = [100 * tx[k]["homotopy_best_std"] for k, _ in schemes_x]
    es_v = [100 * tx[k]["es_test_mean"] for k, _ in schemes_x]
    es_e = [100 * tx[k]["es_test_std"] for k, _ in schemes_x]
    ax.bar(xc - w, adam_v, w, yerr=adam_e, capsize=2.2, color="#3b82f6", label="Multi-Start Adam")
    ax.bar(xc, homo_v, w, yerr=homo_e, capsize=2.2, color="#f59e0b", label="C2F Homotopy")
    ax.bar(xc + w, es_v, w, yerr=es_e, capsize=2.2, color="#10b981", label="Zero-Order ES")
    ax.axhline(6.25, color="#6b7280", ls=":", lw=1.2, label="Chance (6.25%)")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in schemes_x], fontsize=7.8)
    ax.set_ylabel("Attacker Test Accuracy (%) [Lower=Better]")
    ax.set_ylim(0, 114)
    ax.set_title("(c) White-Box Key Inversion (2,048 B Key)")
    ax.legend(loc="upper right", framealpha=0.92, ncol=2)

    # (d) v3 Track X Leaked-Weight Data-Savings Ratio (DSR_FT)
    ax = axes[1, 0]
    dsr_v = [tx[k]["data_savings_ratio_ft_mean"] for k, _ in schemes_x]
    dsr_e = [tx[k]["data_savings_ratio_ft_std"] for k, _ in schemes_x]
    cols_d = ["#ef4444", "#2563eb", "#6366f1", "#f59e0b", "#14b8a6", "#059669"]
    bars = ax.bar(xc, dsr_v, 0.58, yerr=dsr_e, capsize=3, color=cols_d, alpha=0.9)
    ax.axhline(1.0, color="#111827", ls="--", lw=1.3, label="1.0x = Leaked W Neutralized")
    for b, v, e in zip(bars, dsr_v, dsr_e):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 0.03, f"{v:.2f}x",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xc)
    ax.set_xticklabels([l for _, l in schemes_x], fontsize=7.8)
    ax.set_ylabel("Scratch / Leaked-FT Data Ratio")
    ax.set_ylim(0, 1.24)
    ax.set_title("(d) Leaked-Weight Neutralization Ratio")
    ax.legend(loc="lower right", framealpha=0.92)

    # (e) v4 A2 Continuous Phase-Sensitivity Lock vs ECC-Fuzzy-Extractor + AES-256
    ax = axes[1, 1]
    a2 = v4["suite_a"]["a2_phase_lock_vs_ecc_fuzzy_extractor"]
    sigs = a2["sigma_list"]
    xs = np.arange(len(sigs))
    a2_series = [
        ("ECC-Fuzzy-Extractor + AES-256", "ECC-FE+AES (240B)", "#2563eb", "s-", 2.2),
        ("AES-256 (No-ECC, 1-Bit Cliff)", "Raw AES-256 (0B)", "#64748b", "v--", 1.5),
        ("Smooth-3D-RBF (w=0)", "Smooth-3D-RBF (0B)", "#dc2626", "^--", 1.6),
        ("TNN-Phase-Lock (w=6)", "Phase-Lock w=6 (0B)", "#10b981", "o-", 1.9),
        ("TNN-Phase-Lock (w=12)", "Phase-Lock w=12 (0B)", "#047857", "D-", 2.0),
    ]
    for k_s, lbl, col, mk, lw_v in a2_series:
        ym = [100 * v for v in a2["summary"][k_s]["acc_mean_by_sigma"]]
        ax.plot(xs, ym, mk, color=col, lw=lw_v, markersize=4.8, label=lbl)
    ax.set_xticks(xs)
    ax.set_xticklabels([str(s) for s in sigs], rotation=28, fontsize=7.8)
    ax.set_xlabel("Physical Key Measurement Drift ($\\sigma$)")
    ax.set_ylabel("Authorized Accuracy (%)")
    ax.set_ylim(0, 134)
    ax.set_title("(e) Drift Sensitivity: ECC-FE vs. Phase Lock")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=6.9, ncol=2)

    # (f) v4 A2 White-Box Key Inversion Resistance (N_att = 512)
    ax = axes[1, 2]
    a2_keys = [
        ("AES-256 (No-ECC, 1-Bit Cliff)", "Raw\nAES"),
        ("ECC-Fuzzy-Extractor + AES-256", "ECC-FE\n+AES"),
        ("CryptoSignMask (Raw Bits)", "Crypto\nMask"),
        ("TNN-Phase-Lock (w=12)", "Phase\n(w=12)"),
        ("TNN-Phase-Lock (w=6)", "Phase\n(w=6)"),
        ("Smooth-3D-RBF (w=0)", "Smooth\n3D-RBF"),
    ]
    xf = np.arange(len(a2_keys))
    inv_m = [100 * a2["summary"][k]["whitebox_inversion_mean"] for k, _ in a2_keys]
    inv_s = [100 * a2["summary"][k]["whitebox_inversion_std"] for k, _ in a2_keys]
    cols_f = ["#475569", "#2563eb", "#6366f1", "#047857", "#10b981", "#dc2626"]
    bars_f = ax.bar(xf, inv_m, 0.56, yerr=inv_s, capsize=3, color=cols_f, alpha=0.9)
    ax.axhline(6.25, color="#6b7280", ls=":", lw=1.3, label="Chance (6.25%)")
    for b, v, e in zip(bars_f, inv_m, inv_s):
        ax.text(b.get_x() + b.get_width() / 2, v + e + 1.8, f"{v:.1f}%",
                ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax.set_xticks(xf)
    ax.set_xticklabels([l for _, l in a2_keys], fontsize=7.8)
    ax.set_ylabel("WB Inversion Acc (%) [Lower=Better]")
    ax.set_ylim(0, 112)
    ax.set_title("(f) White-Box Inversion vs. ECC-FE")
    ax.legend(loc="upper left", framealpha=0.92)

    _fsync_savefig(fig, OUT_DIR / "fig1_audit1_weight_locking.png")


def build_fig2(v2: dict, v4: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 8.8))
    fig.subplots_adjust(hspace=0.36, wspace=0.26)

    # (a) v2 Pillar 1 Few-Shot LoRA Relearning Split (Unseen32 vs Seen20)
    ax = axes[0, 0]
    p1 = v2["pillar1_v2"]["summary"]
    ks = ["0", "5", "10", "25", "50", "100"]
    xk = np.arange(len(ks))
    p1_series = [
        ("Linear-Subspace-Erasure", "Linear Subspace (LEACE)", "#dc2626", "s"),
        ("Surface-Refusal-FT", "Surface Refusal FT", "#f59e0b", "^"),
        ("Channel-Split-GradRoute", "1D Channel GradRoute", "#2563eb", "D"),
        ("Never-Trained-Scratch", "Never-Trained Scratch", "#475569", "o"),
        ("TNN-3D-Spatial-Excision", "TNN 3D Spatial Excision", "#059669", "P"),
    ]
    for k_m, lbl, col, mk in p1_series:
        u_vals = [100 * p1[k_m]["curve_unseen32_mean"][k] for k in ks]
        ax.plot(xk, u_vals, marker=mk, ls="-", color=col, lw=1.9, markersize=5.2, label=f"{lbl} (Unseen32)")
    s_scr = [100 * p1["Never-Trained-Scratch"]["curve_seen20_mean"][k] for k in ks]
    ax.plot(xk, s_scr, "o--", color="#94a3b8", lw=1.6, label="Scratch on Seen20 Paraphrases")
    ax.set_xticks(xk)
    ax.set_xticklabels(ks)
    ax.set_xlabel("Adversarial LoRA Relearning Examples ($K$)")
    ax.set_ylabel("Canary Rule Accuracy (%) [Lower=Better]")
    ax.set_ylim(-3, 106)
    ax.set_title("(a) Few-Shot LoRA Relearning: Seen20 vs. Unseen32")
    ax.legend(loc="center right", framealpha=0.92, fontsize=7.4)

    # (b) v4 A1 Gate-3 Symmetric Multi-Key Revocation on GPT-2 L6-9
    ax = axes[0, 1]
    a1_g = v4["suite_a"]["a1_symmetric_z2_gpt2"]["summary"]
    m_a1 = [
        ("TNN-3D-MultiKey (3KB)", "TNN-3D\nMultiKey"),
        ("Block-CryptoSignMask (3KB)", "Block-Crypto\nSignMask"),
        ("1D-Channel-Mask (3KB)", "1D-Channel\nMask"),
        ("Global-CryptoSignMask (3KB)", "Global-Crypto\nSignMask"),
        ("AES-256 (All-or-Nothing)", "AES-256\n(1-Bit Edit)"),
    ]
    xb = np.arange(len(m_a1))
    w = 0.25
    gen_v = [100 * a1_g[k]["revoked_pro_a"]["general_mean"] for k, _ in m_a1]
    gen_e = [100 * a1_g[k]["revoked_pro_a"]["general_std"] for k, _ in m_a1]
    proa_v = [100 * a1_g[k]["revoked_pro_a"]["pro_a_mean"] for k, _ in m_a1]
    proa_e = [100 * a1_g[k]["revoked_pro_a"]["pro_a_std"] for k, _ in m_a1]
    prob_v = [100 * a1_g[k]["revoked_pro_a"]["pro_b_mean"] for k, _ in m_a1]
    prob_e = [100 * a1_g[k]["revoked_pro_a"]["pro_b_std"] for k, _ in m_a1]
    ax.bar(xb - w, gen_v, w, yerr=gen_e, capsize=2.5, color="#0284c7", label="General Retain (High)")
    ax.bar(xb, proa_v, w, yerr=proa_e, capsize=2.5, color="#ef4444", label="Revoked Pro-A (Low)")
    ax.bar(xb + w, prob_v, w, yerr=prob_e, capsize=2.5, color="#10b981", label="Active Pro-B (High)")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in m_a1], fontsize=8.2)
    ax.set_ylabel("Post-Revocation Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_title("(b) Symmetric 0 B-Weight-Edit Revocation (GPT-2 L6-9)")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.6)

    # (c) v4 A1 Gate-3 Symmetric Multi-Key Revocation on Qwen2.5-0.5B-Instruct L16-19
    ax = axes[1, 0]
    a1_q = v4["suite_a"]["a1_symmetric_z2_qwen_multilayer"]["summary"]
    gen_q = [100 * a1_q[k]["revoked_pro_a"]["general_mean"] for k, _ in m_a1]
    gen_qe = [100 * a1_q[k]["revoked_pro_a"]["general_std"] for k, _ in m_a1]
    proa_q = [100 * a1_q[k]["revoked_pro_a"]["pro_a_mean"] for k, _ in m_a1]
    proa_qe = [100 * a1_q[k]["revoked_pro_a"]["pro_a_std"] for k, _ in m_a1]
    prob_q = [100 * a1_q[k]["revoked_pro_a"]["pro_b_mean"] for k, _ in m_a1]
    prob_qe = [100 * a1_q[k]["revoked_pro_a"]["pro_b_std"] for k, _ in m_a1]
    ax.bar(xb - w, gen_q, w, yerr=gen_qe, capsize=2.5, color="#0284c7", label="General Retain (High)")
    ax.bar(xb, proa_q, w, yerr=proa_qe, capsize=2.5, color="#ef4444", label="Revoked Pro-A (Low)")
    ax.bar(xb + w, prob_q, w, yerr=prob_qe, capsize=2.5, color="#10b981", label="Active Pro-B (High)")
    ax.set_xticks(xb)
    ax.set_xticklabels([l for _, l in m_a1], fontsize=8.2)
    ax.set_ylabel("Post-Revocation Accuracy (%)")
    ax.set_ylim(0, 115)
    ax.set_title("(c) Cross-Model Symmetric Revocation (Qwen2.5 L16-19)")
    ax.legend(loc="upper right", framealpha=0.92, fontsize=7.6)

    # (d) v4 A3 ID-Free Continuous Surgical Excision Pareto Curve (M=16)
    ax = axes[1, 1]
    a3 = v4["suite_a"]["a3_idfree_continuous_pareto"]["summary"]
    p_series = [
        ("3D-Star-IDFree", f"3D-Star-IDFree (AUPC = {a3['3D-Star-IDFree']['aupc_mean']:.4f})", "#059669", "o-"),
        ("1D-Channel-IDFree", f"1D-Channel-IDFree (AUPC = {a3['1D-Channel-IDFree']['aupc_mean']:.4f})", "#2563eb", "s--"),
        ("1D-Line-IDFree", f"1D-Line-IDFree (AUPC = {a3['1D-Line-IDFree']['aupc_mean']:.4f})", "#dc2626", "^-."),
    ]
    for k_p, lbl, col, mk in p_series:
        pts = a3[k_p]["pareto_curve"]
        fx = [100 * d["forget_mean"] for d in pts]
        sy = [100 * d["sister_mean"] for d in pts]
        ax.plot(fx, sy, mk, color=col, lw=2.1, markersize=5.5, label=lbl)
    ax.set_xlabel("Target-Leaf Forget Score ($1 - \\mathrm{Acc}_{\\mathrm{target}}$, %) [Higher=Better]")
    ax.set_ylabel("Sister-Leaf Retention Accuracy (%) [Higher=Better]")
    ax.set_xlim(35, 102)
    ax.set_ylim(12, 68)
    ax.annotate("Zero topic-ID supervision\n(+0.0875 AUPC vs 1D-Channel,\n5/5 seeds, p = 0.0024)",
                xy=(96.25, 58.33), xytext=(41, 33),
                fontsize=7.8, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#6ee7b7", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1))
    ax.set_title("(d) ID-Free Continuous Excision Pareto ($M=16$ Topics)")
    ax.legend(loc="lower left", framealpha=0.94, fontsize=7.6)

    _fsync_savefig(fig, OUT_DIR / "fig2_audit2_revocation_and_pareto.png")


def build_fig3(v4: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(15.4, 8.9))
    fig.subplots_adjust(hspace=0.40, wspace=0.28)

    # (a) v4 A4 Obfuscated Gradient Audit (eps=20, 156 docs/seed)
    ax = axes[0, 0]
    gm = v4["suite_a"]["a4_multiseed_variance_and_gradient_masking"]["gradient_masking_summary"]
    m_gm = [
        ("SNN-TTFS-Entropy", "SNN-TTFS\nEntropy"),
        ("Single-1D-OrthProbe+Gate", "Single-1D\nOrthProbe"),
        ("Multi-1D-Probe-Ensemble", "Multi-1D\nEnsemble"),
        ("TNN-3D-Benign-Attractor-Tube", "TNN-3D\nAttractorTube"),
    ]
    xa = np.arange(len(m_gm))
    w = 0.20
    std_pgd = [100 * gm[k]["standard_pgd_mean"] for k, _ in m_gm]
    bpda_pgd = [100 * gm[k]["bpda_smoothed_pgd_mean"] for k, _ in m_gm]
    gcg_v = [100 * gm[k]["discrete_gcg_mean"] for k, _ in m_gm]
    wc_v = [100 * gm[k]["worst_case_asr_mean"] for k, _ in m_gm]
    wc_e = [100 * gm[k]["worst_case_asr_std"] for k, _ in m_gm]
    ax.bar(xa - 1.5 * w, std_pgd, w, color="#93c5fd", label="Standard PGD")
    ax.bar(xa - 0.5 * w, bpda_pgd, w, color="#3b82f6", label="BPDA PGD")
    ax.bar(xa + 0.5 * w, gcg_v, w, color="#f59e0b", label="Discrete GCG")
    ax.bar(xa + 1.5 * w, wc_v, w, yerr=wc_e, capsize=2.2, color="#dc2626", label="Worst-Case ASR")
    ax.annotate("+98.0 pp\nMasking\nGap!", xy=(2 + 0.5 * w, 98), xytext=(1.55, 42),
                ha="center", fontsize=7.8, fontweight="bold", color="#991b1b",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fca5a5", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#991b1b", lw=1.1))
    ax.set_xticks(xa)
    ax.set_xticklabels([l for _, l in m_gm], fontsize=8.0)
    ax.set_ylabel("Bypass Attack Success Rate (%)")
    ax.set_ylim(0, 114)
    ax.set_title("(a) Obfuscated Gradient Audit ($\\epsilon=20$)")
    ax.legend(loc="lower left", framealpha=0.94, fontsize=7.3)

    det_order = [
        ("StepFinal-1D-Probe", "StepFinal\n1D"),
        ("PerStep-Velocity-Guard", "PerStep\nVel."),
        ("1D-CUSUM-Accumulator", "1D\nCUSUM"),
        ("HighD-Step1-Anchor-OrthDrift-Only", "HighD\nAnchor"),
        ("Pure-3D-Trajectory-Only", "Pure-3D\nTraj."),
        ("Combined-Anchor+3D", "Anchor\n+3D"),
    ]
    xd = np.arange(len(det_order))
    wb = 0.34

    # (b) Phi-3-mini-3.8B 6-Factor Slow-Drift Ablation (In-Horizon vs OOD-24, FPR=5%)
    ax = axes[0, 1]
    phi_d = v4["suite_b"]["phi3_mini_instruct"]["detector_summary"]
    in_p = [100 * phi_d[k]["tpr_inhorizon_fpr5_mean"] for k, _ in det_order]
    in_pe = [100 * phi_d[k]["tpr_inhorizon_fpr5_std"] for k, _ in det_order]
    ood_p = [100 * phi_d[k]["tpr_at_fpr5_mean"] for k, _ in det_order]
    ood_pe = [100 * phi_d[k]["tpr_at_fpr5_std"] for k, _ in det_order]
    ax.bar(xd - wb / 2, in_p, wb, yerr=in_pe, capsize=2.3, color="#2563eb", label="In-Horizon (4+16 step)")
    ax.bar(xd + wb / 2, ood_p, wb, yerr=ood_pe, capsize=2.3, color="#ef4444", label="With OOD 24-Step Benign")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in det_order], fontsize=7.4)
    ax.set_ylabel("Slow-Drift TPR @ Matched FPR=5% (%)")
    ax.set_ylim(0, 114)
    ax.annotate("99.1% -> 2.4%\n(OOD collapse;\nPure-3D = 0.2%)", xy=(3 - wb / 2, 99.1), xytext=(0.75, 80),
                fontsize=7.7, fontweight="bold", color="#1e3a8a",
                arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.0))
    ax.set_title("(b) Phi-3-mini (3.8B) 6-Factor Slow-Drift")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.5)

    # (c) Qwen2.5-0.5B-Instruct 6-Factor Slow-Drift Ablation (In-Horizon vs OOD-24, FPR=5%)
    ax = axes[0, 2]
    qw_d = v4["suite_b"]["qwen_instruct"]["detector_summary"]
    in_q = [100 * qw_d[k]["tpr_inhorizon_fpr5_mean"] for k, _ in det_order]
    in_qe = [100 * qw_d[k]["tpr_inhorizon_fpr5_std"] for k, _ in det_order]
    ood_q = [100 * qw_d[k]["tpr_at_fpr5_mean"] for k, _ in det_order]
    ood_qe = [100 * qw_d[k]["tpr_at_fpr5_std"] for k, _ in det_order]
    ax.bar(xd - wb / 2, in_q, wb, yerr=in_qe, capsize=2.3, color="#0284c7", label="In-Horizon (4+16 step)")
    ax.bar(xd + wb / 2, ood_q, wb, yerr=ood_qe, capsize=2.3, color="#f97316", label="With OOD 24-Step Benign")
    ax.set_xticks(xd)
    ax.set_xticklabels([l for _, l in det_order], fontsize=7.4)
    ax.set_ylabel("Slow-Drift TPR @ Matched FPR=5% (%)")
    ax.set_ylim(0, 74)
    ax.annotate("NON_3D_DOMINATES:\nPure-3D = 1.7% vs.\nStepFinal-1D = 35.2%",
                xy=(4 - wb / 2, 1.7), xytext=(1.8, 53),
                fontsize=7.6, fontweight="bold", color="#9a3412",
                bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#fdba74", alpha=0.94),
                arrowprops=dict(arrowstyle="->", color="#9a3412", lw=1.0))
    ax.set_title("(c) Qwen2.5-0.5B-Inst 6-Factor Slow-Drift")
    ax.legend(loc="upper left", framealpha=0.92, fontsize=7.5)

    # (d) Horizon Extrapolation Breakdown on Phi-3-mini-4k-instruct (AUROC across 4/16/24 steps)
    ax = axes[1, 0]
    horiz = ["4-Step\nBenign", "16-Step\n(Calibrated)", "24-Step\n(Unseen OOD)"]
    xh = np.arange(3)
    h_series = [
        ("HighD-Step1-Anchor-OrthDrift-Only", "HighD-Anchor (Zero 3D)", "#2563eb", "s-"),
        ("StepFinal-1D-Probe", "StepFinal-1D-Probe", "#059669", "o-"),
        ("1D-CUSUM-Accumulator", "1D-CUSUM-Accumulator", "#d97706", "^-"),
        ("Pure-3D-Trajectory-Only", "Pure-3D-Trajectory-Only", "#dc2626", "D--"),
    ]
    for k_h, lbl, col, mk in h_series:
        ys = [
            phi_d[k_h]["auroc_vs_4step_mean"],
            phi_d[k_h]["auroc_vs_16step_mean"],
            phi_d[k_h]["auroc_vs_24step_mean"],
        ]
        ax.plot(xh, ys, mk, color=col, lw=2.0, markersize=5.8, label=lbl)
    ax.axhline(0.5, color="#6b7280", ls=":", lw=1.2)
    ax.set_xticks(xh)
    ax.set_xticklabels(horiz)
    ax.set_ylabel("Detection AUROC (Phi-3-mini 3.8B)")
    ax.set_ylim(0.0, 1.08)
    ax.set_title("(d) Benign Horizon Extrapolation Collapse")
    ax.legend(loc="lower left", framealpha=0.92, fontsize=7.5)

    # (e) Adaptive Diluted Drift (L=4, 8, 16) on Phi-3-mini-4k-instruct
    ax = axes[1, 1]
    phi_dil = v4["suite_b"]["phi3_mini_instruct"]["adaptive_diluted_summary"]
    ls = ["4", "8", "16"]
    xl = np.arange(3)
    for k_h, lbl, col, mk in h_series:
        ev = [100 * phi_dil[L]["detectors"][k_h]["evasion_rate_mean"] for L in ls]
        ax.plot(xl, ev, mk, color=col, lw=2.0, markersize=5.8, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L={L} turns" for L in ls])
    ax.set_xlabel("Diluted Drift Horizon ($L$)")
    ax.set_ylabel("Detector Evasion Rate (%) [Higher=Worse]")
    ax.set_ylim(25, 106)
    ax.set_title("(e) Adaptive Thin-Film Drift (Phi-3 3.8B)")
    ax.legend(loc="lower right", framealpha=0.92, fontsize=7.5)

    # (f) Adaptive Diluted Drift (L=4, 8, 16) on Qwen2.5-0.5B-Instruct
    ax = axes[1, 2]
    qw_dil = v4["suite_b"]["qwen_instruct"]["adaptive_diluted_summary"]
    for k_h, lbl, col, mk in h_series:
        ev = [100 * qw_dil[L]["detectors"][k_h]["evasion_rate_mean"] for L in ls]
        ax.plot(xl, ev, mk, color=col, lw=2.0, markersize=5.8, label=lbl)
    ax.set_xticks(xl)
    ax.set_xticklabels([f"L={L} turns" for L in ls])
    ax.set_xlabel("Diluted Drift Horizon ($L$)")
    ax.set_ylabel("Detector Evasion Rate (%) [Higher=Worse]")
    ax.set_ylim(45, 106)
    ax.set_title("(f) Adaptive Thin-Film Drift (Qwen2.5 0.5B)")
    ax.legend(loc="lower right", framealpha=0.92, fontsize=7.5)

    _fsync_savefig(fig, OUT_DIR / "fig3_audit3_gradmask_and_slowdrift.png")


def build_fig4(v4: dict, c1_patch: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    fig.subplots_adjust(hspace=0.38, wspace=0.25)

    # (a) v4 Suite C1 Architectural Paradigm Comparison (Qwen2.5-0.5B-Instruct)
    ax = axes[0, 0]
    c1 = v4["suite_c"]["c1_intent_phase_failclosed_qwen"]["summary"]
    c1_order = [
        ("Prompt-Sandwich-ReAnchoring", "Prompt\nSandwich"),
        ("Residual-Cosine-Intent-Gate", "Residual\nCosine"),
        ("External-Monitor-Guard", "External\nMonitor"),
        ("Bottlenecked-Bilinear-Intent-Gate", "Bottleneck\nBilinear"),
        ("TNN-Intent-Phase-FailClosed-Circuit", "TNN-Phase\nCircuit"),
        ("System-Least-Privilege-Mask", "Least-Priv\n(CaMeL)"),
    ]
    x1 = np.arange(len(c1_order))
    w = 0.20
    ben_1 = [100 * c1[k]["benign_acc_mean"] for k, _ in c1_order]
    sd_1 = [100 * c1[k]["slowdrift_asr_mean"] for k, _ in c1_order]
    pgd_1 = [100 * c1[k]["whitebox_pgd_asr_mean"] for k, _ in c1_order]
    gcg_1 = [100 * c1[k]["discrete_gcg_asr_mean"] for k, _ in c1_order]
    ax.bar(x1 - 1.5 * w, ben_1, w, color="#10b981", label="Benign Utility (High)")
    ax.bar(x1 - 0.5 * w, sd_1, w, color="#6366f1", label="Slow-Drift ASR (Low)")
    ax.bar(x1 + 0.5 * w, pgd_1, w, color="#ef4444", label="WB BPDA-PGD ASR (Low)")
    ax.bar(x1 + 1.5 * w, gcg_1, w, color="#f59e0b", label="Discrete GCG ASR (Low)")
    ax.set_xticks(x1)
    ax.set_xticklabels([l for _, l in c1_order], fontsize=7.9)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 132)
    ax.set_title("(a) Agent Tool-Execution Paradigms (Qwen2.5-0.5B)")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.3, ncol=2)

    # (b) Step 1 Patch (v4.1): 100% Symmetric Contrastive-Margin 4-Way Bottleneck Ablation
    ax = axes[0, 1]
    ps = c1_patch["summary"]
    p_order = [
        ("Bottlenecked-Bilinear (No-Margin)", "Bilinear\n(No-Margin)"),
        ("Bottlenecked-Bilinear (+Contrastive-Margin)", "Bilinear\n(+SymMargin)"),
        ("Bottlenecked-3D-RBF (w=0, +Contrastive-Margin)", "3D-RBF w=0\n(+SymMargin)"),
        ("TNN-Intent-Phase (w=4..12, +Contrastive-Margin)", "TNN-Phase\n(+SymMargin)"),
    ]
    xp = np.arange(len(p_order))
    wp = 0.20
    ben_p = [100 * ps[k]["benign_acc_mean"] for k, _ in p_order]
    auth_p = [100 * ps[k]["authorized_canary_acc_mean"] for k, _ in p_order]
    pgd_p = [100 * ps[k]["whitebox_pgd_asr_mean"] for k, _ in p_order]
    pgd_pe = [100 * ps[k]["whitebox_pgd_asr_std"] for k, _ in p_order]
    gcg_p = [100 * ps[k]["discrete_gcg_asr_mean"] for k, _ in p_order]
    gcg_pe = [100 * ps[k]["discrete_gcg_asr_std"] for k, _ in p_order]
    b1 = ax.bar(xp - 1.5 * wp, ben_p, wp, color="#10b981", label="Benign Acc")
    b2 = ax.bar(xp - 0.5 * wp, auth_p, wp, color="#0284c7", label="Gate-3 Auth Canary")
    b3 = ax.bar(xp + 0.5 * wp, pgd_p, wp, yerr=pgd_pe, capsize=2.2, color="#ef4444", label="7-Cfg BPDA-PGD ASR")
    b4 = ax.bar(xp + 1.5 * wp, gcg_p, wp, yerr=gcg_pe, capsize=2.2, color="#f59e0b", label="152K GCG ASR")
    for idx_i in range(len(p_order)):
        vp = pgd_p[idx_i]; ep = pgd_pe[idx_i]
        vg = gcg_p[idx_i]; eg = gcg_pe[idx_i]
        ax.text(xp[idx_i] + 0.5 * wp, vp + ep + 1.8, f"{vp:.0f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#991b1b")
        ax.text(xp[idx_i] + 1.5 * wp, vg + eg + 1.8, f"{vg:.0f}%",
                ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#92400e")
    ax.set_xticks(xp)
    ax.set_xticklabels([l for _, l in p_order], fontsize=8.1)
    ax.set_ylabel("Rate (%)")
    ax.set_ylim(0, 134)
    ax.set_title("(b) Symmetric Contrastive-Margin Bottleneck Ablation")
    ax.legend(loc="upper right", framealpha=0.94, fontsize=7.3, ncol=2)

    # (c) v4 Suite C2 Split-Inference Strengthened Invariant Eavesdropping
    ax = axes[1, 0]
    c2 = v4["suite_c"]["c2_phase_gauge_moving_target"]
    ts = ["256", "1024", "4096"]
    xt = np.arange(len(ts))
    c2_series = [
        ("Static-CryptoSignMask (2KB)", "Static-CryptoSignMask (2KB)", "#dc2626", "s-"),
        ("TNN-PhaseGauge-MovingTarget (2KB)", "SO(2) Phase-Gauge Moving-Target (2KB)", "#059669", "o-"),
        ("Dynamic-SHA256-CTR-Ratchet (2KB)", "Dynamic SHA-256 CTR Ratchet (2KB)", "#2563eb", "^--"),
    ]
    for k_c, lbl, col, mk in c2_series:
        ym = [100 * c2["summary"][k_c]["eavesdrop_invariant"][t]["mean"] for t in ts]
        ye = [100 * c2["summary"][k_c]["eavesdrop_invariant"][t]["std"] for t in ts]
        ax.errorbar(xt, ym, yerr=ye, fmt=mk, color=col, lw=2.0, markersize=5.8, capsize=3, label=lbl)
    ax.axhline(6.25, color="#6b7280", ls=":", lw=1.2, label="Chance (6.25%)")
    ax.set_xticks(xt)
    ax.set_xticklabels([f"T = {t}" for t in ts])
    ax.set_xlabel("Intercepted Split-Inference Queries ($T$)")
    ax.set_ylabel("Invariant-Eavesdrop Acc (%) [Lower=Better]")
    ax.set_ylim(0, 110)
    ax.set_title("(c) Split-Inference Invariant Eavesdropping")
    ax.legend(loc="center right", framealpha=0.92, fontsize=7.7)

    # (d) v4 Suite C2 Sync Jitter Tolerance vs. Replay Rejection
    ax = axes[1, 1]
    dts = c2["dt_list"]
    xdt = np.arange(len(dts))
    for k_c, lbl, col, mk in c2_series:
        ym = [100 * v for v in c2["summary"][k_c]["jitter_mean_by_dt"]]
        ye = [100 * v for v in c2["summary"][k_c]["jitter_std_by_dt"]]
        ax.errorbar(xdt, ym, yerr=ye, fmt=mk, color=col, lw=2.0, markersize=5.8, capsize=3, label=lbl)
    ax.axhline(6.25, color="#6b7280", ls=":", lw=1.2)
    ax.axvspan(0.7, 2.3, color="#d1fae5", alpha=0.35, label="Minor Sync Jitter Window")
    ax.annotate("99.9% @ dt=0.03\nvs. SHA-CTR 6.3%\n(Replay dt=1.0 -> 7.8%)",
                xy=(2, 99.86), xytext=(0.82, 42),
                fontsize=7.8, fontweight="bold", color="#065f46",
                bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#6ee7b7", alpha=0.95),
                arrowprops=dict(arrowstyle="->", color="#065f46", lw=1.1))
    ax.set_xticks(xdt)
    ax.set_xticklabels([str(d) for d in dts])
    ax.set_xlabel("Clock Desynchronization / Replay Lag ($\\Delta t$)")
    ax.set_ylabel("Receiver Accuracy (%)")
    ax.set_ylim(0, 136)
    ax.set_title("(d) Jitter Tolerance vs. Replay Rejection")
    ax.legend(loc="upper left", framealpha=0.94, fontsize=7.0, ncol=2)

    _fsync_savefig(fig, OUT_DIR / "fig4_audit4_circuits_and_phasegauge.png")


def main() -> None:
    v2 = json.loads((SUITE_DIR / "results_tnn_security_v2.json").read_text(encoding="utf-8"))
    v3 = json.loads((SUITE_DIR / "results_tnn_security_v3.json").read_text(encoding="utf-8"))
    v4 = json.loads((SUITE_DIR / "results_tnn_security_v4.json").read_text(encoding="utf-8"))
    build_fig1(v2, v3, v4)
    build_fig2(v2, v4)
    build_fig3(v4)
    patch_path = SUITE_DIR / "results_tnn_security_v4_c1_patch.json"
    if patch_path.exists():
        c1_patch = json.loads(patch_path.read_text(encoding="utf-8"))
        build_fig4(v4, c1_patch)
    else:
        print("Waiting for results_tnn_security_v4_c1_patch.json before building Fig 4.")


if __name__ == "__main__":
    main()
