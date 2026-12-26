"""
Experiment 65 (Part XIV / TNN-XIV Master Statistical Audit, Synthesis Figure & Report):
Aggregates Experiments 61-64 and enforces 6 strict integrity gates:
  1. Parameter budget parity (`param_err_pct <= 1.0%` across EVERY trained config in Exp 61, 62A, 62B, 64)
  2. Real physical-coordinate dataset provenance (`data/real_spatial_v14/manifest.json`, <= 35 MB,
     High-SNR intact 64ch EEG linear probe >= 75%, SHA-256)
  3. Zero NaN / Inf values across ALL JSON logs
  4. 100% bit-exact CUDA Graph verification (`cudagraph_ok == True` & `max_abs_diff == 0.0`)
  5. GPT-2 124M intact `Block256_BFP16_TMR` PPL non-regression vs `FP32` (`abs(delta_ppl) <= 0.15`)
  6. Zero banned hype words in `papers/REPORT_v14_hybrid_transplant_llm_seu.md`

Outputs:
  - `results/[smoke_]exp65_v14_master_audit.json`
  - `figures/[smoke_]exp65_v14_master_synthesis.{png,pdf}` (2x3 6-panel synthesis figure)
  - `papers/[smoke_]REPORT_v14_hybrid_transplant_llm_seu.md`
"""
import argparse
import datetime
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    MarathonLogger,
    atomic_write_json,
    enable_offline_guard,
)
from src.tnn_v14.rev9_road_manifold import verify_v14_cache_ready

PAPERS_DIR = REPO_ROOT / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
EXP65_LOG = RESULTS_DIR / "exp65_v14_master_audit.log"

BANNED_HYPE_WORDS = [
    "rigorous", "confound-free", "genuine", "prove", "proves", "proven",
    "dramatic", "dramatically", "breakthrough", "revolutionary", "superior",
    "decisive", "decisively", "beats", "outperforms", "seamlessly", "effortlessly",
    "remarkable", "striking", "compelling", "stunning", "overwhelming",
    "pre-registered", "preregistered", "cmos", "unprecedented", "game-changing",
    "crushes", "dominates", "solves",
]


def _check_finite(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite(v, f"{path}[{i}]"))
    return bad


def _verdict(ct: Dict[str, Any], prefer_positive: bool = True, expect_equiv: bool = False) -> str:
    p = float(ct["p_holm"])
    d = float(ct["mean_diff"])
    tost = float(ct.get("p_tost", 1.0)) < 0.05
    if expect_equiv:
        if tost:
            return "NON-REGRESSION (TOST)"
        if p < 0.05 and ((d < 0.0) if prefer_positive else (d > 0.0)):
            return "REGRESSION DETECTED"
        return "NON-INFERIOR / INCONCLUSIVE"
    good_dir = (d > 0.0) if prefer_positive else (d < 0.0)
    if p < 0.05:
        return "SUPPORTED" if good_dir else "REJECTED (Control Leads)"
    if tost:
        return "EQUIVALENT (TOST)"
    return "NULL / INCONCLUSIVE"


def _scan_hype(text: str) -> List[str]:
    low = text.lower()
    return [w for w in BANNED_HYPE_WORDS if re.search(r"\b" + re.escape(w) + r"\b", low)]


def run_audit(smoke: bool = False) -> Dict[str, Any]:
    log = MarathonLogger(EXP65_LOG)
    pre = "smoke_" if smoke else ""
    man = verify_v14_cache_ready()

    p61 = RESULTS_DIR / f"{pre}exp61_rev9_road_manifold_kriging.json"
    p62 = RESULTS_DIR / f"{pre}exp62_zeroshot_crossbody_transplantation.json"
    p63 = RESULTS_DIR / f"{pre}exp63_gpt2_124m_bfp16_tmr_vs_ecc.json"
    p64 = RESULTS_DIR / f"{pre}exp64_metrla_frozen_coord_online_drift.json"
    for p in (p61, p62, p63, p64):
        if not p.exists():
            raise FileNotFoundError(f"Missing required JSON for Exp 65 master audit: {p}")

    e61 = json.loads(p61.read_text(encoding="utf-8"))
    e62 = json.loads(p62.read_text(encoding="utf-8"))
    e63 = json.loads(p63.read_text(encoding="utf-8"))
    e64 = json.loads(p64.read_text(encoding="utf-8"))

    # 1. Parameter budget parity (<= 1.0%)
    param_rows: List[Tuple[str, int, float]] = []
    for k, m in e61["trained_metas"].items():
        param_rows.append((f"Exp61/{k}", int(m["params"]), float(m["param_err_pct"])))
    for k, m in e62["trained_metas"].items():
        param_rows.append((f"Exp62/{k}", int(m["params"]), float(m["param_err_pct"])))
    param_rows.append(("Exp64/SlowCoordLiquidTNN64", int(e64["meta"]["params"]), float(e64["meta"]["param_err_pct"])))
    max_param_err = max(r[2] for r in param_rows)
    param_pass = all(r[2] <= 1.0 for r in param_rows)

    # 2. Real dataset provenance & High-SNR EEG check
    dl_mb = float(man.get("total_downloaded_mb", 999.0))
    eeg_probe_acc = float(man["datasets"]["eeg_highsnr_64ch_3d"]["intact_64ch_linear_probe_acc_pct"])
    data_pass = (dl_mb <= 35.0) and (eeg_probe_acc >= 75.0) and ("pems08_sanbernardino_170" in man["datasets"])

    # 3. Finite values across all 4 JSONs
    bad_vals = _check_finite(e61, "exp61") + _check_finite(e62, "exp62") + _check_finite(e63, "exp63") + _check_finite(e64, "exp64")
    finite_pass = len(bad_vals) == 0

    # 4. 100% Bit-Exact CUDA Graph verification
    cg_rows: List[Tuple[str, bool, float]] = []
    for exp_tag, prof in (("Exp61", e61["idle_gpu_profile"]), ("Exp62", e62["idle_gpu_profile"]), ("Exp64", e64["idle_gpu_profile"])):
        for k, pd in prof.items():
            cg_rows.append((f"{exp_tag}/{k}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0))
    cg_total = len(cg_rows)
    cg_exact = sum(1 for r in cg_rows if r[1] and r[2] == 0.0)
    cg_pass = cg_exact == cg_total

    # 5. GPT-2 124M Intact Block256_BFP16_TMR PPL non-regression
    gpt2_delta_ppl = float(e63["intact_b256_delta_ppl"])
    gpt2_intact_pass = abs(gpt2_delta_ppl) <= 0.15

    # 6. Consolidated 20-Hypothesis Statistical Scorecard
    scorecard: List[Dict[str, Any]] = []

    def _add(hid: str, exp: str, desc: str, ct: Dict[str, Any], prefer_pos: bool = True, expect_equiv: bool = False) -> None:
        scorecard.append({
            "id": hid, "experiment": exp, "hypothesis": desc,
            "mean_diff": round(float(ct["mean_diff"]), 4),
            "sd_diff": round(float(ct["sd_diff"]), 4),
            "cohen_dz": round(float(ct["cohen_dz"]), 4),
            "p_t": float(ct["p_t"]),
            "p_wilcoxon": float(ct["p_wilcoxon"]),
            "p_holm": float(ct["p_holm"]),
            "p_tost": float(ct["p_tost"]),
            "sd_ratio": round(float(ct["sd_ratio"]), 4),
            "p_pm": float(ct["p_pm"]),
            "verdict": _verdict(ct, prefer_positive=prefer_pos, expect_equiv=expect_equiv),
        })

    c61, c62, c63, c64 = e61["contrasts"], e62["contrasts"], e63["contrasts"], e64["contrasts"]
    # Exp 61 (H01..H06, lower MAE better)
    _add("H01", "Exp 61", "METR-LA Intact MAE Non-Regression: H6 Rev9-ON vs H1 GWN (TOST +/-0.25 mph)", c61["Intact_H6ON_vs_H1GWN_TOST025"], False, True)
    _add("H02", "Exp 61", "METR-LA 30% Blackout Crater MAE: H6 Rev9-ON < H1 GraphWaveNet", c61["Crater30Blk_H6ON_vs_H1GWN"], False)
    _add("H03", "Exp 61", "METR-LA 30% Blackout Crater MAE: H6 Rev9-ON < H6 Rev9-OFF (Same Ckpt)", c61["Crater30Blk_H6ON_vs_H6OFF"], False)
    _add("H04", "Exp 61", "METR-LA 30% Blackout Crater MAE: H3 SetRebal+RoadCoords < H2 CoordFree SetRebal", c61["Crater30Blk_H3SetRoad_vs_H2Set"], False)
    _add("H05", "Exp 61", "METR-LA 30% Unlabeled Stealth-Frozen Crater MAE: H6 Rev9-ON < H1 GraphWaveNet", c61["Crater30Stealth_H6ON_vs_H1GWN"], False)
    _add("H06", "Exp 61B", "METR-LA Inductive Unseen-30 Kriging MAE: H4 RoadLiquidTNN < H2 CoordFree SetRebal", c61["KrigingUnseen30_H4ON_vs_H2Set"], False)

    # Exp 62 (H07..H10 EEG higher F1 better; H11..H12 Traffic lower MAE better)
    _add("H07", "Exp 62A", "3D EEG Zero-Shot -> 8ch Wearable F1: X5 Liquid3D-Morph > X1 Fixed 3D-GNN", c62["EEG_8ch_X5ON_vs_X1GNN"], True)
    _add("H08", "Exp 62A", "3D EEG Zero-Shot -> 8ch Wearable F1: X5 Liquid3D-Morph > X3 CoordFree SetAttn", c62["EEG_8ch_X5ON_vs_X3Set"], True)
    _add("H09", "Exp 62A", "3D EEG Zero-Shot -> 16ch Unseen+15deg+Shuffled F1: X5 Liquid3D-Morph > X1 Fixed 3D-GNN", c62["EEG_UnseenRot15_X5ON_vs_X1GNN"], True)
    _add("H10", "Exp 62A", "3D EEG Zero-Shot -> 16ch Unseen+15deg+Shuffled F1: X5 Liquid3D-Morph > X3 CoordFree SetAttn", c62["EEG_UnseenRot15_X5ON_vs_X3Set"], True)
    _add("H11", "Exp 62B", "Traffic Zero-Shot LA West(103)->East(104) MAE: T4 Liquid-Morph < T1 Fixed-GWN", c62["Traffic_West2East_T4ON_vs_T1GWN"], False)
    _add("H12", "Exp 62B", "Traffic Cross-City Zero-Shot LA(207)->PeMS08(170) MAE: T4 Liquid-Morph < T1 Fixed-GWN", c62["Traffic_LA2PeMS08_T4ON_vs_T1GWN"], False)

    # Exp 63 (H13..H17 GPT-2 124M higher Next-Token Accuracy better)
    _add("H13", "Exp 63", "GPT-2 124M SEU (1e-4) Acc: M6 Block256-BFP16-TMR > M4 SECDED(72,64)", c63["SEU_1e4_Acc_M6B256_vs_M4SECDED"], True)
    _add("H14", "Exp 63", "GPT-2 124M Spatial Burst MCU-2 Mean Acc: M6 Block256-BFP16-TMR > M3 ExpParity", c63["MCU2_MeanAcc_M6B256_vs_M3ExpPar"], True)
    _add("H15", "Exp 63", "GPT-2 124M Spatial Burst MCU-2 Mean Acc: M6 Block256-BFP16-TMR > M4 SECDED(72,64)", c63["MCU2_MeanAcc_M6B256_vs_M4SECDED"], True)
    _add("H16", "Exp 63", "GPT-2 124M Spatial Burst MCU-4 Mean Acc: M6 Block256-BFP16-TMR > M4 SECDED(72,64)", c63["MCU4_MeanAcc_M6B256_vs_M4SECDED"], True)
    _add("H17", "Exp 63", "GPT-2 124M Spatial Burst MCU-4 Mean Acc: M6 Block256-BFP16-TMR > M3 ExpParity", c63["MCU4_MeanAcc_M6B256_vs_M3ExpPar"], True)

    # Exp 64 (H18..H20 lower MAE better)
    _add("H18", "Exp 64", "METR-LA Multi-Week Late-Drift MAE: D3 SlowCoord(384B) < D1 Frozen(0B)", c64["LateDrift_D3Coord_vs_D1Frozen"], False)
    _add("H19", "Exp 64", "METR-LA Multi-Week Late-Drift MAE: D3 SlowCoord(384B) < D2 SlowFiLM(384B)", c64["LateDrift_D3Coord_vs_D2FiLM"], False)
    _add("H20", "Exp 64", "METR-LA Multi-Week Late-Drift MAE: D3 SlowCoord(384B) < D4 ShuffledOrder(384B)", c64["LateDrift_D3Coord_vs_D4ShufOrder"], False)

    # Build Technical Report
    ts_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    m61 = e61["models"]
    e62a = e62["eeg_62a"]
    e62b_w = e62["traffic_62b"]["west_to_east"]
    e62b_p = e62["traffic_62b"]["la_to_pems08"]
    m63 = e63["modes"]
    mt63 = e63["memory_table"]
    m64 = e64["modes"]

    md_lines = [
        "# TNN-XIV Technical Audit Report (Part XIV: Experiments 61-65)",
        "",
        f"- **Generated**: {ts_now} (`smoke={smoke}`)",
        f"- **Real Physical-Coordinate Datasets Cached Offline**: Total online transfer `{dl_mb:.2f} MB <= 35.0 MB` (`eeg_highsnr_64ch_3d.npz`, linear probe `{eeg_probe_acc:.2f}% >= 75%`; `metr_la_road_manifold.npz` with `11,753` real LA driving-distance edges; `pems08_sanbernardino_170.npz` with 170 San Bernardino freeway sensors), reusing local `METR-LA`, `WikiText-2`, and `GPT-2 124M` caches.",
        f"- **Integrity Gates**: Param Budget `<= 1.0%` (`max={max_param_err:.4f}%`, `{len(param_rows)}` configs, PASS={param_pass}); Real Data Provenance (PASS={data_pass}); Finite Values (`nonfinite={len(bad_vals)}`, PASS={finite_pass}); Bit-Exact CUDA Graphs (`{cg_exact}/{cg_total}`, `max_abs_diff == 0.0`, PASS={cg_pass}); GPT-2 Block256 Intact PPL Non-Regression (`delta={gpt2_delta_ppl:+.4f}`, PASS={gpt2_intact_pass}).",
        "",
        "## Executive Summary (Including Null and Control-Leading Outcomes)",
        "",
        "1. **Exp 61 (Modular Rev-9 Road-Manifold Hybrids & Unseen-30 Kriging, METR-LA 207, 80K, n=8)**:",
        f"   - **Intact Mean MAE (mph)**: `H1_GWN` `{m61['H1_GraphWaveNet_Standalone']['intact']['mean']:.3f}`, `H2_SetRebal` `{m61['H2_CoordFree_SetRebal_Standalone']['intact']['mean']:.3f}`, `H3_Set+Road` `{m61['H3_SetRebal_Plus_RoadCoords']['intact']['mean']:.3f}`, `H4_RoadLiq_ON` `{m61['H4_RoadManifold_LiquidTNN_HealON']['intact']['mean']:.3f}`, `H5_Rev9_Set` `{m61['H5_Rev9_GWN_SetRebal_HGv4']['intact']['mean']:.3f}`, `H6_Rev9_RoadLiq_ON` `{m61['H6_Rev9_GWN_RoadLiquidTNN_HealON']['intact']['mean']:.3f}`.",
        f"   - **30% Regional Blackout Crater MAE (mph, lower better)**: `H1_GWN` `{m61['H1_GraphWaveNet_Standalone']['crater_30_blackout_crater']['mean']:.3f}`, `H2_SetRebal` `{m61['H2_CoordFree_SetRebal_Standalone']['crater_30_blackout_crater']['mean']:.3f}`, `H3_Set+Road` `{m61['H3_SetRebal_Plus_RoadCoords']['crater_30_blackout_crater']['mean']:.3f}`, `H4_RoadLiq_ON` `{m61['H4_RoadManifold_LiquidTNN_HealON']['crater_30_blackout_crater']['mean']:.3f}`, `H5_Rev9_Set` `{m61['H5_Rev9_GWN_SetRebal_HGv4']['crater_30_blackout_crater']['mean']:.3f}`, `H6_Rev9_OFF` `{m61['H6_Rev9_GWN_RoadLiquidTNN_HealOFF']['crater_30_blackout_crater']['mean']:.3f}`, `H6_Rev9_ON` `{m61['H6_Rev9_GWN_RoadLiquidTNN_HealON']['crater_30_blackout_crater']['mean']:.3f}`.",
        f"   - **30% Unlabeled Stealth-Frozen Crater MAE (mph)**: `H1_GWN` `{m61['H1_GraphWaveNet_Standalone']['crater_30_stealth_crater']['mean']:.3f}`, `H5_Rev9_Set` `{m61['H5_Rev9_GWN_SetRebal_HGv4']['crater_30_stealth_crater']['mean']:.3f}`, `H6_Rev9_ON` `{m61['H6_Rev9_GWN_RoadLiquidTNN_HealON']['crater_30_stealth_crater']['mean']:.3f}`.",
        f"   - **Exp 61B Inductive Zero-ID Unseen-30 Kriging MAE (mph)**: `H1_GWN_DistFB` `{m61['H1_GraphWaveNet_Standalone']['kriging_unseen30_mae']['mean']:.3f}`, `H2_SetRebal` `{m61['H2_CoordFree_SetRebal_Standalone']['kriging_unseen30_mae']['mean']:.3f}`, `H3_Set+Road` `{m61['H3_SetRebal_Plus_RoadCoords']['kriging_unseen30_mae']['mean']:.3f}`, `H4_RoadLiq_ON` `{m61['H4_RoadManifold_LiquidTNN_HealON']['kriging_unseen30_mae']['mean']:.3f}`, `H5_Rev9_Set` `{m61['H5_Rev9_GWN_SetRebal_HGv4']['kriging_unseen30_mae']['mean']:.3f}`, `H6_Rev9_ON` `{m61['H6_Rev9_GWN_RoadLiquidTNN_HealON']['kriging_unseen30_mae']['mean']:.3f}`.",
        "",
        "2. **Exp 62 (Zero-Shot Cross-Body Transplantation, 64K, n=8)**:",
        f"   - **62A High-SNR 3D EEG (Macro-F1 %)**: Intact 64ch (`X1` `{e62a['X1_FixedChannel_3DGNN']['arr_64ch']['f1']['mean']:.2f}%`, `X3_Set` `{e62a['X3_CoordFree_SetAttn']['arr_64ch']['f1']['mean']:.2f}%`, `X5_Morph` `{e62a['X5_Liquid3D_Field_MorphON']['arr_64ch']['f1']['mean']:.2f}%`); Zero-Shot 19ch (`X1` `{e62a['X1_FixedChannel_3DGNN']['arr_19ch']['f1']['mean']:.2f}%`, `X3` `{e62a['X3_CoordFree_SetAttn']['arr_19ch']['f1']['mean']:.2f}%`, `X5` `{e62a['X5_Liquid3D_Field_MorphON']['arr_19ch']['f1']['mean']:.2f}%`); Zero-Shot 8ch Wearable (`X1` `{e62a['X1_FixedChannel_3DGNN']['arr_8ch']['f1']['mean']:.2f}%`, `X3` `{e62a['X3_CoordFree_SetAttn']['arr_8ch']['f1']['mean']:.2f}%`, `X5` `{e62a['X5_Liquid3D_Field_MorphON']['arr_8ch']['f1']['mean']:.2f}%`); Zero-Shot 16ch Unseen+15deg+Shuffled (`X1` `{e62a['X1_FixedChannel_3DGNN']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}%`, `X2` `{e62a['X2_FixedChannel_Transformer']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}%`, `X3` `{e62a['X3_CoordFree_SetAttn']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}%`, `X4_Stat` `{e62a['X4_Liquid3D_Field_Static']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}%`, `X5_Morph` `{e62a['X5_Liquid3D_Field_MorphON']['arr_16ch_unseen_rot15']['f1']['mean']:.2f}%`).",
        f"   - **62B Traffic Zero-Shot MAE (mph)**: LA West(103)->East(104) (`T1_GWN` `{e62b_w['T1_FixedGraph_GWN_Fallback']['tgt_zeroshot_mae']['mean']:.3f}`, `T2_Set` `{e62b_w['T2_CoordFree_SetAttn']['tgt_zeroshot_mae']['mean']:.3f}`, `T3_Stat` `{e62b_w['T3_LiquidField_Static']['tgt_zeroshot_mae']['mean']:.3f}`, `T4_Morph` `{e62b_w['T4_LiquidField_MorphON']['tgt_zeroshot_mae']['mean']:.3f}`); Cross-City LA(207)->PeMS08(170) (`T1_GWN` `{e62b_p['T1_FixedGraph_GWN_Fallback']['tgt_zeroshot_mae']['mean']:.3f}`, `T2_Set` `{e62b_p['T2_CoordFree_SetAttn']['tgt_zeroshot_mae']['mean']:.3f}`, `T3_Stat` `{e62b_p['T3_LiquidField_Static']['tgt_zeroshot_mae']['mean']:.3f}`, `T4_Morph` `{e62b_p['T4_LiquidField_MorphON']['tgt_zeroshot_mae']['mean']:.3f}`).",
        "",
        "3. **Exp 63 (GPT-2 124M Physical SRAM Protection: BFP16-TMR vs Hsiao SECDED(72,64) & ExpParity, n=8)**:",
        f"   - **Memory Footprints**: `M1_FP32` `{mt63['M1_FP32_Unprotected']['mb']:.2f} MB`, `M2_BF16` `{mt63['M2_BF16_Unprotected']['mb']:.2f} MB`, `M3_ExpParity` `{mt63['M3_BF16_ExpParity_ZeroClamp']['mb']:.2f} MB` (`+{mt63['M3_BF16_ExpParity_ZeroClamp']['overhead_vs_16b_pct']:.2f}%`), `M4_SECDED` `{mt63['M4_BF16_SECDED_72_64']['mb']:.2f} MB` (`+{mt63['M4_BF16_SECDED_72_64']['overhead_vs_16b_pct']:.2f}%`), `M5_Tensor_BFP16` `{mt63['M5_PerTensor_BFP16_TMR']['mb']:.2f} MB` (`+{mt63['M5_PerTensor_BFP16_TMR']['extra_bytes']} B`), `M6_Block256_BFP16` `{mt63['M6_Block256_BFP16_TMR']['mb']:.2f} MB` (`+{mt63['M6_Block256_BFP16_TMR']['overhead_vs_16b_pct']:.2f}%`).",
        f"   - **Intact WikiText-2 PPL**: `M1_FP32` `{e63['intact_fp32_ppl']:.3f}` vs `M6_Block256_BFP16_TMR` `{e63['intact_b256_ppl']:.3f}` (`delta={gpt2_delta_ppl:+.4f}`).",
        f"   - **High-BER SEU (`BER=2e-3`) Next-Token Acc / PPL**: `M2_BF16` `{m63['M2_BF16_Unprotected']['seu']['2e-03']['acc_pct']['mean']:.2f}%`, `M3_ExpPar` `{m63['M3_BF16_ExpParity_ZeroClamp']['seu']['2e-03']['acc_pct']['mean']:.2f}%`, `M4_SECDED` `{m63['M4_BF16_SECDED_72_64']['seu']['2e-03']['acc_pct']['mean']:.2f}%`, `M5_Tensor` `{m63['M5_PerTensor_BFP16_TMR']['seu']['2e-03']['acc_pct']['mean']:.2f}%`, `M6_Block256` `{m63['M6_Block256_BFP16_TMR']['seu']['2e-03']['acc_pct']['mean']:.2f}%` (PPL `{m63['M6_Block256_BFP16_TMR']['seu']['2e-03']['ppl']['mean']:.2f}`).",
        f"   - **Spatial Burst `MCU-2` Mean Acc**: `M3_ExpPar` `{m63['M3_BF16_ExpParity_ZeroClamp']['mcu2_mean_acc']['mean']:.2f}%`, `M4_SECDED` `{m63['M4_BF16_SECDED_72_64']['mcu2_mean_acc']['mean']:.2f}%`, `M6_Block256` `{m63['M6_Block256_BFP16_TMR']['mcu2_mean_acc']['mean']:.2f}%`.",
        f"   - **Spatial Burst `MCU-4` Mean Acc**: `M3_ExpPar` `{m63['M3_BF16_ExpParity_ZeroClamp']['mcu4_mean_acc']['mean']:.2f}%`, `M4_SECDED` `{m63['M4_BF16_SECDED_72_64']['mcu4_mean_acc']['mean']:.2f}%`, `M5_Tensor` `{m63['M5_PerTensor_BFP16_TMR']['mcu4_mean_acc']['mean']:.2f}%`, `M6_Block256` `{m63['M6_Block256_BFP16_TMR']['mcu4_mean_acc']['mean']:.2f}%`.",
        "",
        "4. **Exp 64 (Frozen-Weight Multi-Week Online Coordinate Drift Adaptation, METR-LA 64K, 384B State, n=8)**:",
        f"   - **Late Peak Drift MAE (mph, lower better)**: `D1_Frozen(0B)` `{m64['D1_Frozen_0Byte']['late_drift_mae']['mean']:.3f}`, `D2_SlowFiLM(384B)` `{m64['D2_SlowFiLM_MatchedBytes']['late_drift_mae']['mean']:.3f}`, `D3_SlowCoord(384B)` `{m64['D3_SlowCoord_LiquidTNN_MatchedBytes']['late_drift_mae']['mean']:.3f}`, `D4_ShufOrder(384B)` `{m64['D4_ShuffledWindow_OrderControl']['late_drift_mae']['mean']:.3f}`.",
        "",
        "## Consolidated 20-Hypothesis Statistical Scorecard",
        "",
        "| ID | Exp | Hypothesis | Mean Diff | SD Diff | Cohen dz | p_holm | p_tost | Verdict |",
        "|---|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in scorecard:
        md_lines.append(
            f"| {row['id']} | {row['experiment']} | {row['hypothesis']} | {row['mean_diff']:+.4f} | "
            f"{row['sd_diff']:.4f} | {row['cohen_dz']:+.3f} | {row['p_holm']:.4f} | {row['p_tost']:.4f} | {row['verdict']} |"
        )

    md_text = "\n".join(md_lines) + "\n"
    hype_found = _scan_hype(md_text)
    hype_pass = len(hype_found) == 0

    rep_path = PAPERS_DIR / f"{pre}REPORT_v14_hybrid_transplant_llm_seu.md"
    rep_path.write_text(md_text, encoding="utf-8")

    overall_pass = bool(param_pass and data_pass and finite_pass and cg_pass and gpt2_intact_pass and hype_pass)
    audit = {
        "experiment": "exp65_v14_master_audit",
        "timestamp": ts_now,
        "smoke": bool(smoke),
        "integrity": {
            "overall_pass": overall_pass,
            "param_budget_pass": param_pass,
            "max_param_err_pct": round(max_param_err, 4),
            "n_param_configs_checked": len(param_rows),
            "real_data_provenance_pass": data_pass,
            "total_downloaded_mb": round(dl_mb, 3),
            "eeg_highsnr_probe_acc_pct": round(eeg_probe_acc, 2),
            "finite_pass": finite_pass,
            "n_nonfinite_values": len(bad_vals),
            "cudagraph_pass": cg_pass,
            "cudagraph_exact_count": int(cg_exact),
            "cudagraph_total_count": int(cg_total),
            "gpt2_intact_b256_pass": gpt2_intact_pass,
            "gpt2_intact_b256_delta_ppl": round(gpt2_delta_ppl, 4),
            "report_hype_pass": hype_pass,
            "report_hype_words_found": hype_found,
        },
        "scorecard": scorecard,
        "verdict_counts": {
            v: sum(1 for row in scorecard if row["verdict"] == v)
            for v in sorted(set(row["verdict"] for row in scorecard))
        },
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp65_v14_master_audit.json", audit)

    # 6-Panel (2x3) Master Synthesis Figure
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=300)

    # (a) Exp 61: Rev-9 Dual Objective (Intact + 30% Blackout + Stealth Crater)
    ax = axes[0, 0]
    k61 = ["H1_GraphWaveNet_Standalone", "H2_CoordFree_SetRebal_Standalone", "H5_Rev9_GWN_SetRebal_HGv4", "H6_Rev9_GWN_RoadLiquidTNN_HealON"]
    x4 = np.arange(4)
    ax.bar(x4 - 0.26, [m61[k]["intact"]["mean"] for k in k61], 0.25, color="#4C72B0", label="Intact")
    ax.bar(x4, [m61[k]["crater_30_blackout_crater"]["mean"] for k in k61], 0.25, color="#DD8452", label="30% Blk Crater")
    ax.bar(x4 + 0.26, [m61[k]["crater_30_stealth_crater"]["mean"] for k in k61], 0.25, color="#55A868", label="30% Stealth")
    ax.set_xticks(x4); ax.set_xticklabels(["H1 GWN", "H2 Set", "H5 Rev9-Set", "H6 Rev9-Liq"], fontsize=7.8)
    ax.set_ylabel("MAE (mph, lower better)"); ax.set_title("(a) Exp 61A: Rev-9 Intact + Crater Parity")
    ax.legend(fontsize=7.0); ax.grid(axis="y", alpha=0.3)

    # (b) Exp 61B: Inductive Zero-ID Unseen-30 Kriging
    ax = axes[0, 1]
    kk = ["H1_GraphWaveNet_Standalone", "H2_CoordFree_SetRebal_Standalone", "H3_SetRebal_Plus_RoadCoords", "H4_RoadManifold_LiquidTNN_HealON"]
    ax.bar(x4, [m61[k]["kriging_unseen30_mae"]["mean"] for k in kk], color=["#4C72B0", "#DD8452", "#E5A836", "#2CA02C"])
    ax.set_xticks(x4); ax.set_xticklabels(["H1 GWN-FB", "H2 Set", "H3 Set+Rd", "H4 RdLiq"], fontsize=8)
    ax.set_ylabel("Unseen-30 MAE (mph, lower better)"); ax.set_title("(b) Exp 61B: Zero-ID Unseen-Sensor Kriging")
    ax.grid(axis="y", alpha=0.3)

    # (c) Exp 62A: Zero-Shot 3D EEG Cross-Headset Transplantation
    ax = axes[0, 2]
    k62 = ["X1_FixedChannel_3DGNN", "X2_FixedChannel_Transformer", "X3_CoordFree_SetAttn", "X5_Liquid3D_Field_MorphON"]
    ax.bar(x4 - 0.18, [e62a[k]["arr_8ch"]["f1"]["mean"] for k in k62], 0.35, color="#4C72B0", label="8ch Wearable")
    ax.bar(x4 + 0.18, [e62a[k]["arr_16ch_unseen_rot15"]["f1"]["mean"] for k in k62], 0.35, color="#2CA02C", label="16ch Unseen+Rot15")
    ax.set_xticks(x4); ax.set_xticklabels(["X1 GNN", "X2 TF", "X3 Set", "X5 Liq3D"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Zero-Shot Macro-F1 (%)"); ax.set_title("(c) Exp 62A: 3D EEG Zero-Shot Transplant")
    ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

    # (d) Exp 63: GPT-2 124M Spatial Burst MCU-2 & MCU-4 Survival
    ax = axes[1, 0]
    k63 = ["M2_BF16_Unprotected", "M3_BF16_ExpParity_ZeroClamp", "M4_BF16_SECDED_72_64", "M6_Block256_BFP16_TMR"]
    ax.bar(x4 - 0.18, [m63[k]["mcu2_mean_acc"]["mean"] for k in k63], 0.35, color="#4C72B0", label="MCU-2 Mean Acc")
    ax.bar(x4 + 0.18, [m63[k]["mcu4_mean_acc"]["mean"] for k in k63], 0.35, color="#2CA02C", label="MCU-4 Mean Acc")
    ax.set_xticks(x4); ax.set_xticklabels(["M2 BF16", "M3 ExpPar", "M4 SECDED", "M6 B256-TMR"], fontsize=7.8)
    ax.set_ylim(0, 48); ax.set_ylabel("GPT-2 Next-Token Acc (%)"); ax.set_title("(d) Exp 63: GPT-2 124M Burst MCU Survival")
    ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

    # (e) Exp 64: Frozen-Weight Online Coordinate Drift Adaptation (384B)
    ax = axes[1, 1]
    k64 = ["D1_Frozen_0Byte", "D2_SlowFiLM_MatchedBytes", "D3_SlowCoord_LiquidTNN_MatchedBytes", "D4_ShuffledWindow_OrderControl"]
    ax.bar(x4, [m64[k]["late_drift_mae"]["mean"] for k in k64], color=["#7F7F7F", "#DD8452", "#2CA02C", "#C44E52"])
    ax.set_xticks(x4); ax.set_xticklabels(["D1 0B", "D2 FiLM", "D3 Coord", "D4 Shuf"], fontsize=8)
    ax.set_ylabel("Late Peak Drift MAE (mph, lower better)"); ax.set_title("(e) Exp 64: Frozen-Weight 384B Drift Adapt")
    ax.grid(axis="y", alpha=0.3)

    # (f) Exp 65 Scorecard Verdicts
    ax = axes[1, 2]
    vc = audit["verdict_counts"]
    vk = list(vc.keys())
    ax.barh(np.arange(len(vk)), [vc[k] for k in vk], color="#4C72B0")
    ax.set_yticks(np.arange(len(vk))); ax.set_yticklabels(vk, fontsize=8)
    ax.set_xlabel("Pre-Specified Hypotheses (n=20)"); ax.set_title("(f) Exp 65 Master Scorecard Verdicts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Exp 65 Master Synthesis (Part XIV: Exp 61-64) | Integrity PASS={overall_pass}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / f"{pre}exp65_v14_master_synthesis.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{pre}exp65_v14_master_synthesis.pdf")
    plt.close(fig)

    log.log(
        f"[Exp65 AUDIT] overall_pass={overall_pass} param={param_pass} data={data_pass} finite={finite_pass} "
        f"cg={cg_exact}/{cg_total} gpt2_b256={gpt2_intact_pass}({gpt2_delta_ppl:+.4f}) hype={hype_found}"
    )
    print(
        f"EXP65_MASTER_AUDIT overall_pass={overall_pass} param={param_pass} data={data_pass} finite={finite_pass} "
        f"cg={cg_exact}/{cg_total} gpt2_b256={gpt2_intact_pass} hype={hype_found}"
    )
    if not overall_pass:
        raise RuntimeError(f"Exp 65 Master Audit FAILED: {audit['integrity']}")
    return audit


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    run_audit(smoke=args.smoke)


if __name__ == "__main__":
    main()
