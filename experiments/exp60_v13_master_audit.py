"""
Experiment 60 (Part XIII / TNN-XIII Master Statistical Audit, Synthesis Figure & Report):
Aggregates Experiments 57-59 and enforces 5 strict integrity gates:
  1. Parameter budget parity (`param_err_pct <= 1.0%` across EVERY trained configuration in Exp 57-59)
  2. Real physical-coordinate dataset provenance (`data/real_spatial_v13/manifest.json`, <= 45 MB, SHA-256)
  3. Zero NaN / Inf values across ALL JSON logs
  4. 100% bit-exact CUDA Graph verification (`cudagraph_ok == True` & `max_abs_diff == 0.0`)
  5. Zero banned hype words in `papers/REPORT_v13_liquid_sensor_and_repair.md`, transparently reporting
     both supported results and any null or control-leading findings!

Outputs:
  - `results/[smoke_]exp60_v13_master_audit.json`
  - `figures/[smoke_]exp60_v13_master_synthesis.{png,pdf}` (2x3 6-panel synthesis figure)
  - `papers/[smoke_]REPORT_v13_liquid_sensor_and_repair.md`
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
from src.tnn_v13.liquid_sensor_metrla import verify_v13_cache_ready

PAPERS_DIR = REPO_ROOT / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
EXP60_LOG = RESULTS_DIR / "exp60_v13_master_audit.log"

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
    log = MarathonLogger(EXP60_LOG)
    pre = "smoke_" if smoke else ""
    man = verify_v13_cache_ready()

    p57 = RESULTS_DIR / f"{pre}exp57_liquid_repair_guard_bfp16_seu.json"
    p58 = RESULTS_DIR / f"{pre}exp58_real_metrla_liquid_sensor_net.json"
    p59 = RESULTS_DIR / f"{pre}exp59_real_3deeg_spoofed_crater_fusion.json"
    for p in (p57, p58, p59):
        if not p.exists():
            raise FileNotFoundError(f"Missing required JSON for Exp 60 master audit: {p}")

    e57 = json.loads(p57.read_text(encoding="utf-8"))
    e58 = json.loads(p58.read_text(encoding="utf-8"))
    e59 = json.loads(p59.read_text(encoding="utf-8"))

    # 1. Parameter budget integrity (<= 1.0%)
    param_rows: List[Tuple[str, int, float]] = []
    for k, d in e57["sensor"].items():
        param_rows.append((f"Exp57/Sensor/{k}", int(d["meta"]["params"]), float(d["meta"]["param_err_pct"])))
    for k, d in e57["lm"].items():
        param_rows.append((f"Exp57/LM/{k}", int(d["meta"]["params"]), float(d["meta"]["param_err_pct"])))
    for k, m in e58["trained_metas"].items():
        param_rows.append((f"Exp58/{k}", int(m["params"]), float(m["param_err_pct"])))
    for k, m in e59["trained_metas"].items():
        param_rows.append((f"Exp59/{k}", int(m["params"]), float(m["param_err_pct"])))
    max_param_err = max(r[2] for r in param_rows)
    param_pass = all(r[2] <= 1.0 for r in param_rows)

    # 2. Real dataset cache provenance check
    dl_mb = float(man.get("total_downloaded_mb", 999.0))
    data_pass = (dl_mb <= 45.0) and ("metr_la_207" in man["datasets"]) and ("physionet_eeg_64ch_3d" in man["datasets"])

    # 3. Finite values check
    bad_vals = _check_finite(e57, "exp57") + _check_finite(e58, "exp58") + _check_finite(e59, "exp59")
    finite_pass = len(bad_vals) == 0

    # 4. 100% Bit-exact CUDA Graph check
    cg_rows: List[Tuple[str, bool, float, float]] = []
    for bb, bd in e57["idle_gpu_profile"].items():
        for dm, pd in bd["per_defense"].items():
            cg_rows.append((f"Exp57/{bb}/{dm}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for v, pd in e58["idle_gpu_profile"].items():
        cg_rows.append((f"Exp58/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for v, pd in e59["idle_gpu_profile"].items():
        cg_rows.append((f"Exp59/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    cg_total = len(cg_rows)
    cg_exact = sum(1 for r in cg_rows if r[1] and r[2] == 0.0)
    cg_pass = cg_exact == cg_total

    # 5. Consolidated 20-Hypothesis Scorecard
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

    c57, c58, c59 = e57["contrasts"], e58["contrasts"], e59["contrasts"]
    # Exp 57 (H01..H09)
    _add("H01", "Exp 57", "RoPE 128K WikiText-2 Intact BPB Non-Regression: HGv4 Clean vs D0 (TOST +/-0.02)", c57["WT2_Intact_HGv4Clean_vs_D0_TOST002"], False, True)
    _add("H02", "Exp 57", "RoPE 128K WikiText-2 Stealth50 BPB: HGv4 Clean < D2 Ranger (lower better)", c57["WT2_Stealth50_HGv4Clean_vs_Ranger"], False)
    _add("H03", "Exp 57", "UCI-HAR DelayGRU Unseen Faults Mean Macro-F1: HGv4 Clean > Old HGv3", c57["HAR_GRU_UnseenMean_HGv4Clean_vs_OldHGv3"], True)
    _add("H04", "Exp 57", "UCI-HAR DelayGRU Unseen Faults Mean Macro-F1: HGv4 Clean vs D2 Ranger (Do-No-Harm)", c57["HAR_GRU_UnseenMean_HGv4Clean_vs_Ranger"], True)
    _add("H05", "Exp 57", "UCI-HAR DelayGRU Stealth50 Macro-F1: HGv4 Clean > D2 Ranger", c57["HAR_GRU_Stealth50_HGv4Clean_vs_Ranger"], True)
    _add("H06", "Exp 57", "UCI-HAR DelayGRU Unseen SignFlip 25% Macro-F1: HGv4 Clean > D2 Ranger", c57["HAR_GRU_SignFlip25_HGv4Clean_vs_Ranger"], True)
    _add("H07", "Exp 57", "UCI-HAR TNN Physical SRAM SEU Mean F1: Full_BFP16_TMR > FP32_Raw", c57["HAR_TNN_SEU_BFP16TMR_vs_FP32Raw"], True)
    _add("H08", "Exp 57", "UCI-HAR TNN Physical SRAM SEU Mean F1: Full_BFP16_TMR > Scalar_Int16 (<2%)", c57["HAR_TNN_SEU_BFP16TMR_vs_ScalarInt16"], True)
    _add("H09", "Exp 57", "ECG5000 TNN Physical SRAM SEU Mean F1: Full_BFP16_TMR > FP32_Raw", c57["ECG_TNN_SEU_BFP16TMR_vs_FP32Raw"], True)

    # Exp 58 (H10..H15) — Lower MAE is better!
    _add("H10", "Exp 58", "METR-LA 30% Regional Crater MAE: G5 LiquidTNN HealON < G4 HealOFF (Same Ckpt)", c58["Crater30_CraterMAE_G5ON_vs_G4OFF"], False)
    _add("H11", "Exp 58", "METR-LA 30% Regional Crater MAE: G5 LiquidTNN HealON < G1 GraphWaveNet", c58["Crater30_CraterMAE_G5ON_vs_G1GWN"], False)
    _add("H12", "Exp 58", "METR-LA 30% Regional Crater MAE: G5 LiquidTNN HealON < G2 SpatialTransformer", c58["Crater30_CraterMAE_G5ON_vs_G2SpatTF"], False)
    _add("H13", "Exp 58", "METR-LA 30% Regional Crater MAE: G5 LiquidTNN HealON < G3 SetRebalance", c58["Crater30_CraterMAE_G5ON_vs_G3SetReb"], False)
    _add("H14", "Exp 58", "METR-LA 20% Regional Crater MAE: G5 LiquidTNN HealON < G1 GraphWaveNet", c58["Crater20_CraterMAE_G5ON_vs_G1GWN"], False)
    _add("H15", "Exp 58", "METR-LA Progressive Drift Overall MAE: G5 LiquidTNN HealON < G1 GraphWaveNet", c58["ProgDrift_OverallMAE_G5ON_vs_G1GWN"], False)

    # Exp 59 (H16..H20) — Higher Macro-F1 is better!
    _add("H16", "Exp 59", "3D EEG Silent 3D Crater (16/64) Macro-F1: E5 Liquid3D HealON > E4 HealOFF (Same Ckpt)", c59["SilentCrater_F1_E5ON_vs_E4OFF"], True)
    _add("H17", "Exp 59", "3D EEG Silent 3D Crater Macro-F1: E5 Liquid3D HealON > E3 Set+HGv4", c59["SilentCrater_F1_E5ON_vs_E3SetHG4"], True)
    _add("H18", "Exp 59", "3D EEG Unlabeled Stealth Crater Macro-F1: E5 Liquid3D HealON > E4 HealOFF (Same Ckpt)", c59["StealthCrater_F1_E5ON_vs_E4OFF"], True)
    _add("H19", "Exp 59", "3D EEG Unlabeled Stealth Crater Macro-F1: E5 Liquid3D HealON > E1 Spatial3D-GNN", c59["StealthCrater_F1_E5ON_vs_E1GNN"], True)
    _add("H20", "Exp 59", "3D EEG Unlabeled Stealth Crater Macro-F1: E5 Liquid3D HealON > E2 Spatial3D-TF", c59["StealthCrater_F1_E5ON_vs_E2TF"], True)

    # 6. Build Scientific Markdown Report
    ts_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ug = e57["sensor"]["UCIHAR_DelayGRU_Clean"]["defenses"]
    ugi = e57["sensor"]["UCIHAR_DelayGRU_Immunized"]["defenses"]
    ut_seu = e57["sensor"]["UCIHAR_TNN_MorphoCore_Clean"]["seu_shield"]
    et_seu = e57["sensor"]["ECG5000_TNN_MorphoCore_Clean"]["seu_shield"]
    wt57 = e57["lm"]["WikiText2_Clean"]["defenses"]
    m58 = e58["models"]
    m59 = e59["models"]

    md_lines = [
        "# TNN-XIII Technical Audit Report (Part XIII: Experiments 57-60)",
        "",
        f"- **Generated**: {ts_now} (`smoke={smoke}`)",
        f"- **Real Physical-Coordinate Datasets Cached Offline**: `METR-LA` (207 real LA freeway lat/lon sensors, SHA-256 `{man['datasets']['metr_la_207']['sha256'][:16]}...`) and `PhysioNet eegmmidb` (11 subjects, 64 real International 10-10 3D scalp electrodes, SHA-256 `{man['datasets']['physionet_eeg_64ch_3d']['sha256'][:16]}...`); total online transfer `{dl_mb:.2f} MB <= 45 MB`.",
        f"- **Integrity Gates**: Param Budget `<= 1.0%` (`max={max_param_err:.4f}%`, `{len(param_rows)}` configs, PASS={param_pass}); "
        f"Real Dataset Provenance (PASS={data_pass}); Finite Values (`nonfinite={len(bad_vals)}`, PASS={finite_pass}); "
        f"Bit-Exact CUDA Graphs (`{cg_exact}/{cg_total}`, `max_abs_diff == 0.0`, PASS={cg_pass}).",
        "",
        "## Executive Summary (Including Null and Control-Leading Outcomes)",
        "",
        "1. **Exp 57 (`LiquidRepairGuard HGv4` & 100% Full-Tensor `BFP16-TMR` SEU Shield)**:",
        f"   - **UCI-HAR DelayGRU Unseen Adversarial Faults (Mean Macro-F1)**: Legacy destructive `D3_Old_HGv3` collapsed to `{ug['D3_Old_HGv3']['mean_unseen_f1']['mean']:.2f}%`, whereas non-destructive `D4_HGv4_LiquidRepair` (clean-calibrated, zero fault training) reached `{ug['D4_HGv4_LiquidRepair']['mean_unseen_f1']['mean']:.2f}%` vs. `D2_Ranger_Clip` `{ug['D2_Ranger_Clip']['mean_unseen_f1']['mean']:.2f}%` (and fault-immunized `D5_HGv4_Immunized` reached `{ugi['D4_HGv4_LiquidRepair']['mean_unseen_f1']['mean']:.2f}%`).",
        f"   - **UCI-HAR DelayGRU Breakdown**: GainDroop 0.25x (`D2` `{ug['D2_Ranger_Clip']['gain_droop_50_f1']['mean']:.2f}%`, `D4_HGv4` `{ug['D4_HGv4_LiquidRepair']['gain_droop_50_f1']['mean']:.2f}%`), Telegraph 50% (`D2` `{ug['D2_Ranger_Clip']['telegraph_50_f1']['mean']:.2f}%`, `D4_HGv4` `{ug['D4_HGv4_LiquidRepair']['telegraph_50_f1']['mean']:.2f}%`), SignFlip 25% (`D2` `{ug['D2_Ranger_Clip']['signflip_25_f1']['mean']:.2f}%`, `D4_HGv4` `{ug['D4_HGv4_LiquidRepair']['signflip_25_f1']['mean']:.2f}%`), Stealth50 (`D2` `{ug['D2_Ranger_Clip']['mean_stealth_50_f1']['mean']:.2f}%`, `D4_HGv4` `{ug['D4_HGv4_LiquidRepair']['mean_stealth_50_f1']['mean']:.2f}%`).",
        f"   - **RoPE 128K WikiText-2**: Intact BPB `D0` `{wt57['D0_Undefended']['intact']['mean']:.4f}` vs. `D4_HGv4` `{wt57['D4_HGv4_LiquidRepair']['intact']['mean']:.4f}` (vs. `D3_Old_HGv3` `{wt57['D3_Old_HGv3']['intact']['mean']:.4f}`); Stealth50 BPB `D2_Ranger` `{wt57['D2_Ranger_Clip']['mean_stealth_50']['mean']:.4f}` vs. `D4_HGv4` `{wt57['D4_HGv4_LiquidRepair']['mean_stealth_50']['mean']:.4f}`.",
        f"   - **100% Full-Tensor `BFP16-TMR` Physical SRAM SEU Shield (`{ut_seu['Full_BFP16_TMR']['tmr_overhead_bytes']} bytes` TMR overhead, `100%` protected weights)**: On UCI-HAR TNN mean SEU Macro-F1 across `BER = 5e-5..5e-3`, `FP32_Raw` scored `{ut_seu['FP32_Raw']['mean_f1']['mean']:.2f}%`, legacy `<2% Scalar int16` scored `{ut_seu['Scalar_Int16_Legacy']['mean_f1']['mean']:.2f}%`, and `Full_BFP16_TMR` achieved `{ut_seu['Full_BFP16_TMR']['mean_f1']['mean']:.2f}%` (at `BER=5e-3`: `{ut_seu['Full_BFP16_TMR']['by_ber']['5e-03']['mean']:.2f}%` vs. `FP32_Raw` `{ut_seu['FP32_Raw']['by_ber']['5e-03']['mean']:.2f}%`). On ECG5000 TNN: `Full_BFP16_TMR` `{et_seu['Full_BFP16_TMR']['mean_f1']['mean']:.2f}%` vs. `FP32_Raw` `{et_seu['FP32_Raw']['mean_f1']['mean']:.2f}%`.",
        "",
        "2. **Exp 58 (Real 2D `METR-LA` 207-Sensor Traffic Network, 80K, n=8)**:",
        f"   - **Intact Mean MAE (mph)**: `G1_GraphWaveNet` `{m58['G1_GraphWaveNet_AdaptiveAdj']['intact']['mean_mae']['mean']:.3f}`, `G2_SpatialTF` `{m58['G2_SpatialMasked_Transformer']['intact']['mean_mae']['mean']:.3f}`, `G3_SetRebal` `{m58['G3_CoordFree_Set_PortRebalance']['intact']['mean_mae']['mean']:.3f}`, `G4_Liquid2D_OFF` `{m58['G4_LiquidTNN_2D_HealOFF']['intact']['mean_mae']['mean']:.3f}`, `G5_Liquid2D_ON` `{m58['G5_LiquidTNN_2D_HealON']['intact']['mean_mae']['mean']:.3f}`.",
        f"   - **30% Regional Crater Blackout (62 Contiguous LA Sensors Dark, Crater-Region MAE mph, lower better)**: `G1_GraphWaveNet` `{m58['G1_GraphWaveNet_AdaptiveAdj']['crater_30']['crater_mae']['mean']:.3f}`, `G2_SpatialTF` `{m58['G2_SpatialMasked_Transformer']['crater_30']['crater_mae']['mean']:.3f}`, `G3_SetRebal` `{m58['G3_CoordFree_Set_PortRebalance']['crater_30']['crater_mae']['mean']:.3f}`, `G4_Liquid2D_OFF` `{m58['G4_LiquidTNN_2D_HealOFF']['crater_30']['crater_mae']['mean']:.3f}`, `G5_Liquid2D_ON` `{m58['G5_LiquidTNN_2D_HealON']['crater_30']['crater_mae']['mean']:.3f}`.",
        f"   - **20% Regional Crater MAE**: `G1` `{m58['G1_GraphWaveNet_AdaptiveAdj']['crater_20']['crater_mae']['mean']:.3f}` vs. `G5_HealON` `{m58['G5_LiquidTNN_2D_HealON']['crater_20']['crater_mae']['mean']:.3f}`; **Progressive Drift Overall MAE**: `G1` `{m58['G1_GraphWaveNet_AdaptiveAdj']['progressive_drift']['mean_mae']['mean']:.3f}` vs. `G5_HealON` `{m58['G5_LiquidTNN_2D_HealON']['progressive_drift']['mean_mae']['mean']:.3f}`.",
        "",
        "3. **Exp 59 (Real 3D `PhysioNet` 64ch Scalp EEG A+B Fusion, 64K, n=8)**:",
        f"   - **Intact Macro-F1 (%)**: `E1_3D_GNN` `{m59['E1_Spatial3D_GNN']['intact']['macro_f1']['mean']:.2f}%`, `E2_3D_TF` `{m59['E2_Spatial3D_Transformer']['intact']['macro_f1']['mean']:.2f}%`, `E3_Set_HGv4` `{m59['E3_CoordFree_Set_Rebalance_HGv4']['intact']['macro_f1']['mean']:.2f}%`, `E4_Liquid3D_OFF` `{m59['E4_LiquidTNN_3D_HealOFF_HGv4']['intact']['macro_f1']['mean']:.2f}%`, `E5_Liquid3D_ON` `{m59['E5_LiquidTNN_3D_HealON_HGv4']['intact']['macro_f1']['mean']:.2f}%`.",
        f"   - **Beacon-Free Silent 3D Crater (16/64 Electrodes Zeroed, Macro-F1)**: `E1` `{m59['E1_Spatial3D_GNN']['silent_crater']['macro_f1']['mean']:.2f}%`, `E2` `{m59['E2_Spatial3D_Transformer']['silent_crater']['macro_f1']['mean']:.2f}%`, `E3` `{m59['E3_CoordFree_Set_Rebalance_HGv4']['silent_crater']['macro_f1']['mean']:.2f}%`, `E4_OFF` `{m59['E4_LiquidTNN_3D_HealOFF_HGv4']['silent_crater']['macro_f1']['mean']:.2f}%`, `E5_ON` `{m59['E5_LiquidTNN_3D_HealON_HGv4']['silent_crater']['macro_f1']['mean']:.2f}%`.",
        f"   - **Unlabeled Stealth-Poisoned 3D Crater (Zero Disconnect Flag, Macro-F1)**: `E1` `{m59['E1_Spatial3D_GNN']['stealth_crater']['macro_f1']['mean']:.2f}%`, `E2` `{m59['E2_Spatial3D_Transformer']['stealth_crater']['macro_f1']['mean']:.2f}%`, `E3` `{m59['E3_CoordFree_Set_Rebalance_HGv4']['stealth_crater']['macro_f1']['mean']:.2f}%`, `E4_OFF` `{m59['E4_LiquidTNN_3D_HealOFF_HGv4']['stealth_crater']['macro_f1']['mean']:.2f}%`, `E5_ON` `{m59['E5_LiquidTNN_3D_HealON_HGv4']['stealth_crater']['macro_f1']['mean']:.2f}%`.",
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

    rep_path = PAPERS_DIR / f"{pre}REPORT_v13_liquid_sensor_and_repair.md"
    rep_path.write_text(md_text, encoding="utf-8")

    overall_pass = bool(param_pass and data_pass and finite_pass and cg_pass and hype_pass)
    audit = {
        "experiment": "exp60_v13_master_audit",
        "timestamp": ts_now,
        "smoke": bool(smoke),
        "integrity": {
            "overall_pass": overall_pass,
            "param_budget_pass": param_pass,
            "max_param_err_pct": round(max_param_err, 4),
            "n_param_configs_checked": len(param_rows),
            "real_data_provenance_pass": data_pass,
            "total_downloaded_mb": round(dl_mb, 3),
            "finite_pass": finite_pass,
            "n_nonfinite_values": len(bad_vals),
            "cudagraph_pass": cg_pass,
            "cudagraph_exact_count": int(cg_exact),
            "cudagraph_total_count": int(cg_total),
            "report_hype_pass": hype_pass,
            "report_hype_words_found": hype_found,
        },
        "scorecard": scorecard,
        "verdict_counts": {
            v: sum(1 for row in scorecard if row["verdict"] == v)
            for v in sorted(set(row["verdict"] for row in scorecard))
        },
    }

    out_json = RESULTS_DIR / f"{pre}exp60_v13_master_audit.json"
    atomic_write_json(out_json, audit)

    # 7. 6-Panel (2x3) Master Synthesis Figure
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=300)

    # (a) Exp 57: Unseen Faults Do-No-Harm Fix
    ax = axes[0, 0]
    x4 = np.arange(4)
    ax.bar(x4, [ug["D2_Ranger_Clip"]["mean_unseen_f1"]["mean"], ug["D3_Old_HGv3"]["mean_unseen_f1"]["mean"], ug["D4_HGv4_LiquidRepair"]["mean_unseen_f1"]["mean"], ugi["D4_HGv4_LiquidRepair"]["mean_unseen_f1"]["mean"]], color=["#DD8452", "#C44E52", "#4C72B0", "#55A868"])
    ax.set_xticks(x4); ax.set_xticklabels(["D2 Ranger", "D3 HGv3", "D4 HGv4-Cln", "D5 HGv4-Imm"], fontsize=7.8)
    ax.set_ylim(0, 108); ax.set_ylabel("Unseen Faults Mean Macro-F1 (%)")
    ax.set_title("(a) Exp 57: Do-No-Harm Liquid Repair (HAR)")
    ax.grid(axis="y", alpha=0.3)

    # (b) Exp 57: 100% Full_BFP16_TMR SEU Shield
    ax = axes[0, 1]
    x3 = np.arange(3)
    ax.bar(x3 - 0.18, [ut_seu["FP32_Raw"]["mean_f1"]["mean"], ut_seu["Scalar_Int16_Legacy"]["mean_f1"]["mean"], ut_seu["Full_BFP16_TMR"]["mean_f1"]["mean"]], 0.35, color="#4C72B0", label="UCI-HAR")
    ax.bar(x3 + 0.18, [et_seu["FP32_Raw"]["mean_f1"]["mean"], et_seu["Scalar_Int16_Legacy"]["mean_f1"]["mean"], et_seu["Full_BFP16_TMR"]["mean_f1"]["mean"]], 0.35, color="#55A868", label="ECG5000")
    ax.set_xticks(x3); ax.set_xticklabels(["FP32 Raw", "<2% int16", "100% BFP16\n+TMR"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Mean SRAM SEU Macro-F1 (%)")
    ax.set_title("(b) Exp 57: Full-Tensor BFP16-TMR Shield")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (c) Exp 58: METR-LA 30% Regional Crater MAE (lower better)
    ax = axes[0, 2]
    m58_k = ["G1_GraphWaveNet_AdaptiveAdj", "G2_SpatialMasked_Transformer", "G3_CoordFree_Set_PortRebalance", "G4_LiquidTNN_2D_HealOFF", "G5_LiquidTNN_2D_HealON"]
    x5 = np.arange(5)
    ax.bar(x5, [m58[k]["crater_30"]["crater_mae"]["mean"] for k in m58_k], color=["#4C72B0", "#8172B3", "#DD8452", "#C44E52", "#55A868"])
    ax.set_xticks(x5); ax.set_xticklabels(["G1 GWN", "G2 TF", "G3 Set", "G4 OFF", "G5 ON"], fontsize=8)
    ax.set_ylabel("30% Crater-Region MAE (mph, lower better)")
    ax.set_title("(c) Exp 58: Real METR-LA Regional Crater")
    ax.grid(axis="y", alpha=0.3)

    # (d) Exp 58: METR-LA Progressive Drift & Random 25%
    ax = axes[1, 0]
    ax.bar(x5 - 0.18, [m58[k]["random_25"]["crater_mae"]["mean"] for k in m58_k], 0.35, color="#4C72B0", label="Rand 25% Drop")
    ax.bar(x5 + 0.18, [m58[k]["progressive_drift"]["mean_mae"]["mean"] for k in m58_k], 0.35, color="#DD8452", label="Prog Drift")
    ax.set_xticks(x5); ax.set_xticklabels(["G1 GWN", "G2 TF", "G3 Set", "G4 OFF", "G5 ON"], fontsize=8)
    ax.set_ylabel("MAE (mph, lower better)")
    ax.set_title("(d) Exp 58: METR-LA Random Drop & Drift")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (e) Exp 59: Real 3D 64ch EEG Silent vs Unlabeled Stealth Crater
    ax = axes[1, 1]
    m59_k = ["E1_Spatial3D_GNN", "E2_Spatial3D_Transformer", "E3_CoordFree_Set_Rebalance_HGv4", "E4_LiquidTNN_3D_HealOFF_HGv4", "E5_LiquidTNN_3D_HealON_HGv4"]
    ax.bar(x5 - 0.18, [m59[k]["silent_crater"]["macro_f1"]["mean"] for k in m59_k], 0.35, color="#4C72B0", label="Silent Crater")
    ax.bar(x5 + 0.18, [m59[k]["stealth_crater"]["macro_f1"]["mean"] for k in m59_k], 0.35, color="#55A868", label="Stealth Crater")
    ax.set_xticks(x5); ax.set_xticklabels(["E1 GNN", "E2 TF", "E3 Set", "E4 OFF", "E5 ON"], fontsize=8)
    ax.set_ylim(0, 105); ax.set_ylabel("Macro-F1 (%)")
    ax.set_title("(e) Exp 59: Real 3D EEG A+B Fusion Craters")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (f) Scorecard Verdict Distribution
    ax = axes[1, 2]
    vc = audit["verdict_counts"]
    vk = list(vc.keys())
    vv = [vc[k] for k in vk]
    ax.barh(np.arange(len(vk)), vv, color="#4C72B0")
    ax.set_yticks(np.arange(len(vk))); ax.set_yticklabels(vk, fontsize=8)
    ax.set_xlabel("Number of Pre-Specified Hypotheses (n=20)")
    ax.set_title("(f) Exp 60 Master Scorecard Verdicts")
    ax.grid(axis="x", alpha=0.3)

    fig.suptitle(f"Exp 60 Master Synthesis (Part XIII: Exp 57-59) | Integrity PASS={overall_pass}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / f"{pre}exp60_v13_master_synthesis.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{pre}exp60_v13_master_synthesis.pdf")
    plt.close(fig)

    log.log(f"[Exp60 AUDIT] overall_pass={overall_pass} param={param_pass} data={data_pass} finite={finite_pass} cg={cg_exact}/{cg_total} hype={hype_found}")
    print(f"EXP60_MASTER_AUDIT overall_pass={overall_pass} param={param_pass} data={data_pass} finite={finite_pass} cg={cg_exact}/{cg_total} hype={hype_found}")
    if not overall_pass:
        raise RuntimeError(f"Exp 60 Master Audit FAILED: {audit['integrity']}")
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
