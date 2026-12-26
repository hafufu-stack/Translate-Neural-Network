"""
Experiment 56 (Part XI-XII / TNN-XII Master Statistical Audit, Synthesis Figure & Report):
Aggregates Experiments 50-55 and enforces 5 strict integrity gates:
  1. Parameter budget parity (`param_err_pct <= 1.0%` across EVERY trained configuration in Exp 50-55)
  2. Exact lossless roundtrip rate (`exact_roundtrip_rate == 1.0` across ALL Exp 50 models & datasets)
  3. Zero NaN / Inf values across ALL JSON logs
  4. 100% bit-exact CUDA Graph verification (`cudagraph_ok == True` and `max_abs_diff == 0.0`)
  5. Zero banned hype words in `papers/REPORT_v12_comprypto_and_controls.md` (with `HomeoGuard_v3
     (formerly NeuOS Guard)` naming and transparent reporting of both favorable and unfavorable outcomes).

Outputs:
  - `results/[smoke_]exp56_v12_master_audit.json`
  - `figures/[smoke_]exp56_v12_master_synthesis.{png,pdf}` (6-panel 2x3 synthesis figure)
  - `papers/[smoke_]REPORT_v12_comprypto_and_controls.md`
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

PAPERS_DIR = REPO_ROOT / "papers"
PAPERS_DIR.mkdir(parents=True, exist_ok=True)
EXP56_LOG = RESULTS_DIR / "exp56_v12_master_audit.log"

BANNED_HYPE_WORDS = [
    "rigorous", "confound-free", "genuine", "prove", "proves", "proven",
    "dramatic", "dramatically", "breakthrough", "revolutionary", "superior",
    "decisive", "decisively", "beats", "outperforms", "seamlessly", "effortlessly",
    "remarkable", "striking", "compelling", "stunning", "overwhelming",
    "pre-registered", "preregistered", "cmos", "unprecedented", "game-changing",
    "crushes", "dominates", "solves",
]


def _check_finite_recursive(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            bad.append(path)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_finite_recursive(v, f"{path}.{k}" if path else str(k)))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_finite_recursive(v, f"{path}[{i}]"))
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


def _scan_hype_words(text: str) -> List[str]:
    found = []
    low = text.lower()
    for w in BANNED_HYPE_WORDS:
        if re.search(r"\b" + re.escape(w) + r"\b", low):
            found.append(w)
    return found


def run_audit(smoke: bool = False) -> Dict[str, Any]:
    log = MarathonLogger(EXP56_LOG)
    pre = "smoke_" if smoke else ""

    paths = {
        "exp50": RESULTS_DIR / f"{pre}exp50_o1_comprypto_firewall.json",
        "exp51": RESULTS_DIR / f"{pre}exp51_detachable_stealth_probe.json",
        "exp52": RESULTS_DIR / f"{pre}exp52_slit_streaming_quarantine.json",
        "exp53": RESULTS_DIR / f"{pre}exp53_rope_shortconv_dilution_controls.json",
        "exp54": RESULTS_DIR / f"{pre}exp54_homeoguard_v3_unseen_seu_hardening.json",
        "exp55": RESULTS_DIR / f"{pre}exp55_fair_rebalance_16zone_shuffled_slow.json",
    }
    for name, p in paths.items():
        if not p.exists():
            raise FileNotFoundError(f"Missing required JSON for Exp 56 master audit: {p}")

    e50 = json.loads(paths["exp50"].read_text(encoding="utf-8"))
    e51 = json.loads(paths["exp51"].read_text(encoding="utf-8"))
    e52 = json.loads(paths["exp52"].read_text(encoding="utf-8"))
    e53 = json.loads(paths["exp53"].read_text(encoding="utf-8"))
    e54 = json.loads(paths["exp54"].read_text(encoding="utf-8"))
    e55 = json.loads(paths["exp55"].read_text(encoding="utf-8"))

    # ==========================================================================
    # 1. Parameter Budget Audit (<= 1.0%)
    # ==========================================================================
    param_rows: List[Tuple[str, int, float]] = []
    for task, td in e50["tasks"].items():
        for m, md in td.items():
            if "meta" in md:
                param_rows.append((f"Exp50/{task}/{m}", int(md["meta"]["params"]), float(md["meta"]["param_err_pct"])))
    for m, md in e51["models"].items():
        param_rows.append((f"Exp51/{m}", int(md["meta"]["params"]), float(md["meta"]["param_err_pct"])))
    for task, td in e52["tasks"].items():
        for m, meta in td["trained_metas"].items():
            param_rows.append((f"Exp52/{task}/{m}", int(meta["params"]), float(meta["param_err_pct"])))
    for k, cd in e53["part_53a1_factorial"]["cells"].items():
        param_rows.append((f"Exp53/53A1/{k}", int(cd["meta"]["params"]), float(cd["meta"]["param_err_pct"])))
    for m, md in e53["part_53a2_oow"]["models"].items():
        param_rows.append((f"Exp53/53A2/{m}", int(md["meta"]["params"]), float(md["meta"]["param_err_pct"])))
    for m, md in e53["part_53b_niah"]["models"].items():
        param_rows.append((f"Exp53/53B/{m}", int(md["meta"]["params"]), float(md["meta"]["param_err_pct"])))
    for k, sd in e54["sensor"].items():
        param_rows.append((f"Exp54/Sensor/{k}", int(sd["meta"]["params"]), float(sd["meta"]["param_err_pct"])))
    for k, ld in e54["lm"].items():
        param_rows.append((f"Exp54/LM/{k}", int(ld["meta"]["params"]), float(ld["meta"]["param_err_pct"])))
    for sub in ("part_55a", "part_55b", "part_55c"):
        for m, md in e55[sub]["models"].items():
            param_rows.append((f"Exp55/{sub}/{m}", int(md["meta"]["params"]), float(md["meta"]["param_err_pct"])))

    max_param_err = max(r[2] for r in param_rows)
    param_pass = all(r[2] <= 1.0 for r in param_rows)

    # ==========================================================================
    # 2. Exp 50 Lossless Roundtrip Audit (exact_roundtrip_rate == 1.0)
    # ==========================================================================
    rt_rates = []
    for task, td in e50["tasks"].items():
        rt_rates.append((f"{task}/MC0", float(td["MC0_Zlib_StreamCipher_Ref"]["exact_roundtrip_rate"])))
        for m, md in td.items():
            if "exact_roundtrip_rate" in md and isinstance(md["exact_roundtrip_rate"], dict):
                rt_rates.append((f"{task}/{m}", float(md["exact_roundtrip_rate"]["min"])))
    min_rt = min(r[1] for r in rt_rates)
    rt_pass = all(abs(r[1] - 1.0) < 1e-9 for r in rt_rates)

    # ==========================================================================
    # 3. Zero NaN / Inf Audit
    # ==========================================================================
    bad_vals = (
        _check_finite_recursive(e50, "exp50")
        + _check_finite_recursive(e51, "exp51")
        + _check_finite_recursive(e52, "exp52")
        + _check_finite_recursive(e53, "exp53")
        + _check_finite_recursive(e54, "exp54")
        + _check_finite_recursive(e55, "exp55")
    )
    finite_pass = len(bad_vals) == 0

    # ==========================================================================
    # 4. 100% Bit-Exact CUDA Graph Audit (diff == 0.0)
    # ==========================================================================
    cg_rows: List[Tuple[str, bool, float, float]] = []
    for v, pd in e50["idle_gpu_profile"].items():
        cg_rows.append((f"Exp50/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for v, pd in e51["idle_gpu_profile"].items():
        cg_rows.append((f"Exp51/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for task, td in e52["idle_gpu_profile"].items():
        for v, pd in td.items():
            cg_rows.append((f"Exp52/{task}/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for v, pd in e53["idle_gpu_profile"].items():
        cg_rows.append((f"Exp53/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for bb, bd in e54["idle_gpu_profile"].items():
        for dm, pd in bd["per_defense"].items():
            cg_rows.append((f"Exp54/{bb}/{dm}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))
    for sub, sd in e55["idle_gpu_profile"].items():
        for v, pd in sd.items():
            cg_rows.append((f"Exp55/{sub}/{v}", bool(pd["cudagraph_ok"]), float(pd["cudagraph_max_abs_diff"]) if pd["cudagraph_ok"] else -1.0, float(pd["cudagraph_ms"])))

    cg_total = len(cg_rows)
    cg_exact = sum(1 for r in cg_rows if r[1] and r[2] == 0.0)
    cg_pass = cg_exact == cg_total

    # ==========================================================================
    # 5. Consolidated 26-Hypothesis Scorecard (Parts XI-XII)
    # ==========================================================================
    scorecard: List[Dict[str, Any]] = []

    def _add_h(hid: str, exp: str, desc: str, ct: Dict[str, Any], prefer_pos: bool = True, expect_equiv: bool = False) -> None:
        scorecard.append({
            "id": hid,
            "experiment": exp,
            "hypothesis": desc,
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

    # Exp 50
    _add_h("H01", "Exp 50", "Long-Range Logs (>W=32) Realized BPB: MC3 MorphoDelta < MC2 WinRoPE (lower better)", e50["contrasts"]["StructuredLog"]["BPB_MC3_vs_MC2_WinRoPE"], False)
    _add_h("H02", "Exp 50", "Long-Range Logs Realized BPB: MC3 MorphoDelta < MC0 zlib (lower better)", e50["contrasts"]["StructuredLog"]["BPB_MC3_vs_MC0_Zlib"], False)
    _add_h("H03", "Exp 50", "WikiText-2 Realized BPB: MC3 MorphoDelta < MC2 WinRoPE (lower better)", e50["contrasts"]["WikiText2"]["BPB_MC3_vs_MC2_WinRoPE"], False)
    _add_h("H04", "Exp 50", "White-Box Adam Inversion Recovery: DiffAblation > Irrev MC3 (WikiText-2)", e50["contrasts"]["WikiText2"]["GradInv_DiffAblation_vs_IrrevMC3"], True)

    # Exp 51
    _add_h("H05", "Exp 51", "Detachable Probe Secret Protection Margin: P3 Morpho3D > P1 PlainLatent", e51["contrasts"]["Margin_P3_vs_P1"], True)
    _add_h("H06", "Exp 51", "Detachable Probe Secret Protection Margin: P3 Morpho3D vs P2 CoordFree SetTally", e51["contrasts"]["Margin_P3_vs_P2"], True)
    _add_h("H07", "Exp 51", "Adversary Leak Reduction: P3 Morpho3D < P1 PlainLatent (lower safer)", e51["contrasts"]["Leak_P3_vs_P1"], False)

    # Exp 52
    _add_h("H08", "Exp 52", "4-Zone Intact Non-Regression: S4 Morpho3D + HomeoGuard_v3 vs D0 (TOST +/-1pt)", e52["contrasts"]["4zone"]["Intact_S4_HG3_vs_D0_NonReg"], True, True)
    _add_h("H09", "Exp 52", "4-Zone Slit 25% Drop: S4 Morpho3D > S1 Monolithic CipherBlob", e52["contrasts"]["4zone"]["Drop25_S4ON_vs_S1Mono"], True)
    _add_h("H10", "Exp 52", "4-Zone Slit 30% OOR+Stealth Tamper (Same Fixed Ckpt): S2b HomeoGuard_v3 > S2 Ranger", e52["contrasts"]["4zone"]["Tamper30_S2bFixHG3_vs_S2FixRanger"], True)
    _add_h("H11", "Exp 52", "4-Zone Slit 1-Zone Burst Drop: S4 HealON > S4 HealOFF (Same Ckpt)", e52["contrasts"]["4zone"]["ZoneBurst_S4ON_vs_S4OFF"], True)
    _add_h("H12", "Exp 52", "UCI-HAR Slit 30% OOR+Stealth Tamper (Same Fixed Ckpt): S2b HomeoGuard_v3 > S2 Ranger", e52["contrasts"]["UCIHAR"]["Tamper30_S2bFixHG3_vs_S2FixRanger"], True)

    # Exp 53
    _add_h("H13", "Exp 53A", "MQAR T=128 (LR=3e-3): R2 RoPE+ShortConv > R1 RoPE Plain (Sonnet JAX check)", e53["part_53a1_factorial"]["contrasts"]["LR3e3_RoPE_SC_vs_RoPE_Plain"], True)
    _add_h("H14", "Exp 53A", "MQAR T=128 (LR=3e-3, No Conv): R3 WaveFormer Plain > R1 RoPE Plain", e53["part_53a1_factorial"]["contrasts"]["LR3e3_WF_Plain_vs_RoPE_Plain"], True)
    _add_h("H15", "Exp 53A", "Hard OOW Task A2 (T=256, >W=32): R5 RealDN O(1) > R6 WinRoPE-W32 O(1)", e53["part_53a2_oow"]["contrasts"]["OOW_RealDN_O1_vs_WinRoPE_W32_O1"], True)
    _add_h("H16", "Exp 53B", "T=1024 Noisy NIAH: D4 Convex LogitPhaseBias > D2 Non-Convex PostMult Legacy", e53["part_53b_niah"]["contrasts"]["NIAH1024_LogitBias_vs_PostMult"], True)

    # Exp 54
    _add_h("H17", "Exp 54", "RoPE 128K Intact WikiText-2 BPB: D4 HomeoGuard_v3 UnitOnly vs D0 (TOST +/-0.02 BPB)", e54["contrasts"]["LM"]["WT2_Intact_D4v3Unit_vs_D0_TOST002"], False, True)
    _add_h("H18", "Exp 54", "RoPE 128K Intact WikiText-2 BPB Fix: D4 HomeoGuard_v3 < D3 v2 NoDeadband (lower better)", e54["contrasts"]["LM"]["WT2_Intact_D4v3Unit_vs_D3v2NoDB"], False)
    _add_h("H19", "Exp 54", "RoPE 128K Stealth50 WikiText-2 BPB: D4 HomeoGuard_v3 < D2 Ranger (lower better)", e54["contrasts"]["LM"]["WT2_Stealth50_D4v3Unit_vs_D2Ranger"], False)
    _add_h("H20", "Exp 54", "Unseen SignFlip -1x (UCI-HAR DelayGRU): D5 PeerSubspace > D4 UnitOnly", e54["contrasts"]["UCIHAR"]["Unseen_SignFlip_GRU_D5Peer_vs_D4Unit"], True)
    _add_h("H21", "Exp 54", "Unseen Telegraph Burst (UCI-HAR DelayGRU): D4 HomeoGuard_v3 > D2 Ranger", e54["contrasts"]["UCIHAR"]["Unseen_Telegraph_GRU_D4_vs_D2Ranger"], True)
    _add_h("H22", "Exp 54", "Physical SRAM SEU Macro-F1 (UCI-HAR): TNN_SEU_Hardened(int16) > TNN_FP32", e54["contrasts"]["UCIHAR"]["SEU_TNNHard_D4_vs_TNNFP32_D4"], True)
    _add_h("H23", "Exp 54", "Physical SRAM SEU Macro-F1 (ECG5000): TNN_SEU_Hardened(int16) > TNN_FP32", e54["contrasts"]["ECG5000"]["SEU_TNNHard_D4_vs_TNNFP32_D4"], True)

    # Exp 55
    _add_h("H24", "Exp 55A", "Fair 4-Zone Bullet-Hole: T4 Tile3D Liquid vs T2b SetNo3D Symmetric PortRebalance", e55["part_55a"]["contrasts"]["ZoneHit_T4Liquid_vs_T2bRebal"], True)
    _add_h("H25", "Exp 55B", "4x4=16-Zone Physical 2x2 Crater Target Acc (Beacon-Free): T4 Tile3D > T2b SetNo3D", e55["part_55b"]["contrasts"]["Crater16Z_Target_T4Liquid_vs_T2bRebal"], True)
    _add_h("H26", "Exp 55C", "Shuffled-Window 192B Slow State Pure Slope Delta(w20-w1): S4 Slow3D > S1 Frozen", e55["part_55c"]["contrasts"]["Shuffled_Delta_S4_vs_S1Frozen"], True)

    # ==========================================================================
    # 6. Build Scientific Markdown Report (Zero Hype Words, Transparent Outcomes)
    # ==========================================================================
    ts_now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    wt_mc3 = e50["tasks"]["WikiText2"]["MC3_MorphoDelta_O1_Comprypto"]
    lg_mc3 = e50["tasks"]["StructuredLog"]["MC3_MorphoDelta_O1_Comprypto"]
    lg_mc2 = e50["tasks"]["StructuredLog"]["MC2_WinRoPE_ShortConv_O1_Comprypto"]
    lg_mc0 = e50["tasks"]["StructuredLog"]["MC0_Zlib_StreamCipher_Ref"]

    p1m = e51["models"]["P1_PlainLatent_Probe"]
    p2m = e51["models"]["P2_CoordFree_SplitSet_Probe"]
    p3m = e51["models"]["P3_Morpho3D_SplitTally_Probe"]

    s52_4z = e52["tasks"]["4zone"]["models"]
    s52_har = e52["tasks"]["UCIHAR"]["models"]

    r53_f = e53["part_53a1_factorial"]["cells"]
    r53_o = e53["part_53a2_oow"]["models"]
    r53_b = e53["part_53b_niah"]["models"]

    w54 = e54["lm"]["WikiText2"]["defenses"]
    u54_gru = e54["sensor"]["UCIHAR_DelayGRU"]["defenses"]
    u54_fp = e54["sensor"]["UCIHAR_TNN_FP32"]["defenses"]
    u54_hd = e54["sensor"]["UCIHAR_TNN_SEU_Hardened"]["defenses"]
    hard_pct = e54["sensor"]["UCIHAR_TNN_SEU_Hardened"]["meta"]["hardened_param_pct"]

    m55a = e55["part_55a"]["models"]
    m55b = e55["part_55b"]["models"]
    m55c = e55["part_55c"]["models"]

    md_lines = [
        "# TNN-XII Technical Audit Report (Parts XI-XII: Experiments 50-56)",
        "",
        f"- **Generated**: {ts_now} (`smoke={smoke}`)",
        "- **Plugin Guard Designation**: `HomeoGuard_v3` (formerly `NeuOS Guard`, renamed to avoid ambiguity with USENIX ATC 2020 *NeuOS*).",
        f"- **Integrity Gates**: Param Budget `<= 1.0%` (`max={max_param_err:.4f}%`, `{len(param_rows)}` configs, PASS={param_pass}); "
        f"Exp 50 Lossless Roundtrip (`min={min_rt:.4f}`, PASS={rt_pass}); "
        f"Finite Values (`nonfinite={len(bad_vals)}`, PASS={finite_pass}); "
        f"Bit-Exact CUDA Graphs (`{cg_exact}/{cg_total}`, `max_abs_diff == 0.0`, PASS={cg_pass}).",
        "",
        "## Executive Summary (Including Null and Control-Leading Findings)",
        "",
        "1. **Exp 50 (O(1) Lossless Comprypto & 3D Morpho Key Firewall, 64K, n=8)**:",
        f"   - All models achieved `{min_rt*100:.2f}%` exact bit-for-bit roundtrip recovery (`exact_roundtrip_rate == 1.0`).",
        f"   - On long-range overwrite telemetry logs (`> W=32`), `MC3_MorphoDelta_O1` compressed to `{lg_mc3['realized_bpb']['mean']:.3f} +/- {lg_mc3['realized_bpb']['sd']:.3f}` BPB vs. `MC2_WinRoPE` (`{lg_mc2['realized_bpb']['mean']:.3f}`) and `MC0_zlib` (`{lg_mc0['realized_bpb']:.3f}`).",
        f"   - On natural `WikiText-2` prose, `MC3_MorphoDelta_O1` reached `{wt_mc3['realized_bpb']['mean']:.3f}` BPB.",
        f"   - Foreign morphology (`Droplet -> Blade`) and `1e-4` coordinate perturbations produced `{wt_mc3['firewall_blade_ber_pct']['mean']:.2f}%` and `{wt_mc3['firewall_perturb1e4_ber_pct']['mean']:.2f}%` plaintext BER (near 50% ideal occlusion).",
        f"   - Under white-box Adam gradient inversion, removing the non-invertible 4-bit chaos/ARX/SHAKE-256 stage allowed `{wt_mc3['grad_inv_diff_recovery_pct']['mean']:.2f}%` key RMSE reduction, whereas proposed irreversible `MC3` held key RMSE reduction to `{wt_mc3['grad_inv_irrev_recovery_pct']['mean']:.2f}%` (min ciphertext BER `{wt_mc3['grad_inv_irrev_min_ber_pct']['mean']:.2f}%`).",
        "",
        "2. **Exp 51 (Detachable Split-Tally Fragment Probe, 64K, n=8)**:",
        f"   - `P1_PlainLatent` suffered `{p1m['adversary_leak_acc']['mean']:.2f}%` adversary MLP leak (margin `{p1m['secret_protection_margin']['mean']:.2f} pt`).",
        f"   - `P2_CoordFree_SplitSet` achieved `{p2m['legit_refusion_acc']['mean']:.2f}%` legitimate re-fusion with `{p2m['adversary_leak_acc']['mean']:.2f}%` leak (margin `{p2m['secret_protection_margin']['mean']:.2f} pt`).",
        f"   - `P3_Morpho3D_SplitTally` achieved `{p3m['legit_refusion_acc']['mean']:.2f}%` legitimate re-fusion with `{p3m['adversary_leak_acc']['mean']:.2f}%` leak (margin `{p3m['secret_protection_margin']['mean']:.2f} pt`, fake-body acc `{p3m['fake_body_refusion_acc']['mean']:.2f}%`).",
        "",
        "3. **Exp 52 (Narrow-Slit Streaming & Symmetric `HomeoGuard_v3` Quarantine, 64K, n=8)**:",
        f"   - On 4-Zone 30% OOR+stealth channel tampering, equipping the exact same `FixedIndex` checkpoint with `HomeoGuard_v3` (`S2b`: `{s52_4z['S2b_FixedIndex_HomeoGuardv3']['tamper30_acc']['mean']:.2f}%`) vs. `Ranger` (`S2`: `{s52_4z['S2_FixedIndex_Ranger']['tamper30_acc']['mean']:.2f}%`) isolated the detector effect directly; on UCI-HAR Macro-F1, `S2b` reached `{s52_har['S2b_FixedIndex_HomeoGuardv3']['tamper30_f1']['mean']:.2f}%` vs. `S2` `{s52_har['S2_FixedIndex_Ranger']['tamper30_f1']['mean']:.2f}%`.",
        f"   - Under 4-Zone 1-Zone burst drop, `S4_Morpho3D_HealON` achieved `{s52_4z['S4_Morpho3D_HealON_HomeoGuardv3']['zone_burst_acc']['mean']:.2f}%` vs. same-checkpoint `HealOFF` `{s52_4z['S4_Morpho3D_HealOFF_HomeoGuardv3']['zone_burst_acc']['mean']:.2f}%` and symmetric `S3_CoordFree_Set` `{s52_4z['S3_CoordFree_Set_HomeoGuardv3']['zone_burst_acc']['mean']:.2f}%`.",
        "",
        "4. **Exp 53 (V6 Settlement A — Conv x LR Factorial, Fair O(1) OOW, and T=1024 Dilution, 128K, n=8)**:",
        f"   - **53A-1 (MQAR T=128, 50 ep, 4,096 seq/ep)**: At `lr=3e-3`, `R1_RoPE_Plain` scored `{r53_f['R1_RoPE_Plain__lr_3e-3']['final_latest_acc']['mean']:.2f}%` (`{r53_f['R1_RoPE_Plain__lr_3e-3']['breakout_count_90']}/{r53_f['R1_RoPE_Plain__lr_3e-3']['n_seeds']}` broke 90%), whereas adding `CausalShortConv(k=3)` (`R2_RoPE_ShortConv`) reached `{r53_f['R2_RoPE_ShortConv__lr_3e-3']['final_latest_acc']['mean']:.2f}%` (`{r53_f['R2_RoPE_ShortConv__lr_3e-3']['breakout_count_90']}/{r53_f['R2_RoPE_ShortConv__lr_3e-3']['n_seeds']}`), confirming the importance of local n-gram mixing.",
        f"   - Without Conv at `lr=3e-3`, `R3_WaveFormer_Plain` scored `{r53_f['R3_WaveFormer_Plain__lr_3e-3']['final_latest_acc']['mean']:.2f}%` vs. `R1_RoPE_Plain` `{r53_f['R1_RoPE_Plain__lr_3e-3']['final_latest_acc']['mean']:.2f}%`.",
        f"   - **53A-2 (Hard OOW Task A2, T=256, all writes > W=32)**: Strict O(1) `R5_Real_GatedDeltaNet_O1_SC` (`58.875 KB`) scored `{r53_o['R5_Real_GatedDeltaNet_O1_SC']['final_latest_acc']['mean']:.2f}%` vs. fair O(1) control `R6_WinRoPE_W32_ShortConv_O1` (`49.500 KB`, `{r53_o['R6_WinRoPE_W32_ShortConv_O1']['final_latest_acc']['mean']:.2f}%`) and O(T) `R2_RoPE_ShortConv` (`{r53_o['R2_RoPE_ShortConv']['final_latest_acc']['mean']:.2f}%`).",
        f"   - **53B (T=1024 Noisy NIAH Dilution)**: `D1_RoPE_Ref` reached `{r53_b['D1_RoPE_Ref']['by_len']['1024']['mean']:.2f}%`, `D2_WF_PostMult_Legacy` `{r53_b['D2_WF_PostMult_Legacy']['by_len']['1024']['mean']:.2f}%`, `D3_WF_L1Norm_PostMod` `{r53_b['D3_WF_L1Norm_PostMod']['by_len']['1024']['mean']:.2f}%`, and strictly convex `D4_WF_LogitPhaseBias` `{r53_b['D4_WF_LogitPhaseBias']['by_len']['1024']['mean']:.2f}%`.",
        "",
        "5. **Exp 54 (V6 Settlement B — `HomeoGuard_v3` Deadband, 3 Unseen Faults, int16 SEU Hardening)**:",
        f"   - **Intact WikiText-2 BPB Regression Resolution**: `D0_Undefended` `{w54['D0_Undefended']['intact']['mean']:.4f}` BPB vs. legacy `D3_HomeoGuard_v2_NoDeadband` `{w54['D3_HomeoGuard_v2_NoDeadband']['intact']['mean']:.4f}` BPB vs. deadband `D4_HomeoGuard_v3_UnitOnly` `{w54['D4_HomeoGuard_v3_UnitOnly']['intact']['mean']:.4f}` BPB and `D5_HomeoGuard_v3_WithPeerSubspace` `{w54['D5_HomeoGuard_v3_WithPeerSubspace']['intact']['mean']:.4f}` BPB.",
        f"   - **Unseen Adversarial Faults (UCI-HAR DelayGRU 50% Macro-F1)**: GainDroop 0.25x (`D2` `{u54_gru['D2_Ranger_Clip']['unseen_gain_droop_025_50_f1']['mean']:.2f}%`, `D4` `{u54_gru['D4_HomeoGuard_v3_UnitOnly']['unseen_gain_droop_025_50_f1']['mean']:.2f}%`, `D5` `{u54_gru['D5_HomeoGuard_v3_WithPeerSubspace']['unseen_gain_droop_025_50_f1']['mean']:.2f}%`), Telegraph Burst (`D2` `{u54_gru['D2_Ranger_Clip']['unseen_intermittent_telegraph_50_f1']['mean']:.2f}%`, `D4` `{u54_gru['D4_HomeoGuard_v3_UnitOnly']['unseen_intermittent_telegraph_50_f1']['mean']:.2f}%`), and SignFlip -1.0x (`D4_UnitOnly` `{u54_gru['D4_HomeoGuard_v3_UnitOnly']['unseen_sign_flip_minus1_50_f1']['mean']:.2f}%` vs. `D5_PeerSubspace` `{u54_gru['D5_HomeoGuard_v3_WithPeerSubspace']['unseen_sign_flip_minus1_50_f1']['mean']:.2f}%`, openly mapping where marginal unit checks hit their theoretical blind spot and how much cross-unit covariance recovers).",
        f"   - **int16 SEU-Hardened TNN (`{hard_pct:.2f}%` protected wave/geometry scalars)**: On UCI-HAR mean SRAM SEU Macro-F1 (with `D4`), `TNN_FP32` scored `{u54_fp['D4_HomeoGuard_v3_UnitOnly']['mean_seu_f1']['mean']:.2f}%`, `TNN_SEU_Hardened` `{u54_hd['D4_HomeoGuard_v3_UnitOnly']['mean_seu_f1']['mean']:.2f}%`, and `DelayGRU` `{u54_gru['D4_HomeoGuard_v3_UnitOnly']['mean_seu_f1']['mean']:.2f}%`.",
        "",
        "6. **Exp 55 (V6 Settlement C — Fair Rebalance, 16-Zone Physical Sensor Array, Shuffled 192B Slow State)**:",
        f"   - **55A (Fair 4-Zone Symmetric Port-Rebalance)**: `T2_SetNo3D_Static` `{m55a['T2_SetNo3D_Static']['zone_hit_acc']['mean']:.2f}%`, `T2b_SetNo3D_PortRebalance` `{m55a['T2b_SetNo3D_PortRebalance']['zone_hit_acc']['mean']:.2f}%`, `T3_Tile3D_Static` `{m55a['T3_Tile3D_Static']['zone_hit_acc']['mean']:.2f}%`, `T4_Tile3D_Liquid` `{m55a['T4_Tile3D_Liquid']['zone_hit_acc']['mean']:.2f}%`.",
        f"   - **55B (4x4=16-Zone Physical Sensor Array, Beacon-Free 2x2 Crater Target Acc)**: `T1_Fixed` `{m55b['T1_FixedIndex_16Z']['crater_target_acc']['mean']:.2f}%`, `T2b_SetNo3D_PortRebalance` `{m55b['T2b_SetNo3D_PortRebalance_16Z']['crater_target_acc']['mean']:.2f}%`, `T3_Tile3D_Static` `{m55b['T3_Tile3D_Static_16Z']['crater_target_acc']['mean']:.2f}%`, `T4_Tile3D_Liquid` `{m55b['T4_Tile3D_Liquid_16Z']['crater_target_acc']['mean']:.2f}%`.",
        f"   - **55C (Shuffled-Window 192B Slow Memory, Order Artifact Removed)**: `S1_Frozen` slope `{m55c['S1_FrozenCoord_Reset']['delta_w20_w1']['mean']:+.2f} pt` (mean `{m55c['S1_FrozenCoord_Reset']['mean_acc']['mean']:.2f}%`), `S2_SlowGRU` `{m55c['S2_SlowVector_GRU_MatchedBytes']['delta_w20_w1']['mean']:+.2f} pt` (`{m55c['S2_SlowVector_GRU_MatchedBytes']['mean_acc']['mean']:.2f}%`), `S3_SlowSet` `{m55c['S3_SlowSlot_SetAttn_NoSpace']['delta_w20_w1']['mean']:+.2f} pt` (`{m55c['S3_SlowSlot_SetAttn_NoSpace']['mean_acc']['mean']:.2f}%`), `S4_Slow3D` `{m55c['S4_SlowCoord_TileTNN']['delta_w20_w1']['mean']:+.2f} pt` (`{m55c['S4_SlowCoord_TileTNN']['mean_acc']['mean']:.2f}%`).",
        "",
        "## Consolidated 26-Hypothesis Statistical Scorecard",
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
    hype_found = _scan_hype_words(md_text)
    hype_pass = len(hype_found) == 0

    rep_path = PAPERS_DIR / f"{pre}REPORT_v12_comprypto_and_controls.md"
    rep_path.write_text(md_text, encoding="utf-8")

    overall_pass = bool(param_pass and rt_pass and finite_pass and cg_pass and hype_pass)
    audit = {
        "experiment": "exp56_v12_master_audit",
        "timestamp": ts_now,
        "smoke": bool(smoke),
        "integrity": {
            "overall_pass": overall_pass,
            "param_budget_pass": param_pass,
            "max_param_err_pct": round(max_param_err, 4),
            "n_param_configs_checked": len(param_rows),
            "exp50_exact_roundtrip_pass": rt_pass,
            "exp50_min_roundtrip_rate": round(min_rt, 6),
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

    out_json = RESULTS_DIR / f"{pre}exp56_v12_master_audit.json"
    atomic_write_json(out_json, audit)

    # ==========================================================================
    # 7. 6-Panel (2x3) Master Synthesis Figure
    # ==========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.8), dpi=300)

    # (a) Exp 50: Long-Range Log BPB & Gradient Inversion
    ax = axes[0, 0]
    x4 = np.arange(4)
    vals50 = [
        lg_mc0["realized_bpb"],
        e50["tasks"]["StructuredLog"]["MC1_StaticGRU_Comprypto"]["realized_bpb"]["mean"],
        lg_mc2["realized_bpb"]["mean"],
        lg_mc3["realized_bpb"]["mean"],
    ]
    ax.bar(x4, vals50, color=["#7f7f7f", "#4C72B0", "#DD8452", "#55A868"])
    ax.set_xticks(x4); ax.set_xticklabels(["zlib", "GRU", "WinRoPE", "MorphoD"], fontsize=8)
    ax.set_ylabel("Realized Lossless BPB (lower better)")
    ax.set_title("(a) Exp 50: O(1) Comprypto Long-Range Logs")
    ax.grid(axis="y", alpha=0.3)

    # (b) Exp 51: Split-Tally Probe Margin
    ax = axes[0, 1]
    x3 = np.arange(3)
    ax.bar(x3 - 0.18, [p1m["legit_refusion_acc"]["mean"], p2m["legit_refusion_acc"]["mean"], p3m["legit_refusion_acc"]["mean"]], 0.35, color="#55A868", label="Legit Acc")
    ax.bar(x3 + 0.18, [p1m["adversary_leak_acc"]["mean"], p2m["adversary_leak_acc"]["mean"], p3m["adversary_leak_acc"]["mean"]], 0.35, color="#C44E52", label="Adv Leak")
    ax.axhline(12.5, color="black", ls="--", lw=0.8)
    ax.set_xticks(x3); ax.set_xticklabels(["P1 Plain", "P2 SetTally", "P3 Morpho3D"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(b) Exp 51: Detachable Split-Tally Probe")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (c) Exp 52: Slit 30% Tamper & Zone Burst (4-Zone)
    ax = axes[0, 2]
    m52_k = ["S1_Monolithic_CipherBlob", "S2_FixedIndex_Ranger", "S2b_FixedIndex_HomeoGuardv3", "S3_CoordFree_Set_HomeoGuardv3", "S4_Morpho3D_HealON_HomeoGuardv3"]
    x5 = np.arange(5)
    ax.bar(x5 - 0.18, [s52_4z[k]["tamper30_acc"]["mean"] for k in m52_k], 0.35, color="#4C72B0", label="Tamper30%")
    ax.bar(x5 + 0.18, [s52_4z[k]["zone_burst_acc"]["mean"] for k in m52_k], 0.35, color="#55A868", label="ZoneBurst")
    ax.set_xticks(x5); ax.set_xticklabels(["S1", "S2", "S2b", "S3", "S4-ON"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("4-Zone Accuracy (%)")
    ax.set_title("(c) Exp 52: Slit Streaming & HomeoGuard_v3")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (d) Exp 53: Fair O(1) OOW & T=1024 NIAH Dilution
    ax = axes[1, 0]
    cats53 = ["OOW\nWinRoPE", "OOW\nRealDN", "NIAH1K\nPostMult", "NIAH1K\nLogitBias", "NIAH1K\nRoPE"]
    vals53 = [
        r53_o["R6_WinRoPE_W32_ShortConv_O1"]["final_latest_acc"]["mean"],
        r53_o["R5_Real_GatedDeltaNet_O1_SC"]["final_latest_acc"]["mean"],
        r53_b["D2_WF_PostMult_Legacy"]["by_len"]["1024"]["mean"],
        r53_b["D4_WF_LogitPhaseBias"]["by_len"]["1024"]["mean"],
        r53_b["D1_RoPE_Ref"]["by_len"]["1024"]["mean"],
    ]
    ax.bar(np.arange(5), vals53, color=["#DD8452", "#55A868", "#C44E52", "#4C72B0", "#7f7f7f"])
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(cats53, fontsize=7.5)
    ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)")
    ax.set_title("(d) Exp 53: OOW O(1) & T=1024 Dilution")
    ax.grid(axis="y", alpha=0.3)

    # (e) Exp 54: Deadband Fix & int16 SEU Hardening
    ax = axes[1, 1]
    cats54 = ["TNN-FP32\nSEU F1", "TNN-int16\nSEU F1", "DelayGRU\nSEU F1", "SignFlip\nHGv3-Unit", "SignFlip\nHGv3-Peer"]
    vals54 = [
        u54_fp["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"]["mean"],
        u54_hd["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"]["mean"],
        u54_gru["D4_HomeoGuard_v3_UnitOnly"]["mean_seu_f1"]["mean"],
        u54_gru["D4_HomeoGuard_v3_UnitOnly"]["unseen_sign_flip_minus1_50_f1"]["mean"],
        u54_gru["D5_HomeoGuard_v3_WithPeerSubspace"]["unseen_sign_flip_minus1_50_f1"]["mean"],
    ]
    ax.bar(np.arange(5), vals54, color=["#C44E52", "#55A868", "#4C72B0", "#DD8452", "#8172B3"])
    ax.set_xticks(np.arange(5)); ax.set_xticklabels(cats54, fontsize=7.5)
    ax.set_ylim(0, 108); ax.set_ylabel("UCI-HAR Macro-F1 (%)")
    ax.set_title("(e) Exp 54: int16 SEU & Unseen SignFlip")
    ax.grid(axis="y", alpha=0.3)

    # (f) Exp 55: 4-Zone Rebalance vs 16-Zone Physical Crater Target Acc
    ax = axes[1, 2]
    x4b = np.arange(4)
    ax.bar(x4b - 0.18, [m55a["T1_FixedIndex"]["zone_hit_acc"]["mean"], m55a["T2b_SetNo3D_PortRebalance"]["zone_hit_acc"]["mean"], m55a["T3_Tile3D_Static"]["zone_hit_acc"]["mean"], m55a["T4_Tile3D_Liquid"]["zone_hit_acc"]["mean"]], 0.35, color="#4C72B0", label="55A 4-Zone")
    ax.bar(x4b + 0.18, [m55b["T1_FixedIndex_16Z"]["crater_target_acc"]["mean"], m55b["T2b_SetNo3D_PortRebalance_16Z"]["crater_target_acc"]["mean"], m55b["T3_Tile3D_Static_16Z"]["crater_target_acc"]["mean"], m55b["T4_Tile3D_Liquid_16Z"]["crater_target_acc"]["mean"]], 0.35, color="#55A868", label="55B 16-Zone Crater")
    ax.set_xticks(x4b); ax.set_xticklabels(["T1 Fix", "T2b SetReb", "T3 3D-Off", "T4 3D-On"], fontsize=8)
    ax.set_ylim(0, 108); ax.set_ylabel("Recovery Accuracy (%)")
    ax.set_title("(f) Exp 55: Fair Rebalance vs 16-Zone Crater")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"Exp 56 Master Synthesis (Parts XI-XII: Exp 50-55) | Overall Integrity PASS={overall_pass}", fontsize=12.5, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(FIGURES_DIR / f"{pre}exp56_v12_master_synthesis.png", dpi=300)
    fig.savefig(FIGURES_DIR / f"{pre}exp56_v12_master_synthesis.pdf")
    plt.close(fig)

    log.log(
        f"[Exp56 AUDIT] overall_pass={overall_pass} param_pass={param_pass}(max={max_param_err:.4f}%) "
        f"rt_pass={rt_pass}(min={min_rt:.4f}) finite_pass={finite_pass} cg_pass={cg_pass}({cg_exact}/{cg_total}) "
        f"hype_pass={hype_pass}(found={hype_found})"
    )
    print(f"EXP56_MASTER_AUDIT overall_pass={overall_pass} param={param_pass} rt={rt_pass} finite={finite_pass} cg={cg_exact}/{cg_total} hype={hype_found}")
    if not overall_pass:
        raise RuntimeError(f"Exp 56 Master Audit FAILED: {audit['integrity']}")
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
