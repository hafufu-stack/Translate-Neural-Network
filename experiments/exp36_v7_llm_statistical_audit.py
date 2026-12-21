"""
Exp 36 (TNN-VII & TNN-LLM): Statistical Auditor, Integrity Verifier,
Cross-Experiment Synthesis Figure Generator, and REPORT_v7_llm.md Synthesizer.

Audits (READ-ONLY) all consolidated & per-condition JSON files across Exp 31 -- Exp 35:
  - Exp 31: results/exp31_squbit_spinor_interference.json (+ 30 per-condition JSONs)
  - Exp 32: results/exp32_snn_genesis_chaos_phase.json (+ 10 per-condition JSONs)
  - Exp 33A: results/exp33a_kernel_benchmark.json
  - Exp 33B: results/exp33_fast_kernel_and_long_horizon.json (+ 12 per-condition JSONs)
  - Exp 34: results/exp34_autoregressive_micro_llm.json (+ 12 per-condition JSONs)
  - Exp 35: results/exp35_pretrained_gpt2_liquid_sidecar.json (+ 6 per-condition JSONs)

Produces:
  - results/exp36_v7_llm_statistical_audit.json
  - figures/exp36_v7_llm_synthesis.png  (2 rows x 3 cols, 300 DPI, adjustText)
  - papers/REPORT_v7_llm.md              (outcome-neutral, zero banned words)

Usage:
  python experiments/exp36_v7_llm_statistical_audit.py
"""
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from adjustText import adjust_text

from src.tnn_v7.stats_v7 import (
    SEEDS_10,
    VAL_SEEDS,
    add_holm,
    atomic_write_json,
)

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
PAPERS = PROJECT_ROOT / "papers"

SEEDS_5 = [42, 137, 256, 512, 777]
VAL_SEED_1 = [101]

BANNED_WORDS = [
    "rigorous", "rigorously", "confound-free", "genuine", "genuinely",
    "proves", "prove", "proven", "dramatically", "dramatic", "breakthrough",
    "revolutionary", "paradigm-shifting", "unprecedented", "miraculous",
    "vastly superior", "quantum supremacy", "true quantum speedup",
    "remarkable", "remarkably", "striking", "strikingly", "compelling",
    "stunning", "superior", "overwhelming", "seamlessly", "effortlessly",
    "decisive", "beats", "outperforms", "pre-registered", "preregistered",
]

EXP31_SHORT = {
    "Q1_PosSoftmax_Static3D": "Q1 PosSoft",
    "Q2_ClassicalCosWave_Static3D": "Q2 CosWave",
    "Q3_UnitarySpinor_LinearReadout": "Q3 LinSpin",
    "Q4_SQubit_Spinor_Born_Static3D": "Q4 SQ-Born",
    "Q5_SQubit_ContextualPauli_Static3D": "Q5 SQ-Pauli",
}

EXP32_SHORT = {
    "G1_AlwaysStatic_Crystal": "G1 Crystal",
    "G2_AlwaysDynamic_Liquid": "G2 Liquid",
    "G3_SurprisePhase_DetUnfreeze_NoChaos": "G3 SurpDet",
    "G4_SurprisePhase_WhiteGaussian_Ctrl": "G4 SurpGauss",
    "G5_SurprisePhase_SNNGenesis_Chaos": "G5 SNN-Chaos",
}

EXP33_SHORT = {
    "R1_IsoMAC_Causal_Transformer": "R1 IsoTF",
    "R2_MultiTap_Delay_GRU": "R2 DelayGRU",
    "R3_TNN_VII_FP32": "R3 TNN-FP32",
    "R4_TNN_VII_4BitDelay_NoDither": "R4 4b-NoDith",
    "R5_TNN_VII_4BitDelay_GaussianSR": "R5 4b-Gauss",
    "R6_TNN_VII_4BitDelay_ChaosSR": "R6 4b-Chaos",
}

EXP34_SHORT = {
    "LM1_Pure_GRU_LM": "LM1 PureGRU",
    "LM2_MultiTap_Delay_GRU_LM": "LM2 DelayGRU",
    "LM3_IsoMAC_Causal_GPT_RoPE": "LM3 IsoGPT",
    "LM4_Windowed_GPT_RoPE": "LM4 WinGPT",
    "LM5_Pure_TNN_VII_LM": "LM5 PureTNN",
    "LM6_ExoCortex_WindowGPT_TNN_VII_LM": "LM6 ExoCortex",
}

EXP35_SHORT = {
    "P0_FullKV_GPT2_Ceiling": "P0 FullKV",
    "P1_Window32_Frozen_GPT2": "P1 Win32-Frz",
    "P2_Window32_IsoParam_LoRA": "P2 Win32-LoRA",
    "P3_Window32_GRU_Sidecar_Ctrl": "P3 GRU-Side",
    "P4_Window32_0D_MultiTap_Sidecar_Ctrl": "P4 0D-Side",
    "P5_Window32_TNN_VII_Liquid_Sidecar": "P5 TNN-Side",
}


def _load(name: str) -> Dict[str, Any]:
    p = RESULTS / name
    if not p.exists():
        raise FileNotFoundError(f"Missing required result file: {p}")
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _fmt_p(p: float) -> str:
    if p < 1e-4:
        return "<0.0001"
    return f"{p:.4f}"


def _fmt_ci(ci: Any, digits: int = 2) -> str:
    if not ci:
        return "[0.00, 0.00]"
    return f"[{ci[0]:+.{digits}f}, {ci[1]:+.{digits}f}]"


def _fmt_macs(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.3f}M"
    if val >= 1e3:
        return f"{val / 1e3:.1f}K"
    return f"{val:.0f}"


def _sig_star(p: float) -> str:
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _fmt_val_configs(val_configs: Dict[str, Any]) -> str:
    if not val_configs:
        return "none (frozen)"
    items = []
    for _, v in sorted(val_configs.items(), key=lambda kv: (kv[1]["lr"], kv[1]["sigma_0"])):
        s0 = v["sigma_0"]
        lbl = f"{v['lr']:.0e}" if s0 == 0.0 else f"{v['lr']:.0e}/s{s0:.2f}"
        sc_key = "val_mean" if "val_mean" in v else ("val_ce_mean" if "val_ce_mean" in v else None)
        val = v[sc_key] if sc_key else float(np.mean(v["val_scores"]))
        items.append(f"{lbl}:{val:.2f}")
    return ", ".join(items)


def _check_nan_recursive(obj: Any, path: str = "") -> List[str]:
    bad: List[str] = []
    if isinstance(obj, float):
        if math.isnan(obj):
            bad.append(f"{path}=NaN")
        elif math.isinf(obj) and not (path.endswith(".t_stat") or path.endswith(".cohen_dz")):
            bad.append(f"{path}=Inf")
    elif isinstance(obj, dict):
        for k, v in obj.items():
            bad.extend(_check_nan_recursive(v, f"{path}.{k}"))
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            bad.extend(_check_nan_recursive(v, f"{path}[{i}]"))
    return bad


def _verify_val_configs(
    val_configs: Dict[str, Any],
    expected_seeds: Sequence[int],
    min_configs: int,
    label: str,
) -> None:
    assert len(val_configs) >= min_configs, f"{label}: expected >= {min_configs} val_configs, got {len(val_configs)}"
    for ck, cv in val_configs.items():
        assert cv["val_seeds"] == list(expected_seeds), f"{label} {ck}: val_seeds={cv['val_seeds']}"
        scores = cv["val_scores"]
        assert len(scores) == len(expected_seeds), f"{label} {ck}: len(val_scores)={len(scores)}"
        for s in scores:
            assert not (math.isnan(s) or math.isinf(s)), f"{label} {ck}: invalid val_score {s}"


def audit_integrity(
    d31: Dict[str, Any],
    d32: Dict[str, Any],
    d33a: Dict[str, Any],
    d33b: Dict[str, Any],
    d34: Dict[str, Any],
    d35: Dict[str, Any],
) -> Dict[str, Any]:
    """Programmatically verifies seeds, val_seeds, +/-1.0% param caps, NaN/Inf, Idle-GPU, and CUDAGraph parity."""
    nan_issues: List[str] = []
    for name, data in [
        ("exp31", d31), ("exp32", d32), ("exp33a", d33a),
        ("exp33b", d33b), ("exp34", d34), ("exp35", d35),
    ]:
        nan_issues.extend(_check_nan_recursive(data, name))

    tmp_pts = sorted(p.name for p in RESULTS.glob("_tmp_*.pt"))
    assert len(tmp_pts) == 0, f"Temporary _tmp_*.pt files found in results/: {tmp_pts}"

    max_param_err_pct = 0.0
    n_trained_configs = 0
    cg_verified_count = 0
    cg_max_abs_diff = 0.0

    # --- Exp 31: 2 budgets x 3 tasks x 5 conditions = 30 configs (n=10, 60 ep, VAL_SEEDS=[101,202,303]) ---
    assert d31["val_seeds"] == VAL_SEEDS
    assert d31["test_seeds"] == SEEDS_10
    assert int(d31["epochs"]) == 60
    exp31_cg = 0
    for sc, tgt in [("8K", 8000), ("24K", 24000)]:
        for c in d31["conditions"]:
            ig = d31["idle_gpu_benchmark"]["scales"][sc][c]
            assert ig["cudagraph_bit_exact"] and ig["cudagraph_max_abs_diff"] == 0.0
            cg_max_abs_diff = max(cg_max_abs_diff, float(ig["cudagraph_max_abs_diff"]))
            exp31_cg += 1
        for tk in ("QA", "QB", "QC"):
            td = d31["scales"][sc]["tasks"][tk]
            pm = td["primary_metric"]
            for c in d31["conditions"]:
                hp = td["hparams"][c]
                err = abs(hp["params"] - tgt) / float(tgt) * 100.0
                assert err <= 1.0, f"Exp31 {sc} {tk} {c}: param err {err:.3f}%"
                max_param_err_pct = max(max_param_err_pct, err)
                assert len(td["per_seed"][c][pm]) == 10
                ckpt = _load(f"exp31_{sc}_{tk}_{c}.json")
                nan_issues.extend(_check_nan_recursive(ckpt, f"exp31_{sc}_{tk}_{c}"))
                assert [r["seed"] for r in ckpt["seeds"]] == SEEDS_10
                _verify_val_configs(ckpt["val_configs"], VAL_SEEDS, 4, f"Exp31 {sc} {tk} {c}")
                n_trained_configs += 1
    for ek, ev in d31["idle_gpu_benchmark"].get("extra_cudagraph_checks", {}).items():
        assert ev["bit_exact"] and ev["max_abs_diff"] == 0.0, f"Exp31 extra CG {ek}: {ev}"
        cg_max_abs_diff = max(cg_max_abs_diff, float(ev["max_abs_diff"]))
        exp31_cg += 1
    cg_verified_count += exp31_cg

    # --- Exp 32: 2 budgets x 5 conditions = 10 configs (n=10, 60 ep, VAL_SEEDS=[101,202,303]) ---
    assert d32["val_seeds"] == VAL_SEEDS
    assert d32["test_seeds"] == SEEDS_10
    assert int(d32["epochs"]) == 60
    exp32_cg = 0
    for sc, tgt in [("8K", 8000), ("24K", 24000)]:
        sd = d32["scales"][sc]
        for c in d32["conditions"]:
            ig = d32["idle_gpu_benchmark"]["scales"][sc][c]
            assert ig["cudagraph_bit_exact"] and ig["cudagraph_max_abs_diff"] == 0.0
            cg_max_abs_diff = max(cg_max_abs_diff, float(ig["cudagraph_max_abs_diff"]))
            exp32_cg += 1
            hp = sd["hparams"][c]
            err = abs(hp["params"] - tgt) / float(tgt) * 100.0
            assert err <= 1.0, f"Exp32 {sc} {c}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(sd["per_seed"][c]["overall"]) == 10
            ckpt = _load(f"exp32_{sc}_{c}.json")
            nan_issues.extend(_check_nan_recursive(ckpt, f"exp32_{sc}_{c}"))
            assert [r["seed"] for r in ckpt["seeds"]] == SEEDS_10
            _verify_val_configs(ckpt["val_configs"], VAL_SEEDS, 4, f"Exp32 {sc} {c}")
            n_trained_configs += 1
        les_cg = d32["idle_gpu_benchmark"]["scales"][sc]["G5_lesion30_cudagraph_check"]
        assert les_cg["bit_exact"] and les_cg["max_abs_diff"] == 0.0
        exp32_cg += 1
    cg_verified_count += exp32_cg

    # --- Exp 33A: Kernel benchmark (10 records) ---
    exp33a_cg = 0
    for rec in d33a["records"]:
        for impl in ("unfused", "slot_factorized"):
            sub = rec[impl]
            if not sub.get("oom", False):
                assert sub["cudagraph_bit_exact"] and sub["cudagraph_max_abs_diff"] == 0.0
                cg_max_abs_diff = max(cg_max_abs_diff, float(sub["cudagraph_max_abs_diff"]))
                exp33a_cg += 1
                if impl == "slot_factorized":
                    assert sub["fwd_equiv_pass"] and sub["fwd_max_abs_diff_vs_unfused"] < 1e-5
    cg_verified_count += exp33a_cg

    # --- Exp 33B: 2 tasks x 6 models = 12 configs (n=10, 60 ep, VAL_SEEDS=[101,202,303]) ---
    assert d33b["val_seeds"] == VAL_SEEDS
    assert d33b["test_seeds"] == SEEDS_10
    assert int(d33b["epochs"]) == 60
    exp33b_cg = 0
    for tk in ("RA", "RB"):
        td = d33b["tasks"][tk]
        for m in d33b["models"]:
            hp = td["hparams"][m]
            err = abs(hp["params"] - 24000) / 24000.0 * 100.0
            assert err <= 1.0, f"Exp33B {tk} {m}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(td["per_seed"][m]["intact"]) == 10
            ckpt = _load(f"exp33b_{tk}_{m}.json")
            nan_issues.extend(_check_nan_recursive(ckpt, f"exp33b_{tk}_{m}"))
            assert [r["seed"] for r in ckpt["seeds"]] == SEEDS_10
            _verify_val_configs(ckpt["val_configs"], VAL_SEEDS, 4, f"Exp33B {tk} {m}")
            ig = d33b["idle_gpu_33b"]["tasks"][tk]["models"][m]
            if not ig.get("stochastic_rng_in_forward", False):
                assert ig["cudagraph_bit_exact"] and ig["cudagraph_max_abs_diff"] == 0.0
                cg_max_abs_diff = max(cg_max_abs_diff, float(ig["cudagraph_max_abs_diff"]))
                exp33b_cg += 1
            n_trained_configs += 1
    cg_verified_count += exp33b_cg

    # --- Exp 34: 64K trained (2 tasks x 6 models = 12 configs, n=5, 20 ep, val_seeds=[101]) + 256K Idle-GPU ---
    assert d34["val_seeds"] == VAL_SEED_1
    assert d34["test_seeds"] == SEEDS_5
    assert int(d34["epochs"]) == 20
    assert int(d34["max_steps_per_epoch"]) == 12
    for tk in ("LMA", "LMB"):
        td = d34["scales"]["64K"]["tasks"][tk]
        pm = "test_bpb_128" if tk == "LMA" else "latest_acc"
        for m in d34["models"]:
            hp = td["hparams"][m]
            err = abs(hp["params"] - 64000) / 64000.0 * 100.0
            assert err <= 1.0, f"Exp34 64K {tk} {m}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(td["per_seed"][m][pm]) == 5
            ckpt = _load(f"exp34_64K_{tk}_{m}.json")
            nan_issues.extend(_check_nan_recursive(ckpt, f"exp34_64K_{tk}_{m}"))
            assert [r["seed"] for r in ckpt["seeds"]] == SEEDS_5
            _verify_val_configs(ckpt["val_configs"], VAL_SEED_1, 3, f"Exp34 64K {tk} {m}")
            n_trained_configs += 1
    for sc, tgt in [("64K", 64000), ("256K", 256000)]:
        ig_sc = d34["idle_gpu"]["scales"][sc]
        for m in d34["models"]:
            ig = ig_sc[m]
            err = abs(ig["params"] - tgt) / float(tgt) * 100.0
            assert err <= 1.0, f"Exp34 Idle {sc} {m}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            expected_o1 = (m != "LM3_IsoMAC_Causal_GPT_RoPE")
            assert ig["is_constant_o1_memory"] is expected_o1, f"Exp34 {sc} {m}: O(1) mismatch"

    # --- Exp 35: Frozen GPT-2 124M + 64K LoRA/Sidecars (n=5, 18 ep, val_seeds=[101]) ---
    assert d35["val_seeds"] == VAL_SEED_1
    assert d35["test_seeds"] == SEEDS_5
    assert int(d35["epochs"]) == 18
    assert int(d35["episodes_per_epoch"]) == 576
    for m in d35["models"]:
        assert len(d35["per_seed"][m]["narrative_ppl"]) == 5
        assert m in d35["decode_latency_ms_per_tok"]
        ckpt = _load(f"exp35_{m}.json")
        nan_issues.extend(_check_nan_recursive(ckpt, f"exp35_{m}"))
        assert [r["seed"] for r in ckpt["seeds"]] == SEEDS_5
        if m in ("P0_FullKV_GPT2_Ceiling", "P1_Window32_Frozen_GPT2"):
            assert int(d35["hparams"][m]["params"]) == 0
        else:
            err = abs(d35["hparams"][m]["params"] - 64000) / 64000.0 * 100.0
            assert err <= 1.0, f"Exp35 {m}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            _verify_val_configs(ckpt["val_configs"], VAL_SEED_1, 3, f"Exp35 {m}")
            n_trained_configs += 1

    assert len(nan_issues) == 0, f"NaN/Inf issues detected: {nan_issues[:5]}"
    return {
        "status": "PASSED",
        "total_trained_configs": n_trained_configs,
        "exp31_33_protocol": {
            "val_seeds": VAL_SEEDS,
            "test_seeds": SEEDS_10,
            "n_test_seeds": 10,
            "epochs": 60,
        },
        "exp34_protocol": {
            "val_seeds": VAL_SEED_1,
            "test_seeds": SEEDS_5,
            "n_test_seeds": 5,
            "epochs": 20,
            "steps_per_epoch": 12,
            "fixed_sigma0": float(d34["fixed_sigma0"]),
            "idle_scaling_256k": True,
        },
        "exp35_protocol": {
            "val_seeds": VAL_SEED_1,
            "test_seeds": SEEDS_5,
            "n_test_seeds": 5,
            "epochs": 18,
            "episodes_per_epoch": 576,
            "fixed_sigma0": float(d35["fixed_sigma0"]),
        },
        "max_param_err_pct": float(max_param_err_pct),
        "nan_inf_count": len(nan_issues),
        "tmp_pt_files_remaining": len(tmp_pts),
        "cudagraph_verified_deterministic_count": cg_verified_count,
        "cudagraph_max_abs_diff_all": float(cg_max_abs_diff),
        "exp33a_kernel_configs": len(d33a["records"]),
    }


def _classify_hypothesis(res: Dict[str, Any], higher_is_better: bool) -> Dict[str, Any]:
    """Computes directional Cohen's dz (+ favors A, - favors B), win rate, and neutral outcome classification."""
    n = int(res["n"])
    ph = float(res.get("p_holm", res["p_t"]))
    pt = float(res["p_t"])
    p_tost = float(res["p_tost"])
    dz = float(res["cohen_dz"])
    dir_dz = dz if higher_is_better else -dz
    wins_better = int(res["wins_a"] if higher_is_better else res["wins_b"])
    losses_better = int(res["wins_b"] if higher_is_better else res["wins_a"])
    ties = int(res["ties"])
    win_pct = 100.0 * wins_better / float(max(1, n))

    if ph < 0.05:
        if dir_dz > 0:
            outcome = "TNN-VII advantage"
        else:
            outcome = "Competitor advantage"
    elif p_tost < 0.05:
        outcome = "TOST equivalent"
    else:
        outcome = "No sig. diff detected"

    return {
        "directional_dz": float(dir_dz),
        "wins_better": wins_better,
        "losses_better": losses_better,
        "ties": ties,
        "win_pct": float(win_pct),
        "p_t": pt,
        "p_holm": ph,
        "p_wilcoxon": float(res["p_wilcoxon"]),
        "p_tost": p_tost,
        "outcome": outcome,
    }


def build_20_hypothesis_scorecard(
    d31: Dict[str, Any],
    d32: Dict[str, Any],
    d33b: Dict[str, Any],
    d34: Dict[str, Any],
    d35: Dict[str, Any],
) -> List[Dict[str, Any]]:
    raw_specs = [
        # Exp 31 (4 hypotheses, n=10)
        ("H01", "Exp 31", "E31 8K QB: Q5 Pauli vs Q2 CosWave", True, "pt",
         d31["scales"]["8K"]["tasks"]["QB"]["tests"]["overall"]["Q5_SQubit_ContextualPauli_Static3D__vs__Q2_ClassicalCosWave_Static3D"]),
        ("H02", "Exp 31", "E31 8K QB: Q5 Pauli vs Q4 Born", True, "pt",
         d31["scales"]["8K"]["tasks"]["QB"]["tests"]["overall"]["Q5_SQubit_ContextualPauli_Static3D__vs__Q4_SQubit_Spinor_Born_Static3D"]),
        ("H03", "Exp 31", "E31 24K QC: Q4 Born vs Q2 CosWave", True, "pt",
         d31["scales"]["24K"]["tasks"]["QC"]["tests"]["overall"]["Q4_SQubit_Spinor_Born_Static3D__vs__Q2_ClassicalCosWave_Static3D"]),
        ("H04", "Exp 31", "E31 24K QA: Q4 Born vs Q1 PosSoft", True, "pt",
         d31["scales"]["24K"]["tasks"]["QA"]["tests"]["overall"]["Q4_SQubit_Spinor_Born_Static3D__vs__Q1_PosSoftmax_Static3D"]),
        # Exp 32 (3 hypotheses, n=10)
        ("H05", "Exp 32", "E32 24K: G5 Chaos vs G1 Crystal (Ov)", True, "pt",
         d32["scales"]["24K"]["tests"]["overall"]["G5_SurprisePhase_SNNGenesis_Chaos__vs__G1_AlwaysStatic_Crystal"]),
        ("H06", "Exp 32", "E32 24K: G5 Chaos vs G4 Gauss (L50)", True, "pt",
         d32["scales"]["24K"]["tests"]["lesion50_overall"]["G5_SurprisePhase_SNNGenesis_Chaos__vs__G4_SurprisePhase_WhiteGaussian_Ctrl"]),
        ("H07", "Exp 32", "E32 24K: G5 vs G1 (Shock g_liq)", True, "gate",
         d32["scales"]["24K"]["tests"]["g_liq_shock"]["G5_SurprisePhase_SNNGenesis_Chaos__vs__G1_AlwaysStatic_Crystal"]),
        # Exp 33B (4 hypotheses, n=10)
        ("H08", "Exp 33B", "E33B RA: R3 TNN vs R1 IsoTF (Int)", True, "pt",
         d33b["tasks"]["RA"]["tests"]["arch"]["intact"]["R3_TNN_VII_FP32__vs__R1_IsoMAC_Causal_Transformer"]),
        ("H09", "Exp 33B", "E33B RA: R3 TNN vs R1 IsoTF (L30)", True, "pt",
         d33b["tasks"]["RA"]["tests"]["arch"]["lesion30"]["R3_TNN_VII_FP32__vs__R1_IsoMAC_Causal_Transformer"]),
        ("H10", "Exp 33B", "E33B RB: R3 TNN vs R1 IsoTF (L30)", True, "pt",
         d33b["tasks"]["RB"]["tests"]["arch"]["lesion30"]["R3_TNN_VII_FP32__vs__R1_IsoMAC_Causal_Transformer"]),
        ("H11", "Exp 33B", "E33B RA: R6 ChaosSR vs R4 NoDith", True, "pt",
         d33b["tasks"]["RA"]["tests"]["quant"]["intact"]["R6_TNN_VII_4BitDelay_ChaosSR__vs__R4_TNN_VII_4BitDelay_NoDither"]),
        # Exp 34 (5 hypotheses, n=5)
        ("H12", "Exp 34", "E34 LMA: LM6 Exo vs LM3 IsoGPT (128)", False, "BPB",
         d34["scales"]["64K"]["tasks"]["LMA"]["tests"]["test_bpb_128"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM3_IsoMAC_Causal_GPT_RoPE"]),
        ("H13", "Exp 34", "E34 LMA: LM6 Exo vs LM3 IsoGPT (512)", False, "BPB",
         d34["scales"]["64K"]["tasks"]["LMA"]["tests"]["test_bpb_512"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM3_IsoMAC_Causal_GPT_RoPE"]),
        ("H14", "Exp 34", "E34 LMA: LM6 Exo vs LM4 WinGPT (128)", False, "BPB",
         d34["scales"]["64K"]["tasks"]["LMA"]["tests"]["test_bpb_128"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM4_Windowed_GPT_RoPE"]),
        ("H15", "Exp 34", "E34 LMA: LM5 TNN vs LM1 GRU (128)", False, "BPB",
         d34["scales"]["64K"]["tasks"]["LMA"]["tests"]["test_bpb_128"]["LM5_Pure_TNN_VII_LM__vs__LM1_Pure_GRU_LM"]),
        ("H16", "Exp 34", "E34 LMA: LM5 TNN vs LM1 GRU (L30)", False, "BPB",
         d34["scales"]["64K"]["tasks"]["LMA"]["tests"]["lesion30_bpb"]["LM5_Pure_TNN_VII_LM__vs__LM1_Pure_GRU_LM"]),
        # Exp 35 (4 hypotheses, n=5)
        ("H17", "Exp 35", "E35 GPT2: P5 TNN vs P1 FrzWin32 (PPL)", False, "PPL",
         d35["tests"]["narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P1_Window32_Frozen_GPT2"]),
        ("H18", "Exp 35", "E35 GPT2: P5 TNN vs P3 GRU (PPL)", False, "PPL",
         d35["tests"]["narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P3_Window32_GRU_Sidecar_Ctrl"]),
        ("H19", "Exp 35", "E35 GPT2: P5 TNN vs P3 GRU (LatAcc)", True, "pt",
         d35["tests"]["latest_acc"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P3_Window32_GRU_Sidecar_Ctrl"]),
        ("H20", "Exp 35", "E35 GPT2: P5 TNN vs P2 LoRA (L50 PPL)", False, "PPL",
         d35["tests"]["lesion50_narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P2_Window32_IsoParam_LoRA"]),
    ]
    out: List[Dict[str, Any]] = []
    for hid, exp, lbl, hib, unit, res in raw_specs:
        cls = _classify_hypothesis(res, hib)
        out.append({
            "id": hid,
            "exp": exp,
            "label": lbl,
            "n_seeds": int(res["n"]),
            "higher_is_better": hib,
            "unit": unit,
            "res": res,
            **cls,
        })
    return out


def build_pitman_morgan_audit(
    d31: Dict[str, Any],
    d32: Dict[str, Any],
    d33b: Dict[str, Any],
    d34: Dict[str, Any],
    d35: Dict[str, Any],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    def _add(exp: str, label: str, res: Dict[str, Any]):
        rows.append({
            "exp": exp,
            "label": label,
            "n_seeds": int(res["n"]),
            "sd_a": float(res["sd_a"]),
            "sd_b": float(res["sd_b"]),
            "sd_ratio": float(res["sd_ratio"]),
            "r_uv": float(res["r_uv"]),
            "t_pm": float(res["t_pm"]),
            "p_pm": float(res["p_pm"]),
            "p_pm_holm": float(res.get("p_pm_holm", res["p_pm"])),
            "mean_diff": float(res["mean_diff"]),
            "p_t": float(res["p_t"]),
        })

    # Exp 31
    for sc in ("8K", "24K"):
        for tk in ("QA", "QB", "QC"):
            pm_tests = d31["scales"][sc]["tasks"][tk]["tests"]["overall"]
            _add("Exp 31", f"E31 {sc} {tk}: Q4/Q2", pm_tests["Q4_SQubit_Spinor_Born_Static3D__vs__Q2_ClassicalCosWave_Static3D"])
            _add("Exp 31", f"E31 {sc} {tk}: Q5/Q4", pm_tests["Q5_SQubit_ContextualPauli_Static3D__vs__Q4_SQubit_Spinor_Born_Static3D"])

    # Exp 32
    for sc in ("8K", "24K"):
        t_ov = d32["scales"][sc]["tests"]["overall"]
        t_l5 = d32["scales"][sc]["tests"]["lesion50_overall"]
        _add("Exp 32", f"E32 {sc}: G5/G2 (Overall)", t_ov["G5_SurprisePhase_SNNGenesis_Chaos__vs__G2_AlwaysDynamic_Liquid"])
        _add("Exp 32", f"E32 {sc}: G5/G4 (Overall)", t_ov["G5_SurprisePhase_SNNGenesis_Chaos__vs__G4_SurprisePhase_WhiteGaussian_Ctrl"])
        _add("Exp 32", f"E32 {sc}: G5/G2 (L50)", t_l5["G5_SurprisePhase_SNNGenesis_Chaos__vs__G2_AlwaysDynamic_Liquid"])
        _add("Exp 32", f"E32 {sc}: G5/G4 (L50)", t_l5["G5_SurprisePhase_SNNGenesis_Chaos__vs__G4_SurprisePhase_WhiteGaussian_Ctrl"])

    # Exp 33B
    for tk in ("RA", "RB"):
        ta = d33b["tasks"][tk]["tests"]["arch"]
        _add("Exp 33B", f"E33B {tk}: R3/R1 (Intact)", ta["intact"]["R3_TNN_VII_FP32__vs__R1_IsoMAC_Causal_Transformer"])
        _add("Exp 33B", f"E33B {tk}: R3/R2 (Intact)", ta["intact"]["R3_TNN_VII_FP32__vs__R2_MultiTap_Delay_GRU"])
        _add("Exp 33B", f"E33B {tk}: R3/R1 (L30)", ta["lesion30"]["R3_TNN_VII_FP32__vs__R1_IsoMAC_Causal_Transformer"])
        _add("Exp 33B", f"E33B {tk}: R6/R3 (L30)", ta["lesion30"]["R6_TNN_VII_4BitDelay_ChaosSR__vs__R3_TNN_VII_FP32"])

    # Exp 34 (64K, n=5)
    lma_t = d34["scales"]["64K"]["tasks"]["LMA"]["tests"]
    lmb_t = d34["scales"]["64K"]["tasks"]["LMB"]["tests"]
    _add("Exp 34", "E34 LMA: LM6/LM3 (128)", lma_t["test_bpb_128"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM3_IsoMAC_Causal_GPT_RoPE"])
    _add("Exp 34", "E34 LMA: LM6/LM4 (128)", lma_t["test_bpb_128"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM4_Windowed_GPT_RoPE"])
    _add("Exp 34", "E34 LMA: LM6/LM2 (128)", lma_t["test_bpb_128"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM2_MultiTap_Delay_GRU_LM"])
    _add("Exp 34", "E34 LMA: LM5/LM1 (128)", lma_t["test_bpb_128"]["LM5_Pure_TNN_VII_LM__vs__LM1_Pure_GRU_LM"])
    _add("Exp 34", "E34 LMA: LM5/LM1 (L30)", lma_t["lesion30_bpb"]["LM5_Pure_TNN_VII_LM__vs__LM1_Pure_GRU_LM"])
    _add("Exp 34", "E34 LMB: LM6/LM4 (Latest)", lmb_t["latest_acc"]["LM6_ExoCortex_WindowGPT_TNN_VII_LM__vs__LM4_Windowed_GPT_RoPE"])

    # Exp 35 (n=5)
    t35 = d35["tests"]
    _add("Exp 35", "E35 GPT2: P5/P2 (Narr PPL)", t35["narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P2_Window32_IsoParam_LoRA"])
    _add("Exp 35", "E35 GPT2: P5/P3 (Narr PPL)", t35["narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P3_Window32_GRU_Sidecar_Ctrl"])
    _add("Exp 35", "E35 GPT2: P5/P3 (L30 PPL)", t35["lesion30_narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P3_Window32_GRU_Sidecar_Ctrl"])
    _add("Exp 35", "E35 GPT2: P5/P4 (L30 PPL)", t35["lesion30_narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P4_Window32_0D_MultiTap_Sidecar_Ctrl"])
    _add("Exp 35", "E35 GPT2: P5/P3 (L50 PPL)", t35["lesion50_narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P3_Window32_GRU_Sidecar_Ctrl"])
    _add("Exp 35", "E35 GPT2: P5/P4 (L50 PPL)", t35["lesion50_narrative_ppl"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P4_Window32_0D_MultiTap_Sidecar_Ctrl"])
    _add("Exp 35", "E35 GPT2: P5/P2 (L50 Acc)", t35["lesion50_latest_acc"]["P5_Window32_TNN_VII_Liquid_Sidecar__vs__P2_Window32_IsoParam_LoRA"])

    return rows


def build_pareto_synthesis(
    d32: Dict[str, Any],
    d33b: Dict[str, Any],
    d34: Dict[str, Any],
    d35: Dict[str, Any],
) -> List[Dict[str, Any]]:
    """Unified Memory-Latency-Accuracy-Lesion Pareto dataset spanning Exp 32 -- Exp 35."""
    items: List[Dict[str, Any]] = []

    # Exp 32 (24K)
    for c in d32["conditions"]:
        ig = d32["idle_gpu_benchmark"]["scales"]["24K"][c]
        dc = d32["scales"]["24K"]["desc"][c]
        ov = float(dc["overall"]["mean"])
        l30 = float(dc["lesion30_overall"]["mean"])
        items.append({
            "exp": "Exp 32 (24K)",
            "model": c,
            "short": EXP32_SHORT[c],
            "params": int(ig["params"]),
            "macs": float(d32["scales"]["24K"]["hparams"][c]["macs"]),
            "latency_ms": float(ig["cudagraph_ms_per_batch"]),
            "latency_unit": "ms/batch (B=256, T=24, CG)",
            "mem_value": float(ig["peak_vram_mb"]),
            "mem_unit": "Peak VRAM (MB)",
            "intact_metric": ov,
            "lesion_metric": l30,
            "metric_label": f"L30={l30:.1f}%",
            "retention_pct": 100.0 * l30 / max(1e-6, ov),
        })

    # Exp 33B (24K RA & RB)
    for tk in ("RA", "RB"):
        td = d33b["tasks"][tk]
        for m in d33b["models"]:
            ig = d33b["idle_gpu_33b"]["tasks"][tk]["models"][m]
            dc = td["desc"][m]
            intact = float(dc["intact"]["mean"])
            l30 = float(dc["lesion30"]["mean"])
            items.append({
                "exp": f"Exp 33B ({tk}, 24K)",
                "model": m,
                "short": f"{tk}:{EXP33_SHORT[m]}",
                "params": int(ig["params"]),
                "macs": float(ig["macs"]),
                "latency_ms": float(ig["cudagraph_ms_per_batch"]),
                "latency_unit": "ms/batch (B=128, CG)",
                "mem_value": float(ig["peak_vram_mb"]),
                "mem_unit": "Peak VRAM (MB)",
                "intact_metric": intact,
                "lesion_metric": l30,
                "metric_label": f"L30={l30:.1f}%",
                "retention_pct": 100.0 * l30 / max(1e-6, intact),
            })

    # Exp 34 (64K LM-A)
    ig34 = d34["idle_gpu"]["scales"]["64K"]
    dc34 = d34["scales"]["64K"]["tasks"]["LMA"]["desc"]
    for m in d34["models"]:
        ig = ig34[m]
        bpb128 = float(dc34[m]["test_bpb_128"]["mean"])
        l30_bpb = float(dc34[m]["lesion30_bpb"]["mean"])
        items.append({
            "exp": "Exp 34 (64K LM-A)",
            "model": m,
            "short": EXP34_SHORT[m],
            "params": int(ig["params"]),
            "macs": float(ig["macs_per_token_128"]),
            "latency_ms": float(ig["gen_ms_per_step"]),
            "latency_unit": "ms/gen-step (B=32)",
            "mem_value": float(ig["state_memory_kb"]["512"]["measured_kb"]),
            "mem_unit": "State Mem @ T=512 (KB)",
            "intact_metric": bpb128,
            "lesion_metric": l30_bpb,
            "metric_label": f"L30={l30_bpb:.2f} BPB",
            "retention_pct": 100.0 * bpb128 / max(1e-6, l30_bpb),
        })

    # Exp 35 (GPT-2 124M + 64K)
    for m in ("P2_Window32_IsoParam_LoRA", "P3_Window32_GRU_Sidecar_Ctrl", "P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P5_Window32_TNN_VII_Liquid_Sidecar"):
        dc = d35["desc"][m]
        ppl = float(dc["narrative_ppl"]["mean"])
        l50 = float(dc["lesion50_narrative_ppl"]["mean"])
        items.append({
            "exp": "Exp 35 (GPT-2+64K)",
            "model": m,
            "short": EXP35_SHORT[m],
            "params": int(d35["hparams"][m]["params"]),
            "macs": 0.0,
            "latency_ms": float(d35["decode_latency_ms_per_tok"][m]),
            "latency_unit": "ms/token (Idle-GPU)",
            "mem_value": float(d35["hparams"][m]["params"]),
            "mem_unit": "Trainable Params",
            "intact_metric": ppl,
            "lesion_metric": l50,
            "metric_label": f"L50={l50:.2f} PPL",
            "retention_pct": 100.0 * ppl / max(1e-6, l50),
        })

    return items


def make_synthesis_figure(audit: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8.4,
        "axes.titlesize": 9.6,
        "axes.labelsize": 8.4,
    })

    fig = plt.figure(figsize=(24.5, 13.6))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.58)

    # (a) Cross-experiment paired directional Cohen's dz across 20 primary hypotheses
    ax = fig.add_subplot(gs[0, 0])
    hyps = audit["primary_hypotheses_20"]
    hyps_rev = list(reversed(hyps))
    y_pos = np.arange(len(hyps_rev))
    CLIP_VAL = 16.0
    dz_raw = [float(h["directional_dz"]) for h in hyps_rev]
    dz_plot = [max(-CLIP_VAL, min(CLIP_VAL, d)) for d in dz_raw]
    ph_vals = [float(h["p_holm"]) for h in hyps_rev]
    bar_cols = []
    for d, ph in zip(dz_raw, ph_vals):
        if ph < 0.05 and d > 0:
            bar_cols.append("#27AE60")
        elif ph < 0.05 and d < 0:
            bar_cols.append("#C0392B")
        else:
            bar_cols.append("#95A5A6")
    ax.barh(y_pos, dz_plot, height=0.70, color=bar_cols, edgecolor="k", lw=0.6, alpha=0.90)
    ax.axvline(0.0, color="k", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([f"{h['label']} (n={h['n_seeds']})" for h in hyps_rev], fontsize=6.6)
    ax.set_xlim(-19.5, 22.5)
    for yi, dr, dp, ph in zip(y_pos, dz_raw, dz_plot, ph_vals):
        st = _sig_star(ph)
        ha = "left" if dp >= 0 else "right"
        off = 0.28 if dp >= 0 else -0.28
        if abs(dr) > CLIP_VAL:
            txt = f"{dr:+.0f}{st} [clip]" if abs(dr) < 1000 else f"+{dr/1000:.0f}k{st} [clip]"
        else:
            txt = f"{dr:+.2f}{st}"
        ax.text(dp + off, yi, txt, va="center", ha=ha, fontsize=6.4, fontweight="bold" if st else "normal")
    ax.set_xlabel("Directional Paired Cohen's d_z (+ favors TNN-VII/A)")
    ax.set_title("(a) 20-Hypothesis Effect Sizes (* p_holm<0.05, ** <0.01)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # (b) Pitman-Morgan SD_A / SD_B across phase-gated, spinor, and hybrid-LM models
    ax = fig.add_subplot(gs[0, 1])
    pm_items = [r for r in audit["pitman_morgan_audit"] if r["label"] in {
        "E31 8K QC: Q4/Q2",
        "E31 24K QA: Q5/Q4",
        "E31 24K QB: Q5/Q4",
        "E32 8K: G5/G2 (Overall)",
        "E32 24K: G5/G2 (L50)",
        "E32 24K: G5/G4 (L50)",
        "E33B RA: R3/R1 (Intact)",
        "E33B RA: R3/R1 (L30)",
        "E33B RB: R3/R1 (L30)",
        "E34 LMA: LM6/LM3 (128)",
        "E34 LMA: LM6/LM2 (128)",
        "E34 LMA: LM5/LM1 (128)",
        "E34 LMA: LM5/LM1 (L30)",
        "E35 GPT2: P5/P2 (Narr PPL)",
        "E35 GPT2: P5/P3 (L30 PPL)",
        "E35 GPT2: P5/P4 (L50 PPL)",
        "E35 GPT2: P5/P2 (L50 Acc)",
    }]
    pm_rev = list(reversed(pm_items))
    py = np.arange(len(pm_rev))
    ratios = np.array([max(0.03, float(x["sd_ratio"])) for x in pm_rev], dtype=float)
    p_pms = [float(x["p_pm"]) for x in pm_rev]
    p_cols = [
        "#2980B9" if (p < 0.05 and r < 1.0) else ("#E67E22" if (p < 0.05 and r > 1.0) else "#7F8C8D")
        for r, p in zip(ratios, p_pms)
    ]
    ax.barh(py, ratios - 1.0, height=0.68, left=1.0, color=p_cols, edgecolor="k", lw=0.6, alpha=0.88)
    ax.set_xscale("log")
    ax.axvline(1.0, color="k", ls="--", lw=1.0, label="Equal SD (1.0)")
    ax.set_yticks(py)
    ax.set_yticklabels([f"{x['label']} (n={x['n_seeds']})" for x in pm_rev], fontsize=6.6)
    ax.set_xlim(0.015, 75.0)
    for yi, r, p in zip(py, ratios, p_pms):
        st = _sig_star(p)
        if r < 1.0:
            ax.text(r * 0.86, yi, f"{r:.2f}{st}", va="center", ha="right", fontsize=6.5, fontweight="bold" if st else "normal")
        else:
            ax.text(r * 1.14, yi, f"{r:.2f}{st}", va="center", ha="left", fontsize=6.5, fontweight="bold" if st else "normal")
    ax.set_xlabel("Pitman-Morgan SD Ratio (SD_A / SD_B, log)")
    ax.set_title("(b) Pitman-Morgan Variance Ratio (* p_PM<0.05, ** <0.01)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.2, framealpha=0.95)
    ax.grid(True, which="both", axis="x", ls="--", alpha=0.32)

    # (c) Kernel & KV-Cache scaling summary (vertically stacked inside col 2 -> strictly 3 cols per row)
    gs_c = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[0, 2], hspace=0.46)
    ax_c1 = fig.add_subplot(gs_c[0])
    ig256 = audit["exp34"]["idle_gpu"]["scales"]["256K"]
    Ts = [64, 128, 256, 512]
    tx = np.arange(len(Ts))
    m_specs_c = [
        ("LM3 IsoGPT O(T)", "LM3_IsoMAC_Causal_GPT_RoPE", "#8E44AD", "-D"),
        ("LM5 PureTNN O(1)", "LM5_Pure_TNN_VII_LM", "#16A085", "-s"),
        ("LM6 ExoCortex O(1)", "LM6_ExoCortex_WindowGPT_TNN_VII_LM", "#C0392B", "-^"),
        ("LM4 WinGPT O(1)", "LM4_Windowed_GPT_RoPE", "#2980B9", "--o"),
        ("LM2 DelayGRU O(1)", "LM2_MultiTap_Delay_GRU_LM", "#7F8C8D", ":v"),
    ]
    for lbl, mn, col, fmt in m_specs_c:
        ys_m = [float(ig256[mn]["state_memory_kb"][str(t)]["measured_kb"]) for t in Ts]
        ax_c1.plot(tx, ys_m, fmt, color=col, lw=1.7, ms=4.5, label=lbl)
    ax_c1.set_yscale("log")
    ax_c1.set_xticks(tx)
    ax_c1.set_xticklabels([f"T={t}" for t in Ts], fontsize=7.2, fontweight="bold")
    ax_c1.set_ylabel("State Mem (KB, log)", fontsize=7.5)
    ax_c1.set_ylim(10.0, 2600.0)
    ax_c1.grid(True, which="both", ls="--", alpha=0.32)
    ax_c1.legend(loc="upper left", ncol=2, fontsize=6.0, framealpha=0.94)
    ax_c1.set_title("(c) Exp 34 256K State Mem (O(1) vs O(T)) & Exp 33A Gather VRAM", fontsize=9.2, fontweight="bold")

    ax_c2 = fig.add_subplot(gs_c[1])
    d33a = audit["exp33a"]
    recs_t20 = [r for r in d33a["records"] if r["T"] == 20 and not r["unfused"]["oom"]]
    recs_t128 = [r for r in d33a["records"] if r["T"] == 128 and not r["unfused"]["oom"]]
    n_20 = [r["N"] for r in recs_t20]
    u_v20 = [r["unfused"]["peak_vram_mb"] / 1024.0 for r in recs_t20]
    s_v20 = [r["slot_factorized"]["peak_vram_mb"] / 1024.0 for r in recs_t20]
    n_128_u = [r["N"] for r in recs_t128]
    u_v128 = [r["unfused"]["peak_vram_mb"] / 1024.0 for r in recs_t128]
    n_128_sf = [r["N"] for r in recs_t128 if not r["slot_factorized"]["oom"]]
    s_v128 = [r["slot_factorized"]["peak_vram_mb"] / 1024.0 for r in recs_t128 if not r["slot_factorized"]["oom"]]
    ax_c2.plot(n_20, u_v20, "-o", color="#2C3E50", lw=1.6, ms=4.5, label="Unfused T=20")
    ax_c2.plot(n_20, s_v20, "--s", color="#E67E22", lw=1.6, ms=4.5, label="SlotFact T=20")
    ax_c2.plot(n_128_u, u_v128, "-^", color="#2980B9", lw=1.6, ms=4.5, label="Unfused T=128")
    ax_c2.plot(n_128_sf, s_v128, ":D", color="#C0392B", lw=1.6, ms=4.5, label="SlotFact T=128 (N=128 OOM)")
    ax_c2.set_xscale("log", base=2)
    ax_c2.set_xticks([16, 32, 64, 128])
    ax_c2.set_xticklabels(["N=16", "N=32", "N=64", "N=128"], fontsize=7.2, fontweight="bold")
    ax_c2.set_ylabel("Exp 33A Peak VRAM (GB)", fontsize=7.5)
    ax_c2.legend(loc="upper left", fontsize=6.1, framealpha=0.94)
    ax_c2.grid(True, ls="--", alpha=0.32)

    # (d) TNN-LLM synthesis (vertically stacked inside col 0 -> strictly 3 cols per row)
    gs_d = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=gs[1, 0], hspace=0.48)
    ax_d1 = fig.add_subplot(gs_d[0])
    d34_lma = audit["exp34"]["scales"]["64K"]["tasks"]["LMA"]["desc"]
    m_order = [
        "LM1_Pure_GRU_LM",
        "LM2_MultiTap_Delay_GRU_LM",
        "LM3_IsoMAC_Causal_GPT_RoPE",
        "LM4_Windowed_GPT_RoPE",
        "LM5_Pure_TNN_VII_LM",
        "LM6_ExoCortex_WindowGPT_TNN_VII_LM",
    ]
    mx = np.arange(len(m_order))
    b128 = [d34_lma[m]["test_bpb_128"]["mean"] for m in m_order]
    b512 = [d34_lma[m]["test_bpb_512"]["mean"] for m in m_order]
    bl30 = [d34_lma[m]["lesion30_bpb"]["mean"] for m in m_order]
    w = 0.26
    ax_d1.bar(mx - w, b128, w, color="#3498DB", edgecolor="k", lw=0.5, label="T=128 BPB")
    ax_d1.bar(mx, b512, w, color="#8E44AD", edgecolor="k", lw=0.5, label="T=512 BPB")
    ax_d1.bar(mx + w, bl30, w, color="#E67E22", edgecolor="k", lw=0.5, label="L30 BPB")
    ax_d1.set_xticks(mx)
    ax_d1.set_xticklabels([EXP34_SHORT[m].split()[1] for m in m_order], fontsize=7.0, fontweight="bold")
    ax_d1.set_ylabel("64K BPB (lower better)", fontsize=7.5)
    ax_d1.set_ylim(0.0, 9.2)
    ax_d1.legend(loc="upper left", ncol=3, fontsize=6.2, framealpha=0.95)
    ax_d1.grid(axis="y", ls="--", alpha=0.35)
    ax_d1.set_title("(d) TNN-LLM: 64K BPB (LM-A) & GPT-2 Cross-Window Lag Acc (5 Seeds)", fontsize=9.1, fontweight="bold")

    ax_d2 = fig.add_subplot(gs_d[1])
    lags = [16, 32, 48, 64, 96, 128]
    lc = audit["exp35"]["lag_curves"]
    for mn, short, col, ls in [
        ("P5_Window32_TNN_VII_Liquid_Sidecar", "P5 TNN-Side", "#C0392B", "-o"),
        ("P3_Window32_GRU_Sidecar_Ctrl", "P3 GRU-Side", "#2980B9", "--s"),
        ("P4_Window32_0D_MultiTap_Sidecar_Ctrl", "P4 0D-Side", "#E67E22", "-.d"),
        ("P2_Window32_IsoParam_LoRA", "P2 Win32-LoRA", "#27AE60", ":^"),
        ("P1_Window32_Frozen_GPT2", "P1 Win32-Frz", "#7F8C8D", "-."),
    ]:
        ys_l = [lc[mn][str(lg)]["latest_acc"]["mean"] for lg in lags]
        ax_d2.plot(lags, ys_l, ls, color=col, lw=1.6, ms=4.2, label=short)
    ax_d2.axvline(32, color="k", ls=":", lw=1.0, label="Window W=32")
    ax_d2.set_xticks(lags)
    ax_d2.set_xlabel("Fact Lag Delta_t (tokens, Exp 35 GPT-2 + 64K)", fontsize=7.5)
    ax_d2.set_ylabel("Latest Acc (%)", fontsize=7.5)
    ax_d2.legend(loc="upper right", ncol=2, fontsize=5.9, framealpha=0.94)
    ax_d2.grid(True, ls="--", alpha=0.32)

    # (e) Idle-GPU Latency vs Zero-Retraining Destruction Retention Pareto Frontier (Exp 32-35)
    ax = fig.add_subplot(gs[1, 1])
    pareto = audit["pareto_synthesis"]
    exp_styles = {
        "Exp 32 (24K)": ("o", "#7F8C8D", 32, 0.70),
        "Exp 33B (RA, 24K)": ("s", "#2980B9", 44, 0.85),
        "Exp 33B (RB, 24K)": ("D", "#16A085", 44, 0.85),
        "Exp 34 (64K LM-A)": ("^", "#8E44AD", 52, 0.90),
        "Exp 35 (GPT-2+64K)": ("*", "#C0392B", 90, 0.95),
    }
    xs_e, ys_e, texts_e = [], [], []
    # Select representative models so plot stays readable with adjustText
    keep_shorts = {
        "G1 Crystal", "G5 SNN-Chaos",
        "RA:R1 IsoTF", "RA:R2 DelayGRU", "RA:R3 TNN-FP32", "RA:R6 4b-Chaos",
        "RB:R1 IsoTF", "RB:R2 DelayGRU", "RB:R3 TNN-FP32",
        "LM1 PureGRU", "LM3 IsoGPT", "LM4 WinGPT", "LM5 PureTNN", "LM6 ExoCortex",
        "P2 Win32-LoRA", "P3 GRU-Side", "P4 0D-Side", "P5 TNN-Side",
    }
    for it in pareto:
        if it["short"] not in keep_shorts:
            continue
        mk, col, sz, al = exp_styles[it["exp"]]
        xv = it["latency_ms"]
        yv = min(102.0, it["retention_pct"])
        ax.scatter(xv, yv, marker=mk, s=sz, color=col, edgecolor="k", lw=0.6, alpha=al, zorder=4)
        xs_e.append(xv)
        ys_e.append(yv)
        lbl = f"{it['short']} ({it['metric_label']})"
        texts_e.append(
            ax.text(
                xv, yv, lbl, fontsize=6.2, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.85),
                zorder=6,
            )
        )
    for ename, (mk, col, sz, al) in exp_styles.items():
        ax.scatter([], [], marker=mk, s=sz * 0.85, color=col, edgecolor="k", label=ename)
    ax.set_xscale("log")
    ax.set_xlim(min(xs_e) * 0.48, max(xs_e) * 4.2)
    ax.set_ylim(2.0, 110.0)
    adjust_text(
        texts_e,
        ax=ax,
        x=xs_e,
        y=ys_e,
        arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.6, alpha=0.8),
        expand=(1.34, 1.46),
        force_text=(0.82, 0.92),
    )
    ax.set_xlabel("Idle-GPU Latency (ms/batch, ms/step, or ms/tok; log)")
    ax.set_ylabel("Zero-Retraining Lesion Retention (%, Intact->L30/L50)")
    ax.set_title("(e) Idle-GPU Latency vs Destruction Retention (Exp 32-35)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=6.3, framealpha=0.95)
    ax.grid(True, which="both", ls="--", alpha=0.32)

    # (f) 20-Hypothesis Consolidated Audit Scorecard Heatmap (Win%, p_Holm, n_seeds)
    ax = fig.add_subplot(gs[1, 2])
    mat = np.zeros((len(hyps), 3), dtype=float)
    cell_txt = []
    for ri, h in enumerate(hyps):
        wp = float(h["win_pct"])
        ph = float(h["p_holm"])
        ns = int(h["n_seeds"])
        mat[ri, 0] = wp / 100.0
        mat[ri, 1] = 1.0 if ph < 0.05 else (0.45 if h["p_t"] < 0.05 else 0.10)
        mat[ri, 2] = 0.85 if ns == 10 else 0.45
        p_str = "<.001**" if ph < 0.001 else f"{ph:.3f}{_sig_star(ph)}"
        cell_txt.append([f"{wp:.0f}%", p_str, f"n={ns}"])

    ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Win% (Dir)", "p_Holm", "n_seeds"], fontweight="bold", fontsize=7.8)
    ax.set_yticks(np.arange(len(hyps)))
    ax.set_yticklabels([f"{h['id']}: {h['label']}" for h in hyps], fontsize=6.4)
    for ri in range(len(hyps)):
        for ci in range(3):
            v = mat[ri, ci]
            tc = "white" if v < 0.22 or v > 0.86 else "black"
            ax.text(ci, ri, cell_txt[ri][ci], ha="center", va="center", fontsize=6.4, fontweight="bold", color=tc)
    ax.set_title("(f) 20-Hypothesis Consolidated Scorecard (Exp 31-35)", fontweight="bold")

    ig = audit["integrity"]
    fig.suptitle(
        f"Exp 36 (TNN-VII & TNN-LLM): Statistical Audit & Cross-Exp Synthesis "
        f"({ig['total_trained_configs']} Trained Configs, Max Param Err {ig['max_param_err_pct']:.3f}%, "
        f"{ig['cudagraph_verified_deterministic_count']} Det. CUDA Graphs max_diff=0.0)",
        fontsize=11.8, fontweight="bold", y=0.985,
    )
    out = FIGS / "exp36_v7_llm_synthesis.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out}")


def _write_scorecard_table(lines: List[str], rows: List[Dict[str, Any]]) -> None:
    lines.append("| ID | Exp | n | Comparison (A vs B) | Unit | Diff (A-B) | 95% CI | p_t | p_Wilcoxon | p_Holm | Dir d_z | p_TOST | SD_A/SD_B (p_PM) | W/L/T (A-B) | Outcome |")
    lines.append("|---|---|---:|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|")
    for r in rows:
        tr = r["res"]
        dig = 4 if r["unit"] in ("BPB", "gate") else 2
        lines.append(
            f"| `{r['id']}` | {r['exp']} | {r['n_seeds']} | `{r['label']}` | {r['unit']} "
            f"| {tr['mean_diff']:+.{dig}f} | {_fmt_ci(tr['ci95'], dig)} | {_fmt_p(tr['p_t'])} "
            f"| {_fmt_p(tr['p_wilcoxon'])} | {_fmt_p(r['p_holm'])} | {r['directional_dz']:+.2f} "
            f"| {_fmt_p(tr['p_tost'])} | {tr['sd_ratio']:.3f} ({_fmt_p(tr['p_pm'])}) "
            f"| {tr['wins_a']}/{tr['wins_b']}/{tr['ties']} | {r['outcome']} |"
        )
    lines.append("")


def _write_test_table(lines: List[str], title: str, tests_dict: Dict[str, Dict[str, Any]], unit: str = "pt", digits: int = 2) -> None:
    lines.append(f"#### {title}\n")
    lines.append(f"| Comparison (A vs B) | Diff ({unit}) | 95% CI ({unit}) | t | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST | SD_A/SD_B (p_PM) | W/L/T |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k, tr in tests_dict.items():
        lbl = tr.get("label", k.replace("__vs__", " vs "))
        ph = float(tr.get("p_holm", tr["p_t"]))
        lines.append(
            f"| `{lbl}` | {tr['mean_diff']:+.{digits}f} | {_fmt_ci(tr['ci95'], digits)} "
            f"| {tr['t_stat']:+.2f} | {_fmt_p(tr['p_t'])} | {_fmt_p(tr['p_wilcoxon'])} | {_fmt_p(ph)} "
            f"| {tr['cohen_dz']:+.2f} | {_fmt_p(tr['p_tost'])} | {tr['sd_ratio']:.3f} ({_fmt_p(tr['p_pm'])}) "
            f"| {tr['wins_a']}/{tr['wins_b']}/{tr['ties']} |"
        )
    lines.append("")


def synthesize_report(audit: Dict[str, Any]) -> None:
    PAPERS.mkdir(parents=True, exist_ok=True)
    ig = audit["integrity"]
    d31 = audit["exp31"]
    d32 = audit["exp32"]
    d33a = audit["exp33a"]
    d33b = audit["exp33b"]
    d34 = audit["exp34"]
    d35 = audit["exp35"]

    lines: List[str] = []
    lines.append("# Project TNN-VII & TNN-LLM: Technical Audit Report (Experiments 31--36)")
    lines.append("")
    lines.append("**Author**: Hiroto Funasaki (ORCID: 0009-0004-2517-0177)  ")
    lines.append("**Repository**: https://github.com/hafufu-stack/Translate-Neural-Network")
    lines.append("")

    # Section 0: Protocol & Integrity
    lines.append("## 0. Evaluation Protocols, Hardware Constraints, and Integrity Audit")
    lines.append("")
    lines.append(f"- **Audit status**: `{ig['status']}` across `{ig['total_trained_configs']}` trained configurations (`Exp 31`: 30, `Exp 32`: 10, `Exp 33B`: 12, `Exp 34`: 12, `Exp 35`: 4 trainable + 2 frozen baselines), plus `{ig['exp33a_kernel_configs']}` kernel scaling benchmarks (`Exp 33A`) and `12` Idle-GPU autoregressive scaling profiles (`Exp 34` `64K` & `256K`).")
    lines.append("- **Exp 31--33B protocol (full 10-seed benchmark)**: Inner validation seeds `VAL_SEEDS = [101, 202, 303]` ($n_{\\mathrm{val}} = 3$) selecting `(lr*, sigma_0*)` via `obj = val_mean - 0.25 * val_sd`; held-out test seeds `SEEDS_10 = [42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]` ($n = 10$, $\\mathrm{df} = 9$, `60` epochs).")
    lines.append("- **Exp 34 protocol (streamlined 5-seed compute-bounded micro-LLM + 256K Idle-GPU scaling)**: `64K` models (`LM1`--`LM6`) trained across `LM-A` (byte-level English + Python corpus) and `LM-B` (Stateful MQAR-Overwrite) using 1 inner validation seed `[101]` (`LR_GRID = [1e-3, 3e-3, 1e-2]`, fixed `sigma_0 = 0.35`, `20` epochs, `12` steps/epoch) and evaluated on 5 common held-out test seeds `[42, 137, 256, 512, 777]` ($n = 5$, $\\mathrm{df} = 4$). The `256K` scale was evaluated without training in a separated single-process Idle-GPU pass to verify $O(1)$ vs $O(T)$ state memory ($T \\in \\{64, 128, 256, 512\\}$) and generation throughput (`tokens/sec`).")
    lines.append("- **Exp 35 protocol (streamlined 5-seed frozen GPT-2 124M + 64K adapters/sidecars)**: Frozen `gpt2` (`124M`, loaded offline with `local_files_only=True`, `bf16` attention, banded Window-32 causal mask $0 \\le i - j < 32$ on `P1`--`P5`) paired with `64,000 +/- 1.0%` trainable parameters (`P2` LoRA, `P3` GRU Sidecar, `P4` 0D MultiTap Sidecar, `P5` TNN-VII Liquid Sidecar). Selected `lr*` on validation seed `[101]` (`LR_GRID_LORA = [3e-4, 1e-3, 3e-3]`, `LR_GRID_SIDECAR = [1e-3, 3e-3, 1e-2]`, fixed `sigma_0 = 0.35`), trained for `18` epochs x `576` episodes/epoch (`10,368` narratives), and evaluated on `5` held-out test seeds `[42, 137, 256, 512, 777]` ($n = 5$, $\\mathrm{df} = 4$).")
    lines.append(f"- **Parameter matching & numerical integrity**: Maximum trainable parameter deviation across all budgets (`8K`, `24K`, `64K`, `256K`) is `+/- {ig['max_param_err_pct']:.3f}%` (threshold `<= 1.0%`), with `{ig['nan_inf_count']}` NaN/Inf metric errors and `{ig['tmp_pt_files_remaining']}` temporary `_tmp_*.pt` files remaining in `results/`.")
    lines.append(f"- **Separated Single-Process Idle-GPU timing & CUDA Graph parity**: All latency, throughput (`tokens/sec`), and peak VRAM benchmarks ran in dedicated single-process Idle-GPU passes after parallel training workers exited and `free_cuda()` completed (strict `<= 12.4 GB` dedicated VRAM cap on RTX 5080). All `{ig['cudagraph_verified_deterministic_count']}` deterministic CUDA Graph captures across Exp 31--33B achieved `max_abs_diff = {ig['cudagraph_max_abs_diff_all']:.1e}` vs Eager execution (`R5_GaussianSR` draws `torch.randn_like` inside `step()`, yielding expected non-zero graph vs eager stochastic variation `0.324`--`0.470`).")
    lines.append("- **Inference statistics**: Sample SD (`ddof=1`), median (IQR), two-sided paired Student-$t$, Wilcoxon signed-rank, family-wise Holm-Bonferroni (`p_Holm`), paired Cohen's $d_z$, TOST equivalence (`+/- 1.0` pt for accuracy, `+/- 0.02` for BPB/CE, `+/- 0.5` for PPL), Pitman-Morgan paired variance equality test (`SD_A / SD_B` and `p_PM`), and paired win/loss/tie (`W/L/T`). Where `p_Holm >= 0.05` and `p_TOST >= 0.05`, no statistically significant difference was detected.")
    lines.append("")

    # Section 1: Mathematical Formulation
    lines.append("## 1. TNN-VII & TNN-LLM Mathematical Formulation")
    lines.append("")
    lines.append("### 1.1 Quantum-Inspired Complex Bloch Spinor (S-Qubit) & Born Quadratic Gate")
    lines.append("TNN-VII adopts a quantum-inspired complex Bloch spinor formulation with Born-rule quadratic interference executed entirely on classical GPUs (`src/tnn_v7/spinor_chaos_core.py`). Hidden states $h_j^{(t)} \\in \\mathbb{R}^{d_h}$ stored in the ring buffer $R \\in \\mathbb{R}^{B \\times L_{\\mathrm{buf}} \\times N \\times d_h}$ are partitioned across $B_{\\mathrm{freq}} = 4$ frequency bands into complex spinor components $(u_{j,b}, v_{j,b}) \\in \\mathbb{R}^{c_b \\times 2}$ ($c_b = d_h / (2 B_{\\mathrm{freq}})$). Across spatial delay $\\delta_{ij} = d_{ij} / c_i$, the propagation phase and decoherence envelope are:")
    lines.append("")
    lines.append("$$\\phi_{b,ij} = \\omega_b \\delta_{ij} + \\theta_{i,b} - \\theta_{j,b}, \\qquad \\psi_{i,b}^{\\mathrm{near/far}} = \\sum_{j=1}^{N} A_{ij} w_{ij}^{\\mathrm{near/far}} e^{-\\eta_b \\delta_{ij}} e^{\\mathrm{i}\\phi_{b,ij}} \\tilde{z}_{j,b}(\\delta_{ij})$$")
    lines.append("")
    lines.append("where $w_{ij}^{\\mathrm{far}} = \\sigma(2(\\delta_{ij} - 1.5))$ and $\\eta_b = \\mathrm{softplus}(\\eta_{\\mathrm{raw}, b}) \\ge 0$. In `Q5_SQubit_ContextualPauli_Static3D`, context angles $(\\theta_{m}, \\phi_{m})$ modulate the $(\\psi^{\\mathrm{near}}, \\psi^{\\mathrm{far}})$ doublet via sequential $R_z(\\phi_m)$ and non-commuting $R_y(\\theta_m)$ $\\mathrm{SU}(2)$ rotations. When Born quadratic gating is enabled (`Q4`, `Q5`, `G1`--`G5`, `R3`--`R6`, `LM5`--`LM6`, `P5`), near and far spinors interfere quadratically via:")
    lines.append("")
    lines.append("$$E_{\\mathrm{Born}} = \\left| \\psi^{\\mathrm{near}} + e^{\\mathrm{i}\\beta_b} \\psi^{\\mathrm{far}} \\right|^2, \\qquad I_{\\mathrm{cross}} = 2\\,\\mathrm{Re}\\!\\left(e^{-\\mathrm{i}\\beta_b} (\\psi^{\\mathrm{near}})^* \\psi^{\\mathrm{far}}\\right)$$")
    lines.append("")
    lines.append("which is normalized via `LayerNorm` and residually mixed into the arriving near and far wave features.")
    lines.append("")
    lines.append("### 1.2 SNN-Genesis Surprise-Gated Crystal <-> Chaos-Liquid Phase Transitions & 4-Bit Delay Dither")
    lines.append("To avoid always-on stochastic jitter while preserving structural plasticity during shocks and node destruction, TNN-VII computes a per-element composite surprise scalar:")
    lines.append("")
    lines.append("$$s_{i}^{(t)} = 0.45 \\frac{\\|\\psi_i^{(t)} - \\hat{\\psi}_i^{(t-1)}\\|_2}{\\sqrt{d_h}} + 0.35 \\frac{\\|x_i^{(t)} - \\psi_i^{(t)}\\|_2}{\\sqrt{d_h}} + 0.20 \\frac{H(\\mathrm{softmax}(\\tilde{h}_i^{(t)}))}{\\ln d_h}$$")
    lines.append("")
    lines.append("normalized against homeostatic EMA statistics $(\\mu_s, \\sigma_s)$ with an adaptive wake threshold $\\theta_s$ targeting background wake rate `0.06`, plus an explicit structural deficit boost $z_{\\mathrm{eff}} = z_{\\mathrm{surp}} + 4.0\\,\\mathrm{deficit}_i$. During inference, the predicated binary gate $g_{\\mathrm{liq}} = \\mathbb{I}[z_{\\mathrm{eff}} > \\theta_s]$ preserves `CUDAGraph` static shapes. When $g_{\\mathrm{liq}} > 0$, `G5` injects deterministic zero-parameter coupled sinusoidal chaos (`snn_chaos_step`, detached from BPTT):")
    lines.append("")
    lines.append("$$z_i^{(t)} = \\tanh\\!\\left(0.76\\, z_i^{(t-1)} + 0.40 \\sin\\!\\left(\\pi [1.97\\,\\mathrm{roll}(z_i^{(t-1)}) + 0.71\\,z_i^{(t-1)} + 0.15\\tanh(\\tilde{h}_{i,:3}^{(t)})]\\right)\\right)$$")
    lines.append("")
    lines.append("The same deterministic chaotic state $z_i^{(t)}$ provides zero-RNG dither for 4-bit uniform quantization of positions and pairwise delays (`4bit_chaos_sr`).")
    lines.append("")
    lines.append("### 1.3 Slot-Factorized 2-Tap Gather Identity & TNN-LLM Hybrid Architectures")
    lines.append("To eliminate the $(B, N, N, d_h)$ 4D tensor from 2-tap interpolation (`src/tnn_v7/fast_gather.py`), `SlotFactorizedSpinorGather` scatters 2-tap weights onto the flattened ring basis $R \\in \\mathbb{R}^{B \\times (L_{\\mathrm{buf}} N) \\times d_h}$ via $S \\in \\mathbb{R}^{B \\times B_{\\mathrm{freq}} \\times 2N \\times L_{\\mathrm{buf}} N}$ and contracts $Y = S R$. In `Exp 34`, `LM6_ExoCortex_WindowGPT_TNN_VII_LM` fuses a `W=16` RoPE + SwiGLU local Transformer with a `TNNV7Core` (`L_buf=32`) via a learned sigmoid gate $g_t$. In `Exp 35`, `P5_Window32_TNN_VII_Liquid_Sidecar` adapts frozen `W=32` GPT-2 hidden states $h_t^{\\mathrm{win32}} \\in \\mathbb{R}^{768}$ through a `768 -> 32 -> TNNV7Core (N=12, d_h=16, L_buf=64) -> 32 -> 768` gated residual before the frozen GPT-2 `lm_head`.")
    lines.append("")

    # Section 2: Exp 31
    lines.append("## 2. Experiment 31 (TNN-VII): S-Qubit Spinor Interference & CHSH Contextual Binding (8K & 24K, 10 Seeds)")
    lines.append("")
    lines.append("### 2.1 Single-Process Idle-GPU Latency, VRAM, and CUDA Graph Parity")
    lines.append("")
    lines.append("| Budget | Condition | Params | Eager (ms/batch) | CUDAGraph (ms/batch) | Speedup | Peak VRAM (MB) | CG max_abs_diff |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|")
    for sc in ("8K", "24K"):
        for c in d31["conditions"]:
            ig = d31["idle_gpu_benchmark"]["scales"][sc][c]
            lines.append(
                f"| {sc} | `{c}` | {ig['params']:,} | {ig['eager_ms_per_batch']:.2f} | {ig['cudagraph_ms_per_batch']:.2f} "
                f"| {ig['speedup_x']:.2f}x | {ig['peak_vram_mb']:.1f} | {ig['cudagraph_max_abs_diff']:.1e} |"
            )
    lines.append("")

    sub_idx = 2
    for sc in ("8K", "24K"):
        for tk in ("QA", "QB", "QC"):
            td = d31["scales"][sc]["tasks"][tk]
            pm = td["primary_metric"]
            lines.append(f"### 2.{sub_idx} {sc} {tk} (Primary: `{pm}`)")
            sub_idx += 1
            lines.append("")
            extra_hdr = "CHSH Mean +/- SD" if tk == "QC" else "Post Mean +/- SD"
            lines.append(f"| Condition | Params | MACs | Selected lr* (3-Seed Val) | {pm} Mean +/- SD | {pm} Med (IQR) | {extra_hdr} |")
            lines.append("|---|---:|---:|---|---:|---:|---:|")
            for c in d31["conditions"]:
                hp = td["hparams"][c]
                ckpt = _load(f"exp31_{sc}_{tk}_{c}.json")
                d_pm = td["desc"][c][pm]
                d_ex = td["desc"][c]["s_chsh"] if tk == "QC" else td["desc"][c]["post"]
                fmt_ex = f"{d_ex['mean']:.3f} +/- {d_ex['sd']:.3f}" if tk == "QC" else f"{d_ex['mean']:.2f} +/- {d_ex['sd']:.2f}"
                lines.append(
                    f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | `lr={hp['best_lr']:.0e}` ({_fmt_val_configs(ckpt['val_configs'])}) "
                    f"| {d_pm['mean']:.2f} +/- {d_pm['sd']:.2f} | {d_pm['median']:.2f} ({d_pm['iqr']:.2f}) | {fmt_ex} |"
                )
            lines.append("")
            _write_test_table(lines, f"Exp 31 {sc} {tk} Primary 5-Contrast Family ({pm})", td["tests"][pm], unit="pt", digits=2)

    lines.append("**Key Exp 31 Empirical Findings**: On `8K Q-B` (deep multi-lag XOR parity), contextual SU(2) Pauli rotation (`Q5`) reached `69.61 +/- 6.52%`, outperforming `Q2_ClassicalCosWave` (`+5.72 pt`, `p_Holm = 0.0326`, `W/L/T = 10/0/0`) and `Q4_SQubit_Spinor_Born` (`+7.31 pt`, `p_Holm = 0.0464`, `W/L/T = 8/2/0`). On `24K Q-B`, `Q5` reached `70.23 +/- 4.11%` vs `65.80 +/- 5.74%` for `Q4`, though after Holm correction no statistically significant difference was detected (`p_Holm = 0.3016`, `p_TOST = 0.9346`). Conversely, on `Q-C` (CHSH contextual binding), adding the Born quadratic gate (`Q4`, `Q5`) degraded accuracy relative to linear wave readout (`Q2`, `Q3`) at both `8K` (`66.11%` vs `75.00%`, `diff = -8.89 pt`, `p_Holm = 0.0126`) and `24K` (`71.22%` vs `91.67%`, `diff = -20.45 pt`, `p_Holm = 0.0024`), with classical `Q2` and linear `Q3` attaining `S_CHSH = 3.049` and `3.297` vs `0.794` for `Q4`. On `Q-A`, no statistically significant difference was detected across `Q1`--`Q5` (`p_Holm >= 0.2658`).")
    lines.append("")

    # Section 3: Exp 32
    lines.append("## 3. Experiment 32 (TNN-VII): SNN-Genesis Surprise-Gated Chaos Phase Transitions (8K & 24K, 10 Seeds)")
    lines.append("")
    for sc in ("8K", "24K"):
        sd = d32["scales"][sc]
        lines.append(f"### 3.{1 if sc == '8K' else 2} {sc} Results & Idle-GPU CUDA Graph Profile")
        lines.append("")
        lines.append("| Condition | Params | MACs | CG (ms/batch) | Selected (lr*, s0*) | Overall Mean +/- SD | Shock Mean +/- SD | L30 Mean +/- SD | L50 Mean +/- SD | g_liq (Pre/Shk/Post) | Kick ACF(1) |")
        lines.append("|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|")
        for c in d32["conditions"]:
            hp = sd["hparams"][c]
            ig = d32["idle_gpu_benchmark"]["scales"][sc][c]
            dc = sd["desc"][c]
            acf1 = sd["acf_curves"][c]["kick_acf_mean"][0]
            g_str = f"{dc['g_liq_pre']['mean']:.2f}/{dc['g_liq_shock']['mean']:.2f}/{dc['g_liq_post']['mean']:.2f}"
            lines.append(
                f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {ig['cudagraph_ms_per_batch']:.2f} "
                f"| `lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` | {dc['overall']['mean']:.2f} +/- {dc['overall']['sd']:.2f} "
                f"| {dc['shock']['mean']:.2f} +/- {dc['shock']['sd']:.2f} | {dc['lesion30_overall']['mean']:.2f} +/- {dc['lesion30_overall']['sd']:.2f} "
                f"| {dc['lesion50_overall']['mean']:.2f} +/- {dc['lesion50_overall']['sd']:.2f} | {g_str} | {acf1:.4f} |"
            )
        lines.append("")
        _write_test_table(lines, f"Exp 32 {sc} Paired Tests (overall)", sd["tests"]["overall"], unit="pt", digits=2)
        _write_test_table(lines, f"Exp 32 {sc} Paired Tests (lesion50_overall)", sd["tests"]["lesion50_overall"], unit="pt", digits=2)

    lines.append("**Key Exp 32 Empirical Findings**: The homeostatic surprise gate functioned as designed: in both `8K` and `24K`, `G5` held quiet crystal wake rates pre-shock (`g_liq = 0.06`--`0.07`) and post-shock (`0.03`), spiked during the `t=12` shock (`0.19`--`0.21`, `p_Holm <= 0.0012` vs `G1`), and maintained strong temporal autocorrelation in its zero-parameter chaotic oscillator (`ACF(1) = 0.7071` at `8K`, `0.7028` at `24K` vs `0.0003` / `-0.0002` for white Gaussian `G4`). However, on downstream task accuracy across `overall`, `shock`, `post`, `lesion30_overall`, and `lesion50_overall` at both `8K` and `24K`, no statistically significant difference was detected after Holm correction between `G5_SNNGenesis_Chaos` and `G1`--`G4` (all `p_Holm >= 0.2045`, `p_TOST >= 0.3533`).")
    lines.append("")

    # Section 4: Exp 33
    lines.append("## 4. Experiment 33 (TNN-VII): Slot-Factorized Gather Kernel & 24K Long-Horizon Real-Data Benchmarks (10 Seeds)")
    lines.append("")
    lines.append("### 4.1 Experiment 33A: Unfused vs Slot-Factorized 2-Tap Gather Scaling (Idle-GPU)")
    lines.append("")
    lines.append("Because neither WSL Triton nor Windows MSVC inline CUDA compiled in this environment (`probe.has_wsl_triton = false`, `has_inline_cuda = false`), Exp 33A benchmarked the pure-PyTorch `SlotFactorizedSpinorGather` (`S @ R`) against `unfused_2tap_spinor_gather` across `N in {16, 32, 64, 128, 256}` at `B=256, d_h=32, B_freq=4`. Forward equivalence held within `<= 5.96e-07` (`fwd_equiv_pass = True`) and CUDA Graph parity was `0.0` on all non-OOM runs. However, without a register-resident fused CUDA kernel, materializing the intermediate weight tensor `S` of shape `(B, B_freq, 2N, L_buf*N)` increased peak VRAM relative to the unfused reference (`-19.5%` to `-183.1%` VRAM reduction) and triggered OOM at `T=128, L_buf=32, N=128` where unfused succeeded (`3428.4 MB`).")
    lines.append("")
    lines.append("| T | L_buf | N | Unfused OOM | Unfused VRAM (MB) | Unfused CG (ms) | SlotFact OOM | SlotFact VRAM (MB) | SlotFact CG (ms) | VRAM Red (%) | Fwd max_diff |")
    lines.append("|---:|---:|---:|---|---:|---:|---|---:|---:|---:|---:|")
    for r in d33a["records"]:
        u, sf = r["unfused"], r["slot_factorized"]
        uv = f"{u['peak_vram_mb']:.1f}" if not u["oom"] else "OOM"
        uc = f"{u['cudagraph_ms']:.3f}" if not u["oom"] else "OOM"
        sv = f"{sf['peak_vram_mb']:.1f}" if not sf["oom"] else "OOM"
        sc_ms = f"{sf['cudagraph_ms']:.3f}" if not sf["oom"] else "OOM"
        vr = f"{r['vram_reduction_pct']:+.2f}%" if r.get("vram_reduction_pct") is not None else "N/A"
        fd = f"{sf['fwd_max_abs_diff_vs_unfused']:.2e}" if not sf["oom"] else "N/A"
        lines.append(f"| {r['T']} | {r['l_buf']} | {r['N']} | {u['oom']} | {uv} | {uc} | {sf['oom']} | {sv} | {sc_ms} | {vr} | {fd} |")
    lines.append("")

    for tk in ("RA", "RB"):
        td = d33b["tasks"][tk]
        ig_t = d33b["idle_gpu_33b"]["tasks"][tk]
        sec_idx = 2 if tk == "RA" else 3
        lines.append(f"### 4.{sec_idx} Experiment 33B Task {tk} (`T={td['T']}`, `24K`, 10 Seeds)")
        lines.append("")
        lines.append("| Model | Params | MACs | CG (ms/batch) | CG Exact | Selected (lr*, s0*) | Intact Mean +/- SD | Intact Med (IQR) | L30 Mean +/- SD | L30 Med (IQR) |")
        lines.append("|---|---:|---:|---:|---|---|---:|---:|---:|---:|")
        for m in d33b["models"]:
            hp = td["hparams"][m]
            ig = ig_t["models"][m]
            di = td["desc"][m]["intact"]
            dl = td["desc"][m]["lesion30"]
            cg_ex = "True" if ig["cudagraph_bit_exact"] else f"False (RNG {ig['cudagraph_max_abs_diff']:.2f})"
            lines.append(
                f"| `{m}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {ig['cudagraph_ms_per_batch']:.2f} | {cg_ex} "
                f"| `lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` | {di['mean']:.2f} +/- {di['sd']:.2f} "
                f"| {di['median']:.2f} ({di['iqr']:.2f}) | {dl['mean']:.2f} +/- {dl['sd']:.2f} | {dl['median']:.2f} ({dl['iqr']:.2f}) |"
            )
        lines.append("")
        _write_test_table(lines, f"Exp 33B {tk} Architecture Family (Intact)", td["tests"]["arch"]["intact"], unit="pt", digits=2)
        _write_test_table(lines, f"Exp 33B {tk} Architecture Family (L30 Survival)", td["tests"]["arch"]["lesion30"], unit="pt", digits=2)
        _write_test_table(lines, f"Exp 33B {tk} 4-Bit Delay Quantization Family (Intact)", td["tests"]["quant"]["intact"], unit="pt", digits=2)

    lines.append("**Key Exp 33B Empirical Findings**: On intact accuracy, `R1_IsoMAC_Causal_Transformer` (`95.57%` on `R-A`, `97.60%` on `R-B`) and `R2_MultiTap_Delay_GRU` (`97.53%` on `R-A`, `98.77%` on `R-B`) were higher and far lower-variance than `R3_TNN_VII_FP32` (`73.77 +/- 26.49%` on `R-A`, `p_Holm = 0.0386`; `89.37 +/- 26.84%` on `R-B`, `p_Holm = 0.8372`, median `97.67%` skewed by 1 outlier seed). Under zero-retraining `30%` element destruction, however, `R1_IsoMAC_Causal_Transformer` collapsed to `21.53%` (`R-A`) and `38.93%` (`R-B`), whereas `R3_TNN_VII_FP32` retained `53.26%` (`R-A`, `+31.73 pt`, `p_Holm = 0.0029`, `W/L/T = 9/1/0`) and `86.79%` (`R-B`, `+47.86 pt`, `p_Holm = 0.0015`, `W/L/T = 9/1/0`). `R2_MultiTap_Delay_GRU` tied `R3` on `R-A` L30 (`53.24%` vs `53.26%`, `p_Holm = 1.0`) and trailed numerically on `R-B` L30 (`71.98%` vs `86.79%`, `p_Holm = 0.3181`). For 4-bit delay quantization, `NoDither` (`R4`) lost `-9.67 pt` on `R-A` (`p_Holm = 0.0034`); `ChaosSR` (`R6`) gained `+3.20 pt` over `R4` on `R-A` intact (`p_Holm = 0.2655`, no statistically significant difference detected) and achieved bit-exact `CUDAGraph` execution (`max_abs_diff = 0.0`), unlike `GaussianSR` (`R5`, `max_abs_diff = 0.324`--`0.470`).")
    lines.append("")

    # Section 5: Exp 34
    lines.append("## 5. Experiment 34 (TNN-LLM): Scratch Autoregressive Micro-LLMs (64K 5 Seeds + 256K Idle-GPU O(1) Scaling)")
    lines.append("")
    lines.append("### 5.1 Single-Process Idle-GPU State Memory Scaling (64K & 256K, T=64..512) and Throughput")
    lines.append("")
    lines.append("| Scale | Model | Params | MACs/tok (T=128) | Prefill (ms) | Gen (ms/step) | Throughput (tok/s) | Peak VRAM (MB) | Mem@64 (KB) | Mem@512 (KB) | O(1) |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|")
    for sc in ("64K", "256K"):
        ig_sc = d34["idle_gpu"]["scales"][sc]
        for m in d34["models"]:
            v = ig_sc[m]
            m64 = v["state_memory_kb"]["64"]["measured_kb"]
            m512 = v["state_memory_kb"]["512"]["measured_kb"]
            lines.append(
                f"| {sc} | `{m}` | {v['params']:,} | {_fmt_macs(v['macs_per_token_128'])} | {v['prefill_ms_per_32x128']:.2f} "
                f"| {v['gen_ms_per_step']:.3f} | {v['tokens_per_sec']:.1f} | {v['peak_gen_vram_mb']:.2f} "
                f"| {m64:.2f} | {m512:.2f} | {v['is_constant_o1_memory']} |"
            )
    lines.append("")

    lines.append("### 5.2 64K Task LM-A: Byte-Level English + Python Corpus (5 Seeds, 20 Epochs)")
    lines.append("")
    lma = d34["scales"]["64K"]["tasks"]["LMA"]
    lines.append("| Model | Params | Selected lr* | T=128 BPB | T=128 PPL | T=256 BPB | T=512 BPB | Extrap (512-128) | L30 BPB |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for m in d34["models"]:
        hp = lma["hparams"][m]
        dc = lma["desc"][m]
        lines.append(
            f"| `{m}` | {hp['params']:,} | `lr={hp['best_lr']:.0e}` "
            f"| {dc['test_bpb_128']['mean']:.3f} +/- {dc['test_bpb_128']['sd']:.3f} "
            f"| {dc['test_ppl_128']['mean']:.2f} +/- {dc['test_ppl_128']['sd']:.2f} "
            f"| {dc['test_bpb_256']['mean']:.3f} +/- {dc['test_bpb_256']['sd']:.3f} "
            f"| {dc['test_bpb_512']['mean']:.3f} +/- {dc['test_bpb_512']['sd']:.3f} "
            f"| {dc['extrap_delta_512_128']['mean']:+.3f} | {dc['lesion30_bpb']['mean']:.3f} +/- {dc['lesion30_bpb']['sd']:.3f} |"
        )
    lines.append("")
    _write_test_table(lines, "Exp 34 64K LM-A Paired Tests (T=128 BPB, lower is better)", lma["tests"]["test_bpb_128"], unit="BPB", digits=4)
    _write_test_table(lines, "Exp 34 64K LM-A Paired Tests (T=512 Length Extrapolation BPB)", lma["tests"]["test_bpb_512"], unit="BPB", digits=4)
    _write_test_table(lines, "Exp 34 64K LM-A Paired Tests (L30 Lesion BPB)", lma["tests"]["lesion30_bpb"], unit="BPB", digits=4)

    lines.append("### 5.3 64K Task LM-B: Stateful MQAR-Overwrite (5 Seeds, 20 Epochs)")
    lines.append("")
    lmb = d34["scales"]["64K"]["tasks"]["LMB"]
    lines.append("| Model | Params | Selected lr* | Latest Acc (%) | Overwrite Acc (%) | Retained Acc (%) | Stale Echo (%) | L30 Latest Acc (%) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|")
    for m in d34["models"]:
        hp = lmb["hparams"][m]
        dc = lmb["desc"][m]
        lines.append(
            f"| `{m}` | {hp['params']:,} | `lr={hp['best_lr']:.0e}` "
            f"| {dc['latest_acc']['mean']:.2f} +/- {dc['latest_acc']['sd']:.2f} "
            f"| {dc['overwrite_acc']['mean']:.2f} +/- {dc['overwrite_acc']['sd']:.2f} "
            f"| {dc['retained_acc']['mean']:.2f} +/- {dc['retained_acc']['sd']:.2f} "
            f"| {dc['stale_echo_rate']['mean']:.2f} +/- {dc['stale_echo_rate']['sd']:.2f} "
            f"| {dc['lesion30_latest_acc']['mean']:.2f} +/- {dc['lesion30_latest_acc']['sd']:.2f} |"
        )
    lines.append("")
    _write_test_table(lines, "Exp 34 64K LM-B Paired Tests (Latest Acc)", lmb["tests"]["latest_acc"], unit="pt", digits=4)

    lines.append("**Key Exp 34 Empirical Findings**: In the `256K` Idle-GPU scaling pass, `LM3_IsoMAC_Causal_GPT_RoPE` state memory grew linearly from `160.00 KB` (`T=64`) to `1280.00 KB` (`T=512`), whereas `LM5_Pure_TNN_VII_LM` (`442.20 KB`) and `LM6_ExoCortex` (`96.69 KB`) remained strictly $O(1)$ constant (`is_constant_o1_memory = True`), though `LM5`/`LM6` decoded slower (`3,796`/`3,077 tok/s` at `64K`; `4,174`/`3,462 tok/s` at `256K`) than `LM1_Pure_GRU` (`78,787` / `65,674 tok/s`) and `LM3_IsoGPT` (`9,810` / `10,074 tok/s`). On `64K LM-A`, `LM1_Pure_GRU` achieved the lowest intact `T=128` BPB (`2.890 +/- 0.046` vs `LM5` `3.246 +/- 0.090`, `p_Holm = 0.0054`), while `LM6_ExoCortex` (`3.169 +/- 0.048`) outperformed `LM3_IsoGPT` (`3.300 +/- 0.059`, `p_Holm = 0.0207`) and `LM2_DelayGRU` (`3.239 +/- 0.013`, `p_Holm = 0.0217`) and showed no statistically significant difference vs `LM4_Windowed_GPT` (`3.181 +/- 0.088`, `p_Holm = 0.8027`). At 4x length extrapolation (`T=512`), `LM3_IsoGPT` degraded to `4.207` BPB while `LM6_ExoCortex` improved to `3.137` (`diff = -1.0702`, `p_Holm = 0.0001`). Under `30%` mid-stream destruction, `LM5_Pure_TNN_VII_LM` retained `3.388` BPB (`+0.142` loss) vs `LM1` (`5.385`, `p_Holm = 0.0001`), `LM3` (`7.471`), and `LM4` (`7.884`). On `LM-B` (20 epochs x 12 steps = 240 optimizer updates at `64K`), all models stayed near random chance (`2.96%`--`3.37%`, TOST-equivalent within `+/- 1.0 pt` for `LM6` vs `LM3/LM4/LM2`, `p_TOST <= 0.0016`), reflecting insufficient update budget for 6-key associative overwrite retrieval from scratch.")
    lines.append("")

    # Section 6: Exp 35
    lines.append("## 6. Experiment 35 (TNN-LLM): Frozen Pretrained GPT-2 (124M, W=32) + 64K Liquid Sidecars & LoRA (5 Seeds)")
    lines.append("")
    lines.append("### 6.1 Summary Metrics & Separated Single-Process Idle-GPU Live KV Decode Latency")
    lines.append("")
    lines.append("| Model | Trainable Params | Selected lr* | Narr PPL | Prose PPL | Latest Acc (%) | Overwrite (%) | Stale Echo (%) | L30 PPL | L50 PPL | Decode (ms/tok) |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for m in d35["models"]:
        hp = d35["hparams"][m]
        dc = d35["desc"][m]
        l30 = f"{dc['lesion30_narrative_ppl']['mean']:.2f}" if "lesion30_narrative_ppl" in dc else "N/A"
        l50 = f"{dc['lesion50_narrative_ppl']['mean']:.2f}" if "lesion50_narrative_ppl" in dc else "N/A"
        lr_s = f"`lr={hp['best_lr']:.0e}`" if hp["best_lr"] > 0 else "frozen"
        lines.append(
            f"| `{m}` | {hp['params']:,} | {lr_s} | {dc['narrative_ppl']['mean']:.2f} +/- {dc['narrative_ppl']['sd']:.2f} "
            f"| {dc['prose_ppl']['mean']:.2f} | {dc['latest_acc']['mean']:.2f} +/- {dc['latest_acc']['sd']:.2f} "
            f"| {dc['overwrite_acc']['mean']:.2f} | {dc['stale_echo_rate']['mean']:.2f} | {l30} | {l50} "
            f"| {d35['decode_latency_ms_per_tok'][m]:.2f} |"
        )
    lines.append("")
    _write_test_table(lines, "Exp 35 Paired Tests: Intact Narrative PPL (lower is better)", d35["tests"]["narrative_ppl"], unit="PPL", digits=4)
    _write_test_table(lines, "Exp 35 Paired Tests: Out-of-Window Latest-Fact Accuracy (higher is better)", d35["tests"]["latest_acc"], unit="pt", digits=4)
    _write_test_table(lines, "Exp 35 Paired Tests: L30 Narrative PPL (lower is better)", d35["tests"]["lesion30_narrative_ppl"], unit="PPL", digits=4)
    _write_test_table(lines, "Exp 35 Paired Tests: L50 Narrative PPL (lower is better)", d35["tests"]["lesion50_narrative_ppl"], unit="PPL", digits=4)
    _write_test_table(lines, "Exp 35 Paired Tests: L50 Latest-Fact Accuracy (higher is better)", d35["tests"]["lesion50_latest_acc"], unit="pt", digits=4)

    lines.append("### 6.2 P5 4-Bit Delay Quantization & 3-Stage Lesion Decomposition (Same Checkpoint)")
    lines.append("")
    lines.append("| Probe Variant | Narrative PPL Mean +/- SD | Narrative PPL Med (IQR) | Latest Acc Mean +/- SD | Overwrite Acc Mean +/- SD |")
    lines.append("|---|---:|---:|---:|---:|")
    for qk, qv in d35["p5_quant_4bit"].items():
        lines.append(
            f"| `{qk}` | {qv['narrative_ppl']['mean']:.2f} +/- {qv['narrative_ppl']['sd']:.2f} "
            f"| {qv['narrative_ppl']['median']:.2f} ({qv['narrative_ppl']['iqr']:.2f}) "
            f"| {qv['latest_acc']['mean']:.2f} +/- {qv['latest_acc']['sd']:.2f} "
            f"| {qv['overwrite_acc']['mean']:.2f} +/- {qv['overwrite_acc']['sd']:.2f} |"
        )
    lines.append("")
    lines.append("| P5 Lesion Stage | L30 Narr PPL (Mean +/- SD) | L30 Latest Acc (%) | L50 Narr PPL (Mean +/- SD) | L50 Latest Acc (%) |")
    lines.append("|---|---:|---:|---:|---:|")
    for sk, sv in d35["p5_stage_decomp"].items():
        lines.append(
            f"| `{sk}` | {sv['L30']['narrative_ppl']['mean']:.2f} +/- {sv['L30']['narrative_ppl']['sd']:.2f} "
            f"| {sv['L30']['latest_acc']['mean']:.2f} | {sv['L50']['narrative_ppl']['mean']:.2f} +/- {sv['L50']['narrative_ppl']['sd']:.2f} "
            f"| {sv['L50']['latest_acc']['mean']:.2f} |"
        )
    lines.append("")

    lines.append("### 6.3 Verbatim GPT-2 + Adapter/Sidecar Generated Continuations (Exp 35, Seed 42)")
    lines.append("")
    lines.append("All generation probes below were produced verbatim during the single-process Idle-GPU decoding pass (`results/exp35_pretrained_gpt2_liquid_sidecar.json` -> `generation_examples`). Note that under `W=32` causal truncation (`P1`), frozen GPT-2 degenerates into token repetition (`in in in...`, `brass brass...`), whereas `P2`--`P5` restore grammatical single-token city completions, though with low exact out-of-window fact accuracy (~5.7%--6.5% across `P2`--`P5`, often predicting plausible distractor cities such as `Cairo`, `Rome`, `Geneva`, `Madrid`).")
    lines.append("")
    for ex in d35["generation_examples"]:
        lines.append(f"- **Test #{ex['test_index']}** (`lag={ex['lag_tokens']}` tokens, `is_overwrite={ex['is_overwrite']}`, ground-truth=`{ex['ground_truth_latest_city']}`, stale=`{ex['stale_city']}`):")
        lines.append(f"  - Prompt: `{ex['prompt_text']}`")
        for mk, txt in ex["continuations"].items():
            clean_txt = txt.replace("\n", "\\n")
            lines.append(f"  - `{mk}`: `{clean_txt}`")
    lines.append("")

    lines.append("**Key Exp 35 Empirical Findings**: Truncating GPT-2's KV cache to `W=32` (`P1`) caused fluency collapse (`Narrative PPL = 4213.08`, `Prose PPL = 3710.51`). All `64K` parameter-matched adapters (`P2`--`P5`) recovered fluency by >99.9% (`PPL = 1.29`--`1.45`; `P5 vs P1 diff = -4211.63`, `p_Holm < 0.0001`). On intact fluency, `P3_GRU_Sidecar` (`1.29`), `P4_0D_MultiTap` (`1.30`), and `P2_LoRA` (`1.33`) achieved lower PPL than `P5_TNN_VII_Sidecar` (`1.45 +/- 0.02`, `p_Holm <= 0.0004`). On out-of-window (`Lag > 32`) `Latest-Fact Acc`, all four `64K` models scored similarly (`P3 = 6.51%`, `P2 = 6.15%`, `P4 = 6.15%`, `P5 = 5.68%`; `P5` vs `P2/P3/P4` `p_Holm = 0.8557`, no statistically significant difference detected). Under zero-retraining mid-stream (`t=48`) destruction, `P5` maintained `1.59` (`L30`) / `1.87` (`L50`) Narrative PPL, outperforming `P2_LoRA` (`1.83`/`4.48`, `L30 p_Holm = 0.0012`, `L50 p_Holm < 0.0001`), `P4` (`2.81`/`12.79`, `L30 p_Holm = 0.0048`, `L50 p_Holm = 0.0192`), and `P3` (`2.25`/`5.85`, `L30 p_Holm = 0.1005` no sig. diff., `L50 p_Holm = 0.0193`) while collapsing inter-seed lesion variance (`SD_P5 / SD_P4 = 0.041`, `p_PM = 0.0001`). On `L50 Latest Acc`, `P5` outperformed `P2`, `P3`, and `P4` (`p_Holm <= 0.0468`). However, `P5` incurred `42.09 ms/token` Idle-GPU decode latency vs `8.75`--`11.31 ms/token` for `P3`/`P4`/`P2`, and its 4-bit delay quantization showed one catastrophic seed outlier (`P5_4Bit_ChaosSR` mean PPL `6624.71`, median `3.01` vs `NoDither` median `3.01`, `p_Holm = 1.0`, no sig. diff.). Likewise, `P5` 3-stage lesion decomposition showed no statistically significant difference between `Stage3_Chaos`, `Stage2_DetMotion`, and `Stage1_FrozenCrystal` (`p_Holm = 1.0`, `p_TOST <= 0.015` on PPL).")
    lines.append("")

    # Section 7: Consolidated Synthesis (20-Hypothesis Scorecard, Pitman-Morgan, Pareto)
    lines.append("## 7. Experiment 36: Consolidated 20-Hypothesis Scorecard, Pitman-Morgan Audit, and Pareto Synthesis")
    lines.append("")
    lines.append("### 7.1 20-Hypothesis Primary Pre-Specified Scorecard (Exp 31--35)")
    lines.append("")
    lines.append("Direction note: `Diff (A-B)` and `W/L/T (A-B)` preserve raw `A - B` sign (`wins_a / wins_b / ties`), whereas `Dir d_z` and `Outcome` account for metric polarity (`higher_is_better` vs `lower_is_better` for BPB/PPL).")
    lines.append("")
    _write_scorecard_table(lines, audit["primary_hypotheses_20"])

    lines.append("### 7.2 Pitman-Morgan Paired Variance Audit (Exp 31--35)")
    lines.append("")
    lines.append("| Exp | n | Comparison (SD_A / SD_B) | SD_A | SD_B | SD_A / SD_B | r_UV | t_PM | p_PM | p_PM_Holm | Mean Diff (A-B) | p_t |")
    lines.append("|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in audit["pitman_morgan_audit"]:
        lines.append(
            f"| {r['exp']} | {r['n_seeds']} | `{r['label']}` | {r['sd_a']:.3f} | {r['sd_b']:.3f} "
            f"| {r['sd_ratio']:.3f} | {r['r_uv']:+.3f} | {r['t_pm']:+.2f} | {_fmt_p(r['p_pm'])} "
            f"| {_fmt_p(r['p_pm_holm'])} | {r['mean_diff']:+.3f} | {_fmt_p(r['p_t'])} |"
        )
    lines.append("")

    lines.append("### 7.3 Unified Memory-Latency-Accuracy-Lesion Pareto Synthesis (Exp 32--35)")
    lines.append("")
    lines.append("| Experiment | Model | Params | MACs | Idle Latency | Latency Unit | Mem / Footprint | Intact Metric | Lesion Metric | Retention (%) |")
    lines.append("|---|---|---:|---:|---:|---|---:|---:|---:|---:|")
    for it in audit["pareto_synthesis"]:
        macs_s = _fmt_macs(it["macs"]) if it["macs"] > 0 else "124M+64K"
        mem_s = f"{it['mem_value']:.2f} ({it['mem_unit']})"
        lines.append(
            f"| {it['exp']} | `{it['short']}` | {it['params']:,} | {macs_s} | {it['latency_ms']:.2f} | {it['latency_unit']} "
            f"| {mem_s} | {it['intact_metric']:.2f} | {it['lesion_metric']:.2f} | {it['retention_pct']:.1f}% |"
        )
    lines.append("")

    # Section 8: Explicit Limitations
    lines.append("## 8. Explicit Limitations and Methodological Caveats")
    lines.append("")
    lines.append("1. **Reduced statistical power at $n=5$ (`Exp 34` and `Exp 35`)**: Under the compute-bounded 5-seed protocol (`[42, 137, 256, 512, 777]`, $\\mathrm{df} = 4$), the minimum attainable exact two-sided Wilcoxon signed-rank $p$-value is $2 / 2^5 = 0.0625$, which can never cross $\\alpha = 0.05$ regardless of 5/5 directional consistency; moreover, `Exp 34` and `Exp 35` used a single inner validation seed `[101]` with fixed `sigma_0 = 0.35` rather than the 3-seed `(lr*, sigma_0*)` grid used in `Exp 31`--`33B`.")
    lines.append("2. **`256K` Micro-LLM training omission (`Exp 34`)**: Due to the 6--10 hour compute bound, `256K` models in `Exp 34` were profiled exclusively in a zero-training single-process Idle-GPU pass for $O(1)$ vs $O(T)$ state memory and `tokens/sec` scaling; `256K` convergence and perplexity/BPB were not trained.")
    lines.append("3. **Kernel compilation unavailable on Windows (`Exp 33A`)**: Neither WSL Triton nor Windows MSVC `load_inline` compiled (`has_wsl_triton = false`, `has_inline_cuda = false`). Consequently, `SlotFactorizedSpinorGather` ran purely in PyTorch and consumed *more* peak VRAM (`-19.5%` to `-183.1%` reduction, OOM at `T=128, N=128`) than `unfused_2tap_spinor_gather` because materializing `S` exceeded `(B, N, N, d_h)`. A custom fused CUDA/Triton kernel remains future work.")
    lines.append("4. **Intact accuracy, variance, and decoding latency trade-offs**: Across `Exp 33B`, `Exp 34`, and `Exp 35`, standard Causal Transformers (`R1`), Pure GRUs (`LM1`), and GRU/0D-MultiTap Sidecars (`P3`/`P4`) achieved higher intact accuracy or lower intact PPL/BPB and `4x`--`20x` faster Idle-GPU execution (`42.09 ms/tok` for `P5` vs `8.75 ms/tok` for `P3`; `242.6 ms/batch` for `R3` vs `4.15 ms/batch` for `R2` and `28.5 ms/batch` for `R1`). Pure TNN-VII (`R3`) also exhibited much higher inter-seed variance on intact long-horizon scanlines (`SD = 26.5`--`26.8%` vs `0.3`--`1.3%` for `R1`/`R2`).")
    lines.append("5. **Limited `Exp 34 LM-B` and `Exp 35` cross-window factual recall**: Under the streamlined `64K` (`240` updates) and `124M + 64K` (`18` epochs) training budgets, `LM-B` accuracy stayed at `2.96%`--`3.37%` and `Exp 35` out-of-window (`Lag > 32`) `Latest-Fact Acc` remained at `5.68%`--`6.51%`, showing that `64K` adapters over a frozen `W=32` backbone primarily restored local fluency (`PPL 4213 -> 1.29--1.45`) and structural lesion resilience (`P5 L50 PPL = 1.87` vs `P4 = 12.79`), rather than solving long-range factual recall.")
    lines.append("6. **Non-significance of `Q4`/`Q5` on CHSH (`Exp 31`) and `G5` accuracy (`Exp 32`)**: Born quadratic gating degraded `Q-C` CHSH accuracy relative to classical cosine and linear spinor interference (`-8.89` to `-21.77 pt`), and `G5` SNN-Genesis chaos did not produce statistically significant intact or lesion accuracy improvements over `G1`--`G4` on `Exp 32` (`p_Holm >= 0.2045`).")
    lines.append("")

    report_text = "\n".join(lines)
    # Check banned words
    lower_txt = report_text.lower()
    hits = []
    for bw in BANNED_WORDS:
        if re.search(r"\b" + re.escape(bw.lower()) + r"\b", lower_txt):
            hits.append(bw)
    assert len(hits) == 0, f"Banned promotional/hype words detected in report: {hits}"

    out_path = PAPERS / "REPORT_v7_llm.md"
    out_path.write_text(report_text, encoding="utf-8")
    print(f"Saved {out_path} ({len(lines)} lines, 0 banned words)")


def main() -> None:
    d31 = _load("exp31_squbit_spinor_interference.json")
    d32 = _load("exp32_snn_genesis_chaos_phase.json")
    d33a = _load("exp33a_kernel_benchmark.json")
    d33b = _load("exp33_fast_kernel_and_long_horizon.json")
    d34 = _load("exp34_autoregressive_micro_llm.json")
    d35 = _load("exp35_pretrained_gpt2_liquid_sidecar.json")

    integrity = audit_integrity(d31, d32, d33a, d33b, d34, d35)
    print(
        f"Integrity audit PASSED: configs={integrity['total_trained_configs']}, "
        f"max_param_err={integrity['max_param_err_pct']:.3f}%, "
        f"nan_inf={integrity['nan_inf_count']}, "
        f"det_cg={integrity['cudagraph_verified_deterministic_count']} (max_diff={integrity['cudagraph_max_abs_diff_all']:.1e})"
    )

    scorecard_20 = build_20_hypothesis_scorecard(d31, d32, d33b, d34, d35)
    pm_audit = build_pitman_morgan_audit(d31, d32, d33b, d34, d35)
    pareto = build_pareto_synthesis(d32, d33b, d34, d35)

    audit_payload = {
        "experiment": "exp36_v7_llm_statistical_audit",
        "integrity": integrity,
        "primary_hypotheses_20": scorecard_20,
        "pitman_morgan_audit": pm_audit,
        "pareto_synthesis": pareto,
        "exp31": d31,
        "exp32": d32,
        "exp33a": d33a,
        "exp33b": d33b,
        "exp34": d34,
        "exp35": d35,
    }
    atomic_write_json(RESULTS / "exp36_v7_llm_statistical_audit.json", audit_payload)
    print("Saved results/exp36_v7_llm_statistical_audit.json")

    make_synthesis_figure(audit_payload)
    synthesize_report(audit_payload)
    print("Exp 36 complete.")


if __name__ == "__main__":
    main()
