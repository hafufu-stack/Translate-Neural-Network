"""
Exp 30 (TNN-V & TNN-VI): Phase 1 Statistical Auditor, Integrity Verifier,
Cross-Experiment Synthesis Figure Generator, and REPORT_v5_v6.md Synthesizer.

Loads:
  - results/exp25_spatial_langevin_annealing.json
  - results/exp26_stochastic_resonance.json
  - results/exp27_delay_phase_wave_interference.json
  - results/exp28_spatial_dimensionality_sweep.json
  - results/exp29_isomac_3scale_showdown.json
  - plus per-condition JSON checkpoints for full 3-seed inner validation audit.

Produces:
  - results/exp30_v5_v6_statistical_audit.json
  - figures/exp30_v5_v6_synthesis.png  (2x3 layout, adjustText)
  - papers/REPORT_v5_v6.md             (exact JSON numbers, zero banned promotional words)

Usage:
  python experiments/exp30_v5_v6_statistical_audit.py
"""
import itertools
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
from adjustText import adjust_text

from src.tnn_v5.stats_v5 import (
    SEEDS_10,
    VAL_SEEDS,
    add_holm,
    atomic_write_json,
    describe_10seed,
    paired_test_v5,
    pitman_morgan_variance_test,
)

RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
PAPERS = PROJECT_ROOT / "papers"

BANNED_WORDS = [
    "rigorous", "rigorously", "confound-free", "genuine", "genuinely",
    "proves", "prove", "proven", "dramatically", "dramatic", "breakthrough",
    "revolutionary", "unprecedented", "remarkable", "striking", "compelling",
    "stunning", "superior", "overwhelming", "seamlessly", "effortlessly",
    "decisive", "beats", "outperforms", "pre-registered", "preregistered",
]

EXP25_SHORT = {
    "N1_Det_Static3D": "N1 DetStat",
    "N2_Det_Dynamic3D": "N2 DetDyn",
    "N3_StateNoise_Dynamic3D_Ctrl": "N3 StateNoise",
    "N4_SpatialAnneal_Static3D": "N4 SpatStat",
    "N5_SpatialAnneal_Dynamic3D": "N5 SpatDyn",
    "N6_SoftGaussianTap_Anneal": "N6 SoftTap",
}

EXP27_SHORT = {
    "W1_PosSoftmax_Static3D": "W1 PosStat",
    "W2_PosSoftmax_Dynamic3D_Stoch": "W2 PosDyn",
    "W3_SignedContent_NoDelayPhase_Ctrl": "W3 SignCtrl",
    "W4_DelayPhaseWave_Static3D": "W4 WaveStat",
    "W5_DelayPhaseWave_Dynamic3D_Stoch": "W5 WaveDyn",
}

EXP28_SHORT = {
    "D0_NoSpace_FixedMultiTap": "0D",
    "D1_1D_Line": "1D",
    "D2_2D_Plane": "2D",
    "D3_3D_Space": "3D",
    "D6_6D_Hyperspace": "6D",
    "DFree_NxN_Unconstrained": "Free",
}

EXP29_SHORT = {
    "M1_Pure_Static_GRU": "M1 GRU",
    "M2_MultiTap_Delay_GRU_Ctrl": "M2 DelayGRU",
    "M3_IsoMAC_Dilated_TCN": "M3 IsoTCN",
    "M4_IsoMAC_Causal_Transformer": "M4 IsoTF",
    "M5_Pure_TNN_VI_StochasticWave": "M5 PureTNN",
    "M6_Hybrid_TX_V_Stochastic": "M6 HybV",
    "M7_Hybrid_TX_VI_StochasticWave": "M7 HybVI",
    "M8_Hybrid_Rev9_VI_Predicated": "M8 Rev9VI",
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


def _fmt_ci(ci: Any) -> str:
    if not ci:
        return "[0.00, 0.00]"
    return f"[{ci[0]:+.2f}, {ci[1]:+.2f}]"


def _fmt_macs(val: float) -> str:
    if val >= 1e6:
        return f"{val / 1e6:.3f}M"
    return f"{val / 1e3:.1f}K"


def _sig_star(p: float) -> str:
    if p < 0.01:
        return "**"
    if p < 0.05:
        return "*"
    return ""


def _fmt_val_configs(val_configs: Dict[str, Any]) -> str:
    items = []
    for k, v in sorted(val_configs.items(), key=lambda kv: (kv[1]["lr"], kv[1]["sigma_0"])):
        s0 = v["sigma_0"]
        lbl = f"{v['lr']:.0e}" if s0 == 0.0 else f"{v['lr']:.0e}/s{s0:.2f}"
        items.append(f"{lbl}:{v['val_mean']:.2f}")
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


def _verify_val_configs(val_configs: Dict[str, Any], label: str) -> None:
    assert len(val_configs) >= 4, f"{label}: expected >= 4 val_configs, got {len(val_configs)}"
    for ck, cv in val_configs.items():
        assert cv["val_seeds"] == VAL_SEEDS, f"{label} {ck}: val_seeds={cv['val_seeds']}"
        assert len(cv["val_scores"]) == 3, f"{label} {ck}: len(val_scores)={len(cv['val_scores'])}"
        for s in cv["val_scores"]:
            assert not (math.isnan(s) or math.isinf(s)), f"{label} {ck}: invalid val_score {s}"


def audit_integrity(
    d25: Dict[str, Any],
    d26: Dict[str, Any],
    d27: Dict[str, Any],
    d28: Dict[str, Any],
    d29: Dict[str, Any],
) -> Dict[str, Any]:
    """Programmatically verifies seeds, val_seeds, +/-1.0% param matching, NaN/Inf, and CUDAGraph parity."""
    n_configs = 0
    max_param_err_pct = 0.0
    nan_issues: List[str] = []

    for name, data in [("exp25", d25), ("exp26", d26), ("exp27", d27), ("exp28", d28), ("exp29", d29)]:
        assert data["val_seeds"] == VAL_SEEDS, f"{name}: val_seeds mismatch"
        assert data["test_seeds"] == SEEDS_10, f"{name}: test_seeds mismatch"
        nan_issues.extend(_check_nan_recursive(data, name))

    # Exp 25: 3 tasks x 6 conds = 18 configs @ 8K
    for tname, td in d25["tasks"].items():
        pm = "overall" if tname != "T3_NoisyStretched_Digits" else "acc_stretched"
        for c in d25["conditions"]:
            hp = td["hparams"][c]
            err = abs(hp["params"] - 8000) / 8000.0 * 100.0
            assert err <= 1.0, f"Exp25 {tname} {c}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(td["per_seed"][c][pm]) == 10, f"Exp25 {tname} {c}: len!=10"
            _verify_val_configs(hp["val_configs"], f"Exp25 {tname} {c}")
            n_configs += 1

    # Exp 26: 2 budgets x 4 regimes = 8 configs
    for btag, tgt in [("8K", 8000), ("24K", 24000)]:
        for reg in d26["regimes"]:
            rd = d26["results"][btag][reg]
            hp = rd["hparams"]
            err = abs(hp["params"] - tgt) / float(tgt) * 100.0
            assert err <= 1.0, f"Exp26 {btag} {reg}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            raw_ckpt = _load(f"exp26_{btag}_{reg}.json")
            assert len(raw_ckpt["seeds"]) == 10, f"Exp26 {btag} {reg}: len!=10"
            assert [r["seed"] for r in raw_ckpt["seeds"]] == SEEDS_10
            _verify_val_configs(raw_ckpt["val_configs"], f"Exp26 {btag} {reg}")
            for sk, sv in rd["series"].items():
                assert len(sv["per_seed_matrix"]) == 10 and len(sv["per_seed_matrix"][0]) == len(d26["sigma_inf_grid"])
            n_configs += 1

    # Exp 27: 2 budgets x 3 tasks x 5 conds = 30 configs
    cg_27 = d27["cudagraph_w5"]
    assert len(cg_27) == 6
    for k, v in cg_27.items():
        assert v["bit_exact"] and v["max_abs_diff"] == 0.0, f"Exp27 CG {k}: {v}"
    for btag, tgt in [("8K", 8000), ("24K", 24000)]:
        for tname, td in d27["scales"][btag]["tasks"].items():
            pm = td["primary_metric"]
            for c in d27["conditions"]:
                hp = td["hparams"][c]
                err = abs(hp["params"] - tgt) / float(tgt) * 100.0
                assert err <= 1.0, f"Exp27 {btag} {tname} {c}: param err {err:.3f}%"
                max_param_err_pct = max(max_param_err_pct, err)
                assert len(td["per_seed"][c][pm]) == 10
                _verify_val_configs(hp["val_configs"], f"Exp27 {btag} {tname} {c}")
                n_configs += 1

    # Exp 28: 2 budgets x 6 dims = 12 configs
    cg_28 = d28["cudagraph_dims"]
    assert len(cg_28) == 12
    for k, v in cg_28.items():
        assert v["bit_exact"] and v["max_abs_diff"] == 0.0, f"Exp28 CG {k}: {v}"
    for btag, tgt in [("8K", 8000), ("24K", 24000)]:
        sd = d28["scales"][btag]
        for c in d28["conditions"]:
            hp = sd["hparams"][c]
            err = abs(hp["params"] - tgt) / float(tgt) * 100.0
            assert err <= 1.0, f"Exp28 {btag} {c}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(sd["per_seed"][c]["overall"]) == 10
            _verify_val_configs(hp["val_configs"], f"Exp28 {btag} {c}")
            n_configs += 1

    # Exp 29: 3 scales x 8 models = 24 configs
    cg_29_count = 0
    for stag, tgt in [("s1_8K", 8000), ("s3_24K", 24000), ("s4_64K", 64000)]:
        sd = d29["scales"][stag]
        for m in d29["models"]:
            hp = sd["hparams"][m]
            err = abs(hp["params"] - tgt) / float(tgt) * 100.0
            assert err <= 1.0, f"Exp29 {stag} {m}: param err {err:.3f}%"
            max_param_err_pct = max(max_param_err_pct, err)
            assert len(sd["per_seed"][m]["overall"]) == 10
            _verify_val_configs(hp["val_configs"], f"Exp29 {stag} {m}")
            lat = hp["latency"]
            assert lat["bit_exact"] and lat["max_abs_diff"] == 0.0, f"Exp29 CG {stag} {m}: {lat}"
            cg_29_count += 1
            n_configs += 1

    assert len(nan_issues) == 0, f"NaN/Inf issues found: {nan_issues[:5]}"
    return {
        "status": "PASSED",
        "total_model_task_scale_configs": n_configs,
        "val_seeds": VAL_SEEDS,
        "test_seeds": SEEDS_10,
        "max_param_err_pct": float(max_param_err_pct),
        "nan_inf_count": len(nan_issues),
        "cudagraph_verified_count": len(cg_27) + len(cg_28) + cg_29_count,
        "cudagraph_max_abs_diff_all": 0.0,
    }


def _all_pairwise_tests(
    names: Sequence[str],
    per_seed: Dict[str, Dict[str, List[float]]],
    metric: str,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for a, b in itertools.combinations(names, 2):
        out[f"{a}__vs__{b}"] = paired_test_v5(per_seed[a][metric], per_seed[b][metric])
    add_holm(out, key="p_t", out_key="p_holm")
    add_holm(out, key="p_pm", out_key="p_pm_holm")
    return out


def _focal_family(
    focal: str,
    others: Sequence[str],
    per_seed: Dict[str, Dict[str, List[float]]],
    metric: str,
) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for b in others:
        if b == focal:
            continue
        out[b] = paired_test_v5(per_seed[focal][metric], per_seed[b][metric])
    add_holm(out, key="p_t", out_key="p_holm")
    add_holm(out, key="p_pm", out_key="p_pm_holm")
    return out


def consolidate_stats(
    d25: Dict[str, Any],
    d26: Dict[str, Any],
    d27: Dict[str, Any],
    d28: Dict[str, Any],
    d29: Dict[str, Any],
    integrity: Dict[str, Any],
) -> Dict[str, Any]:
    # --- Exp 25 extensions ---
    exp25_ext: Dict[str, Any] = {}
    stoch_det_pm_25: Dict[str, Any] = {}
    for tname, td in d25["tasks"].items():
        mets = ["overall", "lag9", "post", "shock"] if tname == "T1_MultiLag_2_5_9" else (
            ["overall", "lag11", "post", "shock"] if tname == "T2_DeepLag_2_5_8_11" else ["acc_stretched", "acc_standard"]
        )
        exp25_ext[tname] = {
            m: _all_pairwise_tests(d25["conditions"], td["per_seed"], m)
            for m in mets
        }
        pm_m = "overall" if tname != "T3_NoisyStretched_Digits" else "acc_stretched"
        for a, b, lbl in [
            ("N4_SpatialAnneal_Static3D", "N1_Det_Static3D", f"{tname}: N4/N1"),
            ("N5_SpatialAnneal_Dynamic3D", "N2_Det_Dynamic3D", f"{tname}: N5/N2"),
            ("N6_SoftGaussianTap_Anneal", "N2_Det_Dynamic3D", f"{tname}: N6/N2"),
            ("N3_StateNoise_Dynamic3D_Ctrl", "N2_Det_Dynamic3D", f"{tname}: N3/N2"),
        ]:
            stoch_det_pm_25[lbl] = paired_test_v5(td["per_seed"][a][pm_m], td["per_seed"][b][pm_m])
    add_holm(stoch_det_pm_25, key="p_pm", out_key="p_pm_holm")

    # --- Exp 27 extensions ---
    exp27_ext: Dict[str, Any] = {}
    stoch_det_pm_27: Dict[str, Any] = {}
    for btag in ("8K", "24K"):
        exp27_ext[btag] = {}
        for tname, td in d27["scales"][btag]["tasks"].items():
            pm = td["primary_metric"]
            long_lag = "lag7" if "lag7" in td["metrics"] else ("lag4" if "lag4" in td["metrics"] else None)
            mets = [pm, "post", long_lag] if (pm == "overall" and long_lag) else [pm]
            exp27_ext[btag][tname] = {
                m: _all_pairwise_tests(d27["conditions"], td["per_seed"], m)
                for m in mets
            }
            for a, b, lbl in [
                ("W2_PosSoftmax_Dynamic3D_Stoch", "W1_PosSoftmax_Static3D", f"{btag} {tname[:7]}: W2/W1"),
                ("W5_DelayPhaseWave_Dynamic3D_Stoch", "W4_DelayPhaseWave_Static3D", f"{btag} {tname[:7]}: W5/W4"),
            ]:
                stoch_det_pm_27[lbl] = paired_test_v5(td["per_seed"][a][pm], td["per_seed"][b][pm])
    add_holm(stoch_det_pm_27, key="p_pm", out_key="p_pm_holm")

    # --- Exp 28 extensions ---
    exp28_ext: Dict[str, Any] = {}
    for btag in ("8K", "24K"):
        sd = d28["scales"][btag]
        exp28_ext[btag] = {
            m: _all_pairwise_tests(d28["conditions"], sd["per_seed"], m)
            for m in ("overall", "lag9", "gen_gap", "L30_M1_P1_TD_overall", "L50_M1_P1_TD_overall", "L30_reroute_gain_post_lesion", "L50_reroute_gain_post_lesion")
        }

    # --- Exp 29 extensions ---
    exp29_ext: Dict[str, Any] = {}
    hybrid_vs_pure_pm: Dict[str, Any] = {}
    hybrids = [
        ("M6_Hybrid_TX_V_Stochastic", "M6/M5"),
        ("M7_Hybrid_TX_VI_StochasticWave", "M7/M5"),
        ("M8_Hybrid_Rev9_VI_Predicated", "M8/M5"),
    ]
    for stag in ("s1_8K", "s3_24K", "s4_64K"):
        sd = d29["scales"][stag]
        ps = sd["per_seed"]
        m5_fam = {
            m: _focal_family("M5_Pure_TNN_VI_StochasticWave", d29["models"], ps, m)
            for m in ("overall", "shock", "lag9", "les30", "les50")
        }
        m4_fam = {
            m: _focal_family("M4_IsoMAC_Causal_Transformer", d29["models"], ps, m)
            for m in ("overall", "shock", "lag9", "les30", "les50")
        }
        all28 = {
            m: _all_pairwise_tests(d29["models"], ps, m)
            for m in ("overall", "shock", "lag9", "les30", "les50")
        }
        exp29_ext[stag] = {
            "m5_vs_all": m5_fam,
            "m4_vs_all": m4_fam,
            "exploratory_28pairs": all28,
        }
        for hmod, hlbl in hybrids:
            for met in ("overall", "shock", "lag9", "les30", "les50"):
                key = f"{stag} {hlbl} [{met}]"
                hybrid_vs_pure_pm[key] = paired_test_v5(ps[hmod][met], ps["M5_Pure_TNN_VI_StochasticWave"][met])
    add_holm(hybrid_vs_pure_pm, key="p_pm", out_key="p_pm_holm")

    # --- Consolidated Primary Hypotheses Table (for synthesis figure & scorecard) ---
    primary_hypotheses = [
        {
            "id": "E25_T1_N6vN2_PM",
            "exp": "Exp 25",
            "label": "E25 T1 SoftTap vs DetDyn (mean)",
            "res": d25["tasks"]["T1_MultiLag_2_5_9"]["tests"]["overall"]["N6_SoftGaussianTap_Anneal__vs__N2_Det_Dynamic3D"],
        },
        {
            "id": "E25_T3_N5vN2",
            "exp": "Exp 25",
            "label": "E25 T3 SpatDyn vs DetDyn",
            "res": d25["tasks"]["T3_NoisyStretched_Digits"]["tests"]["acc_stretched"]["N5_SpatialAnneal_Dynamic3D__vs__N2_Det_Dynamic3D"],
        },
        {
            "id": "E26_8K_SR3",
            "exp": "Exp 26",
            "label": "E26 8K SR3 Quant 4-bit (s*=0.10)",
            "res": d26["results"]["8K"]["SR3_Quantized_4Bit_Delay"]["series"]["overall"]["peak_test"],
        },
        {
            "id": "E26_24K_SR3",
            "exp": "Exp 26",
            "label": "E26 24K SR3 Quant 4-bit (s*=0.10)",
            "res": d26["results"]["24K"]["SR3_Quantized_4Bit_Delay"]["series"]["overall"]["peak_test"],
        },
        {
            "id": "E26_24K_SR1_null",
            "exp": "Exp 26",
            "label": "E26 24K SR1 Smooth Intact (null)",
            "res": d26["results"]["24K"]["SR1_Smooth_Intact"]["series"]["overall"]["peak_test"],
        },
        {
            "id": "E27_24K_WA_W4vW1",
            "exp": "Exp 27",
            "label": "E27 24K W-A WaveStat vs PosStat",
            "res": d27["scales"]["24K"]["tasks"]["Task_WA_CrosstalkErasure"]["tests"]["overall"]["W4_DelayPhaseWave_Static3D__vs__W1_PosSoftmax_Static3D"],
        },
        {
            "id": "E27_24K_WA_W5vW3",
            "exp": "Exp 27",
            "label": "E27 24K W-A WaveDyn vs SignCtrl",
            "res": d27["scales"]["24K"]["tasks"]["Task_WA_CrosstalkErasure"]["tests"]["overall"]["W5_DelayPhaseWave_Dynamic3D_Stoch__vs__W3_SignedContent_NoDelayPhase_Ctrl"],
        },
        {
            "id": "E27_24K_WB_W4vW1",
            "exp": "Exp 27",
            "label": "E27 24K W-B WaveStat vs PosStat",
            "res": d27["scales"]["24K"]["tasks"]["Task_WB_DelayedXORParity"]["tests"]["overall"]["W4_DelayPhaseWave_Static3D__vs__W1_PosSoftmax_Static3D"],
        },
        {
            "id": "E27_24K_WC_W4vW1",
            "exp": "Exp 27",
            "label": "E27 24K W-C WaveStat vs PosStat",
            "res": d27["scales"]["24K"]["tasks"]["Task_WC_SuperposedDigits"]["tests"]["acc"]["W4_DelayPhaseWave_Static3D__vs__W1_PosSoftmax_Static3D"],
        },
        {
            "id": "E27_8K_WC_W5vW2",
            "exp": "Exp 27",
            "label": "E27 8K W-C WaveDyn vs PosDyn",
            "res": d27["scales"]["8K"]["tasks"]["Task_WC_SuperposedDigits"]["tests"]["acc"]["W5_DelayPhaseWave_Dynamic3D_Stoch__vs__W2_PosSoftmax_Dynamic3D_Stoch"],
        },
        {
            "id": "E28_24K_3Dv1D",
            "exp": "Exp 28",
            "label": "E28 24K 3D vs 1D (Intact)",
            "res": paired_test_v5(d28["scales"]["24K"]["per_seed"]["D3_3D_Space"]["overall"], d28["scales"]["24K"]["per_seed"]["D1_1D_Line"]["overall"]),
        },
        {
            "id": "E28_24K_3Dv2D_L50",
            "exp": "Exp 28",
            "label": "E28 24K 3D vs 2D (L50 Surv)",
            "res": paired_test_v5(d28["scales"]["24K"]["per_seed"]["D3_3D_Space"]["L50_M1_P1_TD_overall"], d28["scales"]["24K"]["per_seed"]["D2_2D_Plane"]["L50_M1_P1_TD_overall"]),
        },
        {
            "id": "E28_24K_3Dv6D_L50",
            "exp": "Exp 28",
            "label": "E28 24K 3D vs 6D (L50 Surv)",
            "res": paired_test_v5(d28["scales"]["24K"]["per_seed"]["D3_3D_Space"]["L50_M1_P1_TD_overall"], d28["scales"]["24K"]["per_seed"]["D6_6D_Hyperspace"]["L50_M1_P1_TD_overall"]),
        },
        {
            "id": "E29_64K_M7vM1",
            "exp": "Exp 29",
            "label": "E29 64K HybVI vs GRU (Intact)",
            "res": d29["scales"]["s4_64K"]["paired_families"]["M7_Hybrid_TX_VI_StochasticWave"]["overall"]["M1_Pure_Static_GRU"],
        },
        {
            "id": "E29_64K_M7vM6_shk",
            "exp": "Exp 29",
            "label": "E29 64K HybVI vs HybV (Shock)",
            "res": d29["scales"]["s4_64K"]["paired_families"]["M7_Hybrid_TX_VI_StochasticWave"]["shock"]["M6_Hybrid_TX_V_Stochastic"],
        },
        {
            "id": "E29_64K_M5vM4_L30",
            "exp": "Exp 29",
            "label": "E29 64K PureTNN vs IsoTF (L30)",
            "res": exp29_ext["s4_64K"]["m5_vs_all"]["les30"]["M4_IsoMAC_Causal_Transformer"],
        },
        {
            "id": "E29_64K_M7vM4_L30",
            "exp": "Exp 29",
            "label": "E29 64K HybVI vs IsoTF (L30)",
            "res": d29["scales"]["s4_64K"]["paired_families"]["M7_Hybrid_TX_VI_StochasticWave"]["les30"]["M4_IsoMAC_Causal_Transformer"],
        },
        {
            "id": "E29_64K_M7vM4_int",
            "exp": "Exp 29",
            "label": "E29 64K HybVI vs IsoTF (Intact)",
            "res": d29["scales"]["s4_64K"]["paired_families"]["M7_Hybrid_TX_VI_StochasticWave"]["overall"]["M4_IsoMAC_Causal_Transformer"],
        },
    ]
    # Attach exact p_holm from source test families where applicable for E28 flipped contrasts
    primary_hypotheses[10]["res"]["p_holm"] = d28["scales"]["24K"]["tests_vs_d3"]["overall"]["D1_1D_Line"]["p_holm"]
    primary_hypotheses[11]["res"]["p_holm"] = d28["scales"]["24K"]["tests_vs_d3"]["L50_M1_P1_TD_overall"]["D2_2D_Plane"]["p_holm"]
    primary_hypotheses[12]["res"]["p_holm"] = d28["scales"]["24K"]["tests_vs_d3"]["L50_M1_P1_TD_overall"]["D6_6D_Hyperspace"]["p_holm"]

    audit = {
        "experiment": "exp30_v5_v6_statistical_audit",
        "integrity": integrity,
        "exp25": d25,
        "exp25_ext": exp25_ext,
        "exp25_stoch_det_pm": stoch_det_pm_25,
        "exp26": d26,
        "exp27": d27,
        "exp27_ext": exp27_ext,
        "exp27_stoch_det_pm": stoch_det_pm_27,
        "exp28": d28,
        "exp28_ext": exp28_ext,
        "exp29": d29,
        "exp29_ext": exp29_ext,
        "exp29_hybrid_vs_pure_pm": hybrid_vs_pure_pm,
        "primary_hypotheses": primary_hypotheses,
    }
    atomic_write_json(RESULTS / "exp30_v5_v6_statistical_audit.json", audit)
    print("Saved results/exp30_v5_v6_statistical_audit.json")
    return audit


def make_synthesis_figure(audit: Dict[str, Any]) -> None:
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 8.6,
        "axes.titlesize": 9.8,
        "axes.labelsize": 8.6,
    })

    fig = plt.figure(figsize=(22.5, 12.8))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.40, wspace=0.46)

    # (a) Cross-experiment paired Cohen's dz across primary hypotheses in Exp 25-29
    ax = fig.add_subplot(gs[0, 0])
    hyps = audit["primary_hypotheses"]
    hyps_rev = list(reversed(hyps))
    y_pos = np.arange(len(hyps_rev))
    dz_vals = [float(h["res"]["cohen_dz"]) for h in hyps_rev]
    ph_vals = [float(h["res"].get("p_holm", h["res"]["p_t"])) for h in hyps_rev]
    bar_cols = []
    for dz, ph in zip(dz_vals, ph_vals):
        if ph < 0.05 and dz > 0:
            bar_cols.append("#27AE60")
        elif ph < 0.05 and dz < 0:
            bar_cols.append("#C0392B")
        else:
            bar_cols.append("#95A5A6")
    ax.barh(y_pos, dz_vals, height=0.70, color=bar_cols, edgecolor="k", lw=0.6, alpha=0.90)
    ax.axvline(0.0, color="k", lw=0.9)
    ax.set_yticks(y_pos)
    ax.set_yticklabels([h["label"] for h in hyps_rev], fontsize=7.0)
    lo_x = min(dz_vals) - 1.5
    hi_x = max(dz_vals) + 2.2
    ax.set_xlim(lo_x, hi_x)
    for yi, dz, ph in zip(y_pos, dz_vals, ph_vals):
        st = _sig_star(ph)
        ha = "left" if dz >= 0 else "right"
        off = 0.14 if dz >= 0 else -0.14
        ax.text(dz + off, yi, f"{dz:+.2f}{st}", va="center", ha=ha, fontsize=6.7, fontweight="bold" if st else "normal")
    ax.set_xlabel("Paired Cohen's d_z (10 Seeds)")
    ax.set_title("(a) Cross-Exp Paired Effect Sizes (* p_holm<0.05, ** <0.01)", fontweight="bold")
    ax.grid(axis="x", ls="--", alpha=0.35)

    # (b) Pitman-Morgan inter-seed SD ratio (SD_stoch / SD_det & SD_hybrid / SD_pure)
    ax = fig.add_subplot(gs[0, 1])
    pm_items = [
        ("E25 T1 N6/N2 (SoftTap/Det)", audit["exp25_stoch_det_pm"]["T1_MultiLag_2_5_9: N6/N2"]),
        ("E25 T1 N5/N2 (SpatDyn/Det)", audit["exp25_stoch_det_pm"]["T1_MultiLag_2_5_9: N5/N2"]),
        ("E25 T3 N6/N2 (SoftTap/Det)", audit["exp25_stoch_det_pm"]["T3_NoisyStretched_Digits: N6/N2"]),
        ("E25 T3 N5/N2 (SpatDyn/Det)", audit["exp25_stoch_det_pm"]["T3_NoisyStretched_Digits: N5/N2"]),
        ("E27 8K WA W5/W4 (Dyn/Stat)", audit["exp27_stoch_det_pm"]["8K Task_WA: W5/W4"]),
        ("E27 24K WC W5/W4 (Dyn/Stat)", audit["exp27_stoch_det_pm"]["24K Task_WC: W5/W4"]),
        ("E29 8K M7/M5 (Intact)", audit["exp29_hybrid_vs_pure_pm"]["s1_8K M7/M5 [overall]"]),
        ("E29 24K M7/M5 (Intact)", audit["exp29_hybrid_vs_pure_pm"]["s3_24K M7/M5 [overall]"]),
        ("E29 64K M7/M5 (Intact)", audit["exp29_hybrid_vs_pure_pm"]["s4_64K M7/M5 [overall]"]),
        ("E29 8K M7/M5 (L30)", audit["exp29_hybrid_vs_pure_pm"]["s1_8K M7/M5 [les30]"]),
        ("E29 24K M7/M5 (L30)", audit["exp29_hybrid_vs_pure_pm"]["s3_24K M7/M5 [les30]"]),
        ("E29 64K M7/M5 (L30)", audit["exp29_hybrid_vs_pure_pm"]["s4_64K M7/M5 [les30]"]),
        ("E29 64K M6/M5 (Intact)", audit["exp29_hybrid_vs_pure_pm"]["s4_64K M6/M5 [overall]"]),
        ("E29 64K M8/M5 (Intact)", audit["exp29_hybrid_vs_pure_pm"]["s4_64K M8/M5 [overall]"]),
    ]
    pm_rev = list(reversed(pm_items))
    py = np.arange(len(pm_rev))
    ratios = [float(x[1]["sd_ratio"]) for x in pm_rev]
    p_pms = [float(x[1]["p_pm"]) for x in pm_rev]
    p_cols = [
        "#2980B9" if (p < 0.05 and r < 1.0) else ("#E67E22" if (p < 0.05 and r > 1.0) else "#7F8C8D")
        for r, p in zip(ratios, p_pms)
    ]
    ax.barh(py, ratios, height=0.68, color=p_cols, edgecolor="k", lw=0.6, alpha=0.88)
    ax.axvline(1.0, color="k", ls="--", lw=1.0, label="Equal SD (1.0)")
    ax.set_yticks(py)
    ax.set_yticklabels([x[0] for x in pm_rev], fontsize=7.0)
    ax.set_xlim(0.0, max(ratios) * 1.25)
    for yi, r, p in zip(py, ratios, p_pms):
        st = _sig_star(p)
        ax.text(r + 0.05, yi, f"{r:.2f}{st}", va="center", ha="left", fontsize=6.8, fontweight="bold" if st else "normal")
    ax.set_xlabel("Pitman-Morgan SD Ratio (SD_A / SD_B)")
    ax.set_title("(b) Pitman-Morgan Variance Ratio (* p_PM<0.05, ** <0.01)", fontweight="bold")
    ax.legend(loc="lower right", fontsize=7.4, framealpha=0.95)
    ax.grid(axis="x", ls="--", alpha=0.35)

    # (c) Dimensionality curve (0D -> 6D -> Free): intact accuracy vs 3D rerouting gain
    ax = fig.add_subplot(gs[0, 2])
    d28 = audit["exp28"]
    dims = d28["conditions"]
    dx = np.arange(len(dims))
    s8_28 = d28["scales"]["8K"]["desc"]
    s24_28 = d28["scales"]["24K"]["desc"]
    int8 = [s8_28[c]["overall"]["mean"] for c in dims]
    int24 = [s24_28[c]["overall"]["mean"] for c in dims]
    l30_24 = [s24_28[c]["L30_M1_P1_TD_overall"]["mean"] for c in dims]
    rr30_24 = [s24_28[c]["L30_reroute_gain_post_lesion"]["mean"] for c in dims]
    rr50_24 = [s24_28[c]["L50_reroute_gain_post_lesion"]["mean"] for c in dims]

    l1, = ax.plot(dx, int24, "-o", color="#2C3E50", lw=2.0, ms=5.5, label="24K Intact Overall")
    l2, = ax.plot(dx, int8, "--s", color="#3498DB", lw=1.6, ms=4.8, label="8K Intact Overall")
    l3, = ax.plot(dx, l30_24, "-^", color="#27AE60", lw=1.8, ms=5.2, label="24K L30 Survival")
    ax.set_xticks(dx)
    ax.set_xticklabels([EXP28_SHORT[c] for c in dims], fontweight="bold")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(28.0, 102.0)
    ax.grid(ls="--", alpha=0.35)

    ax2 = ax.twinx()
    b1 = ax2.bar(dx - 0.16, rr30_24, 0.30, color="#E67E22", alpha=0.45, edgecolor="#D35400", label="24K L30 Reroute Gain")
    b2 = ax2.bar(dx + 0.16, rr50_24, 0.30, color="#C0392B", alpha=0.45, edgecolor="#922B21", label="24K L50 Reroute Gain")
    ax2.set_ylabel("Isolated Post-Lesion Rerouting Gain (pt)")
    ax2.set_ylim(0.0, 22.0)

    ax.legend([l1, l2, l3, b1, b2], ["24K Intact", "8K Intact", "24K L30 Surv", "24K L30 Reroute", "24K L50 Reroute"],
              loc="upper right", ncol=2, fontsize=6.9, framealpha=0.95)
    ax.set_title("(c) Exp 28 Dimensionality: Intact vs 3D Rerouting Gain", fontweight="bold")

    # (d) Exp 29 8K -> 24K -> 64K Iso-MAC gap (M7 Hybrid_TX_VI vs M2, M3, M4)
    ax = fig.add_subplot(gs[1, 0])
    d29 = audit["exp29"]
    stags = ["s1_8K", "s3_24K", "s4_64K"]
    sx = np.arange(len(stags))
    comp_specs = [
        ("vs M3 IsoTCN (Intact)", "overall", "M3_IsoMAC_Dilated_TCN", "#2980B9", "-o"),
        ("vs M2 DelayGRU (Intact)", "overall", "M2_MultiTap_Delay_GRU_Ctrl", "#7F8C8D", "--s"),
        ("vs M4 IsoTF (Intact)", "overall", "M4_IsoMAC_Causal_Transformer", "#8E44AD", "-D"),
        ("vs M4 IsoTF (L30 Surv)", "les30", "M4_IsoMAC_Causal_Transformer", "#27AE60", "-^"),
        ("vs M3 IsoTCN (L30 Surv)", "les30", "M3_IsoMAC_Dilated_TCN", "#E67E22", "--v"),
    ]
    for clab, met, cname, col, fmt in comp_specs:
        diffs = []
        errs = []
        for st in stags:
            tr = d29["scales"][st]["paired_families"]["M7_Hybrid_TX_VI_StochasticWave"][met][cname]
            diffs.append(float(tr["mean_diff"]))
            ci = tr["ci95"]
            errs.append((ci[1] - ci[0]) / 2.0 if ci else 0.0)
        ax.errorbar(sx, diffs, yerr=errs, fmt=fmt, lw=1.8, ms=5.5, capsize=3, color=col, label=clab)
    ax.axhline(0.0, color="k", lw=0.9, ls=":")
    ax.set_xticks(sx)
    ax.set_xticklabels(["8.0K", "24.0K", "64.0K"], fontweight="bold")
    ax.set_xlabel("Matched Parameter Budget (+/- 1%)")
    ax.set_ylabel("Paired Diff: M7 HybVI - Competitor (pt, 95% CI)")
    ax.set_title("(d) Exp 29 Iso-MAC Gap Scaling (M7 HybVI vs Competitors)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, framealpha=0.95)
    ax.grid(ls="--", alpha=0.35)

    # (e) CUDA Graph latency vs 30%-lesion survival Pareto (64K, all 8 models incl M8)
    ax = fig.add_subplot(gs[1, 1])
    s64 = d29["scales"]["s4_64K"]
    l64 = d29["latency"]["scales"]["s4_64K"]
    s24 = d29["scales"]["s3_24K"]
    l24 = d29["latency"]["scales"]["s3_24K"]
    m_cols = {
        "M1_Pure_Static_GRU": "#7F8C8D",
        "M2_MultiTap_Delay_GRU_Ctrl": "#34495E",
        "M3_IsoMAC_Dilated_TCN": "#2980B9",
        "M4_IsoMAC_Causal_Transformer": "#8E44AD",
        "M5_Pure_TNN_VI_StochasticWave": "#16A085",
        "M6_Hybrid_TX_V_Stochastic": "#E67E22",
        "M7_Hybrid_TX_VI_StochasticWave": "#C0392B",
        "M8_Hybrid_Rev9_VI_Predicated": "#D4AC0D",
    }
    texts_e = []
    xs_e, ys_e = [], []
    for mn in d29["models"]:
        col = m_cols[mn]
        x64 = float(l64[mn]["cudagraph_ms"])
        y64 = float(s64["desc"][mn]["les30"]["mean"])
        sp64 = float(l64[mn]["speedup"])
        x24 = float(l24[mn]["cudagraph_ms"])
        y24 = float(s24["desc"][mn]["les30"]["mean"])
        ax.plot([x24, x64], [y24, y64], ":", color=col, lw=1.0, alpha=0.75)
        ax.scatter(x24, y24, marker="o", s=34, color=col, edgecolor="k", alpha=0.55, zorder=3)
        ax.scatter(x64, y64, marker="^", s=62, color=col, edgecolor="k", alpha=0.95, zorder=4)
        xs_e.extend([x24, x64])
        ys_e.extend([y24, y64])
        short = EXP29_SHORT[mn]
        if mn == "M8_Hybrid_Rev9_VI_Predicated":
            save_pct = float(s64["desc"][mn]["mac_saving_pct_intact"]["mean"])
            lbl = f"{short} ({sp64:.1f}x, -{save_pct:.0f}% MAC)"
            tx, ty = x64 * 0.72, y64 - 1.2
        elif mn == "M5_Pure_TNN_VI_StochasticWave":
            lbl = f"{short} ({sp64:.1f}x)"
            tx, ty = x64 * 0.62, y64 + 1.0
        else:
            lbl = f"{short} ({sp64:.1f}x)"
            tx, ty = x64 * 1.04, y64 + 0.8
        texts_e.append(
            ax.text(
                tx, ty, lbl, fontsize=6.8, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.90),
                zorder=6,
            )
        )
    ax.scatter([], [], marker="o", s=34, color="#555555", edgecolor="k", alpha=0.6, label="24K (L30 Surv)")
    ax.scatter([], [], marker="^", s=58, color="#555555", edgecolor="k", alpha=0.95, label="64K (L30 Surv)")
    ax.set_xscale("log")
    ax.set_xlim(min(xs_e) * 0.58, max(xs_e) * 2.40)
    ax.set_ylim(min(ys_e) - 4.0, max(ys_e) + 5.5)
    adjust_text(
        texts_e,
        ax=ax,
        x=xs_e,
        y=ys_e,
        arrowprops=dict(arrowstyle="-", color="#7F8C8D", lw=0.65, alpha=0.8),
        expand=(1.32, 1.42),
        force_text=(0.75, 0.85),
    )
    ax.set_xlabel("CUDA Graph Latency (ms/batch, B=256, T=20, log)")
    ax.set_ylabel("30% Destruction Survival (%, t >= 4)")
    ax.set_title("(e) CUDA Graph Latency vs L30 Survival Pareto (24K -> 64K)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.4, framealpha=0.95)
    ax.grid(True, which="both", ls="--", alpha=0.32)

    # (f) Consolidated hypothesis scorecard / win-count heatmap (wins / 10) across Exp 25-29
    ax = fig.add_subplot(gs[1, 2])
    score_rows = [(h["label"], h["res"]) for h in audit["primary_hypotheses"]]

    mat = np.zeros((len(score_rows), 3), dtype=float)
    cell_txt = []
    for ri, (_, tr) in enumerate(score_rows):
        w = int(tr["wins_a"])
        ph = float(tr.get("p_holm", tr["p_t"]))
        pw = float(tr["p_wilcoxon"])
        mat[ri, 0] = w / 10.0
        mat[ri, 1] = 1.0 if ph < 0.05 else (0.5 if tr["p_t"] < 0.05 else 0.0)
        mat[ri, 2] = 1.0 if pw < 0.05 else 0.0
        cell_txt.append([
            f"{w}/10",
            f"{ph:.3f}{_sig_star(ph)}" if ph >= 0.001 else "<.001**",
            f"{pw:.3f}" if pw >= 0.001 else "<.001",
        ])

    ax.imshow(mat, aspect="auto", cmap="RdYlGn", vmin=0.0, vmax=1.0)
    ax.set_xticks([0, 1, 2])
    ax.set_xticklabels(["Wins / 10", "p_Holm", "p_Wilcoxon"], fontweight="bold", fontsize=8.0)
    ax.set_yticks(np.arange(len(score_rows)))
    ax.set_yticklabels([r[0] for r in score_rows], fontsize=6.9)
    for ri in range(len(score_rows)):
        for ci in range(3):
            v = mat[ri, ci]
            tc = "white" if v < 0.25 or v > 0.85 else "black"
            ax.text(ci, ri, cell_txt[ri][ci], ha="center", va="center", fontsize=6.8, fontweight="bold", color=tc)
    ax.set_title("(f) Consolidated Hypothesis Scorecard (Exp 25-29)", fontweight="bold")

    fig.suptitle(
        "Exp 30 (TNN-V & TNN-VI): 10-Seed Statistical Audit & Cross-Experiment Synthesis (92 Matched Configs, 42 CUDA Graphs)",
        fontsize=12.4,
        fontweight="bold",
        y=0.985,
    )
    out_png = FIGS / "exp30_v5_v6_synthesis.png"
    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figure: {out_png}")


def exp29_ext_val(audit: Dict[str, Any], stag: str, met: str, comp: str) -> Dict[str, Any]:
    return audit["exp29_ext"][stag]["m5_vs_all"][met][comp]


def _paired_table_header(include_pm: bool = True) -> List[str]:
    if include_pm:
        return [
            "| Comparison (A vs B) | Diff (pt) | 95% CI (pt) | t | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST (+/-1.0) | SD_A/SD_B (p_PM) | W/L/T |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    return [
        "| Comparison (A vs B) | Diff (pt) | 95% CI (pt) | t | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST (+/-1.0) | W/L/T |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]


def _paired_row(label: str, tr: Dict[str, Any], include_pm: bool = True) -> str:
    wlt = f"{tr['wins_a']}/{tr['wins_b']}/{tr['ties']}"
    ph = tr.get("p_holm", tr["p_t"])
    dz = tr["cohen_dz"]
    dz_s = "inf" if math.isinf(dz) else f"{dz:+.2f}"
    t_s = "inf" if math.isinf(tr["t_stat"]) else f"{tr['t_stat']:+.2f}"
    base = (
        f"| `{label}` | {tr['mean_diff']:+.2f} | {_fmt_ci(tr['ci95'])} | {t_s} | "
        f"{_fmt_p(tr['p_t'])} | {_fmt_p(tr['p_wilcoxon'])} | {_fmt_p(ph)} | "
        f"{dz_s} | {_fmt_p(tr['p_tost'])} |"
    )
    if include_pm:
        pm_s = f"{tr['sd_ratio']:.3f} ({_fmt_p(tr['p_pm'])})"
        return f"{base} {pm_s} | {wlt} |"
    return f"{base} {wlt} |"


def generate_report(audit: Dict[str, Any]) -> str:
    PAPERS.mkdir(parents=True, exist_ok=True)
    integ = audit["integrity"]
    d25 = audit["exp25"]
    d26 = audit["exp26"]
    d27 = audit["exp27"]
    d28 = audit["exp28"]
    d29 = audit["exp29"]

    L: List[str] = []
    L.append("# Project TNN-V & TNN-VI: 10-Seed Statistical Audit Report (Experiments 25--30)")
    L.append("")
    L.append("**Author**: Hiroto Funasaki (ORCID: 0009-0004-2517-0177)  ")
    L.append("**Repository**: https://github.com/hafufu-stack/Translate-Neural-Network  ")
    L.append("")
    L.append("## 0. Evaluation Protocol, Inner Validation Selection, and Integrity Audit")
    L.append("")
    L.append(f"- **Audit status**: `{integ['status']}` across `{integ['total_model_task_scale_configs']}` `(experiment x scale x task x condition)` configurations.")
    L.append(f"- **Independent inner validation seeds**: `VAL_SEEDS = {integ['val_seeds']}` ($n_{{val}} = 3$) selecting `(lr*, sigma_0*)` via `obj = val_mean - 0.25 * val_sd` over `LR_GRID = [1e-3, 3e-3, 1e-2, 3e-2]` and `SIGMA0_GRID = [0.15, 0.35, 0.70]`.")
    L.append(f"- **Held-out test seeds**: `SEEDS_10 = {integ['test_seeds']}` ($n = 10$ per condition; `60` training epochs).")
    L.append(f"- **Parameter matching**: Every configuration matched within `+/- {integ['max_param_err_pct']:.3f}%` of target budgets (`8,000`, `24,000`, `64,000`; threshold `+/- 1.0%`), with `{integ['nan_inf_count']}` NaN/Inf metric errors.")
    L.append(f"- **CUDA Graph parity**: `{integ['cudagraph_verified_count']}/{integ['cudagraph_verified_count']}` configurations across Exp 27 (`6`), Exp 28 (`12`), and Exp 29 (`24`) achieved `max_abs_diff = {integ['cudagraph_max_abs_diff_all']:.1e}` vs Eager mode.")
    L.append("- **Inference statistics**: Sample SD (`ddof=1`), median (IQR), two-sided paired Student-$t$, Wilcoxon signed-rank, Holm-Bonferroni (`p_Holm`), paired Cohen's $d_z$, TOST equivalence (`+/- 1.0` pt), Pitman-Morgan paired variance equality test (`SD_A / SD_B` and `p_PM`), and paired win/loss/tie (`W/L/T`).")
    L.append("")

    # ==================== EXP 25 ====================
    L.append("## 1. Experiment 25 (TNN-V): Spatial Langevin Annealing vs Deterministic & State-Noise Controls (8.0K)")
    L.append("")
    for tname in d25["tasks"]:
        td = d25["tasks"][tname]
        L.append(f"### 1.{list(d25['tasks'].keys()).index(tname) + 1} {tname}")
        L.append("")
        if tname == "T3_NoisyStretched_Digits":
            L.append("| Condition | Params | MACs | Selected (lr*, sigma_0*) [3-Seed Val] | Stretched Mean +/- SD | Stretched Med (IQR) | Standard Mean +/- SD | Standard Med (IQR) |")
            L.append("|---|---:|---:|---|---:|---:|---:|---:|")
            for c in d25["conditions"]:
                hp = td["hparams"][c]
                d1 = td["desc"][c]["acc_stretched"]
                d2 = td["desc"][c]["acc_standard"]
                sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
                L.append(
                    f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {sel} | "
                    f"{d1['mean']:.2f} +/- {d1['sd']:.2f} | {d1['median']:.2f} ({d1['iqr']:.2f}) | "
                    f"{d2['mean']:.2f} +/- {d2['sd']:.2f} | {d2['median']:.2f} ({d2['iqr']:.2f}) |"
                )
            sub_mets = [("acc_stretched", "Stretched Test (Primary)"), ("acc_standard", "Standard Test")]
        else:
            long_k = "lag9" if tname == "T1_MultiLag_2_5_9" else "lag11"
            long_lbl = "Lag 9" if tname == "T1_MultiLag_2_5_9" else "Lag 11"
            L.append(f"| Condition | Params | MACs | Selected (lr*, sigma_0*) [3-Seed Val] | Overall Mean +/- SD | Overall Med (IQR) | Post Mean +/- SD | {long_lbl} Mean +/- SD |")
            L.append("|---|---:|---:|---|---:|---:|---:|---:|")
            for c in d25["conditions"]:
                hp = td["hparams"][c]
                dov = td["desc"][c]["overall"]
                dpo = td["desc"][c]["post"]
                dlg = td["desc"][c][long_k]
                sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
                L.append(
                    f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {sel} | "
                    f"{dov['mean']:.2f} +/- {dov['sd']:.2f} | {dov['median']:.2f} ({dov['iqr']:.2f}) | "
                    f"{dpo['mean']:.2f} +/- {dpo['sd']:.2f} | {dlg['mean']:.2f} +/- {dlg['sd']:.2f} |"
                )
            sub_mets = [("overall", "Overall (Primary)"), (long_k, f"{long_lbl} (Long Lag)")]
        L.append("")
        for mk, mlbl in sub_mets:
            L.append(f"#### Exp 25 {tname} Primary 4-Contrast Family ({mlbl})")
            L.append("")
            L.extend(_paired_table_header(True))
            for k, tr in td["tests"][mk].items():
                L.append(_paired_row(k.replace("__vs__", " vs "), tr, True))
            L.append("")
        exp_m = "overall" if tname != "T3_NoisyStretched_Digits" else "acc_stretched"
        L.append(f"#### Exp 25 {tname} Exploratory 15-Pair All-Pairs Family ({exp_m})")
        L.append("")
        L.extend(_paired_table_header(True))
        for k, tr in audit["exp25_ext"][tname][exp_m].items():
            L.append(_paired_row(k.replace("__vs__", " vs "), tr, True))
        L.append("")

    # ==================== EXP 26 ====================
    L.append("## 2. Experiment 26 (TNN-V): Inference-Time Stochastic Resonance Across 4 Regimes (8K & 24K)")
    L.append("")
    L.append("Nine inference noise levels `sigma_inf in {0.00, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.40, 0.70}` (`10` MC draws each) evaluated on 10 trained checkpoints per `(budget, regime)`.")
    L.append("")
    L.append("| Budget | Regime | Params | MACs | Selected (lr*, sigma_0*) | Series | Acc(0) Mean +/- SD | Peak sigma* | Acc(sigma*) Mean +/- SD | Peak Diff (pt) | 95% CI (pt) | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST (+/-1.0) | SD_s*/SD_0 (p_PM) | W/L/T |")
    L.append("|---|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for btag in ("8K", "24K"):
        for reg in d26["regimes"]:
            rd = d26["results"][btag][reg]
            hp = rd["hparams"]
            raw_ckpt = _load(f"exp26_{btag}_{reg}.json")
            sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(raw_ckpt['val_configs'])})"
            for sk, sv in rd["series"].items():
                pt = sv["peak_test"]
                d0 = sv["desc_by_sigma"][0]
                sig_idx = min(range(len(sv["sigma_grid"])), key=lambda i: abs(sv["sigma_grid"][i] - pt["sigma_inf"]))
                ds = sv["desc_by_sigma"][sig_idx]
                wlt = f"{pt['wins_a']}/{pt['wins_b']}/{pt['ties']}"
                pm_s = f"{pt['sd_ratio']:.3f} ({_fmt_p(pt['p_pm'])})"
                L.append(
                    f"| {btag} | `{reg}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {sel} | `{sk}` | "
                    f"{d0['mean']:.2f} +/- {d0['sd']:.2f} | {pt['sigma_inf']:.2f} | "
                    f"{ds['mean']:.2f} +/- {ds['sd']:.2f} | {pt['mean_diff']:+.2f} | {_fmt_ci(pt['ci95'])} | "
                    f"{_fmt_p(pt['p_t'])} | {_fmt_p(pt['p_wilcoxon'])} | {_fmt_p(pt['p_holm'])} | "
                    f"{pt['cohen_dz']:+.2f} | {_fmt_p(pt['p_tost'])} | {pm_s} | {wlt} |"
                )
    L.append("")
    L.append("### 2.1 Exp 26 Mechanistic Diagnostics (SR2 Threshold Crossings, SR3 Delay Quantization Error, SR4 Density Deficit)")
    L.append("")
    L.append("| Budget | Regime | Diagnostic Summary Across sigma_inf = 0.00 -> 0.10 -> 0.15 -> 0.70 |")
    L.append("|---|---|---|")
    for btag in ("8K", "24K"):
        sr2 = d26["results"][btag]["SR2_Subthreshold_Excitable"]["sr2_diag"]
        sr3 = d26["results"][btag]["SR3_Quantized_4Bit_Delay"]["sr3_diag"]
        sr4 = d26["results"][btag]["SR4_Lesioned_30_50_ThermalDispersion"]["sr4_diag"]
        L.append(
            f"| {btag} | `SR2_Subthreshold_Excitable` | `pct_above_theta` = {sr2['pct_above_theta_mean'][0]:.2f}% (@0) -> {sr2['pct_above_theta_mean'][4]:.2f}% (@0.10) -> {sr2['pct_above_theta_mean'][5]:.2f}% (@0.15) -> {sr2['pct_above_theta_mean'][-1]:.2f}% (@0.70) |"
        )
        L.append(
            f"| {btag} | `SR3_Quantized_4Bit_Delay` | `delta_mae_mc` = {sr3['delta_mae_mc_mean'][0]:.4f} (@0) -> {sr3['delta_mae_mc_mean'][4]:.4f} (@0.10) -> {sr3['delta_mae_mc_mean'][5]:.4f} (@0.15) -> {sr3['delta_mae_mc_mean'][-1]:.4f} (@0.70) |"
        )
        L.append(
            f"| {btag} | `SR4_Lesioned_30_50` | Density-deficit vs 3D-dispersion correlation: L30 `r={sr4['L30']['pearson_r_mean']:.3f}+/-{sr4['L30']['pearson_r_sd']:.3f}`, L50 `r={sr4['L50']['pearson_r_mean']:.3f}+/-{sr4['L50']['pearson_r_sd']:.3f}` |"
        )
    L.append("")
    L.append("### 2.2 Exp 26 SR3 4-Bit Quantized Delay Sweep Across All 9 sigma_inf Levels (Overall)")
    L.append("")
    L.append("| Budget | sigma_inf | Mean +/- SD (%) | Med (IQR) | Diff vs 0.00 (pt) | 95% CI (pt) | p_t | p_Wilcoxon | p_Holm | Cohen d_z | p_TOST (+/-1.0) | W/L/T |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for btag in ("8K", "24K"):
        sv = d26["results"][btag]["SR3_Quantized_4Bit_Delay"]["series"]["overall"]
        for si, sg in enumerate(sv["sigma_grid"]):
            ds = sv["desc_by_sigma"][si]
            sk = f"{sg:.2f}"
            if si == 0:
                L.append(
                    f"| {btag} | {sg:.2f} | {ds['mean']:.2f} +/- {ds['sd']:.2f} | {ds['median']:.2f} ({ds['iqr']:.2f}) | +0.00 | [0.00, 0.00] | 1.0000 | 1.0000 | 1.0000 | +0.00 | 0.0000 | 0/0/10 |"
                )
            else:
                tr = sv["tests_vs_zero"][sk]
                wlt = f"{tr['wins_a']}/{tr['wins_b']}/{tr['ties']}"
                L.append(
                    f"| {btag} | {sg:.2f} | {ds['mean']:.2f} +/- {ds['sd']:.2f} | {ds['median']:.2f} ({ds['iqr']:.2f}) | "
                    f"{tr['mean_diff']:+.2f} | {_fmt_ci(tr['ci95'])} | {_fmt_p(tr['p_t'])} | {_fmt_p(tr['p_wilcoxon'])} | "
                    f"{_fmt_p(tr['p_holm'])} | {tr['cohen_dz']:+.2f} | {_fmt_p(tr['p_tost'])} | {wlt} |"
                )
    L.append("")

    # ==================== EXP 27 ====================
    L.append("## 3. Experiment 27 (TNN-VI): Delay-Phase Wave Interference vs Positive-Softmax & Signed-Content Controls")
    L.append("")
    L.append("- **W5 CUDA Graph parity**: `6/6` `(budget x task)` configurations matched Eager mode with `max_abs_diff = 0.0`.")
    L.append("")
    for btag in ("8K", "24K"):
        L.append(f"### 3.{1 if btag == '8K' else 2} Scale {btag}")
        L.append("")
        for tname in d27["scales"][btag]["tasks"]:
            td = d27["scales"][btag]["tasks"][tname]
            pm = td["primary_metric"]
            L.append(f"#### {btag} {tname} (Primary metric: `{pm}`)")
            L.append("")
            if pm == "overall":
                long_k = "lag7" if "lag7" in td["metrics"] else "lag4"
                long_lbl = "Lag 7" if long_k == "lag7" else "Lag 4"
                L.append(f"| Condition | Params | MACs | Selected (lr*, sigma_0*) [3-Seed Val] | Overall Mean +/- SD | Overall Med (IQR) | Post Mean +/- SD | {long_lbl} Mean +/- SD |")
                L.append("|---|---:|---:|---|---:|---:|---:|---:|")
                for c in d27["conditions"]:
                    hp = td["hparams"][c]
                    dov = td["desc"][c]["overall"]
                    dpo = td["desc"][c]["post"]
                    dlg = td["desc"][c][long_k]
                    sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
                    L.append(
                        f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {sel} | "
                        f"{dov['mean']:.2f} +/- {dov['sd']:.2f} | {dov['median']:.2f} ({dov['iqr']:.2f}) | "
                        f"{dpo['mean']:.2f} +/- {dpo['sd']:.2f} | {dlg['mean']:.2f} +/- {dlg['sd']:.2f} |"
                    )
            else:
                L.append("| Condition | Params | MACs | Selected (lr*, sigma_0*) [3-Seed Val] | Test Acc Mean +/- SD | Test Acc Med (IQR) | Mean Delay | Delay Spread |")
                L.append("|---|---:|---:|---|---:|---:|---:|---:|")
                for c in d27["conditions"]:
                    hp = td["hparams"][c]
                    dac = td["desc"][c]["acc"]
                    dmd = td["desc"][c]["mean_delay"]
                    dds = td["desc"][c]["delay_spread"]
                    sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
                    L.append(
                        f"| `{c}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} | {sel} | "
                        f"{dac['mean']:.2f} +/- {dac['sd']:.2f} | {dac['median']:.2f} ({dac['iqr']:.2f}) | "
                        f"{dmd['mean']:.2f} +/- {dmd['sd']:.2f} | {dds['mean']:.2f} +/- {dds['sd']:.2f} |"
                    )
            L.append("")
            L.append(f"**Primary 5-Contrast Family (`{pm}`)**")
            L.append("")
            L.extend(_paired_table_header(True))
            for k, tr in td["tests"][pm].items():
                L.append(_paired_row(k.replace("__vs__", " vs "), tr, True))
            L.append("")
            L.append(f"**Exploratory 10-Pair All-Pairs Family (`{pm}`)**")
            L.append("")
            L.extend(_paired_table_header(True))
            for k, tr in audit["exp27_ext"][btag][tname][pm].items():
                L.append(_paired_row(k.replace("__vs__", " vs "), tr, True))
            L.append("")

    # ==================== EXP 28 ====================
    L.append("## 4. Experiment 28 (TNN-VI): Spatial Dimensionality Sweep (0D, 1D, 2D, 3D, 6D, Free-NxN)")
    L.append("")
    L.append("- **CUDA Graph parity**: `12/12` `(scale x dimension)` configurations achieved `max_abs_diff = 0.0`.")
    L.append("")
    for btag in ("8K", "24K"):
        sd = d28["scales"][btag]
        L.append(f"### 4.{1 if btag == '8K' else 2} Scale {btag}")
        L.append("")
        L.append("| Dimension | Params (Geom%) | d_h / ro_h | MACs | Selected (lr*, sigma_0*) | Overall Mean +/- SD | Overall Med (IQR) | Lag 9 Mean +/- SD | Gen Gap Mean +/- SD | L30 M1_P1_TD Mean +/- SD | L50 M1_P1_TD Mean +/- SD | L30 Reroute (M1_P1-M1_P0) | L50 Reroute (M1_P1-M1_P0) |")
        L.append("|---|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for c in d28["conditions"]:
            hp = sd["hparams"][c]
            d = sd["desc"][c]
            sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
            L.append(
                f"| `{c}` | {hp['params']:,} ({hp['geom_share_pct']:.2f}%) | {hp['d_h']} / {hp['ro_hidden']} | {_fmt_macs(hp['macs'])} | {sel} | "
                f"{d['overall']['mean']:.2f} +/- {d['overall']['sd']:.2f} | {d['overall']['median']:.2f} ({d['overall']['iqr']:.2f}) | "
                f"{d['lag9']['mean']:.2f} +/- {d['lag9']['sd']:.2f} | {d['gen_gap']['mean']:+.2f} +/- {d['gen_gap']['sd']:.2f} | "
                f"{d['L30_M1_P1_TD_overall']['mean']:.2f} +/- {d['L30_M1_P1_TD_overall']['sd']:.2f} | "
                f"{d['L50_M1_P1_TD_overall']['mean']:.2f} +/- {d['L50_M1_P1_TD_overall']['sd']:.2f} | "
                f"{d['L30_reroute_gain_post_lesion']['mean']:+.2f} +/- {d['L30_reroute_gain_post_lesion']['sd']:.2f} | "
                f"{d['L50_reroute_gain_post_lesion']['mean']:+.2f} +/- {d['L50_reroute_gain_post_lesion']['sd']:.2f} |"
            )
        L.append("")
        for m, mlbl in [
            ("overall", "Intact Overall"),
            ("L30_M1_P1_TD_overall", "30% Destruction Survival (M1_P1_TD)"),
            ("L50_M1_P1_TD_overall", "50% Destruction Survival (M1_P1_TD)"),
            ("L50_reroute_gain_post_lesion", "50% Post-Lesion Rerouting Gain (t >= 4)"),
        ]:
            L.append(f"#### {btag} Primary 5-Contrast vs 3D ({mlbl})")
            L.append("")
            L.extend(_paired_table_header(True))
            for oc in [c for c in d28["conditions"] if c != "D3_3D_Space"]:
                L.append(_paired_row(f"{oc} vs D3_3D_Space", sd["tests_vs_d3"][m][oc], True))
            L.append("")
        L.append(f"#### {btag} Exploratory 15-Pair Family (L50_M1_P1_TD_overall)")
        L.append("")
        L.extend(_paired_table_header(True))
        for k, tr in audit["exp28_ext"][btag]["L50_M1_P1_TD_overall"].items():
            L.append(_paired_row(k.replace("__vs__", " vs "), tr, True))
        L.append("")

    # ==================== EXP 29 ====================
    L.append("## 5. Experiment 29 (TNN-VI): 3-Scale Iso-MAC Showdown (8K, 24K, 64K) Across 8 Architectures")
    L.append("")
    L.append(f"- **Idle-GPU Latency Benchmark**: `{d29['latency']['gpu_name']}`, `batch = {d29['latency']['batch_size']}`, `T = {d29['latency']['T']}`, `24/24` models bit-exact (`max_abs_diff = 0.0`).")
    L.append("")
    for idx_s, stag in enumerate(("s1_8K", "s3_24K", "s4_64K"), start=1):
        sd = d29["scales"][stag]
        L.append(f"### 5.{idx_s} Scale `{stag}` (Target {sd['budget_target']:,} Params)")
        L.append("")
        L.append("| Model | Params | MACs (vs M7) | Eager / Graph ms (Speedup, Max Diff) | Selected (lr*, sigma_0*) | Overall Mean +/- SD (Med IQR) | Shock Mean +/- SD | Lag 9 Mean +/- SD | L30 Mean +/- SD | L50 Mean +/- SD | Gen Gap |")
        L.append("|---|---:|---:|---|---|---:|---:|---:|---:|---:|---:|")
        for m in d29["models"]:
            hp = sd["hparams"][m]
            d = sd["desc"][m]
            lat = hp["latency"]
            lat_s = f"{lat['eager_ms']:.3f} / {lat['cudagraph_ms']:.3f} ({lat['speedup']:.2f}x, {lat['max_abs_diff']:.1e})"
            sel = f"`lr={hp['best_lr']:.0e}, s0={hp['best_sigma0']:.2f}` ({_fmt_val_configs(hp['val_configs'])})"
            L.append(
                f"| `{m}` | {hp['params']:,} | {_fmt_macs(hp['macs'])} ({hp['mac_ratio_vs_m7']:.2f}x) | {lat_s} | {sel} | "
                f"{d['overall']['mean']:.2f} +/- {d['overall']['sd']:.2f} ({d['overall']['median']:.2f}, {d['overall']['iqr']:.2f}) | "
                f"{d['shock']['mean']:.2f} +/- {d['shock']['sd']:.2f} | {d['lag9']['mean']:.2f} +/- {d['lag9']['sd']:.2f} | "
                f"{d['les30']['mean']:.2f} +/- {d['les30']['sd']:.2f} | {d['les50']['mean']:.2f} +/- {d['les50']['sd']:.2f} | "
                f"{d['gen_gap']['mean']:+.2f} |"
            )
        L.append("")
        L.append(f"#### {stag} 3-Factor Same-Checkpoint Lesion Decomposition (L30 & L50) + M8 Rev9-VI Wake Profile")
        L.append("")
        L.append("| Model | L30 Base M0_P0_T0 | +Mask (M1) | +3D Motion (P1) | +Thermal (T1) | L30 Final | L50 Base M0_P0_T0 | +Mask (M1) | +3D Motion (P1) | +Thermal (T1) | L50 Final |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for m in ("M5_Pure_TNN_VI_StochasticWave", "M6_Hybrid_TX_V_Stochastic", "M7_Hybrid_TX_VI_StochasticWave", "M8_Hybrid_Rev9_VI_Predicated"):
            d = sd["desc"][m]
            L.append(
                f"| `{m}` | {d['L30_M0_P0_T0_overall']['mean']:.2f} | {d['L30_gain_mask_overall']['mean']:+.2f} | "
                f"{d['L30_gain_motion_overall']['mean']:+.2f} | {d['L30_gain_thermal_overall']['mean']:+.2f} | {d['les30']['mean']:.2f} | "
                f"{d['L50_M0_P0_T0_overall']['mean']:.2f} | {d['L50_gain_mask_overall']['mean']:+.2f} | "
                f"{d['L50_gain_motion_overall']['mean']:+.2f} | {d['L50_gain_thermal_overall']['mean']:+.2f} | {d['les50']['mean']:.2f} |"
            )
        d8 = sd["desc"]["M8_Hybrid_Rev9_VI_Predicated"]
        L.append("")
        L.append(
            f"- **M8 Rev9-VI Wake & Active-MAC Savings (`{stag}`)**: intact wake = `{d8['wake_intact_mean']['mean']:.3f}` "
            f"(post-t4 = `{d8['wake_intact_post']['mean']:.3f}`), L30 post wake = `{d8['wake_les30_post']['mean']:.3f}` "
            f"(delta = `{d8['wake_les30_post_delta']['mean']:+.3f}`), intact active MACs = `{_fmt_macs(d8['active_macs_intact']['mean'])}` "
            f"(`{d8['mac_saving_pct_intact']['mean']:.1f}%` saved vs dense `{_fmt_macs(d8['dense_macs']['mean'])}`)."
        )
        L.append("")
        for ref, rlbl in [("M7_Hybrid_TX_VI_StochasticWave", "M7_Hybrid_TX_VI"), ("M8_Hybrid_Rev9_VI_Predicated", "M8_Hybrid_Rev9_VI")]:
            for met in ("overall", "shock", "lag9", "les30", "les50"):
                L.append(f"#### {stag} Primary Family: {rlbl} vs Competitors ({met})")
                L.append("")
                L.extend(_paired_table_header(True))
                for comp, tr in sd["paired_families"][ref][met].items():
                    L.append(_paired_row(f"{ref} vs {comp}", tr, True))
                L.append("")
        L.append(f"#### {stag} Direct M8_Hybrid_Rev9_VI vs M7_Hybrid_TX_VI & M5_Pure_TNN_VI vs Competitors (les30)")
        L.append("")
        L.extend(_paired_table_header(True))
        for met in ("overall", "shock", "lag9", "les30", "les50"):
            L.append(_paired_row(f"M8 vs M7 [{met}]", sd["m8_vs_m7"][met], True))
        for comp, tr in audit["exp29_ext"][stag]["m5_vs_all"]["les30"].items():
            L.append(_paired_row(f"M5_Pure_TNN_VI vs {comp} [les30]", tr, True))
        L.append("")
        L.append(f"#### {stag} Exploratory 28-Pair All-Pairs Family (overall & les30)")
        L.append("")
        L.extend(_paired_table_header(True))
        for met in ("overall", "les30"):
            for k, tr in audit["exp29_ext"][stag]["exploratory_28pairs"][met].items():
                L.append(_paired_row(f"[{met}] " + k.replace("__vs__", " vs "), tr, True))
        L.append("")

    # ==================== EXP 30 SYNTHESIS ====================
    L.append("## 6. Experiment 30: Cross-Experiment Audit, Pitman-Morgan Variance Summary, and Synthesis")
    L.append("")
    L.append("### 6.1 Consolidated Primary Hypothesis Scorecard (Exp 25--29)")
    L.append("")
    L.extend(_paired_table_header(True))
    for h in audit["primary_hypotheses"]:
        L.append(_paired_row(h["label"], h["res"], True))
    L.append("")
    L.append("### 6.2 Pitman-Morgan Paired Variance Audit (Stochastic vs Deterministic & Hybrid vs Pure)")
    L.append("")
    L.append("| Comparison (A vs B) | SD_A | SD_B | SD_A / SD_B | r_UV | t_PM | p_PM | p_PM_Holm | Mean Diff (pt) | p_t | W/L/T |")
    L.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    pm_rows: List[Tuple[str, Dict[str, Any]]] = []
    for k, tr in audit["exp25_stoch_det_pm"].items():
        pm_rows.append((f"Exp25 {k}", tr))
    for k, tr in audit["exp27_stoch_det_pm"].items():
        pm_rows.append((f"Exp27 {k}", tr))
    for k, tr in audit["exp29_hybrid_vs_pure_pm"].items():
        if "[overall]" in k or "[les30]" in k:
            pm_rows.append((f"Exp29 {k}", tr))
    for lbl, tr in pm_rows:
        wlt = f"{tr['wins_a']}/{tr['wins_b']}/{tr['ties']}"
        L.append(
            f"| `{lbl}` | {tr['sd_a']:.2f} | {tr['sd_b']:.2f} | {tr['sd_ratio']:.3f} | "
            f"{tr['r_uv']:+.3f} | {tr['t_pm']:+.2f} | {_fmt_p(tr['p_pm'])} | {_fmt_p(tr['p_pm_holm'])} | "
            f"{tr['mean_diff']:+.2f} | {_fmt_p(tr['p_t'])} | {wlt} |"
        )
    L.append("")

    report_text = "\n".join(L) + "\n"

    # Banned-word check
    hits: List[Tuple[str, str]] = []
    for bw in BANNED_WORDS:
        pat = re.compile(r"\b" + re.escape(bw) + r"\b", flags=re.IGNORECASE)
        for m in pat.finditer(report_text):
            hits.append((bw, m.group(0)))
    assert len(hits) == 0, f"Banned promotional words found in REPORT_v5_v6.md: {hits}"

    out_md = PAPERS / "REPORT_v5_v6.md"
    with open(out_md, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Saved {out_md} ({len(L)} lines, 0 banned words)")
    return report_text


def main() -> None:
    d25 = _load("exp25_spatial_langevin_annealing.json")
    d26 = _load("exp26_stochastic_resonance.json")
    d27 = _load("exp27_delay_phase_wave_interference.json")
    d28 = _load("exp28_spatial_dimensionality_sweep.json")
    d29 = _load("exp29_isomac_3scale_showdown.json")

    integrity = audit_integrity(d25, d26, d27, d28, d29)
    print(
        f"[AUDIT PASSED] configs={integrity['total_model_task_scale_configs']}, "
        f"max_param_err={integrity['max_param_err_pct']:.3f}%, "
        f"nan_inf={integrity['nan_inf_count']}, "
        f"cudagraphs={integrity['cudagraph_verified_count']} (max_abs_diff=0.0)"
    )

    audit = consolidate_stats(d25, d26, d27, d28, d29, integrity)
    make_synthesis_figure(audit)
    generate_report(audit)
    print("EXP30 COMPLETE.")


if __name__ == "__main__":
    main()
