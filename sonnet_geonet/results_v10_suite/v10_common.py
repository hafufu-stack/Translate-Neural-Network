"""
Shared utilities for Version 10 Experimental Suite (Part XXI candidate: Experiments 92-96).

Provides:
  - Atomic flush + os.fsync() writers for JSON, JSONL, text, and PyTorch checkpoints.
  - Deterministic seeding and VRAM budget verification (<= 8.0 GB).
  - Statistical summaries (mean/SD/median/min/max, paired Wilcoxon, Mann-Whitney U,
    Spearman correlation, exact binary ROC-AUC).
  - Three-Gate Empirical Sanity assertions aligned with `tnn_toolkit.sanity`.
"""
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

try:
    from scipy.stats import wilcoxon as scipy_wilcoxon, mannwhitneyu as scipy_mwu, spearmanr as scipy_spearman
except Exception:
    scipy_wilcoxon = None
    scipy_mwu = None
    scipy_spearman = None

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
REPO_DIR = SONNET_DIR.parent
FIG_SUITE_DIR = SUITE_DIR / "figures"
FIG_REPO_DIR = REPO_DIR / "figures"


def fsync_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fsync_write_json(path: Path, payload: Any) -> None:
    fsync_write_text(path, json.dumps(payload, indent=2, ensure_ascii=False) + "\n")


def fsync_save_state(path: Path, state: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def fsync_file(path: Path) -> None:
    with open(path, "r+b") as f:
        os.fsync(f.fileno())


def check_vram_under_limit(limit_gb: float = 8.0) -> float:
    if not torch.cuda.is_available():
        return 0.0
    peak_gb = torch.cuda.max_memory_allocated() / (1024.0 ** 3)
    assert peak_gb <= limit_gb, f"Peak VRAM {peak_gb:.3f} GB exceeded {limit_gb:.1f} GB limit!"
    return float(peak_gb)


def cleanup_cuda() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def mean_sd(vals: Sequence[Optional[float]]) -> Dict[str, Any]:
    clean = [float(v) for v in vals if v is not None and not math.isnan(float(v))]
    if not clean:
        return {"n": 0, "mean": float("nan"), "sd": float("nan"), "median": float("nan"), "min": float("nan"), "max": float("nan")}
    arr = np.array(clean, dtype=np.float64)
    return {
        "n": int(len(arr)),
        "mean": round(float(np.mean(arr)), 5),
        "sd": round(float(np.std(arr, ddof=1)) if len(arr) >= 2 else 0.0, 5),
        "median": round(float(np.median(arr)), 5),
        "min": round(float(np.min(arr)), 5),
        "max": round(float(np.max(arr)), 5),
    }


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    aa = np.array([float(x) for x in a], dtype=np.float64)
    bb = np.array([float(x) for x in b], dtype=np.float64)
    assert len(aa) == len(bb), f"Length mismatch: {len(aa)} vs {len(bb)}"
    diff = aa - bb
    n_wins = int(np.sum(diff > 1e-12))
    n_ties = int(np.sum(np.abs(diff) <= 1e-12))
    n_losses = int(np.sum(diff < -1e-12))
    if scipy_wilcoxon is None or len(diff) == 0 or np.allclose(diff, 0.0):
        p = 1.0
    else:
        try:
            p = float(scipy_wilcoxon(diff, alternative="two-sided").pvalue)
        except Exception:
            p = 1.0
    sd_diff = float(np.std(diff, ddof=1)) if len(diff) >= 2 else 0.0
    dz = float(np.mean(diff) / sd_diff) if sd_diff > 1e-12 else 0.0
    return {
        "n": int(len(diff)),
        "delta_mean": round(float(np.mean(diff)), 5),
        "delta_median": round(float(np.median(diff)), 5),
        "cohen_dz": round(dz, 4),
        "n_wins": n_wins,
        "n_ties": n_ties,
        "n_losses": n_losses,
        "p_value": round(p, 6),
    }


def mann_whitney_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, Any]:
    aa = np.array([float(x) for x in a], dtype=np.float64)
    bb = np.array([float(x) for x in b], dtype=np.float64)
    if scipy_mwu is None or len(aa) == 0 or len(bb) == 0:
        p = 1.0
    else:
        try:
            p = float(scipy_mwu(aa, bb, alternative="two-sided").pvalue)
        except Exception:
            p = 1.0
    return {
        "n_a": int(len(aa)),
        "n_b": int(len(bb)),
        "delta_mean": round(float(np.mean(aa) - np.mean(bb)), 5) if len(aa) and len(bb) else float("nan"),
        "p_value": round(p, 6),
    }


def spearman_corr(a: Sequence[float], b: Sequence[float]) -> Tuple[float, float]:
    aa = np.array([float(x) for x in a], dtype=np.float64)
    bb = np.array([float(x) for x in b], dtype=np.float64)
    if scipy_spearman is None or len(aa) < 3 or np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return 0.0, 1.0
    r = scipy_spearman(aa, bb)
    rho = 0.0 if math.isnan(float(r.statistic)) else float(r.statistic)
    pval = 1.0 if math.isnan(float(r.pvalue)) else float(r.pvalue)
    return round(rho, 5), round(pval, 6)


def roc_auc_binary(scores: Sequence[float], labels: Sequence[int]) -> float:
    """Exact rank-based Mann-Whitney ROC-AUC with tie handling (returns NaN if single class)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wins = 0.0
    for pv in pos:
        wins += float(np.sum(pv > neg)) + 0.5 * float(np.sum(pv == neg))
    return round(wins / float(len(pos) * len(neg)), 5)


def assert_no_nonfinite(obj: Any, path: str = "root") -> None:
    if isinstance(obj, float):
        assert math.isfinite(obj), f"Non-finite float at {path}: {obj}"
    elif isinstance(obj, dict):
        for k, v in obj.items():
            # Allow explicit NaN only in documented optional single-class/empty fields
            if k in ("roc_auc", "mean", "sd", "median", "min", "max") and isinstance(v, float) and math.isnan(v):
                continue
            assert_no_nonfinite(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            assert_no_nonfinite(v, f"{path}[{i}]")


# ---------------------------------------------------------------------
# Five-Gate Empirical Sanity Suite (Gates 1-5)
# ---------------------------------------------------------------------

def check_gate1_chance_and_solved(
    accs: Sequence[float],
    chance: float = 0.20,
    min_acc: float = 0.95,
    name: str = "",
) -> Dict[str, Any]:
    arr = [float(a) for a in accs]
    n_solved = int(sum(1 for a in arr if a >= min_acc))
    mean_v = float(np.mean(arr)) if arr else 0.0
    passed = (mean_v > chance + 1e-4)
    return {
        "gate": "Gate1_ChanceAndUnsolvedSeparation",
        "name": name,
        "n": len(arr),
        "mean": round(mean_v, 5),
        "chance": round(float(chance), 5),
        "margin": round(mean_v - float(chance), 5),
        "n_solved": n_solved,
        "solved_fraction": round(n_solved / max(len(arr), 1), 5),
        "passed": bool(passed),
    }


def check_gate2_zero_intervention_identity(
    y_intact: torch.Tensor,
    y_null: torch.Tensor,
    atol: float = 1e-5,
    name: str = "",
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    diff = float((y_intact.detach().float() - y_null.detach().float()).abs().max().item())
    passed = bool(diff <= atol)
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 2 failed ({name}): max_abs_diff={diff:.3e} > atol={atol:.1e}")
    return {
        "gate": "Gate2_ZeroInterventionIdentity",
        "name": name,
        "max_abs_diff": round(diff, 8),
        "atol": float(atol),
        "passed": passed,
    }


def check_gate3_control_solvability(
    control_accs: Sequence[float],
    min_acc: float = 0.95,
    min_solved_frac: float = 0.5,
    name: str = "",
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    arr = [float(a) for a in control_accs]
    n_solved = int(sum(1 for a in arr if a >= min_acc))
    frac = n_solved / max(len(arr), 1)
    passed = bool(frac >= min_solved_frac)
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 3 failed ({name}): solved {n_solved}/{len(arr)} < {min_solved_frac}")
    return {
        "gate": "Gate3_ControlSolvability",
        "name": name,
        "n": len(arr),
        "n_solved": n_solved,
        "solved_fraction": round(frac, 5),
        "min_acc": float(min_acc),
        "passed": passed,
    }


def check_gate4_info_perturbation_symmetry(
    models_spec: Dict[str, Dict[str, Any]],
    require_equal_info: bool = True,
    require_shared_perturbation: bool = True,
    name: str = "",
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """
    Gate 4 (Information & Perturbation Symmetry):
      Verifies that every compared model receives symmetric task-necessary observations
      (e.g., posture/body geometry) and that every perturbation/fault test acts on a
      shared physical state (e.g., node positions x_i or alive mask) rather than an
      asymmetric auxiliary bus present in only one architecture.
    """
    violations: List[str] = []
    if require_equal_info:
        obs_flags = {k: bool(v.get("has_task_observation", False)) for k, v in models_spec.items()}
        if not all(obs_flags.values()):
            violations.append(f"Asymmetric task observation access: {obs_flags}")
    if require_shared_perturbation:
        pert_targets = {k: str(v.get("perturbed_target", "unspecified")) for k, v in models_spec.items()}
        non_shared = {k: t for k, t in pert_targets.items() if t not in ("shared_physical_state", "none")}
        if non_shared:
            violations.append(f"Non-shared / auxiliary-only perturbation target: {non_shared}")
        if len(set(pert_targets.values())) > 1:
            violations.append(f"Mismatched perturbation targets across models: {pert_targets}")
    passed = (len(violations) == 0)
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 4 failed ({name}): {violations}")
    return {
        "gate": "Gate4_InfoAndPerturbationSymmetry",
        "name": name,
        "models_spec": models_spec,
        "violations": violations,
        "passed": passed,
    }


def check_gate5_storage_and_prior_symmetry(
    methods_spec: Dict[str, Dict[str, Any]],
    require_symmetric_cartridge_storage: bool = False,
    require_placed_prior_disclosed: bool = True,
    name: str = "",
    raise_on_fail: bool = True,
) -> Dict[str, Any]:
    """
    Gate 5 (Storage & Structural Prior Symmetry):
      Verifies that:
        1) When continual-learning cartridge storage is tested, every primary compared method
           is evaluated under symmetric per-task storage & Task-ID availability rules, with
           exact FP16 and FP32 bytes/task logged.
        2) Any human-placed structural prior (e.g., specialist lattice coordinates = 12*M bytes)
           is explicitly disclosed as `placed_structural_prior_bytes` separately from trainable params.
    """
    violations: List[str] = []
    if require_symmetric_cartridge_storage:
        primary = {k: v for k, v in methods_spec.items() if not v.get("reference_only", False)}
        store_flags = {k: bool(v.get("allows_per_task_cartridge", False)) for k, v in primary.items()}
        tid_modes = {k: str(v.get("task_id_mode", "unspecified")) for k, v in primary.items()}
        if len(set(store_flags.values())) > 1:
            violations.append(f"Asymmetric per-task cartridge storage among primary models: {store_flags}")
        if len(set(tid_modes.values())) > 1:
            violations.append(f"Asymmetric Task-ID availability among primary models: {tid_modes}")
        for k, v in primary.items():
            if "bytes_per_task_fp16" not in v or "bytes_per_task_fp32" not in v:
                violations.append(f"Missing FP16/FP32 bytes_per_task accounting for {k}")
    if require_placed_prior_disclosed:
        for k, v in methods_spec.items():
            if "placed_structural_prior_bytes" not in v:
                violations.append(f"Missing placed_structural_prior_bytes disclosure for {k}")
    passed = (len(violations) == 0)
    if raise_on_fail and not passed:
        raise AssertionError(f"Gate 5 failed ({name}): {violations}")
    return {
        "gate": "Gate5_StorageAndStructuralPriorSymmetry",
        "name": name,
        "methods_spec": methods_spec,
        "violations": violations,
        "passed": passed,
    }

