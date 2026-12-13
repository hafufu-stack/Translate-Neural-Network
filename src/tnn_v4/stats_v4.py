"""
10-seed statistics utilities for the TNN-IV benchmark suite (Exp 21-24).

Provides: sample statistics (ddof=1), paired t-test, Wilcoxon signed-rank,
Holm-Bonferroni correction, Cohen's d_z, TOST equivalence test and the
learning-rate sweep helper.
"""
import math
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
from scipy import stats

SEEDS_10 = [42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]
LR_GRID = [3e-4, 1e-3, 3e-3, 1e-2, 3e-2]


def describe_10seed(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    q1, med, q3 = np.percentile(a, [25, 50, 75])
    return {
        "n": int(n),
        "mean": float(a.mean()),
        "sd": float(a.std(ddof=1)) if n > 1 else 0.0,
        "median": float(med),
        "iqr": float(q3 - q1),
        "min": float(a.min()),
        "max": float(a.max()),
    }


def paired_test_10seed(a: Sequence[float], b: Sequence[float], tost_margin: float = 1.0) -> Dict[str, float]:
    """Paired comparison of a vs b (a - b). Values are in percentage points."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    df = n - 1
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1)) if n > 1 else 0.0
    if sd_d < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else math.copysign(float("inf"), mean_d)
        p_t = 1.0 if abs(mean_d) < 1e-12 else 0.0
        dz = 0.0 if abs(mean_d) < 1e-12 else math.copysign(float("inf"), mean_d)
        se = 0.0
    else:
        se = sd_d / math.sqrt(n)
        t_stat = mean_d / se
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df))
        dz = mean_d / sd_d
    if np.all(np.abs(d) < 1e-12):
        p_w = 1.0
    else:
        try:
            p_w = float(stats.wilcoxon(d, zero_method="wilcox", alternative="two-sided").pvalue)
        except ValueError:
            p_w = 1.0
    # TOST equivalence test, margin +/- tost_margin
    if se < 1e-12:
        p_tost = 0.0 if abs(mean_d) < tost_margin else 1.0
    else:
        t_lo = (mean_d + tost_margin) / se
        t_hi = (mean_d - tost_margin) / se
        p_lo = float(stats.t.sf(t_lo, df))
        p_hi = float(stats.t.cdf(t_hi, df))
        p_tost = max(p_lo, p_hi)
    wins = int((d > 1e-12).sum())
    losses = int((d < -1e-12).sum())
    ties = int(n - wins - losses)
    ci = None
    if se > 0:
        tcrit = float(stats.t.ppf(0.975, df))
        ci = [mean_d - tcrit * se, mean_d + tcrit * se]
    return {
        "n": int(n),
        "mean_a": float(aa.mean()),
        "mean_b": float(bb.mean()),
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "t_stat": float(t_stat),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
        "cohen_dz": float(dz),
        "p_tost": float(p_tost),
        "equiv_margin": float(tost_margin),
        "wins_a": wins,
        "wins_b": losses,
        "ties": ties,
        "ci95": ci,
    }


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    keys = list(p_values.keys())
    ps = np.array([p_values[k] for k in keys], dtype=np.float64)
    m = len(ps)
    order = np.argsort(ps)
    adj = np.zeros(m)
    running = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * ps[idx]
        running = max(running, val)
        adj[idx] = min(1.0, running)
    return {k: float(adj[i]) for i, k in enumerate(keys)}


def add_holm(comparisons: Dict[str, Dict[str, float]], key: str = "p_t") -> Dict[str, Dict[str, float]]:
    """Attach p_holm to every comparison dict (family = all entries given)."""
    ph = holm_bonferroni({k: v[key] for k, v in comparisons.items()})
    for k in comparisons:
        comparisons[k]["p_holm"] = ph[k]
    return comparisons


def sweep_lr(run_fn: Callable[[float], float], lr_grid: Sequence[float] = LR_GRID) -> Tuple[float, Dict[str, float]]:
    """run_fn(lr) -> validation score (higher is better), trained with sweep seed 0."""
    scores = {}
    best_lr, best = None, -1e9
    for lr in lr_grid:
        s = float(run_fn(lr))
        scores[f"{lr:.0e}"] = s
        if s > best:
            best, best_lr = s, lr
    return float(best_lr), scores
