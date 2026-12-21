"""
TNN-VII & TNN-LLM unified statistical suite, 3-seed inner validation selector,
TOST (accuracy & BPB), Pitman-Morgan variance test, quiet marathon logger,
and atomic resumable per-seed JSON checkpointing.
"""
import gc
import json
import math
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import torch
from scipy import stats

VAL_SEEDS: List[int] = [101, 202, 303]
SEEDS_10: List[int] = [42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]
LR_GRID: List[float] = [1e-3, 3e-3, 1e-2, 3e-2]
SIGMA0_GRID: List[float] = [0.15, 0.35, 0.70]
DEFAULT_EPOCHS: int = 60
DEFAULT_WD: float = 1e-4
DEFAULT_CLIP: float = 1.0
DEFAULT_VAL_EVERY: int = 10

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_MARATHON_LOG: Path = REPO_ROOT / "results" / "v7_llm_marathon.log"


def _ascii_safe(msg: str) -> str:
    return msg.encode("ascii", errors="replace").decode("ascii")


def free_cuda() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def set_seed(seed: int) -> None:
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


class MarathonLogger:
    """Writes timestamped pure-ASCII lines to a log file and optional stdout."""

    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_MARATHON_LOG
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str, to_stdout: bool = False) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = _ascii_safe(f"[{ts}] {msg}")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
        if to_stdout:
            print(line, flush=True)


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


def pitman_morgan_variance_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """
    Pitman-Morgan test for equality of variances on paired samples (a, b).
    Let U = a + b, V = a - b; computes Pearson r_UV, t_PM, and two-sided p_PM (df = n - 2).
    """
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    n = len(aa)
    sd_a = float(aa.std(ddof=1)) if n > 1 else 0.0
    sd_b = float(bb.std(ddof=1)) if n > 1 else 0.0
    sd_ratio = float(sd_a / max(1e-12, sd_b))
    u = aa + bb
    v = aa - bb
    var_u = float(u.var(ddof=1)) if n > 1 else 0.0
    var_v = float(v.var(ddof=1)) if n > 1 else 0.0
    if n <= 2 or var_u < 1e-15 or var_v < 1e-15:
        r_uv = 0.0
        t_pm = 0.0
        p_pm = 1.0
    else:
        cov_uv = float(((u - u.mean()) * (v - v.mean())).sum() / (n - 1))
        r_uv = max(-1.0, min(1.0, cov_uv / math.sqrt(var_u * var_v)))
        denom = max(1e-15, 1.0 - r_uv * r_uv)
        t_pm = r_uv * math.sqrt((n - 2) / denom)
        p_pm = float(2.0 * stats.t.sf(abs(t_pm), n - 2))
    return {
        "sd_a": sd_a,
        "sd_b": sd_b,
        "sd_ratio": sd_ratio,
        "r_uv": float(r_uv),
        "t_pm": float(t_pm),
        "p_pm": p_pm,
    }


def paired_test_v7(a: Sequence[float], b: Sequence[float], tost_margin: float = 1.0) -> Dict[str, Any]:
    """
    Complete paired statistical suite (mean, sd, median, IQR, paired t, Wilcoxon,
    Cohen's d_z, TOST equivalence, Pitman-Morgan variance equality, win/tie/loss counts).
    Use tost_margin=1.0 for accuracy (%) and tost_margin=0.02 for BPB/loss.
    """
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    df = max(1, n - 1)
    desc_a = describe_10seed(aa)
    desc_b = describe_10seed(bb)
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

    if se < 1e-12:
        p_tost = 0.0 if abs(mean_d) < tost_margin else 1.0
    else:
        t_lo = (mean_d + tost_margin) / se
        t_hi = (mean_d - tost_margin) / se
        p_lo = float(stats.t.sf(t_lo, df))
        p_hi = float(stats.t.cdf(t_hi, df))
        p_tost = max(p_lo, p_hi)

    wins_a = int((d > 1e-12).sum())
    wins_b = int((d < -1e-12).sum())
    ties = int(n - wins_a - wins_b)

    ci95 = None
    if se > 0.0:
        tcrit = float(stats.t.ppf(0.975, df))
        ci95 = [mean_d - tcrit * se, mean_d + tcrit * se]

    pm = pitman_morgan_variance_test(aa, bb)
    return {
        "n": int(n),
        "mean_a": desc_a["mean"],
        "sd_a": desc_a["sd"],
        "median_a": desc_a["median"],
        "iqr_a": desc_a["iqr"],
        "mean_b": desc_b["mean"],
        "sd_b": desc_b["sd"],
        "median_b": desc_b["median"],
        "iqr_b": desc_b["iqr"],
        "mean_diff": mean_d,
        "sd_diff": sd_d,
        "ci95": ci95,
        "t_stat": float(t_stat),
        "p_t": float(p_t),
        "p_wilcoxon": float(p_w),
        "cohen_dz": float(dz),
        "p_tost": float(p_tost),
        "equiv_margin": float(tost_margin),
        "wins_a": wins_a,
        "wins_b": wins_b,
        "ties": ties,
        "sd_ratio": pm["sd_ratio"],
        "r_uv": pm["r_uv"],
        "t_pm": pm["t_pm"],
        "p_pm": pm["p_pm"],
    }


def holm_bonferroni(p_values: Dict[str, float]) -> Dict[str, float]:
    keys = list(p_values.keys())
    if not keys:
        return {}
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


def add_holm(
    comparisons: Dict[str, Dict[str, Any]],
    key: str = "p_t",
    out_key: str = "p_holm",
) -> Dict[str, Dict[str, Any]]:
    ph = holm_bonferroni({k: v[key] for k, v in comparisons.items()})
    for k in comparisons:
        comparisons[k][out_key] = ph[k]
    return comparisons


def _cfg_key(lr: float, sigma_0: float, has_sigma: bool) -> str:
    if not has_sigma:
        return f"lr={lr:.0e}"
    return f"lr={lr:.0e}_sigma0={sigma_0:.2f}"


def _eval_3seed_config(
    run_fn: Callable[[float, float, int], float],
    lr: float,
    sigma_0: float,
    val_seeds: Sequence[int],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    scores = []
    for vs in val_seeds:
        s = float(run_fn(lr, sigma_0, int(vs)))
        scores.append(s)
        free_cuda()

    arr = np.asarray(scores, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        val_mean = float("-1e9" if higher_is_better else "1e9")
        val_sd = float("1e9")
        obj = float("-1e9" if higher_is_better else "1e9")
        clean_scores = [None if not math.isfinite(x) else float(x) for x in scores]
    else:
        val_mean = float(arr.mean())
        val_sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        obj = float(val_mean - 0.25 * val_sd) if higher_is_better else float(val_mean + 0.25 * val_sd)
        clean_scores = [float(x) for x in scores]

    return {
        "lr": float(lr),
        "sigma_0": float(sigma_0),
        "higher_is_better": bool(higher_is_better),
        "val_seeds": [int(v) for v in val_seeds],
        "val_scores": clean_scores,
        "val_mean": val_mean,
        "val_sd": val_sd,
        "obj": obj,
    }


def _is_better_obj(cand: Dict[str, Any], cur: Optional[Dict[str, Any]], higher_is_better: bool) -> bool:
    if cur is None:
        return True
    if higher_is_better:
        return cand["obj"] > cur["obj"]
    return cand["obj"] < cur["obj"]


def select_hparams_3seed(
    run_fn: Callable[[float, float, int], float],
    has_sigma: bool = False,
    lr_grid: Sequence[float] = LR_GRID,
    sigma0_grid: Sequence[float] = SIGMA0_GRID,
    val_seeds: Sequence[int] = VAL_SEEDS,
    default_sigma0: float = 0.35,
    higher_is_better: bool = True,
    cached_configs: Optional[Dict[str, Dict[str, Any]]] = None,
    on_config_done: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    logger: Optional[MarathonLogger] = None,
    tag: str = "",
) -> Dict[str, Any]:
    """
    3-seed inner validation selector:
      - higher_is_better=True  (accuracy): maximizes val_mean - 0.25 * val_sd
      - higher_is_better=False (BPB/loss): minimizes val_mean + 0.25 * val_sd
    """
    configs: Dict[str, Dict[str, Any]] = dict(cached_configs) if cached_configs else {}
    sigma_stage1 = float(default_sigma0) if has_sigma else 0.0

    best_lr_cfg = None
    for lr in lr_grid:
        k = _cfg_key(float(lr), sigma_stage1, has_sigma)
        if k not in configs:
            rec = _eval_3seed_config(run_fn, float(lr), sigma_stage1, val_seeds, higher_is_better=higher_is_better)
            configs[k] = rec
            if on_config_done is not None:
                on_config_done(k, rec)
            if logger is not None:
                logger.log(
                    f"[val {tag}] {k}: mean={rec['val_mean']:.4f} sd={rec['val_sd']:.4f} obj={rec['obj']:.4f}"
                )
        rec = configs[k]
        if _is_better_obj(rec, best_lr_cfg, higher_is_better):
            best_lr_cfg = rec

    best_lr = float(best_lr_cfg["lr"])
    best_cfg = best_lr_cfg

    if has_sigma:
        for s0 in sigma0_grid:
            k = _cfg_key(best_lr, float(s0), True)
            if k not in configs:
                rec = _eval_3seed_config(run_fn, best_lr, float(s0), val_seeds, higher_is_better=higher_is_better)
                configs[k] = rec
                if on_config_done is not None:
                    on_config_done(k, rec)
                if logger is not None:
                    logger.log(
                        f"[val {tag}] {k}: mean={rec['val_mean']:.4f} sd={rec['val_sd']:.4f} obj={rec['obj']:.4f}"
                    )
            rec = configs[k]
            if _is_better_obj(rec, best_cfg, higher_is_better):
                best_cfg = rec

    return {
        "best_lr": float(best_cfg["lr"]),
        "best_sigma0": float(best_cfg["sigma_0"]),
        "best_obj": float(best_cfg["obj"]),
        "configs": configs,
    }


def run_condition_resumable(
    ckpt_path: Path,
    val_fn: Callable[[float, float, int], float],
    test_fn: Callable[[float, float, int], Dict[str, Any]],
    has_sigma: bool = False,
    cond_name: str = "",
    meta: Optional[Dict[str, Any]] = None,
    val_seeds: Sequence[int] = VAL_SEEDS,
    test_seeds: Sequence[int] = SEEDS_10,
    lr_grid: Sequence[float] = LR_GRID,
    sigma0_grid: Sequence[float] = SIGMA0_GRID,
    default_sigma0: float = 0.35,
    higher_is_better: bool = True,
    logger: Optional[MarathonLogger] = None,
    summary_metric: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Resumable per-condition runner.
    Saves JSON atomically after EVERY validation config and EVERY test seed.
    """
    ckpt_path = Path(ckpt_path)
    if ckpt_path.exists():
        with open(ckpt_path, "r", encoding="utf-8") as f:
            state = json.load(f)
    else:
        state = {
            "cond": cond_name,
            "has_sigma": bool(has_sigma),
            "higher_is_better": bool(higher_is_better),
            "meta": meta or {},
            "val_configs": {},
            "best_lr": None,
            "best_sigma0": None,
            "best_obj": None,
            "seeds": [],
            "completed": False,
        }

    if state.get("completed") and len(state.get("seeds", [])) >= len(test_seeds):
        if logger is not None:
            logger.log(f"[skip] {cond_name} ({ckpt_path.name})", to_stdout=True)
        return state

    if meta:
        state.setdefault("meta", {}).update(meta)

    def _on_cfg(k: str, rec: Dict[str, Any]) -> None:
        state["val_configs"][k] = rec
        atomic_write_json(ckpt_path, state)

    t0 = time.time()
    sel = select_hparams_3seed(
        run_fn=val_fn,
        has_sigma=has_sigma,
        lr_grid=lr_grid,
        sigma0_grid=sigma0_grid,
        val_seeds=val_seeds,
        default_sigma0=default_sigma0,
        higher_is_better=higher_is_better,
        cached_configs=state.get("val_configs", {}),
        on_config_done=_on_cfg,
        logger=logger,
        tag=cond_name,
    )
    state["val_configs"] = sel["configs"]
    state["best_lr"] = sel["best_lr"]
    state["best_sigma0"] = sel["best_sigma0"]
    state["best_obj"] = sel["best_obj"]
    atomic_write_json(ckpt_path, state)

    best_lr = float(state["best_lr"])
    best_s0 = float(state["best_sigma0"])
    done_seeds = {int(r["seed"]) for r in state.get("seeds", [])}

    for seed in test_seeds:
        if int(seed) in done_seeds:
            continue
        rec = test_fn(best_lr, best_s0, int(seed))
        rec["seed"] = int(seed)
        rec["lr"] = best_lr
        rec["sigma_0"] = best_s0
        state["seeds"].append(rec)
        done_seeds.add(int(seed))
        atomic_write_json(ckpt_path, state)
        free_cuda()
        if logger is not None:
            mval = rec.get(summary_metric, "") if summary_metric else ""
            mstr = f" {summary_metric}={mval:.4f}" if isinstance(mval, (int, float)) else ""
            logger.log(f"[test {cond_name}] seed={seed}{mstr} val={rec.get('val', 0.0):.4f}")

    state["completed"] = True
    state["elapsed_sec"] = round(time.time() - t0, 2)
    atomic_write_json(ckpt_path, state)

    if logger is not None:
        msg = f"[done] {cond_name}: lr*={best_lr:.0e} s0*={best_s0:.2f}"
        if summary_metric and state["seeds"] and summary_metric in state["seeds"][0]:
            vals = [float(r[summary_metric]) for r in state["seeds"]]
            d = describe_10seed(vals)
            msg += f" {summary_metric}={d['mean']:.4f}+/-{d['sd']:.4f}"
        logger.log(msg, to_stdout=True)
    return state
