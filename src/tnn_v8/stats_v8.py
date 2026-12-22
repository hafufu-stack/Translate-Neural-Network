"""
Core statistics, offline network guard, orthogonal/unit-bias initialization,
Cosine+10%-Warmup LR scheduling, atomic resumable checkpointing, and ASCII-safe logging
for TNN-VIII (Part VIII, Experiments 37-41).
"""
import gc
import json
import math
import os
import socket
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
from scipy import stats

REPO_ROOT: Path = Path(__file__).resolve().parents[2]
RESULTS_DIR: Path = REPO_ROOT / "results"
FIGURES_DIR: Path = REPO_ROOT / "figures"
CACHE_DIR: Path = REPO_ROOT / "data" / "v5_cache"
DEFAULT_V5_LOG: Path = RESULTS_DIR / "v5_offline_workflow.log"

VAL_SEEDS_1: List[int] = [101]
VAL_SEEDS_3: List[int] = [101, 202, 303]
SEEDS_5: List[int] = [42, 137, 256, 512, 777]
SEEDS_8: List[int] = [42, 137, 256, 512, 777, 1024, 1337, 2026]
SEEDS_10: List[int] = [42, 137, 256, 512, 777, 1024, 1337, 2026, 4096, 8192]

_OFFLINE_GUARD_ENABLED: bool = False
_ORIG_SOCKET_CONNECT = None
_ORIG_CREATE_CONNECTION = None


def enable_offline_guard() -> None:
    """
    Enforces strict offline execution by setting HF/datasets offline env vars AND
    monkey-patching socket.socket.connect / socket.create_connection to forbid all
    outbound network calls.
    """
    global _OFFLINE_GUARD_ENABLED, _ORIG_SOCKET_CONNECT, _ORIG_CREATE_CONNECTION
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TNN_V5_ASSERT_OFFLINE"] = "1"

    if _OFFLINE_GUARD_ENABLED:
        return

    _ORIG_SOCKET_CONNECT = socket.socket.connect
    _ORIG_CREATE_CONNECTION = socket.create_connection

    def _blocked_connect(self, address):
        raise RuntimeError(f"OFFLINE_GUARD: socket.connect({address!r}) forbidden in offline mode")

    def _blocked_create_connection(address, *args, **kwargs):
        raise RuntimeError(f"OFFLINE_GUARD: socket.create_connection({address!r}) forbidden in offline mode")

    socket.socket.connect = _blocked_connect  # type: ignore[assignment]
    socket.create_connection = _blocked_create_connection  # type: ignore[assignment]
    _OFFLINE_GUARD_ENABLED = True


def is_offline_guard_active() -> bool:
    return _OFFLINE_GUARD_ENABLED or (os.environ.get("TNN_V5_ASSERT_OFFLINE", "0") == "1")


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


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def assert_param_budget(
    model: nn.Module,
    target: int,
    tol_pct: float = 1.0,
    name: str = "",
) -> Tuple[int, float]:
    n = count_params(model)
    err_pct = abs(n - target) / float(target) * 100.0
    if err_pct > tol_pct:
        raise ValueError(
            f"Param budget mismatch for {name}: got {n}, target {target} (err={err_pct:.3f}% > {tol_pct}%)"
        )
    return n, err_pct


def orthogonal_unit_init(module: nn.Module) -> None:
    """
    Applies orthogonal initialization to 2D+ weight matrices (with gentle gain for
    residual projections), unit initialization to normalization scales, and positive
    unit-bias initialization to forget/gate biases where applicable to eliminate
    early-epoch unconverged seeds.
    """
    for m in module.modules():
        if isinstance(m, nn.Linear):
            if m.weight.dim() >= 2 and min(m.weight.shape) >= 2:
                nn.init.orthogonal_(m.weight, gain=1.0)
            else:
                nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv1d):
            nn.init.orthogonal_(m.weight, gain=1.0)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, (nn.GRU, nn.GRUCell)):
            for pname, p in m.named_parameters():
                if "weight_ih" in pname:
                    nn.init.xavier_uniform_(p)
                elif "weight_hh" in pname:
                    nn.init.orthogonal_(p)
                elif "bias" in pname:
                    nn.init.zeros_(p)
                    # Mild unit-gate bias on update gate z (middle third of GRU gates)
                    n3 = p.numel() // 3
                    if n3 > 0:
                        with torch.no_grad():
                            p[n3 : 2 * n3].fill_(0.5)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, (nn.LayerNorm, nn.GroupNorm)):
            if m.weight is not None:
                nn.init.ones_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)


def make_cosine_warmup_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_frac: float = 0.10,
    min_lr_ratio: float = 0.05,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Cosine annealing schedule with linear 10% warmup."""
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * float(warmup_frac))))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        progress = min(1.0, max(0.0, progress))
        cos_val = 0.5 * (1.0 + math.cos(math.pi * progress))
        return float(min_lr_ratio + (1.0 - min_lr_ratio) * cos_val)

    return torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)


def atomic_write_json(path: Path, data: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    tmp.replace(path)


class MarathonLogger:
    """Pure-ASCII timestamped logger flushing on every write (safe for Windows cp932)."""

    def __init__(self, log_path: Optional[Path] = None):
        self.log_path = Path(log_path) if log_path is not None else DEFAULT_V5_LOG
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def log(self, msg: str, to_stdout: bool = False) -> None:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = _ascii_safe(f"[{ts}] {msg}")
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line + "\n")
            f.flush()
        if to_stdout:
            print(line, flush=True)


def describe_series(vals: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals, dtype=np.float64)
    n = len(a)
    q1, med, q3 = np.percentile(a, [25, 50, 75]) if n > 0 else (0.0, 0.0, 0.0)
    return {
        "n": int(n),
        "mean": float(a.mean()) if n > 0 else 0.0,
        "sd": float(a.std(ddof=1)) if n > 1 else 0.0,
        "median": float(med),
        "iqr": float(q3 - q1),
        "min": float(a.min()) if n > 0 else 0.0,
        "max": float(a.max()) if n > 0 else 0.0,
    }


def pitman_morgan_variance_test(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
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
        r_uv, t_pm, p_pm = 0.0, 0.0, 1.0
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


def paired_test_v8(a: Sequence[float], b: Sequence[float], tost_margin: float = 1.0) -> Dict[str, Any]:
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    d = aa - bb
    n = len(d)
    df = max(1, n - 1)
    desc_a = describe_series(aa)
    desc_b = describe_series(bb)
    mean_d = float(d.mean())
    sd_d = float(d.std(ddof=1)) if n > 1 else 0.0

    if sd_d < 1e-12:
        t_stat = 0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d)
        p_t = 1.0 if abs(mean_d) < 1e-12 else 0.0
        dz = 0.0 if abs(mean_d) < 1e-12 else math.copysign(1e6, mean_d)
        se = 0.0
    else:
        se = sd_d / math.sqrt(n)
        t_stat = mean_d / se
        p_t = float(2.0 * stats.t.sf(abs(t_stat), df))
        dz = mean_d / sd_d

    if np.all(np.abs(d) < 1e-12) or n < 2:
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
        p_tost = max(float(stats.t.sf(t_lo, df)), float(stats.t.cdf(t_hi, df)))

    wins_a = int((d > 1e-12).sum())
    wins_b = int((d < -1e-12).sum())
    ties = int(n - wins_a - wins_b)

    ci95 = None
    if se > 0.0 and n > 1:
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


def load_or_init_checkpoint(path: Path, meta: Dict[str, Any]) -> Dict[str, Any]:
    path = Path(path)
    if path.exists():
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data.get("meta", {}).get("protocol_tag") == meta.get("protocol_tag"):
                return data
        except Exception:
            pass
    return {"meta": dict(meta), "val_selection": None, "seeds": {}, "summary": None}


def run_resumable_seeds(
    ckpt_path: Path,
    meta: Dict[str, Any],
    seeds: Sequence[int],
    run_one_seed_fn: Callable[[int, Dict[str, Any]], Dict[str, Any]],
    val_select_fn: Optional[Callable[[], Dict[str, Any]]] = None,
    logger: Optional[MarathonLogger] = None,
    label: str = "",
) -> Dict[str, Any]:
    """
    Runs validation selection once (if not cached) and executes missing test seeds
    with immediate atomic JSON persistence after every single seed.
    """
    log = logger if logger is not None else MarathonLogger()
    ckpt = load_or_init_checkpoint(ckpt_path, meta)

    if ckpt.get("val_selection") is None and val_select_fn is not None:
        t0 = time.time()
        ckpt["val_selection"] = val_select_fn()
        atomic_write_json(ckpt_path, ckpt)
        log.log(f"[val-done] {label} dur={time.time()-t0:.1f}s sel={ckpt['val_selection'].get('selected')}", to_stdout=True)

    val_info = ckpt.get("val_selection") or {}
    for s in seeds:
        sk = str(int(s))
        if sk in ckpt["seeds"]:
            continue
        t0 = time.time()
        res = run_one_seed_fn(int(s), val_info)
        res["wall_sec"] = round(time.time() - t0, 2)
        ckpt["seeds"][sk] = res
        atomic_write_json(ckpt_path, ckpt)
        free_cuda()
        log.log(f"[seed-done] {label} seed={s} ({len(ckpt['seeds'])}/{len(seeds)}) dur={res['wall_sec']:.1f}s", to_stdout=True)

    return ckpt

