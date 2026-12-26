"""Part XIV (TNN-XIV): Modular Rev-9 Road-Manifold Hybrids, Zero-Shot Transplantation,
GPT-2 124M BFP16-TMR vs. ECC, and Frozen-Weight Coordinate Drift Adaptation (Experiments 61-65)."""
from typing import Any, Callable, Dict, Sequence

import numpy as np


def select_best_lr_inner(
    lrs: Sequence[float],
    val_seeds: Sequence[int],
    eval_fn: Callable[[float, int], float],
    higher_is_better: bool = True,
) -> Dict[str, Any]:
    """Independent inner-validation LR selector maximizing `mean - 0.25 * sd` (robust stability score)."""
    scores: Dict[str, Dict[str, float]] = {}
    best_lr = float(lrs[0])
    best_obj = -1e18
    for lr in lrs:
        vals = [float(eval_fn(float(lr), int(vs))) for vs in val_seeds]
        arr = np.asarray(vals, dtype=np.float64)
        mu = float(arr.mean())
        sd = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
        obj = (mu - 0.25 * sd) if higher_is_better else -(mu + 0.25 * sd)
        scores[f"{lr:.1e}"] = {"mean": round(mu, 4), "sd": round(sd, 4), "obj": round(obj, 4)}
        if obj > best_obj:
            best_obj = obj
            best_lr = float(lr)
    return {"selected": f"lr={best_lr:.1e}", "selected_lr": best_lr, "grid": scores}
