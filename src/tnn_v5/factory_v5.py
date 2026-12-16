"""Parameter-matched model factories for TNN-V (Exp 25-26, tolerance +/- 1.0%)."""
from typing import Callable, Dict, Sequence

import torch
import torch.nn as nn

from .stochastic_core import CONDITIONS_V5, StochasticTNNModel

_CACHE: Dict[tuple, tuple] = {}


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def _search(make_fn: Callable[[int, int], nn.Module], widths: Sequence[int], aux: Sequence[int], target: int, tol: float):
    best = None
    with torch.random.fork_rng(devices=[]):
        for w in widths:
            base = count_params(make_fn(w, aux[0]))
            if base > target * (1.0 + tol) and best is not None:
                break
            if len(aux) > 1 and count_params(make_fn(w, aux[-1])) < target * (1.0 - tol):
                continue
            for r in aux:
                n = count_params(make_fn(w, r))
                err = abs(n - target)
                if best is None or err < best[0]:
                    best = (err, w, r, n)
                if n > target * (1.0 + tol):
                    break
            if best is not None and best[0] <= 0.002 * target:
                break
    _, w, r, n = best
    assert abs(n - target) / target <= tol, f"cannot match budget {target}: got {n}"
    return w, r


def match_cached(key: tuple, make_fn: Callable[[int, int], nn.Module], widths, aux, target: int, tol: float = 0.01):
    if key not in _CACHE:
        _CACHE[key] = _search(make_fn, widths, aux, target, tol)
    w, r = _CACHE[key]
    return make_fn(w, r)


def build_tnn_v5(
    cond: str,
    d_in: int,
    d_out: int,
    target: int = 8000,
    l_buf: int = 12,
    sigma_0: float = None,
    excitable_gate: bool = False,
) -> StochasticTNNModel:
    cfg = dict(CONDITIONS_V5[cond])
    if sigma_0 is not None:
        cfg["sigma_0"] = float(sigma_0)
    if target <= 12000:
        N, dh, d_r = 16, 21, 6
    elif target <= 36000:
        N, dh, d_r = 20, 38, 8
    else:
        N, dh, d_r = 28, 62, 10

    def mk(ro: int, _r: int) -> StochasticTNNModel:
        return StochasticTNNModel(
            d_in=d_in,
            d_out=d_out,
            n_elements=N,
            d_h=dh,
            l_buf=l_buf,
            ro_hidden=ro,
            d_r=d_r,
            excitable_gate=excitable_gate,
            **cfg,
        )

    return match_cached(
        ("tnn_v5", cond, d_in, d_out, target, l_buf, excitable_gate),
        mk,
        range(4, 160),
        [0],
        target,
    )
