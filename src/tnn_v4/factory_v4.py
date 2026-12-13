"""Parameter-matched model factories for Exp 21-23 (two-stage width + head matching, tolerance 1%).

The width search is cached and runs inside torch.random.fork_rng, so the final model initialisation
only depends on the RNG state set by the caller (set_seed before build).
"""
from typing import Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn

from .baselines_v4 import LoopedGRU, LoopedTransformer, TunedResMLP, TunedStaticGRU
from .hybrids_v4 import HybridModel
from .metrics_v4 import count_params
from .models_v4 import CONDITIONS, MyelinatedTNNModel

TNN_N, TNN_DH = 16, 21
AUX_RANGE = list(range(0, 33))
_CACHE: Dict[tuple, tuple] = {}


def _search(make_fn: Callable[[int, int], nn.Module], widths: Sequence[int], aux: Sequence[int], target: int,
            tol: float):
    best = None
    with torch.random.fork_rng(devices=[]):
        for w in widths:
            base = count_params(make_fn(w, aux[0]))
            if base > target * (1 + tol) and best is not None:
                break
            for r in aux:
                n = count_params(make_fn(w, r))
                err = abs(n - target)
                if best is None or err < best[0]:
                    best = (err, w, r, n)
                if n > target * (1 + tol):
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


def build_tnn(cond: str, d_in: int, d_out: int, target: int = 8000, N: int = TNN_N, dh: int = TNN_DH):
    cfg = CONDITIONS[cond]
    mk = lambda ro, _r: MyelinatedTNNModel(d_in, d_out, N, dh, ro_hidden=ro, **cfg)
    return match_cached(("tnn", cond, d_in, d_out, target, N, dh), mk, range(4, 96), [0], target)


def build_gru(d_in: int, d_out: int, target: int = 8000, dropout: float = 0.0):
    mk = lambda h, r: TunedStaticGRU(d_in, d_out, h, dropout_p=dropout, out_hidden=r)
    return match_cached(("gru", d_in, d_out, target, dropout), mk, range(8, 200), AUX_RANGE, target)


def build_looped_gru(d_in: int, d_out: int, target: int, loops: int):
    mk = lambda h, r: LoopedGRU(d_in, d_out, h, loops=loops, out_hidden=r)
    return match_cached(("lgru", d_in, d_out, target, loops), mk, range(8, 200), AUX_RANGE, target)


def build_looped_tf(d_in: int, d_out: int, target: int, loops: int, n_heads: int = 2):
    mk = lambda d, r: LoopedTransformer(d_in, d_out, d, n_heads=n_heads, loops=loops, out_hidden=r)
    return match_cached(("ltf", d_in, d_out, target, loops, n_heads), mk, range(8, 100, 2), AUX_RANGE, target)


def build_resmlp(d_in: int, d_out: int, target: int, seq_len: Optional[int] = None):
    mk = lambda h, r: TunedResMLP(d_in, d_out, h, seq_len=seq_len, out_hidden=r)
    return match_cached(("mlp", d_in, d_out, target, seq_len), mk, range(8, 300), AUX_RANGE, target)


def hybrid_core_cfg(cond: str, tier: int) -> Dict:
    c = dict(CONDITIONS[cond])
    if tier <= 12000:
        c.update(n_elements=8, d_h=10, l_buf=12, ro_hidden=4)
    else:
        c.update(n_elements=12, d_h=18, l_buf=12, ro_hidden=4)
    return c


def build_hybrid(kind: str, d_in: int, d_out: int, target: int, cond: str = "C6_DynamicPos_MyelinatedDelay"):
    if kind == "dual":
        ratio = 0.62 if target <= 12000 else 0.50

        def mk(He, r):
            return HybridModel("dual", d_in, d_out, He, Hs=max(6, int(round(He * ratio))), out_hidden=r)
        return match_cached(("hyb", kind, d_in, d_out, target), mk, range(8, 240), AUX_RANGE, target)
    cfg = hybrid_core_cfg(cond, target)
    mk = lambda He, r: HybridModel(kind, d_in, d_out, He, core_cfg=cfg, out_hidden=r)
    return match_cached(("hyb", kind, cond, d_in, d_out, target), mk, range(8, 240), AUX_RANGE, target)


def sub_share(model: HybridModel) -> float:
    total = count_params(model)
    if model.kind == "dual":
        sub = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("in_s", "gru_s", "u_proj")))
    else:
        sub = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("core", "u_proj", "gate")))
    return sub / total
