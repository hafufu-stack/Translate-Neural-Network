"""
Parameter-matched & Iso-MAC model factories for TNN-VI (Exp 27, Exp 28, Exp 29).
Every model matches target budget (8K / 24K / 64K) within +/- 1.0%, and M3/M4
are calibrated to 1.00x..1.25x the analytical MACs of M7_Hybrid_TX_VI_StochasticWave.
"""
from typing import Callable, Dict, Sequence

import torch
import torch.nn as nn

from .hybrids_v6 import (
    HybridV6Model,
    M6_Hybrid_TX_V_Stochastic,
    M7_Hybrid_TX_VI_StochasticWave,
    M8_Hybrid_Rev9_VI_Predicated,
)
from .isomac_baselines import (
    M1_Pure_Static_GRU,
    M2_MultiTap_Delay_GRU_Ctrl,
    M3_IsoMAC_Dilated_TCN,
    M4_IsoMAC_Causal_Transformer,
)
from .metrics_v6 import count_params, model_macs
from .wave_core import CONDITIONS_V6, DIM_MODES_V6, WaveTNNModel

AUX_RANGE = list(range(0, 48))
_CACHE: Dict[tuple, tuple] = {}

EXP29_MODELS = (
    "M1_Pure_Static_GRU",
    "M2_MultiTap_Delay_GRU_Ctrl",
    "M3_IsoMAC_Dilated_TCN",
    "M4_IsoMAC_Causal_Transformer",
    "M5_Pure_TNN_VI_StochasticWave",
    "M6_Hybrid_TX_V_Stochastic",
    "M7_Hybrid_TX_VI_StochasticWave",
    "M8_Hybrid_Rev9_VI_Predicated",
)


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


def _pure_tnn_dims(target: int):
    if target <= 12000:
        return 16, 21, 6
    if target <= 36000:
        return 20, 38, 8
    return 28, 62, 10


def _hybrid_core_cfg(target: int, l_buf: int = 12, wave: bool = True, sigma_0: float = 0.35) -> Dict:
    if target <= 12000:
        N, dh, dr = 8, 10, 6
    elif target <= 36000:
        N, dh, dr = 12, 18, 6
    else:
        N, dh, dr = 16, 28, 8
    if wave:
        return dict(
            n_elements=N, d_h=dh, l_buf=l_buf, d_r=dr,
            pos_mode="dynamic", spatial_dim=3, wave_mode=True, signed_content=False, sigma_0=sigma_0,
        )
    return dict(
        n_elements=N, d_h=dh, l_buf=l_buf, d_r=dr,
        pos_mode="dynamic", stoch_mode="spatial", sigma_0=sigma_0,
    )


def build_tnn_v6(
    cond_or_dim: str,
    d_in: int,
    d_out: int,
    target: int = 8000,
    l_buf: int = 12,
    sigma_0: float = None,
) -> WaveTNNModel:
    if cond_or_dim in CONDITIONS_V6:
        cfg = dict(CONDITIONS_V6[cond_or_dim])
    elif cond_or_dim in DIM_MODES_V6:
        cfg = dict(DIM_MODES_V6[cond_or_dim])
    else:
        raise ValueError(f"Unknown v6 condition/dim mode: {cond_or_dim}")
    if sigma_0 is not None:
        cfg["sigma_0"] = float(sigma_0)
    N, dh, dr = _pure_tnn_dims(target)

    def mk(ro: int, _r: int) -> WaveTNNModel:
        return WaveTNNModel(d_in=d_in, d_out=d_out, n_elements=N, d_h=dh, l_buf=l_buf, ro_hidden=ro, d_r=dr, **cfg)

    return match_cached(("tnn_v6", cond_or_dim, d_in, d_out, target, l_buf), mk, range(2, 180), [0], target)


def build_exp29_model(
    model_name: str,
    d_in: int = 16,
    d_out: int = 4,
    target: int = 8000,
    T: int = 20,
    l_buf: int = 12,
    sigma_0: float = 0.35,
    per_step_readout: bool = True,
) -> nn.Module:
    assert model_name in EXP29_MODELS, f"Unknown Exp29 model: {model_name}"

    if model_name == "M1_Pure_Static_GRU":
        mk = lambda h, r: M1_Pure_Static_GRU(d_in, d_out, hidden=h, out_hidden=r)
        return match_cached(("m1", d_in, d_out, target), mk, range(12, 320), AUX_RANGE, target)

    if model_name == "M2_MultiTap_Delay_GRU_Ctrl":
        mk = lambda h, r: M2_MultiTap_Delay_GRU_Ctrl(d_in, d_out, hidden=h, l_buf=l_buf, out_hidden=r)
        return match_cached(("m2", d_in, d_out, target, l_buf), mk, range(10, 260), AUX_RANGE, target)

    if model_name == "M5_Pure_TNN_VI_StochasticWave":
        return build_tnn_v6("W5_DelayPhaseWave_Dynamic3D_Stoch", d_in, d_out, target=target, l_buf=l_buf, sigma_0=sigma_0)

    if model_name == "M6_Hybrid_TX_V_Stochastic":
        cfg = _hybrid_core_cfg(target, l_buf=l_buf, wave=False, sigma_0=sigma_0)
        mk = lambda he, r: M6_Hybrid_TX_V_Stochastic(d_in, d_out, He=he, core_cfg=cfg, out_hidden=r)
        return match_cached(("m6", d_in, d_out, target, l_buf), mk, range(10, 320), AUX_RANGE, target)

    if model_name == "M7_Hybrid_TX_VI_StochasticWave":
        cfg = _hybrid_core_cfg(target, l_buf=l_buf, wave=True, sigma_0=sigma_0)
        mk = lambda he, r: M7_Hybrid_TX_VI_StochasticWave(d_in, d_out, He=he, core_cfg=cfg, out_hidden=r)
        return match_cached(("m7", d_in, d_out, target, l_buf), mk, range(10, 320), AUX_RANGE, target)

    if model_name == "M8_Hybrid_Rev9_VI_Predicated":
        cfg = _hybrid_core_cfg(target, l_buf=l_buf, wave=True, sigma_0=sigma_0)
        mk = lambda he, r: M8_Hybrid_Rev9_VI_Predicated(d_in, d_out, He=he, core_cfg=cfg, out_hidden=r)
        return match_cached(("m8", d_in, d_out, target, l_buf), mk, range(10, 320), AUX_RANGE, target)

    # Iso-MAC reference target = M7_Hybrid_TX_VI_StochasticWave
    ref_m7 = build_exp29_model(
        "M7_Hybrid_TX_VI_StochasticWave", d_in=d_in, d_out=d_out, target=target, T=T, l_buf=l_buf,
        per_step_readout=per_step_readout,
    )
    ref_macs = model_macs(ref_m7, T, per_step_readout=per_step_readout)

    if model_name == "M3_IsoMAC_Dilated_TCN":
        key = ("m3_isomac", d_in, d_out, target, T)
        if key not in _CACHE:
            best_iso = None
            with torch.random.fork_rng(devices=[]):
                for rep in range(1, 20):
                    mk = lambda c, r, _rep=rep: M3_IsoMAC_Dilated_TCN(d_in, d_out, channels=c, n_repeats=_rep, out_hidden=r)
                    try:
                        c, r = _search(mk, range(8, 160), AUX_RANGE, target, 0.01)
                    except AssertionError:
                        continue
                    probe = mk(c, r)
                    ratio = model_macs(probe, T, per_step_readout=per_step_readout) / ref_macs
                    if 1.00 <= ratio <= 1.25:
                        score = abs(ratio - 1.10)
                        if best_iso is None or score < best_iso[0]:
                            best_iso = (score, rep, c, r, ratio)
                    elif ratio >= 1.00 and best_iso is None:
                        best_iso = (10.0 + abs(ratio - 1.10), rep, c, r, ratio)
                    if ratio > 1.25 and best_iso is not None:
                        break
            assert best_iso is not None, f"Could not find Iso-MAC TCN for target={target}"
            _, rep, c, r, _ = best_iso
            _CACHE[key] = (rep, c, r)
        rep, c, r = _CACHE[key]
        return M3_IsoMAC_Dilated_TCN(d_in, d_out, channels=c, n_repeats=rep, out_hidden=r)

    if model_name == "M4_IsoMAC_Causal_Transformer":
        n_heads = 2 if target <= 36000 else 4
        key = ("m4_isomac", d_in, d_out, target, T, n_heads)
        if key not in _CACHE:
            best_iso = None
            with torch.random.fork_rng(devices=[]):
                for loops in range(1, 20):
                    mk = lambda dm, r, _lp=loops: M4_IsoMAC_Causal_Transformer(
                        d_in, d_out, d_model=dm, n_heads=n_heads, loops=_lp, out_hidden=r
                    )
                    try:
                        dm, r = _search(mk, range(n_heads * 4, 160, n_heads), AUX_RANGE, target, 0.01)
                    except AssertionError:
                        continue
                    probe = mk(dm, r)
                    ratio = model_macs(probe, T, per_step_readout=per_step_readout) / ref_macs
                    if 1.00 <= ratio <= 1.25:
                        score = abs(ratio - 1.10)
                        if best_iso is None or score < best_iso[0]:
                            best_iso = (score, loops, dm, r, ratio)
                    elif ratio >= 1.00 and best_iso is None:
                        best_iso = (10.0 + abs(ratio - 1.10), loops, dm, r, ratio)
                    if ratio > 1.25 and best_iso is not None:
                        break
            assert best_iso is not None, f"Could not find Iso-MAC Transformer for target={target}"
            _, loops, dm, r, _ = best_iso
            _CACHE[key] = (loops, dm, r)
        loops, dm, r = _CACHE[key]
        return M4_IsoMAC_Causal_Transformer(d_in, d_out, d_model=dm, n_heads=n_heads, loops=loops, out_hidden=r)

    raise ValueError(f"Unhandled model: {model_name}")


def sub_share_v6(model: HybridV6Model) -> float:
    total = count_params(model)
    sub = sum(p.numel() for n, p in model.named_parameters() if n.startswith(("core", "u_proj", "gate")))
    return sub / max(1, total)
