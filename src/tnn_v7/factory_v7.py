"""
Parameter-matched & Iso-MAC model factories for TNN-VII & TNN-LLM (Exp 31 -- Exp 35).
Every model matches its parameter budget (8K / 24K / 64K / 256K) within +/- 1.0%.
"""
from typing import Any, Callable, Dict, Optional, Sequence

import torch
import torch.nn as nn

from src.tnn_v6.isomac_baselines import (
    M1_Pure_Static_GRU,
    M2_MultiTap_Delay_GRU_Ctrl,
    M3_IsoMAC_Dilated_TCN,
    M4_IsoMAC_Causal_Transformer,
)
from .llm_models import (
    EXP34_MODELS,
    EXP35_MODELS,
    GPT2SidecarModel,
    GPT2Window32LoRAModel,
    GPT2WindowBackbone,
    GRUSidecar,
    LM1_Pure_GRU_LM,
    LM2_MultiTap_Delay_GRU_LM,
    LM3_IsoMAC_Causal_GPT_RoPE,
    LM4_Windowed_GPT_RoPE,
    LM5_Pure_TNN_VII_LM,
    LM6_ExoCortex_WindowGPT_TNN_VII_LM,
    MultiTap0DSidecar,
    TNNVIISidecar,
)
from .metrics_v7 import HybridV7SequenceModel, count_params, model_macs_v7
from .spinor_chaos_core import CONDITIONS_V7_G, CONDITIONS_V7_Q, TNNV7Model

EXP33B_MODELS = (
    "R1_IsoMAC_Causal_Transformer",
    "R2_MultiTap_Delay_GRU",
    "R3_TNN_VII_FP32",
    "R4_TNN_VII_4BitDelay_NoDither",
    "R5_TNN_VII_4BitDelay_GaussianSR",
    "R6_TNN_VII_4BitDelay_ChaosSR",
)

_EXP33B_QUANT_MAP = {
    "R3_TNN_VII_FP32": "fp32",
    "R4_TNN_VII_4BitDelay_NoDither": "4bit_nodither",
    "R5_TNN_VII_4BitDelay_GaussianSR": "4bit_gaussian_sr",
    "R6_TNN_VII_4BitDelay_ChaosSR": "4bit_chaos_sr",
    "R3_Pure_TNN_VII": "fp32",
}

_EXP33B_ALL_MODELS = set(EXP33B_MODELS) | {
    "R1_Pure_GRU",
    "R3_Pure_TNN_VII",
    "R4_IsoMAC_Dilated_TCN",
    "R5_IsoMAC_Causal_Transformer",
    "R6_Hybrid_GRU_TNN_VII",
}

AUX_RANGE = list(range(0, 260))
_CACHE: Dict[tuple, Any] = {}


def _search(
    make_fn: Callable[[int, int], nn.Module],
    widths: Sequence[int],
    aux: Sequence[int],
    target: int,
    tol: float = 0.01,
):
    best = None
    w_list = list(widths)
    with torch.random.fork_rng(devices=[]):
        if len(aux) == 1 and len(w_list) > 12:
            r0 = aux[0]
            lo, hi = 0, len(w_list) - 1
            while lo <= hi:
                mid = (lo + hi) // 2
                n = count_params(make_fn(w_list[mid], r0))
                err = abs(n - target)
                if best is None or err < best[0]:
                    best = (err, w_list[mid], r0, n)
                if n < target:
                    lo = mid + 1
                elif n > target:
                    hi = mid - 1
                else:
                    break
            # Local polish around lo/hi
            for idx in range(max(0, lo - 3), min(len(w_list), lo + 4)):
                n = count_params(make_fn(w_list[idx], r0))
                err = abs(n - target)
                if best is None or err < best[0]:
                    best = (err, w_list[idx], r0, n)
        else:
            for w in w_list:
                try:
                    base = count_params(make_fn(w, aux[0]))
                except AssertionError:
                    continue
                if base > target * (1.0 + tol) and best is not None:
                    break
                if len(aux) > 1:
                    try:
                        hi_val = count_params(make_fn(w, aux[-1]))
                    except AssertionError:
                        hi_val = base
                    if hi_val < target * (1.0 - tol):
                        continue
                for r in aux:
                    n = count_params(make_fn(w, r))
                    err = abs(n - target)
                    if best is None or err < best[0]:
                        best = (err, w, r, n)
                    if n > target * (1.0 + tol):
                        break
                if best is not None and best[0] <= 0.0015 * target:
                    break
    assert best is not None, f"Search failed for target={target}"
    _, w, r, n = best
    assert abs(n - target) / float(target) <= tol, f"Cannot match budget {target}: got {n}"
    return w, r


def _match_cached(key: tuple, make_fn: Callable[[int, int], nn.Module], widths, aux, target: int, tol: float = 0.01):
    if key not in _CACHE:
        _CACHE[key] = _search(make_fn, widths, aux, target, tol)
    w, r = _CACHE[key]
    return make_fn(w, r)


def _tnn_v7_dims(target: int):
    if target <= 12000:
        return 16, 16, 6  # d_h=16 divisible by 8 (2*B_freq)
    if target <= 36000:
        return 20, 32, 8  # d_h=32 divisible by 8
    return 24, 48, 10


def build_exp31_model(
    cond: str,
    d_in: int,
    d_out: int,
    target: int = 8000,
    l_buf: int = 12,
    sigma_0: Optional[float] = None,
) -> TNNV7Model:
    assert cond in CONDITIONS_V7_Q, f"Unknown Exp31 condition: {cond}"
    cfg = dict(CONDITIONS_V7_Q[cond])
    if sigma_0 is not None:
        cfg["sigma_0"] = float(sigma_0)
    N, dh, dr = _tnn_v7_dims(target)

    def mk(ro: int, _r: int) -> TNNV7Model:
        return TNNV7Model(
            d_in=d_in, d_out=d_out, n_elements=N, d_h=dh, l_buf=l_buf, ro_hidden=ro, d_r=dr, **cfg
        )

    return _match_cached(("exp31", cond, d_in, d_out, target, l_buf), mk, range(2, 260), [0], target)


def build_exp32_model(
    cond: str,
    d_in: int = 16,
    d_out: int = 4,
    target: int = 8000,
    l_buf: int = 14,
    sigma_0: Optional[float] = None,
) -> TNNV7Model:
    assert cond in CONDITIONS_V7_G, f"Unknown Exp32 condition: {cond}"
    cfg = dict(CONDITIONS_V7_G[cond])
    if sigma_0 is not None:
        cfg["sigma_0"] = float(sigma_0)
    N, dh, dr = _tnn_v7_dims(target)

    def mk(ro: int, _r: int) -> TNNV7Model:
        return TNNV7Model(
            d_in=d_in, d_out=d_out, n_elements=N, d_h=dh, l_buf=l_buf, ro_hidden=ro, d_r=dr, **cfg
        )

    return _match_cached(("exp32", cond, d_in, d_out, target, l_buf), mk, range(2, 260), [0], target)


def build_exp33b_model(
    model_name: str,
    d_in: int,
    d_out: int = 10,
    target: int = 24000,
    T: int = 196,
    l_buf: int = 32,
    sigma_0: float = 0.35,
    quant_mode: Optional[str] = None,
) -> nn.Module:
    assert model_name in _EXP33B_ALL_MODELS, f"Unknown Exp33B model: {model_name}"

    if model_name == "R1_Pure_GRU":
        mk = lambda h, r: M1_Pure_Static_GRU(d_in, d_out, hidden=h, out_hidden=r)
        return _match_cached(("r1", d_in, d_out, target), mk, range(16, 200), range(0, 64), target)

    if model_name == "R2_MultiTap_Delay_GRU":
        mk = lambda h, r: M2_MultiTap_Delay_GRU_Ctrl(
            d_in, d_out, hidden=h, l_buf=l_buf, taps=(1, 4, 12, 28), out_hidden=r
        )
        return _match_cached(("r2", d_in, d_out, target, l_buf), mk, range(16, 160), range(0, 64), target)

    if model_name in _EXP33B_QUANT_MAP:
        qm = _EXP33B_QUANT_MAP[model_name] if quant_mode is None else quant_mode
        cfg = dict(CONDITIONS_V7_G["G5_SurprisePhase_SNNGenesis_Chaos"])
        cfg["sigma_0"] = float(sigma_0)
        N, dh, dr = 20, 32, 8
        mk = lambda ro, _r, _qm=qm: TNNV7Model(
            d_in=d_in, d_out=d_out, n_elements=N, d_h=dh, l_buf=l_buf, ro_hidden=ro, d_r=dr,
            quant_mode=_qm, **cfg
        )
        m = _match_cached(("r3_v7", d_in, d_out, target, l_buf), mk, range(2, 240), [0], target)
        m.quant_mode = qm
        m._default_quant_mode = qm
        return m

    if model_name == "R1_IsoMAC_Causal_Transformer":
        ref_r3 = build_exp33b_model("R3_TNN_VII_FP32", d_in=d_in, d_out=d_out, target=target, T=T, l_buf=l_buf)
        ref_macs = model_macs_v7(ref_r3, T, per_step_readout=False)
        key = ("r1_isomac_r3", d_in, d_out, target, T)
        if key not in _CACHE:
            best = None
            with torch.random.fork_rng(devices=[]):
                for loops in range(1, 26):
                    mk = lambda dm, r, _lp=loops: M4_IsoMAC_Causal_Transformer(
                        d_in, d_out, d_model=dm, n_heads=4, loops=_lp, max_len=max(256, T + 16), out_hidden=r
                    )
                    try:
                        dm, r = _search(mk, range(16, 128, 4), range(0, 64), target, 0.01)
                    except AssertionError:
                        continue
                    probe = mk(dm, r)
                    ratio = model_macs_v7(probe, T, per_step_readout=False) / ref_macs
                    if 1.00 <= ratio <= 1.25:
                        score = abs(ratio - 1.10)
                        if best is None or score < best[0]:
                            best = (score, loops, dm, r)
                    elif ratio >= 1.00 and best is None:
                        best = (10.0 + abs(ratio - 1.10), loops, dm, r)
                    if ratio > 1.25 and best is not None:
                        break
            assert best is not None, f"Could not find Iso-MAC R1 Transformer for T={T}"
            _, loops, dm, r = best
            _CACHE[key] = (loops, dm, r)
        loops, dm, r = _CACHE[key]
        return M4_IsoMAC_Causal_Transformer(
            d_in, d_out, d_model=dm, n_heads=4, loops=loops, max_len=max(256, T + 16), out_hidden=r
        )

    if model_name == "R6_Hybrid_GRU_TNN_VII":
        qm = "fp32" if quant_mode is None else quant_mode
        core_cfg = dict(
            n_elements=12, d_h=16, l_buf=l_buf, d_r=6,
            pos_mode="dynamic", gather_mode="complex_spinor",
            use_decohere=True, born_gate=True, contextual_pauli=False,
            phase_mode="surprise_chaos", sigma_0=sigma_0,
        )
        mk = lambda he, r: HybridV7SequenceModel(d_in, d_out, He=he, core_cfg=core_cfg, out_hidden=r, quant_mode=qm)
        return _match_cached(("r6", d_in, d_out, target, l_buf), mk, range(24, 160), range(0, 64), target)

    # Legacy Iso-MAC reference = R6_Hybrid_GRU_TNN_VII
    ref_r6 = build_exp33b_model("R6_Hybrid_GRU_TNN_VII", d_in=d_in, d_out=d_out, target=target, T=T, l_buf=l_buf)
    ref_macs = model_macs_v7(ref_r6, T, per_step_readout=False)

    if model_name == "R4_IsoMAC_Dilated_TCN":
        key = ("r4_iso", d_in, d_out, target, T)
        if key not in _CACHE:
            best = None
            with torch.random.fork_rng(devices=[]):
                for rep in range(1, 24):
                    mk = lambda c, r, _rep=rep: M3_IsoMAC_Dilated_TCN(
                        d_in, d_out, channels=c, n_repeats=_rep, dilations=(1, 2, 4, 8, 16, 32), out_hidden=r
                    )
                    try:
                        c, r = _search(mk, range(10, 120), range(0, 64), target, 0.01)
                    except AssertionError:
                        continue
                    probe = mk(c, r)
                    ratio = model_macs_v7(probe, T, per_step_readout=False) / ref_macs
                    if 1.00 <= ratio <= 1.25:
                        score = abs(ratio - 1.10)
                        if best is None or score < best[0]:
                            best = (score, rep, c, r)
                    elif ratio >= 1.00 and best is None:
                        best = (10.0 + abs(ratio - 1.10), rep, c, r)
                    if ratio > 1.25 and best is not None:
                        break
            assert best is not None, f"Could not find Iso-MAC R4 TCN for T={T}"
            _, rep, c, r = best
            _CACHE[key] = (rep, c, r)
        rep, c, r = _CACHE[key]
        return M3_IsoMAC_Dilated_TCN(
            d_in, d_out, channels=c, n_repeats=rep, dilations=(1, 2, 4, 8, 16, 32), out_hidden=r
        )

    if model_name == "R5_IsoMAC_Causal_Transformer":
        key = ("r5_iso", d_in, d_out, target, T)
        if key not in _CACHE:
            best = None
            with torch.random.fork_rng(devices=[]):
                for loops in range(1, 24):
                    mk = lambda dm, r, _lp=loops: M4_IsoMAC_Causal_Transformer(
                        d_in, d_out, d_model=dm, n_heads=4, loops=_lp, max_len=max(256, T + 16), out_hidden=r
                    )
                    try:
                        dm, r = _search(mk, range(16, 128, 4), range(0, 64), target, 0.01)
                    except AssertionError:
                        continue
                    probe = mk(dm, r)
                    ratio = model_macs_v7(probe, T, per_step_readout=False) / ref_macs
                    if 1.00 <= ratio <= 1.25:
                        score = abs(ratio - 1.10)
                        if best is None or score < best[0]:
                            best = (score, loops, dm, r)
                    elif ratio >= 1.00 and best is None:
                        best = (10.0 + abs(ratio - 1.10), loops, dm, r)
                    if ratio > 1.25 and best is not None:
                        break
            assert best is not None, f"Could not find Iso-MAC R5 Transformer for T={T}"
            _, loops, dm, r = best
            _CACHE[key] = (loops, dm, r)
        loops, dm, r = _CACHE[key]
        return M4_IsoMAC_Causal_Transformer(
            d_in, d_out, d_model=dm, n_heads=4, loops=loops, max_len=max(256, T + 16), out_hidden=r
        )

    raise ValueError(f"Unhandled Exp33B model: {model_name}")


# ------------------------------------------------------------------ Exp 34 Micro-LLM Factory
def build_exp34_lm(
    model_name: str,
    vocab_size: int,
    target: int = 64000,
    T_ref: int = 128,
    sigma_0: float = 0.35,
    quant_mode: str = "fp32",
) -> nn.Module:
    assert model_name in EXP34_MODELS, f"Unknown Exp34 model: {model_name}"

    if model_name == "LM1_Pure_GRU_LM":
        dm_default = 48 if target <= 100000 else 96
        mk = lambda h, nl: LM1_Pure_GRU_LM(vocab_size, d_model=dm_default, hidden=h, n_layers=nl)
        return _match_cached(("lm1", vocab_size, target), mk, range(32, 320, 1), [1, 2], target)

    if model_name == "LM2_MultiTap_Delay_GRU_LM":
        dm_default = 48 if target <= 100000 else 96
        dm_list = list(range(max(24, dm_default - 16), dm_default + 20, 2))
        mk = lambda h, dm: LM2_MultiTap_Delay_GRU_LM(vocab_size, d_model=dm, hidden=h, l_buf=32)
        return _match_cached(("lm2", vocab_size, target), mk, range(24, 240, 1), dm_list, target)

    if model_name == "LM5_Pure_TNN_VII_LM":
        if target <= 100000:
            N, dh_list, dr = 20, [40, 48, 56], 8
        else:
            N, dh_list, dr = 28, [88, 96, 104, 112], 10
        mk = lambda dm, dh: LM5_Pure_TNN_VII_LM(
            vocab_size=vocab_size, d_model=dm, n_elements=N, d_h=dh, l_buf=32, d_r=dr,
            sigma_0=sigma_0, quant_mode=quant_mode,
        )
        return _match_cached(("lm5", vocab_size, target), mk, range(16, 240, 1), dh_list, target)

    if model_name == "LM6_ExoCortex_WindowGPT_TNN_VII_LM":
        if target <= 100000:
            dm, nh, nl, N, dh, dr = 48, 4, 2, 12, 16, 6
        else:
            dm, nh, nl, N, dh, dr = 96, 4, 2, 16, 32, 8
        mk = lambda ff, _r: LM6_ExoCortex_WindowGPT_TNN_VII_LM(
            vocab_size=vocab_size, d_model=dm, n_heads=nh, ff_hidden=ff, n_layers=nl, window=16,
            n_elements=N, d_h=dh, l_buf=32, d_r=dr, sigma_0=sigma_0, quant_mode=quant_mode,
        )
        return _match_cached(("lm6", vocab_size, target), mk, range(16, 420, 1), [0], target)

    # LM3 & LM4 share identical RoPE+SwiGLU architecture calibrated to LM6 analytical MACs at T=128
    ref_lm6 = build_exp34_lm("LM6_ExoCortex_WindowGPT_TNN_VII_LM", vocab_size=vocab_size, target=target, T_ref=T_ref)
    ref_macs = ref_lm6.analytical_macs_per_token(seq_len=T_ref)

    key = ("lm3_iso", vocab_size, target, T_ref)
    if key not in _CACHE:
        best = None
        nh = 4
        with torch.random.fork_rng(devices=[]):
            for n_layers in (2, 3):
                for n_repeats in range(1, 10):
                    # Try dm multiples of 8 (= 2*nh so head_dim is even for RoPE)
                    for dm in range(32, 160, 8):
                        mk = lambda ff, _r, _dm=dm, _nl=n_layers, _nr=n_repeats: LM3_IsoMAC_Causal_GPT_RoPE(
                            vocab_size=vocab_size, d_model=_dm, n_heads=nh, ff_hidden=ff,
                            n_layers=_nl, n_repeats=_nr,
                        )
                        try:
                            ff, _ = _search(mk, range(16, 420, 1), [0], target, 0.01)
                        except AssertionError:
                            continue
                        probe = mk(ff, 0)
                        ratio = probe.analytical_macs_per_token(seq_len=T_ref) / ref_macs
                        if 1.00 <= ratio <= 1.25:
                            score = abs(ratio - 1.10) + (0.0 if n_repeats == 1 else 0.05)
                            if best is None or score < best[0]:
                                best = (score, dm, ff, n_layers, n_repeats, ratio)
                        elif ratio >= 1.00 and best is None:
                            best = (10.0 + abs(ratio - 1.10), dm, ff, n_layers, n_repeats, ratio)
        assert best is not None, f"Could not find Iso-MAC LM3 config for target={target}"
        _, dm, ff, n_layers, n_repeats, _ = best
        _CACHE[key] = (dm, ff, n_layers, n_repeats)

    dm, ff, n_layers, n_repeats = _CACHE[key]
    if model_name == "LM3_IsoMAC_Causal_GPT_RoPE":
        return LM3_IsoMAC_Causal_GPT_RoPE(
            vocab_size=vocab_size, d_model=dm, n_heads=4, ff_hidden=ff, n_layers=n_layers, n_repeats=n_repeats
        )
    if model_name == "LM4_Windowed_GPT_RoPE":
        return LM4_Windowed_GPT_RoPE(
            vocab_size=vocab_size, d_model=dm, n_heads=4, ff_hidden=ff, n_layers=n_layers, n_repeats=n_repeats, window=16
        )

    raise ValueError(f"Unhandled Exp34 model: {model_name}")


# ------------------------------------------------------------------ Exp 35 GPT-2 (124M) + 64K Adapter/Sidecar Factory
def build_exp35_sidecar(
    model_name: str,
    target: int = 64000,
    sigma_0: float = 0.35,
    quant_mode: str = "fp32",
) -> nn.Module:
    """Builds only the trainable sidecar module (P3/P4/P5) matched to 64,000 +/- 1.0%."""
    if model_name == "P3_Window32_GRU_Sidecar_Ctrl":
        mk = lambda ds, _r: GRUSidecar(d_model=768, d_s=ds)
        return _match_cached(("p3_side", target), mk, range(20, 48), [0], target)

    if model_name == "P4_Window32_0D_MultiTap_Sidecar_Ctrl":
        mk = lambda ds, h: MultiTap0DSidecar(d_model=768, d_s=ds, hidden=h, l_buf=64, taps=(1, 8, 24, 48))
        return _match_cached(("p4_side", target), mk, range(24, 44), range(20, 46), target)

    if model_name == "P5_Window32_TNN_VII_Liquid_Sidecar":
        mk = lambda ds, dbot: TNNVIISidecar(
            d_model=768, d_s=ds, d_bot=dbot, n_elements=12, d_h=16, l_buf=64, d_r=4,
            sigma_0=sigma_0, phase_mode="surprise_chaos", quant_mode=quant_mode,
        )
        return _match_cached(("p5_side", target), mk, range(24, 44), range(24, 44), target)

    raise ValueError(f"Not a sidecar condition: {model_name}")


def build_exp35_model(
    model_name: str,
    backbone: Optional[GPT2WindowBackbone] = None,
    target: int = 64000,
    sigma_0: float = 0.35,
    quant_mode: str = "fp32",
    device: Optional[torch.device] = None,
) -> nn.Module:
    assert model_name in EXP35_MODELS, f"Unknown Exp35 model: {model_name}"
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if model_name in ("P0_FullKV_GPT2_Ceiling", "P1_Window32_Frozen_GPT2"):
        return backbone if backbone is not None else GPT2WindowBackbone(window=32, device=dev)

    if model_name == "P2_Window32_IsoParam_LoRA":
        return GPT2Window32LoRAModel(window=32, r_high=2, r_low=1, n_high_layers=9, device=dev)

    bb = backbone if backbone is not None else GPT2WindowBackbone(window=32, device=dev)
    sidecar = build_exp35_sidecar(model_name, target=target, sigma_0=sigma_0, quant_mode=quant_mode).to(dev)
    return GPT2SidecarModel(bb, sidecar)
