"""
Benchmarks for TNN-IV (Exp 21-24). None of them uses a bilinear generative formula.

1. Multi-lag symbolic stream         (directed symbol transition at a switching lag)
2. Real-data digits temporal stream  (sklearn load_digits, scan-line pulses with pauses)
3. Fixed-label-space associative kv  (M keys -> 8-bit codewords, d_out = 8 for all M)
4. Composite rule-shift + multi-lag  (rule and lag switch together mid-stream)
"""
import math
from typing import Dict, Tuple

import numpy as np
import torch

from src.tnn.benchmarks import FastTensorDataLoader


def _prototypes() -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(17)
    q, _ = torch.linalg.qr(torch.randn(6, 4, generator=g))
    return (q.T * math.sqrt(6.0)).contiguous().float()  # (4, 6), row norm sqrt(6)


# ------------------------------------------------------------------ 1 + 4
def gen_symbol_stream(
    n: int,
    seed: int,
    lags: Tuple[int, int, int] = (2, 5, 9),
    T: int = 18,
    shift: int = 9,
    apply_shift: bool = True,
    composite: bool = False,
):
    """
    Returns X (n, T, d_in), Y (n, T), lag_idx (n, T).
    Plain (composite=False): y_t = (s_t - s_{t-lag_t}) mod 4, d_in = 6 + 3 + 5 = 14.
    Composite: binary rule r (0: minus, 1: plus) switches together with the lag, d_in = 6+3+2+5 = 16.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)
    x_sym = P[s] + 0.35 * torch.randn(n, T, 6, generator=gen)
    distract = 0.35 * torch.randn(n, T, 5, generator=gen)

    reg1 = torch.randint(0, 3, (n,), generator=gen)
    if apply_shift:
        off = torch.randint(1, 3, (n,), generator=gen)
        reg2 = (reg1 + off) % 3
    else:
        reg2 = reg1.clone()
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = (1 - rule1) if (composite and apply_shift) else rule1.clone()

    cue = torch.zeros(n, T, 3)
    oh1 = torch.nn.functional.one_hot(reg1, 3).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.43 * oh1
    rcue = torch.zeros(n, T, 2)
    r1 = torch.nn.functional.one_hot(rule1, 2).float()
    rcue[:, 0] = 2.2 * r1
    rcue[:, 1] = 1.43 * r1
    if apply_shift:
        oh2 = torch.nn.functional.one_hot(reg2, 3).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        r2 = torch.nn.functional.one_hot(rule2, 2).float()
        rcue[:, shift] = 2.5 * r2
        rcue[:, shift + 1] = 1.75 * r2
        distract[:, shift] *= (2.5 if composite else 2.2)

    lag_t = torch.zeros(n, T, dtype=torch.long)
    lag_idx = torch.zeros(n, T, dtype=torch.long)
    rule_t = torch.zeros(n, T, dtype=torch.long)
    lag_vals = torch.tensor(lags)
    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        lag_idx[:, t] = reg
        lag_t[:, t] = lag_vals[reg]
        rule_t[:, t] = rl
        src = (t - lag_t[:, t]).clamp(min=0)
        s_src = s.gather(1, src.unsqueeze(1)).squeeze(1)
        if composite:
            Y[:, t] = torch.where(rl == 0, (s[:, t] - s_src) % 4, (s[:, t] + s_src) % 4)
        else:
            Y[:, t] = (s[:, t] - s_src) % 4
    parts = [x_sym, cue] + ([rcue] if composite else []) + [distract]
    X = torch.cat(parts, dim=-1)
    return X.float(), Y.long(), lag_idx


def get_symbol_stream_loaders(composite: bool = False, batch_size: int = 512, lags=(2, 5, 9)) -> Dict[str, object]:
    base = 700 if composite else 500
    Xs, Ys, _ = gen_symbol_stream(2048, base + 1, lags=lags, apply_shift=False, composite=composite)
    Xh, Yh, _ = gen_symbol_stream(2048, base + 2, lags=lags, apply_shift=True, composite=composite)
    Xv, Yv, Lv = gen_symbol_stream(512, base + 3, lags=lags, apply_shift=True, composite=composite)
    Xt, Yt, Lt = gen_symbol_stream(1024, base + 4, lags=lags, apply_shift=True, composite=composite)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 16 if composite else 14,
        "d_out": 4,
        "T": 18,
        "shift": 9,
        "lags": lags,
    }


# ------------------------------------------------------------------ 2
_DIGIT_CACHE = {}


def _load_digit_splits():
    if "splits" in _DIGIT_CACHE:
        return _DIGIT_CACHE["splits"]
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=600, stratify=y, random_state=0)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=300, stratify=yrest, random_state=0)
    _DIGIT_CACHE["splits"] = (Xtr, ytr, Xva, yva, Xte, yte)
    return _DIGIT_CACHE["splits"]


def _scan_sequences(imgs: np.ndarray, seed: int, stretched: bool, T: int = 20) -> torch.Tensor:
    rs = np.random.RandomState(seed)
    n = imgs.shape[0]
    X = np.zeros((n, T, 12), dtype=np.float32)
    X[:, :, :8] = 0.20 * rs.randn(n, T, 8)       # blank-frame noise
    X[:, :, 9:] = 0.20 * rs.randn(n, T, 3)       # pad noise
    for i in range(n):
        if stretched:
            times = [0, 1, 2, 3, 12, 14, 16, 18]
            sig = 0.25
        else:
            t0 = rs.randint(0, 2)
            g1 = rs.randint(1, 3)
            pause = rs.randint(3, 5)
            g2 = rs.randint(1, 3)
            times = [t0 + g1 * k for k in range(4)]
            t4 = times[-1] + 1 + pause
            times += [t4 + g2 * k for k in range(4)]
            sig = 0.20
        if stretched:
            X[i, 4:12, :8] = sig * rs.randn(8, 8)
        for r, tt in enumerate(times):
            X[i, tt, :8] = imgs[i, r] + 0.10 * rs.randn(8)
            X[i, tt, 8] = 1.0
    return torch.from_numpy(X)


def get_digits_stream_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xtr, ytr, Xva, yva, Xte, yte = _load_digit_splits()
    tr_x = torch.cat([_scan_sequences(Xtr, 100 + k, False) for k in range(3)])
    tr_y = torch.from_numpy(np.concatenate([ytr] * 3))
    va_x = torch.cat([_scan_sequences(Xva, 200 + k, False) for k in range(2)])
    va_y = torch.from_numpy(np.concatenate([yva] * 2))
    ts_x = torch.cat([_scan_sequences(Xte, 300 + k, False) for k in range(2)])
    ts_y = torch.from_numpy(np.concatenate([yte] * 2))
    st_x = torch.cat([_scan_sequences(Xte, 400 + k, True) for k in range(2)])
    st_y = ts_y.clone()
    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=1024),
        "test_standard": FastTensorDataLoader(ts_x, ts_y, batch_size=1024),
        "test_stretched": FastTensorDataLoader(st_x, st_y, batch_size=1024),
        "d_in": 12,
        "d_out": 10,
        "T": 20,
    }


# ------------------------------------------------------------------ 3
def get_assoc_kv_loaders(M: int, seed: int, batch_size: int = 512) -> Dict[str, object]:
    """M keys (d_in=24) -> M distinct 8-bit codewords (d_out=8, identical for every M)."""
    gen = torch.Generator(device="cpu")
    gen.manual_seed(10_000 + seed * 131 + M)
    K = torch.randn(M, 24, generator=gen)
    K = K / K.norm(dim=1, keepdim=True) * math.sqrt(24.0)
    codes = torch.randperm(256, generator=gen)[:M]
    V = ((codes.unsqueeze(1) >> torch.arange(8)) & 1).float()  # (M, 8)

    def make(nq):
        idx = torch.randint(0, M, (nq,), generator=gen)
        x = K[idx] + 0.30 * torch.randn(nq, 24, generator=gen)
        return x.float(), V[idx], idx

    n_tr = max(2048, 16 * M)
    xtr, ytr, _ = make(n_tr)
    xva, yva, _ = make(1024)
    xte, yte, ite = make(2048)
    return {
        "train": FastTensorDataLoader(xtr, ytr, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(xva, yva, batch_size=1024),
        "test": FastTensorDataLoader(xte, yte, batch_size=1024),
        "codebook": V,
        "test_idx": ite,
        "d_in": 24,
        "d_out": 8,
        "M": M,
    }


def h2(p: float) -> float:
    p = min(max(p, 1e-12), 1 - 1e-12)
    return float(-(p * math.log2(p) + (1 - p) * math.log2(1 - p)))


def fano_mi(M: int, p_correct: float) -> float:
    pe = 1.0 - p_correct
    if pe <= 0:
        return math.log2(M)
    val = math.log2(M) - h2(pe) - pe * math.log2(max(M - 1, 1))
    return float(max(0.0, val))
