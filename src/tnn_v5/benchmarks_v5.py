"""
Benchmarks for TNN-V (Exp 25-26):
  1. task1_multilag_3: lags {2, 5, 9}, L_buf=12, T=18, shift=9
  2. task2_deeplag_4: lags {2, 5, 8, 11}, L_buf=14, T=22, shift=11, 4-way lag cue
  3. task3_noisy_stretched_digits: load_digits scanline with variable blank gap + 0.28 noise
  4. Weak-signal long-lag stream helper for SR2_Subthreshold_Excitable
"""
import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from src.tnn.benchmarks import FastTensorDataLoader


def _prototypes() -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(17)
    q, _ = torch.linalg.qr(torch.randn(6, 4, generator=g))
    return (q.T * math.sqrt(6.0)).contiguous().float()


def gen_multilag_stream(
    n: int,
    seed: int,
    lags: Sequence[int] = (2, 5, 9),
    T: int = 18,
    shift: int = 9,
    apply_shift: bool = True,
    noise_std: float = 0.35,
    sym_scale: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Generalized multi-lag symbolic stream with K-way lag cue (K = len(lags)).
    d_in = 6 (sym) + K (lag cue) + 5 (distractor) = 11 + K.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    K = len(lags)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)
    x_sym = sym_scale * P[s] + noise_std * torch.randn(n, T, 6, generator=gen)
    distract = noise_std * torch.randn(n, T, 5, generator=gen)

    reg1 = torch.randint(0, K, (n,), generator=gen)
    if apply_shift:
        off = torch.randint(1, K, (n,), generator=gen)
        reg2 = (reg1 + off) % K
    else:
        reg2 = reg1.clone()

    cue = torch.zeros(n, T, K)
    oh1 = torch.nn.functional.one_hot(reg1, K).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.43 * oh1
    if apply_shift:
        oh2 = torch.nn.functional.one_hot(reg2, K).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        distract[:, shift] *= 2.2

    lag_t = torch.zeros(n, T, dtype=torch.long)
    lag_idx = torch.zeros(n, T, dtype=torch.long)
    lag_vals = torch.tensor(list(lags), dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        lag_idx[:, t] = reg
        lag_t[:, t] = lag_vals[reg]
        src = (t - lag_t[:, t]).clamp(min=0)
        s_src = s.gather(1, src.unsqueeze(1)).squeeze(1)
        Y[:, t] = (s[:, t] - s_src) % 4

    X = torch.cat([x_sym, cue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_task1_multilag3_loaders(batch_size: int = 512) -> Dict[str, object]:
    lags = (2, 5, 9)
    Xs, Ys, _ = gen_multilag_stream(2048, 501, lags=lags, T=18, shift=9, apply_shift=False)
    Xh, Yh, _ = gen_multilag_stream(2048, 502, lags=lags, T=18, shift=9, apply_shift=True)
    Xv, Yv, Lv = gen_multilag_stream(512, 503, lags=lags, T=18, shift=9, apply_shift=True)
    Xt, Yt, Lt = gen_multilag_stream(1024, 504, lags=lags, T=18, shift=9, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 14,
        "d_out": 4,
        "T": 18,
        "l_buf": 12,
        "shift": 9,
        "lags": lags,
    }


def get_task2_deeplag4_loaders(batch_size: int = 512) -> Dict[str, object]:
    lags = (2, 5, 8, 11)
    Xs, Ys, _ = gen_multilag_stream(2048, 601, lags=lags, T=22, shift=11, apply_shift=False)
    Xh, Yh, _ = gen_multilag_stream(2048, 602, lags=lags, T=22, shift=11, apply_shift=True)
    Xv, Yv, Lv = gen_multilag_stream(512, 603, lags=lags, T=22, shift=11, apply_shift=True)
    Xt, Yt, Lt = gen_multilag_stream(1024, 604, lags=lags, T=22, shift=11, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 15,
        "d_out": 4,
        "T": 22,
        "l_buf": 14,
        "shift": 11,
        "lags": lags,
    }


def get_weak_longlag_loaders(
    sym_scale: float = 0.28,
    noise_std: float = 0.08,
    batch_size: int = 512,
) -> Dict[str, object]:
    """
    Training uses normal amplitude (sym_scale=1.0), test_weak uses attenuated
    subthreshold symbol signal amplitude for Exp 26 SR2_Subthreshold_Excitable.
    """
    lags = (2, 5, 9)
    Xs, Ys, _ = gen_multilag_stream(2048, 501, lags=lags, T=18, shift=9, apply_shift=False)
    Xh, Yh, _ = gen_multilag_stream(2048, 502, lags=lags, T=18, shift=9, apply_shift=True)
    Xv, Yv, Lv = gen_multilag_stream(512, 503, lags=lags, T=18, shift=9, apply_shift=True)
    Xt_norm, Yt_norm, Lt = gen_multilag_stream(1024, 504, lags=lags, T=18, shift=9, apply_shift=True)
    Xt_weak, Yt_weak, Lw = gen_multilag_stream(
        1024, 504, lags=lags, T=18, shift=9, apply_shift=True,
        noise_std=noise_std, sym_scale=sym_scale,
    )
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test_normal": FastTensorDataLoader(Xt_norm, Yt_norm, batch_size=1024),
        "test_weak": FastTensorDataLoader(Xt_weak, Yt_weak, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "weak_lags": Lw,
        "d_in": 14,
        "d_out": 4,
        "T": 18,
        "l_buf": 12,
        "shift": 9,
        "lags": lags,
        "sym_scale": sym_scale,
    }


_DIGIT_CACHE: Dict[str, Tuple] = {}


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


def _scan_noisy_sequences(imgs: np.ndarray, seed: int, stretched: bool, T: int = 20, noise_std: float = 0.28) -> torch.Tensor:
    rs = np.random.RandomState(seed)
    n = imgs.shape[0]
    X = np.zeros((n, T, 12), dtype=np.float32)
    X[:, :, :8] = noise_std * rs.randn(n, T, 8)
    X[:, :, 9:] = noise_std * rs.randn(n, T, 3)
    for i in range(n):
        if stretched:
            times = [0, 1, 2, 3, 12, 14, 16, 18]
            sig = noise_std
        else:
            t0 = rs.randint(0, 2)
            g1 = rs.randint(1, 3)
            pause = rs.randint(3, 5)
            g2 = rs.randint(1, 3)
            times = [t0 + g1 * k for k in range(4)]
            t4 = times[-1] + 1 + pause
            times += [t4 + g2 * k for k in range(4)]
            sig = noise_std
        if stretched:
            X[i, 4:12, :8] = sig * rs.randn(8, 8)
        for r, tt in enumerate(times):
            X[i, tt, :8] = imgs[i, r] + 0.14 * rs.randn(8)
            X[i, tt, 8] = 1.0
    return torch.from_numpy(X)


def get_task3_noisy_digits_loaders(batch_size: int = 512, noise_std: float = 0.28) -> Dict[str, object]:
    Xtr, ytr, Xva, yva, Xte, yte = _load_digit_splits()
    tr_x = torch.cat([_scan_noisy_sequences(Xtr, 100 + k, False, noise_std=noise_std) for k in range(3)])
    tr_y = torch.from_numpy(np.concatenate([ytr] * 3))
    va_x = torch.cat([_scan_noisy_sequences(Xva, 200 + k, False, noise_std=noise_std) for k in range(2)])
    va_y = torch.from_numpy(np.concatenate([yva] * 2))
    ts_x = torch.cat([_scan_noisy_sequences(Xte, 300 + k, False, noise_std=noise_std) for k in range(2)])
    ts_y = torch.from_numpy(np.concatenate([yte] * 2))
    st_x = torch.cat([_scan_noisy_sequences(Xte, 400 + k, True, noise_std=noise_std) for k in range(2)])
    st_y = ts_y.clone()
    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=1024),
        "test_standard": FastTensorDataLoader(ts_x, ts_y, batch_size=1024),
        "test_stretched": FastTensorDataLoader(st_x, st_y, batch_size=1024),
        "d_in": 12,
        "d_out": 10,
        "T": 20,
        "l_buf": 12,
    }


def get_task_v5_loaders(task_name: str, batch_size: int = 512) -> Dict[str, object]:
    if task_name in ("task1", "task1_multilag_3"):
        return get_task1_multilag3_loaders(batch_size=batch_size)
    if task_name in ("task2", "task2_deeplag_4"):
        return get_task2_deeplag4_loaders(batch_size=batch_size)
    if task_name in ("task3", "task3_noisy_stretched_digits"):
        return get_task3_noisy_digits_loaders(batch_size=batch_size)
    if task_name in ("weak", "weak_longlag"):
        return get_weak_longlag_loaders(batch_size=batch_size)
    raise ValueError(f"Unknown v5 task: {task_name}")
