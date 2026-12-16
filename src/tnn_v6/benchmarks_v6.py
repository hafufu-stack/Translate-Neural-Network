"""
Benchmarks for TNN-VI (Exp 27-29):
  - Task W-A (crosstalk_erasure_stream, T=20, L_buf=12, d_out=4)
  - Task W-B (delayed_xor_parity_stream, T=20, L_buf=12, d_out=2)
  - Task W-C (superposed_digits_stream, T=22, L_buf=12, d_out=10)
  - Composite Showdown Stream (get_showdown_stream_loaders, T=20, L_buf=12, d_out=4)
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
    return (q.T * math.sqrt(6.0)).contiguous().float()


# ------------------------------------------------------------------ Task W-A
def gen_crosstalk_erasure_stream(
    n: int,
    seed: int,
    T: int = 20,
    shift: int = 10,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Task W-A: Target symbol at active lag DeltaT1 in {3, 7} is corrupted on the
    exact same 6 input channels by a coherent echo of an interfering lag DeltaT2 in {2, 5},
    and at mid-stream switch t=10, a persistent decaying echo of the pre-switch lag
    continues reverberating unless cancelled.
    d_in = 6 (sym+echo) + 2 (lag cue) + 2 (rule cue) + 4 (distract) = 14, d_out = 4.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)

    active_lags = torch.tensor([3, 7], dtype=torch.long)
    inter_lags = torch.tensor([2, 5], dtype=torch.long)

    reg1 = torch.randint(0, 2, (n,), generator=gen)
    reg2 = (1 - reg1) if apply_shift else reg1.clone()
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = (1 - rule1) if apply_shift else rule1.clone()

    cue = torch.zeros(n, T, 2)
    oh1 = torch.nn.functional.one_hot(reg1, 2).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.43 * oh1
    rcue = torch.zeros(n, T, 2)
    r1 = torch.nn.functional.one_hot(rule1, 2).float()
    rcue[:, 0] = 2.2 * r1
    rcue[:, 1] = 1.43 * r1
    if apply_shift:
        oh2 = torch.nn.functional.one_hot(reg2, 2).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        r2 = torch.nn.functional.one_hot(rule2, 2).float()
        rcue[:, shift] = 2.5 * r2
        rcue[:, shift + 1] = 1.75 * r2

    x_sym = P[s] + 0.25 * torch.randn(n, T, 6, generator=gen)
    distract = 0.28 * torch.randn(n, T, 4, generator=gen)
    lag_idx = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)

    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        lag_idx[:, t] = reg
        dt1 = active_lags[reg]
        dt2 = inter_lags[reg]
        src1 = (t - dt1).clamp(min=0)
        src2 = (t - dt2).clamp(min=0)
        s1 = s.gather(1, src1.unsqueeze(1)).squeeze(1)
        s2 = s.gather(1, src2.unsqueeze(1)).squeeze(1)

        # Coherent interfering echo on the exact same 6 symbol channels
        if t >= 2:
            x_sym[:, t] = x_sym[:, t] + 0.65 * P[s2]
        if apply_shift and t >= shift:
            dt1_old = active_lags[reg1]
            src_old = (t - dt1_old).clamp(min=0)
            s_old = s.gather(1, src_old.unsqueeze(1)).squeeze(1)
            decay = math.exp(-0.15 * float(t - shift))
            x_sym[:, t] = x_sym[:, t] + (0.70 * decay) * P[s_old]

        Y[:, t] = torch.where(rl == 0, (s[:, t] - s1) % 4, (s[:, t] + s1) % 4)

    X = torch.cat([x_sym, cue, rcue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_task_wa_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_crosstalk_erasure_stream(2048, 801, apply_shift=False)
    Xh, Yh, _ = gen_crosstalk_erasure_stream(2048, 802, apply_shift=True)
    Xv, Yv, Lv = gen_crosstalk_erasure_stream(512, 803, apply_shift=True)
    Xt, Yt, Lt = gen_crosstalk_erasure_stream(1024, 804, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 14,
        "d_out": 4,
        "T": 20,
        "l_buf": 12,
        "shift": 10,
        "lags": (3, 7),
    }


# ------------------------------------------------------------------ Task W-B
def gen_delayed_xor_parity_stream(
    n: int,
    seed: int,
    T: int = 20,
    shift: int = 10,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Task W-B: Continuous noisy bipolar pulses s_t in {-1, +1}^2 + noise;
    target output is sign(s_{t,0} * s_{t-DeltaTa, 0} * s_{t-DeltaTb, 1})
    where lag pair (DeltaTa, DeltaTb) switches mid-stream at t=10 among
    {(2, 5), (3, 8), (4, 9)}.
    d_in = 2 (pulses) + 3 (pair cue) + 5 (distractor) = 10, d_out = 2.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    s = (torch.randint(0, 2, (n, T, 2), generator=gen).float() * 2.0) - 1.0
    x_pulse = s + 0.25 * torch.randn(n, T, 2, generator=gen)
    distract = 0.28 * torch.randn(n, T, 5, generator=gen)

    pairs_a = torch.tensor([2, 3, 4], dtype=torch.long)
    pairs_b = torch.tensor([5, 8, 9], dtype=torch.long)

    reg1 = torch.randint(0, 3, (n,), generator=gen)
    if apply_shift:
        off = torch.randint(1, 3, (n,), generator=gen)
        reg2 = (reg1 + off) % 3
    else:
        reg2 = reg1.clone()

    cue = torch.zeros(n, T, 3)
    oh1 = torch.nn.functional.one_hot(reg1, 3).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.43 * oh1
    if apply_shift:
        oh2 = torch.nn.functional.one_hot(reg2, 3).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        distract[:, shift] *= 2.0

    lag_idx = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        lag_idx[:, t] = reg
        da = pairs_a[reg]
        db = pairs_b[reg]
        sa = (t - da).clamp(min=0)
        sb = (t - db).clamp(min=0)
        v_a = s[:, :, 0].gather(1, sa.unsqueeze(1)).squeeze(1)
        v_b = s[:, :, 1].gather(1, sb.unsqueeze(1)).squeeze(1)
        prod = s[:, t, 0] * v_a * v_b
        Y[:, t] = (prod > 0.0).long()

    X = torch.cat([x_pulse, cue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_task_wb_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_delayed_xor_parity_stream(2048, 901, apply_shift=False)
    Xh, Yh, _ = gen_delayed_xor_parity_stream(2048, 902, apply_shift=True)
    Xv, Yv, Lv = gen_delayed_xor_parity_stream(512, 903, apply_shift=True)
    Xt, Yt, Lt = gen_delayed_xor_parity_stream(1024, 904, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 10,
        "d_out": 2,
        "T": 20,
        "l_buf": 12,
        "shift": 10,
        "lags": (2, 3, 4),
    }


# ------------------------------------------------------------------ Task W-C
_DIGIT_CACHE_V6: Dict[str, Tuple] = {}


def _load_digit_splits():
    if "splits" in _DIGIT_CACHE_V6:
        return _DIGIT_CACHE_V6["splits"]
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=600, stratify=y, random_state=0)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=300, stratify=yrest, random_state=0)
    _DIGIT_CACHE_V6["splits"] = (Xtr, ytr, Xva, yva, Xte, yte)
    return _DIGIT_CACHE_V6["splits"]


def _superposed_scan_sequences(imgs: np.ndarray, labels: np.ndarray, seed: int, T: int = 22) -> torch.Tensor:
    """
    Superposes a target digit scanline (cadence 0 or 1, indicated by cue channels)
    and a 0.85x amplitude distractor digit at the shifted cadence on the exact same
    8 pixel channels. d_in = 8 (pixels) + 2 (cadence cue) + 2 (noise) = 12.
    """
    rs = np.random.RandomState(seed)
    n = imgs.shape[0]
    X = np.zeros((n, T, 12), dtype=np.float32)
    X[:, :, :8] = 0.14 * rs.randn(n, T, 8)
    X[:, :, 10:] = 0.18 * rs.randn(n, T, 2)

    cad_a = [0, 2, 4, 6, 12, 14, 16, 18]
    cad_b = [1, 3, 5, 7, 13, 15, 17, 19]

    for i in range(n):
        # Pick distractor with different label
        j = rs.randint(0, n)
        if n > 1 and labels[j] == labels[i]:
            j = (j + 1) % n
        target_cad = rs.randint(0, 2)
        t_times = cad_a if target_cad == 0 else cad_b
        d_times = cad_b if target_cad == 0 else cad_a

        # Cue pulses at start and mid-stream
        X[i, 0, 8 + target_cad] = 2.0
        X[i, 1, 8 + target_cad] = 1.4
        X[i, 10, 8 + target_cad] = 2.0
        X[i, 11, 8 + target_cad] = 1.4

        for r, tt in enumerate(t_times):
            X[i, tt, :8] += imgs[i, r] + 0.08 * rs.randn(8)
        for r, dt in enumerate(d_times):
            X[i, dt, :8] += 0.85 * imgs[j, r]
    return torch.from_numpy(X)


def get_task_wc_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xtr, ytr, Xva, yva, Xte, yte = _load_digit_splits()
    tr_x = torch.cat([_superposed_scan_sequences(Xtr, ytr, 100 + k) for k in range(3)])
    tr_y = torch.from_numpy(np.concatenate([ytr] * 3))
    va_x = torch.cat([_superposed_scan_sequences(Xva, yva, 200 + k) for k in range(2)])
    va_y = torch.from_numpy(np.concatenate([yva] * 2))
    ts_x = torch.cat([_superposed_scan_sequences(Xte, yte, 300 + k) for k in range(2)])
    ts_y = torch.from_numpy(np.concatenate([yte] * 2))
    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=1024),
        "test": FastTensorDataLoader(ts_x, ts_y, batch_size=1024),
        "d_in": 12,
        "d_out": 10,
        "T": 22,
        "l_buf": 12,
    }


# ------------------------------------------------------------------ Composite Showdown Stream
def gen_showdown_stream(
    n: int,
    seed: int,
    lags: Tuple[int, int, int] = (2, 5, 9),
    T: int = 20,
    shift: int = 10,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Composite Showdown Stream (Exp 28 & Exp 29, T=20, L_buf=12, d_out=4):
    Combines rule switching + multi-lag switching (DeltaT in {2, 5, 9})
    + coherent mid-stream crosstalk echo at switch t=10.
    d_in = 6 (sym) + 3 (lag cue) + 2 (rule cue) + 5 (distract) = 16.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)
    x_sym = P[s] + 0.30 * torch.randn(n, T, 6, generator=gen)
    distract = 0.30 * torch.randn(n, T, 5, generator=gen)

    reg1 = torch.randint(0, 3, (n,), generator=gen)
    if apply_shift:
        off = torch.randint(1, 3, (n,), generator=gen)
        reg2 = (reg1 + off) % 3
    else:
        reg2 = reg1.clone()
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = (1 - rule1) if apply_shift else rule1.clone()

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
        distract[:, shift] *= 2.4

    lag_vals = torch.tensor(lags, dtype=torch.long)
    lag_idx = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)

    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        lag_idx[:, t] = reg
        lt = lag_vals[reg]
        src = (t - lt).clamp(min=0)
        s_src = s.gather(1, src.unsqueeze(1)).squeeze(1)

        # Mild background echo + coherent mid-stream crosstalk echo at switch t >= shift
        if t >= 3:
            alt = (t - lag_vals[(reg + 1) % 3]).clamp(min=0)
            s_alt = s.gather(1, alt.unsqueeze(1)).squeeze(1)
            x_sym[:, t] = x_sym[:, t] + 0.35 * P[s_alt]
        if apply_shift and t >= shift:
            src_old = (t - lag_vals[reg1]).clamp(min=0)
            s_old = s.gather(1, src_old.unsqueeze(1)).squeeze(1)
            decay = math.exp(-0.18 * float(t - shift))
            x_sym[:, t] = x_sym[:, t] + (0.65 * decay) * P[s_old]

        Y[:, t] = torch.where(rl == 0, (s[:, t] - s_src) % 4, (s[:, t] + s_src) % 4)

    X = torch.cat([x_sym, cue, rcue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_showdown_stream_loaders(batch_size: int = 512, lags: Tuple[int, int, int] = (2, 5, 9)) -> Dict[str, object]:
    Xs, Ys, _ = gen_showdown_stream(2048, 1001, lags=lags, apply_shift=False)
    Xh, Yh, _ = gen_showdown_stream(2048, 1002, lags=lags, apply_shift=True)
    Xv, Yv, Lv = gen_showdown_stream(512, 1003, lags=lags, apply_shift=True)
    Xt, Yt, Lt = gen_showdown_stream(1024, 1004, lags=lags, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv,
        "test_lags": Lt,
        "d_in": 16,
        "d_out": 4,
        "T": 20,
        "l_buf": 12,
        "shift": 10,
        "lags": lags,
    }


def get_task_v6_loaders(task_name: str, batch_size: int = 512) -> Dict[str, object]:
    if task_name in ("WA", "W-A", "crosstalk", "crosstalk_erasure_stream"):
        return get_task_wa_loaders(batch_size=batch_size)
    if task_name in ("WB", "W-B", "xor", "delayed_xor_parity_stream"):
        return get_task_wb_loaders(batch_size=batch_size)
    if task_name in ("WC", "W-C", "digits", "superposed_digits_stream"):
        return get_task_wc_loaders(batch_size=batch_size)
    if task_name in ("showdown", "composite", "composite_showdown"):
        return get_showdown_stream_loaders(batch_size=batch_size)
    raise ValueError(f"Unknown v6 task: {task_name}")
