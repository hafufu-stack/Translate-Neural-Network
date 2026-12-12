"""
Benchmarks and 5-seed paired statistical testing utilities for TNN v3 (Exp 17-20).
"""
import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from src.tnn.benchmarks import FastTensorDataLoader


def generate_polychronous_tempo_stream(
    n_episodes: int = 4096,
    seq_len: int = 16,
    shift_step: int = 8,
    lags: Tuple[int, int, int] = (2, 4, 7),
    seed: int = 301,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Variable-Tempo Polychronous Binding Stream (Exp 18 / 19):
      - Input X: (n_episodes, seq_len, 16)
          [0:4]   a_t ~ N(0, I_4)   (key/past wave source)
          [4:8]   b_t ~ N(0, I_4)   (current query/partner wave)
          [8:11]  3-class tempo cue selecting lag l in {2, 4, 7}
                  presented at t=0,1 and (on shift) t=shift_step, shift_step+1
          [11:16] 5D distractor noise 0.50 * N(0, I_5)
      - Target Y: (n_episodes, seq_len) in {0, 1, 2, 3}
          Bit 0 (Delayed Coincidence):
              a_{t - l, 0} * b_{t, 0} + a_{t - l, 1} * b_{t, 1} > 0
          Bit 1 (Non-Commutative Temporal Order / Antisymmetric Cross-Product):
              a_{t - l, 2} * b_{t, 3} - a_{t - l, 3} * b_{t, 2} > 0
      - Also returns lag_seq: (n_episodes, seq_len) integer lag index in {0, 1, 2}.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)

    a = torch.randn(n_episodes, seq_len, 4, generator=gen)
    b = torch.randn(n_episodes, seq_len, 4, generator=gen)
    distract = 0.50 * torch.randn(n_episodes, seq_len, 5, generator=gen)

    reg1 = torch.randint(0, 3, (n_episodes,), generator=gen)
    if apply_shift:
        off = torch.randint(1, 3, (n_episodes,), generator=gen)
        reg2 = (reg1 + off) % 3
    else:
        reg2 = reg1.clone()

    cue = torch.zeros(n_episodes, seq_len, 3)
    oh1 = torch.nn.functional.one_hot(reg1, num_classes=3).float() * 2.2
    cue[:, 0, :] = oh1
    cue[:, 1, :] = oh1 * 0.65
    if apply_shift:
        oh2 = torch.nn.functional.one_hot(reg2, num_classes=3).float() * 2.5
        cue[:, shift_step, :] = oh2
        cue[:, min(seq_len - 1, shift_step + 1), :] = oh2 * 0.70
        distract[:, shift_step, :] *= 2.2

    Y = torch.zeros(n_episodes, seq_len, dtype=torch.long)
    lag_id = torch.zeros(n_episodes, seq_len, dtype=torch.long)
    for t in range(seq_len):
        reg = reg1 if t < shift_step else reg2
        lag_id[:, t] = reg
        b0 = torch.zeros(n_episodes, dtype=torch.long)
        b1 = torch.zeros(n_episodes, dtype=torch.long)
        for ri, lag in enumerate(lags):
            mr = (reg == ri)
            t_src = max(0, t - lag)
            at = a[mr, t_src, :]
            bt = b[mr, t, :]
            b0[mr] = ((at[:, 0] * bt[:, 0] + at[:, 1] * bt[:, 1]) > 0).long()
            b1[mr] = ((at[:, 2] * bt[:, 3] - at[:, 3] * bt[:, 2]) > 0).long()
        Y[:, t] = b0 + 2 * b1

    X = torch.cat([a, b, cue, distract], dim=-1)
    return X.float(), Y.long(), lag_id


def get_polychronous_tempo_loaders(
    n_train_each: int = 2560,
    n_val: int = 512,
    n_test: int = 1024,
    seq_len: int = 16,
    shift_step: int = 8,
    batch_size: int = 256,
) -> Dict[str, object]:
    Xs, Ys, _ = generate_polychronous_tempo_stream(n_train_each, seq_len, shift_step, seed=300, apply_shift=False)
    Xh, Yh, _ = generate_polychronous_tempo_stream(n_train_each, seq_len, shift_step, seed=301, apply_shift=True)
    Xv, Yv, Lv = generate_polychronous_tempo_stream(n_val, seq_len, shift_step, seed=302, apply_shift=True)
    Xt, Yt, Lt = generate_polychronous_tempo_stream(n_test, seq_len, shift_step, seed=303, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=batch_size),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=batch_size),
        "test_lags": Lt,
    }


def _two_sided_t_pvalue(t_val: float, df: int) -> float:
    """Exact two-sided Student-t p-value (uses scipy if installed, else numerical beta/t)."""
    try:
        from scipy import stats
        return float(stats.t.sf(abs(t_val), df) * 2.0)
    except Exception:
        # Exact analytical formula for small integer df (e.g., df=4 for 5 seeds)
        x = abs(t_val)
        if df == 4:
            u = x / math.sqrt(x * x + 4.0)
            cdf = 0.5 + 0.5 * u * (1.0 + 0.5 * (1.0 - u * u))
            return float(max(0.0, min(1.0, 2.0 * (1.0 - cdf))))
        # Normal approximation fallback
        return float(math.erfc(x / math.sqrt(2.0)))


def paired_stats(a: Sequence[float], b: Sequence[float]) -> Dict[str, float]:
    """Paired statistics for 5-seed comparisons (a vs b)."""
    aa = np.asarray(a, dtype=np.float64)
    bb = np.asarray(b, dtype=np.float64)
    diff = aa - bb
    n = len(diff)
    mean_d = float(diff.mean())
    sd_d = float(diff.std(ddof=1)) if n > 1 else 0.0
    if sd_d < 1e-12:
        t_stat = float("inf") if abs(mean_d) > 1e-12 else 0.0
        p_val = 0.0 if abs(mean_d) > 1e-12 else 1.0
    else:
        t_stat = float(mean_d / (sd_d / math.sqrt(n)))
        p_val = _two_sided_t_pvalue(t_stat, n - 1)
    wins = int((diff > 0).sum())
    return {
        "n": n,
        "mean_a": float(aa.mean()),
        "std_a": float(aa.std(ddof=0)),
        "mean_b": float(bb.mean()),
        "std_b": float(bb.std(ddof=0)),
        "mean_diff": mean_d,
        "std_diff": sd_d,
        "t_stat": t_stat,
        "p_val": p_val,
        "wins_a_gt_b": wins,
    }
