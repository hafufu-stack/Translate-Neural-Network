"""
Benchmarks for Experiment 42 (Part IX-A / TNN-IX):
  - Task A1: Online MQAR-Overwrite Standard (T=128, 4 keys / 2 overwrites, n=16 seeds)
  - Task A2: Online MQAR-Overwrite Hard Out-of-Window (T=256, 6 keys / 3 overwrites,
             ALL initial facts AND ALL overwrites strictly outside W=32 local window, n=8 seeds)
  - Task B : Noisy NIAH Length Extrapolation (train T=128 -> eval T=128..1024, n=5 seeds)
  - Task C : Offline Cached WikiText-2 Natural Prose (T=256, n=5 seeds)
"""
from typing import Dict, List

import numpy as np
import torch

from src.tnn_v8.datasets_v8 import (
    gen_wfa_mqar_overwrite,
    gen_wfb_noisy_niah,
    load_wikitext2_sequences,
    make_loader,
    verify_v5_cache_ready,
)

SEEDS_16: List[int] = [
    42, 137, 256, 512, 777, 1024, 1337, 2026,
    4096, 8192, 111, 222, 333, 444, 555, 666,
]

TASK_A1_CFG = {
    "seq_len": 128,
    "n_keys": 4,
    "n_overwrites": 2,
    "n_vocab_keys": 12,
    "n_vocab_vals": 12,
}

TASK_A2_CFG = {
    "seq_len": 256,
    "n_keys": 6,
    "n_overwrites": 3,
    "n_vocab_keys": 16,
    "n_vocab_vals": 16,
}


def gen_a1_mqar_standard(n_samples: int, seed: int = 42) -> Dict[str, torch.Tensor]:
    """Exact match to Exp 37 WF-A online MQAR-Overwrite (T=128, 4 keys / 2 overwrites)."""
    return gen_wfa_mqar_overwrite(n_samples=n_samples, seed=seed, **TASK_A1_CFG)


def gen_a2_mqar_hard_oow(
    n_samples: int,
    seed: int = 42,
    seq_len: int = 256,
    n_keys: int = 6,
    n_overwrites: int = 3,
    n_vocab_keys: int = 16,
    n_vocab_vals: int = 16,
) -> Dict[str, torch.Tensor]:
    """
    Hard Online MQAR-Overwrite (T=256, 6 keys / 3 overwrites, 16 keys / 16 vals):
    Enforces a strict out-of-window gap (> W=32) between ALL write/overwrite positions
    and ALL query positions:
      - Initial writes : t in [2, 87]     (distance to earliest query >= 118 >> W=32)
      - Overwrites     : t in [100, 160]  (distance to earliest query >= 45  >  W=32)
      - Queries        : t in [206, 254]
    Consequently, W=32 local attention cannot see ANY initial or overwritten value;
    100% of both retention and destructive overwriting must flow through the O(1) state.
    """
    rng = np.random.default_rng(int(seed))
    ASSIGN, OVERWRITE, QUERY = 60, 61, 62
    x = rng.integers(48, 60, size=(n_samples, seq_len), dtype=np.int64)
    y_target = np.full((n_samples, seq_len), -100, dtype=np.int64)
    stale_target = np.full((n_samples, seq_len), -100, dtype=np.int64)
    is_ovw = np.zeros((n_samples, seq_len), dtype=np.bool_)

    init_end = 90
    ovw_start = 100
    ovw_end = 164
    qry_start = 206  # guarantees min gap from last overwrite (<=163) to first query (>=207) is >=44 > 32

    init_step = max(4, (init_end - 4) // n_keys)
    ovw_step = max(4, (ovw_end - ovw_start - 4) // max(1, n_overwrites))
    qry_step = max(3, (seq_len - qry_start - 2) // n_keys)

    val_lo = 24
    val_hi = 24 + int(n_vocab_vals)

    for i in range(n_samples):
        keys = rng.choice(int(n_vocab_keys), size=n_keys, replace=False)
        vals_init = rng.integers(val_lo, val_hi, size=n_keys)
        latest = {int(k): int(v) for k, v in zip(keys, vals_init)}
        stale_map: Dict[int, int] = {}

        for j, (k, v) in enumerate(zip(keys, vals_init)):
            pos = 2 + j * init_step + int(rng.integers(0, max(1, init_step - 3)))
            if pos + 2 < init_end:
                x[i, pos] = ASSIGN
                x[i, pos + 1] = k
                x[i, pos + 2] = v

        ovw_indices = rng.choice(n_keys, size=n_overwrites, replace=False)
        for j, idx in enumerate(ovw_indices):
            k = int(keys[idx])
            old_v = latest[k]
            new_v = int(rng.integers(val_lo, val_hi))
            while new_v == old_v:
                new_v = int(rng.integers(val_lo, val_hi))
            pos = ovw_start + j * ovw_step + int(rng.integers(0, max(1, ovw_step - 3)))
            if pos + 2 < ovw_end:
                x[i, pos] = OVERWRITE
                x[i, pos + 1] = k
                x[i, pos + 2] = new_v
                stale_map[k] = old_v
                latest[k] = new_v

        q_order = rng.permutation(keys)
        for j, k in enumerate(q_order):
            k_int = int(k)
            pos = qry_start + j * qry_step
            if pos + 2 < seq_len:
                x[i, pos] = QUERY
                x[i, pos + 1] = k_int
                x[i, pos + 2] = latest[k_int]
                y_target[i, pos + 1] = latest[k_int]
                if k_int in stale_map:
                    stale_target[i, pos + 1] = stale_map[k_int]
                    is_ovw[i, pos + 1] = True

    return {
        "x": torch.from_numpy(x),
        "y_target": torch.from_numpy(y_target),
        "stale_target": torch.from_numpy(stale_target),
        "is_overwrite": torch.from_numpy(is_ovw),
        "vocab_size": 64,
        "seq_len": int(seq_len),
    }


__all__ = [
    "SEEDS_16",
    "TASK_A1_CFG",
    "TASK_A2_CFG",
    "gen_a1_mqar_standard",
    "gen_a2_mqar_hard_oow",
    "gen_wfb_noisy_niah",
    "load_wikitext2_sequences",
    "make_loader",
    "verify_v5_cache_ready",
]
