"""
100% Offline Data Loaders (strictly reading `data/v5_cache/` with zero network calls)
and synthetic task generators for TNN-VIII (Part VIII, Experiments 37-41).
"""
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from .stats_v8 import CACHE_DIR


def verify_v5_cache_ready() -> Dict[str, Any]:
    mpath = CACHE_DIR / "manifest.json"
    if not mpath.exists():
        raise FileNotFoundError(
            f"Offline cache manifest not found: {mpath}. Run experiments/prepare_v5_datasets.py while online."
        )
    manifest = json.loads(mpath.read_text(encoding="utf-8"))
    for ds_name, info in manifest["datasets"].items():
        for fname in info["files"]:
            fp = CACHE_DIR / fname
            if not fp.exists():
                raise FileNotFoundError(f"Missing cached file {fp} for dataset {ds_name}")
    return manifest


# ==============================================================================
# 1. Real Dataset Loaders (WikiText-2, UCI-HAR, ECG5000)
# ==============================================================================

def load_wikitext2_sequences(
    seq_len: int = 256,
    n_train: int = 4096,
    n_val: int = 512,
    n_test: int = 512,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Loads pre-cached WikiText-2 UTF-8 byte arrays (`vocab_size = 256`) and extracts
    disjoint input/target windows of length `seq_len` (`x = s[:-1]`, `y = s[1:]` of length `seq_len`).
    """
    npz_path = CACHE_DIR / "wikitext2_bytes.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")
    d = np.load(npz_path)

    def _slice_split(arr: np.ndarray, n_seq: int, rng: np.random.Generator, deterministic_stride: bool) -> Tuple[torch.Tensor, torch.Tensor]:
        L = seq_len + 1
        max_start = len(arr) - L
        if max_start <= 0:
            raise ValueError(f"WikiText-2 split length {len(arr)} too short for seq_len={seq_len}")
        if deterministic_stride:
            starts = np.linspace(0, max_start, num=n_seq, dtype=np.int64)
        else:
            starts = rng.integers(0, max_start, size=n_seq, dtype=np.int64)
        idx = starts[:, None] + np.arange(L, dtype=np.int64)[None, :]
        chunks = arr[idx]  # (n_seq, seq_len + 1)
        x = torch.from_numpy(chunks[:, :-1].astype(np.int64))
        y = torch.from_numpy(chunks[:, 1:].astype(np.int64))
        return x, y

    rng = np.random.default_rng(int(seed))
    x_tr, y_tr = _slice_split(d["train"], n_train, rng, deterministic_stride=False)
    x_va, y_va = _slice_split(d["val"], n_val, rng, deterministic_stride=True)
    x_te, y_te = _slice_split(d["test"], n_test, rng, deterministic_stride=True)
    return {
        "x_train": x_tr,
        "y_train": y_tr,
        "x_val": x_va,
        "y_val": y_va,
        "x_test": x_te,
        "y_test": y_te,
        "vocab_size": 256,
        "seq_len": int(seq_len),
    }


def load_uci_har_tensors(normalize: bool = True) -> Dict[str, Any]:
    """Loads UCI-HAR raw 9-axis Inertial Signals (N, 128, 9), 6 activity classes."""
    npz_path = CACHE_DIR / "uci_har_9ch_128.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")
    d = np.load(npz_path)
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
    X_va, y_va = d["X_val"].astype(np.float32), d["y_val"].astype(np.int64)
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)
    if normalize:
        mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
        X_tr = (X_tr - mu) / sd
        X_va = (X_va - mu) / sd
        X_te = (X_te - mu) / sd
    return {
        "X_train": torch.from_numpy(X_tr),
        "y_train": torch.from_numpy(y_tr),
        "X_val": torch.from_numpy(X_va),
        "y_val": torch.from_numpy(y_va),
        "X_test": torch.from_numpy(X_te),
        "y_test": torch.from_numpy(y_te),
        "T": int(X_tr.shape[1]),
        "C": int(X_tr.shape[2]),
        "n_classes": 6,
        "name": "UCI-HAR",
    }


def load_ecg5000_tensors(normalize: bool = True) -> Dict[str, Any]:
    """Loads ECG5000 raw heartbeat waveforms (N, 140, 1), 5 classes."""
    npz_path = CACHE_DIR / "ecg5000_140.npz"
    if not npz_path.exists():
        raise FileNotFoundError(f"Missing {npz_path}")
    d = np.load(npz_path)
    X_tr, y_tr = d["X_train"].astype(np.float32), d["y_train"].astype(np.int64)
    X_va, y_va = d["X_val"].astype(np.float32), d["y_val"].astype(np.int64)
    X_te, y_te = d["X_test"].astype(np.float32), d["y_test"].astype(np.int64)
    if normalize:
        mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
        X_tr = (X_tr - mu) / sd
        X_va = (X_va - mu) / sd
        X_te = (X_te - mu) / sd
    n_cls = int(d["n_classes"]) if "n_classes" in d else int(max(y_tr.max(), y_te.max()) + 1)
    return {
        "X_train": torch.from_numpy(X_tr),
        "y_train": torch.from_numpy(y_tr),
        "X_val": torch.from_numpy(X_va),
        "y_val": torch.from_numpy(y_va),
        "X_test": torch.from_numpy(X_te),
        "y_test": torch.from_numpy(y_te),
        "T": int(X_tr.shape[1]),
        "C": int(X_tr.shape[2]),
        "n_classes": n_cls,
        "name": "ECG5000",
    }


# ==============================================================================
# 2. Task WF-A: Stateful MQAR-Overwrite (T=256, V=64)
# ==============================================================================

def gen_wfa_mqar_overwrite(
    n_samples: int,
    seq_len: int = 256,
    n_keys: int = 4,
    n_overwrites: int = 2,
    n_vocab_keys: int = 16,
    n_vocab_vals: int = 16,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Stateful Multi-Query Associative Recall with Overwrite (T=256, V=64):
      - Tokens 0..(n_vocab_keys-1)   : Keys (default 16 distinct keys)
      - Tokens 24..(24+n_vocab_vals-1): Values (default 16 distinct values, chance = 6.25%)
      - Tokens 48..59: 12 Filler tokens
      - 60: ASSIGN, 61: OVERWRITE, 62: QUERY, 63: PAD
    Each sequence writes `n_keys` initial (key, ASSIGN, val) facts early (t < 38% T),
    overwrites `n_overwrites` of them in mid-stream (42%..74% T), and queries all
    `n_keys` keys at the tail (t >= 78% T) in random order.
    Designed to be called ONLINE with a fresh epoch seed every epoch so models cannot
    memorize fixed sequences and must learn true binding + overwrite circuits.
    """
    rng = np.random.default_rng(int(seed))
    ASSIGN, OVERWRITE, QUERY = 60, 61, 62
    x = rng.integers(48, 60, size=(n_samples, seq_len), dtype=np.int64)
    y_target = np.full((n_samples, seq_len), -100, dtype=np.int64)
    stale_target = np.full((n_samples, seq_len), -100, dtype=np.int64)
    is_ovw = np.zeros((n_samples, seq_len), dtype=np.bool_)

    init_end = int(seq_len * 0.38)
    ovw_start = int(seq_len * 0.42)
    ovw_end = int(seq_len * 0.74)
    qry_start = int(seq_len * 0.78)

    init_step = max(4, (init_end - 4) // n_keys)
    ovw_step = max(4, (ovw_end - ovw_start - 4) // max(1, n_overwrites))
    qry_step = max(3, (seq_len - qry_start - 3) // n_keys)

    val_lo = 24
    val_hi = 24 + int(n_vocab_vals)

    for i in range(n_samples):
        keys = rng.choice(int(n_vocab_keys), size=n_keys, replace=False)
        vals_init = rng.integers(val_lo, val_hi, size=n_keys)
        latest = {int(k): int(v) for k, v in zip(keys, vals_init)}
        stale_map: Dict[int, int] = {}

        # Write initial facts: [ASSIGN, k, v] (key directly adjacent to value for clean induction heads)
        for j, (k, v) in enumerate(zip(keys, vals_init)):
            pos = 2 + j * init_step + int(rng.integers(0, max(1, init_step - 3)))
            if pos + 2 < init_end:
                x[i, pos] = ASSIGN
                x[i, pos + 1] = k
                x[i, pos + 2] = v

        # Overwrite specified keys with guaranteed different values: [OVERWRITE, k, new_v]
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

        # Query all keys at the tail: [QUERY, k, latest[k]] -> predict latest[k] at k position (pos + 1)
        q_order = rng.permutation(keys)
        for j, k in enumerate(q_order):
            k_int = int(k)
            pos = qry_start + j * qry_step
            if pos + 2 < seq_len:
                x[i, pos] = QUERY
                x[i, pos + 1] = k_int
                x[i, pos + 2] = latest[k_int]
                # Causal next-token target at `pos + 1` (seeing `QUERY, k`) is `latest[k]`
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


# ==============================================================================
# 3. Task WF-B: Noisy Needle-in-a-Haystack + 2x/4x Length Extrapolation
# ==============================================================================

def gen_wfb_noisy_niah(
    n_samples: int,
    seq_len: int = 128,
    n_decoys: int = 4,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    Noisy Needle-in-a-Haystack (V=64):
      - 0..15  : 16 Keys
      - 16..31 : 16 Values
      - 32..59 : 28 Haystack noise tokens (with structured burst repeats)
      - 60     : NEEDLE_TAG (true fact marker)
      - 61     : DECOY_TAG (adversarial interference using same or distractor keys)
      - 62     : QUERY_TAG
    Target is predicted at the final token (`seq_len - 1`, after `QUERY_TAG, target_key`).
    """
    rng = np.random.default_rng(int(seed))
    NEEDLE_TAG, DECOY_TAG, QUERY_TAG = 60, 61, 62
    x = rng.integers(32, 60, size=(n_samples, seq_len), dtype=np.int64)
    y = np.zeros(n_samples, dtype=np.int64)
    decoy_vals = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        # Add bursty periodic noise segments to stress standard softmax attention
        for _ in range(3):
            b_start = int(rng.integers(0, max(1, seq_len - 16)))
            tok = int(rng.integers(32, 60))
            x[i, b_start : b_start + 5] = tok

        k_true = int(rng.integers(0, 16))
        v_true = int(rng.integers(16, 32))
        v_decoy_same = int(rng.integers(16, 32))
        while v_decoy_same == v_true:
            v_decoy_same = int(rng.integers(16, 32))

        # Place needle between 5% and 70% of sequence length
        lo = max(2, int(seq_len * 0.05))
        hi = max(lo + 4, int(seq_len * 0.70))
        n_pos = int(rng.integers(lo, hi))

        # Place adversarial decoys (2 sharing the exact target key with wrong value!)
        used = set(range(n_pos - 2, n_pos + 5))
        for d_idx in range(n_decoys):
            for _ in range(20):
                dp = int(rng.integers(2, seq_len - 8))
                if dp not in used and (dp + 2) not in used:
                    used.update(range(dp - 1, dp + 4))
                    x[i, dp] = DECOY_TAG
                    if d_idx < 2:
                        x[i, dp + 1] = k_true
                        x[i, dp + 2] = v_decoy_same
                    else:
                        x[i, dp + 1] = int(rng.integers(0, 16))
                        x[i, dp + 2] = int(rng.integers(16, 32))
                    break

        # Insert true needle (guaranteed not overwritten)
        x[i, n_pos] = NEEDLE_TAG
        x[i, n_pos + 1] = k_true
        x[i, n_pos + 2] = v_true

        # Query at tail: x[:, -2] = QUERY_TAG, x[:, -1] = k_true -> predict v_true (0..15 shifted)
        x[i, seq_len - 2] = QUERY_TAG
        x[i, seq_len - 1] = k_true
        y[i] = v_true - 16
        decoy_vals[i] = v_decoy_same - 16

    return {
        "x": torch.from_numpy(x),
        "y": torch.from_numpy(y),
        "decoy_y": torch.from_numpy(decoy_vals),
        "vocab_size": 64,
        "n_classes": 16,
        "seq_len": int(seq_len),
    }


# ==============================================================================
# 4. Exp 39: Multi-Domain Mixed Sequence Task (4 Distinct Latent Domains, T=128)
# ==============================================================================

def gen_exp39_multidomain(
    n_samples: int,
    seq_len: int = 128,
    seed: int = 42,
) -> Dict[str, torch.Tensor]:
    """
    4-domain mixed byte-vocab (V=256) next-token task designed to test expert
    specialization, load-balance entropy, Gini, and expert crash resilience:
      Domain 0: Real WikiText-2 natural prose bytes
      Domain 1: Modular arithmetic recurrence (a_t = (a_{t-1} + step) mod 32 + 128)
      Domain 2: Bracketed code-like structured grammar (nested (), [], {} + identifiers)
      Domain 3: Periodic copy-with-shift stream (period-16 byte echo with +1 offset)
    """
    wt2 = np.load(CACHE_DIR / "wikitext2_bytes.npz")["train"]
    rng = np.random.default_rng(int(seed))
    L = seq_len + 1
    chunks = np.zeros((n_samples, L), dtype=np.int64)
    domains = np.zeros(n_samples, dtype=np.int64)

    for i in range(n_samples):
        dom = i % 4
        domains[i] = dom
        if dom == 0:
            st = int(rng.integers(0, len(wt2) - L - 1))
            chunks[i] = wt2[st : st + L].astype(np.int64)
        elif dom == 1:
            start_v = int(rng.integers(0, 32))
            step = int(rng.integers(1, 7))
            vals = [(start_v + t * step) % 32 + 128 for t in range(L)]
            chunks[i] = np.array(vals, dtype=np.int64)
        elif dom == 2:
            # Structured balanced token templates in ASCII 33..125
            pairs = [(40, 41), (91, 93), (123, 125)]  # (), [], {}
            seq: List[int] = []
            while len(seq) < L:
                op, cl = pairs[int(rng.integers(0, 3))]
                ident = int(rng.integers(97, 115))
                dig = int(rng.integers(48, 58))
                seq.extend([op, ident, 61, dig, 44, ident, cl, 59])
            chunks[i] = np.array(seq[:L], dtype=np.int64)
        else:
            period = 16
            base = rng.integers(160, 224, size=period, dtype=np.int64)
            seq_arr = np.zeros(L, dtype=np.int64)
            for t in range(L):
                cyc = t // period
                seq_arr[t] = 160 + ((base[t % period] - 160 + cyc) % 64)
            chunks[i] = seq_arr

    return {
        "x": torch.from_numpy(chunks[:, :-1]),
        "y": torch.from_numpy(chunks[:, 1:]),
        "domains": torch.from_numpy(domains),
        "vocab_size": 256,
        "seq_len": int(seq_len),
    }


def make_loader(
    tensors: Sequence[torch.Tensor],
    batch_size: int,
    shuffle: bool,
    seed: int = 42,
) -> DataLoader:
    ds = TensorDataset(*tensors)
    g = torch.Generator()
    g.manual_seed(int(seed))
    return DataLoader(
        ds,
        batch_size=int(batch_size),
        shuffle=shuffle,
        generator=g if shuffle else None,
        drop_last=False,
    )
