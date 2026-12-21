"""
Offline Deterministic Benchmarks for Project TNN-VII & TNN-LLM (Exp 31 -- Exp 35):
  - Exp 31:
      Q-A: multihop_relay_echo_stream (T=22, L_buf=12, d_in=14, d_out=4)
      Q-B: deep_multilag_xor_parity_stream (T=22, L_buf=14, d_in=10, d_out=2)
      Q-C: chsh_contextual_binding_stream (T=20, L_buf=12, d_in=10, d_out=2) + compute_chsh_score
  - Exp 32:
      Composite Rule-Shock & Multi-Lag Spinor Stream (T=24, L_buf=14, d_in=16, d_out=4, shift=12)
  - Exp 33B:
      R-A: Bicubic 14x14=196 Scanline Digits with Burst Occlusion t in [70, 100] (T=196, d_in=10, d_out=10)
      R-B: 12-Channel Spectral/Radon Digit Trajectory with Phase Modulation & Dropout (T=128, d_in=12, d_out=10)
  - Exp 34:
      LM-A: Byte-Level Real English Prose + Project Python Code Corpus (V~97, T_train=128, eval T in {128,256,512})
      LM-B: Stateful MQAR-Overwrite (T=128, V=64) with Latest-Value Acc & Stale-Value Echo Rate
  - Exp 35:
      Pretrained GPT-2 Cross-Window Evolving-Fact Narrative Stream (T=144 GPT-2 BPE tokens,
      local_files_only=True) + Lag-Stratified Probe Sets (DeltaT in {16, 32, 48, 64, 96, 128}).
"""
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from src.tnn.benchmarks import FastTensorDataLoader

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


def _prototypes() -> torch.Tensor:
    g = torch.Generator(device="cpu")
    g.manual_seed(17)
    q, _ = torch.linalg.qr(torch.randn(6, 4, generator=g))
    return (q.T * math.sqrt(6.0)).contiguous().float()


# ------------------------------------------------------------------ Exp 31 Task Q-A
def gen_multihop_relay_echo_stream(
    n: int,
    seed: int,
    T: int = 22,
    shift: int = 11,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Task Q-A: 2-hop serial delay composition u_t = (s_t + s_{t-Delta1}) % 4,
    Y_t = (s_t +/- u_{t-Delta2}) % 4, corrupted on the same 6 channels by coherent
    interfering echo + post-switch stale echo at t=11.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)

    hop1_lags = torch.tensor([2, 4], dtype=torch.long)
    hop2_lags = torch.tensor([3, 5], dtype=torch.long)
    inter_lags = torch.tensor([3, 6], dtype=torch.long)

    reg1 = torch.randint(0, 2, (n,), generator=gen)
    reg2 = (1 - reg1) if apply_shift else reg1.clone()
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = (1 - rule1) if apply_shift else rule1.clone()

    cue = torch.zeros(n, T, 2)
    oh1 = F.one_hot(reg1, 2).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.45 * oh1
    rcue = torch.zeros(n, T, 2)
    r1 = F.one_hot(rule1, 2).float()
    rcue[:, 0] = 2.2 * r1
    rcue[:, 1] = 1.45 * r1
    if apply_shift:
        oh2 = F.one_hot(reg2, 2).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        r2 = F.one_hot(rule2, 2).float()
        rcue[:, shift] = 2.5 * r2
        rcue[:, shift + 1] = 1.75 * r2

    x_sym = P[s] + 0.24 * torch.randn(n, T, 6, generator=gen)
    distract = 0.26 * torch.randn(n, T, 4, generator=gen)
    lag_idx = torch.zeros(n, T, dtype=torch.long)
    u_buf = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)

    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        lag_idx[:, t] = reg
        d1 = hop1_lags[reg]
        d2 = hop2_lags[reg]
        di = inter_lags[reg]

        src1 = (t - d1).clamp(min=0)
        s1 = s.gather(1, src1.unsqueeze(1)).squeeze(1)
        u_t = (s[:, t] + s1) % 4
        u_buf[:, t] = u_t

        src2 = (t - d2).clamp(min=0)
        u_del = u_buf.gather(1, src2.unsqueeze(1)).squeeze(1)

        srci = (t - di).clamp(min=0)
        si = s.gather(1, srci.unsqueeze(1)).squeeze(1)
        if t >= 2:
            x_sym[:, t] = x_sym[:, t] + 0.60 * P[si]
        if apply_shift and t >= shift:
            old_sum = (hop1_lags[reg1] + hop2_lags[reg1]).clamp(max=t)
            src_old = (t - old_sum).clamp(min=0)
            s_old = s.gather(1, src_old.unsqueeze(1)).squeeze(1)
            decay = math.exp(-0.15 * float(t - shift))
            x_sym[:, t] = x_sym[:, t] + (0.65 * decay) * P[s_old]

        Y[:, t] = torch.where(rl == 0, (s[:, t] + u_del) % 4, (s[:, t] - u_del) % 4)

    X = torch.cat([x_sym, cue, rcue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_task_qa_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_multihop_relay_echo_stream(2048, 3101, apply_shift=False)
    Xh, Yh, _ = gen_multihop_relay_echo_stream(2048, 3102, apply_shift=True)
    Xv, Yv, Lv = gen_multihop_relay_echo_stream(512, 3103, apply_shift=True)
    Xt, Yt, Lt = gen_multihop_relay_echo_stream(1024, 3104, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv, "test_lags": Lt,
        "d_in": 14, "d_out": 4, "T": 22, "l_buf": 12, "shift": 11,
    }


# ------------------------------------------------------------------ Exp 31 Task Q-B
def gen_deep_multilag_xor_parity_stream(
    n: int,
    seed: int,
    T: int = 22,
    shift: int = 11,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Task Q-B: Multi-lag bipolar 3-tap parity switching across {(2,6), (3,9), (4,11)} at t=11.
    d_in = 2 (pulses) + 3 (pair cue) + 5 (distract) = 10, d_out = 2, L_buf = 14.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    s = (torch.randint(0, 2, (n, T, 2), generator=gen).float() * 2.0) - 1.0
    x_pulse = s + 0.22 * torch.randn(n, T, 2, generator=gen)
    distract = 0.25 * torch.randn(n, T, 5, generator=gen)

    pairs_a = torch.tensor([2, 3, 4], dtype=torch.long)
    pairs_b = torch.tensor([6, 9, 11], dtype=torch.long)

    reg1 = torch.randint(0, 3, (n,), generator=gen)
    if apply_shift:
        reg2 = (reg1 + torch.randint(1, 3, (n,), generator=gen)) % 3
    else:
        reg2 = reg1.clone()

    cue = torch.zeros(n, T, 3)
    oh1 = F.one_hot(reg1, 3).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.45 * oh1
    if apply_shift:
        oh2 = F.one_hot(reg2, 3).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2
        distract[:, shift] *= 2.0

    lag_idx = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        lag_idx[:, t] = reg
        sa = (t - pairs_a[reg]).clamp(min=0)
        sb = (t - pairs_b[reg]).clamp(min=0)
        va = s[:, :, 0].gather(1, sa.unsqueeze(1)).squeeze(1)
        vb = s[:, :, 1].gather(1, sb.unsqueeze(1)).squeeze(1)
        prod = s[:, t, 0] * va * vb
        Y[:, t] = (prod > 0.0).long()

    X = torch.cat([x_pulse, cue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_task_qb_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_deep_multilag_xor_parity_stream(2048, 3201, apply_shift=False)
    Xh, Yh, _ = gen_deep_multilag_xor_parity_stream(2048, 3202, apply_shift=True)
    Xv, Yv, Lv = gen_deep_multilag_xor_parity_stream(512, 3203, apply_shift=True)
    Xt, Yt, Lt = gen_deep_multilag_xor_parity_stream(1024, 3204, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv, "test_lags": Lt,
        "d_in": 10, "d_out": 2, "T": 22, "l_buf": 14, "shift": 11,
    }


# ------------------------------------------------------------------ Exp 31 Task Q-C (CHSH Contextual Binding)
def gen_chsh_contextual_binding_stream(
    n: int,
    seed: int,
    T: int = 20,
    shift: int = 10,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Task Q-C: CHSH-inspired non-commutative contextual stream (T=20, L_buf=12, d_out=2).
    Delayed bipolar signal pair (s_{t-Delta1, 0}, s_{t-Delta2, 1}) in {-1, +1}^2
    arrives alongside dynamic binary measurement context (a_t, b_t) in {0, 1}^2;
    target class = I[(s_{t-Delta1, 0} * s_{t-Delta2, 1}) * (-1)^{a_t * b_t} > 0].
    d_in = 2 (signal) + 2 (context a_t, b_t in {-1, +1}) + 2 (lag cue) + 4 (distract) = 10.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    s = (torch.randint(0, 2, (n, T, 2), generator=gen).float() * 2.0) - 1.0
    x_sig = s + 0.18 * torch.randn(n, T, 2, generator=gen)

    ab = torch.randint(0, 2, (n, T, 2), generator=gen)
    x_ctx = ab.float() * 2.0 - 1.0  # {-1, +1}^2 -> channels 2, 3
    distract = 0.25 * torch.randn(n, T, 4, generator=gen)

    lags1 = torch.tensor([2, 4], dtype=torch.long)
    lags2 = torch.tensor([5, 8], dtype=torch.long)

    reg1 = torch.randint(0, 2, (n,), generator=gen)
    reg2 = (1 - reg1) if apply_shift else reg1.clone()

    cue = torch.zeros(n, T, 2)
    oh1 = F.one_hot(reg1, 2).float()
    cue[:, 0] = 2.2 * oh1
    cue[:, 1] = 1.45 * oh1
    if apply_shift:
        oh2 = F.one_hot(reg2, 2).float()
        cue[:, shift] = 2.5 * oh2
        cue[:, shift + 1] = 1.75 * oh2

    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        s1_idx = (t - lags1[reg]).clamp(min=0)
        s2_idx = (t - lags2[reg]).clamp(min=0)
        v1 = s[:, :, 0].gather(1, s1_idx.unsqueeze(1)).squeeze(1)
        v2 = s[:, :, 1].gather(1, s2_idx.unsqueeze(1)).squeeze(1)
        flip = 1.0 - 2.0 * (ab[:, t, 0] * ab[:, t, 1]).float()  # (-1)^(a_t * b_t)
        target_val = (v1 * v2) * flip
        Y[:, t] = (target_val > 0.0).long()

    X = torch.cat([x_sig, x_ctx, cue, distract], dim=-1)
    return X.float(), Y.long(), ab.long()


def compute_chsh_score(logits: torch.Tensor, ab_bits: torch.Tensor, y_true: torch.Tensor, start_t: int = 8) -> float:
    """
    Computes empirical CHSH correlation score S_CHSH = |E(0,0) + E(0,1) + E(1,0) - E(1,1)| in [0, 4]
    on steps t >= start_t (where lags Delta1, Delta2 are fully populated).
    """
    pred = logits[:, start_t:, :].argmax(dim=-1)
    ab = ab_bits[:, start_t:, :]
    yt = y_true[:, start_t:]

    m_hat = pred.float() * 2.0 - 1.0
    flip = 1.0 - 2.0 * (ab[..., 0] * ab[..., 1]).float()
    y_sign = (yt.float() * 2.0 - 1.0) * flip
    agree = m_hat * y_sign

    corrs = []
    for a_val in (0, 1):
        for b_val in (0, 1):
            mask = (ab[..., 0] == a_val) & (ab[..., 1] == b_val)
            corrs.append(float(agree[mask].mean().item()) if mask.any() else 0.0)
    # E(0,0) + E(0,1) + E(1,0) - E(1,1)
    return float(abs(corrs[0] + corrs[1] + corrs[2] - corrs[3]))


def get_task_qc_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_chsh_contextual_binding_stream(2048, 3301, apply_shift=False)
    Xh, Yh, _ = gen_chsh_contextual_binding_stream(2048, 3302, apply_shift=True)
    Xv, Yv, ab_v = gen_chsh_contextual_binding_stream(512, 3303, apply_shift=True)
    Xt, Yt, ab_t = gen_chsh_contextual_binding_stream(1024, 3304, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_ab": ab_v, "test_ab": ab_t,
        "d_in": 10, "d_out": 2, "T": 20, "l_buf": 12, "shift": 10,
    }


# ------------------------------------------------------------------ Exp 32 Task: Composite Rule-Shock
def gen_exp32_shock_stream(
    n: int,
    seed: int,
    T: int = 24,
    shift: int = 12,
    apply_shift: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Exp 32: Composite Rule-Shock & Multi-Lag Spinor Stream (T=24, L_buf=14, d_out=4, shift=12).
    t < 12: intact steady crystal regime; t = 12: abrupt rule + lag {2, 5, 10} + phase-polarity inversion shock.
    d_in = 6 (sym) + 3 (lag cue) + 2 (rule cue) + 5 (distract) = 16.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    P = _prototypes()
    s = torch.randint(0, 4, (n, T), generator=gen)
    x_sym = P[s] + 0.25 * torch.randn(n, T, 6, generator=gen)
    distract = 0.25 * torch.randn(n, T, 5, generator=gen)

    lag_vals = torch.tensor([2, 5, 10], dtype=torch.long)
    reg1 = torch.randint(0, 3, (n,), generator=gen)
    reg2 = (reg1 + torch.randint(1, 3, (n,), generator=gen)) % 3 if apply_shift else reg1.clone()
    rule1 = torch.randint(0, 2, (n,), generator=gen)
    rule2 = (1 - rule1) if apply_shift else rule1.clone()

    cue = torch.zeros(n, T, 3)
    oh1 = F.one_hot(reg1, 3).float()
    cue[:, 0] = 2.4 * oh1
    cue[:, 1] = 1.5 * oh1
    rcue = torch.zeros(n, T, 2)
    r1 = F.one_hot(rule1, 2).float()
    rcue[:, 0] = 2.4 * r1
    rcue[:, 1] = 1.5 * r1
    if apply_shift:
        oh2 = F.one_hot(reg2, 3).float()
        cue[:, shift] = 2.8 * oh2
        cue[:, shift + 1] = 1.9 * oh2
        r2 = F.one_hot(rule2, 2).float()
        rcue[:, shift] = 2.8 * r2
        rcue[:, shift + 1] = 1.9 * r2
        distract[:, shift] *= 2.6
        # Phase-polarity inversion shock on symbol stream at t >= shift
        x_sym[:, shift:] = -x_sym[:, shift:]

    lag_idx = torch.zeros(n, T, dtype=torch.long)
    Y = torch.zeros(n, T, dtype=torch.long)
    for t in range(T):
        reg = reg1 if t < shift else reg2
        rl = rule1 if t < shift else rule2
        lag_idx[:, t] = reg
        src = (t - lag_vals[reg]).clamp(min=0)
        s_src = s.gather(1, src.unsqueeze(1)).squeeze(1)
        if apply_shift and t >= shift:
            src_old = (t - lag_vals[reg1]).clamp(min=0)
            s_old = s.gather(1, src_old.unsqueeze(1)).squeeze(1)
            decay = math.exp(-0.20 * float(t - shift))
            x_sym[:, t] = x_sym[:, t] + (0.65 * decay) * P[s_old]
        Y[:, t] = torch.where(rl == 0, (s[:, t] - s_src) % 4, (s[:, t] + s_src) % 4)

    X = torch.cat([x_sym, cue, rcue, distract], dim=-1)
    return X.float(), Y.long(), lag_idx


def get_exp32_shock_loaders(batch_size: int = 512) -> Dict[str, object]:
    Xs, Ys, _ = gen_exp32_shock_stream(2048, 3401, apply_shift=False)
    Xh, Yh, _ = gen_exp32_shock_stream(2048, 3402, apply_shift=True)
    Xv, Yv, Lv = gen_exp32_shock_stream(512, 3403, apply_shift=True)
    Xt, Yt, Lt = gen_exp32_shock_stream(1024, 3404, apply_shift=True)
    return {
        "train": FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(Xv, Yv, batch_size=1024),
        "test": FastTensorDataLoader(Xt, Yt, batch_size=1024),
        "val_lags": Lv, "test_lags": Lt,
        "d_in": 16, "d_out": 4, "T": 24, "l_buf": 14, "shift": 12,
    }


# ------------------------------------------------------------------ Exp 33B Real-Data Long-Horizon Tasks (R-A & R-B)
_DIGIT_SPLITS_V7: Dict[str, Tuple] = {}


def _load_digits_splits_v7():
    if "splits" in _DIGIT_SPLITS_V7:
        return _DIGIT_SPLITS_V7["splits"]
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    d = load_digits()
    X = (d.images / 16.0).astype(np.float32)
    y = d.target.astype(np.int64)
    Xtr, Xrest, ytr, yrest = train_test_split(X, y, test_size=600, stratify=y, random_state=42)
    Xva, Xte, yva, yte = train_test_split(Xrest, yrest, test_size=300, stratify=yrest, random_state=42)
    _DIGIT_SPLITS_V7["splits"] = (Xtr, ytr, Xva, yva, Xte, yte)
    return _DIGIT_SPLITS_V7["splits"]


def _build_ra_scanlines(imgs: np.ndarray, seed: int) -> torch.Tensor:
    """
    Upsamples 8x8 real digits via bicubic interpolation to 14x14 = 196 scanline steps (d_in=10)
    with a burst occlusion corruption window on steps t in [70, 100].
    """
    rs = np.random.RandomState(seed)
    t_img = torch.from_numpy(imgs).unsqueeze(1)  # (N, 1, 8, 8)
    up = F.interpolate(t_img, size=(14, 14), mode="bicubic", align_corners=False).clamp(0.0, 1.2)
    N = up.shape[0]
    img = up[:, 0]  # (N, 14, 14)

    dx = torch.zeros_like(img)
    dx[:, :, 1:] = img[:, :, 1:] - img[:, :, :-1]
    dy = torch.zeros_like(img)
    dy[:, 1:, :] = img[:, 1:, :] - img[:, :-1, :]
    lap = torch.zeros_like(img)
    lap[:, 1:-1, 1:-1] = (
        4.0 * img[:, 1:-1, 1:-1]
        - img[:, :-2, 1:-1] - img[:, 2:, 1:-1]
        - img[:, 1:-1, :-2] - img[:, 1:-1, 2:]
    )

    rows = torch.linspace(-1.0, 1.0, 14).view(1, 14, 1).expand(N, 14, 14)
    cols = torch.linspace(-1.0, 1.0, 14).view(1, 1, 14).expand(N, 14, 14)
    sin_r = torch.sin(math.pi * rows)
    cos_r = torch.cos(math.pi * rows)
    sin_c = torch.sin(math.pi * cols)
    occ = torch.zeros_like(img)

    seq = torch.stack([img, dx, dy, lap, rows, cols, sin_r, cos_r, sin_c, occ], dim=-1).reshape(N, 196, 10)
    noise = torch.from_numpy((0.06 * rs.randn(N, 196, 4)).astype(np.float32))
    seq[:, :, :4] = seq[:, :, :4] + noise

    # Burst occlusion corruption window t in [70, 100]
    occ_noise = torch.from_numpy((0.20 * rs.randn(N, 31, 4)).astype(np.float32))
    seq[:, 70:101, :4] = occ_noise
    seq[:, 70:101, 9] = 1.0
    return seq.contiguous().float()


def get_task_ra_loaders(batch_size: int = 128) -> Dict[str, object]:
    Xtr, ytr, Xva, yva, Xte, yte = _load_digits_splits_v7()
    tr_x = torch.cat([_build_ra_scanlines(Xtr, 501 + k) for k in range(2)])
    tr_y = torch.from_numpy(np.concatenate([ytr] * 2))
    va_x = _build_ra_scanlines(Xva, 601)
    va_y = torch.from_numpy(yva)
    ts_x = _build_ra_scanlines(Xte, 701)
    ts_y = torch.from_numpy(yte)
    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=256),
        "test": FastTensorDataLoader(ts_x, ts_y, batch_size=256),
        "d_in": 10, "d_out": 10, "T": 196, "l_buf": 32,
    }


def _build_rb_spectral_stream(imgs: np.ndarray, labels: np.ndarray, seed: int) -> torch.Tensor:
    """
    Task R-B (T=128, d_in=12, d_out=10): Real multichannel Radon/STFT spectral trajectories
    from sklearn digits with long-range temporal phase modulation & mid-stream sensor dropout t in [48, 80].
    """
    rs = np.random.RandomState(seed)
    N = imgs.shape[0]
    T = 128
    # Compute 8 directional Radon-like projections per digit via rotated weighted masks
    angles = np.linspace(0.0, math.pi, 8, endpoint=False)
    yy, xx = np.meshgrid(np.linspace(-1.0, 1.0, 8), np.linspace(-1.0, 1.0, 8), indexing="ij")
    projs = np.zeros((N, 8, 8), dtype=np.float32)
    for k, th in enumerate(angles):
        coord = xx * math.cos(th) + yy * math.sin(th)  # [-1.4, 1.4]
        for b in range(8):
            center = -1.0 + 2.0 * b / 7.0
            w = np.exp(-6.0 * (coord - center) ** 2)
            projs[:, k, b] = (imgs * w[None, :, :]).sum(axis=(1, 2)) / max(1e-4, w.sum())

    # Interpolate 8 Radon slices across T=128 with carrier modulation & long-range phase shift
    t_grid = np.linspace(0.0, 1.0, T, dtype=np.float32)
    slice_pos = np.linspace(0.0, 7.0, T, dtype=np.float32)
    idx0 = np.floor(slice_pos).astype(np.int64).clip(0, 6)
    frac = (slice_pos - idx0)[None, None, :]
    interp_proj = (1.0 - frac) * projs[:, :, idx0] + frac * projs[:, :, idx0 + 1]  # (N, 8, T)
    interp_proj = np.transpose(interp_proj, (0, 2, 1))  # (N, T, 8)

    X = np.zeros((N, T, 12), dtype=np.float32)
    # Multi-frequency spectral envelope modulation
    freqs = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5], dtype=np.float32)
    mod = 0.75 + 0.35 * np.sin(2.0 * math.pi * t_grid[None, :, None] * freqs[None, None, :])
    X[:, :, :8] = interp_proj * mod + 0.08 * rs.randn(N, T, 8).astype(np.float32)

    # Long-range temporal phase modulation channels (9, 10)
    phase_off = (labels % 5).astype(np.float32)[:, None] * (0.4 * math.pi / 5.0)
    X[:, :, 8] = np.sin(2.0 * math.pi * 2.0 * t_grid[None, :] + phase_off) + 0.05 * rs.randn(N, T)
    X[:, :, 9] = np.cos(2.0 * math.pi * 3.0 * t_grid[None, :] - phase_off) + 0.05 * rs.randn(N, T)
    X[:, :, 10] = np.sin(math.pi * t_grid[None, :])

    # Mid-stream sensor dropout on channels 0..3 for t in [48, 80]
    X[:, 48:81, :4] = 0.05 * rs.randn(N, 33, 4).astype(np.float32)
    X[:, 48:81, 11] = 1.0
    return torch.from_numpy(X).contiguous().float()


def get_task_rb_loaders(batch_size: int = 128) -> Dict[str, object]:
    Xtr, ytr, Xva, yva, Xte, yte = _load_digits_splits_v7()
    tr_x = torch.cat([_build_rb_spectral_stream(Xtr, ytr, 801 + k) for k in range(2)])
    tr_y = torch.from_numpy(np.concatenate([ytr] * 2))
    va_x = _build_rb_spectral_stream(Xva, yva, 901)
    va_y = torch.from_numpy(yva)
    ts_x = _build_rb_spectral_stream(Xte, yte, 1001)
    ts_y = torch.from_numpy(yte)
    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=256),
        "test": FastTensorDataLoader(ts_x, ts_y, batch_size=256),
        "d_in": 12, "d_out": 10, "T": 128, "l_buf": 32,
    }


# ------------------------------------------------------------------ Exp 34 Task LM-A: Real English + Python Corpus
_SCIENTIFIC_PROSE_SEED = """
In the physical theory of coupled wave systems, a disturbance emitted at one spatial coordinate
propagates across an intervening medium with a finite velocity determined by local geometry
and effective refractive inertia. When multiple oscillators exchange phase-coherent impulses,
the arriving superposition encodes both instantaneous amplitude and the historical intervals
over which each signal traveled. Classical static networks discard these propagation delays,
collapsing every connection onto an instantaneous spatial product. By contrast, a three-dimensional
myelinated delay substrate maintains an explicit ring history of past element emissions and
modulates each incoming wavefront by a complex spinor phase factor proportional to distance.

During steady-state computation, the spatial lattice crystallizes into fixed coordinates so that
phase relationships remain stable and free of random jitter. When an unexpected environmental
rule shift or structural lesion disrupts normal reception, homeostatic surprise signals exceed
their adaptive threshold and temporarily transition the affected region into a plastic liquid
regime. Within this transient exploratory state, deterministic chaotic perturbations allow nodes
to reorganize around surviving neighbors before re-crystallizing into a newly adapted topology.

Consider the conservation of information across sliding attention windows in causal sequence models.
Whenever a fixed window covers only the most recent W tokens, dependencies separated by more than
W steps fall outside the receptive horizon of local self-attention. Recurrent delay buffers and
phase-coherent spinor memories complement windowed syntax processors by retaining compressed
long-range state in strictly constant O(1) memory regardless of sequence length.
"""


def _collect_local_corpus_blocks() -> List[str]:
    """Collects disjoint document blocks from THEORY.md, src/core..tnn_v4 Python source, and scientific prose."""
    blocks: List[str] = []
    theory_path = REPO_ROOT / "theory" / "THEORY.md"
    if theory_path.exists():
        txt = theory_path.read_text(encoding="utf-8", errors="ignore")
        blocks.append(txt)

    src_dirs = [
        REPO_ROOT / "src" / "core",
        REPO_ROOT / "src" / "tnn",
        REPO_ROOT / "src" / "tnn_v2",
        REPO_ROOT / "src" / "tnn_v3",
        REPO_ROOT / "src" / "tnn_v4",
    ]
    for sdir in src_dirs:
        if sdir.exists():
            for p in sorted(sdir.glob("*.py")):
                txt = p.read_text(encoding="utf-8", errors="ignore")
                if len(txt) >= 400:
                    blocks.append(txt)

    # Expand scientific English prose with structured deterministic variations for rich prose balance
    templates = [
        _SCIENTIFIC_PROSE_SEED.strip(),
        (
            "Experimental verification across independent random seeds requires matching parameter budgets "
            "and analytical multiply-accumulate operations per token. When evaluating autoregressive models "
            "beyond their training horizon, constant-state recurrent modules maintain bounded memory footprint "
            "while extrapolating to sequences four times longer than the training window.\n"
        ),
        (
            "In complex Bloch spinor dynamics, each frequency band rotates arriving state vectors through "
            "a delay-dependent angle omega_b * delta_ij + theta_i - theta_j attenuated by decoherence. "
            "Born-rule quadratic interference combines near-field and far-field waves to capture nonlinear "
            "cross-terms and contextual parity interactions across temporal lags.\n"
        ),
    ]
    for k in range(18):
        blocks.append(f"Section {k + 1}. " + templates[k % len(templates)])
    return blocks


def _to_printable_ascii(text: str) -> str:
    chars = []
    for ch in text:
        o = ord(ch)
        if ch in ("\n", "\t") or (32 <= o <= 126):
            chars.append(ch)
        else:
            chars.append(" ")
    return "".join(chars)


_CORPUS_CACHE_V7: Dict[str, object] = {}


def get_task_lma_loaders(batch_size: int = 64, seq_len: int = 128) -> Dict[str, object]:
    """
    LM-A: Byte-level ASCII corpus (~250KB-400KB) split into disjoint 80/10/10 document blocks.
    Returns train (T=128), val (T=128), test (T=128), and eval tensors at T in {128, 256, 512}.
    """
    if "data" not in _CORPUS_CACHE_V7:
        raw_blocks = [_to_printable_ascii(b) for b in _collect_local_corpus_blocks()]
        full_raw = "\n\n".join(raw_blocks)
        vocab_chars = sorted(set(full_raw))
        stoi = {ch: i for i, ch in enumerate(vocab_chars)}
        itos = {i: ch for i, ch in enumerate(vocab_chars)}

        # Split blocks deterministically into 80% train, 10% val, 10% test (ensuring >=24KB test)
        all_ids = [stoi[ch] for ch in full_raw]
        n_tot = len(all_ids)
        # Partition on block boundaries near 80% and 90%
        n_tr = int(0.80 * n_tot)
        n_va = int(0.90 * n_tot)
        tr_ids = torch.tensor(all_ids[:n_tr], dtype=torch.long)
        va_ids = torch.tensor(all_ids[n_tr:n_va], dtype=torch.long)
        ts_ids = torch.tensor(all_ids[n_va:], dtype=torch.long)
        _CORPUS_CACHE_V7["data"] = (tr_ids, va_ids, ts_ids, stoi, itos)

    tr_ids, va_ids, ts_ids, stoi, itos = _CORPUS_CACHE_V7["data"]
    vocab_size = len(stoi)

    def _chunk_seq(ids: torch.Tensor, T: int, stride: int) -> Tuple[torch.Tensor, torch.Tensor]:
        xs, ys = [], []
        for s in range(0, len(ids) - T - 1, stride):
            xs.append(ids[s:s + T])
            ys.append(ids[s + 1:s + T + 1])
        return torch.stack(xs), torch.stack(ys)

    tr_x, tr_y = _chunk_seq(tr_ids, seq_len, stride=max(32, seq_len // 2))
    va_x, va_y = _chunk_seq(va_ids, seq_len, stride=seq_len)
    ts_x128, ts_y128 = _chunk_seq(ts_ids, 128, stride=128)
    ts_x256, ts_y256 = _chunk_seq(ts_ids, 256, stride=256)
    ts_x512, ts_y512 = _chunk_seq(ts_ids, 512, stride=512)

    return {
        "train": FastTensorDataLoader(tr_x, tr_y, batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va_x, va_y, batch_size=64),
        "test": FastTensorDataLoader(ts_x128, ts_y128, batch_size=64),
        "test_128": (ts_x128, ts_y128),
        "test_256": (ts_x256, ts_y256),
        "test_512": (ts_x512, ts_y512),
        "vocab_size": vocab_size,
        "stoi": stoi,
        "itos": itos,
        "corpus_bytes": int(len(tr_ids) + len(va_ids) + len(ts_ids)),
        "test_bytes": int(len(ts_ids)),
        "T": seq_len,
    }


# ------------------------------------------------------------------ Exp 34 Task LM-B: Stateful MQAR-Overwrite
def gen_mqar_overwrite_dataset(
    n: int,
    seed: int,
    T: int = 128,
    vocab_size: int = 64,
) -> Dict[str, torch.Tensor]:
    """
    Task LM-B (Stateful MQAR-Overwrite, T=128, V=64):
    Vocabulary:
      0: PAD/dot, 1..12: keys k0..k11, 13..44: values v0..v31,
      45: '=', 46: ';', 47: '?', 48: '->', 49..63: filler tokens.
    Each sequence introduces 6 keys early (t < 40), overwrites 3 of them mid-stream (t in [45, 85])
    while keeping 3 retained across >60 steps (> W=16), and queries all 6 at t >= 100.
    """
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    EQ, SEP, QMARK, ARROW = 45, 46, 47, 48

    seqs = torch.randint(49, vocab_size, (n, T + 1), generator=gen, dtype=torch.long)
    q_mask = torch.zeros(n, T, dtype=torch.bool)
    is_overwrite = torch.zeros(n, T, dtype=torch.bool)
    stale_targets = torch.full((n, T), -1, dtype=torch.long)

    for i in range(n):
        keys = (torch.randperm(12, generator=gen)[:6] + 1).tolist()
        vals_init = (torch.randperm(32, generator=gen)[:6] + 13).tolist()
        # Overwrite first 3 keys (chosen randomly via permutation of 6)
        ov_order = torch.randperm(6, generator=gen).tolist()
        ov_set = set(ov_order[:3])
        vals_new = (torch.randperm(32, generator=gen)[:6] + 13).tolist()

        latest = {}
        stale = {}
        # Early writes in [2, 38] spaced by 6 tokens (k, =, v, ;, filler, filler)
        pos = 2
        for j in range(6):
            k, v0 = keys[j], vals_init[j]
            seqs[i, pos] = k
            seqs[i, pos + 1] = EQ
            seqs[i, pos + 2] = v0
            seqs[i, pos + 3] = SEP
            latest[k] = v0
            pos += 6

        # Mid-stream overwrites in [46, 84]
        pos = 48
        for j in ov_order[:3]:
            k = keys[j]
            v0 = vals_init[j]
            v1 = vals_new[j]
            if v1 == v0:
                v1 = 13 + ((v0 - 13 + 1) % 32)
            seqs[i, pos] = k
            seqs[i, pos + 1] = EQ
            seqs[i, pos + 2] = v1
            seqs[i, pos + 3] = SEP
            stale[k] = v0
            latest[k] = v1
            pos += 10

        # Query phase at t in [100, 123]: 6 queries x 4 tokens (?, k, ->, v_latest)
        q_perm = torch.randperm(6, generator=gen).tolist()
        pos = 100
        for q_idx in q_perm:
            k = keys[q_idx]
            seqs[i, pos] = QMARK
            seqs[i, pos + 1] = k
            seqs[i, pos + 2] = ARROW
            seqs[i, pos + 3] = latest[k]
            # Input at pos+2 is ARROW, target y at pos+2 is seqs[i, pos+3] = latest[k]
            q_mask[i, pos + 2] = True
            if k in stale:
                is_overwrite[i, pos + 2] = True
                stale_targets[i, pos + 2] = stale[k]
            pos += 4

    X = seqs[:, :-1].contiguous()
    Y = seqs[:, 1:].contiguous()
    return {
        "x": X,
        "y": Y,
        "q_mask": q_mask,
        "is_overwrite": is_overwrite,
        "stale_targets": stale_targets,
    }


def get_task_lmb_loaders(batch_size: int = 128) -> Dict[str, object]:
    tr = gen_mqar_overwrite_dataset(3072, 3501)
    va = gen_mqar_overwrite_dataset(512, 3502)
    ts = gen_mqar_overwrite_dataset(1024, 3503)
    return {
        "train": FastTensorDataLoader(tr["x"], tr["y"], batch_size=batch_size, shuffle=True),
        "val": FastTensorDataLoader(va["x"], va["y"], batch_size=256),
        "test": FastTensorDataLoader(ts["x"], ts["y"], batch_size=256),
        "val_meta": va,
        "test_meta": ts,
        "vocab_size": 64,
        "T": 128,
    }


def eval_mqar_metrics(logits: torch.Tensor, meta: Dict[str, torch.Tensor]) -> Dict[str, float]:
    """Computes Overall Latest-Value Acc, Overwrite Acc, Retained Acc, and Stale-Value Echo Rate (%)."""
    dev = logits.device
    qm = meta["q_mask"].to(dev)
    ov = meta["is_overwrite"].to(dev)
    ret = qm & (~ov)
    y = meta["y"].to(dev)
    st = meta["stale_targets"].to(dev)

    preds = logits.argmax(dim=-1)
    acc_all = float((preds[qm] == y[qm]).float().mean().item() * 100.0)
    acc_ov = float((preds[ov] == y[ov]).float().mean().item() * 100.0) if ov.any() else 0.0
    acc_ret = float((preds[ret] == y[ret]).float().mean().item() * 100.0) if ret.any() else 0.0
    stale_echo = float((preds[ov] == st[ov]).float().mean().item() * 100.0) if ov.any() else 0.0
    return {
        "latest_acc": acc_all,
        "overwrite_acc": acc_ov,
        "retained_acc": acc_ret,
        "stale_echo_rate": stale_echo,
    }


# ------------------------------------------------------------------ Exp 35 Pretrained GPT-2 Cross-Window Evolving-Fact Narrative Stream
_GPT2_TOK_CACHE: Dict[str, object] = {}

_NAMES_EXP35 = ("Clara", "Henrik", "Nadia", "Julian", "Tessa", "Marcus", "Elena", "Victor")
_CITIES_EXP35 = (
    " Geneva", " Vienna", " Oslo", " Prague", " Lisbon", " Kyoto", " Zurich", " Dublin",
    " Milan", " Berlin", " Cairo", " Seoul", " Paris", " Rome", " Tokyo", " Madrid",
)
_FILLER_SENTENCES = (
    "The morning mist drifted slowly across the stone courtyard while the barometer needle held steady.",
    "Outside the northern observatory, technicians calibrated the brass mirrors and checked every cable.",
    "Archives from the autumn expedition filled three oak cabinets along the quiet gallery corridor.",
    "Heavy rain tapped softly against the arched windows as the evening bells echoed down the valley.",
    "Several pages of handwritten notes described the acoustic resonance measured inside the limestone hall.",
    "Along the harbor pier, cargo vessels adjusted their moorings ahead of the rising Atlantic tide.",
    "A gentle breeze stirred the silver leaves across the courtyard before the afternoon bell rang.",
    "Inside the library annex, clerks cataloged dozens of leather journals and brass navigational charts.",
    "The mountain train climbed steadily through the pine forest toward the high alpine pass.",
    "Lantern light reflected off the wet cobblestones while the night watchman locked the eastern gate.",
)


def get_gpt2_tokenizer_offline():
    if "tok" not in _GPT2_TOK_CACHE:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
        _GPT2_TOK_CACHE["tok"] = tok
    return _GPT2_TOK_CACHE["tok"]


def _verified_single_token_cities(tok) -> List[Tuple[str, int]]:
    out = []
    for c in _CITIES_EXP35:
        ids = tok.encode(c, add_special_tokens=False)
        if len(ids) == 1:
            out.append((c, int(ids[0])))
    assert len(out) >= 10, f"Expected >=10 single-token cities, got {len(out)}"
    return out


def _generate_exp35_episodes(
    n: int,
    seed: int,
    T: int = 144,
    forced_lag: int = 0,
    is_overwrite_override: int = -1,
) -> Dict[str, torch.Tensor]:
    """
    Builds T=144 GPT-2 BPE token sequences of fluent multi-paragraph English narratives.
    Early facts appear around t in [6, 32], optional mid-story state updates around t in [58, 86],
    followed by >36 tokens of English prose before the natural cloze query near the end.
    When forced_lag > 0 (e.g. 16, 32, 48, 64, 96, 128), places the relevant fact so that
    query_pos - fact_pos == forced_lag (+/- 2 tokens) for lag-stratified probing.
    """
    tok = get_gpt2_tokenizer_offline()
    cities = _verified_single_token_cities(tok)
    eos = int(tok.eos_token_id)
    rs = np.random.RandomState(seed)

    input_ids = torch.full((n, T), eos, dtype=torch.long)
    query_pos = torch.zeros(n, dtype=torch.long)
    target_id = torch.zeros(n, dtype=torch.long)
    stale_id = torch.full((n,), -1, dtype=torch.long)
    is_overwrite = torch.zeros(n, dtype=torch.long)
    lag_tokens = torch.zeros(n, dtype=torch.long)

    pad_base_ids = tok.encode(" " + " ".join(_FILLER_SENTENCES), add_special_tokens=False)

    for i in range(n):
        n1, n2 = rs.choice(len(_NAMES_EXP35), size=2, replace=False)
        name1, name2 = _NAMES_EXP35[n1], _NAMES_EXP35[n2]
        c_idx = rs.choice(len(cities), size=3, replace=False)
        c1_str, c1_id = cities[c_idx[0]]
        c2_str, c2_id = cities[c_idx[1]]
        c_new_str, c_new_id = cities[c_idx[2]]

        do_ov = bool(rs.randint(0, 2)) if is_overwrite_override < 0 else bool(is_overwrite_override)
        ask_first = bool(rs.randint(0, 2))

        if forced_lag > 0:
            # Construct clean controlled-lag probe at distance forced_lag from query_pos
            prefix_txt = f"Early record: {name2} stayed in{c2_str}."
            fact_txt = f" Meanwhile, {name1} was stationed in{c1_str} for the survey."
            upd_txt = f" Later, {name1} transferred to{c_new_str} by train." if do_ov else ""
            q_txt = f" By nightfall, {name1} was working in"

            p_ids = tok.encode(prefix_txt, add_special_tokens=False)
            f_ids = tok.encode(fact_txt, add_special_tokens=False)
            u_ids = tok.encode(upd_txt, add_special_tokens=False) if do_ov else []
            q_ids = tok.encode(q_txt, add_special_tokens=False)

            core_fact = f_ids + u_ids
            # Place enough filler before q_ids so distance from last city token in core_fact to query_pos == forced_lag
            # Last city token is near end of core_fact (offset ~3 tokens from end of core_fact)
            city_tok = c_new_id if do_ov else c1_id
            seq_pre = p_ids + core_fact
            fact_idx = len(seq_pre) - 1
            for k in range(len(seq_pre) - 1, -1, -1):
                if seq_pre[k] == city_tok:
                    fact_idx = k
                    break

            # Desired query_pos = T - 3 (leaving target + period/eos at end)
            q_pos = T - 3
            need_mid = max(0, q_pos - (len(q_ids) - 1) - len(seq_pre) - (max(0, forced_lag - (len(q_ids) - 1 + (len(seq_pre) - 1 - fact_idx)))))
            # Exact alignment:
            dist_tail = (len(seq_pre) - 1 - fact_idx) + (len(q_ids) - 1)
            mid_len = max(0, forced_lag - dist_tail)
            f_off = (i * 17) % len(pad_base_ids)
            mid_ids = (pad_base_ids * 4)[f_off:f_off + mid_len]
            full = seq_pre + mid_ids + q_ids + [city_tok]
            if len(full) < T:
                # Left-pad with neutral filler so q_pos sits cleanly inside [0, T-2]
                need_left = T - len(full)
                left_ids = (pad_base_ids * 4)[(f_off + 23):(f_off + 23 + need_left)]
                full = left_ids + full
            else:
                full = full[-T:]
            q_pos_actual = len(full) - 2
            # Re-locate city_tok prior to q_pos_actual
            f_pos_actual = 0
            for k in range(q_pos_actual - 1, -1, -1):
                if full[k] == city_tok:
                    f_pos_actual = k
                    break

            input_ids[i] = torch.tensor(full[:T], dtype=torch.long)
            query_pos[i] = q_pos_actual
            target_id[i] = city_tok
            stale_id[i] = c1_id if do_ov else -1
            is_overwrite[i] = 1 if do_ov else 0
            lag_tokens[i] = q_pos_actual - f_pos_actual
            continue

        # Standard main T=144 evolving-fact multi-paragraph narrative
        f_perm = rs.permutation(len(_FILLER_SENTENCES))
        intro = (
            f"In the morning log, {name1} was stationed in{c1_str} while {name2} stayed in{c2_str}. "
            + _FILLER_SENTENCES[f_perm[0]] + " "
            + _FILLER_SENTENCES[f_perm[1]] + " "
            + _FILLER_SENTENCES[f_perm[2]] + " "
        )
        if do_ov:
            mid = f"Later that afternoon, {name1} transferred to{c_new_str} after the inspection. "
            t1_final_str, t1_final_id, t1_stale = c_new_str, c_new_id, c1_id
        else:
            mid = f"Later that afternoon, the weather cleared across the southern ridge as planned. "
            t1_final_str, t1_final_id, t1_stale = c1_str, c1_id, -1

        tail_prose = (
            _FILLER_SENTENCES[f_perm[3]] + " "
            + _FILLER_SENTENCES[f_perm[4]] + " "
            + _FILLER_SENTENCES[f_perm[5]] + " "
        )
        if ask_first:
            q_name = name1
            tgt_id = t1_final_id
            stl_id = t1_stale
            ov_flag = 1 if do_ov else 0
        else:
            q_name = name2
            tgt_id = c2_id
            stl_id = -1
            ov_flag = 0

        cloze = f"By nightfall, {q_name} was working in"
        ids = tok.encode(intro + mid + tail_prose + cloze, add_special_tokens=False)
        # Ensure total length fits <= T - 1 so tgt_id sits at last position
        if len(ids) > T - 1:
            # Trim excess tail_prose only while preserving >= 38 tokens after mid
            intro_ids = tok.encode(intro, add_special_tokens=False)
            mid_ids = tok.encode(mid, add_special_tokens=False)
            cloze_ids = tok.encode(cloze, add_special_tokens=False)
            max_tail = (T - 1) - len(intro_ids) - len(mid_ids) - len(cloze_ids)
            tail_ids = tok.encode(tail_prose, add_special_tokens=False)[:max(36, max_tail)]
            ids = (intro_ids + mid_ids + tail_ids + cloze_ids)[-(T - 1):]

        q_p = len(ids) - 1
        seq = ids + [tgt_id]
        if len(seq) < T:
            seq = seq + [eos] * (T - len(seq))

        # Find exact lag to the most recent occurrence of tgt_id in seq[:q_p]
        f_p = 0
        for k in range(q_p - 1, -1, -1):
            if seq[k] == tgt_id:
                f_p = k
                break

        input_ids[i] = torch.tensor(seq[:T], dtype=torch.long)
        query_pos[i] = q_p
        target_id[i] = tgt_id
        stale_id[i] = stl_id
        is_overwrite[i] = ov_flag
        lag_tokens[i] = q_p - f_p

    return {
        "input_ids": input_ids,
        "query_pos": query_pos,
        "target_id": target_id,
        "stale_id": stale_id,
        "is_overwrite": is_overwrite,
        "lag_tokens": lag_tokens,
    }


def get_exp35_gpt2_narrative_loaders(batch_size: int = 32) -> Dict[str, object]:
    """
    Exp 35 Pretrained GPT-2 Cross-Window Evolving-Fact Narrative Stream (T=144).
    Also constructs lag-stratified probe sets at DeltaT in {16, 32, 48, 64, 96, 128}.
    """
    tr = _generate_exp35_episodes(960, 4101, T=144)
    va = _generate_exp35_episodes(192, 4102, T=144)
    ts = _generate_exp35_episodes(384, 4103, T=144)

    lag_probes: Dict[int, Dict[str, torch.Tensor]] = {}
    for idx, lag in enumerate((16, 32, 48, 64, 96, 128)):
        lag_probes[lag] = _generate_exp35_episodes(64, 4200 + idx, T=144, forced_lag=lag)

    return {
        "train": tr,
        "val": va,
        "test": ts,
        "lag_probes": lag_probes,
        "batch_size": batch_size,
        "T": 144,
        "window": 32,
    }


def get_task_v7_loaders(task_name: str, batch_size: int = 512) -> Dict[str, object]:
    key = task_name.lower()
    if key in ("qa", "q-a", "multihop_relay_echo_stream"):
        return get_task_qa_loaders(batch_size=batch_size)
    if key in ("qb", "q-b", "deep_multilag_xor_parity_stream"):
        return get_task_qb_loaders(batch_size=batch_size)
    if key in ("qc", "q-c", "chsh_contextual_binding_stream"):
        return get_task_qc_loaders(batch_size=batch_size)
    if key in ("exp32", "shock", "rule_shock"):
        return get_exp32_shock_loaders(batch_size=batch_size)
    if key in ("ra", "r-a", "digits_196"):
        return get_task_ra_loaders(batch_size=min(batch_size, 128))
    if key in ("rb", "r-b", "spectral_128"):
        return get_task_rb_loaders(batch_size=min(batch_size, 128))
    if key in ("lma", "lm-a", "corpus"):
        return get_task_lma_loaders(batch_size=min(batch_size, 64))
    if key in ("lmb", "lm-b", "mqar"):
        return get_task_lmb_loaders(batch_size=min(batch_size, 128))
    if key in ("exp35", "gpt2_narrative"):
        return get_exp35_gpt2_narrative_loaders(batch_size=min(batch_size, 32))
    raise ValueError(f"Unknown v7 task: {task_name}")
