"""
Experiment 45 Models & Label-Free Slow-State Online Adaptation (~24K +/- 1.0%, 192-byte slow state):
  Tests whether 3D tile coordinates p_i in [-2.5, 2.5]^3 (N=16 -> 48 float32 = 192 bytes) carried
  as slow structural memory across consecutive windows w = 1..20 (with fast hidden states h strictly
  reset to 0 at every window start, and ZERO test labels) outperform byte-matched non-spatial slow
  vectors on unseen UCI-HAR test subjects under unknown hardware mounting rotation + gain/offset drift.

Models (~24K +/- 1.0%, exact 192-byte slow state = 48 float32s):
  1. S1_FrozenCoord_Reset         : TileTNN with frozen 3D coordinates (zero carry-over across windows)
  2. S2_SlowVector_GRU_MatchedBytes: Multi-tap Delay GRU modulated by 48-float (192 B) slow latent vector
  3. S3_SlowSlot_SetAttn_NoSpace  : Coordinate-free SetAttn (N=16) carrying 16x3 (192 B) abstract slot vectors
                                    (ZERO 3D distances, ZERO 3D delays, ZERO steric repulsion)
  4. S4_SlowCoord_TileTNN         : 3D Continuous-Field TileTNN (N=16) carrying ONLY 3D coordinates
                                    p_i^{(w)} in [-2.5, 2.5]^3 (16x3 = 48 floats = 192 B) across windows
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import CACHE_DIR, assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from .exp44_tile_morpho import fibonacci_sphere_3d, fourier_pos_3d

MODELS_45 = [
    "S1_FrozenCoord_Reset",
    "S2_SlowVector_GRU_MatchedBytes",
    "S3_SlowSlot_SetAttn_NoSpace",
    "S4_SlowCoord_TileTNN",
]

SHORT_45 = {
    "S1_FrozenCoord_Reset": "S1 Frozen",
    "S2_SlowVector_GRU_MatchedBytes": "S2 SlowGRU",
    "S3_SlowSlot_SetAttn_NoSpace": "S3 SlowSet",
    "S4_SlowCoord_TileTNN": "S4 Slow3D",
}

N_TILES_45 = 16
SLOW_STATE_FLOATS = N_TILES_45 * 3  # 48 floats
SLOW_STATE_BYTES = SLOW_STATE_FLOATS * 4  # 192 bytes


def _random_so3_rotation(rng: np.random.Generator, deg_lo: float = 15.0, deg_hi: float = 35.0) -> np.ndarray:
    """Random 3D rotation matrix with angle in [deg_lo, deg_hi] degrees."""
    axis = rng.normal(size=3)
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    theta = math.radians(float(rng.uniform(deg_lo, deg_hi)))
    K = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float32)
    R = np.eye(3, dtype=np.float32) + math.sin(theta) * K + (1.0 - math.cos(theta)) * (K @ K)
    return R


def build_unseen_subject_episodes(
    n_windows: int = 20,
    max_episodes: int = 45,
    seed: int = 9500,
    split: str = "test",
) -> Dict[str, Any]:
    """
    Loads unseen UCI-HAR subjects (`split="test"`: 9 official test subjects; `split="val"`: 4 held-out
    validation subjects, completely disjoint from train and test), partitions each subject's chronological
    stream into non-overlapping 20-window episodes (each window T=128, 9ch), and applies a persistent
    episode-specific unknown hardware drift (3D mounting rotation applied consistently to
    body_acc/body_gyro/total_acc 3-axis triplets + per-channel gain skew [0.65, 1.35] + 1-axis offset).
    """
    d = np.load(CACHE_DIR / "uci_har_9ch_128.npz")
    key_x, key_y, key_s = ("X_val", "y_val", "subj_val") if split == "val" else ("X_test", "y_test", "subj_test")
    X_te = d[key_x].astype(np.float32)
    y_te = d[key_y].astype(np.int64)
    s_te = d[key_s].astype(np.int64)
    mu, sd = d["ch_mean"].astype(np.float32), d["ch_std"].astype(np.float32)
    X_te = (X_te - mu) / sd

    rng = np.random.default_rng(int(seed))
    ep_X_list = []
    ep_y_list = []
    ep_subj_list = []

    for subj in sorted(np.unique(s_te).tolist()):
        idx = np.where(s_te == subj)[0]
        n_ep = len(idx) // n_windows
        for e in range(n_ep):
            sl = idx[e * n_windows : (e + 1) * n_windows]
            Xw = X_te[sl].copy()  # (W, 128, 9)
            yw = y_te[sl].copy()  # (W,)

            # Apply persistent episode-specific unknown hardware mounting rotation + gain + 1-axis drift
            R = _random_so3_rotation(rng, 18.0, 38.0)
            for grp_start in (0, 3, 6):  # body_acc (0:3), body_gyro (3:6), total_acc (6:9)
                Xw[..., grp_start : grp_start + 3] = Xw[..., grp_start : grp_start + 3] @ R.T
            gain = rng.uniform(0.65, 1.35, size=(1, 1, 9)).astype(np.float32)
            drift_axis = int(rng.integers(0, 9))
            drift_val = float(rng.choice([-1.0, 1.0]) * rng.uniform(0.45, 0.85))
            Xw = Xw * gain
            Xw[..., drift_axis] = Xw[..., drift_axis] + drift_val

            ep_X_list.append(Xw)
            ep_y_list.append(yw)
            ep_subj_list.append(int(subj))

    # Deterministic stratified subsample across all 9 unseen subjects up to max_episodes
    total = len(ep_X_list)
    if total > max_episodes:
        pick = np.linspace(0, total - 1, num=max_episodes, dtype=np.int64)
        ep_X_list = [ep_X_list[i] for i in pick]
        ep_y_list = [ep_y_list[i] for i in pick]
        ep_subj_list = [ep_subj_list[i] for i in pick]

    return {
        "X_ep": torch.from_numpy(np.stack(ep_X_list, axis=0)),  # (E, W=20, 128, 9)
        "y_ep": torch.from_numpy(np.stack(ep_y_list, axis=0)),  # (E, W=20)
        "subjects": ep_subj_list,
        "n_episodes": len(ep_X_list),
        "n_windows": int(n_windows),
    }


class SlowVectorGRU45(nn.Module):
    """S2: ~24K Multi-tap GRU modulated by a 48-float (192-byte) slow latent vector."""

    def __init__(self, in_ch: int = 9, n_classes: int = 6, hidden_dim: int = 72, taps: Tuple[int, ...] = (1, 4, 16, 48)):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.taps = taps

        self.init_slow = nn.Parameter(torch.randn(SLOW_STATE_FLOATS) * 0.5)
        # Modulate input affine transform + hidden FiLM from 192-byte slow vector
        self.slow_to_in = nn.Linear(SLOW_STATE_FLOATS, 2 * in_ch)
        self.slow_to_h = nn.Linear(SLOW_STATE_FLOATS, 2 * hidden_dim)
        self.gru = nn.GRU(in_ch, hidden_dim, num_layers=1, batch_first=True)
        self.tap_weights = nn.Parameter(torch.ones(len(taps)) / float(len(taps)))
        self.norm = RMSNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim * 2, n_classes)
        orthogonal_unit_init(self)
        with torch.no_grad():
            nn.init.orthogonal_(self.slow_to_in.weight, gain=0.25)
            nn.init.zeros_(self.slow_to_in.bias)
            nn.init.orthogonal_(self.slow_to_h.weight, gain=0.25)
            nn.init.zeros_(self.slow_to_h.bias)

    def get_init_slow_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.init_slow.to(device).unsqueeze(0).expand(batch_size, SLOW_STATE_FLOATS).clone()

    def slow_state_bytes(self) -> int:
        return SLOW_STATE_BYTES

    def forward(self, x: torch.Tensor, slow_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, C = x.shape
        if slow_state is None:
            s_vec = self.init_slow.unsqueeze(0).expand(B, SLOW_STATE_FLOATS)
        else:
            s_vec = slow_state.view(B, SLOW_STATE_FLOATS)
        s_vec = 2.5 * torch.tanh(s_vec)

        in_mod = self.slow_to_in(s_vec)
        in_g, in_b = in_mod[:, :C], in_mod[:, C:]
        x_m = x * (1.0 + 0.5 * torch.tanh(in_g)).unsqueeze(1) + (0.5 * torch.tanh(in_b)).unsqueeze(1)

        out, _ = self.gru(x_m)
        h_mod = self.slow_to_h(s_vec)
        h_g, h_b = h_mod[:, : self.hidden_dim], h_mod[:, self.hidden_dim :]
        out = out * (1.0 + 0.5 * torch.tanh(h_g)).unsqueeze(1) + (0.5 * torch.tanh(h_b)).unsqueeze(1)

        w_t = F.softmax(self.tap_weights, dim=0)
        tap_sum = out.new_zeros((B, self.hidden_dim))
        for k, tap in enumerate(self.taps):
            tap_sum = tap_sum + w_t[k] * out[:, max(0, T - 1 - tap), :]
        return self.head(torch.cat([self.norm(out.mean(dim=1)), self.norm(tap_sum)], dim=-1))


class SlowSlotSetAttn45(nn.Module):
    """S3: ~24K Set-Attention tile model (N=16) carrying 16x3 (192-byte) abstract non-spatial slots."""

    def __init__(self, in_ch: int = 9, n_classes: int = 6, d_tile: int = 24, stride: int = 8, ro_h: int = 64):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_tiles = N_TILES_45
        self.d_tile = d_tile
        self.stride = stride

        self.init_slow = nn.Parameter(fibonacci_sphere_3d(N_TILES_45))  # (16, 3) = 48 floats = 192 B
        self.stem = nn.Conv1d(in_ch, d_tile, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_tile)
        # Non-spatial linear projection of 3D slot code (NO 3D distance, NO 3D delay, NO steric repulsion)
        self.slot_net = nn.Sequential(nn.Linear(3, ro_h), nn.SiLU(), nn.Linear(ro_h, 3 * d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.out_norm = RMSNorm(d_tile)
        self.readout = nn.Sequential(nn.Linear(2 * d_tile, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        orthogonal_unit_init(self)

    def get_init_slow_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.init_slow.to(device).reshape(1, SLOW_STATE_FLOATS).expand(batch_size, SLOW_STATE_FLOATS).clone()

    def slow_state_bytes(self) -> int:
        return SLOW_STATE_BYTES

    def forward(self, x: torch.Tensor, slow_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        N, D = self.n_tiles, self.d_tile
        if slow_state is None:
            slots = self.init_slow.unsqueeze(0).expand(B, N, 3)
        else:
            slots = slow_state.view(B, N, 3)
        slots = 2.5 * torch.tanh(slots)

        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]
        raw = self.slot_net(slots)
        in_scale = 1.0 + 0.85 * torch.tanh(raw[..., :D])
        in_bias = 0.5 * torch.tanh(raw[..., D : 2 * D])
        ro_mod = 1.0 + 0.5 * torch.tanh(raw[..., 2 * D :])

        # Fast hidden state h is STRICTLY reset to 0 at every window start!
        h = x.new_zeros((B, N, D))
        pooled = []
        for s in range(S):
            q = self.q_proj(h)
            k = self.k_proj(h)
            attn = F.softmax(torch.bmm(q, k.transpose(1, 2)) * (1.0 / math.sqrt(q.shape[-1])), dim=-1)
            msg = torch.bmm(attn, h)
            inp = frames[:, s].unsqueeze(1) * in_scale + in_bias
            h = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            pooled.append((h * ro_mod).mean(dim=1))

        h_seq = torch.stack(pooled, dim=1)
        return self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))


class SlowCoordTileTNN45(nn.Module):
    """
    S1 (frozen) & S4 (slow-adapted): ~24K 3D Continuous-Field TileTNN (N=16) carrying ONLY
    3D tile coordinates p_i^{(w)} in [-2.5, 2.5]^3 (16x3 = 48 floats = 192 bytes) across windows.
    Moving p_i^{(w)} jointly adapts continuous field g(p_i), 3D pairwise delays, and 4-band phase.
    """

    def __init__(self, in_ch: int = 9, n_classes: int = 6, d_tile: int = 24, l_buf: int = 6, stride: int = 8, field_h: int = 56, ro_h: int = 44):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_tiles = N_TILES_45
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.stride = stride
        self.n_bands = 4
        assert d_tile % self.n_bands == 0
        self.band_dim = d_tile // self.n_bands

        self.init_pos = nn.Parameter(fibonacci_sphere_3d(N_TILES_45))  # (16, 3) = 48 floats = 192 B
        self.stem = nn.Conv1d(in_ch, d_tile, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2)
        self.stem_norm = RMSNorm(d_tile)

        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 3 * d_tile + 2 + self.n_bands),
        )
        self.omega = nn.Parameter(torch.linspace(0.4, 2.4, self.n_bands).view(1, self.n_bands, 1, 1))
        r_aff = max(8, d_tile // 2)
        self.aff_q = nn.Linear(d_tile, r_aff, bias=False)
        self.aff_k = nn.Linear(d_tile, r_aff, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.out_norm = RMSNorm(d_tile)
        self.readout = nn.Sequential(nn.Linear(2 * d_tile, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        orthogonal_unit_init(self)

    def get_init_slow_state(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return self.init_pos.to(device).reshape(1, SLOW_STATE_FLOATS).expand(batch_size, SLOW_STATE_FLOATS).clone()

    def slow_state_bytes(self) -> int:
        return SLOW_STATE_BYTES

    def forward(self, x: torch.Tensor, slow_state: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, _ = x.shape
        N, D, Lbuf, Bf, Bd = self.n_tiles, self.d_tile, self.l_buf, self.n_bands, self.band_dim
        if slow_state is None:
            pos = 2.5 * torch.tanh(self.init_pos).unsqueeze(0).expand(B, N, 3)
        else:
            pos = 2.5 * torch.tanh(slow_state.view(B, N, 3))

        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]

        raw = self.field_net(fourier_pos_3d(pos))
        in_scale = 1.0 + 0.85 * torch.tanh(raw[..., :D])
        in_bias = 0.5 * torch.tanh(raw[..., D : 2 * D])
        ro_mod = 1.0 + 0.5 * torch.tanh(raw[..., 2 * D : 3 * D])
        mass = torch.sigmoid(raw[..., 3 * D : 3 * D + 1])
        speed = F.softplus(raw[..., 3 * D + 1 : 3 * D + 2]) + 0.45
        phase = math.pi * torch.tanh(raw[..., 3 * D + 2 : 3 * D + 2 + Bf])

        diff = pos.unsqueeze(2) - pos.unsqueeze(1)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
        delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

        t0 = delay.floor().long().clamp(0, Lbuf - 1)
        t1 = (t0 + 1).clamp(max=Lbuf - 1)
        alpha = (delay - t0.float()).unsqueeze(-1)
        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)

        ph = phase.transpose(1, 2)
        wave = torch.cos(self.omega * delay.unsqueeze(1) + ph.unsqueeze(-1) - ph.unsqueeze(-2))

        # Fast hidden state h and ring buffer are STRICTLY reset to 0 at every window start!
        h = x.new_zeros((B, N, D))
        ring = x.new_zeros((B, Lbuf, N, D))
        pooled = []
        for s in range(S):
            q_a = self.aff_q(h)
            k_a = self.aff_k(h)
            aff = F.softmax(torch.bmm(q_a, k_a.transpose(1, 2)) * (1.0 / math.sqrt(q_a.shape[-1])), dim=-1)

            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = frames[:, s].unsqueeze(1) * in_scale + in_bias
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.85 + 0.15
            h = h + leak * (h_new - h)

            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            pooled.append((h * ro_mod).mean(dim=1))

        h_seq = torch.stack(pooled, dim=1)
        return self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))


def run_unsupervised_episode_adaptation(
    model: nn.Module,
    X_ep: torch.Tensor,
    y_ep: torch.Tensor,
    adapt: bool = True,
    use_steric: bool = False,
    adapt_lr: float = 0.12,
    adapt_steps: int = 2,
    anchor_reg: float = 0.02,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """
    Label-Free Online Slow-State Adaptation across W=20 consecutive windows per episode:
      - All model weights remain FROZEN (zero weight updates).
      - At every window w = 0..W-1, fast hidden state h is strictly zero-reset inside model.forward().
      - Evaluate prediction on window w using current slow_state (192 bytes) BEFORE updating!
      - If `adapt=True`, perform `adapt_steps` unsupervised gradient steps ONLY on the 192-byte
        `slow_state` minimizing:
            L_unsup = Entropy(p_full) + 0.5 * KL(p_sub1 || p_sub2) + anchor_reg * ||s - s_0||^2
                      (+ mild 3D steric repulsion if `use_steric=True` for S4)
      - Carry updated 192-byte `slow_state` into window w+1 (with ZERO test labels ever accessed).
    """
    from sklearn.metrics import f1_score

    dev = device if device is not None else next(model.parameters()).device
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    E, W, T, C = X_ep.shape
    X_dev = X_ep.to(dev)
    y_np = y_ep.numpy()

    s0 = model.get_init_slow_state(E, dev).detach()
    slow = s0.clone()

    win_acc = []
    win_f1 = []
    win_ent = []
    drift_norm = []

    for w in range(W):
        xw = X_dev[:, w]  # (E, T, C)
        # 1. Strictly causal pre-update evaluation on window w (zero label leakage!)
        with torch.no_grad():
            lg_eval = model(xw, slow_state=slow)
            probs_eval = F.softmax(lg_eval, dim=-1)
            ent_val = float((-(probs_eval * probs_eval.clamp(min=1e-7).log()).sum(dim=-1)).mean().item())
            pred = lg_eval.argmax(dim=-1).cpu().numpy()
            yt = y_np[:, w]
            win_acc.append(float((pred == yt).mean() * 100.0))
            win_f1.append(float(f1_score(yt, pred, average="macro", zero_division=0) * 100.0))
            win_ent.append(ent_val)
            drift_norm.append(float((slow - s0).pow(2).mean().sqrt().item()))

        # 2. Unsupervised label-free slow-state update for w -> w+1
        if adapt and w < W - 1:
            slow_var = slow.detach().clone().requires_grad_(True)
            # Temporal sub-crops for consistency regularization (shifted 6 samples left/right)
            x_c1 = torch.roll(xw, shifts=6, dims=1)
            x_c2 = torch.roll(xw, shifts=-6, dims=1)
            # Disable cuDNN RNN restriction so nn.GRU backward works cleanly inside model.eval()
            with torch.backends.cudnn.flags(enabled=False):
                for _ in range(adapt_steps):
                    lg = model(xw, slow_state=slow_var)
                    p = F.softmax(lg, dim=-1)
                    # Per-episode losses summed over E so grad[e] is strictly invariant to E!
                    loss_ent = -(p * p.clamp(min=1e-7).log()).sum(dim=-1)  # (E,)

                    lg1 = model(x_c1, slow_state=slow_var)
                    lg2 = model(x_c2, slow_state=slow_var)
                    p1 = F.softmax(lg1, dim=-1)
                    p2 = F.softmax(lg2, dim=-1)
                    m_p = 0.5 * (p1 + p2).clamp(min=1e-7)
                    loss_cons = 0.5 * (
                        (p1 * (p1.clamp(min=1e-7).log() - m_p.log())).sum(dim=-1)
                        + (p2 * (p2.clamp(min=1e-7).log() - m_p.log())).sum(dim=-1)
                    )  # (E,)

                    loss_anc = anchor_reg * (slow_var - s0).pow(2).mean(dim=-1)  # (E,)
                    loss_ep = loss_ent + 0.5 * loss_cons + loss_anc

                    if use_steric:
                        pos = 2.5 * torch.tanh(slow_var.view(E, N_TILES_45, 3))
                        diff = pos.unsqueeze(2) - pos.unsqueeze(1)
                        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 0.08)
                        eye_m = 1.0 - torch.eye(N_TILES_45, device=dev).unsqueeze(0)
                        loss_steric = 0.015 * (eye_m / dist).mean(dim=(1, 2))  # (E,)
                        loss_ep = loss_ep + loss_steric

                    grad = torch.autograd.grad(loss_ep.sum(), slow_var)[0]
                    # Per-episode normalized gradient step (strictly E-invariant, smooth near zero)
                    g_norm = grad.norm(dim=-1, keepdim=True)
                    step = adapt_lr * (grad / (g_norm + 1e-3))
                    with torch.no_grad():
                        slow_var = (slow_var - step).clamp(-2.5, 2.5).detach().requires_grad_(True)
            slow = slow_var.detach()

    for p in model.parameters():
        p.requires_grad_(True)

    xs_w = np.arange(W, dtype=np.float64)
    acc_slope = float(np.polyfit(xs_w, np.array(win_acc), 1)[0])
    f1_slope = float(np.polyfit(xs_w, np.array(win_f1), 1)[0])
    return {
        "win_acc": win_acc,
        "win_f1": win_f1,
        "win_ent": win_ent,
        "drift_norm": drift_norm,
        "w1_acc": float(win_acc[0]),
        "w20_acc": float(win_acc[-1]),
        "w18_20_mean_acc": float(np.mean(win_acc[-3:])),
        "delta_w20_w1_acc": float(win_acc[-1] - win_acc[0]),
        "delta_tail3_w1_acc": float(np.mean(win_acc[-3:]) - win_acc[0]),
        "mean_all_acc": float(np.mean(win_acc)),
        "acc_slope": acc_slope,
        "w1_f1": float(win_f1[0]),
        "w20_f1": float(win_f1[-1]),
        "delta_w20_w1_f1": float(win_f1[-1] - win_f1[0]),
        "delta_tail3_w1_f1": float(np.mean(win_f1[-3:]) - win_f1[0]),
        "mean_all_f1": float(np.mean(win_f1)),
        "f1_slope": f1_slope,
    }


def build_exp45_matched(
    variant: str,
    in_ch: int = 9,
    n_classes: int = 6,
    target_params: int = 24000,
) -> Tuple[nn.Module, int, float]:
    best_m = None
    best_err = 1e9
    best_n = 0

    if variant == "S2_SlowVector_GRU_MatchedBytes":
        for h in range(56, 92):
            m = SlowVectorGRU45(in_ch, n_classes, hidden_dim=h)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "S3_SlowSlot_SetAttn_NoSpace":
        for dt in [24, 28, 32]:
            for rh in range(40, 140, 2):
                m = SlowSlotSetAttn45(in_ch, n_classes, d_tile=dt, stride=8, ro_h=rh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.4:
                break
    elif variant in ("S1_FrozenCoord_Reset", "S4_SlowCoord_TileTNN"):
        for dt in [24, 28, 32]:
            for fh in range(44, 128, 2):
                for rh in [32, 48, 64]:
                    m = SlowCoordTileTNN45(in_ch, n_classes, d_tile=dt, l_buf=6, stride=8, field_h=fh, ro_h=rh)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
            if best_m is not None and best_err <= 0.4:
                break
    else:
        raise ValueError(f"Unknown Exp 45 variant: {variant}")

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
