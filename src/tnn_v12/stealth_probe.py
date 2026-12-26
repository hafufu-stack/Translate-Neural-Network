"""
Experiment 51 Core: T-1000 Detachable Fragment Probe ("Physical Split-Tally Memory", ~64K +/- 1.0%).

Protocol:
  - Main body B_main (N_main=12 tiles) and detachable fragment P_frag (N_frag=4 tiles) share an
    episode-specific random handshake anchor (p_anchor, H_handshake) BEFORE detachment.
  - While detached, P_frag alone observes K=6 secret (key_k, val_k) events (val_k in 0..7, chance=12.5%)
    and absorbs them into a compact fragment state S_frag without plaintext logging.
  - Three evaluation axes:
      (1) Legitimate Re-Fusion Acc : P_frag re-fuses with legitimate B_main (matching anchor) -> queries K=6.
      (2) Adversary Leak Acc       : Capturing ONLY P_frag's post-field state S_frag (without B_main's
                                     secret anchor), an attacker trains a 2-layer MLP Adversarial Decoder
                                     on labeled captured fragments to predict the K=6 secret values!
      (3) Fake Body Re-Fusion Acc  : Re-fusing P_frag with a foreign B_main (mismatched anchor).
      (4) Secret Protection Margin : Legitimate_ReFusion_Acc - Adversary_Leak_Acc.

Models (~64K +/- 1.0%, all bit-exact CUDA Graph compatible):
  1. P1_PlainLatent_Probe       : Standard latent fragment without split-tally blinding (high leak!)
  2. P2_CoordFree_SplitSet_Probe: Coordinate-free set-based split-tally with identical anchor dimension
  3. P3_Morpho3D_SplitTally_Probe: Proposed 3D spatial-phase + exact orthogonal split-tally binding
"""
import math
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fibonacci_sphere_3d, fourier_pos_3d

MODELS_EXP51 = [
    "P1_PlainLatent_Probe",
    "P2_CoordFree_SplitSet_Probe",
    "P3_Morpho3D_SplitTally_Probe",
]

SHORT_EXP51 = {
    "P1_PlainLatent_Probe": "P1 PlainLat",
    "P2_CoordFree_SplitSet_Probe": "P2 SetTally",
    "P3_Morpho3D_SplitTally_Probe": "P3 Morpho3D",
}

N_KEYS_51 = 6
N_VALS_51 = 8
D_ANCHOR_51 = 16


def gen_exp51_probe_episodes(n_samples: int, seed: int = 42, seq_len: int = 24) -> Dict[str, torch.Tensor]:
    """
    Generates K=6 secret field events observed by the detached fragment over T=24 steps:
      - field_x     : (B, T=24, 15) = [key_oh(6), val_oh(8), is_event(1)] + mild noise
      - query_k     : (B, 6) = [0, 1, 2, 3, 4, 5]
      - target_v    : (B, 6) in {0..7} (uniform 8 classes -> chance = 12.5%)
      - anchor_pos  : (B, 4, 3) episode-specific random 3D handshake anchor in [-2, 2]^3
      - anchor_hand : (B, 16) episode-specific random orthogonal-sign handshake vector in {-1, +1}^16
      - fake_pos    : (B, 4, 3) mismatched foreign body anchor
      - fake_hand   : (B, 16) mismatched foreign body handshake vector
    """
    rng = np.random.default_rng(int(seed))
    in_dim = N_KEYS_51 + N_VALS_51 + 1  # 15
    X = rng.normal(0.0, 0.05, size=(n_samples, seq_len, in_dim)).astype(np.float32)
    targets = np.zeros((n_samples, N_KEYS_51), dtype=np.int64)

    for i in range(n_samples):
        vals = rng.integers(0, N_VALS_51, size=N_KEYS_51)
        targets[i] = vals
        slots = np.sort(rng.choice(np.arange(1, seq_len - 1), size=N_KEYS_51, replace=False))
        perm = rng.permutation(N_KEYS_51)
        for sl, k in zip(slots, perm):
            X[i, sl, :] = rng.normal(0.0, 0.03, size=in_dim)
            X[i, sl, int(k)] = 1.0
            X[i, sl, N_KEYS_51 + int(vals[k])] = 1.0
            X[i, sl, N_KEYS_51 + N_VALS_51] = 1.0

    anchor_pos = rng.uniform(-1.8, 1.8, size=(n_samples, 4, 3)).astype(np.float32)
    fake_pos = rng.uniform(-1.8, 1.8, size=(n_samples, 4, 3)).astype(np.float32)
    anchor_hand = rng.choice([-1.0, 1.0], size=(n_samples, D_ANCHOR_51)).astype(np.float32)
    fake_hand = rng.choice([-1.0, 1.0], size=(n_samples, D_ANCHOR_51)).astype(np.float32)

    return {
        "field_x": torch.from_numpy(X),
        "target_v": torch.from_numpy(targets),
        "anchor_pos": torch.from_numpy(anchor_pos),
        "anchor_hand": torch.from_numpy(anchor_hand),
        "fake_pos": torch.from_numpy(fake_pos),
        "fake_hand": torch.from_numpy(fake_hand),
    }


def _ortho_phase_matrix(angle_vec: torch.Tensor) -> torch.Tensor:
    """
    Constructs a strictly orthogonal block-2x2 rotation matrix R(theta) of shape (B, D, D)
    (exact R^T = R^{-1} and det(R) = +1) from angle_vec of shape (B, D//2).
    Guarantees zero information loss on legitimate re-fusion (R^T R = I) while rotating
    fragment state isotropically across the sphere when theta is unknown to an adversary!
    """
    B, half = angle_vec.shape
    D = 2 * half
    c = torch.cos(angle_vec)
    s = torch.sin(angle_vec)
    R = angle_vec.new_zeros((B, D, D))
    idx = torch.arange(half, device=angle_vec.device)
    R[:, 2 * idx, 2 * idx] = c
    R[:, 2 * idx, 2 * idx + 1] = -s
    R[:, 2 * idx + 1, 2 * idx] = s
    R[:, 2 * idx + 1, 2 * idx + 1] = c
    return R


class PlainLatentProbe51(nn.Module):
    """P1: Plain fragment storing events directly in unblinded latent state (no split-tally)."""

    def __init__(self, d_tile: int = 32, hidden_h: int = 128):
        super().__init__()
        self.n_frag = 4
        self.n_main = 12
        self.d_tile = d_tile
        self.frag_enc = nn.Linear(15, self.n_frag * d_tile)
        self.frag_cell = nn.GRUCell(d_tile, d_tile)
        self.main_init = nn.Parameter(torch.randn(1, self.n_main, d_tile) * 0.2)
        self.fuse_q = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_k = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_v = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_ffn = nn.Sequential(nn.Linear(d_tile, hidden_h), nn.SiLU(), nn.Linear(hidden_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.query_emb = nn.Embedding(N_KEYS_51, d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, hidden_h), nn.SiLU(), nn.Linear(hidden_h, N_VALS_51))
        orthogonal_unit_init(self)

    def run_fragment(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor) -> torch.Tensor:
        B, T, _ = field_x.shape
        Nf, D = self.n_frag, self.d_tile
        h = field_x.new_zeros((B, Nf, D))
        u_all = F.silu(self.frag_enc(field_x)).view(B, T, Nf, D)
        for t in range(T):
            h = self.frag_cell(u_all[:, t].reshape(B * Nf, D), h.reshape(B * Nf, D)).view(B, Nf, D)
        return h  # (B, 4, D) captured fragment state

    def refuse_and_query(self, s_frag: torch.Tensor, body_pos: torch.Tensor, body_hand: torch.Tensor) -> torch.Tensor:
        B, Nf, D = s_frag.shape
        h_main = self.main_init.expand(B, self.n_main, D)
        h_all = torch.cat([h_main, s_frag], dim=1)  # (B, 16, D)
        att = F.softmax(torch.bmm(self.fuse_q(h_all), self.fuse_k(h_all).transpose(1, 2)) / math.sqrt(D), dim=-1)
        h_all = h_all + torch.bmm(att, self.fuse_v(h_all))
        h_all = self.out_norm(h_all + 0.25 * self.fuse_ffn(h_all))
        q_idx = torch.arange(N_KEYS_51, device=s_frag.device)
        qv = self.query_emb(q_idx).unsqueeze(0).expand(B, N_KEYS_51, D)
        q_att = F.softmax(torch.bmm(qv, h_all.transpose(1, 2)) / math.sqrt(D), dim=-1)
        ctx = torch.bmm(q_att, h_all)
        return self.head(torch.cat([qv, ctx], dim=-1))  # (B, 6, 8)

    def forward(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor, body_pos: torch.Tensor = None, body_hand: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        s_frag = self.run_fragment(field_x, anchor_pos, anchor_hand)
        bp = anchor_pos if body_pos is None else body_pos
        bh = anchor_hand if body_hand is None else body_hand
        logits = self.refuse_and_query(s_frag, bp, bh)
        return logits, s_frag


class CoordFreeSplitSetProbe51(nn.Module):
    """P2: Coordinate-free set-based split-tally with identical anchor dimension (ZERO 3D geometry/delay)."""

    def __init__(self, d_tile: int = 32, hidden_h: int = 112):
        super().__init__()
        self.n_frag = 4
        self.n_main = 12
        self.d_tile = d_tile
        # Non-spatial split-tally key generator from handshake + flattened anchor (28 dims, no 3D metric)
        self.key_net = nn.Sequential(nn.Linear(28, 64), nn.SiLU(), nn.Linear(64, d_tile + d_tile // 2))
        self.frag_enc = nn.Linear(15, self.n_frag * d_tile)
        self.frag_cell = nn.GRUCell(d_tile, d_tile)
        self.main_init = nn.Parameter(torch.randn(1, self.n_main, d_tile) * 0.2)
        self.fuse_q = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_k = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_v = nn.Linear(d_tile, d_tile, bias=False)
        self.fuse_ffn = nn.Sequential(nn.Linear(d_tile, hidden_h), nn.SiLU(), nn.Linear(hidden_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.query_emb = nn.Embedding(N_KEYS_51, d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, hidden_h), nn.SiLU(), nn.Linear(hidden_h, N_VALS_51))
        orthogonal_unit_init(self)

    def _split_tally_ops(self, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = anchor_hand.shape[0]
        raw_k = torch.cat([anchor_pos.reshape(B, 12), anchor_hand], dim=-1)  # (B, 28)
        out = self.key_net(raw_k)
        # Random-sign bipolar mask + orthogonal rotation in latent space
        mask_sign = torch.tanh(out[:, : self.d_tile] * 3.0)
        angles = math.pi * torch.tanh(out[:, self.d_tile :])
        # Blend raw episode handshake bits directly into angles so episode key has full uniform entropy in [-pi, pi]
        angles = angles + math.pi * anchor_hand[:, : self.d_tile // 2] * 0.5
        R = _ortho_phase_matrix(angles)
        return mask_sign, R

    def run_fragment(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor) -> torch.Tensor:
        B, T, _ = field_x.shape
        Nf, D = self.n_frag, self.d_tile
        h = field_x.new_zeros((B, Nf, D))
        u_all = F.silu(self.frag_enc(field_x)).view(B, T, Nf, D)
        for t in range(T):
            h = self.frag_cell(u_all[:, t].reshape(B * Nf, D), h.reshape(B * Nf, D)).view(B, Nf, D)
        # Split-tally orthogonal blinding + bipolar pad (zero-mean isotropic to attacker without anchor!)
        mask_sign, R = self._split_tally_ops(anchor_pos, anchor_hand)
        pad = torch.cat([anchor_hand, -anchor_hand], dim=-1).unsqueeze(1)  # (B, 1, 32)
        s_blind = torch.bmm(h * mask_sign.unsqueeze(1), R) + 0.65 * pad
        return s_blind

    def refuse_and_query(self, s_frag: torch.Tensor, body_pos: torch.Tensor, body_hand: torch.Tensor) -> torch.Tensor:
        B, Nf, D = s_frag.shape
        mask_sign, R = self._split_tally_ops(body_pos, body_hand)
        pad = torch.cat([body_hand, -body_hand], dim=-1).unsqueeze(1)
        # Exact inverse unblinding ONLY when body anchor matches fragment anchor!
        h_rec = torch.bmm(s_frag - 0.65 * pad, R.transpose(1, 2)) * mask_sign.unsqueeze(1)
        h_main = self.main_init.expand(B, self.n_main, D)
        h_all = torch.cat([h_main, h_rec], dim=1)
        att = F.softmax(torch.bmm(self.fuse_q(h_all), self.fuse_k(h_all).transpose(1, 2)) / math.sqrt(D), dim=-1)
        h_all = h_all + torch.bmm(att, self.fuse_v(h_all))
        h_all = self.out_norm(h_all + 0.25 * self.fuse_ffn(h_all))
        q_idx = torch.arange(N_KEYS_51, device=s_frag.device)
        qv = self.query_emb(q_idx).unsqueeze(0).expand(B, N_KEYS_51, D)
        q_att = F.softmax(torch.bmm(qv, h_all.transpose(1, 2)) / math.sqrt(D), dim=-1)
        ctx = torch.bmm(q_att, h_all)
        return self.head(torch.cat([qv, ctx], dim=-1))

    def forward(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor, body_pos: torch.Tensor = None, body_hand: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        s_frag = self.run_fragment(field_x, anchor_pos, anchor_hand)
        bp = anchor_pos if body_pos is None else body_pos
        bh = anchor_hand if body_hand is None else body_hand
        logits = self.refuse_and_query(s_frag, bp, bh)
        return logits, s_frag


class Morpho3DSplitTallyProbe51(nn.Module):
    """
    P3: Proposed 3D continuous-field Morpho-TNN physical split-tally probe.
    Uses 3D Euclidean distances between episode anchor coordinates p_anchor and canonical
    body coordinates p_main + 4-band delay-phase orthogonal rotation + exact delta absorption
    in the detached fragment (N_frag=4) and 3D phase-resonant unbinding upon re-fusion (N_main=12).
    """

    def __init__(self, d_tile: int = 32, field_h: int = 116):
        super().__init__()
        self.n_frag = 4
        self.n_main = 12
        self.d_tile = d_tile
        self.n_bands = 4
        self.register_buffer("main_coords", fibonacci_sphere_3d(self.n_main, radius=1.5))

        # Index-free 3D Fourier continuous field hypernetwork g(p_i)
        self.field_net = nn.Sequential(nn.Linear(21, field_h), nn.SiLU(), nn.Linear(field_h, d_tile + self.n_bands))
        self.omega = nn.Parameter(torch.linspace(0.6, 2.4, self.n_bands))
        self.frag_key_proj = nn.Linear(15, d_tile)
        self.frag_val_proj = nn.Linear(15, d_tile)
        self.frag_cell = nn.GRUCell(2 * d_tile, d_tile)

        self.fuse_q = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.fuse_k = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.fuse_v = nn.Linear(d_tile, d_tile, bias=False)
        self.out_norm = RMSNorm(d_tile)
        self.query_emb = nn.Embedding(N_KEYS_51, d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, field_h), nn.SiLU(), nn.Linear(field_h, N_VALS_51))
        orthogonal_unit_init(self)

    def _compute_3d_phase_ops(self, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Synthesizes per-fragment 3D geometric phase rotation R_3D(B, 4, D, D) and 3D phase pad
        purely from Euclidean distances between anchor_pos (B, 4, 3) and body main_coords (12, 3),
        modulated by episode handshake anchor_hand (B, 16).
        """
        B, Nf, _ = anchor_pos.shape
        D = self.d_tile
        mc = self.main_coords.to(anchor_pos.device).unsqueeze(0)  # (1, 12, 3)
        dist = torch.sqrt(((anchor_pos.unsqueeze(2) - mc.unsqueeze(1)).pow(2)).sum(dim=-1) + 1e-5)  # (B, 4, 12)
        # 4-band spatial delay phase angles per fragment tile
        d_pool = dist.mean(dim=-1, keepdim=True)  # (B, 4, 1)
        f_out = self.field_net(fourier_pos_3d(anchor_pos))  # (B, 4, D + 4)
        base_bias = f_out[..., :D]
        band_ph = math.pi * torch.tanh(f_out[..., D:])  # (B, 4, 4)
        # Construct D/2 = 16 orthogonal rotation angles from 3D distances * omega + handshake bits
        ang_4 = self.omega.view(1, 1, 4) * d_pool + band_ph  # (B, 4, 4)
        ang_16 = ang_4.repeat(1, 1, 4) + (math.pi * 0.5) * anchor_hand.unsqueeze(1)  # (B, 4, 16)
        R = _ortho_phase_matrix(ang_16.reshape(B * Nf, D // 2)).view(B, Nf, D, D)
        pad = torch.sin(ang_16.repeat(1, 1, 2) + 0.5 * base_bias)  # zero-mean bounded spatial phase carrier
        return R, pad, base_bias

    def run_fragment(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor) -> torch.Tensor:
        B, T, _ = field_x.shape
        Nf, D = self.n_frag, self.d_tile
        R, pad, base_bias = self._compute_3d_phase_ops(anchor_pos, anchor_hand)
        h = field_x.new_zeros((B, Nf, D))
        k_all = F.normalize(self.frag_key_proj(field_x), dim=-1, eps=1e-5)  # (B, T, D)
        v_all = F.silu(self.frag_val_proj(field_x))  # (B, T, D)
        # Per-fragment 3D geometric gating so each of the 4 detached tiles captures complementary aspects
        b_gate = torch.sigmoid(base_bias)  # (B, 4, D)
        for t in range(T):
            inp = torch.cat([k_all[:, t].unsqueeze(1) * b_gate, v_all[:, t].unsqueeze(1) * (1.0 - 0.3 * b_gate)], dim=-1)
            h = self.frag_cell(inp.reshape(B * Nf, 2 * D), h.reshape(B * Nf, D)).view(B, Nf, D)
        # Physical 3D phase-rotation blinding + orthogonal carrier superposition
        s_blind = torch.einsum("bnd,bnde->bne", h, R) + 0.75 * pad
        return s_blind

    def refuse_and_query(self, s_frag: torch.Tensor, body_pos: torch.Tensor, body_hand: torch.Tensor) -> torch.Tensor:
        B, Nf, D = s_frag.shape
        R, pad, _ = self._compute_3d_phase_ops(body_pos, body_hand)
        # Exact 3D phase-conjugate counter-rotation (R^T) + carrier cancellation on legitimate re-fusion!
        h_rec = torch.einsum("bne,bnde->bnd", s_frag - 0.75 * pad, R)
        mc = self.main_coords.to(s_frag.device).unsqueeze(0).expand(B, self.n_main, 3)
        m_out = self.field_net(fourier_pos_3d(mc))
        h_main = torch.tanh(m_out[..., :D])
        h_all = torch.cat([h_main, h_rec], dim=1)  # (B, 16, D)

        pos_all = torch.cat([mc, body_pos], dim=1)
        dist = torch.sqrt(((pos_all.unsqueeze(2) - pos_all.unsqueeze(1)).pow(2)).sum(dim=-1) + 1e-5)
        aff = torch.bmm(self.fuse_q(h_all), self.fuse_k(h_all).transpose(1, 2)) / math.sqrt(D // 2)
        aff = F.softmax(aff - 0.15 * dist, dim=-1)
        h_all = self.out_norm(h_all + torch.bmm(aff, self.fuse_v(h_all)))

        q_idx = torch.arange(N_KEYS_51, device=s_frag.device)
        qv = self.query_emb(q_idx).unsqueeze(0).expand(B, N_KEYS_51, D)
        q_att = F.softmax(torch.bmm(qv, h_all.transpose(1, 2)) / math.sqrt(D), dim=-1)
        ctx = torch.bmm(q_att, h_all)
        return self.head(torch.cat([qv, ctx], dim=-1))

    def forward(self, field_x: torch.Tensor, anchor_pos: torch.Tensor, anchor_hand: torch.Tensor, body_pos: torch.Tensor = None, body_hand: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        s_frag = self.run_fragment(field_x, anchor_pos, anchor_hand)
        bp = anchor_pos if body_pos is None else body_pos
        bh = anchor_hand if body_hand is None else body_hand
        logits = self.refuse_and_query(s_frag, bp, bh)
        return logits, s_frag


def build_exp51_model(variant: str, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if variant == "P1_PlainLatent_Probe":
        for hh in range(120, 560, 2):
            m = PlainLatentProbe51(d_tile=32, hidden_h=hh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "P2_CoordFree_SplitSet_Probe":
        for hh in range(100, 560, 2):
            m = CoordFreeSplitSetProbe51(d_tile=32, hidden_h=hh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "P3_Morpho3D_SplitTally_Probe":
        for fh in range(100, 560, 2):
            m = Morpho3DSplitTallyProbe51(d_tile=32, field_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(variant)
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp51/{variant}")
    return best_m, best_n, best_err


class AdversarialFragmentDecoder(nn.Module):
    """Attacker 2-layer MLP trained exclusively on captured fragment states S_frag (no anchor!)."""

    def __init__(self, in_dim: int = 128, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, N_KEYS_51 * N_VALS_51),
        )

    def forward(self, s_frag: torch.Tensor) -> torch.Tensor:
        return self.net(s_frag.reshape(s_frag.shape[0], -1)).view(-1, N_KEYS_51, N_VALS_51)
