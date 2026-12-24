"""
Experiment 48 Core: T-1000 Bullet-Hole (3D Localized Crater Destruction),
Spatial-Hint-Free Inter-Tile Binding (48A), and 4-Zone Local Receptive Field
Infill / Hemispheric Bisection-Fusion / Density-Normalized Mitotic Fission (48B).

All models matched to ~64,000 +/- 1.0% parameters (d_tile = 32), 100% deterministic,
and bit-exact CUDA Graph compatible (`max_abs_diff == 0.0`).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fibonacci_sphere_3d, fourier_pos_3d, mitotic_fission_coords

MODELS_48_TRAIN = [
    "T1_FixedIndex_Contiguous",
    "T2_IndexFree_SetAttn_No3D",
    "T3_Tile3D_Steric_Static",  # Same checkpoint also evaluated as T4_Tile3D_Liquid_HealON!
]

MODELS_48_ALL = [
    "T1_FixedIndex_Contiguous",
    "T2_IndexFree_SetAttn_No3D",
    "T3_Tile3D_Steric_Static",
    "T4_Tile3D_Liquid_HealON",
]

SHORT_48 = {
    "T1_FixedIndex_Contiguous": "T1 FixedIdx",
    "T2_IndexFree_SetAttn_No3D": "T2 SetNo3D",
    "T3_Tile3D_Steric_Static": "T3 3D-Static",
    "T4_Tile3D_Liquid_HealON": "T4 3D-HealON",
}

# Tetrahedral 4 spatial zones in [-2.0, 2.0]^3:
# Z0, Z1 in Right Hemisphere (x > 0); Z2, Z3 in Left Hemisphere (x < 0)
ZONE_CENTERS_48B = torch.tensor(
    [
        [1.30, 1.30, 1.30],
        [1.30, -1.30, -1.30],
        [-1.30, 1.30, -1.30],
        [-1.30, -1.30, 1.30],
    ],
    dtype=torch.float32,
)


# ==============================================================================
# Task 48A Generator: Spatial-Hint-Free Multi-Key Overwrite & Cross-Time Binding
# ==============================================================================

def gen_exp48a_binding_stream(
    n_samples: int,
    seed: int,
    n_keys: int = 6,
    n_vals: int = 8,
    seq_len: int = 40,
) -> Dict[str, torch.Tensor]:
    """
    Spatial-Hint-Free Inter-Tile Communication & Associative Overwrite Task:
      - Input x: (n_samples, T=40, 18) = [key_oh(6), val_oh(8), tag_oh(4)] + mild noise
      - t=0..17 : Write all 6 keys k=0..5 (shuffled times) with random values v_k in 0..7
      - t=18..19: Crater impact boundary (bullet hole strikes at t_hit = 18!)
      - t=20..33: Overwrite 3 distinct keys with new values != old values
      - t=35,37 : Query pair (k_a, k_b) where k_a is RETAINED (written before t_hit!)
                  and k_b is OVERWRITTEN (updated after t_hit!)
      - Target y: (latest_val[k_a] + latest_val[k_b]) % 8 (8 classes)
      ZERO 3D coordinates or spatial hints appear anywhere in x!
    """
    rng = np.random.default_rng(int(seed))
    in_dim = n_keys + n_vals + 4  # 6 + 8 + 4 = 18
    X = rng.normal(0.0, 0.08, size=(n_samples, seq_len, in_dim)).astype(np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)

    TAG_W, TAG_OW, TAG_NOISE, TAG_Q = 0, 1, 2, 3
    for i in range(n_samples):
        # Set noise tag everywhere initially
        X[i, :, n_keys + n_vals + TAG_NOISE] += 0.6

        # Initial 6 writes placed inside t=0..16
        vals = rng.integers(0, n_vals, size=n_keys)
        w_slots = np.sort(rng.choice(np.arange(0, 17), size=n_keys, replace=False))
        k_perm = rng.permutation(n_keys)
        for slot, k in zip(w_slots, k_perm):
            X[i, slot, :] = rng.normal(0.0, 0.05, size=in_dim)
            X[i, slot, k] = 1.0
            X[i, slot, n_keys + vals[k]] = 1.0
            X[i, slot, n_keys + n_vals + TAG_W] = 1.0

        # 3 overwrites placed inside t=20..32
        ow_keys = rng.choice(n_keys, size=3, replace=False)
        ret_keys = np.setdiff1d(np.arange(n_keys), ow_keys)
        ow_slots = np.sort(rng.choice(np.arange(20, 33), size=3, replace=False))
        for slot, k in zip(ow_slots, ow_keys):
            new_v = int((vals[k] + rng.integers(1, n_vals)) % n_vals)
            vals[k] = new_v
            X[i, slot, :] = rng.normal(0.0, 0.05, size=in_dim)
            X[i, slot, k] = 1.0
            X[i, slot, n_keys + new_v] = 1.0
            X[i, slot, n_keys + n_vals + TAG_OW] = 1.0

        # Composite query at t=35 (retained pre-hit key) and t=37 (overwritten post-hit key)
        ka = int(rng.choice(ret_keys))
        kb = int(rng.choice(ow_keys))
        for slot, kq in ((35, ka), (37, kb)):
            X[i, slot, :] = rng.normal(0.0, 0.05, size=in_dim)
            X[i, slot, kq] = 1.0
            X[i, slot, n_keys + n_vals + TAG_Q] = 1.0

        y[i] = int((vals[ka] + vals[kb]) % n_vals)

    return {"x": torch.from_numpy(X), "y": torch.from_numpy(y)}


# ==============================================================================
# Task 48B Generator: 4-Zone Local Receptive Field Cross-Spatial Binding
# ==============================================================================

def gen_exp48b_4zone_binding(
    n_samples: int,
    seed: int,
    seq_len: int = 32,
    high_load: bool = False,
) -> Dict[str, torch.Tensor]:
    """
    4-Zone Embodied Cross-Spatial & Cross-Hemisphere Binding Task:
      - Input x: (n_samples, T=32, 4, 8) representing 4 tetrahedral sensor zones Z0..Z3.
      - Z0, Z1 lie in Right Hemisphere (x > 0); Z2, Z3 lie in Left Hemisphere (x < 0).
      - t=0..7  : Low-amplitude spatial warmup cues (localized activity across zones).
      - t=8     : 1-Zone Direct Bullet-Hole Impact OR Hemispheric Bisection starts here!
      - t=9..17 : Migration / healing window (9 steps for surviving tiles to flow into vacated zone).
      - t=18..29: Payload window! Each zone z transmits a temporal sequence encoding d_z in {0..3}
                  (and if high_load=True, also a secondary bit e_z in {0..1} across distinct lags).
      - t=30..31: Readout integration tail.
      - Target y (8 classes):
          standard : (d_0 + d_1 + d_2 + d_3) % 8
          high_load: (d_0 + d_1 + d_2 + d_3 + 2 * (e_0 ^ e_1 ^ e_2 ^ e_3)) % 8
      Missing ANY 1 of the 4 zones or permanently severing x<0 vs x>=0 collapses theoretical
      single-tile accuracy straight toward random chance (12.5%)!
    """
    rng = np.random.default_rng(int(seed))
    X = rng.normal(0.0, 0.14, size=(n_samples, seq_len, 4, 8)).astype(np.float32)
    y = np.zeros((n_samples,), dtype=np.int64)

    # Distinct orthogonal temporal patterns for d in 0..3 inside payload window
    for i in range(n_samples):
        d_vals = rng.integers(0, 4, size=4)
        e_vals = rng.integers(0, 2, size=4) if high_load else np.zeros(4, dtype=np.int64)

        # Warmup ambient beacon (t=0..7) so tiles see live sensory field before t_hit=8
        for z in range(4):
            X[i, 0:8, z, 7] += 0.35

        # Payload transmission (t=18..27, staggered slightly per zone so temporal binding matters)
        for z in range(4):
            t0 = 18 + (z % 2) * 2
            dv = int(d_vals[z])
            ev = int(e_vals[z])
            # Encode primary value dv in channels 0..3 over 4 steps + secondary bit ev in channels 4..5
            X[i, t0 : t0 + 4, z, dv] += 1.25
            X[i, t0 : t0 + 4, z, 6] += 0.85  # payload active flag
            if high_load:
                X[i, t0 + 4 : t0 + 7, z, 4 + ev] += 1.20
                X[i, t0 + 4 : t0 + 7, z, 6] += 0.65

        if high_load:
            par = int(e_vals[0] ^ e_vals[1] ^ e_vals[2] ^ e_vals[3])
            y[i] = int((int(d_vals.sum()) + 2 * par) % 8)
        else:
            y[i] = int(int(d_vals.sum()) % 8)

    return {"x": torch.from_numpy(X), "y": torch.from_numpy(y)}


# ==============================================================================
# Crater / Bullet-Hole Mask Generators (Contiguous Index vs 3D Spherical Crater)
# ==============================================================================

def make_contiguous_crater_mask(
    batch_size: int,
    n_tiles: int,
    crater_frac: float,
    hit_idx: int,
    device: torch.device,
) -> torch.Tensor:
    """Destroys m = round(N * crater_frac) contiguous tile indices starting at hit_idx (mod N)."""
    m = max(1, int(round(n_tiles * float(crater_frac))))
    alive = torch.ones((n_tiles,), device=device, dtype=torch.float32)
    for off in range(m):
        alive[(hit_idx + off) % n_tiles] = 0.0
    return alive.unsqueeze(0).expand(batch_size, n_tiles).clone()


def make_3d_bullet_crater_mask(
    pos: torch.Tensor,
    crater_frac: float,
    hit_point: torch.Tensor,
) -> torch.Tensor:
    """
    Destroys the m = round(N * crater_frac) tiles closest in 3D Euclidean distance
    to impact point `hit_point` (3,) on the 3D manifold. Returns (B, N) float mask (1=alive, 0=dead).
    """
    B, N, _ = pos.shape
    m = max(1, min(N - 1, int(round(N * float(crater_frac)))))
    hp = hit_point.to(pos.device, dtype=pos.dtype).view(1, 1, 3)
    dist2 = (pos - hp).pow(2).sum(dim=-1)  # (B, N)
    # Deterministic tie-free topk of smallest distances -> dead tiles
    _, dead_idx = torch.topk(dist2, k=m, dim=1, largest=False)
    alive = torch.ones((B, N), device=pos.device, dtype=pos.dtype)
    alive.scatter_(1, dead_idx, 0.0)
    return alive


def functional_correlation_repulsion_loss(h: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """
    Holographic T-1000 Spatial Dispersion Regularizer (training-time ONLY):
    Tiles with similar functional hidden activations (positive cosine similarity) repel each
    other in 3D space so redundant functional copies spread to opposite sides of the 3D body,
    maximizing survival against localized bullet-hole craters!
    """
    # h: (B, N, D), pos: (B, N, 3)
    B, N, _ = h.shape
    h_n = F.normalize(h, dim=-1, eps=1e-5)
    sim = torch.bmm(h_n, h_n.transpose(1, 2)).clamp(min=0.0)  # (B, N, N)
    diff = pos.unsqueeze(2) - pos.unsqueeze(1)
    dist2 = diff.pow(2).sum(dim=-1) + 0.15  # (B, N, N)
    eye_m = 1.0 - torch.eye(N, device=h.device, dtype=h.dtype).unsqueeze(0)
    # Penalize high similarity at short 3D distance + mild steric spread
    loss_corr = (eye_m * sim.pow(2) / dist2).mean()
    loss_steric = 0.08 * (eye_m / torch.sqrt(dist2)).mean()
    return loss_corr + loss_steric


# ==============================================================================
# Exp 48A Models (Spatial-Hint-Free, ~64K +/- 1.0%, d_tile = 32)
# ==============================================================================

class FixedIndex48A(nn.Module):
    """T1 (48A): Fixed-index N=16 contiguous tile model."""

    def __init__(self, in_dim: int = 18, n_classes: int = 8, n_fixed: int = 16, d_tile: int = 32, ffn_h: int = 152):
        super().__init__()
        self.n_fixed = n_fixed
        self.d_tile = d_tile
        self.in_proj = nn.Linear(in_dim, d_tile)
        self.slot_in_w = nn.Parameter(torch.randn(n_fixed, d_tile) * 0.7 + 1.0)
        self.slot_in_b = nn.Parameter(torch.zeros(n_fixed, d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        # Decentralized per-tile vote readout so cross-tile communication is strictly required!
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)
        with torch.no_grad():
            self.slot_in_w.copy_(torch.randn_like(self.slot_in_w) * 0.65 + 1.0)

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: int = 16,
        crater_frac: float = 0.0,
        hit_idx: int = 0,
        hit_point: Optional[torch.Tensor] = None,
        heal_on: bool = False,
        return_reg: bool = False,
    ):
        B, T, _ = x.shape
        N, D = self.n_fixed, self.d_tile
        t_hit = 18
        feats = F.silu(self.in_proj(x))
        h = x.new_zeros((B, N, D))
        alive = make_contiguous_crater_mask(B, N, crater_frac, hit_idx, x.device) if crater_frac > 0.0 else x.new_ones((B, N))

        for t in range(T):
            cur_alive = alive if (crater_frac > 0.0 and t >= t_hit) else x.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))
            inp = feats[:, t].unsqueeze(1) * self.slot_in_w.unsqueeze(0) + self.slot_in_b.unsqueeze(0)
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if crater_frac > 0.0 else x.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))  # (B, N, C)
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        if return_reg:
            return out, x.new_zeros(())
        return out


class SetAttnNo3D48A(nn.Module):
    """T2 (48A): Index-free shared tile cell + Set Attention (ZERO 3D coordinates/field/delays)."""

    def __init__(self, in_dim: int = 18, n_classes: int = 8, d_tile: int = 32, ffn_h: int = 160):
        super().__init__()
        self.d_tile = d_tile
        self.in_proj = nn.Linear(in_dim, d_tile)
        self.seed_proj = nn.Linear(6, 2 * d_tile)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: int = 16,
        crater_frac: float = 0.0,
        hit_idx: int = 0,
        hit_point: Optional[torch.Tensor] = None,
        heal_on: bool = False,
        return_reg: bool = False,
    ):
        B, T, _ = x.shape
        N, D = int(n_tiles), self.d_tile
        t_hit = 18
        feats = F.silu(self.in_proj(x))

        # Non-spatial cyclic symmetry breaking
        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, N)), N, device=x.device)
        sf = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)], dim=-1)
        raw = self.seed_proj(sf).unsqueeze(0)
        in_sc = 1.0 + 0.7 * torch.tanh(raw[..., :D])
        in_bi = 0.4 * torch.tanh(raw[..., D:])

        h = x.new_zeros((B, N, D))
        alive = make_contiguous_crater_mask(B, N, crater_frac, hit_idx, x.device) if crater_frac > 0.0 else x.new_ones((B, N))

        for t in range(T):
            cur_alive = alive if (crater_frac > 0.0 and t >= t_hit) else x.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))
            inp = feats[:, t].unsqueeze(1) * in_sc + in_bi
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if crater_frac > 0.0 else x.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        if return_reg:
            return out, x.new_zeros(())
        return out


class Tile3DField48A(nn.Module):
    """
    T3 (HealOFF) & T4 (HealON, SAME checkpoint!) for Exp 48A:
    Index-free 3D Continuous-Field TileMorphoTNN with holographic functional-correlation
    repulsion during training, density-normalized 3D steric relaxation, and post-impact
    crater-infill migration when `heal_on=True`.
    """

    def __init__(self, in_dim: int = 18, n_classes: int = 8, d_tile: int = 32, l_buf: int = 5, field_h: int = 156, ro_h: int = 112):
        super().__init__()
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.n_bands = 4
        self.band_dim = d_tile // self.n_bands

        self.in_proj = nn.Linear(in_dim, d_tile)
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 2 + self.n_bands),
        )
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: int = 16,
        crater_frac: float = 0.0,
        hit_idx: int = 0,
        hit_point: Optional[torch.Tensor] = None,
        heal_on: bool = True,
        return_reg: bool = False,
    ):
        B, T, _ = x.shape
        N, D, Lbuf, Bf, Bd = int(n_tiles), self.d_tile, self.l_buf, self.n_bands, self.band_dim
        t_hit = 18
        feats = F.silu(self.in_proj(x))

        pos = fibonacci_sphere_3d(N, radius=1.55, device=x.device).unsqueeze(0).expand(B, N, 3).clone()
        h = x.new_zeros((B, N, D))
        ring = x.new_zeros((B, Lbuf, N, D))

        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)
        density_norm = max(1.0, float(N) / 12.0)

        alive = x.new_ones((B, N))
        crater_centroid = x.new_zeros((B, 1, 3))
        reg_accum = x.new_zeros(())

        for t in range(T):
            if crater_frac > 0.0 and t == t_hit:
                hp = hit_point if hit_point is not None else fibonacci_sphere_3d(8, radius=1.55, device=x.device)[hit_idx % 8]
                alive = make_3d_bullet_crater_mask(pos.detach(), crater_frac, hp)
                # Non-oracle intrinsic vacancy estimate: missing-mass direction = opposite of surviving centroid!
                surv_cent = (pos.detach() * alive.unsqueeze(-1)).sum(dim=1, keepdim=True) / alive.sum(dim=1, keepdim=True).clamp(min=1.0).unsqueeze(-1)
                crater_centroid = (-surv_cent * 1.4).clamp(-2.0, 2.0)

            cur_alive = alive if (crater_frac > 0.0 and t >= t_hit) else x.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            obs_def = (1.0 - cur_alive.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            raw = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.8 * torch.tanh(raw[..., :D])
            in_bi = 0.45 * torch.tanh(raw[..., D : 2 * D])
            mass = torch.sigmoid(raw[..., 2 * D : 2 * D + 1])
            speed = F.softplus(raw[..., 2 * D + 1 : 2 * D + 2]) + 0.55
            phase = math.pi * torch.tanh(raw[..., 2 * D + 2 :])

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

            aff_l = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            aff = F.softmax(aff_l, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            ph = phase.transpose(1, 2)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph.unsqueeze(-1) - ph.unsqueeze(-2))
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = feats[:, t].unsqueeze(1) * in_sc + in_bi
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.80 + 0.20
            h = (hc + leak * (h_new - hc)) * cur_alive.unsqueeze(-1)
            ring = torch.cat([self.v_proj(h).unsqueeze(1), ring[:, :-1]], dim=1)

            if return_reg and t in (15, 28):
                reg_accum = reg_accum + functional_correlation_repulsion_loss(h, pos)

            # Coordinate update: frozen post-hit if heal_on=False (T3); liquid steric infill if heal_on=True (T4)!
            allow_move = heal_on or (crater_frac == 0.0) or (t < t_hit)
            if allow_move:
                rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.20)
                rep_mask = (cur_alive.unsqueeze(1) * cur_alive.unsqueeze(2)).unsqueeze(-1)
                # Density-normalized steric repulsion prevents overcrowding instability at high N!
                steric = (rep_vec * rep_mask).sum(dim=2) * (0.045 / density_norm)
                dp = 0.22 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
                # Post-impact non-oracle density-gradient flow toward vacated volume
                vacuum_pull = 0.14 * obs_def * (crater_centroid - pos) if (crater_frac > 0.0 and t >= t_hit) else 0.0
                mob = (1.0 - mass) * cur_alive.unsqueeze(-1)
                pos = (pos + mob * (dp + steric + vacuum_pull)).clamp(-2.4, 2.4)

        cur_alive = alive if crater_frac > 0.0 else x.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        out = (tile_logits * w.unsqueeze(-1)).sum(dim=1)
        if return_reg:
            return out, 0.5 * reg_accum
        return out


# ==============================================================================
# Exp 48B Models: 4-Zone Local Receptive Field Binding (~64K +/- 1.0%, d_tile = 32)
# ==============================================================================

class FixedIndex48B(nn.Module):
    """T1 (48B): Fixed N=16 model where each slot group (4 slots/zone) observes 1 dedicated zone."""

    def __init__(self, n_classes: int = 8, n_fixed: int = 16, d_tile: int = 32, ffn_h: int = 152):
        super().__init__()
        self.n_fixed = n_fixed
        self.d_tile = d_tile
        self.zone_enc = nn.Linear(8, d_tile)
        self.slot_bias = nn.Parameter(torch.randn(n_fixed, d_tile) * 0.3)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x_zones: torch.Tensor,
        n_tiles: int = 16,
        zone_hit: int = -1,
        bisect_mode: str = "none",
        heal_on: bool = False,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # x_zones: (B, T, 4, 8)
        B, T, _, _ = x_zones.shape
        N, D = self.n_fixed, self.d_tile
        t_hit, t_refuse = 8, 24
        z_feat = F.silu(self.zone_enc(x_zones))  # (B, T, 4, D)

        tile_z = torch.arange(N, device=x_zones.device) % 4  # 4 tiles per zone
        # Z0, Z1 -> right hemi (0); Z2, Z3 -> left hemi (1)
        hemi = (tile_z < 2).float()
        same_hemi = hemi.unsqueeze(1) * hemi.unsqueeze(0) + (1.0 - hemi.unsqueeze(1)) * (1.0 - hemi.unsqueeze(0))

        alive = (tile_z != zone_hit).float().unsqueeze(0).expand(B, N) if zone_hit >= 0 else x_zones.new_ones((B, N))
        h = x_zones.new_zeros((B, N, D))

        for t in range(T):
            cur_alive = alive if (zone_hit >= 0 and t >= t_hit) else x_zones.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            if bisect_mode in ("sever_only", "sever_and_fuse") and t >= t_hit:
                if bisect_mode == "sever_only" or t < t_refuse:
                    logits = logits.masked_fill(same_hemi.unsqueeze(0) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))
            inp = z_feat[:, t, tile_z, :] + self.slot_bias.unsqueeze(0)
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if zone_hit >= 0 else x_zones.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


class SetAttnNo3D48B(nn.Module):
    """
    T2 (48B): Index-free coordinate-free control with learnable soft-slot local receptive fields
    (ZERO 3D coordinates, ZERO 3D steric migration, trained on wide N in {4..24}).
    """

    def __init__(self, n_classes: int = 8, d_tile: int = 32, ffn_h: int = 160):
        super().__init__()
        self.d_tile = d_tile
        self.zone_enc = nn.Linear(8, d_tile)
        self.slot_rf_net = nn.Sequential(nn.Linear(6, 48), nn.SiLU(), nn.Linear(48, 4 + d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x_zones: torch.Tensor,
        n_tiles: int = 16,
        zone_hit: int = -1,
        bisect_mode: str = "none",
        heal_on: bool = False,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _, _ = x_zones.shape
        N, D = int(n_tiles), self.d_tile
        t_hit, t_refuse = 8, 24
        z_feat = F.silu(self.zone_enc(x_zones))  # (B, T, 4, D)

        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, N)), N, device=x_zones.device)
        sf = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2 * ang), torch.cos(2 * ang), torch.sin(3 * ang), torch.cos(3 * ang)], dim=-1)
        raw = self.slot_rf_net(sf)  # (N, 4 + D)
        # Sharp soft-slot receptive field (each slot primarily covers 1 local zone, comparable to Tile3D!)
        rf_w = F.softmax(raw[:, :4] * 3.0, dim=-1)  # (N, 4)
        slot_b = 0.4 * torch.tanh(raw[:, 4:]).unsqueeze(0)  # (1, N, D)

        # Assign each tile's primary zone & hemisphere based on its dominant RF weight
        dom_z = rf_w.argmax(dim=-1)  # (N,)
        hemi = (dom_z < 2).float()
        same_hemi = hemi.unsqueeze(1) * hemi.unsqueeze(0) + (1.0 - hemi.unsqueeze(1)) * (1.0 - hemi.unsqueeze(0))

        if zone_hit >= 0:
            # Destroy the N//4 tiles with highest affinity to zone_hit (exact fair 1-zone bullet hit!)
            m = max(1, N // 4)
            _, dead_idx = torch.topk(rf_w[:, zone_hit], k=m, largest=True)
            alive = torch.ones((N,), device=x_zones.device)
            alive[dead_idx] = 0.0
            alive = alive.unsqueeze(0).expand(B, N)
        else:
            alive = x_zones.new_ones((B, N))

        h = x_zones.new_zeros((B, N, D))
        for t in range(T):
            cur_alive = alive if (zone_hit >= 0 and t >= t_hit) else x_zones.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            logits = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)
            if bisect_mode in ("sever_only", "sever_and_fuse") and t >= t_hit:
                if bisect_mode == "sever_only" or t < t_refuse:
                    logits = logits.masked_fill(same_hemi.unsqueeze(0) < 0.5, -1e9)
            msg = torch.bmm(F.softmax(logits, dim=-1), self.v_proj(hc))
            # Local weighted zone observation: (N, 4) @ (B, 4, D) -> (B, N, D)
            obs = torch.einsum("nz,bzd->bnd", rf_w, z_feat[:, t])
            inp = obs + slot_b
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            h = (h_new + 0.25 * self.ffn(h_new)) * cur_alive.unsqueeze(-1)

        cur_alive = alive if zone_hit >= 0 else x_zones.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


class Tile3DLocalRF48B(nn.Module):
    """
    T3 (HealOFF) & T4 (HealON, SAME checkpoint!) for Exp 48B:
    Each tile at live 3D coordinate p_i(t) observes the 4 tetrahedral zones strictly through
    a localized 3D Gaussian receptive field exp(-||p_i(t) - c_z||^2 / (2 * sigma_rf^2)).
    - Density-normalized steric repulsion (`1 / max(1, N/12)`) eliminates Exp 44 overcrowding!
    - When Zone Z_hit is destroyed at t=8:
        * HealOFF (T3): surviving tiles stay frozen outside Z_hit -> blind to Z_hit payload!
        * HealON  (T4): non-oracle 3D steric + low-density-cavity migration pulls surviving tiles
                        into the vacated Z_hit volume during t=9..17 -> recovers Z_hit payload!
    """

    def __init__(self, n_classes: int = 8, d_tile: int = 32, l_buf: int = 4, field_h: int = 156, ro_h: int = 112):
        super().__init__()
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.n_bands = 4
        self.band_dim = d_tile // self.n_bands
        self.sigma_rf = 0.90

        self.register_buffer("zone_centers", ZONE_CENTERS_48B.clone())  # (4, 3)
        self.zone_enc = nn.Linear(8, d_tile)
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, 2 * d_tile + 2 + self.n_bands),
        )
        self.omega = nn.Parameter(torch.linspace(0.4, 2.2, self.n_bands).view(1, self.n_bands, 1, 1))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(d_tile, ro_h), nn.SiLU(), nn.Linear(ro_h, n_classes))
        orthogonal_unit_init(self)

    def _init_tetra_tiles(self, n_tiles: int, device: torch.device) -> torch.Tensor:
        """Deterministic initial 3D coordinates evenly covering all 4 tetrahedral zones for any N >= 4."""
        zc = self.zone_centers.to(device)  # (4, 3)
        fib = fibonacci_sphere_3d(n_tiles, radius=0.35, device=device)
        z_idx = torch.arange(n_tiles, device=device) % 4
        return (zc[z_idx] + fib).clamp(-2.3, 2.3)

    def forward(
        self,
        x_zones: torch.Tensor,
        n_tiles: int = 16,
        zone_hit: int = -1,
        bisect_mode: str = "none",
        heal_on: bool = True,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _, _ = x_zones.shape
        D, Lbuf, Bf, Bd = self.d_tile, self.l_buf, self.n_bands, self.band_dim
        t_hit, t_refuse = 8, 24

        if custom_pos is not None:
            pos = custom_pos.unsqueeze(0).expand(B, -1, 3).clone() if custom_pos.dim() == 2 else custom_pos.clone()
            N = pos.shape[1]
        else:
            N = int(n_tiles)
            pos = self._init_tetra_tiles(N, x_zones.device).unsqueeze(0).expand(B, N, 3).clone()

        z_feat = F.silu(self.zone_enc(x_zones))  # (B, T, 4, D)
        zc = self.zone_centers.to(x_zones.device)  # (4, 3)

        h = x_zones.new_zeros((B, N, D))
        ring = x_zones.new_zeros((B, Lbuf, N, D))
        b_idx = torch.arange(B, device=x_zones.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x_zones.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)
        density_norm = max(1.0, float(N) / 12.0)

        alive = x_zones.new_ones((B, N))

        for t in range(T):
            if zone_hit >= 0 and t == t_hit:
                # Physical bullet-hole destroys the N//4 tiles closest to zone_hit center!
                alive = make_3d_bullet_crater_mask(pos.detach(), float(max(1, N // 4)) / float(N), zc[zone_hit])

            cur_alive = alive if (zone_hit >= 0 and t >= t_hit) else x_zones.new_ones((B, N))
            hc = h * cur_alive.unsqueeze(-1)
            obs_def = (1.0 - cur_alive.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            # Strictly local 3D Gaussian receptive field over the 4 tetrahedral zones!
            d2_z = (pos.unsqueeze(2) - zc.view(1, 1, 4, 3)).pow(2).sum(dim=-1)  # (B, N, 4)
            rf_raw = torch.exp(-d2_z / (2.0 * self.sigma_rf * self.sigma_rf))  # (B, N, 4)
            # Tile outside all zones gets near-zero input; tile inside a zone sees that zone cleanly!
            rf_w = rf_raw / (rf_raw.sum(dim=-1, keepdim=True) + 0.15)
            obs = torch.einsum("bnz,bzd->bnd", rf_w, z_feat[:, t])

            raw = self.field_net(fourier_pos_3d(pos))
            in_sc = 1.0 + 0.75 * torch.tanh(raw[..., :D])
            in_bi = 0.40 * torch.tanh(raw[..., D : 2 * D])
            mass = torch.sigmoid(raw[..., 2 * D : 2 * D + 1])
            speed = F.softplus(raw[..., 2 * D + 1 : 2 * D + 2]) + 0.60
            phase = math.pi * torch.tanh(raw[..., 2 * D + 2 :])

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

            aff_l = torch.bmm(self.q_proj(hc), self.k_proj(hc).transpose(1, 2)) * (1.0 / math.sqrt(D // 2))
            aff_l = aff_l.masked_fill(cur_alive.unsqueeze(1) < 0.5, -1e9)

            is_sev = bisect_mode in ("sever_only", "sever_and_fuse") and t >= t_hit and (bisect_mode == "sever_only" or t < t_refuse)
            if is_sev:
                hemi = (pos[..., 0] >= 0.0).float()
                same_hemi = hemi.unsqueeze(2) * hemi.unsqueeze(1) + (1.0 - hemi.unsqueeze(2)) * (1.0 - hemi.unsqueeze(1))
                aff_l = aff_l.masked_fill(same_hemi < 0.5, -1e9)
            else:
                same_hemi = None

            aff = F.softmax(aff_l, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            ph = phase.transpose(1, 2)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph.unsqueeze(-1) - ph.unsqueeze(-2))
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)
            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = obs * in_sc + in_bi
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), hc.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.82 + 0.18
            h = (hc + leak * (h_new - hc)) * cur_alive.unsqueeze(-1)
            ring = torch.cat([self.v_proj(h).unsqueeze(1), ring[:, :-1]], dim=1)

            # Liquid 3D self-healing movement (ONLY when heal_on=True or intact!)
            allow_move = heal_on or (zone_hit < 0) or (t < t_hit)
            if allow_move:
                rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.25)
                rep_mask = (cur_alive.unsqueeze(1) * cur_alive.unsqueeze(2)).unsqueeze(-1)
                if same_hemi is not None:
                    rep_mask = rep_mask * same_hemi.unsqueeze(-1)
                # Density-normalized steric repulsion prevents high-N explosion!
                steric = (rep_vec * rep_mask).sum(dim=2) * (0.045 / density_norm)
                dp = 0.14 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))

                # Strictly NON-ORACLE 3D spatial coverage homeostasis (never reads zone_hit!):
                # Surviving tiles observe local tile density at the 4 sensory ports; if any port
                # becomes vacated (high max-min coverage deficit), only the few surviving tiles
                # on the rim of crowded zones closest to the cavity flow into it until all 4 ports
                # re-equilibrate into balanced coverage!
                if heal_on:
                    port_cov = (rf_raw * cur_alive.unsqueeze(-1)).sum(dim=1)  # (B, 4)
                    cov_deficit = (port_cov.max(dim=-1, keepdim=True).values - port_cov.min(dim=-1, keepdim=True).values - 0.65).clamp(min=0.0, max=2.0) / 2.0  # (B, 1)
                    port_def = F.softmax(-5.0 * port_cov, dim=-1)  # (B, 4)
                    vac_target = torch.einsum("bz,zc->bc", port_def, zc).unsqueeze(1)  # (B, 1, 3)
                    dist_to_vac = torch.sqrt((pos - vac_target).pow(2).sum(dim=-1) + 1e-4)  # (B, N)
                    # Only tiles belonging to currently well-covered ports (cov > mean) can spare a migrant
                    tile_port_cov = torch.einsum("bnz,bz->bn", rf_w, port_cov)  # (B, N)
                    spare_score = (tile_port_cov - 0.65 * dist_to_vac) - 1e4 * (1.0 - cur_alive)
                    # Smooth selection of ~2-3 rim migrants (leaves remaining tiles guarding home zones!)
                    k_mig = max(1, min(3, N // 5))
                    top_vals = torch.topk(spare_score, k=k_mig, dim=1).values[:, -1:]  # (B, 1)
                    mig_gate = torch.sigmoid(8.0 * (spare_score - top_vals + 0.05)).unsqueeze(-1)  # (B, N, 1)
                    vec_to_vac = vac_target - pos
                    vec_norm = torch.sqrt(vec_to_vac.pow(2).sum(dim=-1, keepdim=True) + 1e-4)
                    # Bounded smooth physical velocity (~0.52 units/step) into cavity
                    homeo_pull = 0.55 * cov_deficit.unsqueeze(-1) * mig_gate * (vec_to_vac / vec_norm.clamp(min=0.6))
                else:
                    homeo_pull = 0.0

                mob = cur_alive.unsqueeze(-1)
                pos = (pos + mob * ((1.0 - mass) * dp + steric + homeo_pull)).clamp(-2.3, 2.3)

        cur_alive = alive if zone_hit >= 0 else x_zones.new_ones((B, N))
        tile_logits = self.head(self.out_norm(h))
        w = cur_alive / cur_alive.sum(dim=1, keepdim=True).clamp(min=1.0)
        return (tile_logits * w.unsqueeze(-1)).sum(dim=1)


# ==============================================================================
# Parameter-Matched Factories (~64,000 +/- 1.0%)
# ==============================================================================

def build_exp48_model(
    subtask: str,
    variant: str,
    target_params: int = 64000,
) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    if subtask == "48A":
        if variant == "T1_FixedIndex_Contiguous":
            for fh in range(180, 560, 2):
                m = FixedIndex48A(in_dim=18, n_classes=8, n_fixed=16, d_tile=32, ffn_h=fh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T2_IndexFree_SetAttn_No3D":
            for fh in range(180, 560, 2):
                m = SetAttnNo3D48A(in_dim=18, n_classes=8, d_tile=32, ffn_h=fh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant in ("T3_Tile3D_Steric_Static", "T4_Tile3D_Liquid_HealON"):
            for fh in range(240, 660, 4):
                for rh in [128, 160, 192, 224]:
                    m = Tile3DField48A(in_dim=18, n_classes=8, d_tile=32, l_buf=5, field_h=fh, ro_h=rh)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
                if best_m is not None and best_err <= 0.20:
                    break
        else:
            raise ValueError(variant)
    elif subtask == "48B":
        if variant == "T1_FixedIndex_Contiguous":
            for fh in range(180, 560, 2):
                m = FixedIndex48B(n_classes=8, n_fixed=16, d_tile=32, ffn_h=fh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant == "T2_IndexFree_SetAttn_No3D":
            for fh in range(180, 560, 2):
                m = SetAttnNo3D48B(n_classes=8, d_tile=32, ffn_h=fh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
        elif variant in ("T3_Tile3D_Steric_Static", "T4_Tile3D_Liquid_HealON"):
            for fh in range(240, 660, 4):
                for rh in [128, 160, 192, 224]:
                    m = Tile3DLocalRF48B(n_classes=8, d_tile=32, l_buf=4, field_h=fh, ro_h=rh)
                    n = count_params(m)
                    err = abs(n - target_params) / float(target_params) * 100.0
                    if err < best_err:
                        best_err, best_m, best_n = err, m, n
                if best_m is not None and best_err <= 0.20:
                    break
        else:
            raise ValueError(variant)
    else:
        raise ValueError(subtask)

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp48/{subtask}/{variant}")
    return best_m, best_n, best_err
