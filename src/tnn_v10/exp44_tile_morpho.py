"""
Experiment 44 Models (~64K +/- 1.0%):
Index-Free 3D Continuous-Field Tile Morpho-TNN (Mitotic Fission, Hemispheric Bisection/Fusion & NeuOS Adaptation).

Core Innovation:
  - Dense GPU-friendly tile cells of width d_tile = 32 executed via batched bmm/einsum (CUDA Graph bit-exact).
  - ZERO fixed index-bound parameter tables (no nn.Parameter of shape (N, ...)):
    every tile's input receptive modulation, readout key, inertia, conduction speed, and 4-band phase
    are synthesized on the fly from its 3D position p_i in [-2.5, 2.5]^3 via a shared 3D Fourier
    continuous field hypernetwork g(p_i).
  - Decouples binary parameter count (~64K) from runtime tile population N: trained on random
    N ~ Uniform{6, 8, 10, 12, 14, 16}, then evaluated zero-retraining under:
      (1) Mitotic Fission N = 8 -> 16 -> 24 -> 32 (splitting p_i +/- delta + steric relaxation) & Edge N=4
      (2) Mid-stream Hemispheric Bisection (p_{i,x} < 0 vs >= 0 severed) & Autonomous Re-Fusion
      (3) NeuOS Idle-GPU latency/throughput Pareto profiling across N=4..32 & 30% non-zero bad-tile isolation

Models (~64K +/- 1.0%):
  1. F1_FixedIndex_Dense_Baseline : Conventional fixed-index N=12 tile model (cannot fission/resize N)
  2. F2_IndexFree_SetAttn_NoCoords: Index-free shared tile cell + random-N training + Set Attention +
                                    NeuOS health monitor, WITHOUT 3D coordinates, g(p_i), or 3D delays
  3. F3_TileMorpho_TNN_3DField    : Index-free 3D continuous-field TileMorphoTNN + 4-band delay-phase
                                    interference + 3D steric repulsion + NeuOS bad-tile isolation
"""
import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm, _make_unit_mask
from .exp43b_neuos_guard import apply_unit_fault_step, compute_neuos_intrinsic_health

MODELS_44 = [
    "F1_FixedIndex_Dense_Baseline",
    "F2_IndexFree_SetAttn_NoCoords",
    "F3_TileMorpho_TNN_3DField",
]

SHORT_44 = {
    "F1_FixedIndex_Dense_Baseline": "F1 FixedIdx",
    "F2_IndexFree_SetAttn_NoCoords": "F2 SetNo3D",
    "F3_TileMorpho_TNN_3DField": "F3 Tile3D",
}


def fibonacci_sphere_3d(n_tiles: int, radius: float = 1.45, device: Optional[torch.device] = None) -> torch.Tensor:
    """Deterministic, evenly spaced 3D lattice in [-2.5, 2.5]^3 for arbitrary tile count N."""
    idx = torch.arange(n_tiles, dtype=torch.float32, device=device)
    golden = math.pi * (3.0 - math.sqrt(5.0))
    y = 1.0 - (2.0 * (idx + 0.5) / float(max(1, n_tiles)))
    r = torch.sqrt((1.0 - y * y).clamp(min=1e-6))
    theta = golden * idx
    x = torch.cos(theta) * r
    z = torch.sin(theta) * r
    # Mild radial shell modulation so tiles populate 3D volume, not just shell
    rad = radius * (0.70 + 0.30 * torch.cos(idx * 1.7))
    pos = torch.stack([x * rad, y * rad, z * rad], dim=-1)
    return pos.clamp(-2.5, 2.5)


def mitotic_fission_coords(
    base_pos: torch.Tensor,
    target_n: int,
    relax_steps: int = 8,
) -> torch.Tensor:
    """
    Performs biological mitotic cell fission from base_pos (N0, 3) -> (target_n, 3):
    Splits parent tiles into daughter pairs p_i +/- delta along deterministic orthogonal axes,
    then relaxes via 3D steric repulsion so daughter tiles evenly fill the 3D manifold.
    """
    pos = base_pos.clone()
    dev = pos.device
    axes = torch.tensor(
        [[0.22, 0.08, -0.06], [-0.08, 0.22, 0.07], [0.06, -0.07, 0.22], [0.16, 0.15, 0.14]],
        device=dev,
        dtype=pos.dtype,
    )
    step_k = 0
    while pos.shape[0] < target_n:
        n_cur = pos.shape[0]
        n_need = min(n_cur, target_n - n_cur)
        parents = pos[:n_need]
        ax = axes[step_k % len(axes)].unsqueeze(0)
        d1 = (parents + ax).clamp(-2.5, 2.5)
        d2 = (parents - ax).clamp(-2.5, 2.5)
        pos = torch.cat([d1, d2, pos[n_need:]], dim=0)
        step_k += 1
    if pos.shape[0] > target_n:
        pos = pos[:target_n]

    # Steric relaxation into smooth 3D equilibrium
    for _ in range(relax_steps):
        diff = pos.unsqueeze(1) - pos.unsqueeze(0)  # (N, N, 3)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1, keepdim=True) + 0.08)
        eye_mask = 1.0 - torch.eye(pos.shape[0], device=dev, dtype=pos.dtype).unsqueeze(-1)
        rep = (diff / dist.pow(3) * eye_mask).sum(dim=1)
        pull = -0.06 * pos  # gentle boundary cohesion
        pos = (pos + 0.06 * (rep + pull)).clamp(-2.5, 2.5)
    return pos


def fourier_pos_3d(pos: torch.Tensor) -> torch.Tensor:
    """3D Fourier positional encoding: [p, sin(w*p), cos(w*p)] -> 21 channels per tile."""
    # pos: (..., 3)
    freqs = (1.0, 2.0, 4.0)
    feats = [pos]
    for f in freqs:
        ang = pos * f
        feats.append(torch.sin(ang))
        feats.append(torch.cos(ang))
    return torch.cat(feats, dim=-1)  # (..., 21)


class FixedIndexDenseTileBaseline(nn.Module):
    """F1: Conventional fixed-index N=12 model with index-bound per-slot parameters (cannot resize N)."""

    def __init__(self, in_ch: int, n_classes: int, n_fixed: int = 12, d_tile: int = 32, stride: int = 8, field_h: int = 64):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.n_fixed = n_fixed
        self.d_tile = d_tile
        self.stride = stride

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d_tile, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2),
            nn.SiLU(),
            nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
        )
        self.stem_norm = RMSNorm(d_tile)
        # Fixed index-bound projections (tied strictly to slot indices 0..N-1)
        self.slot_in_w = nn.Parameter(torch.randn(n_fixed, d_tile) * 0.8)
        self.slot_in_b = nn.Parameter(torch.zeros(n_fixed, d_tile))
        self.slot_adj = nn.Parameter(torch.randn(n_fixed, n_fixed) * 0.2)
        self.slot_ro = nn.Parameter(torch.randn(n_fixed, d_tile) * 0.2 + 1.0)
        self.msg_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, field_h), nn.SiLU(), nn.Linear(field_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.readout = nn.Sequential(nn.Linear(2 * d_tile, field_h), nn.SiLU(), nn.Linear(field_h, n_classes))
        orthogonal_unit_init(self)
        with torch.no_grad():
            self.slot_in_w.copy_(torch.randn_like(self.slot_in_w) * 0.8)
            self.slot_ro.copy_(torch.randn_like(self.slot_ro) * 0.25 + 1.0)

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: Optional[int] = None,
        bisect_mode: str = "none",
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # F1 is fixed-index (ignores arbitrary N changes; always runs N=n_fixed)
        B, T, _ = x.shape
        N, D = self.n_fixed, self.d_tile
        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]
        h = x.new_zeros((B, N, D))
        s_fault = max(1, S // 4)
        s_refuse = max(s_fault + 1, (3 * S) // 4)
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        hw_mask = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else x.new_ones((B, N))

        half_idx = (torch.arange(N, device=x.device) < (N // 2)).float()
        same_side = half_idx.unsqueeze(1) * half_idx.unsqueeze(0) + (1.0 - half_idx.unsqueeze(1)) * (1.0 - half_idx.unsqueeze(0))

        pooled = []
        for s in range(S):
            adj_logits = self.slot_adj.unsqueeze(0).expand(B, N, N)
            if bisect_mode in ("sever_only", "sever_and_fuse") and s >= s_fault:
                if bisect_mode == "sever_only" or s < s_refuse:
                    adj_logits = adj_logits.masked_fill(same_side.unsqueeze(0) < 0.5, -1e9)
            w_adj = F.softmax(adj_logits, dim=-1)
            msg = torch.bmm(w_adj, self.msg_proj(h))
            inp = frames[:, s].unsqueeze(1) * self.slot_in_w.unsqueeze(0) + self.slot_in_b.unsqueeze(0)
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            h = h_new + 0.25 * self.ffn(h_new)
            if has_fault and s >= s_fault:
                h = apply_unit_fault_step(h, hw_mask, fault_mode=fault_mode, step_seed=fault_seed * 1009 + s)
            pooled.append((h * self.slot_ro.unsqueeze(0)).mean(dim=1))

        h_seq = torch.stack(pooled, dim=1)
        return self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))


class IndexFreeSetAttnNoCoords(nn.Module):
    """
    F2 (Crucial Index-Free Control WITHOUT 3D Space):
    Shared d_tile=32 tile cell, variable-N training (N in 6..16), permutation-equivariant
    multi-head Set Attention, and identical NeuOS intrinsic health isolation --
    strictly ZERO 3D coordinates, ZERO spatial field g(p_i), ZERO 3D conduction delays.
    """

    def __init__(self, in_ch: int, n_classes: int, d_tile: int = 32, stride: int = 8, ffn_h: int = 96):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.d_tile = d_tile
        self.stride = stride

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d_tile, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2),
            nn.SiLU(),
            nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
        )
        self.stem_norm = RMSNorm(d_tile)
        # Permutation-equivariant tile initialization via deterministic orthogonal phase-free hash
        self.tile_init_proj = nn.Linear(4, d_tile)
        self.q_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.ffn = nn.Sequential(nn.Linear(d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_tile))
        self.out_norm = RMSNorm(d_tile)
        self.readout = nn.Sequential(nn.Linear(2 * d_tile, ffn_h), nn.SiLU(), nn.Linear(ffn_h, n_classes))
        orthogonal_unit_init(self)

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: int = 12,
        bisect_mode: str = "none",
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        N, D = int(n_tiles), self.d_tile
        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]

        # Minimal non-spatial symmetry-breaking tile seed (1D scalar phase without 3D metric space)
        ang = torch.linspace(0.0, 2.0 * math.pi * (1.0 - 1.0 / max(1, N)), N, device=x.device)
        seed_feat = torch.stack([torch.sin(ang), torch.cos(ang), torch.sin(2.0 * ang), torch.cos(2.0 * ang)], dim=-1)
        tile_bias = 0.4 * torch.tanh(self.tile_init_proj(seed_feat)).unsqueeze(0)  # (1, N, D)

        h = tile_bias.expand(B, N, D).clone()
        ring = x.new_zeros((B, 4, N, D))
        s_fault = max(1, S // 4)
        s_refuse = max(s_fault + 1, (3 * S) // 4)
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        hw_mask = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else x.new_ones((B, N))

        half_idx = (torch.arange(N, device=x.device) < (N // 2)).float()
        same_side = half_idx.unsqueeze(1) * half_idx.unsqueeze(0) + (1.0 - half_idx.unsqueeze(1)) * (1.0 - half_idx.unsqueeze(0))

        pooled = []
        for s in range(S):
            health = compute_neuos_intrinsic_health(h, ring, s)
            h_clean = h * health.unsqueeze(-1)
            q = self.q_proj(h_clean)
            k = self.k_proj(h_clean)
            v = self.v_proj(h_clean)
            logits = torch.bmm(q, k.transpose(1, 2)) * (1.0 / math.sqrt(D))
            logits = logits + torch.log(health.clamp(min=1e-4)).unsqueeze(1) * 4.0
            if bisect_mode in ("sever_only", "sever_and_fuse") and s >= s_fault:
                if bisect_mode == "sever_only" or s < s_refuse:
                    logits = logits.masked_fill(same_side.unsqueeze(0) < 0.5, -1e9)
            attn = F.softmax(logits, dim=-1)
            msg = torch.bmm(attn, v)

            inp = frames[:, s].unsqueeze(1) + tile_bias
            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            h = h_new + 0.25 * self.ffn(h_new)
            if has_fault and s >= s_fault:
                h = apply_unit_fault_step(h, hw_mask, fault_mode=fault_mode, step_seed=fault_seed * 1009 + s)

            post_h = compute_neuos_intrinsic_health(h, ring, s)
            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            w_p = post_h / post_h.sum(dim=1, keepdim=True).clamp(min=1e-4)
            pooled.append((h * w_p.unsqueeze(-1)).sum(dim=1))

        h_seq = torch.stack(pooled, dim=1)
        return self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))


class TileMorphoTNN3DField(nn.Module):
    """
    F3 (Proposed Index-Free 3D Continuous-Field Tile Morpho-TNN):
      - ZERO per-index parameters: continuous field hypernetwork g(p_i) maps 21D 3D Fourier features
        of p_i in [-2.5, 2.5]^3 to (in_scale, in_bias, ro_gate, inertia_logit, log_speed, 4-band phase).
      - Dense d_tile=32 batched tile cells + 2-tap conduction delay ring buffer + 4-band delay-phase
        wave interference + 3D steric repulsion + NeuOS non-oracle bad-tile isolation.
      - Supports arbitrary runtime tile count N (fission N=8->32, edge N=4), hemispheric physical
        bisection (p_{i,x} < 0 vs >= 0) & re-fusion, and bit-exact CUDA Graph replay.
    """

    def __init__(
        self,
        in_ch: int,
        n_classes: int,
        d_tile: int = 32,
        l_buf: int = 6,
        stride: int = 8,
        field_h: int = 96,
        ro_h: int = 64,
    ):
        super().__init__()
        self.in_ch = in_ch
        self.n_classes = n_classes
        self.d_tile = d_tile
        self.l_buf = l_buf
        self.stride = stride
        self.n_bands = 4
        assert d_tile % self.n_bands == 0
        self.band_dim = d_tile // self.n_bands

        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, d_tile, kernel_size=stride + 3, stride=stride, padding=(stride + 3) // 2),
            nn.SiLU(),
            nn.Conv1d(d_tile, d_tile, kernel_size=3, padding=1),
        )
        self.stem_norm = RMSNorm(d_tile)

        # Shared 3D Continuous Field Hypernetwork g(p_i): 21 -> 3*d_tile + 6
        # Outputs: in_scale (d_tile), in_bias (d_tile), ro_mod (d_tile), inertia (1), log_speed (1), phase (4)
        self.field_out_dim = 3 * d_tile + 2 + self.n_bands
        self.field_net = nn.Sequential(
            nn.Linear(21, field_h),
            nn.SiLU(),
            nn.Linear(field_h, self.field_out_dim),
        )

        self.omega = nn.Parameter(torch.linspace(0.4, 2.4, self.n_bands).view(1, self.n_bands, 1, 1))
        r_aff = d_tile // 2
        self.aff_q = nn.Linear(d_tile, r_aff, bias=False)
        self.aff_k = nn.Linear(d_tile, r_aff, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.wake_scale = nn.Parameter(torch.tensor(2.0))
        self.wake_bias = nn.Parameter(torch.tensor(-0.5))

        self.out_norm = RMSNorm(d_tile)
        self.readout = nn.Sequential(
            nn.Linear(2 * d_tile, ro_h),
            nn.SiLU(),
            nn.Linear(ro_h, n_classes),
        )
        orthogonal_unit_init(self)

    def _eval_field(self, pos: torch.Tensor) -> Tuple[torch.Tensor, ...]:
        # pos: (B, N, 3)
        D, Bf = self.d_tile, self.n_bands
        raw = self.field_net(fourier_pos_3d(pos))
        in_scale = 1.0 + 0.85 * torch.tanh(raw[..., :D])
        in_bias = 0.5 * torch.tanh(raw[..., D : 2 * D])
        ro_mod = 1.0 + 0.5 * torch.tanh(raw[..., 2 * D : 3 * D])
        mass = torch.sigmoid(raw[..., 3 * D : 3 * D + 1])
        speed = F.softplus(raw[..., 3 * D + 1 : 3 * D + 2]) + 0.45
        phase = math.pi * torch.tanh(raw[..., 3 * D + 2 : 3 * D + 2 + Bf])
        return in_scale, in_bias, ro_mod, mass, speed, phase

    def forward(
        self,
        x: torch.Tensor,
        n_tiles: int = 12,
        bisect_mode: str = "none",
        fault_mode: str = "none",
        fault_frac: float = 0.0,
        fault_seed: int = 0,
        custom_pos: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        B, T, _ = x.shape
        D, Lbuf, Bf, Bd = self.d_tile, self.l_buf, self.n_bands, self.band_dim

        if custom_pos is not None:
            if custom_pos.dim() == 2:
                pos = custom_pos.unsqueeze(0).expand(B, -1, 3).clone()
            else:
                pos = custom_pos.clone()
            N = pos.shape[1]
        else:
            N = int(n_tiles)
            pos = fibonacci_sphere_3d(N, device=x.device).unsqueeze(0).expand(B, N, 3).clone()

        frames = F.silu(self.stem_norm(self.stem(x.transpose(1, 2)).transpose(1, 2)))
        S = frames.shape[1]
        h = x.new_zeros((B, N, D))
        ring = x.new_zeros((B, Lbuf, N, D))

        s_fault = max(1, S // 4)
        s_refuse = max(s_fault + 1, (3 * S) // 4)
        has_fault = (fault_frac > 0.0) and (fault_mode != "none")
        hw_mask = _make_unit_mask(B, N, fault_frac, x.device, fault_seed) if has_fault else x.new_ones((B, N))

        b_idx = torch.arange(B, device=x.device).view(B, 1, 1)
        j_idx = torch.arange(N, device=x.device).view(1, 1, N)
        flat_j = (b_idx * N + j_idx).expand(B, N, N)

        pooled = []
        for s in range(S):
            health = compute_neuos_intrinsic_health(h, ring, s)
            obs_def = (1.0 - health.mean(dim=1, keepdim=True)).unsqueeze(-1).expand(B, N, 1)

            # Evaluate 3D continuous field at LIVE tile positions p_i(s)!
            in_scale, in_bias, ro_mod, mass, speed, phase = self._eval_field(pos)

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # (B, N, N, 3)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            delay = (dist / speed.transpose(1, 2)).clamp(0.0, float(Lbuf - 1) - 1e-4)

            h_clean = h * health.unsqueeze(-1)
            q_a = self.aff_q(h_clean)
            k_a = self.aff_k(h_clean)
            aff_logits = torch.bmm(q_a, k_a.transpose(1, 2)) * (1.0 / math.sqrt(q_a.shape[-1]))
            aff_logits = aff_logits + torch.log(health.clamp(min=1e-4)).unsqueeze(1) * 4.0

            # Hemispheric physical bisection (p_{i,x} < 0 vs p_{i,x} >= 0) and re-fusion
            is_severed = (
                bisect_mode in ("sever_only", "sever_and_fuse")
                and s >= s_fault
                and (bisect_mode == "sever_only" or s < s_refuse)
            )
            if is_severed:
                hemi = (pos[..., 0] >= 0.0).float()  # (B, N)
                same_hemi = hemi.unsqueeze(2) * hemi.unsqueeze(1) + (1.0 - hemi.unsqueeze(2)) * (1.0 - hemi.unsqueeze(1))
                aff_logits = aff_logits.masked_fill(same_hemi < 0.5, -1e9)
            else:
                same_hemi = None

            aff = F.softmax(aff_logits, dim=-1)

            t0 = delay.floor().long().clamp(0, Lbuf - 1)
            t1 = (t0 + 1).clamp(max=Lbuf - 1)
            alpha = (delay - t0.float()).unsqueeze(-1)
            r_flat = ring.permute(0, 2, 1, 3).reshape(B * N, Lbuf, D)
            v_del = (1.0 - alpha) * r_flat[flat_j, t0] + alpha * r_flat[flat_j, t1]

            ph = phase.transpose(1, 2)  # (B, Bf, N)
            wave = torch.cos(self.omega * delay.unsqueeze(1) + ph.unsqueeze(-1) - ph.unsqueeze(-2))
            w_eff = aff.unsqueeze(1) * (0.5 + 0.5 * wave)

            v_b = v_del.view(B, N, N, Bf, Bd).permute(0, 3, 1, 2, 4)
            msg = (w_eff.unsqueeze(-1) * v_b).sum(dim=3).permute(0, 2, 1, 3).reshape(B, N, D)

            inp = frames[:, s].unsqueeze(1) * in_scale + in_bias
            surp = (inp - msg).pow(2).mean(dim=-1, keepdim=True).sqrt()
            wake = torch.sigmoid(self.wake_scale * (surp + 2.5 * obs_def) + self.wake_bias)

            h_new = self.cell(torch.cat([inp, msg], dim=-1).reshape(B * N, 2 * D), h.reshape(B * N, D)).view(B, N, D)
            leak = (1.0 - mass) * 0.85 + 0.15 + 0.65 * mass * wake
            h = h + leak.clamp(0.05, 1.0) * (h_new - h)

            if has_fault and s >= s_fault:
                h = apply_unit_fault_step(h, hw_mask, fault_mode=fault_mode, step_seed=fault_seed * 1009 + s)

            post_h = compute_neuos_intrinsic_health(h, ring, s)
            # 3D steric repulsion among healthy tiles fills vacated spatial volume!
            rep_vec = diff / (dist.unsqueeze(-1).pow(3) + 0.15)
            rep_mask = (post_h.unsqueeze(1) * post_h.unsqueeze(2)).unsqueeze(-1)
            if same_hemi is not None:
                rep_mask = rep_mask * same_hemi.unsqueeze(-1)
            steric = (rep_vec * rep_mask).sum(dim=2) * 0.04
            dp = 0.25 * torch.tanh(self.move_net(torch.cat([inp, msg, obs_def], dim=-1)))
            mobility = (1.0 - mass) * (0.25 + 0.75 * wake) * post_h.unsqueeze(-1)
            pos = (pos + mobility * (dp + steric)).clamp(-2.5, 2.5)

            ring = torch.cat([h.unsqueeze(1), ring[:, :-1]], dim=1)
            w_p = post_h / post_h.sum(dim=1, keepdim=True).clamp(min=1e-4)
            pooled.append((h * ro_mod * w_p.unsqueeze(-1)).sum(dim=1))

        h_seq = torch.stack(pooled, dim=1)
        return self.readout(torch.cat([self.out_norm(h_seq.mean(dim=1)), self.out_norm(h_seq[:, -1, :])], dim=-1))


def build_exp44_matched(
    variant: str,
    in_ch: int = 9,
    n_classes: int = 6,
    target_params: int = 64000,
) -> Tuple[nn.Module, int, float]:
    best_m = None
    best_err = 1e9
    best_n = 0

    if variant == "F1_FixedIndex_Dense_Baseline":
        for fh in range(180, 360, 2):
            m = FixedIndexDenseTileBaseline(in_ch, n_classes, n_fixed=12, d_tile=32, stride=8, field_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "F2_IndexFree_SetAttn_NoCoords":
        for fh in range(180, 380, 2):
            m = IndexFreeSetAttnNoCoords(in_ch, n_classes, d_tile=32, stride=8, ffn_h=fh)
            n = count_params(m)
            err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    elif variant == "F3_TileMorpho_TNN_3DField":
        for fh in range(160, 340, 2):
            for rh in [64, 96, 128]:
                m = TileMorphoTNN3DField(in_ch, n_classes, d_tile=32, l_buf=6, stride=8, field_h=fh, ro_h=rh)
                n = count_params(m)
                err = abs(n - target_params) / float(target_params) * 100.0
                if err < best_err:
                    best_err, best_m, best_n = err, m, n
    else:
        raise ValueError(f"Unknown Exp 44 variant: {variant}")

    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=variant)
    return best_m, best_n, best_err
