"""
Experiment 77 Core (`src/tnn_v17_liquid_growth/nullspace_liquid_growth.py`):
Task-ID-Free 10-Stage Continual Mitotic Adaptation on Frozen LLMs (`C1..C6`):
  - C1_Sequential_LoRA               (single LoRA sequentially updated -> catastrophic forgetting)
  - C2_EWC_Regularized_LoRA          (diagonal empirical Fisher EWC continual LoRA)
  - C3_Additive_Steering_Bank        (unprotected sequential additive steering bank)
  - C4_CoordFree_Gated_AdapterBank   (Task-ID-free non-orthogonal gated adapter bank, no HGv4 deadband)
  - C5_LiquidGrowth_Nullspace_TNN    (PROPOSED: Exp 70A inertial-asymmetry mitotic tile spawn +
                                      Clean WikiText-2 & Past-Key Nullspace Projection +
                                      Exact-Delta orthogonal subspace write + HGv4 clean deadband,
                                      ZERO Task-ID at test time, ZERO raw data replay!)
  - C6_Oracle_TaskID_Separate_LoRA   (upper-bound reference cheating with ground-truth stage_id!)
"""
import math
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fourier_pos_3d


class LowRankResidualAdapter(nn.Module):
    """Compact rank-r residual adapter `h + scale * B(A(RMSNorm(h)))` used for C1/C2/C6."""

    def __init__(self, d_model: int, rank: int = 8):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        self.scale = nn.Parameter(torch.tensor(1.0))
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        return hf + self.scale * self.up(F.silu(self.down(self.norm(hf))))


class AdditiveSteeringUnit(nn.Module):
    """Single unprotected additive steering unit for C3."""

    def __init__(self, d_model: int, rank: int = 4):
        super().__init__()
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)
        self.bias_vec = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.down.weight, std=0.02)
        nn.init.zeros_(self.up.weight)

    def delta(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        return self.up(F.silu(self.down(hf))) + self.bias_vec.unsqueeze(0)


class CoordFreeGatedAdapterBank(nn.Module):
    """C4: Task-ID-free non-orthogonal gated adapter bank (no nullspace projection, no HGv4 deadband)."""

    def __init__(self, d_model: int, rank: int = 4):
        super().__init__()
        self.d_model = d_model
        self.rank = rank
        self.adapters = nn.ModuleList()
        self.gate_vecs = nn.ParameterList()

    def spawn_stage(self, h_stage_mean: torch.Tensor, device: torch.device) -> int:
        # Freeze previous adapters (only new adapter trains)
        for p in self.adapters.parameters():
            p.requires_grad_(False)
        ad = LowRankResidualAdapter(self.d_model, rank=self.rank).to(device)
        gv = nn.Parameter(F.normalize(h_stage_mean.float().detach().to(device), dim=-1) * 4.0)
        self.adapters.append(ad)
        self.gate_vecs.append(gv)
        return len(self.adapters) - 1

    def forward_active_train(self, h: torch.Tensor, stage_idx: int) -> torch.Tensor:
        return self.adapters[stage_idx](h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        if len(self.adapters) == 0:
            return h.float()
        hf = h.float()
        hn = F.normalize(hf, dim=-1)
        scores = torch.stack([torch.matmul(hn, g) for g in self.gate_vecs], dim=-1)  # (B, K)
        w = F.softmax(scores * 4.0, dim=-1)  # Always sums to 1 (no clean deadband!)
        deltas = torch.stack([ad(hf) - hf for ad in self.adapters], dim=1)  # (B, K, D)
        return hf + torch.einsum("bk,bkd->bd", w, deltas)


class LiquidMitoticTile(nn.Module):
    """
    Single frozen-after-birth liquid tile spawned via Exp 70A inertial-asymmetry fission:
      - `inertia` starts low (`0.15`, mobile/plastic during its birth stage) and crystallizes to
        `1.0` (frozen backbone stability) once the next stage arrives!
      - Projects input `h` strictly into the protected nullspace `P_null = I - U_prot U_prot^T`
        (orthogonal to clean WikiText-2 principal subspace + past stage key sketches!).
      - Computes Exact-Delta write inside its orthonormal stage readout subspace `U_out [D, r_out]`:
            delta_tile(h) = U_out @ (z_mu + z_sd * z_hat(P_null h) - U_out^T h)
      - Equipped with a clean-calibrated `HGv4` domain gate (discriminating this stage's prompt
        manifold vs clean WikiText-2 prose so clean prose produces `beta ~= 0`!).
    """

    def __init__(
        self,
        d_model: int,
        rank_out: int = 12,
        d_lat: int = 16,
        n_subtiles: int = 4,
    ):
        super().__init__()
        self.d_model = d_model
        self.rank_out = rank_out
        self.d_lat = d_lat
        self.inertia = 0.15  # low inertia at birth -> frozen to 1.0 after stage completes

        self.in_proj = nn.Linear(d_model, d_lat, bias=False)
        self.in_norm = RMSNorm(d_lat)
        self.p3_proj = nn.Linear(d_lat, 3)
        self.tile_pos = nn.Parameter(torch.randn(n_subtiles, 3) * 0.7)
        self.field_net = nn.Sequential(nn.Linear(21, d_lat), nn.SiLU(), nn.Linear(d_lat, d_lat))
        self.out_head = nn.Linear(d_lat + 3, rank_out)
        self.erase_logit = nn.Parameter(torch.tensor(-3.0))  # starts near identity (non-destructive), opens when erasure helps!
        orthogonal_unit_init(self)
        nn.init.zeros_(self.out_head.weight)
        nn.init.zeros_(self.out_head.bias)

        # Registered buffers (exact orthonormal subspaces + HGv4 domain prototype!)
        self.register_buffer("U_out", torch.zeros(d_model, rank_out))
        self.register_buffer("z_mu", torch.zeros(rank_out))
        self.register_buffer("z_sd", torch.ones(rank_out))
        self.register_buffer("U_prot", torch.zeros(d_model, 1))
        self._has_prot: bool = False
        # HGv4 clean-vs-stage discriminant + stage centroid for Task-ID-free routing
        self.register_buffer("hgv4_dir", torch.zeros(d_model))
        self.register_buffer("hgv4_tau", torch.tensor(0.35))
        self.register_buffer("proto_unit", torch.zeros(d_model))

    @torch.no_grad()
    def configure_subspaces(
        self,
        h_stage_tr: torch.Tensor,
        h_wt2_cal: torch.Tensor,
        U_prot_basis: torch.Tensor,
        unemb_dirs: Optional[torch.Tensor] = None,
    ) -> None:
        dev = self.in_proj.weight.device
        H = h_stage_tr.float().to(dev)
        Hw = h_wt2_cal.float().to(dev)

        # 1. Store protected nullspace basis (clean WT2 + past stages' keys)
        if U_prot_basis is not None and U_prot_basis.numel() > 0:
            Up = U_prot_basis.float().to(dev)
            self.U_prot = Up.contiguous()
            self._has_prot = True

        # 2. Build exact orthonormal readout subspace U_out (unembedding answer dirs + stage SVD)
        r = self.rank_out
        Hc = H - H.mean(dim=0, keepdim=True)
        vecs = []
        if unemb_dirs is not None and unemb_dirs.numel() > 0:
            uc = unemb_dirs.float().to(dev)
            uc = uc - uc.mean(dim=0, keepdim=True)
            _, _, Vt_u = torch.linalg.svd(uc, full_matrices=False)
            vecs.append(Vt_u[: min(max(2, r // 2), Vt_u.shape[0])])
        _, _, Vt_h = torch.linalg.svd(Hc, full_matrices=False)
        vecs.append(Vt_h[: min(r, Vt_h.shape[0])])
        cand = torch.cat(vecs, dim=0).T
        if cand.shape[1] < r:
            # Pad with random orthonormal cols if tiny smoke batch
            pad = torch.randn(self.d_model, r - cand.shape[1], device=dev)
            cand = torch.cat([cand, pad], dim=1)
        Q, _ = torch.linalg.qr(cand, mode="reduced")
        U = Q[:, :r].contiguous()
        self.U_out.copy_(U)
        z_tr = torch.matmul(H, U)
        self.z_mu.copy_(z_tr.mean(dim=0))
        self.z_sd.copy_(z_tr.std(dim=0).clamp(min=0.05))

        # 3. Calibrate HGv4 clean deadband vs WikiText-2 + unit prototype for Task-ID-free routing!
        hn_s = F.normalize(H, dim=-1)
        hn_w = F.normalize(Hw, dim=-1)
        proto = F.normalize(hn_s.mean(dim=0), dim=-1)
        self.proto_unit.copy_(proto)

        d_vec = hn_s.mean(dim=0) - hn_w.mean(dim=0)
        d_vec = d_vec / d_vec.norm().clamp(min=1e-6)
        self.hgv4_dir.copy_(d_vec)
        s_w = torch.matmul(hn_w, d_vec)
        s_t = torch.matmul(hn_s, d_vec)
        q999_w = float(torch.quantile(s_w, 0.999).item())
        q05_t = float(torch.quantile(s_t, 0.05).item())
        tau = max(q999_w + 0.12, 0.60 * q999_w + 0.40 * q05_t)
        self.hgv4_tau.fill_(tau)

    def _project_nullspace(self, hf: torch.Tensor) -> torch.Tensor:
        if not self._has_prot:
            return hf
        # Strict orthogonal projection onto nullspace: h_null = h - (h U_prot) U_prot^T
        return hf - torch.matmul(torch.matmul(hf, self.U_prot), self.U_prot.T)

    def hgv4_gate(self, hf: torch.Tensor) -> torch.Tensor:
        hn = F.normalize(hf, dim=-1)
        sc = torch.matmul(hn, self.hgv4_dir)
        return torch.sigmoid((sc - self.hgv4_tau) * 48.0).unsqueeze(-1)  # (B, 1)

    def routing_affinity(self, hf: torch.Tensor) -> torch.Tensor:
        """Task-ID-free routing score combining prototype cosine + HGv4 margin."""
        hn = F.normalize(hf, dim=-1)
        cos_p = torch.matmul(hn, self.proto_unit)
        hg_m = torch.matmul(hn, self.hgv4_dir) - self.hgv4_tau
        return 0.65 * cos_p + 0.35 * torch.clamp(hg_m, min=-0.5, max=0.5)

    def exact_delta_write(self, hf: torch.Tensor) -> torch.Tensor:
        # Nullspace-projected input + subtle stage coordinate signal
        h_null = self._project_nullspace(hf)
        z = F.silu(self.in_norm(self.in_proj(h_null)))
        p3 = 2.0 * torch.tanh(self.p3_proj(z))
        pos = self.tile_pos.clamp(-2.2, 2.2)
        d2 = (p3.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1)
        w = F.softmax(-d2 / (2.0 * 0.80 * 0.80), dim=-1)
        tf = self.field_net(fourier_pos_3d(pos))
        h_lat = z + torch.matmul(w, tf)
        z_hat = self.out_head(torch.cat([h_lat, p3], dim=-1))  # (B, r_out)
        z_cur = torch.matmul(hf, self.U_out)
        alpha_e = torch.sigmoid(self.erase_logit)
        # Identity-initialized Exact-Delta: preserves pretrained features at epoch 0, opens erasure when needed!
        delta_z = alpha_e * (self.z_mu.unsqueeze(0) - z_cur) + self.z_sd.unsqueeze(0) * z_hat
        return torch.matmul(delta_z, self.U_out.T)  # (B, D)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        hf = h.float()
        beta = self.hgv4_gate(hf)
        return hf + beta * self.exact_delta_write(hf)


class LiquidGrowthNullspaceTNN(nn.Module):
    """
    C5 (PROPOSED): Task-ID-Free, Replay-Free 10-Stage Mitotic Liquid Growth Bank.
      - Each arriving stage spawns ONE new `LiquidMitoticTile` (low inertia `0.15`), freezing all
        existing tiles (`inertia = 1.0`, zero gradient overwrite!).
      - Maintains a compact orthonormal protected basis `U_prot = ortho([C_clean, Q_1, ..., Q_{t-1}])`
        (ZERO raw data replay!).
      - At inference time (ZERO Task-ID!), routes each query via prototype + HGv4 affinity to the
        matching tile, gated by its clean-calibrated HGv4 deadband (`beta -> 0` on clean WikiText-2!).
    """

    def __init__(
        self,
        d_model: int,
        h_wt2_cal: torch.Tensor,
        clean_rank: int = 16,
        past_rank_per_stage: int = 4,
        rank_out: int = 12,
        d_lat: int = 16,
    ):
        super().__init__()
        self.d_model = d_model
        self.past_rank_per_stage = past_rank_per_stage
        self.rank_out = rank_out
        self.d_lat = d_lat
        self.tiles = nn.ModuleList()

        # Extract clean WikiText-2 principal subspace C_clean (once, zero test leakage!)
        Hw = h_wt2_cal.float()
        Hwc = Hw - Hw.mean(dim=0, keepdim=True)
        _, _, Vt_c = torch.linalg.svd(Hwc, full_matrices=False)
        k_c = min(clean_rank, Vt_c.shape[0], d_model // 8)
        self.register_buffer("C_clean", Vt_c[:k_c].T.contiguous())  # (D, k_c)
        self._past_key_bases: List[torch.Tensor] = []  # compact orthonormal sketches only (no raw data!)

    def _current_protected_basis(self, device: torch.device) -> torch.Tensor:
        cols = [self.C_clean.to(device)] + [b.to(device) for b in self._past_key_bases]
        M = torch.cat(cols, dim=1)
        # Cap total protected rank safely below 0.35 * d_model so new stages always retain >65% nullspace!
        max_r = min(M.shape[1], max(16, int(0.35 * self.d_model)))
        Q, _ = torch.linalg.qr(M, mode="reduced")
        return Q[:, :max_r].contiguous()

    @torch.no_grad()
    def commit_stage_key_sketch(self, h_stage_tr: torch.Tensor) -> None:
        """Appends ONLY top `past_rank_per_stage` orthonormal directions of Stage t's keys (ZERO raw data replay!)."""
        H = h_stage_tr.float().cpu()
        Hc = H - H.mean(dim=0, keepdim=True)
        _, _, Vt = torch.linalg.svd(Hc, full_matrices=False)
        k = min(self.past_rank_per_stage, Vt.shape[0])
        self._past_key_bases.append(Vt[:k].T.contiguous())

    def spawn_mitotic_tile(
        self,
        h_stage_tr: torch.Tensor,
        h_wt2_cal: torch.Tensor,
        unemb_dirs: Optional[torch.Tensor],
        device: torch.device,
    ) -> int:
        # Crystallize all existing tiles to high inertia (1.0) & hard-freeze their weights!
        for t_old in self.tiles:
            t_old.inertia = 1.0
            for p in t_old.parameters():
                p.requires_grad_(False)

        U_prot = self._current_protected_basis(device)
        tile = LiquidMitoticTile(
            d_model=self.d_model, rank_out=self.rank_out, d_lat=self.d_lat, n_subtiles=4
        ).to(device)
        tile.configure_subspaces(h_stage_tr, h_wt2_cal, U_prot, unemb_dirs=unemb_dirs)
        self.tiles.append(tile)
        return len(self.tiles) - 1

    def forward_active_train(self, h: torch.Tensor, stage_idx: int) -> torch.Tensor:
        return self.tiles[stage_idx](h)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        """Strict Task-ID-Free forward pass across all grown liquid tiles!"""
        if len(self.tiles) == 0:
            return h.float()
        hf = h.float()
        # 1. Compute HGv4 clean-vs-task gates and Task-ID-free prototype affinities
        betas = torch.cat([t.hgv4_gate(hf) for t in self.tiles], dim=-1)      # (B, K)
        affs = torch.stack([t.routing_affinity(hf) for t in self.tiles], dim=-1)  # (B, K)
        # Sharp sparse selection over active tiles (temperature 0.04) modulated by each tile's HGv4 gate!
        route_w = F.softmax(affs / 0.04, dim=-1) * betas  # (B, K) -> ~0 everywhere on clean WikiText-2!
        # Normalize only if sum > 1.0 (preserve beta -> 0 deadband!)
        denom = torch.clamp(route_w.sum(dim=-1, keepdim=True), min=1.0)
        route_w = route_w / denom
        deltas = torch.stack([t.exact_delta_write(hf) for t in self.tiles], dim=1)  # (B, K, D)
        return hf + torch.einsum("bk,bkd->bd", route_w, deltas)

    def total_storage_kb(self) -> float:
        n_params = count_params(self)
        # Include compact U_out / prototype buffers (float16 serialized)
        n_buf = sum(b.numel() for t in self.tiles for b in (t.U_out, t.z_mu, t.z_sd, t.hgv4_dir, t.proto_unit))
        return round((n_params + n_buf) * 2.0 / 1024.0, 2)
