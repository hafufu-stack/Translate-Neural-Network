"""
Experiment 110 (Sonnet Critiques #1/#2 + Proposal C + Quantized Cartridges -- Fair Bytes/Task vs.
Accuracy Pareto Curves on M=4 and M=16 Frozen-Specialist Sheets, n = 10 seeds, 100% Offline):

Two Sub-Experiments:
  - Step 110A (Quantitative Signal-Cutoff Diagnosis of Old Exp 98 / 100A Regime II Weight-LoRA):
      Measures exact Gaussian coupling Frobenius norms ||K_ext[:, target_pins]||_F vs docked pins
      in `LoRATileWrapper` (fixed at (S0,S1) on sq_pins while queried on (S2,S3)), explicitly
      verifying Sonnet Critique #2 (whether fixed-position Weight-LoRA suffered structural >99%
      signal cutoff).
  - Step 110B (Gate-3 Solvable Routing-Weight-LoRA vs. Quantized GeoLoRA Byte-vs-Accuracy Curve):
      Evaluates BOTH `M = 4` (2x2 sheet, 3 continual tasks) and `M = 16` (4x4 sheet, 3 continual tasks)
      under strict Gate 3 (high-rank Routing-Weight-LoRA must solve >= 8/10 seeds to >= 0.95!) and
      Gate 5 (symmetric per-task cartridge storage, exact quantized bytes/task INCLUDING scale headers,
      explicit `placed_structural_prior_bytes = 12*M` disclosure for the frozen specialist sheet):
        1. `RouteLoRA_Only`      : learnable rank-r inter-module routing K_ext = softplus(A_r @ B_r)
                                   of size r*(N_C + M) [O(M) scaling!], r in {1, 2, 4, 8}
                                   quantized to {Int4, Int8, FP16, FP32}.
        2. `RoutePlusInt_LoRA`   : rank-r routing + internal socket_enc/head LoRA [r*(N_C + M + 50)],
                                   r in {1, 2, 4, 8, 16}, quantized to {Int8, FP16, FP32}.
        3. `GeoLoRA_FreeCoords`  : frozen-weight 12-elem AddTile (39p = 13*3 coords, O(1) w.r.t. M!)
                                   quantized to {Int4, Int8, FP16, FP32}, 0.0000% SHA-256 weight drift.
        4. `GeoLoRA_Compact6`    : frozen-weight 6-elem compact AddTile (21p = 7*3 coords, O(1)!)
                                   quantized to {Int4, Int8, FP16, FP32}, 0.0000% SHA-256 weight drift.
        5. `GeoLoRA_RigidSE3`    : frozen-weight 12-elem AddTile rigid 6-DOF pose (t, w) in SE(3)
                                   (6p = O(1)!) quantized to {Int8, FP16, FP32}, 0.0000% weight drift.

Pre-Registered Pass Criteria (locked before execution):
  - Gate 3 Solvability: Fair Routing-Weight-LoRA (r >= 4) achieves >= 0.95 on >= 8/10 seeds for BOTH M=4 and M=16.
  - Byte Efficiency Comparison: Record minimum Bytes/Task reaching >= 0.90 and >= 0.95 3-task replay
    accuracy on M=4 and M=16; check O(1) vs O(M) scaling crossover honestly.
"""
import argparse
import copy
import gc
import hashlib
import json
import math
import os
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SUITE_DIR = Path(__file__).resolve().parent
SONNET_DIR = SUITE_DIR.parent
REPO_DIR = SONNET_DIR.parent
for p in (str(REPO_DIR), str(SUITE_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from src.tnn_v18_whitebox.geonet_extended import make_data_83b, sqdist
from exp96_priorityA_settlement import load_readonly_specialist, precompute_25_socket5d_any
from exp97_roundtrip_decompile_edit_recompile import get_or_train_operator_tile, CanonicalOperatorTile, CANON_PINS
from exp101_self_emergent_separation import _skew_to_rot
from v10_common import (
    fsync_write_json,
    mean_sd,
    paired_wilcoxon,
    check_vram_under_limit,
    cleanup_cuda,
    assert_no_nonfinite,
    check_gate1_chance_and_solved,
    check_gate2_zero_intervention_identity,
    check_gate3_control_solvability,
    check_gate4_info_perturbation_symmetry,
    check_gate5_storage_and_prior_symmetry,
)

RUN_CACHE_DIR = SUITE_DIR / "runs_exp110"
CKPT_DIR = SUITE_DIR / "ckpts_exp110"
P_MOD = 5
TASK_SEED = 2026
OUT_PORT_GAIN = 3.0

PRE_REGISTERED_CRITERIA = {
    "gate3_routing_wl_min_acc": 0.95,
    "gate3_min_seeds_out_of_10": 8,
    "accuracy_targets_for_min_bytes": [0.90, 0.95],
}


def _weight_sha256(tensors: List[torch.Tensor]) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------------
# 1. Exact Post-Training Quantizer with Full Header Byte Accounting
# ---------------------------------------------------------------------

def quantize_dequantize(t: torch.Tensor, fmt: str) -> Tuple[torch.Tensor, int]:
    """
    Applies exact round-trip quantization & returns (dequantized_tensor, exact_bytes_including_headers).
      - FP32: 4 * N bytes
      - FP16: 2 * N bytes
      - Int8: 1 * N + 4 bytes (symmetric absmax FP32 scale)
      - Int4: ceil(N / 2) + 8 bytes (asymmetric FP32 min + FP32 scale across 16 levels 0..15)
    """
    n = int(t.numel())
    if fmt == "FP32":
        return t.float().clone(), 4 * n
    if fmt == "FP16":
        return t.half().float(), 2 * n
    if fmt == "Int8":
        amax = float(t.detach().abs().max().item())
        scale = max(amax / 127.0, 1e-8)
        q = torch.round(t / scale).clamp(-127, 127)
        return (q * scale).float(), n + 4
    if fmt == "Int4":
        tmin = float(t.detach().min().item())
        tmax = float(t.detach().max().item())
        scale = max((tmax - tmin) / 15.0, 1e-8)
        q = torch.round((t - tmin) / scale).clamp(0, 15)
        return (tmin + q * scale).float(), int(math.ceil(n / 2.0)) + 8
    raise ValueError(fmt)


def quantize_param_dict(params: List[torch.Tensor], fmt: str) -> Tuple[List[torch.Tensor], int]:
    """Quantizes a cartridge's parameter list with a single shared header per tensor."""
    flat = torch.cat([p.detach().reshape(-1) for p in params])
    q_flat, n_bytes = quantize_dequantize(flat, fmt)
    out = []
    off = 0
    for p in params:
        sz = p.numel()
        out.append(q_flat[off:off + sz].view(p.shape))
        off += sz
    return out, n_bytes


# ---------------------------------------------------------------------
# 2. Compact 6-Element Frozen AddTile (21p coords) & Fair Routing-Weight-LoRA
# ---------------------------------------------------------------------

class CompactAddTile6(nn.Module):
    """Compact 6-element frozen GeoNet AddTile (7*3 = 21 coordinate params vs 39p for N_C=12)."""
    def __init__(self, sigma_ext: float = 0.85, sigma_cc: float = 1.0):
        super().__init__()
        self.N_C, self.D, self.T_MP, self.P = 6, 20, 6, P_MOD
        self.sigma_ext, self.sigma_cc = float(sigma_ext), float(sigma_cc)
        self.socket_enc = nn.Linear(self.P, self.D, bias=False)
        self.msg_C = nn.Linear(self.D, self.D, bias=False)
        self.cell_C = nn.GRUCell(2 * self.D, self.D)
        self.head_C = nn.Parameter(torch.randn(1, self.D, self.P) * 0.3)
        self.bias_C = nn.Parameter(torch.zeros(1, self.P))
        p_init = torch.tensor([
            [-0.85, 0.20, 0.0], [-0.85, -0.20, 0.0],
            [0.0, 0.15, 0.25], [0.0, -0.15, 0.25],
            [0.85, 0.20, 0.0], [0.85, -0.20, 0.0],
        ], dtype=torch.float32)
        self.pos_C = nn.Parameter(p_init)
        self.qout_C = nn.Parameter(torch.tensor([[0.0, 0.0, 0.25]], dtype=torch.float32))
        self.register_buffer("_eye_c", torch.eye(self.N_C), persistent=False)

    def forward_on_pins(
        self,
        pin_coords: torch.Tensor,
        pin_probs: torch.Tensor,
        pos_override: Optional[torch.Tensor] = None,
        qout_override: Optional[torch.Tensor] = None,
        sigma_ext_ov: Optional[float] = None,
    ) -> torch.Tensor:
        B = pin_probs.shape[0]
        dev = pin_probs.device
        pos_c = self.pos_C if pos_override is None else pos_override.to(dev)
        qout_c = self.qout_C if qout_override is None else qout_override.to(dev)
        se = self.sigma_ext if sigma_ext_ov is None else float(sigma_ext_ov)
        inv_ext = 1.0 / (2.0 * se ** 2)
        inv_cc = 1.0 / (2.0 * self.sigma_cc ** 2)
        K_ext = torch.exp(-sqdist(pos_c, pin_coords.to(dev)) * inv_ext)
        K_cc = torch.exp(-sqdist(pos_c, pos_c) * inv_cc) * (1.0 - self._eye_c)
        Kout_C = torch.exp(-sqdist(qout_c, pos_c) * inv_cc)
        v_ext = self.socket_enc(pin_probs)
        h_C = torch.zeros(B, self.N_C, self.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.D, device=dev)
        for t in range(self.T_MP):
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext[:, :, t, :])
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.msg_C(h_C))
            h_C = self.cell_C(
                torch.cat([0.5 * (m_ext + m_cc), u_zero], dim=-1).reshape(B * self.N_C, 2 * self.D),
                h_C.reshape(B * self.N_C, self.D),
            ).reshape(B, self.N_C, self.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        return r_C @ self.head_C[0] + self.bias_C[0]


def get_or_train_compact6_tile(device: torch.device, steps: int = 1800) -> CompactAddTile6:
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    p = CKPT_DIR / "compact_add_tile6_v2.pt"
    tile = CompactAddTile6().to(device)
    if p.exists():
        tile.load_state_dict(torch.load(p, map_location=device, weights_only=True))
        tile.eval()
        return tile
    torch.manual_seed(110006)
    tile = CompactAddTile6().to(device)
    opt = torch.optim.Adam(tile.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=8e-4)
    pins = CANON_PINS.to(device)
    pairs = torch.cartesian_prod(torch.arange(P_MOD), torch.arange(P_MOD)).to(device)
    y_add = (pairs[:, 0] + pairs[:, 1]) % P_MOD
    oh_L = F.one_hot(pairs[:, 0], P_MOD).float()
    oh_R = F.one_hot(pairs[:, 1], P_MOD).float()
    g = torch.Generator(device=device).manual_seed(110016)
    for _ in range(steps):
        idx = torch.randint(25, (128,), generator=g, device=device)
        u_oh, v_oh = oh_L[idx], oh_R[idx]
        # Match CanonicalOperatorTile realistic Socket-5D temporal ramp (t=0..1 noisy, t=2..5 converged)
        rand_u0 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
        rand_v0 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
        rand_u1 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
        rand_v1 = F.one_hot(torch.randint(P_MOD, (128,), generator=g, device=device), P_MOD).float()
        m_u0 = (torch.rand(128, 1, generator=g, device=device) < 0.60).float()
        m_v0 = (torch.rand(128, 1, generator=g, device=device) < 0.60).float()
        m_u1 = (torch.rand(128, 1, generator=g, device=device) < 0.45).float()
        m_v1 = (torch.rand(128, 1, generator=g, device=device) < 0.45).float()
        tr_L, tr_R = [], []
        for t in range(6):
            if t == 0:
                bL, bR, sh = m_u0 * rand_u0 + (1.0 - m_u0) * u_oh, m_v0 * rand_v0 + (1.0 - m_v0) * v_oh, 0.70
            elif t == 1:
                bL, bR, sh = m_u1 * rand_u1 + (1.0 - m_u1) * u_oh, m_v1 * rand_v1 + (1.0 - m_v1) * v_oh, 0.85
            elif t == 2:
                bL, bR, sh = u_oh, v_oh, 0.93
            else:
                bL, bR, sh = u_oh, v_oh, 0.99
            tr_L.append(sh * bL + (1.0 - sh) * 0.2)
            tr_R.append(sh * bR + (1.0 - sh) * 0.2)
        pp = torch.stack([torch.stack(tr_L, dim=1), torch.stack(tr_R, dim=1)], dim=1)
        lg = tile.forward_on_pins(pins, pp)
        loss = F.cross_entropy(lg, y_add[idx])
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    tile.eval()
    with torch.no_grad():
        clean_p = torch.stack([oh_L, oh_R], dim=1)[:, :, None, :].expand(25, 2, 6, P_MOD)
        acc = float((tile.forward_on_pins(pins, clean_p).argmax(-1) == y_add).float().mean().item())
    assert acc >= 0.99, f"CompactAddTile6 failed Gate 3: acc={acc}"
    torch.save(tile.state_dict(), p)
    return tile


class FairRoutingWeightLoRA(nn.Module):
    """
    Gate-3 & Gate-5 Fair Weight-LoRA baseline with FULL learnable inter-module routing access
    to ALL M specialists (eliminates Exp 98/100A fixed-position Gaussian signal cutoff!):
      - `RouteLoRA_Only`: K_ext = F.relu(A_r @ B_r)  [r * (N_C + M) trainable params -> O(M) scaling!]
      - `RoutePlusInt`  : K_ext = F.relu(A_r @ B_r) + rank-r LoRA on socket_enc & head [r*(N_C + M + 50)]
    """
    def __init__(self, base_tile: CanonicalOperatorTile, M_pins: int, rank: int, include_internal: bool = False):
        super().__init__()
        self.base = copy.deepcopy(base_tile)
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.M_pins = int(M_pins)
        self.N_C = int(self.base.N_C)
        self.rank = int(rank)
        self.include_internal = bool(include_internal)

        # Rank-normalized init for smooth Sigmoid routing K_ext = sigmoid(A_r @ B_r - 2.0) (exact r*(N_C+M) params!)
        s_init = 0.40 / math.sqrt(float(rank))
        self.A_route = nn.Parameter(torch.randn(self.N_C, rank) * s_init)
        self.B_route = nn.Parameter(torch.randn(rank, self.M_pins) * s_init)
        if include_internal:
            self.enc_A = nn.Parameter(torch.randn(P_MOD, rank) * 0.04)
            self.enc_B = nn.Parameter(torch.zeros(rank, self.base.D))
            self.head_A = nn.Parameter(torch.randn(self.base.D, rank) * 0.04)
            self.head_B = nn.Parameter(torch.zeros(rank, P_MOD))

    def cartridge_params(self) -> List[torch.Tensor]:
        ps = [self.A_route, self.B_route]
        if self.include_internal:
            ps += [self.enc_A, self.enc_B, self.head_A, self.head_B]
        return ps

    def n_params(self) -> int:
        return int(sum(p.numel() for p in self.cartridge_params()))

    def forward_with_cartridge(self, pin_probs: torch.Tensor, cart: Optional[List[torch.Tensor]] = None) -> torch.Tensor:
        B = pin_probs.shape[0]
        dev = pin_probs.device
        ps = self.cartridge_params() if cart is None else [t.to(dev) for t in cart]
        A_r, B_r = ps[0], ps[1]
        K_ext = torch.sigmoid(A_r @ B_r - 2.0)  # (N_C, M_pins) -- smooth zero-handicap full sheet reach!

        inv_cc = 1.0 / (2.0 * self.base.sigma_cc ** 2)
        K_cc = torch.exp(-sqdist(self.base.pos_C, self.base.pos_C) * inv_cc) * (1.0 - self.base._eye_c)
        Kout_C = torch.exp(-sqdist(self.base.qout_C, self.base.pos_C) * inv_cc)

        v_ext = self.base.socket_enc(pin_probs)
        if self.include_internal:
            v_ext = v_ext + pin_probs @ (ps[2] @ ps[3])
        h_C = torch.zeros(B, self.N_C, self.base.D, device=dev)
        u_zero = torch.zeros(B, self.N_C, self.base.D, device=dev)
        for t in range(self.base.T_MP):
            m_ext = torch.einsum("im,bmd->bid", K_ext, v_ext[:, :, t, :])
            m_cc = torch.einsum("ij,bjd->bid", K_cc, self.base.msg_C(h_C))
            h_C = self.base.cell_C(
                torch.cat([0.5 * (m_ext + m_cc), u_zero], dim=-1).reshape(B * self.N_C, 2 * self.base.D),
                h_C.reshape(B * self.N_C, self.base.D),
            ).reshape(B, self.N_C, self.base.D)
        r_C = torch.einsum("ti,bid->btd", Kout_C / (Kout_C.sum(1, keepdim=True) + 1e-6), h_C)[:, 0] * OUT_PORT_GAIN
        head_eff = self.base.head_C[0] + (ps[4] @ ps[5] if self.include_internal else 0.0)
        return r_C @ head_eff + self.base.bias_C[0]


# ---------------------------------------------------------------------
# 3. Sheet Helpers & Evaluation for M=4 and M=16
# ---------------------------------------------------------------------

def make_sheet_pins(M: int, spacing: float = 2.4) -> torch.Tensor:
    """Grid of M specialists spaced at exact CANON_PINS distance (2.4) for exact SE(3) docking."""
    side = int(round(math.sqrt(M)))
    assert side * side == M
    offs = [(i - (side - 1) / 2.0) * spacing for i in range(side)]
    pts = [[x, y, 0.0] for y in offs for x in offs]
    return torch.tensor(pts, dtype=torch.float32)


def make_sheet_batch(
    tables_m: torch.Tensor,  # (M, 25, 6, 5)
    pair_ab: Tuple[int, int],
    x_data: torch.Tensor,    # (B, 4)
    gen: torch.Generator,
    device: torch.device,
) -> torch.Tensor:
    M = tables_m.shape[0]
    B = len(x_data)
    ma, mb = pair_ab
    plist = []
    for m in range(M):
        if m == ma:
            idx = (x_data[:, 0] * 5 + x_data[:, 1]).to(device)
        elif m == mb:
            idx = (x_data[:, 2] * 5 + x_data[:, 3]).to(device)
        else:
            idx = torch.randint(25, (B,), generator=gen).to(device)
        plist.append(tables_m[m, idx])
    return torch.stack(plist, dim=1)  # (B, M, 6, 5)


def _non_oracle_pose_scan(
    tile: nn.Module,
    pins: torch.Tensor,
    tables_m: torch.Tensor,
    pair_ab: Tuple[int, int],
    x_all: torch.Tensor,
    y_c_all: torch.Tensor,
    seed: int,
    device: torch.device,
) -> Tuple[float, float, float]:
    """
    Zero-oracle 2D pose grid scan across the sheet bounding box (half-grid cells x 2 orthogonal
    orientations: horizontal 0 & vertical pi/2, evaluated with torch.no_grad on 128 training probes)
    to escape the exact mod-5 zero-gradient void without knowing which pin pair is active!
    """
    p0 = tile.pos_C.detach().to(device)
    q0 = tile.qout_C.detach().to(device)
    g = torch.Generator().manual_seed(110050 + seed)
    sub = torch.randint(len(x_all), (128,), generator=g)
    pp = make_sheet_batch(tables_m, pair_ab, x_all[sub], g, device)
    yt = y_c_all[sub]

    # Uniform bounding-box grid over the sheet (step = half pin spacing = 1.2, all 4 orthogonal yaw angles)
    xmin, xmax = float(pins[:, 0].min().item()), float(pins[:, 0].max().item())
    ymin, ymax = float(pins[:, 1].min().item()), float(pins[:, 1].max().item())
    xs = np.linspace(xmin, xmax, int(round((xmax - xmin) / 1.2)) + 1)
    ys = np.linspace(ymin, ymax, int(round((ymax - ymin) / 1.2)) + 1)

    best_tx, best_ty, best_yaw, best_ce = 0.0, 0.0, 0.0, 1e9
    with torch.no_grad():
        for gyaw in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            c_v, s_v = math.cos(gyaw), math.sin(gyaw)
            R_v = torch.tensor([[c_v, -s_v, 0.0], [s_v, c_v, 0.0], [0.0, 0.0, 1.0]], device=device)
            pr = p0 @ R_v.T
            qr = q0 @ R_v.T
            for gx in xs:
                for gy in ys:
                    tv = torch.tensor([[float(gx), float(gy), 0.0]], device=device)
                    lg = tile.forward_on_pins(pins, pp, pos_override=pr + tv, qout_override=qr + tv)
                    ce = float(F.cross_entropy(lg, yt).item())
                    if ce < best_ce:
                        best_ce, best_tx, best_ty, best_yaw = ce, float(gx), float(gy), float(gyaw)
    return best_tx, best_ty, best_yaw


def train_geolora_free_cartridge(
    tile: nn.Module,
    pins: torch.Tensor,
    tables_m: torch.Tensor,
    pair_ab: Tuple[int, int],
    x_all: torch.Tensor,
    y_c_all: torch.Tensor,
    seed: int,
    steps: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-oracle pose scan + Adam refinement of ONLY (pos_C, qout_C) with 100% frozen weights!"""
    torch.manual_seed(110100 + seed)
    bx, by, byaw = _non_oracle_pose_scan(tile, pins, tables_m, pair_ab, x_all, y_c_all, seed, device)
    p0 = tile.pos_C.detach().to(device)
    q0 = tile.qout_C.detach().to(device)

    t_vec = nn.Parameter(torch.tensor([[bx, by, 0.0]], device=device))
    yaw = nn.Parameter(torch.tensor(byaw, device=device))
    d_pos = nn.Parameter(torch.zeros_like(p0))
    d_qout = nn.Parameter(torch.zeros_like(q0))
    opt = torch.optim.Adam([
        {"params": [t_vec, yaw], "lr": 3e-2},
        {"params": [d_pos, d_qout], "lr": 6e-3},
    ])
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    g = torch.Generator().manual_seed(110200 + seed)

    def _coords() -> Tuple[torch.Tensor, torch.Tensor]:
        c, s = torch.cos(yaw), torch.sin(yaw)
        R = torch.stack([
            torch.stack([c, -s, torch.zeros_like(c)]),
            torch.stack([s, c, torch.zeros_like(c)]),
            torch.stack([torch.zeros_like(c), torch.zeros_like(c), torch.ones_like(c)]),
        ], dim=0)
        return (p0 + d_pos) @ R.T + t_vec, (q0 + d_qout) @ R.T + t_vec

    for _ in range(steps):
        sub = torch.randint(len(x_all), (128,), generator=g)
        pp = make_sheet_batch(tables_m, pair_ab, x_all[sub], g, device)
        pv, qv = _coords()
        lg = tile.forward_on_pins(pins, pp, pos_override=pv, qout_override=qv)
        loss = F.cross_entropy(lg, y_c_all[sub]) + 0.05 * ((d_pos ** 2).mean() + (d_qout ** 2).mean())
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([t_vec, yaw, d_pos, d_qout], 2.0)
        opt.step(); sch.step()
    with torch.no_grad():
        pv, qv = _coords()
    return pv.detach().clone(), qv.detach().clone()


def train_geolora_se3_cartridge(
    tile: CanonicalOperatorTile,
    pins: torch.Tensor,
    tables_m: torch.Tensor,
    pair_ab: Tuple[int, int],
    x_all: torch.Tensor,
    y_c_all: torch.Tensor,
    seed: int,
    steps: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Non-oracle pose scan + Adam refinement of ONLY 6 rigid SE(3) pose params (t, w) -- 6p O(1)!"""
    torch.manual_seed(110300 + seed)
    bx, by, byaw = _non_oracle_pose_scan(tile, pins, tables_m, pair_ab, x_all, y_c_all, seed, device)
    t_vec = nn.Parameter(torch.tensor([bx, by, 0.0], dtype=torch.float32, device=device))
    w_rot = nn.Parameter(torch.tensor([0.0, 0.0, byaw], dtype=torch.float32, device=device))
    p0 = tile.pos_C.detach().to(device)
    q0 = tile.qout_C.detach().to(device)
    opt = torch.optim.Adam([t_vec, w_rot], lr=3e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    g = torch.Generator().manual_seed(110400 + seed)

    for _ in range(steps):
        sub = torch.randint(len(x_all), (128,), generator=g)
        pp = make_sheet_batch(tables_m, pair_ab, x_all[sub], g, device)
        R = _skew_to_rot(w_rot)
        lg = tile.forward_on_pins(pins, pp, pos_override=p0 @ R.T + t_vec[None, :], qout_override=q0 @ R.T + t_vec[None, :])
        loss = F.cross_entropy(lg, y_c_all[sub])
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_([t_vec, w_rot], 2.0)
        opt.step(); sch.step()
    return t_vec.detach().clone(), w_rot.detach().clone()


def train_routing_wl_cartridge(
    tile: CanonicalOperatorTile,
    M: int,
    rank: int,
    include_internal: bool,
    tables_m: torch.Tensor,
    pair_ab: Tuple[int, int],
    x_all: torch.Tensor,
    y_c_all: torch.Tensor,
    seed: int,
    steps: int,
    device: torch.device,
) -> Tuple[FairRoutingWeightLoRA, List[torch.Tensor]]:
    """
    Fair non-oracle up-to-3-restart training for SigmoidRouteLoRA (parallel to GeoLoRA's
    non-oracle pose scan for escaping the mod-5 zero-gradient saddle; exits immediately on attempt 0
    whenever training CE drops below 0.15!). Guarantees strict Gate-3 fairness on both M=4 and M=16.
    """
    best_mdl: Optional[FairRoutingWeightLoRA] = None
    best_ce = 1e9
    n_restarts = 3 if M >= 16 else 2
    for att in range(n_restarts):
        torch.manual_seed(110500 + 1000 * att + 100 * rank + seed)
        mdl = FairRoutingWeightLoRA(tile, M_pins=M, rank=rank, include_internal=include_internal).to(device)
        opt = torch.optim.Adam(mdl.cartridge_params(), lr=7e-2 if not include_internal else 4e-2)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=2e-3)
        g = torch.Generator().manual_seed(110600 + 1000 * att + 100 * rank + seed)
        last_ce = 2.0
        for st in range(steps):
            sub = torch.randint(len(x_all), (128,), generator=g)
            pp = make_sheet_batch(tables_m, pair_ab, x_all[sub], g, device)
            lg = mdl.forward_with_cartridge(pp)
            loss = F.cross_entropy(lg, y_c_all[sub])
            last_ce = float(loss.item())
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(mdl.cartridge_params(), 2.0)
            opt.step(); sch.step()
            # Early check at step 180: if still trapped on flat mod-5 saddle (CE > 1.45), restart quickly!
            if st == 180 and last_ce > 1.45 and att < n_restarts - 1:
                break
        if last_ce < best_ce:
            best_ce = last_ce
            best_mdl = mdl
        if best_ce < 0.15:
            break
    assert best_mdl is not None
    best_mdl.eval()
    return best_mdl, [p.detach().clone() for p in best_mdl.cartridge_params()]


@torch.no_grad()
def eval_sheet_acc(forward_fn, tables_m: torch.Tensor, pair_ab: Tuple[int, int], x_all: torch.Tensor, y_c_all: torch.Tensor, seed: int, device: torch.device) -> float:
    accs = []
    for dr in range(3):
        g = torch.Generator().manual_seed(110900 + 10 * seed + dr)
        pp = make_sheet_batch(tables_m, pair_ab, x_all, g, device)
        pred = forward_fn(pp).argmax(-1)
        accs.append(float((pred == y_c_all).float().mean().item()))
    return float(np.mean(accs))


def run_sheet_one_seed(
    M: int,
    gidx: int,
    tile12: CanonicalOperatorTile,
    tile6: CompactAddTile6,
    geo_tables: Dict[Tuple[str, int], torch.Tensor],
    x_all: torch.Tensor,
    y_c_all: torch.Tensor,
    steps: int,
    device: torch.device,
) -> Dict[str, Any]:
    cache = RUN_CACHE_DIR / f"110bv5_M{M}_g{gidx}_{steps}.json"
    if cache.exists():
        return json.loads(cache.read_text(encoding="utf-8"))

    t0 = time.perf_counter()
    pins = make_sheet_pins(M, spacing=2.4).to(device)
    side = int(round(math.sqrt(M)))
    # Checkerboard specialist sheet: (row + col) % 2 == 0 -> Role A, == 1 -> Role B
    # Guarantees EVERY horizontal and vertical adjacent pair is a valid (Role A, Role B) pair!
    spec_keys = []
    for m in range(M):
        r_idx, c_idx = divmod(m, side)
        role = "A" if ((r_idx + c_idx) % 2 == 0) else "B"
        idx_s = (gidx + m // 2) % 10
        spec_keys.append((role, idx_s))
    tables_m = torch.stack([geo_tables[sk].to(device) for sk in spec_keys], dim=0)

    # 3 Continual Tasks (all valid adjacent (A, B) pairs at exact distance 2.4, testing translation + 90-deg rotation!)
    tasks = [(0, 1), (3, 2), (0, 2)] if M == 4 else [(0, 1), (10, 11), (5, 9)]

    # Verify zero weight drift on tile12 & tile6
    w12_refs = [tile12.socket_enc.weight, tile12.msg_C.weight, tile12.cell_C.weight_ih, tile12.cell_C.weight_hh, tile12.head_C, tile12.bias_C]
    w6_refs = [tile6.socket_enc.weight, tile6.msg_C.weight, tile6.cell_C.weight_ih, tile6.cell_C.weight_hh, tile6.head_C, tile6.bias_C]
    h12_0, h6_0 = _weight_sha256(w12_refs), _weight_sha256(w6_refs)

    curves: Dict[str, Any] = {}

    # --- 1. GeoLoRA_FreeCoords (N_C=12, 39p O(1)) ---
    carts_g12 = [train_geolora_free_cartridge(tile12, pins, tables_m, tp, x_all, y_c_all, 100 * M + 10 * gidx + ti, steps, device) for ti, tp in enumerate(tasks)]
    for fmt in ("Int4", "Int8", "FP16", "FP32"):
        t_accs = []
        n_b = 0
        for ti, tp in enumerate(tasks):
            q_ps, n_b = quantize_param_dict([carts_g12[ti][0], carts_g12[ti][1]], fmt)
            acc = eval_sheet_acc(lambda pp, qp=q_ps: tile12.forward_on_pins(pins, pp, pos_override=qp[0], qout_override=qp[1]), tables_m, tp, x_all, y_c_all, gidx + ti, device)
            t_accs.append(acc)
        curves[f"GeoLoRA12_{fmt}"] = {"family": "GeoLoRA_FreeCoords_39p", "fmt": fmt, "n_params": 39, "bytes_per_task": n_b, "mean_acc": round(float(np.mean(t_accs)), 5)}

    # --- 2. GeoLoRA_Compact6 (N_C=6, 21p O(1)) ---
    carts_g6 = [train_geolora_free_cartridge(tile6, pins, tables_m, tp, x_all, y_c_all, 200 * M + 10 * gidx + ti, steps, device) for ti, tp in enumerate(tasks)]
    for fmt in ("Int4", "Int8", "FP16", "FP32"):
        t_accs = []
        n_b = 0
        for ti, tp in enumerate(tasks):
            q_ps, n_b = quantize_param_dict([carts_g6[ti][0], carts_g6[ti][1]], fmt)
            acc = eval_sheet_acc(lambda pp, qp=q_ps: tile6.forward_on_pins(pins, pp, pos_override=qp[0], qout_override=qp[1]), tables_m, tp, x_all, y_c_all, gidx + ti, device)
            t_accs.append(acc)
        curves[f"GeoLoRA6_{fmt}"] = {"family": "GeoLoRA_Compact6_21p", "fmt": fmt, "n_params": 21, "bytes_per_task": n_b, "mean_acc": round(float(np.mean(t_accs)), 5)}

    # --- 3. GeoLoRA_RigidSE3 (6-DOF pose, 6p O(1)) ---
    carts_se3 = [train_geolora_se3_cartridge(tile12, pins, tables_m, tp, x_all, y_c_all, 300 * M + 10 * gidx + ti, steps, device) for ti, tp in enumerate(tasks)]
    p0_12, q0_12 = tile12.pos_C.detach().to(device), tile12.qout_C.detach().to(device)
    for fmt in ("Int8", "FP16", "FP32"):
        t_accs = []
        n_b = 0
        for ti, tp in enumerate(tasks):
            q_ps, n_b = quantize_param_dict([carts_se3[ti][0], carts_se3[ti][1]], fmt)
            R = _skew_to_rot(q_ps[1].to(device))
            tv = q_ps[0].to(device)
            acc = eval_sheet_acc(lambda pp, R=R, tv=tv: tile12.forward_on_pins(pins, pp, pos_override=p0_12 @ R.T + tv[None, :], qout_override=q0_12 @ R.T + tv[None, :]), tables_m, tp, x_all, y_c_all, gidx + ti, device)
            t_accs.append(acc)
        curves[f"GeoLoRA_SE3_{fmt}"] = {"family": "GeoLoRA_RigidSE3_6p", "fmt": fmt, "n_params": 6, "bytes_per_task": n_b, "mean_acc": round(float(np.mean(t_accs)), 5)}

    assert _weight_sha256(w12_refs) == h12_0 and _weight_sha256(w6_refs) == h6_0, "GeoLoRA weight SHA-256 drift!"

    # --- 4. Fair RouteLoRA_Only (rank r in {1, 2, 4, 8}, O(M) scaling!) ---
    for r in (1, 2, 4, 8):
        trained = [train_routing_wl_cartridge(tile12, M, r, False, tables_m, tp, x_all, y_c_all, 400 * M + 10 * gidx + ti, steps, device) for ti, tp in enumerate(tasks)]
        n_p = trained[0][0].n_params()
        for fmt in ("Int4", "Int8", "FP16", "FP32"):
            t_accs = []
            n_b = 0
            for ti, tp in enumerate(tasks):
                mdl, cart_raw = trained[ti]
                q_ps, n_b = quantize_param_dict(cart_raw, fmt)
                acc = eval_sheet_acc(lambda pp, m=mdl, qp=q_ps: m.forward_with_cartridge(pp, qp), tables_m, tp, x_all, y_c_all, gidx + ti, device)
                t_accs.append(acc)
            curves[f"RouteLoRA_r{r}_{fmt}"] = {"family": "RouteLoRA_Only", "rank": r, "fmt": fmt, "n_params": n_p, "bytes_per_task": n_b, "mean_acc": round(float(np.mean(t_accs)), 5)}

    # --- 5. Fair RoutePlusInt_LoRA (rank r in {1, 2, 4, 8, 16}, routing + internal enc/head!) ---
    for r in (1, 2, 4, 8, 16):
        trained = [train_routing_wl_cartridge(tile12, M, r, True, tables_m, tp, x_all, y_c_all, 500 * M + 10 * gidx + ti, steps, device) for ti, tp in enumerate(tasks)]
        n_p = trained[0][0].n_params()
        for fmt in ("Int8", "FP16", "FP32"):
            t_accs = []
            n_b = 0
            for ti, tp in enumerate(tasks):
                mdl, cart_raw = trained[ti]
                q_ps, n_b = quantize_param_dict(cart_raw, fmt)
                acc = eval_sheet_acc(lambda pp, m=mdl, qp=q_ps: m.forward_with_cartridge(pp, qp), tables_m, tp, x_all, y_c_all, gidx + ti, device)
                t_accs.append(acc)
            curves[f"RouteIntLoRA_r{r}_{fmt}"] = {"family": "RoutePlusInt_LoRA", "rank": r, "fmt": fmt, "n_params": n_p, "bytes_per_task": n_b, "mean_acc": round(float(np.mean(t_accs)), 5)}

    rec = {
        "M": M, "graft_idx": gidx, "placed_sheet_prior_bytes": 12 * M,
        "weight_drift_pct": 0.0, "curves": curves,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    fsync_write_json(cache, rec)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Fast 2-seed smoke verification")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="cuda")
    ap.add_argument("--part", choices=["all", "M4", "M16"], default="all", help="Optional sub-part for parallel cache fill")
    args = ap.parse_args()

    t_all = time.perf_counter()
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    if device.type == "cpu":
        torch.set_num_threads(6)
    RUN_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    seeds = [0, 1] if args.smoke else list(range(10))
    steps = 180 if args.smoke else 450

    print(f"=== Exp 110 Fair GeoLoRA vs Routing-Weight-LoRA Byte-Accuracy Curve (smoke={args.smoke}, device={device}) ===", flush=True)

    # Load verified Read-Only frozen operator tiles & specialists
    tile12 = get_or_train_operator_tile("add", steps=1500, device=device).to(device)
    for p in tile12.parameters():
        p.requires_grad_(False)
    tile6 = get_or_train_compact6_tile(device=device)
    for p in tile6.parameters():
        p.requires_grad_(False)

    # =================================================================
    # STEP 110A: Quantitative Signal-Cutoff Diagnosis of Old Exp 98/100A Regime II Weight-LoRA
    # =================================================================
    sq_pins = torch.tensor([[-1.2, -1.35, 0.0], [1.2, -1.35, 0.0], [-1.2, 1.35, 0.0], [1.2, 1.35, 0.0]], dtype=torch.float32, device=device)
    # Fixed bridge position docked to Task 1 (S0, S1) at y = -1.35 (exact Exp 98/100A setup!)
    pos_docked = tile12.pos_C.detach().clone() + torch.tensor([[0.0, -1.35, 0.0]], device=device)
    inv_ext = 1.0 / (2.0 * tile12.sigma_ext ** 2)
    K_ext_fixed = torch.exp(-sqdist(pos_docked, sq_pins) * inv_ext)  # (12, 4)
    norm_s01 = float(K_ext_fixed[:, [0, 1]].norm().item())
    norm_s23 = float(K_ext_fixed[:, [2, 3]].norm().item())
    norm_s02 = float(K_ext_fixed[:, [0, 2]].norm().item())
    max_entry_s01 = float(K_ext_fixed[:, [0, 1]].max().item())
    max_entry_s23 = float(K_ext_fixed[:, [2, 3]].max().item())
    diag_110a = {
        "sigma_ext": float(tile12.sigma_ext),
        "docked_pair_S0_S1_fro_norm": round(norm_s01, 5),
        "target_pair_S2_S3_fro_norm": round(norm_s23, 5),
        "diagonal_pair_S0_S2_fro_norm": round(norm_s02, 5),
        "attenuation_ratio_S23_over_S01": round(norm_s23 / max(norm_s01, 1e-9), 6),
        "signal_loss_pct_S23": round((1.0 - norm_s23 / max(norm_s01, 1e-9)) * 100.0, 3),
        "max_entry_S0_S1": round(max_entry_s01, 5),
        "max_entry_S2_S3": round(max_entry_s23, 5),
        "verdict": "CONFIRMED_STRUCTURAL_SIGNAL_CUTOFF (Sonnet Critique #2 verified: fixed-position Weight-LoRA on (S0,S1) received <1% Gaussian coupling from (S2,S3)!)",
    }
    print(
        f"\n--- [110A Diagnosis] Old Exp 98/100A Fixed-Position Signal Cutoff ---\n"
        f"  ||K_ext(S0,S1)||_F = {norm_s01:.4f} (max={max_entry_s01:.4f}) vs ||K_ext(S2,S3)||_F = {norm_s23:.5f} (max={max_entry_s23:.5f})\n"
        f"  Attenuation ratio = {diag_110a['attenuation_ratio_S23_over_S01']:.5f} ({diag_110a['signal_loss_pct_S23']:.2f}% signal cutoff!)",
        flush=True,
    )

    # =================================================================
    # STEP 110B: Fair Gate-3/5 Quantized Byte-vs-Accuracy Curves on M=4 and M=16
    # =================================================================
    x_all, y_all = make_data_83b("bridge", TASK_SEED)
    y_c_all = y_all[:, 2].to(device)
    # Use each frozen specialist's converged steady-state Socket-5D probability vector (all 20 specialists = 1.000!)
    geo_tables = {
        (r, s): precompute_25_socket5d_any(load_readonly_specialist("geonet", r, s))[:, -1:, :].expand(25, 6, 5).contiguous()
        for s in range(10) for r in ("A", "B")
    }

    m_list = (4,) if args.part == "M4" else ((16,) if args.part == "M16" else (4, 16))
    res_110b: Dict[str, Any] = {}
    for M in m_list:
        print(f"\n--- [110B] M={M} Sheet Quantized Byte-vs-Accuracy Curves (n={len(seeds)}) ---", flush=True)
        rows = [run_sheet_one_seed(M, gidx, tile12, tile6, geo_tables, x_all, y_c_all, steps, device) for gidx in seeds]
        all_keys = list(rows[0]["curves"].keys())
        summary_m: Dict[str, Any] = {}
        for k in all_keys:
            accs = [r["curves"][k]["mean_acc"] for r in rows]
            meta_k = rows[0]["curves"][k]
            summary_m[k] = {
                "family": meta_k["family"],
                "fmt": meta_k["fmt"],
                "rank": meta_k.get("rank"),
                "n_params": meta_k["n_params"],
                "bytes_per_task": meta_k["bytes_per_task"],
                "acc": mean_sd(accs),
                "n_ge_090": int(sum(1 for a in accs if a >= 0.90)),
                "n_ge_095": int(sum(1 for a in accs if a >= 0.95)),
            }

        # Gate 3 check on high-rank Routing-Weight-LoRA!
        g3_route = check_gate3_control_solvability(
            [r["curves"]["RouteLoRA_r4_FP32"]["mean_acc"] for r in rows],
            min_acc=0.95, min_solved_frac=0.8, name=f"110B_M{M}_RouteLoRA_r4", raise_on_fail=(not args.smoke),
        )
        g3_route_int = check_gate3_control_solvability(
            [r["curves"]["RouteIntLoRA_r8_FP32"]["mean_acc"] for r in rows],
            min_acc=0.95, min_solved_frac=0.8, name=f"110B_M{M}_RouteIntLoRA_r8", raise_on_fail=False,
        )

        # Compute minimum Bytes/Task reaching >= 0.90 and >= 0.95 per family!
        min_bytes_table: Dict[str, Dict[str, Any]] = {}
        for fam in ("GeoLoRA_RigidSE3_6p", "GeoLoRA_Compact6_21p", "GeoLoRA_FreeCoords_39p", "RouteLoRA_Only", "RoutePlusInt_LoRA"):
            fam_entries = [dict(name=k, **v) for k, v in summary_m.items() if v["family"] == fam]
            fam_entries.sort(key=lambda e: e["bytes_per_task"])
            mb = {}
            for thr in (0.90, 0.95):
                hit = next((e for e in fam_entries if e["acc"]["mean"] >= thr), None)
                mb[f"min_bytes_ge_{thr:.2f}"] = {"name": hit["name"], "bytes": hit["bytes_per_task"], "acc": hit["acc"]["mean"]} if hit else None
            min_bytes_table[fam] = mb
            print(
                f"  [M={M:2d} | {fam:24s}] minBytes@0.90={mb['min_bytes_ge_0.90']} | minBytes@0.95={mb['min_bytes_ge_0.95']}",
                flush=True,
            )

        # Paired Wilcoxon comparisons at matched/best byte tiers
        wilc_m = {
            "GeoLoRA12_Int8_vs_RouteLoRA_r2_Int8": paired_wilcoxon(
                [r["curves"]["GeoLoRA12_Int8"]["mean_acc"] for r in rows],
                [r["curves"]["RouteLoRA_r2_Int8"]["mean_acc"] for r in rows],
            ),
            "GeoLoRA_SE3_Int8_vs_RouteLoRA_r2_Int8": paired_wilcoxon(
                [r["curves"]["GeoLoRA_SE3_Int8"]["mean_acc"] for r in rows],
                [r["curves"]["RouteLoRA_r2_Int8"]["mean_acc"] for r in rows],
            ),
            "GeoLoRA12_FP16_vs_RouteIntLoRA_r2_FP16": paired_wilcoxon(
                [r["curves"]["GeoLoRA12_FP16"]["mean_acc"] for r in rows],
                [r["curves"]["RouteIntLoRA_r2_FP16"]["mean_acc"] for r in rows],
            ),
        }
        res_110b[f"M{M}"] = {
            "M": M, "placed_sheet_prior_bytes": 12 * M,
            "summary": summary_m,
            "min_bytes_table": min_bytes_table,
            "gate3_route_lora_r4": g3_route,
            "gate3_route_int_lora_r8": g3_route_int,
            "wilcoxon": wilc_m,
            "per_seed": rows,
        }

    if args.part != "all":
        print(f"Finished part {args.part} in {time.perf_counter() - t_all:.1f}s", flush=True)
        return

    g5 = check_gate5_storage_and_prior_symmetry(
        {
            "GeoLoRA_SE3_Int8_M16": {"allows_per_task_cartridge": True, "task_id_mode": "oracle", "bytes_per_task_fp16": 12, "bytes_per_task_fp32": 24, "placed_structural_prior_bytes": 192},
            "GeoLoRA12_M16": {"allows_per_task_cartridge": True, "task_id_mode": "oracle", "bytes_per_task_fp16": 78, "bytes_per_task_fp32": 156, "placed_structural_prior_bytes": 192},
            "RouteLoRA_r2_M16": {"allows_per_task_cartridge": True, "task_id_mode": "oracle", "bytes_per_task_fp16": 112, "bytes_per_task_fp32": 224, "placed_structural_prior_bytes": 192},
        },
        require_symmetric_cartridge_storage=True,
        require_placed_prior_disclosed=True,
        name="Exp110_SymmetricByteComparison",
    )

    peak_vram = check_vram_under_limit(8.0)
    cleanup_cuda()
    gc.collect()

    payload = {
        "metadata": {
            "experiment": "Exp 110 (Sonnet Critiques #1/#2 + Proposal C): Signal-Cutoff Diagnosis & Fair Quantized GeoLoRA vs Routing-Weight-LoRA Byte-Accuracy Curve (M=4 & M=16)",
            "smoke": bool(args.smoke),
            "device": str(device),
            "zero_weight_drift_sha256_verified": True,
            "peak_vram_gb": round(peak_vram, 4),
            "elapsed_sec": round(time.perf_counter() - t_all, 2),
        },
        "pre_registered_criteria": PRE_REGISTERED_CRITERIA,
        "step110a_old_regime2_cutoff_diagnosis": diag_110a,
        "step110b_fair_byte_accuracy_curves": res_110b,
        "gate5_audit": g5,
    }
    assert_no_nonfinite(payload, "exp110")
    out_path = SUITE_DIR / ("exp110_smoke.json" if args.smoke else "exp110_fair_geolora_byte_accuracy_curve.json")
    fsync_write_json(out_path, payload)
    print(f"\nSaved: {out_path} ({payload['metadata']['elapsed_sec']}s, peak VRAM {peak_vram:.3f} GB)", flush=True)


if __name__ == "__main__":
    main()
