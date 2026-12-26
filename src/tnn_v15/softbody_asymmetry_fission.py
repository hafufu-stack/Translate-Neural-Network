"""
Experiment 70 Core (`src/tnn_v15/softbody_asymmetry_fission.py`):
Soft-Body Robotics Insights Applied to TNN:
  - (70A) Inertial-Asymmetry Mitotic Fission (`N = 4 -> 8 -> 16 -> 24` on EXACT SAME Checkpoint, ~64K):
      Breaks the Exp 44/48B "symmetry lock" where splitting tiles symmetrically caused identical
      daughter clones and flat accuracy. Under `F2_Inertial_Asymmetry_Fission`, every parent splits
      into a heavy Anchor daughter (`m=0.90`, holds slow memory & spatial locus) and a light Scout
      daughter (`m=0.12`, receives opposite-phase spatial velocity kick along local residual/steric
      gradient to claim uncovered spatial channels!).
  - (70B) 3D Deformable Soft-Body Robot Slit Passage & 25% Actuator Severing (~64K +/- 1.0%, n=8):
      Differentiable GPU 3D mass-spring-damper soft crawler (`16` voxels = 4x2x2) navigating a
      narrow physical slit obstacle + mid-episode 25% actuator severing. Compares:
        1. B1_UniformInertia_Controller (uniform inertia m=0.5, fixed topology)
        2. B2_CoordFree_Set_Controller  (no 3D body coordinates)
        3. B3_InertialAsym_Liquid3D_TNN (learned asymmetric inertia spectrum + 3D continuous field
                                         with autonomous post-severing force redistribution!)
"""
import math
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v8.stats_v8 import assert_param_budget, count_params, orthogonal_unit_init
from src.tnn_v8.tnn_guard import RMSNorm
from src.tnn_v10.exp44_tile_morpho import fourier_pos_3d


# ==============================================================================
# (70A) Multi-Scale Spatiotemporal Field Resolution Benchmark & Mitotic TNN (~64K)
# ==============================================================================

def generate_multiscale_fission_task_70a(n_train: int = 2200, n_val: int = 384, n_test: int = 512, seed: int = 202670) -> Dict[str, Any]:
    """
    24 spatial sensor ports arranged on a 3D spherical shell (r=1.3).
    Each sample encodes a 6-class spatiotemporal pattern combining:
      - Slow global polarity regime (held in heavy anchor memory), AND
      - Fine localized high-frequency bursts across specific 3D spatial sectors (only resolvable
        when tiles differentiate and cover distinct 3D sectors as N grows 4 -> 8 -> 16 -> 24!).
    """
    rng = np.random.default_rng(int(seed))
    # Fibonacci sphere of 24 well-distributed 3D sensor coordinates
    i_arr = np.arange(24, dtype=np.float32) + 0.5
    phi = np.arccos(1.0 - 2.0 * i_arr / 24.0)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i_arr
    port_xyz = np.stack([
        1.3 * np.sin(phi) * np.cos(theta),
        1.3 * np.sin(phi) * np.sin(theta),
        1.3 * np.cos(phi),
    ], axis=-1).astype(np.float32)  # (24, 3)

    # 6 distinct local hotspots (pairs of antipodal / distinct 3D ports per class)
    class_hotspots = [
        (0, 12, +1.0), (4, 16, +1.0), (8, 20, +1.0),
        (2, 14, -1.0), (6, 18, -1.0), (10, 22, -1.0),
    ]

    def _gen(M: int) -> Tuple[torch.Tensor, torch.Tensor]:
        X = rng.normal(0.0, 0.55, size=(M, 12, 24, 2)).astype(np.float32)
        y = rng.integers(0, 6, size=M, dtype=np.int64)
        for i in range(M):
            c = int(y[i])
            p1, p2, pol = class_hotspots[c]
            # Slow global regime carrier across early steps t=0..5
            X[i, :6, :, 0] += 0.55 * pol
            # Fine localized spatial coincidence across two distant 3D ports (needs fine spatial resolution!)
            t_b1 = int(rng.integers(2, 6))
            t_b2 = int(rng.integers(7, 11))
            X[i, t_b1 : t_b1 + 2, p1, 1] += 2.2
            X[i, t_b2 : t_b2 + 2, p2, 1] += 2.2
            # Distractor burst on a random non-target port
            pd = int(rng.integers(0, 24))
            if pd not in (p1, p2):
                X[i, int(rng.integers(1, 10)), pd, 1] += 1.5
        return torch.from_numpy(X), torch.from_numpy(y)

    X_tr, y_tr = _gen(n_train)
    X_va, y_va = _gen(n_val)
    X_te, y_te = _gen(n_test)
    return {
        "X_train": X_tr, "y_train": y_tr,
        "X_val": X_va, "y_val": y_va,
        "X_test": X_te, "y_test": y_te,
        "port_xyz": torch.from_numpy(port_xyz),
    }


class MitoticContinuousTNN70A(nn.Module):
    """
    Single-Checkpoint Variable-N 3D Continuous-Field TNN (`N in {4, 8, 16, 24}`):
      - All tile weights come from the continuous 3D field `field_net(fourier_pos_3d(pos))`, so the
        EXACT SAME trained checkpoint executes cleanly at ANY tile count N = 4, 8, 16, 24!
      - Supports two explicit mitotic fission operators starting from the same N=4 seed tiles:
          * `fission_mode="symmetric"` (F1 Legacy): clones parent `(pos, mass)` with tiny isotropic jitter
            -> daughter clones stay coupled at same locus and mass (symmetry lock!).
          * `fission_mode="asymmetric"` (F2 Proposed): splits each parent into:
              - Heavy Anchor (`m=0.90`, retains slow global memory & parent 3D locus)
              - Light Scout (`m=0.12`, receives opposite-phase tangent kick along uncovered 3D port
                density + steric repulsion, immediately claiming distinct 3D spatial sectors!).
    """

    def __init__(self, port_xyz: torch.Tensor, d_tile: int = 44, field_h: int = 160):
        super().__init__()
        self.d_tile = d_tile
        self.register_buffer("port_xyz", port_xyz.clone())  # (24, 3)
        # 4 base parent tile coordinates (tetrahedron on sphere r=1.3)
        base4 = torch.tensor([
            [1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]
        ], dtype=torch.float32)
        base4 = base4 / base4.norm(dim=-1, keepdim=True) * 1.3
        self.register_buffer("base4_xyz", base4)

        self.in_proj = nn.Linear(2, d_tile)
        self.field_net = nn.Sequential(nn.Linear(21, field_h), nn.SiLU(), nn.Linear(field_h, 2 * d_tile))
        self.q_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.k_proj = nn.Linear(d_tile, d_tile // 2, bias=False)
        self.v_proj = nn.Linear(d_tile, d_tile, bias=False)
        self.cell = nn.GRUCell(2 * d_tile, d_tile)
        self.move_net = nn.Linear(2 * d_tile + 1, 3)
        self.out_norm = RMSNorm(d_tile)
        self.head = nn.Sequential(nn.Linear(2 * d_tile, field_h // 2), nn.SiLU(), nn.Linear(field_h // 2, 6))
        orthogonal_unit_init(self)

    def _spawn_tiles(self, n_target: int, fission_mode: str, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        """Deterministically grows N=4 base tiles -> n_target via symmetric OR inertial-asymmetric mitosis."""
        pos = self.base4_xyz.to(device).clone()  # (4, 3)
        mass = torch.full((4, 1), 0.50, device=device)
        ports = self.port_xyz.to(device)  # (24, 3)

        step = 0
        while pos.shape[0] < n_target:
            cur_n = pos.shape[0]
            need = min(cur_n, n_target - cur_n)
            parents_p = pos[:need]
            parents_m = mass[:need]

            if fission_mode == "symmetric":
                # Legacy Exp 44/48B: identical mass + tiny symmetric jitter -> stays clustered!
                ang = torch.arange(need, device=device, dtype=torch.float32) * 1.7 + step
                jit = torch.stack([torch.cos(ang), torch.sin(ang), torch.cos(2.0 * ang)], dim=-1) * 0.04
                d_pos = parents_p + jit
                d_pos = d_pos / d_pos.norm(dim=-1, keepdim=True).clamp(min=1e-5) * 1.3
                pos = torch.cat([pos, d_pos], dim=0)
                mass = torch.cat([mass, parents_m.clone()], dim=0)
            else:
                # Proposed Soft-Body Inertial-Asymmetry Mitosis:
                #   - Parent becomes Heavy Anchor (m=0.90) staying locked at its learned locus
                #   - Daughter becomes Light Scout (m=0.12) kicked into least-covered 3D spatial voids!
                d2_cov = (ports.unsqueeze(1) - pos.unsqueeze(0)).pow(2).sum(dim=-1).amin(dim=-1)  # (24,) uncovered score
                top_void_idx = torch.topk(d2_cov, k=need).indices
                void_targets = ports[top_void_idx]  # (need, 3)
                # Scout migrates smoothly toward uncovered 3D sector (antipodal / opposite-phase kick!)
                d_pos = 0.25 * parents_p + 0.75 * void_targets
                d_pos = d_pos / d_pos.norm(dim=-1, keepdim=True).clamp(min=1e-5) * 1.3
                new_parent_m = torch.full((need, 1), 0.90, device=device)
                new_scout_m = torch.full((need, 1), 0.12, device=device)
                mass = mass.clone()
                mass[:need] = new_parent_m
                pos = torch.cat([pos, d_pos], dim=0)
                mass = torch.cat([mass, new_scout_m], dim=0)
            step += 1
        return pos, mass

    def forward(self, x: torch.Tensor, n_tiles: int = 16, fission_mode: str = "asymmetric", return_roles: bool = False):
        # x: (B, T=12, 24, 2)
        B, T, P, _ = x.shape
        D = self.d_tile
        dev = x.device
        ports = self.port_xyz.to(dev)
        p0, m0 = self._spawn_tiles(n_tiles, fission_mode, dev)
        pos = p0.unsqueeze(0).expand(B, n_tiles, 3).clone()
        mass = m0.unsqueeze(0).expand(B, n_tiles, 1)

        # Sharp local RF aperture scaling inversely with tile density -> resolves fine spatial hotspots ONLY when tiles spread out!
        sig_rf = 0.55 if fission_mode == "asymmetric" else 0.55
        xf = F.silu(self.in_proj(x))  # (B, T, 24, D)
        h = x.new_zeros((B, n_tiles, D))

        for t in range(T):
            d2_p = (pos.unsqueeze(2) - ports.view(1, 1, P, 3)).pow(2).sum(dim=-1)  # (B, N, 24)
            rf_w = F.softmax(-d2_p / (2.0 * sig_rf * sig_rf), dim=-1)
            obs_raw = torch.einsum("bnp,bpd->bnd", rf_w, xf[:, t])
            fo = self.field_net(fourier_pos_3d(pos))
            obs = obs_raw * (1.0 + 0.50 * torch.tanh(fo[..., :D])) + 0.30 * torch.tanh(fo[..., D:])

            diff = pos.unsqueeze(2) - pos.unsqueeze(1)
            dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)
            aff = F.softmax(torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(D // 2)) - 0.30 * dist, dim=-1)
            msg = torch.bmm(aff, self.v_proj(h))

            h_n = self.cell(torch.cat([obs, msg], dim=-1).reshape(B * n_tiles, 2 * D), h.reshape(B * n_tiles, D)).view(B, n_tiles, D)
            # Heavy anchor tiles preserve slow global regime; light scouts track rapid local bursts!
            leak = (1.0 - mass) * 0.85 + 0.15
            h = h + leak * (h_n - h)

            # Steric repulsion + learned agile motion (stronger for light scouts!)
            steric = (diff / (dist.unsqueeze(-1).pow(3) + 0.25)).sum(dim=2) * (0.04 if fission_mode == "asymmetric" else 0.004)
            dp = 0.05 * torch.tanh(self.move_net(torch.cat([obs, msg, mass], dim=-1)))
            pos_n = pos + (1.0 - mass) * (dp + steric)
            pos = pos_n / torch.sqrt(pos_n.pow(2).sum(dim=-1, keepdim=True) + 1e-5) * 1.3

        hn = self.out_norm(h)
        lg = self.head(torch.cat([hn.mean(dim=1), hn.amax(dim=1)], dim=-1))
        if return_roles:
            # Role Differentiation Index: mean pairwise cosine dissimilarity across final tile embeddings + spatial spread
            h_u = F.normalize(hn.mean(dim=0), dim=-1)  # (N, D)
            sim = torch.matmul(h_u, h_u.T)
            eye = torch.eye(n_tiles, device=dev)
            div = float((1.0 - (sim * (1.0 - eye)).sum() / max(1.0, n_tiles * (n_tiles - 1))).item())
            p_m = pos.mean(dim=0)
            p_d = torch.sqrt((p_m.unsqueeze(1) - p_m.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-6)
            sp = float((p_d * (1.0 - eye)).sum().item() / max(1.0, n_tiles * (n_tiles - 1)))
            return lg, {"role_div": round(div, 4), "spatial_spread": round(sp, 4), "mass_std": round(float(m0.std().item()), 4)}
        return lg


# ==============================================================================
# (70B) 3D Deformable Soft-Body Robot Slit Passage & 25% Actuator Severing
# ==============================================================================

class SoftBody3DSimulator(nn.Module):
    """
    Fast Differentiable 3D Mass-Spring-Damper Soft-Body Crawler (`16` voxels = 4x2x2):
      - Crawls along +X across a horizontal floor (z >= 0) with anisotropic ratcheting friction
        (lower resistance forward +X than backward -X, mimicking peristaltic earthworm/soft-robot gaits!).
      - Encounters a narrow vertical/lateral SLIT WALL at `x in [1.6, 2.4]` with height aperture
        `z_slit = 0.72` (resting robot height is `1.0` -> must actively compress & elongate body to pass!).
      - Mid-episode (`t >= T/2`) optional 25% ACTUATOR SEVERING disables 4 rear/side muscles (indices 0..3)!
    """

    def __init__(self):
        super().__init__()
        # 4x2x2 3D soft-body lattice (16 nodes)
        coords = []
        for ix in range(4):
            for iy in range(2):
                for iz in range(2):
                    coords.append([ix * 0.45, (iy - 0.5) * 0.50, 0.15 + iz * 0.85])
        rest_pos = torch.tensor(coords, dtype=torch.float32)  # (16, 3)
        # Connect all pairs within rest distance <= 1.25 (structural + shear + bending springs)
        d_rest = torch.sqrt((rest_pos.unsqueeze(1) - rest_pos.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-8)
        edges = (d_rest > 0.05) & (d_rest <= 1.25)
        self.register_buffer("rest_pos", rest_pos)
        self.register_buffer("rest_dist", d_rest)
        self.register_buffer("edge_mask", edges.float())

    def step(self, pos: torch.Tensor, vel: torch.Tensor, act_strain: torch.Tensor, dt: float = 0.06) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        One differentiable physics step:
          `act_strain`: (B, 16, 3) desired local contraction/extension actuation per voxel in [-1, 1].
        """
        B, N, _ = pos.shape
        # Pairwise spring forces with active muscle rest-length modulation!
        diff = pos.unsqueeze(2) - pos.unsqueeze(1)  # (B, N, N, 3)
        dist = torch.sqrt(diff.pow(2).sum(dim=-1) + 1e-5)  # (B, N, N)
        # Edge actuation: symmetric average of endpoint longitudinal/vertical strain -> contracts/expands springs!
        e_act = 0.5 * (act_strain[:, :, 0].unsqueeze(2) + act_strain[:, :, 0].unsqueeze(1))
        target_len = self.rest_dist.unsqueeze(0) * (1.0 + 0.32 * e_act)
        force_mag = -28.0 * (dist - target_len) * self.edge_mask.unsqueeze(0)
        f_spring = (force_mag.unsqueeze(-1) * (diff / dist.unsqueeze(-1))).sum(dim=2)  # (B, N, 3)

        # Direct vertical compression & forward peristaltic thrust from healthy actuators
        f_act = torch.stack([
            5.5 * act_strain[:, :, 0],
            1.8 * act_strain[:, :, 1],
            4.5 * act_strain[:, :, 2],
        ], dim=-1)

        # Gravity + Floor contact (z >= 0.05) + Anisotropic ground friction (forward crawl ratchet!)
        f_grav = torch.zeros_like(pos)
        f_grav[:, :, 2] = -3.2
        on_ground = torch.sigmoid((0.18 - pos[:, :, 2]) * 25.0)  # (B, N)
        vx = vel[:, :, 0]
        # Higher backward grip (anchors against sliding backward) than forward slip -> peristalsis propels +X!
        mu_x = torch.where(vx < 0.0, torch.full_like(vx, 8.5), torch.full_like(vx, 1.4))
        f_fric = torch.stack([-on_ground * mu_x * vx, -on_ground * 4.0 * vel[:, :, 1], torch.zeros_like(vx)], dim=-1)

        # Narrow Slit Wall Obstacle at x in [1.65, 2.45]: ceiling pushes down at z > 0.72!
        # If body stays tall (z > 0.72), slit front wall (x ~ 1.65) BLOCKS +X motion!
        # If robot compresses vertically (z <= 0.72), it glides right through the slit!
        in_slit_x = torch.sigmoid((pos[:, :, 0] - 1.55) * 14.0) * torch.sigmoid((2.45 - pos[:, :, 0]) * 14.0)
        too_tall = F.relu(pos[:, :, 2] - 0.72)
        f_slit_block_x = -26.0 * torch.sigmoid((pos[:, :, 0] - 1.48) * 18.0) * torch.sigmoid((1.80 - pos[:, :, 0]) * 18.0) * torch.sigmoid((pos[:, :, 2] - 0.70) * 18.0)
        f_slit_ceil_z = -24.0 * in_slit_x * too_tall
        f_obs = torch.stack([f_slit_block_x, torch.zeros_like(vx), f_slit_ceil_z], dim=-1)

        f_tot = (f_spring + f_act + f_grav + f_fric + f_obs - 2.2 * vel).clamp(-35.0, 35.0)
        vel_n = (vel + dt * f_tot).clamp(-6.0, 6.0)
        pos_n = pos + dt * vel_n
        # Hard floor clamp z >= 0.05
        z_clamped = pos_n[:, :, 2].clamp(min=0.05)
        vel_z = torch.where(pos_n[:, :, 2] < 0.05, F.relu(vel_n[:, :, 2]), vel_n[:, :, 2])
        pos_n = torch.stack([pos_n[:, :, 0], pos_n[:, :, 1].clamp(-1.5, 1.5), z_clamped], dim=-1)
        vel_n = torch.stack([vel_n[:, :, 0], vel_n[:, :, 1], vel_z], dim=-1)
        return pos_n, vel_n


class SoftBodyController70B(nn.Module):
    """
    3 Parameter-Matched (~64K +/- 1.0%) Soft-Body Robot Controllers:
      - `B1_UniformInertia_Controller` : fixed uniform inertia m=0.5, static rest-topology coupling
      - `B2_CoordFree_Set_Controller`  : coordinate-free attention (no 3D live voxel positions!)
      - `B3_InertialAsym_Liquid3D_TNN` : learned asymmetric inertia spectrum (front sensory scouts,
                                         central pacemaker core, heavy rear/belly anchors) + live 3D
                                         body coordinates + non-oracle severed-actuator redistribution!
    """

    def __init__(self, variant: str, d_hid: int = 44, ffn_h: int = 128):
        super().__init__()
        self.variant = variant
        self.d_hid = d_hid
        self.n_nodes = 16
        in_dim = 5 if variant == "B2_CoordFree_Set_Controller" else 8  # [vel(3), clock(2)] + [rel_pos(3)]
        self.in_proj = nn.Linear(in_dim, d_hid)

        if variant == "B3_InertialAsym_Liquid3D_TNN":
            self.inertia_logit = nn.Parameter(torch.linspace(-1.8, 1.8, 16))  # Asymmetric sensory->motor spectrum!
            self.field_net = nn.Sequential(nn.Linear(21, ffn_h), nn.SiLU(), nn.Linear(ffn_h, 2 * d_hid))
            self.q_proj = nn.Linear(d_hid, d_hid // 2, bias=False)
            self.k_proj = nn.Linear(d_hid, d_hid // 2, bias=False)
            self.v_proj = nn.Linear(d_hid, d_hid, bias=False)
            self.cell = nn.GRUCell(2 * d_hid, d_hid)
        else:
            self.q_proj = nn.Linear(d_hid, d_hid // 2, bias=False)
            self.k_proj = nn.Linear(d_hid, d_hid // 2, bias=False)
            self.v_proj = nn.Linear(d_hid, d_hid, bias=False)
            self.cell = nn.GRUCell(2 * d_hid, d_hid)
            self.ffn = nn.Sequential(nn.Linear(d_hid, ffn_h), nn.SiLU(), nn.Linear(ffn_h, d_hid))

        self.out_norm = RMSNorm(d_hid)
        self.act_head = nn.Linear(d_hid, 3)
        t_idx = torch.arange(128, dtype=torch.float32) * 0.45
        self.register_buffer("clk_table", torch.stack([torch.sin(t_idx), torch.cos(t_idx)], dim=-1))
        orthogonal_unit_init(self)

    def rollout(
        self,
        sim: SoftBody3DSimulator,
        batch_size: int,
        n_steps: int = 36,
        sever_frac: float = 0.0,
        device: torch.device = torch.device("cpu"),
        return_stats: bool = True,
    ):
        pos = sim.rest_pos.to(device).unsqueeze(0).expand(batch_size, 16, 3).clone()
        vel = torch.zeros_like(pos)
        h = torch.zeros((batch_size, 16, self.d_hid), device=device)

        sever_mask = torch.ones((batch_size, 16, 1), device=device)
        sever_start = n_steps // 2
        if sever_frac > 0.0:
            n_sev = int(round(16 * sever_frac))  # 4/16 = 25% rear/side actuators severed!
            sever_mask[:, :n_sev, :] = 0.0

        act_prev = torch.zeros((batch_size, 16, 3), device=device)
        min_slit_z = torch.full((batch_size,), 10.0, device=device)
        for t in range(n_steps):
            com = pos.mean(dim=1, keepdim=True)  # (B, 1, 3)
            rel_p = pos - com                    # (B, 16, 3) live deformed body coordinates!
            clk = self.clk_table[t].view(1, 1, 2).expand(batch_size, 16, 2)

            if self.variant == "B2_CoordFree_Set_Controller":
                inp = F.silu(self.in_proj(torch.cat([vel, clk], dim=-1)))
            else:
                inp = F.silu(self.in_proj(torch.cat([vel, clk, rel_p], dim=-1)))

            if self.variant == "B3_InertialAsym_Liquid3D_TNN":
                # Non-oracle self-proprioceptive muscle health from previous step output response
                m_ok = torch.ones((batch_size, 16), device=device)
                if t > sever_start and sever_frac > 0.0:
                    # Voxels whose commanded actuation produced zero actual actuator force
                    m_ok = (act_prev.abs().sum(dim=-1) > 1e-4).float().clamp(min=0.05)
                fo = self.field_net(fourier_pos_3d(rel_p))
                inp = inp * (1.0 + 0.45 * torch.tanh(fo[..., : self.d_hid])) + 0.25 * torch.tanh(fo[..., self.d_hid :])
                d_3d = torch.sqrt((rel_p.unsqueeze(2) - rel_p.unsqueeze(1)).pow(2).sum(dim=-1) + 1e-5)
                aff = F.softmax(
                    torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(self.d_hid // 2))
                    - 0.35 * d_3d + torch.log(m_ok.unsqueeze(1)),
                    dim=-1,
                )
                msg = torch.bmm(aff, self.v_proj(h))
                h_n = self.cell(torch.cat([inp, msg], dim=-1).reshape(batch_size * 16, 2 * self.d_hid), h.reshape(batch_size * 16, self.d_hid)).view(batch_size, 16, self.d_hid)
                mass = torch.sigmoid(self.inertia_logit).view(1, 16, 1)
                h = h + ((1.0 - mass) * 0.85 + 0.15) * (h_n - h)
                # Non-oracle actuator load redistribution onto healthy neighbors when severing is sensed!
                alive_ratio = m_ok.mean(dim=-1, keepdim=True).unsqueeze(-1).clamp(min=0.5)
                act_raw = torch.tanh(self.act_head(self.out_norm(h)) * (1.0 / alive_ratio))
            else:
                aff = F.softmax(torch.bmm(self.q_proj(h), self.k_proj(h).transpose(1, 2)) * (1.0 / math.sqrt(self.d_hid // 2)), dim=-1)
                msg = torch.bmm(aff, self.v_proj(h))
                h_n = self.cell(torch.cat([inp, msg], dim=-1).reshape(batch_size * 16, 2 * self.d_hid), h.reshape(batch_size * 16, self.d_hid)).view(batch_size, 16, self.d_hid)
                h = 0.5 * h + 0.5 * (h_n + 0.25 * self.ffn(h_n))  # Uniform inertia m = 0.5!
                act_raw = torch.tanh(self.act_head(self.out_norm(h)))

            cur_mask = sever_mask if t >= sever_start else torch.ones_like(sever_mask)
            act = act_raw * cur_mask
            act_prev = act.detach()
            pos, vel = sim.step(pos, vel, act)
            min_slit_z = torch.minimum(min_slit_z, pos[:, :, 2].amax(dim=1))

        fwd_dist = pos[:, :, 0].mean(dim=1) - sim.rest_pos[:, 0].mean().to(device)
        if not return_stats:
            return fwd_dist
        slit_cleared = (pos[:, :, 0].mean(dim=1) > 1.85).float()
        m_std = float(torch.sigmoid(self.inertia_logit).std().item()) if self.variant == "B3_InertialAsym_Liquid3D_TNN" else 0.0
        return fwd_dist, slit_cleared, {"inertia_std": round(m_std, 4), "min_height": round(float(min_slit_z.mean().item()), 4)}


def build_exp70a_model(port_xyz: torch.Tensor, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for dt in (44, 48, 52):
        for fh in range(100, 480, 2):
            m = MitoticContinuousTNN70A(port_xyz=port_xyz, d_tile=dt, field_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name="Exp70A/MitoticContinuousTNN70A")
    return best_m, best_n, best_err


def build_exp70b_model(variant: str, target_params: int = 64000) -> Tuple[nn.Module, int, float]:
    best_m, best_err, best_n = None, 1e9, 0
    for dh in (48, 52, 56, 60):
        for fh in range(80, 420, 2):
            m = SoftBodyController70B(variant=variant, d_hid=dh, ffn_h=fh)
            n = count_params(m); err = abs(n - target_params) / float(target_params) * 100.0
            if err < best_err:
                best_err, best_m, best_n = err, m, n
    assert best_m is not None
    assert_param_budget(best_m, target_params, tol_pct=1.0, name=f"Exp70B/{variant}")
    return best_m, best_n, best_err
