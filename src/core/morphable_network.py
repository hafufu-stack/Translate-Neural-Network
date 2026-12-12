"""
MorphableNetwork - Spatiotemporal Elements with Dynamic Geometry & Fluid Physics.

Supports:
  1. Standardized shape templates (droplet, blade, grid, dual_cluster, ring, random_static).
  2. Degree-normalized / matched-budget topology rebuilding for fair scientific comparisons.
  3. 2D Cohesive Particle-Fluid Dynamics (soft repulsion, surface-tension cohesion,
     viscous drag, severing forces, and bottleneck wall interactions) for live morphing
     and self-healing simulations (Exp 06).
"""
import math
from typing import Dict, List, Optional, Tuple

import numpy as np

from .network import ElementNetwork


class MorphableNetwork(ElementNetwork):
    """Network with dynamic spatial coordinates, matched rewiring, and particle physics."""

    def __init__(
        self,
        n_elements: int = 20,
        space_size: float = 10.0,
        connection_radius: float = 4.5,
        signal_speed: float = 1.0,
        max_events: int = 40_000,
        seed: Optional[int] = None,
    ):
        super().__init__(
            n_elements=n_elements,
            space_size=space_size,
            dimension=2,
            connection_radius=connection_radius,
            signal_speed=signal_speed,
            max_events=max_events,
            seed=seed,
            connection_prob=0.65,
        )
        self.velocities: Dict[int, List[float]] = {
            i: [0.0, 0.0] for i in self.elements.keys()
        }
        # Stores persistent Hebbian weight offsets / exact weights across topology updates
        self.learned_edge_mod: Dict[Tuple[int, int], float] = {}
        self.learned_weights: Dict[Tuple[int, int], float] = {}

    def set_morphology(
        self,
        shape_type: str,
        scale: float = 4.0,
        center: Tuple[float, float] = (5.0, 5.0),
        target_avg_degree: Optional[float] = None,
    ) -> None:
        """Reconfigure element positions into a target geometric morphology."""
        n = len(self.elements)
        cx, cy = center
        new_positions = {}

        if shape_type in ("droplet", "circle"):
            # Compact liquid drop (radius = scale * 0.55 so droplet is noticeably denser than blade)
            r_drop = scale * 0.55
            for i in range(n):
                r = r_drop * math.sqrt((i + 0.5) / n)
                theta = i * 2.399963229728653  # golden angle
                new_positions[i] = [cx + r * math.cos(theta), cy + r * math.sin(theta)]

        elif shape_type in ("blade", "line"):
            # Elongated blade (spans 3.2 * scale so delays truly stretch!)
            for i in range(n):
                x = cx + (i - (n - 1) / 2.0) * (scale * 3.2 / max(1, n))
                y = cy + 0.15 * scale * math.sin(i * 0.65)
                new_positions[i] = [x, y]

        elif shape_type in ("grid", "lattice"):
            cols = int(math.ceil(math.sqrt(n)))
            rows = int(math.ceil(n / cols))
            for i in range(n):
                r = i // cols
                c = i % cols
                x = cx + (c - (cols - 1) / 2.0) * (scale * 1.5 / max(1, cols))
                y = cy + (r - (rows - 1) / 2.0) * (scale * 1.5 / max(1, rows))
                new_positions[i] = [x, y]

        elif shape_type in ("dual_cluster", "split"):
            n_bridge = min(2, max(1, n // 8))
            n_lobes = n - n_bridge
            half = n_lobes // 2
            for i in range(n):
                if i < half:
                    r = (scale * 0.45) * math.sqrt((i + 0.5) / max(1, half))
                    theta = i * 2.4
                    x = (cx - scale * 0.85) + r * math.cos(theta)
                    y = cy + r * math.sin(theta)
                elif i < n_lobes:
                    j = i - half
                    rem = max(1, n_lobes - half)
                    r = (scale * 0.45) * math.sqrt((j + 0.5) / rem)
                    theta = j * 2.4
                    x = (cx + scale * 0.85) + r * math.cos(theta)
                    y = cy + r * math.sin(theta)
                else:
                    idx = i - n_lobes
                    x = cx + (idx - (n_bridge - 1) / 2.0) * scale * 0.2
                    y = cy + (idx - 0.5) * 0.2
                new_positions[i] = [x, y]

        elif shape_type == "ring":
            for i in range(n):
                theta = 2.0 * math.pi * i / max(1, n)
                new_positions[i] = [cx + scale * math.cos(theta), cy + scale * math.sin(theta)]

        elif shape_type == "random_static":
            for i in range(n):
                x = cx + self.rng.uniform(-scale, scale)
                y = cy + self.rng.uniform(-scale, scale)
                new_positions[i] = [x, y]

        else:
            raise ValueError(f"Unknown morphology: {shape_type}")

        for i, pos in new_positions.items():
            self.elements[i].position = pos

        self.rebuild_connections_from_geometry(target_avg_degree=target_avg_degree)

    def rebuild_connections_from_geometry(
        self,
        target_avg_degree: Optional[float] = None,
        preserve_hebbian: bool = False,
    ) -> None:
        """Recompute connections from current coordinates.

        If `target_avg_degree` is provided, connects each node to its k nearest neighbors
        within `2 * connection_radius` (or `connection_radius` if None) AND normalizes
        total synaptic weight budget so different shapes have matched structural energy!
        """
        for elem in self.elements.values():
            elem.connections.clear()

        ids = sorted(self.elements.keys())
        n = len(ids)
        if n <= 1:
            return

        if target_avg_degree is not None:
            k_nn = max(2, min(n - 1, int(round(target_avg_degree))))
            for i in range(n):
                ei = self.elements[ids[i]]
                dists = []
                for j in range(n):
                    if i == j:
                        continue
                    ej = self.elements[ids[j]]
                    dists.append((ei.distance_to(ej), ej.id))
                dists.sort(key=lambda x: x[0])
                max_d = max(1e-6, dists[min(k_nn - 1, len(dists) - 1)][0] * 1.25)
                for d, j_id in dists[:k_nn]:
                    base_w = 0.35 + 0.55 * max(0.0, 1.0 - d / max_d)
                    if preserve_hebbian and (ei.id, j_id) in self.learned_edge_mod:
                        base_w = max(0.05, min(2.2, base_w + self.learned_edge_mod[(ei.id, j_id)]))
                    ei.connections[j_id] = base_w
                    # Symmetrize so graph remains bidirectional
                    ej = self.elements[j_id]
                    if ei.id not in ej.connections:
                        w_rev = base_w
                        if preserve_hebbian and (j_id, ei.id) in self.learned_edge_mod:
                            w_rev = max(0.05, min(2.2, base_w + self.learned_edge_mod[(j_id, ei.id)]))
                        ej.connections[ei.id] = w_rev
        else:
            for i in range(n):
                for j in range(i + 1, n):
                    ei = self.elements[ids[i]]
                    ej = self.elements[ids[j]]
                    dist = ei.distance_to(ej)
                    if dist < self.connection_radius:
                        base_w = 0.75 * (1.0 - (dist / self.connection_radius)) + 0.25
                        if preserve_hebbian and self.learned_weights:
                            w_ij = self.learned_weights.get((ei.id, ej.id), base_w * 0.5)
                            w_ji = self.learned_weights.get((ej.id, ei.id), base_w * 0.5)
                        elif preserve_hebbian and self.learned_edge_mod:
                            w_ij = max(0.05, min(2.2, base_w + self.learned_edge_mod.get((ei.id, ej.id), 0.0)))
                            w_ji = max(0.05, min(2.2, base_w + self.learned_edge_mod.get((ej.id, ei.id), 0.0)))
                        else:
                            w_ij = base_w
                            w_ji = base_w
                        ei.connections[ej.id] = w_ij
                        ej.connections[ei.id] = w_ji

    def record_hebbian_modulations(self, baseline_w: float = 0.6) -> None:
        """Snapshot exact learned synaptic weights so they survive detachment/re-coalescence."""
        self.learned_weights.clear()
        self.learned_edge_mod.clear()
        for eid, elem in self.elements.items():
            for cid, w in elem.connections.items():
                self.learned_weights[(eid, cid)] = float(w)
                self.learned_edge_mod[(eid, cid)] = w - baseline_w

    def get_distance_matrix(self) -> np.ndarray:
        ids = sorted(self.elements.keys())
        n = len(ids)
        pos = np.array([self.elements[i].position for i in ids], dtype=np.float64)
        diff = pos[:, None, :] - pos[None, :, :]
        return np.sqrt(np.sum(diff * diff, axis=-1))

    def get_delay_matrix(self) -> np.ndarray:
        return self.get_distance_matrix() / self.signal_speed

    def morph_interpolate(
        self,
        target_shape: str,
        alpha: float,
        center: Tuple[float, float] = (5.0, 5.0),
        scale: float = 4.0,
        target_avg_degree: Optional[float] = None,
    ) -> None:
        """Smoothly interpolate positions toward a target shape (alpha in [0, 1])."""
        temp_net = MorphableNetwork(n_elements=len(self.elements), seed=42)
        temp_net.set_morphology(target_shape, scale=scale, center=center)

        for i, elem in self.elements.items():
            curr_pos = np.array(elem.position)
            targ_pos = np.array(temp_net.elements[i].position)
            elem.position = ((1.0 - alpha) * curr_pos + alpha * targ_pos).tolist()

        self.rebuild_connections_from_geometry(target_avg_degree=target_avg_degree)

    def step_fluid_physics(
        self,
        dt: float = 0.05,
        eq_dist: float = 0.9,
        cohesion_radius: float = 2.6,
        repulsion_k: float = 18.0,
        cohesion_k: float = 3.5,
        damping: float = 3.2,
        external_forces: Optional[Dict[int, Tuple[float, float]]] = None,
        slit_wall: Optional[dict] = None,
        bounds: Tuple[float, float, float, float] = (0.3, 19.7, 0.3, 9.7),
        update_connections: bool = True,
    ) -> None:
        """Advance 2D cohesive liquid-metal particle simulation by one physical step dt."""
        ids = sorted(self.elements.keys())
        n = len(ids)
        pos = np.array([self.elements[i].position for i in ids], dtype=np.float64)
        vel = np.array([self.velocities[i] for i in ids], dtype=np.float64)
        forces = np.zeros_like(pos)

        # Pairwise cohesive attraction + soft repulsive core
        diff = pos[:, None, :] - pos[None, :, :]  # (n, n, 2): pos[i] - pos[j]
        dist_sq = np.sum(diff * diff, axis=-1) + 1e-8
        dist = np.sqrt(dist_sq)

        for i in range(n):
            for j in range(i + 1, n):
                d = dist[i, j]
                u = diff[i, j] / d  # points from j -> i
                f_mag = 0.0
                if d < eq_dist:
                    # Short-range strong repulsion
                    f_mag = repulsion_k * (1.0 - d / eq_dist)
                elif d < cohesion_radius:
                    # Medium-range liquid surface tension cohesion (pulls together)
                    norm_d = (d - eq_dist) / max(1e-6, cohesion_radius - eq_dist)
                    f_mag = -cohesion_k * math.sin(math.pi * norm_d)
                f_vec = f_mag * u
                forces[i] += f_vec
                forces[j] -= f_vec

        # External field forces (e.g. gravity/flow/severing blade)
        if external_forces:
            for idx, eid in enumerate(ids):
                if eid in external_forces:
                    forces[idx, 0] += external_forces[eid][0]
                    forces[idx, 1] += external_forces[eid][1]

        # Viscous drag
        forces -= damping * vel

        # Semi-implicit Euler integration
        vel += forces * dt
        pos += vel * dt

        # Optional narrow slit wall (T-1000 squeezing through prison bars)
        # slit_wall = {"x_min": ..., "x_max": ..., "gap_y_min": ..., "gap_y_max": ...}
        if slit_wall is not None:
            wx0 = slit_wall["x_min"]
            wx1 = slit_wall["x_max"]
            gy0 = slit_wall["gap_y_min"]
            gy1 = slit_wall["gap_y_max"]
            for idx in range(n):
                px, py = pos[idx]
                if wx0 <= px <= wx1:
                    if py < gy0:
                        # Either bounce off front face or channel into gap
                        if px - wx0 < 0.25 and vel[idx, 0] > 0:
                            pos[idx, 0] = wx0 - 0.02
                            vel[idx, 0] *= -0.3
                            # Pressure funnels particle smoothly along wall toward slit opening
                            vel[idx, 1] += 1.5 * dt * 10.0
                        else:
                            pos[idx, 1] = gy0 + 0.02
                            vel[idx, 1] = abs(vel[idx, 1]) * 0.3
                    elif py > gy1:
                        if px - wx0 < 0.25 and vel[idx, 0] > 0:
                            pos[idx, 0] = wx0 - 0.02
                            vel[idx, 0] *= -0.3
                            vel[idx, 1] -= 1.5 * dt * 10.0
                        else:
                            pos[idx, 1] = gy1 - 0.02
                            vel[idx, 1] = -abs(vel[idx, 1]) * 0.3

        # Domain boundaries
        xmin, xmax, ymin, ymax = bounds
        for idx in range(n):
            if pos[idx, 0] < xmin:
                pos[idx, 0] = xmin
                vel[idx, 0] = abs(vel[idx, 0]) * 0.4
            elif pos[idx, 0] > xmax:
                pos[idx, 0] = xmax
                vel[idx, 0] = -abs(vel[idx, 0]) * 0.4
            if pos[idx, 1] < ymin:
                pos[idx, 1] = ymin
                vel[idx, 1] = abs(vel[idx, 1]) * 0.4
            elif pos[idx, 1] > ymax:
                pos[idx, 1] = ymax
                vel[idx, 1] = -abs(vel[idx, 1]) * 0.4

        for idx, eid in enumerate(ids):
            self.elements[eid].position = pos[idx].tolist()
            self.velocities[eid] = vel[idx].tolist()

        if update_connections:
            self.rebuild_connections_from_geometry(preserve_hebbian=True)
