"""
ElementNetwork - Event-driven ensemble of Spatiotemporal Elements.

Improvements over initial v1 engine:
  - Isolated per-instance RNG (`self.rng`) instead of global `random.seed()`.
  - Passes physical sender coordinates to enable directional wave polarization.
  - Built-in `reset_states()` for clean trial isolation while preserving topology.
  - Rich spatiotemporal readout extraction (state + binned firing cascades + latency).
  - Effective dimensionality (Participation Ratio) & k-NN / PCA information metrics.
"""
import heapq
import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .element import SpatiotemporalElement
from .signal import Signal


@dataclass
class PendingSignal:
    """A signal waiting to be delivered at a future time."""
    t_arrive: float
    target_id: int
    signal: Signal

    def __lt__(self, other):
        return self.t_arrive < other.t_arrive


class ElementNetwork:
    """Event-driven network of spatiotemporal elements."""

    def __init__(
        self,
        n_elements: int = 20,
        space_size: float = 10.0,
        dimension: int = 2,
        connection_radius: float = 5.0,
        signal_speed: float = 1.0,
        max_events: int = 40_000,
        seed: Optional[int] = None,
        connection_prob: float = 0.65,
    ):
        self.rng = random.Random(seed)
        self.space_size = space_size
        self.dimension = dimension
        self.signal_speed = signal_speed
        self.max_events = max_events
        self.connection_radius = connection_radius
        self.connection_prob = connection_prob

        self.current_time = 0.0
        self.elements: Dict[int, SpatiotemporalElement] = {}
        self.event_queue: List[PendingSignal] = []
        self.total_signals_processed = 0
        self.total_firings = 0

        self.firing_log: List[Tuple[float, int]] = []
        self.state_snapshots: List[dict] = []

        # Initialize elements with instance-local RNG
        for i in range(n_elements):
            pos = [self.rng.uniform(0, space_size) for _ in range(dimension)]
            elem = SpatiotemporalElement(
                id=i,
                position=pos,
                signal_speed=signal_speed,
                threshold=self.rng.uniform(0.35, 0.70),
                refractory_period=2.5,
                leak_rate=0.06,
                tau=3.0,
            )
            self.elements[i] = elem

        self._initialize_connections(connection_radius, connection_prob)

    def _initialize_connections(self, radius: float, prob_scale: float = 0.65) -> None:
        """Connect elements within radius using distance-weighted probability."""
        ids = sorted(self.elements.keys())
        for i in range(len(ids)):
            for j in range(i + 1, len(ids)):
                ei = self.elements[ids[i]]
                ej = self.elements[ids[j]]
                dist = ei.distance_to(ej)
                if dist < radius:
                    p_connect = max(0.1, 1.0 - (dist / radius))
                    if self.rng.random() < p_connect * prob_scale:
                        strength = 0.40 + 0.45 * (1.0 - dist / radius)
                        ei.connections[ej.id] = strength
                        ej.connections[ei.id] = strength

    def reset_states(self, reset_threshold: bool = False) -> None:
        """Reset transient signals/states while preserving geometry and synaptic weights."""
        for elem in self.elements.values():
            th = elem.threshold
            elem.reset_transient()
            if not reset_threshold:
                elem.threshold = th
        self.current_time = 0.0
        self.event_queue.clear()
        self.firing_log.clear()
        self.state_snapshots.clear()
        self.total_signals_processed = 0
        self.total_firings = 0

    def inject_signal(self, target_id: int, value: float, delay: float = 0.0) -> None:
        """Inject an external signal into an element."""
        signal = Signal(
            sender_id=-1,
            value=value,
            t_send=self.current_time,
            t_arrive=self.current_time + delay,
            route=[-1],
        )
        heapq.heappush(self.event_queue, PendingSignal(
            t_arrive=self.current_time + delay,
            target_id=target_id,
            signal=signal,
        ))

    def inject_pattern(self, pattern: Dict[int, Tuple[float, float]]) -> None:
        """Inject a spatiotemporal pattern: {element_id: (value, delay)}."""
        for target_id, (value, delay) in pattern.items():
            self.inject_signal(target_id, value, delay)

    def step(self) -> List[Tuple[float, int, Signal]]:
        """Process the next simultaneous event batch."""
        if not self.event_queue:
            return []

        firings = []
        next_time = self.event_queue[0].t_arrive
        self.current_time = next_time

        while self.event_queue and self.event_queue[0].t_arrive <= next_time + 1e-9:
            if self.total_signals_processed >= self.max_events:
                self.event_queue.clear()
                return firings

            event = heapq.heappop(self.event_queue)
            target = self.elements.get(event.target_id)
            if target is None:
                continue

            self.total_signals_processed += 1

            sender_pos = None
            if event.signal.sender_id >= 0 and event.signal.sender_id in self.elements:
                sender_pos = self.elements[event.signal.sender_id].position

            output = target.receive_signal(event.signal, self.current_time, sender_pos=sender_pos)

            if output is not None:
                self.total_firings += 1
                self.firing_log.append((self.current_time, target.id))
                firings.append((self.current_time, target.id, output))

                for conn_id, strength in target.connections.items():
                    conn_elem = self.elements.get(conn_id)
                    if conn_elem is None:
                        continue

                    delay = max(0.05, target.propagation_delay(conn_elem))
                    attenuation = 1.0 / (1.0 + 0.12 * delay)

                    new_signal = Signal(
                        sender_id=target.id,
                        value=output.value * attenuation,
                        t_send=self.current_time,
                        t_arrive=self.current_time + delay,
                        route=output.route.copy(),
                    )
                    new_signal.add_to_route(conn_id)

                    heapq.heappush(self.event_queue, PendingSignal(
                        t_arrive=self.current_time + delay,
                        target_id=conn_id,
                        signal=new_signal,
                    ))

        return firings

    def run(self, duration: float, dt_snapshot: float = 5.0) -> List[Tuple[float, int, Signal]]:
        """Run the simulation for a given duration."""
        end_time = self.current_time + duration
        all_firings = []
        next_snapshot = self.current_time + dt_snapshot

        while self.event_queue and self.current_time < end_time:
            if self.total_signals_processed >= self.max_events:
                break
            firings = self.step()
            all_firings.extend(firings)

            while self.current_time >= next_snapshot and next_snapshot <= end_time + 1e-9:
                self._take_snapshot()
                next_snapshot += dt_snapshot

        return all_firings

    def update_topology(self, window: float = 6.0, delta_w: float = 0.12, ltd_rate: float = 0.02) -> dict:
        """Update connections via balanced Hebbian LTP (co-firing) and mild LTD."""
        recent_firings = [
            (t, eid) for t, eid in self.firing_log
            if t > self.current_time - window
        ]
        active_ids = set(eid for _, eid in recent_firings)

        connections_created = 0
        connections_strengthened = 0
        connections_pruned = 0

        for i in range(len(recent_firings)):
            for j in range(i + 1, len(recent_firings)):
                t_i, id_i = recent_firings[i]
                t_j, id_j = recent_firings[j]

                if abs(t_i - t_j) < window and id_i != id_j:
                    ei = self.elements[id_i]
                    ej = self.elements[id_j]

                    if id_j in ei.connections:
                        ei.connections[id_j] = min(2.2, ei.connections[id_j] + delta_w)
                        connections_strengthened += 1
                    else:
                        ei.connections[id_j] = delta_w
                        connections_created += 1

                    if id_i in ej.connections:
                        ej.connections[id_i] = min(2.2, ej.connections[id_i] + delta_w)
                    else:
                        ej.connections[id_i] = delta_w

        # Mild homeostatic depression on non-coactive edges of active elements
        if ltd_rate > 0:
            for eid in active_ids:
                elem = self.elements[eid]
                for conn_id in list(elem.connections.keys()):
                    if conn_id not in active_ids:
                        elem.connections[conn_id] = max(0.02, elem.connections[conn_id] - ltd_rate)

        for elem in self.elements.values():
            pruned = elem.decay_connections()
            connections_pruned += len(pruned)

        return {
            "created": connections_created,
            "strengthened": connections_strengthened,
            "pruned": connections_pruned,
        }

    def get_state_vector(self) -> List[float]:
        return [self.elements[i].state for i in sorted(self.elements.keys())]

    def get_spatiotemporal_feature_vector(
        self,
        t_start: float = 0.0,
        duration: float = 25.0,
        n_time_bins: int = 4,
    ) -> np.ndarray:
        """Extract a rich spatiotemporal readout vector:
          - Final states (N)
          - Binned firing activity across time windows (n_time_bins * N)
          - First-spike latency scores (N)
        """
        ids = sorted(self.elements.keys())
        n = len(ids)
        id_to_idx = {eid: idx for idx, eid in enumerate(ids)}

        states = np.array([self.elements[eid].state for eid in ids], dtype=np.float64)
        binned_spikes = np.zeros((n_time_bins, n), dtype=np.float64)
        first_spike = np.zeros(n, dtype=np.float64)

        bin_w = max(1e-6, duration / n_time_bins)
        seen_first = set()
        for t, eid in self.firing_log:
            if eid not in id_to_idx:
                continue
            idx = id_to_idx[eid]
            rel_t = max(0.0, t - t_start)
            b_idx = min(n_time_bins - 1, int(rel_t / bin_w))
            binned_spikes[b_idx, idx] += 1.0
            if eid not in seen_first:
                seen_first.add(eid)
                # Higher score for earlier spikes in window
                first_spike[idx] = max(0.0, 1.0 - rel_t / max(1e-6, duration))

        return np.concatenate([states, binned_spikes.flatten(), first_spike])

    def get_topology_matrix(self) -> List[List[float]]:
        ids = sorted(self.elements.keys())
        n = len(ids)
        matrix = [[0.0] * n for _ in range(n)]
        for i, id_i in enumerate(ids):
            for j, id_j in enumerate(ids):
                matrix[i][j] = self.elements[id_i].connections.get(id_j, 0.0)
        return matrix

    def measure_information_content(self) -> dict:
        """Estimate multi-channel information metrics (states, ISI, routes, topology)."""
        n = len(self.elements)
        states = self.get_state_vector()
        state_entropy = self._estimate_entropy(states)

        all_intervals = []
        for elem in self.elements.values():
            if len(elem.firing_times) >= 2:
                for k in range(1, len(elem.firing_times)):
                    all_intervals.append(elem.firing_times[k] - elem.firing_times[k - 1])
        temporal_entropy = self._estimate_entropy(all_intervals) if len(all_intervals) >= 2 else 0.0

        all_routes = set()
        for elem in self.elements.values():
            for route_key in elem.route_memory:
                all_routes.add(route_key)
        route_diversity = len(all_routes)

        matrix = self.get_topology_matrix()
        flat_topo = [v for row in matrix for v in row if v > 0]
        topology_entropy = self._estimate_entropy(flat_topo) if len(flat_topo) >= 2 else 0.0
        total_connections = sum(len(e.connections) for e in self.elements.values())

        return {
            "state_entropy": state_entropy,
            "temporal_entropy": temporal_entropy,
            "route_diversity": route_diversity,
            "topology_entropy": topology_entropy,
            "total_estimated_bits": state_entropy + temporal_entropy + topology_entropy,
            "n_elements": n,
            "total_connections": total_connections,
            "total_firings": self.total_firings,
        }

    def _estimate_entropy(self, values: List[float], n_bins: int = 16) -> float:
        if not values or len(values) < 2:
            return 0.0
        min_v = min(values)
        max_v = max(values)
        if max_v - min_v < 1e-10:
            return 0.0
        bin_width = (max_v - min_v) / n_bins
        counts = [0] * n_bins
        for v in values:
            idx = min(int((v - min_v) / bin_width), n_bins - 1)
            counts[idx] += 1
        total = sum(counts)
        entropy = 0.0
        for c in counts:
            if c > 0:
                p = c / total
                entropy -= p * math.log2(p)
        return entropy

    def _take_snapshot(self) -> None:
        self.state_snapshots.append({
            "time": self.current_time,
            "states": self.get_state_vector(),
            "n_connections": sum(len(e.connections) for e in self.elements.values()),
            "total_firings": self.total_firings,
        })

    def summary(self) -> str:
        n = len(self.elements)
        total_conn = sum(len(e.connections) for e in self.elements.values())
        avg_state = sum(e.state for e in self.elements.values()) / n if n > 0 else 0
        avg_thresh = sum(e.threshold for e in self.elements.values()) / n if n > 0 else 0
        return (
            f"ElementNetwork: {n} elements, {total_conn} connections\n"
            f"  Time: {self.current_time:.2f}\n"
            f"  Signals processed: {self.total_signals_processed}\n"
            f"  Total firings: {self.total_firings}\n"
            f"  Avg state: {avg_state:.4f}, Avg threshold: {avg_thresh:.4f}"
        )
