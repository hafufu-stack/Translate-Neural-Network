"""
SpatiotemporalElement (STE) - The fundamental physical unit of computation.

Each identical liquid-metal element integrates FIVE physical mechanisms:
  1. Internal scalar state (s_i)       - persistent partial-reset charge
  2. Vector wave polarization (p_i)    - directional momentum from incoming paths
  3. Multi-timescale temporal resonance - sharp sensitivity to inter-signal dt
  4. Sequence/route modulation         - sensitivity to arrival order (A->B != B->A)
  5. Homeostatic & refractory control  - cascade stability and collision shunting
"""
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

from .signal import Signal


@dataclass
class SpatiotemporalElement:
    """A single spatiotemporal element."""
    id: int
    state: float = 0.0
    threshold: float = 0.55
    position: List[float] = field(default_factory=lambda: [0.0, 0.0])

    # Dynamic topology: target_id -> synaptic efficacy
    connections: Dict[int, float] = field(default_factory=dict)

    # Arrival and firing histories
    signal_history: List[Tuple[float, int]] = field(default_factory=list)
    firing_times: List[float] = field(default_factory=list)

    # Directional polarization vector (same dimension as position)
    polarization: List[float] = field(default_factory=lambda: [0.0, 0.0])

    # Physical constants (matched to millisecond signaling dynamics)
    tau: float = 3.0                 # resonance time constant (ms)
    decay_factor: float = 0.30       # partial reset fraction retained after firing
    threshold_adapt_rate: float = 0.008
    base_threshold: float = 0.55
    connection_decay: float = 0.995
    signal_speed: float = 1.0        # distance units / ms
    refractory_period: float = 2.5   # ms
    leak_rate: float = 0.06          # membrane leak rate (1/ms)
    pol_leak_rate: float = 0.15      # polarization vector decay rate (1/ms)
    seq_sensitivity: float = 0.35    # dendritic order selectivity strength
    dir_sensitivity: float = 0.25    # directional alignment modulation
    collision_shunting: float = 0.0  # >0 enables opposing-wave collision suppression

    # Route memory: stores recently seen route suffixes and their values
    route_memory: Dict[tuple, float] = field(default_factory=dict)
    route_memory_capacity: int = 64

    def __post_init__(self):
        if len(self.polarization) != len(self.position):
            self.polarization = [0.0] * len(self.position)
        self.base_threshold = self.threshold

    @property
    def last_fire_time(self) -> float:
        return self.firing_times[-1] if self.firing_times else -1e9

    def reset_transient(self) -> None:
        """Reset transient membrane/polarization state while keeping topology and position."""
        self.state = 0.0
        self.polarization = [0.0] * len(self.position)
        self.signal_history.clear()
        self.firing_times.clear()
        self.route_memory.clear()
        self.threshold = self.base_threshold

    def receive_signal(
        self,
        signal: Signal,
        current_time: float,
        sender_pos: Optional[List[float]] = None,
    ) -> Optional[Signal]:
        """Process an incoming signal and return an emitted Signal if firing occurs."""
        # 0. Continuous passive leak since last arrival
        if self.signal_history:
            dt_leak = max(0.0, current_time - self.signal_history[-1][0])
            self.state *= math.exp(-self.leak_rate * dt_leak)
            pol_decay = math.exp(-self.pol_leak_rate * dt_leak)
            self.polarization = [p * pol_decay for p in self.polarization]

        # 1. Multi-timescale temporal integration
        temporal_weight = self._compute_temporal_weight(current_time)

        # 2. Sequence & route modulation (breaks commutativity: A->B != B->A)
        route_weight = self._compute_route_weight(signal, current_time)

        # 3. Directional wave polarization alignment
        dir_weight, unit_dir = self._compute_directional_modulation(sender_pos)

        # 4. Synaptic weight
        conn_strength = self.connections.get(signal.sender_id, 0.75 if signal.sender_id == -1 else 0.5)

        # 5. State and polarization updates
        delta = temporal_weight * route_weight * dir_weight * conn_strength * signal.value
        self.state += delta

        if unit_dir is not None:
            for d in range(len(self.polarization)):
                self.polarization[d] += signal.value * conn_strength * unit_dir[d]

        # Record arrival
        self.signal_history.append((current_time, signal.sender_id))
        if len(self.signal_history) > 100:
            self.signal_history = self.signal_history[-100:]

        # Update route memory
        route_key = tuple(signal.route[-5:])
        self.route_memory[route_key] = signal.value
        if len(self.route_memory) > self.route_memory_capacity:
            oldest_key = next(iter(self.route_memory))
            del self.route_memory[oldest_key]

        # 6. Check firing condition (refractory period + optional collision shunting)
        in_refractory = (current_time - self.last_fire_time) < self.refractory_period
        pol_norm = math.sqrt(sum(p * p for p in self.polarization))
        # Collision mismatch: high scalar energy with mutually cancelling opposing vectors
        collision_term = max(0.0, self.state - pol_norm) if unit_dir is not None or pol_norm > 0.0 else 0.0
        effective_drive = self.state - self.collision_shunting * collision_term

        if effective_drive > self.threshold and not in_refractory:
            return self._fire(current_time)

        return None

    def _compute_temporal_weight(self, current_time: float) -> float:
        """Compute temporal weight with sharp coincidence + resonance selectivity."""
        if not self.signal_history:
            return 1.0

        last_arrival = self.signal_history[-1][0]
        dt = max(0.0, current_time - last_arrival)

        if dt < 1e-6:
            return 1.35  # coincidence bonus

        # Sharp resonance band centered at optimal_dt = tau / 2
        optimal_dt = self.tau / 2.0
        sigma = max(0.25, self.tau / 4.0)
        resonance = math.exp(-((dt - optimal_dt) ** 2) / (2.0 * sigma * sigma))
        decay = math.exp(-dt / self.tau)
        return 0.65 * resonance + 0.35 * decay + 0.15

    def _compute_route_weight(self, signal: Signal, current_time: float) -> float:
        """Compute sequence/route modulation.

        Combines:
          (a) Non-commutative dendritic transition factor between consecutive
              pre-synaptic senders within a short window (A->B != B->A).
          (b) Route-memory familiarity modulation.
        """
        mod = 1.0

        # Non-commutative dendritic transition factor for consecutive inputs
        if self.signal_history and self.seq_sensitivity > 0.0:
            prev_t, prev_sender = self.signal_history[-1]
            dt = current_time - prev_t
            if 0.0 <= dt <= 8.0 and prev_sender != signal.sender_id:
                # Asymmetric pairwise phase interaction: sign flips when order reverses
                pair_diff = (signal.sender_id - prev_sender)
                asym = math.tanh(0.35 * pair_diff) * math.exp(-dt / 4.0)
                mod += self.seq_sensitivity * asym

        if signal.route:
            route_key = tuple(signal.route[-5:])
            if route_key in self.route_memory:
                mod *= 1.0 + 0.25 * math.tanh(self.route_memory[route_key])

        return max(0.25, mod)

    def _compute_directional_modulation(
        self, sender_pos: Optional[List[float]]
    ) -> Tuple[float, Optional[List[float]]]:
        """Compute wave alignment factor using physical arrival vector."""
        if sender_pos is None or len(sender_pos) != len(self.position):
            return 1.0, None

        vec = [a - b for a, b in zip(self.position, sender_pos)]
        norm = math.sqrt(sum(v * v for v in vec))
        if norm < 1e-9:
            return 1.0, None

        unit_dir = [v / norm for v in vec]
        pol_norm = math.sqrt(sum(p * p for p in self.polarization))
        if pol_norm < 1e-9:
            return 1.0, unit_dir

        dot = sum(u * (p / pol_norm) for u, p in zip(unit_dir, self.polarization))
        # Aligned flow boosts drive; opposing head-on collision attenuates drive
        mod = 1.0 + self.dir_sensitivity * dot
        return max(0.3, mod), unit_dir

    def _fire(self, current_time: float) -> Signal:
        """Emit a signal and perform partial reset."""
        output_value = math.tanh(self.state)
        signal = Signal(
            sender_id=self.id,
            value=output_value,
            t_send=current_time,
            t_arrive=0.0,
            route=[self.id],
        )

        # Partial state retention (distributed analog memory)
        self.state *= self.decay_factor
        self.polarization = [p * self.decay_factor for p in self.polarization]

        self.firing_times.append(current_time)
        if len(self.firing_times) > 100:
            self.firing_times = self.firing_times[-100:]

        self._adapt_threshold()
        return signal

    def _adapt_threshold(self) -> None:
        """Homeostatic threshold adaptation."""
        if len(self.firing_times) < 2:
            return
        recent = [t for t in self.firing_times if t > self.firing_times[-1] - 50.0]
        firing_rate = len(recent) / 50.0
        target_rate = 0.15
        error = firing_rate - target_rate
        self.threshold += self.threshold_adapt_rate * error
        self.threshold = max(0.15, min(5.0, self.threshold))

    def distance_to(self, other: 'SpatiotemporalElement') -> float:
        return math.sqrt(
            sum((a - b) ** 2 for a, b in zip(self.position, other.position))
        )

    def propagation_delay(self, other: 'SpatiotemporalElement') -> float:
        return self.distance_to(other) / self.signal_speed

    def decay_connections(self) -> Set[int]:
        pruned = set()
        for target_id in list(self.connections.keys()):
            self.connections[target_id] *= self.connection_decay
            if self.connections[target_id] < 0.01:
                del self.connections[target_id]
                pruned.add(target_id)
        return pruned

    @property
    def info_content(self) -> dict:
        return {
            "state_bits": 1 if abs(self.state) > 0.01 else 0,
            "n_connections": len(self.connections),
            "history_length": len(self.signal_history),
            "route_patterns": len(self.route_memory),
            "firing_count": len(self.firing_times),
        }

    def __repr__(self) -> str:
        return (f"STE(id={self.id}, s={self.state:.3f}, "
                f"th={self.threshold:.3f}, conn={len(self.connections)})")
