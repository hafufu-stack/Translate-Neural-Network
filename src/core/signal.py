"""
Signal - The information carrier between Spatiotemporal Elements.

A signal carries not just an analog value, but also emission/arrival times
and the ordered route history of traversed elements.
"""
from dataclasses import dataclass, field
from typing import List


@dataclass
class Signal:
    """A signal traveling between elements.

    Attributes:
        sender_id: ID of the element that emitted this signal (-1 for external)
        value: analog value carried by the signal (derived from sender state)
        t_send: simulation time when the signal was emitted
        t_arrive: simulation time when the signal will arrive at destination
        route: ordered list of element IDs this signal has traversed
    """
    sender_id: int
    value: float
    t_send: float
    t_arrive: float
    route: List[int] = field(default_factory=list)

    def add_to_route(self, element_id: int) -> None:
        """Record that this signal passed through an element."""
        self.route.append(element_id)

    @property
    def age(self) -> float:
        """How long this signal has been traveling."""
        return self.t_arrive - self.t_send

    @property
    def hops(self) -> int:
        """How many elements this signal has traversed."""
        return len(self.route)

    def __repr__(self) -> str:
        route_str = "->".join(str(r) for r in self.route)
        return (f"Signal(from={self.sender_id}, val={self.value:.3f}, "
                f"dt={self.age:.4f}, route=[{route_str}])")
