"""
Project TNN: Translate Neural Network Core Package
==================================================
3D Morphable Spatiotemporal Neural Architecture inspired by liquid-metal
role differentiation (Stable Backbone S <-> Mobile Morphers M), anisotropic
1/4/8-cell templates, multi-scale virtual adjacency, and O(kN) indexed
partial updates.
"""
from .geometry import (
    CELL_TEMPLATES,
    CELL_VOLUMES,
    select_cell_morphology,
    compute_anisotropic_dist_sq,
    compute_virtual_adjacency,
    compute_repulsion_energy,
    constrain_positions,
)
from .partial_adj import (
    init_full_adjacency,
    partial_update_adjacency,
)
from .tnn_cell import TNNCell
from .models import (
    TNNModel,
    StaticMLP,
    StaticGRU,
    MiniTransformer,
)
from .metrics import (
    count_trainable_parameters,
    estimate_model_macs,
    benchmark_latency_ms,
    profile_model,
)
from .benchmarks import (
    FastTensorDataLoader,
    generate_dynamic_routing_dataset,
    get_routing_dataloaders,
    generate_rule_shift_episodes,
)

__all__ = [
    "CELL_TEMPLATES",
    "CELL_VOLUMES",
    "select_cell_morphology",
    "compute_anisotropic_dist_sq",
    "compute_virtual_adjacency",
    "compute_repulsion_energy",
    "constrain_positions",
    "init_full_adjacency",
    "partial_update_adjacency",
    "TNNCell",
    "TNNModel",
    "StaticMLP",
    "StaticGRU",
    "MiniTransformer",
    "count_trainable_parameters",
    "estimate_model_macs",
    "benchmark_latency_ms",
    "profile_model",
]
