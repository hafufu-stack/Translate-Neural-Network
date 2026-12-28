"""
Part XIX (TNN-XIX "GeoNet Morphological White-Box Suite", Experiments 82-85).
Strictly distance-only Gaussian 3D coupling + single shared GRUCell (zero q^T k attention).
"""
from typing import List

FRESH_SEEDS_10: List[int] = [100, 101, 102, 103, 104, 105, 106, 107, 108, 109]
SMOKE_SEEDS: List[int] = [100, 101]
SOLVED_ACC_THRESH: float = 0.95
MAX_PEAK_VRAM_GB: float = 4.0
DEFAULT_CPU_WORKERS: int = 6

__all__ = [
    "FRESH_SEEDS_10",
    "SMOKE_SEEDS",
    "SOLVED_ACC_THRESH",
    "MAX_PEAK_VRAM_GB",
    "DEFAULT_CPU_WORKERS",
]
