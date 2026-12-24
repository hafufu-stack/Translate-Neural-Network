"""
Project TNN-IX (Part IX-A, Experiment 42):
WaveFormer Bimodality Cure (AntiSaddle) & Exact Single-Step Anti-Phase Delta O(1) Phasor Memory.

Strictly additive package under src/tnn_v9/; does not modify any V1-V5 (src/tnn..tnn_v8) assets.
"""
from .waveformer_v9 import (
    MODELS_EXP42,
    SHORT_EXP42,
    O1PhasorExactDeltaMemory,
    WaveFormerAntiSaddleAttention,
    WaveFormerV9LM,
    build_waveformer_v9_matched,
    invert_unit_lower_tri_block,
)
from .benchmarks_v9 import (
    SEEDS_16,
    TASK_A1_CFG,
    TASK_A2_CFG,
    gen_a1_mqar_standard,
    gen_a2_mqar_hard_oow,
)

__all__ = [
    "MODELS_EXP42",
    "SHORT_EXP42",
    "O1PhasorExactDeltaMemory",
    "WaveFormerAntiSaddleAttention",
    "WaveFormerV9LM",
    "build_waveformer_v9_matched",
    "invert_unit_lower_tri_block",
    "SEEDS_16",
    "TASK_A1_CFG",
    "TASK_A2_CFG",
    "gen_a1_mqar_standard",
    "gen_a2_mqar_hard_oow",
]
