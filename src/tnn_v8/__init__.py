"""
TNN-VIII (Part VIII / Version 5): Practical Morpho-Wave & Self-Healing Architectures.
Includes:
  - WaveFormer (3D Delay-Phase Interference Attention + O(1) Phasor State)
  - TNN-Guard (Fault-Tolerant Real-Sensor Edge AI + 4-Bit Chaos SR)
  - Spatial MoE (Aux-Loss-Free 3D Steric Load Balancing + Expert Self-Healing)
  - MorphoWave-Former (Unified A+B+C Flagship Architecture)
"""
from .stats_v8 import (
    REPO_ROOT,
    RESULTS_DIR,
    FIGURES_DIR,
    CACHE_DIR,
    SEEDS_5,
    SEEDS_8,
    SEEDS_10,
    VAL_SEEDS_1,
    VAL_SEEDS_3,
    enable_offline_guard,
    is_offline_guard_active,
    set_seed,
    free_cuda,
    count_params,
    assert_param_budget,
    orthogonal_unit_init,
    make_cosine_warmup_scheduler,
    atomic_write_json,
    MarathonLogger,
    describe_series,
    paired_test_v8,
    holm_bonferroni,
    add_holm,
)

