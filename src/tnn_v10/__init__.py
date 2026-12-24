"""
Project TNN-X / NeuOS-Morpho Suite (Part IX, Experiments 43-46):
Strictly additive package under src/tnn_v10/; leaves V1-V5 and src/tnn_v8..v9 untouched.
"""
from .exp43a_models import (
    MODELS_43A,
    SHORT_43A,
    O1RealGatedDeltaMemory,
    WaveFormerConfigurableAttention,
    Exp43ALM,
    build_exp43a_matched,
)
from .exp43b_neuos_guard import (
    MODELS_43B,
    SHORT_43B,
    FAULT_MODES_43B,
    build_exp43b_matched,
)
from .exp44_tile_morpho import (
    MODELS_44,
    SHORT_44,
    build_exp44_matched,
)
from .exp45_slow_coord_adapt import (
    MODELS_45,
    SHORT_45,
    SLOW_STATE_FLOATS,
    SLOW_STATE_BYTES,
    build_exp45_matched,
    build_unseen_subject_episodes,
    run_unsupervised_episode_adaptation,
)

__all__ = [
    "MODELS_43A", "SHORT_43A", "O1RealGatedDeltaMemory", "WaveFormerConfigurableAttention",
    "Exp43ALM", "build_exp43a_matched",
    "MODELS_43B", "SHORT_43B", "FAULT_MODES_43B", "build_exp43b_matched",
    "MODELS_44", "SHORT_44", "build_exp44_matched",
    "MODELS_45", "SHORT_45", "SLOW_STATE_FLOATS", "SLOW_STATE_BYTES",
    "build_exp45_matched", "build_unseen_subject_episodes", "run_unsupervised_episode_adaptation",
]
