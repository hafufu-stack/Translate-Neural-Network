"""TNN-V: Stochastic Spatial Langevin Annealing and Inference-Time Stochastic Resonance."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from .stats_v5 import (
    DEFAULT_CLIP,
    DEFAULT_EPOCHS,
    DEFAULT_VAL_EVERY,
    DEFAULT_WD,
    LR_GRID,
    SEEDS_10,
    SIGMA0_GRID,
    VAL_SEEDS,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_10seed,
    holm_bonferroni,
    paired_test_v5,
    pitman_morgan_variance_test,
    run_condition_resumable,
    select_hparams_3seed,
)
from .stochastic_core import (
    CONDITIONS_V5,
    SR_REGIMES,
    CUDAGraphV5Wrapper,
    StochasticMyelinCore,
    StochasticTNNModel,
    apply_lesion,
    make_alive_mask,
)
from .train_v5 import set_seed, train_model_v5
from .factory_v5 import build_tnn_v5, count_params
from .benchmarks_v5 import (
    get_task1_multilag3_loaders,
    get_task2_deeplag4_loaders,
    get_task3_noisy_digits_loaders,
    get_task_v5_loaders,
    get_weak_longlag_loaders,
)
