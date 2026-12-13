"""TNN-IV: myelinated delay-line TNN, tuned baselines, and exo-liquid hybrids (Exp 21-24)."""
from .stats_v4 import (SEEDS_10, LR_GRID, describe_10seed, paired_test_10seed, holm_bonferroni, add_holm, sweep_lr)
from .myelinated_cell import MyelinCore, make_alive_mask, apply_lesion
from .models_v4 import MyelinatedTNNModel, CUDAGraphV4Wrapper, CONDITIONS
from .baselines_v4 import TunedResMLP, TunedStaticGRU, LoopedGRU, LoopedTransformer
from .hybrids_v4 import HybridModel
from .metrics_v4 import (count_params, match_width, core_step_macs, tnn_model_macs, gru_macs, mlp_macs,
                         transformer_macs, hybrid_macs, time_ms, free_cuda)
from .train_v4 import set_seed, train_model
