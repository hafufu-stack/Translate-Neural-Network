"""TNN-VI: Differentiable Delay-Phase Wave Interference, Dimension Sweep, and Iso-MAC Showdown."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
from .wave_core import CONDITIONS_V6, DIM_MODES_V6, CUDAGraphV6Wrapper, WaveMyelinCore, WaveTNNModel
from .isomac_baselines import (
    M1_Pure_Static_GRU,
    M2_MultiTap_Delay_GRU_Ctrl,
    M3_IsoMAC_Dilated_TCN,
    M4_IsoMAC_Causal_Transformer,
)
from .hybrids_v6 import (
    HybridV6Model,
    M6_Hybrid_TX_V_Stochastic,
    M7_Hybrid_TX_VI_StochasticWave,
    M8_Hybrid_Rev9_VI_Predicated,
)
from .metrics_v6 import core_readout_macs_v6, core_step_macs_v6, count_params, free_cuda, model_macs, rev9_macs_breakdown, time_ms
from .factory_v6 import EXP29_MODELS, build_exp29_model, build_tnn_v6, sub_share_v6
from .benchmarks_v6 import (
    get_showdown_stream_loaders,
    get_task_v6_loaders,
    get_task_wa_loaders,
    get_task_wb_loaders,
    get_task_wc_loaders,
)
