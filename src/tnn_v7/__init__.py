"""TNN-VII & TNN-LLM: HBM-Free Spinor-Wave Cores, SNN-Genesis Chaos Phases, Micro-LMs, and GPT-2 Sidecars."""
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from .fast_gather import (
    CudaFusedRegisterSpinorGather,
    SlotFactorizedSpinorGather,
    probe_and_build_cuda_fused_gather,
    unfused_2tap_spinor_gather,
)
from .stats_v7 import (
    DEFAULT_CLIP,
    DEFAULT_EPOCHS,
    DEFAULT_MARATHON_LOG,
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
    free_cuda,
    holm_bonferroni,
    paired_test_v7,
    pitman_morgan_variance_test,
    run_condition_resumable,
    select_hparams_3seed,
    set_seed,
)
from .spinor_chaos_core import (
    CONDITIONS_V7_G,
    CONDITIONS_V7_Q,
    QUANT_MODES_V7,
    CUDAGraphV7Wrapper,
    TNNV7Core,
    TNNV7Model,
    snn_chaos_step,
)
from .llm_models import (
    EXP34_MODELS,
    EXP35_MODELS,
    GPT2SidecarModel,
    GPT2Window32LoRAModel,
    GPT2WindowBackbone,
    GRUSidecar,
    LM1_Pure_GRU_LM,
    LM2_MultiTap_Delay_GRU_LM,
    LM3_IsoMAC_Causal_GPT_RoPE,
    LM4_Windowed_GPT_RoPE,
    LM5_Pure_TNN_VII_LM,
    LM6_ExoCortex_WindowGPT_TNN_VII_LM,
    MultiTap0DSidecar,
    TNNVIISidecar,
    core_step_macs_v7,
    load_frozen_gpt2_bf16,
)
from .metrics_v7 import HybridV7SequenceModel, count_params, measure_peak_vram_mb, model_macs_v7, time_ms
from .factory_v7 import (
    EXP33B_MODELS,
    build_exp31_model,
    build_exp32_model,
    build_exp33b_model,
    build_exp34_lm,
    build_exp35_model,
    build_exp35_sidecar,
)
from .benchmarks_v7 import (
    compute_chsh_score,
    eval_mqar_metrics,
    get_exp32_shock_loaders,
    get_exp35_gpt2_narrative_loaders,
    get_gpt2_tokenizer_offline,
    get_task_lma_loaders,
    get_task_lmb_loaders,
    get_task_qa_loaders,
    get_task_qb_loaders,
    get_task_qc_loaders,
    get_task_ra_loaders,
    get_task_rb_loaders,
    get_task_v7_loaders,
)
from .parallel_runner import (
    get_gpu_dedicated_vram_used_gb,
    get_windows_avail_commit_gb,
    probe_single_batch_vram,
    run_job_queue_parallel,
)
