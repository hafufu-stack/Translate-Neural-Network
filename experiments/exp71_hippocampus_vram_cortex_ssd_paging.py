"""
Experiment 71 (Part XVI: Hippocampus VRAM < 2 MB <-> Cortex Real NVMe SSD <= 128 MB Virtual-Memory TNN):
Strict Single-Process (`max_workers=1`) Real NVMe SSD Paging, 3D Morton Z-Order Coalescing,
Velocity-Vector Async Prefetch, and Idle Sleep Consolidation Benchmark (`n=8` seeds).

Strict SSD Wear & Auto-Cleanup Guarantees:
  1. Temporary binary archives live EXCLUSIVELY under `C:\\tmp\\tnn_v15_cortex_ssd\\`.
  2. Each archive is strictly `64.0 MB <= 128.0 MB`; cumulative bytes written across the entire
     experiment is strictly `<= 512.0 MB` (~128.1 MB total).
  3. All temporary binary archives are GUARANTEED deleted in a `finally:` block via
     `cleanup_ssd_tmp_dir()`, and `ssd_tmp_cleaned == True` is verified and recorded in the JSON.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
)
from src.tnn_v15.hippocampus_cortex_ssd import (
    MAX_SSD_WRITE_MB,
    MODES_71,
    SHORT_71,
    SSD_TMP_DIR,
    TILE_BYTES_71,
    cleanup_ssd_tmp_dir,
    create_cortex_ssd_archives,
    generate_3d_topic_stream,
    run_virtual_memory_mode,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP71_LOG = RESULTS_DIR / "exp71_hippocampus_vram_cortex_ssd_paging.log"


def run_exp71(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_steps = 64 if smoke else 384

    logger.log(f"[Exp71] Creating 64 MB NVMe Cortex archives in {SSD_TMP_DIR} (strict <= 128 MB archive, <= 512 MB total write)")
    extra_written_bytes = 0
    raw_by_mode: Dict[str, Dict[str, Any]] = {m: {} for m in MODES_71}
    archive_mb = 0.0
    base_written_mb = 0.0

    try:
        arch = create_cortex_ssd_archives(seed=202671)
        archive_mb = float(arch["archive_mb"])
        base_written_mb = float(arch["total_written_mb"])

        for sd in seeds:
            stream = generate_3d_topic_stream(arch["coords"], n_steps=n_steps, seed=sd)
            for mode in MODES_71:
                r = run_virtual_memory_mode(mode=mode, arch=arch, stream=stream, device=DEVICE)
                raw_by_mode[mode][str(sd)] = r
                if mode == "V3_SSD_Morton3D_VelPrefetch_Async_Sleep":
                    # Restore the <= 32 consolidated 64-byte slots back to original Cortex values so next seed starts clean!
                    extra_written_bytes += len(stream["overwrite_tiles"]) * 64
                    with open(arch["morton_path"], "r+b", buffering=0) as f:
                        for tid in stream["overwrite_tiles"].tolist():
                            slot = int(arch["tile_to_morton"][tid])
                            f.seek(slot * TILE_BYTES_71)
                            f.write(arch["raw_i16"][tid, :32].tobytes())
                    extra_written_bytes += len(stream["overwrite_tiles"]) * 64
            logger.log(
                f"[Exp71] seed={sd} V1_ms={raw_by_mode['V1_SSD_RandomOrder_Sync'][str(sd)]['step_latency_ms']:.3f} "
                f"V2_ms={raw_by_mode['V2_SSD_Morton3D_Sync'][str(sd)]['step_latency_ms']:.3f} "
                f"V3_ms={raw_by_mode['V3_SSD_Morton3D_VelPrefetch_Async_Sleep'][str(sd)]['step_latency_ms']:.3f} "
                f"V3_hit={raw_by_mode['V3_SSD_Morton3D_VelPrefetch_Async_Sleep'][str(sd)]['cache_hit_rate_pct']:.1f}% "
                f"V3_sleep={raw_by_mode['V3_SSD_Morton3D_VelPrefetch_Async_Sleep'][str(sd)]['post_sleep_recall_acc_pct']:.1f}%"
            )
        del arch
        free_cuda()
    finally:
        ssd_tmp_cleaned = cleanup_ssd_tmp_dir()
        logger.log(f"[Exp71 CLEANUP] {SSD_TMP_DIR} removed -> ssd_tmp_cleaned={ssd_tmp_cleaned}")

    total_written_mb = round(base_written_mb + extra_written_bytes / (1024.0 * 1024.0), 4)
    assert ssd_tmp_cleaned, f"Failed to clean temporary SSD directory {SSD_TMP_DIR}!"
    assert total_written_mb <= MAX_SSD_WRITE_MB, f"SSD total write {total_written_mb} MB exceeded {MAX_SSD_WRITE_MB} MB!"

    modes_out: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[float]]] = {}
    metrics_keys = [
        "resident_vram_mb", "step_latency_ms", "cache_hit_rate_pct",
        "longterm_recall_acc_pct", "daytime_overwrite_acc_pct", "post_sleep_recall_acc_pct",
    ]
    for mode in MODES_71:
        vecs[mode] = {mk: [float(raw_by_mode[mode][str(s)][mk]) for s in seeds] for mk in metrics_keys}
        modes_out[mode] = {mk: describe_series(vecs[mode][mk]) for mk in metrics_keys}
        modes_out[mode]["ssd_reads_mean"] = round(float(np.mean([raw_by_mode[mode][str(s)]["ssd_reads_count"] for s in seeds])), 2)

    contrasts = {
        "Latency_V3MortAsync_vs_V1RandSync_ms": paired_test_v8(vecs["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["step_latency_ms"], vecs["V1_SSD_RandomOrder_Sync"]["step_latency_ms"], tost_margin=0.05),
        "Latency_V2MortSync_vs_V1RandSync_ms": paired_test_v8(vecs["V2_SSD_Morton3D_Sync"]["step_latency_ms"], vecs["V1_SSD_RandomOrder_Sync"]["step_latency_ms"], tost_margin=0.05),
        "HitRate_V3MortAsync_vs_V2MortSync_pct": paired_test_v8(vecs["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["cache_hit_rate_pct"], vecs["V2_SSD_Morton3D_Sync"]["cache_hit_rate_pct"], tost_margin=1.0),
        "PostSleep_V3MortAsync_vs_V1RandSync_pct": paired_test_v8(vecs["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["post_sleep_recall_acc_pct"], vecs["V1_SSD_RandomOrder_Sync"]["post_sleep_recall_acc_pct"], tost_margin=1.0),
        "LongTermRecall_V3_vs_V4FullVRAM_TOST1": paired_test_v8(vecs["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["longterm_recall_acc_pct"], vecs["V4_Full_VRAM_Oracle"]["longterm_recall_acc_pct"], tost_margin=1.0),
    }
    add_holm(contrasts)

    summary = {
        "experiment": "exp71_hippocampus_vram_cortex_ssd_paging",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "n_steps_per_seed": n_steps,
        "ssd_wear_guard": {
            "ssd_tmp_dir": str(SSD_TMP_DIR),
            "archive_mb": archive_mb,
            "total_written_mb": total_written_mb,
            "max_allowed_write_mb": MAX_SSD_WRITE_MB,
            "ssd_tmp_cleaned": bool(ssd_tmp_cleaned),
        },
        "modes": modes_out,
        "contrasts": contrasts,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp71_hippocampus_vram_cortex_ssd_paging.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        x4 = np.arange(4)
        lbls = [SHORT_71[m] for m in MODES_71]
        cols = ["#C44E52", "#DD8452", "#2CA02C", "#4C72B0"]

        # (a) GPU Resident VRAM Working Set (MB, log scale)
        ax = axes[0, 0]
        ax.bar(x4, [modes_out[m]["resident_vram_mb"]["mean"] for m in MODES_71], color=cols)
        ax.axhline(2.0, color="black", linestyle="--", linewidth=1.2, label="2.0 MB Cap")
        ax.set_yscale("log"); ax.set_xticks(x4); ax.set_xticklabels(lbls, fontsize=8.2)
        ax.set_ylabel("Resident GPU VRAM (MB, log)"); ax.set_title("(a) Hippocampus VRAM vs 64 MB Cortex")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (b) Real NVMe Step Latency (ms/step, lower better)
        ax = axes[0, 1]
        ax.bar(x4, [modes_out[m]["step_latency_ms"]["mean"] for m in MODES_71], yerr=[modes_out[m]["step_latency_ms"]["sd"] for m in MODES_71], capsize=3, color=cols)
        ax.set_xticks(x4); ax.set_xticklabels(lbls, fontsize=8.2)
        ax.set_ylabel("Step Latency (ms, lower better)"); ax.set_title("(b) Real NVMe SSD Paging Latency")
        ax.grid(axis="y", alpha=0.3)

        # (c) Cache / Prefetch Hit Rate (%)
        ax = axes[0, 2]
        ax.bar(x4, [modes_out[m]["cache_hit_rate_pct"]["mean"] for m in MODES_71], yerr=[modes_out[m]["cache_hit_rate_pct"]["sd"] for m in MODES_71], capsize=3, color=cols)
        ax.set_xticks(x4); ax.set_xticklabels(lbls, fontsize=8.2); ax.set_ylim(0, 112)
        ax.set_ylabel("Hit Rate (%)"); ax.set_title("(c) 3D Morton + Velocity Prefetch Hit Rate")
        ax.grid(axis="y", alpha=0.3)

        # (d) Long-Term Cortex Recall Accuracy (%)
        ax = axes[1, 0]
        ax.bar(x4, [modes_out[m]["longterm_recall_acc_pct"]["mean"] for m in MODES_71], color=cols)
        ax.set_xticks(x4); ax.set_xticklabels(lbls, fontsize=8.2); ax.set_ylim(0, 112)
        ax.set_ylabel("Recall Accuracy (%)"); ax.set_title("(d) 16,384-Tile Long-Term Recall Parity")
        ax.grid(axis="y", alpha=0.3)

        # (e) Daytime Fast-Weight Overwrite vs Post-Sleep Cortex Consolidation Recall
        ax = axes[1, 1]
        ax.bar(x4 - 0.18, [modes_out[m]["daytime_overwrite_acc_pct"]["mean"] for m in MODES_71], 0.34, color="#8172B3", label="Daytime Delta Reg")
        ax.bar(x4 + 0.18, [modes_out[m]["post_sleep_recall_acc_pct"]["mean"] for m in MODES_71], 0.34, color="#2CA02C", label="Post-Sleep Cortex")
        ax.set_xticks(x4); ax.set_xticklabels(lbls, fontsize=8.2); ax.set_ylim(0, 115)
        ax.set_ylabel("Overwritten Fact Recall (%)"); ax.set_title("(e) Idle Sleep Consolidation (Hippocampus->SSD)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) SSD Wear & VRAM Compression Summary
        ax = axes[1, 2]
        v3_vram = modes_out["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["resident_vram_mb"]["mean"]
        v4_vram = modes_out["V4_Full_VRAM_Oracle"]["resident_vram_mb"]["mean"]
        vram_ratio = v4_vram / max(1e-4, v3_vram)
        sp_v3 = modes_out["V1_SSD_RandomOrder_Sync"]["step_latency_ms"]["mean"] / max(1e-4, modes_out["V3_SSD_Morton3D_VelPrefetch_Async_Sleep"]["step_latency_ms"]["mean"])
        ax.bar([0, 1], [vram_ratio, sp_v3], color=["#4C72B0", "#2CA02C"])
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"VRAM Reduction\n({vram_ratio:.1f}x)", f"SSD Paging Speedup\n(V3 vs V1: {sp_v3:.2f}x)"])
        ax.set_ylabel("Factor (x)"); ax.set_title(f"(f) Efficiency Summary (SSD Cleaned={ssd_tmp_cleaned})")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 71: Hippocampus VRAM (<2 MB) <-> Cortex NVMe SSD (64 MB) Virtual-Memory TNN (Total Write={total_written_mb:.1f} MB)", fontsize=11.8, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp71_hippocampus_vram_cortex_ssd_paging.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp71_hippocampus_vram_cortex_ssd_paging.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp71 DONE] V3 VRAM={modes_out['V3_SSD_Morton3D_VelPrefetch_Async_Sleep']['resident_vram_mb']['mean']:.3f}MB (<2MB) | "
        f"Latency V1={modes_out['V1_SSD_RandomOrder_Sync']['step_latency_ms']['mean']:.3f}ms -> "
        f"V3={modes_out['V3_SSD_Morton3D_VelPrefetch_Async_Sleep']['step_latency_ms']['mean']:.3f}ms | "
        f"Hit V3={modes_out['V3_SSD_Morton3D_VelPrefetch_Async_Sleep']['cache_hit_rate_pct']['mean']:.1f}% | "
        f"PostSleep V3={modes_out['V3_SSD_Morton3D_VelPrefetch_Async_Sleep']['post_sleep_recall_acc_pct']['mean']:.1f}% | "
        f"Cleaned={ssd_tmp_cleaned}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP71_LOG)
    run_exp71(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
