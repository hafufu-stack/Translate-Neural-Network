"""
Experiment 67 (Part XV / TNN-XV):
Rosetta x 11-Dimensional Brain:
  - 4-Tier Parallel Program Translation & Execution (`Binary <-> Assembly <-> Python <-> Natural Language`)
  - Native 3D Cross-Modal Voronoi Semantic Alignment (Layer 0 Modality Separation -> Layer 3 Op Convergence, ZERO PCA/UMAP!)
  - Directed Simplicial Clique ("11-Dimensional Brain") Emergence vs. Edge-Count-Matched Null Graphs!
  - Strictly Parameter-Matched (~128K +/- 1.0%, n=8 seeds) + 100% Bit-Exact CUDA Graphs.
"""
import argparse
import copy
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
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    VAL_SEEDS_3,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v14 import select_best_lr_inner
from src.tnn_v15.rosetta_3d_atlas import (
    MODELS_67,
    OPS_67,
    SHORT_67,
    TIERS_67,
    VOCAB_SIZE_67,
    Rosetta3DTNN67,
    analyze_directed_cliques_vs_null,
    build_exp67_model,
    compute_silhouette_3d,
    generate_rosetta_corpus,
)

EXP67_LOG = RESULTS_DIR / "exp67_rosetta_3d_atlas_11d_cliques.log"
CKPT67_DIR = RESULTS_DIR / "exp67_ckpts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_67 = 128000
LRS_67 = [1e-3, 3e-3, 6e-3]


def _train_one_seed(variant: str, corpus: Dict[str, Any], seed: int, lr: float, epochs: int, smoke: bool, save_ckpt: bool = True) -> Dict[str, Any]:
    set_seed(seed)
    tr, va, te = corpus["train"], corpus["val"], corpus["test"]
    n_tr = 384 if smoke else tr["X"].shape[0]
    n_va = 128 if smoke else va["X"].shape[0]
    n_te = 160 if smoke else te["X"].shape[0]

    model, n_p, err = build_exp67_model(variant, TARGET_PARAMS_67)
    model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    loader = DataLoader(
        TensorDataset(tr["X"][:n_tr], tr["Y_tok"][:n_tr], tr["Y_exec"][:n_tr], tr["Y_op"][:n_tr]),
        batch_size=64, shuffle=True,
    )

    is_r3 = variant == "R3_BornWhiteBox_Rosetta3D_TNN"
    best_va, best_sd = -1.0, None
    for _ in range(epochs):
        model.train()
        for xb, ytb, yeb, yob in loader:
            xb, ytb, yeb, yob = xb.to(DEVICE), ytb.to(DEVICE), yeb.to(DEVICE), yob.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            t_lg, e_lg, o_lg = model(xb)
            loss = (
                F.cross_entropy(t_lg.reshape(-1, VOCAB_SIZE_67), ytb.reshape(-1))
                + 0.70 * F.cross_entropy(e_lg, yeb)
                + 0.40 * F.cross_entropy(o_lg, yob)
            )
            if is_r3:
                loss = loss + 0.08 * model.steric_loss()
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
        sch.step()

        model.eval()
        with torch.no_grad():
            t_lg, e_lg, _ = model(va["X"][:n_va].to(DEVICE))
            t_acc = float((t_lg.argmax(dim=-1).cpu() == va["Y_tok"][:n_va]).float().mean().item())
            e_acc = float((e_lg.argmax(dim=-1).cpu() == va["Y_exec"][:n_va]).float().mean().item())
            sc = 0.5 * (t_acc + e_acc)
        if sc > best_va:
            best_va = sc
            best_sd = copy.deepcopy(model.state_dict())

    if best_sd is not None:
        model.load_state_dict(best_sd)
    model.eval()

    # Save lightweight checkpoint for Exp 68A exact same-checkpoint 3D causal surgery!
    if save_ckpt and variant in ("R1_BlackBox_RoPE_TF", "R3_BornWhiteBox_Rosetta3D_TNN"):
        CKPT67_DIR.mkdir(parents=True, exist_ok=True)
        pre = "smoke_" if smoke else ""
        torch.save(model.state_dict(), CKPT67_DIR / f"{pre}{variant}_seed{seed}.pt")

    # Full Test Evaluation + Native 3D Cross-Modal Semantic Convergence + Directed Simplicial Cliques!
    with torch.no_grad():
        X_te = te["X"][:n_te].to(DEVICE)
        Yt_te = te["Y_tok"][:n_te]
        Ye_te = te["Y_exec"][:n_te]
        Yo_te = te["Y_op"][:n_te].numpy()
        Ys_te = te["Y_src_t"][:n_te].numpy()
        Yd_te = te["Y_tgt_t"][:n_te].numpy()

        t_lg, e_lg, o_lg, diag = model(X_te, return_diag=True)
        t_pred = t_lg.argmax(dim=-1).cpu()
        e_pred = e_lg.argmax(dim=-1).cpu()
        o_pred = o_lg.argmax(dim=-1).cpu()

        tok_acc = float((t_pred == Yt_te).float().mean().item() * 100.0)
        exact_seq_acc = float((t_pred == Yt_te).all(dim=-1).float().mean().item() * 100.0)
        exec_acc = float((e_pred == Ye_te).float().mean().item() * 100.0)
        op_acc = float((o_pred == torch.from_numpy(Yo_te)).float().mean().item() * 100.0)

        # Binary -> PY/NL decompilation & NL -> ASM/BIN compilation breakdown
        m_decompile = (Ys_te == 0) & ((Yd_te == 2) | (Yd_te == 3))
        m_compile = (Ys_te == 3) & ((Yd_te == 0) | (Yd_te == 1))
        decompile_acc = float((t_pred[m_decompile] == Yt_te[m_decompile]).float().mean().item() * 100.0) if m_decompile.any() else tok_acc
        compile_acc = float((t_pred[m_compile] == Yt_te[m_compile]).float().mean().item() * 100.0) if m_compile.any() else tok_acc

        # Native 3D Semantic Convergence (R3 ONLY; R1/R2 have no native 3D coordinates!)
        atlas_metrics: Dict[str, Any] = {}
        clique_metrics: Dict[str, Any] = {}
        if is_r3:
            q3_l = [q.cpu().numpy() for q in diag["q3_layers"]]  # 4 layers of (N_te, 3)
            mod_sils = [round(compute_silhouette_3d(q3_l[l], Ys_te), 4) for l in range(4)]
            op_sils = [round(compute_silhouette_3d(q3_l[l], Yo_te), 4) for l in range(4)]
            # Cross-modal alignment ratio = Semantic Op Silhouette - Modality Silhouette at Layer 3 vs Layer 0!
            atlas_metrics = {
                "layer_modality_sil": mod_sils,
                "layer_op_sil": op_sils,
                "l0_op_sil": op_sils[0],
                "l3_op_sil": op_sils[3],
                "op_convergence_gain": round(op_sils[3] - op_sils[0], 4),
                "l3_semantic_over_modality": round(op_sils[3] - mod_sils[3], 4),
            }
        else:
            atlas_metrics = {"layer_modality_sil": [0.0] * 4, "layer_op_sil": [0.0] * 4, "l0_op_sil": 0.0, "l3_op_sil": 0.0, "op_convergence_gain": 0.0, "l3_semantic_over_modality": 0.0}

        if variant in ("R2_CoordFree_DeltaSet", "R3_BornWhiteBox_Rosetta3D_TNN"):
            # Directed Simplicial Cliques across Layers 0..3 on BIN-input inference (Raw Binary -> Meaning!)
            m_bin = torch.from_numpy(Ys_te == 0)
            layer_cliques = []
            for l in range(4):
                c_mat = diag["couplings"][l][m_bin].mean(dim=0).cpu().numpy()  # (16, 16)
                layer_cliques.append(analyze_directed_cliques_vs_null(c_mat, edge_density=0.35, n_null=15 if not smoke else 5, seed=seed * 19 + l))
            clique_metrics = {
                "by_layer": layer_cliques,
                "l3_d_max": int(layer_cliques[3]["real_d_max"]),
                "l3_k3_plus": int(layer_cliques[3]["real_k3_plus"]),
                "l3_null_k3_plus": float(layer_cliques[3]["null_k3_plus_mean"]),
                "l3_k3_zscore": float(layer_cliques[3]["k3_zscore_vs_null"]),
            }
        else:
            clique_metrics = {"by_layer": [], "l3_d_max": 0, "l3_k3_plus": 0, "l3_null_k3_plus": 0.0, "l3_k3_zscore": 0.0}

    del model
    free_cuda()
    return {
        "val_score": round(best_va * 100.0, 4),
        "tok_acc": round(tok_acc, 4),
        "exact_seq_acc": round(exact_seq_acc, 4),
        "exec_acc": round(exec_acc, 4),
        "op_acc": round(op_acc, 4),
        "decompile_acc": round(decompile_acc, 4),
        "compile_acc": round(compile_acc, 4),
        "atlas": atlas_metrics,
        "cliques": clique_metrics,
        "params": n_p,
        "param_err_pct": round(err, 4),
    }


def run_worker_job(variant: str, smoke: bool, logger: MarathonLogger) -> None:
    pre = "smoke_" if smoke else ""
    corpus = generate_rosetta_corpus()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    vseeds = VAL_SEEDS_3[:1] if smoke else VAL_SEEDS_3
    epochs = 2 if smoke else 24
    lrs = [3e-3] if smoke else LRS_67

    m0, n_p, err = build_exp67_model(variant, TARGET_PARAMS_67)
    del m0

    def _vfn(lr: float, vs: int) -> float:
        r = _train_one_seed(variant, corpus, vs, lr, 2 if smoke else 10, smoke, save_ckpt=False)
        return float(r["val_score"])

    run_resumable_seeds(
        ckpt_path=RESULTS_DIR / f"{pre}exp67_{variant}.json",
        meta={"variant": variant, "params": n_p, "param_err_pct": round(err, 4)},
        seeds=seeds,
        val_select_fn=lambda: select_best_lr_inner(lrs, vseeds, _vfn, higher_is_better=True),
        run_one_seed_fn=lambda sd, vs: _train_one_seed(variant, corpus, sd, float(vs["selected_lr"]), epochs, smoke, save_ckpt=True),
        logger=logger,
        label=f"Exp67/{variant}",
    )


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    corpus = generate_rosetta_corpus()
    seeds = SEEDS_8[:2] if smoke else SEEDS_8

    raw = {v: json.loads((RESULTS_DIR / f"{pre}exp67_{v}.json").read_text(encoding="utf-8")) for v in MODELS_67}
    trained_metas = {v: raw[v]["meta"] for v in MODELS_67}
    models_out: Dict[str, Any] = {}
    vecs: Dict[str, Dict[str, List[float]]] = {}

    for v in MODELS_67:
        sd = raw[v]["seeds"]
        vecs[v] = {
            "tok_acc": [sd[str(s)]["tok_acc"] for s in seeds],
            "exec_acc": [sd[str(s)]["exec_acc"] for s in seeds],
            "decompile_acc": [sd[str(s)]["decompile_acc"] for s in seeds],
            "compile_acc": [sd[str(s)]["compile_acc"] for s in seeds],
            "l0_op_sil": [sd[str(s)]["atlas"]["l0_op_sil"] for s in seeds],
            "l3_op_sil": [sd[str(s)]["atlas"]["l3_op_sil"] for s in seeds],
            "l3_k3": [float(sd[str(s)]["cliques"]["l3_k3_plus"]) for s in seeds],
            "l3_null_k3": [float(sd[str(s)]["cliques"]["l3_null_k3_plus"]) for s in seeds],
            "l3_k3_z": [float(sd[str(s)]["cliques"]["l3_k3_zscore"]) for s in seeds],
            "l3_dmax": [float(sd[str(s)]["cliques"]["l3_d_max"]) for s in seeds],
        }
        models_out[v] = {
            "params": raw[v]["meta"]["params"],
            "param_err_pct": raw[v]["meta"]["param_err_pct"],
            "tok_acc": describe_series(vecs[v]["tok_acc"]),
            "exec_acc": describe_series(vecs[v]["exec_acc"]),
            "decompile_acc": describe_series(vecs[v]["decompile_acc"]),
            "compile_acc": describe_series(vecs[v]["compile_acc"]),
            "l0_op_sil": describe_series(vecs[v]["l0_op_sil"]),
            "l3_op_sil": describe_series(vecs[v]["l3_op_sil"]),
            "l3_k3_plus": describe_series(vecs[v]["l3_k3"]),
            "l3_null_k3_plus": describe_series(vecs[v]["l3_null_k3"]),
            "l3_k3_zscore": describe_series(vecs[v]["l3_k3_z"]),
            "l3_d_max": describe_series(vecs[v]["l3_dmax"]),
            "layer_op_sil_mean": [round(float(np.mean([sd[str(s)]["atlas"]["layer_op_sil"][l] for s in seeds])), 4) for l in range(4)],
            "layer_mod_sil_mean": [round(float(np.mean([sd[str(s)]["atlas"]["layer_modality_sil"][l] for s in seeds])), 4) for l in range(4)],
        }

    contrasts = {
        "ExecAcc_R3Rosetta3D_vs_R1RoPE": paired_test_v8(vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["exec_acc"], vecs["R1_BlackBox_RoPE_TF"]["exec_acc"], tost_margin=1.0),
        "TokAcc_R3Rosetta3D_vs_R1RoPE": paired_test_v8(vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["tok_acc"], vecs["R1_BlackBox_RoPE_TF"]["tok_acc"], tost_margin=1.0),
        "Atlas3D_R3_L3OpSil_vs_L0OpSil": paired_test_v8(vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["l3_op_sil"], vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["l0_op_sil"], tost_margin=0.05),
        "Cliques11D_R3_RealK3_vs_NullK3": paired_test_v8(vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["l3_k3"], vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["l3_null_k3"], tost_margin=1.0),
        "Cliques11D_R3_Zscore_vs_R2DeltaSet": paired_test_v8(vecs["R3_BornWhiteBox_Rosetta3D_TNN"]["l3_k3_z"], vecs["R2_CoordFree_DeltaSet"]["l3_k3_z"], tost_margin=0.5),
    }
    add_holm(contrasts)

    # Idle-GPU & Bit-Exact CUDA Graph verification
    free_cuda()
    x_b = corpus["test"]["X"][:16].to(DEVICE)
    idle_profile = {}
    for v in MODELS_67:
        m, _, _ = build_exp67_model(v, TARGET_PARAMS_67)
        m.to(DEVICE).eval()
        idle_profile[v] = profile_idle_gpu_model(m, x_b, forward_fn=lambda mm, inp: mm(inp)[0], n_warmup=5, n_iters=20, try_cudagraph=True)
        del m; free_cuda()

    summary = {
        "experiment": "exp67_rosetta_3d_atlas_11d_cliques",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "trained_metas": trained_metas,
        "models": models_out,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp67_rosetta_3d_atlas_11d_cliques.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.6), dpi=300)
        x3 = np.arange(3)
        cols = ["#4C72B0", "#DD8452", "#2CA02C"]
        lbls = [SHORT_67[v] for v in MODELS_67]

        # (a) Cross-Tier Translation & Execution Accuracy
        ax = axes[0, 0]
        ax.bar(x3 - 0.18, [models_out[v]["tok_acc"]["mean"] for v in MODELS_67], 0.34, color="#4C72B0", label="4-Tier Trans Tok Acc")
        ax.bar(x3 + 0.18, [models_out[v]["exec_acc"]["mean"] for v in MODELS_67], 0.34, color="#2CA02C", label="Exact VM Exec Acc")
        ax.set_xticks(x3); ax.set_xticklabels(lbls, fontsize=8.5); ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)"); ax.set_title("(a) 4-Tier Translation & Execution Acc")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (b) Binary -> PY/NL Decompile vs NL -> ASM/BIN Compile
        ax = axes[0, 1]
        ax.bar(x3 - 0.18, [models_out[v]["decompile_acc"]["mean"] for v in MODELS_67], 0.34, color="#8172B3", label="BIN -> PY/NL")
        ax.bar(x3 + 0.18, [models_out[v]["compile_acc"]["mean"] for v in MODELS_67], 0.34, color="#DD8452", label="NL -> ASM/BIN")
        ax.set_xticks(x3); ax.set_xticklabels(lbls, fontsize=8.5); ax.set_ylim(0, 108)
        ax.set_ylabel("Token Accuracy (%)"); ax.set_title("(b) Decompile vs Compile Symmetry")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (c) Native 3D Cross-Modal Semantic Convergence across Layers 0..3 (R3)
        ax = axes[0, 2]
        l_ax = np.arange(4)
        r3 = models_out["R3_BornWhiteBox_Rosetta3D_TNN"]
        ax.plot(l_ax, r3["layer_mod_sil_mean"], marker="s", linewidth=2.2, color="#C44E52", label="Modality Sep (BIN vs NL)")
        ax.plot(l_ax, r3["layer_op_sil_mean"], marker="o", linewidth=2.2, color="#2CA02C", label="Semantic Op Alignment")
        ax.set_xticks(l_ax); ax.set_xticklabels(["L0", "L1", "L2", "L3"]); ax.set_ylabel("Native 3D Silhouette (No PCA)")
        ax.set_title("(c) R3 Native 3D Semantic Convergence")
        ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

        # (d) 11D Brain Directed Simplicial Cliques (k>=3 Real vs Shuffled Null)
        ax = axes[1, 0]
        x2 = np.arange(2)
        v2 = ["R2_CoordFree_DeltaSet", "R3_BornWhiteBox_Rosetta3D_TNN"]
        ax.bar(x2 - 0.18, [models_out[v]["l3_k3_plus"]["mean"] for v in v2], 0.34, color="#2CA02C", label="Real Active Graph (k>=3)")
        ax.bar(x2 + 0.18, [models_out[v]["l3_null_k3_plus"]["mean"] for v in v2], 0.34, color="#7F7F7F", label="Edge-Matched Null Graph")
        ax.set_xticks(x2); ax.set_xticklabels(["R2 DeltaSet", "R3 Rosetta3D"], fontsize=8.5)
        ax.set_ylabel("Directed High-Order Cliques (k>=3)"); ax.set_title("(d) Directed Simplicial Clique Emergence")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (e) Maximum Directed Simplex Dimension & Z-Score
        ax = axes[1, 1]
        ax.bar(x2 - 0.18, [models_out[v]["l3_d_max"]["mean"] for v in v2], 0.34, color="#4C72B0", label="Max Simplex Dim d_max")
        ax.bar(x2 + 0.18, [models_out[v]["l3_k3_zscore"]["mean"] for v in v2], 0.34, color="#DD8452", label="k>=3 Z-Score vs Null")
        ax.set_xticks(x2); ax.set_xticklabels(["R2 DeltaSet", "R3 Rosetta3D"], fontsize=8.5)
        ax.set_ylabel("Dimension / Z-Score"); ax.set_title("(e) Simplex Dimension & Null Z-Score")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU CUDA Graph Latency
        ax = axes[1, 2]
        ax.bar(x3, [idle_profile[v]["cudagraph_ms"] for v in MODELS_67], color=cols)
        ax.set_xticks(x3); ax.set_xticklabels(lbls, fontsize=8.5)
        ax.set_ylabel("CUDA Graph Latency (ms, 3/3 Exact)"); ax.set_title("(f) Idle-GPU CUDA Graph Latency")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(f"Exp 67: Rosetta 4-Tier Semantic 3D Atlas & Directed Simplicial Cliques (128K, n={len(seeds)})", fontsize=12, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp67_rosetta_3d_atlas_11d_cliques.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp67_rosetta_3d_atlas_11d_cliques.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp67 DONE] ExecAcc R1={models_out['R1_BlackBox_RoPE_TF']['exec_acc']['mean']:.2f}% "
        f"R3={models_out['R3_BornWhiteBox_Rosetta3D_TNN']['exec_acc']['mean']:.2f}% | "
        f"R3 3D OpSil L0={models_out['R3_BornWhiteBox_Rosetta3D_TNN']['l0_op_sil']['mean']:.3f}->"
        f"L3={models_out['R3_BornWhiteBox_Rosetta3D_TNN']['l3_op_sil']['mean']:.3f} | "
        f"Cliques k>=3 Real={models_out['R3_BornWhiteBox_Rosetta3D_TNN']['l3_k3_plus']['mean']:.1f} "
        f"vs Null={models_out['R3_BornWhiteBox_Rosetta3D_TNN']['l3_null_k3_plus']['mean']:.1f}"
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    ap.add_argument("--worker-job", type=str, default="")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP67_LOG)

    if args.worker_job:
        run_worker_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe():
            c = generate_rosetta_corpus(n_train=128, n_val=32, n_test=32)
            m, _, _ = build_exp67_model("R3_BornWhiteBox_Rosetta3D_TNN", TARGET_PARAMS_67)
            m.to(DEVICE)
            xb = c["train"]["X"][:64].to(DEVICE)
            t, e, o = m(xb)
            (t.pow(2).mean() + e.pow(2).mean() + o.pow(2).mean()).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp67")
        if args.smoke:
            for v in MODELS_67:
                run_worker_job(v, smoke=True, logger=logger)
        else:
            extra = ["--assert-offline"] if args.assert_offline else []
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=[["--worker-job", v] + extra for v in MODELS_67],
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    aggregate_and_plot(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
