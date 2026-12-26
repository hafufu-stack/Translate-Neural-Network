"""
Experiment 69 (Part XV / TNN-XV):
  - (69A) TNN <-> ANN Algebraic Phase-Transition Compiler (Liquid <-> Solid, ~64K +/- 1.0%, n=8):
          Liquid 3D Wave TNN -> Compile to Solid ANN GEMM -> 30% Block Damage -> Melt to 3D via
          SVD+MDS -> Self-Heal -> Re-Freeze to Healed Solid ANN + Idle-GPU Speedup & CUDA Graphs!
  - (69B) Cross-Architecture "Thought Cartridge" Transfer (Deep Transformer d=96 -> Shallow GRU d=48, n=8):
          Compares Student Standalone, Logit Distillation, matched-byte Non-Spatial Adapter, and
          dimension-free ~24 KB 3D TNN Thought Cartridge!
"""
import argparse
import copy
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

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

from src.tnn_v8.parallel_runner_v8 import profile_idle_gpu_model
from src.tnn_v8.stats_v8 import (
    FIGURES_DIR,
    RESULTS_DIR,
    SEEDS_8,
    MarathonLogger,
    add_holm,
    atomic_write_json,
    count_params,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v15.phase_compiler_thought_transfer import (
    DeepDeltaTeacher69B,
    NonSpatialAdapter69B,
    ShallowGRUStudent69B,
    TNN3DThoughtCartridge69B,
    build_exp69a_model,
    generate_multihop_reasoning_task_69b,
    generate_wave_field_task_69a,
)

EXP69_LOG = RESULTS_DIR / "exp69_phase_compiler_and_thought_transfer.log"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_69A = 64000


def _run_69a_compiler(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    data = generate_wave_field_task_69a()
    X_tr, y_tr = data["X_train"][: (256 if smoke else 2400)], data["y_train"][: (256 if smoke else 2400)]
    X_va, y_va = data["X_val"][: (128 if smoke else 400)], data["y_val"][: (128 if smoke else 400)]
    X_te, y_te = data["X_test"][: (128 if smoke else 512)], data["y_test"][: (128 if smoke else 512)]
    epochs = 2 if smoke else 20

    m0, n_p, err = build_exp69a_model(data["coords_3d"], TARGET_PARAMS_69A)
    del m0

    def _one_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        set_seed(sd)
        model, _, _ = build_exp69a_model(data["coords_3d"], TARGET_PARAMS_69A)
        model.to(DEVICE)
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
        best_v, best_sd = -1.0, None
        for _ in range(epochs):
            model.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(xb), yb)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            sch.step()
            model.eval()
            with torch.no_grad():
                va_acc = float((model(X_va.to(DEVICE)).argmax(-1).cpu() == y_va).float().mean().item())
            if va_acc > best_v:
                best_v = va_acc
                best_sd = copy.deepcopy(model.state_dict())
        if best_sd is not None:
            model.load_state_dict(best_sd)
        model.eval()

        with torch.no_grad():
            xt = X_te.to(DEVICE)
            yt = y_te.to(DEVICE)
            # 1. Liquid Intact
            A_liq = model.build_liquid_kernel(model.get_positions())
            lg_liq = model.forward_with_kernel(xt, A_liq)
            acc_liq = float((lg_liq.argmax(-1) == yt).float().mean().item() * 100.0)

            # 2. Crystallize (`TNN -> Solid ANN`) via trig addition + ORFF!
            W_solid, _, _ = model.compile_to_solid_ann()
            lg_sol = model.forward_with_kernel(xt, W_solid)
            acc_sol = float((lg_sol.argmax(-1) == yt).float().mean().item() * 100.0)
            compile_mae = float((lg_liq - lg_sol).abs().mean().item())

            # 3. Structural 30% Contiguous Block Damage on Solid ANN (destroy 20/64 contiguous tiles & rows!)
            pos_now = model.get_positions()
            d_c = (pos_now - pos_now[0:1]).pow(2).sum(dim=-1)
            dead_idx = torch.argsort(d_c)[:20]
            alive_mask = torch.ones((64,), device=DEVICE)
            alive_mask[dead_idx] = 0.0
            W_dmg = W_solid * alive_mask.view(64, 1) * alive_mask.view(1, 64)
            xt_dmg = xt.clone()
            xt_dmg[:, :, dead_idx, :] = 0.0
            lg_dmg = model.forward_with_kernel(xt_dmg, W_dmg)
            acc_dmg = float((lg_dmg.argmax(-1) == yt).float().mean().item() * 100.0)

            # 4. Melt (`Damaged ANN -> Liquid 3D via SVD+MDS`) -> 3D Liquid Self-Heal -> Re-Freeze to Solid!
            A_heal, W_refrozen = model.melt_and_heal_from_damaged_solid(W_dmg, alive_mask)
            lg_melt_heal = model.forward_with_kernel(xt_dmg, A_heal, alive_mask=alive_mask)
            lg_refrozen = model.forward_with_kernel(xt_dmg, W_refrozen, alive_mask=alive_mask)
            acc_melt = float((lg_melt_heal.argmax(-1) == yt).float().mean().item() * 100.0)
            acc_refreeze = float((lg_refrozen.argmax(-1) == yt).float().mean().item() * 100.0)

            # Measure dynamic Liquid kernel build+run vs pre-compiled Solid ANN static GEMM latency!
            xb16 = xt[:16]
            for _ in range(5):
                _ = model(xb16)
                _ = model.forward_with_kernel(xb16, W_solid)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(30):
                _ = model(xb16)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ms_liq = (time.perf_counter() - t0) * 1000.0 / 30.0
            t1 = time.perf_counter()
            for _ in range(30):
                _ = model.forward_with_kernel(xb16, W_solid)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
            ms_sol = (time.perf_counter() - t1) * 1000.0 / 30.0

        del model; free_cuda()
        return {
            "liquid_intact_acc": round(acc_liq, 4),
            "solid_compiled_acc": round(acc_sol, 4),
            "compile_logit_mae": round(compile_mae, 4),
            "solid_damaged_acc": round(acc_dmg, 4),
            "melted_healed_acc": round(acc_melt, 4),
            "refrozen_solid_acc": round(acc_refreeze, 4),
            "liquid_ms": round(ms_liq, 4),
            "solid_ms": round(ms_sol, 4),
            "compile_speedup_x": round(ms_liq / max(1e-4, ms_sol), 3),
        }

    ckpt = RESULTS_DIR / f"{pre}exp69a_phase_compiler.json"
    meta_a = {"variant": "LiquidWaveTNN69A", "params": n_p, "param_err_pct": round(err, 4)}
    raw = run_resumable_seeds(ckpt, meta_a, seeds, _one_seed, logger=logger, label="Exp69A/Compiler")

    keys = ["liquid_intact_acc", "solid_compiled_acc", "solid_damaged_acc", "melted_healed_acc", "refrozen_solid_acc", "liquid_ms", "solid_ms", "compile_speedup_x"]
    vecs = {k: [raw["seeds"][str(s)][k] for s in seeds] for k in keys}
    ct = {
        "CompileFidelity_Solid_vs_Liquid_TOST2": paired_test_v8(vecs["solid_compiled_acc"], vecs["liquid_intact_acc"], tost_margin=2.0),
        "MeltHeal_vs_DamagedSolid": paired_test_v8(vecs["melted_healed_acc"], vecs["solid_damaged_acc"], tost_margin=1.0),
        "ReFrozen_vs_DamagedSolid": paired_test_v8(vecs["refrozen_solid_acc"], vecs["solid_damaged_acc"], tost_margin=1.0),
        "Speedup_Solid_vs_Liquid_ms": paired_test_v8(vecs["solid_ms"], vecs["liquid_ms"], tost_margin=0.05),
    }
    add_holm(ct)

    # Idle-GPU CUDA Graph check
    m_cg, _, _ = build_exp69a_model(data["coords_3d"], TARGET_PARAMS_69A)
    m_cg.to(DEVICE).eval()
    W_s, _, _ = m_cg.compile_to_solid_ann()
    xb = X_te[:16].to(DEVICE)
    idle_p = {
        "69A_Liquid_Dynamic": profile_idle_gpu_model(m_cg, xb, n_warmup=5, n_iters=20, try_cudagraph=True),
        "69A_Solid_Compiled": profile_idle_gpu_model(m_cg, xb, forward_fn=lambda mm, inp: mm.forward_with_kernel(inp, W_s), n_warmup=5, n_iters=20, try_cudagraph=True),
    }
    del m_cg; free_cuda()

    return {
        "meta": meta_a,
        "metrics": {k: describe_series(vecs[k]) for k in keys},
        "contrasts": ct,
        "idle_gpu_profile": idle_p,
    }


def _run_69b_thought_cartridge(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    data = generate_multihop_reasoning_task_69b()
    X_tr, y_tr = data["X_train"][: (256 if smoke else 2400)], data["y_train"][: (256 if smoke else 2400)]
    X_te, y_te = data["X_test"][: (128 if smoke else 512)], data["y_test"][: (128 if smoke else 512)]
    t_ep = 2 if smoke else 26
    s_ep = 2 if smoke else 24

    # Verify exact matched byte size (~24 KB) of NonSpatialAdapter69B vs TNN3DThoughtCartridge69B
    p_adap = count_params(NonSpatialAdapter69B())
    p_cart = count_params(TNN3DThoughtCartridge69B())

    def _one_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        set_seed(sd)
        # 1. Train Strong Deep Transformer Teacher (d=96)
        teacher = DeepDeltaTeacher69B().to(DEVICE)
        opt_t = torch.optim.AdamW(teacher.parameters(), lr=3e-3, weight_decay=1e-4)
        loader = DataLoader(TensorDataset(X_tr, y_tr), batch_size=64, shuffle=True)
        for _ in range(t_ep):
            teacher.train()
            for xb, yb in loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                opt_t.zero_grad(set_to_none=True)
                F.cross_entropy(teacher(xb), yb).backward()
                torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
                opt_t.step()
        teacher.eval()
        with torch.no_grad():
            t_acc = float((teacher(X_te.to(DEVICE)).argmax(-1).cpu() == y_te).float().mean().item() * 100.0)

        def _train_student(mode: str) -> float:
            set_seed(sd + 100)
            st = ShallowGRUStudent69B().to(DEVICE)
            plug = None
            if mode == "C3_NonSpatial_Adapter":
                plug = NonSpatialAdapter69B().to(DEVICE)
            elif mode == "C4_TNN3D_Thought_Cartridge":
                plug = TNN3DThoughtCartridge69B().to(DEVICE)
            # Projection from teacher d=96 -> student d=48 used ONLY during offline distillation!
            t_to_s = nn.Linear(96, 48, bias=False).to(DEVICE) if plug is not None else None
            params_opt = list(st.parameters()) + (list(plug.parameters()) + list(t_to_s.parameters()) if plug is not None else [])
            opt = torch.optim.AdamW(params_opt, lr=3e-3, weight_decay=1e-4)
            for _ in range(s_ep):
                st.train()
                if plug is not None:
                    plug.train()
                for xb, yb in loader:
                    xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                    opt.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        t_lg, t_h = teacher(xb, return_traj=True)
                    cf = plug(xb) if plug is not None else None
                    s_lg = st(xb, cart_feat=cf)
                    loss = F.cross_entropy(s_lg, yb)
                    if mode in ("C2_Logit_Distill", "C3_NonSpatial_Adapter", "C4_TNN3D_Thought_Cartridge"):
                        loss = loss + 0.6 * F.kl_div(F.log_softmax(s_lg / 2.0, dim=-1), F.softmax(t_lg / 2.0, dim=-1), reduction="batchmean") * 4.0
                    if plug is not None and t_to_s is not None:
                        # Distill Teacher's final thought state dynamics into the compact ~24 KB cartridge/adapter!
                        loss = loss + 0.8 * F.mse_loss(cf, F.normalize(t_to_s(t_h[:, -1]), dim=-1))
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params_opt, 1.0)
                    opt.step()
            st.eval()
            if plug is not None:
                plug.eval()
            with torch.no_grad():
                cf_te = plug(X_te.to(DEVICE)) if plug is not None else None
                acc = float((st(X_te.to(DEVICE), cart_feat=cf_te).argmax(-1).cpu() == y_te).float().mean().item() * 100.0)
            del st, plug, t_to_s
            return round(acc, 4)

        res = {
            "teacher_acc": round(t_acc, 4),
            "C1_Student_Standalone": _train_student("C1_Student_Standalone"),
            "C2_Logit_Distill": _train_student("C2_Logit_Distill"),
            "C3_NonSpatial_Adapter": _train_student("C3_NonSpatial_Adapter"),
            "C4_TNN3D_Thought_Cartridge": _train_student("C4_TNN3D_Thought_Cartridge"),
        }
        del teacher; free_cuda()
        return res

    ckpt = RESULTS_DIR / f"{pre}exp69b_thought_cartridge.json"
    meta_b = {"adapter_params": p_adap, "adapter_kb": round(p_adap * 4 / 1024.0, 2), "cartridge_params": p_cart, "cartridge_kb": round(p_cart * 4 / 1024.0, 2)}
    raw = run_resumable_seeds(ckpt, meta_b, seeds, _one_seed, logger=logger, label="Exp69B/Cartridge")

    m_keys = ["teacher_acc", "C1_Student_Standalone", "C2_Logit_Distill", "C3_NonSpatial_Adapter", "C4_TNN3D_Thought_Cartridge"]
    vecs = {k: [raw["seeds"][str(s)][k] for s in seeds] for k in m_keys}
    ct = {
        "Cartridge_C4_vs_C1Standalone": paired_test_v8(vecs["C4_TNN3D_Thought_Cartridge"], vecs["C1_Student_Standalone"], tost_margin=1.0),
        "Cartridge_C4_vs_C2LogitDistill": paired_test_v8(vecs["C4_TNN3D_Thought_Cartridge"], vecs["C2_Logit_Distill"], tost_margin=1.0),
        "Cartridge_C4_vs_C3NonSpatial": paired_test_v8(vecs["C4_TNN3D_Thought_Cartridge"], vecs["C3_NonSpatial_Adapter"], tost_margin=1.0),
    }
    add_holm(ct)

    # Bit-exact CUDA Graph check for C4 Thought Cartridge + Student
    st_cg = ShallowGRUStudent69B().to(DEVICE).eval()
    c_cg = TNN3DThoughtCartridge69B().to(DEVICE).eval()
    idle_p = {
        "69B_Student_Plus_TNN3D_Cartridge": profile_idle_gpu_model(st_cg, X_te[:16].to(DEVICE), forward_fn=lambda mm, inp: mm(inp, cart_feat=c_cg(inp)), n_warmup=5, n_iters=20, try_cudagraph=True)
    }
    del st_cg, c_cg; free_cuda()
    return {
        "meta": meta_b,
        "metrics": {k: describe_series(vecs[k]) for k in m_keys},
        "contrasts": ct,
        "idle_gpu_profile": idle_p,
    }


def run_exp69(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    res_a = _run_69a_compiler(smoke=smoke, logger=logger)
    res_b = _run_69b_thought_cartridge(smoke=smoke, logger=logger)

    summary = {
        "experiment": "exp69_phase_compiler_and_thought_transfer",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "part_69a_compiler": res_a,
        "part_69b_cartridge": res_b,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp69_phase_compiler_and_thought_transfer.json", summary)

    if do_plot:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
        # (a) 69A Full Liquid <-> Solid Phase-Transition Lifecycle
        ax = axes[0]
        ma = res_a["metrics"]
        st_k = ["liquid_intact_acc", "solid_compiled_acc", "solid_damaged_acc", "melted_healed_acc", "refrozen_solid_acc"]
        st_l = ["1.Liquid\nIntact", "2.Solid\nCompile", "3.Solid\n30% Dmg", "4.Melted\nHealed", "5.Re-Froze\nSolid"]
        ax.bar(np.arange(5), [ma[k]["mean"] for k in st_k], yerr=[ma[k]["sd"] for k in st_k], capsize=3, color=["#4C72B0", "#2CA02C", "#C44E52", "#8172B3", "#55A868"])
        ax.set_xticks(np.arange(5)); ax.set_xticklabels(st_l, fontsize=7.8); ax.set_ylim(0, 108)
        ax.set_ylabel("Accuracy (%)"); ax.set_title("(a) 69A Liquid <-> Solid Healing Lifecycle")
        ax.grid(axis="y", alpha=0.3)

        # (b) 69A Liquid vs Solid Compiled Latency
        ax = axes[1]
        ax.bar([0, 1], [ma["liquid_ms"]["mean"], ma["solid_ms"]["mean"]], color=["#DD8452", "#2CA02C"])
        ax.set_xticks([0, 1]); ax.set_xticklabels(["Dynamic Liquid\nO(N^2)", "Compiled Solid\nGEMM"])
        ax.set_ylabel("Latency (ms, B=16, lower better)")
        ax.set_title(f"(b) 69A Crystallization Speedup ({ma['compile_speedup_x']['mean']:.2f}x)")
        ax.grid(axis="y", alpha=0.3)

        # (c) 69B Cross-Architecture Thought Cartridge Transfer
        ax = axes[2]
        mb = res_b["metrics"]
        ck = ["teacher_acc", "C1_Student_Standalone", "C2_Logit_Distill", "C3_NonSpatial_Adapter", "C4_TNN3D_Thought_Cartridge"]
        cl = ["Teacher\nTF d=96", "C1 GRU\nd=48", "C2 Logit\nDistill", "C3 Adapter\n(NonSpat)", "C4 3D TNN\nCartridge"]
        ax.bar(np.arange(5), [mb[k]["mean"] for k in ck], yerr=[mb[k]["sd"] for k in ck], capsize=3, color=["#7F7F7F", "#C44E52", "#DD8452", "#4C72B0", "#2CA02C"])
        ax.set_xticks(np.arange(5)); ax.set_xticklabels(cl, fontsize=7.6); ax.set_ylim(0, 108)
        ax.set_ylabel("Multi-Hop Reasoning Acc (%)"); ax.set_title("(c) 69B Cross-AI Thought Cartridge Transfer")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 69: TNN <-> ANN Phase-Transition Compiler & Cross-Architecture Thought Cartridge", fontsize=11.8, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIGURES_DIR / f"{pre}exp69_phase_compiler_and_thought_transfer.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp69_phase_compiler_and_thought_transfer.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp69 DONE] 69A Liquid={res_a['metrics']['liquid_intact_acc']['mean']:.2f}% -> "
        f"Solid={res_a['metrics']['solid_compiled_acc']['mean']:.2f}% -> Dmg={res_a['metrics']['solid_damaged_acc']['mean']:.2f}% -> "
        f"ReFrozen={res_a['metrics']['refrozen_solid_acc']['mean']:.2f}% ({res_a['metrics']['compile_speedup_x']['mean']:.2f}x) | "
        f"69B C1={res_b['metrics']['C1_Student_Standalone']['mean']:.2f}% -> C4_Cartridge={res_b['metrics']['C4_TNN3D_Thought_Cartridge']['mean']:.2f}%"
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
    logger = MarathonLogger(EXP69_LOG)
    run_exp69(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
