"""
Project TNN - Phase 2: Iso-Parameter / Iso-Accuracy Capacity Compression Sweep
==============================================================================
Compares fixed-topology baselines (Static-MLP, Static-GRU, Mini-Transformer)
against Translate Neural Network (TNN) across four parameter budgets:
  {2K, 8K, 32K, 128K} over 3 random seeds [42, 137, 2026].

Records:
  1. Exact trainable parameter count.
  2. Test accuracy (mean +/- std across 3 seeds).
  3. Theoretical effective MACs / FLOPs (with TNN static vs partial coord split).
  4. Measured CUDA Wall-Clock inference latency (ms/batch).
  5. Iso-accuracy parameter compression ratios.
"""
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn import (
    TNNModel,
    StaticMLP,
    StaticGRU,
    MiniTransformer,
    get_routing_dataloaders,
    profile_model,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 137, 2026]
BUDGET_LABELS = ["2K", "8K", "32K", "128K"]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model_for_budget(arch: str, budget: str, d_in: int = 36, d_out: int = 8) -> nn.Module:
    """Instantiate exact iso-parameter model configurations for {2K, 8K, 32K, 128K}."""
    if arch == "Static-MLP":
        cfg = {
            "2K":   {"hidden_dim": 21,  "n_layers": 3},  # ~2,003
            "8K":   {"hidden_dim": 51,  "n_layers": 3},  # ~7,913
            "32K":  {"hidden_dim": 95,  "n_layers": 4},  # ~32,403
            "128K": {"hidden_dim": 197, "n_layers": 4},  # ~127,467
        }[budget]
        return StaticMLP(d_in=d_in, d_out=d_out, **cfg)

    if arch == "Static-GRU":
        cfg = {
            "2K":   {"hidden_dim": 14,  "n_layers": 1, "n_steps": 6},  # ~1,926
            "8K":   {"hidden_dim": 32,  "n_layers": 1, "n_steps": 6},  # ~7,848
            "32K":  {"hidden_dim": 69,  "n_layers": 1, "n_steps": 6},  # ~32,231
            "128K": {"hidden_dim": 101, "n_layers": 2, "n_steps": 6},  # ~128,379
        }[budget]
        return StaticGRU(d_in=d_in, d_out=d_out, **cfg)

    if arch == "Mini-Transformer":
        cfg = {
            "2K":   {"d_model": 10, "n_heads": 2, "n_layers": 2, "n_slots": 9},  # ~1,978
            "8K":   {"d_model": 21, "n_heads": 3, "n_layers": 2, "n_slots": 9},  # ~8,030
            "32K":  {"d_model": 36, "n_heads": 6, "n_layers": 3, "n_slots": 9},  # ~32,948
            "128K": {"d_model": 62, "n_heads": 2, "n_layers": 4, "n_slots": 9},  # ~127,790
        }[budget]
        return MiniTransformer(d_in=d_in, d_out=d_out, use_seq_mode=False, **cfg)

    if arch == "TNN":
        cfg = {
            "2K":   {"n_stable": 3,  "n_mobile": 9,  "d_h": 7,  "n_steps": 5, "rho": 0.5},  # ~2,095
            "8K":   {"n_stable": 5,  "n_mobile": 15, "d_h": 17, "n_steps": 5, "rho": 0.5},  # ~8,077
            "32K":  {"n_stable": 10, "n_mobile": 30, "d_h": 37, "n_steps": 5, "rho": 0.5},  # ~31,413
            "128K": {"n_stable": 16, "n_mobile": 48, "d_h": 79, "n_steps": 5, "rho": 0.5},  # ~127,760
        }[budget]
        return TNNModel(d_in=d_in, d_out=d_out, delta_t=1, **cfg)

    raise ValueError(f"Unknown architecture: {arch}")


def train_and_evaluate(
    arch: str,
    budget: str,
    seed: int,
    loaders_tnn: dict,
    loaders_base: dict,
    device: torch.device,
) -> dict:
    set_seed(seed)
    loaders = loaders_tnn if arch == "TNN" else loaders_base
    model = build_model_for_budget(arch, budget, loaders["d_in"], loaders["d_out"]).to(device)
    is_tnn = isinstance(model, TNNModel)
    n_epochs = 40 if is_tnn else 60

    lr = (4.5e-3 if budget in ("2K", "8K") else 3.2e-3) if is_tnn else (3.5e-3 if budget in ("2K", "8K") else 2.5e-3)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1.5e-4)

    best_val_acc = 0.0
    best_state = None
    last_gate_rate = 0.15

    for ep in range(n_epochs):
        model.train()
        tau = max(0.45, 0.95 - 0.50 * (ep / max(1, n_epochs - 1)))
        for xb, yb in loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()

            if is_tnn:
                logits, aux = model(xb, tau_morph=tau, return_aux_loss=True)
                loss = F.cross_entropy(logits, yb) + 0.10 * aux
            else:
                logits = model(xb)
                loss = F.cross_entropy(logits, yb)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        v_corr, v_tot = 0, 0
        v_gates = []
        with torch.no_grad():
            for xb, yb in loaders["val"]:
                xb, yb = xb.to(device), yb.to(device)
                if is_tnn:
                    logits, v_diag = model(xb, tau_morph=0.5, return_diagnostics=True)
                    v_gates.append(v_diag["gate_fire_rate"])
                else:
                    logits = model(xb)
                v_corr += int((logits.argmax(dim=-1) == yb).sum().item())
                v_tot += yb.size(0)
        val_acc = v_corr / v_tot
        if v_gates:
            last_gate_rate = float(np.mean(v_gates))
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    model.eval()
    t_corr, t_tot = 0, 0
    t_gates = []
    with torch.no_grad():
        for xb, yb in loaders["test"]:
            xb, yb = xb.to(device), yb.to(device)
            if is_tnn:
                logits, t_diag = model(xb, tau_morph=0.5, return_diagnostics=True)
                t_gates.append(t_diag["gate_fire_rate"])
            else:
                logits = model(xb)
            t_corr += int((logits.argmax(dim=-1) == yb).sum().item())
            t_tot += yb.size(0)

    test_acc = t_corr / t_tot
    emp_gate = float(np.mean(t_gates)) if t_gates else last_gate_rate
    sample_x = torch.randn(256, loaders["d_in"], device=device)
    prof = profile_model(model, sample_x, surprise_rate=emp_gate)

    return {
        "seed": seed,
        "val_acc": best_val_acc,
        "test_acc": test_acc,
        "gate_fire_rate": emp_gate if is_tnn else 0.0,
        "profile": prof,
    }


def estimate_iso_accuracy_params(param_list, acc_list, target_acc):
    """Log-linear interpolation to estimate params needed to reach target_acc."""
    for i in range(len(acc_list)):
        if acc_list[i] >= target_acc:
            if i == 0:
                return float(param_list[0])
            p0, p1 = math.log10(param_list[i - 1]), math.log10(param_list[i])
            a0, a1 = acc_list[i - 1], acc_list[i]
            frac = (target_acc - a0) / max(1e-6, a1 - a0)
            return float(10.0 ** (p0 + frac * (p1 - p0)))
    return float("inf")


def run_phase2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print(f"Project TNN - Phase 2: Capacity Compression Sweep [Device: {device}]")
    print("=" * 76)

    loaders_tnn = get_routing_dataloaders(n_train=12288, n_val=2048, n_test=2048, batch_size=1024, seed=42)
    loaders_base = get_routing_dataloaders(n_train=12288, n_val=2048, n_test=2048, batch_size=256, seed=42)
    archs = ["Static-MLP", "Static-GRU", "Mini-Transformer", "TNN"]

    results = {arch: {} for arch in archs}

    for budget in BUDGET_LABELS:
        print(f"\n--- Parameter Budget Tier: {budget} ---")
        for arch in archs:
            seed_runs = []
            for seed in SEEDS:
                res = train_and_evaluate(arch, budget, seed, loaders_tnn, loaders_base, device)
                seed_runs.append(res)

            accs = [r["test_acc"] * 100.0 for r in seed_runs]
            lats = [r["profile"]["ms_per_batch"] for r in seed_runs]
            prof0 = seed_runs[0]["profile"]
            gates = [r["gate_fire_rate"] * 100.0 for r in seed_runs]

            entry = {
                "arch": arch,
                "budget": budget,
                "params": prof0["params"],
                "test_acc_mean": float(np.mean(accs)),
                "test_acc_std": float(np.std(accs)),
                "static_macs": prof0["static_macs"],
                "partial_coord_macs": prof0["partial_coord_macs"],
                "total_macs": prof0["total_macs"],
                "total_flops": prof0["total_flops"],
                "ms_per_batch_mean": float(np.mean(lats)),
                "ms_per_batch_std": float(np.std(lats)),
                "gate_fire_rate_mean": float(np.mean(gates)),
                "seeds": seed_runs,
            }
            results[arch][budget] = entry
            print(f"  {arch:<17s} | Params={entry['params']:7,d} | "
                  f"TestAcc={entry['test_acc_mean']:5.2f}% +/- {entry['test_acc_std']:4.2f}% | "
                  f"MACs={entry['total_macs']/1e3:7.1f}K | Latency={entry['ms_per_batch_mean']:5.2f}ms/b")

    # Compute honest Iso-Accuracy Parameter Compression Ratios
    tnn_params = [results["TNN"][b]["params"] for b in BUDGET_LABELS]
    tnn_accs = [results["TNN"][b]["test_acc_mean"] for b in BUDGET_LABELS]

    compression_analysis = {}
    for base_arch in ["Static-MLP", "Static-GRU", "Mini-Transformer"]:
        for ref_b in ["32K", "128K"]:
            target_acc = results[base_arch][ref_b]["test_acc_mean"]
            base_p = results[base_arch][ref_b]["params"]
            tnn_needed_p = estimate_iso_accuracy_params(tnn_params, tnn_accs, target_acc)
            ratio = (base_p / tnn_needed_p) if math.isfinite(tnn_needed_p) and tnn_needed_p > 0 else 0.0
            key = f"vs_{base_arch}_{ref_b}"
            compression_analysis[key] = {
                "baseline_arch": base_arch,
                "baseline_budget": ref_b,
                "baseline_params": base_p,
                "baseline_acc_pct": target_acc,
                "tnn_iso_acc_params_est": tnn_needed_p if math.isfinite(tnn_needed_p) else None,
                "compression_ratio_x": ratio,
            }

    print("\n--- Iso-Accuracy Compression Summary ---")
    for k, v in compression_analysis.items():
        est_s = f"{v['tnn_iso_acc_params_est']:,.0f}" if v["tnn_iso_acc_params_est"] is not None else "Not Reached"
        print(f"  {k:<28s}: BaseAcc={v['baseline_acc_pct']:5.2f}% ({v['baseline_params']:,}p) -> "
              f"TNN Est Params={est_s} | Compression={v['compression_ratio_x']:.2f}x")

    payload = {
        "device": str(device),
        "seeds": SEEDS,
        "budgets": BUDGET_LABELS,
        "results": results,
        "compression_analysis": compression_analysis,
    }
    with open(RESULTS_DIR / "phase2_capacity_sweep.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_phase2(results, compression_analysis)
    return payload


def plot_phase2(results: dict, compression_analysis: dict):
    fig = plt.figure(figsize=(18.5, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.36, wspace=0.28)

    colors = {
        "Static-MLP": "#7F8C8D",
        "Static-GRU": "#2980B9",
        "Mini-Transformer": "#8E44AD",
        "TNN": "#C0392B",
    }
    markers = {
        "Static-MLP": "s--",
        "Static-GRU": "^-.",
        "Mini-Transformer": "d--",
        "TNN": "o-",
    }

    # (0,0): Accuracy vs Trainable Parameters (Log Scale)
    ax1 = fig.add_subplot(gs[0, 0])
    for arch, style in markers.items():
        ps = [results[arch][b]["params"] for b in BUDGET_LABELS]
        ms = [results[arch][b]["test_acc_mean"] for b in BUDGET_LABELS]
        ss = [results[arch][b]["test_acc_std"] for b in BUDGET_LABELS]
        lw = 2.6 if arch == "TNN" else 1.9
        ax1.errorbar(ps, ms, yerr=ss, fmt=style, color=colors[arch], lw=lw, capsize=3.5,
                     markersize=6.5, label=arch)
    ax1.set_xscale("log")
    ax1.set_xlabel("Trainable Parameters (log scale)")
    ax1.set_ylabel("Test Accuracy (%) [3 Seeds]")
    ax1.set_title("Iso-Parameter Capacity Scaling\n(Accuracy across 2K -> 128K parameter budgets)")
    ax1.legend(loc="lower right", fontsize=8.5)
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)

    # (0,1): Accuracy vs Theoretical Effective MACs
    ax2 = fig.add_subplot(gs[0, 1])
    for arch, style in markers.items():
        macs = [results[arch][b]["total_macs"] / 1e3 for b in BUDGET_LABELS]
        ms = [results[arch][b]["test_acc_mean"] for b in BUDGET_LABELS]
        lw = 2.6 if arch == "TNN" else 1.9
        ax2.plot(macs, ms, style, color=colors[arch], lw=lw, markersize=6.5, label=arch)
    ax2.set_xscale("log")
    ax2.set_xlabel("Theoretical Effective MACs / Sample (K, log)")
    ax2.set_ylabel("Test Accuracy (%)")
    ax2.set_title("Accuracy vs Effective Arithmetic Cost\n(Reflecting O(kN) partial updates at rho=0.5)")
    ax2.legend(loc="lower right", fontsize=8.5)
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)

    # (0,2): Grouped Bar Comparison at Small Budgets (2K & 8K) vs 32K
    ax3 = fig.add_subplot(gs[0, 2])
    x_idx = np.arange(len(BUDGET_LABELS))
    w = 0.20
    arch_order = ["Static-MLP", "Static-GRU", "Mini-Transformer", "TNN"]
    for i, arch in enumerate(arch_order):
        ms = [results[arch][b]["test_acc_mean"] for b in BUDGET_LABELS]
        ss = [results[arch][b]["test_acc_std"] for b in BUDGET_LABELS]
        ax3.bar(x_idx + (i - 1.5) * w, ms, width=w, yerr=ss, capsize=2.5,
                color=colors[arch], alpha=0.88, edgecolor="k", label=arch)
    ax3.set_xticks(x_idx)
    ax3.set_xticklabels(BUDGET_LABELS)
    ax3.set_xlabel("Parameter Budget Tier")
    ax3.set_ylabel("Test Accuracy (%)")
    ax3.set_ylim(0, 108)
    ax3.set_title("Direct Tier-by-Tier Accuracy Breakdown\n(Mean +/- Std over 3 Seeds)")
    ax3.legend(loc="lower right", fontsize=7.8)
    ax3.grid(axis="y", linestyle="--", alpha=0.35)

    # (1,0): TNN MACs Breakdown (Static State vs Partial Coordinate/Adjacency)
    ax4 = fig.add_subplot(gs[1, 0])
    s_macs = [results["TNN"][b]["static_macs"] / 1e3 for b in BUDGET_LABELS]
    p_macs = [results["TNN"][b]["partial_coord_macs"] / 1e3 for b in BUDGET_LABELS]
    ax4.bar(BUDGET_LABELS, s_macs, color="#2C3E50", alpha=0.9, edgecolor="k", label="State & Msg Passing MACs")
    ax4.bar(BUDGET_LABELS, p_macs, bottom=s_macs, color="#E67E22", alpha=0.9, edgecolor="k",
            label="3D Coord + Morph + O(kN) Adj MACs")
    ax4.set_yscale("log")
    ax4.set_xlabel("TNN Parameter Tier")
    ax4.set_ylabel("Effective MACs / Sample (K, log scale)")
    ax4.set_title("TNN Computational Cost Decomposition\n(Partial geometry overhead vs core state MACs)")
    ax4.legend(loc="upper left", fontsize=8)
    ax4.grid(axis="y", which="both", linestyle="--", alpha=0.35)

    # (1,1): Honest Wall-Clock Latency (ms / batch of 256 on GPU)
    ax5 = fig.add_subplot(gs[1, 1])
    for arch, style in markers.items():
        ps = [results[arch][b]["params"] for b in BUDGET_LABELS]
        lats = [results[arch][b]["ms_per_batch_mean"] for b in BUDGET_LABELS]
        lw = 2.6 if arch == "TNN" else 1.9
        ax5.plot(ps, lats, style, color=colors[arch], lw=lw, markersize=6.5, label=arch)
    ax5.set_xscale("log")
    ax5.set_yscale("log")
    ax5.set_xlabel("Trainable Parameters (log scale)")
    ax5.set_ylabel("CUDA Wall-Clock Latency (ms / batch=256)")
    ax5.set_title("Measured GPU Wall-Clock Inference Time\n(Transparent view of sequential step overhead)")
    ax5.legend(loc="upper left", fontsize=8)
    ax5.grid(True, which="both", linestyle="--", alpha=0.35)

    # (1,2): Iso-Accuracy Compression Ratios
    ax6 = fig.add_subplot(gs[1, 2])
    comp_keys = list(compression_analysis.keys())
    comp_lbls = [k.replace("vs_", "").replace("Mini-Transformer", "Mini-TF").replace("_", "\n") for k in comp_keys]
    comp_vals = [compression_analysis[k]["compression_ratio_x"] for k in comp_keys]
    bars6 = ax6.bar(comp_lbls, comp_vals, color="#27AE60", alpha=0.88, edgecolor="k", width=0.56)
    ax6.axhline(1.0, color="#C0392B", linestyle=":", lw=1.4, label="1.0x Parity")
    ax6.set_ylabel("Parameter Compression Ratio (x)")
    ax6.set_ylim(0, max(2.0, max(comp_vals) * 1.25))
    ax6.set_title("Iso-Accuracy Parameter Compression\n(Baseline Params / TNN Params for Equal Accuracy)")
    ax6.tick_params(axis="x", labelsize=7.8)
    ax6.legend(loc="upper right", fontsize=8)
    ax6.grid(axis="y", linestyle="--", alpha=0.35)
    texts6 = [ax6.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{b.get_height():.2f}x",
                       ha="center", fontsize=8, fontweight="bold") for b in bars6]
    adjust_text(texts6, ax=ax6)

    fig.suptitle("Project TNN - Phase 2: Iso-Parameter & Iso-Accuracy Capacity Compression (3 Seeds)",
                 fontsize=14, fontweight="bold")
    p_res = RESULTS_DIR / "phase2_capacity_sweep.png"
    p_fig = FIGURES_DIR / "exp08_tnn_phase2_capacity.png"
    fig.savefig(p_res, dpi=160, bbox_inches="tight")
    fig.savefig(p_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Phase 2 plot -> {p_res} and {p_fig}")


if __name__ == "__main__":
    run_phase2()
