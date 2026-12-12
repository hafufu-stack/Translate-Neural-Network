"""
Project TNN - Phase 4: 7-Condition Iso-Parameter Causal Ablation (3 Seeds)
==========================================================================
Strictly isolates the causal contribution of every TNN mechanism under an
IDENTICAL parameter budget (~8.2K trainable parameters across all 7 models)
over 3 random seeds [42, 137, 2026]:

  1. B0_Static_ANN          : Fixed-topology StaticMLP (~8.2K params)
  2. A1_No_Translation      : 3D coordinates p_i frozen (internal state + morph only)
  3. A2_Fixed_1Cell         : All elements locked to 1-cell (1,1,1) (no 4/8-cell morph)
  4. A3_Homogeneous         : No S vs M distinction (uniform plasticity, no S<->M hierarchy)
  5. A4_No_TopDown_Cmd      : S -> M command pathway severed
  6. A5_No_Surprise_Backflow: M => S surprise backflow permanently off (theta = inf)
  7. TNN_Full               : Complete TNN architecture

Evaluates each condition on:
  - Task 1: Context-Dependent 3D Dynamic Spatial Routing (32 routing-operator circuits)
  - Task 2: Non-Stationary Sequential Context & Rule-Shift Routing (16-step episodes)
Records mean +/- std accuracy, exact params, theoretical MACs, and GPU wall-clock ms/batch.
"""
import json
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
    FastTensorDataLoader,
    count_trainable_parameters,
    get_routing_dataloaders,
    generate_rule_shift_episodes,
    profile_model,
)

RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = PROJECT_ROOT / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 137, 2026]

CONDITIONS = [
    "B0_Static_ANN",
    "A1_No_Translation",
    "A2_Fixed_1Cell",
    "A3_Homogeneous",
    "A4_No_TopDown_Cmd",
    "A5_No_Surprise_Backflow",
    "TNN_Full",
]


def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_ablation_model(cond: str, d_in: int, d_out: int, target_params: int = 8200) -> nn.Module:
    """Build strictly iso-parameter model (~8.2K params) for each of the 7 conditions."""
    if cond == "B0_Static_ANN":
        best_m, best_diff = None, 10**9
        for h in range(36, 75):
            m = StaticMLP(d_in=d_in, d_out=d_out, hidden_dim=h, n_layers=3)
            diff = abs(count_trainable_parameters(m) - target_params)
            if diff < best_diff:
                best_m, best_diff = m, diff
        return best_m

    flags = {
        "A1_No_Translation":       dict(enable_translation=False, fixed_1cell=False, homogeneous=False, enable_topdown=True,  enable_surprise=True),
        "A2_Fixed_1Cell":          dict(enable_translation=True,  fixed_1cell=True,  homogeneous=False, enable_topdown=True,  enable_surprise=True),
        "A3_Homogeneous":          dict(enable_translation=True,  fixed_1cell=False, homogeneous=True,  enable_topdown=False, enable_surprise=False),
        "A4_No_TopDown_Cmd":       dict(enable_translation=True,  fixed_1cell=False, homogeneous=False, enable_topdown=False, enable_surprise=True),
        "A5_No_Surprise_Backflow": dict(enable_translation=True,  fixed_1cell=False, homogeneous=False, enable_topdown=True,  enable_surprise=False),
        "TNN_Full":                dict(enable_translation=True,  fixed_1cell=False, homogeneous=False, enable_topdown=True,  enable_surprise=True),
    }[cond]

    # Search d_h to match target_params closely while keeping N=20 (N_S=5, N_M=15) fixed
    best_m, best_diff = None, 10**9
    for dh in range(10, 30):
        m = TNNModel(
            d_in=d_in,
            d_out=d_out,
            n_stable=5,
            n_mobile=15,
            d_h=dh,
            n_steps=5,
            rho=0.5,
            delta_t=1,
            **flags,
        )
        diff = abs(count_trainable_parameters(m) - target_params)
        if diff < best_diff:
            best_m, best_diff = m, diff
    return best_m


def train_routing_condition(cond: str, seed: int, loaders_tnn: dict, loaders_base: dict, device: torch.device, target_params: int) -> dict:
    set_seed(seed)
    model = build_ablation_model(cond, loaders_tnn["d_in"], loaders_tnn["d_out"], target_params).to(device)
    is_tnn = isinstance(model, TNNModel)
    loaders = loaders_tnn if is_tnn else loaders_base
    n_epochs = 34 if is_tnn else 60

    optimizer = torch.optim.AdamW(model.parameters(), lr=(4.8e-3 if is_tnn else 3.5e-3), weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=1.5e-4)

    best_val, best_sd = 0.0, None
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
                loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        if (not is_tnn) or ((ep + 1) % 5 == 0) or (ep == n_epochs - 1):
            model.eval()
            vc, vt = 0, 0
            with torch.no_grad():
                for xb, yb in loaders["val"]:
                    xb, yb = xb.to(device), yb.to(device)
                    out = model(xb, tau_morph=0.5) if is_tnn else model(xb)
                    vc += int((out.argmax(dim=-1) == yb).sum().item())
                    vt += yb.size(0)
            if vc / vt >= best_val:
                best_val = vc / vt
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict(best_sd)

    model.eval()
    tc, tt = 0, 0
    gates = []
    with torch.no_grad():
        for xb, yb in loaders["test"]:
            xb, yb = xb.to(device), yb.to(device)
            if is_tnn:
                out, diag = model(xb, tau_morph=0.5, return_diagnostics=True)
                gates.append(diag["gate_fire_rate"])
            else:
                out = model(xb)
            tc += int((out.argmax(dim=-1) == yb).sum().item())
            tt += yb.size(0)

    emp_g = float(np.mean(gates)) if gates else 0.0
    sample_x = torch.randn(256, loaders["d_in"], device=device)
    prof = profile_model(model, sample_x, surprise_rate=emp_g)
    return {
        "routing_test_acc": tc / tt,
        "gate_rate": emp_g,
        "profile": prof,
    }


def train_nonstationary_condition(cond: str, seed: int, seq_loaders: dict, device: torch.device, target_params: int) -> float:
    """Evaluate causal adaptation on 12-step non-stationary mid-stream rule-shift episodes (shift at t=6)."""
    set_seed(seed + 500)
    model = build_ablation_model(cond, 16, 4, target_params).to(device)
    is_tnn = isinstance(model, TNNModel)
    n_epochs = 24 if is_tnn else 40

    optimizer = torch.optim.AdamW(model.parameters(), lr=4.8e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=n_epochs, eta_min=2e-4)

    for ep in range(n_epochs):
        model.train()
        tau = max(0.45, 0.90 - 0.45 * (ep / max(1, n_epochs - 1)))
        for xb, yb in seq_loaders["train"]:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            if is_tnn:
                out_seq, aux = model(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
                loss = F.cross_entropy(out_seq.reshape(-1, 4), yb.reshape(-1)) + 0.08 * aux
            else:
                out_seq = model(xb, return_Sequence=True)
                loss = F.cross_entropy(out_seq.reshape(-1, 4), yb.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

    model.eval()
    post_shift_corr, post_shift_tot = 0, 0
    with torch.no_grad():
        for xb, yb in seq_loaders["test"]:
            xb, yb = xb.to(device), yb.to(device)
            out_seq = model(xb, tau_morph=0.5, return_Sequence=True) if is_tnn else model(xb, return_Sequence=True)
            # Score post-shift adaptation window t = 6..11
            preds_post = out_seq[:, 6:, :].argmax(dim=-1)
            y_post = yb[:, 6:]
            post_shift_corr += int((preds_post == y_post).sum().item())
            post_shift_tot += y_post.numel()
    return post_shift_corr / max(1, post_shift_tot)


def run_phase4():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("=" * 76)
    print(f"Project TNN - Phase 4: 7-Condition Causal Ablation [Device: {device}]")
    print("=" * 76)

    loaders_tnn = get_routing_dataloaders(n_train=11264, n_val=2048, n_test=2048, batch_size=1024, seed=42)
    loaders_base = get_routing_dataloaders(n_train=11264, n_val=2048, n_test=2048, batch_size=256, seed=42)

    X_seq, Y_seq = generate_rule_shift_episodes(n_episodes=4096, seq_len=12, shift_step=6, seed=101, apply_shift=True)
    seq_loaders = {
        "train": FastTensorDataLoader(X_seq[:3072], Y_seq[:3072], batch_size=1024, shuffle=True),
        "test": FastTensorDataLoader(X_seq[3072:], Y_seq[3072:], batch_size=1024, shuffle=False),
    }

    # Reference parameter budget of TNN_Full (N_S=5, N_M=15, d_h=17 -> ~8.1K)
    ref_tnn = TNNModel(d_in=36, d_out=8, n_stable=5, n_mobile=15, d_h=17, n_steps=5, rho=0.5)
    target_p = count_trainable_parameters(ref_tnn)
    ref_tnn_seq = TNNModel(d_in=16, d_out=4, n_stable=5, n_mobile=15, d_h=17, n_steps=12, rho=0.5)
    target_p_seq = count_trainable_parameters(ref_tnn_seq)
    print(f"Target Iso-Parameter Budget: Routing={target_p:,} params | Non-Stationary Stream={target_p_seq:,} params\n")

    ablation_rows = []
    for cond in CONDITIONS:
        r_accs, s_accs, gates, lats = [], [], [], []
        prof0 = None
        for seed in SEEDS:
            res_r = train_routing_condition(cond, seed, loaders_tnn, loaders_base, device, target_p)
            acc_s = train_nonstationary_condition(cond, seed, seq_loaders, device, target_p_seq)
            r_accs.append(res_r["routing_test_acc"] * 100.0)
            s_accs.append(acc_s * 100.0)
            gates.append(res_r["gate_rate"] * 100.0)
            lats.append(res_r["profile"]["ms_per_batch"])
            prof0 = res_r["profile"]

        comp_accs = [0.5 * (ra + sa) for ra, sa in zip(r_accs, s_accs)]
        row = {
            "condition": cond,
            "params": prof0["params"],
            "routing_acc_mean": float(np.mean(r_accs)),
            "routing_acc_std": float(np.std(r_accs)),
            "post_shift_acc_mean": float(np.mean(s_accs)),
            "post_shift_acc_std": float(np.std(s_accs)),
            "composite_acc_mean": float(np.mean(comp_accs)),
            "composite_acc_std": float(np.std(comp_accs)),
            "total_macs": prof0["total_macs"],
            "partial_coord_macs": prof0["partial_coord_macs"],
            "ms_per_batch_mean": float(np.mean(lats)),
            "gate_rate_mean": float(np.mean(gates)),
        }
        ablation_rows.append(row)
        print(f"  {cond:<24s} | Params={row['params']:6,d} | "
              f"Routing={row['routing_acc_mean']:5.2f}% +/- {row['routing_acc_std']:4.2f}% | "
              f"RuleShift={row['post_shift_acc_mean']:5.2f}% +/- {row['post_shift_acc_std']:4.2f}% | "
              f"MACs={row['total_macs']/1e3:6.1f}K | Lat={row['ms_per_batch_mean']:4.2f}ms")

    full_row = next(r for r in ablation_rows if r["condition"] == "TNN_Full")
    for r in ablation_rows:
        r["delta_routing_vs_full"] = r["routing_acc_mean"] - full_row["routing_acc_mean"]
        r["delta_shift_vs_full"] = r["post_shift_acc_mean"] - full_row["post_shift_acc_mean"]
        r["delta_composite_vs_full"] = r["composite_acc_mean"] - full_row["composite_acc_mean"]

    payload = {
        "device": str(device),
        "seeds": SEEDS,
        "target_params_routing": target_p,
        "ablation_results": ablation_rows,
    }
    with open(RESULTS_DIR / "phase4_ablation.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    plot_phase4(ablation_rows)
    return payload


def plot_phase4(rows: list):
    fig = plt.figure(figsize=(19.0, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.38, wspace=0.36)

    short_lbls = [
        "B0: Static\nANN",
        "A1: No 3D\nTranslate",
        "A2: Fixed\n1-Cell",
        "A3: Homo-\ngeneous",
        "A4: No S->M\nCommand",
        "A5: No M=>S\nSurprise",
        "TNN_Full\n(Complete)",
    ]
    bar_cols = ["#7F8C8D", "#E67E22", "#F39C12", "#8E44AD", "#2980B9", "#16A085", "#C0392B"]

    # (0,0): Task 1 - Dynamic Spatial Routing Accuracy
    ax1 = fig.add_subplot(gs[0, 0])
    r_m = [r["routing_acc_mean"] for r in rows]
    r_s = [r["routing_acc_std"] for r in rows]
    b1 = ax1.bar(short_lbls, r_m, yerr=r_s, capsize=3, color=bar_cols, alpha=0.88, edgecolor="k", width=0.60)
    ax1.set_ylabel("Test Accuracy (%) [3 Seeds]")
    ax1.set_ylim(0, min(108.0, max([m + s for m, s in zip(r_m, r_s)]) * 1.18))
    ax1.tick_params(axis="x", labelsize=7.4, rotation=16)
    ax1.set_title("Task 1: 3D Dynamic Spatial Routing\n(Iso-Parameter ~8.1K across all 7 conditions)")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    t1 = [ax1.text(b.get_x() + b.get_width() / 2, b.get_height() + r_s[i] + 1.8, f"{b.get_height():.1f}%",
                   ha="center", fontsize=7.5, fontweight="bold") for i, b in enumerate(b1)]
    adjust_text(t1, ax=ax1)

    # (0,1): Task 2 - Non-Stationary Post-Shift Adaptation Accuracy
    ax2 = fig.add_subplot(gs[0, 1])
    s_m = [r["post_shift_acc_mean"] for r in rows]
    s_s = [r["post_shift_acc_std"] for r in rows]
    b2 = ax2.bar(short_lbls, s_m, yerr=s_s, capsize=3, color=bar_cols, alpha=0.88, edgecolor="k", width=0.60)
    ax2.set_ylabel("Post-Shift Accuracy (%) [t=6..11]")
    ax2.set_ylim(0, min(108.0, max([m + s for m, s in zip(s_m, s_s)]) * 1.18))
    ax2.tick_params(axis="x", labelsize=7.4, rotation=16)
    ax2.set_title("Task 2: Short-Budget Sequential Stream\n(72-step iso-budget regime; full 416-step in Phase 5)")
    ax2.grid(axis="y", linestyle="--", alpha=0.35)
    t2 = [ax2.text(b.get_x() + b.get_width() / 2, b.get_height() + s_s[i] + 1.8, f"{b.get_height():.1f}%",
                   ha="center", fontsize=7.5, fontweight="bold") for i, b in enumerate(b2)]
    adjust_text(t2, ax=ax2)

    # (0,2): Causal Accuracy Drop When Removing Each Mechanism (vs TNN_Full)
    ax3 = fig.add_subplot(gs[0, 2])
    sub_rows = rows[:-1]
    sub_lbls = [s.replace("\n", " ") for s in short_lbls[:-1]]
    drops = [r["delta_composite_vs_full"] for r in sub_rows]
    ax3.barh(sub_lbls, drops, color=bar_cols[:-1], alpha=0.88, edgecolor="k")
    ax3.axvline(0.0, color="k", lw=1.2)
    ax3.set_xlabel("Composite Accuracy Delta vs TNN_Full (% points)")
    ax3.set_title("Causal Contribution of Each TNN Mechanism\n(Negative = accuracy lost when mechanism removed)")
    ax3.tick_params(axis="y", labelsize=8)
    ax3.grid(axis="x", linestyle="--", alpha=0.35)

    # (1,0): Strict Parameter Parity Check
    ax4 = fig.add_subplot(gs[1, 0])
    ps = [r["params"] / 1e3 for r in rows]
    ax4.bar(short_lbls, ps, color="#34495E", alpha=0.85, edgecolor="k", width=0.58)
    ax4.set_ylabel("Trainable Parameters (K)")
    ax4.set_ylim(0, max(ps) * 1.25)
    ax4.tick_params(axis="x", labelsize=7.4, rotation=16)
    ax4.set_title("Iso-Parameter Fairness Verification\n(Every ablation matched to ~8.1K parameters)")
    ax4.grid(axis="y", linestyle="--", alpha=0.35)

    # (1,1): Theoretical MACs Breakdown Across Ablations
    ax5 = fig.add_subplot(gs[1, 1])
    st_m = [(r["total_macs"] - r["partial_coord_macs"]) / 1e3 for r in rows]
    pc_m = [r["partial_coord_macs"] / 1e3 for r in rows]
    ax5.bar(short_lbls, st_m, color="#2C3E50", alpha=0.9, edgecolor="k", label="State/Static MACs")
    ax5.bar(short_lbls, pc_m, bottom=st_m, color="#E67E22", alpha=0.9, edgecolor="k", label="Coord/Morph/Backflow MACs")
    ax5.set_ylabel("Effective MACs / Sample (K)")
    ax5.tick_params(axis="x", labelsize=7.4, rotation=16)
    ax5.set_title("Arithmetic Cost Across Ablated Variants\n(Coord MACs vanish when geometry/backflow disabled)")
    ax5.legend(loc="upper left", fontsize=8)
    ax5.grid(axis="y", linestyle="--", alpha=0.35)

    # (1,2): Composite Accuracy vs GPU Latency Scatter
    ax6 = fig.add_subplot(gs[1, 2])
    texts6 = []
    for idx, r in enumerate(rows):
        ax6.scatter(r["ms_per_batch_mean"], r["composite_acc_mean"], s=110, color=bar_cols[idx],
                    edgecolors="k", lw=0.9, zorder=4)
        texts6.append(ax6.text(r["ms_per_batch_mean"], r["composite_acc_mean"] + 0.6,
                               short_lbls[idx].replace("\n", " "), fontsize=7.6, fontweight="bold"))
    ax6.set_xlabel("GPU Wall-Clock Latency (ms / batch=256)")
    ax6.set_ylabel("Composite Benchmark Accuracy (%)")
    ax6.set_title("Accuracy-Latency Tradeoff Across 7 Conditions\n(Transparent comparison of accuracy vs GPU ms/batch)")
    ax6.grid(True, linestyle="--", alpha=0.35)
    adjust_text(texts6, ax=ax6)

    fig.suptitle("Project TNN - Phase 4: 7-Condition Iso-Parameter Causal Ablation Study (3 Seeds)",
                 fontsize=14, fontweight="bold")
    p_res = RESULTS_DIR / "phase4_ablation.png"
    p_fig = FIGURES_DIR / "exp10_tnn_phase4_ablation.png"
    fig.savefig(p_res, dpi=160, bbox_inches="tight")
    fig.savefig(p_fig, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Phase 4 plot -> {p_res} and {p_fig}")


if __name__ == "__main__":
    run_phase4()
