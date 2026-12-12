"""
Exp 19 (TNN v3): 5-Condition Causal Ablation, Same-Checkpoint Freeze & Delay Scramble,
and 30%/50% Mid-Inference Element Destruction (5 Seeds)
======================================================================================
Conditions evaluated across 5 seeds [42, 137, 256, 1024, 2026]:
  1. Full_TNN_v3              (3D motion + distance delay + polychronous coincidence + O(k))
  2. No_Delay                 (trained with enable_delay=False, c = inf)
  3. No_Coincidence           (trained with enable_coincidence=False, linear delayed sum)
  4. Same_Ckpt_Freeze_Motion  (same Full_TNN_v3 weights, freeze_geometry=True at inference)
  5. Same_Ckpt_Scramble_Delay (same Full_TNN_v3 weights, scramble_delay=True at inference)
  + Static_GRU lesion baseline & 30%/50% mid-inference element destruction on tempo stream.
  + Seed 42 also exports results/exp19_v3_4d_wave_snapshots.npz for Exp 20 4D visualization.

Usage:
  python experiments/exp19_v3_causal_ablation.py --seed 42
  python experiments/exp19_v3_causal_ablation.py --plot
"""
import argparse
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
import torch.nn.functional as F
from adjustText import adjust_text

from src.tnn import StaticGRU, FastTensorDataLoader, generate_rule_shift_episodes
from src.tnn_v2.train_utils import set_seed, train_generic
from src.tnn_v3 import PolychronousTNNModel, get_polychronous_tempo_loaders, paired_stats

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
SEEDS = [42, 137, 256, 1024, 2026]
DEV = torch.device("cuda")
T, SHIFT = 16, 8
CONDS = ["FULL", "NO_DELAY", "NO_COINC", "FREEZE_MOTION", "SCRAMBLE_DELAY"]
CLABELS = {
    "FULL": "Full TNN v3",
    "NO_DELAY": "No-Delay (c=inf)",
    "NO_COINC": "No-Coincidence",
    "FREEZE_MOTION": "Freeze-Motion (same ckpt)",
    "SCRAMBLE_DELAY": "Scramble-Delay (same ckpt)",
    "GRU": "Static-GRU",
}
CSHORT = {
    "FULL": "Full\nTNN v3",
    "NO_DELAY": "No-Delay\n(c=inf)",
    "NO_COINC": "No-\nCoinc.",
    "FREEZE_MOTION": "Freeze\nMotion*",
    "SCRAMBLE_DELAY": "Scramble\nDelay*",
}
CCOLS = {
    "FULL": "#C0392B",
    "NO_DELAY": "#2980B9",
    "NO_COINC": "#8E44AD",
    "FREEZE_MOTION": "#E67E22",
    "SCRAMBLE_DELAY": "#16A085",
    "GRU": "#7F8C8D",
}


def mk_v3(enable_delay=True, enable_coinc=True):
    return PolychronousTNNModel(
        16, 4, n_elements=18, d_h=21, rank_ctrl=3, rank_ord=4, l_buf=12,
        n_steps=T, K_microsteps=1, rho_act=0.35, rho_geom=0.6, ro_hidden=17,
        enable_delay=enable_delay, enable_coincidence=enable_coinc,
    )


@torch.no_grad()
def eval_cond(model, kind, loader, freeze=False, scramble=False, lesion=0.0, seed=0, n_masks=3):
    model.eval()
    masks = [0] if lesion == 0.0 else list(range(n_masks))
    per_steps = []
    for k in masks:
        ok = torch.zeros(T, device=DEV)
        tot = 0
        for xb, yb in loader:
            if kind == "gru":
                out = model(xb, lesion_frac=lesion, lesion_step=2, lesion_seed=seed + 13 * (k + 1),
                            return_Sequence=True)
            else:
                out = model(xb, tau_morph=0.5, freeze_geometry=freeze, scramble_delay=scramble,
                            lesion_frac=lesion, lesion_step=2, lesion_seed=seed + 13 * (k + 1),
                            return_Sequence=True)
            ok += (out.argmax(-1) == yb).float().sum(0)
            tot += yb.size(0)
        per_steps.append((ok / tot * 100.0).cpu().numpy())
    arr = np.mean(per_steps, axis=0)
    return dict(per_step=arr.tolist(), overall=float(arr[2:].mean()), post=float(arr[SHIFT + 1:].mean()))


def export_4d_wave_snapshot(seed: int):
    """Train one seed-42 K=4 rule-shift TNN v3 model and export 4D radial wave snapshots for Exp 20."""
    set_seed(seed)
    Xs, Ys = generate_rule_shift_episodes(2048, seq_len=12, shift_step=6, seed=200, apply_shift=False)
    Xh, Yh = generate_rule_shift_episodes(2048, seq_len=12, shift_step=6, seed=201, apply_shift=True)
    Xt, Yt = generate_rule_shift_episodes(512, seq_len=12, shift_step=6, seed=202, apply_shift=True)
    tr = FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=256, shuffle=True)
    m = PolychronousTNNModel(
        16, 4, n_elements=18, d_h=21, rank_ctrl=3, rank_ord=4, l_buf=12,
        n_steps=12, K_microsteps=4, rho_act=0.28, rho_geom=0.5, ro_hidden=17,
    ).to(DEV)

    def lfn(mod, xb, yb, tau):
        o, aux = mod(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
        return F.cross_entropy(o.reshape(-1, 4), yb.reshape(-1)) + 0.05 * aux

    train_generic(m, tr, DEV, epochs=30, lr=4.8e-3, loss_fn=lfn)
    m.eval()
    with torch.no_grad():
        _, dg = m(Xt[:16].to(DEV), tau_morph=0.5, return_Sequence=True, return_diagnostics=True)
    np.savez(
        RESULTS / "exp19_v3_4d_wave_snapshots.npz",
        mass=dg["mass"].cpu().numpy(),
        pos_micro=dg["pos_micro"].cpu().numpy(),      # (12, 4, N, 3)
        rad_micro=dg["rad_micro"].cpu().numpy(),      # (12, 4, N, 3)
        fire_micro=dg["fire_micro"].cpu().numpy(),    # (12, 4, N)
        wave_micro=dg["wave_micro"].cpu().numpy(),    # (12, 4, N)
        final_adj=dg["final_adj"][0].cpu().numpy(),
        final_dist=dg["final_dist"][0].cpu().numpy(),
        final_delta=dg["final_delta"][0].cpu().numpy(),
        final_r=dg["final_r"][0].cpu().numpy(),
    )
    print("[Exp19] exported results/exp19_v3_4d_wave_snapshots.npz", flush=True)


def run_seed(seed: int):
    ld = get_polychronous_tempo_loaders(n_train_each=2560, n_val=512, n_test=1024, seq_len=T, shift_step=SHIFT)

    def loss_tnn(m, xb, yb, tau):
        o, aux = m(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
        return F.cross_entropy(o[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1)) + 0.04 * aux

    def loss_gru(m, xb, yb, tau):
        o = m(xb, return_Sequence=True)
        return F.cross_entropy(o[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1))

    def mk_val(kind):
        def val_fn(m):
            m.eval()
            with torch.no_grad():
                ok = tot = 0
                for xb, yb in ld["val"]:
                    o = m(xb, return_Sequence=True) if kind == "gru" else m(xb, tau_morph=0.5, return_Sequence=True)
                    ok += int((o[:, SHIFT:].argmax(-1) == yb[:, SHIFT:]).sum().item())
                    tot += yb[:, SHIFT:].numel()
            return ok / tot
        return val_fn

    trained = {}
    for key, mod, kind in [
        ("FULL", mk_v3(True, True), "v3"),
        ("NO_DELAY", mk_v3(False, True), "v3"),
        ("NO_COINC", mk_v3(True, False), "v3"),
        ("GRU", StaticGRU(16, 4, hidden_dim=34, n_layers=1, n_steps=T), "gru"),
    ]:
        set_seed(seed)
        mod = mod.to(DEV)
        train_generic(mod, ld["train"], DEV, epochs=40, lr=4.5e-3,
                      loss_fn=(loss_gru if kind == "gru" else loss_tnn),
                      val_fn=mk_val(kind), val_every=8)
        trained[key] = (mod, kind)

    out = dict(seed=seed, intact={}, lesion30={}, lesion50={})
    eval_specs = [
        ("FULL", trained["FULL"][0], "v3", False, False),
        ("NO_DELAY", trained["NO_DELAY"][0], "v3", False, False),
        ("NO_COINC", trained["NO_COINC"][0], "v3", False, False),
        ("FREEZE_MOTION", trained["FULL"][0], "v3", True, False),
        ("SCRAMBLE_DELAY", trained["FULL"][0], "v3", False, True),
        ("GRU", trained["GRU"][0], "gru", False, False),
    ]
    for cname, mod, kind, fr, sc in eval_specs:
        out["intact"][cname] = eval_cond(mod, kind, ld["test"], freeze=fr, scramble=sc, lesion=0.0, seed=seed)
        out["lesion30"][cname] = eval_cond(mod, kind, ld["test"], freeze=fr, scramble=sc, lesion=0.30, seed=seed)
        out["lesion50"][cname] = eval_cond(mod, kind, ld["test"], freeze=fr, scramble=sc, lesion=0.50, seed=seed)

    print(
        f"[Exp19 seed {seed}] FULL={out['intact']['FULL']['overall']:.2f} "
        f"NO_DELAY={out['intact']['NO_DELAY']['overall']:.2f} "
        f"NO_COINC={out['intact']['NO_COINC']['overall']:.2f} "
        f"FREEZE={out['intact']['FREEZE_MOTION']['overall']:.2f} "
        f"SCRAMBLE={out['intact']['SCRAMBLE_DELAY']['overall']:.2f} "
        f"L30(FULL/FRZ/GRU)={out['lesion30']['FULL']['overall']:.1f}/{out['lesion30']['FREEZE_MOTION']['overall']:.1f}/{out['lesion30']['GRU']['overall']:.1f}",
        flush=True,
    )
    (RESULTS / f"exp19_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    if seed == SEEDS[0]:
        export_4d_wave_snapshot(seed)


def plot():
    R = [json.loads((RESULTS / f"exp19_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    all_keys = CONDS + ["GRU"]
    summary = {"intact": {}, "lesion30": {}, "lesion50": {}, "paired_vs_full": {}}
    for bucket in ("intact", "lesion30", "lesion50"):
        for c in all_keys:
            ov = [r[bucket][c]["overall"] for r in R]
            po = [r[bucket][c]["post"] for r in R]
            summary[bucket][c] = {
                "overall": [float(np.mean(ov)), float(np.std(ov))],
                "post": [float(np.mean(po)), float(np.std(po))],
            }
    full_ov = [r["intact"]["FULL"]["overall"] for r in R]
    full_l30 = [r["lesion30"]["FULL"]["overall"] for r in R]
    full_l50 = [r["lesion50"]["FULL"]["overall"] for r in R]
    for c in [k for k in all_keys if k != "FULL"]:
        summary["paired_vs_full"][f"FULL_vs_{c}_intact"] = paired_stats(full_ov, [r["intact"][c]["overall"] for r in R])
        summary["paired_vs_full"][f"FULL_vs_{c}_L30"] = paired_stats(full_l30, [r["lesion30"][c]["overall"] for r in R])
        summary["paired_vs_full"][f"FULL_vs_{c}_L50"] = paired_stats(full_l50, [r["lesion50"][c]["overall"] for r in R])

    (RESULTS / "exp19_v3_causal_ablation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.30)

    # (0, 0) 5-condition ablation bars (overall intact)
    ax = fig.add_subplot(gs[0, 0])
    ms = [summary["intact"][c]["overall"][0] for c in CONDS]
    ss = [summary["intact"][c]["overall"][1] for c in CONDS]
    bs = ax.bar([CSHORT[c] for c in CONDS], ms, yerr=ss, capsize=3,
                color=[CCOLS[c] for c in CONDS], edgecolor="k", alpha=0.9)
    ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + ss[i] + 0.8, f"{ms[i]:.1f}%",
                  ha="center", fontsize=8, fontweight="bold") for i, b in enumerate(bs)]
    adjust_text(ts, ax=ax)
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_ylim(20, max(np.array(ms) + np.array(ss)) * 1.18)
    ax.set_title("5-condition causal ablation (* = same ckpt)")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (0, 1) Delta accuracy vs Full TNN v3
    ax = fig.add_subplot(gs[0, 1])
    abls = CONDS[1:]
    diffs = [-summary["paired_vs_full"][f"FULL_vs_{c}_intact"]["mean_diff"] for c in abls]
    dstds = [summary["paired_vs_full"][f"FULL_vs_{c}_intact"]["std_diff"] for c in abls]
    bs = ax.bar([CSHORT[c] for c in abls], diffs, yerr=dstds, capsize=3,
                color=[CCOLS[c] for c in abls], edgecolor="k", alpha=0.9)
    ax.axhline(0.0, color="k", lw=1.0)
    ax.set_ylabel("Accuracy delta vs Full TNN v3 (pt)")
    ax.set_title("Paired ablation impact (mean +/- sd across 5 seeds)")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (0, 2) Same-checkpoint per-seed drop: FULL vs FREEZE vs SCRAMBLE
    ax = fig.add_subplot(gs[0, 2])
    sx = np.arange(len(SEEDS))
    for c in ("FULL", "FREEZE_MOTION", "SCRAMBLE_DELAY"):
        ax.plot(sx, [r["intact"][c]["overall"] for r in R], "o-", color=CCOLS[c], lw=2, ms=7, label=CLABELS[c])
    ax.set_xticks(sx)
    ax.set_xticklabels([f"s{s}" for s in SEEDS])
    ax.set_ylabel("Overall accuracy (%)")
    ax.set_title("Same-checkpoint causal tests across 5 seeds")
    ax.legend(fontsize=7.8)
    ax.grid(ls="--", alpha=0.35)

    # (1, 0) Lesion degradation bars (0%, 30%, 50%)
    ax = fig.add_subplot(gs[1, 0])
    x = np.arange(3)
    w = 0.20
    lconds = ["FULL", "FREEZE_MOTION", "SCRAMBLE_DELAY", "GRU"]
    for j, c in enumerate(lconds):
        vals = [summary[b][c]["overall"][0] for b in ("intact", "lesion30", "lesion50")]
        errs = [summary[b][c]["overall"][1] for b in ("intact", "lesion30", "lesion50")]
        ax.bar(x + (j - 1.5) * w, vals, w, yerr=errs, capsize=2, color=CCOLS[c], edgecolor="k", alpha=0.9, label=CLABELS[c])
    ax.set_xticks(x)
    ax.set_xticklabels(["0% loss", "30% lesion", "50% lesion"])
    ax.set_ylabel("Stream accuracy (%)")
    ax.set_title("Mid-inference element destruction (zero retraining)")
    ax.legend(fontsize=7.3, loc="lower left")
    ax.grid(axis="y", ls="--", alpha=0.35)

    # (1, 1) Per-step curve under 30% lesion (strike at t=2)
    ax = fig.add_subplot(gs[1, 1])
    for c in ("FULL", "FREEZE_MOTION", "NO_DELAY", "GRU"):
        arr = np.array([r["lesion30"][c]["per_step"] for r in R])
        ax.errorbar(np.arange(T), arr.mean(0), yerr=arr.std(0), fmt="o-", color=CCOLS[c], lw=1.8, ms=3.5,
                    capsize=2, label=CLABELS[c])
    ax.axvline(2, color="#C0392B", ls=":", lw=1.2, label="Lesion strike (t=2)")
    ax.axvline(SHIFT, color="k", ls="--", lw=1.0)
    ax.set_xlabel("Token step t")
    ax.set_ylabel("Per-step accuracy (%)")
    ax.set_title("30% element destruction recovery trajectory")
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(ls="--", alpha=0.35)

    # (1, 2) Per-step curve under 50% lesion (strike at t=2)
    ax = fig.add_subplot(gs[1, 2])
    for c in ("FULL", "FREEZE_MOTION", "NO_DELAY", "GRU"):
        arr = np.array([r["lesion50"][c]["per_step"] for r in R])
        ax.errorbar(np.arange(T), arr.mean(0), yerr=arr.std(0), fmt="o-", color=CCOLS[c], lw=1.8, ms=3.5,
                    capsize=2, label=CLABELS[c])
    ax.axvline(2, color="#C0392B", ls=":", lw=1.2, label="Lesion strike (t=2)")
    ax.axvline(SHIFT, color="k", ls="--", lw=1.0)
    ax.set_xlabel("Token step t")
    ax.set_ylabel("Per-step accuracy (%)")
    ax.set_title("50% element destruction recovery trajectory")
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(ls="--", alpha=0.35)

    fig.suptitle("Exp 19: TNN v3 causal ablation, same-checkpoint freeze/scramble, and lesion resilience (5 seeds)",
                 fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp19_tnn_v3_ablation_freeze.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    for c in all_keys:
        print(
            f"{CLABELS[c]:<28s} intact={summary['intact'][c]['overall'][0]:.2f}+/-{summary['intact'][c]['overall'][1]:.2f} "
            f"L30={summary['lesion30'][c]['overall'][0]:.2f} L50={summary['lesion50'][c]['overall'][0]:.2f}"
        )
    for k, st in summary["paired_vs_full"].items():
        if k.endswith("_intact"):
            print(f"Paired {k}: diff={st['mean_diff']:+.2f} t={st['t_stat']:.2f} p={st['p_val']:.4f} wins={st['wins_a_gt_b']}/5")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run_seed(a.seed)
