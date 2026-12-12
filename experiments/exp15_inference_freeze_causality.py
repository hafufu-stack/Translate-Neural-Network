"""
Exp 15: same-checkpoint inference-time geometry freeze (ON vs OFF) vs trained-static-coordinates.
Usage:  python experiments/exp15_inference_freeze_causality.py --seed 42     (one process per seed)
        python experiments/exp15_inference_freeze_causality.py --plot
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

from src.tnn import FastTensorDataLoader, generate_rule_shift_episodes, get_routing_dataloaders
from src.tnn_v2 import ContinuumTNNModel
from src.tnn_v2.train_utils import set_seed, train_generic, cls_loss_tnn, accuracy

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
SEEDS = [42, 137, 2026]
DEV = torch.device("cuda")
TS, SHIFT = 12, 6
CONDS = ["ON", "OFF", "STATIC"]
CNAME = {"ON": "Inference-Dynamic (ON)", "OFF": "Inference-Frozen (OFF, same ckpt)", "STATIC": "Trained-Static-Coords"}


def mk_routing(static):
    return ContinuumTNNModel(36, 8, n_elements=32, d_h=24, rank_ctrl=4, n_steps=8, rho=0.5, static_geometry=static)


def mk_stream(static):
    return ContinuumTNNModel(16, 4, n_elements=32, d_h=24, rank_ctrl=4, n_steps=TS, K_microsteps=4, rho=0.5,
                             static_geometry=static)


@torch.no_grad()
def routing_step_acc(model, loader, freeze, lesion=0.0, seed=0, n_masks=3):
    model.eval()
    accs, vols = [], []
    masks = [0] if lesion == 0.0 else list(range(n_masks))
    for k in masks:
        ok = torch.zeros(8, device=DEV)
        tot = 0
        vs = []
        for xb, yb in loader:
            out, dg = model(xb, tau_morph=0.5, freeze_geometry=freeze, lesion_frac=lesion, lesion_step=1,
                            lesion_seed=seed + 11 * (k + 1), return_Sequence=True, return_diagnostics=True)
            ok += (out.argmax(-1) == yb.unsqueeze(1)).float().sum(0)
            tot += yb.size(0)
            r = dg["final_r"]
            vol = r[..., 0] * r[..., 1] * r[..., 2]
            n_core = model.N // 4
            vol = vol[:, n_core:]
            if dg["alive_mask"] is not None:
                am = dg["alive_mask"][:, n_core:]
                vs.append(float((vol * am).sum() / am.sum()))
            else:
                vs.append(float(vol.mean()))
        accs.append((ok / tot * 100).cpu().numpy())
        vols.append(float(np.mean(vs)))
    return np.mean(accs, axis=0), float(np.mean(vols))


@torch.no_grad()
def stream_step_acc(model, loader, freeze, lesion=0.0, seed=0, n_masks=3):
    model.eval()
    masks = [0] if lesion == 0.0 else list(range(n_masks))
    res = []
    for k in masks:
        ok = torch.zeros(TS, device=DEV)
        tot = 0
        for xb, yb in loader:
            out = model(xb, tau_morph=0.5, freeze_geometry=freeze, lesion_frac=lesion, lesion_step=2,
                        lesion_seed=seed + 11 * (k + 1), return_Sequence=True)
            ok += (out.argmax(-1) == yb).float().sum(0)
            tot += yb.size(0)
        res.append((ok / tot * 100).cpu().numpy())
    return np.mean(res, axis=0)


def run_seed(seed):
    ld = get_routing_dataloaders(12288, 2048, 2048, batch_size=512, seed=42)
    Xs, Ys = generate_rule_shift_episodes(2048, seq_len=TS, shift_step=SHIFT, seed=200, apply_shift=False)
    Xh, Yh = generate_rule_shift_episodes(2048, seq_len=TS, shift_step=SHIFT, seed=201, apply_shift=True)
    Xv, Yv = generate_rule_shift_episodes(512, seq_len=TS, shift_step=SHIFT, seed=203, apply_shift=True)
    Xt, Yt = generate_rule_shift_episodes(1024, seq_len=TS, shift_step=SHIFT, seed=202, apply_shift=True)
    s_tr = FastTensorDataLoader(torch.cat([Xs, Xh]), torch.cat([Ys, Yh]), batch_size=256, shuffle=True)
    s_va = FastTensorDataLoader(Xv, Yv, batch_size=256)
    s_te = FastTensorDataLoader(Xt, Yt, batch_size=256)

    models = {}
    for key, static in [("dyn", False), ("static", True)]:
        set_seed(seed)
        m = mk_routing(static).to(DEV)
        train_generic(m, ld["train"], DEV, 42, 4.2e-3, cls_loss_tnn(0.10),
                      lambda mm: accuracy(mm, ld["val"], True), val_every=6)
        models[("route", key)] = m
        print(f"[seed {seed}] routing {key} trained: test={accuracy(m, ld['test'], True)*100:.2f}%", flush=True)

    def stream_loss(m, xb, yb, tau):
        o, aux = m(xb, tau_morph=tau, return_Sequence=True, return_aux_loss=True)
        return F.cross_entropy(o.reshape(-1, 4), yb.reshape(-1)) + 0.05 * aux

    def stream_val(m):
        m.eval()
        with torch.no_grad():
            ok = tot = 0
            for xb, yb in s_va:
                o = m(xb, tau_morph=0.5, return_Sequence=True)
                ok += int((o[:, SHIFT:].argmax(-1) == yb[:, SHIFT:]).sum().item())
                tot += yb[:, SHIFT:].numel()
        return ok / tot

    for key, static in [("dyn", False), ("static", True)]:
        set_seed(seed + 7)
        m = mk_stream(static).to(DEV)
        train_generic(m, s_tr, DEV, 34, 4.2e-3, stream_loss, stream_val, val_every=6)
        models[("stream", key)] = m
        print(f"[seed {seed}] stream {key} trained", flush=True)

    out = dict(seed=seed, routing={}, stream={}, lesion={}, volume={})
    rd, rs = models[("route", "dyn")], models[("route", "static")]
    cond_model = {"ON": (rd, False), "OFF": (rd, True), "STATIC": (rs, True)}
    for c, (m, fr) in cond_model.items():
        acc, vol0 = routing_step_acc(m, ld["test"], fr)
        out["routing"][c] = float(acc[-1])
        out["volume"][f"{c}_0"] = vol0
        for lf in (0.3, 0.5):
            a, v = routing_step_acc(m, ld["test"], fr, lesion=lf, seed=seed)
            out["lesion"][f"{c}_{int(lf*100)}"] = a.tolist()
            out["volume"][f"{c}_{int(lf*100)}"] = v
        out["lesion"][f"{c}_0"] = acc.tolist()
    sd, ss = models[("stream", "dyn")], models[("stream", "static")]
    stream_cond = {"ON": (sd, False), "OFF": (sd, True), "STATIC": (ss, True)}
    for c, (m, fr) in stream_cond.items():
        a = stream_step_acc(m, s_te, fr)
        out["stream"][c] = dict(per_step=a.tolist(), post=float(a[7:].mean()), pre=float(a[2:6].mean()))
        a3 = stream_step_acc(m, s_te, fr, lesion=0.3, seed=seed)
        out["stream"][c]["lesion30_post"] = float(a3[7:].mean())
    print(json.dumps({k: out[k] for k in ("routing", "volume")}), flush=True)
    for c in CONDS:
        print(c, "stream post", out["stream"][c]["post"], "lesion30 post", out["stream"][c]["lesion30_post"], flush=True)
    if seed == SEEDS[0]:
        rd.eval()
        xb, yb = next(iter(ld["test"]))
        with torch.no_grad():
            _, d0 = rd(xb[:8], tau_morph=0.5, return_Sequence=True, return_diagnostics=True)
            _, d1 = rd(xb[:8], tau_morph=0.5, lesion_frac=0.3, lesion_step=1, lesion_seed=seed + 11,
                       return_Sequence=True, return_diagnostics=True)
        np.savez(RESULTS / "exp15_v2_3d_snapshots.npz",
                 mass=d0["mass"].cpu().numpy(),
                 intact_pos=d0["pos_traj"][0].cpu().numpy(), intact_rad=d0["rad_traj"][0].cpu().numpy(),
                 intact_adj=d0["final_adj"][0].cpu().numpy(),
                 lesion_pos=d1["pos_traj"][0].cpu().numpy(), lesion_rad=d1["rad_traj"][0].cpu().numpy(),
                 lesion_adj=d1["final_adj"][0].cpu().numpy(), lesion_alive=d1["alive_mask"][0].cpu().numpy())
    (RESULTS / f"exp15_seed{seed}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


def plot():
    R = [json.loads((RESULTS / f"exp15_seed{s}.json").read_text(encoding="utf-8")) for s in SEEDS]
    (RESULTS / "exp15_inference_freeze_causality.json").write_text(json.dumps(R, indent=2), encoding="utf-8")
    col = {"ON": "#C0392B", "OFF": "#2980B9", "STATIC": "#7F8C8D"}
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.32)
    short = {"ON": "Inference\nDynamic (ON)", "OFF": "Inference\nFrozen (OFF)", "STATIC": "Trained\nStatic coords"}

    def bars(ax, vals, title, ylabel):
        m = [np.mean(v) for v in vals]
        s = [np.std(v) for v in vals]
        bs = ax.bar([short[c] for c in CONDS], m, yerr=s, capsize=3, color=[col[c] for c in CONDS], edgecolor="k", alpha=0.9)
        ts = [ax.text(b.get_x() + b.get_width() / 2, b.get_height() + s[i] + 0.8, f"{b.get_height():.1f}%", ha="center",
                      fontsize=8, fontweight="bold") for i, b in enumerate(bs)]
        adjust_text(ts, ax=ax)
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        ax.set_ylim(0, max(np.array(m) + np.array(s)) * 1.22)
        ax.grid(axis="y", ls="--", alpha=0.35)

    bars(fig.add_subplot(gs[0, 0]), [[r["routing"][c] for r in R] for c in CONDS], "Routing accuracy (same dynamic checkpoint ON/OFF)", "Test accuracy (%)")
    bars(fig.add_subplot(gs[0, 1]), [[r["stream"][c]["post"] for r in R] for c in CONDS], "Post-shift stream accuracy (t=7-11)", "Accuracy (%)")
    bars(fig.add_subplot(gs[0, 2]), [[r["stream"][c]["lesion30_post"] for r in R] for c in CONDS], "Stream + 30% lesion (post-shift)", "Accuracy (%)")

    for j, lf in enumerate((30, 50)):
        ax = fig.add_subplot(gs[1, j])
        for c in CONDS:
            arr = np.array([r["lesion"][f"{c}_{lf}"] for r in R])
            ax.errorbar(np.arange(8), arr.mean(0), yerr=arr.std(0), fmt="o-", color=col[c], lw=2, ms=4, capsize=2, label=CNAME[c])
        ref = np.array([r["lesion"]["ON_0"] for r in R]).mean(0)
        ax.plot(np.arange(8), ref, "k:", lw=1.5, label="Intact (ON)")
        ax.axvline(1, color="#C0392B", ls=":", lw=1)
        ax.set_xlabel("Thinking step t (lesion strikes at t=1, no retraining)")
        ax.set_ylabel("Accuracy (%)")
        ax.set_title(f"{lf}% element destruction: step-by-step recovery")
        ax.legend(fontsize=7.2, loc="lower right")
        ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(3)
    w = 0.26
    for j, c in enumerate(CONDS):
        vals = [[r["volume"][f"{c}_{lf}"] for r in R] for lf in (0, 30, 50)]
        ax.bar(x + (j - 1) * w, [np.mean(v) for v in vals], w, yerr=[np.std(v) for v in vals], capsize=2,
               color=col[c], edgecolor="k", alpha=0.9, label=CNAME[c])
    ax.set_xticks(x)
    ax.set_xticklabels(["0% loss", "30% loss", "50% loss"])
    ax.set_ylabel("Surviving non-core mean 3D cell volume")
    ax.set_title("Surviving non-core 3D cell volume (live vs frozen)")
    ax.set_ylim(0, 13.5)
    ax.legend(fontsize=7.2, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)
    fig.suptitle("Exp 15: inference-time geometry ON vs OFF on the same checkpoint vs trained-static coordinates", fontsize=14, fontweight="bold")
    fig.savefig(FIGS / "exp15_tnn_v2_causal_freeze.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    for c in CONDS:
        print(c, "routing", np.mean([r["routing"][c] for r in R]), "stream post", np.mean([r["stream"][c]["post"] for r in R]),
              "L30 final", np.mean([r["lesion"][f"{c}_30"][-1] for r in R]), "L50 final", np.mean([r["lesion"][f"{c}_50"][-1] for r in R]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int)
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.plot:
        plot()
    else:
        run_seed(a.seed)
