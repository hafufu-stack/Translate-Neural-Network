"""
Exp 23 (TNN-IV): exo-liquid hybrids (GRU skeleton + myelinated TNN-IV) vs single models and a dual-GRU control.

Suites (all with a seed-0 learning-rate sweep, then 10 seeds):
  s1  composite rule+lag stream, ~8.0K params: intact, shock, long lag, 30% / 50% destruction, reconfig ON/OFF,
      Rev9 wake profile, analytical MACs, idle-GPU latency (first seed)
  s2  real digits stream, ~8.0K params: standard, stretched, 30% destruction
  s3  composite stream, ~24K params (scaling check)

Usage:
  python experiments/exp23_exo_liquid_hybrids.py --run     (resumable)
  python experiments/exp23_exo_liquid_hybrids.py --plot
"""
import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch
from adjustText import adjust_text

from src.tnn_v4 import (CUDAGraphV4Wrapper, SEEDS_10, count_params, free_cuda, gru_macs, hybrid_macs, set_seed,
                        sweep_lr, time_ms, tnn_model_macs, train_model)
from src.tnn_v4.benchmarks_v4 import get_digits_stream_loaders, get_symbol_stream_loaders
from src.tnn_v4.factory_v4 import build_gru, build_hybrid, build_tnn, sub_share
from src.tnn_v4.harness_v4 import (digits_loss, final_acc, per_step_acc, stats_block, stream_loss, symbol_metrics,
                                   symbol_val_score)
from src.tnn_v4.stats_v4 import describe_10seed, paired_test_10seed

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
DEV = torch.device("cuda")
EPOCHS = 32
LAGS = (2, 5, 8)
MODELS = ["Pure_Static_GRU", "Pure_Static_GRU_Dropout", "Dual_Gated_GRU_Control", "Pure_TNN_IV",
          "Hybrid_TX_Always", "Hybrid_Rev9_Surprise"]
SHORT = {"Pure_Static_GRU": "GRU", "Pure_Static_GRU_Dropout": "GRU-DO", "Dual_Gated_GRU_Control": "Dual-GRU",
         "Pure_TNN_IV": "TNN-IV", "Hybrid_TX_Always": "TX", "Hybrid_Rev9_Surprise": "Rev9"}
COLS = {"GRU": "#7F8C8D", "GRU-DO": "#95A5A6", "Dual-GRU": "#2980B9", "TNN-IV": "#8E44AD", "TX": "#27AE60", "Rev9": "#C0392B"}
HAS_TNN = {"Pure_TNN_IV", "Hybrid_TX_Always", "Hybrid_Rev9_Surprise"}
P = lambda a, b: (a, b)
PAIRS = [("Hybrid_Rev9_Surprise", "Pure_Static_GRU"), ("Hybrid_Rev9_Surprise", "Pure_Static_GRU_Dropout"),
         ("Hybrid_Rev9_Surprise", "Dual_Gated_GRU_Control"), ("Hybrid_Rev9_Surprise", "Pure_TNN_IV"),
         ("Hybrid_Rev9_Surprise", "Hybrid_TX_Always"), ("Hybrid_TX_Always", "Dual_Gated_GRU_Control"),
         ("Hybrid_TX_Always", "Pure_Static_GRU"), ("Pure_TNN_IV", "Pure_Static_GRU"),
         ("Pure_Static_GRU_Dropout", "Pure_Static_GRU")]
BEST = json.loads((RESULTS / "exp21_geometry_delay_disentangle.json").read_text(encoding="utf-8"))["best_tnn_v4_mode"] \
    if (RESULTS / "exp21_geometry_delay_disentangle.json").exists() else "C6_DynamicPos_MyelinatedDelay"
SUITES = {
    "s1": dict(kind="stream", target=8000, d_in=16, d_out=4, T=18),
    "s2": dict(kind="digits", target=8000, d_in=12, d_out=10, T=20),
    "s3": dict(kind="stream", target=24000, d_in=16, d_out=4, T=18),
}
_LD = {}


def loaders(suite):
    k = SUITES[suite]["kind"]
    if k not in _LD:
        _LD[k] = get_symbol_stream_loaders(True, lags=LAGS) if k == "stream" else get_digits_stream_loaders()
    return _LD[k]


def build_tnn_tier(d_in, d_out, target):
    if target <= 12000:
        return build_tnn(BEST, d_in, d_out, target)
    for dh in (28, 30, 32, 34, 36, 40):
        try:
            return build_tnn(BEST, d_in, d_out, target, N=20, dh=dh)
        except AssertionError:
            continue
    raise RuntimeError("cannot match 24K TNN-IV")


def build(model_name, suite):
    s = SUITES[suite]
    d_in, d_out, tgt, T = s["d_in"], s["d_out"], s["target"], s["T"]
    per_step = s["kind"] == "stream"
    if model_name == "Pure_Static_GRU":
        m = build_gru(d_in, d_out, tgt)
    elif model_name == "Pure_Static_GRU_Dropout":
        m = build_gru(d_in, d_out, tgt, dropout=0.3)
    elif model_name == "Dual_Gated_GRU_Control":
        m = build_hybrid("dual", d_in, d_out, tgt)
    elif model_name == "Pure_TNN_IV":
        m = build_tnn_tier(d_in, d_out, tgt)
    elif model_name == "Hybrid_TX_Always":
        m = build_hybrid("tx", d_in, d_out, tgt, cond=BEST)
    else:
        m = build_hybrid("rev9", d_in, d_out, tgt, cond=BEST)
    return m.to(DEV)


def analytic_macs(model, model_name, suite, wake=None):
    s = SUITES[suite]
    T, per = s["T"], s["kind"] == "stream"
    if model_name.startswith("Pure_Static_GRU"):
        return gru_macs(s["d_in"], model.H, s["d_out"], T, per_step_readout=per)
    if model_name == "Pure_TNN_IV":
        return tnn_model_macs(model, T, per_step_readout=per)
    return hybrid_macs(model, T, wake_rate=wake, per_step_readout=per)


def fit(model_name, suite, seed, lr):
    ld = loaders(suite)
    set_seed(seed)
    model = build(model_name, suite)
    if SUITES[suite]["kind"] == "stream":
        best = train_model(model, ld["train"], lr, EPOCHS, lambda m, x, y: stream_loss(m, x, y),
                           lambda m: symbol_val_score(m, ld), val_every=4)
    else:
        best = train_model(model, ld["train"], lr, EPOCHS, digits_loss, lambda m: final_acc(m, ld["val"]), val_every=4)
    return model, best


def lesion_stream(model, ld, frac, reconfig_on):
    vals = []
    for ls in (999, 1000, 1001):
        acc, _ = per_step_acc(model, ld["test"], lesion_frac=frac, lesion_step=4, lesion_seed=ls, reconfig_on=reconfig_on)
        vals.append(float(acc[5:].mean()))
    return float(np.mean(vals))


def lesion_digits(model, ld, frac, reconfig_on):
    return float(np.mean([final_acc(model, ld["test_standard"], lesion_frac=frac, lesion_step=4, lesion_seed=ls,
                                    reconfig_on=reconfig_on) for ls in (999, 1000, 1001)]))


@torch.no_grad()
def wake_profile(model, ld, key="test"):
    model.eval()
    ws = []
    for xb, _ in ld[key]:
        model(xb, return_sequence=True)
        ws.append(model.last_wake.cpu())
    return torch.stack(ws).mean(0).tolist()


def measure_latency(model, model_name, suite):
    s = SUITES[suite]
    x = torch.randn(256, s["T"], s["d_in"], device=DEV)
    model.eval()
    fn = (lambda z: model(z, return_sequence=True)) if s["kind"] == "stream" else (lambda z: model(z))
    e = time_ms(fn, x, 5, 20)
    g = None
    if model_name != "Hybrid_Rev9_Surprise":
        kw = dict(return_sequence=True) if s["kind"] == "stream" else {}
        gw = CUDAGraphV4Wrapper(model, x, **kw)
        g = time_ms(gw, x, 8, 40)
    return e, g


def eval_record(model, model_name, suite, seed, first):
    ld = loaders(suite)
    rec = dict(seed=seed)
    s = SUITES[suite]
    if s["kind"] == "stream":
        r = symbol_metrics(model, ld, "test", "test_lags")
        rec.update({k: v for k, v in r.items() if k != "per_step"})
        rec["per_step"] = r["per_step"]
        for frac in (0.3, 0.5):
            rec[f"les{int(frac * 100)}_on"] = lesion_stream(model, ld, frac, True)
            if model_name in HAS_TNN:
                rec[f"les{int(frac * 100)}_off"] = lesion_stream(model, ld, frac, False)
    else:
        rec["acc_standard"] = final_acc(model, ld["test_standard"])
        rec["acc_stretched"] = final_acc(model, ld["test_stretched"])
        rec["les30_on"] = lesion_digits(model, ld, 0.3, True)
        if model_name in HAS_TNN:
            rec["les30_off"] = lesion_digits(model, ld, 0.3, False)
    if model_name == "Hybrid_Rev9_Surprise" and s["kind"] == "stream":
        rec["wake_intact"] = wake_profile(model, ld)
        model(next(iter(ld["test"]))[0], return_sequence=True, lesion_frac=0.3, lesion_step=4)
        rec["wake_les30"] = model.last_wake.cpu().tolist()
    return rec


def run_all():
    RESULTS.mkdir(exist_ok=True)
    print("BEST_TNN_IV =", BEST, flush=True)
    for suite in ("s1", "s2", "s3"):
        for mname in MODELS:
            path = RESULTS / f"exp23_{suite}_{mname}.json"
            if path.exists():
                print(f"[skip] {path.name}", flush=True)
                continue
            t0 = time.time()

            def sweep_run(lr):
                model, best = fit(mname, suite, 0, lr)
                del model
                free_cuda()
                return best

            best_lr, sweep = sweep_lr(sweep_run)
            print(f"[Exp23 {suite} {mname}] lr*={best_lr:.0e} sweep={sweep}", flush=True)
            out = dict(suite=suite, model=mname, lr=best_lr, sweep=sweep, seeds=[])
            for i, seed in enumerate(SEEDS_10):
                model, val = fit(mname, suite, seed, best_lr)
                rec = eval_record(model, mname, suite, seed, i == 0)
                rec["val"] = val
                if i == 0:
                    out["params"] = count_params(model)
                    if mname in ("Dual_Gated_GRU_Control", "Hybrid_TX_Always", "Hybrid_Rev9_Surprise"):
                        out["sub_share"] = sub_share(model)
                    if suite == "s1":
                        out["latency_eager_ms"], out["latency_graph_ms"] = measure_latency(model, mname, suite)
                out["seeds"].append(rec)
                k = "overall" if SUITES[suite]["kind"] == "stream" else "acc_stretched"
                print(f"  seed {seed}: {k}={rec[k]:.2f} les30={rec.get('les30_on', float('nan')):.2f} val={val:.2f}", flush=True)
                del model
                free_cuda()
            # analytic MACs with measured wake rate for Rev9
            probe = build(mname, suite)
            wake = None
            if mname == "Hybrid_Rev9_Surprise" and suite != "s2":
                wake = float(np.mean([np.mean(r["wake_intact"]) for r in out["seeds"]]))
            out["wake_mean"] = wake
            out["macs"] = analytic_macs(probe, mname, suite, wake)
            del probe
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[done {suite} {mname}] {time.time() - t0:.0f}s", flush=True)


def aggregate():
    R = {(s, m): json.loads((RESULTS / f"exp23_{s}_{m}.json").read_text(encoding="utf-8"))
         for s in SUITES for m in MODELS}
    S = dict(best_tnn_v4="C6_DynamicPos_MyelinatedDelay", seeds=SEEDS_10, models=MODELS, suites={})
    for suite, cfg in SUITES.items():
        mets = (["overall", "shock", "post", "lag8", "les30_on", "les50_on"] if cfg["kind"] == "stream"
                else ["acc_standard", "acc_stretched", "les30_on"])
        per_seed = {m: {k: [r[k] for r in R[(suite, m)]["seeds"]] for k in mets} for m in MODELS}
        desc, tests = stats_block(per_seed, PAIRS, mets)
        reconf = {}
        decomp_2x2 = {}
        for m in MODELS:
            if m in HAS_TNN:
                for frac in ((30, 50) if cfg["kind"] == "stream" else (30,)):
                    sds = R[(suite, m)]["seeds"]
                    on = [r[f"les{frac}_on"] for r in sds]
                    off = [r[f"les{frac}_off"] for r in sds]
                    reconf[f"{m}__les{frac}"] = paired_test_10seed(on, off)
                    if f"les{frac}_M1_P0" in sds[0]:
                        m00 = [r[f"les{frac}_M0_P0"] for r in sds]
                        m10 = [r[f"les{frac}_M1_P0"] for r in sds]
                        m01 = [r[f"les{frac}_M0_P1"] for r in sds]
                        m11 = [r[f"les{frac}_M1_P1"] for r in sds]
                        decomp_2x2[f"{m}__les{frac}"] = dict(
                            M0_P0=describe_10seed(m00),
                            M1_P0=describe_10seed(m10),
                            M0_P1=describe_10seed(m01),
                            M1_P1=describe_10seed(m11),
                            mask_effect=paired_test_10seed(m10, m00),
                            motion_given_mask=paired_test_10seed(m11, m10),
                            motion_unmasked=paired_test_10seed(m01, m00),
                            total_on_minus_off=paired_test_10seed(m11, m00),
                        )
        S["suites"][suite] = dict(
            kind=cfg["kind"], target=cfg["target"], desc=desc, tests=tests,
            reconfig_on_vs_off=reconf, decomp_2x2=decomp_2x2,
            params={m: R[(suite, m)]["params"] for m in MODELS}, macs={m: R[(suite, m)]["macs"] for m in MODELS},
            lr={m: R[(suite, m)]["lr"] for m in MODELS}, sweep={m: R[(suite, m)]["sweep"] for m in MODELS},
            sub_share={m: R[(suite, m)].get("sub_share") for m in MODELS},
            latency_eager={m: R[(suite, m)].get("latency_eager_ms") for m in MODELS},
            latency_graph={m: R[(suite, m)].get("latency_graph_ms") for m in MODELS},
            per_seed=per_seed,
        )
    r9 = R[("s1", "Hybrid_Rev9_Surprise")]
    S["rev9_wake"] = dict(
        intact=np.mean([s["wake_intact"] for s in r9["seeds"]], 0).tolist(),
        intact_sd=np.std([s["wake_intact"] for s in r9["seeds"]], 0, ddof=1).tolist(),
        les30=np.mean([s["wake_les30"] for s in r9["seeds"]], 0).tolist(),
        mean_wake=r9["wake_mean"])
    (RESULTS / "exp23_exo_liquid_hybrids.json").write_text(json.dumps(S, indent=2), encoding="utf-8")
    return S


def plot():
    S = aggregate()
    s1, s2 = S["suites"]["s1"], S["suites"]["s2"]
    d1 = s1["desc"]
    xs = np.arange(len(MODELS))
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.45, wspace=0.34)

    ax = fig.add_subplot(gs[0, 0])
    for j, (k, lab) in enumerate([("overall", "overall"), ("shock", "shift shock")]):
        mu = [d1[m][k]["mean"] for m in MODELS]
        sd = [d1[m][k]["sd"] for m in MODELS]
        ax.bar(xs + (j - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=2, edgecolor="k",
               color=[COLS[SHORT[m]] for m in MODELS], alpha=0.9 if j == 0 else 0.55, hatch="" if j == 0 else "//")
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("8K composite stream: solid overall, hatched shock")
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 1])
    for m in MODELS:
        ys = [d1[m]["overall"]["mean"], d1[m]["les30_on"]["mean"], d1[m]["les50_on"]["mean"]]
        ax.plot([0, 30, 50], ys, "o-", color=COLS[SHORT[m]], lw=2, label=SHORT[m])
    ax.set_xlabel("Destroyed units / elements (%)")
    ax.set_ylabel("Accuracy (%)  [lesion: t=5..17]")
    ax.set_title("Zero-retraining destruction (8K)")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[0, 2])
    tm = [m for m in MODELS if m in HAS_TNN]
    c_tags = [("M0_P0", "Mask OFF / Mot OFF", "#BDC3C7", "//"),
              ("M1_P0", "Mask ON / Mot OFF", "#5DADE2", ""),
              ("M0_P1", "Mask OFF / Mot ON", "#F5B041", "//"),
              ("M1_P1", "Mask ON / Mot ON", "#27AE60", "")]
    txs = np.arange(len(tm))
    bw = 0.19
    ymax_2x2 = 50.0
    for j, (tag, lab, col, ht) in enumerate(c_tags):
        mus = [s1["decomp_2x2"][f"{m}__les30"][tag]["mean"] for m in tm]
        sds = [s1["decomp_2x2"][f"{m}__les30"][tag]["sd"] for m in tm]
        ymax_2x2 = max(ymax_2x2, max(m_ + s_ for m_, s_ in zip(mus, sds)))
        ax.bar(txs + (j - 1.5) * bw, mus, bw, yerr=sds, capsize=2, edgecolor="k",
               linewidth=0.7, color=col, hatch=ht, label=lab)
    ax.set_xticks(txs)
    ax.set_xticklabels([SHORT[m] for m in tm], fontsize=8.5)
    ax.set_ylabel("Accuracy under 30% loss (%)")
    ax.set_ylim(0.0, ymax_2x2 * 1.24)
    ax.set_title("Same checkpoint 30% loss: 2x2 mask (M) x 3D motion (P)")
    ax.legend(fontsize=6.8, ncol=2, loc="upper right")
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 0])
    wk = S["rev9_wake"]
    t = np.arange(len(wk["intact"]))
    ax.plot(t, wk["intact"], "o-", color="#C0392B", lw=2, label="intact")
    ax.fill_between(t, np.array(wk["intact"]) - np.array(wk["intact_sd"]), np.array(wk["intact"]) + np.array(wk["intact_sd"]),
                    color="#C0392B", alpha=0.2)
    ax.plot(t, wk["les30"], "s--", color="#34495E", lw=1.8, label="30% destroyed at t=4")
    ax.axvline(9, color="k", ls="--", lw=1)
    ax.set_xlabel("Token t (rule and lag switch at t=9)")
    ax.set_ylabel("Fraction of TNN-IV awake")
    ax.set_title("Rev9 metabolic wake profile")
    ax.legend(fontsize=8)
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 1])
    pts = []
    ys_les = []
    for m in MODELS:
        xx = s1["macs"][m] / 1e3
        yy = d1[m]["les30_on"]["mean"]
        ys_les.append(yy)
        ax.scatter(xx, yy, s=120, color=COLS[SHORT[m]], edgecolors="k", zorder=3)
        pts.append(ax.text(xx, yy, f"{SHORT[m]}\n{(s1['latency_eager'][m] or 0):.0f} ms", fontsize=8))
    ax.set_xscale("log")
    ax.set_xlim(82.0, 3400.0)
    ax.set_ylim(min(ys_les) - 3.5, max(ys_les) + 4.8)
    adjust_text(pts, ax=ax, arrowprops=dict(arrowstyle="-", color="gray", lw=0.6),
                expand=(1.45, 1.55), force_text=(0.9, 1.1))
    ax.set_xlabel("Executed MACs / sample (K, log); label = eager ms/batch")
    ax.set_ylabel("Accuracy under 30% destruction (%)")
    ax.set_title("Efficiency vs robustness (8K)")
    ax.grid(ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 2])
    d2 = s2["desc"]
    for j, k in enumerate(["acc_standard", "acc_stretched", "les30_on"]):
        ax.bar(xs + (j - 1) * 0.27, [d2[m][k]["mean"] for m in MODELS], 0.27, yerr=[d2[m][k]["sd"] for m in MODELS],
               capsize=2, edgecolor="k", color=["#2980B9", "#E67E22", "#7F8C8D"][j], label=k)
    ax.set_xticks(xs)
    ax.set_xticklabels([SHORT[m] for m in MODELS], fontsize=8)
    ax.set_ylabel("Digit accuracy (%)")
    ax.set_ylim(0.0, 108.0)
    ax.set_title("Real digits stream (8K)")
    ax.legend(fontsize=7.5, ncol=3, loc="upper center")
    ax.grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("Exp 23: exo-liquid hybrids, dual-GRU control and dropout-trained GRU (10 seeds)", fontsize=13, fontweight="bold")
    fig.savefig(FIGS / "exp23_tnn_v4_exo_liquid_hybrids.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    for suite in ("s1", "s2", "s3"):
        d = S["suites"][suite]["desc"]
        k = "overall" if SUITES[suite]["kind"] == "stream" else "acc_stretched"
        for m in MODELS:
            print(f"{suite} {m:26s} params={S['suites'][suite]['params'][m]} {k}={d[m][k]['mean']:.2f}+/-{d[m][k]['sd']:.2f} "
                  f"les30={d[m]['les30_on']['mean']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.run:
        run_all()
    if a.plot:
        plot()
