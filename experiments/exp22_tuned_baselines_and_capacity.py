"""
Exp 22 (TNN-IV): tuned / iso-MAC baselines vs the best TNN-IV configuration, 10 seeds, ~8.0K parameters.

  22A  fixed-label-space key->value associative memory, M in {16, 32, 64, 128, 256} (d_in=24, d_out=8)
  22B  real handwritten digits temporal stream (standard and stretched) + idle-GPU latency

Usage:
  python experiments/exp22_tuned_baselines_and_capacity.py --run      (resumable)
  python experiments/exp22_tuned_baselines_and_capacity.py --plot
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

from src.tnn_v4 import (CUDAGraphV4Wrapper, SEEDS_10, count_params, free_cuda, gru_macs, mlp_macs, set_seed, sweep_lr,
                        time_ms, tnn_model_macs, train_model, transformer_macs)
from src.tnn_v4.benchmarks_v4 import get_assoc_kv_loaders, get_digits_stream_loaders
from src.tnn_v4.factory_v4 import build_gru, build_looped_gru, build_looped_tf, build_resmlp, build_tnn
from src.tnn_v4.harness_v4 import (digits_loss, final_acc, kv_loss, kv_metrics, kv_val_score, stats_block)

torch.set_float32_matmul_precision("high")
RESULTS = PROJECT_ROOT / "results"
FIGS = PROJECT_ROOT / "figures"
DEV = torch.device("cuda")
MS = [16, 32, 64, 128, 256]
EPOCHS_KV = 36
EPOCHS_DG = 32
MODELS = ["B1_Tuned_ResMLP", "B2_Tuned_Static_GRU", "B3_Looped_GRU_IsoMAC", "B4_Looped_Transformer", "B5_Best_TNN_IV"]
SH = {m: m.split("_")[0] for m in MODELS}
COLS = {"B1": "#7F8C8D", "B2": "#2980B9", "B3": "#27AE60", "B4": "#E67E22", "B5": "#C0392B"}
PAIRS = [("B5_Best_TNN_IV", m) for m in MODELS[:4]]
BEST = json.loads((RESULTS / "exp21_geometry_delay_disentangle.json").read_text(encoding="utf-8"))["best_tnn_v4_mode"] \
    if (RESULTS / "exp21_geometry_delay_disentangle.json").exists() else "C6_DynamicPos_MyelinatedDelay"

_LOOPS = {}


def iso_loops(d_in, d_out, T, tnn_macs, target=8000):
    """Choose the GRU loop count whose executed MACs are closest to the TNN-IV MACs."""
    key = (d_in, d_out, T)
    if key in _LOOPS:
        return _LOOPS[key]
    best = None
    for k in (2, 4, 6, 8, 10, 12):
        m = build_looped_gru(d_in, d_out, target, k)
        macs = gru_macs(d_in, m.H, d_out, T, loops=k)
        err = abs(macs - tnn_macs)
        if best is None or err < best[0]:
            best = (err, k)
    _LOOPS[key] = best[1]
    return best[1]


def build(model_name, task):
    if task == "kv":
        d_in, d_out, T = 24, 8, 6
        seq = None
    else:
        d_in, d_out, T = 12, 10, 20
        seq = 20
    tnn = build_tnn(BEST, d_in, d_out, 8000)
    tnn_macs = tnn_model_macs(tnn, T)
    if model_name == "B1_Tuned_ResMLP":
        m = build_resmlp(d_in, d_out, 8000, seq_len=seq)
        macs = mlp_macs(m)
    elif model_name == "B2_Tuned_Static_GRU":
        m = build_gru(d_in, d_out, 8000)
        macs = gru_macs(d_in, m.H, d_out, T)
    elif model_name == "B3_Looped_GRU_IsoMAC":
        k = iso_loops(d_in, d_out, T, tnn_macs)
        m = build_looped_gru(d_in, d_out, 8000, k)
        macs = gru_macs(d_in, m.H, d_out, T, loops=k)
    elif model_name == "B4_Looped_Transformer":
        m = build_looped_tf(d_in, d_out, 8000, 5)
        macs = transformer_macs(m, tokens=(6 if task == "kv" else 20))
    else:
        m, macs = tnn, tnn_macs
    return m.to(DEV), float(macs)


_KV0 = {}


def fit_kv(model_name, M, seed, lr):
    ld = get_assoc_kv_loaders(M, seed)
    set_seed(seed)
    model, macs = build(model_name, "kv")
    train_model(model, ld["train"], lr, EPOCHS_KV, kv_loss, lambda m: kv_val_score(m, ld), val_every=4)
    return model, macs, ld


def fit_dg(model_name, ld, seed, lr):
    set_seed(seed)
    model, macs = build(model_name, "dg")
    best = train_model(model, ld["train"], lr, EPOCHS_DG, digits_loss, lambda m: final_acc(m, ld["val"]), val_every=4)
    return model, macs, best


def run_all():
    RESULTS.mkdir(exist_ok=True)
    print("BEST_TNN_IV =", BEST, flush=True)
    ld_dg = get_digits_stream_loaders()
    for mname in MODELS:
        # ---- 22A
        path = RESULTS / f"exp22_kv_{mname}.json"
        if not path.exists():
            t0 = time.time()

            def sweep_run(lr):
                model, macs, ld = fit_kv(mname, 64, 0, lr)
                v = kv_val_score(model, ld)
                del model
                free_cuda()
                return v

            best_lr, sweep = sweep_lr(sweep_run)
            print(f"[22A {mname}] lr*={best_lr:.0e} sweep={sweep}", flush=True)
            out = dict(model=mname, lr=best_lr, sweep=sweep, per_M={})
            for M in MS:
                recs = []
                for seed in SEEDS_10:
                    model, macs, ld = fit_kv(mname, M, seed, best_lr)
                    n = count_params(model)
                    r = kv_metrics(model, ld, n, macs)
                    r["seed"] = seed
                    recs.append(r)
                    del model
                    free_cuda()
                out["per_M"][str(M)] = dict(seeds=recs, params=n, macs=macs)
                print(f"  M={M}: acc={np.mean([r['retrieval_acc'] for r in recs]):.2f} "
                      f"bits/param={np.mean([r['bits_per_param'] for r in recs]):.4f}", flush=True)
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[done 22A {mname}] {time.time() - t0:.0f}s", flush=True)
        # ---- 22B
        path = RESULTS / f"exp22_dg_{mname}.json"
        if not path.exists():
            t0 = time.time()

            def sweep_run_dg(lr):
                model, macs, best = fit_dg(mname, ld_dg, 0, lr)
                del model
                free_cuda()
                return best

            best_lr, sweep = sweep_lr(sweep_run_dg)
            print(f"[22B {mname}] lr*={best_lr:.0e} sweep={sweep}", flush=True)
            out = dict(model=mname, lr=best_lr, sweep=sweep, seeds=[])
            for seed in SEEDS_10:
                model, macs, val = fit_dg(mname, ld_dg, seed, best_lr)
                rec = dict(seed=seed, val=val, acc_standard=final_acc(model, ld_dg["test_standard"]),
                           acc_stretched=final_acc(model, ld_dg["test_stretched"]))
                out["seeds"].append(rec)
                out["params"], out["macs"] = count_params(model), macs
                print(f"  seed {seed}: std={rec['acc_standard']:.2f} str={rec['acc_stretched']:.2f}", flush=True)
                del model
                free_cuda()
            path.write_text(json.dumps(out, indent=2), encoding="utf-8")
            print(f"[done 22B {mname}] {time.time() - t0:.0f}s", flush=True)
    latency()


def latency():
    path = RESULTS / "exp22_latency.json"
    if path.exists():
        return
    x = torch.randn(256, 20, 12, device=DEV)
    out = {}
    for mname in MODELS:
        set_seed(0)
        model, macs = build(mname, "dg")
        model.eval()
        e = time_ms(lambda z: model(z), x, 5, 20)
        try:
            gw = CUDAGraphV4Wrapper(model, x)
            g = time_ms(gw, x, 8, 40)
            diff = float((gw(x) - model(x)).abs().max())
        except Exception as ex:  # noqa
            g, diff = None, None
        out[mname] = dict(eager_ms=e, graph_ms=g, graph_diff=diff, macs=macs, params=count_params(model))
        print(f"latency {mname}: eager={e:.2f}ms graph={g} diff={diff}", flush=True)
        del model
        free_cuda()
    path.write_text(json.dumps(out, indent=2), encoding="utf-8")


def aggregate():
    kv = {m: json.loads((RESULTS / f"exp22_kv_{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    dg = {m: json.loads((RESULTS / f"exp22_dg_{m}.json").read_text(encoding="utf-8")) for m in MODELS}
    lat = json.loads((RESULTS / "exp22_latency.json").read_text(encoding="utf-8"))
    kv_metrics_list = ["retrieval_acc", "fano_mi_bits", "bits_per_param", "bits_per_1k_macs"]
    kv_desc, kv_tests = {}, {}
    for M in MS:
        per_seed = {m: {k: [r[k] for r in kv[m]["per_M"][str(M)]["seeds"]] for k in kv_metrics_list} for m in MODELS}
        d, t = stats_block(per_seed, PAIRS, kv_metrics_list)
        kv_desc[str(M)], kv_tests[str(M)] = d, t
    per_seed_dg = {m: {k: [r[k] for r in dg[m]["seeds"]] for k in ("acc_standard", "acc_stretched")} for m in MODELS}
    dg_desc, dg_tests = stats_block(per_seed_dg, PAIRS, ["acc_standard", "acc_stretched"])
    S = dict(best_tnn_v4=BEST, seeds=SEEDS_10, models=MODELS, Ms=MS,
             lr_kv={m: kv[m]["lr"] for m in MODELS}, lr_dg={m: dg[m]["lr"] for m in MODELS},
             sweep_kv={m: kv[m]["sweep"] for m in MODELS}, sweep_dg={m: dg[m]["sweep"] for m in MODELS},
             params_kv={m: kv[m]["per_M"]["64"]["params"] for m in MODELS},
             macs_kv={m: kv[m]["per_M"]["64"]["macs"] for m in MODELS},
             params_dg={m: dg[m]["params"] for m in MODELS}, macs_dg={m: dg[m]["macs"] for m in MODELS},
             latency=lat, kv_desc=kv_desc, kv_tests=kv_tests, dg_desc=dg_desc, dg_tests=dg_tests,
             per_seed_dg=per_seed_dg)
    (RESULTS / "exp22_tuned_baselines_capacity.json").write_text(json.dumps(S, indent=2), encoding="utf-8")
    return S


def plot():
    S = aggregate()
    fig = plt.figure(figsize=(19, 10.5))
    gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.34)
    x = np.arange(len(MS))

    def curve(ax, key, ylabel, log=False):
        for m in MODELS:
            mu = np.array([S["kv_desc"][str(M)][m][key]["mean"] for M in MS])
            sd = np.array([S["kv_desc"][str(M)][m][key]["sd"] for M in MS])
            ax.plot(x, mu, "o-", color=COLS[SH[m]], label=SH[m], lw=2)
            ax.fill_between(x, mu - sd, mu + sd, color=COLS[SH[m]], alpha=0.18)
        ax.set_xticks(x)
        ax.set_xticklabels(MS)
        ax.set_xlabel("Stored rules M")
        ax.set_ylabel(ylabel)
        if log:
            ax.set_yscale("log")
        ax.grid(ls="--", alpha=0.35)
        ax.legend(fontsize=8, ncol=2)

    ax = fig.add_subplot(gs[0, 0]); curve(ax, "retrieval_acc", "M-way retrieval accuracy (%)"); ax.set_title("22A: retrieval accuracy")
    ax = fig.add_subplot(gs[0, 1]); curve(ax, "bits_per_param", "stored bits / parameter"); ax.set_title("22A: bits per parameter")
    ax = fig.add_subplot(gs[0, 2]); curve(ax, "bits_per_1k_macs", "stored bits / 1K MACs", log=True); ax.set_title("22A: bits per 1K MACs")

    ax = fig.add_subplot(gs[1, 0])
    xs = np.arange(len(MODELS))
    for j, (k, lab) in enumerate([("acc_standard", "standard"), ("acc_stretched", "stretched")]):
        mu = [S["dg_desc"][m][k]["mean"] for m in MODELS]
        sd = [S["dg_desc"][m][k]["sd"] for m in MODELS]
        ax.bar(xs + (j - 0.5) * 0.38, mu, 0.38, yerr=sd, capsize=2, edgecolor="k",
               color=[COLS[SH[m]] for m in MODELS], alpha=0.9 if j == 0 else 0.55, hatch="" if j == 0 else "//")
    ax.set_xticks(xs)
    ax.set_xticklabels([SH[m] for m in MODELS])
    ax.set_ylabel("Digit accuracy (%)")
    ax.set_title("22B: real digits (solid standard, hatched stretched)")
    ax.grid(axis="y", ls="--", alpha=0.35)

    ax = fig.add_subplot(gs[1, 1])
    e = [S["latency"][m]["eager_ms"] for m in MODELS]
    g = [S["latency"][m]["graph_ms"] or np.nan for m in MODELS]
    ax.bar(xs - 0.2, e, 0.4, color="#34495E", edgecolor="k", label="eager")
    ax.bar(xs + 0.2, g, 0.4, color="#16A085", edgecolor="k", label="CUDA Graph")
    ax.set_yscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{SH[m]}\n{S['macs_dg'][m] / 1e3:.0f}K MACs" for m in MODELS], fontsize=8)
    ax.set_ylabel("Idle-GPU latency (ms / batch 256)")
    ax.set_title("22B: latency and executed MACs")
    ax.legend(fontsize=8)
    ax.grid(axis="y", which="both", ls="--", alpha=0.3)

    ax = fig.add_subplot(gs[1, 2])
    rows = []
    for key, lab, tests in [("retrieval_acc", "kv M=256 acc", S["kv_tests"]["256"]),
                            ("acc_stretched", "digits stretched", S["dg_tests"]),
                            ("acc_standard", "digits standard", S["dg_tests"])]:
        for a, b in PAIRS:
            rows.append((f"{lab}: B5-{SH[b]}", tests[key][f"{a}__vs__{b}"]))
    ys = np.arange(len(rows))[::-1]
    texts = []
    for y, (lab, t) in zip(ys, rows):
        lo, hi = t["ci95"] if t["ci95"] else (t["mean_diff"], t["mean_diff"])
        ax.errorbar(t["mean_diff"], y, xerr=[[t["mean_diff"] - lo], [hi - t["mean_diff"]]], fmt="o",
                    color="#C0392B" if t["p_holm"] < 0.05 else "#34495E", capsize=2, ms=5)
    ax.set_yticks(ys)
    ax.set_yticklabels([r[0] for r in rows], fontsize=6.5)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("B5 - baseline (pt), 95% CI; red: p_holm < 0.05", fontsize=9)
    ax.set_title("Paired differences of Best TNN-IV")
    ax.grid(axis="x", ls="--", alpha=0.35)
    fig.suptitle("Exp 22: tuned compute-aware and iterative baselines, associative capacity, real-data stream (~8.0K params, 10 seeds)",
                 fontsize=13, fontweight="bold")
    fig.savefig(FIGS / "exp22_tnn_v4_tuned_baselines_capacity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    for m in MODELS:
        print(f"{m:26s} params={S['params_dg'][m]} lr_kv={S['lr_kv'][m]:.0e} lr_dg={S['lr_dg'][m]:.0e} "
              f"M256_acc={S['kv_desc']['256'][m]['retrieval_acc']['mean']:.2f} "
              f"dg_std={S['dg_desc'][m]['acc_standard']['mean']:.2f} dg_str={S['dg_desc'][m]['acc_stretched']['mean']:.2f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    a = ap.parse_args()
    if a.run:
        run_all()
    if a.plot:
        plot()
