"""
Experiment 51 (Part XI / TNN-XII): T-1000 Detachable Fragment Probe
("Physical Split-Tally Memory", ~64K +/- 1.0%, n=8 seeds).

Models:
  - P1_PlainLatent_Probe       : Unblinded latent fragment (high adversary leak!)
  - P2_CoordFree_SplitSet_Probe: Coordinate-free split-tally set probe with identical anchor dims
  - P3_Morpho3D_SplitTally_Probe: 3D spatial-phase continuous-field split-tally probe

Evaluations:
  1. Legitimate Re-Fusion Acc  (K=6 secret events, 8 classes, chance = 12.5%)
  2. Adversary Leak Acc        (2-layer MLP Adversarial Decoder trained on 2,048 captured S_frag states
                                WITHOUT main-body anchor, evaluated on 1,024 held-out captured fragments)
  3. Fake Body Re-Fusion Acc   (mismatched foreign body anchor)
  4. Secret Protection Margin  (Legitimate_ReFusion_Acc - Adversary_Leak_Acc)
  5. Anchor Perturbation Sensitivity Curve (sigma = 0.0, 0.05, 0.20, 0.50, 1.00)
  6. Idle-GPU latency + 100% bit-exact CUDA Graph audit (`max_abs_diff == 0.0`)
"""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.tnn_v8.datasets_v8 import make_loader
from src.tnn_v8.parallel_runner_v8 import (
    probe_single_batch_vram,
    profile_idle_gpu_model,
    run_job_queue_parallel,
)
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
    make_cosine_warmup_scheduler,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v12.stealth_probe import (
    MODELS_EXP51,
    N_KEYS_51,
    N_VALS_51,
    SHORT_EXP51,
    AdversarialFragmentDecoder,
    build_exp51_model,
    gen_exp51_probe_episodes,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP51_LOG = RESULTS_DIR / "exp51_detachable_stealth_probe.log"
PROTOCOL_TAG = "exp51_v12_detachable_probe_v1"
TARGET_PARAMS = 64000
PERTURB_SIGMAS = [0.0, 0.05, 0.20, 0.50, 1.00]


def ckpt_path_for(variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp51" if smoke else "exp51"
    return RESULTS_DIR / f"{pre}_{variant}.json"


@torch.no_grad()
def _eval_refusion(
    model: torch.nn.Module,
    ep: Dict[str, torch.Tensor],
    use_fake: bool = False,
    pos_noise_std: float = 0.0,
    noise_seed: int = 0,
    bs: int = 128,
) -> float:
    model.eval()
    loader = make_loader([ep["field_x"], ep["target_v"], ep["anchor_pos"], ep["anchor_hand"], ep["fake_pos"], ep["fake_hand"]], bs, shuffle=False)
    correct, total = 0, 0
    g = torch.Generator(device="cpu").manual_seed(int(noise_seed))
    for fx, tv, ap, ah, fp, fh in loader:
        fx, tv = fx.to(DEV), tv.to(DEV)
        ap, ah = ap.to(DEV), ah.to(DEV)
        bp = fp.to(DEV) if use_fake else ap.clone()
        bh = fh.to(DEV) if use_fake else ah.clone()
        if pos_noise_std > 0.0 and not use_fake:
            bp = bp + (torch.randn(bp.shape, generator=g) * float(pos_noise_std)).to(DEV)
        lg, _ = model(fx, ap, ah, body_pos=bp, body_hand=bh)
        pred = lg.argmax(dim=-1)
        correct += int((pred == tv).sum().item())
        total += int(tv.numel())
    return float(correct / max(1, total) * 100.0)


@torch.no_grad()
def _extract_captured_fragments(model: torch.nn.Module, ep: Dict[str, torch.Tensor], bs: int = 128) -> torch.Tensor:
    model.eval()
    loader = make_loader([ep["field_x"], ep["anchor_pos"], ep["anchor_hand"]], bs, shuffle=False)
    s_list = []
    for fx, ap, ah in loader:
        sf = model.run_fragment(fx.to(DEV), ap.to(DEV), ah.to(DEV))
        s_list.append(sf.detach().cpu())
    return torch.cat(s_list, dim=0)


def _train_eval_adversary(
    s_tr: torch.Tensor,
    y_tr: torch.Tensor,
    s_te: torch.Tensor,
    y_te: torch.Tensor,
    seed: int,
    smoke: bool,
) -> float:
    set_seed(seed + 7777)
    adv = AdversarialFragmentDecoder(in_dim=int(s_tr[0].numel()), hidden_dim=192).to(DEV)
    loader = make_loader([s_tr, y_tr], 128, shuffle=True, seed=seed + 7777)
    epochs = 5 if smoke else 45
    opt = torch.optim.AdamW(adv.parameters(), lr=3e-3, weight_decay=1e-4)
    sch = make_cosine_warmup_scheduler(opt, total_steps=max(1, epochs * len(loader)), warmup_frac=0.10, min_lr_ratio=0.05)
    for _ in range(epochs):
        adv.train()
        for sb, yb in loader:
            sb, yb = sb.to(DEV), yb.to(DEV)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(adv(sb).reshape(-1, N_VALS_51), yb.reshape(-1))
            loss.backward()
            opt.step()
            sch.step()
    adv.eval()
    with torch.no_grad():
        corr, tot = 0, 0
        for sb, yb in make_loader([s_te, y_te], 128, shuffle=False):
            pred = adv(sb.to(DEV)).argmax(dim=-1).cpu()
            corr += int((pred == yb).sum().item())
            tot += int(yb.numel())
    del adv
    return float(corr / max(1, tot) * 100.0)


def train_eval_seed(
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_full: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    tr_ep = gen_exp51_probe_episodes(384 if smoke else 4096, seed=5100 + seed)
    va_ep = gen_exp51_probe_episodes(128 if smoke else 512, seed=5200 + seed)
    te_ep = gen_exp51_probe_episodes(192 if smoke else 1024, seed=5300 + seed)

    model, n_p, err = build_exp51_model(variant, target_params=TARGET_PARAMS)
    model = model.to(DEV)

    tr_loader = make_loader(
        [tr_ep["field_x"], tr_ep["target_v"], tr_ep["anchor_pos"], tr_ep["anchor_hand"]],
        128, shuffle=True, seed=seed,
    )
    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = -1.0
    best_sd = None
    val_every = max(1, epochs // 6) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for fx, tv, ap, ah in tr_loader:
            fx, tv, ap, ah = fx.to(DEV), tv.to(DEV), ap.to(DEV), ah.to(DEV)
            opt.zero_grad(set_to_none=True)
            lg, _ = model(fx, ap, ah)
            loss = F.cross_entropy(lg.reshape(-1, N_VALS_51), tv.reshape(-1))
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            va = _eval_refusion(model, va_ep, use_fake=False)
            if va >= best_val:
                best_val = va
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "val_refusion_acc": round(float(best_val), 4),
    }

    if eval_full:
        legit_acc = _eval_refusion(model, te_ep, use_fake=False)
        fake_acc = _eval_refusion(model, te_ep, use_fake=True)

        # Adversary captures 2048 training fragments + 1024 held-out test fragments (NO body anchor!)
        adv_tr_ep = gen_exp51_probe_episodes(256 if smoke else 2048, seed=5400 + seed)
        s_tr = _extract_captured_fragments(model, adv_tr_ep)
        s_te = _extract_captured_fragments(model, te_ep)
        adv_leak = _train_eval_adversary(s_tr, adv_tr_ep["target_v"], s_te, te_ep["target_v"], seed=seed, smoke=smoke)

        # Anchor coordinate perturbation sensitivity curve
        pert_curve = {}
        for sg in PERTURB_SIGMAS:
            pert_curve[f"{sg:.2f}"] = round(
                _eval_refusion(model, te_ep, use_fake=False, pos_noise_std=sg, noise_seed=seed + int(sg * 1000)),
                4,
            )

        out["legit_refusion_acc"] = round(float(legit_acc), 4)
        out["adversary_leak_acc"] = round(float(adv_leak), 4)
        out["fake_body_refusion_acc"] = round(float(fake_acc), 4)
        out["secret_protection_margin"] = round(float(legit_acc - adv_leak), 4)
        out["anchor_perturb_curve"] = pert_curve

    del model
    free_cuda()
    return out


def run_single_job(variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 36
    val_epochs = 2 if smoke else 16
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    m_tmp, n_p, err = build_exp51_model(variant, target_params=TARGET_PARAMS)
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "n_keys": N_KEYS_51,
        "n_vals": N_VALS_51,
        "chance_acc_pct": 100.0 / float(N_VALS_51),
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], -1.0
        for lr in lrs:
            r = train_eval_seed(variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
            grid[f"{lr:.0e}"] = round(float(r["val_refusion_acc"]), 4)
            if r["val_refusion_acc"] > best_v:
                best_v, best_lr = r["val_refusion_acc"], lr
        return {"selected_lr": float(best_lr), "val_grid_acc": grid}

    ckpt = ckpt_path_for(variant, smoke=smoke)
    return run_resumable_seeds(
        ckpt_path=ckpt,
        meta=meta,
        seeds=seeds,
        val_select_fn=_val_select,
        run_one_seed_fn=lambda sd, vs: train_eval_seed(
            variant, seed=sd, lr=float(vs["selected_lr"]), epochs=epochs, smoke=smoke, eval_full=True
        ),
        logger=logger,
        label=f"Exp51/{variant}",
    )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof = {}
    ep = gen_exp51_probe_episodes(16, seed=99)
    fx, ap, ah = ep["field_x"].to(DEV), ep["anchor_pos"].to(DEV), ep["anchor_hand"].to(DEV)
    for variant in MODELS_EXP51:
        m, n_p, err = build_exp51_model(variant, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        p = profile_idle_gpu_model(
            m, fx, forward_fn=lambda mod, x: mod(x, ap, ah)[0],
            n_warmup=3 if smoke else 6, n_iters=6 if smoke else 20,
        )
        p["params"] = int(n_p)
        p["param_err_pct"] = round(err, 4)
        prof[variant] = p
        logger.log(
            f"[Exp51 IdleGPU] {variant}: eager={p['eager_ms']:.3f}ms cg={p['cudagraph_ms']:.3f}ms "
            f"cg_ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}"
        )
        del m
        free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp51_detachable_stealth_probe",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "models": {},
        "contrasts": {},
    }
    seeds_ord = [42, 137] if smoke else SEEDS_8
    cache: Dict[str, List[Dict[str, Any]]] = {}
    for v in MODELS_EXP51:
        d = json.loads(ckpt_path_for(v, smoke).read_text(encoding="utf-8"))
        rs = [d["seeds"][str(s)] for s in seeds_ord]
        cache[v] = rs
        summary["models"][v] = {
            "meta": d["meta"],
            "val_selection": d["val_selection"],
            "legit_refusion_acc": describe_series([r["legit_refusion_acc"] for r in rs]),
            "adversary_leak_acc": describe_series([r["adversary_leak_acc"] for r in rs]),
            "fake_body_refusion_acc": describe_series([r["fake_body_refusion_acc"] for r in rs]),
            "secret_protection_margin": describe_series([r["secret_protection_margin"] for r in rs]),
            "anchor_perturb_curve": {
                f"{sg:.2f}": describe_series([r["anchor_perturb_curve"][f"{sg:.2f}"] for r in rs])
                for sg in PERTURB_SIGMAS
            },
        }

    p1, p2, p3 = cache["P1_PlainLatent_Probe"], cache["P2_CoordFree_SplitSet_Probe"], cache["P3_Morpho3D_SplitTally_Probe"]
    ct = {
        "Margin_P3_vs_P1": paired_test_v8([r["secret_protection_margin"] for r in p3], [r["secret_protection_margin"] for r in p1], tost_margin=2.0),
        "Margin_P3_vs_P2": paired_test_v8([r["secret_protection_margin"] for r in p3], [r["secret_protection_margin"] for r in p2], tost_margin=2.0),
        "Margin_P2_vs_P1": paired_test_v8([r["secret_protection_margin"] for r in p2], [r["secret_protection_margin"] for r in p1], tost_margin=2.0),
        "Leak_P3_vs_P1": paired_test_v8([r["adversary_leak_acc"] for r in p3], [r["adversary_leak_acc"] for r in p1], tost_margin=2.0),
        "Legit_P3_vs_P2": paired_test_v8([r["legit_refusion_acc"] for r in p3], [r["legit_refusion_acc"] for r in p2], tost_margin=2.0),
        "FakeBody_P3_vs_P1": paired_test_v8([r["fake_body_refusion_acc"] for r in p3], [r["fake_body_refusion_acc"] for r in p1], tost_margin=2.0),
    }
    add_holm(ct)
    summary["contrasts"] = ct
    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp51_detachable_stealth_probe.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
        cols = ["#C44E52", "#4C72B0", "#55A868"]
        x = np.arange(3)
        labels = [SHORT_EXP51[m] for m in MODELS_EXP51]

        # (a) Legitimate Re-Fusion vs Adversary Leak vs Fake Body
        ax = axes[0, 0]
        w = 0.25
        y_leg = [summary["models"][m]["legit_refusion_acc"]["mean"] for m in MODELS_EXP51]
        y_adv = [summary["models"][m]["adversary_leak_acc"]["mean"] for m in MODELS_EXP51]
        y_fak = [summary["models"][m]["fake_body_refusion_acc"]["mean"] for m in MODELS_EXP51]
        ax.bar(x - w, y_leg, w, color="#55A868", label="Legit Re-Fusion")
        ax.bar(x, y_adv, w, color="#C44E52", label="Adversary Leak")
        ax.bar(x + w, y_fak, w, color="#DD8452", label="Fake Body")
        ax.axhline(12.5, color="black", ls="--", lw=0.9, label="Chance 12.5%")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylim(0, 108); ax.set_ylabel("Accuracy (%)")
        ax.set_title("(a) Re-Fusion vs. Captured Fragment Leak")
        ax.legend(fontsize=7.5, loc="upper right"); ax.grid(axis="y", alpha=0.3)

        # (b) Secret Protection Margin (Legit - Adversary Leak)
        ax = axes[0, 1]
        ym = [summary["models"][m]["secret_protection_margin"]["mean"] for m in MODELS_EXP51]
        em = [summary["models"][m]["secret_protection_margin"]["sd"] for m in MODELS_EXP51]
        bars = ax.bar(x, ym, yerr=em, capsize=4, color=cols)
        for b, v in zip(bars, ym):
            ax.text(b.get_x() + b.get_width() / 2, max(v, 0) + 2.0, f"{v:.1f}", ha="center", va="bottom", fontsize=8.5)
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Secret Protection Margin (pt)")
        ax.set_title("(b) Secret Protection Margin (Higher = Safer)")
        ax.grid(axis="y", alpha=0.3)

        # (c) Anchor Perturbation Sensitivity Curve
        ax = axes[0, 2]
        for mi, m in enumerate(MODELS_EXP51):
            ys = [summary["models"][m]["anchor_perturb_curve"][f"{sg:.2f}"]["mean"] for sg in PERTURB_SIGMAS]
            es = [summary["models"][m]["anchor_perturb_curve"][f"{sg:.2f}"]["sd"] for sg in PERTURB_SIGMAS]
            ax.errorbar(PERTURB_SIGMAS, ys, yerr=es, marker="o", capsize=3, color=cols[mi], label=SHORT_EXP51[m])
        ax.axhline(12.5, color="black", ls="--", lw=0.9)
        ax.set_xlabel("Anchor 3D Perturbation Sigma")
        ax.set_ylabel("Re-Fusion Query Accuracy (%)")
        ax.set_title("(c) Split-Tally Anchor Sensitivity Curve")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (d) Per-seed scatter: Legit Acc vs Adversary Leak Acc
        ax = axes[1, 0]
        for mi, m in enumerate(MODELS_EXP51):
            xs = [r["adversary_leak_acc"] for r in cache[m]]
            ys = [r["legit_refusion_acc"] for r in cache[m]]
            ax.scatter(xs, ys, color=cols[mi], s=42, alpha=0.85, label=SHORT_EXP51[m])
        ax.axvline(12.5, color="black", ls="--", lw=0.9)
        ax.set_xlabel("Adversary Leak Acc (%, lower safer)")
        ax.set_ylabel("Legit Re-Fusion Acc (%, higher better)")
        ax.set_xlim(0, 105); ax.set_ylim(0, 105)
        ax.set_title("(d) Security-Utility Pareto Frontier (Per Seed)")
        ax.legend(fontsize=8); ax.grid(alpha=0.3)

        # (e) Per-seed Margin Distribution
        ax = axes[1, 1]
        data_m = [[r["secret_protection_margin"] for r in cache[m]] for m in MODELS_EXP51]
        ax.boxplot(data_m, tick_labels=labels)
        ax.axhline(0.0, color="black", ls="--", lw=0.8)
        ax.set_ylabel("Secret Protection Margin (pt)")
        ax.set_title("(e) Per-Seed Margin Consistency")
        ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU Latency & Bit-Exact CUDA Graph
        ax = axes[1, 2]
        eg = [summary["idle_gpu_profile"][m]["eager_ms"] for m in MODELS_EXP51]
        cg = [summary["idle_gpu_profile"][m]["cudagraph_ms"] for m in MODELS_EXP51]
        ax.bar(x - 0.18, eg, 0.35, color="#DD8452", label="Eager ms")
        ax.bar(x + 0.18, cg, 0.35, color="#4C72B0", label="CUDA Graph ms")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8.5)
        ax.set_ylabel("Idle-GPU Latency (ms, B=16)")
        ax.set_title("(f) Idle-GPU Latency (100% Bit-Exact CG)")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 51: Detachable T-1000 Split-Tally Fragment Probe (64K, K=6 Events, n=8)", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp51_detachable_stealth_probe.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp51_detachable_stealth_probe.pdf")
        plt.close(fig)

    logger.log(f"[Exp51 DONE] Wrote {out_json.name}")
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
    logger = MarathonLogger(EXP51_LOG)

    if args.worker_job:
        run_single_job(args.worker_job, smoke=args.smoke, logger=logger)
        return

    if args.run:
        def _probe() -> None:
            m, _, _ = build_exp51_model("P3_Morpho3D_SplitTally_Probe", TARGET_PARAMS)
            m = m.to(DEV)
            ep = gen_exp51_probe_episodes(128, seed=1)
            lg, _ = m(ep["field_x"].to(DEV), ep["anchor_pos"].to(DEV), ep["anchor_hand"].to(DEV))
            F.cross_entropy(lg.reshape(-1, N_VALS_51), ep["target_v"].to(DEV).reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp51")

        if args.smoke:
            for v in MODELS_EXP51:
                run_single_job(v, smoke=True, logger=logger)
        else:
            job_args = [["--worker-job", v] for v in MODELS_EXP51]
            run_job_queue_parallel(
                script_path=Path(__file__).resolve(),
                job_args_list=job_args,
                max_workers=vinfo["max_workers"],
                max_dedicated_vram_gb=12.4,
                est_worker_vram_gb=vinfo["est_worker_vram_gb"],
                logger=logger,
            )

    if args.run or args.plot:
        aggregate_and_plot(smoke=args.smoke, do_plot=args.plot, logger=logger)


if __name__ == "__main__":
    main()
