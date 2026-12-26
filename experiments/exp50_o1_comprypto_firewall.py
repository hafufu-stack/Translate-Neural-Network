"""
Experiment 50 (Part XI / TNN-XII): Constant-Memory O(1) Predictive Compression
x 3D Morphological Key Firewall & Non-Invertible 4-Bit Coupled-Chaos / SHAKE-256 Encryption.

Parameter budget: ~64K (+/- 1.0%), n=8 seeds (SEEDS_8).
Datasets (100% offline):
  1. WikiText2     : Offline cached raw WikiText-2 byte streams (T=256)
  2. StructuredLog : Offline deterministic key-value telemetry byte logs with repeats/overwrites > W=32 (T=256)

Models:
  - MC0_Zlib_StreamCipher_Ref         : Classical zlib(level=9) + SHAKE-256 stream cipher reference
  - MC1_StaticGRU_Comprypto           : ~64K O(1) GRU predictive comprypto
  - MC2_WinRoPE_ShortConv_O1_Comprypto: ~64K fair control with IDENTICAL CausalShortConv(k=3) + W=32 RoPE (O(1))
  - MC3_MorphoDelta_O1_Comprypto      : ~64K CausalShortConv(k=3) + W=32 + 32x32 WY exact real delta O(1)
                                        + 3D morphological key firewall + non-invertible 4-bit chaos/ARX/SHAKE-256

Audits:
  (1) Exact lossless roundtrip rate (`exact_roundtrip_rate == 1.0`), realized BPB & compression ratio
  (2) 3D morphology firewall BER (Droplet -> Blade, 1e-4 key perturbation, neural-only Blade without cipher)
  (3) Ciphertext statistical randomness (Shannon BPB, chi2, Monobit, BlockFreq, Runs)
  (4) White-box Adam gradient-inversion attack (Differentiable Continuous Ablation vs Irreversible MC3)
  (5) Idle-GPU latency + 100% bit-exact CUDA Graph verification (`max_abs_diff == 0.0`)
"""
import argparse
import hashlib
import json
import math
import sys
import zlib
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

from src.tnn_v8.datasets_v8 import load_wikitext2_sequences, make_loader, verify_v5_cache_ready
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
from src.tnn_v12.comprypto_core import (
    MODELS_EXP50_ALL,
    MODELS_EXP50_NEURAL,
    SHORT_EXP50,
    build_exp50_model,
    cipher_randomness_audit,
    comprypto_encode_decode_batch,
    gen_structured_longrange_logs,
    make_morphology_key,
    run_gradient_inversion_attack,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP50_LOG = RESULTS_DIR / "exp50_o1_comprypto_firewall.log"
PROTOCOL_TAG = "exp50_v12_comprypto_firewall_v1"
TARGET_PARAMS = 64000
SEQ_LEN = 256
TASKS_50 = ["WikiText2", "StructuredLog"]


def ckpt_path_for(task: str, variant: str, smoke: bool = False) -> Path:
    pre = "smoke_exp50" if smoke else "exp50"
    return RESULTS_DIR / f"{pre}_{task}_{variant}.json"


def _load_task_splits(task: str, smoke: bool) -> Dict[str, torch.Tensor]:
    if task == "WikiText2":
        d = load_wikitext2_sequences(seq_len=SEQ_LEN)
        n_tr = 256 if smoke else min(3072, d["x_train"].shape[0])
        n_va = 64 if smoke else min(384, d["x_val"].shape[0])
        n_te = 64 if smoke else min(384, d["x_test"].shape[0])
        return {
            "X_train": d["x_train"][:n_tr], "y_train": d["y_train"][:n_tr],
            "X_val": d["x_val"][:n_va], "y_val": d["y_val"][:n_va],
            "X_test": d["x_test"][:n_te], "y_test": d["y_test"][:n_te],
        }
    if task == "StructuredLog":
        n_tr = 256 if smoke else 2560
        n_va = 64 if smoke else 384
        n_te = 64 if smoke else 384
        x_tr, y_tr = gen_structured_longrange_logs(n_tr, seq_len=SEQ_LEN, seed=5011)
        x_va, y_va = gen_structured_longrange_logs(n_va, seq_len=SEQ_LEN, seed=5022)
        x_te, y_te = gen_structured_longrange_logs(n_te, seq_len=SEQ_LEN, seed=5033)
        return {
            "X_train": x_tr, "y_train": y_tr,
            "X_val": x_va, "y_val": y_va,
            "X_test": x_te, "y_test": y_te,
        }
    raise ValueError(f"Unknown task: {task}")


@torch.no_grad()
def _eval_nll_bpb(model: torch.nn.Module, X: torch.Tensor, y: torch.Tensor, kp_t: torch.Tensor, kph_t: torch.Tensor, bs: int = 64) -> float:
    model.eval()
    loader = make_loader([X, y], bs, shuffle=False)
    tot_loss, tot_tok = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(DEV, non_blocking=True), yb.to(DEV, non_blocking=True)
        # Predict y from BOS=0 shifted prefix matching comprypto coder convention
        inp = torch.zeros_like(xb)
        inp[:, 1:] = xb[:, :-1]
        lg = model(inp, key_pos=kp_t, key_phase=kph_t)
        loss = F.cross_entropy(lg.reshape(-1, 256), xb.reshape(-1), reduction="sum")
        tot_loss += float(loss.item())
        tot_tok += int(xb.numel())
    return float((tot_loss / max(1, tot_tok)) / math.log(2.0))


def _eval_zlib_ref(task: str, smoke: bool) -> Dict[str, Any]:
    ds = _load_task_splits(task, smoke)
    n_eval = 4 if smoke else 16
    seqs = ds["X_test"][:n_eval].numpy().astype(np.uint8)
    exact_hits = []
    bpbs = []
    all_ct = bytearray()
    key_bytes = hashlib.sha256(b"MC0_ZLIB_REF_KEY_V12").digest()
    for i in range(n_eval):
        raw = seqs[i].tobytes()
        comp = zlib.compress(raw, level=9)
        ks = hashlib.shake_256(key_bytes + i.to_bytes(4, "little")).digest(len(comp))
        ct = bytes(a ^ b for a, b in zip(comp, ks))
        dec_comp = bytes(a ^ b for a, b in zip(ct, ks))
        rec = zlib.decompress(dec_comp)
        exact_hits.append(rec == raw)
        bpbs.append((len(ct) * 8.0) / float(len(raw)))
        all_ct.extend(ct)
    rand_aud = cipher_randomness_audit(bytes(all_ct))
    mean_bpb = float(np.mean(bpbs))
    return {
        "exact_roundtrip_rate": float(np.mean(exact_hits)),
        "realized_bpb": round(mean_bpb, 4),
        "compression_ratio": round(8.0 / max(1e-6, mean_bpb), 4),
        "randomness": rand_aud,
    }


def train_eval_seed(
    task: str,
    variant: str,
    seed: int,
    lr: float,
    epochs: int,
    smoke: bool,
    eval_full: bool = True,
) -> Dict[str, Any]:
    set_seed(seed)
    ds = _load_task_splits(task, smoke)
    model, n_p, err = build_exp50_model(variant, target_params=TARGET_PARAMS)
    model = model.to(DEV)

    kp_drop, kph_drop = make_morphology_key("droplet", n_elem=8, perturb_std=0.0, seed=42)
    kp_t = torch.from_numpy(kp_drop).to(DEV)
    kph_t = torch.from_numpy(kph_drop).to(DEV)

    tr_loader = make_loader([ds["X_train"], ds["y_train"]], 64, shuffle=True, seed=seed)
    total_steps = max(1, epochs * len(tr_loader))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sch = make_cosine_warmup_scheduler(opt, total_steps=total_steps, warmup_frac=0.10, min_lr_ratio=0.05)

    best_val = 1e9
    best_sd = None
    val_every = max(1, epochs // 5) if not smoke else 1
    for ep in range(epochs):
        model.train()
        for xb, _ in tr_loader:
            xb = xb.to(DEV, non_blocking=True)
            inp = torch.zeros_like(xb)
            inp[:, 1:] = xb[:, :-1]
            opt.zero_grad(set_to_none=True)
            lg = model(inp, key_pos=kp_t, key_phase=kph_t)
            loss = F.cross_entropy(lg.reshape(-1, 256), xb.reshape(-1))
            if not torch.isfinite(loss.detach()):
                break
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
        if (ep + 1) % val_every == 0 or ep == epochs - 1:
            vb = _eval_nll_bpb(model, ds["X_val"], ds["y_val"], kp_t, kph_t)
            if vb <= best_val:
                best_val = vb
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_sd is not None:
        model.load_state_dict({k: v.to(DEV) for k, v in best_sd.items()})

    out: Dict[str, Any] = {
        "seed": int(seed),
        "lr": float(lr),
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "state_bytes_o1": int(model.state_memory_bytes(batch_size=1)),
        "val_nll_bpb": round(float(best_val), 4),
    }

    if eval_full:
        te_nll = _eval_nll_bpb(model, ds["X_test"], ds["y_test"], kp_t, kph_t)
        out["test_nll_bpb"] = round(float(te_nll), 4)

        n_rt = 4 if smoke else 16
        seqs_u8 = ds["X_test"][:n_rt].numpy().astype(np.uint8)

        # 1. Valid Key Roundtrip (Droplet -> Droplet)
        rt_valid = comprypto_encode_decode_batch(
            model, seqs_u8, kp_drop, kph_drop, kp_drop, kph_drop,
            nonce_base=seed * 100, use_irreversible_cipher=True,
        )
        out["exact_roundtrip_rate"] = float(rt_valid["exact_roundtrip_rate"])
        out["realized_bpb"] = round(float(rt_valid["mean_realized_bpb"]), 4)
        out["compression_ratio"] = round(8.0 / max(1e-6, float(rt_valid["mean_realized_bpb"])), 4)
        out["valid_ber_pct"] = round(float(rt_valid["mean_ber_pct"]), 4)

        # 2. Ciphertext randomness audit
        all_ct = b"".join(rt_valid["ciphertexts"])
        out["cipher_randomness"] = cipher_randomness_audit(all_ct)

        # 3. Firewall Test A: Foreign Morphology (Droplet -> Blade) reusing exact valid ciphertext
        kp_blade, kph_blade = make_morphology_key("blade", n_elem=8, perturb_std=0.0, seed=42)
        rt_blade = comprypto_encode_decode_batch(
            model, seqs_u8, kp_drop, kph_drop, kp_blade, kph_blade,
            nonce_base=seed * 100, use_irreversible_cipher=True, precomputed_cts=rt_valid["ciphertexts"],
        )
        out["firewall_blade_ber_pct"] = round(float(rt_blade["mean_ber_pct"]), 4)

        # 4. Firewall Test B: Micro Perturbation (1e-4 std on 3D key coordinates) reusing valid ciphertext
        kp_p1e4, kph_p1e4 = make_morphology_key("droplet", n_elem=8, perturb_std=1e-4, seed=seed + 77)
        rt_p1e4 = comprypto_encode_decode_batch(
            model, seqs_u8, kp_drop, kph_drop, kp_p1e4, kph_p1e4,
            nonce_base=seed * 100, use_irreversible_cipher=True, precomputed_cts=rt_valid["ciphertexts"],
        )
        out["firewall_perturb1e4_ber_pct"] = round(float(rt_p1e4["mean_ber_pct"]), 4)

        # 5. MC3-specific: Neural-only morphology firewall (without chaos cipher) + Gradient Inversion Attack
        if variant == "MC3_MorphoDelta_O1_Comprypto":
            rt_neural_blade = comprypto_encode_decode_batch(
                model, seqs_u8[: min(4, n_rt)], kp_drop, kph_drop, kp_blade, kph_blade,
                nonce_base=seed * 100, use_irreversible_cipher=False,
            )
            out["neural_only_blade_ber_pct"] = round(float(rt_neural_blade["mean_ber_pct"]), 4)
            inv = run_gradient_inversion_attack(
                model, ds["X_test"][:2].to(DEV), kp_drop, kph_drop,
                n_steps=16 if smoke else 80, seed=seed + 500,
            )
            out["gradient_inversion"] = inv

    del model
    free_cuda()
    return out


def run_single_job(task: str, variant: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    seeds = [42, 137] if smoke else SEEDS_8
    epochs = 2 if smoke else 22
    val_epochs = 2 if smoke else 10
    lrs = [3e-3] if smoke else [1e-3, 3e-3, 1e-2]

    m_tmp, n_p, err = build_exp50_model(variant, target_params=TARGET_PARAMS)
    sb = int(m_tmp.state_memory_bytes(batch_size=1))
    del m_tmp
    meta = {
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "task": task,
        "variant": variant,
        "params": int(n_p),
        "param_err_pct": round(err, 4),
        "state_bytes_o1": sb,
        "seq_len": SEQ_LEN,
        "epochs": int(epochs),
        "n_seeds": len(seeds),
    }

    def _val_select() -> Dict[str, Any]:
        grid = {}
        best_lr, best_v = lrs[0], 1e9
        for lr in lrs:
            r = train_eval_seed(task, variant, seed=101, lr=lr, epochs=val_epochs, smoke=smoke, eval_full=False)
            grid[f"{lr:.0e}"] = round(float(r["val_nll_bpb"]), 4)
            if r["val_nll_bpb"] < best_v:
                best_v, best_lr = r["val_nll_bpb"], lr
        return {"selected_lr": float(best_lr), "val_grid_bpb": grid}

    ckpt = ckpt_path_for(task, variant, smoke=smoke)
    return run_resumable_seeds(
        ckpt_path=ckpt,
        meta=meta,
        seeds=seeds,
        val_select_fn=_val_select,
        run_one_seed_fn=lambda sd, vs: train_eval_seed(
            task, variant, seed=sd, lr=float(vs["selected_lr"]), epochs=epochs, smoke=smoke, eval_full=True
        ),
        logger=logger,
        label=f"Exp50/{task}/{variant}",
    )


def _profile_idle_gpu(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    free_cuda()
    prof = {}
    x_dummy = torch.randint(0, 256, (1, SEQ_LEN), device=DEV)
    for variant in MODELS_EXP50_NEURAL:
        m, n_p, err = build_exp50_model(variant, target_params=TARGET_PARAMS)
        m = m.to(DEV).eval()
        p = profile_idle_gpu_model(m, x_dummy, n_warmup=3 if smoke else 6, n_iters=6 if smoke else 20)
        p["params"] = int(n_p)
        p["param_err_pct"] = round(err, 4)
        p["state_bytes_o1"] = int(m.state_memory_bytes(batch_size=1))
        prof[variant] = p
        logger.log(
            f"[Exp50 IdleGPU] {variant}: eager={p['eager_ms']:.3f}ms cg={p['cudagraph_ms']:.3f}ms "
            f"cg_ok={p['cudagraph_ok']} diff={p['cudagraph_max_abs_diff']}"
        )
        del m
        free_cuda()
    return prof


def aggregate_and_plot(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "experiment": "exp50_o1_comprypto_firewall",
        "protocol_tag": PROTOCOL_TAG + ("_smoke" if smoke else ""),
        "smoke": bool(smoke),
        "target_params": TARGET_PARAMS,
        "tasks": {},
        "contrasts": {},
    }

    for task in TASKS_50:
        z_ref = _eval_zlib_ref(task, smoke)
        t_models: Dict[str, Any] = {"MC0_Zlib_StreamCipher_Ref": z_ref}
        per_seed_cache: Dict[str, List[Dict[str, Any]]] = {}

        seeds_ord = [42, 137] if smoke else SEEDS_8
        for variant in MODELS_EXP50_NEURAL:
            d = json.loads(ckpt_path_for(task, variant, smoke).read_text(encoding="utf-8"))
            rs = [d["seeds"][str(s)] for s in seeds_ord]
            per_seed_cache[variant] = rs
            rec: Dict[str, Any] = {
                "meta": d["meta"],
                "val_selection": d["val_selection"],
                "exact_roundtrip_rate": describe_series([r["exact_roundtrip_rate"] for r in rs]),
                "realized_bpb": describe_series([r["realized_bpb"] for r in rs]),
                "compression_ratio": describe_series([r["compression_ratio"] for r in rs]),
                "test_nll_bpb": describe_series([r["test_nll_bpb"] for r in rs]),
                "firewall_blade_ber_pct": describe_series([r["firewall_blade_ber_pct"] for r in rs]),
                "firewall_perturb1e4_ber_pct": describe_series([r["firewall_perturb1e4_ber_pct"] for r in rs]),
                "shannon_bpb": describe_series([r["cipher_randomness"]["shannon_bpb"] for r in rs]),
                "monobit_p": describe_series([r["cipher_randomness"]["monobit_p"] for r in rs]),
                "runs_p": describe_series([r["cipher_randomness"]["runs_p"] for r in rs]),
                "chi2_p": describe_series([r["cipher_randomness"]["chi2_p"] for r in rs]),
            }
            if variant == "MC3_MorphoDelta_O1_Comprypto":
                rec["neural_only_blade_ber_pct"] = describe_series([r["neural_only_blade_ber_pct"] for r in rs])
                rec["grad_inv_diff_recovery_pct"] = describe_series([r["gradient_inversion"]["diff_ablation_key_recovery_pct"] for r in rs])
                rec["grad_inv_irrev_recovery_pct"] = describe_series([r["gradient_inversion"]["irrev_mc3_key_recovery_pct"] for r in rs])
                rec["grad_inv_irrev_min_ber_pct"] = describe_series([r["gradient_inversion"]["irrev_min_ciphertext_ber_pct"] for r in rs])
            t_models[variant] = rec

        summary["tasks"][task] = t_models

        # Paired statistical contrasts (lower BPB is better)
        mc3_bpb = [r["realized_bpb"] for r in per_seed_cache["MC3_MorphoDelta_O1_Comprypto"]]
        mc2_bpb = [r["realized_bpb"] for r in per_seed_cache["MC2_WinRoPE_ShortConv_O1_Comprypto"]]
        mc1_bpb = [r["realized_bpb"] for r in per_seed_cache["MC1_StaticGRU_Comprypto"]]
        mc0_bpb = [z_ref["realized_bpb"]] * len(mc3_bpb)
        inv_diff = [r["gradient_inversion"]["diff_ablation_key_recovery_pct"] for r in per_seed_cache["MC3_MorphoDelta_O1_Comprypto"]]
        inv_irrev = [r["gradient_inversion"]["irrev_mc3_key_recovery_pct"] for r in per_seed_cache["MC3_MorphoDelta_O1_Comprypto"]]

        ct = {
            "BPB_MC3_vs_MC2_WinRoPE": paired_test_v8(mc3_bpb, mc2_bpb, tost_margin=0.05),
            "BPB_MC3_vs_MC1_GRU": paired_test_v8(mc3_bpb, mc1_bpb, tost_margin=0.05),
            "BPB_MC3_vs_MC0_Zlib": paired_test_v8(mc3_bpb, mc0_bpb, tost_margin=0.05),
            "GradInv_DiffAblation_vs_IrrevMC3": paired_test_v8(inv_diff, inv_irrev, tost_margin=2.0),
        }
        add_holm(ct)
        summary["contrasts"][task] = ct

    summary["idle_gpu_profile"] = _profile_idle_gpu(smoke, logger)

    pre = "smoke_" if smoke else ""
    out_json = RESULTS_DIR / f"{pre}exp50_o1_comprypto_firewall.json"
    atomic_write_json(out_json, summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.6), dpi=300)
        colors = ["#7f7f7f", "#4C72B0", "#DD8452", "#55A868"]

        # (a) WikiText-2 realized BPB (lower better)
        ax = axes[0, 0]
        vals = [
            summary["tasks"]["WikiText2"]["MC0_Zlib_StreamCipher_Ref"]["realized_bpb"],
            summary["tasks"]["WikiText2"]["MC1_StaticGRU_Comprypto"]["realized_bpb"]["mean"],
            summary["tasks"]["WikiText2"]["MC2_WinRoPE_ShortConv_O1_Comprypto"]["realized_bpb"]["mean"],
            summary["tasks"]["WikiText2"]["MC3_MorphoDelta_O1_Comprypto"]["realized_bpb"]["mean"],
        ]
        errs = [
            0.0,
            summary["tasks"]["WikiText2"]["MC1_StaticGRU_Comprypto"]["realized_bpb"]["sd"],
            summary["tasks"]["WikiText2"]["MC2_WinRoPE_ShortConv_O1_Comprypto"]["realized_bpb"]["sd"],
            summary["tasks"]["WikiText2"]["MC3_MorphoDelta_O1_Comprypto"]["realized_bpb"]["sd"],
        ]
        x = np.arange(4)
        bars = ax.bar(x, vals, yerr=errs, capsize=4, color=colors)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([SHORT_EXP50[m] for m in MODELS_EXP50_ALL], fontsize=8)
        ax.set_ylabel("Realized Lossless BPB (lower better)")
        ax.set_title("(a) WikiText-2 Lossless Comprypto (T=256)")
        ax.grid(axis="y", alpha=0.3)

        # (b) Structured Long-Range Log BPB (> W=32 repeats/overwrites)
        ax = axes[0, 1]
        vals_l = [
            summary["tasks"]["StructuredLog"]["MC0_Zlib_StreamCipher_Ref"]["realized_bpb"],
            summary["tasks"]["StructuredLog"]["MC1_StaticGRU_Comprypto"]["realized_bpb"]["mean"],
            summary["tasks"]["StructuredLog"]["MC2_WinRoPE_ShortConv_O1_Comprypto"]["realized_bpb"]["mean"],
            summary["tasks"]["StructuredLog"]["MC3_MorphoDelta_O1_Comprypto"]["realized_bpb"]["mean"],
        ]
        errs_l = [
            0.0,
            summary["tasks"]["StructuredLog"]["MC1_StaticGRU_Comprypto"]["realized_bpb"]["sd"],
            summary["tasks"]["StructuredLog"]["MC2_WinRoPE_ShortConv_O1_Comprypto"]["realized_bpb"]["sd"],
            summary["tasks"]["StructuredLog"]["MC3_MorphoDelta_O1_Comprypto"]["realized_bpb"]["sd"],
        ]
        bars = ax.bar(x, vals_l, yerr=errs_l, capsize=4, color=colors)
        for b, v in zip(bars, vals_l):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.10, f"{v:.2f}", ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x); ax.set_xticklabels([SHORT_EXP50[m] for m in MODELS_EXP50_ALL], fontsize=8)
        ax.set_ylabel("Realized Lossless BPB (lower better)")
        ax.set_title("(b) Long-Range Logs (>W=32 Overwrites)")
        ax.grid(axis="y", alpha=0.3)

        # (c) 3D Morphology Key Firewall BER (MC3)
        ax = axes[0, 2]
        mc3_w = summary["tasks"]["WikiText2"]["MC3_MorphoDelta_O1_Comprypto"]
        mc3_l = summary["tasks"]["StructuredLog"]["MC3_MorphoDelta_O1_Comprypto"]
        cats = ["Valid\nDroplet", "Neural-Only\nBlade", "Blade\n+Chaos", "Perturb\n1e-4"]
        w_ber = [0.0, mc3_w["neural_only_blade_ber_pct"]["mean"], mc3_w["firewall_blade_ber_pct"]["mean"], mc3_w["firewall_perturb1e4_ber_pct"]["mean"]]
        l_ber = [0.0, mc3_l["neural_only_blade_ber_pct"]["mean"], mc3_l["firewall_blade_ber_pct"]["mean"], mc3_l["firewall_perturb1e4_ber_pct"]["mean"]]
        xc = np.arange(4)
        ax.bar(xc - 0.18, w_ber, 0.35, color="#4C72B0", label="WikiText-2")
        ax.bar(xc + 0.18, l_ber, 0.35, color="#55A868", label="StructLog")
        ax.axhline(50.0, color="red", ls="--", lw=1.0, label="50% Ideal")
        ax.set_xticks(xc); ax.set_xticklabels(cats, fontsize=8)
        ax.set_ylim(0, 62); ax.set_ylabel("Decoded Plaintext BER (%)")
        ax.set_title("(c) MC3 3D Morpho Key Firewall BER")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (d) White-Box Adam Gradient Inversion Attack
        ax = axes[1, 0]
        inv_cats = ["Diff Continuous\nAblation", "Proposed MC3\n(Irrev 4b+ARX)"]
        y_w = [mc3_w["grad_inv_diff_recovery_pct"]["mean"], mc3_w["grad_inv_irrev_recovery_pct"]["mean"]]
        y_l = [mc3_l["grad_inv_diff_recovery_pct"]["mean"], mc3_l["grad_inv_irrev_recovery_pct"]["mean"]]
        xi = np.arange(2)
        ax.bar(xi - 0.18, y_w, 0.35, color="#C44E52", label="WikiText-2")
        ax.bar(xi + 0.18, y_l, 0.35, color="#8172B3", label="StructLog")
        ax.axhline(0.0, color="black", lw=0.8)
        ax.set_xticks(xi); ax.set_xticklabels(inv_cats, fontsize=8.5)
        ax.set_ylabel("3D Key RMSE Reduction (%)")
        ax.set_title("(d) Gradient-Inversion Attack Resistance")
        ax.legend(fontsize=8); ax.grid(axis="y", alpha=0.3)

        # (e) Ciphertext Randomness Battery (MC3 Shannon BPB & NIST p-values)
        ax = axes[1, 1]
        rcats = ["Shannon/8", "Chi2 p", "Monobit p", "Runs p"]
        rw = [mc3_w["shannon_bpb"]["mean"] / 8.0, mc3_w["chi2_p"]["mean"], mc3_w["monobit_p"]["mean"], mc3_w["runs_p"]["mean"]]
        rl = [mc3_l["shannon_bpb"]["mean"] / 8.0, mc3_l["chi2_p"]["mean"], mc3_l["monobit_p"]["mean"], mc3_l["runs_p"]["mean"]]
        xr = np.arange(4)
        ax.bar(xr - 0.18, rw, 0.35, color="#4C72B0", label="WikiText-2")
        ax.bar(xr + 0.18, rl, 0.35, color="#55A868", label="StructLog")
        ax.axhline(0.05, color="red", ls="--", lw=0.9, label="p=0.05")
        ax.set_xticks(xr); ax.set_xticklabels(rcats, fontsize=8)
        ax.set_ylim(0, 1.15); ax.set_ylabel("Normalized Score / p-value")
        ax.set_title("(e) Ciphertext Statistical Randomness (MC3)")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU O(1) State Footprint & CUDA Graph Latency
        ax = axes[1, 2]
        nm = MODELS_EXP50_NEURAL
        cg_ms = [summary["idle_gpu_profile"][m]["cudagraph_ms"] for m in nm]
        kb_s = [summary["idle_gpu_profile"][m]["state_bytes_o1"] / 1024.0 for m in nm]
        xn = np.arange(3)
        ax.bar(xn - 0.18, cg_ms, 0.35, color="#4C72B0", label="CUDA Graph ms")
        ax2 = ax.twinx()
        ax2.bar(xn + 0.18, kb_s, 0.35, color="#DD8452", label="O(1) State KB")
        ax.set_xticks(xn); ax.set_xticklabels([SHORT_EXP50[m] for m in nm], fontsize=8)
        ax.set_ylabel("Idle-GPU Latency (ms)", color="#4C72B0")
        ax2.set_ylabel("O(1) State Memory (KB)", color="#DD8452")
        ax.set_title("(f) Idle-GPU Latency & O(1) State Memory")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 50: Constant-Memory O(1) Lossless Comprypto x 3D Morpho Key Firewall (64K, n=8)", fontsize=12.5, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp50_o1_comprypto_firewall.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp50_o1_comprypto_firewall.pdf")
        plt.close(fig)

    logger.log(f"[Exp50 DONE] Wrote {out_json.name}")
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
    verify_v5_cache_ready()
    logger = MarathonLogger(EXP50_LOG)

    if args.worker_job:
        task, variant = args.worker_job.split(":", 1)
        run_single_job(task, variant, smoke=args.smoke, logger=logger)
        return

    if args.run:
        # VRAM probe on largest model (MC3)
        def _probe() -> None:
            m, _, _ = build_exp50_model("MC3_MorphoDelta_O1_Comprypto", TARGET_PARAMS)
            m = m.to(DEV)
            x = torch.randint(0, 256, (64, SEQ_LEN), device=DEV)
            F.cross_entropy(m(x).reshape(-1, 256), x.reshape(-1)).backward()
            del m

        vinfo = probe_single_batch_vram(_probe, vram_budget_gb=12.0, hard_max_workers=2, logger=logger, label="Exp50")

        jobs = [f"{t}:{v}" for t in TASKS_50 for v in MODELS_EXP50_NEURAL]
        if args.smoke:
            for j in jobs:
                t, v = j.split(":", 1)
                run_single_job(t, v, smoke=True, logger=logger)
        else:
            job_args = [["--worker-job", j] for j in jobs]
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
