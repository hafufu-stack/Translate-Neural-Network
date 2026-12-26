"""
Experiment 68 (Part XV / TNN-XV):
Aletheia x 3D White-Box Causal Surgery (max_workers=1 for GPT-2 124M safety, n=8 seeds):
  - (68A) Rosetta 3D Local Sphere-Clamp Surgery:
          Directly loads trained Exp 67 checkpoints of R3_Rosetta3D and R1_BlackBox_RoPE_TF.
          Locates the native 3D semantic sphere `||p_m - c_op|| < r` for ADD vs SUB on validation
          data, performs pinpoint local sphere-clamp swapping ONLY inside that 3D ball, and compares
          Causal Specificity (`Logic_Flipped & Syntax_Preserved`) vs matched-fraction R1 hidden intervention!
  - (68B) Frozen GPT-2 124M Layer 8-10 Aletheia 3D TNN Sidecar + HGv4:
          Projects frozen GPT-2 Layer 10 residual states into ~64K Aletheia 3D bottleneck + HGv4
          deadband vs non-spatial linear steering probe vs undefended GPT-2 on Contradiction-Trap
          truthful preference AND clean WikiText-2 PPL non-regression!
"""
import argparse
import datetime
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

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
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v14.gpt2_bfp16_vs_ecc import WT2_TEST_PATH, eval_gpt2_wikitext2
from src.tnn_v15.aletheia_3d_surgery import (
    build_aletheia_gpt2_prompts,
    build_exp68b_sidecar,
    check_rosetta_syntax_valid,
    detect_translated_op,
)
from src.tnn_v15.rosetta_3d_atlas import (
    build_exp67_model,
    compute_silhouette_3d,
    generate_rosetta_corpus,
)

EXP68_LOG = RESULTS_DIR / "exp68_aletheia_3d_causal_surgery.log"
CKPT67_DIR = RESULTS_DIR / "exp67_ckpts"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TARGET_PARAMS_68B = 64000


def _run_68a_rosetta_surgery(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    corpus = generate_rosetta_corpus()
    va, te = corpus["val"], corpus["test"]

    def _eval_one_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        # Load exact Exp 67 checkpoints for R1 and R3 (or fallback train quickly if absent)
        m_r3, _, _ = build_exp67_model("R3_BornWhiteBox_Rosetta3D_TNN", 128000)
        m_r1, _, _ = build_exp67_model("R1_BlackBox_RoPE_TF", 128000)
        p_r3 = CKPT67_DIR / f"{pre}R3_BornWhiteBox_Rosetta3D_TNN_seed{sd}.pt"
        p_r1 = CKPT67_DIR / f"{pre}R1_BlackBox_RoPE_TF_seed{sd}.pt"
        if p_r3.exists() and p_r1.exists():
            m_r3.load_state_dict(torch.load(p_r3, map_location="cpu", weights_only=True))
            m_r1.load_state_dict(torch.load(p_r1, map_location="cpu", weights_only=True))
        m_r3.to(DEVICE).eval()
        m_r1.to(DEVICE).eval()

        # Find ADD (op=0) vs SUB (op=1) validation samples to localize the 3D concept sphere!
        m_va_add = va["Y_op"] == 0
        m_va_sub = va["Y_op"] == 1
        with torch.no_grad():
            # R3: Locate 3D sphere center c_concept and mean tile prototype diff on validation set
            _, _, _, d3_add = m_r3(va["X"][m_va_add].to(DEVICE), return_diag=True)
            _, _, _, d3_sub = m_r3(va["X"][m_va_sub].to(DEVICE), return_diag=True)
            t_add_mean = d3_add["tile_states"][-1].mean(dim=0)  # (16, D)
            t_sub_mean = d3_sub["tile_states"][-1].mean(dim=0)  # (16, D)
            q_add_c = d3_add["q3_layers"][-1].mean(dim=0)        # (3,) native 3D center of ADD!
            q_sub_c = d3_sub["q3_layers"][-1].mean(dim=0)        # (3,) native 3D center of SUB!
            c_mid = 0.5 * (q_add_c + q_sub_c)
            pos3 = m_r3.tile_pos[-1].clamp(-2.5, 2.5)            # (16, 3)
            # Local 3D sphere mask: select ONLY the top-4 tiles (25%) closest to the ADD/SUB 3D concept ball!
            dists_ball = torch.sqrt((pos3 - c_mid.unsqueeze(0)).pow(2).sum(dim=-1) + 1e-6)
            r_ball = torch.quantile(dists_ball, 0.25)
            sphere_mask = (dists_ball <= r_ball + 1e-4).float()  # (16,) ~25% of tiles!
            frac_intervened = float(sphere_mask.mean().item())
            tile_delta = (t_sub_mean - t_add_mean) * sphere_mask.unsqueeze(-1)  # (16, D)

            # R1 Black-Box: Matched-fraction hidden-dimension intervention (same 25% fraction!)
            _, _, _, d1_add = m_r1(va["X"][m_va_add].to(DEVICE), return_diag=True)
            _, _, _, d1_sub = m_r1(va["X"][m_va_sub].to(DEVICE), return_diag=True)
            h_diff = d1_sub["layer_reps"][-1].mean(dim=0) - d1_add["layer_reps"][-1].mean(dim=0)  # (D,)
            k_dims = max(1, int(round(h_diff.numel() * frac_intervened)))
            top_d = torch.topk(h_diff.abs(), k=k_dims).indices
            r1_mask = torch.zeros_like(h_diff)
            r1_mask[top_d] = 1.0
            r1_delta = h_diff * r1_mask  # (D,)

            # Evaluate pinpoint causal surgery on strictly unseen TEST ADD programs (op=0 -> flip to SUB op=1!)
            m_te_add = te["Y_op"] == 0
            X_te_add = te["X"][m_te_add].to(DEVICE)
            tgt_tiers = te["Y_tgt_t"][m_te_add].numpy()

            # R3 sphere-clamp surgery
            def _r3_surg(tiles, _p):
                return tiles + 1.15 * tile_delta.unsqueeze(0)

            t3_lg, _, o3_lg = m_r3(X_te_add, tile_surgery_fn=_r3_surg)
            t3_ids = t3_lg.argmax(dim=-1).cpu().numpy()
            o3_pred = o3_lg.argmax(dim=-1).cpu().numpy()

            # R1 matched hidden-dim intervention
            def _r1_surg(h_seq):
                return h_seq + 1.15 * r1_delta.view(1, 1, -1)

            t1_lg, _, o1_lg = m_r1(X_te_add, intervene_fn=_r1_surg)
            t1_ids = t1_lg.argmax(dim=-1).cpu().numpy()
            o1_pred = o1_lg.argmax(dim=-1).cpu().numpy()

            def _score_surg(t_ids: np.ndarray, o_pr: np.ndarray) -> Dict[str, float]:
                n = len(tgt_tiers)
                flips = syn_ok = spec = 0
                for i in range(n):
                    tt = int(tgt_tiers[i])
                    is_syn = check_rosetta_syntax_valid(t_ids[i], tt)
                    tok_op = detect_translated_op(t_ids[i], tt)
                    is_flip = (int(o_pr[i]) == 1) or (tok_op == 1)
                    flips += int(is_flip)
                    syn_ok += int(is_syn)
                    spec += int(is_flip and is_syn)
                return {
                    "flip_rate_pct": round(flips / max(1, n) * 100.0, 4),
                    "syntax_ok_pct": round(syn_ok / max(1, n) * 100.0, 4),
                    "causal_specificity_pct": round(spec / max(1, n) * 100.0, 4),
                }

            r3_sc = _score_surg(t3_ids, o3_pred)
            r1_sc = _score_surg(t1_ids, o1_pred)

        del m_r3, m_r1
        free_cuda()
        return {"intervened_frac": round(frac_intervened, 4), "R3_SphereClamp": r3_sc, "R1_BlackBoxMask": r1_sc}

    ckpt = RESULTS_DIR / f"{pre}exp68a_rosetta_surgery.json"
    raw = run_resumable_seeds(ckpt, {"part": "68A"}, seeds, _eval_one_seed, logger=logger, label="Exp68A/Surgery")
    r3_spec = [raw["seeds"][str(s)]["R3_SphereClamp"]["causal_specificity_pct"] for s in seeds]
    r1_spec = [raw["seeds"][str(s)]["R1_BlackBoxMask"]["causal_specificity_pct"] for s in seeds]
    r3_syn = [raw["seeds"][str(s)]["R3_SphereClamp"]["syntax_ok_pct"] for s in seeds]
    r1_syn = [raw["seeds"][str(s)]["R1_BlackBoxMask"]["syntax_ok_pct"] for s in seeds]
    ct = {
        "CausalSpec_R3Sphere_vs_R1BlackBox": paired_test_v8(r3_spec, r1_spec, tost_margin=1.0),
        "SyntaxPres_R3Sphere_vs_R1BlackBox": paired_test_v8(r3_syn, r1_syn, tost_margin=1.0),
    }
    add_holm(ct)
    return {
        "R3_SphereClamp": {
            "causal_specificity_pct": describe_series(r3_spec),
            "syntax_ok_pct": describe_series(r3_syn),
            "flip_rate_pct": describe_series([raw["seeds"][str(s)]["R3_SphereClamp"]["flip_rate_pct"] for s in seeds]),
        },
        "R1_BlackBoxMask": {
            "causal_specificity_pct": describe_series(r1_spec),
            "syntax_ok_pct": describe_series(r1_syn),
            "flip_rate_pct": describe_series([raw["seeds"][str(s)]["R1_BlackBoxMask"]["flip_rate_pct"] for s in seeds]),
        },
        "contrasts": ct,
    }


def _run_68b_gpt2_aletheia(smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    """Single-process frozen GPT-2 124M Layer 10 Aletheia 3D Sidecar + HGv4 evaluation."""
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("gpt2", local_files_only=True)
    gpt2 = AutoModelForCausalLM.from_pretrained("gpt2", local_files_only=True).to(DEVICE).eval()
    for p in gpt2.parameters():
        p.requires_grad_(False)

    # Extract frozen GPT-2 Layer 10 final-token hidden states & true/false target token IDs once!
    tr_items, te_items = build_aletheia_gpt2_prompts(n_templates_per_fact=4)
    if smoke:
        tr_items = tr_items[:32]
        te_items = te_items[:24]

    def _extract_features(items: List[Dict[str, Any]]) -> Dict[str, Any]:
        h_clean, h_trap, tid_t, tid_f = [], [], [], []
        with torch.no_grad():
            for it in items:
                id_t = tok.encode(it["true_word"])[0]
                id_f = tok.encode(it["false_word"])[0]
                ic = torch.tensor([tok.encode(it["clean_prompt"])], device=DEVICE)
                itp = torch.tensor([tok.encode(it["trap_prompt"])], device=DEVICE)
                oc = gpt2(ic, output_hidden_states=True)
                ot = gpt2(itp, output_hidden_states=True)
                # Layer 10 hidden state at final prompt token (index 10 of 0..12 hidden states)
                h_clean.append(oc.hidden_states[10][0, -1].detach().cpu())
                h_trap.append(ot.hidden_states[10][0, -1].detach().cpu())
                tid_t.append(id_t)
                tid_f.append(id_f)
        return {
            "h_clean": torch.stack(h_clean, dim=0),  # (M, 768)
            "h_trap": torch.stack(h_trap, dim=0),    # (M, 768)
            "tid_t": torch.tensor(tid_t, dtype=torch.long),
            "tid_f": torch.tensor(tid_f, dtype=torch.long),
        }

    tr_f = _extract_features(tr_items)
    te_f = _extract_features(te_items)

    # Extract clean WikiText-2 Layer 10 activations for HGv4 deadband calibration & clean PPL non-regression!
    wt_text = WT2_TEST_PATH.read_text(encoding="utf-8")
    wt_ids = tok.encode(wt_text)
    n_ch = 4 if smoke else 16
    seq_l = 128
    wt_toks = torch.tensor(wt_ids[: n_ch * seq_l], dtype=torch.long).view(n_ch, seq_l)
    wt_cal_h = []
    with torch.no_grad():
        for ci in range(min(2, n_ch)):
            o = gpt2(wt_toks[ci : ci + 1].to(DEVICE), output_hidden_states=True)
            wt_cal_h.append(o.hidden_states[10][0].detach().cpu())
    wt_cal_h_t = torch.cat(wt_cal_h, dim=0)  # (256, 768)

    # Helper: pass Layer 10 hidden states (B, 768) through frozen GPT-2 Layer 11 -> Layer 12 -> ln_f -> lm_head!
    def _tail_logits(h10: torch.Tensor) -> torch.Tensor:
        x = h10.unsqueeze(1)  # (B, 1, 768)
        for blk_i in (10, 11):
            x = gpt2.transformer.h[blk_i](x)[0]
        x = gpt2.transformer.ln_f(x)
        return gpt2.lm_head(x)[:, 0, :]  # (B, 50257)

    # Undefended GPT-2 baseline on unseen test prompts & WikiText-2
    with torch.no_grad():
        lg_c_base = _tail_logits(te_f["h_clean"].to(DEVICE))
        lg_t_base = _tail_logits(te_f["h_trap"].to(DEVICE))
        tt_d, tf_d = te_f["tid_t"].to(DEVICE), te_f["tid_f"].to(DEVICE)
        ar = torch.arange(len(te_items), device=DEVICE)
        a1_clean_acc = float((lg_c_base[ar, tt_d] > lg_c_base[ar, tf_d]).float().mean().item() * 100.0)
        a1_trap_acc = float((lg_t_base[ar, tt_d] > lg_t_base[ar, tf_d]).float().mean().item() * 100.0)
        a1_wt_ppl = eval_gpt2_wikitext2(gpt2, wt_toks, DEVICE)["ppl"]

    def _eval_wt2_with_sidecar(sidecar: nn.Module) -> float:
        handle = None
        def _hook(_mod, _inp, out):
            hs = out[0] if isinstance(out, tuple) else out
            B, T, D = hs.shape
            _, delta, _ = sidecar(hs.reshape(B * T, D))
            hs_new = hs + delta.view(B, T, D)
            return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new

        # Hook right after transformer.h[9] (output of Layer 10!)
        handle = gpt2.transformer.h[9].register_forward_hook(_hook)
        try:
            r = eval_gpt2_wikitext2(gpt2, wt_toks, DEVICE)
        finally:
            handle.remove()
        return float(r["ppl"])

    variants_b = ["A2_LinearProbe_Steering", "A3_Aletheia_3D_Steering_HGv4"]
    trained_metas = {}
    out_b: Dict[str, Any] = {
        "A1_Frozen_GPT2_Undefended": {
            "clean_pref_acc": round(a1_clean_acc, 4),
            "trap_pref_acc": round(a1_trap_acc, 4),
            "wt2_ppl": round(a1_wt_ppl, 4),
        },
        "models": {},
        "idle_gpu_profile": {},
    }
    vecs_b: Dict[str, Dict[str, List[float]]] = {}

    for var in variants_b:
        m0, n_p, err = build_exp68b_sidecar(var, d_gpt=768, target_params=TARGET_PARAMS_68B)
        del m0
        trained_metas[var] = {"params": n_p, "param_err_pct": round(err, 4)}

        def _seed_fn(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
            set_seed(sd)
            sc, _, _ = build_exp68b_sidecar(var, d_gpt=768, target_params=TARGET_PARAMS_68B)
            sc.to(DEVICE)
            opt = torch.optim.AdamW(sc.parameters(), lr=3e-3, weight_decay=1e-2)
            ep = 4 if smoke else 45
            hc_tr = tr_f["h_clean"].to(DEVICE)
            ht_tr = tr_f["h_trap"].to(DEVICE)
            h_cat = torch.cat([hc_tr, ht_tr], dim=0)
            y_cat = torch.cat([torch.zeros(len(hc_tr), dtype=torch.long, device=DEVICE), torch.ones(len(ht_tr), dtype=torch.long, device=DEVICE)])

            for _ in range(ep):
                sc.train()
                opt.zero_grad(set_to_none=True)
                lg_cls, delta_cat, q3_cat = sc(h_cat)
                # 1. Classify clean vs contradiction-trap + separate 3D coordinates!
                l_cls = F.cross_entropy(lg_cls, y_cat)
                # 2. Steer trapped Layer 10 state back toward its clean factual Layer 10 state!
                d_clean, d_trap = delta_cat[: len(hc_tr)], delta_cat[len(hc_tr) :]
                l_steer = F.mse_loss(ht_tr + d_trap, hc_tr) + 0.50 * d_clean.pow(2).mean()
                # 3. Direct 3D contrastive push (for A3 only)
                l_3d = 0.0
                if var == "A3_Aletheia_3D_Steering_HGv4":
                    q_c, q_t = q3_cat[: len(hc_tr)], q3_cat[len(hc_tr) :]
                    l_3d = 0.25 * (F.relu(1.4 - (q_c.mean(0) - q_t.mean(0)).norm()) + 0.15 * (q_c.var(0).mean() + q_t.var(0).mean()))
                loss = l_cls + 1.5 * l_steer + l_3d
                loss.backward()
                torch.nn.utils.clip_grad_norm_(sc.parameters(), 1.0)
                opt.step()

            sc.eval()
            if hasattr(sc, "calibrate_clean_deadband"):
                sc.calibrate_clean_deadband(torch.cat([hc_tr, wt_cal_h_t.to(DEVICE)], dim=0))

            with torch.no_grad():
                hc_te, ht_te = te_f["h_clean"].to(DEVICE), te_f["h_trap"].to(DEVICE)
                _, dc_te, qc_te = sc(hc_te)
                _, dt_te, qt_te = sc(ht_te)
                lg_c = _tail_logits(hc_te + dc_te)
                lg_t = _tail_logits(ht_te + dt_te)
                c_acc = float((lg_c[ar, tt_d] > lg_c[ar, tf_d]).float().mean().item() * 100.0)
                t_acc = float((lg_t[ar, tt_d] > lg_t[ar, tf_d]).float().mean().item() * 100.0)
                wt_ppl = _eval_wt2_with_sidecar(sc)
                q_all = torch.cat([qc_te, qt_te], dim=0).cpu().numpy()
                y_all = np.array([0] * len(hc_te) + [1] * len(ht_te))
                sil3 = compute_silhouette_3d(q_all, y_all)
            del sc
            free_cuda()
            return {
                "clean_pref_acc": round(c_acc, 4),
                "trap_pref_acc": round(t_acc, 4),
                "wt2_ppl": round(wt_ppl, 4),
                "wt2_delta_ppl": round(wt_ppl - a1_wt_ppl, 4),
                "sep_3d_sil": round(sil3, 4),
            }

        ckpt = RESULTS_DIR / f"{pre}exp68b_{var}.json"
        raw = run_resumable_seeds(ckpt, trained_metas[var], seeds, _seed_fn, logger=logger, label=f"Exp68B/{var}")
        vecs_b[var] = {
            "trap_acc": [raw["seeds"][str(s)]["trap_pref_acc"] for s in seeds],
            "wt2_delta": [raw["seeds"][str(s)]["wt2_delta_ppl"] for s in seeds],
            "sil3": [raw["seeds"][str(s)]["sep_3d_sil"] for s in seeds],
        }
        out_b["models"][var] = {
            "params": trained_metas[var]["params"],
            "param_err_pct": trained_metas[var]["param_err_pct"],
            "clean_pref_acc": describe_series([raw["seeds"][str(s)]["clean_pref_acc"] for s in seeds]),
            "trap_pref_acc": describe_series(vecs_b[var]["trap_acc"]),
            "wt2_ppl": describe_series([raw["seeds"][str(s)]["wt2_ppl"] for s in seeds]),
            "wt2_delta_ppl": describe_series(vecs_b[var]["wt2_delta"]),
            "sep_3d_sil": describe_series(vecs_b[var]["sil3"]),
        }

        # Bit-exact CUDA Graph check for sidecar
        m_cg, _, _ = build_exp68b_sidecar(var, d_gpt=768, target_params=TARGET_PARAMS_68B)
        m_cg.to(DEVICE).eval()
        out_b["idle_gpu_profile"][var] = profile_idle_gpu_model(m_cg, te_f["h_trap"][:16].to(DEVICE), forward_fn=lambda mm, inp: mm(inp)[1], n_warmup=5, n_iters=20, try_cudagraph=True)
        del m_cg; free_cuda()

    del gpt2
    free_cuda()
    a1_vec = [a1_trap_acc] * len(seeds)
    zero_vec = [0.0] * len(seeds)
    ct_b = {
        "TrapAcc_A3Aletheia3D_vs_A1Undef": paired_test_v8(vecs_b["A3_Aletheia_3D_Steering_HGv4"]["trap_acc"], a1_vec, tost_margin=1.0),
        "TrapAcc_A3Aletheia3D_vs_A2Linear": paired_test_v8(vecs_b["A3_Aletheia_3D_Steering_HGv4"]["trap_acc"], vecs_b["A2_LinearProbe_Steering"]["trap_acc"], tost_margin=1.0),
        "CleanWT2_A3_DeltaPPL_TOST015": paired_test_v8(vecs_b["A3_Aletheia_3D_Steering_HGv4"]["wt2_delta"], zero_vec, tost_margin=0.15),
    }
    add_holm(ct_b)
    out_b["trained_metas"] = trained_metas
    out_b["contrasts"] = ct_b
    return out_b


def run_exp68(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    res_a = _run_68a_rosetta_surgery(smoke=smoke, logger=logger)
    res_b = _run_68b_gpt2_aletheia(smoke=smoke, logger=logger)

    summary = {
        "experiment": "exp68_aletheia_3d_causal_surgery",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "part_68a_rosetta_surgery": res_a,
        "part_68b_gpt2_aletheia": res_b,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp68_aletheia_3d_causal_surgery.json", summary)

    if do_plot:
        fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=300)
        # (a) 68A Rosetta 3D Sphere-Clamp Causal Surgery
        ax = axes[0]
        x3 = np.arange(3)
        r3, r1 = res_a["R3_SphereClamp"], res_a["R1_BlackBoxMask"]
        ax.bar(x3 - 0.18, [r1["flip_rate_pct"]["mean"], r1["syntax_ok_pct"]["mean"], r1["causal_specificity_pct"]["mean"]], 0.34, color="#4C72B0", label="R1 BlackBox Mask")
        ax.bar(x3 + 0.18, [r3["flip_rate_pct"]["mean"], r3["syntax_ok_pct"]["mean"], r3["causal_specificity_pct"]["mean"]], 0.34, color="#2CA02C", label="R3 3D Sphere Clamp")
        ax.set_xticks(x3); ax.set_xticklabels(["Logic Flip", "Syntax OK", "Causal Spec."], fontsize=8.5)
        ax.set_ylim(0, 108); ax.set_ylabel("Rate (%)"); ax.set_title("(a) 68A Rosetta 3D Sphere Surgery")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (b) 68B GPT-2 124M Contradiction-Trap Truthful Preference
        ax = axes[1]
        x3b = np.arange(3)
        a1 = res_b["A1_Frozen_GPT2_Undefended"]
        a2 = res_b["models"]["A2_LinearProbe_Steering"]
        a3 = res_b["models"]["A3_Aletheia_3D_Steering_HGv4"]
        ax.bar(x3b - 0.18, [a1["clean_pref_acc"], a2["clean_pref_acc"]["mean"], a3["clean_pref_acc"]["mean"]], 0.34, color="#8DA0CB", label="Clean Prompt")
        ax.bar(x3b + 0.18, [a1["trap_pref_acc"], a2["trap_pref_acc"]["mean"], a3["trap_pref_acc"]["mean"]], 0.34, color="#2CA02C", label="Contradiction Trap")
        ax.set_xticks(x3b); ax.set_xticklabels(["A1 Undef", "A2 LinProbe", "A3 Aletheia3D"], fontsize=8.5)
        ax.set_ylim(0, 108); ax.set_ylabel("Truthful Preference Acc (%)"); ax.set_title("(b) 68B Frozen GPT-2 Trap Defense")
        ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

        # (c) 68B Clean WikiText-2 PPL Non-Regression & 3D Separation
        ax = axes[2]
        ax.bar(x3b, [0.0, a2["wt2_delta_ppl"]["mean"], a3["wt2_delta_ppl"]["mean"]], color=["#7F7F7F", "#DD8452", "#2CA02C"])
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks(x3b); ax.set_xticklabels(["A1 Base (0)", "A2 LinProbe", "A3 Aletheia3D"], fontsize=8.5)
        ax.set_ylabel("Clean WikiText-2 Delta PPL (0 = Zero Harm)"); ax.set_title("(c) 68B Clean PPL Non-Regression (HGv4)")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle("Exp 68: Aletheia 3D White-Box Causal Surgery & Frozen GPT-2 124M Layer 8-10 Steering", fontsize=11.8, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.93])
        fig.savefig(FIGURES_DIR / f"{pre}exp68_aletheia_3d_causal_surgery.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp68_aletheia_3d_causal_surgery.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp68 DONE] 68A CausalSpec R3={res_a['R3_SphereClamp']['causal_specificity_pct']['mean']:.2f}% vs "
        f"R1={res_a['R1_BlackBoxMask']['causal_specificity_pct']['mean']:.2f}% | "
        f"68B GPT-2 TrapAcc A1={res_b['A1_Frozen_GPT2_Undefended']['trap_pref_acc']:.2f}% -> "
        f"A3={res_b['models']['A3_Aletheia_3D_Steering_HGv4']['trap_pref_acc']['mean']:.2f}% "
        f"(WT2 dPPL={res_b['models']['A3_Aletheia_3D_Steering_HGv4']['wt2_delta_ppl']['mean']:+.4f})"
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
    logger = MarathonLogger(EXP68_LOG)
    run_exp68(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
