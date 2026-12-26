"""
Experiment 74 (Part XVII / Project Mosaic):
Exact-Delta (P209) Orthogonal Subspace Transplantation & Type-2 Intra-Model Self-Unsuppression
via LIVE Frozen-LLM Forward Hooks (`max_workers=1`, Peak VRAM <= 10.5 GB, `n=8` seeds).

Directly resolves Exp 68A/68B and Exp 69B by:
  1. Loading validated `(donor, recipient, task)` pairs from `results/[smoke_]exp73_deficit_atlas_manifest.json`
     where `Donor_Val_Acc - Recipient_Val_Acc >= 15.0 pt` (strictly cross-family preferred!).
  2. Comparing 6 matched (~64K +/- 1.0%) LIVE-HOOK conditions on the EXACT SAME frozen recipient LLM
     + clean WikiText-2 PPL non-regression check + <100 KB Crystallized BFP16-TMR Solid Patch:
       - I0_Recipient_Unmodified
       - I1_Additive_Steering_Exp68Style      (legacy additive h + alpha * Delta, no erasure, no HGv4)
       - I2_Shuffled_Donor_Replacement        (same I5 translator fed shuffled donor -> null control!)
       - I3_Matched_Linear_P209_SingleLayer   (matched ~64K linear map, single-layer Exact-Delta)
       - I4_TNN3D_ExactDelta_SingleLayer      (matched ~64K 3D TNN, single-layer Exact-Delta + HGv4)
       - I5_TNN3D_ExactDelta_PathwayBand      (matched ~64K 3D TNN synchronized across 2-3 layer band + HGv4,
                                               + Exp 69A crystallized <100 KB BFP16-TMR solid patch!)
  3. Testing Type-2 Intra-Model Self-Unsuppression (ZERO External Donor!) on BOTH Type-2 suppressed
     pairs AND Type-1/3 knowledge/compute deficit pairs to causally validate the 4-Type Taxonomy!
"""
import argparse
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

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
from src.tnn_v16_mosaic import MOSAIC_CACHE_DIR
from src.tnn_v16_mosaic.exact_delta_transplant import (
    HGv4DomainGate,
    apply_solid_patch,
    build_exp74_translator,
    build_orthonormal_register_basis,
    exact_delta_subspace_replace,
    project_donor_states_svd,
)
from src.tnn_v16_mosaic.llm_pool_offline import (
    _encode_prompt_and_candidate,
    eval_clean_wikitext2_ppl_with_hooks,
    get_transformer_blocks,
    load_llm_fp16_offline,
    score_candidates_with_live_hooks,
    unload_llm,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP74_LOG = RESULTS_DIR / "exp74_exact_delta_subspace_transplant_and_self_rescue.log"
WT2_TEST_PATH = REPO_ROOT / "data" / "v5_cache" / "wikitext2_test.txt"
TARGET_PARAMS_74 = 64000
RANK_R_74 = 16


def _cache_npz(short: str, smoke: bool) -> Path:
    pre = "smoke_" if smoke else ""
    return MOSAIC_CACHE_DIR / f"{pre}mosaic_{short.replace('/', '_').replace('.', '_')}.npz"


def _band_block_indices(n_layers: int) -> List[int]:
    """Mid-to-late 3-layer pathway band indices (0-indexed into transformer blocks, leaving final block(s) intact)."""
    b0 = max(1, int(round(0.55 * n_layers)) - 1)
    b1 = max(b0 + 1, int(round(0.75 * n_layers)) - 1)
    b2 = min(n_layers - 2, max(b1 + 1, int(round(0.90 * n_layers)) - 1))
    return sorted(list(dict.fromkeys([b0, b1, b2])))


@torch.inference_mode()
def _extract_recipient_band_states(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    band_blocks: List[int],
    wt2_text: str,
    device: torch.device,
) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
    """Extracts pre-intervention recipient anchor hidden states at `band_blocks` + clean WikiText-2 states."""
    blocks = get_transformer_blocks(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # 1. Task prompts
    task_buf: Dict[int, List[torch.Tensor]] = {b: [] for b in band_blocks}
    cur_anc = {"pos": None}
    handles = []
    for b in band_blocks:
        def _mk(bi):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                pos = cur_anc["pos"]
                if pos is not None:
                    ar = torch.arange(hs.shape[0], device=hs.device)
                    task_buf[bi].append(hs[ar, pos].detach().float().cpu())
            return _hk
        handles.append(blocks[b].register_forward_hook(_mk(b)))

    try:
        p_lists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in items]
        for st in range(0, len(p_lists), 16):
            sub = p_lists[st : st + 16]
            B = len(sub)
            ml = max(len(x) for x in sub)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, ml), dtype=torch.long, device=device)
            pos = torch.zeros((B,), dtype=torch.long, device=device)
            for j, ids in enumerate(sub):
                inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[j, : len(ids)] = 1
                pos[j] = len(ids) - 1
            cur_anc["pos"] = pos
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        cur_anc["pos"] = None
        for h in handles:
            h.remove()
    h_task_bands = [torch.cat(task_buf[b], dim=0) for b in band_blocks]

    # 2. Clean WikiText-2 tokens (for HGv4 clean deadband calibration!)
    wt2_buf: Dict[int, List[torch.Tensor]] = {b: [] for b in band_blocks}
    handles2 = []
    for b in band_blocks:
        def _mk2(bi):
            def _hk2(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                wt2_buf[bi].append(hs.reshape(-1, hs.shape[-1]).detach().float().cpu())
            return _hk2
        handles2.append(blocks[b].register_forward_hook(_mk2(b)))

    try:
        # Use disjoint tail slice of WikiText-2 text (zero overlap with front test PPL chunks!)
        cal_txt = wt2_text[45000:95000] if len(wt2_text) > 55000 else wt2_text[-25000:]
        ids_w = tok.encode(cal_txt, add_special_tokens=False)
        n_c = min(8, max(1, len(ids_w) // 64))
        wt_t = torch.tensor(ids_w[: n_c * 64], dtype=torch.long, device=device).view(n_c, 64)
        _ = model(input_ids=wt_t, use_cache=False)
    finally:
        for h in handles2:
            h.remove()
    h_wt2_bands = [torch.cat(wt2_buf[b], dim=0)[:512] for b in band_blocks]
    return h_task_bands, h_wt2_bands


@torch.no_grad()
def _extract_train_candidate_unemb_dirs(
    model: nn.Module, tok: Any, tr_items: List[Dict[str, Any]]
) -> Optional[torch.Tensor]:
    """Extracts unique first-token unembedding vectors of training candidates ONLY (zero test leakage!)."""
    out_emb = model.get_output_embeddings()
    if out_emb is None or not hasattr(out_emb, "weight"):
        return None
    W = out_emb.weight.detach()
    tok_ids = set()
    for it in tr_items:
        for c_str in it["candidates"]:
            _, c_ids = _encode_prompt_and_candidate(tok, it["prompt"], c_str)
            if c_ids:
                tok_ids.add(int(c_ids[0]))
    if len(tok_ids) < 2:
        return None
    idx = torch.tensor(sorted(tok_ids), dtype=torch.long, device=W.device)
    return W[idx].float().cpu()


def _prebuild_train_cand_tensors(
    tok: Any, items: List[Dict[str, Any]], device: torch.device
) -> Dict[str, Any]:
    """Pre-tokenizes `(prompt + cand_k)` for fast differentiable frozen-LLM hook training!"""
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    seqs = []
    for i, it in enumerate(items):
        for k, c_str in enumerate(it["candidates"]):
            p_ids, c_ids = _encode_prompt_and_candidate(tok, it["prompt"], c_str)
            seqs.append((i, k, p_ids + c_ids, len(p_ids)))
    max_l = max(len(x[2]) for x in seqs)
    M = len(seqs)
    inp = torch.full((M, max_l), pad_id, dtype=torch.long)
    att = torch.zeros((M, max_l), dtype=torch.long)
    p_lens = torch.zeros((M,), dtype=torch.long)
    c_lens = torch.zeros((M,), dtype=torch.long)
    item_ids = torch.zeros((M,), dtype=torch.long)
    for bi, (i_idx, _, f_ids, pl) in enumerate(seqs):
        L = len(f_ids)
        inp[bi, :L] = torch.tensor(f_ids, dtype=torch.long)
        att[bi, :L] = 1
        p_lens[bi] = pl
        c_lens[bi] = max(1, L - pl)
        item_ids[bi] = i_idx
    y_true = torch.tensor([int(it["correct_idx"]) for it in items], dtype=torch.long)
    return {
        "inp": inp.view(len(items), 4, max_l),
        "att": att.view(len(items), 4, max_l),
        "p_lens": p_lens.view(len(items), 4),
        "c_lens": c_lens.view(len(items), 4),
        "y_true": y_true,
    }


def _train_translator_live_frozen_llm(
    variant: str,
    model_rec: nn.Module,
    tr_pack: Dict[str, Any],
    H_don_tr: torch.Tensor,         # (N_tr, d_don) float32 on CPU
    U_bands: List[torch.Tensor],    # list of (d_rec, r) on DEVICE
    z_stats: List[Tuple[torch.Tensor, torch.Tensor]],  # list of (z_mu [r], z_sd [r]) on DEVICE
    gates: List[HGv4DomainGate],    # calibrated HGv4 gates on DEVICE
    band_blocks: List[int],
    seed: int,
    device: torch.device,
    n_epochs: int = 18,
    micro_bs: int = 6,
) -> Tuple[nn.Module, int, float]:
    """
    Trains ONLY the ~64K translator parameters while ALL recipient LLM weights remain 100% frozen!
    Propagates exact gradients through the real frozen recipient blocks + final norm + lm_head
    on the exact length-normalized 4-candidate Sequence Log-Prob Cross-Entropy objective!
    """
    set_seed(seed)
    d_don = int(H_don_tr.shape[1])
    d_rec = int(U_bands[0].shape[0])
    n_b = len(band_blocks)
    single_pos = min(1, n_b - 1)  # 75%-depth layer inside band_blocks!

    trans, n_p, err = build_exp74_translator(
        variant, d_don=d_don, d_rec=d_rec, rank_r=U_bands[0].shape[1],
        n_bands=n_b, target_params=TARGET_PARAMS_74,
    )
    trans.to(device)
    blocks = get_transformer_blocks(model_rec)
    opt = torch.optim.AdamW(trans.parameters(), lr=2e-3, weight_decay=5e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))

    N_tr = tr_pack["inp"].shape[0]
    active_bands = list(range(n_b)) if variant == "I5_TNN3D_ExactDelta_PathwayBand" else [single_pos]

    ctx: Dict[str, Any] = {"h_don_b": None, "anc_pos": None}
    handles = []
    for bi in active_bands:
        blk_idx = band_blocks[bi]
        def _mk_train_hook(b_slot):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out  # (B4, L, D)
                hd = ctx["h_don_b"]  # (B4, d_don)
                anc = ctx["anc_pos"] # (B4,)
                if hd is None or anc is None:
                    return out
                B4 = hs.shape[0]
                ar = torch.arange(B4, device=hs.device)
                h_anc = hs[ar, anc].float()
                zm, zs = z_stats[b_slot]
                if variant == "I1_Additive_Steering_Exp68Style":
                    h_new = trans(hd, h_anc)
                elif variant == "I3_Matched_Linear_P209_SingleLayer":
                    z_tr = trans(hd)
                    beta = torch.ones((B4, 1), device=hs.device)
                    h_new = exact_delta_subspace_replace(h_anc, U_bands[b_slot], z_tr, beta, zm, zs)
                elif variant == "I4_TNN3D_ExactDelta_SingleLayer":
                    z_all, _ = trans(hd)
                    beta = gates[b_slot](h_anc)
                    h_new = exact_delta_subspace_replace(h_anc, U_bands[b_slot], z_all[:, 0, :], beta, zm, zs)
                else:  # I5_TNN3D_ExactDelta_PathwayBand
                    z_all, _ = trans(hd)
                    beta = gates[b_slot](h_anc)
                    h_new = exact_delta_subspace_replace(h_anc, U_bands[b_slot], z_all[:, b_slot, :], beta, zm, zs)

                hs_out = hs.clone()
                hs_out[ar, anc] = h_new.to(dtype=hs.dtype)
                return (hs_out,) + out[1:] if isinstance(out, tuple) else hs_out
            return _hk
        handles.append(blocks[blk_idx].register_forward_hook(_mk_train_hook(bi)))

    try:
        for _ in range(n_epochs):
            trans.train()
            perm = torch.randperm(N_tr)
            for st in range(0, N_tr, micro_bs):
                idx = perm[st : st + micro_bs]
                B = idx.shape[0]
                inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
                att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
                pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
                cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
                yb = tr_pack["y_true"][idx].to(device)
                hd_b = H_don_tr[idx].to(device).unsqueeze(1).expand(B, 4, d_don).reshape(B * 4, d_don)

                ctx["h_don_b"] = hd_b
                ctx["anc_pos"] = pl_b - 1

                opt.zero_grad(set_to_none=True)
                lg = model_rec(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits  # (B*4, L, V)
                # Compute differentiable mean log-prob over candidate tokens for each (b, k)
                cand_scores = []
                for bi_row in range(B * 4):
                    pl = int(pl_b[bi_row].item())
                    cl = int(cl_b[bi_row].item())
                    pred_l = lg[bi_row, pl - 1 : pl - 1 + cl].float()
                    tgt_t = inp_b[bi_row, pl : pl + cl]
                    lp = F.log_softmax(pred_l, dim=-1)[torch.arange(cl, device=device), tgt_t].mean()
                    cand_scores.append(lp)
                scores_mat = torch.stack(cand_scores, dim=0).view(B, 4)
                loss = F.cross_entropy(scores_mat * 2.0, yb)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(trans.parameters(), 1.0)
                    opt.step()
            sch.step()
    finally:
        ctx["h_don_b"] = None
        ctx["anc_pos"] = None
        for h in handles:
            h.remove()

    trans.eval()
    return trans, n_p, err


def run_exp74(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_ep = 4 if smoke else 14

    man_path = RESULTS_DIR / f"{pre}exp73_deficit_atlas_manifest.json"
    if not man_path.exists():
        raise FileNotFoundError(f"Run Exp 73 first! Missing {man_path}")
    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    all_items = json.loads((MOSAIC_CACHE_DIR / f"{pre}mosaic_items.json").read_text(encoding="utf-8"))["items"]
    wt2_text = WT2_TEST_PATH.read_text(encoding="utf-8")
    pool_map = {sp["short"]: sp for sp in manifest["pool"]}

    # Select validated cross-family transplant pairs (1 in smoke, up to 3 in full!)
    tx_pairs = manifest["selected_transplant_pairs"][: (1 if smoke else 3)]
    # Select validated Type-2 suppression targets (1 in smoke, up to 2 in full!)
    t2_targets = manifest["selected_type2_suppression_targets"][: (1 if smoke else 2)]
    logger.log(f"[Exp74] Transplant pairs={[(p['donor'], p['recipient'], p['task_name'], p['val_gap_pt']) for p in tx_pairs]}")
    logger.log(f"[Exp74] Type-2 Self-Rescue targets={[(t['model'], t['task_name'], t['val_suppression_gap_pt']) for t in t2_targets]}")

    # Group all work by recipient model so each recipient LLM is loaded ONCE in FP16!
    rec_names_needed = list(dict.fromkeys([p["recipient"] for p in tx_pairs] + [t["model"] for t in t2_targets]))
    max_peak_vram_gb = 0.0
    max_ortho_err = 0.0
    trained_metas: Dict[str, Any] = {}
    idle_profile: Dict[str, Any] = {}

    tx_results_by_pair: Dict[str, Any] = {}
    self_rescue_type2_res: Dict[str, Any] = {}
    self_rescue_type13_ctrl: Dict[str, Any] = {}

    # Seed-level aggregated vectors across transplant pairs for exact paired statistical contrasts!
    conds_74 = [
        "I0_Recipient_Unmodified",
        "I1_Additive_Steering_Exp68Style",
        "I2_Shuffled_Donor_Replacement",
        "I3_Matched_Linear_P209_SingleLayer",
        "I4_TNN3D_ExactDelta_SingleLayer",
        "I5_TNN3D_ExactDelta_PathwayBand",
        "I5_Crystallized_BFP16_Patch",
    ]
    pair_seed_acc: Dict[str, Dict[int, List[float]]] = {c: {s: [] for s in seeds} for c in conds_74}
    pair_seed_dppl: Dict[str, Dict[int, List[float]]] = {c: {s: [] for s in seeds} for c in ("I1_Additive_Steering_Exp68Style", "I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand")}
    pair_seed_self_ctrl: Dict[int, List[float]] = {s: [] for s in seeds}
    type2_seed_base: Dict[int, List[float]] = {s: [] for s in seeds}
    type2_seed_rescue: Dict[int, List[float]] = {s: [] for s in seeds}
    patch_kbs: List[float] = []
    patch_speedups: List[float] = []

    for rec_short in rec_names_needed:
        rec_spec = pool_map[rec_short]
        model_rec, tok_rec, load_gb = load_llm_fp16_offline(rec_spec, DEVICE)
        max_peak_vram_gb = max(max_peak_vram_gb, load_gb)
        band_blocks = _band_block_indices(rec_spec["n_layers"])
        single_slot = min(1, len(band_blocks) - 1)
        wt2_base_ppl = eval_clean_wikitext2_ppl_with_hooks(model_rec, tok_rec, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
        rec_cache = np.load(_cache_npz(rec_short, smoke))

        # --- Part A: Cross-Model Exact-Delta Subspace Transplantation for pairs targeting `rec_short` ---
        for p_info in [p for p in tx_pairs if p["recipient"] == rec_short]:
            don_short = p_info["donor"]
            tid = int(p_info["task_id"])
            tname = p_info["task_name"]
            pkey = f"{don_short}_to_{rec_short}_{tname}"

            tr_items = [it for it in all_items if it["task_id"] == tid and it["split"] == "train"]
            te_items = [it for it in all_items if it["task_id"] == tid and it["split"] == "test"]
            tr_ids = [it["id"] for it in tr_items]
            te_ids = [it["id"] for it in te_items]

            don_cache = np.load(_cache_npz(don_short, smoke))
            # Denoise donor's [75%, 100%] anchor hidden states via train-split isotropic SVD (ZERO logits, ZERO test leakage!)
            don_tr_raw = np.concatenate([don_cache["h_anchors"][tr_ids, 3, :], don_cache["h_anchors"][tr_ids, 4, :]], axis=-1)
            don_te_raw = np.concatenate([don_cache["h_anchors"][te_ids, 3, :], don_cache["h_anchors"][te_ids, 4, :]], axis=-1)
            H_don_tr, H_don_te = project_donor_states_svd(don_tr_raw, don_te_raw, max_dim=24)
            H_don_te_shuf = H_don_te[torch.roll(torch.arange(len(te_ids)), shifts=max(1, len(te_ids) // 3))]

            # Recipient's OWN mid-layer (50%+75% depth) state for Type-1/3 Self-Rescue control comparison!
            sf_tr_raw = np.concatenate([rec_cache["h_anchors"][tr_ids, 2, :], rec_cache["h_anchors"][tr_ids, 3, :]], axis=-1)
            sf_te_raw = np.concatenate([rec_cache["h_anchors"][te_ids, 2, :], rec_cache["h_anchors"][te_ids, 3, :]], axis=-1)
            H_self_tr, H_self_te = project_donor_states_svd(sf_tr_raw, sf_te_raw, max_dim=24)

            h_task_bands, h_wt2_bands = _extract_recipient_band_states(model_rec, tok_rec, tr_items, band_blocks, wt2_text, DEVICE)
            unemb_tr = _extract_train_candidate_unemb_dirs(model_rec, tok_rec, tr_items)
            y_reg_t = torch.tensor([int(it["reg_carry_state"]) * 8 + int(it["reg_op_a"]) for it in tr_items], dtype=torch.long)

            U_bands: List[torch.Tensor] = []
            z_stats: List[Tuple[torch.Tensor, torch.Tensor]] = []
            gates: List[HGv4DomainGate] = []
            for bi in range(len(band_blocks)):
                U_b, o_err = build_orthonormal_register_basis(h_task_bands[bi], y_reg_t, rank_r=RANK_R_74, unemb_dirs=unemb_tr)
                max_ortho_err = max(max_ortho_err, o_err)
                U_d = U_b.to(DEVICE)
                U_bands.append(U_d)
                z_tr_b = torch.matmul(h_task_bands[bi].to(DEVICE).float(), U_d)
                z_stats.append((z_tr_b.mean(dim=0).detach(), z_tr_b.std(dim=0).clamp(min=0.05).detach()))
                g_b = HGv4DomainGate(rec_spec["hidden_size"]).to(DEVICE)
                g_b.calibrate(h_task_bands[bi].to(DEVICE), h_wt2_bands[bi].to(DEVICE))
                gates.append(g_b)

            tr_pack = _prebuild_train_cand_tensors(tok_rec, tr_items, DEVICE)
            i0_eval = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, None)
            i0_acc = float(i0_eval["cand_acc_pct"])

            def _run_pair_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
                out_s: Dict[str, Any] = {
                    "I0_Recipient_Unmodified": {"cand_acc_pct": i0_acc, "greedy_acc_pct": float(i0_eval["greedy_acc_pct"]), "wt2_ppl": wt2_base_ppl, "wt2_delta_ppl": 0.0}
                }
                H_don_te_d = H_don_te.to(DEVICE)
                H_don_shuf_d = H_don_te_shuf.to(DEVICE)
                # Representative donor mean for WikiText-2 out-of-domain Do-No-Harm hook check
                hd_wt2_ref = H_don_tr.mean(dim=0, keepdim=True).to(DEVICE)

                for var in ("I1_Additive_Steering_Exp68Style", "I3_Matched_Linear_P209_SingleLayer", "I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand"):
                    tr_mod, n_p, err = _train_translator_live_frozen_llm(
                        var, model_rec, tr_pack, H_don_tr, U_bands, z_stats, gates, band_blocks,
                        seed=sd, device=DEVICE, n_epochs=n_ep, micro_bs=(3 if rec_spec["est_params_b"] >= 2.0 else 6),
                    )
                    trained_metas[f"{pkey}/{var}"] = {"params": n_p, "param_err_pct": round(err, 4)}

                    def _make_eval_hooks(hd_src: torch.Tensor, use_patch: Any = None):
                        hlist = []
                        if var == "I1_Additive_Steering_Exp68Style":
                            hlist.append((band_blocks[single_slot], lambda ha, iids: tr_mod(hd_src[iids], ha)))
                        elif var == "I3_Matched_Linear_P209_SingleLayer":
                            zm_s, zs_s = z_stats[single_slot]
                            hlist.append((band_blocks[single_slot], lambda ha, iids: exact_delta_subspace_replace(ha, U_bands[single_slot], tr_mod(hd_src[iids]), torch.ones((ha.shape[0], 1), device=ha.device), zm_s, zs_s)))
                        elif var == "I4_TNN3D_ExactDelta_SingleLayer":
                            zm_s, zs_s = z_stats[single_slot]
                            hlist.append((band_blocks[single_slot], lambda ha, iids: exact_delta_subspace_replace(ha, U_bands[single_slot], tr_mod(hd_src[iids])[0][:, 0, :], gates[single_slot](ha), zm_s, zs_s)))
                        else:
                            for bi in range(len(band_blocks)):
                                def _mk_fn(bsl):
                                    zm_b, zs_b = z_stats[bsl]
                                    if use_patch is not None:
                                        return lambda ha, iids: exact_delta_subspace_replace(ha, U_bands[bsl], apply_solid_patch(use_patch, hd_src[iids])[:, bsl, :], gates[bsl](ha), zm_b, zs_b)
                                    return lambda ha, iids: exact_delta_subspace_replace(ha, U_bands[bsl], tr_mod(hd_src[iids])[0][:, bsl, :], gates[bsl](ha), zm_b, zs_b)
                                hlist.append((band_blocks[bi], _mk_fn(bi)))
                        return hlist

                    ev = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, _make_eval_hooks(H_don_te_d))
                    # Clean WikiText-2 Do-No-Harm check on I1, I4, I5!
                    wt2_p = wt2_base_ppl
                    if var in ("I1_Additive_Steering_Exp68Style", "I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand"):
                        wt2_hooks = []
                        if var == "I1_Additive_Steering_Exp68Style":
                            wt2_hooks.append((band_blocks[single_slot], lambda ha: tr_mod(hd_wt2_ref.expand(ha.shape[0], -1), ha)))
                        elif var == "I4_TNN3D_ExactDelta_SingleLayer":
                            zm_s, zs_s = z_stats[single_slot]
                            wt2_hooks.append((band_blocks[single_slot], lambda ha: exact_delta_subspace_replace(ha, U_bands[single_slot], tr_mod(hd_wt2_ref.expand(ha.shape[0], -1))[0][:, 0, :], gates[single_slot](ha), zm_s, zs_s)))
                        else:
                            for bi in range(len(band_blocks)):
                                def _mk_w(bsl):
                                    zm_b, zs_b = z_stats[bsl]
                                    return lambda ha: exact_delta_subspace_replace(ha, U_bands[bsl], tr_mod(hd_wt2_ref.expand(ha.shape[0], -1))[0][:, bsl, :], gates[bsl](ha), zm_b, zs_b)
                                wt2_hooks.append((band_blocks[bi], _mk_w(bi)))
                        wt2_p = eval_clean_wikitext2_ppl_with_hooks(model_rec, tok_rec, wt2_text, DEVICE, wt2_hooks, n_chunks=6 if smoke else 12)

                    out_s[var] = {
                        "cand_acc_pct": float(ev["cand_acc_pct"]),
                        "greedy_acc_pct": float(ev["greedy_acc_pct"]),
                        "wt2_ppl": wt2_p,
                        "wt2_delta_ppl": round(wt2_p - wt2_base_ppl, 4),
                    }

                    if var == "I5_TNN3D_ExactDelta_PathwayBand":
                        # I2: Shuffled Donor Control (exact same trained I5 translator!)
                        ev_sh = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, _make_eval_hooks(H_don_shuf_d))
                        out_s["I2_Shuffled_Donor_Replacement"] = {
                            "cand_acc_pct": float(ev_sh["cand_acc_pct"]),
                            "greedy_acc_pct": float(ev_sh["greedy_acc_pct"]),
                        }
                        # Exp 69A-style Crystallized Solid <100 KB BFP16-TMR Patch + Latency Speedup!
                        patch = tr_mod.crystallize_to_bfp16_solid_patch(H_don_tr.to(DEVICE))
                        ev_pt = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, _make_eval_hooks(H_don_te_d, use_patch=patch))
                        # Time Dynamic TNN vs Crystallized Solid Patch
                        hd_bench = H_don_te_d[:16]
                        for _ in range(5):
                            _ = tr_mod(hd_bench)
                            _ = apply_solid_patch(patch, hd_bench)
                        if DEVICE.type == "cuda":
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        for _ in range(60):
                            _ = tr_mod(hd_bench)
                        if DEVICE.type == "cuda":
                            torch.cuda.synchronize()
                        dyn_ms = (time.perf_counter() - t0) * 1000.0 / 60.0
                        t1 = time.perf_counter()
                        for _ in range(60):
                            _ = apply_solid_patch(patch, hd_bench)
                        if DEVICE.type == "cuda":
                            torch.cuda.synchronize()
                        sol_ms = (time.perf_counter() - t1) * 1000.0 / 60.0
                        out_s["I5_Crystallized_BFP16_Patch"] = {
                            "cand_acc_pct": float(ev_pt["cand_acc_pct"]),
                            "greedy_acc_pct": float(ev_pt["greedy_acc_pct"]),
                            "patch_kb": float(patch["patch_kb"]),
                            "dynamic_ms": round(dyn_ms, 4),
                            "solid_ms": round(sol_ms, 4),
                            "speedup_x": round(dyn_ms / max(1e-4, sol_ms), 3),
                        }
                    del tr_mod

                # Control: Intra-Model Self-Rescue on this SAME Type-1/3 deficit task (ZERO External Donor!)
                tr_self, _, _ = _train_translator_live_frozen_llm(
                    "I5_TNN3D_ExactDelta_PathwayBand", model_rec, tr_pack, H_self_tr, U_bands, z_stats, gates, band_blocks,
                    seed=sd + 740, device=DEVICE, n_epochs=n_ep, micro_bs=(3 if rec_spec["est_params_b"] >= 2.0 else 6),
                )
                H_self_te_d = H_self_te.to(DEVICE)
                h_self_hooks = []
                for bi in range(len(band_blocks)):
                    def _mk_sf(bsl):
                        zm_b, zs_b = z_stats[bsl]
                        return lambda ha, iids: exact_delta_subspace_replace(ha, U_bands[bsl], tr_self(H_self_te_d[iids])[0][:, bsl, :], gates[bsl](ha), zm_b, zs_b)
                    h_self_hooks.append((band_blocks[bi], _mk_sf(bi)))
                ev_sf = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, h_self_hooks)
                out_s["SelfRescue_NoDonor_Control"] = {"cand_acc_pct": float(ev_sf["cand_acc_pct"])}
                del tr_self
                return out_s

            ckpt = RESULTS_DIR / f"{pre}exp74_pair_{pkey}.json"
            raw_p = run_resumable_seeds(ckpt, {"pair": p_info, "i0_acc": i0_acc, "wt2_base_ppl": wt2_base_ppl}, seeds, _run_pair_seed, logger=logger, label=f"Exp74/{pkey}")

            # Populate pair summary & aggregate seed vectors
            ps: Dict[str, Any] = {"pair": p_info, "wt2_base_ppl": wt2_base_ppl, "conditions": {}}
            for c in conds_74:
                accs = [float(raw_p["seeds"][str(s)][c]["cand_acc_pct"]) for s in seeds]
                ps["conditions"][c] = {"cand_acc_pct": describe_series(accs)}
                for s, a in zip(seeds, accs):
                    pair_seed_acc[c][s].append(a)
                if c in pair_seed_dppl:
                    dps = [float(raw_p["seeds"][str(s)][c]["wt2_delta_ppl"]) for s in seeds]
                    ps["conditions"][c]["wt2_delta_ppl"] = describe_series(dps)
                    for s, dp in zip(seeds, dps):
                        pair_seed_dppl[c][s].append(dp)
            sf_accs = [float(raw_p["seeds"][str(s)]["SelfRescue_NoDonor_Control"]["cand_acc_pct"]) for s in seeds]
            ps["SelfRescue_NoDonor_Control"] = describe_series(sf_accs)
            for s, a in zip(seeds, sf_accs):
                pair_seed_self_ctrl[s].append(a)
            for s in seeds:
                patch_kbs.append(float(raw_p["seeds"][str(s)]["I5_Crystallized_BFP16_Patch"]["patch_kb"]))
                patch_speedups.append(float(raw_p["seeds"][str(s)]["I5_Crystallized_BFP16_Patch"]["speedup_x"]))
            tx_results_by_pair[pkey] = ps

            # Record trained_metas & bit-exact CUDA Graph check once on first pair
            if not idle_profile:
                hd_cg = H_don_te[:16].to(DEVICE)
                for cg_var in ("I3_Matched_Linear_P209_SingleLayer", "I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand"):
                    nb_cg = len(band_blocks) if cg_var == "I5_TNN3D_ExactDelta_PathwayBand" else 1
                    mc, n_pc, err_c = build_exp74_translator(cg_var, H_don_tr.shape[1], rec_spec["hidden_size"], RANK_R_74, nb_cg, TARGET_PARAMS_74)
                    trained_metas[f"CG/{cg_var}"] = {"params": n_pc, "param_err_pct": round(err_c, 4)}
                    mc.to(DEVICE).eval()
                    fn_cg = (lambda mm, inp: mm(inp)) if cg_var == "I3_Matched_Linear_P209_SingleLayer" else (lambda mm, inp: mm(inp)[0])
                    idle_profile[cg_var] = profile_idle_gpu_model(mc, hd_cg, forward_fn=fn_cg, n_warmup=5, n_iters=20, try_cudagraph=True)
                    del mc

        # --- Part B: Type-2 Output Suppression Intra-Model Self-Unsuppression (ZERO External Donor!) ---
        for t2 in [t for t in t2_targets if t["model"] == rec_short]:
            tid = int(t2["task_id"])
            tname = t2["task_name"]
            tkey = f"{rec_short}_{tname}"
            tr_items = [it for it in all_items if it["task_id"] == tid and it["split"] == "train"]
            te_items = [it for it in all_items if it["task_id"] == tid and it["split"] == "test"]
            tr_ids = [it["id"] for it in tr_items]
            te_ids = [it["id"] for it in te_items]

            # ZERO external donor: read from THIS SAME model's 50%+75% mid-layer -> write into late band (85%-92%)!
            mid_tr_raw = np.concatenate([rec_cache["h_anchors"][tr_ids, 2, :], rec_cache["h_anchors"][tr_ids, 3, :]], axis=-1)
            mid_te_raw = np.concatenate([rec_cache["h_anchors"][te_ids, 2, :], rec_cache["h_anchors"][te_ids, 3, :]], axis=-1)
            H_mid_tr, H_mid_te = project_donor_states_svd(mid_tr_raw, mid_te_raw, max_dim=24)
            late_blocks = [max(band_blocks[-1] - 1, 1), band_blocks[-1]]
            late_blocks = sorted(list(dict.fromkeys(late_blocks)))

            h_task_b, h_wt2_b = _extract_recipient_band_states(model_rec, tok_rec, tr_items, late_blocks, wt2_text, DEVICE)
            unemb_t2 = _extract_train_candidate_unemb_dirs(model_rec, tok_rec, tr_items)
            y_reg_t2 = torch.tensor([int(it["reg_carry_state"]) * 8 + int(it["reg_op_a"]) for it in tr_items], dtype=torch.long)
            U_late, z_late, g_late = [], [], []
            for bi in range(len(late_blocks)):
                U_b, o_err = build_orthonormal_register_basis(h_task_b[bi], y_reg_t2, rank_r=RANK_R_74, unemb_dirs=unemb_t2)
                max_ortho_err = max(max_ortho_err, o_err)
                U_d = U_b.to(DEVICE)
                U_late.append(U_d)
                z_tr_l = torch.matmul(h_task_b[bi].to(DEVICE).float(), U_d)
                z_late.append((z_tr_l.mean(dim=0).detach(), z_tr_l.std(dim=0).clamp(min=0.05).detach()))
                gb = HGv4DomainGate(rec_spec["hidden_size"]).to(DEVICE)
                gb.calibrate(h_task_b[bi].to(DEVICE), h_wt2_b[bi].to(DEVICE))
                g_late.append(gb)

            tr_pack = _prebuild_train_cand_tensors(tok_rec, tr_items, DEVICE)
            base_acc = float(score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, None)["cand_acc_pct"])

            def _run_t2_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
                tr_sr, _, _ = _train_translator_live_frozen_llm(
                    "I5_TNN3D_ExactDelta_PathwayBand", model_rec, tr_pack, H_mid_tr, U_late, z_late, g_late, late_blocks,
                    seed=sd + 880, device=DEVICE, n_epochs=n_ep, micro_bs=(3 if rec_spec["est_params_b"] >= 2.0 else 6),
                )
                H_mid_te_d = H_mid_te.to(DEVICE)
                h_sr = []
                for bi in range(len(late_blocks)):
                    def _mk_t2(bsl):
                        zm_l, zs_l = z_late[bsl]
                        return lambda ha, iids: exact_delta_subspace_replace(ha, U_late[bsl], tr_sr(H_mid_te_d[iids])[0][:, bsl, :], g_late[bsl](ha), zm_l, zs_l)
                    h_sr.append((late_blocks[bi], _mk_t2(bi)))
                ev_sr = score_candidates_with_live_hooks(model_rec, tok_rec, te_items, DEVICE, h_sr)
                del tr_sr
                return {"base_acc_pct": base_acc, "self_rescue_acc_pct": float(ev_sr["cand_acc_pct"])}

            ckpt_t2 = RESULTS_DIR / f"{pre}exp74_type2_selfrescue_{tkey}.json"
            raw_t2 = run_resumable_seeds(ckpt_t2, {"target": t2}, seeds, _run_t2_seed, logger=logger, label=f"Exp74/Type2/{tkey}")
            sr_accs = [float(raw_t2["seeds"][str(s)]["self_rescue_acc_pct"]) for s in seeds]
            self_rescue_type2_res[tkey] = {
                "target": t2,
                "base_acc_pct": base_acc,
                "self_rescue_acc_pct": describe_series(sr_accs),
            }
            for s, a in zip(seeds, sr_accs):
                type2_seed_base[s].append(base_acc)
                type2_seed_rescue[s].append(a)

        peak_rec = float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0
        max_peak_vram_gb = max(max_peak_vram_gb, peak_rec)
        unload_llm(model_rec)
        del model_rec
        del tok_rec

    # Aggregate seed-averaged vectors across all evaluated pairs for Holm/TOST scorecard!
    agg_acc = {c: [float(np.mean(pair_seed_acc[c][s])) for s in seeds] for c in conds_74}
    agg_dppl = {c: [float(np.mean(pair_seed_dppl[c][s])) for s in seeds] for c in pair_seed_dppl}
    agg_sf_ctrl = [float(np.mean(pair_seed_self_ctrl[s])) for s in seeds]
    agg_t2_base = [float(np.mean(type2_seed_base[s])) for s in seeds] if type2_seed_base[seeds[0]] else [0.0] * len(seeds)
    agg_t2_resc = [float(np.mean(type2_seed_rescue[s])) for s in seeds] if type2_seed_rescue[seeds[0]] else [0.0] * len(seeds)

    contrasts = {
        "Acc_I5Pathway_vs_I0Unmodified": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_acc["I0_Recipient_Unmodified"], tost_margin=1.0),
        "Acc_I5Pathway_vs_I1Additive": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_acc["I1_Additive_Steering_Exp68Style"], tost_margin=1.0),
        "Acc_I5Pathway_vs_I2ShuffledDonor": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_acc["I2_Shuffled_Donor_Replacement"], tost_margin=1.0),
        "Acc_I5Pathway_vs_I3LinearP209": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_acc["I3_Matched_Linear_P209_SingleLayer"], tost_margin=1.0),
        "Acc_I5Pathway_vs_I4SingleLayer": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_acc["I4_TNN3D_ExactDelta_SingleLayer"], tost_margin=1.0),
        "Acc_I4SingleLayer_vs_I1Additive": paired_test_v8(agg_acc["I4_TNN3D_ExactDelta_SingleLayer"], agg_acc["I1_Additive_Steering_Exp68Style"], tost_margin=1.0),
        "WT2_DeltaPPL_I5_TOST015": paired_test_v8(agg_dppl["I5_TNN3D_ExactDelta_PathwayBand"], [0.0] * len(seeds), tost_margin=0.15),
        "CrystallizedPatch_vs_DynamicI5_TOST2": paired_test_v8(agg_acc["I5_Crystallized_BFP16_Patch"], agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], tost_margin=2.0),
        "Type2_SelfRescue_vs_Base": paired_test_v8(agg_t2_resc, agg_t2_base, tost_margin=1.0),
        "Type13_ExternalI5_vs_SelfRescueCtrl": paired_test_v8(agg_acc["I5_TNN3D_ExactDelta_PathwayBand"], agg_sf_ctrl, tost_margin=1.0),
    }
    add_holm(contrasts)

    summary = {
        "experiment": "exp74_exact_delta_subspace_transplant_and_self_rescue",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": bool(smoke),
        "n_seeds": len(seeds),
        "max_peak_vram_gb": round(max_peak_vram_gb, 3),
        "max_basis_ortho_err": float(max_ortho_err),
        "crystallized_patch_mean_kb": round(float(np.mean(patch_kbs)), 2) if patch_kbs else 0.0,
        "crystallized_patch_mean_speedup_x": round(float(np.mean(patch_speedups)), 3) if patch_speedups else 1.0,
        "trained_metas": trained_metas,
        "pooled_conditions": {c: describe_series(agg_acc[c]) for c in conds_74},
        "pooled_wt2_delta_ppl": {c: describe_series(agg_dppl[c]) for c in agg_dppl},
        "pooled_self_rescue_type13_ctrl": describe_series(agg_sf_ctrl),
        "pooled_self_rescue_type2": {
            "base": describe_series(agg_t2_base),
            "self_rescue": describe_series(agg_t2_resc),
        },
        "transplant_pairs": tx_results_by_pair,
        "type2_self_rescue_targets": self_rescue_type2_res,
        "contrasts": contrasts,
        "idle_gpu_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp74_exact_delta_subspace_transplant_and_self_rescue.json", summary)

    if do_plot:
        fig, axes = plt.subplots(2, 3, figsize=(17.4, 9.8), dpi=300)
        # (a) Pooled 6-Condition Live Hook Accuracy + Crystallized Patch
        ax = axes[0, 0]
        short_c = ["I0 Base", "I1 Add", "I2 Shuf", "I3 Lin", "I4 1L-3D", "I5 Band", "I5 Solid"]
        cols_c = ["#7F7F7F", "#C44E52", "#B56576", "#DD8452", "#4C72B0", "#2CA02C", "#1B9E77"]
        xc = np.arange(len(conds_74))
        ax.bar(xc, [summary["pooled_conditions"][c]["mean"] for c in conds_74], yerr=[summary["pooled_conditions"][c]["sd"] for c in conds_74], capsize=3, color=cols_c)
        ax.set_xticks(xc); ax.set_xticklabels(short_c, fontsize=7.6, rotation=15); ax.set_ylim(0, 108)
        ax.set_ylabel("Live Frozen-LLM Test Acc (%)"); ax.set_title("(a) Exact-Delta P209 Live Transplant (I0-I5)")
        ax.grid(axis="y", alpha=0.3)

        # (b) Clean WikiText-2 Do-No-Harm Delta PPL
        ax = axes[0, 1]
        wk = ["I1_Additive_Steering_Exp68Style", "I4_TNN3D_ExactDelta_SingleLayer", "I5_TNN3D_ExactDelta_PathwayBand"]
        ax.bar([0, 1, 2], [summary["pooled_wt2_delta_ppl"][k]["mean"] for k in wk], color=["#C44E52", "#4C72B0", "#2CA02C"])
        ax.axhline(0.0, color="black", linewidth=0.8)
        ax.set_xticks([0, 1, 2]); ax.set_xticklabels(["I1 Additive\n(No Gate)", "I4 1L-3D\n(+HGv4)", "I5 Band\n(+HGv4)"], fontsize=8)
        ax.set_ylabel("Clean WikiText-2 Delta PPL (0 = Safe)"); ax.set_title("(b) HGv4 Clean PPL Non-Regression")
        ax.grid(axis="y", alpha=0.3)

        # (c) Causal Taxonomy Test: Type-2 Self-Rescue vs Type-1/3 External Donor Need
        ax = axes[0, 2]
        ax.bar([0, 1, 2, 3], [
            summary["pooled_self_rescue_type2"]["base"]["mean"],
            summary["pooled_self_rescue_type2"]["self_rescue"]["mean"],
            summary["pooled_self_rescue_type13_ctrl"]["mean"],
            summary["pooled_conditions"]["I5_TNN3D_ExactDelta_PathwayBand"]["mean"],
        ], color=["#7F7F7F", "#2CA02C", "#DD8452", "#4C72B0"])
        ax.set_xticks([0, 1, 2, 3]); ax.set_xticklabels(["Type-2\nBase", "Type-2\nSelf-Rescue", "Type-1/3\nSelf-Rescue", "Type-1/3\nExt I5"], fontsize=7.8)
        ax.set_ylim(0, 108); ax.set_ylabel("Live Test Acc (%)"); ax.set_title("(c) Type-2 Self-Rescue vs Type-1/3 Donor")
        ax.grid(axis="y", alpha=0.3)

        # (d) Per-Pair Transplant Gains (I0 vs I1 vs I5)
        ax = axes[1, 0]
        pkeys = list(tx_results_by_pair.keys())
        xp = np.arange(len(pkeys))
        ax.bar(xp - 0.24, [tx_results_by_pair[k]["conditions"]["I0_Recipient_Unmodified"]["cand_acc_pct"]["mean"] for k in pkeys], 0.22, color="#7F7F7F", label="I0 Base")
        ax.bar(xp, [tx_results_by_pair[k]["conditions"]["I1_Additive_Steering_Exp68Style"]["cand_acc_pct"]["mean"] for k in pkeys], 0.22, color="#C44E52", label="I1 Additive")
        ax.bar(xp + 0.24, [tx_results_by_pair[k]["conditions"]["I5_TNN3D_ExactDelta_PathwayBand"]["cand_acc_pct"]["mean"] for k in pkeys], 0.22, color="#2CA02C", label="I5 ExactDelta")
        ax.set_xticks(xp); ax.set_xticklabels([k.replace("_to_", "->")[:22] for k in pkeys], fontsize=7.2, rotation=15)
        ax.set_ylim(0, 108); ax.set_ylabel("Live Test Acc (%)"); ax.set_title("(d) Cross-Family Pair Breakdown")
        ax.legend(fontsize=7.2); ax.grid(axis="y", alpha=0.3)

        # (e) Crystallized <100 KB Solid Patch Fidelity & Speedup
        ax = axes[1, 1]
        ax.bar([0, 1], [summary["crystallized_patch_mean_kb"], summary["crystallized_patch_mean_speedup_x"] * 10.0], color=["#4C72B0", "#2CA02C"])
        ax.set_xticks([0, 1]); ax.set_xticklabels([f"BFP16 Patch\n({summary['crystallized_patch_mean_kb']:.1f} KB)", f"Speedup x10\n({summary['crystallized_patch_mean_speedup_x']:.2f}x)"])
        ax.set_ylabel("Size (KB) / Speedup x10"); ax.set_title("(e) Exp 69A Crystallized <100 KB Patch")
        ax.grid(axis="y", alpha=0.3)

        # (f) Idle-GPU Bit-Exact CUDA Graph Latency
        ax = axes[1, 2]
        ik = list(idle_profile.keys())
        ax.bar(np.arange(len(ik)), [idle_profile[k]["cudagraph_ms"] for k in ik], color=["#DD8452", "#4C72B0", "#2CA02C"][: len(ik)])
        ax.set_xticks(np.arange(len(ik))); ax.set_xticklabels(["I3 Lin", "I4 1L-3D", "I5 Band"][: len(ik)], fontsize=8.2)
        ax.set_ylabel("CUDA Graph Latency (ms)"); ax.set_title("(f) Bit-Exact CUDA Graph Verification")
        ax.grid(axis="y", alpha=0.3)

        fig.suptitle(
            f"Exp 74: Live Frozen-LLM Exact-Delta P209 Subspace Transplant & Type-2 Self-Rescue (I0={summary['pooled_conditions']['I0_Recipient_Unmodified']['mean']:.1f}% -> I5={summary['pooled_conditions']['I5_TNN3D_ExactDelta_PathwayBand']['mean']:.1f}%)",
            fontsize=11.6, fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.95])
        fig.savefig(FIGURES_DIR / f"{pre}exp74_exact_delta_subspace_transplant_and_self_rescue.png", dpi=300)
        fig.savefig(FIGURES_DIR / f"{pre}exp74_exact_delta_subspace_transplant_and_self_rescue.pdf")
        plt.close(fig)

    logger.log(
        f"[Exp74 DONE] I0={summary['pooled_conditions']['I0_Recipient_Unmodified']['mean']:.2f}% "
        f"I1_Add={summary['pooled_conditions']['I1_Additive_Steering_Exp68Style']['mean']:.2f}% "
        f"I2_Shuf={summary['pooled_conditions']['I2_Shuffled_Donor_Replacement']['mean']:.2f}% "
        f"I5_Band={summary['pooled_conditions']['I5_TNN3D_ExactDelta_PathwayBand']['mean']:.2f}% "
        f"(WT2 dPPL={summary['pooled_wt2_delta_ppl']['I5_TNN3D_ExactDelta_PathwayBand']['mean']:+.4f}, Patch={summary['crystallized_patch_mean_kb']:.1f}KB) | "
        f"Type2 SelfRescue={summary['pooled_self_rescue_type2']['base']['mean']:.2f}%->{summary['pooled_self_rescue_type2']['self_rescue']['mean']:.2f}%"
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
    logger = MarathonLogger(EXP74_LOG)
    run_exp74(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
