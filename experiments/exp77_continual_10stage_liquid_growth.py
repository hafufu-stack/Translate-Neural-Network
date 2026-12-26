"""
Experiment 77 (Part XVIII / TNN-XVIII "Liquid Growth"):
Task-ID-Free 10-Stage Continual Mitotic Adaptation on Frozen LLMs (`Qwen2.5-0.5B` & `gpt2`, n=8 seeds).

Sequentially adapts a 100% frozen base LLM across 10 diverse stages (5 fictional-world fact batches +
5 structured skill/Rosetta/Mirror-World/register/mod-4 rules) with ZERO raw-data replay and ZERO Task-ID
at test time, comparing 6 matched methods:
  1. C1_Sequential_LoRA             (single LoRA sequentially overwritten -> catastrophic forgetting)
  2. C2_EWC_Regularized_LoRA        (diagonal empirical Fisher EWC continual LoRA)
  3. C3_Additive_Steering_Bank      (unprotected sequential additive steering bank)
  4. C4_CoordFree_Gated_AdapterBank (Task-ID-free non-orthogonal gated adapter bank, no HGv4 deadband)
  5. C5_LiquidGrowth_Nullspace_TNN  (PROPOSED: inertial-asymmetry mitotic tile spawn + clean WT2 &
                                     past-key nullspace projection + Exact-Delta + HGv4 deadband)
  6. C6_Oracle_TaskID_Separate_LoRA (upper-bound reference cheating with ground-truth stage_id!)
"""
import argparse
import copy
import datetime
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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
    count_params,
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v16_mosaic.llm_pool_offline import (
    _encode_prompt_and_candidate,
    eval_clean_wikitext2_ppl_with_hooks,
    get_transformer_blocks,
    load_llm_fp16_offline,
    score_candidates_with_live_hooks,
    unload_llm,
)
from src.tnn_v17_liquid_growth import (
    WT2_TEST_PATH,
    compute_cand_ce_loss,
    get_cached_llm_spec,
    prebuild_cand_pack,
)
from src.tnn_v17_liquid_growth.datasets_v17 import build_10stage_continual_stream
from src.tnn_v17_liquid_growth.nullspace_liquid_growth import (
    AdditiveSteeringUnit,
    CoordFreeGatedAdapterBank,
    LiquidGrowthNullspaceTNN,
    LowRankResidualAdapter,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP77_LOG = RESULTS_DIR / "exp77_continual_10stage_liquid_growth.log"

METHODS_77 = [
    "C1_Sequential_LoRA",
    "C2_EWC_Regularized_LoRA",
    "C3_Additive_Steering_Bank",
    "C4_CoordFree_Gated_AdapterBank",
    "C5_LiquidGrowth_Nullspace_TNN",
    "C6_Oracle_TaskID_Separate_LoRA",
]
SHORT_77 = {
    "C1_Sequential_LoRA": "C1 SeqLoRA",
    "C2_EWC_Regularized_LoRA": "C2 EWC-LoRA",
    "C3_Additive_Steering_Bank": "C3 AddBank",
    "C4_CoordFree_Gated_AdapterBank": "C4 CF-Bank",
    "C5_LiquidGrowth_Nullspace_TNN": "C5 LiqNull",
    "C6_Oracle_TaskID_Separate_LoRA": "C6 Oracle",
}


@torch.inference_mode()
def _extract_anchor_states_at_layer(
    model: nn.Module, tok: Any, items: List[Dict[str, Any]], block_idx: int, device: torch.device
) -> torch.Tensor:
    blocks = get_transformer_blocks(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    buf: List[torch.Tensor] = []
    cur = {"pos": None}

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        pos = cur["pos"]
        if pos is not None:
            ar = torch.arange(hs.shape[0], device=hs.device)
            buf.append(hs[ar, pos].detach().float().cpu())

    h = blocks[block_idx].register_forward_hook(_hk)
    try:
        plists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in items]
        for st in range(0, len(plists), 16):
            sub = plists[st : st + 16]
            B = len(sub)
            ml = max(len(x) for x in sub)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, ml), dtype=torch.long, device=device)
            pos = torch.zeros((B,), dtype=torch.long, device=device)
            for j, ids in enumerate(sub):
                inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[j, : len(ids)] = 1
                pos[j] = len(ids) - 1
            cur["pos"] = pos
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        cur["pos"] = None
        h.remove()
    return torch.cat(buf, dim=0)


@torch.inference_mode()
def _extract_wt2_cal_states(
    model: nn.Module, tok: Any, wt2_text: str, block_idx: int, device: torch.device
) -> torch.Tensor:
    blocks = get_transformer_blocks(model)
    buf: List[torch.Tensor] = []

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        buf.append(hs.reshape(-1, hs.shape[-1]).detach().float().cpu())

    h = blocks[block_idx].register_forward_hook(_hk)
    try:
        # Disjoint tail slice of WikiText-2 text (zero overlap with front test PPL chunks!)
        cal_txt = wt2_text[45000:95000] if len(wt2_text) > 55000 else wt2_text[-25000:]
        ids = tok.encode(cal_txt, add_special_tokens=False)
        n_c = min(8, max(1, len(ids) // 64))
        wt = torch.tensor(ids[: n_c * 64], dtype=torch.long, device=device).view(n_c, 64)
        _ = model(input_ids=wt, use_cache=False)
    finally:
        h.remove()
    return torch.cat(buf, dim=0)[:512]


@torch.no_grad()
def _extract_stage_unemb_dirs(model: nn.Module, tok: Any, tr_items: List[Dict[str, Any]]) -> Optional[torch.Tensor]:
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


def _train_module_on_stage(
    model: nn.Module,
    block_idx: int,
    apply_fn,
    params_to_opt: List[nn.Parameter],
    tr_pack: Dict[str, Any],
    device: torch.device,
    n_epochs: int = 10,
    lr: float = 4e-3,
    micro_bs: int = 6,
    ewc_state: Optional[Dict[str, Any]] = None,
    ewc_lambda: float = 250.0,
) -> None:
    blocks = get_transformer_blocks(model)
    opt = torch.optim.AdamW(params_to_opt, lr=lr, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))
    ctx = {"anc_pos": None}

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        pos = ctx["anc_pos"]
        if pos is None:
            return out
        ar = torch.arange(hs.shape[0], device=hs.device)
        h_anc = hs[ar, pos].float()
        h_new = apply_fn(h_anc)
        hs_o = hs.clone()
        hs_o[ar, pos] = h_new.to(dtype=hs.dtype)
        return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o

    handle = blocks[block_idx].register_forward_hook(_hk)
    N = tr_pack["inp"].shape[0]
    try:
        for _ in range(n_epochs):
            perm = torch.randperm(N)
            for st in range(0, N, micro_bs):
                idx = perm[st : st + micro_bs]
                B = idx.shape[0]
                inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
                att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
                pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
                cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
                yb = tr_pack["y_true"][idx].to(device)
                ctx["anc_pos"] = pl_b - 1

                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits
                loss = compute_cand_ce_loss(lg, inp_b, pl_b, cl_b, yb, temp=2.0)
                if ewc_state is not None and ewc_state["fisher"]:
                    reg = torch.tensor(0.0, device=device)
                    for p, f_acc, p_old in zip(params_to_opt, ewc_state["fisher"], ewc_state["anchor"]):
                        reg = reg + (f_acc * (p - p_old).pow(2)).sum()
                    loss = loss + 0.5 * ewc_lambda * reg
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(params_to_opt, 1.0)
                    opt.step()
            sch.step()
    finally:
        ctx["anc_pos"] = None
        handle.remove()


def _accumulate_ewc_fisher(
    model: nn.Module,
    block_idx: int,
    apply_fn,
    params_list: List[nn.Parameter],
    tr_pack: Dict[str, Any],
    device: torch.device,
    ewc_state: Dict[str, Any],
) -> None:
    blocks = get_transformer_blocks(model)
    ctx = {"anc_pos": None}

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        pos = ctx["anc_pos"]
        if pos is None:
            return out
        ar = torch.arange(hs.shape[0], device=hs.device)
        h_anc = hs[ar, pos].float()
        h_new = apply_fn(h_anc)
        hs_o = hs.clone()
        hs_o[ar, pos] = h_new.to(dtype=hs.dtype)
        return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o

    handle = blocks[block_idx].register_forward_hook(_hk)
    N = tr_pack["inp"].shape[0]
    f_cur = [torch.zeros_like(p) for p in params_list]
    try:
        for st in range(0, N, 6):
            idx = torch.arange(st, min(N, st + 6))
            B = idx.shape[0]
            inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
            att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
            pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
            cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
            yb = tr_pack["y_true"][idx].to(device)
            ctx["anc_pos"] = pl_b - 1
            for p in params_list:
                p.grad = None
            lg = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits
            loss = compute_cand_ce_loss(lg, inp_b, pl_b, cl_b, yb, temp=2.0)
            if torch.isfinite(loss):
                loss.backward()
                for j, p in enumerate(params_list):
                    if p.grad is not None:
                        f_cur[j] += p.grad.detach().pow(2) * float(B) / float(max(1, N))
    finally:
        ctx["anc_pos"] = None
        handle.remove()

    if not ewc_state["fisher"]:
        ewc_state["fisher"] = f_cur
    else:
        for j in range(len(params_list)):
            ewc_state["fisher"][j] = ewc_state["fisher"][j] + f_cur[j]
    ewc_state["anchor"] = [p.detach().clone() for p in params_list]


def _run_one_model(model_short: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_ep = 6 if smoke else 12
    n_wt2_ch = 6 if smoke else 12
    stages = build_10stage_continual_stream(smoke=smoke, seed=2026)
    wt2_text = WT2_TEST_PATH.read_text(encoding="utf-8")

    spec = get_cached_llm_spec(model_short)
    model, tok, load_gb = load_llm_fp16_offline(spec, DEVICE)
    d_model = int(spec["hidden_size"])
    n_layers = int(spec["n_layers"])
    target_blk = max(1, int(round(0.75 * n_layers)) - 1)

    wt2_base_ppl = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
    h_wt2_cal = _extract_wt2_cal_states(model, tok, wt2_text, target_blk, DEVICE)

    # Pre-tokenize all 10 stages & extract frozen pre-intervention anchor states + unembedding dirs!
    tr_packs = [prebuild_cand_pack(tok, st["train"]) for st in stages]
    h_stage_trs = [_extract_anchor_states_at_layer(model, tok, st["train"], target_blk, DEVICE) for st in stages]
    unemb_stages = [_extract_stage_unemb_dirs(model, tok, st["train"]) for st in stages]
    base_stage_accs = [
        float(score_candidates_with_live_hooks(model, tok, st["test"], DEVICE, None)["cand_acc_pct"])
        for st in stages
    ]

    def _run_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        seed_res: Dict[str, Any] = {"base_mean_acc": float(np.mean(base_stage_accs))}

        for meth in METHODS_77:
            set_seed(sd + 100 * METHODS_77.index(meth))
            # Storage for `R[t][k]` = test accuracy on Stage k right after finishing Stage t (k <= t)
            diag_acc = np.zeros(10, dtype=np.float64)
            final_acc = np.zeros(10, dtype=np.float64)

            if meth == "C1_Sequential_LoRA":
                mod = LowRankResidualAdapter(d_model, rank=16).to(DEVICE)
                plist = list(mod.parameters())
                for t in range(10):
                    _train_module_on_stage(model, target_blk, mod, plist, tr_packs[t], DEVICE, n_epochs=n_ep, lr=4e-3)
                    hk = [(target_blk, lambda ha, _iids: mod(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                hk_f = [(target_blk, lambda ha, _iids: mod(ha))]
                for k in range(10):
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_f)["cand_acc_pct"])
                wt2_p = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, [(target_blk, lambda ha: mod(ha))], n_chunks=6 if smoke else 12)
                kb = round(count_params(mod) * 2.0 / 1024.0, 2)
                del mod

            elif meth == "C2_EWC_Regularized_LoRA":
                mod = LowRankResidualAdapter(d_model, rank=16).to(DEVICE)
                plist = list(mod.parameters())
                ewc_st: Dict[str, Any] = {"fisher": [], "anchor": []}
                for t in range(10):
                    _train_module_on_stage(model, target_blk, mod, plist, tr_packs[t], DEVICE, n_epochs=n_ep, lr=4e-3, ewc_state=ewc_st, ewc_lambda=300.0)
                    _accumulate_ewc_fisher(model, target_blk, mod, plist, tr_packs[t], DEVICE, ewc_st)
                    hk = [(target_blk, lambda ha, _iids: mod(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                hk_f = [(target_blk, lambda ha, _iids: mod(ha))]
                for k in range(10):
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_f)["cand_acc_pct"])
                wt2_p = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, [(target_blk, lambda ha: mod(ha))], n_chunks=6 if smoke else 12)
                kb = round(count_params(mod) * 2.0 / 1024.0, 2)
                del mod

            elif meth == "C3_Additive_Steering_Bank":
                units = nn.ModuleList()
                for t in range(10):
                    u = AdditiveSteeringUnit(d_model, rank=4).to(DEVICE)
                    for p_old in units.parameters():
                        p_old.requires_grad_(False)
                    units.append(u)
                    def _apply_c3(ha, _u=units):
                        out = ha.float()
                        for uj in _u:
                            out = out + uj.delta(ha)
                        return out
                    _train_module_on_stage(model, target_blk, _apply_c3, list(u.parameters()), tr_packs[t], DEVICE, n_epochs=n_ep, lr=4e-3)
                    hk = [(target_blk, lambda ha, _iids: _apply_c3(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                def _apply_c3_f(ha):
                    out = ha.float()
                    for uj in units:
                        out = out + uj.delta(ha)
                    return out
                hk_f = [(target_blk, lambda ha, _iids: _apply_c3_f(ha))]
                for k in range(10):
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_f)["cand_acc_pct"])
                wt2_p = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, [(target_blk, lambda ha: _apply_c3_f(ha))], n_chunks=6 if smoke else 12)
                kb = round(count_params(units) * 2.0 / 1024.0, 2)
                del units

            elif meth == "C4_CoordFree_Gated_AdapterBank":
                bank = CoordFreeGatedAdapterBank(d_model, rank=4).to(DEVICE)
                for t in range(10):
                    s_i = bank.spawn_stage(h_stage_trs[t].mean(dim=0), DEVICE)
                    _train_module_on_stage(
                        model, target_blk, lambda ha, _si=s_i: bank.forward_active_train(ha, _si),
                        list(bank.adapters[s_i].parameters()), tr_packs[t], DEVICE, n_epochs=n_ep, lr=4e-3
                    )
                    hk = [(target_blk, lambda ha, _iids: bank(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                hk_f = [(target_blk, lambda ha, _iids: bank(ha))]
                for k in range(10):
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_f)["cand_acc_pct"])
                wt2_p = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, [(target_blk, lambda ha: bank(ha))], n_chunks=6 if smoke else 12)
                kb = round(count_params(bank) * 2.0 / 1024.0, 2)
                del bank

            elif meth == "C5_LiquidGrowth_Nullspace_TNN":
                lg = LiquidGrowthNullspaceTNN(d_model, h_wt2_cal, clean_rank=8, past_rank_per_stage=2, rank_out=32, d_lat=24).to(DEVICE)
                for t in range(10):
                    s_i = lg.spawn_mitotic_tile(h_stage_trs[t], h_wt2_cal, unemb_stages[t], DEVICE)
                    _train_module_on_stage(
                        model, target_blk, lambda ha, _si=s_i: lg.forward_active_train(ha, _si),
                        list(lg.tiles[s_i].parameters()), tr_packs[t], DEVICE, n_epochs=n_ep, lr=6e-3
                    )
                    lg.commit_stage_key_sketch(h_stage_trs[t])
                    # Strict Task-ID-Free evaluation at Stage t!
                    hk = [(target_blk, lambda ha, _iids: lg(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                hk_f = [(target_blk, lambda ha, _iids: lg(ha))]
                for k in range(10):
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_f)["cand_acc_pct"])
                wt2_p = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, [(target_blk, lambda ha: lg(ha))], n_chunks=6 if smoke else 12)
                kb = lg.total_storage_kb()
                del lg

            else:  # C6_Oracle_TaskID_Separate_LoRA (cheating with ground-truth stage_id!)
                loras = nn.ModuleList()
                for t in range(10):
                    ad = LowRankResidualAdapter(d_model, rank=8).to(DEVICE)
                    _train_module_on_stage(model, target_blk, ad, list(ad.parameters()), tr_packs[t], DEVICE, n_epochs=n_ep, lr=4e-3)
                    loras.append(ad)
                    hk = [(target_blk, lambda ha, _iids, _ad=ad: _ad(ha))]
                    diag_acc[t] = float(score_candidates_with_live_hooks(model, tok, stages[t]["test"], DEVICE, hk)["cand_acc_pct"])
                for k in range(10):
                    hk_k = [(target_blk, lambda ha, _iids, _ad=loras[k]: _ad(ha))]
                    final_acc[k] = float(score_candidates_with_live_hooks(model, tok, stages[k]["test"], DEVICE, hk_k)["cand_acc_pct"])
                # Oracle cheats on Task-ID so on WikiText-2 it switches adapter OFF (delta PPL == 0.0)
                wt2_p = wt2_base_ppl
                kb = round(count_params(loras) * 2.0 / 1024.0, 2)
                del loras

            # Backward Forgetting over stages 0..8 (positive = accuracy lost after later stages!)
            bwt_forget = float(np.mean(diag_acc[:9] - final_acc[:9]))
            seed_res[meth] = {
                "diag_acc": [round(float(x), 3) for x in diag_acc],
                "final_acc": [round(float(x), 3) for x in final_acc],
                "mean_final_acc_pct": round(float(np.mean(final_acc)), 4),
                "mean_diag_acc_pct": round(float(np.mean(diag_acc)), 4),
                "forgetting_pt": round(bwt_forget, 4),
                "wt2_ppl": round(float(wt2_p), 4),
                "wt2_delta_ppl": round(float(wt2_p - wt2_base_ppl), 4),
                "storage_kb": kb,
            }

        # Complete-removal bit-exact check: unmodified model after removing all hooks == wt2_base_ppl
        wt2_after_remove = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=n_wt2_ch)
        seed_res["removal_wt2_diff"] = round(abs(wt2_after_remove - wt2_base_ppl), 6)
        return seed_res

    ck = RESULTS_DIR / f"{pre}exp77_{model_short.replace('.', '_')}.json"
    raw = run_resumable_seeds(ck, {"model": model_short, "smoke": smoke}, seeds, _run_seed, logger=logger, label=f"Exp77/{model_short}")

    # Idle-GPU CUDA Graph check on C5_LiquidGrowth_Nullspace_TNN (10 tiles grown)
    lg_cg = LiquidGrowthNullspaceTNN(d_model, h_wt2_cal, clean_rank=8, past_rank_per_stage=2, rank_out=32, d_lat=24).to(DEVICE)
    for t in range(10):
        lg_cg.spawn_mitotic_tile(h_stage_trs[t], h_wt2_cal, unemb_stages[t], DEVICE)
        lg_cg.commit_stage_key_sketch(h_stage_trs[t])
    lg_cg.eval()
    h_in_cg = h_stage_trs[0][:16].to(DEVICE)
    cg_prof = profile_idle_gpu_model(lg_cg, h_in_cg, n_warmup=5, n_iters=20, try_cudagraph=True)
    del lg_cg

    peak_gb = float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0
    unload_llm(model)
    del model
    del tok
    free_cuda()

    summary: Dict[str, Any] = {
        "model": model_short,
        "d_model": d_model,
        "n_layers": n_layers,
        "target_block": target_blk,
        "wt2_base_ppl": wt2_base_ppl,
        "base_mean_acc_pct": round(float(np.mean(base_stage_accs)), 4),
        "peak_vram_gb": round(max(load_gb, peak_gb), 3),
        "cudagraph_c5": cg_prof,
        "methods": {},
        "seed_vectors": {m: {} for m in METHODS_77},
    }
    for m in METHODS_77:
        fa = [float(raw["seeds"][str(s)][m]["mean_final_acc_pct"]) for s in seeds]
        fg = [float(raw["seeds"][str(s)][m]["forgetting_pt"]) for s in seeds]
        dp = [float(raw["seeds"][str(s)][m]["wt2_delta_ppl"]) for s in seeds]
        kb = [float(raw["seeds"][str(s)][m]["storage_kb"]) for s in seeds]
        per_st = np.mean([[float(x) for x in raw["seeds"][str(s)][m]["final_acc"]] for s in seeds], axis=0)
        summary["methods"][m] = {
            "final_acc_pct": describe_series(fa),
            "forgetting_pt": describe_series(fg),
            "wt2_delta_ppl": describe_series(dp),
            "storage_kb": round(float(np.mean(kb)), 2),
            "per_stage_final_acc": [round(float(x), 2) for x in per_st],
        }
        summary["seed_vectors"][m] = {"final_acc": fa, "forgetting": fg, "wt2_delta_ppl": dp}
    return summary


def run_exp77(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    models_to_run = ["gpt2", "Qwen2.5-0.5B"]
    by_model: Dict[str, Any] = {}
    for ms in models_to_run:
        by_model[ms] = _run_one_model(ms, smoke=smoke, logger=logger)

    # Pooled seed vectors across both models for primary Holm/TOST contrasts!
    n_s = len(by_model["gpt2"]["seed_vectors"]["C5_LiquidGrowth_Nullspace_TNN"]["final_acc"])
    pooled = {m: {"final_acc": [], "forgetting": [], "wt2_delta_ppl": []} for m in METHODS_77}
    for i in range(n_s):
        for m in METHODS_77:
            for k in ("final_acc", "forgetting", "wt2_delta_ppl"):
                pooled[m][k].append(float(np.mean([by_model[ms]["seed_vectors"][m][k][i] for ms in models_to_run])))

    contrasts = {
        "Forget_C5_vs_C1SeqLoRA": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["forgetting"], pooled["C1_Sequential_LoRA"]["forgetting"], tost_margin=1.0),
        "Forget_C5_vs_C2EWCLoRA": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["forgetting"], pooled["C2_EWC_Regularized_LoRA"]["forgetting"], tost_margin=1.0),
        "FinalAcc_C5_vs_C1SeqLoRA": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["final_acc"], pooled["C1_Sequential_LoRA"]["final_acc"], tost_margin=1.0),
        "FinalAcc_C5_vs_C4CFBank": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["final_acc"], pooled["C4_CoordFree_Gated_AdapterBank"]["final_acc"], tost_margin=1.0),
        "FinalAcc_C5_vs_C6Oracle": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["final_acc"], pooled["C6_Oracle_TaskID_Separate_LoRA"]["final_acc"], tost_margin=2.0),
        "WT2_DeltaPPL_C5_TOST": paired_test_v8(pooled["C5_LiquidGrowth_Nullspace_TNN"]["wt2_delta_ppl"], [0.0] * n_s, tost_margin=0.15),
    }
    add_holm(contrasts)

    res = {
        "experiment": "Exp77_Continual_10Stage_Liquid_Growth",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": smoke,
        "n_seeds": n_s,
        "models": by_model,
        "pooled_summary": {
            m: {
                "final_acc_pct": describe_series(pooled[m]["final_acc"]),
                "forgetting_pt": describe_series(pooled[m]["forgetting"]),
                "wt2_delta_ppl": describe_series(pooled[m]["wt2_delta_ppl"]),
            }
            for m in METHODS_77
        },
        "contrasts": contrasts,
        "max_peak_vram_gb": round(max(v["peak_vram_gb"] for v in by_model.values()), 3),
        "idle_profile": {f"C5_LiquidGrowth_{ms}": by_model[ms]["cudagraph_c5"] for ms in models_to_run},
    }
    out_p = RESULTS_DIR / f"{pre}exp77_continual_10stage_liquid_growth.json"
    atomic_write_json(out_p, res)

    if do_plot:
        _plot_exp77(res, smoke)

    c5 = res["pooled_summary"]["C5_LiquidGrowth_Nullspace_TNN"]
    c1 = res["pooled_summary"]["C1_Sequential_LoRA"]
    c6 = res["pooled_summary"]["C6_Oracle_TaskID_Separate_LoRA"]
    logger.log(
        f"[Exp77 DONE] Pooled FinalAcc: C1={c1['final_acc_pct']['mean']:.2f}% C5={c5['final_acc_pct']['mean']:.2f}% "
        f"C6={c6['final_acc_pct']['mean']:.2f}% | Forget: C1={c1['forgetting_pt']['mean']:.2f}pt C5={c5['forgetting_pt']['mean']:.2f}pt "
        f"| WT2 dPPL C5={c5['wt2_delta_ppl']['mean']:+.4f} | PeakVRAM={res['max_peak_vram_gb']:.2f}GB"
    )
    return res


def _plot_exp77(res: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    cols = ["#7F8C8D", "#E67E22", "#C0392B", "#8E44AD", "#1B9E77", "#2980B9"]
    labels = [SHORT_77[m] for m in METHODS_77]
    x = np.arange(len(METHODS_77))

    # (0,0) Pooled Final 10-Stage Accuracy
    ax = axes[0, 0]
    mu = [res["pooled_summary"][m]["final_acc_pct"]["mean"] for m in METHODS_77]
    sd = [res["pooled_summary"][m]["final_acc_pct"]["sd"] for m in METHODS_77]
    ax.bar(x, mu, yerr=sd, capsize=3, color=cols, alpha=0.9)
    for i, v in enumerate(mu):
        ax.text(i, v + sd[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Mean 10-Stage Acc (%)"); ax.set_ylim(0, 112)
    ax.set_title("A. Stage-10 Final Mean Accuracy (Pooled)")
    ax.grid(axis="y", alpha=0.3)

    # (0,1) Backward Forgetting (lower is better!)
    ax = axes[0, 1]
    fg = [res["pooled_summary"][m]["forgetting_pt"]["mean"] for m in METHODS_77]
    fsd = [res["pooled_summary"][m]["forgetting_pt"]["sd"] for m in METHODS_77]
    ax.bar(x, fg, yerr=fsd, capsize=3, color=cols, alpha=0.9)
    ax.axhline(0.0, color="black", lw=0.8)
    ax.axhline(1.0, color="#1B9E77", ls="--", lw=1.0, label="+/-1 pt target")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Backward Forgetting (pt, lower=better)")
    ax.set_title("B. Catastrophic Forgetting Across 10 Stages")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (0,2) Clean WikiText-2 Delta PPL (log-safe cap)
    ax = axes[0, 2]
    dp = [min(50.0, max(-1.0, res["pooled_summary"][m]["wt2_delta_ppl"]["mean"])) for m in METHODS_77]
    ax.bar(x, dp, color=cols, alpha=0.9)
    for i, m in enumerate(METHODS_77):
        rv = res["pooled_summary"][m]["wt2_delta_ppl"]["mean"]
        ax.text(i, max(0.2, dp[i]) + 0.5, f"{rv:+.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axhline(0.15, color="#1B9E77", ls="--", lw=1.0, label="TOST +0.15")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Clean WikiText-2 Delta PPL (capped 50)")
    ax.set_title("C. Do-No-Harm Language Retention")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (1,0) Qwen2.5-0.5B Per-Stage Final Acc Heatmap/Lines
    ax = axes[1, 0]
    st_x = np.arange(1, 11)
    q_m = res["models"]["Qwen2.5-0.5B"]["methods"]
    for m, col in zip(["C1_Sequential_LoRA", "C2_EWC_Regularized_LoRA", "C4_CoordFree_Gated_AdapterBank", "C5_LiquidGrowth_Nullspace_TNN", "C6_Oracle_TaskID_Separate_LoRA"],
                      ["#7F8C8D", "#E67E22", "#8E44AD", "#1B9E77", "#2980B9"]):
        ax.plot(st_x, q_m[m]["per_stage_final_acc"], marker="o", lw=1.8, color=col, label=SHORT_77[m])
    ax.set_xlabel("Stage (1..10)"); ax.set_ylabel("Final Acc after Stage 10 (%)")
    ax.set_title("D. Qwen2.5-0.5B Per-Stage Retention")
    ax.set_xticks(st_x); ax.set_ylim(0, 108); ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)

    # (1,1) GPT-2 Per-Stage Final Acc
    ax = axes[1, 1]
    g_m = res["models"]["gpt2"]["methods"]
    for m, col in zip(["C1_Sequential_LoRA", "C2_EWC_Regularized_LoRA", "C4_CoordFree_Gated_AdapterBank", "C5_LiquidGrowth_Nullspace_TNN", "C6_Oracle_TaskID_Separate_LoRA"],
                      ["#7F8C8D", "#E67E22", "#8E44AD", "#1B9E77", "#2980B9"]):
        ax.plot(st_x, g_m[m]["per_stage_final_acc"], marker="s", lw=1.8, color=col, label=SHORT_77[m])
    ax.set_xlabel("Stage (1..10)"); ax.set_ylabel("Final Acc after Stage 10 (%)")
    ax.set_title("E. GPT-2 124M Per-Stage Retention")
    ax.set_xticks(st_x); ax.set_ylim(0, 108); ax.legend(fontsize=7, loc="lower left"); ax.grid(alpha=0.3)

    # (1,2) Capacity vs Accuracy Trade-off
    ax = axes[1, 2]
    for m, col in zip(METHODS_77, cols):
        kb = 0.5 * (q_m[m]["storage_kb"] + g_m[m]["storage_kb"])
        acc = res["pooled_summary"][m]["final_acc_pct"]["mean"]
        ax.scatter(kb, acc, s=95, color=col, edgecolor="black", zorder=4)
        ax.annotate(SHORT_77[m], (kb, acc), xytext=(5, 4), textcoords="offset points", fontsize=7.5)
    ax.set_xlabel("Mean Added Storage (KB, FP16)"); ax.set_ylabel("Final 10-Stage Acc (%)")
    ax.set_title("F. Added Capacity vs Final Accuracy")
    ax.grid(alpha=0.3)

    fig.suptitle("Exp 77: Task-ID-Free 10-Stage Continual Mitotic Liquid Growth on Frozen LLMs", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp77_continual_10stage_liquid_growth.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp77_continual_10stage_liquid_growth.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--plot", action="store_true")
    ap.add_argument("--assert-offline", action="store_true")
    args = ap.parse_args()
    if args.assert_offline:
        enable_offline_guard()
    logger = MarathonLogger(EXP77_LOG)
    run_exp77(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
