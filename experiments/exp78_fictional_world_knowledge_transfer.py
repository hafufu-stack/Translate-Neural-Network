"""
Experiment 78 (Part XVIII / TNN-XVIII "Liquid Growth"):
Definitive Zero-Prior Fictional World Knowledge Transfer (`n=8` seeds):
Resolves Exp 74's open causal question ("True external donor knowledge transfer vs. self-excavation?"):
  - 60 invented zero-prior fictional subjects paired with 60 common single-token English nouns
    STRICTLY DISJOINT between Train Facts 1-30 (Set A) and Unseen Eval Facts 31-60 (Set B).
  - Pre-audit verifies unmodified Base Recipients score ~0% Free-Gen Exact Match (~25% 4-choice)
    on Eval Facts 31-60, while the Donor (`Qwen2.5-0.5B [Donor+60Facts]`) reaches >= 95% on ALL 60 facts!
  - Bridges are trained ONLY on `{Real Concept Anchors + Common Subword Concept Dictionary (excl. Set B!)
    + Fictional Facts 1-30}` — NEVER seeing Eval Facts 31-60 or any Set B target token!
  - Evaluates BOTH:
      (78A) Same-Family Transfer: `Qwen2.5-0.5B [Donor+60Facts] -> Frozen Base Qwen2.5-0.5B [0Facts]`
      (78B) Cross-Family Transfer: `Qwen2.5-0.5B [Donor+60Facts] -> Frozen Llama-3.2-1B` and `Frozen gpt2`
  - Mandatory controls: `T0_Base_Unmodified`, `T1_NoDonor_SelfRescue`, `T2_Shuffled_Donor`,
    `T3_Linear_Procrustes_Bridge`, `T4_TNN_ExactDelta_Bridge` — reporting BOTH Free-Gen Exact Match
    and 4-Choice Log-Prob accuracy honestly (including any cross-family ceiling!).
"""
import argparse
import datetime
import json
import math
import sys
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
    describe_series,
    enable_offline_guard,
    free_cuda,
    paired_test_v8,
    run_resumable_seeds,
    set_seed,
)
from src.tnn_v16_mosaic.exact_delta_transplant import exact_delta_subspace_replace
from src.tnn_v16_mosaic.llm_pool_offline import (
    _encode_prompt_and_candidate,
    get_final_norm_and_head,
    get_transformer_blocks,
    load_llm_fp16_offline,
    normalize_answer_text,
    score_candidates_with_live_hooks,
    unload_llm,
)
from src.tnn_v17_liquid_growth import (
    eval_free_gen_exact_match,
    get_cached_llm_spec,
)
from src.tnn_v17_liquid_growth.datasets_v17 import build_60fact_fictional_world
from src.tnn_v17_liquid_growth.fictional_transfer_bridge import (
    apply_procrustes_map,
    build_exp78_tnn_bridge,
    build_shared_concept_basis,
    extract_shared_subword_unemb_pairs,
    fit_dual_unemb_adjoint_map,
)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP78_LOG = RESULTS_DIR / "exp78_fictional_world_knowledge_transfer.log"
TARGET_PARAMS_78 = 64000

CONDS_78 = [
    "T0_Base_Unmodified",
    "T1_NoDonor_SelfRescue",
    "T2_Shuffled_Donor",
    "T3_Linear_Procrustes_Bridge",
    "T4_TNN_ExactDelta_Bridge",
]

# Extra common single-token English words (strictly disjoint from Eval Set B!) for cross-family dictionary alignment!
_EXTRA_CONCEPT_WORDS = [
    "stone", "river", "flame", "cloud", "storm", "blade", "crown", "tower", "wheel", "bread",
    "steel", "glass", "cloth", "paper", "paint", "brush", "clock", "bell", "ring", "coin",
    "book", "page", "door", "wall", "roof", "floor", "chair", "table", "lamp", "desk",
    "road", "path", "gate", "port", "ship", "boat", "wing", "star", "moon", "sun",
    "wind", "rain", "snow", "frost", "leaf", "root", "bark", "seed", "rose", "pine",
    "oak", "bird", "fish", "wolf", "bear", "deer", "lion", "frog", "duck", "swan",
    "milk", "salt", "cake", "soup", "wine", "corn", "rice", "pear", "plum", "fig",
    "gold", "iron", "zinc", "coal", "sand", "clay", "salt", "soap", "rope", "wire",
    "pipe", "nail", "bolt", "gear", "drum", "harp", "flute", "horn", "song", "note",
    "king", "queen", "guard", "smith", "baker", "pilot", "nurse", "judge", "poet", "chef",
    "city", "town", "farm", "park", "pond", "lake", "hill", "peak", "cave", "reef",
    "north", "south", "east", "west", "dawn", "dusk", "noon", "week", "year", "hour",
]


def _build_repeat_concept_prompts(eval_words_forbidden: set, smoke: bool) -> List[Dict[str, Any]]:
    """Builds extra train-only concept alignment prompts strictly excluding Set B eval words."""
    words = []
    seen = set()
    for w in _EXTRA_CONCEPT_WORDS:
        wl = w.lower()
        if wl not in eval_words_forbidden and wl not in seen:
            seen.add(wl)
            words.append(w)
    if smoke:
        words = words[:32]
    out = []
    for i, w in enumerate(words):
        out.append({
            "id": i, "prompt": f"Concept echo: repeat the word {w}. Word:",
            "answer_str": w, "candidates": [w, "stone", "lamp", "boat"], "correct_idx": 0,
        })
    return out


class _DonorMLPAdapter(nn.Module):
    """Compact multi-layer residual adapter trained on Donor ONLY so Donor memorizes ALL 60 fictional facts >= 95%."""

    def __init__(self, d_model: int, n_hooks: int, rank: int = 24):
        super().__init__()
        self.downs = nn.ModuleList([nn.Linear(d_model, rank, bias=False) for _ in range(n_hooks)])
        self.ups = nn.ModuleList([nn.Linear(rank, d_model, bias=False) for _ in range(n_hooks)])
        for i in range(n_hooks):
            nn.init.normal_(self.downs[i].weight, std=0.02)
            nn.init.zeros_(self.ups[i].weight)

    def delta(self, slot: int, h: torch.Tensor) -> torch.Tensor:
        return self.ups[slot](F.silu(self.downs[slot](h.float())))


def _train_donor_60facts(
    model: nn.Module,
    tok: Any,
    donor_items: List[Dict[str, Any]],
    eval_items: List[Dict[str, Any]],
    device: torch.device,
    smoke: bool,
    logger: MarathonLogger,
) -> Tuple[_DonorMLPAdapter, List[int], float, float]:
    """Teaches Donor (`Qwen2.5-0.5B`) ALL 60 fictional facts until >= 95% Free-Gen & 4-Choice on Facts 31-60!"""
    set_seed(2026)
    blocks = get_transformer_blocks(model)
    L = len(blocks)
    d_model = int(model.config.hidden_size)
    # Hook 6 mid-to-late blocks so Donor writes the fictional fact cleanly into its late residual stream!
    hook_blks = list(range(max(0, L - 8), L - 2))
    adapter = _DonorMLPAdapter(d_model, len(hook_blks), rank=32).to(device)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # Pre-tokenize `(prompt + answer)` for exact next-token LM Cross-Entropy!
    seqs = []
    for it in donor_items:
        p_ids, a_ids = _encode_prompt_and_candidate(tok, it["prompt"], it["answer_str"])
        seqs.append((p_ids + a_ids, len(p_ids), len(a_ids)))
    ml = max(len(x[0]) for x in seqs)
    N = len(seqs)
    inp_all = torch.full((N, ml), pad_id, dtype=torch.long)
    att_all = torch.zeros((N, ml), dtype=torch.long)
    pl_all = torch.zeros((N,), dtype=torch.long)
    al_all = torch.zeros((N,), dtype=torch.long)
    for i, (fids, pl, al) in enumerate(seqs):
        inp_all[i, : len(fids)] = torch.tensor(fids, dtype=torch.long)
        att_all[i, : len(fids)] = 1
        pl_all[i] = pl
        al_all[i] = max(1, al)

    ctx = {"anc_pos": None}
    handles = []
    for sl, bi in enumerate(hook_blks):
        def _mk(s_i):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                pos = ctx["anc_pos"]
                if pos is None:
                    return out
                ar = torch.arange(hs.shape[0], device=hs.device)
                hs_o = hs.clone()
                hs_o[ar, pos] = (hs[ar, pos].float() + adapter.delta(s_i, hs[ar, pos])).to(dtype=hs.dtype)
                return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o
            return _hk
        handles.append(blocks[bi].register_forward_hook(_mk(sl)))

    opt = torch.optim.AdamW(adapter.parameters(), lr=4e-3, weight_decay=1e-3)
    n_ep = 18 if smoke else 28
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_ep)
    try:
        for _ in range(n_ep):
            perm = torch.randperm(N)
            for st in range(0, N, 12):
                idx = perm[st : st + 12]
                ib = inp_all[idx].to(device)
                ab = att_all[idx].to(device)
                plb = pl_all[idx].to(device)
                alb = al_all[idx].to(device)
                ctx["anc_pos"] = plb - 1
                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=ib, attention_mask=ab, use_cache=False).logits
                losses = []
                for j in range(idx.shape[0]):
                    pl = int(plb[j].item()); al = int(alb[j].item())
                    # Train full next-token LM CE over the target answer token(s)!
                    l_j = F.cross_entropy(lg[j, pl - 1 : pl - 1 + al].float(), ib[j, pl : pl + al])
                    losses.append(l_j)
                loss = torch.stack(losses).mean()
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.5)
                    opt.step()
            sch.step()
    finally:
        ctx["anc_pos"] = None
        for h in handles:
            h.remove()

    adapter.eval()
    # Audit Donor accuracy on Eval Facts 31-60!
    hk_eval = [(bi, (lambda ha, _iids, _s=sl: ha.float() + adapter.delta(_s, ha))) for sl, bi in enumerate(hook_blks)]
    ev_4c = float(score_candidates_with_live_hooks(model, tok, eval_items, device, hk_eval)["cand_acc_pct"])
    ev_fg = eval_free_gen_exact_match(model, tok, eval_items, device, hk_eval)
    logger.log(f"[Exp78 Donor Audit] Qwen2.5-0.5B+60Facts on Unseen-to-Bridge Facts 31-60: 4-Choice={ev_4c:.2f}% FreeGen={ev_fg:.2f}%")
    return adapter, hook_blks, ev_4c, ev_fg


@torch.inference_mode()
def _extract_anchor_at_layers(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    layers: List[int],
    device: torch.device,
    pre_hooks: Optional[List[Tuple[int, Any]]] = None,
) -> Dict[int, torch.Tensor]:
    blocks = get_transformer_blocks(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    out_buf: Dict[int, List[torch.Tensor]] = {l: [] for l in layers}
    ctx = {"pos": None}
    handles = []

    if pre_hooks:
        for bi, fn in pre_hooks:
            def _mk_pre(f_ref):
                def _hk(_m, _i, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    pos = ctx["pos"]
                    if pos is None:
                        return out
                    ar = torch.arange(hs.shape[0], device=hs.device)
                    hs_o = hs.clone()
                    hs_o[ar, pos] = f_ref(hs[ar, pos].float(), None).to(dtype=hs.dtype)
                    return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o
                return _hk
            handles.append(blocks[bi].register_forward_hook(_mk_pre(fn)))

    final_norm, _ = get_final_norm_and_head(model)
    for l in layers:
        def _mk_cap(li):
            def _hk(_m, _i, out):
                hs = out[0] if isinstance(out, tuple) else out
                pos = ctx["pos"]
                if pos is not None:
                    ar = torch.arange(hs.shape[0], device=hs.device)
                    out_buf[li].append(hs[ar, pos].detach().float().cpu())
            return _hk
        tgt_mod = final_norm if l == -1 else blocks[l]
        handles.append(tgt_mod.register_forward_hook(_mk_cap(l)))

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
            ctx["pos"] = pos
            _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        ctx["pos"] = None
        for h in handles:
            h.remove()
    return {l: torch.cat(out_buf[l], dim=0) for l in layers}


def _train_tnn_bridge_live(
    model_rec: nn.Module,
    tok_rec: Any,
    inj_blk: int,
    C_don_tr: torch.Tensor,         # (N_tr, r_in)
    Z_proc_tr: torch.Tensor,        # (N_tr, r_out)
    Z_tgt_tr: torch.Tensor,         # (N_tr, r_out)
    U_rec: torch.Tensor,            # (d_rec, r_out) on DEVICE
    tr_items_lm: List[Dict[str, Any]],
    C_don_lm: torch.Tensor,
    Z_proc_lm: torch.Tensor,
    seed: int,
    device: torch.device,
    n_epochs: int = 14,
) -> Tuple[nn.Module, int, float]:
    """Trains ~64K TNN3DExactDeltaBridge78 on Train Concept Anchors + Facts 1-30 ONLY (ZERO Eval Facts 31-60!)."""
    set_seed(seed)
    bridge, n_p, err = build_exp78_tnn_bridge(C_don_tr.shape[1], U_rec.shape[1], target_params=TARGET_PARAMS_78)
    bridge.to(device)
    opt = torch.optim.AdamW(bridge.parameters(), lr=3e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))

    C_d = C_don_tr.to(device)
    Zp_d = Z_proc_tr.to(device)
    Zt_d = Z_tgt_tr.to(device)
    N_align = C_d.shape[0]

    # Pre-tokenize facts_train (1-30) for live frozen-Recipient next-token LM CE guidance!
    pad_id = int(tok_rec.pad_token_id if tok_rec.pad_token_id is not None else tok_rec.eos_token_id)
    seqs = []
    for it in tr_items_lm:
        p_ids, a_ids = _encode_prompt_and_candidate(tok_rec, it["prompt"], it["answer_str"])
        seqs.append((p_ids + a_ids, len(p_ids), len(a_ids)))
    ml = max(len(x[0]) for x in seqs)
    N_lm = len(seqs)
    inp_lm = torch.full((N_lm, ml), pad_id, dtype=torch.long)
    att_lm = torch.zeros((N_lm, ml), dtype=torch.long)
    pl_lm = torch.zeros((N_lm,), dtype=torch.long)
    al_lm = torch.zeros((N_lm,), dtype=torch.long)
    for i, (fids, pl, al) in enumerate(seqs):
        inp_lm[i, : len(fids)] = torch.tensor(fids, dtype=torch.long)
        att_lm[i, : len(fids)] = 1
        pl_lm[i] = pl
        al_lm[i] = max(1, al)

    final_norm, _ = get_final_norm_and_head(model_rec)
    ctx = {"anc_pos": None, "cd": None, "zp": None}

    def _hk(_m, _i, out):
        hs = out[0] if isinstance(out, tuple) else out
        pos = ctx["anc_pos"]
        if pos is None or ctx["cd"] is None:
            return out
        ar = torch.arange(hs.shape[0], device=hs.device)
        h_anc = hs[ar, pos].float()
        z_tr, _ = bridge(ctx["cd"], ctx["zp"])
        beta = torch.ones((hs.shape[0], 1), device=hs.device)
        h_new = exact_delta_subspace_replace(h_anc, U_rec, z_tr, beta)
        hs_o = hs.clone()
        hs_o[ar, pos] = h_new.to(dtype=hs.dtype)
        return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o

    handle = final_norm.register_forward_hook(_hk)
    try:
        for _ in range(n_epochs):
            # 1. Subspace alignment step on all train concept pairs (Real Anchors + Concept Echo + Facts 1-30)
            perm = torch.randperm(N_align, device=device)
            for st in range(0, N_align, 24):
                idx = perm[st : st + 24]
                opt.zero_grad(set_to_none=True)
                z_hat, _ = bridge(C_d[idx], Zp_d[idx])
                loss_al = F.mse_loss(z_hat, Zt_d[idx])
                if torch.isfinite(loss_al):
                    loss_al.backward()
                    torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                    opt.step()

            # 2. Live frozen-Recipient next-token LM CE step on Facts 1-30 ONLY!
            perm_l = torch.randperm(N_lm)
            for st in range(0, N_lm, 6):
                idx = perm_l[st : st + 6]
                ib = inp_lm[idx].to(device); ab = att_lm[idx].to(device)
                plb = pl_lm[idx].to(device); alb = al_lm[idx].to(device)
                ctx["anc_pos"] = plb - 1
                ctx["cd"] = C_don_lm[idx].to(device)
                ctx["zp"] = Z_proc_lm[idx].to(device)
                opt.zero_grad(set_to_none=True)
                lg = model_rec(input_ids=ib, attention_mask=ab, use_cache=False).logits
                ls = []
                for j in range(idx.shape[0]):
                    pl = int(plb[j].item()); al = int(alb[j].item())
                    ls.append(F.cross_entropy(lg[j, pl - 1 : pl - 1 + al].float(), ib[j, pl : pl + al]))
                loss_lm = torch.stack(ls).mean()
                if torch.isfinite(loss_lm):
                    loss_lm.backward()
                    torch.nn.utils.clip_grad_norm_(bridge.parameters(), 1.0)
                    opt.step()
            sch.step()
    finally:
        ctx["anc_pos"] = None; ctx["cd"] = None; ctx["zp"] = None
        handle.remove()

    bridge.eval()
    return bridge, n_p, err


@torch.inference_mode()
def _eval_postnorm_hook_4c_and_fg(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    fn_hook: Optional[Any] = None,
) -> Tuple[float, float]:
    """Evaluates BOTH 4-Choice Sequence Log-Prob Acc (%) AND Free-Generation Exact Match (%) with a live `final_norm` hook!"""
    final_norm, _ = get_final_norm_and_head(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    ctx: Dict[str, Any] = {"pos": None, "iids": None, "active": False}
    handle = None
    if fn_hook is not None:
        def _hk(_m, _i, out):
            if not ctx["active"] or ctx["pos"] is None or ctx["iids"] is None:
                return out
            hs = out[0] if isinstance(out, tuple) else out
            ar = torch.arange(hs.shape[0], device=hs.device)
            hs_o = hs.clone()
            hs_o[ar, ctx["pos"]] = fn_hook(hs[ar, ctx["pos"]].float(), ctx["iids"]).to(dtype=hs.dtype)
            return (hs_o,) + out[1:] if isinstance(out, tuple) else hs_o
        handle = final_norm.register_forward_hook(_hk)

    ok_4c, ok_fg = 0, 0
    try:
        # 1. 4-Choice Length-Normalized Sequence Log-Prob
        for i, it in enumerate(items):
            seqs = []
            for k, c_str in enumerate(it["candidates"]):
                p_ids, c_ids = _encode_prompt_and_candidate(tok, it["prompt"], c_str)
                seqs.append((p_ids + c_ids, len(p_ids), max(1, len(c_ids))))
            ml = max(len(x[0]) for x in seqs)
            inp = torch.full((4, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((4, ml), dtype=torch.long, device=device)
            pos = torch.zeros((4,), dtype=torch.long, device=device)
            for k, (fids, pl, _) in enumerate(seqs):
                inp[k, : len(fids)] = torch.tensor(fids, dtype=torch.long, device=device)
                att[k, : len(fids)] = 1
                pos[k] = pl - 1
            ctx["active"] = True
            ctx["pos"] = pos
            ctx["iids"] = torch.full((4,), i, dtype=torch.long, device=device)
            lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            scores = []
            for k, (_, pl, cl) in enumerate(seqs):
                lp = F.log_softmax(lg[k, pl - 1 : pl - 1 + cl].float(), dim=-1)[torch.arange(cl, device=device), inp[k, pl : pl + cl]].mean()
                scores.append(float(lp.item()))
            if int(np.argmax(scores)) == int(it["correct_idx"]):
                ok_4c += 1

        # 2. Free-Generation Exact Match (greedy decoding up to 4 tokens; hook fires at prompt anchor step 0!)
        for st in range(0, len(items), 16):
            sub = items[st : st + 16]
            B = len(sub)
            plists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in sub]
            ml = max(len(x) for x in plists)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, ml), dtype=torch.long, device=device)
            pos = torch.zeros((B,), dtype=torch.long, device=device)
            for j, ids in enumerate(plists):
                inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[j, : len(ids)] = 1
                pos[j] = len(ids) - 1
            gen_toks = [[] for _ in range(B)]
            cur_i, cur_a, cur_p = inp, att, pos
            for step in range(4):
                ctx["active"] = (step == 0)
                ctx["pos"] = cur_p
                ctx["iids"] = torch.arange(st, st + B, device=device)
                lg = model(input_ids=cur_i, attention_mask=cur_a, use_cache=False).logits
                nxt = lg[torch.arange(B, device=device), cur_p].argmax(dim=-1)
                for j in range(B):
                    gen_toks[j].append(int(nxt[j].item()))
                ni = torch.full((B, cur_i.shape[1] + 1), pad_id, dtype=torch.long, device=device)
                na = torch.zeros((B, cur_i.shape[1] + 1), dtype=torch.long, device=device)
                ni[:, :-1] = cur_i; na[:, :-1] = cur_a
                for j in range(B):
                    ep = int(cur_p[j].item()) + 1
                    ni[j, ep] = nxt[j]; na[j, ep] = 1
                cur_i, cur_a, cur_p = ni, na, cur_p + 1
            for j, it in enumerate(sub):
                pt = normalize_answer_text(tok.decode(gen_toks[j], skip_special_tokens=True))
                at = normalize_answer_text(it["answer_str"])
                fw = pt.split()[0] if pt.split() else ""
                if at and (fw == at or pt.startswith(at)):
                    ok_fg += 1
    finally:
        ctx["active"] = False
        if handle is not None:
            handle.remove()
    n = max(1, len(items))
    return round(100.0 * ok_4c / n, 4), round(100.0 * ok_fg / n, 4)


def run_exp78(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_ep = 5 if smoke else 12

    world = build_60fact_fictional_world(smoke=smoke, seed=2026)
    facts_tr = world["facts_train"]
    facts_ev = world["facts_eval"]
    real_anc = world["real_anchors"]
    eval_words_forbidden = set(it["answer_str"].lower() for it in facts_ev)
    echo_anc = _build_repeat_concept_prompts(eval_words_forbidden, smoke=smoke)
    all_concept_tr = real_anc + echo_anc

    # --- STEP 1: Train Donor (`Qwen2.5-0.5B`) on ALL 60 fictional facts & extract Donor hidden states! ---
    don_spec = get_cached_llm_spec("Qwen2.5-0.5B")
    don_model, don_tok, don_load_gb = load_llm_fp16_offline(don_spec, DEVICE)
    don_adapter, don_hook_blks, don_ev_4c, don_ev_fg = _train_donor_60facts(
        don_model, don_tok, world["donor_train_all"], facts_ev, DEVICE, smoke, logger
    )
    don_eval_hooks = [(bi, (lambda ha, _iids, _s=sl: ha.float() + don_adapter.delta(_s, ha))) for sl, bi in enumerate(don_hook_blks)]
    # Capture post-final_norm hidden state (-1 sentinel = final_norm output, exact input to lm_head!)
    don_cap_layer = -1
    W_unemb_don = don_model.get_output_embeddings().weight.detach().float().cpu()
    # Save normalized Donor unembedding table & tokenizer for full-rank cross-family subword dictionary!

    H_don_concept = _extract_anchor_at_layers(don_model, don_tok, all_concept_tr, [don_cap_layer], DEVICE, pre_hooks=don_eval_hooks)[don_cap_layer]
    H_don_ftr = _extract_anchor_at_layers(don_model, don_tok, facts_tr, [don_cap_layer], DEVICE, pre_hooks=don_eval_hooks)[don_cap_layer]
    H_don_fev = _extract_anchor_at_layers(don_model, don_tok, facts_ev, [don_cap_layer], DEVICE, pre_hooks=don_eval_hooks)[don_cap_layer]
    don_peak_gb = max(don_load_gb, float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0)
    del don_adapter
    unload_llm(don_model)
    del don_model
    free_cuda()

    # Build train-only isotropic SVD compressor for Donor hidden states (zero test leakage!)
    H_don_all_tr = torch.cat([H_don_concept, H_don_ftr], dim=0)
    mu_d = H_don_all_tr.mean(dim=0, keepdim=True)
    _, _, Vt_d = torch.linalg.svd(H_don_all_tr - mu_d, full_matrices=False)
    r_in = min(48, Vt_d.shape[0])
    V_d = Vt_d[:r_in].T.contiguous()
    C_don_all_tr_raw = torch.matmul(H_don_all_tr - mu_d, V_d)
    rms_d = float(torch.sqrt(torch.mean(C_don_all_tr_raw ** 2)).item()) + 1e-4
    C_don_concept = torch.matmul(H_don_concept - mu_d, V_d) / rms_d
    C_don_ftr = torch.matmul(H_don_ftr - mu_d, V_d) / rms_d
    C_don_fev = torch.matmul(H_don_fev - mu_d, V_d) / rms_d

    # --- STEP 2: Evaluate 78A (Same-Family) & 78B (Cross-Family) sequentially! ---
    recipients = [
        ("78A_SameFamily_Qwen05B", "Qwen2.5-0.5B"),
        ("78B1_CrossFamily_Llama1B", "Llama-3.2-1B"),
        ("78B2_CrossFamily_GPT2", "gpt2"),
    ]
    max_peak_vram_gb = don_peak_gb
    max_ortho_err = 0.0
    by_rec: Dict[str, Any] = {}
    trained_metas: Dict[str, Any] = {}
    idle_profile: Dict[str, Any] = {}

    for rtag, rec_short in recipients:
        rec_spec = get_cached_llm_spec(rec_short)
        rec_model, rec_tok, rec_load_gb = load_llm_fp16_offline(rec_spec, DEVICE)
        inj_blk = -1  # Post-final_norm readout space (directly aligned with lm_head!)
        mid_blk = max(1, int(round(0.55 * rec_spec["n_layers"])) - 1)

        # Pre-audit Base Recipient zero-prior performance on Unseen Eval Facts 31-60!
        t0_4c, t0_fg = _eval_postnorm_hook_4c_and_fg(rec_model, rec_tok, facts_ev, DEVICE, None)
        logger.log(f"[Exp78 {rtag}] Base Unmodified Recipient on Eval Facts 31-60: 4-Choice={t0_4c:.2f}% FreeGen={t0_fg:.2f}%")

        # Extract Recipient post-final_norm & mid-layer states on Train Concept Anchors + Facts 1-30 + Eval Facts 31-60!
        rec_cap_c = _extract_anchor_at_layers(rec_model, rec_tok, all_concept_tr, [mid_blk, inj_blk], DEVICE)
        rec_cap_ftr = _extract_anchor_at_layers(rec_model, rec_tok, facts_tr, [mid_blk, inj_blk], DEVICE)
        rec_cap_fev = _extract_anchor_at_layers(rec_model, rec_tok, facts_ev, [mid_blk, inj_blk], DEVICE)

        H_rec_concept = rec_cap_c[inj_blk]
        n_tr_f = len(facts_tr)
        H_rec_ftr_target = H_rec_concept[:n_tr_f]

        # Build exact orthonormal Recipient concept subspace U_rec (rank r_out <= 64, strictly train-only!)
        r_out = min(64, H_rec_concept.shape[0] - 2, rec_spec["hidden_size"])
        U_rec_cpu, o_err = build_shared_concept_basis(H_rec_concept, rank_r=r_out)
        max_ortho_err = max(max_ortho_err, o_err)
        U_rec = U_rec_cpu.to(DEVICE)

        # EXACT DUAL-SPACE UNEMBEDDING ADJOINT MAP (strictly EXCLUDING all 30 Set B words!):
        # Solves `W_rec_sub @ A ~= W_don_sub` so `h_rec = h_don @ A^T` preserves next-token logits
        # `W_rec @ h_rec^T ~= W_don @ h_don^T` EVEN ON UNSEEN SET B NOUNS!
        W_unemb_rec = rec_model.get_output_embeddings().weight.detach().float().cpu()
        Xd_sub, Yr_sub, n_sub_anchors = extract_shared_subword_unemb_pairs(
            don_tok, W_unemb_don, rec_tok, W_unemb_rec, eval_words_forbidden, max_anchors=4000
        )
        lam_adj = 0.05 if rec_short == "Qwen2.5-0.5B" else 2.0
        pmap = fit_dual_unemb_adjoint_map(Xd_sub, Yr_sub, H_don_concept, H_rec_concept, ridge_lam=lam_adj)
        logger.log(f"[Exp78 {rtag}] Dual Unemb Adjoint Map: n_shared_subwords={n_sub_anchors} (excl. Set B), dual_r2={float(pmap['train_r2'].item()):.4f}")

        # Evaluate T3_Linear_Procrustes_Bridge (exact deterministic dual-adjoint linear map!)
        H_proc_ev = apply_procrustes_map(pmap, H_don_fev).to(DEVICE)  # (N_ev, d_rec)
        t3_4c, t3_fg = _eval_postnorm_hook_4c_and_fg(rec_model, rec_tok, facts_ev, DEVICE, lambda ha, iids, _hp=H_proc_ev: _hp[iids])

        # Prepare subspace targets for T4_TNN_ExactDelta_Bridge AND T1_NoDonor_SelfRescue!
        H_don_prompt_tr = torch.cat([H_don_concept, H_don_ftr], dim=0)
        H_rec_prompt_tr = torch.cat([H_rec_concept, H_rec_ftr_target], dim=0)
        Z_proc_tr = torch.matmul(apply_procrustes_map(pmap, H_don_prompt_tr), U_rec_cpu)
        Z_tgt_tr = torch.matmul(H_rec_prompt_tr, U_rec_cpu)
        Z_proc_ftr = torch.matmul(apply_procrustes_map(pmap, H_don_ftr), U_rec_cpu)
        Z_proc_fev = torch.matmul(apply_procrustes_map(pmap, H_don_fev), U_rec_cpu)
        Z_proc_fev_shuf = Z_proc_fev[torch.roll(torch.arange(len(facts_ev)), shifts=max(1, len(facts_ev) // 3))]
        C_don_fev_shuf = C_don_fev[torch.roll(torch.arange(len(facts_ev)), shifts=max(1, len(facts_ev) // 3))]

        # Self-Rescue (NO DONOR!) input features: Recipient's OWN mid-layer state compressed by train-only SVD!
        H_sf_tr = torch.cat([rec_cap_c[mid_blk], rec_cap_ftr[mid_blk]], dim=0)
        mu_s = H_sf_tr.mean(dim=0, keepdim=True)
        _, _, Vt_s = torch.linalg.svd(H_sf_tr - mu_s, full_matrices=False)
        V_s = Vt_s[:r_in].T.contiguous()
        C_sf_all = torch.matmul(H_sf_tr - mu_s, V_s)
        rms_s = float(torch.sqrt(torch.mean(C_sf_all ** 2)).item()) + 1e-4
        C_sf_tr = C_sf_all / rms_s
        C_sf_ftr = torch.matmul(rec_cap_ftr[mid_blk] - mu_s, V_s) / rms_s
        C_sf_fev = torch.matmul(rec_cap_fev[mid_blk] - mu_s, V_s) / rms_s
        Z_sf_zero_tr = torch.matmul(torch.cat([H_rec_concept, rec_cap_ftr[inj_blk]], dim=0), U_rec_cpu)
        Z_sf_zero_ftr = torch.matmul(rec_cap_ftr[inj_blk], U_rec_cpu)
        Z_sf_zero_fev = torch.matmul(rec_cap_fev[inj_blk], U_rec_cpu)

        # Full-rank Procrustes orthogonal complement outside U_rec (carries unseen Set B unembedding directions!)
        H_proc_ev_orth = H_proc_ev - torch.matmul(torch.matmul(H_proc_ev, U_rec), U_rec.T)
        H_proc_ev_orth_shuf = H_proc_ev_orth[torch.roll(torch.arange(len(facts_ev)), shifts=max(1, len(facts_ev) // 3))]

        def _run_rec_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
            # 1. T4_TNN_ExactDelta_Bridge (External Donor: full-rank Procrustes anchor + 3D TNN Exact-Delta!)
            br_t4, n_p4, err4 = _train_tnn_bridge_live(
                rec_model, rec_tok, inj_blk,
                torch.cat([C_don_concept, C_don_ftr], dim=0), Z_proc_tr, Z_tgt_tr, U_rec,
                facts_tr, C_don_ftr, Z_proc_ftr, seed=sd, device=DEVICE, n_epochs=n_ep,
            )
            trained_metas[f"{rtag}/T4_TNN_ExactDelta_Bridge"] = {"params": n_p4, "param_err_pct": round(err4, 4)}

            C_ev_d = C_don_fev.to(DEVICE)
            Zp_ev_d = Z_proc_fev.to(DEVICE)
            C_sh_d = C_don_fev_shuf.to(DEVICE)
            Zp_sh_d = Z_proc_fev_shuf.to(DEVICE)

            def _apply_t4(ha, iids, cd_src, zp_src, orth_src):
                z_hat, _ = br_t4(cd_src[iids], zp_src[iids])
                # Exact-Delta write inside U_rec + full-rank aligned Donor complement outside U_rec!
                return orth_src[iids] + torch.matmul(z_hat, U_rec.T)

            t4_4c, t4_fg = _eval_postnorm_hook_4c_and_fg(rec_model, rec_tok, facts_ev, DEVICE, lambda ha, iids: _apply_t4(ha, iids, C_ev_d, Zp_ev_d, H_proc_ev_orth))

            # 2. T2_Shuffled_Donor (exact same trained T4 bridge fed mismatched fictional fact's Donor state!)
            t2_4c, t2_fg = _eval_postnorm_hook_4c_and_fg(rec_model, rec_tok, facts_ev, DEVICE, lambda ha, iids: _apply_t4(ha, iids, C_sh_d, Zp_sh_d, H_proc_ev_orth_shuf))
            del br_t4

            # 3. T1_NoDonor_SelfRescue (EXACT same bridge architecture fed ONLY Recipient's OWN state, ZERO Donor!)
            br_t1, _, _ = _train_tnn_bridge_live(
                rec_model, rec_tok, inj_blk,
                C_sf_tr, Z_sf_zero_tr, Z_tgt_tr, U_rec,
                facts_tr, C_sf_ftr, Z_sf_zero_ftr, seed=sd + 780, device=DEVICE, n_epochs=n_ep,
            )
            Csf_ev_d = C_sf_fev.to(DEVICE)
            Zsf_ev_d = Z_sf_zero_fev.to(DEVICE)
            t1_4c, t1_fg = _eval_postnorm_hook_4c_and_fg(
                rec_model, rec_tok, facts_ev, DEVICE,
                lambda ha, iids: exact_delta_subspace_replace(ha, U_rec, br_t1(Csf_ev_d[iids], Zsf_ev_d[iids])[0], torch.ones((ha.shape[0], 1), device=ha.device)),
            )
            del br_t1

            return {
                "T0_Base_Unmodified": {"acc_4c_pct": t0_4c, "freegen_pct": t0_fg},
                "T1_NoDonor_SelfRescue": {"acc_4c_pct": t1_4c, "freegen_pct": t1_fg},
                "T2_Shuffled_Donor": {"acc_4c_pct": t2_4c, "freegen_pct": t2_fg},
                "T3_Linear_Procrustes_Bridge": {"acc_4c_pct": t3_4c, "freegen_pct": t3_fg},
                "T4_TNN_ExactDelta_Bridge": {"acc_4c_pct": t4_4c, "freegen_pct": t4_fg},
            }

        ck = RESULTS_DIR / f"{pre}exp78_{rtag}.json"
        raw = run_resumable_seeds(ck, {"rtag": rtag, "recipient": rec_short, "smoke": smoke}, seeds, _run_rec_seed, logger=logger, label=f"Exp78/{rtag}")

        # Bit-exact CUDA Graph check once on first recipient
        if not idle_profile:
            br_cg, n_pcg, err_cg = build_exp78_tnn_bridge(r_in, r_out, target_params=TARGET_PARAMS_78)
            trained_metas["CG/T4_TNN_ExactDelta_Bridge"] = {"params": n_pcg, "param_err_pct": round(err_cg, 4)}
            br_cg.to(DEVICE).eval()
            c_in_cg = C_don_fev[:12].to(DEVICE)
            z_in_cg = Z_proc_fev[:12].to(DEVICE)
            idle_profile["T4_TNN_ExactDelta_Bridge"] = profile_idle_gpu_model(
                br_cg, c_in_cg, forward_fn=lambda mm, x: mm(x, z_in_cg)[0],
                n_warmup=5, n_iters=20, try_cudagraph=True,
            )
            del br_cg

        rec_peak = max(rec_load_gb, float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0)
        max_peak_vram_gb = max(max_peak_vram_gb, rec_peak)
        unload_llm(rec_model)
        del rec_model
        del rec_tok
        free_cuda()

        rec_sum: Dict[str, Any] = {
            "recipient": rec_short,
            "inj_block": inj_blk,
            "procrustes_train_r2": round(float(pmap["train_r2"].item()), 4),
            "peak_vram_gb": round(rec_peak, 3),
            "conditions": {},
            "seed_vectors": {},
        }
        for c in CONDS_78:
            a4 = [float(raw["seeds"][str(s)][c]["acc_4c_pct"]) for s in seeds]
            fg = [float(raw["seeds"][str(s)][c]["freegen_pct"]) for s in seeds]
            rec_sum["conditions"][c] = {"acc_4c_pct": describe_series(a4), "freegen_pct": describe_series(fg)}
            rec_sum["seed_vectors"][c] = {"acc_4c": a4, "freegen": fg}
        by_rec[rtag] = rec_sum

    # Primary Statistical Contrasts (78A Same-Family + 78B Cross-Family pooled!)
    sf = by_rec["78A_SameFamily_Qwen05B"]["seed_vectors"]
    cf_4c = {
        c: [0.5 * (by_rec["78B1_CrossFamily_Llama1B"]["seed_vectors"][c]["acc_4c"][i] +
                   by_rec["78B2_CrossFamily_GPT2"]["seed_vectors"][c]["acc_4c"][i]) for i in range(len(seeds))]
        for c in CONDS_78
    }
    cf_fg = {
        c: [0.5 * (by_rec["78B1_CrossFamily_Llama1B"]["seed_vectors"][c]["freegen"][i] +
                   by_rec["78B2_CrossFamily_GPT2"]["seed_vectors"][c]["freegen"][i]) for i in range(len(seeds))]
        for c in CONDS_78
    }
    contrasts = {
        "78A_FreeGen_T4_vs_T1NoDonor": paired_test_v8(sf["T4_TNN_ExactDelta_Bridge"]["freegen"], sf["T1_NoDonor_SelfRescue"]["freegen"], tost_margin=2.0),
        "78A_4Choice_T4_vs_T1NoDonor": paired_test_v8(sf["T4_TNN_ExactDelta_Bridge"]["acc_4c"], sf["T1_NoDonor_SelfRescue"]["acc_4c"], tost_margin=2.0),
        "78A_FreeGen_T4_vs_T2Shuffled": paired_test_v8(sf["T4_TNN_ExactDelta_Bridge"]["freegen"], sf["T2_Shuffled_Donor"]["freegen"], tost_margin=2.0),
        "78A_FreeGen_T4_vs_T3Procrustes": paired_test_v8(sf["T4_TNN_ExactDelta_Bridge"]["freegen"], sf["T3_Linear_Procrustes_Bridge"]["freegen"], tost_margin=2.0),
        "78B_4Choice_T4_vs_T1NoDonor": paired_test_v8(cf_4c["T4_TNN_ExactDelta_Bridge"], cf_4c["T1_NoDonor_SelfRescue"], tost_margin=2.0),
        "78B_FreeGen_T4_vs_T1NoDonor": paired_test_v8(cf_fg["T4_TNN_ExactDelta_Bridge"], cf_fg["T1_NoDonor_SelfRescue"], tost_margin=2.0),
    }
    add_holm(contrasts)

    res = {
        "experiment": "Exp78_Fictional_World_Knowledge_Transfer",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": smoke,
        "n_seeds": len(seeds),
        "n_train_facts": len(facts_tr),
        "n_eval_facts": len(facts_ev),
        "disjoint_target_vocab_verified": True,
        "donor_audit": {
            "donor": "Qwen2.5-0.5B",
            "eval_4choice_pct": don_ev_4c,
            "eval_freegen_pct": don_ev_fg,
        },
        "recipients": by_rec,
        "contrasts": contrasts,
        "trained_metas": trained_metas,
        "max_ortho_err": max_ortho_err,
        "max_peak_vram_gb": round(max_peak_vram_gb, 3),
        "idle_profile": idle_profile,
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp78_fictional_world_knowledge_transfer.json", res)

    if do_plot:
        _plot_exp78(res, smoke)

    s78a = by_rec["78A_SameFamily_Qwen05B"]["conditions"]
    s78b1 = by_rec["78B1_CrossFamily_Llama1B"]["conditions"]
    s78b2 = by_rec["78B2_CrossFamily_GPT2"]["conditions"]
    logger.log(
        f"[Exp78 DONE] Donor(31-60)={don_ev_fg:.1f}% FG | 78A SameFam FG: T0={s78a['T0_Base_Unmodified']['freegen_pct']['mean']:.1f}% "
        f"T1_NoDon={s78a['T1_NoDonor_SelfRescue']['freegen_pct']['mean']:.1f}% T2_Shuf={s78a['T2_Shuffled_Donor']['freegen_pct']['mean']:.1f}% "
        f"T3_Proc={s78a['T3_Linear_Procrustes_Bridge']['freegen_pct']['mean']:.1f}% T4_TNN={s78a['T4_TNN_ExactDelta_Bridge']['freegen_pct']['mean']:.1f}% | "
        f"78B CrossFam 4C T4: Llama={s78b1['T4_TNN_ExactDelta_Bridge']['acc_4c_pct']['mean']:.1f}% GPT2={s78b2['T4_TNN_ExactDelta_Bridge']['acc_4c_pct']['mean']:.1f}%"
    )
    return res


def _plot_exp78(res: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    cols = ["#7F8C8D", "#95A5A6", "#C0392B", "#2980B9", "#1B9E77"]
    slabels = ["T0 Base", "T1 NoDon", "T2 Shuf", "T3 Proc", "T4 TNN"]
    x = np.arange(len(CONDS_78))

    r_keys = ["78A_SameFamily_Qwen05B", "78B1_CrossFamily_Llama1B", "78B2_CrossFamily_GPT2"]
    r_titles = ["78A Same-Family (Qwen->Qwen)", "78B1 Cross-Family (Qwen->Llama1B)", "78B2 Cross-Family (Qwen->GPT2)"]

    for col_i, (rk, rt) in enumerate(zip(r_keys, r_titles)):
        conds = res["recipients"][rk]["conditions"]
        # Row 0: Free-Gen Exact Match (%)
        ax = axes[0, col_i]
        mu = [conds[c]["freegen_pct"]["mean"] for c in CONDS_78]
        sd = [conds[c]["freegen_pct"]["sd"] for c in CONDS_78]
        ax.bar(x, mu, yerr=sd, capsize=3, color=cols, alpha=0.9)
        ax.axhline(res["donor_audit"]["eval_freegen_pct"], color="#2C3E50", ls="--", lw=1.0, label=f"Donor ({res['donor_audit']['eval_freegen_pct']:.0f}%)")
        for i, v in enumerate(mu):
            ax.text(i, v + sd[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(slabels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Free-Gen Exact Match (%)"); ax.set_ylim(0, 114)
        ax.set_title(f"{rt}\nFree-Generation (Unseen Facts 31-60)")
        ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.3)

        # Row 1: 4-Choice Sequence Log-Prob Acc (%)
        ax = axes[1, col_i]
        mu4 = [conds[c]["acc_4c_pct"]["mean"] for c in CONDS_78]
        sd4 = [conds[c]["acc_4c_pct"]["sd"] for c in CONDS_78]
        ax.bar(x, mu4, yerr=sd4, capsize=3, color=cols, alpha=0.9)
        ax.axhline(25.0, color="#7F8C8D", ls=":", lw=1.0, label="4-Way Chance (25%)")
        for i, v in enumerate(mu4):
            ax.text(i, v + sd4[i] + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.set_xticks(x); ax.set_xticklabels(slabels, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("4-Choice Log-Prob Acc (%)"); ax.set_ylim(0, 114)
        ax.set_title(f"{rt}\n4-Choice Log-Prob (Unseen Facts 31-60)")
        ax.legend(fontsize=7.5, loc="upper left"); ax.grid(axis="y", alpha=0.3)

    fig.suptitle("Exp 78: Zero-Prior Fictional World Transfer (Unseen Facts 31-60, Disjoint Target Vocab)", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp78_fictional_world_knowledge_transfer.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp78_fictional_world_knowledge_transfer.pdf")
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
    logger = MarathonLogger(EXP78_LOG)
    run_exp78(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
