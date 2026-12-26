"""
Part XVIII (TNN-XVIII "Liquid Growth"):
Task-ID-Free 10-Stage Continual Mitotic Adaptation (Exp 77),
Definitive Zero-Prior Fictional Knowledge Transfer (Exp 78),
Autonomous Continuous-Depth Wormhole Layer Migration (Exp 79),
and Bit-Exact Reversible BFP16 Integer-Ledger Weight Baking (Exp 80).

Strictly offline (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`), sequential single-LLM FP16
execution (`max_workers=1`, peak VRAM <= 10.5 GB < 12.4 GB), zero modifications to V1-V6/v8-v16 assets.
"""
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v16_mosaic.llm_pool_offline import (
    _encode_prompt_and_candidate,
    discover_offline_llm_pool,
    get_transformer_blocks,
    normalize_answer_text,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
LG_CACHE_DIR = REPO_ROOT / "data" / "liquid_growth_v17_cache"
WT2_TEST_PATH = REPO_ROOT / "data" / "v5_cache" / "wikitext2_test.txt"
MAX_PEAK_VRAM_GB = 10.5


def get_cached_llm_spec(short: str) -> Dict[str, Any]:
    """Looks up one verified offline cached LLM spec by short name (no network access)."""
    pool = discover_offline_llm_pool(smoke=False)
    for sp in pool:
        if sp["short"] == short:
            return sp
    raise FileNotFoundError(f"Offline cached LLM '{short}' not found in local HF cache!")


def get_mlp_down_proj(block: nn.Module) -> Tuple[nn.Module, bool]:
    """
    Returns `(down_proj_module, is_conv1d_transposed)` for the block's MLP output projection:
      - GPT-2: `block.mlp.c_proj` (`Conv1D`, weight shape `(d_ff, d_model)`, `is_conv1d=True`)
      - Qwen2 / Llama: `block.mlp.down_proj` (`nn.Linear`, weight shape `(d_model, d_ff)`, `is_conv1d=False`)
    """
    if hasattr(block, "mlp"):
        if hasattr(block.mlp, "down_proj"):
            return block.mlp.down_proj, False
        if hasattr(block.mlp, "c_proj"):
            return block.mlp.c_proj, True
    raise ValueError(f"Unsupported MLP down_proj layout on {type(block).__name__}")


def prebuild_cand_pack(tok: Any, items: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Pre-tokenizes `(prompt + cand_k)` 4-way candidate batches for fast differentiable live-hook training."""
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
    for bi, (_, _, f_ids, pl) in enumerate(seqs):
        L = len(f_ids)
        inp[bi, :L] = torch.tensor(f_ids, dtype=torch.long)
        att[bi, :L] = 1
        p_lens[bi] = pl
        c_lens[bi] = max(1, L - pl)
    y_true = torch.tensor([int(it["correct_idx"]) for it in items], dtype=torch.long)
    return {
        "inp": inp.view(len(items), 4, max_l),
        "att": att.view(len(items), 4, max_l),
        "p_lens": p_lens.view(len(items), 4),
        "c_lens": c_lens.view(len(items), 4),
        "y_true": y_true,
    }


def compute_cand_ce_loss(
    logits: torch.Tensor,
    inp_b: torch.Tensor,
    pl_b: torch.Tensor,
    cl_b: torch.Tensor,
    yb: torch.Tensor,
    temp: float = 2.0,
) -> torch.Tensor:
    """Differentiable length-normalized 4-candidate Sequence Log-Prob Cross-Entropy loss."""
    B = yb.shape[0]
    device = logits.device
    cand_scores = []
    for bi_row in range(B * 4):
        pl = int(pl_b[bi_row].item())
        cl = int(cl_b[bi_row].item())
        pred_l = logits[bi_row, pl - 1 : pl - 1 + cl].float()
        tgt_t = inp_b[bi_row, pl : pl + cl]
        lp = F.log_softmax(pred_l, dim=-1)[torch.arange(cl, device=device), tgt_t].mean()
        cand_scores.append(lp)
    scores_mat = torch.stack(cand_scores, dim=0).view(B, 4)
    return F.cross_entropy(scores_mat * temp, yb)


@torch.inference_mode()
def eval_free_gen_exact_match(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    hook_specs: Optional[List[Tuple[int, Any]]] = None,
    max_new_tokens: int = 4,
) -> float:
    """
    Tokenizer-independent free-generation Exact Match (%) at prompt anchor (greedy decoding).
    Supports optional live forward hooks `(block_idx, fn(h_anc, item_ids) -> h_new)` applied at
    the prompt's final anchor token position during the prefill step!
    """
    blocks = get_transformer_blocks(model)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    cur_ctx: Dict[str, Any] = {"anc_pos": None, "item_ids": None, "step0": False}
    handles = []
    if hook_specs:
        for b_idx, fn in hook_specs:
            def _mk_hk(f_ref):
                def _hk(_m, _inp, out):
                    if not cur_ctx["step0"]:
                        return out
                    hs = out[0] if isinstance(out, tuple) else out
                    pos = cur_ctx["anc_pos"]
                    iids = cur_ctx["item_ids"]
                    if pos is None or iids is None:
                        return out
                    hs_new = hs.clone()
                    ar = torch.arange(hs.shape[0], device=hs.device)
                    h_anc = hs[ar, pos].float()
                    h_rep = f_ref(h_anc, iids)
                    hs_new[ar, pos] = h_rep.to(dtype=hs.dtype)
                    return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                return _hk
            handles.append(blocks[b_idx].register_forward_hook(_mk_hk(fn)))

    correct = 0
    try:
        bs = 16
        for st in range(0, len(items), bs):
            sub = items[st : st + bs]
            B = len(sub)
            p_lists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in sub]
            ml = max(len(x) for x in p_lists)
            inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, ml), dtype=torch.long, device=device)
            pos = torch.zeros((B,), dtype=torch.long, device=device)
            for j, ids in enumerate(p_lists):
                inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[j, : len(ids)] = 1
                pos[j] = len(ids) - 1

            gen_tokens = [[] for _ in range(B)]
            cur_inp = inp
            cur_att = att
            cur_pos = pos
            for step in range(max_new_tokens):
                cur_ctx["step0"] = (step == 0)
                cur_ctx["anc_pos"] = cur_pos
                cur_ctx["item_ids"] = torch.arange(st, st + B, device=device)
                logits = model(input_ids=cur_inp, attention_mask=cur_att, use_cache=False).logits
                ar = torch.arange(B, device=device)
                nxt = logits[ar, cur_pos].argmax(dim=-1)  # (B,)
                for j in range(B):
                    gen_tokens[j].append(int(nxt[j].item()))
                # Append next token at each row's true sequence end
                new_ml = cur_inp.shape[1] + 1
                nxt_inp = torch.full((B, new_ml), pad_id, dtype=torch.long, device=device)
                nxt_att = torch.zeros((B, new_ml), dtype=torch.long, device=device)
                nxt_inp[:, :-1] = cur_inp
                nxt_att[:, :-1] = cur_att
                for j in range(B):
                    ep = int(cur_pos[j].item()) + 1
                    nxt_inp[j, ep] = nxt[j]
                    nxt_att[j, ep] = 1
                cur_inp = nxt_inp
                cur_att = nxt_att
                cur_pos = cur_pos + 1

            for j, it in enumerate(sub):
                pred_txt = normalize_answer_text(tok.decode(gen_tokens[j], skip_special_tokens=True))
                ans_txt = normalize_answer_text(it["answer_str"])
                first_w = pred_txt.split()[0] if pred_txt.split() else ""
                if ans_txt and (first_w == ans_txt or pred_txt.startswith(ans_txt)):
                    correct += 1
    finally:
        cur_ctx["step0"] = False
        cur_ctx["anc_pos"] = None
        cur_ctx["item_ids"] = None
        for h in handles:
            h.remove()

    return round(100.0 * correct / max(1, len(items)), 4)
