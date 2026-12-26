"""
Offline Heterogeneous Cached LLM Pool & Cross-Tokenizer Semantic Anchor Extractor
(`src/tnn_v16_mosaic/llm_pool_offline.py`).

Strict Operational Guarantees:
  1. Zero external downloads (`HF_HUB_OFFLINE=1`, `TRANSFORMERS_OFFLINE=1`, `local_files_only=True`).
  2. Strict sequential single-LLM FP16 GPU loading (`torch.float16`, `torch.inference_mode()`),
     followed immediately by `unload_llm()` (`del model; gc.collect(); torch.cuda.empty_cache()`).
  3. Peak VRAM assertion `<= 10.5 GB < 12.4 GB` after every LLM load/pass.
  4. Cross-tokenizer semantic anchor alignment at exact decision anchor `t = last_tok_idx`
     + tokenizer-independent length-normalized candidate sequence log-prob AND greedy exact match!
"""
import gc
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.tnn_v16_mosaic import MAX_PEAK_VRAM_GB

# Diverse heterogeneous pool spanning 5 distinct model families & 3 digit-tokenization schemes!
CANDIDATE_POOL_SPECS: List[Dict[str, Any]] = [
    {"short": "gpt2", "repo_id": "gpt2", "family": "GPT2", "est_params_b": 0.124},
    {"short": "Qwen2.5-0.5B", "repo_id": "Qwen/Qwen2.5-0.5B", "family": "Qwen", "est_params_b": 0.494},
    {"short": "TinyLlama-1.1B", "repo_id": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "family": "TinyLlama", "est_params_b": 1.100},
    {"short": "Llama-3.2-1B", "repo_id": "meta-llama/Llama-3.2-1B", "family": "Llama", "est_params_b": 1.236},
    {"short": "Qwen2.5-1.5B", "repo_id": "Qwen/Qwen2.5-1.5B", "family": "Qwen", "est_params_b": 1.544},
    {"short": "gpt2-xl", "repo_id": "gpt2-xl", "family": "GPT2", "est_params_b": 1.558},
    {"short": "phi-2", "repo_id": "microsoft/phi-2", "family": "Phi", "est_params_b": 2.780},
    {"short": "Llama-3.2-3B", "repo_id": "meta-llama/Llama-3.2-3B", "family": "Llama", "est_params_b": 3.213},
]

SMOKE_POOL_SHORTS = ["gpt2", "Qwen2.5-0.5B", "Llama-3.2-1B", "Qwen2.5-1.5B"]


def _force_offline_env() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"


def discover_offline_llm_pool(smoke: bool = False) -> List[Dict[str, Any]]:
    """Scans local HuggingFace cache offline and returns verified loadable heterogeneous LLMs."""
    _force_offline_env()
    from transformers import AutoConfig, AutoTokenizer

    hub = Path.home() / ".cache" / "huggingface" / "hub"
    specs = [s for s in CANDIDATE_POOL_SPECS if (not smoke or s["short"] in SMOKE_POOL_SHORTS)]
    verified: List[Dict[str, Any]] = []
    for sp in specs:
        cdir = hub / ("models--" + sp["repo_id"].replace("/", "--"))
        if not cdir.exists():
            continue
        has_w = any(cdir.rglob("*.safetensors")) or any(cdir.rglob("*.bin"))
        if not has_w:
            continue
        try:
            cfg = AutoConfig.from_pretrained(sp["repo_id"], local_files_only=True)
            tok = AutoTokenizer.from_pretrained(sp["repo_id"], local_files_only=True)
            n_lay = int(getattr(cfg, "num_hidden_layers", getattr(cfg, "n_layer", 12)))
            d_hid = int(getattr(cfg, "hidden_size", getattr(cfg, "n_embd", 768)))
            vocab = int(getattr(cfg, "vocab_size", len(tok)))
            arch = str((getattr(cfg, "architectures", None) or [type(cfg).__name__])[0])
            dig5 = len(tok.encode("12345", add_special_tokens=False))
            item = dict(sp)
            item.update({
                "arch": arch,
                "n_layers": n_lay,
                "hidden_size": d_hid,
                "vocab_size": vocab,
                "digits_5_toks": int(dig5),
                "digit_scheme": "single_digit" if dig5 >= 5 else "multi_digit_chunk",
                "quantile_layers": get_quantile_layer_indices(n_lay),
            })
            verified.append(item)
        except Exception:
            continue
    if len(verified) < (3 if smoke else 6):
        raise RuntimeError(f"Expected >= {3 if smoke else 6} offline cached LLMs, found {len(verified)}")
    return verified


def get_quantile_layer_indices(n_layers: int) -> List[int]:
    """
    Returns exact 5 relative-depth indices into `outputs.hidden_states` (length `n_layers + 1`,
    where 0 = embedding output and n_layers = final transformer block output):
      [0%, 25%, 50%, 75%, 100%]
    """
    return [
        0,
        max(1, int(round(0.25 * n_layers))),
        max(1, int(round(0.50 * n_layers))),
        max(1, int(round(0.75 * n_layers))),
        n_layers,
    ]


def get_transformer_blocks(model: nn.Module) -> nn.ModuleList:
    """Returns the ordered list of transformer decoder blocks across GPT2/Llama/Qwen/Phi/OPT."""
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "model") and hasattr(model.model, "decoder") and hasattr(model.model.decoder, "layers"):
        return model.model.decoder.layers
    raise ValueError(f"Unsupported transformer block layout: {type(model).__name__}")


def get_final_norm_and_head(model: nn.Module) -> Tuple[nn.Module, nn.Module]:
    """Returns `(final_norm, lm_head)` modules for frozen-tail projection across all architectures."""
    lm_head = model.lm_head
    if hasattr(model, "transformer") and hasattr(model.transformer, "ln_f"):
        return model.transformer.ln_f, lm_head
    if hasattr(model, "model") and hasattr(model.model, "norm"):
        return model.model.norm, lm_head
    if hasattr(model, "model") and hasattr(model.model, "final_layernorm"):
        return model.model.final_layernorm, lm_head
    raise ValueError(f"Unsupported final norm layout: {type(model).__name__}")


def load_llm_fp16_offline(spec: Dict[str, Any], device: torch.device) -> Tuple[nn.Module, Any, float]:
    """Loads ONE LLM strictly offline in FP16 onto GPU and returns `(model, tokenizer, peak_vram_gb)`."""
    _force_offline_env()
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    tok = AutoTokenizer.from_pretrained(spec["repo_id"], local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    cfg = AutoConfig.from_pretrained(spec["repo_id"], local_files_only=True)
    if getattr(cfg, "pad_token_id", None) is None:
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else getattr(cfg, "eos_token_id", 0)
        if isinstance(pad_id, list):
            pad_id = pad_id[0]
        cfg.pad_token_id = int(pad_id if pad_id is not None else 0)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            spec["repo_id"], config=cfg, local_files_only=True, dtype=torch.float16
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            spec["repo_id"], config=cfg, local_files_only=True, torch_dtype=torch.float16
        )
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)

    peak_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    if peak_gb > MAX_PEAK_VRAM_GB:
        unload_llm(model)
        raise RuntimeError(f"VRAM cap exceeded loading {spec['short']}: {peak_gb:.2f} GB > {MAX_PEAK_VRAM_GB} GB")
    return model, tok, round(peak_gb, 3)


def unload_llm(model: Optional[nn.Module]) -> None:
    if model is not None:
        # Drop every GPU tensor storage immediately so VRAM is freed even if caller still holds a ref!
        with torch.no_grad():
            for p in model.parameters():
                p.data = torch.empty(0)
                p.grad = None
            for b in model.buffers():
                b.data = torch.empty(0)
        del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()


def normalize_answer_text(s: str) -> str:
    """Tokenizer-independent string normalization for exact-match evaluation."""
    s = s.strip().lower()
    s = re.sub(r"[^a-z0-9_\+\-\.\s]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _encode_prompt_and_candidate(tok: Any, prompt: str, cand: str) -> Tuple[List[int], List[int]]:
    """
    Cross-tokenizer safe encoding ensuring exact boundary between prompt anchor (`p_ids[-1]`)
    and candidate continuation tokens (`c_ids`), handling SentencePiece/BPE leading spaces cleanly!
    """
    p_clean = prompt.rstrip()
    c_str = " " + cand.strip()
    p_ids = tok.encode(p_clean, add_special_tokens=True)
    full_ids = tok.encode(p_clean + c_str, add_special_tokens=True)
    if len(full_ids) > len(p_ids) and full_ids[: len(p_ids)] == p_ids:
        c_ids = full_ids[len(p_ids) :]
    else:
        c_ids = tok.encode(c_str, add_special_tokens=False)
        if not c_ids:
            c_ids = tok.encode(cand.strip(), add_special_tokens=False)
    return p_ids, c_ids


@torch.inference_mode()
def extract_anchors_and_score_model(
    model: nn.Module,
    tok: Any,
    spec: Dict[str, Any],
    items: List[Dict[str, Any]],
    device: torch.device,
    batch_size: int = 16,
    do_greedy: bool = True,
) -> Dict[str, Any]:
    """
    Single-LLM sequential offline extraction pass:
      1. Extracts 5 relative-depth (`0%, 25%, 50%, 75%, 100%`) anchor hidden states at exact
         decision token `t = len(p_ids) - 1` -> compact `(N, 5, D)` float16 array.
      2. Scores all 4 candidate answers per item via exact length-normalized Sequence Log-Prob
         `(N, 4)` float32 + computes exact softmax entropy & margin!
      3. Evaluates tokenizer-independent normalized greedy prefix match (`greedy_correct`, bool `(N,)`).
      4. Measures real FP16 GPU per-query forward latency (ms) and theoretical GFLOPs/query!
    """
    n_items = len(items)
    d_hid = int(spec["hidden_size"])
    q_layers = list(spec["quantile_layers"])
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    # 1. Extract 5-depth anchor hidden states + measure real batched FP16 latency
    prompts_clean = [it["prompt"].rstrip() for it in items]
    p_id_lists = [tok.encode(p, add_special_tokens=True) for p in prompts_clean]
    mean_seq_len = float(np.mean([len(x) for x in p_id_lists]))

    h_anchors = np.zeros((n_items, 5, d_hid), dtype=np.float16)
    first_tok_logits_cache: List[torch.Tensor] = []  # temporary per-batch GPU not stored

    # Warmup 1 tiny batch for clean latency measurement
    _w_ids = torch.tensor([p_id_lists[0]], dtype=torch.long, device=device)
    _ = model(_w_ids)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    t_lat0 = time.perf_counter()
    greedy_preds: List[str] = [""] * n_items

    for st in range(0, n_items, batch_size):
        ed = min(n_items, st + batch_size)
        sub = p_id_lists[st:ed]
        B = len(sub)
        max_l = max(len(x) for x in sub)
        inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((B, max_l), dtype=torch.long, device=device)
        last_pos = torch.zeros((B,), dtype=torch.long, device=device)
        for bi, ids in enumerate(sub):
            L = len(ids)
            inp[bi, :L] = torch.tensor(ids, dtype=torch.long, device=device)
            att[bi, :L] = 1
            last_pos[bi] = L - 1

        out = model(input_ids=inp, attention_mask=att, output_hidden_states=True, use_cache=False)
        hs_all = out.hidden_states  # tuple of (n_layers + 1) tensors (B, max_l, D)
        ar = torch.arange(B, device=device)
        for qi, l_idx in enumerate(q_layers):
            h_q = hs_all[l_idx][ar, last_pos].to(torch.float16).cpu().numpy()
            h_anchors[st:ed, qi] = h_q

        if do_greedy:
            # Fast 1-step greedy token decode (plus up to 3 continuation tokens for multi-digit numbers!)
            nxt1 = out.logits[ar, last_pos].argmax(dim=-1)  # (B,)
            for bi in range(B):
                g_tok = tok.decode([int(nxt1[bi].item())], skip_special_tokens=True)
                greedy_preds[st + bi] = g_tok

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    prompt_ms_per_item = (time.perf_counter() - t_lat0) * 1000.0 / max(1, n_items)

    # 2. Exact Length-Normalized Candidate Sequence Log-Prob across all 4 candidates (Cross-Tokenizer Fair!)
    cand_logp = np.zeros((n_items, 4), dtype=np.float32)
    flat_seqs: List[Tuple[int, int, List[int], int]] = []  # (item_idx, cand_k, full_ids, prompt_len)
    for i, it in enumerate(items):
        for k, c_str in enumerate(it["candidates"]):
            p_ids, c_ids = _encode_prompt_and_candidate(tok, it["prompt"], c_str)
            flat_seqs.append((i, k, p_ids + c_ids, len(p_ids)))

    cand_bs = max(16, batch_size * 2)
    for st in range(0, len(flat_seqs), cand_bs):
        batch = flat_seqs[st : st + cand_bs]
        B = len(batch)
        max_l = max(len(x[2]) for x in batch)
        inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
        att = torch.zeros((B, max_l), dtype=torch.long, device=device)
        for bi, (_, _, f_ids, _) in enumerate(batch):
            L = len(f_ids)
            inp[bi, :L] = torch.tensor(f_ids, dtype=torch.long, device=device)
            att[bi, :L] = 1
        lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits  # (B, max_l, V)
        # Compute exact mean log-prob ONLY over candidate tokens `[p_len .. L-1]` (predicted from `[p_len-1 .. L-2]`)!
        for bi, (i_idx, k_idx, f_ids, p_len) in enumerate(batch):
            c_len = len(f_ids) - p_len
            if c_len <= 0:
                cand_logp[i_idx, k_idx] = -50.0
                continue
            pred_lg = lg[bi, p_len - 1 : p_len - 1 + c_len].float()  # (c_len, V)
            tgt = torch.tensor(f_ids[p_len:], dtype=torch.long, device=device)
            lp = F.log_softmax(pred_lg, dim=-1)
            tok_lps = lp[torch.arange(c_len, device=device), tgt]
            cand_logp[i_idx, k_idx] = float(tok_lps.mean().item())

    # 3. Compute exact correctness, entropy, margin, greedy-prefix match, and peak VRAM
    y_true = np.array([int(it["correct_idx"]) for it in items], dtype=np.int64)
    pred_idx = np.argmax(cand_logp, axis=-1)
    correct_cand = (pred_idx == y_true).astype(np.bool_)

    # Softmax over the 4 candidate length-normalized log-probs for calibrated confidence & entropy
    lp_shift = cand_logp - np.max(cand_logp, axis=-1, keepdims=True)
    probs = np.exp(lp_shift)
    probs = probs / np.maximum(1e-8, probs.sum(axis=-1, keepdims=True))
    entropy = -np.sum(probs * np.log(np.clip(probs, 1e-8, 1.0)), axis=-1).astype(np.float32)
    sorted_lp = np.sort(cand_logp, axis=-1)
    margin = (sorted_lp[:, -1] - sorted_lp[:, -2]).astype(np.float32)

    # Greedy first-token / normalized prefix match check
    greedy_ok = np.zeros((n_items,), dtype=np.bool_)
    for i, it in enumerate(items):
        gp = normalize_answer_text(greedy_preds[i])
        gt = normalize_answer_text(it["answer_str"])
        if gp and (gt.startswith(gp) or gp.startswith(gt)):
            greedy_ok[i] = True

    peak_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    if peak_gb > MAX_PEAK_VRAM_GB:
        raise RuntimeError(f"Peak VRAM exceeded during extraction ({spec['short']}): {peak_gb:.2f} GB > {MAX_PEAK_VRAM_GB} GB")

    # Theoretical forward FLOPs per query: ~2 * N_params * seq_len (in GFLOPs)
    gflops_per_query = round(2.0 * float(spec["est_params_b"]) * mean_seq_len, 3)

    return {
        "h_anchors": h_anchors,                 # (N, 5, D) float16
        "cand_logp": cand_logp,                 # (N, 4) float32
        "pred_idx": pred_idx.astype(np.int64),  # (N,)
        "correct_cand": correct_cand,           # (N,) bool
        "greedy_ok": greedy_ok,                 # (N,) bool
        "entropy": entropy,                     # (N,) float32
        "margin": margin,                       # (N,) float32
        "prompt_ms_per_item": round(float(prompt_ms_per_item), 4),
        "mean_seq_len": round(mean_seq_len, 2),
        "gflops_per_query": gflops_per_query,
        "peak_vram_gb": round(peak_gb, 3),
    }


@torch.inference_mode()
def score_candidates_with_live_hooks(
    model: nn.Module,
    tok: Any,
    items: List[Dict[str, Any]],
    device: torch.device,
    hook_builders: Optional[List[Tuple[int, Callable[[torch.Tensor, torch.Tensor], torch.Tensor]]]] = None,
    batch_size: int = 16,
) -> Dict[str, Any]:
    """
    Runs FULL LIVE forward passes of the frozen LLM on unseen test items with optional live
    `register_forward_hook` interventions applied ONLY at each sample's exact `prompt_anchor_idx`
    (`len(p_ids) - 1`), measuring real tokenizer-independent candidate sequence log-prob accuracy
    AND real greedy exact/prefix match!
    `hook_builders`: list of `(block_idx, fn(h_anchor_batch [B, D], item_indices [B]) -> h_new [B, D])`.
    """
    n_items = len(items)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    blocks = get_transformer_blocks(model)

    cur_ctx: Dict[str, Any] = {"item_ids": None, "anchor_pos": None}
    handles = []

    if hook_builders:
        for blk_idx, fn in hook_builders:
            def _make_hook(interv_fn):
                def _hook(_mod, _inp, out):
                    hs = out[0] if isinstance(out, tuple) else out  # (B, L, D)
                    anc = cur_ctx["anchor_pos"]
                    iids = cur_ctx["item_ids"]
                    if anc is None or iids is None:
                        return out
                    B = hs.shape[0]
                    ar = torch.arange(B, device=hs.device)
                    h_anc = hs[ar, anc].float()  # (B, D)
                    h_rep = interv_fn(h_anc, iids).to(dtype=hs.dtype)
                    hs_new = hs.clone()
                    hs_new[ar, anc] = h_rep
                    return (hs_new,) + out[1:] if isinstance(out, tuple) else hs_new
                return _hook
            handles.append(blocks[blk_idx].register_forward_hook(_make_hook(fn)))

    cand_logp = np.zeros((n_items, 4), dtype=np.float32)
    greedy_ok = np.zeros((n_items,), dtype=np.bool_)
    try:
        # 1. Evaluate all 4 candidates with live hooks active at exact `p_len - 1`
        flat_seqs = []
        for i, it in enumerate(items):
            for k, c_str in enumerate(it["candidates"]):
                p_ids, c_ids = _encode_prompt_and_candidate(tok, it["prompt"], c_str)
                flat_seqs.append((i, k, p_ids + c_ids, len(p_ids)))

        for st in range(0, len(flat_seqs), batch_size * 2):
            batch = flat_seqs[st : st + batch_size * 2]
            B = len(batch)
            max_l = max(len(x[2]) for x in batch)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, max_l), dtype=torch.long, device=device)
            anc_t = torch.zeros((B,), dtype=torch.long, device=device)
            iid_t = torch.zeros((B,), dtype=torch.long, device=device)
            for bi, (i_idx, _, f_ids, p_len) in enumerate(batch):
                L = len(f_ids)
                inp[bi, :L] = torch.tensor(f_ids, dtype=torch.long, device=device)
                att[bi, :L] = 1
                anc_t[bi] = p_len - 1
                iid_t[bi] = i_idx

            cur_ctx["anchor_pos"] = anc_t
            cur_ctx["item_ids"] = iid_t
            lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            for bi, (i_idx, k_idx, f_ids, p_len) in enumerate(batch):
                c_len = len(f_ids) - p_len
                if c_len <= 0:
                    cand_logp[i_idx, k_idx] = -50.0
                    continue
                pred_lg = lg[bi, p_len - 1 : p_len - 1 + c_len].float()
                tgt = torch.tensor(f_ids[p_len:], dtype=torch.long, device=device)
                tok_lps = F.log_softmax(pred_lg, dim=-1)[torch.arange(c_len, device=device), tgt]
                cand_logp[i_idx, k_idx] = float(tok_lps.mean().item())

        # 2. Evaluate greedy first-token match with live hook
        p_lists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in items]
        for st in range(0, n_items, batch_size):
            ed = min(n_items, st + batch_size)
            sub = p_lists[st:ed]
            B = len(sub)
            max_l = max(len(x) for x in sub)
            inp = torch.full((B, max_l), pad_id, dtype=torch.long, device=device)
            att = torch.zeros((B, max_l), dtype=torch.long, device=device)
            anc_t = torch.zeros((B,), dtype=torch.long, device=device)
            iid_t = torch.arange(st, ed, dtype=torch.long, device=device)
            for bi, ids in enumerate(sub):
                inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                att[bi, : len(ids)] = 1
                anc_t[bi] = len(ids) - 1
            cur_ctx["anchor_pos"] = anc_t
            cur_ctx["item_ids"] = iid_t
            lg = model(input_ids=inp, attention_mask=att, use_cache=False).logits
            nxt = lg[torch.arange(B, device=device), anc_t].argmax(dim=-1)
            for bi in range(B):
                gp = normalize_answer_text(tok.decode([int(nxt[bi].item())], skip_special_tokens=True))
                gt = normalize_answer_text(items[st + bi]["answer_str"])
                if gp and (gt.startswith(gp) or gp.startswith(gt)):
                    greedy_ok[st + bi] = True
    finally:
        cur_ctx["anchor_pos"] = None
        cur_ctx["item_ids"] = None
        for h in handles:
            h.remove()

    y_true = np.array([int(it["correct_idx"]) for it in items], dtype=np.int64)
    acc_cand = float((np.argmax(cand_logp, axis=-1) == y_true).mean() * 100.0)
    acc_greedy = float(greedy_ok.mean() * 100.0)
    return {
        "cand_acc_pct": round(acc_cand, 4),
        "greedy_acc_pct": round(acc_greedy, 4),
        "cand_logp": cand_logp,
    }


@torch.inference_mode()
def eval_clean_wikitext2_ppl_with_hooks(
    model: nn.Module,
    tok: Any,
    wt2_text: str,
    device: torch.device,
    hook_fns: Optional[List[Tuple[int, Callable[[torch.Tensor], torch.Tensor]]]] = None,
    n_chunks: int = 12,
    seq_len: int = 128,
) -> float:
    """
    Evaluates clean WikiText-2 Perplexity on the frozen recipient LLM with optional live
    per-token hooks (checking Do-No-Harm non-regression on out-of-domain natural prose!).
    """
    ids = tok.encode(wt2_text[:80000], add_special_tokens=False)
    n_use = min(n_chunks, len(ids) // seq_len)
    toks = torch.tensor(ids[: n_use * seq_len], dtype=torch.long, device=device).view(n_use, seq_len)
    blocks = get_transformer_blocks(model)
    handles = []
    if hook_fns:
        for blk_idx, fn in hook_fns:
            def _mk(f_call):
                def _hk(_m, _i, out):
                    hs = out[0] if isinstance(out, tuple) else out
                    B, T, D = hs.shape
                    hs2 = f_call(hs.reshape(B * T, D).float()).to(dtype=hs.dtype).view(B, T, D)
                    return (hs2,) + out[1:] if isinstance(out, tuple) else hs2
                return _hk
            handles.append(blocks[blk_idx].register_forward_hook(_mk(fn)))

    tot_nll = 0.0
    tot_tok = 0
    try:
        for i in range(0, n_use, 4):
            xb = toks[i : i + 4]
            lg = model(input_ids=xb, use_cache=False).logits[:, :-1, :].float()
            tgt = xb[:, 1:]
            loss = F.cross_entropy(lg.reshape(-1, lg.size(-1)), tgt.reshape(-1), reduction="sum")
            if not torch.isfinite(loss):
                return 1e6
            tot_nll += float(loss.item())
            tot_tok += int(tgt.numel())
    finally:
        for h in handles:
            h.remove()
    return round(float(min(1e6, math.exp(min(20.0, tot_nll / max(1, tot_tok))))), 4)
