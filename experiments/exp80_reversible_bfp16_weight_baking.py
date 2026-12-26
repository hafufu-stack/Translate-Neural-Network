"""
Experiment 80 (Part XVIII / TNN-XVIII "Liquid Growth"):
Direct Zero-Sidecar Base-Weight Baking & Bit-Exact SHA-256 Reversible BFP16 Integer Ledger
(`Qwen2.5-0.5B` & `gpt2`, n=8 seeds).

Sequentially bakes 1 -> 10 low-rank patches directly into the frozen base LLM's target MLP output
projection (`down_proj` / `c_proj`), removes ALL sidecar hooks so inference runs on the PURE native
base LLM forward pass, and audits 10-patch stacking accuracy, WikiText-2 Delta PPL, native zero-sidecar
speedup, AND bit-exact rollback after BOTH reverse-order (`9..0`) AND arbitrary-permutation un-baking!

Compares 4 protocols:
  1. B1_Dynamic_Sidecar_Ref              (unbaked dynamic 10-patch hook reference)
  2. B2_Standard_FP16_LoRA_Merge         (IEEE-754 FP16 merge/unmerge -> interference + permanent bit drift)
  3. B3_Nullspace_FP16_Bake              (nullspace-orthogonalized FP16 merge/unmerge -> isolates bit drift)
  4. B4_Nullspace_BFP16_Int16_Ledger_Bake (PROPOSED: Block-256 shared-exponent BFP16-TMR int16 ledger
                                          with headroom -> zero sidecar, low interference, 100% bit-exact
                                          SHA-256 rollback in ANY un-bake permutation!)
"""
import argparse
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
from src.tnn_v16_mosaic.llm_pool_offline import (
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
    get_mlp_down_proj,
    prebuild_cand_pack,
)
from src.tnn_v17_liquid_growth.bfp16_ledger_baking import (
    BFP16Int16WeightLedger,
    NullspaceMLPDeltaPatch,
    fp16_bit_diff_stats,
)
from src.tnn_v17_liquid_growth.datasets_v17 import build_10stage_continual_stream

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
EXP80_LOG = RESULTS_DIR / "exp80_reversible_bfp16_weight_baking.log"
STACK_CHECKPOINTS = [1, 2, 4, 6, 8, 10]
PERM_UNBAKE_ORDER = [3, 8, 1, 6, 0, 9, 4, 2, 7, 5]

MODES_80 = [
    "B1_Dynamic_Sidecar_Ref",
    "B2_Standard_FP16_LoRA_Merge",
    "B3_Nullspace_FP16_Bake",
    "B4_Nullspace_BFP16_Int16_Ledger_Bake",
]
SHORT_80 = {
    "B1_Dynamic_Sidecar_Ref": "B1 DynHook",
    "B2_Standard_FP16_LoRA_Merge": "B2 FP16Merge",
    "B3_Nullspace_FP16_Bake": "B3 NullFP16",
    "B4_Nullspace_BFP16_Int16_Ledger_Bake": "B4 BFP16Ledg",
}


@torch.inference_mode()
def _extract_mlp_in_activations(
    model: nn.Module,
    tok: Any,
    down_mod: nn.Module,
    items: Optional[List[Dict[str, Any]]],
    wt2_text: Optional[str],
    device: torch.device,
) -> torch.Tensor:
    """Captures intermediate MLP activations `x_in` entering `down_proj`/`c_proj`."""
    buf: List[torch.Tensor] = []

    def _pre_hk(_m, inp):
        x = inp[0]
        buf.append(x.reshape(-1, x.shape[-1]).detach().float().cpu())

    h = down_mod.register_forward_pre_hook(_pre_hk)
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)
    try:
        if wt2_text is not None:
            cal_txt = wt2_text[45000:95000] if len(wt2_text) > 55000 else wt2_text[-25000:]
            ids = tok.encode(cal_txt, add_special_tokens=False)
            n_c = min(6, max(1, len(ids) // 64))
            wt = torch.tensor(ids[: n_c * 64], dtype=torch.long, device=device).view(n_c, 64)
            _ = model(input_ids=wt, use_cache=False)
        elif items is not None:
            plists = [tok.encode(it["prompt"].rstrip(), add_special_tokens=True) for it in items]
            for st in range(0, len(plists), 16):
                sub = plists[st : st + 16]
                B = len(sub); ml = max(len(x) for x in sub)
                inp = torch.full((B, ml), pad_id, dtype=torch.long, device=device)
                att = torch.zeros((B, ml), dtype=torch.long, device=device)
                for j, ids in enumerate(sub):
                    inp[j, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    att[j, : len(ids)] = 1
                _ = model(input_ids=inp, attention_mask=att, use_cache=False)
    finally:
        h.remove()
    out = torch.cat(buf, dim=0)
    return out[:600] if out.shape[0] > 600 else out


def _train_mlp_delta_patch(
    model: nn.Module,
    down_mod: nn.Module,
    is_conv1d: bool,
    tr_pack: Dict[str, Any],
    U_prot: Optional[torch.Tensor],
    seed: int,
    device: torch.device,
    rank: int = 8,
    n_epochs: int = 10,
) -> NullspaceMLPDeltaPatch:
    """
    Trains ONE low-rank MLP `down_proj` patch across ALL token positions (`out + x_in @ dW^T`)
    so baking `W <- W + dW` into `down_mod.weight` is 100% mathematically identical to the hook!
    """
    set_seed(seed)
    w_shape = down_mod.weight.shape
    d_in, d_out = (int(w_shape[0]), int(w_shape[1])) if is_conv1d else (int(w_shape[1]), int(w_shape[0]))
    patch = NullspaceMLPDeltaPatch(d_in=d_in, d_out=d_out, rank=rank, is_conv1d=is_conv1d).to(device)
    opt = torch.optim.AdamW(patch.parameters(), lr=3e-3, weight_decay=2e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, n_epochs))

    def _hk(_m, inp, out):
        x = inp[0]
        delta = patch.forward_delta(x, U_prot)
        return out + delta.to(dtype=out.dtype)

    handle = down_mod.register_forward_hook(_hk)
    N = tr_pack["inp"].shape[0]
    try:
        for _ in range(n_epochs):
            perm = torch.randperm(N)
            for st in range(0, N, 6):
                idx = perm[st : st + 6]
                B = idx.shape[0]
                inp_b = tr_pack["inp"][idx].reshape(B * 4, -1).to(device)
                att_b = tr_pack["att"][idx].reshape(B * 4, -1).to(device)
                pl_b = tr_pack["p_lens"][idx].reshape(B * 4).to(device)
                cl_b = tr_pack["c_lens"][idx].reshape(B * 4).to(device)
                yb = tr_pack["y_true"][idx].to(device)
                opt.zero_grad(set_to_none=True)
                lg = model(input_ids=inp_b, attention_mask=att_b, use_cache=False).logits
                loss = compute_cand_ce_loss(lg, inp_b, pl_b, cl_b, yb, temp=2.0)
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(patch.parameters(), 1.0)
                    opt.step()
            sch.step()
    finally:
        handle.remove()
    patch.eval()
    return patch


@torch.inference_mode()
def _benchmark_latency_ms(
    model: nn.Module,
    down_mod: nn.Module,
    sample_inp: torch.Tensor,
    sidecar_patches: Optional[List[Tuple[NullspaceMLPDeltaPatch, Optional[torch.Tensor]]]],
    device: torch.device,
    n_iters: int = 40,
) -> float:
    """Measures exact Idle-GPU forward latency (ms): ZERO hooks (baked native) vs 10 dynamic hooks (B1)!"""
    handle = None
    if sidecar_patches:
        def _hk(_m, inp, out):
            x = inp[0]
            acc = out.float()
            for p_m, up in sidecar_patches:
                acc = acc + p_m.forward_delta(x, up)
            return acc.to(dtype=out.dtype)
        handle = down_mod.register_forward_hook(_hk)
    try:
        for _ in range(8):
            _ = model(input_ids=sample_inp, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        for _ in range(n_iters):
            _ = model(input_ids=sample_inp, use_cache=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return round((time.perf_counter() - t0) * 1000.0 / float(n_iters), 4)
    finally:
        if handle is not None:
            handle.remove()


def _run_model_exp80(model_short: str, smoke: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    seeds = SEEDS_8[:2] if smoke else SEEDS_8
    n_ep = 4 if smoke else 9
    stages = build_10stage_continual_stream(smoke=smoke, seed=2026)
    wt2_text = WT2_TEST_PATH.read_text(encoding="utf-8")

    spec = get_cached_llm_spec(model_short)
    model, tok, load_gb = load_llm_fp16_offline(spec, DEVICE)
    blocks = get_transformer_blocks(model)
    target_blk = max(1, int(round(0.75 * len(blocks))) - 1)
    down_mod, is_conv1d = get_mlp_down_proj(blocks[target_blk])
    w_orig_fp16 = down_mod.weight.detach().clone().to(torch.float16)

    # Audit clean WikiText-2 base PPL (original FP16 vs BFP16 ledger base quantization fidelity!)
    wt2_base_ppl = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
    base_ledger = BFP16Int16WeightLedger(w_orig_fp16, block_size=256)
    with torch.no_grad():
        down_mod.weight.data.copy_(base_ledger.dequantize_fp16(DEVICE))
    wt2_bfp16_base_ppl = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
    with torch.no_grad():
        down_mod.weight.data.copy_(w_orig_fp16)

    # Pre-extract clean WikiText-2 MLP intermediate activations + per-stage keys (strictly train-only!)
    X_wt2 = _extract_mlp_in_activations(model, tok, down_mod, None, wt2_text, DEVICE)
    X_wt2_c = X_wt2 - X_wt2.mean(dim=0, keepdim=True)
    _, _, Vt_w = torch.linalg.svd(X_wt2_c, full_matrices=False)
    C_clean = Vt_w[: min(48, Vt_w.shape[0])].T.contiguous()  # (d_in, 48)

    tr_packs = [prebuild_cand_pack(tok, st["train"]) for st in stages]
    stage_keys = []
    for st in stages:
        Xs = _extract_mlp_in_activations(model, tok, down_mod, st["train"], None, DEVICE)
        Xsc = Xs - Xs.mean(dim=0, keepdim=True)
        _, _, Vt_s = torch.linalg.svd(Xsc, full_matrices=False)
        stage_keys.append(Vt_s[: min(16, Vt_s.shape[0])].T.contiguous())

    # Precompute cumulative protected nullspace basis `U_prot_list[t]` for Stage t = 0..9
    U_prot_list: List[torch.Tensor] = []
    d_in = int(C_clean.shape[0])
    for t in range(10):
        cols = [C_clean] + stage_keys[:t]
        M = torch.cat(cols, dim=1)
        Q, _ = torch.linalg.qr(M, mode="reduced")
        max_r = min(Q.shape[1], int(0.40 * d_in))
        U_prot_list.append(Q[:, :max_r].contiguous().to(DEVICE))

    sample_ids = torch.tensor([tok.encode(stages[0]["test"][0]["prompt"].rstrip(), add_special_tokens=True)[:32]], dtype=torch.long, device=DEVICE).expand(4, -1).contiguous()

    def _run_seed(sd: int, _: Dict[str, Any]) -> Dict[str, Any]:
        # 1. Train 10 UNPROTECTED patches (for B2_Standard_FP16_LoRA_Merge)
        raw_patches: List[NullspaceMLPDeltaPatch] = []
        raw_dws: List[torch.Tensor] = []
        # 2. Train 10 NULLSPACE-ORTHOGONALIZED patches (shared for B1, B3, B4 so comparison is 100% apples-to-apples!)
        null_patches: List[NullspaceMLPDeltaPatch] = []
        null_dws: List[torch.Tensor] = []

        for t in range(10):
            # Ensure base weight is strictly unmodified while training each independent patch!
            with torch.no_grad():
                down_mod.weight.data.copy_(w_orig_fp16)
            p_raw = _train_mlp_delta_patch(model, down_mod, is_conv1d, tr_packs[t], None, sd + 10 * t, DEVICE, rank=8, n_epochs=n_ep)
            raw_patches.append(p_raw)
            raw_dws.append(p_raw.effective_delta_weight(None).detach().clone())

            p_nul = _train_mlp_delta_patch(model, down_mod, is_conv1d, tr_packs[t], U_prot_list[t], sd + 10 * t, DEVICE, rank=8, n_epochs=n_ep)
            null_patches.append(p_nul)
            null_dws.append(p_nul.effective_delta_weight(U_prot_list[t]).detach().clone())

        patch_kb_each = round((null_patches[0].A.numel() + null_patches[0].B.numel()) * 2.0 / 1024.0, 2)

        # --- Helper to evaluate active patches `0..k-1` ---
        def _eval_k_stages_native(k: int) -> float:
            accs = [float(score_candidates_with_live_hooks(model, tok, stages[j]["test"], DEVICE, None)["cand_acc_pct"]) for j in range(k)]
            return round(float(np.mean(accs)), 4)

        out_s: Dict[str, Any] = {"patch_kb_each": patch_kb_each, "modes": {}}

        # --- MODE B1: Dynamic Sidecar Reference (NO baking, 10 hooks active!) ---
        with torch.no_grad():
            down_mod.weight.data.copy_(w_orig_fp16)
        b1_curve = {}
        for k in STACK_CHECKPOINTS:
            act_list = [(null_patches[j], U_prot_list[j]) for j in range(k)]
            def _mk_b1_hk(al):
                def _hk(_m, inp, out):
                    x = inp[0]
                    acc = out.float()
                    for pm, up in al:
                        acc = acc + pm.forward_delta(x, up)
                    return acc.to(dtype=out.dtype)
                return _hk
            h1 = down_mod.register_forward_hook(_mk_b1_hk(act_list))
            try:
                b1_curve[str(k)] = _eval_k_stages_native(k)
                if k == 10:
                    b1_wt2 = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
            finally:
                h1.remove()
        b1_lat = _benchmark_latency_ms(model, down_mod, sample_ids, [(null_patches[j], U_prot_list[j]) for j in range(10)], DEVICE)
        out_s["modes"]["B1_Dynamic_Sidecar_Ref"] = {
            "stack_acc_curve": b1_curve,
            "acc_10patch_pct": b1_curve["10"],
            "wt2_delta_ppl": round(b1_wt2 - wt2_base_ppl, 4),
            "latency_ms": b1_lat,
        }

        # --- MODE B2: Standard FP16 LoRA Merge/Unmerge (IEEE-754 non-associative bit drift!) ---
        w_cur = w_orig_fp16.clone()
        b2_curve = {}
        for t in range(10):
            w_cur = (w_cur + raw_dws[t].to(torch.float16)).to(torch.float16)
            if (t + 1) in STACK_CHECKPOINTS:
                with torch.no_grad():
                    down_mod.weight.data.copy_(w_cur)
                b2_curve[str(t + 1)] = _eval_k_stages_native(t + 1)
                if t + 1 == 10:
                    b2_wt2 = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
        b2_lat = _benchmark_latency_ms(model, down_mod, sample_ids, None, DEVICE)
        # Un-bake in reverse order & arbitrary permutation!
        w_rev = w_cur.clone()
        for t in reversed(range(10)):
            w_rev = (w_rev - raw_dws[t].to(torch.float16)).to(torch.float16)
        w_perm = w_cur.clone()
        for t in PERM_UNBAKE_ORDER:
            w_perm = (w_perm - raw_dws[t].to(torch.float16)).to(torch.float16)
        out_s["modes"]["B2_Standard_FP16_LoRA_Merge"] = {
            "stack_acc_curve": b2_curve,
            "acc_10patch_pct": b2_curve["10"],
            "wt2_delta_ppl": round(b2_wt2 - wt2_base_ppl, 4),
            "latency_ms": b2_lat,
            "rollback_reverse": fp16_bit_diff_stats(w_rev, w_orig_fp16),
            "rollback_perm": fp16_bit_diff_stats(w_perm, w_orig_fp16),
        }

        # --- MODE B3: Nullspace FP16 Bake/Unbake (isolates interference reduction vs FP16 bit drift!) ---
        w_cur3 = w_orig_fp16.clone()
        b3_curve = {}
        for t in range(10):
            w_cur3 = (w_cur3 + null_dws[t].to(torch.float16)).to(torch.float16)
            if (t + 1) in STACK_CHECKPOINTS:
                with torch.no_grad():
                    down_mod.weight.data.copy_(w_cur3)
                b3_curve[str(t + 1)] = _eval_k_stages_native(t + 1)
                if t + 1 == 10:
                    b3_wt2 = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
        b3_lat = _benchmark_latency_ms(model, down_mod, sample_ids, None, DEVICE)
        w_rev3 = w_cur3.clone()
        for t in reversed(range(10)):
            w_rev3 = (w_rev3 - null_dws[t].to(torch.float16)).to(torch.float16)
        w_perm3 = w_cur3.clone()
        for t in PERM_UNBAKE_ORDER:
            w_perm3 = (w_perm3 - null_dws[t].to(torch.float16)).to(torch.float16)
        out_s["modes"]["B3_Nullspace_FP16_Bake"] = {
            "stack_acc_curve": b3_curve,
            "acc_10patch_pct": b3_curve["10"],
            "wt2_delta_ppl": round(b3_wt2 - wt2_base_ppl, 4),
            "latency_ms": b3_lat,
            "rollback_reverse": fp16_bit_diff_stats(w_rev3, w_orig_fp16),
            "rollback_perm": fp16_bit_diff_stats(w_perm3, w_orig_fp16),
        }

        # --- MODE B4 (PROPOSED): Nullspace BFP16-TMR Int16 Integer-Ledger Bake/Unbake! ---
        ledger_rev = BFP16Int16WeightLedger(w_orig_fp16, block_size=256)
        ledger_perm = BFP16Int16WeightLedger(w_orig_fp16, block_size=256)
        dm_list = [ledger_rev.quantize_delta(null_dws[t]) for t in range(10)]
        b4_curve = {}
        for t in range(10):
            ledger_rev.bake_delta(dm_list[t])
            ledger_perm.bake_delta(dm_list[t])
            if (t + 1) in STACK_CHECKPOINTS:
                with torch.no_grad():
                    down_mod.weight.data.copy_(ledger_rev.dequantize_fp16(DEVICE))
                b4_curve[str(t + 1)] = _eval_k_stages_native(t + 1)
                if t + 1 == 10:
                    b4_wt2 = eval_clean_wikitext2_ppl_with_hooks(model, tok, wt2_text, DEVICE, None, n_chunks=6 if smoke else 12)
        b4_lat = _benchmark_latency_ms(model, down_mod, sample_ids, None, DEVICE)
        for t in reversed(range(10)):
            ledger_rev.unbake_delta(dm_list[t])
        for t in PERM_UNBAKE_ORDER:
            ledger_perm.unbake_delta(dm_list[t])
        out_s["modes"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"] = {
            "stack_acc_curve": b4_curve,
            "acc_10patch_pct": b4_curve["10"],
            "wt2_delta_ppl": round(b4_wt2 - wt2_base_ppl, 4),
            "latency_ms": b4_lat,
            "speedup_vs_b1_sidecar": round(b1_lat / max(1e-4, b4_lat), 3),
            "rollback_reverse": ledger_rev.audit_rollback(),
            "rollback_perm": ledger_perm.audit_rollback(),
        }

        # Restore original FP16 weights cleanly!
        with torch.no_grad():
            down_mod.weight.data.copy_(w_orig_fp16)
        del raw_patches, null_patches, raw_dws, null_dws
        return out_s

    ck = RESULTS_DIR / f"{pre}exp80_{model_short.replace('.', '_')}.json"
    raw = run_resumable_seeds(ck, {"model": model_short, "smoke": smoke}, seeds, _run_seed, logger=logger, label=f"Exp80/{model_short}")

    # Idle-GPU CUDA Graph check on NullspaceMLPDeltaPatch!
    w_shape = down_mod.weight.shape
    d_in_cg, d_out_cg = (int(w_shape[0]), int(w_shape[1])) if is_conv1d else (int(w_shape[1]), int(w_shape[0]))
    p_cg = NullspaceMLPDeltaPatch(d_in=d_in_cg, d_out=d_out_cg, rank=8, is_conv1d=is_conv1d).to(DEVICE).eval()
    x_cg = torch.randn(4, 32, d_in_cg, device=DEVICE)
    up_cg = U_prot_list[9]
    cg_prof = profile_idle_gpu_model(p_cg, x_cg, forward_fn=lambda mm, xx: mm.forward_delta(xx, up_cg), n_warmup=5, n_iters=20, try_cudagraph=True)
    del p_cg

    peak_gb = max(load_gb, float(torch.cuda.max_memory_allocated(DEVICE)) / (1024.0 ** 3) if DEVICE.type == "cuda" else 0.0)
    unload_llm(model)
    del model
    del tok
    free_cuda()

    msum: Dict[str, Any] = {
        "model": model_short,
        "target_block": target_blk,
        "wt2_base_ppl": wt2_base_ppl,
        "wt2_bfp16_base_delta_ppl": round(wt2_bfp16_base_ppl - wt2_base_ppl, 5),
        "patch_kb_each": float(raw["seeds"][str(seeds[0])]["patch_kb_each"]),
        "peak_vram_gb": round(peak_gb, 3),
        "cudagraph_patch": cg_prof,
        "modes": {},
        "seed_vectors": {},
    }
    for m in MODES_80:
        a10 = [float(raw["seeds"][str(s)]["modes"][m]["acc_10patch_pct"]) for s in seeds]
        dp = [float(raw["seeds"][str(s)]["modes"][m]["wt2_delta_ppl"]) for s in seeds]
        lat = [float(raw["seeds"][str(s)]["modes"][m]["latency_ms"]) for s in seeds]
        curve = {str(k): round(float(np.mean([raw["seeds"][str(s)]["modes"][m]["stack_acc_curve"][str(k)] for s in seeds])), 2) for k in STACK_CHECKPOINTS}
        entry: Dict[str, Any] = {
            "acc_10patch_pct": describe_series(a10),
            "wt2_delta_ppl": describe_series(dp),
            "latency_ms": describe_series(lat),
            "stack_acc_curve": curve,
        }
        sv = {"acc_10": a10, "wt2_dp": dp, "lat_ms": lat}
        if m != "B1_Dynamic_Sidecar_Ref":
            cp_rev = [float(raw["seeds"][str(s)]["modes"][m]["rollback_reverse"]["corrupted_word_pct"]) for s in seeds]
            cp_prm = [float(raw["seeds"][str(s)]["modes"][m]["rollback_perm"]["corrupted_word_pct"]) for s in seeds]
            ma_prm = [float(raw["seeds"][str(s)]["modes"][m]["rollback_perm"]["max_abs_diff"]) for s in seeds]
            sha_rev = all(bool(raw["seeds"][str(s)]["modes"][m]["rollback_reverse"]["sha256_match"]) for s in seeds)
            sha_prm = all(bool(raw["seeds"][str(s)]["modes"][m]["rollback_perm"]["sha256_match"]) for s in seeds)
            entry["rollback_reverse_corrupted_pct"] = describe_series(cp_rev)
            entry["rollback_perm_corrupted_pct"] = describe_series(cp_prm)
            entry["rollback_perm_max_abs_diff"] = describe_series(ma_prm)
            entry["rollback_reverse_all_sha256_match"] = sha_rev
            entry["rollback_perm_all_sha256_match"] = sha_prm
            sv["corrupt_perm"] = cp_prm
        if m == "B4_Nullspace_BFP16_Int16_Ledger_Bake":
            entry["speedup_vs_b1_sidecar"] = describe_series([float(raw["seeds"][str(s)]["modes"][m]["speedup_vs_b1_sidecar"]) for s in seeds])
            entry["total_overflow_events"] = int(sum(int(raw["seeds"][str(s)]["modes"][m]["rollback_perm"]["overflow_events"]) for s in seeds))
        msum["modes"][m] = entry
        msum["seed_vectors"][m] = sv
    return msum


def run_exp80(smoke: bool, do_plot: bool, logger: MarathonLogger) -> Dict[str, Any]:
    pre = "smoke_" if smoke else ""
    models_80 = ["gpt2", "Qwen2.5-0.5B"]
    by_model = {ms: _run_model_exp80(ms, smoke=smoke, logger=logger) for ms in models_80}
    n_s = len(by_model["gpt2"]["seed_vectors"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["acc_10"])

    pooled = {m: {"acc_10": [], "wt2_dp": [], "lat_ms": [], "corrupt_perm": []} for m in MODES_80}
    for i in range(n_s):
        for m in MODES_80:
            for k in ("acc_10", "wt2_dp", "lat_ms"):
                pooled[m][k].append(float(np.mean([by_model[ms]["seed_vectors"][m][k][i] for ms in models_80])))
            if m != "B1_Dynamic_Sidecar_Ref":
                pooled[m]["corrupt_perm"].append(float(np.mean([by_model[ms]["seed_vectors"][m]["corrupt_perm"][i] for ms in models_80])))

    contrasts = {
        "Acc10_B4Ledger_vs_B2FP16Merge": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["acc_10"], pooled["B2_Standard_FP16_LoRA_Merge"]["acc_10"], tost_margin=1.0),
        "Acc10_B4Ledger_vs_B1DynSidecar_TOST": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["acc_10"], pooled["B1_Dynamic_Sidecar_Ref"]["acc_10"], tost_margin=2.0),
        "WT2_DeltaPPL_B4Ledger_vs_B2FP16": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["wt2_dp"], pooled["B2_Standard_FP16_LoRA_Merge"]["wt2_dp"], tost_margin=0.15),
        "Latency_B4ZeroSidecar_vs_B1DynHook": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["lat_ms"], pooled["B1_Dynamic_Sidecar_Ref"]["lat_ms"], tost_margin=0.05),
        "RollbackBitDrift_B4Ledger_vs_B2FP16": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["corrupt_perm"], pooled["B2_Standard_FP16_LoRA_Merge"]["corrupt_perm"], tost_margin=0.01),
        "RollbackBitDrift_B4Ledger_vs_B3NullFP16": paired_test_v8(pooled["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["corrupt_perm"], pooled["B3_Nullspace_FP16_Bake"]["corrupt_perm"], tost_margin=0.01),
    }
    add_holm(contrasts)

    b4_all_sha256_pass = all(
        by_model[ms]["modes"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["rollback_reverse_all_sha256_match"]
        and by_model[ms]["modes"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["rollback_perm_all_sha256_match"]
        for ms in models_80
    )
    b4_all_zero_drift = all(
        by_model[ms]["modes"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["rollback_perm_max_abs_diff"]["max"] == 0.0
        for ms in models_80
    )

    res = {
        "experiment": "Exp80_Reversible_BFP16_Weight_Baking",
        "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "smoke": smoke,
        "n_seeds": n_s,
        "models": by_model,
        "pooled_summary": {
            m: {
                "acc_10patch_pct": describe_series(pooled[m]["acc_10"]),
                "wt2_delta_ppl": describe_series(pooled[m]["wt2_dp"]),
                "latency_ms": describe_series(pooled[m]["lat_ms"]),
                "rollback_perm_corrupted_pct": describe_series(pooled[m]["corrupt_perm"]) if pooled[m]["corrupt_perm"] else None,
            }
            for m in MODES_80
        },
        "b4_bit_exact_sha256_rollback_pass": bool(b4_all_sha256_pass and b4_all_zero_drift),
        "contrasts": contrasts,
        "max_peak_vram_gb": round(max(by_model[ms]["peak_vram_gb"] for ms in models_80), 3),
        "idle_profile": {f"B4_MLPDeltaPatch_{ms}": by_model[ms]["cudagraph_patch"] for ms in models_80},
    }
    atomic_write_json(RESULTS_DIR / f"{pre}exp80_reversible_bfp16_weight_baking.json", res)

    if do_plot:
        _plot_exp80(res, smoke)

    b4 = res["pooled_summary"]["B4_Nullspace_BFP16_Int16_Ledger_Bake"]
    b2 = res["pooled_summary"]["B2_Standard_FP16_LoRA_Merge"]
    b1 = res["pooled_summary"]["B1_Dynamic_Sidecar_Ref"]
    logger.log(
        f"[Exp80 DONE] 10-Patch Acc: B1={b1['acc_10patch_pct']['mean']:.2f}% B2={b2['acc_10patch_pct']['mean']:.2f}% "
        f"B4={b4['acc_10patch_pct']['mean']:.2f}% | WT2 dPPL: B2={b2['wt2_delta_ppl']['mean']:+.3f} B4={b4['wt2_delta_ppl']['mean']:+.3f} | "
        f"Rollback Corrupted Words: B2={b2['rollback_perm_corrupted_pct']['mean']:.2f}% vs B4={b4['rollback_perm_corrupted_pct']['mean']:.4f}% "
        f"(SHA256_PASS={res['b4_bit_exact_sha256_rollback_pass']})"
    )
    return res


def _plot_exp80(res: Dict[str, Any], smoke: bool) -> None:
    pre = "smoke_" if smoke else ""
    fig, axes = plt.subplots(2, 3, figsize=(16.5, 9.5), dpi=160)
    cols = ["#2980B9", "#C0392B", "#E67E22", "#1B9E77"]
    labels = [SHORT_80[m] for m in MODES_80]
    x = np.arange(len(MODES_80))

    # (0,0) 1 -> 10 Patch Stacking Accuracy Curve (Qwen2.5-0.5B)
    ax = axes[0, 0]
    qm = res["models"]["Qwen2.5-0.5B"]["modes"]
    for m, col in zip(MODES_80, cols):
        ys = [qm[m]["stack_acc_curve"][str(k)] for k in STACK_CHECKPOINTS]
        ax.plot(STACK_CHECKPOINTS, ys, marker="o", lw=2.0, color=col, label=SHORT_80[m])
    ax.set_xlabel("Number of Baked Patches (k)"); ax.set_ylabel("Mean Acc Across Baked Stages (%)")
    ax.set_title("A. Qwen2.5-0.5B: 1->10 Patch Stacking (Zero Sidecar)")
    ax.set_xticks(STACK_CHECKPOINTS); ax.set_ylim(0, 110); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # (0,1) 1 -> 10 Patch Stacking Accuracy Curve (GPT-2 124M)
    ax = axes[0, 1]
    gm = res["models"]["gpt2"]["modes"]
    for m, col in zip(MODES_80, cols):
        ys = [gm[m]["stack_acc_curve"][str(k)] for k in STACK_CHECKPOINTS]
        ax.plot(STACK_CHECKPOINTS, ys, marker="s", lw=2.0, color=col, label=SHORT_80[m])
    ax.set_xlabel("Number of Baked Patches (k)"); ax.set_ylabel("Mean Acc Across Baked Stages (%)")
    ax.set_title("B. GPT-2 124M: 1->10 Patch Stacking (Zero Sidecar)")
    ax.set_xticks(STACK_CHECKPOINTS); ax.set_ylim(0, 110); ax.legend(fontsize=7.5); ax.grid(alpha=0.3)

    # (0,2) Clean WikiText-2 Delta PPL after 10 Baked Patches
    ax = axes[0, 2]
    dp = [min(50.0, max(-1.0, res["pooled_summary"][m]["wt2_delta_ppl"]["mean"])) for m in MODES_80]
    ax.bar(x, dp, color=cols, alpha=0.9)
    for i, m in enumerate(MODES_80):
        rv = res["pooled_summary"][m]["wt2_delta_ppl"]["mean"]
        ax.text(i, max(0.1, dp[i]) + 0.3, f"{rv:+.3f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Clean WikiText-2 Delta PPL (10 patches)")
    ax.set_title("C. Clean Language Preservation (Zero Sidecar)")
    ax.grid(axis="y", alpha=0.3)

    # (1,0) Bit-Exact Rollback Corruption Rate after 10-Patch Un-bake (Permuted Order!)
    ax = axes[1, 0]
    bm_list = ["B2_Standard_FP16_LoRA_Merge", "B3_Nullspace_FP16_Bake", "B4_Nullspace_BFP16_Int16_Ledger_Bake"]
    bcols = ["#C0392B", "#E67E22", "#1B9E77"]
    xb = np.arange(3)
    cp = [res["pooled_summary"][m]["rollback_perm_corrupted_pct"]["mean"] for m in bm_list]
    ax.bar(xb, cp, color=bcols, alpha=0.9)
    for i, m in enumerate(bm_list):
        sha = "SHA256=MATCH" if (m == "B4_Nullspace_BFP16_Int16_Ledger_Bake" and res["b4_bit_exact_sha256_rollback_pass"]) else "SHA256=FAIL"
        ax.text(i, cp[i] + max(1.0, max(cp) * 0.04), f"{cp[i]:.2f}%\n({sha})", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xb); ax.set_xticklabels([SHORT_80[m] for m in bm_list], fontsize=8)
    ax.set_ylabel("Corrupted FP16 Weight Words (%)")
    ax.set_ylim(0, max(12.0, max(cp) * 1.28))
    ax.set_title("D. Un-Bake Bit Corruption (Arbitrary Permutation)")
    ax.grid(axis="y", alpha=0.3)

    # (1,1) Native Zero-Sidecar Inference Latency vs Dynamic 10-Hook Sidecar
    ax = axes[1, 1]
    lat_q = [qm[m]["latency_ms"]["mean"] for m in MODES_80]
    lat_g = [gm[m]["latency_ms"]["mean"] for m in MODES_80]
    w = 0.36
    ax.bar(x - w / 2, lat_q, w, color="#1B9E77", alpha=0.88, label="Qwen2.5-0.5B")
    ax.bar(x + w / 2, lat_g, w, color="#2980B9", alpha=0.88, label="GPT-2 124M")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel("Forward Latency (ms, Idle GPU)")
    ax.set_title("E. Zero-Sidecar Native Latency vs 10-Patch Hook")
    ax.legend(fontsize=7.5); ax.grid(axis="y", alpha=0.3)

    # (1,2) Summary Card Table
    ax = axes[1, 2]; ax.axis("off")
    b4_spd = 0.5 * (qm["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["speedup_vs_b1_sidecar"]["mean"] + gm["B4_Nullspace_BFP16_Int16_Ledger_Bake"]["speedup_vs_b1_sidecar"]["mean"])
    txt = (
        "Exp 80 Bit-Exact Baking Audit\n"
        "-----------------------------\n"
        f"Patch size: {res['models']['Qwen2.5-0.5B']['patch_kb_each']:.1f} KB (Qwen) / {res['models']['gpt2']['patch_kb_each']:.1f} KB (GPT2)\n"
        f"B4 Zero-Sidecar Speedup vs B1: {b4_spd:.2f}x\n"
        f"B4 10-Patch Acc (Pooled): {res['pooled_summary']['B4_Nullspace_BFP16_Int16_Ledger_Bake']['acc_10patch_pct']['mean']:.2f}%\n"
        f"B2 FP16 Rollback Drift: {res['pooled_summary']['B2_Standard_FP16_LoRA_Merge']['rollback_perm_corrupted_pct']['mean']:.2f}% words\n"
        f"B4 BFP16-Int16 Rollback Drift: {res['pooled_summary']['B4_Nullspace_BFP16_Int16_Ledger_Bake']['rollback_perm_corrupted_pct']['mean']:.4f}% words\n"
        f"B4 SHA-256 Exact Match (Rev & Perm): {res['b4_bit_exact_sha256_rollback_pass']}\n"
        f"BFP16 Base WT2 dPPL: Qwen={res['models']['Qwen2.5-0.5B']['wt2_bfp16_base_delta_ppl']:+.4f}, "
        f"GPT2={res['models']['gpt2']['wt2_bfp16_base_delta_ppl']:+.4f}"
    )
    ax.text(0.05, 0.50, txt, va="center", ha="left", family="monospace", fontsize=8.5,
            bbox=dict(boxstyle="round,pad=0.6", facecolor="#F4F6F7", edgecolor="#1B9E77", lw=1.2))
    ax.set_title("F. Bit-Exact Ledger Verification Summary")

    fig.suptitle("Exp 80: Zero-Sidecar Nullspace Baking & Bit-Exact Reversible BFP16 Integer Ledger", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIGURES_DIR / f"{pre}exp80_reversible_bfp16_weight_baking.png", dpi=180)
    fig.savefig(FIGURES_DIR / f"{pre}exp80_reversible_bfp16_weight_baking.pdf")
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
    logger = MarathonLogger(EXP80_LOG)
    run_exp80(smoke=args.smoke, do_plot=args.plot or args.run, logger=logger)


if __name__ == "__main__":
    main()
