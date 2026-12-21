"""
Comprehensive Pre-Test for Project TNN-VII & TNN-LLM (Exp 31 -- Exp 35):
  1. FastSpinorWaveGather (SlotFactorizedSpinorGather + CudaInlineFused probe) numerical
     equivalence (max_abs_diff < 1e-5) vs unfused 2-tap gather & autograd gradient checks.
  2. Parameter budgets (+/- 1.0%) across Exp 31, Exp 32, Exp 33B, Exp 34, Exp 35 (+ Iso-MAC).
  3. SNN-Genesis chaotic oscillator empirical ACF(1) > 0.25 & bounded variance.
  4. CUDA Graph bit-exact replay (< 1e-6 max abs diff) on Q4, Q5, G5, and R3.
  5. Offline gpt2 (local_files_only=True) Window-32 mask causality test (t=2 -> t=50 == 0.0
     on P1 vs > 0.0 on P5) + cached-hidden equivalence + live O(1) KV generation.
  6. 2-epoch GPU smoke training across all 5 experiment families (no NaN/Inf).
  7. Statistical suite sanity check (paired_test_v7 + Holm-Bonferroni + BPB TOST).
"""
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.tnn_v7 import (
    CONDITIONS_V7_G,
    CONDITIONS_V7_Q,
    EXP33B_MODELS,
    EXP34_MODELS,
    EXP35_MODELS,
    QUANT_MODES_V7,
    CUDAGraphV7Wrapper,
    CudaFusedRegisterSpinorGather,
    GPT2WindowBackbone,
    SlotFactorizedSpinorGather,
    add_holm,
    build_exp31_model,
    build_exp32_model,
    build_exp33b_model,
    build_exp34_lm,
    build_exp35_model,
    compute_chsh_score,
    count_params,
    eval_mqar_metrics,
    free_cuda,
    get_exp32_shock_loaders,
    get_exp35_gpt2_narrative_loaders,
    get_task_lma_loaders,
    get_task_lmb_loaders,
    get_task_qa_loaders,
    get_task_qb_loaders,
    get_task_qc_loaders,
    get_task_ra_loaders,
    get_task_rb_loaders,
    model_macs_v7,
    paired_test_v7,
    probe_and_build_cuda_fused_gather,
    set_seed,
    snn_chaos_step,
    time_ms,
    unfused_2tap_spinor_gather,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_tol(n: int, target: int, tol: float = 0.01) -> bool:
    return abs(n - target) / float(target) <= tol


def check_1_fast_gather() -> bool:
    print("== 1. FastSpinorWaveGather Equivalence & Autograd Check ==")
    ok = True
    B, L_buf, N, dh, Bf = 8, 14, 16, 32, 4
    probe = probe_and_build_cuda_fused_gather(try_compile=True)
    print(f"  probe: has_wsl_triton={probe['has_wsl_triton']} has_inline_cuda={probe['has_inline_cuda']} ({probe['reason']})")

    slot_gather = SlotFactorizedSpinorGather(N, L_buf, B_freq=Bf).to(DEV)
    cuda_gather = CudaFusedRegisterSpinorGather(N, L_buf, B_freq=Bf, try_compile=False).to(DEV)

    for mode in ("pos_softmax", "cos_wave", "complex_spinor"):
        ring = torch.randn(B, L_buf, N, dh, device=DEV, requires_grad=True)
        delta = torch.rand(B, N, N, device=DEV) * (L_buf - 1.05)
        delta.requires_grad_(True)
        A = F.softmax(torch.randn(B, N, N, device=DEV), dim=-1).detach().requires_grad_(True)
        w_far = torch.sigmoid(2.0 * (delta.detach() - 1.5)).requires_grad_(True)
        omega = torch.tensor([0.4, 0.9, 1.6, 2.5], device=DEV, requires_grad=True)
        theta = (torch.randn(N, Bf, device=DEV) * 0.25).requires_grad_(True)
        eta = (torch.rand(Bf, device=DEV) * 0.05).requires_grad_(True)

        ref = unfused_2tap_spinor_gather(
            ring, delta, A, w_far, mode=mode, omega=omega, theta_phase=theta, eta_decohere=eta, B_freq=Bf
        )
        got = slot_gather(
            ring, delta, A, w_far, mode=mode, omega=omega, theta_phase=theta, eta_decohere=eta
        )

        max_diff = max(float((a - b).abs().max().item()) for a, b in zip(ref, got))
        eq_ok = max_diff < 1e-5
        ok &= eq_ok

        # Autograd parity check
        loss_ref = sum(t.pow(2).sum() for t in ref)
        loss_got = sum(t.pow(2).sum() for t in got)
        grads_to_check = [ring, delta, A]
        if mode != "pos_softmax":
            grads_to_check.extend([omega, theta, eta])
        g_ref = torch.autograd.grad(loss_ref, grads_to_check, retain_graph=True)
        g_got = torch.autograd.grad(loss_got, grads_to_check, retain_graph=True)
        grad_diff = max(float((ga - gb).abs().max().item()) for ga, gb in zip(g_ref, g_got))
        grad_nz = all(float(gb.abs().max().item()) > 0.0 and torch.isfinite(gb).all().item() for gb in g_got)
        ok &= (grad_diff < 1e-3) and grad_nz

        cuda_str = ""
        if probe["has_inline_cuda"]:
            with torch.no_grad():
                cu = cuda_gather(
                    ring.detach(), delta.detach(), A.detach(), w_far.detach(),
                    mode=mode, omega=omega.detach(), theta_phase=theta.detach(), eta_decohere=eta.detach()
                )
            cu_diff = max(float((a.detach() - b).abs().max().item()) for a, b in zip(ref, cu))
            ok &= (cu_diff < 1e-5)
            cuda_str = f" cuda_fwd_diff={cu_diff:.2e}"

        print(
            f"  mode={mode:15s} fwd_diff={max_diff:.2e} ({'OK' if eq_ok else 'FAIL'}) "
            f"grad_diff={grad_diff:.2e} grad_nz={grad_nz}{cuda_str}"
        )
    return ok


def check_2_param_budgets() -> bool:
    print("== 2. Parameter Budgets (+/- 1.0%) & Iso-MAC Calibration ==")
    ok = True

    print("  -- Exp 31 (Q1..Q5 x 8K/24K x Q-A/Q-B/Q-C) --")
    for tgt in (8000, 24000):
        for tname, din, dout, lbuf in [("Q-A", 14, 4, 12), ("Q-B", 10, 2, 14), ("Q-C", 10, 2, 12)]:
            for cond in CONDITIONS_V7_Q:
                m = build_exp31_model(cond, din, dout, target=tgt, l_buf=lbuf)
                n = count_params(m)
                fl = check_tol(n, tgt)
                ok &= fl
                if not fl:
                    print(f"    FAIL {tname} {tgt} {cond}: {n}")
    print(f"  Exp 31 all 30 configs within +/-1.0%: {'OK' if ok else 'FAIL'}")

    print("  -- Exp 32 (G1..G5 x 8K/24K) --")
    ok32 = True
    for tgt in (8000, 24000):
        for cond in CONDITIONS_V7_G:
            m = build_exp32_model(cond, d_in=16, d_out=4, target=tgt, l_buf=14)
            n = count_params(m)
            fl = check_tol(n, tgt)
            ok32 &= fl
            print(f"    [{tgt:5d}] {cond:38s} params={n:5d} ({'OK' if fl else 'FAIL'})")
    ok &= ok32

    print("  -- Exp 33B (R1..R6 @ 24K x R-A/R-B) --")
    for tname, din, T in [("R-A", 10, 196), ("R-B", 12, 128)]:
        r3 = build_exp33b_model("R3_TNN_VII_FP32", d_in=din, d_out=10, target=24000, T=T)
        r3_macs = model_macs_v7(r3, T, per_step_readout=False)
        for mname in EXP33B_MODELS:
            m = build_exp33b_model(mname, d_in=din, d_out=10, target=24000, T=T)
            n = count_params(m)
            macs = model_macs_v7(m, T, per_step_readout=False)
            ratio = macs / r3_macs
            p_ok = check_tol(n, 24000)
            iso_ok = True if "IsoMAC" not in mname else (1.00 <= ratio <= 1.25)
            ok &= p_ok and iso_ok
            print(f"    [{tname}] {mname:32s} params={n:5d} ({'OK' if p_ok else 'FAIL'}) MACs={macs:10,.0f} ({ratio:.2f}x R3 {'OK' if iso_ok else 'FAIL'})")

    print("  -- Exp 34 (LM1..LM6 @ 64K/256K x LM-A/LM-B + O(1) vs O(T) memory) --")
    lma_meta = get_task_lma_loaders(batch_size=32)
    v_lma = int(lma_meta["vocab_size"])
    print(f"    LM-A corpus_bytes={lma_meta['corpus_bytes']} test_bytes={lma_meta['test_bytes']} vocab={v_lma}")
    for v_name, vsz in [("LM-A", v_lma), ("LM-B", 64)]:
        for tgt in (64000, 256000):
            lm6 = build_exp34_lm("LM6_ExoCortex_WindowGPT_TNN_VII_LM", vocab_size=vsz, target=tgt, T_ref=128)
            lm6_mac = lm6.analytical_macs_per_token(128)
            for mname in EXP34_MODELS:
                m = build_exp34_lm(mname, vocab_size=vsz, target=tgt, T_ref=128)
                n = count_params(m)
                p_ok = check_tol(n, tgt)
                mac = m.analytical_macs_per_token(128)
                ratio = mac / lm6_mac
                iso_ok = True if mname != "LM3_IsoMAC_Causal_GPT_RoPE" else (1.00 <= ratio <= 1.25)
                mem64 = m.state_memory_kb(64)["measured_kb"]
                mem512 = m.state_memory_kb(512)["measured_kb"]
                ok &= p_ok and iso_ok
                extra = f" tnn_share={m.tnn_param_share():.2f}" if hasattr(m, "tnn_param_share") else ""
                print(
                    f"    [{v_name} {tgt:6d}] {mname:36s} params={n:6d} ({'OK' if p_ok else 'FAIL'}) "
                    f"MAC/tok={mac:8,.0f} ({ratio:.2f}x {'OK' if iso_ok else 'FAIL'}) KB(64->512)={mem64:.1f}->{mem512:.1f}{extra}"
                )

    print("  -- Exp 35 (GPT-2 124M Frozen + 64K Trainable Adapters/Sidecars) --")
    bb = GPT2WindowBackbone(window=32, device=DEV)
    for mname in EXP35_MODELS:
        m = build_exp35_model(mname, backbone=bb, target=64000, device=DEV)
        n = count_params(m)
        if mname in ("P0_FullKV_GPT2_Ceiling", "P1_Window32_Frozen_GPT2"):
            p_ok = (n == 0)
        else:
            p_ok = check_tol(n, 64000)
        ok &= p_ok
        print(f"    {mname:38s} trainable_params={n:6d} ({'OK' if p_ok else 'FAIL'})")
        if mname == "P2_Window32_IsoParam_LoRA":
            del m
            free_cuda()
    del bb
    free_cuda()
    return ok


def check_3_snn_chaos_acf() -> bool:
    print("== 3. SNN-Genesis Chaotic Oscillator ACF(1) & Boundedness Check ==")
    N = 16
    z = 0.55 * torch.sin(torch.arange(1, N * 3 + 1, dtype=torch.float32).view(1, N, 3) * 1.61803398875)
    drive = 0.20 * torch.sin(torch.arange(N * 3, dtype=torch.float32).view(1, N, 3) * 0.7)
    traj = []
    for t in range(300):
        drive_t = drive + 0.10 * math.sin(0.17 * t)
        z = snn_chaos_step(z, drive_t)
        traj.append(z.clone())
    seq = torch.stack(traj, dim=0)  # (300, 1, N, 3)
    flat = seq.squeeze(1).reshape(300, -1).numpy()
    acfs = []
    for c in range(flat.shape[1]):
        x0 = flat[:-1, c] - flat[:-1, c].mean()
        x1 = flat[1:, c] - flat[1:, c].mean()
        denom = math.sqrt(float((x0 * x0).sum() * (x1 * x1).sum()))
        acfs.append(float((x0 * x1).sum() / max(1e-12, denom)))
    mean_acf1 = float(np.mean(acfs))
    std_val = float(flat.std())
    max_abs = float(np.abs(flat).max())
    acf_ok = (mean_acf1 > 0.25) and (std_val > 0.15) and (max_abs < 1.0)
    print(f"  SNN-Genesis z(t): mean_ACF(1)={mean_acf1:.4f} (>0.25) std={std_val:.4f} (>0.15) max|z|={max_abs:.4f} {'OK' if acf_ok else 'FAIL'}")
    return acf_ok


def check_4_cudagraph() -> bool:
    print("== 4. CUDA Graph Bit-Exact Replay Check (Q4, Q5, G5, R3) ==")
    if not torch.cuda.is_available():
        print("  SKIP (CUDA not available)")
        return True
    ok = True
    xe_q = torch.randn(32, 20, 10, device=DEV)
    xe_g = torch.randn(32, 24, 16, device=DEV)
    xe_r = torch.randn(16, 128, 10, device=DEV)

    cases = [
        ("Q4", build_exp31_model("Q4_SQubit_Spinor_Born_Static3D", 10, 2, target=8000, l_buf=12), xe_q),
        ("Q5", build_exp31_model("Q5_SQubit_ContextualPauli_Static3D", 10, 2, target=8000, l_buf=12), xe_q),
        ("G5", build_exp32_model("G5_SurprisePhase_SNNGenesis_Chaos", 16, 4, target=8000, l_buf=14), xe_g),
        ("R3", build_exp33b_model("R3_TNN_VII_FP32", 10, 10, target=24000, T=196, l_buf=32), xe_r),
        ("R6", build_exp33b_model("R6_TNN_VII_4BitDelay_ChaosSR", 10, 10, target=24000, T=196, l_buf=32), xe_r),
    ]
    for label, model, x in cases:
        model = model.to(DEV).eval()
        gr = CUDAGraphV7Wrapper(model, x, return_sequence=True)
        with torch.no_grad():
            ref = model(x, return_sequence=True)
            got = gr(x)
            diff = float((got - ref).abs().max().item())
        ms = time_ms(gr, x)
        cg_ok = diff < 1e-6
        ok &= cg_ok
        print(f"  {label:4s} CUDAGraph max_abs_diff={diff:.2e} latency={ms:.3f}ms {'OK' if cg_ok else 'FAIL'}")
        del gr, model
        free_cuda()
    return ok


def check_5_gpt2_window32_causality() -> bool:
    print("== 5. Offline GPT-2 Window-32 Mask Causality & Sidecar Propagation Check ==")
    bb = GPT2WindowBackbone(window=32, device=DEV)
    p5 = build_exp35_model("P5_Window32_TNN_VII_Liquid_Sidecar", backbone=bb, target=64000, device=DEV).eval()
    ids_a = torch.randint(100, 2000, (2, 64), device=DEV)
    ids_b = ids_a.clone()
    ids_b[:, 2] = (ids_a[:, 2] + 37) % 5000  # modify t=2 (< 50 - 32)

    with torch.no_grad():
        # (a) Single-layer Window-32 exact 0.0 causality check (t=2 -> t=50, 50 - 2 = 48 >= 32)
        bb._set_window_mask(True)
        pos = torch.arange(ids_a.shape[1], device=DEV).unsqueeze(0)
        emb_a = bb.gpt2.transformer.wte(ids_a) + bb.gpt2.transformer.wpe(pos)
        emb_b = bb.gpt2.transformer.wte(ids_b) + bb.gpt2.transformer.wpe(pos)
        h0_a = bb.gpt2.transformer.h[0](emb_a)[0]
        h0_b = bb.gpt2.transformer.h[0](emb_b)[0]
        diff_l0_t10 = float((h0_a[:, 10] - h0_b[:, 10]).abs().max().item())
        diff_l0_t50 = float((h0_a[:, 50] - h0_b[:, 50]).abs().max().item())

        # (b) All-12-layer direct attention weight beyond W=32 must be exact 0.0
        out_att = bb.gpt2.transformer(input_ids=ids_a, output_attentions=True)
        idx = torch.arange(ids_a.shape[1], device=DEV)
        far_mask = (idx.unsqueeze(1) - idx.unsqueeze(0)) >= 32
        max_far_att = max(float(att[:, :, far_mask].abs().max().item()) for att in out_att.attentions)

        # (c) P1 (Window-32) vs P0 (Full-KV) logits diverge beyond W=32
        lg_p0_a = bb.forward_full_kv(ids_a)
        lg_p1_a = bb.forward_win32_logits(ids_a)
        p1_vs_p0_diff = float((lg_p0_a[:, 50] - lg_p1_a[:, 50]).abs().max().item())

        # (d) Cached hidden equivalence & P5 cross-window propagation
        h_a = bb.extract_win32_hidden(ids_a)
        lg_e2e = p5(ids_a)
        lg_cached = p5.forward_from_cached_hidden(h_a)
        cache_diff = float((lg_e2e - lg_cached).abs().max().item())

        lg_p5_a = p5(ids_a)
        lg_p5_b = p5(ids_b)
        diff_p5_t50 = float((lg_p5_a[:, 50] - lg_p5_b[:, 50]).abs().max().item())

        # Live O(1) KV generation check
        gen_out = p5.generate(ids_a[:1, :40], max_new_tokens=8, temperature=0.0)

    c_ok = (
        (diff_l0_t50 == 0.0)
        and (diff_l0_t10 > 0.0)
        and (max_far_att == 0.0)
        and (p1_vs_p0_diff > 0.0)
        and (diff_p5_t50 > 0.0)
        and (cache_diff < 1e-4)
        and (gen_out.shape == (1, 48))
    )
    print(
        f"  Layer0 diff@t=10={diff_l0_t10:.3e} diff@t=50={diff_l0_t50:.3e} (must be 0.0) | "
        f"12L max_far_attn={max_far_att:.1e} (must be 0.0) | P1vsP0@t=50={p1_vs_p0_diff:.3e} | "
        f"P5 diff@t=50={diff_p5_t50:.3e} (>0) | cache_diff={cache_diff:.2e} | gen_shape={tuple(gen_out.shape)} "
        f"{'OK' if c_ok else 'FAIL'}"
    )
    del p5, bb
    free_cuda()
    return c_ok


def check_6_smoke_training() -> bool:
    print("== 6. 2-Epoch GPU Smoke Training Across All 5 Experiment Families ==")
    ok = True

    # Exp 31: Q5 on Q-C + CHSH check
    d_qc = get_task_qc_loaders(batch_size=512)
    m_qc = build_exp31_model("Q5_SQubit_ContextualPauli_Static3D", d_qc["d_in"], d_qc["d_out"], target=8000, l_buf=d_qc["l_buf"]).to(DEV)
    opt = torch.optim.AdamW(m_qc.parameters(), lr=1e-2)
    for ep in range(2):
        m_qc.train()
        for xb, yb in d_qc["train"]:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_qc(xb, return_sequence=True).reshape(-1, 2), yb.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    m_qc.eval()
    with torch.no_grad():
        xb, yb = next(iter(d_qc["test"]))
        lg = m_qc(xb, return_sequence=True)
        chsh = compute_chsh_score(lg, d_qc["test_ab"][:xb.shape[0]].to(DEV), yb)
    print(f"  Exp 31 (Q5 on Q-C): 2-ep loss={float(loss.detach()):.4f} S_CHSH={chsh:.3f} OK")
    del m_qc, opt, d_qc
    free_cuda()

    # Exp 32: G5 on Exp32 Shock
    d_32 = get_exp32_shock_loaders(batch_size=512)
    m_32 = build_exp32_model("G5_SurprisePhase_SNNGenesis_Chaos", d_32["d_in"], d_32["d_out"], target=8000, l_buf=d_32["l_buf"]).to(DEV)
    opt = torch.optim.AdamW(m_32.parameters(), lr=1e-2)
    for ep in range(2):
        m_32.set_epoch(ep, 60)
        m_32.train()
        for xb, yb in d_32["train"]:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_32(xb, return_sequence=True).reshape(-1, 4), yb.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    m_32.eval()
    with torch.no_grad():
        xb, _ = next(iter(d_32["test"]))
        _ = m_32(xb, return_sequence=True)
        g_traj = m_32.last_gate_traj
    print(f"  Exp 32 (G5 Shock): 2-ep loss={float(loss.detach()):.4f} gate_mean={float(g_traj.mean()):.3f} OK")
    del m_32, opt, d_32
    free_cuda()

    # Exp 33B: R3 on R-A (T=196) + 4 quant modes
    d_ra = get_task_ra_loaders(batch_size=128)
    m_ra = build_exp33b_model("R3_TNN_VII_FP32", d_ra["d_in"], d_ra["d_out"], target=24000, T=196).to(DEV)
    opt = torch.optim.AdamW(m_ra.parameters(), lr=3e-3)
    for ep in range(2):
        m_ra.set_epoch(ep, 60)
        m_ra.train()
        for xb, yb in d_ra["train"]:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(m_ra(xb, return_sequence=False), yb)
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    m_ra.eval()
    with torch.no_grad():
        xb, _ = next(iter(d_ra["test"]))
        for qm in QUANT_MODES_V7:
            o = m_ra(xb, quant_mode=qm)
            assert torch.isfinite(o).all()
    print(f"  Exp 33B (R3 on R-A T=196 + 4 quant modes): 2-ep loss={float(loss.detach()):.4f} OK")
    del m_ra, opt, d_ra
    free_cuda()

    # Exp 34: LM5 & LM6 on LM-A & LM-B
    d_lma = get_task_lma_loaders(batch_size=64)
    v_lma = int(d_lma["vocab_size"])
    m_lm6 = build_exp34_lm("LM6_ExoCortex_WindowGPT_TNN_VII_LM", vocab_size=v_lma, target=64000).to(DEV)
    opt = torch.optim.AdamW(m_lm6.parameters(), lr=3e-3)
    for ep in range(2):
        m_lm6.set_epoch(ep, 60)
        m_lm6.train()
        for xb, yb in d_lma["train"]:
            opt.zero_grad(set_to_none=True)
            lg = m_lm6(xb)
            loss = F.cross_entropy(lg.reshape(-1, v_lma), yb.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    bpb = float(loss.detach().item()) / math.log(2.0)
    gen_lm = m_lm6.generate(d_lma["test_128"][0][:1, :32].to(DEV), max_new_tokens=16, temperature=0.8)
    assert gen_lm.shape == (1, 48)
    print(f"  Exp 34 (LM6 on LM-A): 2-ep bpb={bpb:.3f} gen_shape={tuple(gen_lm.shape)} OK")
    del m_lm6, opt, d_lma
    free_cuda()

    d_lmb = get_task_lmb_loaders(batch_size=128)
    m_lm5 = build_exp34_lm("LM5_Pure_TNN_VII_LM", vocab_size=64, target=64000).to(DEV)
    opt = torch.optim.AdamW(m_lm5.parameters(), lr=3e-3)
    for ep in range(2):
        m_lm5.set_epoch(ep, 60)
        m_lm5.train()
        for xb, yb in d_lmb["train"]:
            opt.zero_grad(set_to_none=True)
            lg = m_lm5(xb)
            loss = F.cross_entropy(lg.reshape(-1, 64), yb.reshape(-1))
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    m_lm5.eval()
    with torch.no_grad():
        xb = d_lmb["test_meta"]["x"][:128].to(DEV)
        lg = m_lm5(xb)
        sub_meta = {k: v[:128] for k, v in d_lmb["test_meta"].items()}
        mq = eval_mqar_metrics(lg, sub_meta)
    print(f"  Exp 34 (LM5 on LM-B): 2-ep loss={float(loss.detach()):.4f} latest_acc={mq['latest_acc']:.1f}% OK")
    del m_lm5, opt, d_lmb
    free_cuda()

    # Exp 35: P5 on GPT-2 Cross-Window Narrative (with cached hidden states)
    d_35 = get_exp35_gpt2_narrative_loaders(batch_size=16)
    bb = GPT2WindowBackbone(window=32, device=DEV)
    p5 = build_exp35_model("P5_Window32_TNN_VII_Liquid_Sidecar", backbone=bb, target=64000, device=DEV)
    tr_ids = d_35["train"]["input_ids"][:128].to(DEV)
    tr_qp = d_35["train"]["query_pos"][:128].to(DEV)
    tr_tg = d_35["train"]["target_id"][:128].to(DEV)
    with torch.no_grad():
        h_cache = bb.extract_win32_hidden(tr_ids)
    opt = torch.optim.AdamW(p5.sidecar.parameters(), lr=3e-3)
    for ep in range(2):
        p5.set_epoch(ep, 60)
        p5.sidecar.train()
        for s in range(0, 128, 16):
            opt.zero_grad(set_to_none=True)
            lg = p5.forward_from_cached_hidden(h_cache[s:s + 16])
            b_idx = torch.arange(16, device=DEV)
            q_lg = lg[b_idx, tr_qp[s:s + 16]]
            loss_q = F.cross_entropy(q_lg, tr_tg[s:s + 16])
            loss_lm = F.cross_entropy(lg[:, :-1].reshape(-1, bb.vocab_size), tr_ids[s:s + 16, 1:].reshape(-1))
            loss = loss_q + 0.15 * loss_lm
            assert torch.isfinite(loss)
            loss.backward()
            opt.step()
    print(f"  Exp 35 (P5 on GPT-2 Narrative): 2-ep loss={float(loss.detach()):.4f} lag_probes={sorted(d_35['lag_probes'].keys())} OK")
    del p5, bb, opt, h_cache, tr_ids, tr_qp, tr_tg
    free_cuda()
    return ok


def check_7_stats() -> bool:
    print("== 7. Statistical Suite (paired_test_v7, BPB TOST, Pitman-Morgan, Holm) ==")
    a = np.array([1.42, 1.41, 1.43, 1.40, 1.42, 1.41, 1.42, 1.43, 1.41, 1.42])
    b = np.array([1.43, 1.42, 1.42, 1.41, 1.43, 1.41, 1.43, 1.42, 1.42, 1.42])
    res = paired_test_v7(a, b, tost_margin=0.02)
    comps = {"c1": res}
    add_holm(comps)
    ok = (res["p_tost"] < 0.05) and ("median_a" in res) and ("iqr_a" in res) and ("p_pm" in res) and ("p_holm" in res)
    print(f"  BPB TOST (margin=0.02): diff={res['mean_diff']:.4f} p_t={res['p_t']:.3f} p_tost={res['p_tost']:.3e} {'OK' if ok else 'FAIL'}")
    return ok


def main() -> None:
    set_seed(0)
    all_ok = True
    all_ok &= check_1_fast_gather()
    all_ok &= check_2_param_budgets()
    all_ok &= check_3_snn_chaos_acf()
    all_ok &= check_4_cudagraph()
    all_ok &= check_5_gpt2_window32_causality()
    all_ok &= check_6_smoke_training()
    all_ok &= check_7_stats()

    print("\n" + "=" * 60)
    print(f"PRETEST V7 & LLM OVERALL STATUS: {'ALL PASS' if all_ok else 'FAILED'}")
    print("=" * 60)
    if not all_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
