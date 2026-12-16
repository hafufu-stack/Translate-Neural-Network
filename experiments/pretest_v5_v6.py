"""
Comprehensive Pre-Test for Project TNN-V & TNN-VI:
  1. Parameter budgets (+/- 1.0%) across Exp 25, Exp 26, Exp 27, Exp 28, Exp 29.
  2. Iso-MAC calibration: M3_IsoMAC_Dilated_TCN & M4_IsoMAC_Causal_Transformer >= 1.00x (<= 1.25x) M7 MACs at 8K/24K/64K.
  3. Non-zero finite gradients on raw_p0, motion_head, omega, theta_phase.
  4. Pitman-Morgan variance test & paired_test_v5 verification on synthetic vectors.
  5. 2-epoch smoke training (no NaNs, epoch annealing, SR1..SR4, 3-factor lesion toggles).
  6. CUDA Graph bit-exact replay (< 1e-6 max abs diff) on M5, M7, M8, and StochasticTNNModel.
"""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn.functional as F

from src.tnn_v5 import (
    CONDITIONS_V5,
    SR_REGIMES,
    CUDAGraphV5Wrapper,
    build_tnn_v5,
    count_params as count_params_v5,
    get_task_v5_loaders,
    paired_test_v5,
    pitman_morgan_variance_test,
    set_seed,
    train_model_v5,
)
from src.tnn_v6 import (
    CONDITIONS_V6,
    DIM_MODES_V6,
    EXP29_MODELS,
    CUDAGraphV6Wrapper,
    build_exp29_model,
    build_tnn_v6,
    count_params,
    free_cuda,
    get_task_v6_loaders,
    model_macs,
    rev9_macs_breakdown,
    sub_share_v6,
    time_ms,
)

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def check_tol(n: int, target: int, tol: float = 0.01) -> bool:
    return abs(n - target) / float(target) <= tol


def main() -> None:
    set_seed(0)
    ok = True

    print("== 1. Exp 25 Parameter Budgets (6 conds x 3 tasks @ 8K, tol 1.0%) ==")
    v5_tasks = [("task1", 14, 4, 12), ("task2", 15, 4, 14), ("task3", 12, 10, 12)]
    for tname, din, dout, lbuf in v5_tasks:
        for cond in CONDITIONS_V5:
            m = build_tnn_v5(cond, din, dout, target=8000, l_buf=lbuf)
            n = count_params_v5(m)
            flag = check_tol(n, 8000)
            ok &= flag
            print(f"  [Exp25 {tname}] {cond:30s} params={n:5d} {'OK' if flag else 'FAIL'}")

    print("== 2. Exp 26 Parameter Budgets (8K & 24K, tol 1.0%) ==")
    for tgt in (8000, 24000):
        for cond in ("N2_Det_Dynamic3D", "N5_SpatialAnneal_Dynamic3D"):
            m = build_tnn_v5(cond, 14, 4, target=tgt, l_buf=12, excitable_gate=True)
            n = count_params_v5(m)
            flag = check_tol(n, tgt)
            ok &= flag
            print(f"  [Exp26 tgt={tgt:5d}] {cond:30s} params={n:5d} {'OK' if flag else 'FAIL'}")

    print("== 3. Exp 27 Parameter Budgets (5 conds x 3 tasks x 8K/24K, tol 1.0%) ==")
    v6_tasks = [("WA", 14, 4), ("WB", 10, 2), ("WC", 12, 10)]
    for tgt in (8000, 24000):
        for tname, din, dout in v6_tasks:
            for cond in CONDITIONS_V6:
                m = build_tnn_v6(cond, din, dout, target=tgt, l_buf=12)
                n = count_params(m)
                flag = check_tol(n, tgt)
                ok &= flag
                print(f"  [Exp27 {tname} tgt={tgt:5d}] {cond:34s} params={n:5d} {'OK' if flag else 'FAIL'}")

    print("== 4. Exp 28 Parameter Budgets (6 dims x 8K/24K, tol 1.0%) ==")
    for tgt in (8000, 24000):
        for dmode in DIM_MODES_V6:
            m = build_tnn_v6(dmode, 16, 4, target=tgt, l_buf=12)
            n = count_params(m)
            flag = check_tol(n, tgt)
            ok &= flag
            print(f"  [Exp28 tgt={tgt:5d}] {dmode:22s} params={n:5d} {'OK' if flag else 'FAIL'}")

    print("== 5. Exp 29 Parameter Budgets & Iso-MAC Calibration (8 models x 8K/24K/64K) ==")
    for tgt in (8000, 24000, 64000):
        m7 = build_exp29_model("M7_Hybrid_TX_VI_StochasticWave", 16, 4, target=tgt, T=20, l_buf=12)
        m7_macs = model_macs(m7, T=20, per_step_readout=True)
        print(f"  -- Scale {tgt} (M7 ref MACs = {m7_macs:,.0f}, sub_share={sub_share_v6(m7):.2f}) --")
        for mname in EXP29_MODELS:
            m = build_exp29_model(mname, 16, 4, target=tgt, T=20, l_buf=12)
            n = count_params(m)
            macs = model_macs(m, T=20, per_step_readout=True)
            ratio = macs / m7_macs
            p_ok = check_tol(n, tgt)
            iso_ok = True
            if mname in ("M3_IsoMAC_Dilated_TCN", "M4_IsoMAC_Causal_Transformer"):
                iso_ok = (1.00 <= ratio <= 1.25)
            ok &= (p_ok and iso_ok)
            extra = ""
            if mname == "M3_IsoMAC_Dilated_TCN":
                extra = f" rep={m.n_repeats} C={m.C}"
            elif mname == "M4_IsoMAC_Causal_Transformer":
                extra = f" loops={m.L} dm={m.dm}"
            elif hasattr(m, "kind"):
                extra = f" sub={sub_share_v6(m):.2f}"
            print(
                f"    {mname:34s} params={n:5d} ({'OK' if p_ok else 'FAIL'}) "
                f"MACs={macs:10,.0f} ({ratio:.2f}x M7 {'OK' if iso_ok else 'FAIL'}){extra}"
            )

    print("== 6. Gradient Flow Check (raw_p0, motion_head, omega, theta_phase) ==")
    x_g = torch.randn(32, 20, 16, device=DEV)
    y_g = torch.randint(0, 4, (32, 20), device=DEV)

    m_v5 = build_tnn_v5("N5_SpatialAnneal_Dynamic3D", 16, 4, target=8000).to(DEV).train()
    m_v5.set_epoch(0, 60)
    out_v5 = m_v5(x_g, return_sequence=True)
    F.cross_entropy(out_v5.reshape(-1, 4), y_g.reshape(-1)).backward()
    gp5 = float(m_v5.core.raw_p0.grad.norm())
    gm5 = float(m_v5.core.motion_head.weight.grad.norm())
    fin5 = all(torch.isfinite(p.grad).all() for p in m_v5.parameters() if p.grad is not None)
    ok &= fin5 and gp5 > 0.0 and gm5 > 0.0
    print(f"  v5 N5: |dL/dp0|={gp5:.3e} |dL/dmotion|={gm5:.3e} finite={fin5}")

    m_v6 = build_tnn_v6("W5_DelayPhaseWave_Dynamic3D_Stoch", 16, 4, target=8000).to(DEV).train()
    m_v6.set_epoch(0, 60)
    out_v6 = m_v6(x_g, return_sequence=True)
    F.cross_entropy(out_v6.reshape(-1, 4), y_g.reshape(-1)).backward()
    gp6 = float(m_v6.core.raw_p0.grad.norm())
    gm6 = float(m_v6.core.motion_head.weight.grad.norm())
    gw6 = float(m_v6.core.omega.grad.norm())
    gt6 = float(m_v6.core.theta_phase.grad.norm())
    fin6 = all(torch.isfinite(p.grad).all() for p in m_v6.parameters() if p.grad is not None)
    ok &= fin6 and gp6 > 0.0 and gm6 > 0.0 and gw6 > 0.0 and gt6 > 0.0
    print(f"  v6 W5: |dL/dp0|={gp6:.3e} |dL/dmotion|={gm6:.3e} |dL/domega|={gw6:.3e} |dL/dtheta|={gt6:.3e} finite={fin6}")

    print("== 7. Pitman-Morgan & paired_test_v5 Synthetic Verification ==")
    a_syn = np.array([92.0, 91.5, 92.4, 91.8, 92.1, 91.9, 92.3, 91.7, 92.2, 91.6])
    b_syn = np.array([80.0, 95.0, 74.0, 91.0, 83.0, 94.0, 77.0, 89.0, 79.0, 93.0])
    pm = pitman_morgan_variance_test(a_syn, b_syn)
    pt = paired_test_v5(a_syn, b_syn)
    pm_ok = (pm["sd_ratio"] < 0.1) and (pm["p_pm"] < 1e-4) and ("p_pm" in pt)
    pm_zero = pitman_morgan_variance_test(a_syn, a_syn)
    pm_ok &= (pm_zero["p_pm"] == 1.0)
    ok &= pm_ok
    print(f"  PM(low_sd vs high_sd): sd_ratio={pm['sd_ratio']:.4f} t_pm={pm['t_pm']:.3f} p_pm={pm['p_pm']:.2e} {'OK' if pm_ok else 'FAIL'}")

    print("== 8. SR1..SR4 & 3-Factor Lesion Forward Parity Check ==")
    m_sr = build_tnn_v5("N5_SpatialAnneal_Dynamic3D", 14, 4, target=8000, excitable_gate=True).to(DEV).eval()
    xs_sr = torch.randn(32, 18, 14, device=DEV)
    with torch.no_grad():
        for reg in SR_REGIMES:
            o = m_sr(xs_sr, return_sequence=True, lesion_frac=0.3 if "SR4" in reg else 0.0, sr_regime=reg, sigma_inf=0.25)
            fin_sr = bool(torch.isfinite(o).all())
            ok &= fin_sr
            print(f"  {reg:38s}: shape={tuple(o.shape)} finite={fin_sr}")

    print("== 9. CUDA Graph Bit-Exact Replay Check (M5, M7, M8, StochasticN5) ==")
    xe = torch.randn(64, 20, 16, device=DEV)
    for label, model in [
        ("v5_N5", build_tnn_v5("N5_SpatialAnneal_Dynamic3D", 16, 4, target=8000)),
        ("M5_Pure_TNN_VI", build_exp29_model("M5_Pure_TNN_VI_StochasticWave", 16, 4, target=8000)),
        ("M7_Hybrid_TX_VI", build_exp29_model("M7_Hybrid_TX_VI_StochasticWave", 16, 4, target=8000)),
        ("M8_Hybrid_Rev9_VI", build_exp29_model("M8_Hybrid_Rev9_VI_Predicated", 16, 4, target=8000)),
    ]:
        model = model.to(DEV)
        if hasattr(model, "kind") and model.kind == "rev9_vi":
            model.train()
            with torch.no_grad():
                for _ in range(3):
                    model(xe, return_sequence=True)
        model.eval()
        wrapper_cls = CUDAGraphV5Wrapper if label == "v5_N5" else CUDAGraphV6Wrapper
        gr = wrapper_cls(model, xe, return_sequence=True, lesion_frac=0.3, lesion_step=4)
        with torch.no_grad():
            ref = model(xe, return_sequence=True, lesion_frac=0.3, lesion_step=4)
            got = gr(xe)
            diff = float((got - ref).abs().max())
        ms = time_ms(gr, xe)
        cg_ok = diff < 1e-6
        ok &= cg_ok
        extra = ""
        if label == "M8_Hybrid_Rev9_VI":
            bd = rev9_macs_breakdown(model, T=20)
            extra = f" wake={bd['wake_rate']:.2f} activeMAC={bd['active_macs']:,.0f} denseMAC={bd['dense_macs']:,.0f}"
        print(f"  {label:20s} max_diff={diff:.2e} ({'OK' if cg_ok else 'FAIL'}) {ms:.3f} ms/batch{extra}")
        del gr, model
        free_cuda()

    print("== 10. 2-Epoch Smoke Training & Benchmark Loaders Check ==")
    ld_v5_1 = get_task_v5_loaders("task1")
    ld_v5_2 = get_task_v5_loaders("task2")
    ld_v5_3 = get_task_v5_loaders("task3")
    ld_v5_w = get_task_v5_loaders("weak")
    ld_wa = get_task_v6_loaders("WA")
    ld_wb = get_task_v6_loaders("WB")
    ld_wc = get_task_v6_loaders("WC")
    ld_sd = get_task_v6_loaders("showdown")
    print(
        f"  Loaders ready: v5(t1={len(ld_v5_1['train'])}, t2={len(ld_v5_2['train'])}, "
        f"t3={len(ld_v5_3['train'])}, wk={len(ld_v5_w['test_weak'])}) "
        f"v6(WA={len(ld_wa['train'])}, WB={len(ld_wb['train'])}, WC={len(ld_wc['train'])}, SD={len(ld_sd['train'])})"
    )

    # 2-epoch train check on N6_SoftGaussianTap_Anneal (v5), W5 (v6), M3, M4, M8
    def smoke_train(name: str, model, ld, loss_fn, val_fn):
        t0 = time.time()
        val_score = train_model_v5(model.to(DEV), ld["train"], lr=3e-3, epochs=2, loss_fn=loss_fn, val_fn=val_fn, val_every=2)
        dt = time.time() - t0
        good = np.isfinite(val_score) and val_score > -1e5
        print(f"  2-ep smoke {name:26s}: val={val_score:.2f} time={dt:.2f}s {'OK' if good else 'FAIL'}")
        del model
        free_cuda()
        return good

    stream_loss = lambda m, xb, yb: F.cross_entropy(m(xb, return_sequence=True)[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1))
    def stream_val(m, ld):
        ok_c, tot = 0, 0
        for xb, yb in ld["val"]:
            p = m(xb, return_sequence=True)[:, 2:].argmax(-1)
            ok_c += int((p == yb[:, 2:]).sum().item())
            tot += yb[:, 2:].numel()
        return ok_c / max(1, tot) * 100.0

    ok &= smoke_train("N6_SoftGaussianTap_Anneal", build_tnn_v5("N6_SoftGaussianTap_Anneal", 14, 4, 8000), ld_v5_1, stream_loss, lambda m: stream_val(m, ld_v5_1))
    ok &= smoke_train("W5_DelayPhaseWave_Dyn3D", build_tnn_v6("W5_DelayPhaseWave_Dynamic3D_Stoch", 14, 4, 8000), ld_wa, stream_loss, lambda m: stream_val(m, ld_wa))
    ok &= smoke_train("M3_IsoMAC_Dilated_TCN", build_exp29_model("M3_IsoMAC_Dilated_TCN", 16, 4, 8000), ld_sd, stream_loss, lambda m: stream_val(m, ld_sd))
    ok &= smoke_train("M4_IsoMAC_Causal_TF", build_exp29_model("M4_IsoMAC_Causal_Transformer", 16, 4, 8000), ld_sd, stream_loss, lambda m: stream_val(m, ld_sd))
    ok &= smoke_train("M8_Hybrid_Rev9_VI_Pred", build_exp29_model("M8_Hybrid_Rev9_VI_Predicated", 16, 4, 8000), ld_sd, stream_loss, lambda m: stream_val(m, ld_sd))

    print("PRETEST_V5_V6", "PASS" if ok else "FAIL")
    if not ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
