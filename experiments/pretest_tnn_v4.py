"""Pre-test for TNN-IV: parameter budgets, gradients, CUDA Graph parity, Rev9 metabolic sleep parity, speed."""
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn.functional as F

from src.tnn_v4 import *
from src.tnn_v4.factory_v4 import (build_gru, build_hybrid, build_looped_gru, build_looped_tf, build_resmlp,
                                   build_tnn, sub_share)
from src.tnn_v4.benchmarks_v4 import (get_assoc_kv_loaders, get_digits_stream_loaders, get_symbol_stream_loaders)

DEV = torch.device("cuda")


def main():
    set_seed(0)
    ok = True
    print("== parameter budgets (target 8000, tol 1.0%) ==")
    for name in CONDITIONS:
        m = build_tnn(name, 14, 4, 8000)
        n = count_params(m)
        flag = abs(n - 8000) / 8000 <= 0.01
        ok &= flag
        print(f"{name:34s} params={n} ro={m.core.ro_head[0].out_features} {'OK' if flag else 'FAIL'}")
    models = {
        "gru": build_gru(14, 4, 8000), "gru_do": build_gru(14, 4, 8000, 0.3),
        "lgru": build_looped_gru(14, 4, 8000, 6), "ltf": build_looped_tf(14, 4, 8000, 4),
        "mlp_seq": build_resmlp(14, 4, 8000, seq_len=18),
    }
    for k, m in models.items():
        n = count_params(m)
        flag = abs(n - 8000) / 8000 <= 0.01
        ok &= flag
        print(f"{k:34s} params={n} {'OK' if flag else 'FAIL'}")
    for tgt in (8000, 24000):
        for kind in ("dual", "tx", "rev9"):
            m = build_hybrid(kind, 16, 4, tgt)
            n = count_params(m)
            flag = abs(n - tgt) / tgt <= 0.01
            ok &= flag
            print(f"hybrid {kind:5s} target={tgt} params={n} sub_share={sub_share(m):.2f} {'OK' if flag else 'FAIL'}")
        g = build_gru(16, 4, tgt)
        print(f"gru target={tgt} params={count_params(g)}")

    print("== gradient check (C6 dynamic myelinated, C3 coupled) ==")
    x = torch.randn(32, 18, 14, device=DEV)
    y = torch.randint(0, 4, (32, 18), device=DEV)
    for cname in ("C6_DynamicPos_MyelinatedDelay", "C5_StaticPos_MyelinatedDelay", "C3_DynamicPos_CoupledDelay"):
        m = build_tnn(cname, 14, 4, 8000).to(DEV).train()
        out = m(x, return_sequence=True)
        F.cross_entropy(out.reshape(-1, 4), y.reshape(-1)).backward()
        gp = m.core.raw_p0.grad
        gq = m.core.Wq.weight.grad if hasattr(m.core, "Wq") else None
        fin = all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)
        print(f"{cname}: |dL/dp|={float(gp.norm()):.3e} dL/dWq={'n/a' if gq is None else format(float(gq.norm()), '.3e')} finite={fin}")
        ok &= bool(fin) and float(gp.norm()) > 0

    print("== CUDA Graph parity ==")
    m = build_tnn("C6_DynamicPos_MyelinatedDelay", 14, 4, 8000).to(DEV).eval()
    xe = torch.randn(64, 18, 14, device=DEV)
    gr = CUDAGraphV4Wrapper(m, xe, return_sequence=True)
    with torch.no_grad():
        diff = float((gr(xe) - m(xe, return_sequence=True)).abs().max())
    print("graph max abs diff:", diff)
    ok &= diff == 0.0

    print("== Rev9 metabolic sleep parity (eval, skip vs masked mix) ==")
    h = build_hybrid("rev9", 16, 4, 8000).to(DEV)
    xs = torch.randn(64, 18, 16, device=DEV)
    h.train()
    for _ in range(4):
        h(xs, return_sequence=True)       # calibrate surprise statistics
    h.eval()
    with torch.no_grad():
        a = h(xs, return_sequence=True, skip_sleep=True)
        wake = float(h.last_wake.mean())
        b = h(xs, return_sequence=True, skip_sleep=False)
        pd = float((a - b).abs().max())
        a2 = h(xs, return_sequence=True, skip_sleep=True, lesion_frac=0.3)
        b2 = h(xs, return_sequence=True, skip_sleep=False, lesion_frac=0.3)
        pd2 = float((a2 - b2).abs().max())
    print(f"rev9 wake rate={wake:.3f} parity diff={pd:.2e} lesion parity diff={pd2:.2e}")
    ok &= pd < 1e-5 and pd2 < 1e-5

    print("== speed: one training epoch (batch 512) ==")
    ld = get_symbol_stream_loaders(False)
    for cname in ("C6_DynamicPos_MyelinatedDelay", "C2_StaticPos_CoupledDelay"):
        m = build_tnn(cname, 14, 4, 8000).to(DEV).train()
        opt = torch.optim.AdamW(m.parameters(), 1e-3)
        torch.cuda.synchronize()
        t0 = time.time()
        for xb, yb in ld["train"]:
            opt.zero_grad()
            F.cross_entropy(m(xb, return_sequence=True)[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1)).backward()
            opt.step()
        torch.cuda.synchronize()
        print(f"{cname} epoch time {time.time() - t0:.2f}s")
    g = build_gru(14, 4, 8000).to(DEV).train()
    opt = torch.optim.AdamW(g.parameters(), 1e-3)
    t0 = time.time()
    for xb, yb in ld["train"]:
        opt.zero_grad()
        F.cross_entropy(g(xb, return_sequence=True)[:, 2:].reshape(-1, 4), yb[:, 2:].reshape(-1)).backward()
        opt.step()
    torch.cuda.synchronize()
    print(f"gru epoch time {time.time() - t0:.2f}s")

    dg = get_digits_stream_loaders()
    kv = get_assoc_kv_loaders(64, 0)
    print("digits batches", len(dg["train"]), "kv batches", len(kv["train"]))
    print("PRETEST", "PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
