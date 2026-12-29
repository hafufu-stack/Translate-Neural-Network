"""
Interchange intervention (causal abstraction) test for the Exp 83B bridge circuit.

High-level claim read off the SHAPE:  region near out A holds yA = TA[a1,a2], region near out B
holds yB = TB[b1,b2], region near out C combines them: yC = (yA + yB) % 5.

Test: run a "source" input and a "base" input. Overwrite the hidden states of ONE spatial region
in the base run with those of the source run (at every message-passing step). If the region really
holds that variable, ALL THREE outputs must follow the circuit, e.g. for region A:
    outA = yA(source),  outB = yB(base),  outC = (yA(source) + yB(base)) % 5
IIA = share of pairs that match, counted only where the predicted yC differs from the base yC.

Controls: size-matched random element groups; position-only k-means (no port coordinates).

usage: python iia_bridge.py --repo /path/to/Translate-Neural-Network --seeds 100 101 102
"""
import argparse, itertools, json, os, sys
import torch, torch.nn.functional as F

ap = argparse.ArgumentParser()
ap.add_argument("--repo", default=".")
ap.add_argument("--seeds", type=int, nargs="+", default=[100])
ap.add_argument("--steps", type=int, default=3500)
args = ap.parse_args()
sys.path.insert(0, args.repo)
from src.tnn_v18_whitebox.geonet_extended import GeoNetMultiPort, make_data_83b, kmeans_nd, sqdist


def train(net, x, y, steps, batch=128, lam=0.03):          # copy of Exp 83's _train_multiport
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x), (batch,))
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in range(3))
        K = net.couplings()[0]
        d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(net.r_min - d).triu(1) ** 2).sum() / net.N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))
        loss = ce + lam * ramp * K.sum() / net.N + repel
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-net.box, net.box)


@torch.no_grad()
def run(net, x, mask=None, source_states=None):
    """Same computation as GeoNetMultiPort.forward, with optional state swapping."""
    B = x.shape[0]
    K, Kin, Kout = net.couplings()
    port = torch.stack([net.emb[i][x[:, i]] for i in range(net.n_in)], 1)
    u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * float(net.n_in)
    h = torch.zeros(B, net.N, net.D)
    states = []
    for t in range(net.T_MP):
        m = torch.einsum("ij,bjd->bid", K, net.msg(h)) / 2.0
        h = net.cell(torch.cat([m, u], -1).reshape(B * net.N, 2 * net.D),
                     h.reshape(B * net.N, net.D)).reshape(B, net.N, net.D)
        if mask is not None:
            h = torch.where(mask[None, :, None], source_states[t], h)
        states.append(h)
    r = torch.einsum("ti,bid->btd", Kout / (Kout.sum(1, keepdim=True) + 1e-6), h) * 3.0
    return torch.einsum("btd,tdp->btp", r, net.head) + net.bias, states


@torch.no_grad()
def iia(net, x, y, regions, n_pairs=2000, seed=0):
    """regions: list of 3 boolean masks in role order [A, B, C]. Returns IIA per role."""
    g = torch.Generator().manual_seed(seed)
    base, src = torch.randint(len(x), (n_pairs,), generator=g), torch.randint(len(x), (n_pairs,), generator=g)
    _, src_states = run(net, x[src])
    ya, yb, yc = y.T
    out = []
    for role, mask in enumerate(regions):
        pred = run(net, x[base], mask, src_states)[0].argmax(-1)
        if role == 0:
            want = torch.stack([ya[src], yb[base], (ya[src] + yb[base]) % 5], 1)
        elif role == 1:
            want = torch.stack([ya[base], yb[src], (ya[base] + yb[src]) % 5], 1)
        else:
            want = torch.stack([ya[base], yb[base], yc[src]], 1)
        informative = want[:, 2] != yc[base]
        out.append((pred[informative] == want[informative]).all(1).float().mean().item())
    return out


def best_assignment(net, x, y, groups):
    """For label-free partitions: try all 6 role assignments, keep the best mean."""
    table = {}
    for g_idx in range(3):
        scores = iia(net, x, y, [groups[g_idx]] * 3)
        for role in range(3):
            table[(g_idx, role)] = scores[role]
    return max(([table[(p[r], r)] for r in range(3)] for p in itertools.permutations(range(3))), key=sum)


@torch.no_grad()
def boundary_r2(net, x, mask, labels):
    """How much of the signal leaving a region is explained by a given input label (R^2)."""
    K = net.couplings()[0]
    _, states = run(net, x)
    out = torch.cat([torch.einsum("ij,bjd->bid", K[~mask][:, mask], net.msg(h[:, mask])).flatten(1)
                     for h in states], 1)                      # messages from region to the rest
    total = ((out - out.mean(0)) ** 2).sum()
    within = sum(((out[labels == c] - out[labels == c].mean(0)) ** 2).sum() for c in labels.unique())
    return 1 - (within / total).item()


for seed in args.seeds:
    torch.manual_seed(seed)
    x, y = make_data_83b("bridge", seed)
    ckpt = f"bridge_s{seed}.pt"
    net = GeoNetMultiPort(n_elem=48, d_hidden=20, t_mp=6, n_in=4, n_out=3)
    if os.path.exists(ckpt):
        net.load_state_dict(torch.load(ckpt))
    else:
        train(net, x, y, args.steps)
        torch.save(net.state_dict(), ckpt)
    with torch.no_grad():
        assert torch.allclose(run(net, x)[0], net(x), atol=1e-5)      # my forward == author's forward
        acc = (net(x).argmax(-1) == y).float().mean(0).tolist()
        pos = net.pos.detach()
        voronoi = torch.cdist(pos, net.qout).argmin(1)
        km = kmeans_nd(pos, 3)
    res = {"seed": seed, "acc": acc}
    res["voronoi"] = iia(net, x, y, [voronoi == r for r in range(3)])
    res["sizes"] = [int((voronoi == r).sum()) for r in range(3)]
    # added after seeing seed 101 (exploratory): regions include each task's INPUT ports too
    with torch.no_grad():
        nearest = torch.cdist(pos, torch.cat([net.qin, net.qout])).argmin(1)   # a1 a2 b1 b2 A B C
        allport = torch.tensor([0, 0, 1, 1, 0, 1, 2])[nearest]
    res["allport"] = iia(net, x, y, [allport == r for r in range(3)])
    ya, yb = y[:, 0], y[:, 1]
    res["boundary"] = {
        "A": [boundary_r2(net, x, voronoi == 0, ya), boundary_r2(net, x, voronoi == 0, x[:, 0] * 5 + x[:, 1])],
        "B": [boundary_r2(net, x, voronoi == 1, yb), boundary_r2(net, x, voronoi == 1, x[:, 2] * 5 + x[:, 3])]}
    res["kmeans"] = best_assignment(net, x, y, [km == r for r in range(3)])
    rand = []
    for k in range(10):
        perm = voronoi[torch.randperm(net.N, generator=torch.Generator().manual_seed(100 + k))]
        rand.append(best_assignment(net, x, y, [perm == r for r in range(3)]))
    res["random"] = [sum(c) / len(c) for c in zip(*rand)]
    json.dump(res, open(f"iia_s{seed}.json", "w"))
    f = lambda v: " ".join(f"{a:.2f}" for a in v)
    print(f"seed {seed}  acc A/B/C {f(acc)}  |  IIA A/B/C  voronoi {f(res['voronoi'])}  "
          f"all-port {f(res['allport'])}  kmeans {f(res['kmeans'])}  random {f(res['random'])}")
    print(f"    signal leaving region A explained by yA / by (a1,a2): {f(res['boundary']['A'])}   "
          f"region B by yB / (b1,b2): {f(res['boundary']['B'])}", flush=True)
