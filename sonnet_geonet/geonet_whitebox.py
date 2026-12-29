"""
GeoNet: does the SHAPE of a spatial network tell you what it computes?

Model
  - N elements with learnable 3D positions, all sharing ONE GRU cell (no per-element weights).
  - Coupling between elements is a Gaussian of distance only (no content-based attention),
    so geometry is the only thing that decides who talks to whom.
  - 4 input ports and 2 output ports live in the same space and can move.
  - Connection cost (total coupling) + short-range repulsion.

Conditions
  independent : A=(a1+a2)%p, B=(b1-b2)%p          modules should separate
  shuffled    : A=table[a1,a2], B=table'[b1,b2]   same input->output routing, random function
  shared      : A=(a1+a2)%p, B=(a1-a2)%p          negative control (same operands, same difficulty)
  frozen      : independent tasks, positions never trained

Tests (after training)
  DDI        : split elements by position only (k-means, k=2), lesion each half,
               double-dissociation index vs. 200 random splits of the same sizes (p-value)
  Moran's I  : single-element ablation gives each element a preference (effect on A minus B);
               is it spatially autocorrelated? vs. 2000 permutations (p-value)

Built-in checks
  1. runs below 95% accuracy (chance = 20%) are never interpreted
  2. a lesion with nothing removed must reproduce the intact model (assert)
  3. the negative control must itself solve its task, or it tells you nothing

Caveats (from the first runs)
  - Moran's I was also "significant" in 3/4 negative-control runs: do not use it as evidence on its own.
  - What separates is the input->output routing, not the algorithm (random tables separate too).
  - Settings were tuned while looking at seed 0: confirm with fresh seeds (e.g. 100-109).

Usage
  python geonet_whitebox.py --cond independent --seeds 0 1 2 3 4
  python geonet_whitebox.py --report          # table + shape.png + shape.html
"""
import argparse, glob, json, os, time
import torch, torch.nn as nn, torch.nn.functional as F

P, N, D, T_MP = 5, 32, 16, 5          # modulus, elements, hidden size, message-passing steps
SIGMA, R_MIN, BOX = 0.6, 0.35, 1.5    # coupling width, repulsion radius, box half-size
OUT = "whitebox_results"
CONDS = ["independent", "shuffled", "shared", "frozen"]


def make_data(cond, seed):
    x = torch.cartesian_prod(*[torch.arange(P)] * 4)          # all p^4 inputs: a1,a2,b1,b2
    a1, a2, b1, b2 = x.T
    if cond == "shared":
        ya, yb = (a1 + a2) % P, (a1 - a2) % P
    elif cond == "shuffled":
        g = torch.Generator().manual_seed(1000 + seed)
        balanced = torch.arange(P * P) % P
        ta = balanced[torch.randperm(P * P, generator=g)].view(P, P)
        tb = balanced[torch.randperm(P * P, generator=g)].view(P, P)
        ya, yb = ta[a1, a2], tb[b1, b2]
    else:
        ya, yb = (a1 + a2) % P, (b1 - b2) % P
    return x, torch.stack([ya, yb], 1)


def sqdist(a, b):
    return ((a[:, None] - b[None]) ** 2).sum(-1)


class GeoNet(nn.Module):
    def __init__(self, frozen_geometry=False):
        super().__init__()
        self.pos = nn.Parameter((torch.rand(N, 3) * 2 - 1) * 1.2)
        self.qin = nn.Parameter((torch.rand(4, 3) * 2 - 1) * 1.2)
        self.qout = nn.Parameter((torch.rand(2, 3) * 2 - 1) * 1.2)
        if frozen_geometry:
            for q in (self.pos, self.qin, self.qout):
                q.requires_grad_(False)
        self.emb = nn.Parameter(torch.randn(4, P, D) * 0.5)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(2 * D, D)
        self.head = nn.Parameter(torch.randn(2, D, P) * 0.3)
        self.bias = nn.Parameter(torch.zeros(2, P))

    def couplings(self):
        k = lambda a, b: torch.exp(-sqdist(a, b) / (2 * SIGMA ** 2))
        eye = torch.eye(N, device=self.pos.device)
        return k(self.pos, self.pos) * (1 - eye), k(self.pos, self.qin), k(self.qout, self.pos)

    def forward(self, x, alive=None):
        B = x.shape[0]
        a = torch.ones(N, device=x.device) if alive is None else alive
        K, Kin, Kout = self.couplings()
        K = K * a[:, None] * a[None, :]
        port = torch.stack([self.emb[i][x[:, i]] for i in range(4)], 1)      # B,4,D
        u = torch.einsum("ik,bkd->bid", Kin / (Kin.sum(0, keepdim=True) + 1e-6), port) * 4
        h = x.new_zeros((B, N, D), dtype=torch.float32)
        for _ in range(T_MP):
            m = torch.einsum("ij,bjd->bid", K, self.msg(h)) / 2
            h = self.cell(torch.cat([m, u], -1).reshape(B * N, 2 * D),
                          h.reshape(B * N, D)).reshape(B, N, D) * a[None, :, None]
        w = Kout * a[None, :]                                                # local read-out
        r = torch.einsum("ti,bid->btd", w / (w.sum(1, keepdim=True) + 1e-6), h) * 3
        return torch.einsum("btd,tdp->btp", r, self.head) + self.bias       # B,2,P


def train(cond, seed, steps, lam, device, batch=128):
    torch.manual_seed(seed)
    x, y = (t.to(device) for t in make_data(cond, seed))
    net = GeoNet(frozen_geometry=(cond == "frozen")).to(device)
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3)
    for step in range(steps):
        idx = torch.randint(len(x), (batch,), device=device)
        logits = net(x[idx])
        ce = sum(F.cross_entropy(logits[:, t], y[idx, t]) for t in (0, 1))
        K = net.couplings()[0]
        d = (sqdist(net.pos, net.pos) + 1e-9).sqrt()
        repel = (F.relu(R_MIN - d).triu(1) ** 2).sum() / N
        ramp = min(1.0, max(0.0, (step - steps * 0.2) / (steps * 0.4)))     # cost after learning starts
        loss = ce + lam * ramp * K.sum() / N + repel
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        with torch.no_grad():
            for q in (net.pos, net.qin, net.qout):
                q.clamp_(-BOX, BOX)
    return net, x, y


@torch.no_grad()
def acc(net, x, y, alive=None):
    return (net(x, alive).argmax(-1) == y).float().mean(0)                   # [accA, accB]


@torch.no_grad()
def ce_tasks(net, x, y, alive=None):
    lg = net(x, alive)
    return torch.stack([F.cross_entropy(lg[:, t], y[:, t]) for t in (0, 1)])


def kmeans2(X, n_init=20):
    best = None
    for s in range(n_init):
        g = torch.Generator().manual_seed(s)
        c = X[torch.randperm(len(X), generator=g)[:2]].clone()
        for _ in range(50):
            z = torch.cdist(X, c).argmin(1)
            for j in range(2):
                if (z == j).any():
                    c[j] = X[z == j].mean(0)
        inertia = ((X - c[z]) ** 2).sum().item()
        if best is None or inertia < best[0]:
            best = (inertia, z)
    return best[1]


def ddi(net, x, y, z, base):
    d0, d1 = (base - acc(net, x, y, (z.to(x.device) != j).float()) for j in (0, 1))
    one = (d0[0] - d0[1]) + (d1[1] - d1[0])                                  # half0->A, half1->B
    return max(one, -one).item() / 2                                         # or the reverse


def analyse(net, x, y, seed, n_null=200):
    g = torch.Generator().manual_seed(seed + 7)
    base = acc(net, x, y)
    # sanity: the lesion machinery with nothing lesioned must reproduce the intact model
    assert torch.allclose(net(x), net(x, torch.ones(N, device=x.device)), atol=1e-5)
    pos = net.pos.detach().cpu()

    z = kmeans2(pos)
    obs = ddi(net, x, y, z, base)
    null = [ddi(net, x, y, z[torch.randperm(N, generator=g)], base) for _ in range(n_null)]
    p_ddi = (1 + sum(v >= obs - 1e-9 for v in null)) / (1 + n_null)

    base_ce = ce_tasks(net, x, y)
    eye = torch.eye(N, device=x.device)
    effect = torch.stack([ce_tasks(net, x, y, 1 - eye[i]) - base_ce for i in range(N)]).cpu()  # N,2
    effect = effect.clamp(min=0)
    n_used = int((effect.max(1).values > 0.01).sum())                        # elements that matter alone
    return dict(acc_a=base[0].item(), acc_b=base[1].item(), ddi=obs, ddi_null=sum(null) / n_null,
                p_ddi=p_ddi, n_used=n_used, effect=effect.tolist())


def morans_i(effect, pos, seed, n_perm=2000):
    """Spatial autocorrelation of each element's preference (effect on A minus effect on B)."""
    g = torch.Generator().manual_seed(seed + 99)
    e, pos = torch.tensor(effect), torch.tensor(pos)
    v = e[:, 0] - e[:, 1]
    v = v - v.mean()
    if v.abs().sum() == 0:
        return float("nan"), float("nan")
    w = torch.exp(-sqdist(pos, pos) / (2 * SIGMA ** 2)).fill_diagonal_(0)
    stat = lambda u: (len(u) / w.sum() * (u @ w @ u) / (u @ u)).item()
    obs = stat(v)
    perm = [stat(v[torch.randperm(len(v), generator=g)]) for _ in range(n_perm)]
    return obs, (1 + sum(x >= obs - 1e-9 for x in perm)) / (1 + n_perm)


def report():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = [json.load(open(f)) for f in sorted(glob.glob(f"{OUT}/*.json"))]
    for v in rows:
        v["moran"], v["p_moran"] = morans_i(v["effect"], v["pos"], v["seed"])
    print(f"chance accuracy = {100 / P:.0f}%   (results with min accuracy < 95% are NOT interpreted)\n")
    print(f"{'condition':12s} {'solved':>6s} {'DDI':>6s} {'null':>6s} {'p<.05':>6s} "
          f"{'Moran':>6s} {'p<.05':>6s} {'used':>6s}")
    for c in CONDS:
        r = [v for v in rows if v["cond"] == c]
        ok = [v for v in r if min(v["acc_a"], v["acc_b"]) >= 0.95]
        if not ok:
            print(f"{c:12s} {0:>3d}/{len(r):<2d}  (not solved)")
            continue
        m = lambda k: sum(v[k] for v in ok if v[k] == v[k]) / max(1, sum(v[k] == v[k] for v in ok))
        sig = lambda k: f"{sum(v[k] < 0.05 for v in ok)}/{len(ok)}"
        print(f"{c:12s} {len(ok):>3d}/{len(r):<2d} {m('ddi'):6.2f} {m('ddi_null'):6.2f} {sig('p_ddi'):>6s} "
              f"{m('moran'):6.2f} {sig('p_moran'):>6s} {m('n_used'):6.1f}")
    draw([v for v in rows if v["seed"] == min(x["seed"] for x in rows)], plt)


def element_colour(e, emax):
    a, b = min(1, e[0] / emax), min(1, e[1] / emax)
    base = 0.78
    return (base * (1 - b) + 0.12 * b, base * (1 - max(a, b)) + 0.1 * max(a, b), base * (1 - a) + 0.12 * a)


def draw(rows, plt):
    rows = sorted(rows, key=lambda v: CONDS.index(v["cond"]))
    fig = plt.figure(figsize=(4.2 * len(rows), 4.6))
    traces, port_names = [], ["a1", "a2", "b1", "b2"]
    for i, v in enumerate(rows):
        ax = fig.add_subplot(1, len(rows), i + 1, projection="3d")
        pos, qin, qout = (torch.tensor(v[k]) for k in ("pos", "qin", "qout"))
        emax = max(0.05, max(max(e) for e in v["effect"]))
        cols = [element_colour(e, emax) for e in v["effect"]]
        K = torch.exp(-sqdist(pos, pos) / (2 * SIGMA ** 2))
        for m in range(N):
            for n in range(m + 1, N):
                if K[m, n] > 0.3:
                    ax.plot(*zip(pos[m].tolist(), pos[n].tolist()), color="0.6", lw=0.5 * K[m, n].item(), alpha=0.6)
        ax.scatter(*pos.T.tolist(), c=cols, s=55, edgecolors="k", linewidths=0.4, depthshade=False)
        for k, q in enumerate(qin.tolist()):
            ax.scatter(*q, marker="s", s=70, c="crimson" if k < 2 else "royalblue")
            ax.text(*q, " " + port_names[k], fontsize=8)
        for k, q in enumerate(qout.tolist()):
            ax.scatter(*q, marker="*", s=200, c="crimson" if k == 0 else "royalblue", edgecolors="k")
            ax.text(*q, " out " + "AB"[k], fontsize=8)
        ax.set_title(f"{v['cond']}  (DDI {v['ddi']:.2f}, p={v['p_ddi']:.3f})", fontsize=10)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        rgb = lambda c: f"rgb({int(c[0]*255)},{int(c[1]*255)},{int(c[2]*255)})"
        pts = pos.tolist() + qin.tolist() + qout.tolist()
        traces.append(dict(
            name=v["cond"], type="scatter3d", mode="markers+text", visible=(i == 0),
            x=[q[0] for q in pts], y=[q[1] for q in pts], z=[q[2] for q in pts],
            text=[""] * N + port_names + ["out A", "out B"],
            hovertext=[f"element {j}: effect A={e[0]:.2f}, B={e[1]:.2f}" for j, e in enumerate(v["effect"])]
                      + port_names + ["out A", "out B"],
            hoverinfo="text",
            marker=dict(size=[7] * N + [6] * 6, symbol=["circle"] * N + ["square"] * 4 + ["diamond"] * 2,
                        color=[rgb(c) for c in cols] + ["crimson", "crimson", "royalblue", "royalblue",
                                                        "crimson", "royalblue"])))
    fig.suptitle("red: element needed for task A, blue: task B, purple: both, grey: unused", fontsize=10)
    fig.tight_layout()
    fig.savefig("shape.png", dpi=150)
    buttons = [dict(label=t["name"], method="update",
                    args=[{"visible": [j == i for j in range(len(traces))]}]) for i, t in enumerate(traces)]
    html = ('<!doctype html><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
            '<script src="https://cdnjs.cloudflare.com/ajax/libs/plotly.js/2.35.2/plotly.min.js"></script>'
            '<p style="font:14px sans-serif">red = needed for task A, blue = task B, purple = both, '
            'grey = unused. Drag to rotate.</p><div id="v" style="height:85vh"></div><script>'
            f'Plotly.newPlot("v",{json.dumps(traces)},{{margin:{{l:0,r:0,t:30,b:0}},'
            f'updatemenus:[{{type:"buttons",direction:"right",buttons:{json.dumps(buttons)}}}]}});</script>')
    open("shape.html", "w", encoding="utf-8").write(html)
    print("\nwrote shape.png and shape.html")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", choices=CONDS, default="independent")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--lam", type=float, default=0.03, help="connection cost weight")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--device", default="cpu", help="cpu is usually fastest for a model this small")
    args = ap.parse_args()
    if args.report:
        report()
    else:
        os.makedirs(OUT, exist_ok=True)
        for s in args.seeds:
            t0 = time.time()
            net, x, y = train(args.cond, s, args.steps, args.lam, args.device)
            res = analyse(net, x, y, s)
            res.update(cond=args.cond, seed=s, lam=args.lam, steps=args.steps,
                       pos=net.pos.tolist(), qin=net.qin.tolist(), qout=net.qout.tolist())
            json.dump(res, open(f"{OUT}/{args.cond}_s{s}.json", "w"))
            print(f"{args.cond} seed {s}: acc {res['acc_a']:.3f}/{res['acc_b']:.3f}  DDI {res['ddi']:.2f} "
                  f"(null {res['ddi_null']:.2f}, p={res['p_ddi']:.3f})  used {res['n_used']}/{N}  "
                  f"[{time.time() - t0:.0f}s]", flush=True)
