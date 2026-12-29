"""
M-way switchboard under a HARD port budget: fixed wiring vs moving elements.

Task      2M data ports on a sphere (fixed). Inputs (a_k, b_k) for k < M plus a context c.
          Target: (a_c + b_c) % 5.
Budget    N elements, and each element is plugged into exactly ONE port at a time. Plugging is
          the only way data gets in. So fixed wiring can serve at most floor(N/2) contexts:
          static ceiling = (h + 0.2 * (M - h)) / M,  h = min(N // 2, M).
Static    most generous control ("static"): the provably best fixed wiring is handed to it
          (element i -> port i mod 2M), so it only has to learn the computation.
          "learned": free plug logits learned by gradient (kept for reference; it failed the
          N=2M positive control, so it is not a fair baseline).
Dynamic   each element is plugged into its NEAREST port; elements move, |dp| <= V_MAX per step.
Context   c is broadcast identically to every element at every step, in both models.
Training  straight-through Gumbel hard plugs. Evaluation: deterministic hard argmax only.

usage     python switch_budget.py --M 4 --N 2 --mode dynamic --seeds 0 1 2
"""
import argparse, json, math, os, time
import torch, torch.nn as nn, torch.nn.functional as F

P, D, T, V_MAX, SIGMA = 5, 32, 8, 0.45, 0.8


def sphere(n):
    i = torch.arange(n) + 0.5
    phi, th = torch.acos(1 - 2 * i / n), math.pi * (1 + 5 ** 0.5) * i
    return torch.stack([phi.sin() * th.cos(), phi.sin() * th.sin(), phi.cos()], 1)


class Switch(nn.Module):
    def __init__(self, M, N, mode, seed):
        super().__init__()
        self.M, self.N, self.mode, self.dynamic = M, N, mode, mode == "dynamic"
        g = torch.Generator().manual_seed(1234 + seed)
        self.register_buffer("ports", sphere(2 * M)[torch.randperm(2 * M, generator=g)])  # a_k=2k, b_k=2k+1
        self.pos0 = nn.Parameter(torch.randn(N, 3) * 0.3)
        self.plug = nn.Parameter(torch.randn(N, 2 * M) * 0.1)          # static wiring
        self.val = nn.Parameter(torch.randn(P, D) * 0.5)          # value code, SHARED by all ports
        self.pid = nn.Parameter(torch.randn(2 * M, D) * 0.5)      # which port this is
        self.ctx = nn.Parameter(torch.randn(M, D) * 0.5)
        self.msg = nn.Linear(D, D, bias=False)
        self.cell = nn.GRUCell(4 * D, D)
        self.vel = nn.Sequential(nn.Linear(2 * D + 4, 96), nn.SiLU(), nn.Linear(96, 96), nn.SiLU(), nn.Linear(96, 3))
        self.head = nn.Sequential(nn.Linear(D, 96), nn.SiLU(), nn.Linear(96, P))

    def forward(self, x, c, tau=0.05, noise=False, trace=False):
        B, N = x.shape[0], self.N
        ex = self.val[x] + self.pid[None]                                        # B,2M,D
        cx = self.ctx[c][:, None].expand(B, N, D)
        h = ex.new_zeros(B, N, D)
        # fixed wiring also gets the best geometry: everyone at the read-out, all-to-all coupling
        p = (self.pos0 * 0 if self.mode == "static" else self.pos0).expand(B, N, 3)
        plugs = []
        eye = torch.eye(N)
        for t in range(T):
            if self.dynamic:
                lg = -((p[:, :, None] - self.ports[None, None]) ** 2).sum(-1) / tau
            elif self.mode == "learned":
                lg = (self.plug / max(tau, 0.1)).expand(B, N, 2 * self.M)
            else:                                                       # oracle wiring a0,b0,a1,b1,...
                lg = 1e4 * F.one_hot(torch.arange(N) % (2 * self.M), 2 * self.M).float().expand(B, N, -1)
            if noise:
                lg = lg + -torch.log(-torch.log(torch.rand_like(lg).clamp(1e-9, 1 - 1e-9)))
            hard = F.one_hot(lg.argmax(-1), 2 * self.M).float()
            if noise:                                                   # straight-through
                soft = lg.softmax(-1)
                pi = hard - soft.detach() + soft
            else:
                pi = hard
            plugs.append(hard)
            u = pi @ ex                                                 # ONE port per element
            K = torch.exp(-((p[:, :, None] - p[:, None]) ** 2).sum(-1) / (2 * SIGMA ** 2)) * (1 - eye)
            m = K @ self.msg(h)
            h = self.cell(torch.cat([m, u, cx, u * cx], -1).reshape(B * N, 4 * D), h.reshape(B * N, D)).reshape(B, N, D)
            if self.dynamic:
                tt = torch.full((B, N, 1), t / T)
                v = self.vel(torch.cat([h, cx, p, tt], -1))
                v = v * (V_MAX / v.norm(dim=-1, keepdim=True).clamp_min(V_MAX))   # hard speed limit
                p = p + v
        w = torch.softmax(-(p ** 2).sum(-1) / (2 * SIGMA ** 2), 1)     # read-out port at the origin
        out = self.head((w[..., None] * h).sum(1))
        return (out, torch.stack(plugs, 1)) if trace else out


def batch(M, n, g):
    x = torch.randint(P, (n, 2 * M), generator=g)
    c = torch.randint(M, (n,), generator=g)
    y = (x[torch.arange(n), 2 * c] + x[torch.arange(n), 2 * c + 1]) % P
    return x, c, y


def run(M, N, mode, seed, steps, lr=5e-3, bs=256, quiet=True, max_seconds=1e9):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Switch(M, N, mode, seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 10)
    ck, start, t0 = f"ck_M{M}_N{N}_{mode}_s{seed}_{steps}.pt", 0, time.time()
    if os.path.exists(ck):
        st = torch.load(ck, weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); sch.load_state_dict(st["sch"])
        g.set_state(st["g"]); torch.set_rng_state(st["rng"]); start = st["step"]
    def save(step):
        torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), g=g.get_state(),
                        rng=torch.get_rng_state(), step=step), ck)
    for step in range(start, steps):
        if time.time() - t0 > max_seconds:
            save(step)
            print(f"   paused at step {step} (run the same command again to resume)")
            return None
        tau = max(0.05, 1.0 * (0.05 / 1.0) ** (step / (0.7 * steps)))
        x, c, y = batch(M, bs, g)
        loss = F.cross_entropy(net(x, c, tau=tau, noise=True), y)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sch.step()
        if not quiet and step % 500 == 499:
            print(f"   step {step + 1} tau {tau:.2f} loss {loss.item():.3f}", flush=True)
    with torch.no_grad():
        x, c, y = batch(M, 20000, torch.Generator().manual_seed(999 + seed))
        out, plugs = net(x, c, trace=True)                               # deterministic hard plugs
        acc = (out.argmax(-1) == y).float().mean().item()
        # did the two ports of the selected context ever get plugged? (read directly from geometry)
        seen = plugs.sum((1, 2)) > 0                                     # B,2M
        covered = (seen[torch.arange(len(c)), 2 * c] & seen[torch.arange(len(c)), 2 * c + 1]).float().mean().item()
    half = min(N // 2, M)
    return dict(M=M, N=N, mode=mode, seed=seed, acc=acc, covered=covered,
                static_ceiling=(half + 0.2 * (M - half)) / M, steps=steps)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--M", type=int, default=2)
    ap.add_argument("--N", type=int, default=2)
    ap.add_argument("--mode", choices=["static", "learned", "dynamic"], default="dynamic")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--max_seconds", type=float, default=1e9)
    a = ap.parse_args()
    for s in a.seeds:
        t0 = time.time()
        r = run(a.M, a.N, a.mode, s, a.steps, quiet=not a.verbose, max_seconds=a.max_seconds)
        if r is None:
            break
        print(f"M={a.M} N={a.N} {a.mode:7s} seed {s}: acc {r['acc']:.3f}  ports-of-c covered {r['covered']:.3f}  "
              f"(static ceiling {r['static_ceiling']:.2f})  [{time.time() - t0:.0f}s]", flush=True)
        with open("switch_results.jsonl", "a") as f:
            f.write(json.dumps(r) + "\n")
