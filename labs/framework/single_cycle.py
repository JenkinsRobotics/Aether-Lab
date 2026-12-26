"""
SINGLE-CYCLE NETWORKS (the standard from 2026-11-18): every layer updates in the SAME cycle. On tick t, layer l reads
what layer l-1 sent on tick t-1, so no layer waits for another and all layers of one width are ONE stacked tensor: one
batched step per tick for the whole stack, however deep.

    layer 1  (sense -> h)          its own Universal (the sense has its own width)
    layers 2..L (h -> h)           Stack: L-1 universal layers as (L-1, ...) tensors, updated together
    answer                         decimal readout of the top layer on the last tick
Latency: a signal needs L-1 extra ticks to reach the top, so every input gets L-1 FLUSH ticks (its last frame held) and
learning covers the last learn_last + L-1 ticks. A still picture is held HOLD ticks before the flush.
Stack covers the spiking bodies (leaky and bio, any output rule, arms, liquid, adaptation); static settings and
branches update in the same single cycle through a per-layer loop (same maths, not batched).
Weights -1 / 0 / +1 with one scale PER LAYER (BitNet absmean), exactly as each layer alone.

    python3 single_cycle.py      # check: a Stack gives the same answers and learning signal as separate layers
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

import neurons as N
import universal_neuron as U

HOLD = 4


def tern(w):
    """BitNet absmean per layer: w (L, ...)."""
    s = w.abs().flatten(1).mean(1).clamp(min=1e-5).view(-1, *([1] * (w.dim() - 1)))
    return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


class Stack(nn.Module):
    def __init__(self, L, h, **cfg):
        super().__init__()
        us = [U.Universal(h, h, **cfg) for _ in range(L)]                # same start as L separate layers
        u0 = us[0]
        assert not (u0.static or u0.branches), "Stack covers spiking bodies; use Loop for static / branches"
        self.L, self.h, self.K, self.sub, self.rec = L, h, u0.K, u0.sub, u0.rec
        self.memory, self.liquid, self.bio, self.out, self.cell = u0.memory, u0.liquid, u0.active, u0.out, u0.cell
        self.passive_bio = u0.bio and not u0.active
        st = lambda f: torch.stack([f(u).detach().clone() for u in us])
        self.win_w = nn.Parameter(st(lambda u: u.win.parametrizations.weight.original))
        self.win_b = nn.Parameter(st(lambda u: u.win.bias))
        if self.rec:
            self.wrec_w = nn.Parameter(st(lambda u: u.wrec.parametrizations.weight.original))
        if self.liquid:
            self.dlogit = nn.Parameter(st(lambda u: u.dlogit))
        self.register_buffer("d", u0.d.clone())
        for k in ("alpha", "theta", "beta", "rho"):
            t = st(lambda u: getattr(u, k))
            setattr(self, k, nn.Parameter(t)) if isinstance(getattr(u0, k), nn.Parameter) else self.register_buffer(k, t)

    def init(self, B):
        z = lambda *s: torch.zeros(self.L, B, *s, device=self.win_b.device)
        if self.bio:
            V = torch.full((self.L, B, self.h), -66.0, device=self.win_b.device)
            return z(self.K, self.h), z(self.K, self.h), V, self.cell.n_inf(V), z(self.h)
        return z(self.K, self.h), z(self.K, self.h), z(self.h), z(self.h), z(self.h)

    def forward(self, x, st):
        """x: (L, B, h) - each layer's input this cycle -> rate (L, B, h)."""
        xi, zi, v, a, z = st
        L, h, K = self.L, self.h, self.K
        wx = torch.bmm(x, tern(self.win_w).view(L, h * K, h).transpose(1, 2)).view(L, -1, h, K).transpose(2, 3).contiguous()   # no weight copy
        d = self.d.view(1, 1, -1, 1)
        if self.liquid:
            d_in = torch.where(self.d > 0, torch.sigmoid(self.dlogit), torch.zeros_like(self.dlogit)).view(L, 1, K, 1)
        else:
            d_in = d
        pv = lambda p: p[:, None, :]                                        # (L, h) -> (L, 1, h)
        al, th, be, rh = pv(torch.sigmoid(self.alpha)), pv(F.softplus(self.theta)), pv(F.softplus(self.beta)), pv(torch.sigmoid(self.rho))
        bias, wrec = pv(self.win_b), tern(self.wrec_w) if self.rec else None
        rate = 0
        for _ in range(self.sub):
            xi = d_in * xi + (1 - d_in) * wx
            zi = d * zi + (1 - d) * z[:, :, None]
            inp = xi.sum(2) + bias + (torch.einsum("lbf,lhf->lbh", zi.flatten(2), wrec) if self.rec else 0)
            if self.bio:
                I, hard, soft = U.BIO_GAIN * inp, 0, 0
                for _ in range(U.BIO_SUB):
                    Vn, a = self.cell.step(v, a, I, U.BIO_DT, "exp2")
                    hard = hard + ((Vn >= U.BN.SPIKE_MV) & (v < U.BN.SPIKE_MV)).float()
                    soft = soft + torch.sigmoid((Vn - U.SOFT_MV) / U.SOFT_K) / 2
                    v = Vn
                z = N.ste(hard, soft)
                rate = rate + z / self.sub
                continue
            if not self.memory:
                v = inp
            elif self.passive_bio and not U.folds(self.cell):
                v = self.cell.passive_step(v, self.cell.p["g_L"] * inp, al)
            else:
                v = al * v + (1 - al) * inp
            thr = th + be * a
            z, act, reset = N.fire(v, thr, self.out)
            v = v - (reset * thr).detach()
            a = rh * a + (1 - rh) * act
            rate = rate + z / self.sub
        return rate, (xi, zi, v, a, z)


class Loop(nn.Module):
    """same single cycle for designs Stack does not batch (static, branches, or a DIFFERENT design per layer):
    one universal layer at a time. cfgs: one config for all, or a list (one per layer)."""
    def __init__(self, L, h, cfgs):
        super().__init__()
        cfgs = cfgs if isinstance(cfgs, list) else [cfgs] * L
        self.layers = nn.ModuleList([U.Universal(h, h, **c) for c in cfgs])

    def init(self, B):
        return [u.init(B) for u in self.layers]

    def forward(self, x, st):
        out = [u(x[i], s) for i, (u, s) in enumerate(zip(self.layers, st))]
        return torch.stack([o[0] for o in out]), [o[1] for o in out]


class SingleCycleNet(nn.Module):
    def __init__(self, design, n_in, n_out, layers=2, h=256, learn_last=1, readout="last tick", read_tau=10.0):
        super().__init__()
        designs = design if isinstance(design, list) else [design] * layers   # a list = one design per layer, bottom first
        layers = len(designs)
        cfg = U.CONFIGS[designs[0]]
        self.first = U.Universal(n_in, h, **cfg)
        same = len(set(designs[1:])) <= 1
        top = U.CONFIGS[designs[-1]]
        batched = same and top["out"] not in U.STATIC_OUT and not top.get("branches")
        if layers == 1:
            self.rest = None
        elif batched:
            self.rest = Stack(layers - 1, h, **top)
        else:
            self.rest = Loop(layers - 1, h, [U.CONFIGS[d] for d in designs[1:]])
        self.out, self.L, self.h, self.learn_last = nn.Linear(h, n_out), layers, h, learn_last
        self.readout, self.read_d = readout, math.exp(-1 / read_tau)    # "trace": the reader integrates spikes over
                                                                        # ~read_tau ticks, as a downstream synapse does

    def forward(self, X):
        B = X.shape[0]
        if X.shape[1] == 1:
            X = X.expand(-1, HOLD, -1)
        flush = self.L - 1
        X = torch.cat([X, X[:, -1:].expand(-1, flush, -1)], 1)
        T = X.shape[1]
        s1 = self.first.init(B)
        sr = self.rest.init(B) if self.rest is not None else None
        prev1 = torch.zeros(B, self.h, device=X.device)
        prevr = torch.zeros(self.L - 1, B, self.h, device=X.device)
        k = self.learn_last + flush if self.training else 0
        spikes = torch.zeros(self.L, device=X.device)
        trace = torch.zeros(B, self.h, device=X.device)
        for t in range(T):
            with torch.set_grad_enabled(torch.is_grad_enabled() and t >= T - k):
                r1, s1 = self.first(X[:, t], s1)                             # ONE cycle: every layer reads tick t-1
                if self.rest is not None:
                    rr, sr = self.rest(torch.cat([prev1[None], prevr[:-1]], 0), sr)
                    prevr = rr
                prev1 = r1
                top = prevr[-1] if self.rest is not None else prev1
                trace = self.read_d * trace + (1 - self.read_d) * top
            spikes = spikes + torch.cat([r1.detach().abs().mean(0, keepdim=True).mean(1),
                                         prevr.detach().abs().mean((1, 2))])
        self.spikes = list(spikes.unbind())
        if self.readout == "trace":
            return self.out(trace * (1 / (1 - self.read_d)))             # spikes counted over the last ~read_tau ticks
        return self.out(prevr[-1] if self.rest is not None else prev1)


def check(L=3, h=64, B=8, T=6):
    """a Stack of L layers == L separate universal layers given the same inputs (answers and learning signal)."""
    N.SPIKE_GRAD = "wide triangle"
    for name, cfg in U.CONFIGS.items():
        if cfg["out"] in U.STATIC_OUT or cfg.get("branches"):
            continue
        torch.manual_seed(0)
        sep = [U.Universal(h, h, **cfg) for _ in range(L)]
        torch.manual_seed(0)
        stk = Stack(L, h, **cfg)
        X = torch.rand(T, L, B, h, generator=torch.Generator().manual_seed(1))
        ss, sk = [u.init(B) for u in sep], stk.init(B)
        ys, yk = [], []
        for t in range(T):
            outs = [u(X[t, i], s) for i, (u, s) in enumerate(zip(sep, ss))]
            ss = [o[1] for o in outs]
            ys.append(torch.stack([o[0] for o in outs]))
            r, sk = stk(X[t], sk)
            yk.append(r)
        ys, yk = torch.stack(ys), torch.stack(yk)
        probe = torch.randn(ys.shape, generator=torch.Generator().manual_seed(2))
        (ys * probe).sum().backward()
        (yk * probe).sum().backward()
        g_sep = torch.stack([u.win.parametrizations.weight.original.grad for u in sep])
        diff, gdiff = float((ys - yk).detach().abs().max()), float((g_sep - stk.win_w.grad).abs().max())
        assert diff < 1e-5 and gdiff < 1e-4, f"{name}: answers {diff}, learning signal {gdiff}"
        print(f"  {name:28s} stacked {L} layers = separate layers: answers differ {diff:.1e}, learning signal {gdiff:.1e}   OK")


if __name__ == "__main__":
    check()
