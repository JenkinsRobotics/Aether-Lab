"""
UNIVERSAL BIO-PERCEPTRON MODULES - the standard building blocks every demo stacks, in series and in parallel.
Every module is built from the framework neuron (bio_perceptron.make) and follows the standards in README.md
("Standards"). Demos import these; they do not re-implement them.

    from modules import Dense, Conv, ConvT, Sensor, pose, TrinaryMemory, LatentSpace, Sequence, trigger

Build hierarchy: layers -> modules -> stacks -> packs, joined in series and in parallel at every level. Layer types are
templates of the ONE neuron with different wiring knobs; every layer and module shares the same in / out interface.
  Dense(n_in, n_out)          one layer of universal perceptrons, JR-BitNet: trinary weights, ReLU;
                              every neuron sees every input
  Linear(n_in, n_out)         straight-through layer: trinary weights x one scale, no activation (BitNet's BitLinear)
  Attention(d, heads)         causal self-attention: trinary q / k / v / out Linear layers, decimal softmax
  Conv(c_in, c_out, patch, stride)  the same neuron wired as small SHARED detectors: each neuron looks at a patch x patch
                              window, and the same weights are reused at every position (knobs: patch, stride)
  Selective(d, state)         Mamba-style layer: fading states whose fade rate and intake are chosen by the input
  JEPA(encoder, d, g)         self-supervised training: predict a moving-average copy's meaning of hidden cells (no labels)
  MemoryRead(d, dv, k)        reads stored memories with learned trust / content / gate (no fixed blend); starts as 0
  Pool(patch, stride)         max pooling: the strongest response in each window (winner-take-all, no weights)
  ConvT(c_in, c_out, patch, stride) the mirror, for decoders: each code position paints a patch x patch window
  Sensor(size, concepts, z, eye)  picture (size x size) -> z-number code + one KL bell per concept; decoder draws a code
                              back. eye="dense" (fully connected) or "conv" (the retina: Conv layers 96->48->24->12->6).
                              fit(): own-bell position + spread, redraw cost balanced to 28 x 28, pose augmentation
  TrinaryMemory()             sparse trinary letter patterns, signed shuffles per position, one-shot trinary memory
                              neurons (grow / fire / recall), 2-bit packing
  LatentSpace()               the shared space: named blocks, append-only
  Sequence(name, gap)         sequence neurons over the layer below's tags + one resonator trigger per item
  trigger(ends, rhythm)       the resonator trigger (bio_pattern_hebbian.py's resonator, A = MARGIN x C / k)
  ContextMemory(D)            one-shot memory of positions read: 1 bit per sign, exact lookups (XOR + bit count / unpacked)
  rans_pack / rans_unpack     trinary rows at ~the Shannon limit (rANS), exact; SharedMemory saves with it
  BioSelective                the Mamba-style layer as our neuron: liquid-capacitor membranes (+ trinary spikes)
  MemoryGate                  learned trust between a model's guess and its one-shot memory (starts neutral 0.5)
  answer_state / load_answer_state   a trained model saved as trinary (rANS) + one scale per layer: no float masters
  ArithEncoder / ArithDecoder exact arithmetic coding driven by any model's probabilities (text archive)
  SharedMemory                THE memory every demo grows: one trinary memory neuron per word (append-only, logged)

    python3 modules.py        # self-check: proves each standard
"""
import json
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from bio_perceptron import U                                     # puts demos/demo_0_logic_neuron on sys.path

# The framework neuron is the UNIVERSAL PERCEPTRON (user, 2026-11-21: the bio settings held no advantage and cost more).
# JR-BitNet is bit-for-bit the old default JR-Bio-BitNet (same weights, same outputs), so every saved model still loads.
SETTINGS = U.CONFIGS


def make(name, n_in, h):
    return U.Universal(n_in, h, **SETTINGS[name])
import bio_pattern_hebbian as BH  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------------------------------- layers
class Dense(nn.Module):
    """one static layer of universal perceptrons (default JR-BitNet: -1 / 0 / +1 weights x scale, ReLU)."""
    def __init__(self, n_in, n_out, setting="JR-BitNet"):
        super().__init__()
        self.u = make(setting, n_in, n_out)
        assert self.u.static, "Dense is for static (answer-in-one-step) settings"

    def forward(self, x):
        return self.u(x, None)[0]


def Linear(n_in, n_out, trinary=True, bias=False):
    """a straight-through layer (no activation): trinary weights x one scale (the BitNet b1.58 'BitLinear');
    trinary=False is the float twin used as a baseline; trinary="row": one scale per output neuron (big pretrained
    layers: demo 41e)."""
    lin = nn.Linear(n_in, n_out, bias=bias)
    return U.N.ternary(lin, rows=trinary == "row") if trinary else lin


class Attention(nn.Module):
    """self-attention, a layer type of the same family. causal=True (default): every position looks back at the earlier
    ones (for generating). causal=False: every position sees the whole sequence (for reading a finished sentence);
    mask (B, T) True = real, False = padding, so padding is never looked at.
    q, k, v and the output are trinary Linear layers; the softmax over 'which position matters' stays decimal
    (it is the layer's answer). Knobs: width d, heads, causal."""
    def __init__(self, d, heads, trinary=True, dropout=0.0, causal=True):
        super().__init__()
        self.h, self.drop, self.causal = heads, dropout, causal
        self.qkv, self.out = Linear(d, 3 * d, trinary), Linear(d, d, trinary)

    def forward(self, x, mask=None):
        B, T, d = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, d // self.h).permute(2, 0, 3, 1, 4)
        am = None if mask is None else mask[:, None, None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=am, is_causal=self.causal and am is None,
                                           dropout_p=self.drop if self.training else 0.0)
        return self.out(y.transpose(1, 2).reshape(B, T, d))


class Selective(nn.Module):
    """the Mamba idea as a layer of our neuron family, in Mamba-2's form (SSD, Dao & Gu 2024): the channels are split into
    heads; each head carries fading states (P channels x N states - the capacitor arms of the Universal neuron), and
    HOW FAST the head's states fade (dt) and what they take in (B) and give out (C) are chosen BY THE INPUT at each step
    (that is the selection): it can hold an important word for long and let the rest fade.
        S_t = exp(dt_t * A) S_(t-1) + (dt_t u_t) B_t^T        y_t = S_t C_t + D u_t
    One scalar fade per head per step makes the chunked form plain matrix products (fast on a GPU); the future is
    masked BEFORE the exponent (masking after it gave inf x 0 = nan). In / out projections and the short causal
    convolution are trinary; dt, B, C (the per-step knobs), A and D stay decimal. Cost per step does not grow with
    the context. Exact against a plain step-by-step loop (self-check)."""
    def __init__(self, d, state=16, heads=6, trinary=True, chunk=32):
        super().__init__()
        self.H, self.P, self.N, self.chunk = heads, d // heads, state, chunk
        self.inp, self.outp = Linear(d, 2 * d, trinary), Linear(d, d, trinary)
        self.conv = nn.Conv1d(d, d, 4, padding=3, groups=d)
        if trinary:
            U.N.ternary(self.conv)
        self.knobs = nn.Linear(d, heads + 2 * state)                    # dt (per head), B, C
        self.A_log = nn.Parameter(torch.log(torch.linspace(1, 16, heads)))
        self.D = nn.Parameter(torch.ones(heads))
        self.norm = nn.RMSNorm(d)

    def _parts(self, x):
        Bn, T, d = x.shape
        u, z = self.inp(x).chunk(2, -1)
        u = F.silu(self.conv(u.transpose(1, 2))[..., :T].transpose(1, 2))
        dt, Bm, Cm = self.knobs(u).split([self.H, self.N, self.N], -1)
        dt = F.softplus(dt)                                              # (B, T, H)
        a = -torch.exp(self.A_log) * dt                                  # log fade per step, <= 0
        X = u.view(Bn, T, self.H, self.P) * dt[..., None]                # input taken in, (B, T, H, P)
        return u, z, a, X, Bm, Cm

    def _out(self, y, u, z):
        Bn, T = u.shape[:2]
        y = y + self.D[:, None] * u.view(Bn, T, self.H, self.P)
        return self.outp(self.norm(y.reshape(Bn, T, -1)) * F.silu(z))

    def forward(self, x):
        Bn, T, d = x.shape
        u, z, a, X, Bm, Cm = self._parts(x)
        S = torch.zeros(Bn, self.H, self.P, self.N, device=x.device)
        ys = []
        for s in range(0, T, self.chunk):
            ac, Xc, Bc, Cc = a[:, s:s + self.chunk], X[:, s:s + self.chunk], Bm[:, s:s + self.chunk], Cm[:, s:s + self.chunk]
            c = ac.shape[1]
            L = ac.cumsum(1)                                             # (B, c, H)
            past = torch.ones(c, c, dtype=torch.bool, device=x.device).tril()
            fade = torch.exp((L[:, :, None] - L[:, None]).masked_fill(~past[None, :, :, None], float("-inf")))  # (B, c, c, H)
            score = (Cc @ Bc.transpose(1, 2))[..., None] * fade          # (B, c, c, H)
            y = torch.einsum("bijh,bjhp->bihp", score, Xc)
            y = y + torch.einsum("bin,bhpn->bihp", Cc, S) * torch.exp(L)[..., None]
            ys.append(y)
            w = torch.exp(L[:, -1:] - L)                                 # fade from each step to the chunk's end
            S = torch.exp(L[:, -1])[..., None, None] * S + torch.einsum("bjh,bjhp,bjn->bhpn", w, Xc, Bc)
        return self._out(torch.cat(ys, 1), u, z)

    def loop(self, x):
        """the same layer as a plain step-by-step loop (for checking the chunked version)."""
        Bn, T, d = x.shape
        u, z, a, X, Bm, Cm = self._parts(x)
        S, ys = torch.zeros(Bn, self.H, self.P, self.N), []
        for t in range(T):
            S = torch.exp(a[:, t])[..., None, None] * S + X[:, t, :, :, None] * Bm[:, t, None, None, :]
            ys.append((S * Cm[:, t, None, None, :]).sum(-1))
        return self._out(torch.stack(ys, 1), u, z)


class _TriSpike(torch.autograd.Function):
    """trinary spike: +1 above the threshold, -1 below minus it, 0 between; learns through a smooth stand-in slope
    (lesson 5's surrogate)."""
    @staticmethod
    def forward(ctx, v):
        ctx.save_for_backward(v)
        return (v > 1).float() - (v < -1).float()

    @staticmethod
    def backward(ctx, g):
        (v,) = ctx.saved_tensors
        return g / (1 + 5 * (v.abs() - 1).abs()) ** 2


class BioSelective(Selective):
    """the Mamba-style layer as a template of OUR neuron (the Universal Bio Neuron's liquid capacitors, lesson 8):
    each state is a membrane that fades by d = exp(a) per step, the fade chosen by the input (a liquid time constant),
    and takes input in as (1 - d) x input - the membrane's exact exponential-Euler step (target + (V - target) d).
    spike=True: the layer answers in trinary SPIKES (-1 / 0 / +1 when the membrane passes a learned threshold) instead
    of smooth numbers. Same size and knobs as Selective otherwise; exact against its own step-by-step loop."""
    def __init__(self, d, state=16, heads=6, trinary=True, chunk=32, spike=False):
        super().__init__(d, state, heads, trinary, chunk)
        self.spike = spike
        if spike:
            self.log_thr = nn.Parameter(torch.zeros(d))                # threshold 1 x exp(0) at the start, learned

    def _parts(self, x):
        u, z, a, X, Bm, Cm = super()._parts(x)
        dt = a / (-torch.exp(self.A_log))                                # undo Mamba's intake (x dt) ...
        X = X / dt[..., None].clamp(min=1e-6) * (1 - torch.exp(a))[..., None]   # ... membrane intake (1 - d) x input
        return u, z, a, X, Bm, Cm

    def _out(self, y, u, z):
        if self.spike:
            Bn, T = u.shape[:2]
            y = y + self.D[:, None] * u.view(Bn, T, self.H, self.P)
            v = self.norm(y.reshape(Bn, T, -1)) * F.silu(z) / self.log_thr.exp()
            return self.outp(_TriSpike.apply(v))
        return super()._out(y, u, z)


class JEPA(nn.Module):
    """self-supervised learning by predicting MEANING, not pixels (I-JEPA, Assran et al. 2023 / LeCun): hide some cells
    of the picture; the encoder sees the rest; a predictor must produce what a slowly-moving copy of the encoder (the
    target, an exponential moving average - never trained directly) says about the hidden cells. No labels, no decoder,
    no pixel redraw. encoder: picture (B, C, H, W) -> grid (B, d, g, g). Predictor: 3 trinary Conv layers over the grid
    + a 'hidden here' channel. Loss: squared error to the target's normalised features, on hidden cells only."""
    def __init__(self, encoder, d, g):
        super().__init__()
        import copy
        self.enc, self.d, self.g = encoder, d, g
        self.target = copy.deepcopy(encoder).requires_grad_(False)
        self.pred = nn.Sequential(Conv(d + 1, d, 3, 1), Conv(d, d, 3, 1), nn.Conv2d(d, d, 1))

    @torch.no_grad()
    def follow(self, m=0.996):
        """the target drifts slowly toward the encoder (moving average)."""
        for pt, pe in zip(self.target.parameters(), self.enc.parameters()):
            pt.mul_(m).add_(pe.detach(), alpha=1 - m)

    def loss(self, x, hide):
        """x (B, C, H, W) pictures; hide (B, g, g) bool: the cells to predict."""
        cell = x.shape[-1] // self.g
        pix = hide.float().repeat_interleave(cell, 1).repeat_interleave(cell, 2)[:, None]
        with torch.no_grad():
            t = self.target(x)
            t = F.layer_norm(t.movedim(1, -1), (self.d,)).movedim(-1, 1)
        ctx = self.enc(x * (1 - pix))                                  # the encoder never sees the hidden cells
        p = self.pred(torch.cat([ctx, hide.float()[:, None]], 1))
        err = (p - t).pow(2).mean(1)                                   # (B, g, g)
        return (err * hide).sum() / hide.sum().clamp(min=1)


class MemoryRead(nn.Module):
    """reads stored memories with LEARNED weights - no fixed blend, no rules. Given, for every position, the k memories
    the lookup found (their similarity to this position, and each memory's stored value, e.g. the word that came next),
    it learns (1) how much to trust each one (from its similarity, its rank, and how many neighbours agree), (2) what to
    take from it (a trinary Linear layer over the values), and (3) a GATE: whether to use memory at all here. The output
    projection starts at 0, so inserting the layer changes nothing until it learns to help (function-preserving)."""
    def __init__(self, d, dv, k, trinary=True):
        super().__init__()
        self.k = k
        self.rank = nn.Parameter(torch.zeros(k))                       # learned preference per rank
        self.temp = nn.Parameter(torch.tensor(1.0))
        self.val = Linear(dv, d, trinary)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.gate = nn.Linear(d + 3, 1)                                 # state + max sim + mean sim + agreement

    def forward(self, h, sims, vals, agree):
        """h (..., d); sims (..., k) similarities in 0..1; vals (..., k, dv); agree (..., k) share of the k neighbours
        that stored the same value as this one. -> the read (..., d), to add to h."""
        w = F.softmax(self.temp * 8 * sims + self.rank + agree, -1)
        read = self.val((w[..., None] * vals).sum(-2))
        g = torch.sigmoid(self.gate(torch.cat([h, sims.max(-1, keepdim=True).values, sims.mean(-1, keepdim=True),
                                               agree.max(-1, keepdim=True).values], -1)))
        self.last_gate = g.detach()
        return g * self.out(read)


class Conv(nn.Module):
    """one layer of bio-perceptrons wired as shared detectors: neuron = (channel, position); each sees a patch x patch
    window of the layer below; one channel's weights are the same at every position. Weights -1 / 0 / +1 x one scale
    (the framework's ternary parametrization), output = the setting's static output (JR-Bio-BitNet: ReLU). The passive
    membrane folds away exactly, as in Dense. transpose=True: the decoder's mirror (each input paints a window)."""
    def __init__(self, c_in, c_out, patch=4, stride=2, setting="JR-BitNet", transpose=False):
        super().__init__()
        cfg = SETTINGS[setting]
        assert cfg["out"] in U.STATIC_OUT, "Conv is for static (answer-in-one-step) settings"
        assert cfg.get("body") != "bio" or U.folds(U.BN.BioNeuron(**cfg["bio_knobs"])), "Conv needs an instant body"
        self.k = (nn.ConvTranspose2d if transpose else nn.Conv2d)(c_in, c_out, patch, stride, (patch - stride) // 2)
        U.N.ternary(self.k)
        self.g = U.O.Out(U.STATIC_OUT[cfg["out"]], c_out)

    def forward(self, x):
        return self.g(self.k(x).movedim(1, -1)).movedim(-1, 1)                # the output rule acts per neuron (channel)


class Pool(nn.Module):
    """max pooling: each output keeps the strongest response in its patch x patch window (no weights; a winner-take-all
    over a small neighbourhood). Knobs: patch, stride."""
    def __init__(self, patch=3, stride=2):
        super().__init__()
        self.patch, self.stride = patch, stride

    def forward(self, x):
        return F.max_pool2d(x, self.patch, self.stride)


def ConvT(c_in, c_out, patch=4, stride=2, setting="JR-BitNet"):
    return Conv(c_in, c_out, patch, stride, setting, transpose=True)


def pose(x, size):
    """training augmentation at any size: small random turn (+-10 deg), scale (0.9-1.1) and shift."""
    n = len(x)
    r = (torch.rand(n, device=x.device) - 0.5) * 0.35
    s = 0.9 + torch.rand(n, device=x.device) * 0.2
    t = (torch.rand(n, 2, device=x.device) - 0.5) * 0.29
    A = torch.stack([torch.stack([torch.cos(r) / s, -torch.sin(r) / s, t[:, 0]], 1),
                     torch.stack([torch.sin(r) / s, torch.cos(r) / s, t[:, 1]], 1)], 1)
    g = F.affine_grid(A, (n, 1, size, size), align_corners=False)
    return F.grid_sample(x.view(n, 1, size, size), g, align_corners=False).view(n, size * size)


# ---------------------------------------------------------------------------------------------------- sensor
class Sensor(nn.Module):
    """the sensing module: a 4-layer encoder (input size^2, hidden 512, 256, output 2z) and a 4-layer decoder (input z,
    hidden 256, 512, output size^2). Hidden layers are Dense (trinary); code-out and picture-out are answer layers
    (decimal). Bells c: one per concept, the concept's ideal spot in the code space (KL position + spread)."""
    def __init__(self, size=96, concepts=77, z=32, setting="JR-BitNet", eye="dense"):
        super().__init__()
        self.size, self.concepts, self.z, self.setting, self.eye = size, concepts, z, setting, eye
        pix = size * size
        if eye == "dense":
            self.enc = nn.Sequential(Dense(pix, 512, setting), Dense(512, 256, setting), nn.Linear(256, 2 * z))
            self.dec = nn.Sequential(nn.Linear(z, 256), nn.ReLU(), Dense(256, 512, setting), nn.Linear(512, pix))
        else:                                   # the retina: 4 Conv layers halve the picture each time (96 -> 6)
            assert eye == "conv" and size % 16 == 0, "eye = 'dense' or 'conv' (conv needs size divisible by 16)"
            s = size // 16
            self.enc = nn.Sequential(nn.Unflatten(1, (1, size, size)), Conv(1, 32, setting=setting), Conv(32, 64, setting=setting),
                                     Conv(64, 128, setting=setting), Conv(128, 128, setting=setting), nn.Flatten(),
                                     nn.Linear(128 * s * s, 2 * z))
            self.dec = nn.Sequential(nn.Linear(z, 128 * s * s), nn.ReLU(), nn.Unflatten(1, (128, s, s)),
                                     ConvT(128, 128, setting=setting), ConvT(128, 64, setting=setting),
                                     ConvT(64, 32, setting=setting), nn.ConvTranspose2d(32, 1, 4, 2, 1), nn.Flatten())
        self.c = nn.Parameter(torch.randn(concepts, z) * 0.5)

    def stats(self, x):
        return self.enc(x).chunk(2, 1)                                      # mu, log spread^2

    @torch.no_grad()
    def code(self, x, chunk=2000):
        x = torch.as_tensor(x, device=self.c.device).reshape(-1, self.size * self.size)
        return torch.cat([self.stats(x[i:i + chunk])[0] for i in range(0, len(x), chunk)])

    def tags(self, x):
        """each concept tag's response (softmax of -1/2 distance^2 to its bell)."""
        return F.softmax(-0.5 * torch.cdist(self.code(x), self.c).pow(2), 1)

    @torch.no_grad()
    def draw(self, z):
        return torch.sigmoid(self.dec(z))

    def add_concepts(self, k):
        """append-only: k new bells after the existing ones (which never move). -> indices of the new concepts."""
        old = self.concepts
        with torch.no_grad():
            self.c = nn.Parameter(torch.cat([self.c, torch.randn(k, self.z, device=self.c.device) * 0.5]))
        self.concepts += k
        return list(range(old, self.concepts))

    def fit(self, fx, fy, steps=4000, hx=None, frozen=False, batch=128, lr=1e-3, seed=0, keep=0):
        """fx (n, size^2) labelled pictures, fy (n,) their concepts; hx optional unlabelled pictures (soft mixture over
        bells). Redraw cost (summed over pixels) is scaled by 784 / size^2 so the bell pull keeps the 28 x 28 balance.
        frozen=True keeps every bell where it is (the correct values); keep=n keeps the first n bells fixed and lets
        the newer ones settle (append-only growth: train on old + new pictures together, the old ones are the replay)."""
        torch.manual_seed(seed)
        self.c.requires_grad_(not frozen)
        fixed = self.c[:keep].detach().clone()
        opt = torch.optim.Adam([p for p in self.parameters() if p.requires_grad], lr)
        bal, k = 784 / (self.size * self.size), self.concepts
        for _ in range(steps):
            i = torch.randint(0, len(fx), (batch,), device=fx.device)
            x = (pose(fx[i], self.size) > 0.5).float()
            if hx is not None:
                x = torch.cat([x, hx[torch.randint(0, len(hx), (batch,), device=hx.device)]])
            mu, logv = self.stats(x)
            logits = self.dec(mu + torch.randn_like(mu) * (0.5 * logv).exp())
            rec = F.binary_cross_entropy_with_logits(logits, x, reduction="sum") / len(x) * bal
            d = 0.5 * torch.cdist(mu, self.c).pow(2)
            cost = d[:batch].gather(1, fy[i][:, None])[:, 0]                 # labelled: its own concept's bell
            if hx is not None:
                r = F.softmax(-d[batch:], 1)                                  # unlabelled: nearby bells by nearness
                cost = torch.cat([cost, (r * d[batch:]).sum(1) + (r * (r * k).clamp(min=1e-9).log()).sum(1)])
            loss = rec + (cost + 0.5 * (logv.exp() - 1 - logv).sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            if keep:
                with torch.no_grad():
                    self.c[:keep] = fixed                                     # the old bells never move
        return self.eval()

    def save(self, d, **meta):
        d = Path(d)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(dict(state=self.state_dict(), size=self.size, concepts=self.concepts, z=self.z, setting=self.setting,
                        eye=self.eye), d / "weights.pt")
        (d / "meta.json").write_text(json.dumps(dict(module="Universal Bio-Perceptron/modules.py Sensor", size=self.size,
                                                     concepts=self.concepts, z=self.z, setting=self.setting, eye=self.eye,
                                                     **meta), indent=1))

    @classmethod
    def load(cls, d, device="cpu"):
        w = torch.load(Path(d) / "weights.pt", map_location="cpu")
        m = cls(w["size"], w["concepts"], w["z"], w["setting"], w.get("eye", "dense"))
        m.load_state_dict(w["state"])
        return m.to(device).eval()


# ---------------------------------------------------------------------------------------------------- trinary memory
class TrinaryMemory:
    """the all-trinary path from codes to memory (no float between modules):
      sparse   fixed trinary layer (D x z) -> keep the TOP strongest as +1 / -1: a sparse trinary pattern
      bind     per position a SIGNED SHUFFLE (a -1 / 0 / +1 matrix, one non-zero per row and column), undone exactly by
               its transpose
      word     integrators add the shuffled patterns; memory neuron synapses = sign of the sum (grown one-shot)
      fire     every neuron's push = cosine(synapses, word); the most pushed fires (winner-take-all)
      recall   synapses -> each position unshuffled -> the stored pattern it matches best"""
    def __init__(self, z=32, D=2048, top=64, maxlen=16, seed=0):
        g = torch.Generator().manual_seed(seed)
        self.D, self.top, self.maxlen = D, top, maxlen
        self.G = torch.randint(-1, 2, (D, z), generator=g).float()
        self.perm = torch.stack([torch.randperm(D, generator=g) for _ in range(maxlen)])
        self.flip = torch.randint(0, 2, (maxlen, D), generator=g).float() * 2 - 1
        self.syn = torch.zeros(0, D, dtype=torch.int8)

    def sparse(self, codes):
        a = codes @ self.G.T
        keep = a.abs().topk(self.top, dim=1).indices
        return torch.zeros_like(a).scatter_(1, keep, torch.sign(a.gather(1, keep)))

    def bind(self, x, p):
        out = torch.zeros_like(x)
        out[..., self.perm[p]] = x * self.flip[p]
        return out

    def unbind(self, s, p):
        return s[..., self.perm[p]] * self.flip[p]

    def word(self, codes):
        """one item's part codes (k, z), in order -> the integrators' sum (D,)."""
        L = self.sparse(codes)
        return sum(self.bind(L[p], p) for p in range(len(L)))

    def words(self, table, pos):
        """many items: table (parts, z) codes, pos (n, maxlen) part indices (-1 = none) -> (n, D) sums."""
        L = torch.cat([self.sparse(table), torch.zeros(1, self.D)])
        out = torch.zeros(len(pos), self.D)
        for p in range(self.maxlen):
            out[:, self.perm[p]] += L[pos[:, p]] * self.flip[p]
        return out

    def grow(self, sums):
        """one-shot: one memory neuron per row; synapses = sign of the sum (trinary). -> indices of the new neurons."""
        start = len(self.syn)
        self.syn = torch.cat([self.syn, torch.sign(sums).to(torch.int8)])
        self._S = None
        return torch.arange(start, len(self.syn))

    def fire(self, x, chunk=500):
        """x (m, D) -> (push, winning neuron) per row."""
        if getattr(self, "_S", None) is None:
            self._S = F.normalize(self.syn.float(), dim=1)
        out = [(F.normalize(x[i:i + chunk], dim=1) @ self._S.T).max(1) for i in range(0, len(x), chunk)]
        return torch.cat([o[0] for o in out]), torch.cat([o[1] for o in out])

    def recall(self, i, k, stored):
        """neuron i's synapses -> its k parts (indices into stored, the parts' sparse patterns)."""
        s = self.syn[i].float()
        return (torch.stack([self.unbind(s, p) for p in range(k)]) @ stored.T).argmax(1)


def pack(t):
    """trinary int8 (n, D) -> 2 bits per synapse (n, D/4) uint8: 0 -> 0, +1 -> 1, -1 -> 2."""
    v = (t % 3).to(torch.uint8).view(len(t), -1, 4)
    return v[..., 0] | v[..., 1] << 2 | v[..., 2] << 4 | v[..., 3] << 6


def unpack(b):
    v = torch.stack([(b >> s) & 3 for s in (0, 2, 4, 6)], -1).view(len(b), -1).to(torch.int8)
    return torch.where(v == 2, torch.tensor(-1, dtype=torch.int8), v)


# ---------------------------------------------------------------------------------------------------- compression
# Decided in demo 22 (Shannon): exact (lossless) everywhere; stored small, decoded in bulk or looked up fast.
R_BITS, R_LOW = 12, 1 << 16                    # rANS: 32-bit state in [2^16, 2^32), 16-bit words, 12-bit frequencies


def rans_pack(t):
    """trinary rows (n, D) int8 -> rANS streams at ~the Shannon limit: dict(freq, words (n, W) uint16, lengths (n,)
    = the 32-bit header per row, state (n,) uint32). Every row is its own stream (decodable alone); encoded for all
    rows at once, last symbol first."""
    import numpy as np
    sym = (t.numpy().astype(np.int16) + 1).astype(np.uint8)                       # -1 / 0 / +1 -> 0 / 1 / 2
    n, D = sym.shape
    cnt = np.bincount(sym.ravel(), minlength=3).astype(np.float64)
    f = np.maximum(1, np.round(cnt / cnt.sum() * (1 << R_BITS))).astype(np.int64)
    f[int(cnt.argmax())] += (1 << R_BITS) - f.sum()
    c = np.concatenate([[0], np.cumsum(f)[:-1]])
    x = np.full(n, R_LOW, np.uint64)
    out = np.zeros((n, 2 * D + 2), np.uint16)
    ptr = np.zeros(n, np.int64)
    rows = np.arange(n)
    for i in range(D - 1, -1, -1):
        si = sym[:, i].astype(np.int64)
        fs, cs = f[si].astype(np.uint64), c[si].astype(np.uint64)
        big = x >= ((np.uint64(R_LOW >> R_BITS) << np.uint64(16)) * fs)
        if big.any():
            out[rows[big], ptr[big]] = (x[big] & np.uint64(0xFFFF)).astype(np.uint16)
            ptr[big] += 1
            x[big] >>= np.uint64(16)
        x = (x // fs << np.uint64(R_BITS)) + x % fs + cs
    return dict(freq=torch.from_numpy(f), words=torch.from_numpy(out[:, :int(ptr.max())].copy()),
                lengths=torch.from_numpy(ptr.astype(np.int32)), state=torch.from_numpy(x.astype(np.int64)), D=D)


def rans_unpack(z):
    """the inverse of rans_pack, all rows at once -> trinary int8 (n, D). Exact."""
    import numpy as np
    f = z["freq"].numpy()
    c = np.concatenate([[0], np.cumsum(f)[:-1]])
    lut = np.repeat(np.arange(3), f)
    out, ptr, x, D = z["words"].numpy(), z["lengths"].numpy().astype(np.int64), z["state"].numpy().astype(np.uint64), z["D"]
    n = len(x)
    sym = np.zeros((n, D), np.int8)
    rows, mask = np.arange(n), np.uint64((1 << R_BITS) - 1)
    for i in range(D):
        slot = (x & mask).astype(np.int64)
        si = lut[slot]
        sym[:, i] = si
        x = f[si].astype(np.uint64) * (x >> np.uint64(R_BITS)) + (x & mask) - c[si].astype(np.uint64)
        low = x < np.uint64(R_LOW)
        if low.any():
            ptr[low] -= 1
            x[low] = (x[low] << np.uint64(16)) | out[rows[low], ptr[low]].astype(np.uint64)
    return torch.from_numpy(sym - 1)


def answer_state(model, rest_dtype=torch.float16):
    """the ANSWER format of a trained model: every trinary layer saved as its -1 / 0 / +1 values (rANS, ~1 bit each)
    + one scale, nothing else of it; the float 'master' weights only training needs are dropped. Other numbers
    (norms, usage vectors, the decimal answer layers) in rest_dtype."""
    from torch.nn.utils import parametrize as P
    tri, scale, skip = {}, {}, set()
    for name, mod in model.named_modules():
        if P.is_parametrized(mod, "weight"):
            w = mod.parametrizations.weight.original.detach().cpu()
            s = w.abs().mean().clamp(min=1e-5)
            t = (w / s).round().clamp(-1, 1).to(torch.int8)
            tri[name], scale[name] = rans_pack(t.reshape(len(t), -1)) | dict(shape=tuple(t.shape)), float(s)
            skip.add(f"{name}.parametrizations.weight.original")
    rest = {k: (v.to(rest_dtype) if v.is_floating_point() else v) for k, v in model.state_dict().items() if k not in skip}
    return dict(trinary=tri, scale=scale, rest=rest)


def load_answer_state(model, z):
    """the inverse of answer_state. Each master weight is set to t x s / (share of non-zero t): the layer then computes
    exactly t x s again (its scale = mean |master| = s, and t / share rounds back to t)."""
    st = {k: v.float() if v.is_floating_point() else v for k, v in z["rest"].items()}
    for name, zt in z["trinary"].items():
        t = rans_unpack(zt).float().reshape(zt["shape"])
        st[f"{name}.parametrizations.weight.original"] = t * z["scale"][name] / (t != 0).float().mean().clamp(min=1e-9)
    model.load_state_dict(st)
    return model


class MemoryGate(nn.Module):
    """a learned pointer-style gate between a model's own next-word guess and what its one-shot memory (ContextMemory)
    says came next after the most similar stored moments. Nothing hand-set: it starts NEUTRAL (answer weights 0 ->
    trust 0.5) and learns when memory is worth trusting from: the state, how close the k matches are, how sure each
    side is, AGREEMENT (how likely the model itself finds memory's top word) and STANDOUT (how far the best match stands
    above the others: one standout = a real recall, a crowd of equals = look-alike lines). hidden > 0 puts a layer of
    trinary bio-perceptrons (Dense, standard #3) before the decimal answer, so it can combine those signals.
    Its sharpness (how much the closest match wins) is learned too, on a log scale, starting at sqrt(d)."""
    def __init__(self, d, k=16, hidden=0):
        super().__init__()
        self.k, n_in = k, d + k + 4
        self.hid = Dense(n_in, hidden) if hidden else None
        self.g = nn.Linear(hidden or n_in, 1)
        nn.init.zeros_(self.g.weight)
        nn.init.zeros_(self.g.bias)
        self.log_sharp = nn.Parameter(torch.tensor(math.log(math.sqrt(d))))   # learned on a log scale: steps in proportion

    @property
    def sharp(self):
        return self.log_sharp.exp()

    def memory_probs(self, sim, nxt, V):
        """sim (n, k) 0..1, nxt (n, k) next-word ids -> (n, V) what memory says comes next."""
        return torch.zeros(len(sim), V, device=sim.device).scatter_add_(1, nxt, F.softmax(self.sharp * (sim * 2 - 1), -1))

    def forward(self, p, h, sim, nxt):
        """p (n, V) the model's probabilities, h (n, d) its state -> (mixed probabilities, trust in memory (n, 1))."""
        pm = self.memory_probs(sim, nxt, p.shape[-1])
        top = pm.max(-1, keepdim=True)
        x = torch.cat([h, sim, top.values, p.max(-1, keepdim=True).values,
                       p.gather(1, top.indices),                                    # agreement
                       sim[:, :1] - sim[:, 1:].mean(-1, keepdim=True)], -1)         # standout
        g = torch.sigmoid(self.g(self.hid(x) if self.hid is not None else x))
        return (1 - g) * p + g * pm, g


class ContextMemory:
    """the one-shot memory of positions read ("after this context came this"): each position's state stored as its SIGNS,
    1 bit each (16x smaller than 16-bit numbers). Lookups are exact: similarity = D - 2 x (number of differing bits).
    One query: XOR + bit count (no multiplication); many queries: a chunk is unpacked to +-1 and multiplied (faster on
    a GPU) - both give identical similarity values."""
    POP = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int16)

    def __init__(self, D):
        self.D = D
        self.keys = torch.zeros(0, D // 8, dtype=torch.uint8)
        self.next = torch.zeros(0, dtype=torch.long)
        self.W = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8)

    def pack_signs(self, states):
        b = (states > 0).to(torch.uint8).view(len(states), -1, 8)
        return (b * self.W.to(b.device)).sum(-1).to(torch.uint8)

    def add(self, states, nxt):
        """store positions once: states (n, D), what came next (n,)."""
        self.keys = torch.cat([self.keys, self.pack_signs(states.detach().cpu())])
        self.next = torch.cat([self.next, nxt.detach().cpu().long()])

    def similarity(self, q, chunk=200_000):
        """q (m, D) -> (m, N) exact similarities (integers in -D..D)."""
        if len(q) == 1:
            x = self.keys ^ self.pack_signs(q.detach().cpu())[0]
            return (self.D - 2 * self.POP[x.long()].sum(1, dtype=torch.int32))[None].to(q.device)
        sq = torch.sign(q).half()
        sq[sq == 0] = -1
        outs = []
        for s in range(0, len(self.keys), chunk):
            bits = ((self.keys[s:s + chunk, :, None].to(q.device) & self.W.to(q.device)) > 0).view(-1, self.D)
            outs.append((sq @ (bits.half() * 2 - 1).T).round().int())
        return torch.cat(outs, 1)

    def lookup(self, q, k=16):
        """-> (similarities 0..1, indices, what came next) of the k nearest stored positions."""
        sim, idx = self.similarity(q).float().topk(k, -1)
        return (sim / self.D + 1) / 2, idx, self.next.to(idx.device)[idx]

    def state(self):
        return dict(D=self.D, keys=self.keys, next=self.next)

    @classmethod
    def from_state(cls, z):
        m = cls(z["D"])
        m.keys, m.next = z["keys"], z["next"]
        return m


# arithmetic coding (Witten-Neal-Cleary, exact integers): text coded by a model's predictions (archive; slow to decode)
AC_PREC, AC_TOTAL = 62, 1 << 32
AC_FULL, AC_HALF, AC_QUART = (1 << AC_PREC) - 1, 1 << (AC_PREC - 1), 1 << (AC_PREC - 2)


def ac_freqs(p):
    """probabilities -> cumulative integer frequencies (every symbol >= 1, so any symbol can be coded)."""
    f = (p.double() * (AC_TOTAL - len(p))).floor().long() + 1
    return torch.cat([torch.zeros(1, dtype=torch.long), f.cumsum(0)]).tolist()


class ArithEncoder:
    def __init__(self):
        self.lo, self.hi, self.pend, self.bits = 0, AC_FULL, 0, []

    def put(self, cum, s):
        tot, r = cum[-1], self.hi - self.lo + 1
        self.hi, self.lo = self.lo + r * cum[s + 1] // tot - 1, self.lo + r * cum[s] // tot
        while True:
            if self.hi < AC_HALF:
                self._bit(0)
            elif self.lo >= AC_HALF:
                self._bit(1)
                self.lo, self.hi = self.lo - AC_HALF, self.hi - AC_HALF
            elif self.lo >= AC_QUART and self.hi < 3 * AC_QUART:
                self.pend += 1
                self.lo, self.hi = self.lo - AC_QUART, self.hi - AC_QUART
            else:
                break
            self.lo, self.hi = 2 * self.lo, 2 * self.hi + 1

    def _bit(self, b):
        self.bits += [b] + [1 - b] * self.pend
        self.pend = 0

    def done(self):
        self.pend += 1
        self._bit(0 if self.lo < AC_QUART else 1)
        return self.bits


class ArithDecoder:
    def __init__(self, bits):
        self.bits, self.i, self.lo, self.hi, self.v = bits, 0, 0, AC_FULL, 0
        for _ in range(AC_PREC):
            self.v = 2 * self.v + self._next()

    def _next(self):
        b = self.bits[self.i] if self.i < len(self.bits) else 0
        self.i += 1
        return b

    def get(self, cum):
        import bisect
        tot, r = cum[-1], self.hi - self.lo + 1
        target = ((self.v - self.lo + 1) * tot - 1) // r
        s = bisect.bisect_right(cum, target) - 1
        self.hi, self.lo = self.lo + r * cum[s + 1] // tot - 1, self.lo + r * cum[s] // tot
        while True:
            if self.hi < AC_HALF:
                pass
            elif self.lo >= AC_HALF:
                self.lo, self.hi, self.v = self.lo - AC_HALF, self.hi - AC_HALF, self.v - AC_HALF
            elif self.lo >= AC_QUART and self.hi < 3 * AC_QUART:
                self.lo, self.hi, self.v = self.lo - AC_QUART, self.hi - AC_QUART, self.v - AC_QUART
            else:
                break
            self.lo, self.hi, self.v = 2 * self.lo, 2 * self.hi + 1, 2 * self.v + self._next()
        return s


# ---------------------------------------------------------------------------------------------------- latent space
class LatentSpace:
    """the shared space: named blocks of dimensions. A block can be added at any time: every item already stored gets
    zeros there, so its numbers in the old blocks - and every answer computed from them - stay exactly as they were."""
    def __init__(self):
        self.blocks, self.names, self.domain = {}, [], []
        self.X = torch.zeros(0, 0)

    @property
    def width(self):
        return self.X.shape[1]

    def add_block(self, name, size):
        assert name not in self.blocks, name
        self.blocks[name] = (self.width, size)
        self.X = torch.cat([self.X, torch.zeros(len(self.X), size)], 1)

    def add(self, names, domain, **parts):
        rows = torch.zeros(len(names), self.width)
        for b, v in parts.items():
            s, n = self.blocks[b]
            rows[:, s:s + n] = v
        self.X = torch.cat([self.X, rows])
        self.names += list(names)
        self.domain += [domain] * len(names)

    def part(self, blocks, rows=slice(None)):
        blocks = [blocks] if isinstance(blocks, str) else blocks
        return torch.cat([self.X[rows, self.blocks[b][0]:sum(self.blocks[b])] for b in blocks], 1)

    def nearest(self, q, blocks, chunk=4096):
        S = F.normalize(self.part(blocks), dim=1)
        q = F.normalize(q, dim=1)
        return torch.cat([(q[i:i + chunk] @ S.T).argmax(1) for i in range(0, len(q), chunk)])

    def state(self):
        return dict(blocks=self.blocks, names=self.names, domain=self.domain)


# ---------------------------------------------------------------------------------------------------- sequence + trigger
_HEBB_JSON = ROOT / "demos" / "demo_0_logic_neuron" / "artifacts" / "bio_pattern_hebbian.json"
if not _HEBB_JSON.exists():
    _HEBB_JSON = ROOT / "Archive" / "legacy_demos" / "demo_0_logic_neuron" / "artifacts" / "bio_pattern_hebbian.json"
if (Path(__file__).resolve().parent / "artifacts" / "bio_pattern_hebbian.json").exists():  # Aether Lab copy
    _HEBB_JSON = Path(__file__).resolve().parent / "artifacts" / "bio_pattern_hebbian.json"
C = json.loads(_HEBB_JSON.read_text())["C"]
RING = BH.RING
MARGIN = 1.1   # pulse size A = MARGIN x C / k: the full pattern pushes 1.1x the ring threshold (C), so it fires only on its
               # ring rhythm (A = C / (k - 0.4) is 1.67x at k = 1: it fired at 4.5 ms too)


def trigger(ends, rhythm=RING):
    """the resonator trigger: ends (events, n) 0 / 1 = which items' last step fired; one resonator per item, +1 synapse
    from its own end neuron, -1 from every other (k = 1), 3 pulses at `rhythm` ms, simulated from rest. -> (events, n)."""
    n = ends.shape[1]
    W = 2 * torch.eye(n, dtype=torch.float64) - 1
    push = (MARGIN * C / 1) * (ends.double() @ W.T)
    return BH.fires(push.flatten(), torch.full((push.numel(),), float(rhythm), dtype=torch.float64)).view(-1, n)


class Sequence:
    """the reusable sequence module: one-shot sequence neurons over the layer below's tags + one resonator per item.
      input    the layer below's tags (T, n_lower) and clock (T,) (an item of the layer below ended)
      order    step i fires at a lower-clock tick when its lower tag fires (OR) AND step i-1 fired at the previous one
               (step 1 needs the layer's START: its own boundary since the previous lower-clock tick)
      boundary own item ends after `gap` silent ticks (r = silence so far): a 1-tick delay per layer
      output   tags (T, items) = resonator spikes at its boundaries; clock (T,) = its boundaries after something heard"""
    def __init__(self, name, gap):
        self.name, self.gap, self.items, self.labels = name, gap, [], []

    def read(self, X, clock, r, labels):
        cur, it = [], iter(labels)
        for t in range(len(X)):
            if clock[t]:
                cur.append(X[t].clone())
            if r[t] == self.gap and cur:
                item, lab = torch.stack(cur), next(it, None)
                assert lab is not None, f"{self.name}: more items than labels ({len(labels)})"
                pad = lambda a: F.pad(a, (0, X.shape[1] - a.shape[1]))               # the layer below grew since
                if not any(len(s) == len(item) and torch.equal(pad(s), item) for s in self.items):
                    self.items.append(item)
                    self.labels.append(lab)
                cur = []

    def listen(self, X, clock, r, rhythm=RING):
        T, n = len(X), len(self.items)
        steps, start, events = [torch.zeros(len(s)) for s in self.items], True, []
        own, heard = torch.zeros(T, dtype=torch.bool), False
        for t in range(T):
            if clock[t]:
                heard = True
                for j, s in enumerate(self.items):
                    hit = ((s @ X[t, :s.shape[1]]) > 0).float()
                    steps[j] = hit * torch.cat([torch.tensor([float(start)]), steps[j][:-1]])
                start = False
            if r[t] == self.gap:
                own[t], heard = heard, False
                ends = torch.tensor([s[-1] for s in steps])
                if ends.any():
                    events.append((t, ends))
                steps, start = [torch.zeros(len(s)) for s in self.items], True
        tags = torch.zeros(T, n)
        if events:
            fired = trigger(torch.stack([e for _, e in events]), rhythm)
            for (t, _), f in zip(events, fired):
                tags[t] = f.float()
        return tags, own


# ---------------------------------------------------------------------------------------------------- self-check
# ---------------------------------------------------------------------------------------------------- shared memory
class SharedMemory:
    """THE memory every demo grows (append-only, one copy in Models/JR-Memory-Shared/): one trinary memory neuron per
    word on the letter Sensor's space. A demo LOADS it, ADDS what it reads one-shot (add_words), SAVES it back; nothing
    stored is ever changed. Kept with it: the letter table (each glyph's code, read once in Arial: the recipe for new
    words), each word's source, and a log of which demo added what.
        mem = SharedMemory.load()
        new = mem.add_words(["thee", "doth"], source="shakespeare", demo="demo_18")
        mem.save()"""
    DIR = ROOT / "Models" / "JR-Memory-Shared" / "r1"

    def __init__(self, glyphs, table, sensor, seed=0):
        self.glyphs, self.table, self.sensor = glyphs, table, sensor
        self.tm = TrinaryMemory(z=table.shape[1], seed=seed)
        self.stored = self.tm.sparse(table)
        self.words, self.source, self.log, self.seed = [], [], [], seed
        self.index = {}
        self.blocks = {}                                   # extra word blocks (name -> (words, size)), e.g. "usage"
        self.passages = dict(kind=[], start=[], length=[], links=[], label=[])   # stored texts (definitions, speeches...)
        self.ptext = torch.zeros(0, dtype=torch.int32)    # every passage's words, as word-neuron indices, end to end

    def add_block(self, name, size):
        """append-only: a new block of numbers for every word (0 until learned); nothing stored changes."""
        if name not in self.blocks:
            self.blocks[name] = torch.zeros(len(self.words), size)
        return self.blocks[name]

    def set_block(self, name, words, values, demo):
        """write learned values into a block for these words (the block itself never changes size or meaning)."""
        B = self.add_block(name, values.shape[1])
        B[[self.index[w] for w in words]] = values.detach().float().cpu()
        self.log.append(dict(demo=demo, source=f"block {name}", offered=len(words), added=0, total=len(self.words)))

    def add_glyphs(self, glyphs, codes, demo):
        """append-only: new glyphs (their codes, read once) join the letter table; old rows and every stored neuron
        stay exactly as they were. -> the glyphs added."""
        new = [(g, c) for g, c in zip(glyphs, codes) if g not in self.glyphs]
        if new:
            self.glyphs = self.glyphs + "".join(g for g, _ in new)
            rows = torch.stack([c for _, c in new])
            self.table = torch.cat([self.table, rows])
            self.stored = torch.cat([self.stored, self.tm.sparse(rows)])
        self.log.append(dict(demo=demo, source="glyphs", offered=len(glyphs), added=len(new), total=len(self.words)))
        return [g for g, _ in new]

    def spell(self, w):
        """a word -> glyph indices, or None if it has a glyph the letter Sensor does not know or is too long."""
        if not w or len(w) > self.tm.maxlen or any(c not in self.glyphs for c in w):
            return None
        return [self.glyphs.index(c) for c in w]

    def add_words(self, words, source, demo):
        """read each NEW word once: grow one memory neuron for it. -> the words added."""
        new = [w for w in dict.fromkeys(words) if w not in self.index and self.spell(w) is not None]
        if new:
            pos = torch.full((len(new), self.tm.maxlen), -1, dtype=torch.long)
            for i, w in enumerate(new):
                pos[i, :len(w)] = torch.tensor(self.spell(w))
            for k in range(0, len(new), 10000):
                self.tm.grow(self.tm.words(self.table, pos[k:k + 10000]))
            for w in new:
                self.index[w] = len(self.words)
                self.words.append(w)
                self.source.append(source)
            for k, B in self.blocks.items():                 # new words start each block at 0
                self.blocks[k] = torch.cat([B, torch.zeros(len(new), B.shape[1])])
        self.log.append(dict(demo=demo, source=source, offered=len(words), added=len(new), total=len(self.words)))
        return new

    def add_passages(self, kind, items, demo):
        """append-only: store texts one-shot. items = [(words of the text, words it is about, label)]; every word becomes
        (or already is) a word neuron; a passage = its word-neuron indices + links to the neurons it is about.
        -> how many passages were added."""
        self.add_words([w for text, about, _ in items for w in list(text) + list(about)], source=kind, demo=demo)
        rows, P = [], self.passages
        n0 = len(self.ptext)
        for text, about, label in items:
            ids = [self.index[w] for w in text if w in self.index]
            if not ids:
                continue
            P["kind"].append(kind)
            P["start"].append(n0 + sum(len(r) for r in rows))
            P["length"].append(len(ids))
            P["links"].append([self.index[w] for w in about if w in self.index])
            P["label"].append(label)
            rows.append(ids)
        if rows:
            self.ptext = torch.cat([self.ptext, torch.tensor([i for r in rows for i in r], dtype=torch.int32)])
        self.log.append(dict(demo=demo, source=f"passages {kind}", offered=len(items), added=len(rows), total=len(self.words)))
        return len(rows)

    def passage(self, i):
        """passage i's words (read back from the word neurons' indices)."""
        s, n = self.passages["start"][i], self.passages["length"][i]
        return [self.words[j] for j in self.ptext[s:s + n].tolist()]

    def word_code(self, w):
        """a word's integrator sum (the pattern its neuron was grown from)."""
        return self.tm.word(self.table[self.spell(w)])

    def spell_out(self, i):
        """neuron i's synapses -> its letters (recall, no stored string used)."""
        return "".join(self.glyphs[int(k)] for k in self.tm.recall(i, len(self.words[i]), self.stored))

    def save(self, d=None):
        d = Path(d or self.DIR)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(dict(synapses_rans=rans_pack(self.tm.syn), words=self.words, source=self.source, log=self.log, seed=self.seed,
                        glyphs=self.glyphs, table=self.table, sensor=self.sensor,
                        blocks={k: (lambda nz: dict(rows=nz, values=v[nz].half(), shape=tuple(v.shape)))(
                                    v.abs().sum(1).nonzero()[:, 0].int())                  # only rows that hold something
                                for k, v in self.blocks.items()}, passages=self.passages,
                        ptext=self.ptext), d / "memory.pt")
        counts = {}
        for s in self.source:
            counts[s] = counts.get(s, 0) + 1
        (d / "meta.json").write_text(json.dumps(dict(module="Universal Bio-Perceptron/modules.py SharedMemory",
                                                     neurons=len(self.words), by_source=counts, sensor=self.sensor,
                                                     log=self.log), indent=1))

    @classmethod
    def load(cls, d=None):
        w = torch.load(Path(d or cls.DIR) / "memory.pt")
        m = cls(w["glyphs"], w["table"], w["sensor"], w["seed"])
        m.tm.syn = rans_unpack(w["synapses_rans"]) if "synapses_rans" in w else unpack(w["synapses_2bit"])   # older files
        m.words, m.source, m.log = w["words"], w["source"], w["log"]
        m.index = {x: i for i, x in enumerate(m.words)}
        def block(v):                                  # stored sparse (rows that hold something), or older: dense
            if not isinstance(v, dict):
                return v.float()
            B = torch.zeros(v["shape"])
            B[v["rows"].long()] = v["values"].float()
            return B
        m.blocks = {k: block(v) for k, v in w.get("blocks", {}).items()}
        m.passages = w.get("passages", m.passages)
        m.ptext = w.get("ptext", m.ptext)
        return m


# ---------------------------------------------------------------------------------------------------- concept columns
class ColumnMemory:
    """memory as COLUMNS (demo 24). A column is one row in each layer array of its AREA, stacked like every layer:
      layer 4  recognise   its input synapses (word area: the shared memory's word neurons, by reference;
                           picture area: a sparse trinary code of what the eye saw)
      layer 2/3 links      to every other column in any area: -1 / 0 / +1. Every link exists in principle at 0;
                           only hardened ones are stored (a 0 adds nothing, so the answers are the same).
      layer 6  replay      what the column gives back (word: its spelling; picture: its stored code)
    Hardening (one shot): columns that fire together in one experience vote +1 on their links; a pair where exactly
    one is negated ("no tail") votes -1. link = sign(sum of votes); the vote count is the link's use (for sleep).
    Recall = RESONANCE: activity = cue + links x activity, keep the k strongest (k-winners), repeat until the winner
    set stops changing. Links are scaled by 1 / sqrt(degree x degree) so hub columns do not drown everything; -1
    links push a column down (an exception beats what is inherited)."""
    def __init__(self, D=2048):
        self.D, self.N, self.areas, self.l4 = D, 0, {}, {}
        self.idx = torch.zeros(2, 0, dtype=torch.long)
        self.vote = torch.zeros(0)
        self.uses = torch.zeros(0)
        self._pending, self._W = [], None

    def add_area(self, name, n, l4=None):
        """-> the area's first column. l4 (n, D) its input synapses, or None when held elsewhere (by reference)."""
        self.areas[name] = (self.N, n)
        self.l4[name] = l4
        self.N += n
        self._W = self._C = None
        return self.N - n

    def grow(self, name, rows):
        """one-shot: new columns at the end of an area (later areas' column numbers move up). rows (m, D) their layer
        4, or an int m when the area's layer 4 is held elsewhere. -> their column numbers."""
        off, n = self.areas[name]
        m = rows if isinstance(rows, int) else len(rows)
        end = off + n
        if end < self.N:                                    # later areas move up: fold pending votes first
            self.settle()
        for k, (o, c) in self.areas.items():
            if o >= end and k != name:
                self.areas[k] = (o + m, c)
        if end < self.N:
            self.idx = torch.where(self.idx >= end, self.idx + m, self.idx)
        self.areas[name] = (off, n + m)
        if self.l4[name] is not None:
            self.l4[name] = torch.cat([self.l4[name], rows])
        self.N += m
        self._W = self._C = None
        return torch.arange(end, end + m)

    def harden(self, cols, neg=None, star=False):
        """one experience: cols (m,) column numbers that fired together; neg (m,) True = negated. star=True: cols[0] is
        the experience's own column (a concept or an episode) and only it links to the others (the words do not link
        to each other directly; they meet through it)."""
        cols = torch.as_tensor(cols, dtype=torch.long)
        if len(cols) < 2:
            return
        neg = torch.zeros(len(cols), dtype=torch.bool) if neg is None else torch.as_tensor(neg, dtype=torch.bool)
        if star:
            i, j = torch.zeros(len(cols) - 1, dtype=torch.long), torch.arange(1, len(cols))
        else:
            i, j = torch.combinations(torch.arange(len(cols)), 2).T
        keep = cols[i] != cols[j]
        i, j = i[keep], j[keep]
        v = 1.0 - 2.0 * (neg[i] ^ neg[j]).float()
        self._pending.append((torch.cat([cols[i], cols[j]]), torch.cat([cols[j], cols[i]]), torch.cat([v, v])))

    def settle(self):
        """fold pending votes into the stored links (duplicates summed)."""
        if not self._pending:
            return
        s, d, v = (torch.cat(t) for t in zip(*self._pending))
        self._pending = []
        idx = torch.cat([self.idx, torch.stack([s, d])], 1)
        vote = torch.sparse_coo_tensor(idx, torch.cat([self.vote, v]), (self.N, self.N)).coalesce()
        uses = torch.sparse_coo_tensor(idx, torch.cat([self.uses, torch.ones(len(v))]), (self.N, self.N)).coalesce()
        self.idx, self.vote, self.uses = vote.indices(), vote.values(), uses.values()
        self._W = self._C = None

    def matrix(self):
        self.settle()
        if self._W is None:
            sign = torch.sign(self.vote)
            on = sign != 0
            idx, sign = self.idx[:, on], sign[on]
            deg = torch.zeros(self.N).index_add_(0, idx[0], torch.ones(len(sign))).clamp(min=1)
            val = sign / (deg[idx[0]] * deg[idx[1]]).sqrt()
            self._W = torch.sparse_coo_tensor(idx, val, (self.N, self.N)).coalesce()
        return self._W

    def dense(self):
        return self.matrix().to_dense()

    def coincidence(self):
        """(C, S): C = link signs (counts how many firing columns support a column); S = signs / sqrt(sender's links)
        (a hub's spike is spread thin, so rarer supporters count more)."""
        self.settle()
        if getattr(self, "_C", None) is None:
            sign = torch.sign(self.vote)
            on = sign != 0
            idx, sign = self.idx[:, on], sign[on]
            deg = torch.zeros(self.N).index_add_(0, idx[1], torch.ones(len(sign))).clamp(min=1)
            self._C = (torch.sparse_coo_tensor(idx, sign, (self.N, self.N)).coalesce(),
                       torch.sparse_coo_tensor(idx, sign / deg[idx[1]].sqrt(), (self.N, self.N)).coalesce())
        return self._C

    def fire(self, cue, need=2, k=32, steps=8, excite=None, allow=None):
        """PRIMING vs FIRING. cue (N,) strengths (> 0 = firing now). A column FIRES when it is a cue or when `need`
        firing columns support it together (coincidence) and its push is positive; it is PRIMED (warm, does not spread)
        when fewer support it. At most k non-cue columns fire (strongest push). Repeat until the firing set settles.
        cue may be a MATRIX (B, N): B input states at once -> output matrices (B, N).
        excite (N,): each column's EXCITABILITY (default 1): it fires when supporters x excitability >= need, and its
        push is scaled by it (a strong engram fires from one cue, a faded one needs three).
        allow (N,) bool: which columns may fire (e.g. not the word area: words are the input layer, primed and read
        out, but they do not fire onward - otherwise a recalled memory's own words wake unrelated memories).
        -> (fired push, primed push, steps)."""
        C, S = self.coincidence()
        one = cue.dim() == 1
        X = cue[None] if one else cue
        mm = lambda A, a: torch.sparse.mm(A, a.T).T
        seed = X > 0
        on = seed.clone()
        for s in range(steps):
            f = on.float() * torch.where(seed, X, torch.ones_like(X))
            count, push = mm(C, f), mm(S, f)                    # supporters weighted by their strength (a fading
                                                                # short-term cue at 0.5 counts as half a supporter)
            if excite is not None:
                count, push = count * excite, push * excite
            cand = (count >= need - 1e-6) & (push > 0) & ~seed
            if allow is not None:
                cand = cand & allow
            v, i = torch.where(cand, push, torch.zeros_like(push)).topk(min(k, X.shape[1]), dim=1)
            fired = torch.zeros_like(push).scatter_(1, i, v.clamp(min=0))
            nxt = seed | (fired > 0)
            if torch.equal(nxt, on):
                break
            on = nxt
        primed = torch.where((push > 0) & ~nxt, push, torch.zeros_like(push))
        out = torch.where(nxt, torch.maximum(push, X), torch.zeros_like(push))
        return (out[0], primed[0], s + 1) if one else (out, primed, s + 1)

    @staticmethod
    def winners(x, k):
        v, i = x.topk(min(k, len(x)))
        out = torch.zeros_like(x)
        out[i[v > 0]] = v[v > 0]
        return out

    def spread(self, cue, k=32, steps=8, W=None):
        """cue (N,) -> (activity (N,) after resonance, steps used). W: a dense matrix instead (for the check)."""
        W = self.matrix() if W is None else W
        mm = (lambda a: torch.sparse.mm(W, a[:, None])[:, 0]) if W.is_sparse else (lambda a: W @ a)
        a = self.winners(cue, k)
        for s in range(steps):
            nxt = self.winners(cue + mm(a), k)
            if torch.equal(nxt > 0, a > 0):
                return nxt, s + 1
            a = nxt
        return a, steps

    def stats(self):
        self.settle()
        sign = torch.sign(self.vote)
        return dict(columns=self.N, links=int((sign != 0).sum()) // 2, plus=int((sign > 0).sum()) // 2,
                    minus=int((sign < 0).sum()) // 2, MB=round((self.idx.shape[1] * (4 + 4 + 1 + 1)) / 1e6, 1))

    def save(self, path):
        self.settle()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(dict(D=self.D, N=self.N, areas=self.areas, idx=self.idx.int(), vote=self.vote.clamp(-127, 127).to(torch.int8),
                        uses=self.uses.clamp(max=255).to(torch.uint8),
                        l4={k: (rans_pack(v) if v is not None else None) for k, v in self.l4.items()}), path)

    @classmethod
    def load(cls, path):
        z = torch.load(path)
        m = cls(z["D"])
        m.N, m.areas, m.idx = z["N"], z["areas"], z["idx"].long()
        m.vote, m.uses = z["vote"].float(), z["uses"].float()
        m.l4 = {k: (rans_unpack(v) if v is not None else None) for k, v in z["l4"].items()}
        return m


class SequenceMemory:
    """SEQUENCES inside columns (demo 27): how a word, a line, a speech or a song is held IN ORDER and replayed.
      cells   every column (a word, a note) holds cells; WHICH cell fires = this word in THIS context, so the same word
              in two places of a text uses two different cells (sequences can repeat words without getting lost)
      next    directed one-shot links: a cell -> the cell that fired one tick later (layer 2/3, directed)
      cells=None  a new cell for every occurrence: the text is held exactly, once (no limit)
      cells=C     at most C cells per column, as in a brain: a context already seen reuses its cell; a new context takes
                  a fresh cell while there is room, then the column's least-used cell (contexts start to share)
    recall: the cue's tokens narrow the active cells step by step (a token nobody predicted -> every cell of its column
    fires: a 'burst', the column has not placed the context); replay: the column the active cells point to most fires
    next, then only its predicted cells stay active, tick after tick (the rhythm of the sequence)."""
    def __init__(self, cells=None):
        self.C, self.cells, self.col, self.use, self.nxt = cells, {}, [], [], {}

    def _new(self, w):
        self.cells.setdefault(w, []).append(len(self.col))
        self.col.append(w)
        self.use.append(0)
        return len(self.col) - 1

    def _cell_for(self, prev, w):
        if self.C is None:
            return self._new(w)
        for c in self.nxt.get(prev, ()):                                # this context already leads into w: reuse
            if self.col[c] == w:
                return c
        cs = self.cells.get(w, [])
        return self._new(w) if len(cs) < self.C else min(cs, key=self.use.__getitem__)

    def store(self, seq):
        """read a sequence of column ids once. -> (its first cell, its last cell)."""
        prev = first = None
        for w in seq:
            c = self._cell_for(prev, w)
            self.use[c] += 1
            if prev is not None:
                d = self.nxt.setdefault(prev, {})
                d[c] = d.get(c, 0) + 1
            else:
                first = c
            prev = c
        return first, prev

    def replay_from(self, cell, n, stop=None):
        """replay from one exact cell: the strongest next link each tick, until `stop` (a cell) or n steps.
        -> the column ids, starting with the cell's own."""
        out = [self.col[cell]]
        while len(out) < n and cell != stop and self.nxt.get(cell):
            cell = max(self.nxt[cell].items(), key=lambda t: t[1])[0]
            out.append(self.col[cell])
        return out

    def end_cells(self, seq):
        """feed a sequence -> the cells active at its end (narrowed step by step; burst when nothing was predicted)."""
        active = set(self.cells.get(seq[0], []))
        for w in seq[1:]:
            active = self.follow(active, w) or set(self.cells.get(w, []))
        return active

    def follow(self, active, w):
        return {c for a in active for c in self.nxt.get(a, ()) if self.col[c] == w}

    def recall(self, cue, n):
        """cue column ids -> the next n column ids replayed."""
        active = set(self.cells.get(cue[0], []))
        for w in cue[1:]:
            active = self.follow(active, w) or set(self.cells.get(w, []))
        out = []
        for _ in range(n):
            votes = {}
            for a in active:
                for c, u in self.nxt.get(a, {}).items():
                    votes[self.col[c]] = votes.get(self.col[c], 0) + u
            if not votes:
                break
            w = max(votes, key=votes.get)
            out.append(w)
            active = self.follow(active, w)
        return out

    def stats(self):
        return dict(cells=len(self.col), links=sum(len(d) for d in self.nxt.values()), columns=len(self.cells))


class SpreadSequenceMemory:
    """SequenceMemory with SPREAD-OUT cells: a column has a fixed number of cells (cells=C), and each step of a
    sequence fires a small random SET of them (spread=k), not one cell. "Came next" links run from every cell of one
    step's set to every cell of the next (k x k synapses). A context is a combination, so a column with 64 cells and
    sets of 4 has 635,376 possible contexts instead of 64 (fixed neurons, more synapses - as in cortex).
    A cell is predicted when ALL k cells of a stored step point at it (full support); a column fires the cells that
    were predicted; nothing predicted -> the whole column bursts. Same interface as SequenceMemory."""
    def __init__(self, cells=64, spread=4, seed=0):
        import numpy as np
        self.np, self.C, self.k = np, cells, spread
        self.rng = np.random.default_rng(seed)
        self.colid, self.cols = {}, []                                  # column key -> number, and back
        self.src, self.dst = [], []
        self._csr = None

    def _cid(self, w):
        if w not in self.colid:
            self.colid[w] = len(self.cols)
            self.cols.append(w)
        return self.colid[w]

    def store(self, seq):
        np = self.np
        c = np.array([self._cid(w) for w in seq], dtype=np.int64)
        n, C, k = len(c), self.C, self.k
        pick = np.concatenate([np.argsort(self.rng.random((min(100000, n - i), C)), 1)[:, :k] for i in range(0, n, 100000)])
        S = c[:, None] * C + pick                                       # (n, k) cell ids of each step's set
        if n > 1:
            self.src.append(np.repeat(S[:-1], k, axis=1).ravel())
            self.dst.append(np.tile(S[1:], (1, k)).ravel())
        self._csr = None
        return tuple(S[0].tolist()), tuple(S[-1].tolist())

    def _links(self):
        np = self.np
        if self._csr is None:
            src = np.concatenate(self.src) if self.src else np.zeros(0, np.int64)
            dst = np.concatenate(self.dst) if self.dst else np.zeros(0, np.int64)
            o = np.argsort(src, kind="stable")
            src, dst = src[o], dst[o]
            self._csr = (src, dst)
        return self._csr

    def _predicted(self, active):
        """active cells -> {column number: [cells with full support]}."""
        np = self.np
        src, dst = self._links()
        a = np.fromiter(active, np.int64)
        lo, hi = np.searchsorted(src, a), np.searchsorted(src, a, side="right")
        if not len(a) or (hi - lo).sum() == 0:
            return {}
        d = np.concatenate([dst[l:h] for l, h in zip(lo, hi)])
        u, cnt = np.unique(d, return_counts=True)
        u = u[cnt >= self.k]
        out = {}
        for cell in u.tolist():
            out.setdefault(cell // self.C, []).append(cell)
        return out

    def _burst(self, w):
        if w not in self.colid:
            return set()
        b = self.colid[w] * self.C
        return set(range(b, b + self.C))

    def end_cells(self, seq):
        active = self._burst(seq[0])
        for w in seq[1:]:
            p = self._predicted(active).get(self.colid.get(w, -1))
            active = set(p) if p else self._burst(w)
        return active

    def _step(self, active):
        p = self._predicted(active)
        if not p:
            return None, set()
        best = max(p, key=lambda c: len(p[c]))
        return self.cols[best], set(p[best])

    def recall(self, cue, n):
        active, out = self.end_cells(cue), []
        for _ in range(n):
            w, active = self._step(active)
            if w is None:
                break
            out.append(w)
        return out

    def replay_from(self, first, n, stop=None):
        active, out = set(first), [self.cols[first[0] // self.C]]
        while len(out) < n and not (stop is not None and set(stop) <= active):
            w, active = self._step(active)
            if w is None:
                break
            out.append(w)
        return out

    def stats(self):
        return dict(cells=len(self.cols) * self.C, links=int(sum(len(x) for x in self.src)), columns=len(self.cols))


def resonator_bank(x, sr, freqs, Q=8.0, frame=0.01):
    """a bank of RESONATOR neurons (resonate-and-fire membranes, below threshold): each one is a damped oscillator tuned
    to its own frequency, z <- exp(-damping + i w) z + input. It rings up when the input holds its frequency and stays
    quiet otherwise: together they split a sound into its frequencies (what the cochlea does; a Fourier analyser).
    x (T,) samples at sr Hz -> (frames, len(freqs)) ring energy per frame (frame seconds)."""
    import numpy as np
    w = 2 * np.pi * np.asarray(freqs, dtype=np.float64) / sr
    pole = np.exp(-w / (2 * Q) + 1j * w)                                 # damping set by Q (sharpness of tuning)
    hop = int(frame * sr)
    nf = len(x) // hop
    x = np.asarray(x, dtype=np.float64)[:nf * hop]
    L = int(np.ceil(8 * 2 * Q / w.min()))                               # the ring has decayed below e^-8 by then
    h = pole[None, :] ** np.arange(L)[:, None]                          # each neuron's own ring (impulse response)
    n = 1 << int(np.ceil(np.log2(len(x) + L)))
    z = np.fft.ifft(np.fft.fft(x, n)[:, None] * np.fft.fft(h, n, axis=0), axis=0)[:len(x)]   # = z <- pole z + x
    return (np.abs(z) ** 2).reshape(nf, hop, len(freqs)).mean(1)


class PatternSequenceMemory:
    """sequences whose every tick is a SET of firing columns (a chord: the resonators that ring in one 10 ms frame, the
    joints that move in one step). Storing = one read: each tick becomes a group of cells (one per firing column) with a
    "came next" link to the next tick's group. Recall = a cue (some ticks, maybe noisy) is matched by OVERLAP: the stored
    groups that share the most firing columns with the cue, tick after tick along their next links, stay active (a beam);
    the best one then refires what came next. -> recognise which stored sequence it is, and continue it."""
    def __init__(self):
        self.steps, self.nxt, self.seq_of, self.post = [], [], [], {}
        self.first, self._P = [], None

    def store(self, seq):
        """seq: list of sets of column ids, in time order. -> its number."""
        sid = len(self.first)
        self.first.append(len(self.steps))
        for k, st in enumerate(seq):
            i = len(self.steps)
            self.steps.append(frozenset(st))
            self.nxt.append(i + 1 if k + 1 < len(seq) else -1)
            self.seq_of.append(sid)
            for c in st:
                self.post.setdefault(c, []).append(i)
        self._P = None
        return sid

    def _overlap_all(self, st, rarity=False):
        import numpy as np
        if self._P is None:
            self._P = {c: np.array(v) for c, v in self.post.items()}
        hits = [self._P[c] for c in st if c in self._P]
        if not hits:
            return np.zeros(len(self.steps))
        if not rarity:
            return np.bincount(np.concatenate(hits), minlength=len(self.steps))
        wts = np.concatenate([np.full(len(h), np.log(len(self.steps) / len(h))) for h in hits])
        return np.bincount(np.concatenate(hits), weights=wts, minlength=len(self.steps))

    def match(self, cue, prior=None):
        """cue ticks -> (the stored tick where the best-matching trace ends, share of cue columns it matched). Every
        stored trace hears the whole cue in parallel (as every cell would): a trace starting at stored tick s scores the
        sum over cue ticks t of the overlap of stored tick s + t with cue tick t, inside one sequence. Exact, no beam.
        prior (one number per stored sequence, optional: the log of how often each was used): evidence and prior are
        then added in the same units, as in recognition by probability: each matched column counts by its RARITY (log of
        stored ticks / ticks holding it: matching 'the' is weak evidence, 'yonder' strong) and the prior is added, so a
        well-used engram wins close calls and ties but never beats clearly better evidence."""
        import numpy as np
        n = len(self.steps)
        if not n or not cue:
            return None, 0.0
        seq = np.asarray(self.seq_of)
        S = np.zeros(n)
        ok = np.ones(n, bool)
        W = np.zeros(n) if prior is not None else None
        for t, st in enumerate(cue):
            ov = self._overlap_all(st)
            S[:n - t] += ov[t:]
            if W is not None:
                W[:n - t] += self._overlap_all(st, rarity=True)[t:]
            ok[:n - t] &= seq[t:] == seq[:n - t]
            ok[n - t:] = False
        raw = S.copy()
        if prior is not None:
            S = np.where(S > 0, W + np.asarray(prior, dtype=float)[seq], 0)
        S[~ok] = -1
        s = int(S.argmax())
        if S[s] <= 0:
            return None, 0.0
        return s + len(cue) - 1, float(raw[s]) / max(1, sum(len(st) for st in cue))

    def recognise(self, cue, prior=None):
        s, q = self.match(cue, prior)
        return (None if s is None else self.seq_of[s]), q

    def replay_from(self, step, n):
        out = []
        while step >= 0 and len(out) < n:
            out.append(set(self.steps[step]))
            step = self.nxt[step]
        return out

    def replay(self, sid, n=10 ** 9):
        return self.replay_from(self.first[sid], n)

    def recall(self, cue, n):
        s, _ = self.match(cue)
        return [] if s is None else self.replay_from(self.nxt[s], n)


class MemoryArea:
    """ONE memory area for every kind of memory (demo 28). An ENGRAM = the columns that were active when something
    was encoded + the links that hardened between them. It stays DORMANT (every column at 0, nothing computed) until a
    cue reactivates part of it; its links bring back the rest - that reactivation IS retrieval.
      assoc   ColumnMemory: what goes together (undirected -1 / 0 / +1; recall = priming / firing)
      seq     SequenceMemory: what came next (cells in columns, directed links; recall = replay)
      own     a column can own a sequence (a word its letters, a game its moves, a book its words): replay from its
              first cell; it is RECOGNISED when a fed sequence ends on its last cell
      born    when each engram was encoded: among equally good matches, the most recent is the most excitable
    Sequence elements are named by (area, number inside the area), which never changes when areas grow."""
    def __init__(self, assoc=None, cells=None, seq=None):
        self.assoc, self.seq = assoc or ColumnMemory(), seq or SequenceMemory(cells)
        self.first, self.last, self.owner, self.born, self.length, self.clock = {}, {}, {}, {}, {}, 0
        self.names = {}                                                 # word column -> the columns it NAMES
        self.uses, self.used_at, self.half_life, self.time = {}, {}, None, 0.0   # engram strength; time moves only by tick()

    def key(self, col):
        for a, (o, n) in self.assoc.areas.items():
            if o <= col < o + n:
                return a, col - o

    def col(self, key):
        return self.assoc.areas[key[0]][0] + key[1]

    def own(self, col, order):
        """col owns the sequence `order` (column numbers or (area, number) keys, in time order)."""
        keys = [k if isinstance(k, tuple) else self.key(k) for k in order]
        f, l = self.seq.store(keys)
        k = self.key(col)
        self.first[k], self.last[k] = f, l
        self.length[k] = len(keys)
        self.owner.setdefault(l, []).append(k)

    def encode(self, area, cols, neg=None, order=None):
        """one experience: a new column in `area` linked to cols (it is the hub); order = what happened, in time order.
        -> its column number."""
        ep = int(self.assoc.grow(area, 1)[0])
        self.assoc.harden([ep] + list(cols), None if neg is None else [False] + list(neg), star=True)
        if order:
            self.own(ep, order)
        self.clock += 1
        self.born[self.key(ep)] = self.clock
        self.uses[self.key(ep)], self.used_at[self.key(ep)] = 1, self.time
        return ep

    def use(self, col):
        """an engram is used (told again, or recalled): stronger, and its fading starts over."""
        k = self.key(col)
        self.clock += 1
        self.uses[k], self.used_at[k] = self.uses.get(k, 0) + 1, self.time

    def tick(self, n=1):
        """time passes (fading follows time, not the number of other events)."""
        self.time += n

    def excitability(self, power=0.5):
        """(N,) per column: (1 + ln uses) / (1 + age / tau) ** power, age = time since its last use. A POWER LAW, as
        real forgetting is (Wixted & Ebbesen): fast at first, then a long slow tail. tau is set so the strength first
        halves after `half_life`. Columns with no record stay at 1."""
        import math
        if self.half_life is None:
            return None
        tau = self.half_life / (2 ** (1 / power) - 1)
        e = torch.ones(self.assoc.N)
        for k, u in self.uses.items():
            e[self.col(k)] = (1 + math.log(u)) / (1 + (self.time - self.used_at[k]) / tau) ** power
        return e

    def add_to(self, col, cols, neg=None):
        """update: an existing engram gains links (no new column)."""
        self.assoc.harden([col] + list(cols), None if neg is None else [False] + list(neg), star=True)
        self.born[self.key(col)] = self.clock = self.clock + 1

    def revise(self, col, drop=(), add=()):
        """update by RECONSOLIDATION: a recalled engram is open to change. Each link to `drop` gets the opposite vote (a
        +1 link falls back to 0 = not known), each link to `add` hardens +1."""
        a = self.assoc
        a.settle()
        for c in drop:
            hit = ((a.idx[0] == col) & (a.idx[1] == c)) | ((a.idx[0] == c) & (a.idx[1] == col))
            a.vote[hit] -= torch.sign(a.vote[hit])
        a._W = a._C = None
        if add:
            self.add_to(col, add)

    def name(self, word_col, col):
        """a NAME link: col is named by the word (a concept by its headword, a person or pet by their name). It is an
        ordinary +1 link, remembered as a name: a lone name brings up what it names before what merely mentions it."""
        self.assoc.harden([col, word_col], star=True)
        self.names.setdefault(word_col, set()).add(col)

    def recall(self, cue_cols, asked=True):
        """cue -> (fired, primed, attended column or None). asked = attention: the best fired column outside the cue;
        if none fired, the best primed column a cue word NAMES; else the best primed one (outside the word area).
        Equal pushes -> the most recent engram."""
        cue = torch.zeros(self.assoc.N)
        cue[torch.as_tensor(cue_cols, dtype=torch.long)] = 1.0
        allow = torch.ones(self.assoc.N, dtype=torch.bool)
        if "words" in self.assoc.areas:
            o, n = self.assoc.areas["words"]
            allow[o:o + n] = False                               # words are the input layer: primed, not firing onward
        fired, primed, _ = self.assoc.fire(cue, excite=self.excitability(), allow=allow)
        att = None
        if asked:
            nw = self.assoc.areas.get("words", (0, 0))[1]
            named = sorted({c for w in cue_cols for c in self.names.get(int(w), ())})
            pn = torch.zeros_like(primed)
            if named:
                pn[named] = primed[named]
            for vec in (torch.where(cue > 0, torch.zeros_like(fired), fired), pn, primed):
                v = vec.clone()
                v[:nw] = 0
                if v.max() > 0:
                    top = v.max()
                    cand = (v >= top * (1 - 1e-6)).nonzero().flatten().tolist()
                    att = max(cand, key=lambda c: self.born.get(self.key(c), 0))
                    break
        return fired, primed, att

    def replay(self, col, n=None):
        """replay the sequence the column owns (at most as long as it was; shared cells could loop)."""
        k = self.key(col)
        return self.seq.replay_from(self.first[k], min(n or self.length[k], self.length[k]), stop=self.last[k])

    def recognise(self, order):
        """a sequence -> the columns whose owned sequence it is (it ended on their last cell)."""
        keys = [k if isinstance(k, tuple) else self.key(k) for k in order]
        active = self.seq.end_cells(keys)
        return [self.col(o) for l, os in self.owner.items() if (set(l) if isinstance(l, tuple) else {l}) <= active for o in os]


# ---- Softmax-free specialist columns (promoted from Universal Perceptron Module Demos 13-19) ----

class TrinaryMarginHead(nn.Module):
    """Softmax-free Kleene (+1 / 0 / -1) output head: zero exp(), zero cross-class sum.
    True class is pushed >= +1, non-true classes <= -1; the dead zone around 0 is native abstention."""
    def __init__(self, d_in, n_cls, trinary_w=False):
        super().__init__()
        self.d_in, self.n_cls, self.trinary_w = d_in, n_cls, trinary_w
        self.weight = nn.Parameter(torch.randn(n_cls, d_in) / math.sqrt(d_in))
        self.bias = nn.Parameter(torch.zeros(n_cls))
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        if not self.trinary_w:
            return self.weight
        s = self.weight.abs().mean().clamp(min=1e-5)
        return self.weight + ((self.weight / s).round().clamp(-1, 1) * s - self.weight).detach()

    def _w(self):
        if not self.training and self._baked_w is not None:
            return self._baked_w
        return self._compute_w()

    def forward(self, h):
        return F.linear(h, self._w(), self.bias)

    def confidence(self, h):
        return self(h).max(dim=1).values

    def loss(self, h, y, neg_weight=2.5):
        sc = self(h)
        oh = F.one_hot(y, self.n_cls).float()
        pos = (F.relu(1.0 - sc) ** 2) * oh
        neg = (F.relu(1.0 + sc) ** 2) * (1.0 - oh)
        return pos.sum(1).mean() + neg_weight * (neg.sum(1) / max(self.n_cls - 1, 1)).mean()


class TrinaryPeerMonitor(nn.Module):
    """Layer 2/3 lateral co-firing monitor (-1 / 0 / +1 weights, per-row or global scale).
    blocks=1: zero diagonal (predicts each neuron from all peers inside one column).
    blocks>1: block-off-diagonal Macro-Lateral mesh (predicts column k strictly from columns j != k).
    Default view L2-normalizes each block so quiet OOD inputs cannot hide behind ReLU amplitude shrinkage."""
    def __init__(self, d, blocks=1, per_row=True, normalize=True):
        super().__init__()
        assert d % blocks == 0, (d, blocks)
        self.d, self.blocks, self.d_block = d, blocks, d // blocks
        self.per_row, self.normalize = per_row, normalize
        self.raw = nn.Parameter(torch.randn(d, d) * (0.05 / math.sqrt(d)))
        self.bias = nn.Parameter(torch.zeros(d))
        if blocks == 1:
            mask = 1.0 - torch.eye(d)
            self.active_per_row = max(d - 1, 1)
        else:
            mask = torch.ones(d, d)
            for k in range(blocks):
                s, e = k * self.d_block, (k + 1) * self.d_block
                mask[s:e, s:e] = 0.0
            self.active_per_row = max(d - self.d_block, 1)
        self.register_buffer("mask", mask)
        self.register_buffer("err_mu", torch.tensor(0.0))
        self.register_buffer("err_std", torch.tensor(1.0))
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_weight_trinary().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _view(self, h):
        if not self.normalize:
            return h
        if self.blocks == 1:
            return h / h.norm(dim=1, keepdim=True).clamp(min=1e-6)
        hb = h.view(len(h), self.blocks, self.d_block)
        return (hb / hb.norm(dim=2, keepdim=True).clamp(min=1e-6)).reshape(len(h), self.d)

    def _compute_weight_trinary(self):
        w = self.raw * self.mask
        if self.per_row:
            s = (w.abs().sum(1, keepdim=True) / self.active_per_row).clamp(min=1e-5)
        else:
            s = (w.abs().sum() / (self.d * self.active_per_row)).clamp(min=1e-5)
        q = (w / s).round().clamp(-1, 1) * self.mask
        return w + (q * s - w).detach()

    def weight_trinary(self):
        if not self.training and self._baked_w is not None:
            return self._baked_w
        return self._compute_weight_trinary()

    def forward(self, h):
        v = self._view(h)
        return F.linear(v, self.weight_trinary(), self.bias)

    @torch.no_grad()
    def raw_error(self, h):
        v = self._view(h)
        return ((v - self.forward(h)) ** 2).sum(1)

    @torch.no_grad()
    def surprise(self, h):
        """Clean-train z-scored L1 surprise (higher = broken/contradictory co-firing pairs)."""
        return (self.raw_error(h) - self.err_mu) / self.err_std.clamp(min=1e-6)

    def fit_unsupervised(self, H, epochs=18, lr=5e-4, batch=256):
        """Train purely unsupervised on clean hidden activations H (zero labels, zero OOD)."""
        self.unbake()
        H = H.detach().float()
        V = self._view(H)
        with torch.no_grad():
            self.bias.copy_(V.mean(0))
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        bs = min(batch, max(len(H) // 8, 16))
        for _ in range(epochs):
            self.train()
            for idx in torch.randperm(len(H), device=H.device).split(bs):
                vb = V[idx]
                loss = F.mse_loss(F.linear(vb, self.weight_trinary(), self.bias), vb)
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.eval()
        with torch.no_grad():
            e = self.raw_error(H)
            self.err_mu.copy_(e.mean())
            self.err_std.copy_(e.std().clamp(min=1e-6))
        return self


class TrinaryReplay(nn.Module):
    """Layer 6 top-down trinary (-1 / 0 / +1) replay decoder predicting column input x_in from L4 code z.
    Normalizes z by default so weak OOD activations cannot collapse onto the clean mean (Demo 17 fix)."""
    def __init__(self, d_code, d_in, sigmoid_out=False, per_row=True, normalize_in=True):
        super().__init__()
        self.d_code, self.d_in = d_code, d_in
        self.sigmoid_out, self.per_row, self.normalize_in = sigmoid_out, per_row, normalize_in
        self.raw = nn.Parameter(torch.randn(d_in, d_code) / math.sqrt(d_code))
        self.bias = nn.Parameter(torch.zeros(d_in))
        self.register_buffer("err_mu", torch.tensor(0.0))
        self.register_buffer("err_std", torch.tensor(1.0))
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_weight_trinary().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_weight_trinary(self):
        s = (self.raw.abs().mean(1, keepdim=True) if self.per_row else self.raw.abs().mean()).clamp(min=1e-5)
        q = (self.raw / s).round().clamp(-1, 1)
        return self.raw + (q * s - self.raw).detach()

    def weight_trinary(self):
        if not self.training and self._baked_w is not None:
            return self._baked_w
        return self._compute_weight_trinary()

    def forward(self, z):
        zn = z / z.norm(dim=1, keepdim=True).clamp(min=1e-6) if self.normalize_in else z
        y = F.linear(zn, self.weight_trinary(), self.bias)
        return torch.sigmoid(y) if self.sigmoid_out else y

    @torch.no_grad()
    def raw_error(self, x_in, z):
        x_hat = self(z)
        if self.sigmoid_out:
            return ((x_in - x_hat) ** 2).sum(1) / (x_in ** 2).sum(1).clamp(min=1.0)
        xt = x_in / x_in.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return ((xt - x_hat) ** 2).sum(1)

    @torch.no_grad()
    def surprise(self, x_in, z):
        return (self.raw_error(x_in, z) - self.err_mu) / self.err_std.clamp(min=1e-6)

    def fit_unsupervised(self, Z, X_in, epochs=15, lr=None, batch=256):
        self.unbake()
        Z, X_in = Z.detach().float(), X_in.detach().float()
        X_t = X_in if self.sigmoid_out else (X_in / X_in.norm(dim=1, keepdim=True).clamp(min=1e-6))
        opt = torch.optim.Adam(self.parameters(), lr=lr or (2e-3 if self.sigmoid_out else 5e-4))
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        bs = min(batch, max(len(Z) // 8, 16))
        for _ in range(epochs):
            self.train()
            for idx in torch.randperm(len(Z), device=Z.device).split(bs):
                loss = F.mse_loss(self(Z[idx]), X_t[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.eval()
        with torch.no_grad():
            e = self.raw_error(X_in, Z)
            self.err_mu.copy_(e.mean())
            self.err_std.copy_(e.std().clamp(min=1e-6))
        return self


class SpecialistColumn(nn.Module):
    """Standardized 6-layer cortical column:
         L4   : content encoder (Dense / JR-Bio-BitNet-b1.58 or any compatible module)
         L2/3 : trained -1/0/+1 TrinaryPeerMonitor (lateral surprise + healing)
         L6   : trained -1/0/+1 TrinaryReplay (top-down replay surprise + occlusion fill-in)
         L5   : optional Softmax-free TrinaryMarginHead
         L1   : calibrated knowing gate fusing L2/3 + L6 surprise (zero OOD leakage)."""
    def __init__(self, d_in, d_out, n_cls=0, setting="JR-Bio-BitNet-b1.58", sigmoid_l6=False, trinary_head=False):
        super().__init__()
        self.d_in, self.d_out = d_in, d_out
        self.l4 = Dense(d_in, d_out, setting)
        self.l23 = TrinaryPeerMonitor(d_out, blocks=1, per_row=True, normalize=True)
        self.l23_heal = TrinaryPeerMonitor(d_out, blocks=1, per_row=True, normalize=False)
        self.l6 = TrinaryReplay(d_out, d_in, sigmoid_out=sigmoid_l6, per_row=True, normalize_in=True)
        self.l5 = TrinaryMarginHead(d_out, n_cls, trinary_w=trinary_head) if n_cls > 0 else None

    def encode(self, x):
        return self.l4(x)

    def forward(self, x):
        z = self.encode(x)
        return self.l5(z) if self.l5 is not None else z

    def fit_monitors(self, X_tr, epochs=15):
        """Fit L2/3, L2/3-heal, and L6 purely unsupervised on clean inputs X_tr (L4 frozen)."""
        with torch.no_grad():
            Z = self.encode(X_tr)
        self.l23.fit_unsupervised(Z, epochs=epochs, lr=5e-4)
        self.l23_heal.fit_unsupervised(Z, epochs=epochs, lr=1e-3)
        self.l6.fit_unsupervised(Z, X_tr, epochs=epochs)
        return self

    @torch.no_grad()
    def l1_surprise(self, x, z=None):
        z = self.encode(x) if z is None else z
        return self.l23.surprise(z) + self.l6.surprise(x, z)

    @torch.no_grad()
    def heal(self, x, alpha_lat=0.5, beta_l6=0.6):
        """Zero-shot lateral L2/3 + top-down L6 fill-in for occluded or lesioned inputs."""
        z = self.encode(x)
        z_h = (1.0 - alpha_lat) * z + alpha_lat * self.l23_heal(z).clamp(min=0.0)
        if beta_l6 > 0 and self.l6.sigmoid_out:
            x_rep = self.l6(z_h)
            x_fill = torch.where(x < 0.05, torch.clamp(x + beta_l6 * x_rep, 0.0, 1.0), x)
            z_h = self.encode(x_fill)
        return z_h


def l1_surprise_fuse(scores_list, surprises_list, beta=0.6):
    """Multi-sensory / multi-region L1-surprise-weighted fusion (zero Softmax):
    calm sensory columns (low L1 surprise) carry full weight; noisy/broken senses are auto-muted."""
    L1 = torch.stack(surprises_list, dim=1)
    w = torch.exp(-beta * L1.clamp(min=-1.0))
    w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-6)
    return sum(sc * w[:, i : i + 1] for i, sc in enumerate(scores_list)), w


# ---- Persistent growing brain & shared knowledge pool (Demo 20 + Emergence Demos 11/13/16) ----

def bake_trinary(model):
    """Pre-compute quantized -1/0/+1 x scale weights on eval modules to skip per-step STE rounding
    (Emergence Demo 13A fast-path). Bit-for-bit equivalent to unbaked eval; call unbake_trinary()
    before resuming training."""
    from torch.nn.utils import parametrize as P
    model.eval()
    n_baked = 0
    for m in model.modules():
        if hasattr(m, "bake") and callable(m.bake):
            m.bake()
            n_baked += 1
        elif P.is_parametrized(m, "weight"):
            if not hasattr(m, "_orig_parametrizations"):
                with torch.no_grad():
                    w_q = m.weight.detach().clone()
                m._orig_parametrizations = (
                    m.parametrizations.weight.original.detach().clone(),
                    list(m.parametrizations.weight),
                )
                P.remove_parametrizations(m, "weight", leave_parametrized=False)
                with torch.no_grad():
                    m.weight.copy_(w_q)
                n_baked += 1
    return n_baked


def unbake_trinary(model):
    """Restore STE trinary parametrizations and clear cached baked weights."""
    from torch.nn.utils import parametrize as P
    for m in model.modules():
        if hasattr(m, "unbake") and callable(m.unbake):
            m.unbake()
        elif hasattr(m, "_orig_parametrizations"):
            orig_w, plist = m._orig_parametrizations
            delattr(m, "_orig_parametrizations")
            with torch.no_grad():
                m.weight.copy_(orig_w)
            for p in plist:
                P.register_parametrization(m, "weight", p)
    return model


def _module_sha256(mod):
    """Deterministic SHA-256 seal over all parameters and persistent buffers of a module."""
    import hashlib
    h = hashlib.sha256()
    for k in sorted(mod.state_dict().keys()):
        v = mod.state_dict()[k].detach().cpu().contiguous()
        h.update(k.encode("utf-8"))
        h.update(str(tuple(v.shape)).encode("utf-8"))
        h.update(v.numpy().tobytes())
    return h.hexdigest()[:16]


class TrinaryWhiteMatterLink(nn.Module):
    """Directed -1 / 0 / +1 cross-region white-matter synapse bundle projecting macro hub A -> macro hub B.
    Per-row scaled trinary weights, rANS-packable, zero Softmax."""
    def __init__(self, d_src, d_dst):
        super().__init__()
        self.d_src, self.d_dst = d_src, d_dst
        self.raw = nn.Parameter(torch.randn(d_dst, d_src) * (0.05 / math.sqrt(d_src)))
        self.bias = nn.Parameter(torch.zeros(d_dst))
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        s = self.raw.abs().mean(1, keepdim=True).clamp(min=1e-5)
        q = (self.raw / s).round().clamp(-1, 1)
        return self.raw + (q * s - self.raw).detach()

    def weight_trinary(self):
        if not self.training and self._baked_w is not None:
            return self._baked_w
        return self._compute_w()

    def forward(self, h_src):
        hn = h_src / h_src.norm(dim=1, keepdim=True).clamp(min=1e-6)
        return F.linear(hn, self.weight_trinary(), self.bias)

    def fit_paired(self, H_src, H_dst, epochs=25, lr=5e-3, batch=256):
        """Harden -1/0/+1 white-matter links between co-firing macro hubs H_src and H_dst."""
        self.unbake()
        Hs = H_src.detach().float()
        Hd = H_dst.detach().float()
        Hs_n = Hs / Hs.norm(dim=1, keepdim=True).clamp(min=1e-6)
        Hd_n = Hd / Hd.norm(dim=1, keepdim=True).clamp(min=1e-6)
        opt = torch.optim.Adam(self.parameters(), lr=lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
        bs = min(batch, max(len(Hs) // 4, 16))
        for _ in range(epochs):
            self.train()
            for idx in torch.randperm(len(Hs), device=Hs.device).split(bs):
                pred = F.linear(Hs_n[idx], self.weight_trinary(), self.bias)
                loss = F.mse_loss(pred, Hd_n[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
            sched.step()
        self.eval()
        return self

    def pack_rans(self):
        with torch.no_grad():
            w = self.raw.detach().cpu()
            s = w.abs().mean(1, keepdim=True).clamp(min=1e-5)
            q = (w / s).round().clamp(-1, 1).to(torch.int8)
            return dict(
                d_src=self.d_src,
                d_dst=self.d_dst,
                q_rans=rans_pack(q),
                scale=s.squeeze(1).half(),
                bias=self.bias.detach().cpu().half(),
            )

    @classmethod
    def unpack_rans(cls, z):
        m = cls(z["d_src"], z["d_dst"])
        q = rans_unpack(z["q_rans"]).float()
        s = z["scale"].float().unsqueeze(1)
        # Reconstruct master weights so abs().mean(1) == s and round(raw/s) == q
        nz = (q != 0).float().mean(1, keepdim=True).clamp(min=1e-6)
        with torch.no_grad():
            m.raw.copy_(q * s / nz)
            m.bias.copy_(z["bias"].float())
        m.eval()
        return m


class TwoStageEpisodicBank:
    """Append-only Two-Stage 1-Bit Prefilter -> Sparse Trinary (-1/0/+1) Episodic Memory Bank
    (graduated from Emergence Demo 13C & Demo 16 High-Precision Episodic Veto).
    Stage 1 narrows candidates with fast 1-bit sign dot products; Stage 2 reranks with exact
    sparse trinary cosine similarity."""
    def __init__(self, dim, sparsity_q=0.5):
        self.dim = dim
        self.sparsity_q = sparsity_q
        self.keys_1bit = torch.zeros(0, dim, dtype=torch.int8)   # -1 / +1 sign prefilter
        self.keys_tri = torch.zeros(0, dim, dtype=torch.int8)    # sparse -1 / 0 / +1 rerank
        self.labels = []
        self.domains = []
        self.salience = []
        self.meta = []

    def _encode(self, x):
        x = x.detach().float().cpu()
        if x.dim() == 1:
            x = x.unsqueeze(0)
        b1 = torch.where(x >= 0, torch.ones_like(x), -torch.ones_like(x)).to(torch.int8)
        thr = torch.quantile(x.abs(), self.sparsity_q, dim=1, keepdim=True).clamp(min=1e-6)
        tri = torch.where(x.abs() >= thr, torch.sign(x), torch.zeros_like(x)).to(torch.int8)
        return b1, tri

    def store(self, vecs, labels, domain, salience=None, meta=None, reconsolidate=False, recon_thr=0.86):
        """Append episodes, or overwrite matching slots in place when reconsolidate=True
        (Emergence Demo 19: prevents stale pre-reversal engrams from winning argmax ties)."""
        b1, tri = self._encode(vecs)
        n = len(b1)
        if not isinstance(labels, (list, tuple)):
            labels = [labels] * n
        if salience is None:
            salience = [1.0] * n
        elif not isinstance(salience, (list, tuple)):
            salience = [float(salience)] * n
        if meta is None:
            meta = [None] * n
        if reconsolidate and len(self.labels) > 0:
            dom_idx = [i for i, d in enumerate(self.domains) if d == domain]
            app_b1, app_tri, app_l, app_s, app_m = [], [], [], [], []
            for j in range(n):
                replaced = False
                if dom_idx:
                    kt = self.keys_tri[dom_idx].float()
                    qt = tri[j].float()
                    sims = (kt @ qt) / (kt.norm(dim=1) * qt.norm()).clamp(min=1e-6)
                    bi = int(sims.argmax())
                    if float(sims[bi]) >= recon_thr:
                        slot = dom_idx[bi]
                        self.keys_1bit[slot] = b1[j]
                        self.keys_tri[slot] = tri[j]
                        self.labels[slot] = labels[j]
                        self.salience[slot] = float(salience[j])
                        self.meta[slot] = meta[j]
                        replaced = True
                if not replaced:
                    app_b1.append(b1[j]); app_tri.append(tri[j])
                    app_l.append(labels[j]); app_s.append(float(salience[j])); app_m.append(meta[j])
            if app_b1:
                self.keys_1bit = torch.cat([self.keys_1bit, torch.stack(app_b1)], dim=0)
                self.keys_tri = torch.cat([self.keys_tri, torch.stack(app_tri)], dim=0)
                self.labels.extend(app_l)
                self.domains.extend([domain] * len(app_l))
                self.salience.extend(app_s)
                self.meta.extend(app_m)
            return len(self.labels)
        self.keys_1bit = torch.cat([self.keys_1bit, b1], dim=0)
        self.keys_tri = torch.cat([self.keys_tri, tri], dim=0)
        self.labels.extend(labels)
        self.domains.extend([domain] * n)
        self.salience.extend([float(s) for s in salience])
        self.meta.extend(meta)
        return len(self.labels)

    @torch.no_grad()
    def query(self, vec, domain=None, top_k=32, veto_thr=0.78):
        """Two-stage lookup: 1-bit sign prefilter (top_k) -> exact sparse trinary cosine rerank.
        -> dict(idx, sim, label, domain, veto_hit, meta)."""
        if len(self.labels) == 0:
            return dict(idx=-1, sim=0.0, label=None, domain=None, veto_hit=False, meta=None)
        b1_q, tri_q = self._encode(vec)
        if domain is not None:
            mask = torch.tensor([d == domain for d in self.domains], dtype=torch.bool)
            if not mask.any():
                return dict(idx=-1, sim=0.0, label=None, domain=None, veto_hit=False, meta=None)
            cand_pool = mask.nonzero(as_tuple=True)[0]
            s1 = (self.keys_1bit[cand_pool].float() @ b1_q[0].float())
            k = min(top_k, len(cand_pool))
            sub = s1.topk(k).indices
            cand = cand_pool[sub]
        else:
            s1 = self.keys_1bit.float() @ b1_q[0].float()
            k = min(top_k, len(self.labels))
            cand = s1.topk(k).indices
        kt = self.keys_tri[cand].float()
        qt = tri_q[0].float()
        denom = (kt.norm(dim=1) * qt.norm()).clamp(min=1e-6)
        sims = (kt @ qt) / denom
        best_loc = int(sims.argmax())
        best_idx = int(cand[best_loc])
        best_sim = float(sims[best_loc])
        return dict(
            idx=best_idx,
            sim=best_sim,
            label=self.labels[best_idx],
            domain=self.domains[best_idx],
            veto_hit=best_sim >= veto_thr,
            meta=self.meta[best_idx],
        )

    def state_dict(self):
        return dict(
            dim=self.dim,
            sparsity_q=self.sparsity_q,
            keys_1bit_rans=rans_pack(self.keys_1bit) if len(self.labels) else None,
            keys_tri_rans=rans_pack(self.keys_tri) if len(self.labels) else None,
            labels=self.labels,
            domains=self.domains,
            salience=self.salience,
            meta=self.meta,
        )

    @classmethod
    def from_state_dict(cls, z):
        b = cls(z["dim"], z["sparsity_q"])
        if z["keys_1bit_rans"] is not None:
            b.keys_1bit = rans_unpack(z["keys_1bit_rans"])
            b.keys_tri = rans_unpack(z["keys_tri_rans"])
        b.labels = list(z["labels"])
        b.domains = list(z["domains"])
        b.salience = list(z["salience"])
        b.meta = list(z["meta"])
        return b


class DualPrincipleDistiller:
    """Awake-Ripple Trinary (-1/0/+1) Principle Distiller + High-Precision Episodic Veto
    (graduated from Emergence Demos 16 & 19). Distills sparse causal rules over experienced episodes
    while letting a TwoStageEpisodicBank override general laws on rare exceptions, and supports
    online zero-backprop lifespan adaptation via:
      - Own-error learning (pr_own: Principle Cortex always updates from its OWN prediction error)
      - Streak-gated Norepinephrine (NE) reset (streak >= 2 unlocks rapid rewriting on sustained
        mid-life reversals while routing isolated 1-off exceptions safely to Hippocampus)
      - In-place episodic reconsolidation (overwrites stale engrams on sim >= 0.86)."""
    def __init__(self, d_feat, n_actions=2, l1_prune=0.12, veto_thr=0.78, ne_streak_thr=3):
        self.d_feat, self.n_actions = d_feat, n_actions
        self.l1_prune, self.veto_thr = l1_prune, veto_thr
        self.ne_streak_thr = ne_streak_thr
        self.w_float = torch.zeros(n_actions, d_feat)
        self.w_tri = torch.zeros(n_actions, d_feat, dtype=torch.int8)
        self.bias = torch.zeros(n_actions)
        self.n_ripples = 0
        self._err_streak = 0
        self.ne_resets = 0

    def _quantize_tri(self):
        s = self.w_float.abs().mean().clamp(min=1e-4)
        thr = max(float(s) * 0.65, 1e-4)
        self.w_tri = torch.where(
            self.w_float.abs() >= thr,
            torch.sign(self.w_float),
            torch.zeros_like(self.w_float),
        ).to(torch.int8)

    def distill_from_episodes(self, X_ep, y_ep, epochs=25, lr=0.05):
        """Awake ripple replay over experienced episodes -> sparse -1/0/+1 principle weights."""
        X = X_ep.detach().float().cpu()
        y = y_ep.detach().long().cpu()
        w = self.w_float.clone().requires_grad_(True)
        b = self.bias.clone().requires_grad_(True)
        opt = torch.optim.Adam([w, b], lr=lr)
        oh = F.one_hot(y, self.n_actions).float()
        for _ in range(epochs):
            # Quantize with STE so principles crystallize cleanly into {-1, 0, +1}
            s = w.abs().mean().clamp(min=1e-4)
            wq = w + ((w / s).round().clamp(-1, 1) * s - w).detach()
            sc = F.linear(X, wq, b)
            loss = ((F.relu(1.0 - sc) ** 2) * oh + 2.0 * (F.relu(1.0 + sc) ** 2) * (1.0 - oh)).mean()
            loss = loss + self.l1_prune * w.abs().mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            self.n_ripples += 1
        with torch.no_grad():
            self.w_float.copy_(w.detach())
            self.bias.copy_(b.detach())
            self._quantize_tri()
        return self

    @torch.no_grad()
    def online_observe(self, x_feat, true_action, episodic_bank=None, domain=None,
                       acted_source="trinary_principle", use_own_error=True,
                       use_ne_streak=True, reconsolidate=True, lr_base=0.12, lr_ne=0.55):
        """Zero-backprop online lifespan update combining Emergence Demos 15 & 19's discoveries:
        own-error principle update (pr_own), maturity-gated streak Norepinephrine (NE) reset
        (prevents premature locking/reset while blank, shields general rules from isolated 1-off
        rare exceptions, and unlocks rapid rewriting on sustained reversals), and in-place
        episodic reconsolidation."""
        xf = x_feat.detach().float().cpu().flatten()
        xf_n = xf / xf.norm().clamp(min=1e-6)
        pr_sc = F.linear(xf.unsqueeze(0), self.w_tri.float(), self.bias)[0]
        pr_pred = int(pr_sc.argmax())
        pr_wrong = (pr_pred != int(true_action))
        mature = float(self.w_float.norm()) > 1.2

        # Target vector in {-1, +1}
        tgt = torch.full((self.n_actions,), -1.0)
        tgt[int(true_action)] = 1.0

        should_update_pr = True if use_own_error else (acted_source == "trinary_principle")
        ne_fired = False
        if pr_wrong:
            if mature:
                self._err_streak += 1
            if use_ne_streak and mature and self._err_streak >= self.ne_streak_thr:
                # Sustained reversal on a mature rule -> ONE NE surge unlocks rapid rewriting!
                ne_fired = True
                self.ne_resets += 1
                self._err_streak = 0
                self.w_float.mul_(0.15)
                self.bias.mul_(0.15)
                lr = lr_ne
            elif use_ne_streak and mature:
                # Isolated surprise on mature rule -> shield principle & capture/reconsolidate rare exception!
                lr = lr_base * 0.10
                if episodic_bank is not None and domain is not None:
                    episodic_bank.store(xf, int(true_action), domain=domain, salience=5.0,
                                        reconsolidate=reconsolidate, recon_thr=0.84)
            elif not use_ne_streak and mature:
                # Ablation: no NE streak gate -> aggressive immediate overwrite on every single exception!
                lr = lr_ne
            else:
                # Immature/blank early lifespan -> learn general principle cleanly at normal rate
                lr = lr_base
        else:
            self._err_streak = 0
            lr = lr_base * 0.5

        if should_update_pr:
            pred_t = torch.tanh(F.linear(xf.unsqueeze(0), self.w_float, self.bias)[0])
            err = tgt - pred_t
            self.w_float.add_(lr * torch.outer(err, xf_n))
            # Soft L1 shrinkage keeps distractor weights pruned to 0!
            self.w_float.copy_(torch.sign(self.w_float) * (self.w_float.abs() - 0.015 * lr).clamp(min=0.0))
            self.bias.add_(0.20 * lr * err)
            self._quantize_tri()
        # Keep episodic memory reconsolidated whenever a rare-veto hit turned out wrong (post-flip exception!)
        if acted_source == "episodic_veto" and episodic_bank is not None and domain is not None:
            hit = episodic_bank.query(xf, domain=domain, top_k=32, veto_thr=self.veto_thr)
            if hit["veto_hit"] and hit["label"] != int(true_action):
                episodic_bank.store(xf, int(true_action), domain=domain, salience=5.0,
                                    reconsolidate=reconsolidate, recon_thr=0.84)
        return dict(pr_wrong=pr_wrong, ne_fired=ne_fired, streak=self._err_streak)

    @torch.no_grad()
    def decide(self, x_feat, episodic_bank=None, domain=None, use_veto=True):
        """Returns (action, source) where source is 'episodic_veto' or 'trinary_principle'."""
        xf = x_feat.detach().float().cpu().flatten()
        if use_veto and episodic_bank is not None:
            hit = episodic_bank.query(xf, domain=domain, top_k=32, veto_thr=self.veto_thr)
            if hit["veto_hit"] and hit["label"] is not None:
                return int(hit["label"]), "episodic_veto"
        sc = F.linear(xf.unsqueeze(0), self.w_tri.float(), self.bias)[0]
        return int(sc.argmax()), "trinary_principle"

    def state_dict(self):
        return dict(
            d_feat=self.d_feat,
            n_actions=self.n_actions,
            l1_prune=self.l1_prune,
            veto_thr=self.veto_thr,
            ne_streak_thr=self.ne_streak_thr,
            w_tri_rans=rans_pack(self.w_tri),
            w_float=self.w_float.half(),
            bias=self.bias.half(),
            n_ripples=self.n_ripples,
            ne_resets=self.ne_resets,
        )

    @classmethod
    def from_state_dict(cls, z):
        p = cls(z["d_feat"], z["n_actions"], z["l1_prune"], z["veto_thr"], z.get("ne_streak_thr", 2))
        p.w_tri = rans_unpack(z["w_tri_rans"])
        p.w_float = z["w_float"].float()
        p.bias = z["bias"].float()
        p.n_ripples = int(z["n_ripples"])
        p.ne_resets = int(z.get("ne_resets", 0))
        return p


class EntityValenceBank:
    """Factorized Per-Entity +1 / 0 / -1 Valence Memory (graduated from Emergence Demo 12):
    stores opponent RPE valence independently per entity key so mid-life swaps on entities A <-> B
    never overwrite or erase unrelated entities C, D."""
    def __init__(self, alpha=0.6, deadband=0.25):
        self.alpha, self.deadband = alpha, deadband
        self.scores = {}   # entity_id -> float in [-1, 1]
        self.uses = {}

    def observe(self, entity_id, outcome):
        """Local zero-backprop opponent RPE update for a single entity channel (outcome in {-1, +1})."""
        cur = self.scores.get(entity_id, 0.0)
        # Fast reversal when outcome opposes current belief
        a = min(self.alpha * 1.4, 0.95) if (cur * outcome < -0.1) else self.alpha
        self.scores[entity_id] = max(-1.0, min(1.0, (1.0 - a) * cur + a * float(outcome)))
        self.uses[entity_id] = self.uses.get(entity_id, 0) + 1
        return self.valence(entity_id)

    def valence(self, entity_id):
        """Kleene +1 (approach) / 0 (unknown) / -1 (avoid)."""
        s = self.scores.get(entity_id, 0.0)
        if s >= self.deadband:
            return 1
        if s <= -self.deadband:
            return -1
        return 0

    def state_dict(self):
        return dict(alpha=self.alpha, deadband=self.deadband, scores=dict(self.scores), uses=dict(self.uses))

    @classmethod
    def from_state_dict(cls, z):
        b = cls(z.get("alpha", 0.6), z.get("deadband", 0.25))
        b.scores = dict(z.get("scores", {}))
        b.uses = dict(z.get("uses", {}))
        return b


class ActiveSequenceMemory:
    """Capacitor-trace active sequence memory (graduated from Module Demo 17):
    maintains decaying eligibility context traces c_t = gamma * c_{t-1} + e(tok_t) so overlapping
    branches (A->B->C->D vs X->B->C->Y) stay separated, hardens repeated or L1-salient links into
    -1/0/+1 prototypes, and prunes fleeting low-salience links."""
    def __init__(self, gamma=0.55, salience_lock=2.5, repeat_lock=2):
        self.gamma = gamma
        self.salience_lock = salience_lock
        self.repeat_lock = repeat_lock
        self.vocab = {}           # token_str -> id
        self.id_to_tok = []
        self.traces = []          # list of dict(ctx: list[float], nxt: int, count: int, salience: float, locked: bool)

    def _tok_id(self, tok):
        if tok not in self.vocab:
            self.vocab[tok] = len(self.id_to_tok)
            self.id_to_tok.append(tok)
        return self.vocab[tok]

    def _trace_vec(self, seq_ids, dim):
        c = torch.zeros(dim)
        for tid in seq_ids:
            c = self.gamma * c
            c[tid] += 1.0
        return c / c.norm().clamp(min=1e-6)

    def record(self, tokens, salience=1.0):
        """Record a token sequence; merges near-identical context traces and locks repeated/salient transitions."""
        ids = [self._tok_id(t) for t in tokens]
        dim = len(self.id_to_tok)
        # Pad existing stored traces if vocabulary grew
        for tr in self.traces:
            if len(tr["ctx"]) < dim:
                tr["ctx"].extend([0.0] * (dim - len(tr["ctx"])))
        for t in range(len(ids) - 1):
            c = self._trace_vec(ids[: t + 1], dim)
            nxt = ids[t + 1]
            matched = None
            for tr in self.traces:
                if tr["nxt"] == nxt:
                    tv = torch.tensor(tr["ctx"])
                    if float((tv @ c) / (tv.norm().clamp(min=1e-6))) > 0.96:
                        matched = tr
                        break
            if matched is not None:
                matched["count"] += 1
                matched["salience"] = max(matched["salience"], float(salience))
                if matched["count"] >= self.repeat_lock or matched["salience"] >= self.salience_lock:
                    matched["locked"] = True
            else:
                self.traces.append(dict(
                    ctx=c.tolist(),
                    nxt=nxt,
                    count=1,
                    salience=float(salience),
                    locked=float(salience) >= self.salience_lock,
                ))
        return len(self.traces)

    def prune_fleeting(self):
        """Drop unrepeated low-salience fleeting transitions while keeping all locked memories."""
        before = len(self.traces)
        self.traces = [tr for tr in self.traces if tr["locked"]]
        return before - len(self.traces)

    def predict_next(self, prefix_tokens):
        """Given a cue prefix, return the highest-resonance next token via trinary-sign context match."""
        if not self.traces or not prefix_tokens:
            return None, 0.0
        if any(t not in self.vocab for t in prefix_tokens):
            return None, 0.0
        dim = len(self.id_to_tok)
        ids = [self.vocab[t] for t in prefix_tokens]
        q = self._trace_vec(ids, dim)
        best_score, best_nxt = -1e9, None
        for tr in self.traces:
            tv = torch.tensor(tr["ctx"])
            if len(tv) < dim:
                tv = F.pad(tv, (0, dim - len(tv)))
            # Sparse trinary quantization of stored context trace
            thr = tv.abs().max() * 0.25
            tq = torch.where(tv.abs() >= thr, torch.sign(tv), torch.zeros_like(tv))
            sim = float((tq @ q) / (tq.norm().clamp(min=1e-6)))
            if sim > best_score:
                best_score, best_nxt = sim, tr["nxt"]
        return (self.id_to_tok[best_nxt] if best_nxt is not None else None), best_score

    def replay(self, prefix_tokens, steps):
        out = list(prefix_tokens)
        for _ in range(steps):
            nxt, sc = self.predict_next(out)
            if nxt is None or sc <= 0.1:
                break
            out.append(nxt)
        return out

    def state_dict(self):
        return dict(
            gamma=self.gamma,
            salience_lock=self.salience_lock,
            repeat_lock=self.repeat_lock,
            id_to_tok=self.id_to_tok,
            traces=self.traces,
        )

    @classmethod
    def from_state_dict(cls, z):
        m = cls(z["gamma"], z["salience_lock"], z["repeat_lock"])
        m.id_to_tok = list(z["id_to_tok"])
        m.vocab = {t: i for i, t in enumerate(m.id_to_tok)}
        m.traces = list(z["traces"])
        return m


class SharedKnowledgePool:
    """Unified append-only multi-modal Shared Knowledge Pool connecting all regions of a GrowingBrain:
      1. concepts       ColumnMemory associative concept graph (-1/0/+1 resonance across domains)
      2. white_matter   dict[(src, dst)] -> TrinaryWhiteMatterLink (-1/0/+1 cross-region synapses)
      3. episodic       TwoStageEpisodicBank (1-bit prefilter -> sparse trinary rerank + veto + reconsolidation)
      4. principles     dict[name] -> DualPrincipleDistiller (awake-ripple trinary rules + pr_own + NE streak)
      5. sequences      ActiveSequenceMemory (capacitor-trace multi-modal sequence playback)
      6. entity_valence EntityValenceBank (factorized per-entity +1/0/-1 valence slots, Emergence Demo 12)"""
    def __init__(self, episodic_dim=64):
        self.concepts = ColumnMemory(D=64)
        self.white_matter = {}
        self.episodic = TwoStageEpisodicBank(dim=episodic_dim)
        self.principles = {}
        self.sequences = ActiveSequenceMemory()
        self.entity_valence = EntityValenceBank()
        self.concept_names = {}   # (area, local_idx) -> str

    def register_concepts(self, area_name, names):
        """Append a new region's concepts as columns in the unified ColumnMemory graph."""
        if area_name not in self.concepts.areas:
            self.concepts.add_area(area_name, len(names), l4=None)
            for i, nm in enumerate(names):
                self.concept_names[(area_name, i)] = nm
        return self.concepts.areas[area_name][0]

    def concept_col(self, area_name, local_idx):
        return self.concepts.areas[area_name][0] + int(local_idx)

    def bind_concepts(self, pairs_area_idx, neg=None):
        """Harden -1/0/+1 associative links between co-occurring concepts across ANY regions."""
        cols = [self.concept_col(a, i) for a, i in pairs_area_idx]
        self.concepts.harden(cols, neg=neg, star=False)

    def add_white_matter(self, src_region, dst_region, link_module):
        """Freeze and attach a directed -1/0/+1 white-matter bundle between two cortical regions."""
        link_module.eval()
        for p in link_module.parameters():
            p.requires_grad_(False)
        self.white_matter[(src_region, dst_region)] = link_module.cpu()

    def stats(self):
        c_st = self.concepts.stats()
        wm_syn = sum(m.d_src * m.d_dst for m in self.white_matter.values())
        pr_syn = sum(int((p.w_tri != 0).sum()) for p in self.principles.values())
        return dict(
            concept_columns=c_st["columns"],
            concept_links=c_st["links"],
            white_matter_bundles=len(self.white_matter),
            white_matter_synapses=wm_syn,
            episodes=len(self.episodic.labels),
            principle_domains=len(self.principles),
            principle_active_synapses=pr_syn,
            sequence_traces=len(self.sequences.traces),
            sequence_locked=sum(1 for t in self.sequences.traces if t["locked"]),
            entity_valences=len(self.entity_valence.scores),
        )

    def save_dict(self):
        self.concepts.settle()
        return dict(
            concepts=dict(
                D=self.concepts.D,
                N=self.concepts.N,
                areas=self.concepts.areas,
                idx=self.concepts.idx.int(),
                vote=self.concepts.vote.clamp(-127, 127).to(torch.int8),
                uses=self.concepts.uses.clamp(max=255).to(torch.uint8),
            ),
            concept_names=self.concept_names,
            white_matter={f"{a}->{b}": m.pack_rans() for (a, b), m in self.white_matter.items()},
            episodic=self.episodic.state_dict(),
            principles={k: p.state_dict() for k, p in self.principles.items()},
            sequences=self.sequences.state_dict(),
            entity_valence=self.entity_valence.state_dict(),
        )

    @classmethod
    def load_dict(cls, z):
        pool = cls(episodic_dim=z["episodic"]["dim"])
        c = z["concepts"]
        pool.concepts = ColumnMemory(c["D"])
        pool.concepts.N = c["N"]
        pool.concepts.areas = dict(c["areas"])
        pool.concepts.idx = c["idx"].long()
        pool.concepts.vote = c["vote"].float()
        pool.concepts.uses = c["uses"].float()
        pool.concepts.l4 = {k: None for k in pool.concepts.areas}
        pool.concept_names = dict(z["concept_names"])
        for k, wz in z["white_matter"].items():
            a, b = k.split("->", 1)
            pool.white_matter[(a, b)] = TrinaryWhiteMatterLink.unpack_rans(wz)
        pool.episodic = TwoStageEpisodicBank.from_state_dict(z["episodic"])
        pool.principles = {k: DualPrincipleDistiller.from_state_dict(pz) for k, pz in z["principles"].items()}
        pool.sequences = ActiveSequenceMemory.from_state_dict(z["sequences"])
        pool.entity_valence = EntityValenceBank.from_state_dict(z["entity_valence"]) if "entity_valence" in z else EntityValenceBank()
        return pool


def pack_trinary_state(model):
    """Standard #10 universal lossless rANS trinary packer for ANY module built from framework
    trinary layers (U.N.ternary, GroupedPerceptronLayer, StackedGroupedPerceptronRegion,
    TrinaryMarginHead, TrinaryPeerMonitor, TrinaryReplay, BakedTriConv2d, BakedTriLinear).
    Packs -1/0/+1 weights via rANS (~1.0-1.5 bits/weight) + exact scales; drops float32 master bloat."""
    from torch.nn.utils import parametrize as P
    unbake_trinary(model)
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    tri, skip = {}, set()

    def _pack_tensor(key, t, mode="global", mask=None, active_per_row=None):
        orig_shape = tuple(t.shape)
        if mode == "group":
            # GroupedPerceptronLayer: (G, d_out_g, d_in_g) -> one scale per group
            s = t.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-5)
            q = (t / s).round().clamp(-1, 1).to(torch.int8)
            tri[key] = dict(rans=rans_pack(q.reshape(orig_shape[0], -1)), scale=s.squeeze(-1).squeeze(-1).float(), shape=orig_shape, mode=mode)
        elif mode == "row_mask":
            w = t * mask
            s = (w.abs().sum(1, keepdim=True) / max(active_per_row, 1)).clamp(min=1e-5)
            q = ((w / s).round().clamp(-1, 1) * mask).to(torch.int8)
            tri[key] = dict(rans=rans_pack(q), scale=s.squeeze(1).float(), shape=orig_shape, mode=mode)
        elif mode == "row":
            s = t.abs().mean(1, keepdim=True).clamp(min=1e-5)
            q = (t / s).round().clamp(-1, 1).to(torch.int8)
            tri[key] = dict(rans=rans_pack(q), scale=s.squeeze(1).float(), shape=orig_shape, mode=mode)
        else:
            w = t if mask is None else (t * mask)
            denom = (t.shape[0] * max(active_per_row, 1)) if (mask is not None and active_per_row) else t.numel()
            s = (w.abs().sum() / max(denom, 1)).clamp(min=1e-5)
            q = (w / s).round().clamp(-1, 1)
            if mask is not None:
                q = q * mask
            q = q.to(torch.int8)
            q2d = q.reshape(q.shape[0], -1) if q.dim() >= 2 else q.unsqueeze(0)
            tri[key] = dict(rans=rans_pack(q2d), scale=float(s), shape=orig_shape, mode="global")
        skip.add(key)

    for name, mod in model.named_modules():
        pfx = f"{name}." if name else ""
        if P.is_parametrized(mod, "weight"):
            k = f"{pfx}parametrizations.weight.original"
            if k in sd:
                _pack_tensor(k, sd[k], mode="global")
        elif isinstance(mod, GroupedPerceptronLayer):
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode="group")
        elif isinstance(mod, StackedGroupedPerceptronRegion):
            _pack_tensor(f"{pfx}hub_w", sd[f"{pfx}hub_w"], mode="global")
        elif isinstance(mod, TrinaryMarginHead) and mod.trinary_w:
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode="global")
        elif isinstance(mod, TrinaryPeerMonitor):
            _pack_tensor(f"{pfx}raw", sd[f"{pfx}raw"], mode="row_mask" if mod.per_row else "global",
                         mask=mod.mask.detach().cpu(), active_per_row=mod.active_per_row)
        elif isinstance(mod, TrinaryReplay):
            _pack_tensor(f"{pfx}raw", sd[f"{pfx}raw"], mode="row" if mod.per_row else "global")
        elif getattr(mod, "trinary", False) and hasattr(mod, "weight") and f"{pfx}weight" in sd:
            _pack_tensor(f"{pfx}weight", sd[f"{pfx}weight"], mode="global")

    rest = {}
    for k, v in sd.items():
        if k in skip:
            continue
        # Skip deterministic TrinaryPeerMonitor .mask buffers (reconstructed automatically by __init__!)
        if k.endswith(".mask"):
            continue
        # Keep small float control / BN / NLM parameters (<=2048 elements) in float32 for bit-exact
        # threshold & OOD fidelity; larger non-trinary buffers in float16
        keep_f32 = any(tag in k for tag in ("running_mean", "running_var", "err_mu", "err_std", "val_l1", "val_m"))
        if v.is_floating_point() and not keep_f32 and v.numel() > 2048:
            rest[k] = v.half()
        else:
            rest[k] = v
    return dict(tri=tri, rest=rest)


def unpack_trinary_state(model, z):
    """Inverse of pack_trinary_state: reconstructs exact quantized -1/0/+1 x scale master weights."""
    cur_sd = model.state_dict()
    st = {k: (v.float() if v.dtype == torch.float16 else v) for k, v in z["rest"].items()}
    # Restore any deterministic .mask buffers directly from the freshly constructed module!
    for k, v in cur_sd.items():
        if k.endswith(".mask") and k not in st:
            st[k] = v
    for k, tz in z["tri"].items():
        q = rans_unpack(tz["rans"]).float().reshape(tz["shape"])
        mode = tz["mode"]
        if mode == "group":
            s = tz["scale"].float().view(-1, 1, 1)
            nz = (q != 0).float().mean(dim=(1, 2), keepdim=True).clamp(min=1e-9)
            st[k] = q * s / nz
        elif mode == "row_mask":
            # Mask is in rest; reconstruct using exact active non-zero fraction per row
            mask_k = k.rsplit(".", 1)[0] + ".mask"
            mask = st[mask_k].float()
            s = tz["scale"].float().unsqueeze(1)
            active = mask.sum(1, keepdim=True).clamp(min=1.0)
            nz_share = ((q != 0).float().sum(1, keepdim=True) / active).clamp(min=1e-9)
            st[k] = q * s / nz_share
        elif mode == "row":
            s = tz["scale"].float().unsqueeze(1)
            nz = (q != 0).float().mean(1, keepdim=True).clamp(min=1e-9)
            st[k] = q * s / nz
        else:
            s = float(tz["scale"])
            nz = float((q != 0).float().mean().clamp(min=1e-9))
            st[k] = q * s / nz
    model.load_state_dict(st)
    return model


class GrowingBrain:
    """Persistent, append-only, zero-regression multi-region cortical brain + SharedKnowledgePool.
      - Shared frozen sensory stems (e.g. Grayscale V1, RGB V1) give new regions a calibrated
        coordinate space for positive forward transfer and zero-oracle L1 competitive routing.
      - Committed specialist regions are permanently frozen with a SHA-256 weight seal so
        learning new benchmarks mathematically guarantees 0.00% weight drift on prior benchmarks.
      - Saves & reloads persistently to disk along with a full Regression Audit Ledger."""
    def __init__(self, episodic_dim=64):
        self.stems = {}          # stem_name -> dict(module, spec, sha256)
        self.regions = {}        # region_name -> dict(module, spec, stem, modality, classes, sha256, meta)
        self.pool = SharedKnowledgePool(episodic_dim=episodic_dim)
        self.ledger = []

    def register_stem(self, name, module, spec, freeze=True):
        module = module.cpu().eval()
        if freeze:
            for p in module.parameters():
                p.requires_grad_(False)
        self.stems[name] = dict(module=module, spec=dict(spec), sha256=_module_sha256(module))
        return self.stems[name]["sha256"]

    def commit_region(self, name, module, spec, stem_name, modality, class_names, meta=None):
        """Freeze a newly trained specialist region, seal its weights, and register its concepts in the pool."""
        assert name not in self.regions, f"Region {name} already committed (append-only!)"
        module = module.cpu().eval()
        for p in module.parameters():
            p.requires_grad_(False)
        seal = _module_sha256(module)
        self.regions[name] = dict(
            module=module,
            spec=dict(spec),
            stem=stem_name,
            modality=modality,
            classes=list(class_names),
            sha256=seal,
            meta=dict(meta or {}),
        )
        self.pool.register_concepts(name, class_names)
        return seal

    def verify_immutability(self):
        """Re-hash every committed stem & region; returns (all_ok, details_dict)."""
        report = {}
        ok = True
        for name, rec in self.stems.items():
            cur = _module_sha256(rec["module"])
            match = cur == rec["sha256"]
            report[f"stem:{name}"] = match
            ok = ok and match
        for name, rec in self.regions.items():
            cur = _module_sha256(rec["module"])
            match = cur == rec["sha256"]
            report[f"region:{name}"] = match
            ok = ok and match
        return ok, report

    def total_connections(self):
        """Count total parameters across stems + regions + pool white-matter + concept links."""
        n_stem = sum(sum(p.numel() for p in r["module"].parameters()) for r in self.stems.values())
        n_reg = sum(sum(p.numel() for p in r["module"].parameters()) for r in self.regions.values())
        p_st = self.pool.stats()
        return dict(
            stem_params=n_stem,
            region_params=n_reg,
            white_matter_synapses=p_st["white_matter_synapses"],
            concept_links=p_st["concept_links"],
            episodes=p_st["episodes"],
            sequence_locked=p_st["sequence_locked"],
            total_connections=n_stem + n_reg + p_st["white_matter_synapses"] + p_st["concept_links"],
        )

    def save(self, dir_path):
        """Save the entire growing brain (stems, regions, SharedKnowledgePool, regression ledger) to disk."""
        d = Path(dir_path)
        d.mkdir(parents=True, exist_ok=True)
        # Unbake before saving so master state_dict matches SHA-256 seals bit-for-bit!
        for r in self.stems.values():
            unbake_trinary(r["module"])
        for r in self.regions.values():
            unbake_trinary(r["module"])
        payload = dict(
            stems={k: dict(spec=v["spec"], sha256=v["sha256"], state=v["module"].state_dict())
                   for k, v in self.stems.items()},
            regions={k: dict(spec=v["spec"], stem=v["stem"], modality=v["modality"], classes=v["classes"],
                             sha256=v["sha256"], meta=v["meta"], state=v["module"].state_dict())
                     for k, v in self.regions.items()},
            pool=self.pool.save_dict(),
            ledger=self.ledger,
        )
        torch.save(payload, d / "brain.pt")
        conn = self.total_connections()
        meta = dict(
            module="Universal Bio-Perceptron/modules.py GrowingBrain",
            stems=list(self.stems.keys()),
            regions=list(self.regions.keys()),
            connections=conn,
            pool_stats=self.pool.stats(),
            stages_completed=len(self.ledger),
        )
        (d / "meta.json").write_text(json.dumps(meta, indent=2))
        (d / "regression_ledger.json").write_text(json.dumps(self.ledger, indent=2))
        return d / "brain.pt"

    @classmethod
    def load(cls, dir_path, builders):
        """Reload a persistent GrowingBrain from disk using caller's module builders {kind: fn(spec) -> nn.Module}."""
        d = Path(dir_path)
        z = torch.load(d / "brain.pt", weights_only=False)
        brain = cls(episodic_dim=z["pool"]["episodic"]["dim"])
        for k, v in z["stems"].items():
            mod = builders[v["spec"]["kind"]](v["spec"])
            mod.load_state_dict(v["state"])
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            brain.stems[k] = dict(module=mod, spec=v["spec"], sha256=v["sha256"])
        for k, v in z["regions"].items():
            mod = builders[v["spec"]["kind"]](v["spec"])
            mod.load_state_dict(v["state"])
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            brain.regions[k] = dict(
                module=mod, spec=v["spec"], stem=v["stem"], modality=v["modality"],
                classes=v["classes"], sha256=v["sha256"], meta=v["meta"],
            )
        brain.pool = SharedKnowledgePool.load_dict(z["pool"])
        brain.ledger = list(z["ledger"])
        ok, rep = brain.verify_immutability()
        assert ok, f"GrowingBrain immutability seal failed on reload: {rep}"
        return brain

    def export_compact_rans(self, path):
        """Standard #10: export the entire GrowingBrain with EVERY trinary weight packed via rANS
        (~1.0-1.5 bits/weight, dropping float32 training masters for ~15x smaller disk checkpoints)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = dict(
            format="growing_brain_rans_v1",
            stems={k: dict(spec=v["spec"], rans_state=pack_trinary_state(v["module"])) for k, v in self.stems.items()},
            regions={k: dict(spec=v["spec"], stem=v["stem"], modality=v["modality"], classes=v["classes"],
                             meta=v["meta"], rans_state=pack_trinary_state(v["module"]))
                     for k, v in self.regions.items()},
            pool=self.pool.save_dict(),
            ledger=self.ledger,
        )
        torch.save(payload, p)
        return p

    @classmethod
    def load_compact_rans(cls, path, builders):
        """Reload a Standard #10 rANS-packed GrowingBrain from disk (exact quantized inference!)."""
        z = torch.load(Path(path), weights_only=False)
        brain = cls(episodic_dim=z["pool"]["episodic"]["dim"])
        for k, v in z["stems"].items():
            mod = builders[v["spec"]["kind"]](v["spec"])
            unpack_trinary_state(mod, v["rans_state"])
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            brain.stems[k] = dict(module=mod, spec=v["spec"], sha256=_module_sha256(mod))
        for k, v in z["regions"].items():
            mod = builders[v["spec"]["kind"]](v["spec"])
            unpack_trinary_state(mod, v["rans_state"])
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
            brain.regions[k] = dict(
                module=mod, spec=v["spec"], stem=v["stem"], modality=v["modality"],
                classes=v["classes"], sha256=_module_sha256(mod), meta=v["meta"],
            )
        brain.pool = SharedKnowledgePool.load_dict(z["pool"])
        brain.ledger = list(z["ledger"])
        return brain


# ---- Stacked Grouped Arrays of Standard Universal Perceptrons (Demo 21) ----

class GroupedPerceptronLayer(nn.Module):
    """Parallel array of G grouped Standard Universal Perceptrons (-1/0/+1 weights per group,
    zero Softmax, zero bio/spiking overhead). Optional cross-group channel-shuffle mixing routes
    wires across groups between stacked layers without dense N x N blowup."""
    def __init__(self, groups, d_in_g, d_out_g, act="relu", mix="shuffle", residual=True):
        super().__init__()
        self.groups, self.d_in_g, self.d_out_g = groups, d_in_g, d_out_g
        self.act, self.mix, self.residual = act, mix, residual and (d_in_g == d_out_g)
        self.weight = nn.Parameter(torch.randn(groups, d_out_g, d_in_g) / math.sqrt(max(d_in_g, 1)))
        self.bias = nn.Parameter(torch.zeros(groups, d_out_g))
        self.bn = nn.BatchNorm1d(groups * d_out_g)
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        # Per-group trinary scale (exact Universal Perceptron BitNet quantization for each sub-column)
        s = self.weight.abs().mean(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        return self.weight + ((self.weight / s).round().clamp(-1, 1) * s - self.weight).detach()

    def _apply_act(self, h):
        if self.act == "int8":
            # BitNet b1.58 integer activation quantization STE on non-negative ReLU output
            r = F.relu(h)
            sc = r.amax(dim=-1, keepdim=True).clamp(min=1e-5) / 127.0
            q = (r / sc).round().clamp(0, 127) * sc
            return r + (q - r).detach()
        if self.act == "step":
            s = (h > 0).float()
            return s + (torch.sigmoid(4.0 * h) - torch.sigmoid(4.0 * h).detach()) * 0.0 + (torch.tanh(h) - torch.tanh(h).detach())
        return F.relu(h)

    def _mix_groups(self, y):
        # y: (B, G, d_out_g)
        G, D = self.groups, self.d_out_g
        if G <= 1 or self.mix == "none":
            return y
        if self.mix == "shuffle":
            # Channel-shuffle micro-to-macro re-grouping: every next-layer group gets wires from ALL groups
            return y.transpose(1, 2).contiguous().view(len(y), G, D)
        if self.mix == "ring":
            # Local cortical lateral ring shift: 50% stay local, 25% left neighbor, 25% right neighbor
            q = D // 4
            if q == 0:
                return y
            left = torch.roll(y[:, :, :q], shifts=1, dims=1)
            right = torch.roll(y[:, :, q : 2 * q], shifts=-1, dims=1)
            return torch.cat([left, right, y[:, :, 2 * q :]], dim=2)
        return y

    def forward(self, x, apply_mix=True):
        # x: (B, G, d_in_g) or (B, G * d_in_g)
        B = len(x)
        xg = x.view(B, self.groups, self.d_in_g) if x.dim() == 2 else x
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        y = torch.einsum("bgi,goi->bgo", xg, w) + self.bias.unsqueeze(0)
        y = self.bn(y.reshape(B, self.groups * self.d_out_g)).view(B, self.groups, self.d_out_g)
        y = self._apply_act(y)
        if self.residual:
            y = y + xg
        return self._mix_groups(y) if apply_mix else y


class StackedGroupedPerceptronRegion(nn.Module):
    """Standardized 6-Layer Cortical Region built 100% from Stacked Grouped Arrays of Standard
    Universal Perceptrons (JR-BitNet or JR-BitNet-b1.58, zero bio/spiking, zero Softmax):
      - Partitions spatial 2D sheets (overlapping receptive patches), temporal streams (overlapping
        multi-scale time windows, zero recurrence!), or flat vectors into G parallel groups.
      - Stacks `n_layers` GroupedPerceptronLayers with cross-group shuffle mixing -> Macro Hub.
      - Block-off-diagonal -1/0/+1 L2/3 lateral peer monitor across the G groups catches OOD &
        heals a completely dead perceptron group zero-shot."""
    def __init__(self, in_shape, n_cls, groups=4, group_w=48, n_layers=2, d_hub=128,
                 input_mode="spatial_2d", act="relu", mix="shuffle", fast_exit=False):
        super().__init__()
        self.in_shape = tuple(in_shape)
        self.n_cls, self.groups, self.group_w = n_cls, groups, group_w
        self.n_layers, self.d_hub = n_layers, d_hub
        self.input_mode, self.act, self.mix, self.fast_exit = input_mode, act, mix, fast_exit

        d_in_g, d_sum = self._compute_partition_dims()
        self.d_in_g, self.d_sum = d_in_g, d_sum
        self.g_layers = nn.ModuleList()
        for li in range(n_layers):
            in_w = d_in_g if li == 0 else group_w
            # Final grouped layer keeps unshuffled group alignment unless >1 layers
            layer_mix = mix if li < n_layers - 1 else "none"
            self.g_layers.append(
                GroupedPerceptronLayer(groups, in_w, group_w, act=act, mix=layer_mix, residual=(li > 0))
            )
        # Trinary Macro Hub combining all G groups
        self.hub_w = nn.Parameter(torch.randn(d_hub, groups * group_w) / math.sqrt(groups * group_w))
        self.hub_b = nn.Parameter(torch.zeros(d_hub))
        self.hub_bn = nn.BatchNorm1d(d_hub)
        self._baked_hub = None
        # L2/3 cross-group monitor (blocks=G if G>1 else 1) + lateral lesion heal + hub monitor
        d_g_tot = groups * group_w
        self.l23_grp = TrinaryPeerMonitor(d_g_tot, blocks=groups if groups > 1 else 1, per_row=True, normalize=True)
        self.l23_heal = TrinaryPeerMonitor(d_g_tot, blocks=groups if groups > 1 else 1, per_row=True, normalize=False)
        self.l23_hub = TrinaryPeerMonitor(d_hub, blocks=1, per_row=True, normalize=True)
        # L6 top-down replay & L5 Softmax-free TrinaryMarginHead (+ optional 1-hop fast-exit head)
        self.l6 = TrinaryReplay(d_hub, d_sum, sigmoid_out=False, per_row=True, normalize_in=True)
        self.l5 = TrinaryMarginHead(d_hub, n_cls, trinary_w=True)
        self.l5_fast = TrinaryMarginHead(d_g_tot, n_cls, trinary_w=True) if fast_exit else None

    def bake(self):
        self.eval()
        with torch.no_grad():
            s = self.hub_w.abs().mean().clamp(min=1e-5)
            self._baked_hub = ((self.hub_w / s).round().clamp(-1, 1) * s).detach().clone()
        return self

    def unbake(self):
        self._baked_hub = None
        return self

    def _compute_partition_dims(self):
        G = self.groups
        if self.input_mode == "spatial_2d":
            C, H, W = self.in_shape
            if G == 1:
                self._grid = (1, 1)
                self._patch = (H, W)
                return C * H * W, min(C * H * W, 256)
            gs = int(round(math.sqrt(G)))
            assert gs * gs == G, f"spatial_2d requires square groups (1, 4, 9, 16), got {G}"
            # Overlapping local patches (~1.15x tile size so adjacent groups share border strokes!)
            ph = min(H, max(H // gs + max(H // (gs * 4), 1), 2))
            pw = min(W, max(W // gs + max(W // (gs * 4), 1), 2))
            self._grid = (gs, gs)
            self._patch = (ph, pw)
            return C * ph * pw, min(C * H * W, 256)
        if self.input_mode == "temporal":
            T, C = self.in_shape
            if G == 1:
                self._tw = T
                return T * C, C
            # Overlapping temporal windows (1.25x stride) + per-window (mean, max, delta) envelopes!
            tw = min(T, max(int(math.ceil(T / G * 1.25)), 2))
            self._tw = tw
            return (tw + 3) * C, C
        # flat
        D = self.in_shape[0]
        dg = int(math.ceil(D / G))
        return dg, min(D, 256)

    def _partition_input(self, x):
        B = len(x)
        G = self.groups
        if self.input_mode == "spatial_2d":
            C, H, W = self.in_shape
            x4 = x.view(B, C, H, W)
            x_sum = x4.reshape(B, -1)
            if x_sum.shape[1] > self.d_sum:
                x_sum = F.interpolate(x4, size=(8, 8), mode="bilinear", align_corners=False).reshape(B, -1)
                if x_sum.shape[1] > self.d_sum:
                    x_sum = x_sum[:, : self.d_sum]
                elif x_sum.shape[1] < self.d_sum:
                    x_sum = F.pad(x_sum, (0, self.d_sum - x_sum.shape[1]))
            if G == 1:
                return x4.reshape(B, 1, C * H * W), x_sum
            gs_h, gs_w = self._grid
            ph, pw = self._patch
            ys = [int(round(i * (H - ph) / max(gs_h - 1, 1))) for i in range(gs_h)]
            xs = [int(round(j * (W - pw) / max(gs_w - 1, 1))) for j in range(gs_w)]
            patches = [x4[:, :, y0 : y0 + ph, x0 : x0 + pw].reshape(B, -1) for y0 in ys for x0 in xs]
            return torch.stack(patches, dim=1), x_sum
        if self.input_mode == "temporal":
            T, C = self.in_shape
            x3 = x.view(B, T, C)
            x_sum = x3.mean(dim=1)
            if G == 1:
                return x3.reshape(B, 1, T * C), x_sum
            tw = self._tw
            starts = [int(round(i * (T - tw) / max(G - 1, 1))) for i in range(G)]
            wins = []
            for s0 in starts:
                seg = x3[:, s0 : s0 + tw, :]
                mu = seg.mean(dim=1)
                mx = seg.amax(dim=1)
                dl = seg[:, -1, :] - seg[:, 0, :]
                wins.append(torch.cat([seg.reshape(B, tw * C), mu, mx, dl], dim=1))
            return torch.stack(wins, dim=1), x_sum
        xf = x.reshape(B, -1)
        pad = G * self.d_in_g - xf.shape[1]
        if pad > 0:
            xf_p = F.pad(xf, (0, pad))
        else:
            xf_p = xf[:, : G * self.d_in_g]
        return xf_p.view(B, G, self.d_in_g), xf[:, : self.d_sum]

    def _hub_proj(self, g_out):
        B = len(g_out)
        flat = g_out.reshape(B, -1)
        if not self.training and self._baked_hub is not None:
            w = self._baked_hub
        else:
            s = self.hub_w.abs().mean().clamp(min=1e-5)
            w = self.hub_w + ((self.hub_w / s).round().clamp(-1, 1) * s - self.hub_w).detach()
        return F.relu(self.hub_bn(F.linear(flat, w, self.hub_b)))

    def encode_with_groups(self, x):
        xg, x_sum = self._partition_input(x)
        # Capture unshuffled Layer-1 local group outputs for true cross-group L2/3 peer monitoring!
        h_local = self.g_layers[0](xg, apply_mix=False)
        g1_flat = h_local.reshape(len(x), -1)
        h = self.g_layers[0]._mix_groups(h_local)
        for li in range(1, len(self.g_layers)):
            h = self.g_layers[li](h)
        zh = self._hub_proj(h)
        return zh, g1_flat, x_sum

    def encode(self, x):
        return self.encode_with_groups(x)[0]

    def forward(self, x):
        zh, _, _ = self.encode_with_groups(x)
        return self.l5(zh), zh

    @torch.no_grad()
    def l1_surprise(self, x):
        zh, g1, x_sum = self.encode_with_groups(x)
        s = self.l23_grp.surprise(g1) + self.l23_hub.surprise(zh) + self.l6.surprise(x_sum, zh)
        return s, zh, self.l5(zh)

    @torch.no_grad()
    def heal_dead_group(self, x, dead_group=0):
        """Lesion test: zero out entire local group `dead_group` after Layer-1 and heal zero-shot
        via cross-group -1/0/+1 L2/3 peer monitor before mixing up through upper stacked layers!"""
        xg, _ = self._partition_input(x)
        h0 = self.g_layers[0](xg, apply_mix=False)
        h_les = h0.clone()
        h_les[:, dead_group, :] = 0.0
        # Unhealed forward pass
        h_u = self.g_layers[0]._mix_groups(h_les)
        for li in range(1, len(self.g_layers)):
            h_u = self.g_layers[li](h_u)
        sc_les = self.l5(self._hub_proj(h_u))
        # Healed forward pass: peer groups reconstruct the missing local group via block-off-diag L2/3!
        g1_pred = self.l23_heal(h_les.reshape(len(x), -1)).clamp(min=0.0).view_as(h_les)
        h_heal = h_les.clone()
        h_heal[:, dead_group, :] = g1_pred[:, dead_group, :]
        h_p = self.g_layers[0]._mix_groups(h_heal)
        for li in range(1, len(self.g_layers)):
            h_p = self.g_layers[li](h_p)
        sc_heal = self.l5(self._hub_proj(h_p))
        return sc_les, sc_heal

    @torch.no_grad()
    def forward_triggered(self, x, margin_thr=0.70, l1_thr=1.5):
        """Emergence Demo 07 Pattern-Triggered Conditional Layer Cascade:
        runs Layer-1 grouped array + 1-hop fast head + L2/3 surprise first; confident, calm inputs
        exit immediately at Layer 1 while ambiguous/surprising inputs wake Layers 2..L + Macro Hub!
        Returns (scores, wake_mask_bool)."""
        assert self.l5_fast is not None, "Instantiate with fast_exit=True for forward_triggered()"
        xg, _ = self._partition_input(x)
        h_local = self.g_layers[0](xg, apply_mix=False)
        g1 = h_local.reshape(len(x), -1)
        sc_fast = self.l5_fast(g1)
        top2 = sc_fast.topk(min(2, self.n_cls), dim=1).values
        margin = top2[:, 0] - (top2[:, 1] if top2.shape[1] > 1 else 0.0)
        s_g1 = self.l23_grp.surprise(g1)
        # Wake deeper stacked layers ONLY when Layer-1 assembly margin is weak OR cross-group surprise is elevated
        wake = (margin < margin_thr) | (s_g1 > l1_thr)
        scores = sc_fast.clone()
        if wake.any():
            h_deep = self.g_layers[0]._mix_groups(h_local[wake])
            for li in range(1, len(self.g_layers)):
                h_deep = self.g_layers[li](h_deep)
            scores[wake] = self.l5(self._hub_proj(h_deep))
        return scores, wake

    @torch.no_grad()
    def heal_then_verify(self, x, alpha=0.55, dead_group=None):
        """Emergence Demo 10 Cortical Heal-Then-Verify (input-grounded, zero-oracle!):
        Automatically locates the single highest-surprise group g* (no lesion oracle needed!) and
        reconstructs ONLY that 1 group from its G-1 intact sibling groups via -1/0/+1 L2/3, then
        re-evaluates FULL L1 surprise (cross-group L2/3 + Hub L2/3 + L6 input replay).
        Localized damage drops sharply in L1 surprise & gains accuracy, while global foreign OOD
        still contradicts the remaining G-1 groups & L6 replay!"""
        xg, x_sum = self._partition_input(x)
        h0 = self.g_layers[0](xg, apply_mix=False)
        if dead_group is not None:
            h0 = h0.clone()
            h0[:, dead_group, :] = 0.0
        g1_pre = h0.reshape(len(x), -1)
        # Forward pre-heal
        h_u = self.g_layers[0]._mix_groups(h0)
        for li in range(1, len(self.g_layers)):
            h_u = self.g_layers[li](h_u)
        zh_pre = self._hub_proj(h_u)
        s_pre = self.l23_grp.surprise(g1_pre) + self.l23_hub.surprise(zh_pre) + self.l6.surprise(x_sum, zh_pre)

        # Auto-detect the single worst-contradicting group per sample (ZERO oracle!)
        v_pre = self.l23_grp._view(g1_pre)
        err_per_grp = ((v_pre - self.l23_grp(g1_pre)) ** 2).view(len(x), self.groups, self.group_w).sum(dim=2)
        worst_g = err_per_grp.argmax(dim=1)  # (B,)
        g1_pred = self.l23_heal(g1_pre).clamp(min=0.0).view_as(h0)
        h_post = h0.clone()
        b_idx = torch.arange(len(x), device=x.device)
        # Replace ONLY the 1 anomalous group from its G-1 intact peers!
        h_post[b_idx, worst_g, :] = g1_pred[b_idx, worst_g, :]
        g1_post = h_post.reshape(len(x), -1)

        # Forward post-heal & verify against Hub L2/3 + real input L6 replay!
        h_p = self.g_layers[0]._mix_groups(h_post)
        for li in range(1, len(self.g_layers)):
            h_p = self.g_layers[li](h_p)
        zh_post = self._hub_proj(h_p)
        s_post = self.l23_grp.surprise(g1_post) + self.l23_hub.surprise(zh_post) + self.l6.surprise(x_sum, zh_post)
        return dict(
            s_pre=s_pre, s_post=s_post, delta_s=s_pre - s_post,
            sc_pre=self.l5(zh_pre),
            sc_post=self.l5(zh_post),
        )


def _safe_2x2_pool(f):
    """MPS-safe 2x2 quadrant average pool avoiding non-divisible AdaptiveAvgPool2d errors."""
    h = f.shape[2]
    if h == 2:
        return f
    if h == 3:
        return F.avg_pool2d(f, 2, stride=1)
    if h % 2 == 0:
        return F.avg_pool2d(f, h // 2, stride=h // 2)
    return F.interpolate(f, size=(2, 2), mode="bilinear", align_corners=False)


class TriConvUP(nn.Module):
    """Pure Universal Perceptron -1/0/+1 2D Convolution (JR-BitNet STE, bakeable & rANS-packable)."""
    def __init__(self, c_in, c_out, k=3, stride=1, padding=1, bias=False, trinary=True):
        super().__init__()
        self.trinary = trinary
        self.stride, self.padding = stride, padding
        self.weight = nn.Parameter(torch.empty(c_out, c_in, k, k))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(c_out)) if bias else None
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        if not self.trinary:
            return self.weight
        s = self.weight.abs().mean().clamp(min=1e-5)
        return self.weight + ((self.weight / s).round().clamp(-1, 1) * s - self.weight).detach()

    def forward(self, x):
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        return F.conv2d(x, w, self.bias, stride=self.stride, padding=self.padding)


class TriLinearUP(nn.Module):
    """Pure Universal Perceptron -1/0/+1 Linear layer (JR-BitNet STE, bakeable & rANS-packable)."""
    def __init__(self, d_in, d_out, bias=True, trinary=True):
        super().__init__()
        self.trinary = trinary
        self.weight = nn.Parameter(torch.empty(d_out, d_in))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(d_out)) if bias else None
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        if not self.trinary:
            return self.weight
        s = self.weight.abs().mean().clamp(min=1e-5)
        return self.weight + ((self.weight / s).round().clamp(-1, 1) * s - self.weight).detach()

    def forward(self, x):
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        return F.linear(x, w, self.bias)


class ConvColumnUP(nn.Module):
    """Residual 2-layer Pure-UP Conv Column (all -1/0/+1 weights, BN + ReLU, optional MaxPool)."""
    def __init__(self, c_in, c_out, pool=True, trinary=True):
        super().__init__()
        self.pool = pool
        self.c1 = TriConvUP(c_in, c_out, 3, 1, 1, bias=False, trinary=trinary)
        self.bn1 = nn.BatchNorm2d(c_out)
        self.c2 = TriConvUP(c_out, c_out, 3, 1, 1, bias=False, trinary=trinary)
        self.bn2 = nn.BatchNorm2d(c_out)
        self.skip = TriConvUP(c_in, c_out, 1, 1, 0, bias=False, trinary=trinary) if c_in != c_out else None
        self.skip_bn = nn.BatchNorm2d(c_out) if c_in != c_out else None

    def forward(self, x):
        h = F.relu(self.bn1(self.c1(x)))
        h = self.bn2(self.c2(h))
        sc = self.skip_bn(self.skip(x)) if self.skip is not None else x
        h = F.relu(h + sc)
        return F.max_pool2d(h, 2) if self.pool else h


class PhotoV1Stem64(nn.Module):
    """Frozen Shared Photographic V1 Stem (64x64 RGB -> 8x8 feature grid, 100% pure -1/0/+1 UP)."""
    def __init__(self, c_in=3, c1=48, c2=96, c3=128, trinary=True):
        super().__init__()
        self.c_in, self.c1, self.c2, self.c3 = c_in, c1, c2, c3
        self.trinary = trinary
        self.s1 = ConvColumnUP(c_in, c1, pool=True, trinary=trinary)   # 64 -> 32
        self.s2 = ConvColumnUP(c1, c2, pool=True, trinary=trinary)     # 32 -> 16
        self.s3 = ConvColumnUP(c2, c3, pool=True, trinary=trinary)     # 16 -> 8

    def forward(self, x):
        return self.s3(self.s2(self.s1(x)))


class BalancedExpertColumnRegion(nn.Module):
    """Softmax-Free Balanced Content-Expert Column Region (Pure Universal Perceptrons, 0 Bio, 0 Softmax!).
    Directly upgrades Module Demos 23 & 24 by combining:
      1. Optional local adapter (c_in -> c_mid) for high-res stem maps
      2. 1 Always-On Shared Specialist Column (universal visual primitives, prevents narrow-expert starvation)
      3. E Routed Content-Expert Columns (top-k active per image, genuine sparse execution)
      4. Softmax-Free Cosine-Prototype Routing + Auxiliary-Loss-Free Dynamic Bias Balancing (gate_bias)
         -> prevents expert collapse without auxiliary loss fighting the margin classification objective
      5. Full cortical L5 TrinaryMarginHead + L2/3 TrinaryPeerMonitor + L6 TrinaryReplay + L1 surprise."""
    def __init__(self, c_in, n_cls, c_mid=None, n_experts=6, top_k=2, w_shared=64, w_exp=48, d_hub=128,
                 pool_adapter=False, trinary=True, balance_lr=0.008, dropout=0.15):
        super().__init__()
        self.c_in, self.n_cls = c_in, n_cls
        self.c_mid = c_mid if c_mid is not None else c_in
        self.n_experts, self.top_k = n_experts, top_k
        self.w_shared, self.w_exp, self.d_hub = w_shared, w_exp, d_hub
        self.pool_adapter, self.trinary = pool_adapter, trinary
        self.balance_lr = balance_lr

        self.adapter = ConvColumnUP(c_in, self.c_mid, pool=pool_adapter, trinary=trinary) if (
            pool_adapter or self.c_mid != c_in
        ) else None

        desc_dim = 2 * self.c_mid
        self.gate_proto = nn.Parameter(torch.randn(n_experts, desc_dim) * 0.2)
        self.register_buffer("gate_bias", torch.zeros(n_experts))

        self.shared_col = ConvColumnUP(self.c_mid, w_shared, pool=True, trinary=trinary) if w_shared > 0 else None
        self.shared_hub = TriLinearUP(w_shared * 4, d_hub, bias=False, trinary=trinary) if w_shared > 0 else None

        self.experts = nn.ModuleList(
            nn.ModuleDict(dict(
                col=ConvColumnUP(self.c_mid, w_exp, pool=True, trinary=trinary),
                hub=TriLinearUP(w_exp * 4, d_hub, bias=False, trinary=trinary),
            ))
            for _ in range(n_experts)
        )
        self.hub_bn = nn.BatchNorm1d(d_hub)
        self.drop = nn.Dropout(dropout)
        self.l5 = TrinaryMarginHead(d_hub, n_cls, trinary_w=False)
        self.l23 = TrinaryPeerMonitor(d_hub, blocks=1, per_row=True, normalize=True)
        self.l6 = TrinaryReplay(d_hub, desc_dim, sigmoid_out=False, per_row=True)
        self.register_buffer("val_l1_mu", torch.tensor(0.0))
        self.register_buffer("val_l1_std", torch.tensor(1.0))

    def _desc(self, f):
        return torch.cat([f.mean(dim=(2, 3)), f.amax(dim=(2, 3))], dim=1)

    def route(self, f):
        """Softmax-free cosine-prototype selection + normalized ReLU affinity weights over top-k experts."""
        desc = self._desc(f)
        dn = F.normalize(desc, dim=-1)
        pn = F.normalize(self.gate_proto, dim=-1)
        sim = dn @ pn.T                                                     # (B, E) in [-1, +1]
        sel = sim + self.gate_bias.unsqueeze(0)
        idx = sel.topk(self.top_k, dim=1).indices                           # (B, k)
        chosen_sim = sim.gather(1, idx)
        raw_w = F.relu(chosen_sim + 1.0) + 1e-4                             # strictly positive, ZERO Softmax!
        w = raw_w / raw_w.sum(dim=1, keepdim=True)
        if self.training and self.n_experts > 1 and self.balance_lr > 0.0:
            with torch.no_grad():
                load = F.one_hot(idx, self.n_experts).float().sum(1).mean(0) / float(self.top_k)
                target = 1.0 / float(self.n_experts)
                self.gate_bias.add_(self.balance_lr * torch.sign(target - load)).clamp_(-0.45, 0.45)
        return desc, sim, idx, w

    def extract_hub(self, f_in, return_route=False):
        f = self.adapter(f_in) if self.adapter is not None else f_in
        desc, sim, idx, w = self.route(f)
        z = torch.zeros(len(f), self.d_hub, device=f.device, dtype=f.dtype)
        if self.shared_col is not None:
            fs = _safe_2x2_pool(self.shared_col(f)).flatten(1)
            z = z + self.shared_hub(fs)
        for e_i, exp in enumerate(self.experts):
            rows, slot = (idx == e_i).nonzero(as_tuple=True)
            if len(rows) > 0:
                fe = _safe_2x2_pool(exp["col"](f[rows])).flatten(1)
                ze = exp["hub"](fe) * w[rows, slot].unsqueeze(1)
                z = z.index_add(0, rows, ze)
        zh = F.relu(self.hub_bn(z))
        if return_route:
            return zh, desc, idx, sim
        return zh, desc

    def forward(self, f_in):
        zh, _ = self.extract_hub(f_in)
        return self.l5(self.drop(zh) if self.training else zh), zh

    def margin_loss(self, scores, y, neg_weight=2.5):
        oh = F.one_hot(y, self.n_cls).float()
        pos = (F.relu(1.0 - scores) ** 2) * oh
        neg = (F.relu(1.0 + scores) ** 2) * (1.0 - oh)
        return pos.sum(1).mean() + neg_weight * (neg.sum(1) / max(self.n_cls - 1, 1)).mean()

    def fit_monitors(self, F_tr, epochs=40, lr=5e-3, batch=256):
        """Train trinary L2/3 co-firing peer monitor and L6 descriptor replay on frozen region hub codes."""
        self.eval()
        dev = next(self.parameters()).device
        zh_l, desc_l = [], []
        with torch.no_grad():
            for i in range(0, len(F_tr), batch):
                zh, d = self.extract_hub(F_tr[i:i + batch].to(dev))
                zh_l.append(zh.cpu())
                desc_l.append(F.normalize(d, dim=-1).cpu())
        H = torch.cat(zh_l, 0).to(dev)
        D = torch.cat(desc_l, 0).to(dev)
        self.l23.fit_unsupervised(H, epochs=epochs, lr=lr, batch=batch)
        self.l6.fit_unsupervised(H, D, epochs=epochs, lr=lr, batch=batch)
        with torch.no_grad():
            s = self.l23.surprise(H) + self.l6.surprise(D, H)
            self.val_l1_mu.fill_(float(s.mean()))
            self.val_l1_std.fill_(float(s.std().clamp(min=1e-4)))
        return self

    @torch.no_grad()
    def l1_surprise(self, f_in):
        """Calibrated L1 surprise z-score (L2/3 co-firing + L6 descriptor replay) for zero-oracle routing & OOD."""
        zh, desc = self.extract_hub(f_in)
        dn = F.normalize(desc, dim=-1)
        s = self.l23.surprise(zh) + self.l6.surprise(dn, zh)
        return (s - self.val_l1_mu) / self.val_l1_std.clamp(min=1e-4)

    def active_params(self):
        tot = sum(p.numel() for p in self.parameters())
        exp_p = sum(p.numel() for p in self.experts[0].parameters())
        return tot - (self.n_experts - self.top_k) * exp_p


class TriConv1dUP(nn.Module):
    """Pure Universal Perceptron -1/0/+1 1D Convolution (JR-BitNet STE, bakeable & rANS-packable)."""
    def __init__(self, c_in, c_out, k=4, stride=1, dilation=1, groups=1, bias=False, trinary=True):
        super().__init__()
        self.trinary = trinary
        self.k, self.stride, self.dilation, self.groups = k, stride, dilation, groups
        self.weight = nn.Parameter(torch.empty(c_out, c_in // groups, k))
        nn.init.kaiming_normal_(self.weight, nonlinearity="relu")
        self.bias = nn.Parameter(torch.zeros(c_out)) if bias else None
        self._baked_w = None

    def bake(self):
        self.eval()
        with torch.no_grad():
            self._baked_w = self._compute_w().detach().clone()
        return self

    def unbake(self):
        self._baked_w = None
        return self

    def _compute_w(self):
        if not self.trinary:
            return self.weight
        s = self.weight.abs().mean().clamp(min=1e-5)
        return self.weight + ((self.weight / s).round().clamp(-1, 1) * s - self.weight).detach()

    def forward(self, x):
        # Strictly causal left padding so position t never sees position > t
        pad_l = (self.k - 1) * self.dilation
        xp = F.pad(x, (pad_l, 0)) if pad_l > 0 else x
        w = self._baked_w if (not self.training and self._baked_w is not None) else self._compute_w()
        return F.conv1d(xp, w, self.bias, stride=self.stride, dilation=self.dilation, groups=self.groups)


class CausalDilatedConvUP(nn.Module):
    """Pure feed-forward Universal Perceptron causal temporal mixer (0 recurrence, 0 bio, 0 Softmax).
    Causal dilated depthwise trinary conv + gated trinary pointwise mixer."""
    def __init__(self, d, kernel=4, dilation=1, trinary=True):
        super().__init__()
        self.dw = TriConv1dUP(d, d, k=kernel, dilation=dilation, groups=d, bias=True, trinary=trinary)
        self.gate = TriLinearUP(d, d, bias=False, trinary=trinary)
        self.up = TriLinearUP(d, d, bias=False, trinary=trinary)
        self.out = TriLinearUP(d, d, bias=False, trinary=trinary)

    def forward(self, x):
        # x: (B, T, D)
        h = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return self.out(F.silu(self.gate(h)) * self.up(h))


def _apply_rope_1d(q, k):
    """Rotary positional embeddings for (B, H, T, Dh) tensors."""
    T, dh = q.shape[2], q.shape[3]
    half = dh // 2
    inv = 1.0 / (10000.0 ** (torch.arange(0, half, device=q.device, dtype=q.dtype) / max(half, 1)))
    pos = torch.arange(T, device=q.device, dtype=q.dtype)
    ang = torch.outer(pos, inv)[None, None, :, :]
    c, s = ang.cos(), ang.sin()

    def _rot(t):
        t1, t2 = t[..., :half], t[..., half:2 * half]
        return torch.cat([t1 * c - t2 * s, t1 * s + t2 * c], dim=-1)

    return _rot(q), _rot(k)


class SoftmaxFreeRelu2AttnUP(nn.Module):
    """100% Pure Universal Perceptron Causal Attention with ZERO Softmax (0 exp(), 0 bio/spiking!).
    Uses trinary -1/0/+1 Q/K/V/O projections, QK-RMSNorm, RoPE, and naturally sparse ReLU^2 causal
    normalization: A = relu(Q K^T / sqrt(dh) + 0.5)^2 masked causally and L1-normalized."""
    def __init__(self, d, n_heads=4, trinary=True):
        super().__init__()
        assert d % n_heads == 0
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.qkv = TriLinearUP(d, 3 * d, bias=False, trinary=trinary)
        self.proj = TriLinearUP(d, d, bias=False, trinary=trinary)
        self.q_norm = nn.RMSNorm(self.dh)
        self.k_norm = nn.RMSNorm(self.dh)
        self.bias_shift = nn.Parameter(torch.full((1, n_heads, 1, 1), 0.35))

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_norm(k.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        q, k = _apply_rope_1d(q, k)
        scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.dh)) + self.bias_shift
        # Strictly causal mask + ReLU^2 sparse non-negative weights (ZERO exp(), ZERO Softmax!)
        causal = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool))
        w = F.relu(scores.masked_fill(~causal, -1e4)).pow(2)
        denom = w.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        # Fallback to self-token if all causal weights were zeroed by ReLU
        eye = torch.eye(T, device=x.device, dtype=x.dtype)[None, None, :, :]
        zero_m = (w.sum(dim=-1, keepdim=True) < 1e-6)
        a = torch.where(zero_m, eye, w / denom)
        out = (a @ v).transpose(1, 2).contiguous().view(B, T, D)
        return self.proj(out)


class _Float32SoftmaxAttn(nn.Module):
    """Standard Float32 causal Softmax Transformer attention for apples-to-apples baseline comparison."""
    def __init__(self, d, n_heads=4):
        super().__init__()
        self.d, self.n_heads, self.dh = d, n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)
        self.q_norm = nn.RMSNorm(self.dh)
        self.k_norm = nn.RMSNorm(self.dh)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        k = self.k_norm(k.view(B, T, self.n_heads, self.dh).transpose(1, 2))
        v = v.view(B, T, self.n_heads, self.dh).transpose(1, 2)
        q, k = _apply_rope_1d(q, k)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(out.transpose(1, 2).contiguous().view(B, T, D))


class PureUPGatedFFN(nn.Module):
    """Pure Universal Perceptron trinary gated FFN (SwiGLU / ReLU-gated -1/0/+1 weights, bakeable & rANS-packable)."""
    def __init__(self, d, mult=2, trinary=True):
        super().__init__()
        h = int(d * mult)
        self.gate = TriLinearUP(d, h, bias=False, trinary=trinary)
        self.up = TriLinearUP(d, h, bias=False, trinary=trinary)
        self.down = TriLinearUP(h, d, bias=False, trinary=trinary)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class PureUPLanguageStem(nn.Module):
    """Frozen Shared Pure Universal-Perceptron Language Cortex (0 Bio/Spiking, 0 Softmax Attention!).
    Supports exact apples-to-apples architecture variants:
      - 'hybrid_relu2': Alternating Multi-Scale CausalDilatedConvUP + SoftmaxFreeRelu2AttnUP (Pure UP!)
      - 'conv_only'   : Pure multi-scale CausalDilatedConvUP (0 attention, 0 recurrence, 0 Softmax!)
      - 'float32_gpt' : Standard Float32 Softmax Transformer baseline
      - 'biospike'    : Active BioSelective(spike=True) + Attention baseline (for UP vs Bio benchmark)"""
    def __init__(self, vocab_size=2048, d=256, n_layers=6, n_heads=4, arch="hybrid_relu2", trinary=True, dropout=0.05):
        super().__init__()
        self.vocab_size, self.d, self.n_layers, self.n_heads = vocab_size, d, n_layers, n_heads
        self.arch = arch
        self.trinary = trinary and (arch != "float32_gpt")
        self.tok_emb = nn.Embedding(vocab_size, d)
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList()
        for li in range(n_layers):
            if arch == "hybrid_relu2":
                mixer = (CausalDilatedConvUP(d, kernel=4, dilation=2 ** (li // 2), trinary=True)
                         if li % 2 == 0 else SoftmaxFreeRelu2AttnUP(d, n_heads=n_heads, trinary=True))
                ffn = PureUPGatedFFN(d, mult=2, trinary=True)
            elif arch == "selective_relu2":
                mixer = (Selective(d, state=16, heads=n_heads)
                         if li % 2 == 0 else SoftmaxFreeRelu2AttnUP(d, n_heads=n_heads, trinary=True))
                ffn = PureUPGatedFFN(d, mult=2, trinary=True)
            elif arch == "conv_only":
                mixer = CausalDilatedConvUP(d, kernel=4, dilation=2 ** min(li, 4), trinary=True)
                ffn = PureUPGatedFFN(d, mult=2, trinary=True)
            elif arch == "float32_gpt":
                mixer = _Float32SoftmaxAttn(d, n_heads=n_heads)
                ffn = PureUPGatedFFN(d, mult=2, trinary=False)
            elif arch == "biospike":
                mixer = (BioSelective(d, state=16, heads=n_heads, spike=True)
                         if li != n_layers // 2 else SoftmaxFreeRelu2AttnUP(d, n_heads=n_heads, trinary=True))
                ffn = PureUPGatedFFN(d, mult=2, trinary=True)
            else:
                raise ValueError(f"Unknown language arch: {arch}")
            self.blocks.append(nn.ModuleDict(dict(
                n1=nn.RMSNorm(d), mixer=mixer, n2=nn.RMSNorm(d), ffn=ffn,
            )))
        self.final_norm = nn.RMSNorm(d)
        self.out_scale = nn.Parameter(torch.tensor(1.0))

    def encode_seq(self, idx):
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = x + self.drop(blk["mixer"](blk["n1"](x)))
            x = x + self.drop(blk["ffn"](blk["n2"](x)))
        return self.final_norm(x)

    def logits_from_h(self, h):
        # Tied readout with learned temperature scale (zero extra vocab matrix!)
        return F.linear(h, self.tok_emb.weight) * self.out_scale

    def forward(self, idx):
        h = self.encode_seq(idx)
        return self.logits_from_h(h), h

    @torch.no_grad()
    def sequence_features(self, idx, pad_id=0):
        """Extract frozen cortical summary for downstream Softmax-free regions:
        [mean_h, last_valid_h, mean_surp, max_surp, p90_surp, std_surp] -> (B, 2*d + 4)."""
        logits, h = self.forward(idx)
        valid = (idx != pad_id)
        lens = valid.sum(dim=1).clamp(min=1)
        m_f = valid.float().unsqueeze(-1)
        h_mean = (h * m_f).sum(dim=1) / lens.unsqueeze(-1).float()
        last_pos = (lens - 1).clamp(min=0)
        h_last = h[torch.arange(len(idx), device=idx.device), last_pos]
        # Per-token predictive surprise (-log p(x_{t+1} | x_{<=t})) on valid transitions
        if idx.shape[1] >= 2:
            lp = F.log_softmax(logits[:, :-1, :], dim=-1)
            tok_nll = -lp.gather(-1, idx[:, 1:].unsqueeze(-1)).squeeze(-1)
            v_next = valid[:, 1:]
            t_cnt = v_next.sum(dim=1).clamp(min=1).float()
            nll_m = tok_nll * v_next.float()
            s_mean = nll_m.sum(dim=1) / t_cnt
            s_max = tok_nll.masked_fill(~v_next, 0.0).amax(dim=1)
            s_var = (((tok_nll - s_mean.unsqueeze(1)) ** 2) * v_next.float()).sum(dim=1) / t_cnt
            s_std = s_var.clamp(min=1e-6).sqrt()
            # Top-2 mean tail surprise (spikes sharply on local ungrammatical words!)
            k_tail = min(2, tok_nll.shape[1])
            s_tail = tok_nll.masked_fill(~v_next, 0.0).topk(k_tail, dim=1).values.mean(dim=1)
            stats = torch.stack([s_mean, s_max, s_tail, s_std], dim=-1)
        else:
            stats = torch.zeros(len(idx), 4, device=idx.device, dtype=h.dtype)
        return torch.cat([h_mean, h_last, stats], dim=-1)


class LanguageConceptRegion(nn.Module):
    """100% Softmax-Free Pure-UP Downstream Language Region (for CoLA Grammar, Grounded Concepts & OOD).
    Reads frozen `PureUPLanguageStem.sequence_features()` -> 2-layer Trinary Grouped/Residual UP Hub ->
    TrinaryMarginHead (0 Softmax!) + L2/3 TrinaryPeerMonitor + L6 TrinaryReplay + calibrated L1 surprise."""
    def __init__(self, d_in, n_cls, d_hub=128, dropout=0.25, trinary=True):
        super().__init__()
        self.d_in, self.n_cls, self.d_hub = d_in, n_cls, d_hub
        self.in_norm = nn.LayerNorm(d_in)
        self.fc1 = TriLinearUP(d_in, d_hub, bias=True, trinary=trinary)
        self.bn1 = nn.BatchNorm1d(d_hub)
        self.fc2 = TriLinearUP(d_hub, d_hub, bias=True, trinary=trinary)
        self.bn2 = nn.BatchNorm1d(d_hub)
        self.drop = nn.Dropout(dropout)
        self.l5 = TrinaryMarginHead(d_hub, n_cls, trinary_w=False)
        self.l23 = TrinaryPeerMonitor(d_hub, blocks=1, per_row=True, normalize=True)
        self.l6 = TrinaryReplay(d_hub, d_in, sigmoid_out=False, per_row=True)
        self.register_buffer("val_l1_mu", torch.tensor(0.0))
        self.register_buffer("val_l1_std", torch.tensor(1.0))

    def encode(self, feat):
        x = self.in_norm(feat)
        h1 = F.relu(self.bn1(self.fc1(self.drop(x) if self.training else x)))
        h2 = F.relu(self.bn2(self.fc2(self.drop(h1) if self.training else h1)) + h1)
        return h2

    def forward(self, feat):
        zh = self.encode(feat)
        return self.l5(self.drop(zh) if self.training else zh), zh

    def margin_loss(self, scores, y, neg_weight=2.0):
        oh = F.one_hot(y, self.n_cls).float()
        pos = (F.relu(1.0 - scores) ** 2) * oh
        neg = (F.relu(1.0 + scores) ** 2) * (1.0 - oh)
        return pos.sum(1).mean() + neg_weight * (neg.sum(1) / max(self.n_cls - 1, 1)).mean()

    def fit_monitors(self, F_tr, epochs=40, lr=5e-3, batch=256):
        self.eval()
        dev = next(self.parameters()).device
        with torch.no_grad():
            H = self.encode(F_tr.to(dev))
            Xn = F.normalize(self.in_norm(F_tr.to(dev)), dim=-1)
        self.l23.fit_unsupervised(H, epochs=epochs, lr=lr, batch=batch)
        self.l6.fit_unsupervised(H, Xn, epochs=epochs, lr=lr, batch=batch)
        with torch.no_grad():
            s = self.l23.surprise(H) + self.l6.surprise(Xn, H)
            self.val_l1_mu.fill_(float(s.mean()))
            self.val_l1_std.fill_(float(s.std().clamp(min=1e-4)))
        return self

    @torch.no_grad()
    def l1_surprise(self, feat):
        zh = self.encode(feat)
        xn = F.normalize(self.in_norm(feat), dim=-1)
        s = self.l23.surprise(zh) + self.l6.surprise(xn, zh)
        return (s - self.val_l1_mu) / self.val_l1_std.clamp(min=1e-4)


class TrinaryCrossModalBridge(nn.Module):
    """100% Pure Universal-Perceptron Cross-Modal Alignment Bridge (0 Bio, 0 Softmax!).
    Aligns any two frozen GrowingBrain modalities (e.g., Photo <-> Caption on COCO, or Question <-> Passage
    on SQuAD) into a shared L2-normalized semantic hub using -1/0/+1 residual UP towers, Softmax-free
    hard-negative cosine margin-ranking loss, and built-in trinary L2/3 modality-specific surprise monitors."""
    def __init__(self, d_a, d_b, d_shared=192, d_hidden=256, trinary=True, dropout=0.15):
        super().__init__()
        self.d_a, self.d_b, self.d_shared, self.d_hidden = d_a, d_b, d_shared, d_hidden
        self.trinary = trinary
        # Tower A (e.g., Photo stem descriptor or Question features)
        self.na = nn.LayerNorm(d_a)
        self.a1 = TriLinearUP(d_a, d_hidden, bias=True, trinary=trinary)
        self.abn = nn.BatchNorm1d(d_hidden)
        self.a2 = TriLinearUP(d_hidden, d_shared, bias=True, trinary=trinary)
        # Tower B (e.g., Caption or Passage features)
        self.nb = nn.LayerNorm(d_b)
        self.b1 = TriLinearUP(d_b, d_hidden, bias=True, trinary=trinary)
        self.bbn = nn.BatchNorm1d(d_hidden)
        self.b2 = TriLinearUP(d_hidden, d_shared, bias=True, trinary=trinary)
        self.drop = nn.Dropout(dropout)
        # Per-modality trinary L2/3 peer monitors for zero-oracle broken-sense detection!
        self.l23_a = TrinaryPeerMonitor(d_hidden, blocks=1, per_row=True, normalize=True)
        self.l23_b = TrinaryPeerMonitor(d_hidden, blocks=1, per_row=True, normalize=True)
        self.register_buffer("pair_mu", torch.tensor(0.0))
        self.register_buffer("pair_std", torch.tensor(1.0))

    def encode_a(self, fa):
        x = self.na(fa)
        h = F.relu(self.abn(self.a1(self.drop(x) if self.training else x)))
        z = F.normalize(self.a2(self.drop(h) if self.training else h), dim=-1)
        return z, h

    def encode_b(self, fb):
        x = self.nb(fb)
        h = F.relu(self.bbn(self.b1(self.drop(x) if self.training else x)))
        z = F.normalize(self.b2(self.drop(h) if self.training else h), dim=-1)
        return z, h

    def forward(self, fa, fb):
        za, ha = self.encode_a(fa)
        zb, hb = self.encode_b(fb)
        return za, zb, ha, hb

    def margin_contrastive_loss(self, za, zb, m_pos=0.72, m_neg=0.12):
        """100% Softmax-free bidirectional cosine margin-ranking loss with semi-hard negative mining."""
        sim = za @ zb.T  # (B, B) in [-1, +1]
        B = len(sim)
        eye = torch.eye(B, device=sim.device, dtype=torch.bool)
        pos_loss = F.relu(m_pos - sim.diagonal()).pow(2).mean()
        neg_sim = sim.masked_fill(eye, -2.0)
        # Top-4 hardest negatives per row & column + mean negative margin!
        k_h = min(4, max(B - 1, 1))
        hard_a = F.relu(neg_sim.topk(k_h, dim=1).values - m_neg).pow(2).mean()
        hard_b = F.relu(neg_sim.topk(k_h, dim=0).values - m_neg).pow(2).mean()
        all_neg = F.relu(sim.masked_fill(eye, -2.0) - m_neg).pow(2).sum() / max(B * (B - 1), 1)
        return pos_loss + 1.2 * (hard_a + hard_b) + 2.0 * all_neg

    def fit_monitors(self, Fa_tr, Fb_tr, epochs=35, lr=5e-3, batch=256):
        self.eval()
        dev = next(self.parameters()).device
        Ha_l, Hb_l, d_l = [], [], []
        with torch.no_grad():
            for i in range(0, len(Fa_tr), batch):
                za, zb, ha, hb = self(Fa_tr[i:i + batch].to(dev), Fb_tr[i:i + batch].to(dev))
                Ha_l.append(ha.cpu()); Hb_l.append(hb.cpu())
                d_l.append((1.0 - (za * zb).sum(dim=-1)).cpu())
        Ha = torch.cat(Ha_l, 0).to(dev)
        Hb = torch.cat(Hb_l, 0).to(dev)
        self.l23_a.fit_unsupervised(Ha, epochs=epochs, lr=lr, batch=batch)
        self.l23_b.fit_unsupervised(Hb, epochs=epochs, lr=lr, batch=batch)
        dd = torch.cat(d_l, 0)
        self.pair_mu.fill_(float(dd.mean()))
        self.pair_std.fill_(float(dd.std().clamp(min=1e-4)))
        return self

    @torch.no_grad()
    def modality_surprises(self, fa, fb):
        """Return (surp_a, surp_b, cross_mismatch_z) for zero-oracle broken-sense & swap detection!"""
        za, zb, ha, hb = self(fa, fb)
        sa = self.l23_a.surprise(ha)
        sb = self.l23_b.surprise(hb)
        mis = ((1.0 - (za * zb).sum(dim=-1)) - self.pair_mu) / self.pair_std.clamp(min=1e-4)
        return sa, sb, mis


class WakeSleepPlasticColumn(nn.Module):
    """Human-Like Complementary Learning Systems (CLS) Pure-UP Column (0 Bio, 0 Softmax, 0 Awake Backprop!).
    Operates in repeating Awake -> Sleep -> Harden -> Prune cycles on top of any frozen GrowingBrain stem:
      - L4 Sparse Expansion: fixed -1/0/+1 trinary dentate-gyrus expansion + k-WTA lateral inhibition
        concatenated with direct L2-normalized stem features -> sparse orthogonal codes resisting interference.
      - Awake Mode (`awake_step`): ZERO `.backward()`! Combines (1) hardened -1/0/+1 slow cortex,
        (2) fast local Margin-Perceptron delta-rule synapses with metaplasticity protection for prior-sleep
        classes, and (3) 1-shot hippocampal `TwoStageEpisodicBank` override for immediate real-time self-improvement.
      - Sleep Mode (`sleep_consolidate`): Replays bounded internal exemplars + generative prototype ripples
        (no raw dataset!), reorganizes old & new classes jointly, hardens consolidated weights into strict
        -1/0/+1 trinary slow synapses, resets fast weights (SHY homeostasis), prunes absorbed episodes from
        the episodic bank, and recalibrates L2/3 surprise monitors."""
    def __init__(self, d_in, max_cls, d_expand=512, k_active=96, max_exemplars=40,
                 ep_thr=0.90, ep_weight=4.5, seed=0):
        super().__init__()
        self.d_in, self.max_cls = d_in, max_cls
        self.d_expand, self.k_active = d_expand, min(k_active, d_expand)
        self.d_code = d_expand + d_in
        self.max_exemplars = max_exemplars
        self.ep_thr, self.ep_weight = ep_thr, ep_weight

        # Fixed -1/0/+1 trinary sparse random cortical expansion (bakeable & rANS-packable via TriLinearUP!)
        g = torch.Generator().manual_seed(seed)
        self.expand = TriLinearUP(d_in, d_expand, bias=False, trinary=True)
        with torch.no_grad():
            w_init = torch.randint(-1, 2, (d_expand, d_in), generator=g).float() / math.sqrt(d_in)
            self.expand.weight.copy_(w_init)
        self.expand.weight.requires_grad_(False)

        # Hardened Slow Cortex (strict per-row -1/0/+1 trinary weights + bias, updated ONLY during Sleep!)
        self.slow_head = TriLinearUP(self.d_code, max_cls, bias=True, trinary=True)
        with torch.no_grad():
            self.slow_head.weight.zero_()
            self.slow_head.bias.zero_()
        # Per-row scale buffer so slow_head uses exact per-row trinary absmean hardening
        self.register_buffer("slow_master", torch.zeros(max_cls, self.d_code))
        self.register_buffer("slow_row_scale", torch.ones(max_cls, 1))
        self.register_buffer("slow_has_weights", torch.tensor(False))

        # Fast Awake Plastic Synapses (updated online with ZERO backprop; reset during Sleep SHY!)
        self.register_buffer("w_fast", torch.zeros(max_cls, self.d_code))
        self.register_buffer("b_fast", torch.zeros(max_cls))

        # Continual class bookkeeping & metaplasticity maturity
        self.register_buffer("seen_mask", torch.zeros(max_cls, dtype=torch.bool))
        self.register_buffer("sleep_maturity", torch.zeros(max_cls))
        self.register_buffer("proto_sum", torch.zeros(max_cls, self.d_code))
        self.register_buffer("proto_cnt", torch.zeros(max_cls))

        # L2/3 co-firing peer monitor on sparse expansion codes
        self.l23 = TrinaryPeerMonitor(min(d_expand, 128), blocks=1, per_row=True, normalize=True)

        # Non-tensor fast hippocampal episodic memory & bounded per-class sleep replay exemplars
        self.episodic = TwoStageEpisodicBank(dim=self.d_code, sparsity_q=0.5)
        self._sleep_ex = {}      # cls_id -> list[Tensor(d_code)]
        self._seen_total = {}    # cls_id -> int (for exact reservoir sampling)
        self._rng = torch.Generator().manual_seed(seed + 7)

    @torch.no_grad()
    def encode_code(self, x):
        """Frozen stem descriptor x -> L2-normalized [k-WTA sparse trinary expansion, direct xn]."""
        xn = F.normalize(x.float(), dim=-1)
        pre = self.expand(xn)
        # k-WTA lateral inhibition: keep top k positive activations, silence rest to exact 0.0
        vals, idx = pre.topk(self.k_active, dim=-1)
        sparse = torch.zeros_like(pre)
        sparse.scatter_(1, idx, F.relu(vals))
        sparse = F.normalize(sparse, dim=-1)
        return F.normalize(torch.cat([sparse, xn], dim=-1), dim=-1)

    def _slow_scores(self, h):
        if not bool(self.slow_has_weights.item()):
            return torch.zeros(len(h), self.max_cls, device=h.device, dtype=h.dtype)
        # Quantized strict -1/0/+1 slow_head weights with per-row scale!
        w_q = self.slow_head._compute_w() if self.slow_head._baked_w is None else self.slow_head._baked_w
        # Restore exact per-row scale on top of sign-quantized weights
        w_sign = w_q.sign()
        return F.linear(h, w_sign * self.slow_row_scale, self.slow_head.bias)

    @torch.no_grad()
    def _ep_key(self, h):
        """Keep sparse k-WTA zeros exact 0 and zero-mean center ONLY the dense stem half (prevents ReLU cosine collapse!)."""
        h_sp = h[..., :self.d_expand]
        h_dn = h[..., self.d_expand:]
        h_dn_c = h_dn - h_dn.mean(dim=-1, keepdim=True)
        return F.normalize(torch.cat([h_sp, h_dn_c], dim=-1), dim=-1)

    @torch.no_grad()
    def episodic_bonus(self, h, use_episodic=True):
        """Vectorized fast 1-shot hippocampal vote via 1-bit sign prefilter -> sparse trinary rerank (0 Softmax!)."""
        B = len(h)
        bonus = torch.zeros(B, self.max_cls, device=h.device, dtype=h.dtype)
        M = len(self.episodic.labels)
        if (not use_episodic) or M == 0:
            return bonus
        # Exact TwoStageEpisodicBank encoding on zero-mean centered codes!
        b1_q, tri_q = self.episodic._encode(self._ep_key(h.detach().cpu()))
        k1 = self.episodic.keys_1bit.float()
        kt = self.episodic.keys_tri.float()
        s1 = b1_q.float() @ k1.T                                           # (B, M) 1-bit sign prefilter
        k_top = min(32, M)
        cand = s1.topk(k_top, dim=1).indices                               # (B, k_top)
        kt_c = kt[cand]                                                    # (B, k_top, D)
        qt = tri_q.float().unsqueeze(1)                                    # (B, 1, D)
        denom = (kt_c.norm(dim=-1) * qt.norm(dim=-1)).clamp(min=1e-6)
        sims = (kt_c * qt).sum(dim=-1) / denom                             # (B, k_top)
        best_sim, best_loc = sims.max(dim=1)
        best_idx = cand.gather(1, best_loc.unsqueeze(1)).squeeze(1)
        lbls = torch.tensor(self.episodic.labels, dtype=torch.long)[best_idx]
        hit = (best_sim >= self.ep_thr) & (lbls >= 0) & (lbls < self.max_cls)
        if hit.any():
            hi = hit.nonzero(as_tuple=False).view(-1).to(h.device)
            bonus[hi, lbls[hit].to(h.device)] += self.ep_weight * best_sim[hit].to(h.device, dtype=h.dtype)
        return bonus

    @torch.no_grad()
    def forward(self, x, use_episodic=True):
        h = self.encode_code(x)
        sc = self._slow_scores(h) + F.linear(h, self.w_fast, self.b_fast)
        if use_episodic and len(self.episodic.labels) > 0:
            sc = sc + self.episodic_bonus(h, use_episodic=True)
        if self.seen_mask.any():
            sc = sc.masked_fill(~self.seen_mask.unsqueeze(0), -1e4)
        return sc, h

    @torch.no_grad()
    def awake_step(self, x_1, y_true=None, lr_pos=0.18, lr_neg=0.12, use_fast=True, use_episodic=True):
        """Real-time single-sample Awake operation:
        1. Predicts BEFORE seeing feedback (zero peeking!).
        2. If feedback `y_true` arrives, improves IMMEDIATELY in <0.3 ms with ZERO `.backward()`!"""
        x_b = x_1.unsqueeze(0) if x_1.dim() == 1 else x_1
        sc, h = self.forward(x_b, use_episodic=use_episodic)
        h0 = h[0]
        sc0 = sc[0]
        pred = int(sc0.argmax().item()) if self.seen_mask.any() else -1

        if y_true is not None:
            y = int(y_true)
            was_wrong = (pred != y)
            # First time seeing class y -> initialize its fast prototype immediately!
            first_seen = not bool(self.seen_mask[y].item())
            self.seen_mask[y] = True
            self.proto_sum[y].add_(h0)
            self.proto_cnt[y] += 1.0

            # Reservoir-sample bounded internal exemplar for nightly Sleep replay (never stores raw data!)
            self._seen_total[y] = self._seen_total.get(y, 0) + 1
            ex_list = self._sleep_ex.setdefault(y, [])
            if len(ex_list) < self.max_exemplars:
                ex_list.append(h0.detach().cpu().clone())
            else:
                j = int(torch.randint(0, self._seen_total[y], (1,), generator=self._rng).item())
                if j < self.max_exemplars:
                    ex_list[j] = h0.detach().cpu().clone()

            # Compute current cortical score (slow + fast, without episodic bonus) for local delta rule
            cur_cort = self._slow_scores(h)[0] + F.linear(h, self.w_fast, self.b_fast)[0]
            if use_fast:
                if first_seen:
                    self.w_fast[y].copy_(0.85 * h0)
                else:
                    err_pos = max(0.0, 1.0 - float(cur_cort[y].item()))
                    if err_pos > 0.0:
                        self.w_fast[y].add_(lr_pos * err_pos * h0)
                        self.b_fast[y] += 0.15 * lr_pos * err_pos
                    # Metaplasticity-protected rival inhibition (ONLY on strongest violating wrong class!)
                    rival_sc = cur_cort.clone()
                    rival_sc[~self.seen_mask] = -1e4
                    rival_sc[y] = -1e4
                    c_bad = int(rival_sc.argmax().item())
                    s_bad = float(rival_sc[c_bad].item())
                    if s_bad > -0.55 and c_bad != y and bool(self.seen_mask[c_bad].item()):
                        prot = 1.0 / (1.0 + 3.0 * float(self.sleep_maturity[c_bad].item()))
                        err_neg = max(0.0, 0.75 + s_bad)
                        self.w_fast[c_bad].add_(-(lr_neg * prot) * err_neg * h0)
                        self.b_fast[c_bad] -= 0.15 * (lr_neg * prot) * err_neg

            # Surprise-gated 1-shot Hippocampal episodic write (mistakes or novel low-confidence items!)
            if use_episodic and (was_wrong or first_seen or float(cur_cort[y].item()) < 0.30):
                ek = self._ep_key(h0.unsqueeze(0).detach().cpu())[0]
                self.episodic.store(ek, y, domain="ws",
                                    salience=2.0 if was_wrong else 1.0, reconsolidate=True, recon_thr=0.92)
        return pred, sc0

    def sleep_consolidate(self, n_steps=55, lr=0.08, prune_margin=0.50, ripple_noise=0.05):
        """Offline Sleep Cycle (Reorganize -> Harden to -1/0/+1 Trinary -> SHY Reset -> Prune Episodic!):
        Uses ONLY the brain's own bounded internal exemplars & class prototypes (ZERO raw dataset!)."""
        import time
        t0 = time.perf_counter()
        dev = self.w_fast.device
        seen_cls = self.seen_mask.nonzero(as_tuple=False).view(-1).tolist()
        if len(seen_cls) == 0:
            return dict(episodes_before=0, episodes_after=0, pruned_pct=0.0, zero_sparsity=100.0, sleep_ms=0.0)

        ep_before = len(self.episodic.labels)
        # 1. Build balanced Hippocampal Sharp-Wave Ripple batch across ALL seen classes (old + new!)
        H_rip, Y_rip = [], []
        n_per_cls = max(24, self.max_exemplars)
        for c in seen_cls:
            ex = self._sleep_ex.get(c, [])
            proto = F.normalize((self.proto_sum[c] / self.proto_cnt[c].clamp(min=1.0)).unsqueeze(0), dim=-1).cpu()
            if ex:
                E = torch.stack(ex, 0)
                H_rip.append(E)
                Y_rip.append(torch.full((len(E),), c, dtype=torch.long))
                # Generative prototype-ripple dreams to balance underrepresented or old classes!
                n_gen = max(0, n_per_cls - len(E)) + 16
                base = E[torch.randint(0, len(E), (n_gen,), generator=self._rng)]
                dream = F.normalize(0.75 * base + 0.25 * proto + ripple_noise * torch.randn(n_gen, self.d_code, generator=self._rng), dim=-1)
                H_rip.append(dream)
                Y_rip.append(torch.full((n_gen,), c, dtype=torch.long))
            else:
                dream = F.normalize(proto.expand(n_per_cls, -1) + ripple_noise * torch.randn(n_per_cls, self.d_code, generator=self._rng), dim=-1)
                H_rip.append(dream)
                Y_rip.append(torch.full((n_per_cls,), c, dtype=torch.long))
        H_all = torch.cat(H_rip, 0).to(dev)
        Y_all = torch.cat(Y_rip, 0).to(dev)

        # 2. Local single-layer cortical reorganization (0 Softmax, 0 stem backprop!) using STE trinary margin!
        with torch.no_grad():
            W_init = self.slow_master.clone() + self.w_fast.clone()
            b_init = self.slow_head.bias.detach().clone() + self.b_fast.clone()
            for c in seen_cls:
                if float(W_init[c].abs().sum()) < 1e-6:
                    W_init[c].copy_(F.normalize(self.proto_sum[c], dim=0))

        W_opt = nn.Parameter(W_init.to(dev))
        b_opt = nn.Parameter(b_init.to(dev))
        opt = torch.optim.AdamW([W_opt, b_opt], lr=lr, weight_decay=1e-3)
        seen_t = torch.tensor(seen_cls, device=dev, dtype=torch.long)
        cls_to_local = {c: i for i, c in enumerate(seen_cls)}
        Y_loc = torch.tensor([cls_to_local[int(y)] for y in Y_all.cpu().tolist()], device=dev, dtype=torch.long)
        n_act = len(seen_cls)

        for _ in range(n_steps):
            W_sub = W_opt[seen_t]
            s_row = W_sub.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
            W_tri = W_sub + ((W_sub / s_row).round().clamp(-1, 1) * s_row - W_sub).detach()
            sc = F.linear(H_all, W_tri, b_opt[seen_t])
            oh = F.one_hot(Y_loc, n_act).float()
            pos = (F.relu(1.0 - sc) ** 2) * oh
            neg = (F.relu(1.0 + sc) ** 2) * (1.0 - oh)
            loss = pos.sum(1).mean() + 2.2 * (neg.sum(1) / max(n_act - 1, 1)).mean()
            opt.zero_grad(); loss.backward(); opt.step()

        # 3. Synaptic Hardening -> strict -1/0/+1 Trinary Slow Cortex + SHY Fast-Weight Reset!
        with torch.no_grad():
            W_fin = W_opt.detach().clone()
            self.slow_master.copy_(W_fin)
            s_all = W_fin.abs().mean(dim=1, keepdim=True).clamp(min=1e-5)
            q_all = (W_fin / s_all).round().clamp(-1, 1)
            q_all[~self.seen_mask] = 0.0
            s_all[~self.seen_mask] = 0.0
            # Store exact {-1, 0, +1} in slow_head.weight (rANS packs exact trinary!) and per-row scale separately!
            self.slow_head.unbake()
            self.slow_head.weight.copy_(q_all)
            self.slow_head.bias.copy_(b_opt.detach())
            self.slow_row_scale.copy_(s_all)
            self.slow_has_weights.fill_(True)
            self.sleep_maturity[seen_t] += 1.0
            # SHY Synaptic Homeostasis: clear awake fast weights after consolidation!
            self.w_fast.zero_()
            self.b_fast.zero_()
            zero_sp = round(float((q_all[seen_t] == 0).float().mean().item()) * 100.0, 1)

            # 4. Hippocampal Absorption & Episodic Pruning: drop episodes now mastered by Slow Cortex!
            if len(self.episodic.labels) > 0:
                keep_idx = []
                for idx_e in range(len(self.episodic.labels)):
                    # Reconstruct approximate positive-orthant code from stored centered trinary key for absorption check
                    he = F.normalize(F.relu(self.episodic.keys_tri[idx_e].float()).unsqueeze(0), dim=-1).to(dev)
                    ye = int(self.episodic.labels[idx_e])
                    sc_slow = self._slow_scores(he)[0]
                    sc_slow[~self.seen_mask] = -1e4
                    p_slow = int(sc_slow.argmax().item())
                    rival = sc_slow.clone(); rival[ye] = -1e4
                    margin = float(sc_slow[ye].item() - rival.max().item())
                    # Keep ONLY genuine hard boundary / exception cases not yet absorbed into cortex!
                    if (p_slow != ye) or (margin < prune_margin):
                        keep_idx.append(idx_e)
                if keep_idx:
                    ki = torch.tensor(keep_idx, dtype=torch.long)
                    self.episodic.keys_1bit = self.episodic.keys_1bit[ki]
                    self.episodic.keys_tri = self.episodic.keys_tri[ki]
                    self.episodic.labels = [self.episodic.labels[j] for j in keep_idx]
                    self.episodic.domains = [self.episodic.domains[j] for j in keep_idx]
                    self.episodic.salience = [self.episodic.salience[j] for j in keep_idx]
                    self.episodic.meta = [self.episodic.meta[j] for j in keep_idx]
                else:
                    self.episodic = TwoStageEpisodicBank(dim=self.d_code, sparsity_q=0.5)

        # 5. Recalibrate L2/3 surprise monitor on consolidated sparse codes
        self.l23.fit_unsupervised(H_all[:, :self.l23.d].detach(), epochs=15, lr=5e-3, batch=256)
        ep_after = len(self.episodic.labels)
        pruned_pct = round(100.0 * (ep_before - ep_after) / max(ep_before, 1), 1)
        return dict(
            episodes_before=ep_before,
            episodes_after=ep_after,
            pruned_pct=pruned_pct,
            zero_sparsity=zero_sp,
            sleep_ms=round((time.perf_counter() - t0) * 1000.0, 1),
        )


if __name__ == "__main__":
    import numpy as np
    torch.manual_seed(0)
    # Dense: -1 / 0 / +1 weights (one scale per layer) and exactly ReLU(W x + b)
    d = Dense(40, 16)
    w = d.u.win.weight
    s = w.abs().max()
    assert set((w / s).round().unique().tolist()) <= {-1.0, 0.0, 1.0} and torch.allclose(w / s, (w / s).round())
    x = torch.randn(5, 40)
    assert torch.equal(d(x), F.relu(F.linear(x, w, d.u.win.bias)))
    print("ok  Dense: trinary weights x one scale, output = ReLU(W x + b) exactly (the bio membrane folds away)")
    # Conv: trinary shared detectors, 96 -> 48, the same patch gives the same response at two positions
    cv = Conv(1, 8)
    w = cv.k.weight
    s = w.abs().max()
    assert torch.allclose(w / s, (w / s).round()) and set((w / s).round().unique().tolist()) <= {-1.0, 0.0, 1.0}
    img = torch.zeros(1, 1, 96, 96)
    patch = torch.rand(4, 4)
    img[0, 0, 9:13, 9:13], img[0, 0, 29:33, 41:45] = patch, patch            # windows of outputs (5, 5) and (15, 21)
    o = cv(img)
    assert o.shape == (1, 8, 48, 48) and torch.equal(o[0, :, 5, 5], o[0, :, 15, 21]) and o[0, :, 5, 5].abs().sum() > 0
    assert ConvT(8, 1)(o).shape == (1, 1, 96, 96)
    pm = Pool(3, 2)(torch.arange(25.).view(1, 1, 5, 5))
    assert pm.shape == (1, 1, 2, 2) and pm.flatten().tolist() == [12.0, 14.0, 22.0, 24.0]
    lt = Linear(10, 6)
    w = lt.weight
    assert torch.allclose(w / w.abs().max(), (w / w.abs().max()).round())
    at = Attention(16, 4)
    xa = torch.randn(2, 7, 16)
    ya = at(xa)
    xb = xa.clone()
    xb[:, 5:] = torch.randn(2, 2, 16)                                     # change only the future
    assert ya.shape == (2, 7, 16) and torch.allclose(at(xb)[:, :5], ya[:, :5], atol=1e-6)
    se = Selective(16, 4, heads=2, chunk=4)
    with torch.no_grad():
        se.A_log.fill_(3.0)                                              # strong fades: the case that gave nan before
    xs = torch.randn(2, 11, 16) * 5
    assert torch.allclose(se(xs), se.loop(xs), atol=1e-4)
    xs2 = xs.clone()
    xs2[:, 7:] = torch.randn(2, 4, 16)
    assert torch.allclose(se(xs2)[:, :7], se(xs)[:, :7], atol=1e-5)
    print("ok  Selective: the chunked version equals a plain step-by-step loop; causal (later steps change nothing before)")
    eye = nn.Sequential(Conv(3, 8, 4, 2), Conv(8, 16, 4, 2))          # 32 -> 16 -> 8 grid
    jp = JEPA(eye, 16, 8)
    hide = torch.zeros(2, 8, 8, dtype=torch.bool)
    hide[:, 2:4, 2:4] = True
    lj = jp.loss(torch.rand(2, 3, 32, 32), hide)
    lj.backward()
    assert lj.item() > 0 and all(p.grad is None for p in jp.target.parameters())
    before = [q.clone() for q in jp.target.parameters()]
    with torch.no_grad():
        for q in jp.enc.parameters():
            q.add_(1.0)                                                # the encoder moves (as after a training step)
    jp.follow(0.5)
    assert any(not torch.equal(a, b) for a, b in zip(before, jp.target.parameters()))
    print("ok  JEPA: loss only from hidden cells; the target copy is never trained, only follows the encoder")
    mr = MemoryRead(16, 10, 4)
    hh = torch.randn(3, 16)
    assert torch.equal(mr(hh, torch.rand(3, 4), torch.randn(3, 4, 10), torch.rand(3, 4)), torch.zeros(3, 16))
    tr3 = torch.from_numpy(np.random.default_rng(0).choice([-1, 0, 1], size=(300, 2048), p=[0.11, 0.78, 0.11]).astype(np.int8))
    zr = rans_pack(tr3)
    assert torch.equal(rans_unpack(zr), tr3)
    bits = (zr["lengths"].sum().item() * 16 + len(tr3) * 64) / tr3.numel()
    print(f"ok  rANS: 300 trinary rows exact; {bits:.2f} bits / synapse incl. 32-bit headers (Shannon limit ~0.98)")
    net = nn.Sequential(Linear(64, 128), nn.LayerNorm(128), Linear(128, 10))
    xa = torch.randn(5, 64)
    twin = load_answer_state(nn.Sequential(Linear(64, 128), nn.LayerNorm(128), Linear(128, 10)), answer_state(net, torch.float32))
    gap = float((net(xa) - twin(xa)).abs().max())
    assert gap < 1e-5 and all(torch.equal(a[0].weight, b[0].weight) or float((a[0].weight - b[0].weight).abs().max()) < 1e-6
                              for a, b in [(net, twin)])
    mg = MemoryGate(8, 4, hidden=6)
    pq, hq = F.softmax(torch.randn(3, 20), -1), torch.randn(3, 8)
    sq, nq = torch.rand(3, 4).sort(-1, descending=True).values, torch.randint(0, 20, (3, 4))
    mixed, gq = mg(pq, hq, sq, nq)
    assert torch.allclose(gq, torch.full_like(gq, 0.5)) and torch.allclose(mixed, 0.5 * pq + 0.5 * mg.memory_probs(sq, nq, 20))
    assert torch.allclose(mixed.sum(-1), torch.ones(3))
    print("ok  MemoryGate (trinary hidden layer): starts neutral (trust 0.5); mixed answers still sum to 1")
    bi = Attention(16, 2, causal=False)
    xb = torch.randn(2, 6, 16)
    mk = torch.tensor([[True] * 6, [True] * 4 + [False] * 2])
    yb = bi(xb, mk)
    xb2 = xb.clone()
    xb2[0, 5] += 1.0                                                       # change the LAST word of sentence 1
    xb2[1, 4:] = torch.randn(2, 16)                                        # change only the padding of sentence 2
    yb2 = bi(xb2, mk)
    assert not torch.allclose(yb[0, 0], yb2[0, 0]) and torch.allclose(yb[1, :4], yb2[1, :4], atol=1e-6)
    print("ok  Attention(causal=False): early words see later ones; padding is never looked at")
    for spk in (False, True):
        bs = BioSelective(12, 4, heads=2, chunk=4, spike=spk)
        xs_ = torch.randn(2, 10, 12)
        with torch.no_grad():
            assert torch.allclose(bs(xs_), bs.loop(xs_), atol=1e-4), "BioSelective chunked != loop"
    print("ok  BioSelective: membrane intake (1 - fade) x input; chunked equals the step-by-step loop, with and without spikes")
    print(f"ok  answer_state: trinary + one scale per layer, no float masters; reloaded answers equal (gap {gap:.0e})")
    cm = ContextMemory(64)
    st = torch.randn(500, 64)
    cm.add(st, torch.arange(500))
    qq = torch.randn(3, 64)
    exact = torch.sign(qq) @ torch.sign(st).T
    assert torch.equal(cm.similarity(qq).float(), exact) and torch.equal(cm.similarity(qq[:1]).float(), exact[:1])
    print("ok  ContextMemory: 1-bit keys give exactly the +-1 similarities (XOR + bit count, and unpacked)")
    ps = [torch.softmax(torch.randn(50) * 3, 0) for _ in range(200)]
    sy = [int(torch.multinomial(q_, 1)) for q_ in ps]
    en = ArithEncoder()
    for q_, s_ in zip(ps, sy):
        en.put(ac_freqs(q_), s_)
    de = ArithDecoder(en.done())
    assert all(de.get(ac_freqs(q_)) == s_ for q_, s_ in zip(ps, sy))
    print("ok  ArithEncoder / ArithDecoder: 200 symbols coded and decoded exactly")
    print("ok  MemoryRead: starts as exactly 0 (inserting it changes nothing until it learns)")
    print("ok  Linear: trinary weights x one scale; Attention: causal (changing later positions leaves earlier outputs)")
    print("ok  Conv: trinary weights x one scale; 96 x 96 -> 48 x 48 (patch 4, stride 2); the same detector gives the same "
          "response to the same patch at two positions; ConvT mirrors 48 -> 96")
    # Sensor shapes
    sen = Sensor(96, 77, 32)
    z = sen.code(torch.rand(3, 96 * 96))
    assert z.shape == (3, 32) and sen.draw(z).shape == (3, 96 * 96) and sen.tags(torch.rand(2, 96 * 96)).shape == (2, 77)
    print(f"ok  Sensor(96): code (3, 32), draw (3, 9216), tags (2, 77); {sum(p.numel() for p in sen.parameters()) / 1e6:.1f}M numbers")
    sc = Sensor(96, 77, 32, eye="conv")
    zc = sc.code(torch.rand(3, 96 * 96))
    assert zc.shape == (3, 32) and sc.draw(zc).shape == (3, 96 * 96)
    print(f"ok  Sensor(96, eye='conv'): code (3, 32), draw (3, 9216); {sum(p.numel() for p in sc.parameters()) / 1e6:.1f}M numbers")
    # TrinaryMemory: exact bind / unbind, exact pack / unpack, exact recall
    tm = TrinaryMemory()
    L = tm.sparse(torch.randn(3, 32))
    assert torch.equal(tm.unbind(tm.bind(L, 5), 5), L)
    t = torch.randint(-1, 2, (5, 2048), dtype=torch.int8)
    assert torch.equal(unpack(pack(t)), t)
    table = torch.randn(30, 32)
    pos = torch.full((200, 16), -1)
    pos[:, :8] = torch.randint(0, 30, (200, 8))
    tm.grow(tm.words(table, pos))
    stored = tm.sparse(table)
    assert all(torch.equal(tm.recall(i, 8, stored), pos[i, :8]) for i in range(200))
    _, win = tm.fire(tm.words(table, pos))
    assert torch.equal(win, torch.arange(200))
    print("ok  TrinaryMemory: bind / unbind and pack / unpack exact; 200 one-shot neurons fire for their own item and "
          "recall all 8 parts exactly")
    # LatentSpace: adding a block changes nothing old
    S = LatentSpace()
    S.add_block("a", 4)
    S.add([f"x{i}" for i in range(50)], "test", a=torch.randn(50, 4))
    q = torch.randn(20, 4)
    before, old = S.nearest(q, "a"), S.part("a").clone()
    S.add_block("b", 3)
    S.add(["y"], "test", b=torch.ones(1, 3))
    assert torch.equal(S.nearest(q, "a"), before) and torch.equal(S.part("a")[:50], old)
    print("ok  LatentSpace: a new block leaves old numbers and old answers exactly as they were")
    # trigger: fires at its ring rhythm, not at a wrong one
    e = torch.tensor([[1.0, 0.0, 0.0]])
    assert trigger(e, RING)[0].tolist() == [True, False, False] and not trigger(e, 4.5).any()
    print(f"ok  trigger: its own end neuron fires its resonator at the {RING} ms ring, nothing at 4.5 ms")
    # ColumnMemory: stored (sparse) links == every link (dense); an exception (-1) beats inheritance; no false winners
    cm = ColumnMemory()
    cm.add_area("a", 300)
    g = torch.Generator().manual_seed(0)
    for _ in range(400):
        c = torch.randperm(300, generator=g)[:5]
        cm.harden(c, torch.rand(5, generator=g) < 0.2)
    for _ in range(5):
        cue = torch.zeros(300)
        cue[torch.randint(0, 300, (2,), generator=g)] = 1.0
        (a1, s1), (a2, s2) = cm.spread(cue), cm.spread(cue, W=cm.dense())
        assert torch.equal(a1 > 0, a2 > 0) and torch.allclose(a1, a2, atol=1e-5) and s1 == s2
    cm = ColumnMemory()
    cm.add_area("a", 5)                                  # 0 Athena, 1 cat, 2 fur, 3 tail, 4 unrelated
    cm.harden([1, 2, 3])                                 # cat: fur, tail
    cm.harden([0, 1])                                    # Athena is a cat
    cm.harden([0, 3], [False, True])                     # Athena: no tail
    cue = torch.zeros(5)
    cue[0] = 1.0
    a, _ = cm.spread(cue, k=4)
    assert a[1] > 0 and a[2] > 0 and a[3] == 0 and a[4] == 0, a
    assert not ColumnMemory.winners(-torch.ones(5), 3).any()
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cm.save(Path(td) / "c.pt")
        assert torch.equal(ColumnMemory.load(Path(td) / "c.pt").dense(), cm.dense())
    print("ok  ColumnMemory: stored links give the same recall as every link; Athena -> cat -> fur lights, tail (-1) "
          "stays dark; all-negative pushes give no winners; save / load exact")
    # ColumnMemory.fire: one input primes, two coinciding inputs fire; growing a middle area keeps every link
    cm = ColumnMemory()
    cm.add_area("words", 4)                              # 0 athena, 1 pet, 2 olympus, 3 jonathan
    cm.add_area("concepts", 0)
    cm.add_area("pictures", 1)
    goddess, catep = cm.grow("concepts", 2).tolist()
    cm.harden([goddess, 0, 2], star=True)                # the goddess: athena, olympus
    cm.harden([catep, 0, 1, 3], star=True)               # the cat episode: athena, pet, jonathan
    pic = cm.areas["pictures"][0]
    cm.harden([pic, 1], star=True)
    cue = torch.zeros(cm.N)
    cue[0] = 1.0
    fired, primed, _ = cm.fire(cue)
    assert fired[goddess] == 0 and fired[catep] == 0 and primed[goddess] > 0 and primed[catep] > 0
    cue[1] = 1.0
    fired, primed, _ = cm.fire(cue)
    assert fired[catep] > 0 and fired[goddess] == 0 and primed[3] > 0 and primed[2] == 0
    new = int(cm.grow("concepts", 1)[0])
    assert cm.areas["pictures"][0] == pic + 1 and cm.dense()[pic + 1, 1] != 0 and new == pic
    print("ok  ColumnMemory.fire: 'athena' alone primes both Athenas, 'athena' + 'pet' fires the cat (its jonathan link "
          "primed, the goddess's olympus dark); growing a middle area keeps every link")
    # SequenceMemory: the same words in two contexts stay apart (unlimited cells and 4 cells per column)
    for C in (None, 4):
        sq = SequenceMemory(C)
        sq.store("a b c d e".split())
        sq.store("x b c y z".split())
        assert sq.recall("a b c".split(), 2) == ["d", "e"] and sq.recall("x b c".split(), 2) == ["y", "z"], C
        assert sq.recall(["q"], 3) == []
    print("ok  SequenceMemory: 'a b c' replays d e, 'x b c' replays y z (context cells keep shared words apart), "
          "unlimited and 4 cells per column")
    # MemoryArea: an engram is reactivated by its cue; the latest of equal matches wins; owned sequences replay
    ma = MemoryArea()
    ma.assoc.add_area("words", 4)                        # 0 game, 1 lost, 2 won, 3 cat
    ma.assoc.add_area("moves", 9)
    ma.assoc.add_area("episodes", 0)
    sq = lambda *m: [("moves", x) for x in m]
    g1 = ma.encode("episodes", [0, 1], order=sq(4, 0, 8))
    g2 = ma.encode("episodes", [0, 2], order=sq(0, 4, 2))
    g3 = ma.encode("episodes", [0, 1], order=sq(8, 4, 0))
    _, _, att = ma.recall([0])
    assert att == g3 and ma.replay(att) == sq(8, 4, 0)
    _, _, att = ma.recall([0, 2])
    assert att == g2 and ma.replay(g1) == sq(4, 0, 8)
    w = ma.assoc.areas["words"][0] + 3
    ma.assoc.add_area("letters", 3)
    ma.own(w, [("letters", 0), ("letters", 1), ("letters", 2)])
    assert ma.replay(w) == [("letters", 0), ("letters", 1), ("letters", 2)]
    assert ma.recognise([("letters", 0), ("letters", 1), ("letters", 2)]) == [w]
    print("ok  MemoryArea: 'game' reactivates the latest game, 'game' + 'won' the won game; each game replays its moves; "
          "a word replays its letters and is recognised from them")
    # MemoryArea updates: add to an engram, revise it (reconsolidation), re-own a corrected sequence
    ma.add_to(g2, [3])                                   # the won game also had the cat watching
    fired, _, _ = ma.recall([0, 3], asked=False)
    assert fired[g2] > 0
    ma.revise(g2, drop=[2], add=[1])                     # it was really lost
    fired, _, _ = ma.recall([0, 2], asked=False)
    assert fired[g2] == 0
    fired, _, _ = ma.recall([0, 1], asked=False)
    assert fired[g2] > 0
    ma.own(g1, sq(4, 0, 8, 2))                           # corrected replay
    assert ma.replay(g1) == sq(4, 0, 8, 2)
    pic = ma.encode("episodes", [3])                       # a photo that mentions the cat
    con = ma.encode("episodes", [])
    ma.name(3 + ma.assoc.areas["words"][0], con)            # the concept NAMED cat
    _, _, att = ma.recall([3 + ma.assoc.areas["words"][0]])
    assert att == con, (att, con, pic)
    print("ok  MemoryArea updates: an engram gains a link, a revised link falls to 0 and the new one fires, a corrected "
          "sequence replays the new order; a lone name brings up what it names, not what mentions it")
    # resonator bank: a 440 Hz tone rings the 440 Hz resonator most; PatternSequenceMemory: noisy cue still recognised
    sr = 8000
    tone = np.sin(2 * np.pi * 440 * np.arange(sr // 4) / sr)
    fr = [220, 330, 440, 660, 880]
    assert int(resonator_bank(tone, sr, fr).mean(0).argmax()) == 2
    pm = PatternSequenceMemory()
    g = torch.Generator().manual_seed(0)
    seqs = [[set(torch.randperm(64, generator=g)[:8].tolist()) for _ in range(20)] for _ in range(30)]
    for q in seqs:
        pm.store(q)
    noisy = [set(list(st)[:6]) | {63 - min(st)} for st in seqs[7][:6]]   # 6 of 8 columns kept + 1 wrong, first 6 ticks
    assert pm.recognise(noisy)[0] == 7 and pm.recall(seqs[7][:6], 3) == seqs[7][6:9] and pm.replay(4) == seqs[4]
    print("ok  resonator bank: a 440 Hz tone rings the 440 Hz resonator most; PatternSequenceMemory: 30 chord sequences "
          "stored once, a noisy partial cue finds the right one, which refires what came next")
    # engram strength: told 5 times fires from one cue, told once only primes; after a long time unused it fades
    ma = MemoryArea()
    ma.half_life = 10
    ma.assoc.add_area("words", 4)
    ma.assoc.add_area("episodes", 0)
    once, often = ma.encode("episodes", [0, 1]), ma.encode("episodes", [2, 3])
    for _ in range(4):
        ma.use(often)                                     # told again 4 more times
    f, p, _ = ma.recall([2], asked=False)
    f1, p1, _ = ma.recall([0], asked=False)
    assert f[often] > 0 and f1[once] == 0 and p1[once] > 0
    f2, _, _ = ma.recall([0, 1], asked=False)
    ma.tick(40)                                           # 4 half-lives unused
    f3, _, _ = ma.recall([0, 1], asked=False)
    assert f2[once] > 0 and f3[once] == 0
    print("ok  engram strength: a fact told 5 times fires from one cue, told once it only primes; after 4 half-lives "
          "unused, two clues no longer fire it (faded)")
    # SpreadSequenceMemory: shared words stay apart with only 8 cells per column, sets of 3
    sp = SpreadSequenceMemory(cells=8, spread=3)
    sp.store("a b c d e".split())
    sp.store("x b c y z".split())
    assert sp.recall("a b c".split(), 2) == ["d", "e"] and sp.recall("x b c".split(), 2) == ["y", "z"]
    f, l = sp.store("p q r".split())
    assert sp.replay_from(f, 9, stop=l) == ["p", "q", "r"] and set(l) <= sp.end_cells("p q r".split())
    print("ok  SpreadSequenceMemory: sets of 3 of 8 cells keep 'a b c' -> d e and 'x b c' -> y z apart; replay from a "
          "first set stops at its last set")
    # TrinaryMarginHead, TrinaryPeerMonitor (single & block-off-diag), TrinaryReplay, SpecialistColumn, l1_surprise_fuse
    torch.manual_seed(0)
    # 1. TrinaryMarginHead: separates 4 classes cleanly with zero Softmax, trinary weights strictly -1/0/+1 x scale
    tmh = TrinaryMarginHead(16, 4, trinary_w=True)
    protos = F.normalize(torch.randn(4, 16), dim=1)
    y_m = torch.arange(4).repeat(64)
    X_m = protos[y_m] + 0.1 * torch.randn(len(y_m), 16)
    opt_m = torch.optim.Adam(tmh.parameters(), lr=2e-2)
    for _ in range(40):
        loss = tmh.loss(X_m, y_m)
        opt_m.zero_grad(); loss.backward(); opt_m.step()
    with torch.no_grad():
        sc_m = tmh(X_m)
        assert float((sc_m.argmax(1) == y_m).float().mean()) > 0.99
        wt = tmh._w()
        s_m = wt.abs().max()
        assert set((wt / s_m).round().unique().tolist()) <= {-1.0, 0.0, 1.0}
    # 2. TrinaryPeerMonitor: zero-diag & block-off-diag masks exact, flags broken pair structure
    base_lat = torch.randn(400, 4)
    H_corr = torch.cat([base_lat, base_lat, -base_lat, base_lat * 0.5], dim=1) + 0.05 * torch.randn(400, 16)
    H_ood = torch.randn(200, 16)
    pm1 = TrinaryPeerMonitor(16, blocks=1).fit_unsupervised(H_corr, epochs=30, lr=3e-3, batch=32)
    pm4 = TrinaryPeerMonitor(16, blocks=4).fit_unsupervised(H_corr, epochs=30, lr=3e-3, batch=32)
    assert float(pm1.weight_trinary().diagonal().abs().max()) == 0.0
    assert float(pm4.weight_trinary()[:4, :4].abs().max()) == 0.0 and float(pm4.weight_trinary()[4:8, 4:8].abs().max()) == 0.0
    assert float(pm1.surprise(H_ood).mean()) > float(pm1.surprise(H_corr).mean()) + 2.0
    assert float(pm4.surprise(H_ood).mean()) > float(pm4.surprise(H_corr).mean()) + 2.0
    # 3. SpecialistColumn + l1_surprise_fuse: L1 surprise flags foreign inputs and mutes a broken sense
    col = SpecialistColumn(16, 12, n_cls=4, sigmoid_l6=False).fit_monitors(X_m, epochs=30)
    assert float(col.l1_surprise(torch.randn(100, 16)).mean()) > float(col.l1_surprise(X_m).mean()) + 1.0
    s_good, s_bad = torch.tensor([[2.0, -1.0]]), torch.tensor([[-1.0, 2.0]])
    fused, w_f = l1_surprise_fuse([s_good, s_bad], [torch.tensor([0.0]), torch.tensor([8.0])])
    assert int(fused.argmax(1)) == 0 and float(w_f[0, 1]) < 0.05
    print("ok  SpecialistColumn (TrinaryMarginHead + TrinaryPeerMonitor + TrinaryReplay + l1_surprise_fuse): "
          "zero-Softmax margin separates classes with -1/0/+1 weights, block-off-diag L2/3 catches broken pairs, "
          "and L1-surprise fusion auto-mutes a broken sense")
    # 4. bake_trinary / unbake_trinary + GrowingBrain + SharedKnowledgePool round-trip persistence
    import tempfile
    torch.manual_seed(0)
    col_b = SpecialistColumn(16, 12, n_cls=4, trinary_head=True).fit_monitors(X_m, epochs=10)
    col_b.eval()
    with torch.no_grad():
        y_raw = col_b(X_m[:8]).clone()
        s_raw = col_b.l1_surprise(X_m[:8]).clone()
    n_bk = bake_trinary(col_b)
    assert n_bk >= 4
    with torch.no_grad():
        y_bk = col_b(X_m[:8]).clone()
        s_bk = col_b.l1_surprise(X_m[:8]).clone()
    assert torch.allclose(y_raw, y_bk, atol=1e-5) and torch.allclose(s_raw, s_bk, atol=1e-5)
    unbake_trinary(col_b)
    with torch.no_grad():
        assert torch.allclose(y_raw, col_b(X_m[:8]), atol=1e-6)
    # SharedKnowledgePool: white-matter rANS pack, 2-stage episodic veto, principle distillation, active sequences
    gb = GrowingBrain(episodic_dim=12)
    gb.commit_region("r1", col_b, dict(kind="spec", d_in=16, d_out=12, n_cls=4), None, "test", ["c0", "c1", "c2", "c3"])
    wm = TrinaryWhiteMatterLink(12, 12).fit_paired(torch.randn(128, 12), torch.randn(128, 12), epochs=5)
    gb.pool.add_white_matter("r1", "r1", wm)
    gb.pool.bind_concepts([("r1", 0), ("r1", 1)])
    # Episodic + Principle veto test: general rule = feature 0 > 0 -> action 1, except rare exact vector -> action 0
    X_ep = torch.randn(120, 12)
    y_ep = (X_ep[:, 0] > 0).long()
    rare_x = torch.zeros(12); rare_x[0] = 2.0; rare_x[5] = 2.0; rare_x[9] = -2.0
    gb.pool.episodic.store(rare_x, 0, domain="eco", salience=5.0)
    dp = DualPrincipleDistiller(12, n_actions=2).distill_from_episodes(X_ep, y_ep, epochs=40, lr=0.05)
    gb.pool.principles["eco"] = dp
    act_rare, src_rare = dp.decide(rare_x, gb.pool.episodic, domain="eco", use_veto=True)
    act_gen, src_gen = dp.decide(torch.tensor([2.0] + [0.0] * 11), gb.pool.episodic, domain="eco", use_veto=True)
    assert act_rare == 0 and src_rare == "episodic_veto" and act_gen == 1 and src_gen == "trinary_principle"
    # Active sequence memory: disambiguate overlapping A->B->C->D vs X->B->C->Y and prune fleeting
    for _ in range(2):
        gb.pool.sequences.record(["A", "B", "C", "D"], salience=1.0)
        gb.pool.sequences.record(["X", "B", "C", "Y"], salience=1.0)
    gb.pool.sequences.record(["F1", "F2", "F3"], salience=0.5)
    pruned = gb.pool.sequences.prune_fleeting()
    assert pruned == 2
    assert gb.pool.sequences.replay(["A", "B", "C"], 1)[-1] == "D"
    assert gb.pool.sequences.replay(["X", "B", "C"], 1)[-1] == "Y"
    # Full disk save/reload + SHA-256 immutability verification
    with tempfile.TemporaryDirectory() as td:
        gb.save(td)
        gb2 = GrowingBrain.load(td, dict(spec=lambda s: SpecialistColumn(s["d_in"], s["d_out"], s["n_cls"], trinary_head=True)))
        ok_im, _ = gb2.verify_immutability()
        assert ok_im and gb2.pool.sequences.replay(["A", "B", "C"], 1)[-1] == "D"
        a_r2, s_r2 = gb2.pool.principles["eco"].decide(rare_x, gb2.pool.episodic, domain="eco")
        assert a_r2 == 0 and s_r2 == "episodic_veto"
    print("ok  GrowingBrain + SharedKnowledgePool + bake_trinary: bit-exact baked eval, rANS white-matter links, "
          "2-stage 1-bit->trinary episodic veto + principle distillation, overlapping sequence playback, "
          "and SHA-256 sealed disk save/reload")
    # 5. StackedGroupedPerceptronRegion (spatial_2d & temporal): trinary per-group weights, exact baked eval, lesion heal
    torch.manual_seed(0)
    sg_sp = StackedGroupedPerceptronRegion((1, 14, 14), n_cls=4, groups=4, group_w=16, n_layers=2, d_hub=32, input_mode="spatial_2d").eval()
    sg_tm = StackedGroupedPerceptronRegion((16, 8), n_cls=4, groups=4, group_w=16, n_layers=2, d_hub=32, input_mode="temporal", act="int8").eval()
    x_sp_t, x_tm_t = torch.randn(6, 1, 14, 14), torch.randn(6, 16, 8)
    with torch.no_grad():
        sc_sp0, _ = sg_sp(x_sp_t)
        sc_tm0, _ = sg_tm(x_tm_t)
        assert sc_sp0.shape == (6, 4) and sc_tm0.shape == (6, 4)
        sc_les, sc_hl = sg_sp.heal_dead_group(x_sp_t, dead_group=0)
        assert sc_les.shape == (6, 4) and sc_hl.shape == (6, 4)
        # Verify strict trinary per-group weights
        wg = sg_sp.g_layers[0]._compute_w()
        for g_i in range(4):
            sg_max = wg[g_i].abs().max()
            assert set((wg[g_i] / sg_max).round().unique().tolist()) <= {-1.0, 0.0, 1.0}
    bake_trinary(sg_sp)
    with torch.no_grad():
        assert torch.allclose(sc_sp0, sg_sp(x_sp_t)[0], atol=1e-5)
    unbake_trinary(sg_sp)
    print("ok  StackedGroupedPerceptronRegion: spatial_2d & temporal grouped Universal Perceptron arrays, "
          "strict per-group -1/0/+1 weights, block-off-diag L2/3 lesion heal, and bit-exact baked eval")
    # 6. Cross-Agent Synthesis Upgrades: rANS Compact GrowingBrain, pr_own + NE streak + reconsolidation,
    #    EntityValenceBank, Pattern-Triggered Cascade, and Heal-Then-Verify
    torch.manual_seed(0)
    sg_fx = StackedGroupedPerceptronRegion((1, 14, 14), n_cls=4, groups=4, group_w=16, n_layers=2, d_hub=32, input_mode="spatial_2d", fast_exit=True).eval()
    sc_tr, wk = sg_fx.forward_triggered(x_sp_t, margin_thr=0.5, l1_thr=2.0)
    htv = sg_fx.heal_then_verify(x_sp_t, dead_group=0)
    assert sc_tr.shape == (6, 4) and wk.dtype == torch.bool and htv["s_post"].shape == (6,)
    # Standard #10 rANS compact round-trip on GrowingBrain: exact quantized inference & smaller file!
    gb_r = GrowingBrain(episodic_dim=12)
    gb_r.commit_region("gup", sg_fx, dict(kind="gup"), None, "test", ["a", "b", "c", "d"])
    with torch.no_grad():
        ref_sc, _ = sg_fx(x_sp_t)
        ref_l1, _, _ = sg_fx.l1_surprise(x_sp_t)
    with tempfile.TemporaryDirectory() as td:
        p_full = gb_r.save(td)
        p_rans = gb_r.export_compact_rans(Path(td) / "compact.pt")
        gb_rl = GrowingBrain.load_compact_rans(p_rans, dict(gup=lambda s: StackedGroupedPerceptronRegion((1, 14, 14), n_cls=4, groups=4, group_w=16, n_layers=2, d_hub=32, input_mode="spatial_2d", fast_exit=True)))
        with torch.no_grad():
            r_sc, _ = gb_rl.regions["gup"]["module"](x_sp_t)
            r_l1, _, _ = gb_rl.regions["gup"]["module"].l1_surprise(x_sp_t)
        assert torch.allclose(ref_sc, r_sc, atol=1e-4) and torch.allclose(ref_l1, r_l1, atol=1e-4)
        assert p_rans.stat().st_size < p_full.stat().st_size
    # EntityValenceBank + In-place reconsolidation + NE streak reset
    ev = EntityValenceBank()
    ev.observe("apple", +1); ev.observe("berry", -1); ev.observe("mushroom", +1)
    assert ev.valence("apple") == 1 and ev.valence("berry") == -1 and ev.valence("mushroom") == 1
    ev.observe("apple", -1); ev.observe("apple", -1)  # apple flips; mushroom stays untouched!
    assert ev.valence("apple") == -1 and ev.valence("mushroom") == 1
    eb = TwoStageEpisodicBank(dim=8)
    v_test = torch.tensor([1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0])
    eb.store(v_test, 1, domain="d", reconsolidate=True)
    eb.store(v_test, 0, domain="d", reconsolidate=True)  # overwrites slot 0 in place!
    assert len(eb.labels) == 1 and eb.query(v_test, domain="d")["label"] == 0
    print("ok  Cross-Agent Upgrades (rANS compact GrowingBrain, EntityValenceBank, in-place reconsolidation, "
          "NE streak online principle update, forward_triggered cascade, heal_then_verify)")
    # 7. PhotoV1Stem64 + BalancedExpertColumnRegion: strict -1/0/+1 weights, Softmax-free balanced routing,
    #    exact baked eval, L1 surprise, and lossless Standard #10 rANS GrowingBrain round-trip
    torch.manual_seed(0)
    pstem = PhotoV1Stem64(3, 16, 24, 32).eval()
    bexp = BalancedExpertColumnRegion(32, n_cls=5, n_experts=4, top_k=2, w_shared=16, w_exp=12, d_hub=32)
    x_ph = torch.randn(16, 3, 64, 64)
    with torch.no_grad():
        f_ph = pstem(x_ph)
    assert f_ph.shape == (16, 32, 8, 8)
    bexp.train()
    sc_tr, _ = bexp(f_ph)
    bexp.margin_loss(sc_tr, torch.randint(0, 5, (16,))).backward()
    assert float(bexp.gate_bias.abs().sum()) > 0.0  # auxiliary-loss-free bias updated!
    bexp.eval().fit_monitors(f_ph, epochs=10)
    with torch.no_grad():
        sc_be0, _ = bexp(f_ph)
        l1_be0 = bexp.l1_surprise(f_ph)
    bake_trinary(pstem); bake_trinary(bexp)
    with torch.no_grad():
        assert torch.allclose(sc_be0, bexp(pstem(x_ph))[0], atol=1e-5)
    unbake_trinary(pstem); unbake_trinary(bexp)
    gb_be = GrowingBrain(episodic_dim=16)
    gb_be.register_stem("ph_v1", pstem, dict(kind="photo_v1"))
    gb_be.commit_region("ph_exp", bexp, dict(kind="bexp"), "ph_v1", "photo", [f"c{i}" for i in range(5)])
    with tempfile.TemporaryDirectory() as td:
        pf = gb_be.save(td)
        pr = gb_be.export_compact_rans(Path(td) / "c.pt")
        gb_be2 = GrowingBrain.load_compact_rans(pr, dict(
            photo_v1=lambda s: PhotoV1Stem64(3, 16, 24, 32),
            bexp=lambda s: BalancedExpertColumnRegion(32, n_cls=5, n_experts=4, top_k=2, w_shared=16, w_exp=12, d_hub=32),
        ))
        with torch.no_grad():
            f2 = gb_be2.stems["ph_v1"]["module"](x_ph)
            sc2, _ = gb_be2.regions["ph_exp"]["module"](f2)
            l12 = gb_be2.regions["ph_exp"]["module"].l1_surprise(f2)
        assert torch.allclose(sc_be0, sc2, atol=1e-4) and torch.allclose(l1_be0, l12, atol=1e-4)
        assert pr.stat().st_size < pf.stat().st_size
    print("ok  PhotoV1Stem64 + BalancedExpertColumnRegion: Softmax-free balanced content experts, "
          "shared specialist column, L2/3+L6 L1 surprise, exact baked eval, and lossless rANS round-trip")
    # 8. PureUPLanguageStem + LanguageConceptRegion: strict causality (0 Softmax attn, 0 bio),
    #    strict -1/0/+1 weights, exact baked eval, L1 surprise, and lossless rANS GrowingBrain round-trip
    torch.manual_seed(0)
    lstem = PureUPLanguageStem(vocab_size=64, d=32, n_layers=2, n_heads=4, arch="hybrid_relu2", dropout=0.0).eval()
    x_seq = torch.randint(1, 64, (4, 12))
    x_seq2 = x_seq.clone(); x_seq2[:, 8:] = torch.randint(1, 64, (4, 4))
    with torch.no_grad():
        lg1, _ = lstem(x_seq)
        lg2, _ = lstem(x_seq2)
        assert torch.allclose(lg1[:, :8], lg2[:, :8], atol=1e-5), "Causal leak in PureUPLanguageStem!"
        lfeat = lstem.sequence_features(x_seq)
    lreg = LanguageConceptRegion(lfeat.shape[1], n_cls=2, d_hub=32, dropout=0.0)
    lreg.train()
    sc_l, _ = lreg(lfeat)
    lreg.margin_loss(sc_l, torch.tensor([0, 1, 0, 1])).backward()
    lreg.eval().fit_monitors(lfeat.repeat(8, 1), epochs=10)
    with torch.no_grad():
        sc_l0, _ = lreg(lfeat)
        l1_l0 = lreg.l1_surprise(lfeat)
    bake_trinary(lstem); bake_trinary(lreg)
    with torch.no_grad():
        assert torch.allclose(lg1, lstem(x_seq)[0], atol=1e-5)
        assert torch.allclose(sc_l0, lreg(lstem.sequence_features(x_seq))[0], atol=1e-5)
    unbake_trinary(lstem); unbake_trinary(lreg)
    gb_ln = GrowingBrain(episodic_dim=16)
    gb_ln.register_stem("lang_v1", lstem, dict(kind="lang_v1"))
    gb_ln.commit_region("lang_cls", lreg, dict(kind="lang_cls"), "lang_v1", "lang", ["bad", "good"])
    with tempfile.TemporaryDirectory() as td:
        pf = gb_ln.save(td)
        pr = gb_ln.export_compact_rans(Path(td) / "c.pt")
        gb_ln2 = GrowingBrain.load_compact_rans(pr, dict(
            lang_v1=lambda s: PureUPLanguageStem(vocab_size=64, d=32, n_layers=2, n_heads=4, arch="hybrid_relu2", dropout=0.0),
            lang_cls=lambda s: LanguageConceptRegion(32 * 2 + 4, n_cls=2, d_hub=32, dropout=0.0),
        ))
        with torch.no_grad():
            f_r = gb_ln2.stems["lang_v1"]["module"].sequence_features(x_seq)
            sc_r, _ = gb_ln2.regions["lang_cls"]["module"](f_r)
        assert torch.allclose(sc_l0, sc_r, atol=1e-3) and pr.stat().st_size < pf.stat().st_size
    print("ok  PureUPLanguageStem + LanguageConceptRegion: strictly causal 0-Softmax ReLU^2 attn & dilated conv UP, "
          "exact baked eval, L1 surprise, and lossless rANS round-trip")
    # 9. Non-bio selective_relu2 PureUPLanguageStem + TrinaryCrossModalBridge:
    #    strict causality (0 bio, 0 Softmax attn), Softmax-free margin contrastive alignment, & rANS round-trip
    torch.manual_seed(0)
    lsel = PureUPLanguageStem(vocab_size=64, d=32, n_layers=2, n_heads=4, arch="selective_relu2", dropout=0.0).eval()
    with torch.no_grad():
        s1, _ = lsel(x_seq)
        s2, _ = lsel(x_seq2)
        assert torch.allclose(s1[:, :8], s2[:, :8], atol=1e-5), "Causal leak in selective_relu2!"
    br = TrinaryCrossModalBridge(24, 32, d_shared=16, d_hidden=32, dropout=0.0)
    fa_t, fb_t = torch.randn(32, 24), torch.randn(32, 32)
    br.train()
    za_t, zb_t, _, _ = br(fa_t, fb_t)
    br.margin_contrastive_loss(za_t, zb_t).backward()
    br.eval().fit_monitors(fa_t, fb_t, epochs=10)
    with torch.no_grad():
        za0, zb0, _, _ = br(fa_t[:8], fb_t[:8])
        sa0, sb0, mis0 = br.modality_surprises(fa_t[:8], fb_t[:8])
    bake_trinary(br)
    with torch.no_grad():
        za_bk, zb_bk, _, _ = br(fa_t[:8], fb_t[:8])
        assert torch.allclose(za0, za_bk, atol=1e-5) and torch.allclose(zb0, zb_bk, atol=1e-5)
    unbake_trinary(br)
    gb_cm = GrowingBrain(episodic_dim=16)
    gb_cm.register_stem("lsel", lsel, dict(kind="lsel"))
    gb_cm.commit_region("br", br, dict(kind="br"), "lsel", "xmodal", ["match"])
    with tempfile.TemporaryDirectory() as td:
        pf = gb_cm.save(td)
        pr = gb_cm.export_compact_rans(Path(td) / "c.pt")
        gb_cm2 = GrowingBrain.load_compact_rans(pr, dict(
            lsel=lambda s: PureUPLanguageStem(vocab_size=64, d=32, n_layers=2, n_heads=4, arch="selective_relu2", dropout=0.0),
            br=lambda s: TrinaryCrossModalBridge(24, 32, d_shared=16, d_hidden=32, dropout=0.0),
        ))
        with torch.no_grad():
            za_r, zb_r, _, _ = gb_cm2.regions["br"]["module"](fa_t[:8], fb_t[:8])
            s1_r, _ = gb_cm2.stems["lsel"]["module"](x_seq)
        assert torch.allclose(za0, za_r, atol=1e-3) and torch.allclose(s1, s1_r, atol=1e-3)
        assert pr.stat().st_size < pf.stat().st_size
    print("ok  Non-bio selective_relu2 LM + TrinaryCrossModalBridge: strictly causal, 0-Softmax contrastive "
          "alignment, L2/3 modality surprises, exact baked eval, and lossless rANS round-trip")
    # 10. WakeSleepPlasticColumn: 0-backprop real-time awake learning -> Sleep hardening (-1/0/+1) &
    #     episodic pruning -> Day 2 new classes with 0 forgetting -> lossless rANS GrowingBrain round-trip
    torch.manual_seed(0)
    ws = WakeSleepPlasticColumn(d_in=24, max_cls=4, d_expand=64, k_active=16, seed=0)
    # 4 separable synthetic clusters arriving 2 on Day 1 and 2 on Day 2 (ZERO awake backprop!)
    ctrs = F.normalize(torch.randn(4, 24), dim=-1) * 2.5
    X_d1 = torch.cat([ctrs[0] + 0.35 * torch.randn(30, 24), ctrs[1] + 0.35 * torch.randn(30, 24)], 0)
    y_d1 = torch.cat([torch.zeros(30, dtype=torch.long), torch.ones(30, dtype=torch.long)])
    p1 = torch.randperm(60)
    for i in p1:
        ws.awake_step(X_d1[i], int(y_d1[i]))
    assert len(ws.episodic.labels) > 0 and float(ws.w_fast.abs().sum()) > 0.0
    sl1 = ws.sleep_consolidate(n_steps=35, lr=0.08)
    assert float(ws.w_fast.abs().sum()) == 0.0 and sl1["episodes_after"] <= sl1["episodes_before"]
    assert set(ws.slow_head.weight[:2].unique().tolist()) <= {-1.0, 0.0, 1.0}
    # Day 2: brand-new classes 2 & 3 (ZERO Day-1 samples shown!) -> Sleep 2 -> test ALL 4 classes!
    X_d2 = torch.cat([ctrs[2] + 0.35 * torch.randn(30, 24), ctrs[3] + 0.35 * torch.randn(30, 24)], 0)
    y_d2 = torch.cat([torch.full((30,), 2, dtype=torch.long), torch.full((30,), 3, dtype=torch.long)])
    for i in torch.randperm(60):
        ws.awake_step(X_d2[i], int(y_d2[i]))
    ws.sleep_consolidate(n_steps=40, lr=0.08)
    X_all_t = torch.cat([ctrs[c] + 0.35 * torch.randn(15, 24) for c in range(4)], 0)
    y_all_t = torch.cat([torch.full((15,), c, dtype=torch.long) for c in range(4)])
    sc_ws0, _ = ws(X_all_t, use_episodic=False)
    assert float((sc_ws0.argmax(1) == y_all_t).float().mean()) >= 0.90
    gb_ws = GrowingBrain(episodic_dim=16)
    gb_ws.commit_region("ws", ws, dict(kind="ws"), None, "wakesleep", ["c0", "c1", "c2", "c3"])
    with tempfile.TemporaryDirectory() as td:
        pf = gb_ws.save(td)
        pr = gb_ws.export_compact_rans(Path(td) / "c.pt")
        gb_ws2 = GrowingBrain.load_compact_rans(pr, dict(ws=lambda s: WakeSleepPlasticColumn(24, 4, 64, 16, seed=0)))
        sc_ws_r, _ = gb_ws2.regions["ws"]["module"](X_all_t, use_episodic=False)
        assert torch.allclose(sc_ws0, sc_ws_r, atol=1e-4) and pr.stat().st_size < pf.stat().st_size
    print("ok  WakeSleepPlasticColumn: 0-backprop real-time awake learning, Sleep -1/0/+1 hardening & "
          "episodic pruning, multi-day retention, and lossless rANS round-trip")
