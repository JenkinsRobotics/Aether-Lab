"""
JR-UNIVERSAL: ONE NEURON, SET BY KNOBS. Every static perceptron and spiking design in the race is ONE equation with
different constants (user idea, 2026-11-18: "a single neuron design with parameters ... set that specific neuron to any
form"). Per tick, repeated `sub` times:

    trace_k   = d_k * trace_k + (1 - d_k) * W_k x          capacitor arms: one fading copy of the weighted input per decay
    v         = a * v + (1 - a) * (sum_k trace_k + b + R z) charge: leak a, recurrent weights R on its own outputs z
    threshold = theta + beta * activity                    adaptive threshold (beta = 0: fixed)
    z         = g(v, threshold)                            output rule
    v         = v - reset(z) * threshold                   reset after firing (reset="empty": v = 0 instead)

Knobs                       static perceptron           spiking
  memory  (leak a)          off: v = this tick's sum    on: v keeps charge (a = e^-1/8 at birth)
  taus    (decays d_k)      (0,): no capacitor          (0,) one instant arm  ·  (0, 8, 64) three capacitor arms
  rec     (R)               off                         on
  out     (g)               step · relu · integer ·      spike (1 / 0, reset) · signed (+1 / 0 / -1 spikes, reset) ·
                            band (-1 / 0 / +1)           steady band (+1 / 0 / -1, no reset) · graded (decimal:
                                                        relu(charge - threshold), no reset - BitNet's output with memory)
  adapt   (beta)            -                           on / off
  learn                     -                           leak, threshold and adaptation speed learned per neuron
  liquid                    -                           each capacitor learns its own decay
  reset                     -                           "subtract" (default): a spike lowers the charge by the
                                                        threshold, so the neuron keeps its own timing through the spike
                                                        · "empty": a spike empties the charge, so it restarts from the
                                                        spike - needed for a pacemaker to pull neurons into step
                                                        (Universal Perceptron/Module Demos/demo_5_sync, 2026-11-21)
  body                      -                           "leaky" (charge + threshold + reset, above) · "bio": the
                                                        membrane of bio_neuron.py (2-variable Hodgkin-Huxley, default
                                                        knobs = monostable integrator) replaces charge, threshold and
                                                        reset; input current = BIO_GAIN x (arms + bias + recurrent);
                                                        each tick = 1 ms of membrane time, BIO_SUB steps; output =
                                                        spikes in the tick (learning through the smooth spike shape)
  branches                  -                           0 · n: n dendrite branches per neuron, each with its own weights on
                                                        every input's capacitors, its own trigger b, passing relu(sum + b)
                                                        x its output weight o into the body (a small layer inside the cell)
Every weight matrix is -1 / 0 / +1 (BitNet absmean, the same rule as everywhere else).

    python3 universal_neuron.py     # check: same weights -> same answers AND same learning signal as each original
"""
import math
import sys
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
_REPO_ROOT = next((p for p in HERE.parents if (p / "Archive" / "legacy_demos").exists()), HERE.parent)
_LD = _REPO_ROOT / "Archive" / "legacy_demos"
sys.path[:0] = [str(HERE), str(_LD / "demo_0_logic_neuron"), str(_LD / "demo_1_handwritten_digits"), str(_LD / "demo_3_spoken_digits")]
import neurons as N  # noqa: E402
import output_levels as O  # noqa: E402
import bio_neuron as BN  # noqa: E402

STATIC_OUT = {"step": "0 / 1", "relu": "float 0..any (ReLU)", "integer": "integer 0..any", "band": "-1 / 0 / +1"}
SPIKE_OUT = {"spike": "spike", "signed": "signed", "steady band": "band", "graded": "graded"}
STATIC = dict(memory=False, rec=False)
PASSIVE = dict(g_Na=0.0, g_K=0.0, E_L=0.0)   # no Na, no K (no spikes); voltage measured from rest (a change of
                                             # reference only - it keeps every digit: g_L = 8 is a power of two)
CAP = dict(taus=N.TAUS, adapt=True, learn=True)
CONFIGS = {   # name of the original design -> the knob settings that make the universal neuron into it
    "JR-BitNet": dict(out="relu", **STATIC),                  # ours, in BitNet's configuration (baseline: "BitNet")
    "JR-BitNet-b1.58": dict(out="integer", **STATIC),         # ours, in BitNet b1.58's (baseline: "BitNet b1.58 ...")
    "Trinary In, Perceptron (step)": dict(out="step", **STATIC),
    "TrinaryIO": dict(out="band", **STATIC),
    "JR-LIF": dict(out="spike"),                              # ours, in LIF's configuration (baseline: "LIF")
    "JR-Spike-NoCap": dict(out="spike", learn=True),
    "JR-Spike-Cap": dict(out="spike", **CAP),
    "JR-Spike-Cap-Liquid": dict(out="spike", liquid=True, **CAP),
    "JR-Tri-Cap": dict(out="steady band", **CAP),
    "JR-Tri-Cap-Spike": dict(out="signed", **CAP),
    "JR-Spike-BranchArms4": dict(out="spike", branches=4, **CAP),
    "JR-ReLU": dict(out="graded", learn=True),               # new: BitNet's format (trinary in, decimal out) + a leaky
    "JR-ReLU-Cap": dict(out="graded", **CAP),                 # charge (and capacitor arms): remembers over time
    # the bio body in its PASSIVE (no Na, no K: no spikes) + INSTANT (one infinite exponential step) setting, read as
    # a steady output - the static perceptrons as limit cases of the membrane (user, 2026-11-18)
    "JR-Bio-Step": dict(out="step", body="bio", bio_knobs=PASSIVE, **STATIC),          # = Trinary In, Perceptron (step)
    "JR-Bio-BitNet": dict(out="relu", body="bio", bio_knobs=PASSIVE, **STATIC),        # = JR-BitNet
    "JR-Bio-BitNet-b1.58": dict(out="integer", body="bio", bio_knobs=PASSIVE, **STATIC),   # = JR-BitNet-b1.58
    "JR-Bio-TrinaryIO": dict(out="band", body="bio", bio_knobs=PASSIVE, **STATIC),     # = TrinaryIO
    "JR-Bio": dict(out="spike", body="bio"),                  # new (no original): one instant arm + the membrane
    "JR-Bio-Cap": dict(out="spike", body="bio", taus=N.TAUS),  # new: capacitor arms + the membrane
    "JR-Bio-Res": dict(out="spike", body="bio", taus=N.TAUS,   # memory track: the RESONATOR setting (low-threshold K,
                       bio_knobs=dict(V_n=-45.0, E_L=-78.0),   # supercritical Hopf at input 14.66); resting input 14.0 =
                       bio_bias=1.40),                        # quiet rest that rings at ~340 Hz (bio_neuron.py)
}
BRANCH_START = 0.5   # branch trigger at birth: 0 left branches silent on faint input (touch 11.35% -> 71.66%)
# the bio body, PASSIVE + LEAKY (a membrane without Na / K, one exact step per tick) with each hand-made firing rule:
# the twins of every leaky-charge spiking design (user, 2026-11-18)
TWINS = {"JR-Bio-LIF": "JR-LIF", "JR-Bio-Spike-Cap": "JR-Spike-Cap", "JR-Bio-Cap-Liquid": "JR-Spike-Cap-Liquid",
         "JR-Bio-Tri-Cap": "JR-Tri-Cap", "JR-Bio-Tri-Cap-Spike": "JR-Tri-Cap-Spike", "JR-Bio-BranchArms4": "JR-Spike-BranchArms4",
         "JR-Bio-ReLU-Cap": "JR-ReLU-Cap"}
for _twin, _orig in TWINS.items():
    CONFIGS[_twin] = dict(CONFIGS[_orig], body="bio", bio_knobs=PASSIVE)
FOLD = True   # optimised build: fold the passive membrane's exact identity away (bit-identical, checked by check())


def folds(cell):
    """with E_L = 0 and g_L a power of two, the passive membrane's I = g_L x in and I / g_L are exact, so it can be skipped."""
    return FOLD and cell.p["E_L"] == 0 and math.log2(cell.p["g_L"]).is_integer()
BIO_GAIN, BIO_SUB, BIO_DT = 10.0, 4, 0.25
BIO_BIAS, SOFT_MV, SOFT_K = 0.42, -50.0, 8.0   # resting input 4.2 (firing needs 4.51); learning stand-in rises from below threshold (touch: 11.35% -> 63.96%, 2026-11-18)


class Universal(nn.Module):
    def __init__(self, n_in, h, out="spike", taus=(0,), memory=True, rec=True, adapt=False, learn=False, liquid=False, branches=0, body="leaky", bio_knobs=None, bio_bias=None, sub=1, reset="subtract"):
        super().__init__()
        assert reset in ("subtract", "empty"), reset
        self.empty = reset == "empty"
        self.static = out in STATIC_OUT
        assert not self.static or not (memory or rec or len(taus) > 1), "a static output keeps no charge"
        assert not (self.static and branches), "branches live in a spiking body"
        assert not (self.static and body == "bio" and (bio_knobs or {}).get("g_Na", 1) != 0), "a static bio body is passive"
        self.h, self.n_in, self.K, self.sub, self.memory, self.rec, self.liquid = h, n_in, len(taus), sub, memory, rec, liquid
        self.branches, self.bio = branches, body == "bio"
        self.cell = BN.BioNeuron(**(bio_knobs or {})) if self.bio else None
        self.active = self.bio and self.cell.p["g_Na"] != 0                 # active = real Na / K spikes; passive = no
        self.register_buffer("d", torch.tensor([math.exp(-1 / t) if t else 0. for t in taus]))
        if branches:                                       # each branch: weights on every input's capacitors (-1 / 0 / +1)
            self.w_br = nn.Parameter(torch.randn(h, branches, n_in * self.K) / math.sqrt(n_in * self.K) * 3)
            nn.utils.parametrize.register_parametrization(self, "w_br", N._Ternary())
            self.b_br = nn.Parameter(torch.full((h, branches), BRANCH_START))   # alive at birth (user, 2026-11-18)
            # ponytail: branch output weights stay decimal (4 per neuron), as in the original; trinary them if wanted
            self.o_br = nn.Parameter(torch.tensor([1.0, -1.0] * branches)[:branches].repeat(h, 1))
        self.win = nn.Linear(n_in * self.K, h)
        if branches:                                       # the body keeps only its bias: inputs arrive through branches
            del self.win.weight
            self.win.register_parameter("weight", None)
        else:
            N.ternary(self.win)
        if self.static:
            self.g = O.Out(STATIC_OUT[out], h)
            return
        self.out = SPIKE_OUT[out]
        if rec:
            self.wrec = nn.Linear(h * self.K, h, bias=False)
        with torch.no_grad():
            if not branches:
                self.win.parametrizations.weight.original.mul_(3)
            self.win.bias.fill_((BIO_BIAS if bio_bias is None else bio_bias) if self.active else 0.9)  # rest just under threshold (bio: 3 of the 4.51 that fires)
        if rec:
            N.ternary(self.wrec)
        if liquid:
            self.dlogit = nn.Parameter(torch.tensor([N._logit(min(max(float(v), 0.05), 0.999)) for v in self.d]))
        for k, v in dict(alpha=N._logit(math.exp(-1 / 8)), theta=N._inv_softplus(1.0),
                         beta=N._inv_softplus(1.8) if adapt else -30., rho=N._logit(math.exp(-1 / 64))).items():
            t = torch.full((h,), v)
            setattr(self, k, nn.Parameter(t)) if learn and (adapt or k != "beta") else self.register_buffer(k, t)
        self._wx_key = None                                # run_time() resets this; no projection cache here

    def init(self, B):
        z = lambda *s: torch.zeros(B, *s, device=self.win.bias.device)
        first = z(self.K, self.h, self.branches) if self.branches else z(self.K, self.h)
        if self.active:                                    # membrane at rest: V (mV) in v's place, K-channel n in a's
            V = torch.full((B, self.h), -66.0, device=self.win.bias.device)
            return first, z(self.K, self.h), V, self.cell.n_inf(V), z(self.h)
        return first, z(self.K, self.h), z(self.h), z(self.h), z(self.h)

    def forward(self, x, st):
        if self.static:                                    # no charge, no threshold, no reset: g(this tick's sum)
            a = F.linear(x, self.win.weight, self.win.bias)
            if self.bio and not folds(self.cell):
                                                           # (FOLD: with E_L = 0 and g_L a power of two the membrane below
                                                           # is exactly "out = in", so an optimised build skips it)
                                                           # bio, PASSIVE + INSTANT: the membrane settles in one
                k = self.cell.p                            # infinitely long exponential step onto V = E_L + I / g_L,
                V = self.cell.step(torch.full_like(a, k["E_L"]), torch.zeros_like(a), a, math.inf, "exp")[0]
                a = (V - k["E_L"]) * k["g_L"]              # the output reads its depolarisation x the leak
            self.rate = self.g(a)
            return self.rate, st
        xi, zi, v, a, z = st
        if self.branches:                                  # W_k x for every branch and arm: (B, K, h, branches)
            wx = torch.einsum("bn,hjkn->bkhj", x, self.w_br.view(self.h, self.branches, self.K, self.n_in))
        else:                                              # W_k x, every arm: (B, K, h)
            # a plain matrix product on a VIEW of the weights (einsum copied the whole weight matrix every tick)
            wx = F.linear(x, self.win.weight.view(self.h * self.K, self.n_in)).view(-1, self.h, self.K).transpose(1, 2).contiguous()
        d = self.d.view(1, -1, 1)
        d_in = torch.where(self.d > 0, torch.sigmoid(self.dlogit), torch.zeros_like(self.d)) if self.liquid else self.d
        d_in = d_in.view(1, -1, *([1] * (wx.dim() - 2)))
        al, th, be, rh = torch.sigmoid(self.alpha), F.softplus(self.theta), F.softplus(self.beta), torch.sigmoid(self.rho)
        rate = 0
        for _ in range(self.sub):
            xi = d_in * xi + (1 - d_in) * wx
            zi = d * zi + (1 - d) * z[:, None]
            body = (F.relu(xi.sum(1) + self.b_br) * self.o_br).sum(2) if self.branches else xi.sum(1)
            inp = body + self.win.bias + (F.linear(zi.flatten(1), self.wrec.weight) if self.rec else 0)
            if self.active:                                # the membrane decides: spikes = upward crossings of SPIKE_MV
                I, hard, soft = BIO_GAIN * inp, 0, 0
                for _ in range(BIO_SUB):
                    Vn, a = self.cell.step(v, a, I, BIO_DT, "exp2")
                    hard = hard + ((Vn >= BN.SPIKE_MV) & (v < BN.SPIKE_MV)).float()
                    soft = soft + torch.sigmoid((Vn - SOFT_MV) / SOFT_K) / 2
                    v = Vn
                z = N.ste(hard, soft)
                rate = rate + z / self.sub
                continue
            if not self.memory:
                v = inp
            elif self.bio and not folds(self.cell):        # passive membrane, one tick: decay = its time constant per
                v = self.cell.passive_step(v, self.cell.p["g_L"] * inp, al)   # tick (learned per neuron when learn)
            else:
                v = al * v + (1 - al) * inp
            thr = th + be * a
            z, act, reset = N.fire(v, thr, self.out)
            if self.empty and torch.is_tensor(reset):       # a spike (+1 or -1) empties the charge
                v = v * (1 - reset.abs()).detach()
            else:
                v = v - (reset * thr).detach()
            a = rh * a + (1 - rh) * act
            rate = rate + z / self.sub
        self.rate = rate
        return rate, (xi, zi, v, a, z)


def build_original(name, n_in, h):
    from spike_demo import cell
    static = {"JR-BitNet": "float 0..any (ReLU)", "JR-BitNet-b1.58": "integer 0..any",
              "Trinary In, Perceptron (step)": "0 / 1", "TrinaryIO": "-1 / 0 / +1",
              "JR-Bio-Step": "0 / 1", "JR-Bio-BitNet": "float 0..any (ReLU)", "JR-Bio-BitNet-b1.58": "integer 0..any",
              "JR-Bio-TrinaryIO": "-1 / 0 / +1"}           # the bio limits must match the perceptrons they replace
    if name in static:
        return O.layer(static[name], "-1 / 0 / +1", n_in, h)
    name = TWINS.get(name, name)                           # a bio twin must match its original leaky design
    return cell({"JR-LIF": "LIF"}.get(name, name), n_in, h)


def check_fold():
    """the folded and the full passive membrane give bit-identical answers and learning signals."""
    global FOLD
    X = torch.rand(16, 784, generator=torch.Generator().manual_seed(5))
    for name in ("JR-Bio-Step", "JR-Bio-BitNet", "JR-Bio-BitNet-b1.58", "JR-Bio-TrinaryIO", *TWINS):
        outs = []
        for fold in (False, True):
            FOLD = fold
            torch.manual_seed(0)
            u = Universal(784, 256, **CONFIGS[name])
            st = u.init(len(X)) if not u.static else None
            for _ in range(4):                             # a few ticks so the leaky membrane carries charge
                y, st = u(X, st)
            (y * torch.arange(256.0)).sum().backward()
            outs.append((y.detach(), [q.grad for q in u.parameters() if q.grad is not None]))
        assert torch.equal(outs[0][0], outs[1][0]) and all(map(torch.equal, outs[0][1], outs[1][1])), name
    FOLD = True
    print("  folded passive membrane == full membrane, bit for bit (answers and learning signal): OK")


def check(n_in=784, h=256, B=16, T=6):
    """same seed -> same starting weights; then the answers AND every weight's learning signal must match."""
    N.SPIKE_GRAD = "wide triangle"
    X = torch.rand(B, T, n_in, generator=torch.Generator().manual_seed(3))
    for name, cfg in CONFIGS.items():
        if (cfg.get("body") == "bio" and cfg.get("bio_knobs", {}).get("g_Na", 1) != 0) or cfg["out"] == "graded" \
                or name in ("JR-Bio-ReLU-Cap",):          # active bio and graded designs: no original code to match
            continue
        torch.manual_seed(0)
        o = build_original(name, n_in, h)
        if cfg.get("branches"):                            # the original's branches started at 0; ours at BRANCH_START
            with torch.no_grad():
                o.b_br.fill_(BRANCH_START)
        torch.manual_seed(0)
        u = Universal(n_in, h, **cfg)
        if u.static:
            yo, yu = o(X[:, 0]), N.run_time(u, X[:, :1])[:, 0]
            names = {"0.": "win.", "1.": "g."}
        else:
            yo, yu = N.run_time(o, X, learn_last=3), N.run_time(u, X, learn_last=3)
            names = {}
        probe = torch.randn(yo.shape, generator=torch.Generator().manual_seed(4))
        (yo * probe).sum().backward()
        (yu * probe).sum().backward()
        gu = {k: p.grad for k, p in u.named_parameters()}
        worst = 0.0
        for k, p in o.named_parameters():
            for a_, b_ in names.items():
                k = k.replace(a_, b_, 1) if k.startswith(a_) else k
            if k not in gu and p.grad is None:             # a weight the original keeps but never uses
                continue
            assert k in gu, f"{name}: the universal neuron has no {k}"
            assert (p.grad is None) == (gu[k] is None), f"{name}: {k} learns in one and not the other"
            worst = worst if p.grad is None else max(worst, float((p.grad - gu[k]).abs().max()))
        same = float((yo - yu).detach().abs().max())
        assert same < 1e-5 and worst < 1e-4, f"{name}: answers differ by {same}, learning signal by {worst}"
        print(f"  {name:32s} answers differ by {same:.1e}   learning signal by {worst:.1e}   "
              f"{sum(p.numel() for p in u.parameters()):,} numbers   OK")


def check_reset():
    """the reset knob: "subtract" (default) leaves the charge that was over the threshold; "empty" leaves none.
    Why it exists: with "subtract" a pacemaker cannot pull two groups of neurons into step; with "empty" it does
    (Universal Perceptron/Module Demos/demo_5_sync: 0 of 4 pacemakers lock both groups, against 100% together)."""
    left = {}
    for r in ("subtract", "empty"):
        u = Universal(1, 1, out="spike", rec=False, reset=r)
        with torch.no_grad():
            u.win.bias.fill_(2.0)                          # a steady input of twice the threshold
            st, after = u.init(1), []
            for _ in range(40):
                z, st = u(torch.zeros(1, 1), st)
                if float(z):
                    after.append(float(st[2]))
        left[r] = after
    assert len(left["subtract"]) > 2 and all(v > 0 for v in left["subtract"]), left
    assert len(left["empty"]) > 2 and all(v == 0 for v in left["empty"]), left
    assert Universal(1, 1).empty is False                  # the default is the old rule
    print(f"  reset knob: charge left after a spike - subtract {left['subtract'][0]:.3f}, empty {left['empty'][0]:.3f}   OK")


if __name__ == "__main__":
    check_fold()
    check()
    check_reset()
