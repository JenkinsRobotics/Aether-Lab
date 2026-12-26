"""
Demo 0 · every neuron design, one interface, for the classic single-neuron and small-network tests.

STATIC designs (no memory of time). Each is a layer  y = act(W x + b):
  perceptron      step 0/1                         (Rosenblatt 1958)
  sigmoid, tanh, ReLU                              (standard float neurons)
  gaussian        exp(-a^2), a classic NON-monotonic unit
  BitNet          ternary weights {-1,0,+1}·scale + ReLU   (BitNet b1.58 rule; the closest trinary rival)
  JR-Tri-Band       learned-band trinary neuron, outputs exactly -1 / 0 / +1, float weights
  JR-Tri-Band-TriW  JR-Tri-Band + ternary weights  (the neuron in the Mk1.0 network)
Hard step-like outputs are trained through a smooth stand-in (straight-through); the forward pass is always hard.

TIME designs (a state carried from step to step), 1 input arm per input:
  LIF             leaky integrate-and-fire, one shared decay, fixed cell
  ALIF            + adaptive threshold
  JR-Spike-Cap    every arm is a bank of capacitors (instant, ~2 steps, ~16 steps), learned leak, threshold and
                  adaptation per neuron; 1 / 0 spikes (same cell as demo_0b green_light.SNN). Variants: -Cooldown,
                  -FixedSign, -Liquid, -Fatigue, -All, -MicroArms (names in GOALS.md section 5)
  JR-Spike-NoCap  JR-Spike-Cap with instant arms only
  JR-Tri-Cap      HYBRID: JR-Spike-Cap's capacitor arms and leaky body, but a band output: +1 above the threshold,
                  -1 below minus the threshold, 0 between; a steady level, no reset (band neuron + memory of time)
  JR-Tri-Cap-Spike HYBRID: the same, with SIGNED spikes: +1 spike above the threshold, -1 spike below minus it, each
                  followed by a reset (a spiking band neuron; the rate carries a signed value)
  GRU unit        standard gated recurrent unit (float)
  CfC unit        closed-form continuous-time "liquid" neuron (Hasani et al. 2022)
Every time design exposes  .rate  per step: the fraction of sub-steps it fired (spiking) or its sigmoid output, in
[0, 1]; for the two JR-Tri-Cap hybrids it is signed, in [-1, 1].
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize as parametrize

torch.set_num_threads(1)                       # tiny models: many processes / seeds beat one big thread pool


# ---------------------------------------------------------------- static activations
def ste(hard, soft):
    return soft + (hard - soft).detach()


# The step neurons' stand-in slope for LEARNING (the answer is always the hard step). Chosen 2026-11-17 from
# train_optimize.py (validation after 5,000 pictures, 3 step neurons): "wide triangle" 60.4% avg > "sigmoid" 58.1%.
#   "wide triangle"  ramp up and down, peak 1, half-width 1 (the default)    "triangle"  peak 2, half-width 0.5
#   "box"            flat 2 within 0.25 of the threshold                     "sigmoid"   slope 8 (4 for the 0 / 1 step): until 2026-11-17
SURROGATE = "wide triangle"


def _slope(u, k):
    if SURROGATE == "wide triangle":
        return (1 - u.abs()).clamp(min=0)
    if SURROGATE == "triangle":
        return (2 - 4 * u.abs()).clamp(min=0)
    if SURROGATE == "box":
        return 2.0 * (u.abs() < 0.25)
    s = torch.sigmoid(k * u)
    return k * s * (1 - s)


class _StepFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a):
        ctx.save_for_backward(a)
        return (a > 0).float()

    @staticmethod
    def backward(ctx, g):
        return g * _slope(ctx.saved_tensors[0], 4)


class Step(nn.Module):
    def forward(self, a):
        return (a > 0).float() if not torch.is_grad_enabled() else _StepFn.apply(a)


class Gaussian(nn.Module):
    def forward(self, a):
        return torch.exp(-a ** 2)


class Band(nn.Module):
    """JR learned-band trinary neuron (Mk00c / Mk1.0): -1 below -t, 0 inside the band, +1 above t; t learned per neuron."""
    def __init__(self, n):
        super().__init__()
        self.t = nn.Parameter(torch.full((n,), 0.5))

    def forward(self, a):
        t = self.t.abs()
        if not torch.is_grad_enabled():            # answering only: the smooth stand-in is for learning
            return (a > t).float() - (a < -t).float()
        return _BandFn.apply(a, t)


class _BandFn(torch.autograd.Function):
    """the band in one op: hard -1 / 0 / +1 forward; backward = the stand-in slope (SURROGATE) at both thresholds.
    t is per neuron on the LAST dimension."""
    @staticmethod
    def forward(ctx, a, t):
        ctx.save_for_backward(a, t)
        return (a > t).float() - (a < -t).float()

    @staticmethod
    def backward(ctx, g):
        a, t = ctx.saved_tensors
        d1, d2 = _slope(a - t, 8), _slope(a + t, 8)
        return g * (d1 + d2), (g * (d2 - d1)).reshape(-1, t.numel()).sum(0)


class _Ternary(nn.Module):
    def forward(self, w):
        s = w.abs().mean().clamp(min=1e-5)
        return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


class _TernaryRows(nn.Module):
    """one scale per output neuron (row) instead of per layer: same -1 / 0 / +1 adds, the scale is one multiply per
    neuron's sum. Gemma 4 E4B converted at once: perplexity 1.6e8 vs 3.6e10 with one scale per layer (demo 41e)."""
    def forward(self, w):
        s = w.abs().mean(-1, keepdim=True).clamp(min=1e-5)
        return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


def ternary(layer, rows=False):
    parametrize.register_parametrization(layer, "weight", _TernaryRows() if rows else _Ternary())
    return layer


STATIC = {  # name: (activation factory, ternary weights?, output states for single-neuron readout)
    "perceptron (step)": (lambda n: Step(), False, 2),
    "sigmoid": (lambda n: nn.Sigmoid(), False, 2),
    "tanh": (lambda n: nn.Tanh(), False, 2),
    "ReLU": (lambda n: nn.ReLU(), False, 2),
    "gaussian": (lambda n: Gaussian(), False, 2),
    "BitNet (ternary w + ReLU)": (lambda n: nn.ReLU(), True, 2),
    "JR-Tri-Band": (lambda n: Band(n), False, 3),
    "JR-Tri-Band-TriW": (lambda n: Band(n), True, 3),
}
OURS = {"JR-Tri-Band", "JR-Tri-Band-TriW"}   # + every "JR-..." time design (added below)


class StaticLayer(nn.Module):
    def __init__(self, design, n_in, n_out):
        super().__init__()
        act, tern, _ = STATIC[design]
        self.lin = ternary(nn.Linear(n_in, n_out)) if tern else nn.Linear(n_in, n_out)
        self.act = act(n_out)

    def forward(self, x):
        return self.act(self.lin(x))


class SingleNeuron(nn.Module):
    """ONE neuron + a readout that maps each of its output states to a class (a table, learned).
    So a band neuron may say 'class A' for 0 and 'class B' for both +1 and -1 (that is how one band neuron does XOR),
    while a 2-state neuron can only split its inputs once. Hard at test time: state = the neuron's hard output."""
    def __init__(self, design, n_in, n_classes):
        super().__init__()
        self.design = design
        self.layer = StaticLayer(design, n_in, 1)
        self.k = STATIC[design][2]
        self.theta = nn.Parameter(torch.tensor(0.5 if design in ("sigmoid", "gaussian", "perceptron (step)") else 0.0))
        self.table = nn.Parameter(torch.randn(self.k, n_classes) * 0.1)

    def states(self, x, hard):
        lin, act = self.layer.lin, self.layer.act
        a = lin(x)[:, 0]
        if self.k == 3:
            t = act.t.abs()[0]
            if hard:
                s = (a > t).long() - (a < -t).long() + 1                      # 0, 1, 2 = -1, 0, +1
                return F.one_hot(s, 3).float()
            pp, pm = torch.sigmoid(8 * (a - t)), torch.sigmoid(8 * (-a - t))
            return torch.stack([pm, (1 - pp - pm).clamp(min=0), pp], 1)
        y = act(a.unsqueeze(1))[:, 0]
        if hard:
            return F.one_hot((y > self.theta).long(), 2).float()
        p = torch.sigmoid(8 * (y - self.theta))
        return torch.stack([1 - p, p], 1)

    def forward(self, x, hard=False):
        return self.states(x, hard) @ torch.softmax(self.table * 4, 1)        # class probabilities

    def predict(self, x):
        with torch.no_grad():
            st = self.states(x, True)
            soft_table = torch.softmax(self.table * 4, 1)
            return (st @ soft_table).argmax(1)


# ---------------------------------------------------------------- time designs
SPIKE_GRAD = "superspike"   # how a spike passes the learning signal back: "superspike" (default, 1 / (1 + 5|u|)^2),
                            # "wide triangle" (the step neurons' ramp), "straight-through" (no ramp: passed on as it is)


class Spike(torch.autograd.Function):
    """All-or-nothing spike forward; the learning signal goes back through SPIKE_GRAD's stand-in (the answer never uses it)."""
    @staticmethod
    def forward(ctx, u):
        ctx.save_for_backward(u)
        return (u > 0).float()

    @staticmethod
    def backward(ctx, g):
        if SPIKE_GRAD == "straight-through":
            return g
        u, = ctx.saved_tensors
        if SPIKE_GRAD == "wide triangle":
            return g * (1 - u.abs()).clamp(min=0)
        return g / (1 + 5 * u.abs()) ** 2


def _ramp(u):
    """smooth stand-in whose slope is the step neurons' stand-in (SURROGATE: wide triangle = (1 - |u|)+); the sigmoid
    (slope 8) when SURROGATE == "sigmoid" (as before 2026-11-17)."""
    if SURROGATE == "sigmoid":
        return torch.sigmoid(8 * u)
    c = u.clamp(-1, 1)
    return torch.where(c < 0, (c + 1) ** 2 / 2, 1 - (1 - c) ** 2 / 2)


def fire(v, thr, output):
    """The body's output rule. -> (output z, activity >= 0 that charges adaptation / cooldown, amount to reset v by).
    spike   1 / 0 spike above the threshold, then reset            (JR-Spike-*)
    signed  +1 spike above thr, -1 spike below -thr, then reset    (JR-Tri-Cap-Spike)
    band    steady +1 above thr, -1 below -thr, 0 between; no reset (JR-Tri-Cap)
    graded  a decimal amount: how far the charge is above thr (ReLU), no reset; exact learning, no stand-in (JR-ReLU-Cap)"""
    if output == "graded":
        g = F.relu(v - thr)
        return g, g, 0
    up, dn = (v - thr) / thr, (-v - thr) / thr
    if output == "band":
        p, m = ste((up > 0).float(), _ramp(up)), ste((dn > 0).float(), _ramp(dn))
        return p - m, p + m, 0
    p = Spike.apply(up)
    if output == "spike":
        return p, p, p
    m = Spike.apply(dn)
    return p - m, p + m, p - m


SUB = 4
TAUS = (0, 8, 64)            # in sub-steps: instant, ~2 steps, ~16 steps


def _logit(p):
    return math.log(p / (1 - p))


def _inv_softplus(y):
    return math.log(math.exp(y) - 1)


class SpikingCell(nn.Module):
    """The JR bio neuron family (same base cell as demo_0b green_light.SNN; copied so CPU tests don't inherit its GPU
    default device). Base: input arms with a time function each (traces with decays TAUS), leaky membrane, threshold,
    adaptive threshold, soft reset, firing rate over SUB sub-steps. Optional controls (each one a variant):
      cooldown  learned relative refractory period: after a spike the threshold jumps by gamma and recovers with its
                own learned speed kappa -> caps and shapes the firing rate (fast-spiking vs slow neurons)
      dale      Dale's law: every synapse has a FIXED sign (+ excitatory / - inhibitory, set at birth) and a learned
                magnitude >= 0, so learning changes how strong a synapse is, never its polarity
      liquid    each input arm learns its own time constants (the trace decays) instead of fixed 0 / ~2 / ~16 steps
      fatigue   short-term synaptic depression (Tsodyks-Markram): each input arm has a resource that a strong input
                uses up and that recovers over time (learned use U and recovery speed) -> responds to change, tires
                on constant input, a moment-to-moment variable synapse"""
    def __init__(self, n_in, h, taus=(0,), adapt=False, learn=False, eprop=False, cooldown=False, dale=False, liquid=False, fatigue=False,
                 sub=SUB, polarity=None, trinary=None, arm_gain=False, gain_bits=1, dendrites=0, branches=0, arm_bits=None, regrow=False,
                 output="spike", arms=None, arm_liquid=False, wiring=0, rewire=None, pid=False):
        """sub       sub-steps per step = PWM resolution (sub + 1 possible rates per step)
        polarity  +1 / -1: every input synapse has this fixed sign (an ON or an OFF receptor)  [neuron A]
        trinary   'trace' or 'arm': SIGN x GAIN synapses [neuron B]. Sign +1 / -1 fixed at birth (receptor type; one per
                  trace, or one for the whole arm). Gain >= 0 learned, stored with gain_bits bits (1 = off/on, the BitNet-
                  style trinary weight; 2, 4 = 4 / 16 levels; None = a 32-bit decimal). Gain 0 = pruned (no receptors) and
                  can grow back. An arriving spike (1) then adds +gain or -gain; no spike (0) adds nothing - so the arm's
                  contribution each instant is +g, 0 or -g.
        output    'spike' (1 / 0), 'signed' (+1 / 0 / -1 spikes) or 'band' (steady +1 / 0 / -1): see fire()
        arms      SINGLE-TRACE ARMS: every arm is ONE fading trace (one capacitor, one decay) with a FIXED sign and its own
                  learned gain >= 0; an input feeds one arm per decay (or two), and the body sums them.
                    'random'   1 arm per (input, decay), sign set at birth independently per arm
                    'ei'       2 arms per (input, decay) on the same trace: one excitatory, one inhibitory
                    'same'     control for 'ei': 2 arms per (input, decay), both with the same fixed sign
                  The trace count stays 3 per input in every case (two arms on one trace read the same capacitor).
        arm_liquid  each trace of each arm learns its own decay (per neuron, per input), instead of the shared fixed ones
        wiring    SPARSE WIRING: each neuron is connected to only `wiring` random input lines (0 = all of them, dense)
        rewire    None (wiring fixed at birth), 'swap' or 'grow': whole connections are removed and created while it
                  learns, see rewire()
        pid       PID ARMS: each input's 3 capacitors become a controller's three terms, each with its own learned weight:
                  P = the input now, I = its running (leaky) integral with a learned leak per input, D = its exact
                  change since the last sub-step. Same state count and weight count as the capacitor arms."""
        super().__init__()
        self.sub, self.trinary, self.arm_gain, self.gain_bits, self.dendrites = sub, trinary, arm_gain, gain_bits, dendrites
        self.branches, self.arm_bits, self.regrow, self.output = branches, arm_bits, regrow, output
        if branches:                            # BRANCH ARMS: each arm (dendrite branch) receives EVERY input's capacitors,
            # with its own weights, bias b_x and threshold, then its own output weight into the body. A true hidden layer
            # inside one cell, so one neuron can compute XOR (Poirazi & Mel 2003; Gidon et al. 2020 in human dendrites).
            self.w_br = nn.Parameter(torch.randn(h, branches, n_in * len(taus)) / math.sqrt(n_in * len(taus)) * 3)
            self.b_br = nn.Parameter(torch.zeros(h, branches))
            self.o_br = nn.Parameter(torch.tensor([1.0, -1.0] * branches)[:branches].repeat(h, 1))
            self.register_buffer("act_sum", torch.zeros(h, branches))
        if dendrites:                           # MICRO-NEURON ARMS: each input feeds `dendrites` arms; each arm has its own
            # capacitor weights, its own bias b_x and its own threshold (it passes relu(charge-sum + b_x), nothing below),
            # and its own output weight into the body (starts alternating + / -, learned). Poirazi, Brannon & Mel 2003.
            self.w_den = nn.Parameter(torch.randn(h, n_in, dendrites, len(taus)))
            self.b_den = nn.Parameter(torch.zeros(h, n_in, dendrites))
            self.o_den = nn.Parameter(torch.tensor([1.0, -1.0] * dendrites)[:dendrites].repeat(h, n_in, 1))
            self.register_buffer("act_sum", torch.zeros(h, n_in, dendrites))
        if (branches or dendrites) and arm_bits:   # arms in OUR format: sign (fixed) x gain (arm_bits bits, 0 = pruned)
            w = self.w_br if branches else self.w_den
            self.register_buffer("arm_sign", torch.where(w.detach() >= 0, 1.0, -1.0))
            self.arm_mag = nn.Parameter(torch.log(torch.expm1(w.detach().abs().clamp(min=0.05))))
        if (branches or dendrites) and regrow:     # start each arm just above its trigger point, so it is alive
            with torch.no_grad():
                (self.b_br if branches else self.b_den).fill_(0.5)
        self.act_n, self.regrown = 0, 0
        if arm_gain:                            # each arm's own thickness: how much of its synapses' signal reaches the cell
            self.g_in = nn.Parameter(torch.full((h, n_in), _inv_softplus(1.0)))
            self.g_rec = nn.Parameter(torch.full((h, h), _inv_softplus(1.0)))
        self.register_buffer("d", torch.tensor([math.exp(-1 / t) if t else 0. for t in taus]))
        self.K, self.h, self.n_in, self.eprop = len(taus), h, n_in, eprop
        self.cooldown, self.dale, self.liquid, self.fatigue = cooldown, dale, liquid, fatigue
        self.win, self.wrec = nn.Linear(n_in * self.K, h), nn.Linear(h * self.K, h, bias=False)
        self.wiring, self.rewire_mode = wiring, rewire
        self.pid = pid
        if pid:
            assert self.K == 3 and not (liquid or arms or branches or dendrites or fatigue), "PID arms replace the plain capacitors"
            self.pid_leak = nn.Parameter(torch.full((n_in,), _logit(math.exp(-1 / 64))))
        if wiring:                              # which input lines each neuron is connected to (1) or not (0)
            assert not (branches or dendrites or arm_liquid), "wiring masks the plain input weights only"
            keep = torch.rand(h, n_in).argsort(1)[:, :wiring]
            self.register_buffer("wmask", torch.zeros(h, n_in).scatter_(1, keep, 1.0))
            self.register_buffer("gacc", torch.zeros(h, n_in))     # error signal arriving at every line, wired or not
        with torch.no_grad():
            self.win.weight.mul_(3)
            self.win.bias.fill_(0.9)            # rest just under threshold (1.0): silent, but one input away from firing
        if polarity is not None:
            dale = self.dale = True
            with torch.no_grad():
                self.win.weight.abs_().mul_(polarity)
        self.arms, self.arm_liquid = arms, arm_liquid
        if arms:                                # single-trace arms: sign (fixed) x gain (learned >= 0) per arm
            for nm, w, n in (("in", self.win.weight, n_in), ("rec", self.wrec.weight, h)):
                w = w.detach().view(h, self.K, n)
                s0, m0 = torch.where(w >= 0, 1.0, -1.0), w.abs().clamp(min=0.05)
                if arms == "random":            # starts as exactly the same function as TraceSign
                    sign, mag = s0[..., None], m0[..., None]
                elif arms == "same":            # two arms share the sign; their gains start at half each
                    sign, mag = s0[..., None].repeat(1, 1, 1, 2), (m0 / 2).clamp(min=0.05)[..., None].repeat(1, 1, 1, 2)
                else:                           # 'ei': the arm matching the initial sign carries the weight
                    sign = torch.tensor([1.0, -1.0]).expand(h, self.K, n, 2).clone()
                    mag = torch.stack([torch.where(s0 > 0, m0, 0.05), torch.where(s0 < 0, m0, 0.05)], -1)
                self.register_buffer(f"asign_{nm}", sign)
                setattr(self, f"amag_{nm}", nn.Parameter(torch.log(torch.expm1(mag))))
            if arm_liquid:                      # one learned decay per (neuron, trace, input); the instant trace stays instant
                d0 = torch.tensor([_logit(min(max(float(v), 0.05), 0.999)) for v in self.d])
                self.adecay = nn.Parameter(d0.view(1, -1, 1).repeat(h, 1, n_in))
        if dale or trinary:                     # sign fixed at birth, magnitude learned
            w = self.win.weight.detach()
            sign = torch.where(w >= 0, 1.0, -1.0)
            if trinary == "arm":                # one sign per input arm, shared by its traces
                sign = sign.view(h, self.K, n_in)[:, :1].expand(h, self.K, n_in).reshape(h, -1).clone()
            self.register_buffer("sign", sign)
            self.mag = nn.Parameter(torch.log(torch.expm1(w.abs().clamp(min=0.05))))
        if trinary:
            wr = self.wrec.weight.detach()
            rs = torch.where(wr >= 0, 1.0, -1.0)
            if trinary == "arm":
                rs = rs.view(h, self.K, h)[:, :1].expand(h, self.K, h).reshape(h, -1).clone()
            self.register_buffer("rsign", rs)
            self.rmag = nn.Parameter(torch.log(torch.expm1(wr.abs().clamp(min=0.05))))
        if liquid:                              # learned decays for the slow traces (the instant trace stays instant)
            self.dlogit = nn.Parameter(torch.tensor([_logit(min(max(float(v), 0.05), 0.999)) for v in self.d]))
        if fatigue:
            self.use = nn.Parameter(torch.full((n_in,), _logit(0.2)))
            self.recover = nn.Parameter(torch.full((n_in,), _logit(math.exp(-1 / 16))))
        if cooldown:
            self.gamma = nn.Parameter(torch.full((h,), _inv_softplus(1.0)))
            self.kappa = nn.Parameter(torch.full((h,), _logit(math.exp(-1 / 2))))
        cell = dict(alpha=_logit(math.exp(-1 / 8)), theta=_inv_softplus(1.0),
                    beta=_inv_softplus(1.8) if adapt else -30., rho=_logit(math.exp(-1 / 64)))
        for k, v in cell.items():
            t = torch.full((h,), v)
            if learn and (adapt or k != "beta"):
                setattr(self, k, nn.Parameter(t))
            else:
                self.register_buffer(k, t)

    FAST = True                                 # exact speed-up (same maths), see _fast_ok

    def _fast_ok(self):
        """PROJECT, THEN FADE: the capacitors are linear, so fading the weighted sum W.x gives exactly what weighting the
        faded inputs gives, with the weights applied once per input instead of once per capacitor per sub-step (and once
        per held picture: a repeated input is not recomputed). Not for designs whose input path is not linear in x per
        step (fatigue, PID arms, micro arms, own-decay arms)."""
        return self.FAST and not (self.fatigue or self.pid or self.dendrites or self.arm_liquid)

    def init(self, B):
        dev = self.win.weight.device                                       # start on the neuron's own device (GPU too)
        z = lambda *sh: torch.zeros(B, *sh, device=dev)
        self._wx_key = None
        fast = self._fast_ok()
        first = (z(self.K, self.h, max(self.branches, 1)) if fast else z(self.K, self.n_in))   # projected traces when fast
        st = first, z(self.K, self.h), z(self.h), z(self.h), z(self.h), z(self.h), torch.ones(B, self.n_in, device=dev)
        return (*st, z(self.h, self.K, self.n_in)) if self.arm_liquid else st     # per-neuron traces when decays are its own

    def _arms_w(self, nm):
        """(h, K, n) net weight on each trace = sum over the arms reading it of sign x gain."""
        return (getattr(self, f"asign_{nm}") * F.softplus(getattr(self, f"amag_{nm}"))).sum(-1)

    def forward(self, x, st):
        xi, zi, v, a, z, q, res, *own = st
        if self.liquid:
            d_in = torch.where(self.d > 0, torch.sigmoid(self.dlogit), torch.zeros_like(self.d)).view(1, -1, 1)
        else:
            d_in = self.d.view(1, -1, 1)
        d = self.d.view(1, -1, 1)
        if self.arms:
            w_arms = self._arms_w("in")
            w_in, w_rec = w_arms.reshape(self.h, -1), self._arms_w("rec").reshape(self.h, -1)
            if self.arm_liquid:
                d_own = torch.where(self.d.view(1, -1, 1) > 0, torch.sigmoid(self.adecay), torch.zeros_like(self.adecay))
        elif self.trinary:
            w_in, w_rec = self._tri(self.sign, self.mag, self.gain_bits), self._tri(self.rsign, self.rmag, self.gain_bits)
        else:
            w_in = self.sign * F.softplus(self.mag) if self.dale else self.win.weight
            w_rec = self.wrec.weight
        if self.wiring:                         # unwired lines carry nothing; the error signal still reaches them
            w_in = (w_in.view(self.h, self.K, self.n_in) * self.wmask[:, None]).reshape(self.h, -1)
            if self.rewire_mode and w_in.requires_grad:
                w_in.register_hook(self._wire_signal)
        if self.arm_gain:                       # synapse (-1 / 0 / +1) x arm thickness (graded, >= 0), shared by the arm's traces
            g_in, g_rec = F.softplus(self.g_in), F.softplus(self.g_rec)
            w_in = (w_in.view(self.h, self.K, self.n_in) * g_in[:, None]).reshape(self.h, -1)
            w_rec = (w_rec.view(self.h, self.K, self.h) * g_rec[:, None]).reshape(self.h, -1)
        al, th, be, rh = torch.sigmoid(self.alpha), F.softplus(self.theta), F.softplus(self.beta), torch.sigmoid(self.rho)
        w_arm = self._arm_w() if (self.branches or self.dendrites) else None     # once per step: same in every sub-step
        fast = self._fast_ok()
        if fast:                                   # W x per capacitor, once per input (reused while the same input is held)
            key = (x.data_ptr(), x.shape, x.stride())
            if key != self._wx_key:
                if self.branches:
                    wx = torch.einsum("bn,hjkn->bkhj", x, w_arm.view(self.h, self.branches, self.K, self.n_in))
                else:
                    wx = torch.einsum("bn,hkn->bkh", x, w_in.view(self.h, self.K, self.n_in))[..., None]
                self._wx_key, self._wx = key, wx
            wx = self._wx
            d_p = d_in.view(1, -1, 1, 1)
        rate = 0
        for _ in range(self.sub):
            if self.fatigue:                    # the synapse delivers only what its resource allows, then tires
                u, rec = torch.sigmoid(self.use), torch.sigmoid(self.recover)
                drive = x * res
                res = res + (1 - rec) * (1 - res) - u * drive
                res = res.clamp(0, 1)
            else:
                drive = x
            if fast:
                xi = d_p * xi + (1 - d_p) * wx                                # (B, K, h, branches): faded weighted input
            elif self.pid:                        # rows: P (now), I (leaky integral), D (change since the last sub-step)
                lam = torch.sigmoid(self.pid_leak)
                xi = torch.stack([drive, lam * xi[:, 1] + (1 - lam) * drive, drive - xi[:, 0]], 1)
            else:
                xi = d_in * xi + (1 - d_in) * drive[:, None]
            zi = d * zi + (1 - d) * (z.detach() if self.eprop else z)[:, None]
            if self.branches:                   # each branch combines all inputs, decides for itself, then the body sums
                u = (xi.sum(1) if fast else torch.einsum("bf,hjf->bhj", xi.flatten(1), w_arm)) + self.b_br
                self._track(u)
                drive = (F.relu(u) * self.o_br).sum(2) + self.win.bias
            elif self.dendrites:                # each arm decides for itself first, then the body sums the arms
                u = torch.einsum("bki,hijk->bhij", xi, w_arm) + self.b_den
                self._track(u)
                drive = (F.relu(u) * self.o_den).sum((2, 3)) + self.win.bias
            elif self.arm_liquid:               # each arm's own capacitor: (B, h, K, n_in)
                own[0] = d_own * own[0] + (1 - d_own) * drive[:, None, None, :]
                drive = (own[0] * w_arms).sum((2, 3)) + self.win.bias
            else:
                drive = xi.sum((1, 3)) + self.win.bias if fast else F.linear(xi.flatten(1), w_in, self.win.bias)
            v = al * v + (1 - al) * (drive + F.linear(zi.flatten(1), w_rec))
            thr = th + be * a
            if self.cooldown:
                thr = thr + F.softplus(self.gamma) * q
            z, act, reset = fire(v, thr, self.output)
            v = v - (reset * thr).detach()
            a = rh * a + (1 - rh) * act
            if self.cooldown:
                q = torch.sigmoid(self.kappa) * q + act
            rate = rate + z / self.sub
        self.rate = rate
        return rate, (xi, zi, v, a, z, q, res, *own)

    def _arm_w(self):
        w = self.w_br if self.branches else self.w_den
        if not self.arm_bits:
            return w
        rows = w.shape[-1]
        return self._tri(self.arm_sign.reshape(-1, rows), self.arm_mag.reshape(-1, rows), self.arm_bits).view_as(w)

    @torch.no_grad()
    def _track(self, u):
        self.act_sum += (u > 0).float().mean(0)
        self.act_n += 1

    def arm_activity(self):
        return self.act_sum / max(self.act_n, 1)

    @torch.no_grad()
    def prune_regrow(self, min_rate=0.02):
        """USE IT OR LOSE IT: an arm active less than min_rate of the time since the last check is pruned and a fresh arm
        sprouts in its place (new random synapses, trigger point just below its new input). Returns how many."""
        dead = self.arm_activity() < min_rate
        n = int(dead.sum())
        if n:
            src = self.arm_mag if self.arm_bits else (self.w_br if self.branches else self.w_den)
            fresh = torch.randn_like(src)
            if self.arm_bits:
                self.arm_sign[dead] = torch.where(fresh[dead] >= 0, 1.0, -1.0)
                src[dead] = torch.log(torch.expm1(fresh[dead].abs().clamp(min=0.05)))
            else:
                src[dead] = fresh[dead] * (3 / math.sqrt(src.shape[-1]) if self.branches else 1.0)
            (self.b_br if self.branches else self.b_den)[dead] = 0.5
            self.regrown += n
        self.act_sum.zero_()
        self.act_n = 0
        return n

    def _wire_signal(self, g):
        self.gacc += g.detach().view(self.h, self.K, self.n_in).abs().sum(1)

    @torch.no_grad()
    def rewire(self, n=2, drop=0.1):
        """USE IT OR LOSE IT for whole connections (structural plasticity).
          'swap'  remove the n weakest connections and connect the n silent lines with the largest error signal
                  (RigL, Evci et al. 2020): the number of connections stays fixed
          'grow'  remove connections weaker than drop x the neuron's average connection; connect up to n silent lines
                  whose error signal beats its average wired line's: the number of connections can rise or fall
        A new connection starts at weight 0 and is learned from there. The strongest connection is never removed.
        Returns (removed, added)."""
        on = self.wmask > 0
        stored = self.win.parametrizations.weight.original if parametrize.is_parametrized(self.win, "weight") else self.win.weight
        W = stored.view(self.h, self.K, self.n_in)                                # the stored weights (trinary: their shadow)
        w, g, k_on = W.norm(dim=1), self.gacc, on.sum(1, keepdim=True).clamp(min=1)
        if self.rewire_mode == "swap":
            weak = torch.zeros_like(on).scatter_(1, w.masked_fill(~on, math.inf).topk(n, 1, largest=False).indices, True) & on
            want = g.masked_fill(on, -1.0)
            top = want.topk(n, 1)
            new = torch.zeros_like(on).scatter_(1, top.indices, top.values >= 0)
        else:
            weak = on & (w < drop * (w * on).sum(1, keepdim=True) / k_on)
            want = g.masked_fill(on | (g <= (g * on).sum(1, keepdim=True) / k_on), -1.0)
            top = want.topk(n, 1)
            new = torch.zeros_like(on).scatter_(1, top.indices, top.values > 0)
        weak[torch.arange(self.h), w.masked_fill(~on, -1.0).argmax(1)] = False
        self.wmask[weak], self.wmask[new] = 0.0, 1.0
        W.mul_((~(weak | new)).float()[:, None])
        self.gacc.zero_()
        return int(weak.sum()), int(new.sum())

    @staticmethod
    def _tri(sign, mag, bits=1):
        """sign (fixed) x gain. bits=1: gain is 0 (pruned) or one learned scale per neuron; bits=k: 2^k levels from 0 to
        the scale; bits=None: any decimal >= 0."""
        m = F.softplus(mag)
        if bits is None:
            return sign * m
        levels = 2 ** bits - 1
        s = m.mean(1, keepdim=True) * (1 if levels == 1 else 2)
        soft = (m / s).clamp(0, 1) * levels
        return sign * s * ste(soft.round(), soft) / levels


class GRUUnit(nn.Module):
    def __init__(self, n_in, h):
        super().__init__()
        self.cell, self.h = nn.GRUCell(n_in, h), h

    def init(self, B):
        return torch.zeros(B, self.h, device=next(self.parameters()).device)          # on the unit's own device (GPU too)

    def forward(self, x, st):
        st = self.cell(x, st)
        self.rate = torch.sigmoid(4 * st)
        return self.rate, st


class CfCUnit(nn.Module):
    """Closed-form continuous-time (liquid) cell:  h' = s * g + (1 - s) * k,  s = sigmoid(-f * dt);
    f, g, k are small layers of [input, state]. Hasani et al., Nature Machine Intelligence 2022."""
    def __init__(self, n_in, h):
        super().__init__()
        self.f, self.g, self.k, self.h = nn.Linear(n_in + h, h), nn.Linear(n_in + h, h), nn.Linear(n_in + h, h), h

    def init(self, B):
        return torch.zeros(B, self.h, device=next(self.parameters()).device)          # on the unit's own device (GPU too)

    def forward(self, x, st):
        u = torch.cat([x, st], 1)
        s = torch.sigmoid(-self.f(u))
        st = s * torch.tanh(self.g(u)) + (1 - s) * torch.tanh(self.k(u))
        self.rate = torch.sigmoid(4 * st)
        return self.rate, st


TIME = {
    "LIF": lambda n_in, h: SpikingCell(n_in, h),
    "ALIF": lambda n_in, h: SpikingCell(n_in, h, adapt=True),
    "JR-Spike-Cap": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True),
    "JR-Spike-Cap-Cooldown": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, cooldown=True),
    "JR-Spike-Cap-FixedSign": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, dale=True),
    "JR-Spike-Cap-Liquid": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, liquid=True),
    "JR-Spike-Cap-Fatigue": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, fatigue=True),
    "JR-Spike-MicroArms": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, dendrites=2),
    "JR-Spike-Cap-All": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, cooldown=True, dale=True, liquid=True, fatigue=True),
    "JR-Spike-NoCap": lambda n_in, h: SpikingCell(n_in, h, (0,), learn=True),
    "JR-Tri-Cap": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, output="band"),
    "JR-Tri-Cap-Spike": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, output="signed"),
    "JR-Spike-PID": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, pid=True),
    "JR-Tri-PID": lambda n_in, h: SpikingCell(n_in, h, TAUS, adapt=True, learn=True, pid=True, output="band"),
    "GRU unit": lambda n_in, h: GRUUnit(n_in, h),
    "CfC (liquid) unit": lambda n_in, h: CfCUnit(n_in, h),
}


def run_time(cell, X, learn_last=0):
    """X: (B, T, n_in) -> rate per step (B, T, h).
    learn_last=k > 0: SETTLE, THEN LEARN. The first T - k steps run without recording a gradient (the cell settles on
    the input, cheap); only the last k steps are learned from. Real-time learning: no back-propagation through the
    whole history. 0 = learn through every step (back-propagation through time)."""
    st, out, T = cell.init(X.shape[0]), [], X.shape[1]
    for t in range(T):
        if learn_last and t == T - learn_last:
            cell._wx_key = None                 # the cached projection was made without a gradient: make it again
        with torch.set_grad_enabled(torch.is_grad_enabled() and not (learn_last and t < T - learn_last)):
            r, st = cell(X[:, t], st)
        out.append(r)
    return torch.stack(out, 1)

OURS |= {k for k in TIME if k.startswith("JR")}


def short(d):
    """Column label for printed tables."""
    return d.replace("JR-Spike-", "").replace("JR-Sensor-", "Sensor-").replace("JR-Tri-", "Tri-").replace("Arms", "").replace("SignGain", "SG")
