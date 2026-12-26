"""
LIQUID NEURONS, BESIDE THE UNIVERSAL PERCEPTRON. Written for labs/perceptron/ep09_liquid_vs_universal (2026-11-22).
This file is NOT a copy from the playground (sync.py does not track it) and it does not change universal_neuron.py.

Three time rules, one line each (v = the neuron's charge, dt = the real time since the last tick):

  Universal capacitor     v <- a v + (1 - a) I                    a = one constant per neuron (learned or fixed)
  (universal_neuron.py)   I = W x + bias + R z                    W, R are -1 / 0 / +1; dt is not an input
                          Its `liquid` knob makes each input arm's decay d_k a LEARNED CONSTANT. It never looks at x.

  LTC (liquid)            C dv_i/dt = -g_i (v_i - vleak_i) - sum_j w_ji s_ji(v_j) (v_i - E_ji)
  class LTC               s_ji(v_j) = sigmoid(sigma_ji (v_j - mu_ji))        a gate opened by the SENDING neuron
                          so the speed of neuron i is (g_i + sum_j w_ji s_ji) / C: it changes with its inputs.
                          Solved by the authors' fused step, `unfolds` (6) times per tick, cm_t = C / (dt / unfolds):
                              v_i <- (cm_t v_i + g_i vleak_i + sum_j w_ji s_ji E_ji) / (cm_t + g_i + sum_j w_ji s_ji + eps)
                          The senses are synapses of the same form (their own w, mu, sigma, E), computed once per
                          tick; the input passes x * input_w + input_b first; the answer is v_motor * output_w + output_b.
                          Every number is a decimal. w, g and C are kept positive with softplus (the reference
                          library's "implicit constraints" setting). Birth values, as I recall the library's:
                          g 0.001..1, vleak -0.2..0.2, C 0.4..0.6, w 0.001..1 (before softplus), sigma 3..8,
                          mu 0.3..0.8, E = +1 or -1 (here: equal chance), input_w = output_w = 1, the biases 0.
                          Source: Hasani, Lechner, Amini, Rus, Grosu, "Liquid Time-constant Networks" (AAAI 2021), and
                          the cell of "Neural circuit policies" (Lechner et al. 2020). WRITTEN FROM THE EQUATIONS:
                          the authors' `ncps` package is not installed on this machine, so the cell was NOT
                          cross-checked against the reference library. check() tests it against its own equation.

  LTCTrinary              the same cell; each synapse matrix is T = (-1 / 0 / +1) x one scale (N._Ternary, the same
                          rule as the Universal Perceptron). Strength = |T|, the SIGN of T is the sign of the reversal
                          potential (E = sign(T) x |E learned|): -1 pulls down, 0 is no synapse, +1 pulls up.
                          sigma, mu, |E|, g, vleak, C and the two affine maps stay decimal.

  Hybrid                  the Universal capacitor neuron with ONE change: the leak follows the present drive.
  class Hybrid                I    = W x + bias + R z                      (unchanged: -1 / 0 / +1 weights)
                              leak = sigmoid(a + b |I|)                    a, b: 2 learned decimals per neuron
                              v    <- leak^dt v + (1 - leak^dt) I          dt = `elapsed` (left out: dt = 1)
                              output, threshold, reset: N.fire, exactly as in Universal
                          b < 0: a strong drive makes the neuron fast; b > 0: a strong drive makes it hold.
                          b = 0: leak = sigmoid(a), the Universal capacitor neuron, bit for bit (checked below).
                          Extra work per neuron per tick over the capacitor: 1 absolute value, 1 multiply, 1 add,
                          1 sigmoid (and 1 power when `elapsed` is given). It is built AROUND a real `Universal`
                          (self.core), whose weights, bias, threshold and leak it uses; only the charge line differs.

  CfC                     the closed-form liquid cell (Hasani et al., Nature Machine Intelligence 2022), default mode,
  class CfC               NO backbone layer (so it has only its h neurons):   u = [x, h]
                              h <- tanh(F1 u) (1 - s) + s tanh(F2 u),   s = sigmoid((Ta u) dt + Tb u)
                          also written from the paper's equations, not cross-checked against the library.

    python3 labs/neuron/liquid_neuron.py      # the checks
"""
import math
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.nn.utils.parametrize as parametrize  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import neurons as N  # noqa: E402
import universal_neuron as U  # noqa: E402


def full_wiring(n_in, h, n_out):
    """every neuron reads every sense and every neuron; the first n_out neurons are the motor neurons."""
    return {"in": torch.ones(h, n_in), "rec": torch.ones(h, h), "motor": list(range(n_out))}


def worm_wiring(n_in, inter=12, command=6, motor=1):
    """the worm layout of labs/games-drive/drive.py: senses -> inter -> command (wired to each other) -> motor.
    masks are [receiving neuron, sender]."""
    h = inter + command + motor
    mi, mr = torch.zeros(h, n_in), torch.zeros(h, h)
    mi[:inter] = 1
    mr[inter:inter + command, :inter + command] = 1
    mr[inter + command:, inter:inter + command] = 1
    return {"in": mi, "rec": mr, "motor": list(range(inter + command, h))}


class LTC(nn.Module):
    """the liquid time-constant cell (equations in the file's docstring). forward(x, v, elapsed) -> (answer, v)."""
    def __init__(self, n_in, h, n_out, wiring=None, unfolds=6, eps=1e-8):
        super().__init__()
        wiring = wiring or full_wiring(n_in, h, n_out)
        self.h, self.n_in, self.unfolds, self.eps, self.motor = h, n_in, unfolds, eps, list(wiring["motor"])
        assert len(self.motor) == n_out
        self.register_buffer("mask", wiring["rec"].T.clone().float())            # [sender, receiver]
        self.register_buffer("sensory_mask", wiring["in"].T.clone().float())
        u = lambda lo, hi, *s: nn.Parameter(torch.rand(*s) * (hi - lo) + lo)
        pol = lambda *s: (torch.randint(0, 2, s) * 2 - 1).float()
        self.gleak, self.vleak, self.cm = u(0.001, 1.0, h), u(-0.2, 0.2, h), u(0.4, 0.6, h)
        self.w, self.sigma, self.mu = u(0.001, 1.0, h, h), u(3, 8, h, h), u(0.3, 0.8, h, h)
        self.erev = nn.Parameter(pol(h, h))
        self.sensory_w, self.sensory_sigma, self.sensory_mu = u(0.001, 1.0, n_in, h), u(3, 8, n_in, h), u(0.3, 0.8, n_in, h)
        self.sensory_erev = nn.Parameter(pol(n_in, h))
        self.input_w, self.input_b = nn.Parameter(torch.ones(n_in)), nn.Parameter(torch.zeros(n_in))
        self.output_w, self.output_b = nn.Parameter(torch.ones(n_out)), nn.Parameter(torch.zeros(n_out))

    def init(self, B):
        return torch.zeros(B, self.h, device=self.gleak.device)

    def synapses(self):
        """-> strength >= 0 and reversal potential, for the neuron synapses and for the sense synapses."""
        return F.softplus(self.w) * self.mask, self.erev, F.softplus(self.sensory_w) * self.sensory_mask, self.sensory_erev

    def conductance(self, x, v):
        """what the time constant is made of: (leak g, total open synapse strength) per neuron, for senses x, state v."""
        w, _, sw, _ = self.synapses()
        x = x * self.input_w + self.input_b
        s = (sw * torch.sigmoid((x[:, :, None] - self.sensory_mu) * self.sensory_sigma)).sum(1)
        return F.softplus(self.gleak), s + (w * torch.sigmoid((v[:, :, None] - self.mu) * self.sigma)).sum(1)

    def forward(self, x, v, elapsed=1.0):
        w, erev, sw, serev = self.synapses()
        x = x * self.input_w + self.input_b
        s_act = sw * torch.sigmoid((x[:, :, None] - self.sensory_mu) * self.sensory_sigma)          # (B, senses, h)
        num_s, den_s = (s_act * serev).sum(1), s_act.sum(1)
        if torch.is_tensor(elapsed):
            elapsed = elapsed.reshape(-1, 1)
        cm_t = F.softplus(self.cm) / (elapsed / self.unfolds)
        gleak = F.softplus(self.gleak)
        for _ in range(self.unfolds):
            w_act = w * torch.sigmoid((v[:, :, None] - self.mu) * self.sigma)                     # (B, sender, receiver)
            num = cm_t * v + gleak * self.vleak + (w_act * erev).sum(1) + num_s
            den = cm_t + gleak + w_act.sum(1) + den_s
            v = num / (den + self.eps)
        return v[:, self.motor] * self.output_w + self.output_b, v


class LTCTrinary(LTC):
    """LTC with -1 / 0 / +1 synapses (one scale per matrix); the sign is the sign of the reversal potential."""
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        with torch.no_grad():                 # the same starting strengths and signs as LTC, then made -1 / 0 / +1
            # x (all places / wired places): the scale is the mean over the whole matrix, unwired places included,
            # so this keeps a wired synapse's starting strength the same in a sparse layout as in a full one
            m, sm = self.mask, self.sensory_mask
            self.w.copy_(F.softplus(self.w) * torch.sign(self.erev) * m * m.numel() / m.sum())
            self.sensory_w.copy_(F.softplus(self.sensory_w) * torch.sign(self.sensory_erev) * sm * sm.numel() / sm.sum())
        parametrize.register_parametrization(self, "w", N._Ternary())
        parametrize.register_parametrization(self, "sensory_w", N._Ternary())

    def synapses(self):
        w, sw = self.w * self.mask, self.sensory_w * self.sensory_mask
        return w.abs(), torch.sign(w).detach() * self.erev.abs(), sw.abs(), torch.sign(sw).detach() * self.sensory_erev.abs()


class Hybrid(nn.Module):
    """the Universal capacitor neuron whose leak follows its drive: leak = sigmoid(a + b |I|) (file docstring).
    follow=False freezes b at 0: the Universal capacitor neuron with an `elapsed` argument and nothing else.
    forward(x, state, elapsed) -> (output, state), the same state tuple as Universal."""
    def __init__(self, n_in, h, out="graded", rec=True, follow=True, reset="subtract"):
        super().__init__()
        self.core = U.Universal(n_in, h, out=out, taus=(0,), memory=True, rec=rec, learn=True, reset=reset)
        self.h, self.n_in = h, n_in
        self.b = nn.Parameter(torch.zeros(h), requires_grad=follow)        # a is self.core.alpha

    def init(self, B):
        return self.core.init(B)

    def leak(self, drive, elapsed=None):
        u = self.core.alpha + self.b * drive.abs()
        if elapsed is None or (not torch.is_tensor(elapsed) and elapsed == 1):
            return torch.sigmoid(u)
        # leak^dt as exp(dt x log sigmoid): the same number. Written sigmoid(u) ** dt, a leak that rounds to exactly 0
        # with dt < 1 has an infinite slope, and training stopped on a not-a-number (episode 9's first run, T3, 3 of 3 seeds)
        return torch.exp(F.logsigmoid(u) * (elapsed.reshape(-1, 1) if torch.is_tensor(elapsed) else elapsed))

    def forward(self, x, st, elapsed=None):
        c = self.core
        _, _, v, a, z = st
        wx = F.linear(x, c.win.weight)
        inp = wx + c.win.bias + (F.linear(z, c.wrec.weight) if c.rec else 0)
        k = self.leak(inp, elapsed)
        v = k * v + (1 - k) * inp
        thr = F.softplus(c.theta) + F.softplus(c.beta) * a
        z, act, reset = N.fire(v, thr, c.out)
        if c.empty and torch.is_tensor(reset):
            v = v * (1 - reset.abs()).detach()
        else:
            v = v - (reset * thr).detach()
        rh = torch.sigmoid(c.rho)
        a = rh * a + (1 - rh) * act
        self.rate = z
        return z, (wx[:, None], z[:, None], v, a, z)


class CfC(nn.Module):
    """closed-form liquid cell, default mode, no backbone (file docstring). forward(x, h, elapsed) -> (h, h)."""
    def __init__(self, n_in, h):
        super().__init__()
        self.h = h
        self.f1, self.f2, self.ta, self.tb = (nn.Linear(n_in + h, h) for _ in range(4))

    def init(self, B):
        return torch.zeros(B, self.h, device=self.f1.bias.device)

    def forward(self, x, h, elapsed=1.0):
        u = torch.cat([x, h], 1)
        if torch.is_tensor(elapsed):
            elapsed = elapsed.reshape(-1, 1)
        s = torch.sigmoid(self.ta(u) * elapsed + self.tb(u))
        h = torch.tanh(self.f1(u)) * (1 - s) + s * torch.tanh(self.f2(u))
        return h, h


# ------------------------------------------------------------------------------------------------ the checks
def check_reduction():
    """Hybrid with b = 0 is the Universal capacitor neuron: the same weights give the same outputs and charges,
    bit for bit, for every output rule; and the same learning signal on every shared number, to rounding."""
    g = torch.Generator().manual_seed(3)
    X = torch.randn(8, 60, 5, generator=g) * 2
    worst = 0.0
    for out in ("graded", "steady band", "spike", "signed"):
        for rec in (False, True):
            torch.manual_seed(1)
            hy = Hybrid(5, 12, out=out, rec=rec)
            un = U.Universal(5, 12, out=out, taus=(0,), memory=True, rec=rec, learn=True)
            un.load_state_dict(hy.core.state_dict())
            with torch.no_grad():                                  # leaks and thresholds that differ per neuron
                for m in (hy.core, un):
                    m.alpha.copy_(torch.linspace(-2, 3, 12))
                    m.theta.copy_(torch.linspace(-1, 1, 12))
            for elapsed in (None, 1.0):
                sh, su, grads = hy.init(8), un.init(8), []
                for net, st, kw in ((hy, sh, dict(elapsed=elapsed)), (un, su, {})):
                    net.zero_grad()
                    outs, charges = [], []
                    for t in range(X.shape[1]):
                        z, st = net(X[:, t], st, **kw)
                        outs.append(z)
                        charges.append(st[2])
                    outs, charges = torch.stack(outs), torch.stack(charges)
                    (outs * torch.arange(12.0)).sum().backward()
                    core = net.core if net is hy else net
                    grads.append((outs.detach(), charges.detach(), {k: p.grad for k, p in core.named_parameters() if p.grad is not None}))
                (zo, vo, go), (zu, vu, gu) = grads
                assert torch.equal(zo, zu) and torch.equal(vo, vu), (out, rec, elapsed)
                assert go.keys() == gu.keys(), (out, rec, elapsed)
                for k in go:                                       # the same sums in another order: equal to rounding
                    worst = max(worst, float((go[k] - gu[k]).abs().max() / gu[k].abs().max().clamp(min=1e-12)))
    assert worst < 1e-4, worst
    print("  Hybrid with b = 0 == Universal capacitor neuron: outputs and charges bit for bit over 60 ticks; output rules "
          "graded, steady band, spike, signed; with and without recurrent weights; elapsed left out and = 1   OK")
    print(f"  the learning signal on every shared number agrees to rounding (largest difference {worst:.1e} of the largest value)   OK")
    hy = Hybrid(5, 12)
    with torch.no_grad():
        hy.b.fill_(-0.5)
        z1 = hy(X[:, 0], hy.init(8))[1][2]
        z0 = hy.core(X[:, 0], hy.init(8))[1][2]
    assert not torch.equal(z1, z0)
    print(f"  and with b = -0.5 it is a different neuron: largest change in a charge after one tick {float((z1 - z0).abs().max()):.3f}   OK")


def _rise(trace, dt):
    """time for a trace that starts at 0 to cover 63.2% of the way to its last value."""
    goal = (1 - math.exp(-1)) * trace[-1]
    i = int((trace.abs() >= abs(goal)).nonzero()[0])
    return (i + 1) * dt


def check_time_constant():
    """one neuron, one sense, a step input that stays on. LTC: the time to 63% depends on the input's strength.
    Universal capacitor: it does not. Hybrid (b not 0): it does."""
    print("  step response of ONE neuron (time to cover 63.2% of the way to where it settles)")
    dt, T = 0.01, 4000
    cell = LTC(1, 1, 1, wiring={"in": torch.ones(1, 1), "rec": torch.zeros(1, 1), "motor": [0]})
    isp = N._inv_softplus
    with torch.no_grad():
        cell.gleak.fill_(isp(0.1)); cell.vleak.fill_(0.0); cell.cm.fill_(isp(1.0))
        cell.sensory_w.fill_(isp(1.0)); cell.sensory_mu.fill_(0.5); cell.sensory_sigma.fill_(5.0); cell.sensory_erev.fill_(1.0)
        print("    LTC, leak g = 0.1, C = 1, one sense synapse w = 1, mu = 0.5, sigma = 5, E = 1; time step 0.01")
        times = {}
        for x in (0.3, 0.5, 1.0):
            v, tr = cell.init(1), []
            for _ in range(T):
                _, v = cell(torch.tensor([[x]]), v, elapsed=dt)
                tr.append(float(v))
            g, s = cell.conductance(torch.tensor([[x]]), cell.init(1))
            tau, settle = 1.0 / float(g + s), float(s / (g + s))
            times[x] = _rise(torch.tensor(tr), dt)
            print(f"      input {x:.1f}: measured {times[x]:.2f}   C / (g + w s(x)) = {tau:.2f}   settles at {tr[-1]:.3f} "
                  f"(the equation's resting point {settle:.3f})")
            assert abs(times[x] - tau) < 0.05 * tau + 2 * dt and abs(tr[-1] - settle) < 1e-3
        assert times[0.3] > 2 * times[1.0]
        # one coarse tick of elapsed 1 against 100 fine ticks of 0.01 (the fused step is first order in the tick)
        v1 = cell(torch.tensor([[1.0]]), cell.init(1), elapsed=1.0)[1]
        v2 = cell.init(1)
        for _ in range(100):
            _, v2 = cell(torch.tensor([[1.0]]), v2, elapsed=0.01)
        print(f"      one tick of elapsed 1 (6 sub-steps) reaches {float(v1):.3f}; 100 ticks of elapsed 0.01 reach {float(v2):.3f}")

        def ticks(net, x, **kw):
            st, tr = net.init(1), []
            for _ in range(400):
                _, st = net(torch.tensor([[x]]), st, **kw)
                tr.append(float(st[2]))
            return _rise(torch.tensor(tr), 1)
        un = U.Universal(1, 1, out="graded", taus=(0,), memory=True, rec=False, learn=True)
        hy = Hybrid(1, 1, rec=False)
        hy.core.load_state_dict(un.state_dict())
        hy.b.fill_(-1.0)
        for m in (un, hy.core):
            m.win.bias.fill_(0.0)
        wgt = float(un.win.weight)
        print(f"    Universal capacitor (leak e^-1/8, weight {wgt:.2f}), and the Hybrid on the same neuron with b = -1; in ticks")
        res = {}
        for x in (0.3, 1.0, 3.0):
            res[x] = (ticks(un, x), ticks(hy, x), ticks(hy, x, elapsed=0.5))
            print(f"      input {x:.1f}: Universal {res[x][0]:.0f} ticks   Hybrid {res[x][1]:.0f} ticks   Hybrid told each tick is 0.5 long: {res[x][2]:.0f} ticks")
        assert res[0.3][0] == res[3.0][0] and res[0.3][1] > res[3.0][1] and res[0.3][2] > res[0.3][1]
    hy = Hybrid(3, 4, rec=False)                              # a leak that rounds to 0, a time step under 1: finite slope
    with torch.no_grad():
        hy.b.fill_(-200.0)
    v = hy(torch.ones(2, 3) * 5, hy.init(2), elapsed=torch.tensor([0.4, 1.6]))[1][2]
    v.sum().backward()
    assert all(torch.isfinite(p.grad).all() for p in hy.parameters() if p.grad is not None)
    print("    Hybrid with a leak that rounds to exactly 0 and elapsed 0.4: the learning signal is finite   OK")
    print("  LTC's time constant follows its input; the Universal capacitor's does not; the Hybrid's does   OK")


def check_stability():
    """long runs on wild input with wild time steps: nothing blows up. The LTC step is a weighted mean of v, vleak and
    the reversal potentials (weights >= 0), so |v| can never pass the largest of them."""
    g = torch.Generator().manual_seed(9)
    torch.manual_seed(2)
    T, B = 5000, 4
    print(f"  stability: {T} ticks, input = 10 x random, elapsed drawn from 0.001 to 1000 every tick, {B} runs, 19 neurons")
    for name, cell in (("LTC", LTC(4, 19, 2)), ("LTCTrinary", LTCTrinary(4, 19, 2)),
                       ("LTC, worm layout", LTC(4, 19, 1, wiring=worm_wiring(4))), ("CfC", CfC(4, 19))):
        with torch.no_grad():
            v, worst = cell.init(B), 0.0
            for _ in range(T):
                el = 10 ** (torch.rand(B, generator=g) * 6 - 3)
                _, v = cell(10 * torch.randn(B, 4, generator=g), v, elapsed=el)
                worst = max(worst, float(v.abs().max()))
            assert torch.isfinite(v).all()
            bound = max(float(cell.erev.abs().max()), float(cell.sensory_erev.abs().max()), float(cell.vleak.abs().max())) if name != "CfC" else 1.0
            assert worst <= bound + 1e-4, (name, worst, bound)
            print(f"    {name:18s} largest |v| {worst:.3f}   (cannot pass {bound:.3f})   OK")
    for name, b in (("Hybrid b = -1", -1.0), ("Hybrid b = +1", 1.0)):
        hy = Hybrid(4, 19)
        with torch.no_grad():
            hy.b.fill_(b)
            st, worst = hy.init(B), 0.0
            for _ in range(T):
                el = 10 ** (torch.rand(B, generator=g) * 6 - 3)
                z, st = hy(10 * torch.randn(B, 4, generator=g), st, elapsed=el)
                worst = max(worst, float(st[2].abs().max()))
            assert torch.isfinite(st[2]).all() and torch.isfinite(z).all()
            print(f"    {name:18s} largest |charge| {worst:.1f}   (the charge is a mix of the old charge and the drive, so it stays "
                  f"inside the drive's range; recurrent weights can make that range large)   finite: OK")


def check_wiring():
    """a masked connection carries nothing: changing a sense the motor neuron cannot reach in one tick changes nothing there."""
    torch.manual_seed(4)
    for cls in (LTC, LTCTrinary):
        cell = cls(6, 19, 1, wiring=worm_wiring(6), unfolds=1)
        with torch.no_grad():
            a = cell(torch.zeros(1, 6), cell.init(1))[1]
            b = cell(torch.ones(1, 6), cell.init(1))[1]
        d = (a - b).abs()[0]
        assert d[:12].min() > 0 and d[12:].max() == 0, d
        wired = int(cell.mask.sum() + cell.sensory_mask.sum())
        if cls is LTCTrinary:
            w = cell.w.detach()
            assert set((w / w.abs().max()).round().unique().tolist()) <= {-1.0, 0.0, 1.0} and float((w * (1 - cell.mask)).abs().max()) == 0
    print(f"  worm layout (6 senses -> 12 inter -> 6 command, looped -> 1 motor): {wired} synapses; with 1 sub-step a change of "
          f"the senses reaches the 12 inter neurons and no other; LTCTrinary's synapses are -1 / 0 / +1 x one scale   OK")


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("liquid_neuron.py checks (the reference library `ncps` is not installed: LTC and CfC follow the published "
          "equations and were not cross-checked against it)")
    check_reduction()
    check_time_constant()
    check_stability()
    check_wiring()
