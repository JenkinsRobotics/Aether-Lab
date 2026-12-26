"""
PERCEPTRON, EPISODE 9 - A TRUE LIQUID NEURON AGAINST THE UNIVERSAL PERCEPTRON, AND A HYBRID OF THE TWO

The neurons are in labs/neuron/: universal_neuron.py (unchanged) and liquid_neuron.py (LTC, LTCTrinary, Hybrid, CfC;
the equations are in its docstring). Every contender is ONE layer of H = 19 neurons that read the senses and each
other, plus one decimal scale and offset on each answer neuron (answer = neuron value x out_w + out_b):

  a  Universal, no leak            Universal(out="graded", memory=False, rec=True): charge = this tick's sum
  b  Universal, capacitor          the same with memory=True; each neuron's leak is FIXED, time constants 1, 2, 4, 8,
                                   16 ticks dealt round the 19 neurons (a design choice: the neuron's birth value is
                                   8 ticks for all; a spread gives the fixed setting several time scales to use)
  c  Universal, learned arms       taus=(0, 8, 64), liquid=True, learn=True: 3 weights per connection, the arm decays,
                                   each neuron's leak and threshold are learned CONSTANTS
  d  LTC                           the published liquid cell, all decimal, 6 sub-steps per tick
  e  LTCTrinary                    LTC with -1 / 0 / +1 synapse strengths
  f  Hybrid                        Universal capacitor with leak = sigmoid(a + b |drive|), a and b learned (b = 0 at birth)
  g  capacitor + elapsed           the Hybrid with b frozen at 0: a Universal capacitor neuron with a learned leak that
                                   is told the elapsed time. Added to split "is told the time step" from "the time
                                   constant follows the input".
  h  CfC                           the closed-form liquid cell, no backbone layer, all decimal
Universal and Hybrid neurons use the "graded" output (decimal: how far the charge is above the threshold; exact
gradient, no stand-in) and -1 / 0 / +1 weights trained straight-through (N._Ternary). The answer neurons are the first
neurons of the layer, and the answer is read from their CHARGE (the neuron's `v`; LTC's answer is read from its v
in the same way, CfC's from its state). A first trial read the graded OUTPUT instead: that output is 0 below the
threshold, the answer neurons started below it, and nothing could be learned (T4 gave the same error for a, b and f). T1 to T5 are fully connected (every neuron reads every sense and every neuron); T6 uses the worm
layout of labs/games-drive (6 senses -> 12 inter -> 6 command, looped -> 1 motor) for every contender but CfC, whose
published wired form is a different construction and was not built (CfC stays fully connected in T6).

TRAINING, the same for every contender and task: back-propagation through time, Adam, learning rate LR, batch B, the
gradient clipped to norm 1, 3 seeds (0, 1, 2), a fixed number of steps per task (STEPS). No setting was tuned per
contender. The step counts were set after one trial of LTC on T2, which was still at chance after 400 steps with one
seed and had learned the task by 500 to 800 with another; T2, T3 and T4 use 800. `elapsed` (the real time since the last tick) is given to d, e, f, g, h and to nothing else.

THE TASKS
  T1  control, time does not matter. 8 ticks; each tick shows one of 4 fixed random patterns in 8 senses (+ noise 0.5).
      Answer: which pattern was shown on the LAST tick. Earlier ticks are other random patterns (nothing to remember).
  T2  time-scale change. One sense carries sin(2 pi t / P + phase) + noise 0.05 for 48 time units; P is one of 6, 10,
      16, 26 time units. Answer: which P (the answer neurons' mean over the last quarter of the ticks).
      Trained with one sample per time unit (48 ticks). Tested at a sample every 0.5, 0.75, 1, 1.5, 2 time units
      (96 to 24 ticks, never trained).
  T3  irregular sampling. The same signal, 48 samples with gaps drawn from 0.4 to 1.6 time units each, in training and
      in testing. Then the T3 networks are also tested at even gaps of 0.5, 1 and 2.
  T4  memory. Tick 0: a value in -1 .. +1 on sense 0, with sense 1 on. Then N silent ticks. Then sense 2 on: answer the
      value. Trained with N drawn from 1 .. 32 (a new N every step); tested at N = 2 .. 128. Printed: the squared error
      as a share of the error of always answering 0 (1.00 = remembers nothing). "Holds" = the longest N, with every
      shorter N, at 0.10 or less.
  T5  noise. The T2 networks at the trained rate with test noise 0.05 (trained), 0.2, 0.4, 0.8.
  T6  driving. labs/games-drive/drive.py's level-2 road and car (read, not changed). Each contender learns to copy the
      hand rule of games-drive/ep02_curves from 224 recorded drives in which the car was pushed off its line (a random
      steering error, redrawn every 5 steps, sd 0.6; the label is the hand rule's own command). Then it drives 200
      test roads itself. 4 neuron ticks per step, as in drive.py; the answer of the last tick steers.
      Tested at the trained speed, at other speeds, and with the control step halved and doubled (elapsed given).

    python3 labs/perceptron/ep09_liquid_vs_universal/liquid_vs_universal.py            # everything, 2 processes, CPU
    python3 labs/perceptron/ep09_liquid_vs_universal/liquid_vs_universal.py T2 T4      # train only these tasks
    python3 labs/perceptron/ep09_liquid_vs_universal/liquid_vs_universal.py report     # print every table again
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
import torch.nn.utils.parametrize as parametrize  # noqa: E402

HERE = Path(__file__).resolve().parent
LABS = HERE.parents[1]
sys.path.insert(0, str(LABS))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import neurons as N  # noqa: E402
import universal_neuron as U  # noqa: E402
import liquid_neuron as L  # noqa: E402

H, B, LR, SEEDS, TEST = 19, 64, 1e-2, (0, 1, 2), 1000
STEPS = {"T1": 300, "T2": 800, "T3": 800, "T4": 800, "T6": 400}
NAMES = {"a": "a Universal, no leak", "b": "b Universal, capacitor", "c": "c Universal, learned arms", "d": "d LTC",
         "e": "e LTCTrinary", "f": "f Hybrid", "g": "g capacitor + elapsed", "h": "h CfC"}
USES_ELAPSED = set("defgh")
FIXED_TAUS = (1, 2, 4, 8, 16)
PROTO = torch.randn(4, 8, generator=torch.Generator().manual_seed(7))
PERIODS = torch.tensor([6.0, 10.0, 16.0, 26.0])
DURATION, RATES, NOISES, DELAYS = 48.0, (0.5, 0.75, 1.0, 1.5, 2.0), (0.05, 0.2, 0.4, 0.8), (2, 4, 8, 16, 32, 64, 128)
GAP = (0.4, 1.6)
TICKS, T6_TRAIN_SEED, T6_WINDOW = 4, 424_243, 20
T6_COND = ((10.0, 0.1), (5.0, 0.1), (15.0, 0.1), (20.0, 0.1), (10.0, 0.05), (10.0, 0.2))     # (speed m/s, control step s)


class _Mask(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.register_buffer("m", m)

    def forward(self, w):
        return w * self.m


def wire(cell, wiring):
    """give a Universal layer a wiring: a connection that does not exist is a weight held at 0."""
    for lin, m in ((cell.win, wiring["in"]), (cell.wrec, wiring["rec"])):
        if bool(m.min() == 1):
            continue
        mk = m[:, None, :].expand(-1, cell.K, -1).reshape(cell.h, -1).contiguous()
        with torch.no_grad():          # x (all places / wired places): see LTCTrinary - the scale is a mean over all places
            lin.parametrizations.weight.original.mul_(mk * mk.numel() / mk.sum())
        parametrize.register_parametrization(lin, "weight", _Mask(mk))


class Net(nn.Module):
    """one contender: H neurons + a decimal scale and offset per answer neuron. forward(x, state, elapsed)."""
    def __init__(self, kind, n_in, n_out, wiring=None):
        super().__init__()
        w = wiring or L.full_wiring(n_in, H, n_out)
        self.kind, self.motor = kind, list(w["motor"])
        if kind in "abc":
            cfg = {"a": dict(memory=False), "b": dict(memory=True), "c": dict(memory=True, taus=N.TAUS, liquid=True, learn=True)}[kind]
            self.cell = U.Universal(n_in, H, out="graded", rec=True, **cfg)
            if kind == "b":
                self.cell.alpha.copy_(torch.tensor([N._logit(math.exp(-1 / FIXED_TAUS[i % len(FIXED_TAUS)])) for i in range(H)]))
            wire(self.cell, w)
        elif kind in "fg":
            self.cell = L.Hybrid(n_in, H, out="graded", rec=True, follow=kind == "f")
            wire(self.cell.core, w)
        elif kind in "de":
            self.cell = (L.LTC if kind == "d" else L.LTCTrinary)(n_in, H, n_out, wiring=w)
        else:
            self.cell = L.CfC(n_in, H)
        if kind not in "de":                               # LTC carries its own answer scale and offset
            self.out_w, self.out_b = nn.Parameter(torch.ones(n_out)), nn.Parameter(torch.zeros(n_out))

    def init(self, n):
        return self.cell.init(n)

    def forward(self, x, st, elapsed=None):
        k = self.kind
        if k in "de":
            return self.cell(x, st, 1.0 if elapsed is None else elapsed)
        if k in "abc":
            z, st = self.cell(x, st)
        elif k in "fg":
            z, st = self.cell(x, st, elapsed)
        else:
            z, st = self.cell(x, st, 1.0 if elapsed is None else elapsed)
        value = z if k == "h" else st[2]                   # Universal / Hybrid: the answer neurons' CHARGE
        return value[:, self.motor] * self.out_w + self.out_b, st


def count(net):
    """-> (numbers that are -1 / 0 / +1, decimal numbers). Only connections that exist are counted. Each -1 / 0 / +1
    matrix also has one decimal scale (the mean size of its stored weights), counted as 1 decimal."""
    tri = dec = 0
    c = net.cell
    for name, p in net.named_parameters():
        if not p.requires_grad:
            continue
        leaf = name.split(".")[-1]
        if net.kind in "de" and (leaf in ("w", "sigma", "mu", "erev") or (leaf == "original" and ".w." in name)):
            n = int(c.mask.sum())
        elif net.kind in "de" and (leaf.startswith("sensory_") or (leaf == "original" and "sensory_w" in name)):
            n = int(c.sensory_mask.sum())
        elif leaf == "original":
            lin = (c.core if net.kind in "fg" else c)
            lin = lin.win if ".win." in name else lin.wrec
            chain = lin.parametrizations.weight
            n = int(chain[1].m.sum()) if len(chain) > 1 else p.numel()
        else:
            n = p.numel()
        if leaf == "original":
            tri, dec = tri + n, dec + 1
        else:
            dec += n
    return tri, dec


def arithmetic(kind, n_in):
    """the work per neuron per tick, counted from the equations (fully connected, H neurons, n_in senses):
    signed adds (a -1 / 0 / +1 weight: add, subtract or skip), decimal multiplies, sigmoid / tanh / power, divides."""
    syn, K, un = n_in + H, len(N.TAUS), 6
    return {"a": dict(adds=syn, mults=2, curves=0, divides=0),                       # 2 = one scale per matrix sum
            "b": dict(adds=syn, mults=4, curves=0, divides=0),                       # + leak x charge, (1 - leak) x sum
            "c": dict(adds=syn * K, mults=4 + 2 * K * n_in + 2 * K, curves=0, divides=0),   # + every arm's fading copy
            "d": dict(adds=2 * (n_in + un * H), mults=3 * (n_in + un * H) + 2 * un, curves=n_in + un * H, divides=un),
            "e": dict(adds=2 * (n_in + un * H), mults=2 * (n_in + un * H) + 2 * un + 2, curves=n_in + un * H, divides=un),
            "f": dict(adds=syn + 1, mults=5, curves=2, divides=0),                   # + b x |sum|, sigmoid, power (elapsed)
            "g": dict(adds=syn, mults=4, curves=1, divides=0),                       # + power (elapsed)
            "h": dict(adds=4 * syn, mults=4 * syn + 3, curves=3, divides=0)}[kind]


def timing(kind, n_in=4, ticks=200, reps=15):
    """seconds per tick of the whole layer at batch B, answering only (no gradient), one thread; the best of `reps`
    (the machine is shared, so the best run is the least disturbed one). Weights are made -1 / 0 / +1 once, not per tick."""
    torch.manual_seed(0)
    net = Net(kind, n_in, 2).eval()
    x = torch.randn(B, n_in)
    best = math.inf
    with torch.no_grad(), parametrize.cached():
        st = net.init(B)
        for _ in range(20):
            _, st = net(x, st, 1.0)
        for _ in range(reps):
            t0 = time.perf_counter()
            for _ in range(ticks):
                _, st = net(x, st, 1.0)
            best = min(best, (time.perf_counter() - t0) / ticks)
    return best


# ------------------------------------------------------------------------------------------------ the tasks
def sine(g, n, gaps, noise):
    """gaps: (n, T) time between samples. -> senses (n, T, 1), class (n,)."""
    c = torch.randint(0, 4, (n,), generator=g)
    t = gaps.cumsum(1)
    x = torch.sin(2 * math.pi * t / PERIODS[c][:, None] + 2 * math.pi * torch.rand(n, 1, generator=g))
    return (x + noise * torch.randn(x.shape, generator=g))[..., None], c


def even(n, dt):
    return torch.full((n, round(DURATION / dt)), dt)


def batch(task, g, n):
    """-> senses (n, T, n_in), target, elapsed per tick (n, T) or None."""
    if task == "T1":
        c = torch.randint(0, 4, (n, 8), generator=g)
        return PROTO[c] + 0.5 * torch.randn(n, 8, 8, generator=g), c[:, -1], None
    if task == "T2":
        gaps = even(n, 1.0)
        return (*sine(g, n, gaps, 0.05), gaps)
    if task == "T3":
        gaps = GAP[0] + (GAP[1] - GAP[0]) * torch.rand(n, 48, generator=g)
        return (*sine(g, n, gaps, 0.05), gaps)
    if task == "T4":
        return memory(g, n, int(torch.randint(1, 33, (1,), generator=g)))


def memory(g, n, delay):
    x = torch.zeros(n, delay + 2, 3)
    u = torch.rand(n, generator=g) * 2 - 1
    x[:, 0, 0], x[:, 0, 1], x[:, -1, 2] = u, 1.0, 1.0
    return x, u, None


def run(net, X, E=None, tell=True):
    """X: (n, T, n_in) -> answers (n, T, n_out). E: elapsed per tick (n, T); given only to neurons that take it."""
    st, out = net.init(X.shape[0]), []
    use = net.kind in USES_ELAPSED and tell
    for t in range(X.shape[1]):
        e = None if not use else (1.0 if E is None else E[:, t])
        y, st = net(X[:, t], st, e)
        out.append(y)
    return torch.stack(out, 1)


def answer(task, out):
    if task == "T1":
        return out[:, -1]
    if task in ("T2", "T3"):
        return out[:, -(out.shape[1] // 4):].mean(1)
    return out[:, -1, 0]


N_IO = {"T1": (8, 4), "T2": (1, 4), "T3": (1, 4), "T4": (3, 1), "T6": (6, 1)}


@torch.no_grad()
def acc(net, task, X, y, E=None, tell=True):
    return float((answer(task, run(net, X, E, tell)).argmax(1) == y).float().mean())


@torch.no_grad()
def measure(net, task):
    """every test of one trained network. The test data are the same for every contender (their own seeds)."""
    tg = lambda k: torch.Generator().manual_seed(90_000 + k)
    R = {}
    if task == "T1":
        X, y, _ = batch("T1", tg(1), TEST)
        R["accuracy"] = acc(net, task, X, y)
    if task == "T2":
        R["rate"], R["rate, elapsed not told"], R["noise"] = {}, {}, {}
        for i, dt in enumerate(RATES):
            gaps = even(TEST, dt)
            X, y = sine(tg(10 + i), TEST, gaps, 0.05)
            R["rate"][str(dt)] = acc(net, task, X, y, gaps)
            R["rate, elapsed not told"][str(dt)] = acc(net, task, X, y, gaps, tell=False)
        for i, nz in enumerate(NOISES):
            gaps = even(TEST, 1.0)
            X, y = sine(tg(20 + i), TEST, gaps, nz)
            R["noise"][str(nz)] = acc(net, task, X, y, gaps)
    if task == "T3":
        X, y, gaps = batch("T3", tg(30), TEST)
        R["irregular"] = acc(net, task, X, y, gaps)
        R["irregular, elapsed not told"] = acc(net, task, X, y, gaps, tell=False)
        R["even"] = {}
        for i, dt in enumerate((0.5, 1.0, 2.0)):
            gaps = even(TEST, dt)
            X, y = sine(tg(40 + i), TEST, gaps, 0.05)
            R["even"][str(dt)] = acc(net, task, X, y, gaps)
    if task == "T4":
        R["delay"] = {}
        for i, d in enumerate(DELAYS):
            X, u, _ = memory(tg(50 + i), TEST, d)
            R["delay"][str(d)] = float(((answer(task, run(net, X)) - u) ** 2).mean() / (u ** 2).mean())
    return R


def train(job):
    task, kind, seed, extra = job
    torch.set_num_threads(1)
    torch.manual_seed(1000 * seed + int(task[1]))
    g = torch.Generator().manual_seed(seed)
    t0 = time.time()
    if task == "T6":
        import_drive()
        net = Net(kind, 6, 1, wiring=None if kind == "h" else L.worm_wiring(6))
        xs, ys, alive = extra["data"]
    else:
        net = Net(kind, *N_IO[task])
    opt = torch.optim.Adam([p for p in net.parameters() if p.requires_grad], LR)
    hist, failed = [], None
    for step in range(STEPS[task]):
        if task == "T6":
            i = torch.randint(0, 224, (B,), generator=g)
            s = int(torch.randint(0, xs.shape[1] - T6_WINDOW, (1,), generator=g))
            X, y, m = xs[i, s:s + T6_WINDOW], ys[i, s:s + T6_WINDOW], alive[i, s:s + T6_WINDOW].float()
            out = run(net, X.repeat_interleave(TICKS, 1))[:, TICKS - 1::TICKS, 0]
            loss = (((out - y) ** 2) * m).sum() / m.sum().clamp(min=1)
        else:
            X, y, E = batch(task, g, B)
            out = answer(task, run(net, X, E))
            loss = ((out - y) ** 2).mean() if task == "T4" else F.cross_entropy(out, y)
        if not torch.isfinite(loss):
            failed = step
            break
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        hist.append(float(loss.detach()))
    net.eval()
    with parametrize.cached():
        R = t6_measure(net, extra) if task == "T6" else measure(net, task)
    if kind == "f":
        b = net.cell.b.detach()
        R["hybrid b"] = dict(mean_abs=float(b.abs().mean()), lowest=float(b.min()), highest=float(b.max()))
    k = max(len(hist) // 10, 1)
    R.update(loss_first=sum(hist[:k]) / k, loss_last=sum(hist[-k:]) / k, failed_at_step=failed, seconds=time.time() - t0)
    return task, kind, seed, R, (net.state_dict() if seed == 0 else None)


# ------------------------------------------------------------------------------------------------ T6: driving
def import_drive():
    sys.path.insert(0, str(LABS / "games-drive"))
    import drive
    return drive


def t6_data(drive, kp):
    """256 recorded drives of the hand rule with the car pushed off its line. 224 for training, 32 held back."""
    rd, g = drive.Roads(256, 2, T6_TRAIN_SEED), torch.Generator().manual_seed(5)
    hand, xs, ys, alive = drive.hand_rule(kp), [], [], []
    for step in range(drive.steps_to_cap(drive.V)):
        x = rd.senses()
        u = hand(x)
        if step % 5 == 0:
            e = 0.6 * torch.randn(256, generator=g, dtype=drive.D)
        xs.append(x.float()), ys.append(u.float()), alive.append(rd.alive.clone())
        rd.step((u + e).clamp(-1, 1))
    return torch.stack(xs, 1), torch.stack(ys, 1), torch.stack(alive, 1), float(rd.alive.double().mean())


class Driver:
    def __init__(self, net, n, elapsed):
        self.net, self.st, self.elapsed = net, net.init(n), elapsed

    @torch.no_grad()
    def __call__(self, x):
        x = x.float()
        for _ in range(TICKS):
            y, self.st = self.net(x, self.st, self.elapsed if self.net.kind in USES_ELAPSED else None)
        return y[:, 0].clamp(-1, 1).double()


def t6_drive(drive, control_for, speed, dt):
    """200 test roads (drive.py's own test seed). elapsed per tick = dt / the trained 0.1 s."""
    drive.DT = dt
    try:
        rd = drive.Roads(drive.TEST_ROADS, 2, drive.TEST_SEED + 2, speed=speed)
        drive.play(rd, control_for(drive.TEST_ROADS, dt / 0.1))
        s = drive.stats(rd)
    finally:
        drive.DT = 0.1
    return {k: s[k] for k in ("distance", "completed", "offset", "steering_change")}


def t6_measure(net, extra):
    drive = import_drive()
    xs, ys, alive = extra["data"]
    X, y, m = xs[224:], ys[224:], alive[224:].float()
    out = run(net, X.repeat_interleave(TICKS, 1))[:, TICKS - 1::TICKS, 0]
    R = {"copy error": float((((out.clamp(-1, 1) - y) ** 2) * m).sum() / m.sum())}
    for speed, dt in T6_COND:
        R[f"{speed:g} m/s, step {dt:g} s"] = t6_drive(drive, lambda n, e: Driver(net, n, e), speed, dt)
    return R


# ------------------------------------------------------------------------------------------------ the tables
def mm(v, pct=True):
    k = 100 if pct else 1
    m = sum(v) / len(v)
    return f"{k * m:5.1f}% ({k * min(v):.0f} to {k * max(v):.0f})" if pct else f"{m:5.2f} ({min(v):.2f} to {max(v):.2f})"


def cells(R, task, kind, *path):
    out = []
    for s in SEEDS:
        v = R[task][kind][str(s)]
        for p in path:
            v = v[p]
        out.append(v)
    return out


def report(R):
    print(f"ONE LAYER OF {H} NEURONS + a decimal scale and offset per answer neuron. Adam, learning rate {LR}, batch {B}, "
          f"gradient clipped to norm 1, seeds {SEEDS}. Each cell: mean of the 3 seeds (lowest to highest seed).")
    if "cost" in R:
        print(f"\nSIZE AND COST (fully connected, 4 senses, 2 answers; time: batch {B}, answering only, CPU, one thread, best of 15 runs of 200 ticks)")
        print(f"  {'neuron':28s} {'numbers':>8s} {'-1/0/+1':>8s} {'decimal':>8s} {'us / tick':>10s} {'ns / neuron-tick':>17s} {'x a':>6s}   "
              f"work per neuron per tick, counted from the equations")
        for k, c in R["cost"].items():
            w = c["arithmetic"]
            print(f"  {NAMES[k]:28s} {c['trinary'] + c['decimal']:8d} {c['trinary']:8d} {c['decimal']:8d} {c['seconds_per_tick'] * 1e6:10.1f} "
                  f"{c['seconds_per_tick'] * 1e9 / H / B:17.1f} {c['seconds_per_tick'] / R['cost']['a']['seconds_per_tick']:6.2f}   "
                  f"{w['adds']} signed adds, {w['mults']} decimal multiplies, {w['curves']} sigmoid / tanh / power, {w['divides']} divides")
        print("  us / tick = the whole layer, the whole batch; ns / neuron-tick = that / 19 neurons / 64 in the batch. PyTorch's "
              "fixed cost per operation is most of these times at this size, and -1 / 0 / +1 weights are stored and multiplied as decimals here.")
    acc1 = lambda t, title, cols, *path: (print("\n" + title), print(f"  {'neuron':28s} " + " ".join(f"{c:>22s}" for c in cols)),
                                          [print(f"  {NAMES[k]:28s} " + " ".join(f"{mm(cells(R, t, k, *path, c)):>22s}" for c in cols)) for k in NAMES if k in R[t]])
    if "T1" in R:
        print(f"\nT1 CONTROL - which of 4 patterns is on the last tick (chance 25%); {STEPS['T1']} training steps")
        print(f"  {'neuron':28s} {'right':>22s} {'loss, first / last 10%':>24s}")
        for k in R["T1"]:
            print(f"  {NAMES[k]:28s} {mm(cells(R, 'T1', k, 'accuracy')):>22s} {sum(cells(R, 'T1', k, 'loss_first')) / 3:11.3f} / {sum(cells(R, 'T1', k, 'loss_last')) / 3:.3f}")
    if "T2" in R:
        cols = [str(r) for r in RATES]
        acc1("T2", f"T2 TIME-SCALE CHANGE - which of 4 periods (chance 25%); trained at 1 sample per time unit only, {STEPS['T2']} steps; "
             "tested at a sample every ... time units (d to h are told the gap)", cols, "rate")
        print("  the same test with the gap NOT told to d - h (every tick treated as 1 time unit)")
        for k in "defgh":
            if k in R["T2"]:
                print(f"  {NAMES[k]:28s} " + " ".join(f"{mm(cells(R, 'T2', k, 'rate, elapsed not told', c)):>22s}" for c in cols))
        acc1("T2", "T5 NOISE - the T2 networks at the trained rate, test noise (sd; the sine has height 1; trained at 0.05)", [str(n) for n in NOISES], "noise")
    if "T3" in R:
        print(f"\nT3 IRREGULAR SAMPLING - the same task, gaps drawn from {GAP[0]} to {GAP[1]} time units in training and in testing; {STEPS['T3']} steps")
        print(f"  {'neuron':28s} {'irregular gaps':>22s} {'gap not told':>22s} " + " ".join(f"{'even gaps of ' + str(d):>22s}" for d in (0.5, 1.0, 2.0)))
        for k in R["T3"]:
            told = mm(cells(R, "T3", k, "irregular, elapsed not told")) if k in USES_ELAPSED else "-"
            print(f"  {NAMES[k]:28s} {mm(cells(R, 'T3', k, 'irregular')):>22s} {told:>22s} " + " ".join(f"{mm(cells(R, 'T3', k, 'even', str(d))):>22s}" for d in (0.5, 1.0, 2.0)))
    if "T4" in R:
        print(f"\nT4 MEMORY - hold one value for N silent ticks. Squared error as a share of always answering 0 (1.00 = nothing remembered); "
              f"trained with N from 1 to 32, {STEPS['T4']} steps; N = 64 and 128 were never trained")
        print(f"  {'neuron':28s} " + " ".join(f"{'N = ' + str(d):>20s}" for d in DELAYS) + f" {'holds':>8s}")
        for k in R["T4"]:
            rows = [cells(R, "T4", k, "delay", str(d)) for d in DELAYS]
            held = 0
            for d, v in zip(DELAYS, rows):
                if sum(v) / 3 > 0.10:
                    break
                held = d
            print(f"  {NAMES[k]:28s} " + " ".join(f"{mm(v, False):>20s}" for v in rows) + f" {held:8d}")
    if any("hybrid b" in R.get(t, {}).get("f", {}).get("0", {}) for t in R):
        print("\nWHAT THE HYBRID LEARNED: b in leak = sigmoid(a + b |drive|), per training (0 at birth: the Universal capacitor)")
        for t in ("T1", "T2", "T3", "T4", "T6"):
            if t in R and "f" in R[t]:
                print(f"  {t}: " + "   ".join(f"seed {s}: mean |b| {R[t]['f'][str(s)]['hybrid b']['mean_abs']:.2f}, from {R[t]['f'][str(s)]['hybrid b']['lowest']:+.2f} "
                                              f"to {R[t]['f'][str(s)]['hybrid b']['highest']:+.2f}" for s in SEEDS))
    if "T6" in R:
        info = R["T6 setup"]
        conds = [f"{s:g} m/s, step {d:g} s" for s, d in T6_COND]
        print(f"\nT6 DRIVING - copy the hand rule (KP {info['kp']}) from 224 pushed drives ({100 * info['pushed_finished']:.0f}% of the pushed cars finished), "
              f"windows of {T6_WINDOW} steps, {STEPS['T6']} training steps; then drive {info['roads']} test roads to a 400 m cap, {TICKS} ticks per step")
        print("  each cell: distance m, completed, offset m (mean of the 3 seeds). The first column is the trained condition; "
              "d - h are told the control step (elapsed = step / 0.1 s)")
        print(f"  {'driver':28s} {'copy error':>10s} " + " ".join(f"{c:>22s}" for c in conds))
        print(f"  {'hand rule':28s} {'-':>10s} " + " ".join(f"{info['hand'][c]['distance']:8.1f} {info['hand'][c]['completed']:5.1f}% {info['hand'][c]['offset']:5.2f}".rjust(22) for c in conds))
        for k in R["T6"]:
            m = lambda c, key: sum(cells(R, "T6", k, c, key)) / 3
            print(f"  {NAMES[k]:28s} {sum(cells(R, 'T6', k, 'copy error')) / 3:10.4f} " + " ".join(f"{m(c, 'distance'):8.1f} {m(c, 'completed'):5.1f}% {m(c, 'offset'):5.2f}".rjust(22) for c in conds))
        print("  distance by seed (lowest to highest), the trained condition and the two changed control steps")
        for k in R["T6"]:
            print(f"  {NAMES[k]:28s} " + "   ".join(f"{c}: {min(cells(R, 'T6', k, c, 'distance')):.0f} to {max(cells(R, 'T6', k, c, 'distance')):.0f} m" for c in (conds[0], conds[4], conds[5])))
    fails = [(t, k, s, R[t][k][str(s)]["failed_at_step"]) for t in STEPS if t in R for k in R[t] for s in SEEDS if R[t][k][str(s)]["failed_at_step"] is not None]
    print("\ntrainings stopped by a loss that was not a number: " + (", ".join(f"{t} {NAMES[k]} seed {s} at step {st}" for t, k, s, st in fails) or "none"))
    secs = {t: sum(R[t][k][str(s)]["seconds"] for k in R[t] for s in SEEDS) for t in STEPS if t in R}
    print("training + testing time, all contenders and seeds, seconds of one process: " + ", ".join(f"{t} {v:.0f}" for t, v in secs.items()))
    for t in STEPS:
        if t in R:
            print(f"  {t} seconds per training by neuron (mean of 3; shared machine): " + ", ".join(f"{k} {sum(cells(R, t, k, 'seconds')) / 3:.0f}" for k in R[t]))


def main(argv):
    torch.set_num_threads(1)
    out = HERE / "results.json"
    R = json.loads(out.read_text()) if out.exists() else {}
    if argv != ["report"]:
        tasks = [a for a in argv if a in STEPS] or list(STEPS)
        kinds = [a for a in argv if a in NAMES] or list(NAMES)
        (HERE / "models").mkdir(exist_ok=True)
        extra = {}
        if "T6" in tasks:
            ep = LABS / "games-drive" / "ep02_curves" / "results.json"
            if not (LABS / "games-drive" / "drive.py").exists() or not ep.exists():
                print("T6 skipped: labs/games-drive has no usable road simulator / hand rule yet", file=sys.stderr)
                tasks.remove("T6")
            else:
                drive = import_drive()
                kp = json.loads(ep.read_text())["hand rule KP"]
                xs, ys, alive, fin = t6_data(drive, kp)
                extra = {"data": (xs, ys, alive)}
                R["T6 setup"] = dict(kp=kp, pushed_finished=fin, roads=drive.TEST_ROADS,
                                     hand={f"{s:g} m/s, step {d:g} s": t6_drive(drive, lambda n, e: drive.hand_rule(kp), s, d) for s, d in T6_COND})
        jobs = [(t, k, s, extra if t == "T6" else None) for t in tasks for s in SEEDS for k in kinds]
        saved, t0 = {}, time.time()
        with Pool(2) as pool:
            for i, (t, k, s, r, sd) in enumerate(pool.imap_unordered(train, jobs)):
                R.setdefault(t, {}).setdefault(k, {})[str(s)] = r
                if sd is not None:
                    saved.setdefault(t, {})[k] = sd
                print(f"[{i + 1}/{len(jobs)}] {t} {NAMES[k]} seed {s}: {r['seconds']:.0f} s, loss {r['loss_first']:.3f} -> {r['loss_last']:.3f}   ({time.time() - t0:.0f} s)",
                      file=sys.stderr, flush=True)
                out.write_text(json.dumps(R, indent=1))
        for t, d in saved.items():
            f = HERE / "models" / f"{t}.pt"
            old = torch.load(f, weights_only=True) if f.exists() else {}
            torch.save({**old, **{NAMES[k]: v for k, v in d.items()}}, f)
        R["cost"] = {}
        for k in NAMES:
            tri, dec = count(Net(k, 4, 2))
            R["cost"][k] = dict(trinary=tri, decimal=dec, seconds_per_tick=timing(k), arithmetic=arithmetic(k, 4))
        R = {t: ({k: R[t][k] for k in NAMES if k in R[t]} if t in STEPS else R[t]) for t in R}
        out.write_text(json.dumps(R, indent=1))
    report(R)
    print("-> results.json, models/ (the seed-0 network of every contender, one file per task)")


if __name__ == "__main__":
    main(sys.argv[1:])
