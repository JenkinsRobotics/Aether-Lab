"""
GAMES: DRIVE, LEVELS 1 AND 2 - A 19-NEURON "WORM BRAIN" STEERS A CAR

The idea is from "Neural circuit policies" (Lechner, Hasani and others, 2020): 19 liquid time-constant neurons, wired
in the layout of the worm C. elegans, steered a car to keep its lane (with a separate vision network in front). Here
the same layout steers a simulated car from distance sensors, built from 19 standard universal-perceptron neurons
("steady band": leaky charge, output -1 / 0 / +1), every weight -1 / 0 / +1:

    6 senses  ->  12 inter neurons  ->  6 command neurons (wired to each other, a loop)  ->  1 motor neuron

THE GAME (every constant is below, under "the game's constants")
  Road      centre line y = c(x); the road is every point with |y - c(x)| <= HALF (3 m: a 6 m road, measured along y).
            level 1: c(x) = 0 (straight).   level 2: c(x) = the sum of 2 sine waves, each with a random largest slope
            in 0.08 .. 0.20, a random wavelength in 80 .. 200 m and a random phase, shifted so c(0) = 0
            (slope never above 0.40; tightest bend a 32 m radius). One road per seed and index, always the same.
  Car       speed V = 10 m/s, time step DT = 0.1 s (1 m per step). Start: on x = 0, a random offset within +-1.5 m of
            the centre and a random heading error within +-0.15 rad of the road's direction.
            Each step the brain gives a steering command u in -1 .. +1 (+ = left). The steering angle s follows it,
            changing by at most SLEW x DT = 0.25 per step; the heading turns by s x KAPPA x V x DT (KAPPA = 0.08 per
            metre: full lock is a 12.5 m radius); the car then moves V x DT along its heading.
  End       the car leaves the road (or turns more than 90 degrees from the x axis), or has driven CAP = 400 m.
  Senses    all analogue. 5 distance rays at -60, -30, 0, +30, +60 degrees from the heading, each the distance d to
            the road edge along the ray (sampled every 1 m, the crossing found by straight-line interpolation, at most
            RAY_MAX = 20 m), reported as 1 / (1 + d / 5 m);  and the current steering angle s.
  Brain     TICKS = 4 neuron ticks per step, the senses held for the 4 ticks; charge carries over between steps.
            Steering command u = the motor neuron's output (-1 / 0 / +1) averaged over the 4 ticks of the step
            (the signed-sum convention: the output rule is "steady band", so u is one of -1, -0.75 ... +1).

THE BODIES, the same layout, the same evolution (3 evolution seeds each)
    no leak         every neuron's charge = this tick's sum (time constant 0.05 ticks)
    capacitor       each neuron's leak is chosen by evolution from 5 time constants (0.05, 1, 2, 4, 8 ticks)
    liquid          capacitor + the neuron's `liquid` knob. That knob only does something when the neuron has
                    capacitor arms, so this body has the 3 arms the neuron ships with (time constants 0, 8, 64
                    ticks): every connection has one -1 / 0 / +1 weight per arm. `liquid=True` replaces the 8- and
                    64-tick decay of the arms that carry the SENSES by two numbers found by evolution (one per arm,
                    shared by all 19 neurons). The arms that carry neuron outputs keep 8 and 64 ticks. See LESSON.md.
    liquid arms     the liquid body with 4 arms instead of 3, spread over the game's time scales (0, 2, 8, 32 ticks
                    at birth = instant, half a step, 2 steps, 8 steps); the three sense-arm decays found by evolution.
    capacitor arms  a control added so that the liquid body can be read: the liquid body with `liquid` off (the same
                    3 arms, decays fixed at 0, 8, 64 ticks). liquid against this = what the learned decays add.
  and a hand-written reference: u = -KP x ((left 30 + left 60 rays) - (right 30 + right 60 rays)), clipped to
  -1 .. +1; KP is the best of a printed sweep on roads used for nothing else.

Nothing in the brains is wired by hand: weights, thresholds, biases, leaks (and the liquid decays) are found by
evolution (P brains per generation, the ELITE best kept and mutated, new roads every generation, no sensor noise,
V = 10 m/s only). A brain's score on a road = the sum over the steps it stays on the road of (1 - |offset| / HALF),
divided by the number of steps to the cap. Steering smoothness is NOT part of the score.

Evolution runs on a batched copy of the neuron's arithmetic (P different brains at once). EVERY RESULT PRINTED is
measured by the real `Universal` neuron (labs/neuron/universal_neuron.py, unchanged), on 200 roads the evolution never
saw; the script prints on how many of those roads the batched copy drives exactly as far as the real neuron.

    python3 labs/games-drive/drive.py 1            # level 1: evolve + score   (CPU, 3 processes)
    python3 labs/games-drive/drive.py 2            # level 2: evolve + score, sensor noise, speeds never driven
    python3 labs/games-drive/drive.py 2 score      # score the saved brains again
    python3 labs/games-drive/drive.py 2 all 5      # a short trial run: 5 generations
    python3 labs/games-drive/drive.py 2 add        # evolve only the bodies not yet in models/champions.pt, then score

EPISODE 3 (output levels: what a neuron may SEND) is the section "EPISODE 3" below; run it with
    python3 labs/games-drive/ep03_output_levels/run.py     # evolve + score   (CPU, 2 processes)
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import neurons as N  # noqa: E402
import universal_neuron as U  # noqa: E402

D = torch.float64
# ------------------------------------------------------------------------------------------- the game's constants
HALF, V, DT, CAP = 3.0, 10.0, 0.1, 400.0             # half road width (m), speed (m/s), time step (s), distance cap (m)
SLEW, KAPPA = 2.5, 0.08                              # steering angle change per second; path curvature at full lock (1/m)
START_OFF, START_HEAD = 1.5, 0.15                    # largest starting offset (m) and heading error (rad)
RAY_DEG, RAY_MAX, RAY_STEP, RAY_K = (-60, -30, 0, 30, 60), 20.0, 1.0, 5.0
SLOPE, WAVELEN = (0.08, 0.20), (80.0, 200.0)         # level 2: each sine wave's largest slope and wavelength (m)
TICKS = 4
E, INTER, COMMAND, H = 6, 12, 6, 19                  # 5 rays + steering angle; the worm layout
MOTOR = H - 1
S_IN = S_REC = 1.5                                   # board.py's default weight scales
TAUS = (0.05, 1.0, 2.0, 4.0, 8.0)                    # a neuron's leak, as a time constant in ticks; 0.05 = no leak
BODIES = {"no leak": dict(taus=(0,), leak=False, liquid=False),
          "capacitor": dict(taus=(0,), leak=True, liquid=False),
          "capacitor arms": dict(taus=N.TAUS, leak=True, liquid=False),
          "liquid": dict(taus=N.TAUS, leak=True, liquid=True),
          "liquid arms": dict(taus=(0, 2, 8, 32), leak=True, liquid=True)}
# ------------------------------------------------------------------------------------------- evolution and testing
P, ELITE, G, GENS = 128, 16, 8, 100
TEST_ROADS, TEST_SEED, PICK_SEED = 200, 999_983, 555_557
NOISES, SPEEDS = (0.05, 0.1), (5.0, 7.5, 10.0, 15.0, 20.0)
KPS = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


def steps_to_cap(speed):
    return round(CAP / (speed * DT))


class Roads:
    """n cars, each on its own road. Road and start are fixed by (seed, index), so every brain meets the same road."""
    def __init__(self, n, level, seed, copies=1, speed=V):
        g = torch.Generator().manual_seed(seed)
        u = n // copies
        r = lambda *s: torch.rand(*s, generator=g, dtype=D)
        off, head = (r(u) * 2 - 1) * START_OFF, (r(u) * 2 - 1) * START_HEAD
        slope = SLOPE[0] + r(u, 2) * (SLOPE[1] - SLOPE[0])
        lam, self.phi = WAVELEN[0] + r(u, 2) * (WAVELEN[1] - WAVELEN[0]), (r(u, 2) * 2 * math.pi).repeat(copies, 1)
        self.w = (2 * math.pi / lam).repeat(copies, 1)
        self.amp = (slope / (2 * math.pi / lam) * (level == 2)).repeat(copies, 1)       # level 1: a straight road
        self.x, self.y = torch.zeros(n, dtype=D), off.repeat(copies)
        self.psi = torch.atan((self.amp * self.w * torch.cos(self.phi)).sum(1)) + head.repeat(copies)
        self.s, self.last_u = torch.zeros(n, dtype=D), torch.zeros(n, dtype=D)
        self.alive, self.steps = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.long)
        self.centred, self.off_sum, self.du_sum = (torch.zeros(n, dtype=D) for _ in range(3))
        self.n, self.speed = n, speed
        self.ang = torch.deg2rad(torch.tensor(RAY_DEG, dtype=D))
        self.r = torch.arange(0, RAY_MAX + RAY_STEP / 2, RAY_STEP, dtype=D)

    def centre(self, x):
        """c(x) for x of shape (n, m)."""
        a, w, p = self.amp[:, :, None], self.w[:, :, None], self.phi[:, :, None]
        return (a * (torch.sin(w * x[:, None] + p) - torch.sin(p))).sum(1)

    def senses(self):
        th = self.psi[:, None, None] + self.ang[None, :, None]
        px, py = self.x[:, None, None] + self.r * torch.cos(th), self.y[:, None, None] + self.r * torch.sin(th)
        g = ((py - self.centre(px.flatten(1)).view_as(py)).abs() - HALF)       # > 0: that point is off the road
        out = g > 0
        j = out.long().argmax(2, keepdim=True).clamp(min=1)                    # the first sample off the road
        g0, g1 = g.gather(2, j - 1), g.gather(2, j)
        d = (j - 1) * RAY_STEP + RAY_STEP * (-g0) / (g1 - g0)
        d = torch.where(out.any(2, keepdim=True), d, torch.full_like(d, RAY_MAX)).nan_to_num(0.0).clamp(0, RAY_MAX)
        return torch.cat([1 / (1 + d[..., 0] / RAY_K), self.s[:, None]], 1)

    def step(self, u):
        """u: (n,) steering command in -1 .. +1."""
        s = self.s + (u - self.s).clamp(-SLEW * DT, SLEW * DT)
        psi = self.psi + s * KAPPA * self.speed * DT
        x, y = self.x + self.speed * DT * torch.cos(psi), self.y + self.speed * DT * torch.sin(psi)
        off = (y - self.centre(x[:, None])[:, 0]).abs()
        go = self.alive & (off <= HALF) & (torch.cos(psi) > 0)
        z = torch.zeros_like(off)
        self.s, self.psi, self.x, self.y = (torch.where(go, new, old) for new, old in
                                            ((s, self.s), (psi, self.psi), (x, self.x), (y, self.y)))
        self.steps += go
        self.centred += torch.where(go, 1 - off / HALF, z)
        self.off_sum += torch.where(go, off, z)
        self.du_sum += torch.where(go, (u - self.last_u).abs(), z)
        self.last_u = torch.where(go, u, self.last_u)
        self.alive = go


def play(roads, control, noise=0.0):
    """drive every car to the cap or off the road. noise: added to every sense, a new draw every step."""
    g = torch.Generator().manual_seed(1)
    for _ in range(steps_to_cap(roads.speed)):
        x = roads.senses()
        if noise:
            x = x + noise * torch.randn(x.shape, generator=g, dtype=D)
        roads.step(control(x))
        if not roads.alive.any():
            break
    return roads


def hand_rule(kp):
    """the reference: steer away from the side whose rays are shorter. Senses: rays -60, -30, 0, +30, +60, steering."""
    return lambda x: (-kp * ((x[:, 3] + x[:, 4]) - (x[:, 0] + x[:, 1]))).clamp(-1, 1)


def masks():
    """which connections may exist in the worm layout: (H, 1, E) from the senses, (H, 1, H) from the neurons."""
    mi, mr = torch.zeros(H, 1, E, dtype=torch.long), torch.zeros(H, 1, H, dtype=torch.long)
    mi[:INTER] = 1                                                    # inter neurons read the senses
    mr[INTER:INTER + COMMAND, :, :INTER + COMMAND] = 1                # command neurons read inter and each other
    mr[MOTOR, :, INTER:INTER + COMMAND] = 1                           # the motor neuron reads the command neurons
    return mi, mr


# ---------------------------------------------------------------------------------------- the real neuron
def real_layer(br, body):
    """one brain -> 19 real Universal neurons (one layer; set up the way labs/perceptron/board.py sets its board)."""
    cfg = BODIES[body]
    K = len(cfg["taus"])
    L = U.Universal(E, H, out="steady band", taus=cfg["taus"], memory=True, rec=True, liquid=cfg["liquid"]).double()
    leak = torch.exp(-1 / torch.tensor(TAUS, dtype=D))[br["tau"]]
    with torch.no_grad():
        for lin, w in ((L.win, br["win"].reshape(H, K * E).double()), (L.wrec, br["wrec"].reshape(H, K * H).double())):
            nz, s = int((w != 0).sum()), S_IN                         # the trinary rule sets every non-zero weight to
            lin.parametrizations.weight.original.copy_(w * s * w.numel() / max(nz, 1))    # mean|w|: make that mean s
            assert nz == 0 or torch.allclose(lin.weight.abs().max(), torch.tensor(s, dtype=D))
            assert torch.equal(torch.sign(lin.weight), w)
        L.win.bias.copy_(br["bias"])
        L.alpha.copy_(torch.log(leak / (1 - leak)))
        L.theta.copy_(torch.log(torch.expm1(br["thr"])))
        if cfg["liquid"]:
            L.dlogit.copy_(br["dlogit"])
    return L


class Real:
    """a controller: senses -> steering command, through the real Universal neuron."""
    def __init__(self, br, body, n):
        self.L = real_layer(br, body)
        self.st = tuple(s.double() for s in self.L.init(n))

    @torch.no_grad()
    def __call__(self, x):
        u = 0
        for _ in range(TICKS):
            z, self.st = self.L(x, self.st)
            u = u + z[:, MOTOR] / TICKS
        return u


# ------------------------------------------------------------------------- the batched copy, for evolution
class Copy:
    """the same arithmetic as Universal.forward ("steady band", sub = 1) for many different brains at once.
    pop: dict of (P, ...) tensors; games: roads per brain. Senses arrive as (P * games, E)."""
    def __init__(self, pop, body, games):
        cfg = BODIES[body]
        self.K, self.n, self.g = len(cfg["taus"]), pop["thr"].shape[0], games
        K, n = self.K, self.n
        T = U.Universal(E, H, out="steady band", taus=cfg["taus"], memory=True, rec=True, liquid=cfg["liquid"]).double()
        self.d = T.d.view(1, 1, K, 1)                                          # the arms' fixed decays, as the neuron holds them
        self.d_in = self.d
        if cfg["liquid"]:                                                      # liquid: the sense arms' decays are learned
            self.d_in = torch.where(T.d > 0, torch.sigmoid(pop["dlogit"]), torch.zeros(n, K, dtype=D)).view(n, 1, K, 1)
        self.be, self.rh = float(F.softplus(T.beta)[0]), float(torch.sigmoid(T.rho)[0])
        leak = torch.exp(-1 / torch.tensor(TAUS, dtype=D))[pop["tau"]]
        self.al = torch.sigmoid(torch.log(leak / (1 - leak)))[:, None]
        self.th, self.bias = F.softplus(torch.log(torch.expm1(pop["thr"])))[:, None], pop["bias"][:, None]
        self.wi = (pop["win"].double() * S_IN).permute(0, 2, 1, 3).reshape(n, K * H, E).transpose(1, 2)    # (P, E, K H)
        self.wr = (pop["wrec"].double() * S_REC).reshape(n, H, K * H).transpose(1, 2)                      # (P, K H, H)
        z = lambda *s: torch.zeros(n, games, *s, dtype=D)
        self.xi, self.zi, self.v, self.a, self.z = z(K, H), z(K, H), z(H), z(H), z(H)

    def tick(self, wx):
        self.xi = self.d_in * self.xi + (1 - self.d_in) * wx
        self.zi = self.d * self.zi + (1 - self.d) * self.z[:, :, None]
        inp = self.xi.sum(2) + self.bias + self.zi.flatten(2) @ self.wr
        self.v = self.al * self.v + (1 - self.al) * inp
        thr = self.th + self.be * self.a
        up, dn = ((self.v - thr) / thr > 0).double(), ((-self.v - thr) / thr > 0).double()
        self.z = up - dn
        self.a = self.rh * self.a + (1 - self.rh) * (up + dn)
        return self.z

    def __call__(self, x):
        wx = (x.view(self.n, self.g, E) @ self.wi).view(self.n, self.g, self.K, H)
        u = 0
        for _ in range(TICKS):
            u = u + self.tick(wx)[..., MOTOR] / TICKS
        return u.reshape(-1)


def fitness(pop, body, level, games, seed):
    n = pop["thr"].shape[0]
    rd = play(Roads(n * games, level, seed, copies=n), Copy(pop, body, games))
    return rd.centred.view(n, games).mean(1) / steps_to_cap(V), (rd.steps.view(n, games).double() * V * DT).mean(1)


def birth_dlogit(taus):
    return torch.tensor([N._logit(min(max(math.exp(-1 / t) if t else 0.0, 0.05), 0.999)) for t in taus], dtype=D)


def evolve(job):
    body, level, seed, gens = job
    cfg = BODIES[body]
    K = len(cfg["taus"])
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks()
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)              # random -1 / 0 / +1
    rn = lambda t: torch.randn(t.shape, generator=g, dtype=D)
    pop = dict(win=rt(P, H, K, E) * mi, wrec=rt(P, H, K, H) * mr, thr=torch.ones(P, H, dtype=D),
               bias=torch.zeros(P, H, dtype=D),
               tau=torch.randint(0, len(TAUS), (P, H), generator=g) if cfg["leak"] else torch.zeros(P, H, dtype=torch.long),
               dlogit=birth_dlogit(cfg["taus"]).repeat(P, 1))
    if cfg["liquid"]:
        pop["dlogit"] = pop["dlogit"] + rn(pop["dlogit"])
    hist = []
    for gen in range(gens):
        fit, dist = fitness(pop, body, level, G, 100_000 * level + 1000 * seed + gen)      # new roads every generation
        order = fit.argsort(descending=True)
        hist.append((float(fit[order[0]]), float(dist[order[0]])))
        if gen == gens - 1:
            break
        el = {k: t[order[:ELITE]] for k, t in pop.items()}
        a, b = (torch.randint(0, ELITE, (P - ELITE,), generator=g) for _ in range(2))
        kid = {}
        for k, t in el.items():                                       # each number from one of two kept parents
            take = torch.rand(t[a].shape, generator=g) < 0.5
            kid[k] = torch.where(take, t[a], t[b])
        ch = lambda t, p: torch.rand(t.shape, generator=g) < p
        kid["win"] = torch.where(ch(kid["win"], 0.03), rt(*kid["win"].shape), kid["win"]) * mi
        kid["wrec"] = torch.where(ch(kid["wrec"], 0.03), rt(*kid["wrec"].shape), kid["wrec"]) * mr
        kid["thr"] = (kid["thr"] * torch.exp(0.15 * rn(kid["thr"]) * ch(kid["thr"], 0.2))).clamp(0.05, 20)
        kid["bias"] = kid["bias"] + 0.15 * rn(kid["bias"]) * ch(kid["bias"], 0.2)
        if cfg["leak"]:
            kid["tau"] = torch.where(ch(kid["tau"], 0.03), torch.randint(0, len(TAUS), kid["tau"].shape, generator=g), kid["tau"])
        if cfg["liquid"]:
            kid["dlogit"] = kid["dlogit"] + 0.3 * rn(kid["dlogit"]) * ch(kid["dlogit"], 0.3)
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}              # the champion = best of the last 16 on 64
    i = int(fitness(best, body, level, 64, PICK_SEED + level)[0].argmax())    # roads used for nothing else
    return body, seed, {k: t[i] for k, t in best.items()}, hist


# ------------------------------------------------------------------------------------------------ scoring
def stats(rd):
    dist, total = rd.steps.double() * rd.speed * DT, max(int(rd.steps.sum()), 1)
    return dict(distance=float(dist.mean()), worst=float(dist.min()), completed=float(rd.alive.double().mean()) * 100,
                offset=float(rd.off_sum.sum()) / total, steering_change=float(rd.du_sum.sum()) / total)


def real_run(br, body, level, noise=0.0, speed=V):
    """br: one brain, or a number = the hand rule's KP."""
    rd = Roads(TEST_ROADS, level, TEST_SEED + level, speed=speed)
    return play(rd, Real(br, body, TEST_ROADS) if isinstance(br, dict) else hand_rule(br), noise)


def check_copy(saved):
    """the batched copy against the real neuron, tick by tick, on random senses: the largest difference in any charge."""
    torch.set_grad_enabled(False)
    print("the batched copy against the real Universal neuron: 400 ticks of random senses, 8 cars, every saved brain")
    out = {}
    for body in BODIES:
        worst, flips = 0.0, 0
        for seed, br in sorted(saved[body].items()):
            g = torch.Generator().manual_seed(7 + seed)
            real, copy = Real(br, body, 8), Copy({k: t[None] for k, t in br.items()}, body, 8)
            for _ in range(400):
                x = torch.rand(8, E, generator=g, dtype=D) * torch.tensor([1.0] * 5 + [2.0], dtype=D) - torch.tensor([0.0] * 5 + [1.0], dtype=D)
                z, real.st = real.L(x, real.st)
                zc = copy.tick((x.view(1, 8, E) @ copy.wi).view(1, 8, copy.K, H))[0]
                worst = max(worst, float((real.st[2] - copy.v[0]).abs().max()))
                flips += int(((z - zc).abs() > 0.5).sum())
        out[body] = dict(largest_charge_difference=worst, outputs_that_differ=flips)
        print(f"  {body:14s} largest difference in a charge {worst:.1e}   outputs that differ {flips} of {3 * 400 * 8 * H}")
    return out


def score(level, out_dir):
    saved = torch.load(out_dir / "models" / "champions.pt")
    R = {"copy check": check_copy(saved)}
    print(f"hand rule: KP chosen on {TEST_ROADS} roads used for nothing else (seed {PICK_SEED + level})")
    sweep = {}
    for kp in KPS:
        rd = play(Roads(TEST_ROADS, level, PICK_SEED + level), hand_rule(kp))
        sweep[kp] = dict(score=float(rd.centred.mean()) / steps_to_cap(V), **stats(rd))
        print(f"  KP {kp:5.1f}   score {sweep[kp]['score']:.3f}   distance {sweep[kp]['distance']:6.1f} m   completed {sweep[kp]['completed']:5.1f}%")
    kp = max(sweep, key=lambda k: sweep[k]["score"])
    R["hand rule sweep"], R["hand rule KP"] = {str(k): v for k, v in sweep.items()}, kp
    print(f"  -> KP {kp}")
    hand = f"hand rule (KP {kp})"

    print(f"LEVEL {level}: {TEST_ROADS} roads the evolution never saw, {CAP:.0f} m cap, real Universal neurons, no noise, {V:.0f} m/s")
    print(f"  {'brain':20s} {'evo seed':>8s} {'distance m':>10s} {'worst m':>8s} {'completed':>10s} {'offset m':>9s} {'steer change':>13s} {'links':>6s}   batched copy agrees")
    row = lambda name, seed, s, tail: print(f"  {name:20s} {seed:>8} {s['distance']:10.1f} {s['worst']:8.1f} {s['completed']:9.1f}% "
                                            f"{s['offset']:9.3f} {s['steering_change']:13.3f} {tail}")
    R[hand] = {"seed -": stats(real_run(kp, None, level))}
    row(hand, "-", R[hand]["seed -"], f"{'-':>6s}")
    for body in BODIES:
        for seed, br in sorted(saved[body].items()):
            rd = real_run(br, body, level)
            st = stats(rd)
            fast = play(Roads(TEST_ROADS, level, TEST_SEED + level), Copy({k: t[None] for k, t in br.items()}, body, TEST_ROADS))
            st["same"] = int((fast.steps == rd.steps).sum())
            st["same_and_offset_within_1mm"] = int(((fast.steps == rd.steps) & ((fast.off_sum - rd.off_sum).abs() < 1e-3 * rd.steps.clamp(min=1))).sum())
            st["links"] = int((br["win"] != 0).sum() + (br["wrec"] != 0).sum())
            R.setdefault(body, {})[f"seed {seed}"] = st
            row(body, seed, st, f"{st['links']:6d}   {st['same']} of {TEST_ROADS} roads (same distance); {st['same_and_offset_within_1mm']} also same mean offset to 1 mm")
    print("  mean of the 3 evolution seeds")
    for body in BODIES:
        m = {k: sum(R[body][f"seed {s}"][k] for s in (0, 1, 2)) / 3 for k in ("distance", "worst", "completed", "offset", "steering_change")}
        R[body]["mean of seeds"] = m
        row(body, "mean", m, "")

    def table(title, key, label, values, runner):
        print(title)
        print(f"  {'brain':20s} {'evo seed':>8s} " + " ".join(f"{label + ' ' + str(v):>25s}" for v in values))
        for name, brains in [(hand, {"-": kp})] + [(b, dict(sorted(saved[b].items()))) for b in BODIES]:
            rows = {}
            for seed, br in brains.items():
                rows[seed] = [stats(runner(br, name if name in BODIES else None, v)) for v in values]
                R.setdefault(key, {}).setdefault(name, {})[f"seed {seed}"] = dict(zip(map(str, values), rows[seed]))
                print(f"  {name:20s} {seed:>8} " + " ".join(f"{s['distance']:7.1f} {s['completed']:5.1f}% {s['offset']:5.2f} {s['steering_change']:4.2f}" for s in rows[seed]))
            if len(rows) > 1:
                mean = [{k: sum(r[i][k] for r in rows.values()) / len(rows) for k in rows[0][0]} for i in range(len(values))]
                R[key][name]["mean of seeds"] = dict(zip(map(str, values), mean))
                print(f"  {name:20s} {'mean':>8} " + " ".join(f"{s['distance']:7.1f} {s['completed']:5.1f}% {s['offset']:5.2f} {s['steering_change']:4.2f}" for s in mean))

    if level == 2:
        table("SENSOR NOISE added to every sense, a new draw every step (the brains were evolved with none). Each cell: "
              "distance m, completed, offset m, steer change", "noise", "noise", (0.0,) + NOISES,
              lambda br, body, v: real_run(br, body, level, noise=v))
        table(f"SPEEDS THE BRAINS NEVER DROVE AT (evolved at {V:.0f} m/s only; {CAP:.0f} m cap, no noise). Each cell: "
              "distance m, completed, offset m, steer change", "speed", "m/s", SPEEDS,
              lambda br, body, v: real_run(br, body, level, speed=v))

    print("what evolution chose")
    for body in (b for b in BODIES if BODIES[b]["leak"]):
        for seed, br in sorted(saved[body].items()):
            counts = {t: int((br["tau"] == i).sum()) for i, t in enumerate(TAUS)}
            R[body][f"seed {seed}"]["leak_time_constants"] = {str(t): c for t, c in counts.items()}
            print(f"  {body:14s} seed {seed}: neuron leak (time constant in ticks: neurons)  " + ", ".join(f"{t}: {c}" for t, c in counts.items()))
    print("  liquid bodies: the sense-arm decays evolution chose, as time constants in ticks, and the same brain with the "
          "decays put back to their birth values")
    for body in (b for b in BODIES if BODIES[b]["liquid"]):
        taus = BODIES[body]["taus"]
        for seed, br in sorted(saved[body].items()):
            tc = [-1 / math.log(float(torch.sigmoid(v))) for v in br["dlogit"][1:]]
            used = [int((br["win"][:, k] != 0).sum()) for k in range(len(taus))]
            back = stats(real_run(dict(br, dlogit=birth_dlogit(taus)), body, level))
            now = R[body][f"seed {seed}"]
            now.update(arm_time_constants=tc, sense_links_per_arm=used, decays_at_birth_values=back)
            print(f"    {body:12s} seed {seed}: at birth " + " / ".join(str(t) for t in taus[1:]) + " -> evolved "
                  + " / ".join(f"{t:.2f}" for t in tc) + " ticks; sense links per arm (instant first): " + " / ".join(map(str, used))
                  + f";  distance {now['distance']:.1f} m, completed {now['completed']:.1f}%, offset {now['offset']:.3f} m"
                  f"  ->  with birth decays: {back['distance']:.1f} m, {back['completed']:.1f}%, {back['offset']:.3f} m")
    R["history"] = saved["history"]
    R["settings"] = dict(P=P, ELITE=ELITE, roads_per_generation=G, generations=saved["generations"], test_roads=TEST_ROADS)
    (out_dir / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")


# ============================================================================================================
# EPISODE 3: OUTPUT LEVELS. Level 2's brains with other OUTPUT rules (every weight still -1 / 0 / +1).
# Nothing above this line is changed; the "band" arm below is the "no leak" body above, evolved by the same steps.
# What a neuron SENDS, from its charge v and its threshold T:
#   band            -1 / 0 / +1 ("steady band")                                              the real neuron's rule
#   graded          relu(v - T): a level of 0 or above, no upper limit ("graded")            the real neuron's rule
#   bounded 0..1    clamp(v / 2T, 0, 1): 0.5 exactly at the threshold, 1 at twice the threshold
#   signed bounded  clamp(v / 2T, -1, +1): +0.5 at the threshold, -0.5 at minus the threshold, +-1 at twice
#   tanh            tanh(v / T), between -1 and +1                                           STAND-IN ONLY
# The two bounded rules are not output rules of the Universal neuron, but they are built here EXACTLY from real
# "graded" Universal neurons (class RealArm): each unit is its own small layer of 2 (bounded 0..1) or 4 (signed)
# graded neurons with threshold 1, whose -1 / 0 / +1 weights carry the layer scale 1.5 / 2T and whose bias is b / 2T:
#       bounded 0..1    = relu(c) - relu(c - 1)                                  c = v / 2T
#       signed bounded  = [relu(c) - relu(c - 1)] - [relu(-c) - relu(-c - 1)]    positive part minus negative part
#   relu(c) is a graded neuron with 1 added to its bias and a starting charge of 1 (so that "charge - threshold" = c);
#   a neuron that reads the unit reads its 2 or 4 neurons with weights +w / -w. tanh is curved, so it cannot be
#   built this way: the tanh arm runs ONLY on ArmCopy below (the same charge arithmetic, another last line), is
#   NOT the real neuron, and is shown as an indication only.
# Steering: 1 motor neuron where the output is signed (u = its output); 2 motor neurons where it is 0 or above
# (u = first - second, clipped to -1 .. +1). u is averaged over the 4 ticks of a step, as before.
# Bodies: no leak, and capacitor (each neuron's leak chosen by evolution from TAUS), exactly as above.
NB = INTER + COMMAND                                  # the neurons that are not motors
ARMS = {"band": dict(motors=1, inner="band", motor="band", leak=False),
        "decimal motor": dict(motors=2, inner="band", motor="graded", leak=False),
        "decimal all": dict(motors=2, inner="graded", motor="graded", leak=False),
        "bounded 0..1": dict(motors=2, inner="bounded", motor="bounded", leak=False),
        "signed bounded": dict(motors=1, inner="signed", motor="signed", leak=False),
        "band + capacitor": dict(motors=1, inner="band", motor="band", leak=True, episode_2="capacitor"),
        "decimal all + capacitor": dict(motors=2, inner="graded", motor="graded", leak=True),
        "bounded 0..1 + capacitor": dict(motors=2, inner="bounded", motor="bounded", leak=True),
        "signed bounded + capacitor": dict(motors=1, inner="signed", motor="signed", leak=True),
        "tanh stand-in": dict(motors=1, inner="tanh", motor="tanh", leak=False)}
REAL_ARMS = [a for a in ARMS if a != "tanh stand-in"]
PROCESSES = 2
CURVE_GENS = (1, 10, 25, 50, 75, 100)
EDGES = (-0.95, -0.05, 0.05, 0.95, 1.05)              # neuron output levels are counted in the 6 ranges these cut
LEVEL_CAP = 10.0                                      # in the mean level, a level above 10 counts as 10
SUBS = {"bounded": dict(target=(1, 1), source=(1, -1), plus=(1, 0)),             # the graded neurons of one unit
        "signed": dict(target=(1, 1, -1, -1), source=(1, -1, -1, 1), plus=(1, 0, 1, 0))}


def arm_masks(h):
    mi, mr = torch.zeros(h, 1, E, dtype=torch.long), torch.zeros(h, 1, h, dtype=torch.long)
    mi[:INTER] = 1
    mr[INTER:NB, :, :NB] = 1
    mr[NB:, :, INTER:NB] = 1                          # every motor neuron reads the command neurons
    return mi, mr


def _fire(kind, v, thr, th):
    """the output rule -> (output, activity). band and graded: as neurons.fire. The rest: see the table above."""
    if kind == "band":
        up, dn = ((v - thr) / thr > 0).double(), ((-v - thr) / thr > 0).double()
        return up - dn, up + dn
    if kind == "graded":
        g = F.relu(v - thr)
        return g, g
    z = torch.tanh(v / th) if kind == "tanh" else (v / (2 * th)).clamp(0 if kind == "bounded" else -1, 1)
    return z, torch.zeros_like(z)


def tally(ctrl, z):
    """count the output levels of the inter and command neurons of the cars still on the road. z: (cars, neurons)."""
    if getattr(ctrl, "alive", None) is None:
        return
    z = z[ctrl.alive][:, :NB].flatten().nan_to_num(LEVEL_CAP).clamp(-LEVEL_CAP, LEVEL_CAP)   # a "graded" level has no limit
    t = ctrl.__dict__.setdefault("counts", torch.zeros(len(EDGES) + 6, dtype=D))
    t[:len(EDGES) + 1] += torch.bincount(torch.bucketize(z, torch.tensor(EDGES, dtype=D)), minlength=len(EDGES) + 1)
    t[len(EDGES) + 1:] += torch.stack([(z.abs() <= 1e-12).sum(), ((z.abs() - 1).abs() <= 1e-9).sum(),
                                       ((z.abs() >= 0.4) & (z.abs() <= 0.8)).sum(), z.sum(), z.abs().sum()])


class ArmCopy:
    """Copy above for the bodies with one instant arm, any number of motors, and a choice of output rule.
    For the "band" arms it is the same arithmetic as Copy, line for line."""
    def __init__(self, pop, arm, games):
        self.cfg, self.n, self.g = ARMS[arm], pop["thr"].shape[0], games
        n, h = self.n, pop["thr"].shape[1]
        T = U.Universal(E, 1, out="steady band", taus=(0,), memory=True, rec=True).double()
        self.be, self.rh = float(F.softplus(T.beta)[0]), float(torch.sigmoid(T.rho)[0])
        leak = torch.exp(-1 / torch.tensor(TAUS, dtype=D))[pop["tau"]]
        self.al = torch.sigmoid(torch.log(leak / (1 - leak)))[:, None]
        self.th, self.bias = F.softplus(torch.log(torch.expm1(pop["thr"])))[:, None], pop["bias"][:, None]
        self.wi = (pop["win"].double() * S_IN).permute(0, 2, 1, 3).reshape(n, h, E).transpose(1, 2)        # (P, E, h)
        self.wr = (pop["wrec"].double() * S_REC).reshape(n, h, h).transpose(1, 2)                          # (P, h, h)
        self.v, self.a, self.z = (torch.zeros(n, games, h, dtype=D) for _ in range(3))

    def tick(self, wx):
        inp = wx + self.bias + self.z @ self.wr
        self.v = self.al * self.v + (1 - self.al) * inp
        thr, c = self.th + self.be * self.a, self.cfg
        if c["inner"] == c["motor"]:
            self.z, act = _fire(c["inner"], self.v, thr, self.th)
        else:
            parts = [_fire(k, self.v[..., sl], thr[..., sl], self.th[..., sl])
                     for k, sl in ((c["inner"], slice(0, NB)), (c["motor"], slice(NB, None)))]
            self.z, act = torch.cat([p[0] for p in parts], -1), torch.cat([p[1] for p in parts], -1)
        self.a = self.rh * self.a + (1 - self.rh) * act
        return self.z

    def steer(self, z):
        return z[..., NB] if self.cfg["motors"] == 1 else (z[..., NB] - z[..., NB + 1]).clamp(-1, 1)

    def __call__(self, x):
        wx = x.view(self.n, self.g, E) @ self.wi
        u = 0
        for _ in range(TICKS):
            u = u + self.steer(self.tick(wx)) / TICKS
            if self.n == 1:
                tally(self, self.z[0])
        return u.reshape(-1)


def _layer(n_in, h, out, win, wrec, bias, thr, leak, scale=S_IN):
    """real Universal neurons, one instant arm, -1 / 0 / +1 weights times `scale`, set the way real_layer sets them."""
    L = U.Universal(n_in, h, out=out, taus=(0,), memory=True, rec=wrec is not None).double()
    with torch.no_grad():
        for lin, w in ((L.win, win),) + (((L.wrec, wrec),) if wrec is not None else ()):
            w, nz = w.double(), int((w != 0).sum())
            lin.parametrizations.weight.original.copy_(w * scale * w.numel() / max(nz, 1))
            assert nz == 0 or torch.allclose(lin.weight.abs().max(), torch.as_tensor(scale, dtype=D))
            assert torch.equal(torch.sign(lin.weight), w)
        L.win.bias.copy_(bias)
        L.alpha.copy_(torch.log(leak / (1 - leak)).expand(h))
        L.theta.copy_(torch.log(torch.expm1(thr)))
    return L


class RealArm:
    """senses -> steering command through real Universal neurons, for every arm except the tanh stand-in."""
    def __init__(self, br, arm, n):
        self.arm, self.cfg = arm, ARMS[arm]
        cfg, self.kind = self.cfg, ARMS[arm]["inner"] + " / " + ARMS[arm]["motor"]
        win, wrec, bias, thr = br["win"][:, 0], br["wrec"][:, 0], br["bias"], br["thr"]     # (h, E), (h, h), (h,), (h,)
        h, leak = len(thr), torch.exp(-1 / torch.tensor(TAUS, dtype=D))[br["tau"]]
        if self.kind == "band / band":                                # the level-2 body itself, built by real_layer
            self.L = [real_layer(br, "capacitor" if cfg["leak"] else "no leak")]
        elif self.kind == "graded / graded":
            self.L = [_layer(E, h, "graded", win, wrec, bias, thr, leak)]
        elif self.kind == "band / graded":                            # two layers: 18 band neurons, then 2 graded motors
            self.L = [_layer(E, NB, "steady band", win[:NB], wrec[:NB, :NB], bias[:NB], thr[:NB], leak[:NB]),
                      _layer(NB, h - NB, "graded", wrec[NB:, :NB], None, bias[NB:], thr[NB:], leak[NB:])]
        else:                                                         # bounded: one small layer of graded neurons per unit
            sub = {k: torch.tensor(v, dtype=D) for k, v in SUBS[cfg["inner"]].items()}
            self.src, m, self.L = sub["source"], len(sub["plus"]), []
            for j in range(h):
                w = win[j][None] if j < INTER else (wrec[j, :NB, None] * sub["source"]).reshape(1, -1)
                self.L.append(_layer(w.shape[1], m, "graded", sub["target"][:, None] * w, None,
                                     sub["target"] * bias[j] / (2 * thr[j]) + sub["plus"], torch.ones(m, dtype=D),
                                     leak[j], scale=S_IN / (2 * float(thr[j]))))
            self.prev = torch.zeros(n, NB * m, dtype=D)
        self.st = [tuple(s.double() for s in L.init(n)) for L in self.L]
        if "bounded" in self.kind or "signed" in self.kind:
            for st in self.st:
                st[2].add_(sub["plus"])                               # the starting charge that goes with the "+ 1" bias
        self.h = h

    @torch.no_grad()
    def __call__(self, x):
        u, h = 0, self.h
        for _ in range(TICKS):
            if self.kind == "band / graded":                          # the motors read the command neurons' last output,
                m, self.st[1] = self.L[1](self.st[0][4], self.st[1])  # as they do inside one layer
                z, self.st[0] = self.L[0](x, self.st[0])
                z = torch.cat([z, m], 1)
            elif len(self.L) == 1:
                z, self.st[0] = self.L[0](x, self.st[0])
            else:
                got = []
                for j, L in enumerate(self.L):                        # every unit reads the units' last outputs
                    zj, self.st[j] = L(x if j < INTER else self.prev, self.st[j])
                    got.append(zj)
                self.prev = torch.cat(got[:NB], 1)
                z = torch.stack([(g * self.src).sum(1) for g in got], 1)
            tally(self, z)
            u = u + (z[:, NB] if self.cfg["motors"] == 1 else (z[:, NB] - z[:, NB + 1]).clamp(-1, 1)) / TICKS
        return u


def fitness_arm(pop, arm, level, games, seed):
    n = pop["thr"].shape[0]
    rd = play(Roads(n * games, level, seed, copies=n), ArmCopy(pop, arm, games))
    return rd.centred.view(n, games).mean(1) / steps_to_cap(V), (rd.steps.view(n, games).double() * V * DT).mean(1)


def evolve_arm(job):
    """evolve() above for the no-leak and capacitor bodies, with the arm's motors and output rule. Same steps, same draws."""
    arm, level, seed, gens = job
    h, leaky = NB + ARMS[arm]["motors"], ARMS[arm]["leak"]
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    mi, mr = arm_masks(h)
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    rn = lambda t: torch.randn(t.shape, generator=g, dtype=D)
    pop = dict(win=rt(P, h, 1, E) * mi, wrec=rt(P, h, 1, h) * mr, thr=torch.ones(P, h, dtype=D),
               bias=torch.zeros(P, h, dtype=D),
               tau=torch.randint(0, len(TAUS), (P, h), generator=g) if leaky else torch.zeros(P, h, dtype=torch.long),
               dlogit=birth_dlogit((0,)).repeat(P, 1))                # dlogit: unused, kept so the draws match evolve()
    hist = []
    for gen in range(gens):
        fit, dist = fitness_arm(pop, arm, level, G, 100_000 * level + 1000 * seed + gen)
        order = fit.argsort(descending=True)
        hist.append((float(fit[order[0]]), float(dist[order[0]])))
        if gen == gens - 1:
            break
        el = {k: t[order[:ELITE]] for k, t in pop.items()}
        a, b = (torch.randint(0, ELITE, (P - ELITE,), generator=g) for _ in range(2))
        kid = {}
        for k, t in el.items():
            take = torch.rand(t[a].shape, generator=g) < 0.5
            kid[k] = torch.where(take, t[a], t[b])
        ch = lambda t, p: torch.rand(t.shape, generator=g) < p
        kid["win"] = torch.where(ch(kid["win"], 0.03), rt(*kid["win"].shape), kid["win"]) * mi
        kid["wrec"] = torch.where(ch(kid["wrec"], 0.03), rt(*kid["wrec"].shape), kid["wrec"]) * mr
        kid["thr"] = (kid["thr"] * torch.exp(0.15 * rn(kid["thr"]) * ch(kid["thr"], 0.2))).clamp(0.05, 20)
        kid["bias"] = kid["bias"] + 0.15 * rn(kid["bias"]) * ch(kid["bias"], 0.2)
        if leaky:
            kid["tau"] = torch.where(ch(kid["tau"], 0.03), torch.randint(0, len(TAUS), kid["tau"].shape, generator=g), kid["tau"])
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}
    i = int(fitness_arm(best, arm, level, 64, PICK_SEED + level)[0].argmax())
    return arm, seed, {k: t[i] for k, t in best.items()}, hist


class Recorder:
    """keeps every steering command given to a car that is still on the road, and has the brain count its output levels."""
    def __init__(self, control, roads):
        self.c, self.rd, self.u = control, roads, []

    def __call__(self, x):
        if not callable(getattr(self.c, "__func__", None)) and hasattr(self.c, "cfg"):
            self.c.alive = self.rd.alive.clone()
        u = self.c(x)
        self.u.append(u[self.rd.alive].clone())
        return u

    def summary(self):
        u = torch.cat(self.u)
        out = dict(steering_values=int(torch.unique((u * 1e6).round()).numel()),
                   steering_values_to_0_01=int(torch.unique((u * 100).round()).numel()),
                   full_lock_share=float((u.abs() >= 1 - 1e-9).double().mean()) * 100,
                   zero_share=float((u.abs() <= 1e-9).double().mean()) * 100, commands=int(u.numel()))
        t = getattr(self.c, "counts", None)
        if t is not None:
            k, n = len(EDGES) + 1, float(t[:len(EDGES) + 1].sum())
            out["levels"] = dict(ranges=[float(v) / n * 100 for v in t[:k]], exactly_0=float(t[k]) / n * 100,
                                 exactly_1=float(t[k + 1]) / n * 100, middle=float(t[k + 2]) / n * 100,
                                 mean=float(t[k + 3]) / n, mean_abs=float(t[k + 4]) / n, outputs=int(n))
        return out


def arm_control(br, arm, n, real=True):
    if not isinstance(br, dict):
        return hand_rule(br)
    return RealArm(br, arm, n) if real and arm in REAL_ARMS else ArmCopy({k: t[None] for k, t in br.items()}, arm, n)


def arm_run(br, arm, level, noise=0.0, speed=V, real=True):
    """br: one brain, or a number = the hand rule's KP. -> the roads after the drive, the steering summary."""
    rd = Roads(TEST_ROADS, level, TEST_SEED + level, speed=speed)
    rec = Recorder(arm_control(br, arm, TEST_ROADS, real), rd)
    return play(rd, rec, noise), rec.summary()


def score_brain(job):
    """everything measured for one brain (one process each)."""
    arm, seed, br, level = job
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    out = {}
    if arm in REAL_ARMS:                                              # the copy against the real neuron on random senses
        g, worst = torch.Generator().manual_seed(7 + seed), 0.0
        real, copy = arm_control(br, arm, 8), arm_control(br, arm, 8, real=False)
        for _ in range(400):
            x = torch.rand(8, E, generator=g, dtype=D) * torch.tensor([1.0] * 5 + [2.0], dtype=D) - torch.tensor([0.0] * 5 + [1.0], dtype=D)
            worst = max(worst, float((real(x) - copy(x)).abs().max()))
        out["largest_steering_difference_random_senses"] = worst
    rd, vals = arm_run(br, arm, level)
    st = dict(stats(rd), **vals)
    if arm in REAL_ARMS:
        fast, _ = arm_run(br, arm, level, real=False)
        st["same"] = int((fast.steps == rd.steps).sum())
        st["same_and_offset_within_1mm"] = int(((fast.steps == rd.steps) & ((fast.off_sum - rd.off_sum).abs() < 1e-3 * rd.steps.clamp(min=1))).sum())
    if isinstance(br, dict):
        st["links"] = int((br["win"] != 0).sum() + (br["wrec"] != 0).sum())
        st["neurons"] = sum(L.h for L in real.L) if arm in REAL_ARMS else len(br["thr"])
    out["main"] = st
    out["noise"] = {str(v): stats(arm_run(br, arm, level, noise=v)[0]) for v in (0.0,) + NOISES}
    out["speed"] = {str(v): stats(arm_run(br, arm, level, speed=v)[0]) for v in SPEEDS}
    return arm, seed, out


def curve(hist):
    f = [h[0] for h in hist]
    out = {f"generation {k}": f[k - 1] for k in CURVE_GENS if k <= len(f)}
    if len(f) >= 40:
        last, x = f[-20:], [i - 9.5 for i in range(20)]
        m = sum(last) / 20
        out.update(mean_of_last_20=m, mean_of_20_before=sum(f[-40:-20]) / 20,
                   slope_per_generation_last_20=sum(a * (b - m) for a, b in zip(x, last)) / sum(a * a for a in x))
    return out


def score_arms(level, out_dir):
    saved = torch.load(out_dir / "models" / "champions.pt")
    arms = [a for a in ARMS if a in saved]
    R, seeds, W = {}, (0, 1, 2), 28
    tag = lambda a: a + ("" if a in REAL_ARMS or a not in ARMS else " *")
    print("* = NOT the real Universal neuron: the tanh output runs on the stand-in lines in drive.py (ArmCopy). Every other "
          "brain's row is measured with real Universal neurons.")
    print("\"band + capacitor\" was not evolved again: it is episode 2's saved \"capacitor\" champions (same evolution), scored here.")
    old = out_dir.parent / "ep02_curves" / "models" / "champions.pt"
    if old.exists() and "band" in saved:
        prev = torch.load(old)["no leak"]
        same = [all(torch.equal(saved["band"][s][k], prev[s][k]) for k in prev[s]) for s in seeds]
        R["band champion identical to episode 2's no-leak champion"] = same
        print("band arm against episode 2: the champion evolved here is the same brain, number for number, as episode 2's "
              "\"no leak\" champion for evolution seed " + ", ".join(f"{s}: {'yes' if v else 'NO'}" for s, v in zip(seeds, same)))
    print(f"hand rule: KP chosen on {TEST_ROADS} roads used for nothing else (seed {PICK_SEED + level})")
    sweep = {}
    for kp in KPS:
        rd = play(Roads(TEST_ROADS, level, PICK_SEED + level), hand_rule(kp))
        sweep[kp] = dict(score=float(rd.centred.mean()) / steps_to_cap(V), **stats(rd))
        print(f"  KP {kp:5.1f}   score {sweep[kp]['score']:.3f}   distance {sweep[kp]['distance']:6.1f} m   completed {sweep[kp]['completed']:5.1f}%")
    kp = max(sweep, key=lambda k: sweep[k]["score"])
    R["hand rule sweep"], R["hand rule KP"] = {str(k): v for k, v in sweep.items()}, kp
    print(f"  -> KP {kp}")
    hand = f"hand rule (KP {kp})"
    jobs = [(hand, "-", kp, level)] + [(a, s, saved[a][s], level) for a in arms for s in seeds]
    t0 = time.time()
    with Pool(PROCESSES) as pool:
        got = {(a, s): o for a, s, o in pool.imap_unordered(score_brain, jobs)}
    print(f"scored {len(jobs)} drivers on {PROCESSES} processes in {time.time() - t0:.0f} s")
    names = [hand] + arms
    seeds_of = lambda a: ("-",) if a == hand else seeds
    keys = ("distance", "worst", "completed", "offset", "steering_change")

    print("the batched copy against the real Universal neurons: 400 steps of random senses, 8 cars; largest difference in the steering command")
    for a in arms:
        if a in REAL_ARMS:
            w = [got[a, s]["largest_steering_difference_random_senses"] for s in seeds]
            R.setdefault("copy check", {})[a] = w
            print(f"  {a:{W}s} " + "   ".join(f"seed {s}: {v:.1e}" for s, v in zip(seeds, w)))
    print(f"LEVEL {level}: {TEST_ROADS} roads the evolution never saw, {CAP:.0f} m cap, no noise, {V:.0f} m/s")
    print(f"  {'brain':{W}s} {'evo seed':>8s} {'distance m':>10s} {'worst m':>8s} {'completed':>10s} {'offset m':>9s} {'steer change':>13s} {'links':>6s} {'real neurons':>13s}   batched copy agrees")
    row = lambda name, seed, s, tail: print(f"  {name:{W}s} {seed:>8} {s['distance']:10.1f} {s['worst']:8.1f} {s['completed']:9.1f}% "
                                            f"{s['offset']:9.3f} {s['steering_change']:13.3f} {tail}")
    for a in names:
        for s in seeds_of(a):
            st = got[a, s]["main"]
            R.setdefault("drivers", {}).setdefault(a, {})[f"seed {s}"] = st
            tail = f"{'-':>6s}" if a == hand else f"{st['links']:6d} " + (
                f"{st['neurons']:13d}   {st['same']} of {TEST_ROADS} roads (same distance); {st['same_and_offset_within_1mm']} also same mean offset to 1 mm"
                if a in REAL_ARMS else f"{'none':>13s}   - (the stand-in is the only copy)")
            row(tag(a), s, st, tail)
    print("  mean of the 3 evolution seeds")
    for a in arms:
        m = {k: sum(R["drivers"][a][f"seed {s}"][k] for s in seeds) / 3 for k in keys}
        R["drivers"][a]["mean of seeds"] = m
        row(tag(a), "mean", m, "")

    print("STEERING VALUES USED over the test roads (no noise, 10 m/s): how many different steering commands were given "
          "(counted to 6 decimals, and to 2 decimals: at most 201), and the share of commands at full lock (-1 or +1) and at exactly 0")
    print(f"  {'brain':{W}s} {'evo seed':>8s} {'different':>10s} {'to 0.01':>8s} {'full lock':>10s} {'exactly 0':>10s} {'commands':>9s}")
    for a in names:
        for s in seeds_of(a):
            st = got[a, s]["main"]
            print(f"  {tag(a):{W}s} {s:>8} {st['steering_values']:10d} {st['steering_values_to_0_01']:8d} {st['full_lock_share']:9.1f}% "
                  f"{st['zero_share']:9.1f}% {st['commands']:9d}")

    print("NEURON OUTPUT LEVELS over the test roads (no noise, 10 m/s): every output of the 18 inter and command neurons, every "
          f"tick, cars still on the road. Share of outputs in each range; \"middle\" = size between 0.4 and 0.8; mean and mean size, a level above {LEVEL_CAP:.0f} counted as {LEVEL_CAP:.0f}")
    print(f"  {'brain':{W}s} {'evo seed':>8s} {'-0.95 or less':>14s} {'-0.95..-0.05':>13s} {'-0.05..0.05':>12s} {'0.05..0.95':>11s} "
          f"{'0.95..1.05':>11s} {'above 1.05':>11s} {'exactly 0':>10s} {'exactly +-1':>12s} {'middle':>7s} {'mean':>7s} {'mean size':>10s}")
    lv = lambda v: (" ".join(f"{x:{w}.1f}%" for x, w in zip(v["ranges"], (13, 12, 11, 10, 10, 10)))
                    + f" {v['exactly_0']:9.1f}% {v['exactly_1']:11.1f}% {v['middle']:6.1f}% {v['mean']:7.3f} {v['mean_abs']:10.3f}")
    for a in arms:
        vs = [got[a, s]["main"]["levels"] for s in seeds]
        for s, v in zip(seeds, vs):
            print(f"  {tag(a):{W}s} {s:>8} " + lv(v))
        m = {k: ([sum(v[k][i] for v in vs) / 3 for i in range(len(EDGES) + 1)] if k == "ranges" else sum(v[k] for v in vs) / 3) for k in vs[0]}
        R["drivers"][a]["mean of seeds"]["levels"] = m
        print(f"  {tag(a):{W}s} {'mean':>8} " + lv(m))

    def table(title, key, label, values):
        print(title)
        print(f"  {'brain':{W}s} {'evo seed':>8s} " + " ".join(f"{label + ' ' + str(v):>25s}" for v in values))
        cell = lambda c: f"{c['distance']:7.1f} {c['completed']:5.1f}% {c['offset']:5.2f} {c['steering_change']:4.2f}"
        for a in names:
            rows = {s: [got[a, s][key][str(v)] for v in values] for s in seeds_of(a)}
            for s, r in rows.items():
                R.setdefault(key, {}).setdefault(a, {})[f"seed {s}"] = dict(zip(map(str, values), r))
                print(f"  {tag(a):{W}s} {s:>8} " + " ".join(map(cell, r)))
            if len(rows) > 1:
                mean = [{k: sum(r[i][k] for r in rows.values()) / len(rows) for k in keys} for i in range(len(values))]
                R[key][a]["mean of seeds"] = dict(zip(map(str, values), mean))
                print(f"  {tag(a):{W}s} {'mean':>8} " + " ".join(map(cell, mean)))

    table("SENSOR NOISE added to every sense, a new draw every step (the brains were evolved with none). Each cell: "
          "distance m, completed, offset m, steer change", "noise", "noise", (0.0,) + NOISES)
    table(f"SPEEDS THE BRAINS NEVER DROVE AT (evolved at {V:.0f} m/s only; {CAP:.0f} m cap, no noise). Each cell: "
          "distance m, completed, offset m, steer change", "speed", "m/s", SPEEDS)

    print("LEAKS EVOLUTION CHOSE for the capacitor bodies: how many neurons have each time constant (in ticks; 0.05 = no leak), "
          "for the 18 inter and command neurons and for the motor neurons, and the mean time constant of the 18")
    print(f"  {'brain':{W}s} {'evo seed':>8s}   " + " ".join(f"{str(t):>5s}" for t in TAUS) + "   mean of the 18   motors")
    for a in (x for x in arms if ARMS[x]["leak"]):
        tot, means = [0] * len(TAUS), []
        for s in seeds:
            tau = saved[a][s]["tau"]
            c = [int((tau[:NB] == i).sum()) for i in range(len(TAUS))]
            means.append(sum(n * t for n, t in zip(c, TAUS)) / NB)
            tot = [x + y for x, y in zip(tot, c)]
            R["drivers"][a][f"seed {s}"].update(leak_time_constants={str(t): n for t, n in zip(TAUS, c)}, mean_time_constant=means[-1],
                                                 motor_time_constants=[TAUS[int(i)] for i in tau[NB:]])
            print(f"  {a:{W}s} {s:>8}   " + " ".join(f"{n:5d}" for n in c) + f"   {means[-1]:14.2f}   " + ", ".join(str(TAUS[int(i)]) for i in tau[NB:]))
        R["drivers"][a]["mean of seeds"].update(leak_time_constants={str(t): n for t, n in zip(TAUS, tot)}, mean_time_constant=sum(means) / 3)
        print(f"  {a:{W}s} {'3 seeds':>8}   " + " ".join(f"{n:5d}" for n in tot) + f"   {sum(means) / 3:14.2f}")

    print("TRAINING CURVES: the score of the best brain of a generation on that generation's 8 new roads (so it jumps "
          "about from one generation to the next); the mean of the last 20 generations, of the 20 before, and the "
          "straight-line slope over the last 20, per generation")
    gens = [k for k in CURVE_GENS if k <= saved["generations"]]
    print(f"  {'brain':{W}s} {'evo seed':>8s} " + " ".join(f"{'gen ' + str(k):>8s}" for k in gens) + f" {'last 20':>9s} {'20 before':>10s} {'slope / gen':>12s}")
    for a in arms:
        cs = {s: curve(saved["history"][f"{a}, seed {s}"]) for s in seeds}
        cs["mean"] = {k: sum(cs[s][k] for s in seeds) / 3 for k in cs[0]}
        R.setdefault("training", {})[a] = {f"seed {s}": c for s, c in cs.items()}
        for s, c in cs.items():
            print(f"  {tag(a):{W}s} {s:>8} " + " ".join(f"{c[f'generation {k}']:8.3f}" for k in gens)
                  + (f" {c['mean_of_last_20']:9.4f} {c['mean_of_20_before']:10.4f} {c['slope_per_generation_last_20']:+12.5f}" if "mean_of_last_20" in c else ""))
    R["history"] = saved["history"]
    R["settings"] = dict(P=P, ELITE=ELITE, roads_per_generation=G, generations=saved["generations"], test_roads=TEST_ROADS,
                         processes=PROCESSES, evolution_seconds=saved.get("seconds"))
    (out_dir / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")


def main_arms(out_dir, argv, level=2):
    """python3 labs/games-drive/ep03_output_levels/run.py [all | add | score] [generations]"""
    torch.set_num_threads(1)
    mode = argv[0] if argv else "all"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    if mode in ("all", "add"):
        gens = int(argv[1]) if len(argv) > 1 else GENS
        print(f"evolution: {P} brains per generation, the best {ELITE} kept, {G} new roads per generation, {gens} generations, "
              f"{PROCESSES} processes, CPU; fitness and distance of the best brain on its training roads")
        t0, saved = time.time(), {"history": {}, "generations": gens, "level": level, "seconds": {}}
        if mode == "add":
            saved = torch.load(out_dir / "models" / "champions.pt")
            assert saved["generations"] == gens, "added arms must be evolved with the same settings"
        todo = [(a, level, s, gens) for a in ARMS if a not in saved and "episode_2" not in ARMS[a] for s in (0, 1, 2)]
        with Pool(PROCESSES) as pool:
            for arm, seed, br, hist in pool.imap_unordered(evolve_arm, todo):
                saved.setdefault(arm, {})[seed] = br
                saved["history"][f"{arm}, seed {seed}"] = hist
                saved["seconds"][f"{arm}, seed {seed}"] = time.time() - t0
                h = [hist[0], hist[gens // 2 - 1], hist[-1]]
                print(f"evolved level {level}, {arm}, seed {seed}: generation 1 / {gens // 2} / {gens}: score "
                      + " / ".join(f"{f:.3f}" for f, _ in h) + ", distance m " + " / ".join(f"{d:.0f}" for _, d in h)
                      + f"   ({time.time() - t0:.0f} s)", flush=True)
                torch.save(saved, out_dir / "models" / "champions.pt")
        old = torch.load(out_dir.parent / "ep02_curves" / "models" / "champions.pt")
        for a, c in ARMS.items():                                     # arms taken from episode 2's saved champions
            if "episode_2" in c and old["generations"] == gens:
                saved[a] = old[c["episode_2"]]
                saved["history"].update({f"{a}, seed {s}": old["history"][f"{c['episode_2']}, seed {s}"] for s in (0, 1, 2)})
        torch.save(saved, out_dir / "models" / "champions.pt")
    score_arms(level, out_dir)


def main(level, out_dir, argv):
    torch.set_num_threads(1)
    mode = argv[0] if argv else "all"
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    if mode in ("all", "add"):
        gens = int(argv[1]) if len(argv) > 1 else GENS
        print(f"evolution: {P} brains per generation, the best {ELITE} kept, {G} new roads per generation, {gens} generations, "
              f"3 processes, CPU; fitness and distance of the best brain on its training roads")
        t0, saved = time.time(), {"history": {}, "generations": gens, "level": level}
        if mode == "add":
            saved = torch.load(out_dir / "models" / "champions.pt")
            assert saved["generations"] == gens, "added bodies must be evolved with the same settings"
        with Pool(3) as pool:
            for body, seed, br, hist in pool.imap_unordered(evolve, [(b, level, s, gens) for b in BODIES if b not in saved for s in (0, 1, 2)]):
                saved.setdefault(body, {})[seed] = br
                saved["history"][f"{body}, seed {seed}"] = hist
                h = [hist[0], hist[gens // 2 - 1], hist[-1]]
                print(f"evolved level {level}, {body}, seed {seed}: generation 1 / {gens // 2} / {gens}: score "
                      + " / ".join(f"{f:.3f}" for f, _ in h) + ", distance m " + " / ".join(f"{d:.0f}" for _, d in h)
                      + f"   ({time.time() - t0:.0f} s)", flush=True)
        torch.save(saved, out_dir / "models" / "champions.pt")
    score(level, out_dir)


if __name__ == "__main__":
    lvl = int(sys.argv[1])
    main(lvl, HERE / {1: "ep01_hold_the_lane", 2: "ep02_curves"}[lvl], sys.argv[2:])
