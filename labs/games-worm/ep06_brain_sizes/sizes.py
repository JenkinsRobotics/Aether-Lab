"""
GAMES: WORM, EPISODE 6 - BRAIN SIZE AND STRUCTURE, AND A SCORECARD FOR LEARNING WITHIN ONE LIFE

Episode 4's memory world (the predator world plus a one-shot memory in the snake's body), unchanged. What is new:

THE BRAIN HAS A SHAPE. Episode 4's brain was always 19 neurons: 12 inter (read the senses), 6 command (read inter and
each other), 1 motor (reads command). Here the numbers of inter and command neurons are a setting, and so is the
STRUCTURE - which neuron may read which:
    worm      inter read the senses; command read inter and each other; the motor reads command   (episode 4's)
    deep      one more layer: inter read the senses, MIDDLE read inter, command read middle and each other
    dense     every neuron may read every sense and every neuron (itself included)
    modular   the command layer is cut into k separate loops: a command neuron reads the inter neurons and the
              command neurons of its own loop only; the motor reads every command neuron
Neurons are numbered inter, then middle (deep only), then command, then the 1 motor neuron (always the last).
`masks`, `board_of`, `play_real` and `play_batched` all take the shape. `Shape(12, 6)` is episode 4's brain.

THE SCORECARD. Four measures of "learns, remembers and improves within one life", each worked out per life and then
summed up, each with the number of lives it rests on (see `scorecard`):
    1 LEARNS     after its first poison (first food) at move e, how often does the snake step closer to the poison
                 (the food) in moves e+45 .. e+195, against lives of the same brain that had not met it yet
    2 REMEMBERS  the same share 1,000 moves after the first meeting
    3 IMPROVES   meals and hurts per 100 moves in moves 0-400 against 800-1,200 of the same life
    4 ONE-TRIAL  poisons eaten between the first poison and the 5th good meal after it, against the same brain with
                 its memory switched off in the same games

The brains are evolved by the Rust engine (engine/examples/sizes.rs), which is proven turn for turn against lives
that this file's `play_real` recorded with the REAL Universal neuron (engine/tests/record_sizes.py ->
engine/tests/real_sizes.json -> engine/tests/replay_sizes.rs and src/engine/engine.test.ts).
EVERY NUMBER PRINTED is measured by the real Universal neuron (board.py) on 200 games the evolution never saw, with
the count of games where the batched copy of the equation gives the same life.

    python3 "labs/games-worm/ep06_brain_sizes/sizes.py" score <JSON lines from engine/examples/sizes.rs> ...
    python3 "labs/games-worm/ep06_brain_sizes/sizes.py" score          # the saved brains again (--fresh: play every game again)

The world, from episode 4 (labs/games-worm/ep04_snake_memory/memory.py):
ONLY HUNGER KILLS: health starts at 100, drops 0.25 every move, and the snake dies at 0. Everything else hurts, and
no hurt can take health below 5:
    food      fills health up to 90, grows 1.   Always one on the grid.
    bonus     fills health up to 110, grows 2.  Appears every 150 moves and is gone 70 moves later.
    poison    health -30 and the snake cannot move for 10 moves.  Always one on the grid.
    wall or own body   bumping into it costs 5 health and the snake stays where it is.
    PREDATOR  steps one cell toward the snake's head every 3rd move; next to the head it bites: health -20, then it
              rests for 40 moves. It never kills.
The four things are dealt four colours and four tones at random every game, so nothing means anything until the
snake has met it. THE MEMORY: 4 slots, one per tone. When a move gives or takes 10 health or more, the slot of the
tone that was LOUDEST just before is overwritten with (health change / 30), kept to -1 .. +1. It is read back as 3
extra senses (20 in all). "Memory" brains have it switched on; "fixed" brains get the same 20 senses with the three
memory senses always 0. WHAT IS SELECTED: moves lived (ties: mean health). Nothing else.
"""
import json
import sys
import time
from collections import namedtuple
from multiprocessing import Pool
from pathlib import Path

import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "perceptron"))
from board import Board  # noqa: E402

S, E = 64, 20
S_IN = S_REC = 1.5
TAUS = (0.05, 1.0, 4.0, 16.0, 64.0, 256.0)           # neuron time constants, ticks; 0.05 = no leak to speak of
RATES, FADES = (0.25, 0.5, 1.0, 2.0), (0.0, 0.5, 0.8, 0.9)
EVERY, LASTS, FADE = 150, 70, 8.0
HEALTH, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0       # the predator, a bump, and the level no hurt can go below
COLOURS = ["red", "blue", "purple", "yellow"]
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 200, 1500
TEST_GAMES, TEST_MOVES, TEST_SEED, PICK_SEED = 200, 6000, 999_983, 555_557
TALK = {"level": ("steady band", "subtract"), "spikes": ("signed", "subtract"), "spikes, emptied": ("signed", "empty")}
STRONG, FULL = 10.0, 30.0                            # a health change this big is remembered; this big counts as -1 or +1
ON, OFF = ("instant", "memory", "level", 4, "steady"), ("instant", "fixed", "level", 4, "steady")   # the sweep's brain, and its control
STRUCTURES = ("worm", "deep", "dense", "modular")
# the scorecard's windows, in moves
AFTER, WINDOW, CLEAR, LATE, EARLY_END, LATE_START, LATE_END, MEALS = 45, 150, 200, 1000, 400, 800, 1200, 5


class Shape(namedtuple("Shape", "inter command motor structure middle loops", defaults=(1, "worm", 0, 1))):
    """a brain's size and structure. middle: deep only (0 = as many as command neurons); loops: modular only."""
    def __new__(cls, inter, command, motor=1, structure="worm", middle=0, loops=1):
        assert motor == 1 and structure in STRUCTURES and inter > 0 and command > 0
        middle = (middle or command) if structure == "deep" else 0
        loops = max(1, loops) if structure == "modular" else 1
        assert loops <= command
        return super().__new__(cls, inter, command, motor, structure, middle, loops)

    @property
    def h(self):
        return self.inter + self.middle + self.command + self.motor

    @property
    def c0(self):                                    # the first command neuron
        return self.inter + self.middle

    @property
    def motor_at(self):
        return self.h - 1

    @property
    def name(self):
        return f"{self.structure} {self.inter}/{self.command}" + (f", {self.middle} middle" if self.structure == "deep" else "") + \
            (f", {self.loops} loops" if self.structure == "modular" else "")


WORM = Shape(12, 6)                                   # episode 4's 19 neurons


def key(cfg):
    body, learning, talk, ticks, world = cfg
    return f"{learning}, {body}, {talk}, {ticks} ticks"


def masks(shape=WORM):
    """which wires may exist: (h, E) from the senses, (h, h) from the neurons [to, from]."""
    h, i, c0, c1 = shape.h, shape.inter, shape.c0, shape.c0 + shape.command
    if shape.structure == "dense":
        return torch.ones(h, E), torch.ones(h, h)
    mi, mr = torch.zeros(h, E), torch.zeros(h, h)
    mi[:i] = 1                                        # inter neurons read the senses
    mr[shape.motor_at, c0:c1] = 1                     # the motor neuron reads the command neurons
    if shape.structure == "worm":
        mr[c0:c1, :c1] = 1                            # command neurons read inter and each other
    elif shape.structure == "deep":
        mr[i:c0, :i] = 1                              # middle neurons read inter
        mr[c0:c1, i:c1] = 1                           # command neurons read middle and each other
    else:                                             # modular
        mr[c0:c1, :c0] = 1                            # command neurons read inter ...
        loop = torch.arange(shape.command) * shape.loops // shape.command
        mr[c0:c1, c0:c1] = (loop[:, None] == loop[None, :]).float()   # ... and the command neurons of their own loop
    return mi, mr


class Games:
    """memory.py's Games. `log_moves`: keep, for every move of every game, what the scorecard needs."""
    def __init__(self, n, seed, copies=1, memory=False, log_moves=None):
        g = torch.Generator().manual_seed(seed)
        u = n // copies
        rep = lambda t: t.repeat(copies, *([1] * (t.dim() - 1)))
        self.seq = rep(torch.randint(0, S * S, (u, 700), generator=g))
        self.bseq = rep(torch.randint(0, S * S, (u, 200), generator=g))
        self.dir = rep(torch.randint(0, 4, (u,), generator=g))
        self.colour = rep(torch.rand(u, 4, generator=g).argsort(1))   # colour[game, thing]: 0 red, 1 blue, 2 purple, 3 yellow
        self.hunter = rep(torch.randint(0, S * S, (u,), generator=g))  # the predator's cell
        self.n, self.ar = n, torch.arange(n)
        self.stamp = torch.full((n, S * S), -10 ** 9)                 # the snake's own move count when it entered a cell
        self.r, self.c = torch.full((n,), S // 2), torch.full((n,), S // 2)
        self.stamp[:, (S // 2) * S + S // 2] = 0
        z = lambda *s: torch.zeros(n, *s, dtype=torch.long)
        self.t, self.own, self.length, self.ptr, self.stuck = 0, z(), z() + 3, z(), z()
        self.count, self.life = z(3), z()
        self.mem_on, self.memory, self.loudest = memory, torch.zeros(n, 4, dtype=torch.float64), z()   # one remembered value per tone
        self.rest, self.hurt, self.lived = z(), z(3, 2), z(3)         # [first 500 moves, 500-1,500, later] x [bites, bumps]; moves alive in each
        self.health = torch.full((n,), HEALTH, dtype=torch.float64)
        self.felt, self.health_sum = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        self.alive, self.taken = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        self.food = self._place(self.alive, z())
        self.poison = self._place(self.alive, z())
        # per move x game: was the snake alive before the move; did the move bring it closer (Manhattan) to the food /
        # to the poison; did it eat food / the bonus / poison; was it bitten
        self.log = None if log_moves is None else {k: torch.zeros(log_moves, n, dtype=torch.bool)
                                                   for k in ("alive", "to food", "to poison", "food", "bonus", "poison", "bite")}

    def _place(self, need, old):
        for _ in range(8):            # ponytail: food and poison may land on each other's cell (1 in 4,096); not handled
            cand = self.seq[self.ar, self.ptr % 700]
            self.ptr += need
            old = torch.where(need, cand, old)
            need = need & (self.stamp[self.ar, cand] > self.own - self.length)
        return old

    def items(self):
        """-> cells (n, 4) and which are on the grid now (n, 4), for food / bonus / poison / predator."""
        there, yes = (LASTS - self.t % EVERY > 0) & ~self.taken, self.alive | True
        cells = torch.stack([self.food, self.bseq[self.ar, (self.t // EVERY) % 200], self.poison, self.hunter], 1)
        return cells, torch.stack([yes, there, yes, yes], 1)

    def _ray(self, rel, items=None):
        """look along a line from the head -> (distance to the first thing, is it body, which item (n, 3) or None)."""
        d = (self.dir + rel) % 4
        k = torch.arange(1, S + 1)
        r, c = self.r[:, None] + k * DR[d][:, None], self.c[:, None] + k * DC[d][:, None]
        out = (r < 0) | (r >= S) | (c < 0) | (c >= S)
        idx = r.clamp(0, S - 1) * S + c.clamp(0, S - 1)
        body = (self.stamp.gather(1, idx) > (self.own + 1 - self.length)[:, None]) & ~out
        hit, item = out | body, None
        if items is not None:
            item = (idx[:, :, None] == items[0][:, None]) & items[1][:, None] & ~out[:, :, None]
            hit = hit | item.any(2)
        first = hit.float().argmax(1)                                 # the wall is always in the line somewhere
        return first + 1, body[self.ar, first], item[self.ar, first] if items is not None else None

    def senses(self):
        cells, there = self.items()
        dist, body, item = self._ray(0, (cells, there))               # the eye
        col, seen = self.colour.gather(1, item.float().argmax(1, keepdim=True))[:, 0], item.any(1)   # two things on one cell: the first one's colour
        eye = torch.stack([seen & (col != 1), (body & ~seen) | (seen & (col == 3)), seen & ((col == 1) | (col == 2)), ~seen & ~body], 1) / (1 + dist[:, None] / FADE)
        fr, fc = (cells // S - self.r[:, None]).double(), (cells % S - self.c[:, None]).double()      # the ears
        d2 = (self.dir[:, None] + 1) % 4
        far = (fr ** 2 + fc ** 2).sqrt()
        side = (fr * DR[d2] + fc * DC[d2]) / far.clamp(min=1e-9)      # -1 fully to the left ... +1 fully to the right
        loud = there / (1 + far / FADE)
        ears = torch.zeros(self.n, 2, 4, dtype=torch.float64)         # [left, right] x [low, middle, high, top tone]
        ears[:, 0].scatter_add_(1, self.colour, loud * (1 - 0.6 * side) / 1.6)
        ears[:, 1].scatter_add_(1, self.colour, loud * (1 + 0.6 * side) / 1.6)
        whisk = torch.stack([1 / self._ray(-1)[0], 1 / self._ray(1)[0]], 1)
        inside = torch.stack([self.health / 100, self.felt.clamp(min=0) / 50, (-self.felt).clamp(min=0) / 50], 1)
        self.loudest = ears.sum(1).argmax(1)                          # the tone heard most strongly on this move
        heard = (ears * self.memory[:, None]).sum(2)                  # (n, 2): remembered value of what is on the left / right
        ahead = seen * self.memory.gather(1, col[:, None])[:, 0] / (1 + dist / FADE)
        recall = torch.stack([heard[:, 0], heard[:, 1], ahead], 1)
        return torch.cat([eye, ears.flatten(1), whisk, inside, recall], 1).double()

    def step(self, turn):
        lg = self.log if self.log is not None and self.t < len(self.log["alive"]) else None
        if lg is not None:
            far = lambda cell: (cell // S - self.r).abs() + (cell % S - self.c).abs()     # from the head as it is when asked
            was, food, poison = self.alive.clone(), self.food, self.poison
            food_far, poison_far = far(food), far(poison)
        mover = self.alive & (self.stuck == 0)
        self.dir = torch.where(mover, (self.dir + turn) % 4, self.dir)
        d = self.dir
        r, c = self.r + DR[d], self.c + DC[d]
        out = (r < 0) | (r >= S) | (c < 0) | (c >= S)
        idx = r.clamp(0, S - 1) * S + c.clamp(0, S - 1)
        crash = out | (self.stamp[self.ar, idx] > self.own + 1 - self.length)
        go = mover & ~crash
        self.t += 1
        if self.t % EVERY == 0:
            self.taken[:] = False
        self.own += go
        self.r, self.c = torch.where(go, r, self.r), torch.where(go, c, self.c)
        self.stamp[self.ar[go], idx[go]] = self.own[go]
        cells, there = self.items()
        e = go[:, None] & there[:, :3] & (cells[:, :3] == idx[:, None])    # (n, 3): ate food / bonus / poison
        self.count += e
        old = self.health
        h = torch.where(e[:, 0], old.clamp(min=FOOD_TO), old)
        h = torch.where(e[:, 1], h.clamp(min=BONUS_TO), h)
        hurt = lambda h, amount, who: torch.where(who, torch.minimum(h, (h - amount).clamp(min=FLOOR)), h)   # never below FLOOR
        bump = mover & crash
        h = hurt(hurt(h, POISON, e[:, 2]), BUMP, bump)
        hr, hc = self.hunter // S, self.hunter % S                    # the predator: one cell toward the head, every 3rd move
        dr, dc = self.r - hr, self.c - hc
        hunt = self.alive & (self.rest == 0) & (self.t % HUNT_EVERY == 0)
        rows = dr.abs() >= dc.abs()
        hr, hc = hr + (hunt & rows) * dr.sign(), hc + (hunt & ~rows) * dc.sign()
        self.hunter = hr * S + hc
        bite = self.alive & (self.rest == 0) & ((self.r - hr).abs() + (self.c - hc).abs() <= 1)
        h = hurt(h, BITE, bite)
        self.rest = torch.where(bite, REST, (self.rest - 1).clamp(min=0))
        when = 0 if self.t <= 500 else 1 if self.t <= 1500 else 2
        self.hurt[:, when, 0] += bite
        self.hurt[:, when, 1] += bump
        self.lived[:, when] += self.alive
        if lg is not None:
            m = self.t - 1
            lg["alive"][m], lg["to food"][m], lg["to poison"][m] = was, far(food) < food_far, far(poison) < poison_far
            lg["food"][m], lg["bonus"][m], lg["poison"][m], lg["bite"][m] = e[:, 0], e[:, 1], e[:, 2], bite
        self.felt = h - old                                           # what this move gave or took; sensed on the next move
        if self.mem_on:                                               # one experience overwrites that tone's slot
            strong = self.felt.abs() >= STRONG
            self.memory[self.ar[strong], self.loudest[strong]] = (self.felt[strong] / FULL).clamp(-1, 1)
        self.health = h - DECAY
        self.stuck = torch.where(e[:, 2], STUCK, (self.stuck - 1).clamp(min=0))
        self.length += e[:, 0].long() + 2 * e[:, 1].long()
        self.taken |= e[:, 1]
        self.food, self.poison = self._place(e[:, 0], self.food), self._place(e[:, 2], self.poison)
        self.alive = self.alive & (self.health > 0)                   # only hunger kills
        self.life += self.alive
        self.health_sum += self.health * self.alive


def hand_rule(gm):
    """the reference player, TOLD what each item is: go to the bonus when there is one, else to the food."""
    cells, there = gm.items()
    tgt = torch.where(there[:, 1], cells[:, 1], cells[:, 0])
    fr, fc = tgt // S - gm.r, tgt % S - gm.c
    d2 = (gm.dir + 1) % 4
    fwd, rgt = fr * DR[gm.dir] + fc * DC[gm.dir], fr * DR[d2] + fc * DC[d2]
    dl, da, dr = gm._ray(-1)[0] == 1, gm._ray(0)[0] == 1, gm._ray(1)[0] == 1
    fa, fb, fl, fr_ = fwd > 0, fwd < 0, rgt < 0, rgt > 0
    turn = torch.where(~dr, 1, -1)
    turn = torch.where(~da, 0, turn)
    turn = torch.where(fb & ~fl & ~fr_ & ~dr, 1, turn)
    turn = torch.where(fl & ~dl, -1, turn)
    turn = torch.where(fr_ & ~dr, 1, turn)
    return torch.where(fa & ~da, 0, turn)


# ------------------------------------------------------------------------------- learning during life (both paths)
class Plastic:
    """the plastic synapses of n brains x g games each. base, mask: (n, 1, inter, E); rate, fade: (n, 1, 1, 1)."""
    def __init__(self, pop, games, shape=WORM):
        n, inter = pop["thr"].shape[0], shape.inter
        self.base = pop["win"][:, None, :inter].double()
        self.mask = pop["plastic"][:, None].double()
        self.rate = torch.tensor(RATES, dtype=torch.float64)[pop["rate"]].view(n, 1, 1, 1) * (pop["rate"] >= 0).view(n, 1, 1, 1)
        self.fade = torch.tensor(FADES, dtype=torch.float64)[pop["fade"]].view(n, 1, 1, 1)
        self.on = bool((pop["rate"] >= 0).any())
        self.acc = torch.zeros(n, games, inter, E, dtype=torch.float64)
        self.trace = torch.zeros_like(self.acc)

    def weights(self):                                                # (n, g, inter, E), each -1 / 0 / +1
        return (self.base + self.acc).round().clamp(-1, 1) if self.on else self.base

    def learn(self, x, z, felt):
        """x (n, g, E) senses, z (n, g, inter) inter outputs this move, felt (n, g) health the last meal gave or took."""
        if self.on:
            self.acc = (self.acc + self.rate * (felt / 50)[..., None, None] * self.trace * self.mask).clamp(-2, 2)
            self.trace = self.fade * self.trace + z[..., :, None] * x[..., None, :]


def play_batched(pop, games_each, seed, max_moves, cfg, shape=WORM):
    _, _, talk, ticks, world = cfg
    spikes, empty = TALK[talk][0] == "signed", TALK[talk][1] == "empty"
    n, h, inter, motor = pop["thr"].shape[0], shape.h, shape.inter, shape.motor_at
    gm = Games(n * games_each, seed, copies=n, memory=cfg[1] == "memory")
    pl = Plastic(pop, games_each, shape)
    leak = torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[pop["tau"]][:, None]
    thr, bias = pop["thr"][:, None], pop["bias"][:, None]
    wr = pop["wrec"].double() * S_REC
    rest = pop["win"][:, inter:].double()                             # senses read by neurons that are not inter (dense only)
    v = torch.zeros(n, games_each, h, dtype=torch.float64)
    z = torch.zeros_like(v)
    drive = torch.zeros_like(v)
    for _ in range(max_moves):
        x = gm.senses().view(n, games_each, E)
        drive[..., :inter] = S_IN * torch.einsum("pghe,pge->pgh", pl.weights().expand(n, games_each, inter, E), x)
        if shape.structure == "dense":
            drive[..., inter:] = S_IN * torch.einsum("phe,pge->pgh", rest, x)
        motor_sum = 0
        for _ in range(ticks):
            v = leak * v + (1 - leak) * (drive + torch.einsum("phk,pgk->pgh", wr, z) + bias)
            z = (v > thr).double() - (v < -thr).double()
            if spikes:
                v = v * (1 - z.abs()) if empty else v - z * thr
            motor_sum = motor_sum + z[..., motor]
        pl.learn(x, z[..., :inter], gm.felt.view(n, games_each))
        gm.step(motor_sum.sign().long().view(-1))
        if not gm.alive.any():
            break
    return gm.life.view(n, games_each).double(), gm.health_sum.view(n, games_each)


def evolve(job):
    """memory.py's evolution on the batched copy, for a brain of any shape. (The sweep's brains were evolved by the
    Rust engine instead - engine/examples/sizes.rs - which is many times faster; this is the specification.)"""
    cfg, shape, seed, gens = job
    torch.set_num_threads(1)
    capacitor, plastic = cfg[0] == "capacitor", cfg[1] == "plastic"
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks(shape)
    h, inter = shape.h, shape.inter
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    pop = dict(win=rt(P, h, E) * mi.long(), wrec=rt(P, h, h) * mr.long(), thr=torch.ones(P, h, dtype=torch.float64),
               bias=torch.zeros(P, h, dtype=torch.float64),
               tau=ri(len(TAUS), P, h) if capacitor else torch.zeros(P, h, dtype=torch.long),
               plastic=ri(2, P, inter, E) if plastic else torch.zeros(P, inter, E, dtype=torch.long),
               rate=ri(len(RATES), P) if plastic else torch.full((P,), -1), fade=ri(len(FADES), P))
    hist = []
    for gen in range(gens):
        life, hsum = play_batched(pop, G, 1000 * seed + gen, TRAIN_MOVES, cfg, shape)
        order = (life.mean(1) + 0.1 * hsum.mean(1) / 100).argsort(descending=True)     # moves lived; ties by health
        hist.append(float(life.mean(1)[order[0]]))
        if gen == gens - 1:
            break
        el = {k: t[order[:ELITE]] for k, t in pop.items()}
        a, b = (ri(ELITE, P - ELITE) for _ in range(2))
        kid = {k: torch.where(torch.rand(t[a].shape, generator=g) < 0.5, t[a], t[b]) for k, t in el.items()}
        ch = lambda t, p: torch.rand(t.shape, generator=g) < p
        kid["win"] = torch.where(ch(kid["win"], 0.03), rt(*kid["win"].shape), kid["win"]) * mi.long()
        kid["wrec"] = torch.where(ch(kid["wrec"], 0.03), rt(*kid["wrec"].shape), kid["wrec"]) * mr.long()
        kid["thr"] = (kid["thr"] * torch.exp(0.15 * torch.randn(kid["thr"].shape, generator=g, dtype=torch.float64)
                                             * ch(kid["thr"], 0.2))).clamp(0.05, 20)
        kid["bias"] = kid["bias"] + 0.15 * torch.randn(kid["bias"].shape, generator=g, dtype=torch.float64) * ch(kid["bias"], 0.2)
        if capacitor:
            kid["tau"] = torch.where(ch(kid["tau"], 0.03), ri(len(TAUS), *kid["tau"].shape), kid["tau"])
        if plastic:
            kid["plastic"] = torch.where(ch(kid["plastic"], 0.03), 1 - kid["plastic"], kid["plastic"])
            kid["rate"] = torch.where(ch(kid["rate"], 0.05), ri(len(RATES), *kid["rate"].shape), kid["rate"])
        kid["fade"] = torch.where(ch(kid["fade"], 0.05), ri(len(FADES), *kid["fade"].shape), kid["fade"])
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}
    i = int(play_batched(best, 64, PICK_SEED, 3000, cfg, shape)[0].mean(1).argmax())
    return cfg, shape, seed, {k: t[i] for k, t in best.items()}, hist


# ------------------------------------------------------------------------------- the real neuron, for every number
def board_of(br, cfg, shape=WORM):
    out, reset = TALK[cfg[2]]
    h, inter = shape.h, shape.inter
    neurons = {}
    for i in range(h):
        w = {f"s{e}": int(br["win"][i, e]) for e in range(E) if br["win"][i, e] != 0}
        w.update({f"n{k}": int(br["wrec"][i, k]) for k in range(h) if br["wrec"][i, k] != 0})
        if i < inter:
            w[f"p{i}"] = 1                                            # what this neuron's plastic synapses add or remove
        neurons[f"n{i}"] = dict(w=w, thr=float(br["thr"][i]), bias=float(br["bias"][i]), tau=TAUS[int(br["tau"][i])])
    return Board([f"s{e}" for e in range(E)] + [f"p{i}" for i in range(inter)], neurons, out=out, s_in=S_IN, s_rec=S_REC, reset=reset)


def real_turn(bd, pl, x, cfg, shape):
    """one move of the real neuron on senses x (games, E) -> (the turn, the inter neurons' outputs after the last tick)."""
    games, inter = x.shape[0], shape.inter
    extra = torch.einsum("ghe,ge->gh", (pl.weights() - pl.base)[0].expand(games, inter, E), x)
    feed = {f"s{e}": x[:, e] for e in range(E)} | {f"p{i}": extra[:, i] for i in range(inter)}
    motor = 0
    for _ in range(cfg[3]):
        z = bd.tick(feed)
        motor = motor + z[f"n{shape.motor_at}"]
    return motor.sign().long(), torch.stack([z[f"n{i}"] for i in range(inter)], 1)


def play_real(br, cfg, shape=WORM, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, log=False):
    """`games` games by the real Universal neuron (br None: steered by the hand rule). log: keep every move for the scorecard."""
    gm = Games(games, seed, memory=bool(cfg) and cfg[1] == "memory", log_moves=max_moves if log else None)
    if br is None:
        for _ in range(max_moves):
            gm.senses()                                               # the hand rule does not use them; the memory needs the loudest tone
            gm.step(hand_rule(gm))
            if not gm.alive.any():
                break
        return gm
    bd = board_of(br, cfg, shape).start(games)
    pl = Plastic({k: t[None] for k, t in br.items()}, games, shape)
    for _ in range(max_moves):
        x = gm.senses()
        turn, zi = real_turn(bd, pl, x, cfg, shape)
        pl.learn(x[None], zi[None], gm.felt[None])
        gm.step(turn)
        if not gm.alive.any():
            break
    gm.changed = float(((pl.weights() != pl.base) & (pl.mask > 0)).sum((2, 3)).double().mean()) if pl.on else 0.0
    return gm


def stats(gm):
    f = lambda t: float(t.double().mean())
    per = (1000 * gm.hurt.sum(0).double() / gm.lived.sum(0).double().clamp(min=1)[:, None]).tolist()      # per 1,000 moves alive
    return dict(life=f(gm.life), health=float((gm.health_sum / gm.life.clamp(min=1)).mean()), food=f(gm.count[:, 0]),
                bonus=f(gm.count[:, 1]), poison=f(gm.count[:, 2]), bites=f(gm.hurt[:, :, 0].sum(1)), bumps=f(gm.hurt[:, :, 1].sum(1)),
                still_alive=int(gm.alive.sum()), bites_per_1000=[r[0] for r in per], bumps_per_1000=[r[1] for r in per],
                remembered=[float(gm.memory.gather(1, gm.colour[:, i:i + 1]).mean()) for i in range(4)])


# ------------------------------------------------------------------------------------------------- the scorecard
def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def scorecard(gm):
    """The four measures, from a game log (`play_real(..., log=True)`). Each is worked out per life, then summed up;
    every summary carries the number of lives it rests on.

    "closing in": a move that leaves the head nearer (Manhattan) to where the food (the poison) was before the move.
    A life "covers" moves a .. b when the snake was alive before each of them.
    """
    lg = {k: v[:gm.t] for k, v in gm.log.items()}
    moves, n = lg["alive"].shape
    played = lg["alive"].long().sum(0)                                # moves each life was played
    up_to = lambda k: torch.cat([torch.zeros(1, n, dtype=torch.long), lg[k].long().cumsum(0)])   # up_to(k)[m] = how many before move m
    first = lambda k: torch.where(lg[k].any(0), lg[k].float().argmax(0), -1)                     # the move of the first one, or -1
    span = lambda cum, a, b: cum[min(b, moves)] - cum[min(a, moves)]  # how many in moves a .. b - 1, per life
    out = {}

    # 1 LEARNS and 2 REMEMBERS
    for thing in ("poison", "food"):
        close, met = up_to("to " + thing), first(thing)
        better = (lambda own, other: own < other) if thing == "poison" else (lambda own, other: own > other)

        def window(i, start):
            """life i's share of closing-in moves in the WINDOW moves from `start` after its first meeting, and the
            same share, over the same moves, of every other life that had not met the thing by then and would not
            for CLEAR more moves (or never did)."""
            a = int(met[i]) + start
            b = a + WINDOW
            if played[i] < b:
                return None
            share = span(close, a, b).double() / WINDOW
            naive = (played >= b) & ((met < 0) | (met >= b + CLEAR))
            naive[i] = False
            return float(share[i]), (float(share[naive].mean()) if naive.any() else float("nan")), int(naive.sum())

        early = {i: window(i, AFTER) for i in range(n) if met[i] >= 0}
        early = {i: w for i, w in early.items() if w}
        both = [w for w in early.values() if w[2]]                    # the lives that have not-yet-met lives to compare with
        out["learns " + thing] = dict(
            met=int((met >= 0).sum()), lives=len(early), share=mean([w[0] for w in early.values()]),
            compared=len(both), share_compared=mean([w[0] for w in both]), not_yet=mean([w[1] for w in both]),
            difference=mean([w[0] - w[1] for w in both]), learner_lives=sum(better(w[0], w[1]) for w in both),
            not_yet_windows=sum(w[2] for w in both))
        late = {i: window(i, LATE) for i in early}
        late = {i: w for i, w in late.items() if w}
        both = [w for w in late.values() if w[2]]
        out["remembers " + thing] = dict(
            lives=len(late), late=mean([w[0] for w in late.values()]), early_same_lives=mean([early[i][0] for i in late]),
            kept_lives=sum(better(w[0], out["learns " + thing]["not_yet"]) for w in late.values()),
            compared=len(both), late_compared=mean([w[0] for w in both]), not_yet=mean([w[1] for w in both]))

    # 3 IMPROVES: the same life, early against late
    long = (played >= LATE_END).nonzero()[:, 0].tolist()
    meals, hurts = up_to("food") + up_to("bonus"), up_to("poison") + up_to("bite")
    rate = lambda cum, a, b: (span(cum, a, b).double() * 100 / (b - a))[long].tolist()            # per 100 moves
    m0, m1, h0, h1 = rate(meals, 0, EARLY_END), rate(meals, LATE_START, LATE_END), rate(hurts, 0, EARLY_END), rate(hurts, LATE_START, LATE_END)
    out["improves"] = dict(lives=len(long), meals_early=mean(m0), meals_late=mean(m1), hurts_early=mean(h0), hurts_late=mean(h1),
                           meals_better=sum(b > a for a, b in zip(m0, m1)), meals_same=sum(b == a for a, b in zip(m0, m1)),
                           hurts_better=sum(b < a for a, b in zip(h0, h1)), hurts_same=sum(b == a for a, b in zip(h0, h1)))

    # 4 ONE-TRIAL: poisons eaten after the first one, up to the MEALS-th good meal after it
    good, bad, met, more = meals, up_to("poison"), first("poison"), []
    for i in range(n):
        if met[i] < 0:
            continue
        e = int(met[i]) + 1                                           # count from the move after the first poison
        reached = (good[e:, i] - good[e, i] >= MEALS).nonzero()
        if len(reached):
            more.append(int(bad[e + int(reached[0]), i] - bad[e, i]))
    out["one trial"] = dict(met=int((met >= 0).sum()), lives=len(more), more_poisons=mean(more), none=sum(m == 0 for m in more))
    return out


# ------------------------------------------------------------------------------------------- scoring the sweep
def tensors(b, shape):
    return dict(win=torch.tensor(b["win"]).view(shape.h, E), wrec=torch.tensor(b["wrec"]).view(shape.h, shape.h),
                thr=torch.tensor(b["thr"], dtype=torch.float64), bias=torch.tensor(b["bias"], dtype=torch.float64),
                tau=torch.tensor(b["tau"]), plastic=torch.tensor(b["plastic"]).view(shape.inter, E),
                rate=torch.tensor(b["rate"]), fade=torch.tensor(b["fade"]))


def shape_of(b):
    return Shape(b["inter"], b["command"], b["motor"], b["structure"], b["middle"], b["loops"])


def outside(br, shape):
    """how many of a brain's wires its structure does not allow (must be 0)."""
    mi, mr = masks(shape)
    return int(((br["win"] != 0) & (mi == 0)).sum() + ((br["wrec"] != 0) & (mr == 0)).sum())


def score_one(job):
    """one champion: the real neuron with the memory on (logged), the same brain with the memory off (logged), and
    the batched copy with the memory on."""
    name, which, seed, br, shape = job
    torch.set_num_threads(1)
    t0 = time.time()
    assert outside(br, shape) == 0, f"{name}: a wire outside the structure"
    on = play_real(br, ON, shape, log=True)
    off = play_real(br, OFF, shape, log=True)
    fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES, ON, shape)[0][0]
    st = stats(on)
    st.update(same=int((fast == on.life).sum()), card=scorecard(on), off=dict(stats(off), card=scorecard(off)),
              wires_used=int((br["win"] != 0).sum() + (br["wrec"] != 0).sum()), seconds=time.time() - t0)
    print(f"  scored {name}, {which}, seed {seed}: lived {st['life']:.0f} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    return name, which, seed, st


def num(v, width, digits=0, pct=False):
    if v != v:
        return "-".rjust(width)
    return (f"{100 * v:.{digits}f}%" if pct else f"{v:.{digits}f}").rjust(width)


def tail_slope(hist):
    """mean of the last 100 generations' best, and that minus the mean of the 100 before."""
    if len(hist) < 200:
        return float("nan"), float("nan")
    last, before = sum(hist[-100:]) / 100, sum(hist[-200:-100]) / 100
    return last, last - before


def tables(R, saved):
    """print every table from the results R[name][which][seed] (which: "generations" or "moves")."""
    names = [n for n in saved["order"] if n in R]
    whichs = ("generations", "moves")
    rows = [(n, w, s) for n in names for w in whichs for s in sorted(R[n].get(w, {}))]
    label = lambda n, w, s: f"  {n:26s} {'same generations' if w == 'generations' else 'same game moves':16s} {s:4d}"
    head = f"  {'brain (inter/command)':26s} {'pass':16s} {'seed':>4s}"
    twin = lambda n, w, s: w == "moves" and saved["runs"][n][s]["moves"]["generations"] == saved["runs"][n][s]["generations"]["generations"]

    print("\nWHAT WAS RUN - evolved by the Rust engine in the memory world: memory on, no-leak neurons, synapses fixed; 128 snakes, 16 kept, 8 games of at most 1,500 moves")
    print("  'same generations': every brain evolved for the same number of generations. 'same game moves': every brain evolved until its run had simulated")
    print("  as many game moves as the 12/6 worm brain's run of the same seed (so a brain that lives longer per game gets fewer generations, one that dies sooner gets more).")
    print(f"{head} {'neurons':>8s} {'wires allowed':>14s} {'wires used':>11s} {'generations':>12s} {'game moves, millions':>21s}   "
          f"{'training: best snake, mean of the last 100 generations':>55s} {'change from the 100 before':>27s}")
    for n, w, s in rows:
        run, st = saved["runs"][n][s][w], R[n][w][s]
        last, slope = tail_slope(saved["history"][f"{n}, seed {s}"]["best"][:run["generations"]])
        print(f"{label(n, w, s)} {run['neurons']:8d} {run['wires']:14d} {st['wires_used']:11d} {run['generations']:12d} {run['moves_total'] / 1e6:21.0f}   "
              f"{num(last, 55)} {num(slope, 27) if slope != slope else f'{slope:+27.0f}'}" + ("   (the same brain as the row above)" if twin(n, w, s) else ""))

    print("\nTRAINING CURVES - the best snake's mean moves lived in its 8 training games (of at most 1,500), mean over 100 generations; and the whole population's mean")
    print("  A curve that is still climbing at the end of a run was not finished: its brain is under-searched, not shown to be worse.")
    spans = [(0, 100), (200, 300), (400, 500), (600, 700), (800, 900), (900, 1000)]
    print(f"  {'brain (inter/command)':26s} {'seed':>4s} " + " ".join(f"{f'{a + 1}-{b}':>9s}" for a, b in spans) + f" {'the last 100 of the longer run':>31s} {'generations':>12s}   "
          f"{'population: 1-100':>18s} {'901-1000':>9s} {'the last 100':>13s}")
    for n in names:
        for s in sorted(R[n].get("generations", {})):
            h = saved["history"][f"{n}, seed {s}"]
            avg = lambda v, a, b: num(sum(v[a:b]) / (b - a), 9) if len(v) >= b else "-".rjust(9)
            print(f"  {n:26s} {s:4d} " + " ".join(avg(h["best"], a, b) for a, b in spans) + f" {num(sum(h['best'][-100:]) / 100, 31)} {len(h['best']):12d}   "
                  f"{avg(h['average'], 0, 100):>18s} {avg(h['average'], 900, 1000)} {num(sum(h['average'][-100:]) / 100, 13)}")

    print(f"\nTHE USUAL - per game, mean of {TEST_GAMES} games the evolution never saw (at most {TEST_MOVES} moves), real Universal neurons")
    print(f"{head} {'moves lived':>12s} {'health':>7s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>7s}   "
          f"{'remembered at the end: food / bonus / poison / predator':>56s}   {'batched copy agrees':>20s}   {'memory OFF: moves lived':>24s} {'food':>6s} {'poison':>7s} {'bites':>6s}")
    for n, w, s in rows:
        st = R[n][w][s]
        o = st["off"]
        print(f"{label(n, w, s)} {st['life']:12.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f} {st['bites']:6.1f} {st['bumps']:7.1f}   "
              f"{' / '.join(f'{v:+.2f}' for v in st['remembered']):>56s}   {f'''{st['same']} of {TEST_GAMES}''':>20s}   {o['life']:24.0f} {o['food']:6.1f} {o['poison']:7.2f} {o['bites']:6.1f}")

    for thing, want in (("poison", "LESS"), ("food", "MORE")):
        print(f"\n1 LEARNS, {thing.upper()} - share of moves that step closer to the {thing}, in moves {AFTER} to {AFTER + WINDOW} after the snake's FIRST {thing} "
              f"(lives that last that long), against lives of the same brain\n  that over the same moves had not met the {thing} and would not for {CLEAR} more moves. A learner steps closer {want} often than its not-yet-met self.")
        print(f"{head} {'lives that met it':>18s} {'lives measured':>15s} {'their share':>12s} | {'lives with a not-yet-met match':>31s} {'after':>7s} {'not yet met':>12s} {'difference':>11s} "
              f"{'lives on the learner side':>26s} | {'memory OFF: lives':>18s} {'after':>7s} {'not yet met':>12s} {'difference':>11s}")
        for n, w, s in rows:
            c, o = R[n][w][s]["card"]["learns " + thing], R[n][w][s]["off"]["card"]["learns " + thing]
            print(f"{label(n, w, s)} {c['met']:18d} {c['lives']:15d} {num(c['share'], 12, 1, True)} | {c['compared']:31d} {num(c['share_compared'], 7, 1, True)} {num(c['not_yet'], 12, 1, True)} "
                  f"{num(100 * c['difference'], 11, 1)} {f'''{c['learner_lives']} of {c['compared']}''':>26s} | {o['compared']:18d} {num(o['share_compared'], 7, 1, True)} {num(o['not_yet'], 12, 1, True)} {num(100 * o['difference'], 11, 1)}")
        print(f"\n2 REMEMBERS, {thing.upper()} - the same share in the {WINDOW} moves that start {LATE} moves after the first {thing}, for the lives that last that long. "
              f"'still on the learner side': lives whose late share is still\n  {'below' if thing == 'poison' else 'above'} the brain's not-yet-met share of table 1. (Lives that have still not met the {thing} that late are rare: the last columns say how many matches there were.)")
        print(f"{head} {'lives measured':>15s} {'late share':>11s} {'the same lives, early':>22s} {'not yet met (table 1)':>22s} {'still on the learner side':>26s} | "
              f"{'lives with a late not-yet-met match':>36s} {'late':>7s} {'not yet met':>12s} | {'memory OFF: lives':>18s} {'late':>7s} {'early':>7s}")
        for n, w, s in rows:
            c, o, l = R[n][w][s]["card"]["remembers " + thing], R[n][w][s]["off"]["card"]["remembers " + thing], R[n][w][s]["card"]["learns " + thing]
            print(f"{label(n, w, s)} {c['lives']:15d} {num(c['late'], 11, 1, True)} {num(c['early_same_lives'], 22, 1, True)} {num(l['not_yet'], 22, 1, True)} {f'''{c['kept_lives']} of {c['lives']}''':>26s} | "
                  f"{c['compared']:36d} {num(c['late_compared'], 7, 1, True)} {num(c['not_yet'], 12, 1, True)} | {o['lives']:18d} {num(o['late'], 7, 1, True)} {num(o['early_same_lives'], 7, 1, True)}")

    print(f"\n3 IMPROVES - lives of at least {LATE_END} moves: meals (food + bonus) and hurts (poison + bites) per 100 moves, in moves 0-{EARLY_END} against moves {LATE_START}-{LATE_END} of the same life")
    print(f"{head} {'lives':>6s} {'meals early':>12s} {'late':>6s} {'lives with more meals late':>27s} {'hurts early':>12s} {'late':>6s} {'lives with fewer hurts late':>28s} | "
          f"{'memory OFF: lives':>18s} {'meals early':>12s} {'late':>6s} {'more late':>10s} {'hurts early':>12s} {'late':>6s} {'fewer late':>11s}")
    for n, w, s in rows:
        c, o = R[n][w][s]["card"]["improves"], R[n][w][s]["off"]["card"]["improves"]
        of = lambda k, d: f"{d[k]} of {d['lives']}"
        print(f"{label(n, w, s)} {c['lives']:6d} {num(c['meals_early'], 12, 2)} {num(c['meals_late'], 6, 2)} {of('meals_better', c):>27s} {num(c['hurts_early'], 12, 2)} {num(c['hurts_late'], 6, 2)} {of('hurts_better', c):>28s} | "
              f"{o['lives']:18d} {num(o['meals_early'], 12, 2)} {num(o['meals_late'], 6, 2)} {of('meals_better', o):>10s} {num(o['hurts_early'], 12, 2)} {num(o['hurts_late'], 6, 2)} {of('hurts_better', o):>11s}")

    print(f"\n4 ONE-TRIAL - after its first poison, how many MORE poisons the snake eats before its next {MEALS} good meals (lives that get that far; lower is better), "
          f"against the same brain with its memory switched off, in the same games")
    print(f"{head} {'lives that met poison':>22s} {'lives measured':>15s} {'more poisons':>13s} {'lives with none':>16s} | {'memory OFF: met poison':>23s} {'lives measured':>15s} {'more poisons':>13s} {'lives with none':>16s}")
    for n, w, s in rows:
        c, o = R[n][w][s]["card"]["one trial"], R[n][w][s]["off"]["card"]["one trial"]
        print(f"{label(n, w, s)} {c['met']:22d} {c['lives']:15d} {num(c['more_poisons'], 13, 2)} {f'''{c['none']} of {c['lives']}''':>16s} | "
              f"{o['met']:23d} {o['lives']:15d} {num(o['more_poisons'], 13, 2)} {f'''{o['none']} of {o['lives']}''':>16s}")

    print("\nWORKED OUT FROM THE TABLES ABOVE - per brain and seed ('-' where a side has no life to measure). Points are percentage points.")
    print(f"{head} {'learns poison: memory on minus off':>35s} {'learns food: on minus off':>26s} {'remembers food: late minus early':>33s} {'hurts, late against early':>26s} "
          f"{'lives with fewer hurts late':>28s} {'lives with more meals late':>27s} {'one-trial: lives with no more poison':>37s}")
    part = lambda a, b: num(a / b if b else float("nan"), 6, 0, True)
    for n, w, s in rows:
        c, o = R[n][w][s]["card"], R[n][w][s]["off"]["card"]
        i, t = c["improves"], c["one trial"]
        print(f"{label(n, w, s)} {num(100 * (c['learns poison']['difference'] - o['learns poison']['difference']), 35, 1)} "
              f"{num(100 * (c['learns food']['difference'] - o['learns food']['difference']), 26, 1)} "
              f"{num(100 * (c['remembers food']['late'] - c['remembers food']['early_same_lives']), 33, 1)} "
              f"{num(i['hurts_late'] / i['hurts_early'] - 1 if i['hurts_early'] == i['hurts_early'] and i['hurts_early'] > 0 else float('nan'), 26, 0, True)} "
              f"{part(i['hurts_better'], i['lives']):>28s} {part(i['meals_better'], i['lives']):>27s} {part(t['none'], t['lives']):>37s}")
    base = saved["runs"].get(WORM.name)
    if base:
        print(f"\nTHE SEARCH - against the {WORM.name} brain's run of the same seed (engine seconds are of the run to its last generation, on a machine that was doing other work)")
        print(f"  {'brain (inter/command)':26s} {'seed':>4s} {'wires allowed, times':>21s} {'generations in the same game moves, times':>42s} {'engine seconds per million moves':>33s} {'times':>6s}")
        for n in names:
            for s in sorted(saved["runs"][n]):
                r, b = saved["runs"][n][s], base[s]
                long, long_b = max(r.values(), key=lambda x: x["generations"]), max(b.values(), key=lambda x: x["generations"])
                cost, cost_b = long["seconds"] / (long["moves_total"] / 1e6), long_b["seconds"] / (long_b["moves_total"] / 1e6)
                print(f"  {n:26s} {s:4d} {r['generations']['wires'] / b['generations']['wires']:21.1f} {r['moves']['generations'] / b['moves']['generations']:42.2f} {cost:33.2f} {cost / cost_b:6.1f}")

        longest = [max(r.values(), key=lambda x: x["generations"]) for seeds in saved["runs"].values() for r in seeds.values()]
        print(f"  in all: {len(longest)} evolution runs, {sum(x['moves_total'] for x in longest) / 1e9:.1f} billion game moves, {sum(x['seconds'] for x in longest):,.0f} engine seconds; "
              f"{len({id(b) for seeds in saved['brains'].values() for bs in seeds.values() for b in bs.values()})} champions scored")

    print("\nPER BRAIN, MEAN OF ITS SEEDS (each seed's number is a mean over lives; '-' where no seed had a life to measure)")
    print(f"  {'brain':26s} {'pass':16s} {'seeds':>5s} {'moves lived':>12s} {'food':>6s} {'poison':>7s} | {'learns poison: difference':>26s} {'learns food: difference':>24s} | "
          f"{'remembers poison: late':>23s} {'food: late':>11s} | {'improves: meals early -> late':>30s} {'hurts early -> late':>20s} | {'one-trial: more poisons':>24s} {'memory off':>11s}")
    for n in names:
        for w in whichs:
            seeds = sorted(R[n].get(w, {}))
            if not seeds:
                continue
            m = lambda f: mean([f(R[n][w][s]) for s in seeds])
            print(f"  {n:26s} {'same generations' if w == 'generations' else 'same game moves':16s} {len(seeds):5d} {m(lambda r: r['life']):12.0f} {m(lambda r: r['food']):6.1f} {m(lambda r: r['poison']):7.2f} | "
                  f"{num(m(lambda r: 100 * r['card']['learns poison']['difference']), 26, 1)} {num(m(lambda r: 100 * r['card']['learns food']['difference']), 24, 1)} | "
                  f"{num(m(lambda r: r['card']['remembers poison']['late']), 23, 1, True)} {num(m(lambda r: r['card']['remembers food']['late']), 11, 1, True)} | "
                  f"{num(m(lambda r: r['card']['improves']['meals_early']), 22, 2)} -> {num(m(lambda r: r['card']['improves']['meals_late']), 4, 2)} "
                  f"{num(m(lambda r: r['card']['improves']['hurts_early']), 12, 2)} -> {num(m(lambda r: r['card']['improves']['hurts_late']), 4, 2)} | "
                  f"{num(m(lambda r: r['card']['one trial']['more_poisons']), 24, 2)} {num(m(lambda r: r['off']['card']['one trial']['more_poisons']), 11, 2)}")


def load_runs(paths):
    """engine/examples/sizes.rs's JSON lines -> what models/champions.pt holds."""
    saved = {"order": [], "runs": {}, "brains": {}, "shapes": {}, "history": {}, "evolved_by": "the Rust engine (engine/examples/sizes.rs)"}
    for path in paths:
        for line in Path(path).read_text().splitlines():
            if not line.strip():
                continue
            b = json.loads(line)
            assert b["world"] == "memory" and (b["body"], b["learning"]) == ("instant", "memory"), "the sweep is memory on, no-leak neurons"
            shape = shape_of(b)
            assert shape.h == b["neurons"]
            name, seed, which = shape.name, b["seed"], b["pass"]
            if name not in saved["order"]:
                saved["order"].append(name)
            saved["shapes"][name] = tuple(shape)
            saved["brains"].setdefault(name, {}).setdefault(seed, {})[which] = tensors(b, shape)
            saved["runs"].setdefault(name, {}).setdefault(seed, {})[which] = {k: b[k] for k in (
                "generations", "moves_total", "moves_budget", "seconds", "neurons", "wires", "population", "kept", "games", "move_cap")}
            hist = saved["history"].setdefault(f"{name}, seed {seed}", dict(best=[], average=[], moves=[]))
            if len(b["history"]) > len(hist["best"]):                 # the longer line holds the whole curve
                hist.update(best=b["history"], average=b["average"], moves=b["moves"])
    for name, seeds in saved["runs"].items():                         # the 12/6 worm brain's own run IS its "same game moves" run
        for seed, runs in seeds.items():
            if "moves" not in runs and runs["generations"]["moves_budget"] == 0:
                runs["moves"] = dict(runs["generations"], moves_budget=runs["generations"]["moves_total"])
                saved["brains"][name][seed]["moves"] = saved["brains"][name][seed]["generations"]
    return saved


def score(saved, out="results.json", workers=4, fresh=False):
    """score every saved champion and print the tables. A brain scored before (models/scored.json holds what was
    measured, by brain and run) is not played again unless `fresh`."""
    order = {"worm": 0, "deep": 1, "dense": 2, "modular": 3}
    kept_at = HERE / "models" / "scored.json"
    kept = {} if fresh or not kept_at.exists() else json.loads(kept_at.read_text())
    tag = lambda name, which, seed: (f"{name} | {which} | seed {seed} | {saved['runs'][name][seed][which]['generations']} generations | "
                                     f"{saved['runs'][name][seed][which]['moves_total']} moves | {TEST_GAMES} games of {TEST_MOVES} from {TEST_SEED}")
    saved["order"].sort(key=lambda n: (order[saved["shapes"][n][3]], saved["shapes"][n][0]))   # the worm brains by size, then the other structures
    jobs, twins = [], []
    for name in saved["order"]:
        shape = Shape(*saved["shapes"][name])
        for seed, brains in sorted(saved["brains"][name].items()):
            for which, br in brains.items():
                same = which == "moves" and "generations" in brains and all(torch.equal(br[k], brains["generations"][k]) for k in br)
                (twins if same else jobs).append((name, which, seed, br, shape))
    R = {}
    for job in [j for j in jobs if tag(*j[:3]) in kept]:
        R.setdefault(job[0], {}).setdefault(job[1], {})[job[2]] = kept[tag(*job[:3])]
    jobs = [j for j in jobs if tag(*j[:3]) not in kept]
    jobs.sort(key=lambda j: -j[4].h)                                  # the slowest first
    print(f"scoring {len(jobs)} brains with the real Universal neuron ({len(kept)} were scored before): {TEST_GAMES} unseen games of at most {TEST_MOVES} moves, "
          f"memory on and memory off", file=sys.stderr, flush=True)
    with Pool(workers) as pool:
        for name, which, seed, st in pool.imap_unordered(score_one, jobs):
            R.setdefault(name, {}).setdefault(which, {})[seed] = st
            kept[tag(name, which, seed)] = st
            kept_at.write_text(json.dumps(kept))
    print(f"every number below: the real Universal neuron, {TEST_GAMES} games the evolution never saw, at most {TEST_MOVES} moves each, the memory on - and the same brain in the same games with its memory off")
    for name, which, seed, _, _ in twins:                             # the same brain: the same numbers
        R[name].setdefault(which, {})[seed] = R[name]["generations"][seed]
    st = stats(play_real(None, ON))
    print(f"the hand rule (is told what each item is), memory on, the same {TEST_GAMES} games: lived {st['life']:.0f} moves, food {st['food']:.1f}, bonus {st['bonus']:.1f}, "
          f"poison {st['poison']:.2f}, bites {st['bites']:.1f}, bumps {st['bumps']:.1f}")
    tables(R, saved)
    doc = {"hand rule": st, "runs": {n: {str(s): r for s, r in v.items()} for n, v in saved["runs"].items()}, "history": saved["history"],
           "scores": {n: {w: {str(s): r for s, r in v.items()} for w, v in ws.items()} for n, ws in R.items()},
           "windows": dict(after=AFTER, window=WINDOW, clear=CLEAR, late=LATE, early_end=EARLY_END, late_start=LATE_START, late_end=LATE_END, meals=MEALS),
           "test": dict(games=TEST_GAMES, moves=TEST_MOVES, seed=TEST_SEED)}
    (HERE / out).write_text(json.dumps(doc, indent=1))
    print("->", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "score"
    assert mode == "score", __doc__
    (HERE / "models").mkdir(exist_ok=True)
    files = [a for i, a in enumerate(sys.argv[2:], 2) if not a.startswith("--") and sys.argv[i - 1] != "--workers"]
    if files:
        saved = load_runs(files)
        torch.save({k: saved[k] for k in ("order", "runs", "brains", "shapes", "evolved_by")}, HERE / "models" / "champions.pt")
        (HERE / "models" / "histories.json").write_text(json.dumps(saved["history"]))
    else:
        saved = torch.load(HERE / "models" / "champions.pt")
        saved["history"] = json.loads((HERE / "models" / "histories.json").read_text())
    score(saved, workers=int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4, fresh="--fresh" in sys.argv)
