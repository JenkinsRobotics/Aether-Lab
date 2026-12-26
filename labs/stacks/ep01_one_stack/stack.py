"""
STACKS, EPISODE 1 - ONE PREWIRED STACK AGAINST FLAT BRAINS OF THE SAME SIZE
(and the first part of episode 2: three kinds of neuron in the stack's sensor section)

The idea under test (Jonathan): "make a modular stack that is prewired with an array of neuron types in their optimal
section, then stack this stack to areas / regions and form a full brain out of it." This episode tests ONE stack.

THE WORLD is Games: Worm episode 4's memory world, copied unchanged (the copy with a per-move log is the one in
labs/games-worm/ep06_brain_sizes/sizes.py, which is memory.py's world plus the log): a snake on a 64 x 64 grid, only
hunger kills, food / a timed bonus / poison / a slow predator, four colours and four tones dealt at random every game,
20 analogue senses (eye 4, ears 8, whiskers 2, inside 3, and 3 "recall" senses read from a 4-slot one-shot memory in
the snake's body). The memory is switched ON for every brain here. Selected: moves lived (ties: mean health).

A BRAIN HERE IS A LIST OF SECTIONS. Each section is one group of real Universal neurons of ONE kind (one `Universal`
layer of labs/neuron/universal_neuron.py). All sections run SINGLE-CYCLE: on every tick every neuron reads the
outputs of the tick before. 4 ticks per game move; the senses are held still for the 4 ticks. Every weight is
-1 / 0 / +1, times the one scale 1.5 that the trinary rule gives a weight matrix (the worm episodes' S_IN = S_REC).
The motor neuron sends -1 / 0 / +1; the move is the sign of its summed output over the 4 ticks
(-1 turn left, 0 straight, +1 turn right).

THE KINDS OF NEURON (the knobs of `Universal` for each)
    no-leak     out="steady band" (-1 / 0 / +1), taus=(0,), memory on with the time constant fixed at 0.05 ticks (leak
                e^-20, "no leak to speak of"): exactly the worm episodes' "instant" neuron. Has a threshold and a bias.
    capacitor   the same neuron with its time constant chosen PER NEURON by evolution from 0.05 / 1 / 4 / 16 / 64 / 256
                ticks (the worm episodes' "capacitor" brain; 0.05 lets evolution switch a neuron's leak off).
    level       out="relu", memory off, no loop: a static neuron that sends a decimal level, relu(sum + bias). The
                catalogue's BitNet-style pattern reader. It has a bias and NO threshold (the kind has none).
    arms        out="steady band", taus=(0, 8, 64), liquid=True, no-leak body: every neuron has THREE input arms,
                each with its own -1 / 0 / +1 weights on every sense. Arm 0 is instant; arms 1 and 2 are fading copies
                whose decay is a learned constant - here chosen by evolution, one time constant per arm for the whole
                section, from 1 / 4 / 16 / 64 / 256 ticks (the `liquid` knob has one decay per arm per layer, not per
                neuron). The decay never follows the input (see labs/NEURONS.md).

THE STACK - 27 neurons, five sections. THE PREWIRED PART is each section's kind and which section reads which.
    1 SENSOR    8 neurons, read the 20 senses. Its kind is the thing under test: no-leak, capacitor or arms.
                All three send -1 / 0 / +1, so that the only thing that changes is how the section treats time.
    2 PATTERN   8 level neurons, read the sensor section.
    3 MEMORY    4 capacitor neurons, read the pattern section and each other (a loop), send -1 / 0 / +1.
    4 DECISION  6 no-leak neurons, read the pattern section, the memory section and each other (a loop).
    5 OUTPUT    1 no-leak motor neuron, reads the decision section.
Sizes are the brief's first guess (8 / 8 / 4 / 6 / 1); nothing was tuned.
EVOLUTION FINDS, inside that wiring: every weight (-1 / 0 / +1), every neuron's bias, its threshold (not the level
neurons), its time constant (capacitor neurons only) and the two arm time constants (arms section only).

THE FLAT BRAINS - the worm layout, all no-leak neurons: inter neurons read the senses; command neurons read the
inter neurons and each other; 1 motor neuron reads the command neurons.
    flat 19     12 inter / 6 command / 1 motor   episode 4's brain (the same equation; here built as three Universal
                layers, one per group, instead of one board)
    flat 27     16 inter / 10 command / 1 motor  the same number of neurons as the stack

A CONSEQUENCE OF "SINGLE-CYCLE, 4 TICKS", stated before any result: a sense takes one tick per section to reach the
motor. In a flat brain the motor answers this move's senses on ticks 3 and 4 (2 of its 4 votes); in the stack the
shortest path (sensor - pattern - decision - motor) is 4 sections, so only tick 4 (1 of 4 votes) answers this move's
senses, and the path through the memory section (5 sections) answers them one move late. The other votes come from
the move before. This is part of what "one stack, as specified" means and is not corrected for here.

HOW IT IS MEASURED. Evolution (128 snakes, 16 kept, 8 new games of at most 1,500 moves every generation; the worm
episodes' settings and mutation rates) runs on a copy of the equations. There are two copies, and neither is the
source of any printed number:
    `play_batched`  the batched copy in Python (torch), the readable specification; about 8 ms per move of 1,024
                    games on this machine, which is 12 s for a generation of snakes that have learned to eat
    `play_fast`     fast.c beside this file: the same world and the same section equations, one game at a time in C
                    (compiled when this file is loaded; needs `cc`). Evolution uses this one.
EVERY NUMBER PRINTED is measured with the real Universal layers (`play_real`) on 200 games the evolution never saw,
at most 6,000 moves, with the count of games in which the copy that evolved the brain (`play_fast`) gives the same
life. `stack.py check` plays random brains of every kind with all three and prints how often they agree.
The scorecard (`scorecard`) is copied from labs/games-worm/ep06_brain_sizes/sizes.py: LEARNS, REMEMBERS, IMPROVES,
ONE-TRIAL.

TWO SIDE-CHECKS, added after brains A to E had been measured and the three stacks had not learned to eat. They are
not part of the comparison the episode set out to make; each is stack C with ONE thing changed, to see which part
of "the stack as specified" holds it back:
    F   8 ticks per move instead of 4 (so 5 of the motor's 8 votes answer this move's senses, not 1 of 4)
    G   the pattern section made of no-leak -1 / 0 / +1 neurons instead of level neurons (4 ticks)
Run with:  stack.py evolve 800 FG   (adds them to the saved brains; A to E are not evolved again).

NOT IN THIS EPISODE: the `Hybrid` neuron of labs/neuron/liquid_neuron.py (a capacitor whose leak follows its input)
as a sensor variant. It could be mirrored in the batched copy, but it would be a sixth arm and the budget went to
generations instead.

    python3 labs/stacks/ep01_one_stack/stack.py                 # evolve (GENS generations) + score
    python3 labs/stacks/ep01_one_stack/stack.py evolve 150      # evolve for 150 generations, then score
    python3 labs/stacks/ep01_one_stack/stack.py score           # score the saved brains again
    python3 labs/stacks/ep01_one_stack/stack.py check           # the real layers, the batched copy and the fast copy on random brains
"""
import ctypes
import json
import math
import subprocess
import sys
import tempfile
import time
from multiprocessing import Pool
from pathlib import Path

sys.dont_write_bytecode = True
import torch  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import neurons as N  # noqa: E402
import universal_neuron as U  # noqa: E402

S, E = 64, 20
SCALE, TICKS = 1.5, 4
TAUS = (0.05, 1.0, 4.0, 16.0, 64.0, 256.0)           # a neuron's time constant, ticks; 0.05 = no leak to speak of
ARM_TAUS = (1.0, 4.0, 16.0, 64.0, 256.0)             # the fading arms' time constants, ticks
EVERY, LASTS, FADE = 150, 70, 8.0
HEALTH, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 800, 1500
TEST_GAMES, TEST_MOVES, TEST_SEED, PICK_SEED = 200, 6000, 999_983, 555_557
STRONG, FULL = 10.0, 30.0
SEEDS, WORKERS = (0, 1, 2), 2
AFTER, WINDOW, CLEAR, LATE, EARLY_END, LATE_START, LATE_END, MEALS = 45, 150, 200, 1000, 400, 800, 1200, 5


# ----------------------------------------------------------------------------------------------- the brains
def sec(name, n, kind, reads, loop=False):
    return dict(name=name, n=n, kind=kind, reads=reads, loop=loop)


def flat(inter, command):
    return [sec("inter", inter, "no-leak", ["senses"]), sec("command", command, "no-leak", ["inter"], True),
            sec("motor", 1, "no-leak", ["command"])]


def stack(sensor, pattern="level"):
    return [sec("sensor", 8, sensor, ["senses"]), sec("pattern", 8, pattern, ["sensor"]),
            sec("memory", 4, "capacitor", ["pattern"], True),
            sec("decision", 6, "no-leak", ["pattern", "memory"], True), sec("motor", 1, "no-leak", ["decision"])]


ARMS = {"A flat 19 (12/6/1), no leak": flat(12, 6),
        "B flat 27 (16/10/1), no leak": flat(16, 10),
        "C stack 27, no-leak sensors": stack("no-leak"),
        "D stack 27, capacitor sensors": stack("capacitor"),
        "E stack 27, learned-decay arms": stack("arms"),
        # two SIDE-CHECKS, added after A to E were measured (see the docstring): stack C with one thing changed
        "F side-check: C, 8 ticks a move": stack("no-leak"),
        "G side-check: C, no-leak pattern": stack("no-leak", "no-leak")}
MAIN = "ABCDE"
TICKS_OF = {"F side-check: C, 8 ticks a move": 8}       # every other brain: TICKS
K_ARMS = 3


def ticks_of(name):
    return TICKS_OF.get(name, TICKS)


def width(brain, name):
    return E if name == "senses" else next(s["n"] for s in brain if s["name"] == name)


def n_in(brain, s):
    return sum(width(brain, r) for r in s["reads"])


def neurons(brain):
    return sum(s["n"] for s in brain)


def allowed(brain):
    return sum(s["n"] * n_in(brain, s) * (K_ARMS if s["kind"] == "arms" else 1) + (s["n"] ** 2 if s["loop"] else 0) for s in brain)


def used(br):
    return int(sum((t != 0).sum() for k, t in br.items() if k.endswith((".w", ".r"))))


# ------------------------------------------------------------------------------------------------ the world
class Games:
    """memory.py's Games (as copied in ep06 sizes.py). `log_moves`: keep, per move and game, what the scorecard needs."""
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


# ------------------------------------------------------------------------- the two copies (evolution only)
KINDS = {"no-leak": 0, "capacitor": 0, "level": 1, "arms": 2}     # fast.c: BAND, LEVEL, ARMS
_lib = None


def fast_lib():
    """fast.c, compiled into a temporary folder the first time it is needed (-ffp-contract=off: no fused multiply-add,
    so a sum is the same number in C as in Python)."""
    global _lib
    if _lib is None:
        out = Path(tempfile.mkdtemp()) / "stack_fast.so"
        subprocess.run(["cc", "-O2", "-ffp-contract=off", "-shared", "-fPIC", "-o", str(out), str(HERE / "fast.c")], check=True)
        _lib = ctypes.CDLL(str(out))
    return _lib


def pack(pop, brain):
    """-> fast.c's section table (ints) and one row of numbers per brain: for each section its weights x SCALE, loop
    weights x SCALE, biases, thresholds, leaks and arm decays."""
    n = pop["motor.bias"].shape[0]
    desc, cols, at = [], [], 0

    def put(t):
        nonlocal at
        start = at
        cols.append(t.double().reshape(n, -1))
        at += cols[-1].shape[1]
        return start

    for s in brain:
        nm, h = s["name"], s["n"]
        src = [-1 if r == "senses" else [x["name"] for x in brain].index(r) for r in s["reads"]] + [0]
        row = [KINDS[s["kind"]], h, int(s["loop"]), len(s["reads"]), src[0], src[1], n_in(brain, s), put(pop[nm + ".w"] * SCALE),
               put(pop[nm + ".r"] * SCALE) if s["loop"] else 0, put(pop[nm + ".bias"])]
        level = s["kind"] == "level"
        tau = pop[nm + ".tau"] if s["kind"] == "capacitor" else torch.zeros(n, h, dtype=torch.long)
        row += [0 if level else put(pop[nm + ".thr"]), 0 if level else put(torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[tau])]
        row.append(put(torch.cat([torch.zeros(n, 1, dtype=torch.float64), torch.exp(-1 / torch.tensor(ARM_TAUS, dtype=torch.float64))[pop[nm + ".arm"]]], 1))
                   if s["kind"] == "arms" else 0)
        desc.append(row)
    return torch.tensor(desc, dtype=torch.int32).contiguous(), torch.cat(cols, 1).contiguous()


def play_fast(pop, brain, games_each, seed, max_moves, memory=True, ticks=TICKS):
    """`play_batched`, by fast.c: every brain plays the same `games_each` games. -> moves lived, summed health (n, games)."""
    n = pop["motor.bias"].shape[0]
    gm = Games(games_each, seed)                                  # only for the deal: the same draws as play_batched's games
    desc, par = pack(pop, brain)
    life, hsum = torch.zeros(n, games_each, dtype=torch.float64), torch.zeros(n, games_each, dtype=torch.float64)
    deal = [t.contiguous() for t in (gm.seq, gm.bseq, gm.dir, gm.colour, gm.hunter)]
    ptr = lambda t: ctypes.c_void_p(t.data_ptr())
    fast_lib().play(n, games_each, max_moves, ticks, int(memory), len(brain), ptr(desc), par.shape[1], ptr(par),
                    *[ptr(t) for t in deal], ptr(life), ptr(hsum))
    return life, hsum


def play_batched(pop, brain, games_each, seed, max_moves, memory=True, ticks=TICKS):
    """n brains x games_each games, the sections' equations written out. pop["<section>.w"] (n, neurons, inputs)
    or (n, neurons, arm, inputs); ".r" the loop; ".thr", ".bias" (n, neurons); ".tau" (n, neurons); ".arm" (n, 2)."""
    n = pop["motor.bias"].shape[0]
    gm = Games(n * games_each, seed, copies=n, memory=memory)
    f = lambda k: pop[k].double()
    par, z = {}, {}
    for s in brain:
        nm, h = s["name"], s["n"]
        p = dict(w=f(nm + ".w") * SCALE, bias=pop[nm + ".bias"][:, None])
        if s["kind"] != "level":
            tau = pop[nm + ".tau"] if s["kind"] == "capacitor" else torch.zeros(n, h, dtype=torch.long)
            p.update(thr=pop[nm + ".thr"][:, None], leak=torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[tau][:, None],
                     v=torch.zeros(n, games_each, h, dtype=torch.float64))
        if s["loop"]:
            p["r"] = f(nm + ".r") * SCALE
        if s["kind"] == "arms":
            d = torch.exp(-1 / torch.tensor(ARM_TAUS, dtype=torch.float64))[pop[nm + ".arm"]]
            p["d"] = torch.cat([torch.zeros(n, 1, dtype=torch.float64), d], 1)[:, None, :, None]     # (n, 1, arm, 1)
            p["xi"] = torch.zeros(n, games_each, K_ARMS, h, dtype=torch.float64)
        par[nm], z[nm] = p, torch.zeros(n, games_each, h, dtype=torch.float64)
    for _ in range(max_moves):
        z["senses"] = gm.senses().view(n, games_each, E)
        motor = 0
        for _ in range(ticks):
            new = {"senses": z["senses"]}
            for s in brain:
                nm, p = s["name"], par[s["name"]]
                x = z[s["reads"][0]] if len(s["reads"]) == 1 else torch.cat([z[r] for r in s["reads"]], -1)
                if s["kind"] == "arms":
                    p["xi"] = p["d"] * p["xi"] + (1 - p["d"]) * torch.einsum("phke,pge->pgkh", p["w"], x)
                    inp = p["xi"].sum(2) + p["bias"]
                else:
                    inp = torch.einsum("phe,pge->pgh", p["w"], x) + p["bias"]
                if s["kind"] == "level":
                    new[nm] = inp.clamp(min=0)
                    continue
                if s["loop"]:
                    inp = inp + torch.einsum("phk,pgk->pgh", p["r"], z[nm])
                p["v"] = p["leak"] * p["v"] + (1 - p["leak"]) * inp
                new[nm] = (p["v"] > p["thr"]).double() - (p["v"] < -p["thr"]).double()
            z = new
            motor = motor + z["motor"][..., 0]
        gm.step(motor.sign().long().view(-1))
        if not gm.alive.any():
            break
    return gm.life.view(n, games_each).double(), gm.health_sum.view(n, games_each)


def evolve(job):
    """the worm episodes' evolution (memory.py `evolve`), for a brain made of sections, on the fast copy."""
    name, seed, gens = job
    torch.set_num_threads(1)
    brain, t0 = ARMS[name], time.time()
    g = torch.Generator().manual_seed(seed)
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    pop = {}
    for s in brain:
        nm, h, k = s["name"], s["n"], n_in(brain, s)
        pop[nm + ".w"] = rt(P, h, K_ARMS, k) if s["kind"] == "arms" else rt(P, h, k)
        pop[nm + ".bias"] = torch.zeros(P, h, dtype=torch.float64)
        if s["kind"] != "level":
            pop[nm + ".thr"] = torch.ones(P, h, dtype=torch.float64)
        if s["loop"]:
            pop[nm + ".r"] = rt(P, h, h)
        if s["kind"] == "capacitor":
            pop[nm + ".tau"] = ri(len(TAUS), P, h)
        if s["kind"] == "arms":
            pop[nm + ".arm"] = ri(len(ARM_TAUS), P, K_ARMS - 1)
    hist, avg = [], []
    for gen in range(gens):
        life, hsum = play_fast(pop, brain, G, 1000 * seed + gen, TRAIN_MOVES, ticks=ticks_of(name))
        order = (life.mean(1) + 0.1 * hsum.mean(1) / 100).argsort(descending=True)     # moves lived; ties by health
        hist.append(float(life.mean(1)[order[0]]))
        avg.append(float(life.mean()))
        if gen % 10 == 9:
            print(f"    {name}, seed {seed}: generation {gen + 1} of {gens}, best {hist[-1]:.0f}, population {avg[-1]:.0f} ({time.time() - t0:.0f} s)",
                  file=sys.stderr, flush=True)
        if gen == gens - 1:
            break
        el = {k: t[order[:ELITE]] for k, t in pop.items()}
        a, b = (ri(ELITE, P - ELITE) for _ in range(2))
        kid = {k: torch.where(torch.rand(t[a].shape, generator=g) < 0.5, t[a], t[b]) for k, t in el.items()}
        ch = lambda t, p: torch.rand(t.shape, generator=g) < p
        for k, t in kid.items():
            what = k.split(".")[1]
            if what in ("w", "r"):
                kid[k] = torch.where(ch(t, 0.03), rt(*t.shape), t)
            elif what == "thr":
                kid[k] = (t * torch.exp(0.15 * torch.randn(t.shape, generator=g, dtype=torch.float64) * ch(t, 0.2))).clamp(0.05, 20)
            elif what == "bias":
                kid[k] = t + 0.15 * torch.randn(t.shape, generator=g, dtype=torch.float64) * ch(t, 0.2)
            elif what == "tau":
                kid[k] = torch.where(ch(t, 0.03), ri(len(TAUS), *t.shape), t)
            elif what == "arm":
                kid[k] = torch.where(ch(t, 0.03), ri(len(ARM_TAUS), *t.shape), t)
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}
    i = int(play_fast(best, brain, 64, PICK_SEED, 3000, ticks=ticks_of(name))[0].mean(1).argmax())
    return name, seed, {k: t[i] for k, t in best.items()}, dict(best=hist, average=avg, seconds=time.time() - t0)


# ------------------------------------------------------------------------- the real neuron, for every number
class Real:
    """one brain as real Universal layers, one per section, ticked single-cycle."""
    def __init__(self, br, brain, games):
        self.brain, self.layers, self.st, self.z = brain, {}, {}, {}
        for s in brain:
            nm, h, k = s["name"], s["n"], n_in(brain, s)
            if s["kind"] == "level":
                layer = U.Universal(k, h, out="relu", memory=False, rec=False)
            elif s["kind"] == "arms":
                layer = U.Universal(k, h, out="steady band", taus=(0, 8, 64), memory=True, rec=False, liquid=True)
            else:
                layer = U.Universal(k, h, out="steady band", taus=(0,), memory=True, rec=s["loop"])
            layer = layer.double()
            with torch.no_grad():
                mats = [(layer.win, br[nm + ".w"].reshape(h, -1))] + ([(layer.wrec, br[nm + ".r"])] if s["loop"] else [])
                for lin, w in mats:                               # the trinary rule sets every non-zero weight to mean|w|:
                    w, nz = w.double(), int((w != 0).sum())       # make that mean equal SCALE (as board.py does)
                    lin.parametrizations.weight.original.copy_(w * SCALE * w.numel() / max(nz, 1))
                    assert nz == 0 or torch.allclose(lin.weight.abs().max(), torch.tensor(SCALE, dtype=torch.float64))
                    assert torch.equal(lin.weight.sign(), w.sign())
                layer.win.bias.copy_(br[nm + ".bias"])
                if s["kind"] != "level":
                    tau = [TAUS[int(i)] for i in br[nm + ".tau"]] if s["kind"] == "capacitor" else [TAUS[0]] * h
                    leak = torch.tensor([math.exp(-1 / t) for t in tau], dtype=torch.float64)
                    layer.alpha.copy_(torch.log(leak / (1 - leak)))
                    layer.theta.copy_(torch.tensor([N._inv_softplus(float(t)) for t in br[nm + ".thr"]], dtype=torch.float64))
                if s["kind"] == "arms":
                    d = torch.tensor([math.exp(-1 / ARM_TAUS[int(i)]) for i in br[nm + ".arm"]], dtype=torch.float64)
                    layer.dlogit[1:] = torch.log(d / (1 - d))
            self.layers[nm] = layer
            self.st[nm] = None if layer.static else tuple(t.double() for t in layer.init(games))
            self.z[nm] = torch.zeros(games, h, dtype=torch.float64)

    @torch.no_grad()
    def tick(self, senses):
        z, new = dict(self.z, senses=senses), {}
        for s in self.brain:
            nm = s["name"]
            new[nm], self.st[nm] = self.layers[nm](torch.cat([z[r] for r in s["reads"]], -1), self.st[nm])
        self.z = new
        return new["motor"][:, 0]


def play_real(br, brain, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, memory=True, log=False, ticks=TICKS):
    """`games` games by the real Universal layers (br None: steered by the hand rule)."""
    gm = Games(games, seed, memory=memory, log_moves=max_moves if log else None)
    net = None if br is None else Real(br, brain, games)
    for _ in range(max_moves):
        x = gm.senses()                                           # the hand rule does not use them; the memory needs the loudest tone
        if net is None:
            gm.step(hand_rule(gm))
        else:
            motor = 0
            for _ in range(ticks):
                motor = motor + net.tick(x)
            gm.step(motor.sign().long())
        if not gm.alive.any():
            break
    return gm


def stats(gm):
    f = lambda t: float(t.double().mean())
    return dict(life=f(gm.life), health=float((gm.health_sum / gm.life.clamp(min=1)).mean()), food=f(gm.count[:, 0]),
                bonus=f(gm.count[:, 1]), poison=f(gm.count[:, 2]), bites=f(gm.hurt[:, :, 0].sum(1)), bumps=f(gm.hurt[:, :, 1].sum(1)),
                still_alive=int(gm.alive.sum()),
                remembered=[float(gm.memory.gather(1, gm.colour[:, i:i + 1]).mean()) for i in range(4)])


# ------------------------------------------------------------------ the scorecard (copied from ep06 sizes.py)
def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


def scorecard(gm):
    """The four measures, from a game log (`play_real(..., log=True)`). Each is worked out per life, then summed up;
    every summary carries the number of lives it rests on.
    "closing in": a move that leaves the head nearer (Manhattan) to where the food (the poison) was before the move.
    A life "covers" moves a .. b when the snake was alive before each of them."""
    lg = {k: v[:gm.t] for k, v in gm.log.items()}
    moves, n = lg["alive"].shape
    played = lg["alive"].long().sum(0)                                # moves each life was played
    up_to = lambda k: torch.cat([torch.zeros(1, n, dtype=torch.long), lg[k].long().cumsum(0)])   # up_to(k)[m] = how many before move m
    first = lambda k: torch.where(lg[k].any(0), lg[k].float().argmax(0), -1)                     # the move of the first one, or -1
    span = lambda cum, a, b: cum[min(b, moves)] - cum[min(a, moves)]  # how many in moves a .. b - 1, per life
    out = {}
    for thing in ("poison", "food"):                                  # 1 LEARNS and 2 REMEMBERS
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
    long = (played >= LATE_END).nonzero()[:, 0].tolist()              # 3 IMPROVES: the same life, early against late
    meals, hurts = up_to("food") + up_to("bonus"), up_to("poison") + up_to("bite")
    rate = lambda cum, a, b: (span(cum, a, b).double() * 100 / (b - a))[long].tolist()            # per 100 moves
    m0, m1, h0, h1 = rate(meals, 0, EARLY_END), rate(meals, LATE_START, LATE_END), rate(hurts, 0, EARLY_END), rate(hurts, LATE_START, LATE_END)
    out["improves"] = dict(lives=len(long), meals_early=mean(m0), meals_late=mean(m1), hurts_early=mean(h0), hurts_late=mean(h1),
                           meals_better=sum(b > a for a, b in zip(m0, m1)), hurts_better=sum(b < a for a, b in zip(h0, h1)))
    good, bad, met, more = meals, up_to("poison"), first("poison"), []   # 4 ONE-TRIAL
    for i in range(n):
        if met[i] < 0:
            continue
        e = int(met[i]) + 1                                           # count from the move after the first poison
        reached = (good[e:, i] - good[e, i] >= MEALS).nonzero()
        if len(reached):
            more.append(int(bad[e + int(reached[0]), i] - bad[e, i]))
    out["one trial"] = dict(met=int((met >= 0).sum()), lives=len(more), more_poisons=mean(more), none=sum(m == 0 for m in more))
    return out


# ----------------------------------------------------------------------------------------------- scoring
def score_one(job):
    """one champion: the real layers with the memory on (logged) and off (logged), and the fast copy, memory on."""
    name, seed, br = job
    torch.set_num_threads(1)
    brain, t0 = ARMS[name], time.time()
    on = play_real(br, brain, log=True, ticks=ticks_of(name))
    off = play_real(br, brain, memory=False, log=True, ticks=ticks_of(name))
    fast = play_fast({k: t[None] for k, t in br.items()}, brain, TEST_GAMES, TEST_SEED, TEST_MOVES, ticks=ticks_of(name))[0][0]
    st = stats(on)
    st.update(same=int((fast == on.life).sum()), card=scorecard(on), off=dict(stats(off), card=scorecard(off)), used=used(br),
              taus={s["name"]: [TAUS[int(i)] for i in br[s["name"] + ".tau"]] for s in brain if s["kind"] == "capacitor"},
              arm_taus=[ARM_TAUS[int(i)] for s in brain if s["kind"] == "arms" for i in br[s["name"] + ".arm"]],
              seconds=time.time() - t0)
    print(f"    scored {name}, seed {seed}: lived {st['life']:.0f} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    return name, seed, st


def num(v, width, digits=0, pct=False):
    if v != v:
        return "-".rjust(width)
    return (f"{100 * v:.{digits}f}%" if pct else f"{v:.{digits}f}").rjust(width)


def curve(h):
    """window means of a training curve: 5 windows of a tenth of the run, and the last fifth minus the fifth before."""
    n = len(h)
    w = max(1, n // 10)
    m = lambda a, b: sum(h[a:b]) / max(1, b - a)
    spots = [(0, w), (n // 4 - w // 2, n // 4 - w // 2 + w), (n // 2 - w // 2, n // 2 - w // 2 + w), (3 * n // 4 - w // 2, 3 * n // 4 - w // 2 + w), (n - w, n)]
    f = max(1, n // 5)
    return spots, [m(a, b) for a, b in spots], m(n - f, n) - m(n - 2 * f, n - f)


def random_brain(brain, g, n=None):
    """a brain (or n of them) with random weights, thresholds, biases and time constants."""
    lead, br = () if n is None else (n,), {}
    for s in brain:
        nm, h, k = s["name"], s["n"], n_in(brain, s)
        br[nm + ".w"] = torch.randint(-1, 2, (*lead, h, K_ARMS, k) if s["kind"] == "arms" else (*lead, h, k), generator=g)
        br[nm + ".bias"] = 0.3 * torch.randn(*lead, h, generator=g, dtype=torch.float64)
        if s["kind"] != "level":
            br[nm + ".thr"] = 0.3 + torch.rand(*lead, h, generator=g, dtype=torch.float64)
        if s["loop"]:
            br[nm + ".r"] = torch.randint(-1, 2, (*lead, h, h), generator=g)
        if s["kind"] == "capacitor":
            br[nm + ".tau"] = torch.randint(0, len(TAUS), (*lead, h), generator=g)
        if s["kind"] == "arms":
            br[nm + ".arm"] = torch.randint(0, len(ARM_TAUS), (*lead, K_ARMS - 1), generator=g)
    return br


def check(brains=6, games=40, moves=1500):
    """random brains of every kind: do the real layers, the batched copy and the fast copy give the same lives?"""
    g = torch.Generator().manual_seed(7)
    print(f"CHECK - {brains} random brains of each kind x {games} games of at most {moves} moves, the snake's memory on: games with the same life")
    print(f"  {'brain':32s} {'real = batched copy':>20s} {'real = fast copy':>17s} {'mean moves lived (real)':>24s}")
    for name, brain in ARMS.items():
        pop = random_brain(brain, g, brains)
        tk = ticks_of(name)
        real = torch.stack([play_real({k: t[i] for k, t in pop.items()}, brain, games, 4242, moves, ticks=tk).life for i in range(brains)]).double()
        slow, fast = play_batched(pop, brain, games, 4242, moves, ticks=tk)[0], play_fast(pop, brain, games, 4242, moves, ticks=tk)[0]
        print(f"  {name:32s} {f'{int((real == slow).sum())} of {real.numel()}':>20s} {f'{int((real == fast).sum())} of {real.numel()}':>17s} {float(real.mean()):24.0f}", flush=True)


def score(saved):
    names = [n for n in ARMS if n in saved["brains"]]
    jobs = [(n, s, saved["brains"][n][s]) for n in names for s in sorted(saved["brains"][n])]
    R = {}
    with Pool(WORKERS) as pool:
        for name, seed, st in pool.imap_unordered(score_one, jobs):
            R.setdefault(name, {})[seed] = st
    rows = [(n, s) for n in names for s in sorted(R[n])]
    gens = len(next(iter(saved["history"].values()))["best"])
    lab = lambda n, s: f"  {n:32s} {s:4d}"
    head = f"  {'brain':32s} {'seed':>4s}"

    print(f"STACKS, EPISODE 1 - every score below: the real Universal layers, {TEST_GAMES} games the evolution never saw, at most {TEST_MOVES} moves, the snake's memory on")
    if any(n[0] not in MAIN for n in names):
        print("  Brains F and G are SIDE-CHECKS added after A to E were measured: stack C with one thing changed. They are not part of the planned comparison.")
    print(f"\nWHAT WAS RUN - {gens} generations for every brain and seed; {P} snakes, {ELITE} kept, {G} new games of at most {TRAIN_MOVES} moves per generation; "
          f"evolved on the fast copy (fast.c), {WORKERS} processes, CPU")
    print(f"  {'brain':32s} {'neurons':>8s} {'connections allowed':>20s} {'ticks a move':>13s}   sections (neurons, kind, reads)")
    for n in names:
        b = ARMS[n]
        print(f"  {n:32s} {neurons(b):8d} {allowed(b):20d} {ticks_of(n):13d}   " + "; ".join(
            f"{s['name']} {s['n']} {s['kind']} <- {' + '.join(s['reads'])}{' + itself' if s['loop'] else ''}" for s in b))
    print("  evolution time, seconds, per seed: " + "; ".join(
        f"{n[0]} " + " / ".join(f"{saved['history'][f'{n}, seed {s}']['seconds']:.0f}" for s in sorted(R[n])) for n in names))

    spots = curve(saved["history"][f"{rows[0][0]}, seed {rows[0][1]}"]["best"])[0]
    print(f"\nTRAINING CURVES - the best snake's mean moves lived in its {G} training games (of at most {TRAIN_MOVES}; a snake that never eats lives 400), mean over the generations named")
    print("  'change at the end': the mean of the last fifth of the run minus the mean of the fifth before. A brain still climbing when stopped is under-searched, not shown to be worse.")
    print(f"{head} " + " ".join(f"{f'gen {a + 1}-{b}':>12s}" for a, b in spots) + f" {'change at the end':>18s}   {'whole population, last window':>30s}")
    for n, s in rows:
        h = saved["history"][f"{n}, seed {s}"]
        _, v, slope = curve(h["best"])
        print(f"{lab(n, s)} " + " ".join(f"{x:12.0f}" for x in v) + f" {slope:+18.0f}   {curve(h['average'])[1][-1]:30.0f}")

    hr = stats(play_real(None, None))
    print(f"\nTHE SCORES - per game, mean of {TEST_GAMES} unseen games (at most {TEST_MOVES} moves)")
    print(f"{head} {'moves lived':>12s} {'health':>7s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>7s} {'alive at the end':>17s}   "
          f"{'remembered at the end: food / bonus / poison / predator':>56s} {'connections used':>17s} {'fast copy agrees':>20s}")
    print(f"  {'hand rule (told what each item is)':32s} {'-':>4s} {hr['life']:12.0f} {hr['health']:7.1f} {hr['food']:6.1f} {hr['bonus']:6.1f} {hr['poison']:7.2f} {hr['bites']:6.1f} "
          f"{hr['bumps']:7.1f} {hr['still_alive']:17d}   {' / '.join(f'{v:+.2f}' for v in hr['remembered']):>56s}")
    for n, s in rows:
        st = R[n][s]
        print(f"{lab(n, s)} {st['life']:12.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f} {st['bites']:6.1f} {st['bumps']:7.1f} "
              f"{st['still_alive']:17d}   {' / '.join(f'{v:+.2f}' for v in st['remembered']):>56s} {f'''{st['used']} of {allowed(ARMS[n])}''':>17s} {f'''{st['same']} of {TEST_GAMES}''':>20s}")

    print("\nTHE SAME BRAINS WITH THE SNAKE'S MEMORY SWITCHED OFF (the three recall senses always 0), the same games")
    print(f"{head} {'moves lived':>12s} {'food':>6s} {'poison':>7s} {'bites':>6s}")
    for n, s in rows:
        o = R[n][s]["off"]
        print(f"{lab(n, s)} {o['life']:12.0f} {o['food']:6.1f} {o['poison']:7.2f} {o['bites']:6.1f}")

    print("\nTIME CONSTANTS EVOLUTION CHOSE, in ticks (4 ticks = 1 move; 0.05 = no leak)")
    for n, s in rows:
        st = R[n][s]
        parts = [f"{k}: " + " ".join(f"{t:g}" for t in sorted(v)) for k, v in st["taus"].items()]
        if st["arm_taus"]:
            parts.append("sensor arms 1 and 2: " + " and ".join(f"{t:g}" for t in st["arm_taus"]))
        if parts:
            print(f"{lab(n, s)}   " + ";   ".join(parts))

    for thing, want in (("poison", "LESS"), ("food", "MORE")):
        print(f"\nSCORECARD 1, LEARNS, {thing.upper()} - share of moves that step closer to the {thing} in moves {AFTER} to {AFTER + WINDOW} after the snake's FIRST {thing}, against lives of the same brain")
        print(f"  that over the same moves had not met the {thing} and would not for {CLEAR} more moves. A learner steps closer {want} often than its not-yet-met self. Difference in percentage points.")
        print(f"{head} {'lives that met it':>18s} {'lives with a not-yet-met match':>31s} {'after':>7s} {'not yet met':>12s} {'difference':>11s} {'lives on the learner side':>26s} | "
              f"{'memory OFF: lives':>18s} {'difference':>11s}")
        for n, s in rows:
            c, o = R[n][s]["card"]["learns " + thing], R[n][s]["off"]["card"]["learns " + thing]
            print(f"{lab(n, s)} {c['met']:18d} {c['compared']:31d} {num(c['share_compared'], 7, 1, True)} {num(c['not_yet'], 12, 1, True)} {num(100 * c['difference'], 11, 1)} "
                  f"{f'''{c['learner_lives']} of {c['compared']}''':>26s} | {o['compared']:18d} {num(100 * o['difference'], 11, 1)}")

    print(f"\nSCORECARD 2, REMEMBERS - the same share in the {WINDOW} moves that start {LATE} moves after the first meeting (lives that last that long); 'kept': lives still on the learner side of the brain's not-yet-met share")
    print(f"{head} {'poison: lives':>14s} {'late share':>11s} {'same lives, early':>18s} {'kept':>12s} | {'food: lives':>12s} {'late share':>11s} {'same lives, early':>18s} {'kept':>12s}")
    for n, s in rows:
        c, d = R[n][s]["card"]["remembers poison"], R[n][s]["card"]["remembers food"]
        print(f"{lab(n, s)} {c['lives']:14d} {num(c['late'], 11, 1, True)} {num(c['early_same_lives'], 18, 1, True)} {f'''{c['kept_lives']} of {c['lives']}''':>12s} | "
              f"{d['lives']:12d} {num(d['late'], 11, 1, True)} {num(d['early_same_lives'], 18, 1, True)} {f'''{d['kept_lives']} of {d['lives']}''':>12s}")

    print(f"\nSCORECARD 3, IMPROVES - lives of at least {LATE_END} moves: meals (food + bonus) and hurts (poison + bites) per 100 moves, moves 0-{EARLY_END} against moves {LATE_START}-{LATE_END} of the same life")
    print(f"{head} {'lives':>6s} {'meals early':>12s} {'late':>6s} {'lives with more meals late':>27s} {'hurts early':>12s} {'late':>6s} {'lives with fewer hurts late':>28s}")
    for n, s in rows:
        c = R[n][s]["card"]["improves"]
        print(f"{lab(n, s)} {c['lives']:6d} {num(c['meals_early'], 12, 2)} {num(c['meals_late'], 6, 2)} {f'''{c['meals_better']} of {c['lives']}''':>27s} "
              f"{num(c['hurts_early'], 12, 2)} {num(c['hurts_late'], 6, 2)} {f'''{c['hurts_better']} of {c['lives']}''':>28s}")

    print(f"\nSCORECARD 4, ONE-TRIAL - after its first poison, how many MORE poisons the snake eats before its next {MEALS} good meals (lives that get that far; lower is better), and the same brain with its memory off")
    print(f"{head} {'lives that met poison':>22s} {'lives measured':>15s} {'more poisons':>13s} {'lives with none':>16s} | {'memory OFF: lives measured':>27s} {'more poisons':>13s}")
    for n, s in rows:
        c, o = R[n][s]["card"]["one trial"], R[n][s]["off"]["card"]["one trial"]
        print(f"{lab(n, s)} {c['met']:22d} {c['lives']:15d} {num(c['more_poisons'], 13, 2)} {f'''{c['none']} of {c['lives']}''':>16s} | {o['lives']:27d} {num(o['more_poisons'], 13, 2)}")

    print("\nPER BRAIN - each seed's score, then the mean of the seeds ('-': no seed had a life to measure)")
    print(f"  {'brain':32s} {'moves lived, seed 0 / 1 / 2':>28s} {'mean':>6s} {'food, seed 0 / 1 / 2':>22s} {'mean':>6s} {'poison':>7s} {'bites':>6s} | {'learns poison':>14s} {'learns food':>12s} | "
          f"{'meals early -> late':>20s} | {'one-trial':>10s} {'memory off':>11s} | {'change at the end of training':>30s}")
    for n in names:
        seeds = sorted(R[n])
        m = lambda f: mean([f(R[n][s]) for s in seeds])
        slope = mean([curve(saved["history"][f"{n}, seed {s}"]["best"])[2] for s in seeds])
        print(f"  {n:32s} {' / '.join(f'''{R[n][s]['life']:.0f}''' for s in seeds):>28s} {m(lambda r: r['life']):6.0f} "
              f"{' / '.join(f'''{R[n][s]['food']:.1f}''' for s in seeds):>22s} {m(lambda r: r['food']):6.1f} {m(lambda r: r['poison']):7.2f} {m(lambda r: r['bites']):6.1f} | "
              f"{num(m(lambda r: 100 * r['card']['learns poison']['difference']), 14, 1)} {num(m(lambda r: 100 * r['card']['learns food']['difference']), 12, 1)} | "
              f"{num(m(lambda r: r['card']['improves']['meals_early']), 12, 2)} -> {num(m(lambda r: r['card']['improves']['meals_late']), 4, 2)} | "
              f"{num(m(lambda r: r['card']['one trial']['more_poisons']), 10, 2)} {num(m(lambda r: r['off']['card']['one trial']['more_poisons']), 11, 2)} | {slope:+30.0f}")
    agree = sum(R[n][s]["same"] for n, s in rows)
    print(f"\nTHE FAST COPY (the one evolution ran on) AGAINST THE REAL NEURON: the same life in {agree} of {len(rows) * TEST_GAMES} games ({len(rows)} brains x {TEST_GAMES} games)")
    doc = {"generations": gens, "settings": dict(population=P, kept=ELITE, games=G, train_moves=TRAIN_MOVES, ticks=TICKS, scale=SCALE, workers=WORKERS),
           "test": dict(games=TEST_GAMES, moves=TEST_MOVES, seed=TEST_SEED), "hand rule": hr,
           "brains": {n: dict(neurons=neurons(ARMS[n]), allowed=allowed(ARMS[n]), ticks=ticks_of(n), sections=ARMS[n]) for n in names},
           "history": saved["history"], "scores": {n: {str(s): r for s, r in v.items()} for n, v in R.items()}}
    (HERE / "results.json").write_text(json.dumps(doc, indent=1))
    print("-> results.json")


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "evolve"
    at = HERE / "models" / "champions.pt"
    at.parent.mkdir(exist_ok=True)
    if mode == "evolve":
        gens = int(sys.argv[2]) if len(sys.argv) > 2 else GENS
        only = sys.argv[3] if len(sys.argv) > 3 else MAIN
        saved, t0 = torch.load(at) if only != MAIN and at.exists() else {"brains": {}, "history": {}}, time.time()
        saved["sections"] = ARMS
        jobs = [(n, s, gens) for s in SEEDS for n in ARMS if n[0] in only]
        with Pool(WORKERS) as pool:
            for name, seed, br, hist in pool.imap_unordered(evolve, jobs, 1):
                saved["brains"].setdefault(name, {})[seed] = br
                saved["history"][f"{name}, seed {seed}"] = hist
                torch.save(saved, at)
                print(f"  evolved {name}, seed {seed} ({hist['seconds']:.0f} s; {time.time() - t0:.0f} s since the start)", file=sys.stderr, flush=True)
    elif mode == "check":
        check()
        sys.exit()
    else:
        assert mode == "score", __doc__
    score(torch.load(at))
