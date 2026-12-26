"""
GAMES: WORM, EPISODE 4 - THE PREDATOR WORLD WITH A ONE-SHOT MEMORY

Episode 3's world and brain, plus one new part: a MEMORY the snake writes to after a single experience.
    4 slots, one per tone. When a move gives or takes 10 health or more (a meal, poison, a bite - not a bump), the
    slot of the tone that was LOUDEST just before is overwritten with how that felt: (health change / 30), kept to
    -1 .. +1. One experience writes it; a later, different experience overwrites it.
    The memory is read back as 3 extra senses: "what I remember of the sounds on my left" and "on my right" (each
    tone's loudness times its remembered value, added up), and "what I remember of the colour straight ahead".
So the association is made by the memory, in one go. Evolution has to find out how to use those three senses; it is
never told which thing is which. "Memory" brains have the memory switched on; "fixed" brains get the same 20 senses
with the three memory senses always 0 (the control).
The memory is a part of the snake's body here, written by a hand-made rule; it is not inside universal_neuron.py.

The rest of this description is episode 3's:
A SNAKE, A PREDATOR, AND A BODY THAT LIVES LONG ENOUGH TO LEARN

Episode 2's 19-neuron worm brain and 64 x 64 grid, changed so that the snake survives its mistakes and can learn
from them. ONLY HUNGER KILLS: health starts at 100, drops 0.25 every move, and the snake dies at 0.
Everything else hurts, and no hurt can take health below 5:
    food      fills health up to 90, grows 1.   Always one on the grid.
    bonus     fills health up to 110, grows 2.  Appears every 150 moves and is gone 70 moves later.
    poison    health -30 and the snake cannot move for 10 moves.  Always one on the grid.
    wall or own body   bumping into it costs 5 health and the snake stays where it is (it used to die).
    PREDATOR  a slow hunter: it steps one cell toward the snake's head every 3rd move. When it is next to the head it
              bites: health -20. After a bite it rests for 40 moves, then hunts again. It never kills.

The four things (food, bonus, poison, predator) are dealt four colours and four tones at random every game: red,
blue, purple (red + blue) and yellow (red + green); low, middle, high and top. So nothing - not even the predator -
means anything until the snake has met it.

THE SENSES - 17 analogue numbers
    1 eye, 4      looks straight ahead: the light of the first thing in that line as red / green / blue / white,
                  dimmer with distance, 1 / (1 + distance / 8). Own body = green, wall = white.
    2 ears, 4 each  left and right of the head: how loud each tone is, 1 / (1 + distance / 8); the ear on the
                  thing's side hears it up to 4 x louder. Ahead and behind sound the same.
    2 whiskers    how near the first wall or body is to the left / right: 1 / distance
    3 inside      health / 100; how much health the last move gave / 50; how much it took / 50 (a meal, poison,
                  a bite or a bump)

LEARNING DURING LIFE ("plastic" brains): as in episode 2. A sense-to-inter synapse may keep a decimal amount beside
its -1 / 0 / +1 weight; what the last move gave or took pushes it up or down, for synapses that were busy just
before. "Fixed" brains cannot change a weight. The rule runs beside the real neuron (see episode 2).

WHAT IS SELECTED: moves lived (ties: mean health). Nothing else.

Evolution runs on a batched copy of the neuron's equation. EVERY NUMBER PRINTED is measured by the real Universal
neuron (board.py) on 200 games the evolution never saw, with the count of games where the two give the same life.

    python3 "labs/games-worm/ep04_snake_memory/memory.py"          # evolve + score
    python3 "labs/games-worm/ep04_snake_memory/memory.py" score    # score the saved brains again
    python3 "labs/games-worm/ep04_snake_memory/memory.py" watch    # watch running evolutions, live
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "perceptron"))
from board import Board  # noqa: E402

S, E, INTER, COMMAND, H = 64, 20, 12, 6, 19
MOTOR = H - 1
S_IN = S_REC = 1.5
TAUS = (0.05, 1.0, 4.0, 16.0, 64.0, 256.0)           # neuron time constants, ticks; 0.05 = no leak to speak of
RATES, FADES = (0.25, 0.5, 1.0, 2.0), (0.0, 0.5, 0.8, 0.9)
EVERY, LASTS, FADE = 150, 70, 8.0
HEALTH, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0       # the predator, a bump, and the level no hurt can go below
COLOURS = ["red", "blue", "purple", "yellow"]
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 200, 1500
TEST_GAMES, TEST_MOVES, SWAP_AT, TEST_SEED, PICK_SEED = 200, 6000, 2000, 999_983, 555_557
SWAP_EVERY = 600                                     # the "colours swap" world: food and poison trade colours every 600 moves
TALK = {"level": ("steady band", "subtract"), "spikes": ("signed", "subtract"), "spikes, emptied": ("signed", "empty")}
ROUND1 = [("instant", "memory", "level", 4, "steady"), ("capacitor", "memory", "level", 4, "steady"), ("instant", "fixed", "level", 4, "steady")]
STRONG, FULL = 10.0, 30.0                            # a health change this big is remembered; this big counts as -1 or +1
ROUND2 = [("capacitor", "plastic", t, k, "steady") for t in TALK for k in (4, 16) if (t, k) != ("level", 4)]
ROUND3 = []


def key(cfg):
    body, learning, talk, ticks, world = cfg
    return f"{learning}, {body}, {talk}, {ticks} ticks" + (", colours swap" if world == "swaps" else "")


def masks():
    mi, mr = torch.zeros(H, E), torch.zeros(H, H)
    mi[:INTER] = 1
    mr[INTER:INTER + COMMAND, :INTER + COMMAND] = 1
    mr[MOTOR, INTER:INTER + COMMAND] = 1
    return mi, mr


class Games:
    def __init__(self, n, seed, copies=1, swap_at=None, swap_every=None, memory=False):
        g = torch.Generator().manual_seed(seed)
        u = n // copies
        rep = lambda t: t.repeat(copies, *([1] * (t.dim() - 1)))
        self.seq = rep(torch.randint(0, S * S, (u, 700), generator=g))
        self.bseq = rep(torch.randint(0, S * S, (u, 200), generator=g))
        self.dir = rep(torch.randint(0, 4, (u,), generator=g))
        self.colour = rep(torch.rand(u, 4, generator=g).argsort(1))   # colour[game, thing]: 0 red, 1 blue, 2 purple, 3 yellow
        self.hunter = rep(torch.randint(0, S * S, (u,), generator=g))  # the predator's cell
        self.n, self.ar, self.swap_at, self.swap_every, self.phase = n, torch.arange(n), swap_at, swap_every, 0
        self.stamp = torch.full((n, S * S), -10 ** 9)                 # the snake's own move count when it entered a cell
        self.r, self.c = torch.full((n,), S // 2), torch.full((n,), S // 2)
        self.stamp[:, (S // 2) * S + S // 2] = 0
        z = lambda *s: torch.zeros(n, *s, dtype=torch.long)
        self.t, self.own, self.length, self.ptr, self.stuck, self.since = 0, z(), z() + 3, z(), z(), z()
        self.count, self.offered, self.life, self.eats = z(3), z() + 1, z(), z()
        self.mem_on, self.memory, self.loudest = memory, torch.zeros(n, 4, dtype=torch.float64), z()   # one remembered value per tone
        self.rest, self.hurt, self.lived = z(), z(3, 2), z(3)         # [first 500 moves, 500-1,500, later] x [bites, bumps]; moves alive in each
        self.by_order = z(2, 3, 2)                 # [before / after the swap] x eats [1st, 2nd-3rd, later] x [good, poison]
        self.health = torch.full((n,), HEALTH, dtype=torch.float64)
        self.felt, self.health_sum = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        self.alive, self.taken = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        self.food = self._place(self.alive, z())
        self.poison = self._place(self.alive, z())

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
        if (self.swap_at and self.t == self.swap_at) or (self.swap_every and self.t and self.t % self.swap_every == 0):   # food and poison trade colours
            self.colour = self.colour[:, [2, 1, 0]]
            self.phase, self.eats = 1, torch.zeros_like(self.eats)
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
            self.offered += self.alive
        self.own += go
        self.r, self.c = torch.where(go, r, self.r), torch.where(go, c, self.c)
        self.stamp[self.ar[go], idx[go]] = self.own[go]
        cells, there = self.items()
        e = go[:, None] & there[:, :3] & (cells[:, :3] == idx[:, None])    # (n, 3): ate food / bonus / poison
        k = torch.where(self.eats == 0, 0, torch.where(self.eats < 3, 1, 2))
        self.by_order[self.ar, self.phase, k, 0] += e[:, 0].long() + e[:, 1].long()
        self.by_order[self.ar, self.phase, k, 1] += e[:, 2]
        self.eats += e.sum(1)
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
        self.felt = h - old                                           # what this move gave or took; sensed on the next move
        if self.mem_on:                                               # one experience overwrites that tone's slot
            strong = self.felt.abs() >= STRONG
            self.memory[self.ar[strong], self.loudest[strong]] = (self.felt[strong] / FULL).clamp(-1, 1)
        self.health = h - DECAY
        self.stuck = torch.where(e[:, 2], STUCK, (self.stuck - 1).clamp(min=0))
        self.since = torch.where(e[:, 0] | e[:, 1], 0, self.since + 1)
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
    """the plastic synapses of n brains x g games each. base, mask: (n, 1, INTER, E); rate, fade: (n, 1, 1, 1)."""
    def __init__(self, pop, games):
        n = pop["thr"].shape[0]
        self.base = pop["win"][:, None, :INTER].double()
        self.mask = pop["plastic"][:, None].double()
        self.rate = torch.tensor(RATES, dtype=torch.float64)[pop["rate"]].view(n, 1, 1, 1) * (pop["rate"] >= 0).view(n, 1, 1, 1)
        self.fade = torch.tensor(FADES, dtype=torch.float64)[pop["fade"]].view(n, 1, 1, 1)
        self.on = bool((pop["rate"] >= 0).any())
        self.acc = torch.zeros(n, games, INTER, E, dtype=torch.float64)
        self.trace = torch.zeros_like(self.acc)

    def weights(self):                                                # (n, g, INTER, E), each -1 / 0 / +1
        return (self.base + self.acc).round().clamp(-1, 1) if self.on else self.base

    def learn(self, x, z, felt):
        """x (n, g, E) senses, z (n, g, INTER) inter outputs this move, felt (n, g) health the last meal gave or took."""
        if self.on:
            self.acc = (self.acc + self.rate * (felt / 50)[..., None, None] * self.trace * self.mask).clamp(-2, 2)
            self.trace = self.fade * self.trace + z[..., :, None] * x[..., None, :]


def play_batched(pop, games_each, seed, max_moves, cfg):
    _, _, talk, ticks, world = cfg
    spikes, empty = TALK[talk][0] == "signed", TALK[talk][1] == "empty"
    n = pop["thr"].shape[0]
    gm = Games(n * games_each, seed, copies=n, memory=cfg[1] == "memory")
    pl = Plastic(pop, games_each)
    leak = torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[pop["tau"]][:, None]
    thr, bias = pop["thr"][:, None], pop["bias"][:, None]
    wr = pop["wrec"].double() * S_REC
    v = torch.zeros(n, games_each, H, dtype=torch.float64)
    z = torch.zeros_like(v)
    drive = torch.zeros_like(v)
    for _ in range(max_moves):
        x = gm.senses().view(n, games_each, E)
        drive[..., :INTER] = S_IN * torch.einsum("pghe,pge->pgh", pl.weights().expand(n, games_each, INTER, E), x)
        motor = 0
        for _ in range(ticks):
            v = leak * v + (1 - leak) * (drive + torch.einsum("phk,pgk->pgh", wr, z) + bias)
            z = (v > thr).double() - (v < -thr).double()
            if spikes:
                v = v * (1 - z.abs()) if empty else v - z * thr
            motor = motor + z[..., MOTOR]
        pl.learn(x, z[..., :INTER], gm.felt.view(n, games_each))
        gm.step(motor.sign().long().view(-1))
        if not gm.alive.any():
            break
    return gm.life.view(n, games_each).double(), gm.health_sum.view(n, games_each)


def evolve(job):
    cfg, seed, gens = job
    torch.set_num_threads(1)
    capacitor, plastic = cfg[0] == "capacitor", cfg[1] == "plastic"
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks()
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    pop = dict(win=rt(P, H, E) * mi.long(), wrec=rt(P, H, H) * mr.long(), thr=torch.ones(P, H, dtype=torch.float64),
               bias=torch.zeros(P, H, dtype=torch.float64),
               tau=ri(len(TAUS), P, H) if capacitor else torch.zeros(P, H, dtype=torch.long),
               plastic=ri(2, P, INTER, E) if plastic else torch.zeros(P, INTER, E, dtype=torch.long),
               rate=ri(len(RATES), P) if plastic else torch.full((P,), -1), fade=ri(len(FADES), P))
    hist = []
    live = HERE / "progress" / f"{key(cfg)}, seed {seed}.jsonl"                # one line per generation, for `learns.py watch`
    live.parent.mkdir(exist_ok=True)
    live.write_text("")
    for gen in range(gens):
        life, hsum = play_batched(pop, G, 1000 * seed + gen, TRAIN_MOVES, cfg)
        with live.open("a") as f:
            f.write(json.dumps(dict(gen=gen + 1, of=gens, best=float(life.mean(1).max()), mean=float(life.mean()),
                                    health=float((hsum.sum(1) / life.sum(1).clamp(min=1)).max()))) + "\n")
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
    i = int(play_batched(best, 64, PICK_SEED, 3000, cfg)[0].mean(1).argmax())
    return cfg, seed, {k: t[i] for k, t in best.items()}, hist


# ------------------------------------------------------------------------------- the real neuron, for every number
def board_of(br, cfg):
    out, reset = TALK[cfg[2]]
    neurons = {}
    for i in range(H):
        w = {f"s{e}": int(br["win"][i, e]) for e in range(E) if br["win"][i, e] != 0}
        w.update({f"n{k}": int(br["wrec"][i, k]) for k in range(H) if br["wrec"][i, k] != 0})
        if i < INTER:
            w[f"p{i}"] = 1                                            # what this neuron's plastic synapses add or remove
        neurons[f"n{i}"] = dict(w=w, thr=float(br["thr"][i]), bias=float(br["bias"][i]), tau=TAUS[int(br["tau"][i])])
    return Board([f"s{e}" for e in range(E)] + [f"p{i}" for i in range(INTER)], neurons, out=out, s_in=S_IN, s_rec=S_REC, reset=reset)


TRACKED = ["health"] + [f"{thing} is {c}" for thing in ("food", "poison", "the predator") for c in COLOURS] + \
          ["bonus on the grid", "moves since a meal", "cannot move", "predator within 8 cells", "predator resting"]


def play_real(br, cfg, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, swap_at=None, probe=False):
    gm = Games(games, seed, memory=bool(cfg) and cfg[1] == "memory")
    if br is None:
        for _ in range(max_moves):
            gm.senses()                                               # the hand rule does not use them; the memory needs the loudest tone
            gm.step(hand_rule(gm))
            if not gm.alive.any():
                break
        return gm
    bd = board_of(br, cfg).start(games)
    pop = {k: t[None] for k, t in br.items()}
    pl = Plastic(pop, games)
    gm.rec = []
    for move in range(max_moves):
        x = gm.senses()
        w = pl.weights()
        extra = torch.einsum("ghe,ge->gh", (w - pl.base)[0].expand(games, INTER, E), x)
        feed = {f"s{e}": x[:, e] for e in range(E)} | {f"p{i}": extra[:, i] for i in range(INTER)}
        motor = 0
        for _ in range(cfg[3]):
            z = bd.tick(feed)
            motor = motor + z[f"n{MOTOR}"]
        zi = torch.stack([z[f"n{i}"] for i in range(INTER)], 1)
        if probe and move % 10 == 0:
            there = gm.items()[1][:, 1]
            near = (gm.hunter // S - gm.r).abs() + (gm.hunter % S - gm.c).abs() <= 8
            var = [gm.health] + [gm.colour[:, i] == c for i in (0, 2, 3) for c in range(4)] + \
                  [there, gm.since.clamp(max=400), gm.stuck > 0, near, gm.rest > 0]
            cmd = torch.stack([z[f"n{i}"] for i in range(INTER, INTER + COMMAND)], 1)
            gm.rec.append((cmd[gm.alive], torch.stack([t.double() for t in var], 1)[gm.alive]))
        pl.learn(x[None], zi[None], gm.felt[None])
        gm.step(motor.sign().long())
        if not gm.alive.any():
            break
    gm.changed = float(((pl.weights() != pl.base) & (pl.mask > 0)).sum((2, 3)).double().mean()) if pl.on else 0.0
    return gm


def watch():
    """evolution, live: every run's generation, its best snake's moves lived now, and the best so far."""
    import os
    while True:
        rows = []
        for f in sorted((HERE / "progress").glob("*.jsonl")):
            lines = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
            if lines:
                best = [l["best"] for l in lines]
                step = max(1, len(best) // 40)
                curve = "".join(" .:-=+*#%@"[min(9, int(9 * (max(best[i:i + step]) - 400) / (TRAIN_MOVES - 400)))] if max(best[i:i + step]) > 400 else " "
                                for i in range(0, len(best), step))
                rows.append(f"  {f.stem:58s} {lines[-1]['gen']:4d} / {lines[-1]['of']:<4d} {best[-1]:7.0f} {max(best):7.0f} {lines[-1]['mean']:7.0f}   |{curve:<41s}|")
        os.system("clear")
        print(f"EVOLUTION, LIVE - moves lived in training games (of {TRAIN_MOVES}; a snake that never eats lives 400 at most)   {time.strftime('%H:%M:%S')}")
        print(f"  {'run':58s} {'generation':>11s} {'best now':>8s} {'best yet':>8s} {'average':>8s}   best over the generations (blank = no better than never eating)")
        print("\n".join(rows) if rows else "  no run has started yet")
        time.sleep(2)


def stats(gm):
    f = lambda t: float(t.double().mean())
    o = gm.by_order.sum(0).double()                                   # [phase, order, good / poison]
    share = [[float(o[p, k, 1] / o[p, k].sum()) if o[p, k].sum() else float("nan") for k in range(3)] for p in range(2)]
    per = (1000 * gm.hurt.sum(0).double() / gm.lived.sum(0).double().clamp(min=1)[:, None]).tolist()      # per 1,000 moves alive
    return dict(life=f(gm.life), health=float((gm.health_sum / gm.life.clamp(min=1)).mean()), food=f(gm.count[:, 0]),
                bonus=f(gm.count[:, 1]), poison=f(gm.count[:, 2]), poison_share=share, still_alive=int(gm.alive.sum()),
                bites=[r[0] for r in per], bumps=[r[1] for r in per], alive_moves=gm.lived.sum(0).tolist(),
                remembered=[float(gm.memory.gather(1, gm.colour[:, i:i + 1]).mean()) for i in range(4)])


def hurts(st):
    return ("bites per 1,000 moves, first 500 / 500-1,500 / later: " + " / ".join(f"{v:5.1f}" for v in st["bites"]) +
            "    bumps: " + " / ".join(f"{v:6.1f}" for v in st["bumps"]) +
            "    remembered at the end, food / bonus / poison / predator: " + " / ".join(f"{v:+.2f}" for v in st["remembered"]))


def pct(v):
    return " / ".join("  - " if x != x else f"{100 * x:3.0f}%" for x in v)


def tracks(gm):
    """for each command neuron: the thing its output follows most closely (correlation over the recorded moves)."""
    cmd, var = torch.cat([a for a, _ in gm.rec]), torch.cat([b for _, b in gm.rec])
    out = []
    for i in range(COMMAND):
        r = [float(torch.corrcoef(torch.stack([cmd[:, i], var[:, j]]))[0, 1]) if cmd[:, i].std() > 0 and var[:, j].std() > 0 else 0.0
             for j in range(len(TRACKED))]
        j = max(range(len(TRACKED)), key=lambda q: abs(r[q]))
        out.append((TRACKED[j], r[j]) if abs(r[j]) > 0 else ("its output never changes", 0.0))
    return out


def score(cfgs, out="results.json"):
    saved = torch.load(HERE / "models" / "champions.pt")
    R = {"history": saved["history"]}
    print(f"per game, mean of {TEST_GAMES} games the evolution never saw (at most {TEST_MOVES} moves), real Universal neurons")
    head = (f"  {'brain':42s} {'seed':>4s} {'moves lived':>11s} {'health':>7s} {'food':>6s} {'bonus':>6s} {'poison':>7s}   "
            f"{'poison share of meals: 1st / 2nd-3rd / later':>44s} {'synapses changed':>17s}   batched copy agrees")
    print(head)
    st = stats(play_real(None, ROUND1[0]))
    R["hand rule"] = st
    print(f"  {'hand rule (is told what each item is)':42s} {'-':>4s} {st['life']:11.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} "
          f"{st['poison']:7.2f}   {pct(st['poison_share'][0]):>44s}")
    print(" " * 48 + hurts(st))
    best = {}
    for cfg in cfgs:
        for seed, br in sorted(saved.get(key(cfg), {}).items()):
            gm = play_real(br, cfg)
            st = stats(gm)
            fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES, cfg)[0][0]
            st["same"], st["changed"] = int((fast == gm.life).sum()), gm.changed
            st["plastic_synapses"], st["rate"] = int(br["plastic"].sum()), RATES[int(br["rate"])] if br["rate"] >= 0 else 0
            st["fade"], st["taus"] = FADES[int(br["fade"])], {str(t): int((br["tau"] == i).sum()) for i, t in enumerate(TAUS)}
            R[f"{key(cfg)}, seed {seed}"] = st
            print(f"  {key(cfg):42s} {seed:4d} {st['life']:11.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f}   "
                  f"{pct(st['poison_share'][0]):>44s} {st['changed']:6.1f} of {st['plastic_synapses']:3d}      {st['same']} of {TEST_GAMES}")
            print(" " * 48 + hurts(st), flush=True)
            if key(cfg) not in best or st["life"] > best[key(cfg)][1]:
                best[key(cfg)] = (seed, st["life"], br, cfg)
    for name, (seed, _, br, cfg) in best.items():
        R[f"tracks {name}"] = tracks(play_real(br, cfg, probe=True))
    print("WHAT THE COMMAND NEURONS FOLLOW - the thing each one's output matches best, and how closely (-1 to +1), the best seed of each brain")
    for name in best:
        print(f"  {name}: " + ";  ".join(f"{what} {r:+.2f}" for what, r in R[f"tracks {name}"]))
    (HERE / out).write_text(json.dumps(R, indent=1))
    print("->", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "learn"
    if mode == "watch":
        watch()
    rounds = {"learn": ROUND1, "talk": ROUND2}
    if mode in rounds:
        gens = int(sys.argv[2]) if len(sys.argv) > 2 else GENS         # a short trial run:  learns.py learn <generations>
        saved = torch.load(HERE / "models" / "champions.pt") if (HERE / "models" / "champions.pt").exists() else {"history": {}}
        t0 = time.time()
        with Pool(4) as pool:
            jobs = [(cfg, s, gens) for cfg in rounds[mode] for s in (0, 1, 2)]
            for cfg, seed, br, hist in pool.imap_unordered(evolve, jobs):
                saved.setdefault(key(cfg), {})[seed] = br
                saved["history"][f"{key(cfg)}, seed {seed}"] = hist
                print(f"evolved {key(cfg)}, seed {seed}: best snake's mean moves lived in training (of {TRAIN_MOVES}), generation 1 / {gens // 2} / {gens}: "
                      f"{hist[0]:.0f} / {hist[gens // 2 - 1]:.0f} / {hist[-1]:.0f}   ({time.time() - t0:.0f} s)", flush=True)
                torch.save(saved, HERE / "models" / "champions.pt")
    score(rounds.get(mode, ROUND1 + ROUND2 + ROUND3), "results.json" if mode in ("learn", "score") else f"results_{mode}.json")
