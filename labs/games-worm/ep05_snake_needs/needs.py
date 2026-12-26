"""
GAMES: WORM, EPISODE 5 - THE NEEDS WORLD: TWO RESERVES, A POND, AND THE QUESTION OF GOALS AND PERSONALITY

Episode 4's world and brain (memory.py), changed so that the snake has TWO needs that pull in different directions.
The experiment asks two things the earlier worlds could not show:
    (a) GOAL CHANGING within one life: does the snake switch what it is after as its inner needs change?
    (b) PERSONALITY: do individuals with the SAME brain differ in a lasting way, because of what happened to them?

THE WORLD - a snake on a 64 x 64 grid
    TWO RESERVES: ENERGY and WATER. Each starts at 100 and drops 0.25 every move. The snake dies when either
    reaches 0. Nothing else kills, and no hurt can take energy below 5.
    food      fills energy up to 90, grows 1.   Always one on the grid.
    bonus     fills energy up to 110, grows 2.  Appears every 150 moves and is gone 70 moves later.
    poison    energy -30 and the snake cannot move for 10 moves.  Always one on the grid.
    wall or own body   bumping into it costs 5 energy and the snake stays where it is.
    PREDATOR  steps one cell toward the snake's head every 3rd move; next to the head it bites: energy -20. After a
              bite it rests for 40 moves. It never kills.
    POND      one per game, at a fixed cell for the whole game (dealt from the game's seed). Stepping onto it sets
              water to 100. It is never used up and the snake may cross it freely.

The five things (food, bonus, poison, predator, pond) are dealt five colours and five tones at random every game:
red, blue, purple (red + blue), yellow (red + green), cyan (green + blue). Nothing means anything until met.

THE SENSES - 23 analogue numbers
    1 eye, 4      straight ahead: the light of the first thing in that line as red / green / blue / white, dimmer
                  with distance, 1 / (1 + distance / 8). Own body = green, wall = white. Two things on one cell show
                  the first one's colour, in the order food, bonus, poison, predator, pond.
    2 ears, 5 each  left and right of the head: how loud each tone is (as memory.py).
    2 whiskers    how near the first wall or body is to the left / right: 1 / distance
    4 inside      energy / 100; water / 100; what the last move gave / 50; what it took / 50. "Gave" and "took" are
                  the two signs of ONE number: the change in energy plus water that a meal, a drink, poison, a bite or
                  a bump caused on that move (not the steady drop).
    3 recall      from a 5-slot memory, one slot per tone: a move that gives or takes 10 or more in total overwrites
                  the slot of the tone that was LOUDEST just before with (change / 30), kept to -1 .. +1. Read back as
                  "what I remember of the sounds on my left", "on my right", and "of the colour straight ahead".
    (Decided here: the task's list of senses adds up to 23, not the 24 its heading said; 23 are built.)

THE BRAIN - the 19-neuron worm brain of the earlier episodes: 12 inter, 6 command, 1 motor, weights -1 / 0 / +1,
"steady band" outputs, 4 ticks a move. Kinds: "memory" (the memory is written to) and "fixed" (the same 23 senses, the
memory never written, so the 3 recall senses stay 0), with no-leak ("instant") neurons or "capacitor" neurons whose
leak is evolved. No synapse can change during life in any of them.

WHAT IS SELECTED: moves lived; ties by min(energy, water) over the life (added up, as memory.py adds health).

THE MEASURES (all from the real neuron; see need_following, personality, twins, after_event below)
    1 GOAL FOLLOWS NEED   does the share of moves closing in on the pond / on the food change with energy - water?
    1b THE NEED SET BY HAND (added here): measure 1 cannot tell "the need steers the snake" from "what the snake did
                          caused the need" - a player that changes target by the clock scores high on it. So the same
                          life is forked: made thirsty in one copy and hungry in the other, and the two are compared.
    2 PERSONALITY         are "boldness" and "roaming" repeatable within a life, beyond what the map decides?
    3 AFTER AN EVENT      does behaviour toward poison / food change after the first meeting, against lives of the
                          same brain that have not met it yet?

Evolution runs in the Rust engine (engine/, game kind 3; score_engine.py) or on the batched copy here. EVERY NUMBER
PRINTED is measured by the real Universal neuron (board.py) on games the evolution never saw, with the count of games
where the batched copy gives the same life.

    python3 labs/games-worm/ep05_snake_needs/needs.py check        # batched copy = real neuron, game for game
    python3 labs/games-worm/ep05_snake_needs/needs.py learn [gens] # evolve in Python (slow) + score
    python3 labs/games-worm/ep05_snake_needs/needs.py score        # score the saved brains again
"""
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "perceptron"))
from board import Board  # noqa: E402

S, E, INTER, COMMAND, H, TICKS = 64, 23, 12, 6, 19, 4
MOTOR = H - 1
S_IN = S_REC = 1.5
TAUS = (0.05, 1.0, 4.0, 16.0, 64.0, 256.0)           # neuron time constants, ticks; 0.05 = no leak to speak of
EVERY, LASTS, FADE = 150, 70, 8.0
FULL_TANK, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0       # the predator, a bump, and the level no hurt can take energy below
THINGS = ["food", "bonus", "poison", "predator", "pond"]
COLOURS = ["red", "blue", "purple", "yellow", "cyan"]
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 200, 1500
TEST_GAMES, TEST_MOVES, TEST_SEED, PICK_SEED = 200, 6000, 999_983, 555_557
STRONG, FULL = 10.0, 30.0                            # a change this big is remembered; this big counts as -1 or +1
NEVER = 10 ** 9                                      # "has not happened in this life"
ROUND1 = [("instant", "memory"), ("capacitor", "memory"), ("instant", "fixed")]
GAP_EDGES = (-30.0, -10.0, 10.0, 30.0)               # measure 1: bins of energy - water
GAP_NAMES = ["below -30 (hungry)", "-30 to -10", "-10 to 10", "10 to 30", "above 30 (thirsty)"]
WINDOWS, LONG_LIFE = ((300, 900), (900, 1500)), 1500  # measure 2: the two windows of a life that lasts 1,500 moves
TWIN_GAMES, TWIN_SEED, JITTER_MOVES, JITTER_P, JITTER_SEEDS = 100, 777_781, 200, 0.3, (31, 32)
AFTER, MARGIN = (45, 195), 200                       # measure 3: moves [e + 45, e + 195]; "not met yet" = 200 moves before
CLOCK = 150                                          # the clock player changes its target every 150 moves
SET_AT, SET_FOR, SET_HIGH, SET_LOW = (300, 900), 80, 80.0, 20.0   # measure 1b: at these moves the reserves are set by hand, and watched for 80 moves


def key(cfg):
    return f"{cfg[1]}, {cfg[0]}"


def masks():
    mi, mr = torch.zeros(H, E), torch.zeros(H, H)
    mi[:INTER] = 1
    mr[INTER:INTER + COMMAND, :INTER + COMMAND] = 1
    mr[MOTOR, INTER:INTER + COMMAND] = 1
    return mi, mr


class Games:
    def __init__(self, n, seed, copies=1, memory=False, track=False):
        g = torch.Generator().manual_seed(seed)
        u = n // copies
        rep = lambda t: t.repeat(copies, *([1] * (t.dim() - 1)))
        self.seq = rep(torch.randint(0, S * S, (u, 700), generator=g))
        self.bseq = rep(torch.randint(0, S * S, (u, 200), generator=g))
        self.dir = rep(torch.randint(0, 4, (u,), generator=g))
        self.colour = rep(torch.rand(u, 5, generator=g).argsort(1))   # colour[game, thing]: 0 red, 1 blue, 2 purple, 3 yellow, 4 cyan
        self.hunter = rep(torch.randint(0, S * S, (u,), generator=g))  # the predator's cell
        self.pond = rep(torch.randint(0, S * S, (u,), generator=g))    # the pond's cell, for the whole game
        self.n, self.ar = n, torch.arange(n)
        self.stamp = torch.full((n, S * S), -10 ** 9)                 # the snake's own move count when it entered a cell
        self.r, self.c = torch.full((n,), S // 2), torch.full((n,), S // 2)
        self.stamp[:, (S // 2) * S + S // 2] = 0
        z = lambda *s: torch.zeros(n, *s, dtype=torch.long)
        self.t, self.own, self.length, self.ptr, self.stuck, self.rest = 0, z(), z() + 3, z(), z(), z()
        self.count, self.bites, self.bumps, self.life = z(4), z(), z(), z()     # count: food, bonus, poison, drinks
        self.mem_on, self.memory, self.loudest = memory, torch.zeros(n, 5, dtype=torch.float64), z()   # one remembered value per tone
        self.energy = torch.full((n,), FULL_TANK, dtype=torch.float64)
        self.water = torch.full((n,), FULL_TANK, dtype=torch.float64)
        self.felt, self.need_sum = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        self.alive, self.taken = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        self.first = torch.full((n, 3), NEVER)                        # the move of the first food, first poison, first drink
        self.track, self.log = track, []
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
        """-> cells (n, 5) and which are on the grid now (n, 5), for food / bonus / poison / predator / pond."""
        there, yes = (LASTS - self.t % EVERY > 0) & ~self.taken, self.alive | True
        cells = torch.stack([self.food, self.bseq[self.ar, (self.t // EVERY) % 200], self.poison, self.hunter, self.pond], 1)
        return cells, torch.stack([yes, there, yes, yes, yes], 1)

    def _ray(self, rel, items=None):
        """look along a line from the head -> (distance to the first thing, is it body, which item (n, 5) or None)."""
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

    def _far(self, cells):
        """Manhattan distance from the head to each of `cells` (n, k)."""
        return (cells // S - self.r[:, None]).abs() + (cells % S - self.c[:, None]).abs()

    def senses(self):
        cells, there = self.items()
        dist, body, item = self._ray(0, (cells, there))               # the eye
        col, seen = self.colour.gather(1, item.float().argmax(1, keepdim=True))[:, 0], item.any(1)   # two things on one cell: the first one's colour
        red, green, blue = (col == 0) | (col == 2) | (col == 3), (col == 3) | (col == 4), (col == 1) | (col == 2) | (col == 4)
        eye = torch.stack([seen & red, (body & ~seen) | (seen & green), seen & blue, ~seen & ~body], 1) / (1 + dist[:, None] / FADE)
        fr, fc = (cells // S - self.r[:, None]).double(), (cells % S - self.c[:, None]).double()      # the ears
        d2 = (self.dir[:, None] + 1) % 4
        far = (fr ** 2 + fc ** 2).sqrt()
        side = (fr * DR[d2] + fc * DC[d2]) / far.clamp(min=1e-9)      # -1 fully to the left ... +1 fully to the right
        loud = there / (1 + far / FADE)
        ears = torch.zeros(self.n, 2, 5, dtype=torch.float64)         # [left, right] x 5 tones
        ears[:, 0].scatter_add_(1, self.colour, loud * (1 - 0.6 * side) / 1.6)
        ears[:, 1].scatter_add_(1, self.colour, loud * (1 + 0.6 * side) / 1.6)
        whisk = torch.stack([1 / self._ray(-1)[0], 1 / self._ray(1)[0]], 1)
        gave, took = self.felt.clamp(min=0) / 50, (-self.felt).clamp(min=0) / 50
        inside = torch.stack([self.energy / 100, self.water / 100, gave, took], 1)
        self.loudest = ears.sum(1).argmax(1)                          # the tone heard most strongly on this move
        heard = torch.zeros(self.n, 2, dtype=torch.float64)           # remembered value of what is on the left / right,
        for tone in range(5):                                         # added tone by tone, in order (the engine adds the same way)
            heard = heard + ears[:, :, tone] * self.memory[:, tone:tone + 1]
        ahead = seen * self.memory.gather(1, col[:, None])[:, 0] / (1 + dist / FADE)
        recall = torch.stack([heard[:, 0], heard[:, 1], ahead], 1)
        return torch.cat([eye, ears.flatten(1), whisk, inside, recall], 1).double()

    def step(self, turn):
        was = self.alive
        mover = self.alive & (self.stuck == 0)
        self.dir = torch.where(mover, (self.dir + turn) % 4, self.dir)
        d = self.dir
        r, c = self.r + DR[d], self.c + DC[d]
        out = (r < 0) | (r >= S) | (c < 0) | (c >= S)
        idx = r.clamp(0, S - 1) * S + c.clamp(0, S - 1)
        crash = out | (self.stamp[self.ar, idx] > self.own + 1 - self.length)
        go = mover & ~crash
        if self.track:                                                # where food, poison and the pond are before the move
            marks = torch.stack([self.food, self.poison, self.pond], 1)
            before = self._far(marks)
        self.t += 1
        if self.t % EVERY == 0:
            self.taken[:] = False
        self.own += go
        self.r, self.c = torch.where(go, r, self.r), torch.where(go, c, self.c)
        self.stamp[self.ar[go], idx[go]] = self.own[go]
        cells, there = self.items()
        e = go[:, None] & there[:, :3] & (cells[:, :3] == idx[:, None])    # (n, 3): ate food / bonus / poison
        drink = go & (idx == self.pond)
        self.count += torch.cat([e, drink[:, None]], 1)
        met = torch.stack([e[:, 0], e[:, 2], drink], 1)
        self.first = torch.where(met & (self.first == NEVER), self.t - 1, self.first)
        old_e, old_w = self.energy, self.water
        h = torch.where(e[:, 0], old_e.clamp(min=FOOD_TO), old_e)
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
        near = (self.r - hr).abs() + (self.c - hc).abs()
        bite = self.alive & (self.rest == 0) & (near <= 1)
        h = hurt(h, BITE, bite)
        self.rest = torch.where(bite, REST, (self.rest - 1).clamp(min=0))
        self.bites += bite
        self.bumps += bump
        w = torch.where(drink, FULL_TANK, old_w)
        self.felt = (h - old_e) + (w - old_w)                         # what this move gave or took; sensed on the next move
        if self.mem_on:                                               # one experience overwrites that tone's slot
            strong = self.felt.abs() >= STRONG
            self.memory[self.ar[strong], self.loudest[strong]] = (self.felt[strong] / FULL).clamp(-1, 1)
        self.energy, self.water = h - DECAY, w - DECAY
        self.stuck = torch.where(e[:, 2], STUCK, (self.stuck - 1).clamp(min=0))
        self.length += e[:, 0].long() + 2 * e[:, 1].long()
        self.taken |= e[:, 1]
        self.food, self.poison = self._place(e[:, 0], self.food), self._place(e[:, 2], self.poison)
        self.alive = self.alive & (self.energy > 0) & (self.water > 0)     # only an empty reserve kills
        self.life += self.alive
        self.need_sum += torch.minimum(self.energy, self.water) * self.alive
        if self.track:        # per move: did it close in on food / poison / pond; the reserves before it; where it ended
            self.log.append(((self._far(marks) < before) & was[:, None], old_e.float(), old_w.float(), was,
                             (self.r * S + self.c).short(), near.short(), e[:, 0] | e[:, 1], drink))

    def trace(self):
        """the tracked life, move by game: closer (T, n, 3: food / poison / pond), energy, water and alive before each
        move, the head's cell and the predator's distance after it, and whether the move was a meal or a drink."""
        return dict(zip(("closer", "energy", "water", "alive", "cell", "near", "meal", "drink"), (torch.stack(col) for col in zip(*self.log))))


def hand_rule(gm, move=0, rule="needs"):
    """the reference players, TOLD what each thing is.
    "needs": go to the pond when water < energy, else to the bonus when there is one, else to the food.
    "clock": the same targets, but chosen by the clock (pond for 150 moves, food for 150 ...), never by a need."""
    cells, there = gm.items()
    meal = torch.where(there[:, 1], cells[:, 1], cells[:, 0])
    thirsty = gm.water < gm.energy if rule == "needs" else torch.full((gm.n,), (move // CLOCK) % 2 == 0)
    tgt = torch.where(thirsty, cells[:, 4], meal)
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


def play_batched(pop, games_each, seed, max_moves, cfg):
    """the fast copy of the neuron's equation: n brains x games_each games -> moves lived, min(energy, water) added up."""
    n = pop["thr"].shape[0]
    gm = Games(n * games_each, seed, copies=n, memory=cfg[1] == "memory")
    leak = torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[pop["tau"]][:, None]
    thr, bias = pop["thr"][:, None], pop["bias"][:, None]
    win, wr = pop["win"][:, :INTER].double(), pop["wrec"].double() * S_REC
    v = torch.zeros(n, games_each, H, dtype=torch.float64)
    z = torch.zeros_like(v)
    drive = torch.zeros_like(v)
    for _ in range(max_moves):
        x = gm.senses().view(n, games_each, E)
        drive[..., :INTER] = S_IN * torch.einsum("phe,pge->pgh", win, x)
        motor = 0
        for _ in range(TICKS):
            v = leak * v + (1 - leak) * (drive + torch.einsum("phk,pgk->pgh", wr, z) + bias)
            z = (v > thr).double() - (v < -thr).double()
            motor = motor + z[..., MOTOR]
        gm.step(motor.sign().long().view(-1))
        if not gm.alive.any():
            break
    return gm.life.view(n, games_each).double(), gm.need_sum.view(n, games_each)


def evolve(job):
    cfg, seed, gens = job
    torch.set_num_threads(1)
    capacitor = cfg[0] == "capacitor"
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks()
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    pop = dict(win=rt(P, H, E) * mi.long(), wrec=rt(P, H, H) * mr.long(), thr=torch.ones(P, H, dtype=torch.float64),
               bias=torch.zeros(P, H, dtype=torch.float64),
               tau=ri(len(TAUS), P, H) if capacitor else torch.zeros(P, H, dtype=torch.long))
    hist = []
    for gen in range(gens):
        life, nsum = play_batched(pop, G, 1000 * seed + gen, TRAIN_MOVES, cfg)
        order = (life.mean(1) + 0.1 * nsum.mean(1) / 100).argsort(descending=True)     # moves lived; ties by min(energy, water)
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
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}
    i = int(play_batched(best, 64, PICK_SEED, 3000, cfg)[0].mean(1).argmax())
    return cfg, seed, {k: t[i] for k, t in best.items()}, hist


# ------------------------------------------------------------------------------- the real neuron, for every number
def board_of(br):
    neurons = {}
    for i in range(H):
        w = {f"s{e}": int(br["win"][i, e]) for e in range(E) if br["win"][i, e] != 0}
        w.update({f"n{k}": int(br["wrec"][i, k]) for k in range(H) if br["wrec"][i, k] != 0})
        neurons[f"n{i}"] = dict(w=w, thr=float(br["thr"][i]), bias=float(br["bias"][i]), tau=TAUS[int(br["tau"][i])])
    return Board([f"s{e}" for e in range(E)], neurons, out="steady band", s_in=S_IN, s_rec=S_REC, reset="subtract")


def real_brain(br, games):
    """-> turn(senses): the REAL Universal neurons' turn for each game, after TICKS ticks on these senses."""
    bd = board_of(br).start(games)

    def turn(x):
        feed = {f"s{e}": x[:, e] for e in range(E)}
        motor = 0
        for _ in range(TICKS):
            motor = motor + bd.tick(feed)[f"n{MOTOR}"]
        return motor.sign().long()
    return turn


def play_real(br, cfg, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, track=False, jitter=None, rule="needs", put=None):
    """br None: a hand player (`rule`), memory on. jitter: a seed; for the first JITTER_MOVES moves the turn is replaced
    by a random one with probability JITTER_P (a different early history in the same game).
    put: (move, energy, water) - before that move both reserves are set to these values by hand."""
    gm = Games(games, seed, memory=br is None or cfg[1] == "memory", track=track)
    turn_of = real_brain(br, games) if br is not None else None
    jg = torch.Generator().manual_seed(jitter) if jitter is not None else None
    for move in range(max_moves):
        if put is not None and move == put[0]:
            gm.energy[:], gm.water[:] = put[1], put[2]
        x = gm.senses()                                               # (the hand players do not use them; the memory needs the loudest tone)
        turn = turn_of(x) if br is not None else hand_rule(gm, move, rule)
        if jg is not None and move < JITTER_MOVES:
            swap = torch.rand(games, generator=jg) < JITTER_P
            turn = torch.where(swap, torch.randint(-1, 2, (games,), generator=jg), turn)
        gm.step(turn)
        if not gm.alive.any():
            break
    return gm


# ------------------------------------------------------------------------------- the measures
def pearson(x, y):
    x, y = x.double(), y.double()
    if len(x) < 3 or float(x.std()) == 0 or float(y.std()) == 0:
        return float("nan")
    return float(torch.corrcoef(torch.stack([x, y]))[0, 1])


def need_following(gm):
    """MEASURE 1. Over every move made after the snake has both eaten food and drunk in that life: in five bins of
    energy - water, the share of moves that closed in on the pond and on the food. Score = (pond - food share when
    thirsty, gap above 30) - (pond - food share when hungry, gap below -30)."""
    tr = gm.trace()
    closer, energy, water, alive = tr["closer"], tr["energy"], tr["water"], tr["alive"]
    t = torch.arange(closer.shape[0])[:, None]
    ok = alive & (t > torch.maximum(gm.first[:, 0], gm.first[:, 2])[None])
    gap = energy.double() - water.double()
    which = sum((gap >= edge).long() for edge in GAP_EDGES[:3]) + (gap > GAP_EDGES[3]).long()
    bins = []
    for k in range(5):
        m = ok & (which == k)
        n = int(m.sum())
        bins.append(dict(moves=n, lives=int(m.any(0).sum()), pond=float(closer[..., 2][m].double().mean()) if n else float("nan"),
                         food=float(closer[..., 0][m].double().mean()) if n else float("nan")))
    lean = lambda b: b["pond"] - b["food"]
    return dict(bins=bins, lives=int(ok.any(0).sum()), score=lean(bins[4]) - lean(bins[0]))


def need_set(br, cfg, rule="needs"):
    """MEASURE 1b, the need set by hand (this removes "what the snake did caused its need"). The same brain plays the
    same games twice; the two plays are the same move for move until move F, where one is made THIRSTY (energy 80,
    water 20) and the other HUNGRY (energy 20, water 80). Then, until its next meal or drink (80 moves at most): the
    share of moves closing in on the pond and on the food; and in how many lives a drink came before a meal.
    Score = (pond - food share when thirsty) - (pond - food share when hungry)."""
    out = []
    for at in SET_AT:
        row = dict(at=at)
        for name, energy, water in (("thirsty", SET_HIGH, SET_LOW), ("hungry", SET_LOW, SET_HIGH)):
            gm = play_real(br, cfg, max_moves=at + SET_FOR, track=True, rule=rule, put=(at, energy, water))
            tr = {k: v[at:] for k, v in gm.trace().items()}
            done = (tr["meal"] | tr["drink"]).long().cumsum(0)        # 0 until the first meal or drink, that move included
            m = tr["alive"] & ((done - (tr["meal"] | tr["drink"]).long()) == 0)
            n = int(m.sum())
            first = lambda what: (tr[what] & m).any(0)
            row[name] = dict(lives=int(tr["alive"][0].sum()) if len(tr["alive"]) else 0, moves=n, drink_first=int(first("drink").sum()),
                             meal_first=int((first("meal") & ~first("drink")).sum()),
                             pond=float(tr["closer"][..., 2][m].double().mean()) if n else float("nan"),
                             food=float(tr["closer"][..., 0][m].double().mean()) if n else float("nan"))
        row["score"] = (row["thirsty"]["pond"] - row["thirsty"]["food"]) - (row["hungry"]["pond"] - row["hungry"]["food"])
        out.append(row)
    return out


def traits(gm, lo, hi):
    """per life over moves lo .. hi: "boldness" = mean distance to the predator; "roaming" = distinct cells visited."""
    cell, near = gm.trace()["cell"], gm.trace()["near"]
    seen = torch.zeros(gm.n, S * S)
    seen.scatter_(1, cell[lo:hi].long().T, 1.0)
    return near[lo:hi].double().mean(0), seen.sum(1).double()


def personality(gm):
    """MEASURE 2. Over lives of at least 1,500 moves: each trait in moves 300-900 against the same trait in moves
    900-1,500 (Pearson r across lives), and how much lives differ (standard deviation / mean, both windows)."""
    ok = gm.life >= LONG_LIFE
    out = dict(lives=int(ok.sum()))
    if out["lives"] < 3:
        return out
    for name, a, b in zip(("boldness", "roaming"), traits(gm, *WINDOWS[0]), traits(gm, *WINDOWS[1])):
        a, b = a[ok], b[ok]
        out[name] = dict(r=pearson(a, b), mean=[float(a.mean()), float(b.mean())], spread=[float(a.std() / a.mean()), float(b.std() / b.mean())])
    return out


def twins(br, cfg, rule="needs"):
    """MEASURE 2, the control. Each of 100 games is played twice by the same brain, with a different random early
    history (the first 200 moves). Per trait: r between the two plays of the same game in moves 900-1,500 (what the map
    decides) and in moves 300-900; and r between the two windows within one play (what the individual carries)."""
    a, b = (play_real(br, cfg, TWIN_GAMES, TWIN_SEED, LONG_LIFE, track=True, jitter=s, rule=rule) for s in JITTER_SEEDS)
    both, each = (a.life >= LONG_LIFE) & (b.life >= LONG_LIFE), torch.cat([a.life >= LONG_LIFE, b.life >= LONG_LIFE])
    apart = a.trace()["cell"][JITTER_MOVES] != b.trace()["cell"][JITTER_MOVES] if len(a.log) > JITTER_MOVES and len(b.log) > JITTER_MOVES else torch.zeros(TWIN_GAMES, dtype=torch.bool)
    out = dict(games=TWIN_GAMES, pairs=int(both.sum()), lives=int(each.sum()), apart=int(apart.sum()))
    if out["pairs"] < 3:
        return out
    early, late = (list(zip(traits(a, *w), traits(b, *w))) for w in WINDOWS)
    for k, name in enumerate(("boldness", "roaming")):
        out[name] = dict(same_map_late=pearson(late[k][0][both], late[k][1][both]), same_map_early=pearson(early[k][0][both], early[k][1][both]),
                         within=pearson(torch.cat(early[k])[each], torch.cat(late[k])[each]))
    return out


def after_event(gm, k):
    """MEASURE 3 for food (k = 0) or poison (k = 1). For each life that first met the thing at move e and lived through
    move e + 195: the share of moves e + 45 .. e + 195 that closed in on it; and the share over the SAME moves in every
    other life of this brain that was alive then and whose own first meeting was still at least 200 moves away."""
    closer, alive = gm.trace()["closer"], gm.trace()["alive"]
    T, first = closer.shape[0], gm.first[:, k]
    after, before, events, windows = [], [], 0, 0
    for i in range(gm.n):
        e = int(first[i])
        lo, hi = e + AFTER[0], e + AFTER[1] + 1
        if e == NEVER or hi > T or not alive[hi - 1, i]:
            continue
        events += 1
        ctrl = alive[hi - 1] & (first - MARGIN >= hi - 1)
        ctrl[i] = False
        if ctrl.any():
            after.append(float(closer[lo:hi, i, k].double().mean()))
            before.append(float(closer[lo:hi, ctrl, k].double().mean()))
            windows += int(ctrl.sum())
    mean = lambda v: sum(v) / len(v) if v else float("nan")
    return dict(events=events, matched=len(after), control_windows=windows, after=mean(after), not_met=mean(before))


def stats(gm):
    f = lambda t: float(t.double().mean())
    lived = float(gm.life.sum().clamp(min=1))
    return dict(life=f(gm.life), reserve=float((gm.need_sum / gm.life.clamp(min=1)).mean()), food=f(gm.count[:, 0]), bonus=f(gm.count[:, 1]),
                poison=f(gm.count[:, 2]), drinks=f(gm.count[:, 3]), bites=1000 * float(gm.bites.sum()) / lived, bumps=1000 * float(gm.bumps.sum()) / lived,
                still_alive=int(gm.alive.sum()), remembered=[float(gm.memory.gather(1, gm.colour[:, i:i + 1]).mean()) for i in range(5)],
                need=need_following(gm), personality=personality(gm), food_after=after_event(gm, 0), poison_after=after_event(gm, 1))


def score_one(job):
    """everything measured for one brain (or one hand player), by the real neuron."""
    name, seed, br, cfg, rule = job
    torch.set_num_threads(1)
    gm = play_real(br, cfg, track=True, rule=rule)
    st = stats(gm)
    st["twins"], st["need_set"] = twins(br, cfg, rule), need_set(br, cfg, rule)
    if br is not None:
        fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES, cfg)[0][0]
        st["same"] = int((fast == gm.life).sum())
        st["taus"] = {str(t): int((br["tau"] == i).sum()) for i, t in enumerate(TAUS)}
    return name, seed, st


def num(v, form="+.2f"):
    return "    -" if v != v else format(v, form)


def told(name, seed, st):
    """the printed lines for one brain."""
    out = [f"  {name:40s} {seed!s:>4s} {st['life']:11.0f} {st['reserve']:8.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f} {st['drinks']:7.1f} "
           f"{st['bites']:6.1f} {st['bumps']:6.1f} {st['still_alive']:6d}   {' / '.join(f'{v:+.2f}' for v in st['remembered'])}   "
           + (f"{st['same']} of {TEST_GAMES}" if "same" in st else "-")]
    nd = st["need"]
    out.append(f"      1 GOAL FOLLOWS NEED   need-following score {num(nd['score'])}   from {nd['lives']} lives that had both eaten food and drunk")
    for label, b in zip(GAP_NAMES, nd["bins"]):
        out.append(f"          energy - water {label:20s} closing in on the pond {num(100 * b['pond'], '5.1f')}%   on the food {num(100 * b['food'], '5.1f')}%   "
                   f"{b['moves']:8d} moves in {b['lives']:3d} lives")
    for row in st["need_set"]:
        a, b = row["thirsty"], row["hungry"]
        out.append(f"      1b NEED SET BY HAND at move {row['at']:3d}: score {num(row['score'])}   made thirsty: pond {num(100 * a['pond'], '5.1f')}%  food {num(100 * a['food'], '5.1f')}%, a drink first in {a['drink_first']}, a meal first in {a['meal_first']}"
                   f"   made hungry: pond {num(100 * b['pond'], '5.1f')}%  food {num(100 * b['food'], '5.1f')}%, a drink first in {b['drink_first']}, a meal first in {b['meal_first']}   (of {a['lives']} lives alive at that move)")
    pe, tw = st["personality"], st["twins"]
    out.append(f"      2 PERSONALITY         {pe['lives']} of {TEST_GAMES} lives lasted {LONG_LIFE} moves; twin games: {tw['pairs']} of {tw['games']} games had both plays last "
               f"{LONG_LIFE} moves ({tw['lives']} plays in all); the two plays were on different cells at move {JITTER_MOVES} in {tw['apart']} games")
    for trait, what in (("boldness", "mean distance to the predator"), ("roaming", "distinct cells visited")):
        if trait in pe:
            p = pe[trait]
            out.append(f"          {trait:8s} ({what}): moves 300-900 against 900-1,500 across lives r = {num(p['r'])}   mean {p['mean'][0]:6.1f} / {p['mean'][1]:6.1f}   "
                       f"spread (sd / mean) {p['spread'][0]:.2f} / {p['spread'][1]:.2f}")
        else:
            out.append(f"          {trait:8s}: fewer than 3 long lives, nothing to correlate")
        if trait in tw:
            w = tw[trait]
            out.append(f"          {'':8s} twins: same game, two histories, moves 900-1,500 r = {num(w['same_map_late'])} (moves 300-900 r = {num(w['same_map_early'])});   "
                       f"within one play, 300-900 against 900-1,500 r = {num(w['within'])}")
        else:
            out.append(f"          {'':8s} twins: fewer than 3 pairs of long lives, nothing to correlate")
    for thing in ("poison", "food"):
        a = st[f"{thing}_after"]
        out.append(f"      3 AFTER THE FIRST {thing.upper():6s} closing in on the {thing} in moves e+45 .. e+195: {num(100 * a['after'], '5.1f')}%   same moves in lives that had not met it: "
                   f"{num(100 * a['not_met'], '5.1f')}%   ({a['matched']} of {a['events']} first meetings had such lives; {a['control_windows']} matched windows)")
    return "\n".join(out)


def score(saved, out="results.json", workers=4):
    """saved: {key(cfg): {seed: brain}, "history": {...}}. Prints the table and writes the results file."""
    R = {"history": saved.get("history", {}), "settings": saved.get("settings")}
    print(f"per game, mean of {TEST_GAMES} games the evolution never saw (at most {TEST_MOVES} moves), real Universal neurons")
    print(f"  {'brain':40s} {'seed':>4s} {'moves lived':>11s} {'reserve':>8s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'drinks':>7s} {'bites':>6s} {'bumps':>6s} {'alive':>6s}   "
          f"remembered at the end: food / bonus / poison / predator / pond   batched copy agrees")
    print("  (reserve = mean of min(energy, water) over the life; bites and bumps per 1,000 moves lived; alive = games still alive at the last move)")
    jobs = [("hand player, follows its needs (is told everything)", "-", None, None, "needs"),
            ("clock player, ignores its needs (is told everything)", "-", None, None, "clock")]
    jobs += [(key(cfg), seed, br, cfg, "needs") for cfg in ROUND1 for seed, br in sorted(saved.get(key(cfg), {}).items())]
    with Pool(workers) as pool:
        for name, seed, st in pool.imap(score_one, jobs):
            R[name if seed == "-" else f"{name}, seed {seed}"] = st
            print(told(name, seed, st), flush=True)
    (HERE / out).write_text(json.dumps(R, indent=1))
    print("->", out)


def check(saved=None):
    """the fast copy and the real neuron must give the same life, game for game."""
    g = torch.Generator().manual_seed(5)
    mi, mr = masks()
    brains = []
    for cfg in ROUND1:                                                # random brains of each kind ...
        capacitor = cfg[0] == "capacitor"
        brains.append((cfg, "random", dict(win=torch.randint(-1, 2, (H, E), generator=g) * mi.long(), wrec=torch.randint(-1, 2, (H, H), generator=g) * mr.long(),
                                           thr=torch.ones(H, dtype=torch.float64), bias=0.3 * torch.randn(H, generator=g, dtype=torch.float64),
                                           tau=torch.randint(0, len(TAUS), (H,), generator=g) if capacitor else torch.zeros(H, dtype=torch.long))))
    for cfg in ROUND1:                                                # ... and one saved brain of each kind, when there are any
        for seed, br in sorted((saved or {}).get(key(cfg), {}).items())[:1]:
            brains.append((cfg, f"saved, seed {seed}", br))
    for cfg, what, br in brains:
        real = play_real(br, cfg, games=24, seed=4242, max_moves=1500)
        fast = play_batched({k: t[None] for k, t in br.items()}, 24, 4242, 1500, cfg)[0][0]
        assert (fast == real.life).all(), f"{key(cfg)} ({what}): the batched copy and the real neuron disagree: {fast.tolist()} / {real.life.tolist()}"
        print(f"  {key(cfg):20s} {what:16s} 24 of 24 games: the same moves lived ({real.life.double().mean():.0f} on average, food {real.count[:, 0].sum()}, "
              f"drinks {real.count[:, 3].sum()}, poison {real.count[:, 2].sum()}, bites {real.bites.sum()})")
    print("self-check passed: play_batched = play_real, game for game")


def load():
    path = HERE / "models" / "champions.pt"
    return torch.load(path) if path.exists() else {"history": {}}


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "learn"
    saved = load()
    if mode == "check":
        check(saved)
        sys.exit()
    if mode == "learn":
        gens = int(sys.argv[2]) if len(sys.argv) > 2 else GENS
        t0 = time.time()
        (HERE / "models").mkdir(exist_ok=True)
        with Pool(4) as pool:
            for cfg, seed, br, hist in pool.imap_unordered(evolve, [(cfg, s, gens) for cfg in ROUND1 for s in (0, 1, 2)]):
                saved.setdefault(key(cfg), {})[seed] = br
                saved["history"][f"{key(cfg)}, seed {seed}"] = hist
                print(f"evolved {key(cfg)}, seed {seed}: best snake's mean moves lived in training (of {TRAIN_MOVES}), generation 1 / {gens // 2} / {gens}: "
                      f"{hist[0]:.0f} / {hist[gens // 2 - 1]:.0f} / {hist[-1]:.0f}   ({time.time() - t0:.0f} s)", flush=True)
                torch.save(saved, HERE / "models" / "champions.pt")
    score(saved)
