"""
GAMES: WORM, EPISODE 7 - A WORM THAT PREDICTS, IS SURPRISED, AND LEARNS FROM THE SURPRISE

Episode 3's predator world and 19-neuron brain (labs/games-worm/ep03_snake_predator/predator.py), with NO hand-made
memory. What is new is a learning mechanism that changes weights while the animal is alive:

THE WORLD (episode 3's, unchanged). ONLY HUNGER KILLS: health starts at 100, drops 0.25 every move, the snake dies at 0.
    food      fills health up to 90, grows 1.   Always one on the grid.
    bonus     fills health up to 110, grows 2.  Appears every 150 moves and is gone 70 moves later.
    poison    health -30 and the snake cannot move for 10 moves.  Always one on the grid.
    wall or own body   bumping into it costs 5 health and the snake stays where it is.
    PREDATOR  steps one cell toward the snake's head every 3rd move; next to the head it bites: health -20, then it
              rests for 40 moves. It never kills.  No hurt can take health below 5.
The four things are dealt four colours and four tones at random every game, so nothing means anything until met.

THE SENSES - 20 analogue numbers
    0-16   episode 3's 17 "world senses": eye 4, ears 8, whiskers 2, health / 100, "that gave" / 50, "that took" / 50
    17     p,  the animal's own PREDICTION (kept to -1 .. +1)
    18     positive SURPRISE: delta where it is above 0 (kept to 0 .. 1)
    19     negative SURPRISE: -delta where delta is below 0 (kept to 0 .. 1)

THE MECHANISM. Every move t the animal reads its world senses x(t) (17 numbers) and r(t), what the move before gave
or took: r = (health gained - health lost on that move) / 50. Then, in this order:

  1 PREDICTION. One extra unit, the CRITIC, has one decimal weight per world sense, w (17 numbers, all 0 at birth):
        p(t) = w[0] * x[0] + w[1] * x[1] + ... + w[16] * x[16]          (added in that order)
    p is how the animal expects things to go from here: gains minus losses to come, later ones counting less.
  2 SURPRISE = what happened, compared with what was predicted:
        delta(t) = r(t) + gamma * p(t) - p(t - 1)                         (p before the first move is 0)
    above 0: it went better than expected. Below 0: worse. This is the positive / negative feedback signal.
  3 The brain reads all 20 senses (p, and delta split into its two signs, are senses 17-19) and ticks 4 times;
    the motor neuron's summed output turns the snake. The weights it uses are those from before this move's learning.
  4 LEARNING WHAT TO DO. Every plastic sense-to-inter synapse keeps a decimal learned amount beside its inherited
    -1 / 0 / +1 weight, and an eligibility trace of how busy it was:
        learned = keep(learned + rate * delta(t) * trace, -2 .. +2)       (surprise is the teacher)
        weight used = keep(round(inherited + learned), -1 .. +1)          (always -1, 0 or +1)
  5 LEARNING THE PREDICTION. The critic keeps a fading average of the world senses it has just seen (ctrace):
        w = keep(w + critic_rate * delta(t) * ctrace, -4 .. +4)
  6 The traces take in this move, so credit reaches back along the approach and not only to the last step:
        trace  = fade * trace  + (inter neuron's output) * (sense)        (per synapse; all 20 senses)
        ctrace = fade * ctrace + (1 - fade) * x(t)                        (per world sense)
  Nothing is learned from a move the snake was not alive for.

EVOLUTION SETS the inherited weights, thresholds and biases, which synapses are plastic, rate (0.25, 0.5, 1, 2),
critic_rate (0.05, 0.1, 0.2, 0.4), gamma (0.5, 0.8, 0.9, 0.95) and fade (0, 0.5, 0.8, 0.9) - never what a colour or a
tone means. WHAT IS SELECTED: moves lived (ties: mean health). Nothing else. Neurons are no-leak ("instant").

THE ARMS
    fixed            nothing learns; senses 17-19 read 0                                         (the control)
    critic           steps 1, 2, 5: the prediction is learned and sensed; no synapse of the brain changes
    critic + actor   all of it
    raw reward       episode 3's plasticity: step 4 with r(t) in place of delta(t); no critic, senses 17-19 read 0

THE ABLATIONS (the same brain, the same 200 games): learning OFF from move 0 (rates treated as 0: critic weights stay
0, so p = 0 and delta = r; synapses stay inherited), and learning FROZEN at move 500 (what was learned by then stays;
p and delta are still worked out and sensed). Both are also read off at move 1,500, the length of a training game.

Evolution runs in the Rust engine (engine/examples/search.rs, game "prediction"), proven turn for turn against lives
this file's `play_real` recorded with the REAL Universal neuron (engine/tests/record_prediction.py). A batched copy
of the equation is kept here too (`play_batched`, `evolve`). EVERY NUMBER PRINTED is measured by the real Universal
neuron (board.py) on 200 games the evolution never saw, with the count of games where the batched copy gives the
same life.

    python3 "labs/games-worm/ep07_prediction/score_engine.py" <JSON lines from search.rs>   # engine brains -> score
    python3 "labs/games-worm/ep07_prediction/prediction.py" score        # score the saved brains again (score _4000: the longer runs)
    python3 "labs/games-worm/ep07_prediction/prediction.py" learn 200    # a (slow) evolution in Python instead -> champions_python.pt
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "perceptron"))
from board import Board  # noqa: E402

S, WORLD, E, INTER, COMMAND, H = 64, 17, 20, 12, 6, 19
MOTOR = H - 1
S_IN = S_REC = 1.5
TAU, TICKS = 0.05, 4                                 # no-leak neurons; neuron ticks per move
RATES, FADES = (0.25, 0.5, 1.0, 2.0), (0.0, 0.5, 0.8, 0.9)
CRATES, GAMMAS, W_MAX = (0.05, 0.1, 0.2, 0.4), (0.5, 0.8, 0.9, 0.95), 4.0
EVERY, LASTS, FADE = 150, 70, 8.0
HEALTH, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0
COLOURS = ["red", "blue", "purple", "yellow"]
THINGS = ["food", "bonus", "poison", "predator"]
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 200, 1500
TEST_GAMES, TEST_MOVES, TEST_SEED, PICK_SEED, FREEZE = 200, 6000, 999_983, 555_557, 500
ARMS = ("fixed", "critic", "critic + actor", "raw reward")
HAS_CRITIC, HAS_ACTOR = ("critic", "critic + actor"), ("critic + actor", "raw reward")
# the scorecard's windows, in moves (episode 6's)
AFTER, WINDOW, CLEAR, LATE, EARLY_END, LATE_START, LATE_END, MEALS = 45, 150, 200, 1000, 400, 800, 1200, 5
ORDERS = ["1st", "2nd", "3rd", "4th+"]


def masks():
    mi, mr = torch.zeros(H, E), torch.zeros(H, H)
    mi[:INTER] = 1
    mr[INTER:INTER + COMMAND, :INTER + COMMAND] = 1
    mr[MOTOR, INTER:INTER + COMMAND] = 1
    return mi, mr


class Games:
    """episode 3's Games (no colour swap). `log_moves`: keep, for every move of every game, what the measures need."""
    def __init__(self, n, seed, copies=1, log_moves=None):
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
        self.rest, self.hurt, self.lived = z(), z(3, 2), z(3)         # [first 500 moves, 500-1,500, later] x [bites, bumps]; moves alive in each
        self.health = torch.full((n,), HEALTH, dtype=torch.float64)
        self.felt, self.health_sum = torch.zeros(n, dtype=torch.float64), torch.zeros(n, dtype=torch.float64)
        self.alive, self.taken = torch.ones(n, dtype=torch.bool), torch.zeros(n, dtype=torch.bool)
        self.food = self._place(self.alive, z())
        self.poison = self._place(self.alive, z())
        # per move x game: was the snake alive before the move; did the move bring it closer (Manhattan) to the food /
        # to the poison; did it eat food / the bonus / poison; was it bitten; and (written by play_real) p, delta and r
        self.log = None if log_moves is None else (
            {k: torch.zeros(log_moves, n, dtype=torch.bool) for k in ("alive", "to food", "to poison", "food", "bonus", "poison", "bite")} |
            {k: torch.zeros(log_moves, n, dtype=torch.float64) for k in ("p", "delta", "r")})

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
        """look along a line from the head -> (distance to the first thing, is it body, which item (n, 4) or None)."""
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
        """the 17 world senses (the learner adds senses 17-19)."""
        cells, there = self.items()
        dist, body, item = self._ray(0, (cells, there))               # the eye
        col, seen = (self.colour * item).sum(1), item.any(1)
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
        return torch.cat([eye, ears.flatten(1), whisk, inside], 1).double()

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
class Learner:
    """The critic and the plastic synapses of n brains x g games each (the docstring's steps 1, 2, 4, 5, 6).
    `learn_until`: no weight changes from that move on (0 = learning off for the whole life; None = never off)."""
    def __init__(self, pop, games, arm, learn_until=None):
        n = pop["thr"].shape[0]
        pick = lambda values, k: torch.tensor(values, dtype=torch.float64)[pop[k].clamp(min=0)]
        self.critic, self.actor, self.by_surprise = arm in HAS_CRITIC, arm in HAS_ACTOR, arm == "critic + actor"
        self.until = 10 ** 9 if learn_until is None else learn_until
        self.base = pop["win"][:, None, :INTER].double()              # (n, 1, INTER, E)
        self.mask = pop["plastic"][:, None].double()
        self.rate = pick(RATES, "rate").view(n, 1, 1, 1)
        self.fade = pick(FADES, "fade").view(n, 1, 1, 1)
        self.crate, self.gamma, self.cfade = pick(CRATES, "crate").view(n, 1, 1), pick(GAMMAS, "gamma").view(n, 1), pick(FADES, "fade").view(n, 1, 1)
        self.acc = torch.zeros(n, games, INTER, E, dtype=torch.float64)
        self.trace = torch.zeros_like(self.acc)
        self.w = torch.zeros(n, games, WORLD, dtype=torch.float64)    # the critic's weights
        self.ctrace = torch.zeros_like(self.w)
        self.p = self.delta = self.r = self.before = torch.zeros(n, games, dtype=torch.float64)
        self.move = 0

    def weights(self):                                                # (n, g, INTER, E), each -1 / 0 / +1
        return (self.base + self.acc).round().clamp(-1, 1) if self.actor else self.base

    def predict(self, x, felt):
        """steps 1 and 2. x (n, g, WORLD) world senses, felt (n, g) health the last move gave or took -> senses 17-19 (n, g, 3)."""
        self.r = felt / 50
        if self.critic:
            p = torch.zeros_like(felt)
            for e in range(WORLD):                                    # added in this order, as the engine adds them
                p = p + self.w[..., e] * x[..., e]
            self.p, self.delta = p, self.r + self.gamma * p - self.before
        return torch.stack([self.p.clamp(-1, 1), self.delta.clamp(0, 1), (-self.delta).clamp(0, 1)], -1)

    def learn(self, x, z, alive):
        """steps 4, 5, 6. x (n, g, E) all 20 senses, z (n, g, INTER) inter outputs of this move, alive (n, g)."""
        if self.move < self.until:
            live = alive.double()
            if self.actor:
                teach = (self.delta if self.by_surprise else self.r) * live
                self.acc = (self.acc + self.rate * teach[..., None, None] * self.trace * self.mask).clamp(-2, 2)
            if self.critic:
                self.w = (self.w + self.crate * (self.delta * live)[..., None] * self.ctrace).clamp(-W_MAX, W_MAX)
        if self.actor:
            self.trace = self.fade * self.trace + z[..., :, None] * x[..., None, :]
        if self.critic:
            self.ctrace = self.cfade * self.ctrace + (1 - self.cfade) * x[..., :WORLD]
            self.before = self.p
        self.move += 1


def play_batched(pop, games_each, seed, max_moves, arm, learn_until=None):
    n = pop["thr"].shape[0]
    gm = Games(n * games_each, seed, copies=n)
    ln = Learner(pop, games_each, arm, learn_until)
    leak = math.exp(-1 / TAU)
    thr, bias = pop["thr"][:, None], pop["bias"][:, None]
    wr = pop["wrec"].double() * S_REC
    v = torch.zeros(n, games_each, H, dtype=torch.float64)
    z = torch.zeros_like(v)
    drive = torch.zeros_like(v)
    for _ in range(max_moves):
        x = gm.senses().view(n, games_each, WORLD)
        x = torch.cat([x, ln.predict(x, gm.felt.view(n, games_each))], 2)
        drive[..., :INTER] = S_IN * torch.einsum("pghe,pge->pgh", ln.weights().expand(n, games_each, INTER, E), x)
        motor = 0
        for _ in range(TICKS):
            v = leak * v + (1 - leak) * (drive + torch.einsum("phk,pgk->pgh", wr, z) + bias)
            z = (v > thr).double() - (v < -thr).double()
            motor = motor + z[..., MOTOR]
        ln.learn(x, z[..., :INTER], gm.alive.view(n, games_each))
        gm.step(motor.sign().long().view(-1))
        if not gm.alive.any():
            break
    return gm.life.view(n, games_each).double(), gm.health_sum.view(n, games_each)


def evolve(job):
    """episode 3's evolution on the batched copy (the engine's is the one used for the reported brains)."""
    arm, seed, gens = job
    torch.set_num_threads(1)
    critic, actor = arm in HAS_CRITIC, arm in HAS_ACTOR
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks()
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)
    ri = lambda hi, *s: torch.randint(0, hi, s, generator=g)
    pop = dict(win=rt(P, H, E) * mi.long(), wrec=rt(P, H, H) * mr.long(), thr=torch.ones(P, H, dtype=torch.float64),
               bias=torch.zeros(P, H, dtype=torch.float64),
               plastic=ri(2, P, INTER, E) if actor else torch.zeros(P, INTER, E, dtype=torch.long),
               rate=ri(len(RATES), P) if actor else torch.full((P,), -1), fade=ri(len(FADES), P),
               crate=ri(len(CRATES), P) if critic else torch.full((P,), -1), gamma=ri(len(GAMMAS), P) if critic else torch.full((P,), -1))
    hist = []
    for gen in range(gens):
        life, hsum = play_batched(pop, G, 1000 * seed + gen, TRAIN_MOVES, arm)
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
        if actor:
            kid["plastic"] = torch.where(ch(kid["plastic"], 0.03), 1 - kid["plastic"], kid["plastic"])
            kid["rate"] = torch.where(ch(kid["rate"], 0.05), ri(len(RATES), *kid["rate"].shape), kid["rate"])
        if critic:
            kid["crate"] = torch.where(ch(kid["crate"], 0.05), ri(len(CRATES), *kid["crate"].shape), kid["crate"])
            kid["gamma"] = torch.where(ch(kid["gamma"], 0.05), ri(len(GAMMAS), *kid["gamma"].shape), kid["gamma"])
        kid["fade"] = torch.where(ch(kid["fade"], 0.05), ri(len(FADES), *kid["fade"].shape), kid["fade"])
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}
    i = int(play_batched(best, 64, PICK_SEED, 3000, arm)[0].mean(1).argmax())
    return arm, seed, {k: t[i] for k, t in best.items()}, hist


# ------------------------------------------------------------------------------- the real neuron, for every number
def board_of(br):
    neurons = {}
    for i in range(H):
        w = {f"s{e}": int(br["win"][i, e]) for e in range(E) if br["win"][i, e] != 0}
        w.update({f"n{k}": int(br["wrec"][i, k]) for k in range(H) if br["wrec"][i, k] != 0})
        if i < INTER:
            w[f"p{i}"] = 1                                            # what this neuron's plastic synapses add or remove
        neurons[f"n{i}"] = dict(w=w, thr=float(br["thr"][i]), bias=float(br["bias"][i]), tau=TAU)
    return Board([f"s{e}" for e in range(E)] + [f"p{i}" for i in range(INTER)], neurons, out="steady band", s_in=S_IN, s_rec=S_REC)


def real_move(bd, ln, gm):
    """one move of the real neuron: -> (all 20 senses, the turn, the inter neurons' outputs after the last tick)."""
    games = gm.n
    x = gm.senses()
    x = torch.cat([x, ln.predict(x[None], gm.felt[None])[0]], 1)
    extra = torch.einsum("ghe,ge->gh", (ln.weights() - ln.base)[0].expand(games, INTER, E), x)
    feed = {f"s{e}": x[:, e] for e in range(E)} | {f"p{i}": extra[:, i] for i in range(INTER)}
    motor = 0
    for _ in range(TICKS):
        z = bd.tick(feed)
        motor = motor + z[f"n{MOTOR}"]
    return x, motor.sign().long(), torch.stack([z[f"n{i}"] for i in range(INTER)], 1)


def play_real(br, arm, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, learn_until=None, log=False):
    """`games` games by the real Universal neuron (br None: steered by the hand rule). log: keep every move for the measures."""
    gm = Games(games, seed, log_moves=max_moves if log else None)
    if br is None:
        for _ in range(max_moves):
            gm.step(hand_rule(gm))
            if not gm.alive.any():
                break
        return gm
    bd = board_of(br).start(games)
    ln = Learner({k: t[None] for k, t in br.items()}, games, arm, learn_until)
    for move in range(max_moves):
        x, turn, zi = real_move(bd, ln, gm)
        if log:
            gm.log["p"][move], gm.log["delta"][move], gm.log["r"][move] = ln.p[0], ln.delta[0], ln.r[0]
        ln.learn(x[None], zi[None], gm.alive[None])
        gm.step(turn)
        if not gm.alive.any():
            break
    gm.changed = float(((ln.weights() != ln.base) & (ln.mask > 0)).sum((2, 3)).double().mean()) if ln.actor else 0.0
    gm.w = ln.w[0]                                                    # (games, WORLD): the critic's weights at the end of each life
    return gm


def stats(gm):
    f = lambda t: float(t.double().mean())
    return dict(life=f(gm.life), health=float((gm.health_sum / gm.life.clamp(min=1)).mean()), food=f(gm.count[:, 0]),
                bonus=f(gm.count[:, 1]), poison=f(gm.count[:, 2]), bites=f(gm.hurt[:, :, 0].sum(1)), bumps=f(gm.hurt[:, :, 1].sum(1)),
                still_alive=int(gm.alive.sum()))


def mean(v):
    v = [x for x in v if x == x]
    return sum(v) / len(v) if v else float("nan")


# ------------------------------------------------------------------------------- the prediction's own measures
def meetings(gm):
    """PREDICTION QUALITY. For food / bonus / poison / a bite, by how many times that thing has been met before in
    this life: the critic's prediction p on the move that led to the meeting (worked out before the move), and, on
    the next move, r (what the meeting gave or took: later hurts take less from a snake already near the floor of 5
    health, and food gives nothing to a snake above 90) and the surprise delta that this r caused.
    Only meetings on a move with no other meeting, and with the snake alive on the next move, are counted."""
    lg = {k: v[:gm.t] for k, v in gm.log.items()}
    kinds = ("food", "bonus", "poison", "bite")
    several = sum(lg[k].long() for k in kinds) > 1
    out = {"skipped": int(several.sum())}
    for k in kinds:
        ev = lg[k] & ~several
        ev[-1] = False                                                # no next move in the log
        ev[:-1] &= lg["alive"][1:]
        order = (ev.long().cumsum(0) - 1).clamp(max=3)                # 0 = the first meeting of this life ... 3 = the 4th or later
        nxt, gave = torch.roll(lg["delta"], -1, 0), torch.roll(lg["r"], -1, 0)
        rows = []
        for o in range(4):
            m = ev & (order == o)
            rows.append(dict(meetings=int(m.sum()), lives=int(m.any(0).sum()), p=float(lg["p"][m].mean()) if m.any() else float("nan"),
                             surprise=float(nxt[m].mean()) if m.any() else float("nan"), r=float(gave[m].mean()) if m.any() else float("nan"),
                             size=float(nxt[m].abs().mean()) if m.any() else float("nan")))
        out[k] = rows
    both = lg["alive"][:LATE_END].all(0) if gm.t >= LATE_END else torch.zeros(gm.n, dtype=torch.bool)   # lives of at least LATE_END moves
    size = lg["delta"].abs()
    out["surprise per move"] = dict(lives=int(both.sum()), early=float(size[:EARLY_END, both].mean()) if both.any() else float("nan"),
                                    late=float(size[LATE_START:LATE_END, both].mean()) if both.any() else float("nan"))
    return out


def probe(colour):
    """the world senses when one thing of this colour and tone (n,) is one cell straight ahead and nothing else is sensed."""
    x = torch.zeros(len(colour), WORLD, dtype=torch.float64)
    near = 1 / (1 + 1 / FADE)
    x[:, 0], x[:, 1], x[:, 2] = (colour != 1) * near, (colour == 3) * near, ((colour == 1) | (colour == 2)) * near
    ar = torch.arange(len(colour))
    x[ar, 4 + colour] = near / 1.6                                    # straight ahead: both ears hear it the same
    x[ar, 8 + colour] = near / 1.6
    return x


def beliefs(gm):
    """WHAT THE CRITIC ENDS UP BELIEVING: its prediction, with the weights it has at the end of each life, when one
    thing alone is one cell ahead. Right sign: above 0 for food and the bonus, below 0 for poison and the predator."""
    met = [gm.count[:, 0] > 0, gm.count[:, 1] > 0, gm.count[:, 2] > 0, gm.hurt[:, :, 0].sum(1) > 0]
    out = {}
    for i, thing in enumerate(THINGS):
        b = (gm.w * probe(gm.colour[:, i])).sum(1)
        right = (b > 0) if i < 2 else (b < 0)
        m = met[i]
        out[thing] = dict(lives=gm.n, belief=float(b.mean()), right=int(right.sum()), met=int(m.sum()),
                          belief_met=float(b[m].mean()) if m.any() else float("nan"), right_met=int(right[m].sum()))
    return out


# ------------------------------------------------------------------------------------------------- the scorecard
def scorecard(gm):
    """Episode 6's four measures, from a game log (`play_real(..., log=True)`). Each is worked out per life, then
    summed up; every summary carries the number of lives it rests on.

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


# ------------------------------------------------------------------------------------------------------- scoring
def score_one(job):
    """one brain: the life with learning on (every measure), the batched copy's agreement, and the two ablations."""
    arm, seed, br = job
    torch.set_num_threads(1)
    t0 = time.time()
    on = play_real(br, arm, log=True)
    st = stats(on)
    fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES, arm)[0][0]
    pick = lambda values, k: values[int(br[k])] if br[k] >= 0 else 0
    st.update(same=int((fast == on.life).sum()), changed=on.changed, plastic_synapses=int(br["plastic"].sum()), card=scorecard(on),
              rate=pick(RATES, "rate"), crate=pick(CRATES, "crate"), gamma=pick(GAMMAS, "gamma"), fade=pick(FADES, "fade"))
    if arm in HAS_CRITIC:
        st.update(meetings=meetings(on), beliefs=beliefs(on), critic_weights=on.w.mean(0).tolist())
    if arm != "fixed":
        for name, until in (("off", 0), ("frozen", FREEZE)):
            gm = play_real(br, arm, learn_until=until, log=name == "off")
            fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES, arm, learn_until=until)[0][0]
            d, df = (on.life - gm.life).double(), (on.count[:, 0] - gm.count[:, 0]).double()
            se = lambda v: float(v.std() / len(v) ** 0.5)             # the standard error of a mean over the games
            st[name] = dict(stats(gm), same=int((fast == gm.life).sum()), changed=gm.changed, life_gain=float(d.mean()), life_gain_se=se(d),
                            longer=int((d > 0).sum()), equal=int((d == 0).sum()), shorter=int((d < 0).sum()),
                            food_gain=float(df.mean()), food_gain_se=se(df))
            if name == "off":
                st[name]["card"] = scorecard(gm)
                # the same two lives cut at the length of a training game (a game is the same game up to any move)
                cut = lambda g: (g.life.clamp(max=TRAIN_MOVES).double(), g.log["food"][:TRAIN_MOVES].sum(0).double())
                (l1, f1), (l0, f0) = cut(on), cut(gm)
                st["short"] = dict(life=float(l1.mean()), food=float(f1.mean()), off_life=float(l0.mean()), off_food=float(f0.mean()),
                                   life_gain=float((l1 - l0).mean()), life_gain_se=se(l1 - l0), food_gain=float((f1 - f0).mean()), food_gain_se=se(f1 - f0),
                                   longer=int((l1 > l0).sum()), equal=int((l1 == l0).sum()), shorter=int((l1 < l0).sum()))
    print(f"  scored {arm}, seed {seed}: lived {st['life']:.0f} ({time.time() - t0:.0f} s)", file=sys.stderr, flush=True)
    return arm, seed, st


def num(v, width, digits=0, pct=False, sign=False):
    if v != v:
        return "-".rjust(width)
    return (f"{100 * v:.{digits}f}%" if pct else f"{v:+.{digits}f}" if sign else f"{v:.{digits}f}").rjust(width)


def tables(R, saved):
    rows = [(a, s) for a in ARMS for s in sorted(R.get(a, {}))]
    label = lambda a, s: f"  {a:15s} {s:4d}"
    head = f"  {'arm':15s} {'seed':>4s}"
    learners = [(a, s) for a, s in rows if a != "fixed"]
    critics = [(a, s) for a, s in rows if a in HAS_CRITIC]

    hist = saved.get("history", {})
    if hist:
        print(f"\nTRAINING HISTORY - the best snake's mean moves lived in its 8 training games (of at most {TRAIN_MOVES}), mean over 100 generations. {saved.get('settings', '')}")
        n = max(len(h) for h in hist.values())
        spans = [(a, a + 100) for a in sorted({0, n // 5 // 100 * 100, 2 * n // 5 // 100 * 100, 3 * n // 5 // 100 * 100, 4 * n // 5 // 100 * 100, n - 100}) if a >= 0 and a + 100 <= n]
        print(f"{head} " + " ".join(f"{f'{a + 1}-{b}':>10s}" for a, b in spans) + f" {'last 100 minus the 100 before':>30s} {'generations':>12s}")
        for a, s in rows:
            h = hist.get(f"{a}, seed {s}")
            if h:
                slope = sum(h[-100:]) / 100 - sum(h[-200:-100]) / 100 if len(h) >= 200 else float("nan")
                print(f"{label(a, s)} " + " ".join(num(sum(h[x:y]) / (y - x), 10) if len(h) >= y else "-".rjust(10) for x, y in spans) + f" {num(slope, 30, 0, sign=True)} {len(h):12d}")

    print(f"\nTHE USUAL - per game, mean of {TEST_GAMES} games the evolution never saw (at most {TEST_MOVES} moves), real Universal neurons")
    print(f"{head} {'moves lived':>12s} {'health':>7s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>7s} {'alive at the cap':>17s}   {'synapses changed per life':>26s} "
          f"{'rate':>5s} {'critic rate':>12s} {'gamma':>6s} {'fade':>5s}   batched copy agrees")
    st = R["hand rule"]
    print(f"  {'hand rule (told)':15s} {'-':>4s} {st['life']:12.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f} {st['bites']:6.1f} {st['bumps']:7.1f} {st['still_alive']:17d}")
    for a, s in rows:
        st = R[a][s]
        dash = lambda k, on: num(st[k], 5 if k != "crate" else 12, 2) if on else "-".rjust(5 if k != "crate" else 12)
        print(f"{label(a, s)} {st['life']:12.0f} {st['health']:7.1f} {st['food']:6.1f} {st['bonus']:6.1f} {st['poison']:7.2f} {st['bites']:6.1f} {st['bumps']:7.1f} {st['still_alive']:17d}   "
              f"{f'''{st['changed']:.1f} of {st['plastic_synapses']}''':>26s} {dash('rate', a in HAS_ACTOR)} {dash('crate', a in HAS_CRITIC)} {num(st['gamma'], 6, 2) if a in HAS_CRITIC else '-'.rjust(6)} "
              f"{dash('fade', a != 'fixed')}   {st['same']} of {TEST_GAMES}")

    print(f"\nTHE ABLATION - the same brain in the same {TEST_GAMES} games with learning switched OFF from move 0, and with learning FROZEN at move {FREEZE}. Real Universal neurons.")
    print("  'on minus off': mean over the games of (moves lived with learning) - (moves lived without), +- one standard error of that mean, and in how many games learning lived longer / the same / shorter.")
    print("  A difference smaller than about two standard errors cannot be told from chance.")
    print(f"{head} {'moves lived: on':>16s} {'off':>6s} {'frozen':>7s} | {'on minus off':>13s} {'longer / same / shorter':>24s} | {'on minus frozen':>16s} {'longer / same / shorter':>24s} | "
          f"{'food: on':>9s} {'off':>6s} {'frozen':>7s} {'on minus off':>13s} | {'poison: on':>11s} {'off':>6s} {'frozen':>7s} | {'bites: on':>10s} {'off':>6s} {'frozen':>7s} | {'batched agrees: off':>20s} {'frozen':>7s}")
    lss = lambda d: f"{d['longer']} / {d['equal']} / {d['shorter']}"
    pm = lambda d, k, w, digits=0: f"{d[k]:+.{digits}f} +- {d[k + '_se']:.{digits}f}".rjust(w)
    for a, s in learners:
        st = R[a][s]
        o, f = st["off"], st["frozen"]
        print(f"{label(a, s)} {st['life']:16.0f} {o['life']:6.0f} {f['life']:7.0f} | {pm(o, 'life_gain', 13)} {lss(o):>24s} | {pm(f, 'life_gain', 16)} {lss(f):>24s} | "
              f"{st['food']:9.1f} {o['food']:6.1f} {f['food']:7.1f} {pm(o, 'food_gain', 13, 2)} | {st['poison']:11.2f} {o['poison']:6.2f} {f['poison']:7.2f} | {st['bites']:10.1f} {o['bites']:6.1f} {f['bites']:7.1f} | "
              f"{o['same']:20d} {f['same']:7d}")

    print(f"\nTHE ABLATION WITHIN THE FIRST {TRAIN_MOVES} MOVES - the same lives, counted only up to move {TRAIN_MOVES}, the length of the games the brains were evolved in (learning on against off from move 0)")
    print(f"{head} {'moves lived: on':>16s} {'off':>6s} | {'on minus off':>13s} {'longer / same / shorter':>24s} | {'food: on':>9s} {'off':>6s} {'on minus off':>14s}")
    for a, s in learners:
        t = R[a][s]["short"]
        print(f"{label(a, s)} {t['life']:16.0f} {t['off_life']:6.0f} | {pm(t, 'life_gain', 13)} {lss(t):>24s} | {t['food']:9.2f} {t['off_food']:6.2f} {pm(t, 'food_gain', 14, 2)}")

    if critics:
        print("\nPREDICTION QUALITY WITHIN A LIFE - the critic's prediction p on the move that led to a meeting, by how many times the snake had met that thing before in this life.")
        print("  A critic that learns comes to expect good (p above 0) before food and the bonus, and bad (p below 0) before poison and a bite. In brackets: the number of meetings the mean rests on.")
        print(f"{head} {'thing':>8s} " + " ".join(f"{o:>16s}" for o in ORDERS))
        for a, s in critics:
            for k in ("food", "bonus", "poison", "bite"):
                print(f"{label(a, s)} {k:>8s} " + " ".join(f"{num(r['p'], 8, 3, sign=True)} ({r['meetings']:5d})" for r in R[a][s]["meetings"][k]))
        print("\nSURPRISE AT EACH MEETING - on the move after the meeting: r, what the meeting gave or took (health / 50), then after the slash delta, the surprise it caused. Same meetings as above.")
        print("  With no prediction, delta = r. A critic that has learned is surprised by LESS than what happened: 'not predicted' = mean delta / mean r, 100% at a first meeting if nothing was expected.")
        print("  (r itself changes with experience: a snake near the floor of 5 health loses less to a hurt, and a hungrier snake gains more from food. So compare delta with r, not delta with delta.)")
        print(f"{head} {'thing':>8s} " + " ".join(f"{o:>17s}" for o in ORDERS) + " | not predicted: " + " ".join(f"{o:>6s}" for o in ORDERS))
        for a, s in critics:
            for k in ("food", "bonus", "poison", "bite"):
                r = R[a][s]["meetings"][k]
                print(f"{label(a, s)} {k:>8s} " + " ".join(f"{num(x['r'], 8, 3, sign=True)} /{num(x['surprise'], 7, 3, sign=True)}" for x in r) + " |                " +
                      " ".join(num(x['surprise'] / x['r'] if x['r'] == x['r'] and abs(x['r']) > 1e-9 else float('nan'), 6, 0, True) for x in r))
        print(f"\nSURPRISE PER MOVE - the mean size of delta over all moves, in moves 0-{EARLY_END} against moves {LATE_START}-{LATE_END} of the same life (lives of at least {LATE_END} moves); and meetings left out above because two things happened on one move")
        print(f"{head} {'lives':>6s} {'early':>8s} {'late':>8s} {'left out':>9s}")
        for a, s in critics:
            m = R[a][s]["meetings"]
            print(f"{label(a, s)} {m['surprise per move']['lives']:6d} {num(m['surprise per move']['early'], 8, 4)} {num(m['surprise per move']['late'], 8, 4)} {m['skipped']:9d}")
        print("\nWHAT THE CRITIC ENDS UP BELIEVING - its prediction, with the weights it has at the end of each life, when one thing alone is one cell straight ahead (every other sense 0).")
        print(f"  Right sign: above 0 for food and the bonus, below 0 for poison and the predator. 'met': lives in which the snake ate that thing (was bitten) at least once. All {TEST_GAMES} lives, then the lives that met it.")
        print(f"{head} " + " ".join(f"{t + ': belief':>17s} {'right sign':>11s} {'met: belief':>12s} {'right sign':>11s}" for t in THINGS))
        for a, s in critics:
            b = R[a][s]["beliefs"]
            print(f"{label(a, s)} " + " ".join(f"{num(b[t]['belief'], 17, 3, sign=True)} {f'''{b[t]['right']} of {b[t]['lives']}''':>11s} {num(b[t]['belief_met'], 12, 3, sign=True)} {f'''{b[t]['right_met']} of {b[t]['met']}''':>11s}" for t in THINGS))

    print("\nTHE SCORECARD (episode 6's measures; 'off' = the same brain with learning switched off from move 0, in the same games)")
    for thing, want in (("poison", "LESS"), ("food", "MORE")):
        print(f"1 LEARNS, {thing.upper()} - share of moves that step closer to the {thing} in moves {AFTER} to {AFTER + WINDOW} after the snake's FIRST {thing}, against lives of the same brain that over the same moves had not met it "
              f"(a learner steps closer {want} often).  2 REMEMBERS - the same share {LATE} moves after the first {thing}.")
        print(f"{head} {'lives that met it':>18s} {'with a not-yet-met match':>25s} {'after':>7s} {'not yet met':>12s} {'difference':>11s} {'lives on the learner side':>26s} | {'off: lives':>11s} {'difference':>11s} | "
              f"{'remembers: lives':>17s} {'late share':>11s} {'the same lives, early':>22s} {'still on the learner side':>26s}")
        for a, s in rows:
            c, m = R[a][s]["card"]["learns " + thing], R[a][s]["card"]["remembers " + thing]
            o = R[a][s].get("off", {}).get("card", {}).get("learns " + thing)
            print(f"{label(a, s)} {c['met']:18d} {c['compared']:25d} {num(c['share_compared'], 7, 1, True)} {num(c['not_yet'], 12, 1, True)} {num(100 * c['difference'], 11, 1, sign=True)} {f'''{c['learner_lives']} of {c['compared']}''':>26s} | "
                  + (f"{o['compared']:11d} {num(100 * o['difference'], 11, 1, sign=True)}" if o else f"{'-':>11s} {'-':>11s}") +
                  f" | {m['lives']:17d} {num(m['late'], 11, 1, True)} {num(m['early_same_lives'], 22, 1, True)} {f'''{m['kept_lives']} of {m['lives']}''':>26s}")
    print(f"3 IMPROVES - lives of at least {LATE_END} moves: meals (food + bonus) and hurts (poison + bites) per 100 moves, in moves 0-{EARLY_END} against moves {LATE_START}-{LATE_END} of the same life.   "
          f"4 ONE-TRIAL - after its first poison, how many MORE poisons the snake eats before its next {MEALS} good meals (lower is better).")
    print(f"{head} {'lives':>6s} {'meals early':>12s} {'late':>6s} {'more meals late':>16s} {'hurts early':>12s} {'late':>6s} {'fewer hurts late':>17s} | {'off: lives':>11s} {'meals early':>12s} {'late':>6s} {'hurts early':>12s} {'late':>6s} | "
          f"{'one-trial: lives':>17s} {'more poisons':>13s} {'lives with none':>16s} | {'off: lives':>11s} {'more poisons':>13s} {'lives with none':>16s}")
    for a, s in rows:
        c, t = R[a][s]["card"]["improves"], R[a][s]["card"]["one trial"]
        oc = R[a][s].get("off", {}).get("card")
        of = lambda k, d: f"{d[k]} of {d['lives']}"
        print(f"{label(a, s)} {c['lives']:6d} {num(c['meals_early'], 12, 2)} {num(c['meals_late'], 6, 2)} {of('meals_better', c):>16s} {num(c['hurts_early'], 12, 2)} {num(c['hurts_late'], 6, 2)} {of('hurts_better', c):>17s} | "
              + (f"{oc['improves']['lives']:11d} {num(oc['improves']['meals_early'], 12, 2)} {num(oc['improves']['meals_late'], 6, 2)} {num(oc['improves']['hurts_early'], 12, 2)} {num(oc['improves']['hurts_late'], 6, 2)}" if oc else
                 f"{'-':>11s} {'-':>12s} {'-':>6s} {'-':>12s} {'-':>6s}") +
              f" | {t['lives']:17d} {num(t['more_poisons'], 13, 2)} {of('none', t):>16s} | "
              + (f"{oc['one trial']['lives']:11d} {num(oc['one trial']['more_poisons'], 13, 2)} {of('none', oc['one trial']):>16s}" if oc else f"{'-':>11s} {'-':>13s} {'-':>16s}"))

    print("\nPER ARM - mean of its seeds (each seed's number is a mean over 200 games), and its best seed by moves lived")
    print(f"  {'arm':15s} {'seeds':>5s} {'moves lived':>12s} {'food':>6s} {'poison':>7s} {'bites':>6s} | {'learning off: moves lived':>26s} {'food':>6s} | {'on minus off: moves':>20s} {'food':>6s} | {'frozen at 500: moves lived':>27s} {'food':>6s} | "
          f"{'best seed':>10s} {'moves lived':>12s} {'food':>6s} | {'seeds that forage (5 food a game or more)':>42s}")
    for a in ARMS:
        seeds = sorted(R.get(a, {}))
        if not seeds:
            continue
        m = lambda f: mean([f(R[a][s]) for s in seeds])
        off = lambda k: num(m(lambda r: r["off"][k]), 26 if k == "life" else 6, 0 if k == "life" else 1) if a != "fixed" else "-".rjust(26 if k == "life" else 6)
        best = max(seeds, key=lambda s: R[a][s]["life"])
        print(f"  {a:15s} {len(seeds):5d} {m(lambda r: r['life']):12.0f} {m(lambda r: r['food']):6.1f} {m(lambda r: r['poison']):7.2f} {m(lambda r: r['bites']):6.1f} | {off('life')} {off('food')} | "
              + (f"{m(lambda r: r['off']['life_gain']):+20.0f} {m(lambda r: r['off']['food_gain']):+6.1f} | {m(lambda r: r['frozen']['life']):27.0f} {m(lambda r: r['frozen']['food']):6.1f}" if a != "fixed" else
                 f"{'-':>20s} {'-':>6s} | {'-':>27s} {'-':>6s}") +
              f" | {best:10d} {R[a][best]['life']:12.0f} {R[a][best]['food']:6.1f} | {sum(R[a][s]['food'] >= 5 for s in seeds):>38d} of {len(seeds)}")


def markdown(tag=""):
    """the tables of results<tag>.json as Markdown, for LESSON.md (the same numbers `score` printed)."""
    R = json.loads((HERE / f"results{tag}.json").read_text())
    rows = [(a, s) for a in ARMS for s in sorted(R.get(a, {}))]
    critics, learners = [(a, s) for a, s in rows if a in HAS_CRITIC], [(a, s) for a, s in rows if a != "fixed"]
    table = lambda head, lines: print("\n| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "\n".join("| " + " | ".join(l) + " |" for l in lines))
    pm = lambda d, k, digits=0: f"{d[k]:+.{digits}f} ± {d[k + '_se']:.{digits}f}"
    st = R["hand rule"]
    table(["Arm", "Seed", "Moves lived", "Food", "Bonus", "Poison", "Bites", "Bumps", "Synapses changed per life", "Batched copy agrees"],
          [["hand rule (is told what each thing is)", "", f"{st['life']:.0f}", f"{st['food']:.1f}", f"{st['bonus']:.1f}", f"{st['poison']:.2f}", f"{st['bites']:.1f}", f"{st['bumps']:.1f}", "", ""]] +
          [[a, s, f"{R[a][s]['life']:.0f}", f"{R[a][s]['food']:.1f}", f"{R[a][s]['bonus']:.1f}", f"{R[a][s]['poison']:.2f}", f"{R[a][s]['bites']:.1f}", f"{R[a][s]['bumps']:.1f}",
            f"{R[a][s]['changed']:.1f} of {R[a][s]['plastic_synapses']}" if a in HAS_ACTOR else "none can", f"{R[a][s]['same']} of {TEST_GAMES}"] for a, s in rows])
    table(["Arm", "Seed", "Synapse rate", "Critic rate", "Gamma", "Trace fade"],
          [[a, s, f"{R[a][s]['rate']:g}" if a in HAS_ACTOR else "", f"{R[a][s]['crate']:g}" if a in HAS_CRITIC else "", f"{R[a][s]['gamma']:g}" if a in HAS_CRITIC else "", f"{R[a][s]['fade']:g}"] for a, s in learners])
    lss = lambda d: f"{d['longer']} / {d['equal']} / {d['shorter']}"
    table(["Arm", "Seed", "Moves lived: learning on", "off from move 0", f"frozen at move {FREEZE}", "On minus off (± 1 standard error)", "Games longer / same / shorter with learning",
           "On minus frozen", "Food: on", "off", "frozen", "Food, on minus off", "Batched copy agrees: off, frozen"],
          [[a, s, f"{R[a][s]['life']:.0f}", f"{R[a][s]['off']['life']:.0f}", f"{R[a][s]['frozen']['life']:.0f}", pm(R[a][s]["off"], "life_gain"), lss(R[a][s]["off"]), pm(R[a][s]["frozen"], "life_gain"),
            f"{R[a][s]['food']:.1f}", f"{R[a][s]['off']['food']:.1f}", f"{R[a][s]['frozen']['food']:.1f}", pm(R[a][s]["off"], "food_gain", 2),
            f"{R[a][s]['off']['same']}, {R[a][s]['frozen']['same']} of {TEST_GAMES}"] for a, s in learners])
    table(["Arm", "Seed", f"First {TRAIN_MOVES} moves only: moves lived, learning on", "off", "On minus off (± 1 standard error)", "Games longer / same / shorter", "Food: on", "off", "On minus off"],
          [[a, s, f"{R[a][s]['short']['life']:.0f}", f"{R[a][s]['short']['off_life']:.0f}", pm(R[a][s]["short"], "life_gain"), lss(R[a][s]["short"]), f"{R[a][s]['short']['food']:.2f}",
            f"{R[a][s]['short']['off_food']:.2f}", pm(R[a][s]["short"], "food_gain", 2)] for a, s in learners])
    cell = lambda r, k: "-" if r["meetings"] == 0 else f"{r[k]:+.3f} ({r['meetings']})"
    kinds = ("food", "bonus", "poison", "bite")
    table(["Arm", "Seed", "Before", "1st meeting", "2nd", "3rd", "4th or later"], [[a, s, k] + [cell(r, "p") for r in R[a][s]["meetings"][k]] for a, s in critics for k in kinds])
    share = lambda r: "-" if r["meetings"] == 0 or abs(r["r"]) < 1e-9 else f"{r['r']:+.2f} / {r['surprise']:+.2f} / {100 * r['surprise'] / r['r']:.0f}%"
    table(["Arm", "Seed", "At", "1st meeting: r / delta / not predicted", "2nd", "3rd", "4th or later"], [[a, s, k] + [share(r) for r in R[a][s]["meetings"][k]] for a, s in critics for k in kinds])
    bel = lambda b: f"{b['belief_met']:+.3f}, {b['right_met']} of {b['met']}" if b["met"] else "-"
    table(["Arm", "Seed"] + [f"{t}: belief, right sign (lives that met it)" for t in THINGS], [[a, s] + [bel(R[a][s]["beliefs"][t]) for t in THINGS] for a, s in critics])
    table(["Arm", "Seed", "Lives of 1,200 moves or more", "Surprise per move: moves 0-400", "moves 800-1,200"],
          [[a, s, str(R[a][s]["meetings"]["surprise per move"]["lives"]), num(R[a][s]["meetings"]["surprise per move"]["early"], 0, 4).strip(), num(R[a][s]["meetings"]["surprise per move"]["late"], 0, 4).strip()] for a, s in critics])
    c = lambda a, s, k: R[a][s]["card"][k]
    o = lambda a, s, k: R[a][s].get("off", {}).get("card", {}).get(k)
    diff = lambda d: "-" if d is None or d["compared"] == 0 else f"{100 * d['difference']:+.1f} ({d['compared']})"
    imp = lambda d: "-" if d is None or d["lives"] == 0 else f"{d['meals_early']:.2f} → {d['meals_late']:.2f}, {d['hurts_early']:.2f} → {d['hurts_late']:.2f} ({d['lives']})"
    one = lambda d: "-" if d is None or d["lives"] == 0 else f"{d['more_poisons']:.2f} ({d['lives']})"
    table(["Arm", "Seed", "Learns food: points closer, against not-yet-met lives (lives)", "learning off", "Learns poison (lower is learning)", "learning off",
           "Improves: meals, hurts per 100 moves, early → late (lives)", "learning off", "One-trial: more poisons (lives)", "learning off"],
          [[a, s, diff(c(a, s, "learns food")), diff(o(a, s, "learns food")), diff(c(a, s, "learns poison")), diff(o(a, s, "learns poison")), imp(c(a, s, "improves")), imp(o(a, s, "improves")),
            one(c(a, s, "one trial")), one(o(a, s, "one trial"))] for a, s in rows])
    lines = []
    for a in ARMS:
        seeds = sorted(R.get(a, {}))
        m = lambda f: mean([f(R[a][s]) for s in seeds])
        best = max(seeds, key=lambda s: R[a][s]["life"])
        lines.append([a, f"{m(lambda r: r['life']):.0f}", f"{m(lambda r: r['food']):.1f}", f"{m(lambda r: r['off']['life']):.0f}" if a != "fixed" else "", f"{m(lambda r: r['off']['life_gain']):+.0f}" if a != "fixed" else "",
                      f"{m(lambda r: r['off']['food_gain']):+.1f}" if a != "fixed" else "", f"{m(lambda r: r['frozen']['life']):.0f}" if a != "fixed" else "",
                      f"seed {best}: {R[a][best]['life']:.0f} moves, {R[a][best]['food']:.1f} food", f"{sum(R[a][s]['food'] >= 5 for s in seeds)} of {len(seeds)}"])
    table(["Arm (mean of 3 seeds)", "Moves lived", "Food", "Learning off: moves lived", "On minus off: moves", "food", f"Frozen at {FREEZE}: moves lived", "Best seed", "Seeds that forage (5 food a game or more)"], lines)


def score(tag="", workers=3):
    """score the brains in models/champions<tag>.pt -> every table, and results<tag>.json."""
    saved = torch.load(HERE / "models" / f"champions{tag}.pt")
    out = f"results{tag}.json"
    R = {"hand rule": stats(play_real(None, None))}
    jobs = [(a, s, br) for a in ARMS for s, br in sorted(saved.get(a, {}).items())]
    with Pool(workers) as pool:
        for arm, seed, st in pool.imap_unordered(score_one, jobs):
            R.setdefault(arm, {})[seed] = st
    tables(R, saved)
    (HERE / out).write_text(json.dumps(R, indent=1))
    print("->", out)


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "score"
    if mode == "markdown":
        markdown(sys.argv[2] if len(sys.argv) > 2 else "")
        sys.exit()
    if mode == "learn":
        gens = int(sys.argv[2]) if len(sys.argv) > 2 else GENS
        saved = {"history": {}, "evolved_by": "prediction.py's batched copy", "settings": f"{gens} generations, {P} snakes, {ELITE} kept, {G} games."}
        t0 = time.time()
        with Pool(3) as pool:
            for arm, seed, br, hist in pool.imap_unordered(evolve, [(a, s, gens) for a in ARMS for s in (0, 1, 2)]):
                saved.setdefault(arm, {})[seed] = br
                saved["history"][f"{arm}, seed {seed}"] = hist
                print(f"evolved {arm}, seed {seed}: best snake's mean moves lived in training, first / last generation: {hist[0]:.0f} / {hist[-1]:.0f}   ({time.time() - t0:.0f} s)", flush=True)
                (HERE / "models").mkdir(exist_ok=True)
                torch.save(saved, HERE / "models" / "champions_python.pt")
    score("_python" if mode == "learn" else sys.argv[2] if len(sys.argv) > 2 else "")
