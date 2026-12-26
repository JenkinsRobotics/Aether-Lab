"""
THE WORM WORLD of Games: Worm, episode 3 - a COPY, not a new world.

The constants and the class `Games` below are copied line for line from
labs/games-worm/ep03_snake_predator/predator.py (lines 57 to 61 and 84 to 210 of that file); nothing is changed.
`same_as_source()` checks that against the file itself. See that file's heading for the rules of the world:
only hunger kills; food, a timed bonus, poison, a slow predator; four colours and four tones dealt at random per game;
17 analogue senses (1 eye x 4, 2 ears x 4 tones, 2 whiskers, 3 inside).
"""
import inspect
from pathlib import Path

import torch

S, E = 64, 17
TEST_GAMES, TEST_MOVES, TEST_SEED = 200, 6000, 999_983      # the 200 test games of that episode
EVERY, LASTS, FADE = 150, 70, 8.0
HEALTH, DECAY, FOOD_TO, BONUS_TO, POISON, STUCK = 100.0, 0.25, 90.0, 110.0, 30.0, 10
HUNT_EVERY, BITE, REST, BUMP, FLOOR = 3, 20.0, 40, 5.0, 5.0       # the predator, a bump, and the level no hurt can go below
COLOURS = ["red", "blue", "purple", "yellow"]
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])


class Games:
    def __init__(self, n, seed, copies=1, swap_at=None, swap_every=None):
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
        self.health = h - DECAY
        self.stuck = torch.where(e[:, 2], STUCK, (self.stuck - 1).clamp(min=0))
        self.since = torch.where(e[:, 0] | e[:, 1], 0, self.since + 1)
        self.length += e[:, 0].long() + 2 * e[:, 1].long()
        self.taken |= e[:, 1]
        self.food, self.poison = self._place(e[:, 0], self.food), self._place(e[:, 2], self.poison)
        self.alive = self.alive & (self.health > 0)                   # only hunger kills
        self.life += self.alive
        self.health_sum += self.health * self.alive


def same_as_source():
    """-> True if the class above is, character for character, the one in the worm episode."""
    src = (Path(__file__).resolve().parents[2] / "games-worm" / "ep03_snake_predator" / "predator.py").read_text()
    return inspect.getsource(Games).strip() in src
