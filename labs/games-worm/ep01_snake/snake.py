"""
UNIVERSAL PERCEPTRON MODULE DEMO 8 - A 19-NEURON "WORM BRAIN" PLAYS SNAKE

The idea is from "Neural circuit policies" (Lechner, Hasani and others, 2020): 19 neurons, wired in the layout of the
worm C. elegans, steered a car. Here the same layout steers a snake on a 64 x 64 grid, built from 19 standard
universal-perceptron neurons ("steady band": leaky charge, output -1 / 0 / +1), every weight -1 / 0 / +1:

    7 senses  ->  12 inter neurons  ->  6 command neurons (wired to each other, a loop)  ->  1 motor neuron
    motor output:  -1 = turn left,  0 = straight on,  +1 = turn right

Senses (0 or 1, relative to the snake's heading): wall-or-body next to the head on the left / ahead / right;
food is ahead / behind / to the left / to the right. 4 neuron ticks per game move; charge carries over between moves.
The snake dies on a wall, on its own body, or after 400 moves without food.

Nothing is wired by hand: the weights, each neuron's threshold, bias and leak are found by evolution (128 snakes per
generation, the 16 best are kept and mutated). Three brains are evolved the same way, 3 evolution seeds each:
    worm wiring, capacitor      the layout above; each neuron's leak is chosen from 5 time constants
    worm wiring, instant        the same, every neuron with no leak (its charge = this tick's sum); output still -1 / 0 / +1
    dense, capacitor            19 neurons, every neuron may read every sense and every neuron
A hand-written rule ("go to the food unless the next cell kills you") is the reference player.

Evolution runs on a batched copy of the neuron's equation (128 different brains at once). EVERY SCORE PRINTED is
measured by the real Universal neuron (board.py), on games the evolution never saw; the script also prints in how
many of those games the batched copy and the real neuron reach the same score.

    python3 "labs/games-worm/ep01_snake/snake.py"            # CPU, evolve + score
    python3 "labs/games-worm/ep01_snake/snake.py" score      # score the saved brains again
    python3 "labs/games-worm/ep01_snake/snake.py" watch      # play one game in the terminal
"""
import json
import math
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "perceptron"))
from board import Board  # noqa: E402

S, HUNGER, TICKS = 64, 400, 4
E, INTER, COMMAND, H = 7, 12, 6, 19
MOTOR = H - 1
S_IN = S_REC = 1.5                                   # board.py's default weight scales
TAUS = (0.05, 1.0, 2.0, 4.0, 8.0)                    # time constants in ticks; 0.05 = no leak to speak of (instant)
DR, DC = torch.tensor([-1, 0, 1, 0]), torch.tensor([0, 1, 0, -1])        # up, right, down, left
P, ELITE, G, GENS, TRAIN_MOVES = 128, 16, 8, 200, 2000
TEST_GAMES, TEST_MOVES, TEST_SEED, PICK_SEED = 200, 20000, 999_983, 555_557
VARIANTS = {"worm wiring, capacitor": ("worm", True), "worm wiring, instant": ("worm", False),
            "dense, capacitor": ("dense", True)}


def masks(wiring):
    """which connections may exist: (H, E) from the senses, (H, H) from the neurons."""
    if wiring == "dense":
        return torch.ones(H, E), torch.ones(H, H)
    mi, mr = torch.zeros(H, E), torch.zeros(H, H)
    mi[:INTER] = 1                                                    # inter neurons read the senses
    mr[INTER:INTER + COMMAND, :INTER + COMMAND] = 1                   # command neurons read inter and each other
    mr[MOTOR, INTER:INTER + COMMAND] = 1                              # the motor neuron reads the command neurons
    return mi, mr


class Games:
    """n games of snake at once. The k-th food of a game is fixed by the seed, so every brain meets the same game."""
    def __init__(self, n, seed, copies=1):
        g = torch.Generator().manual_seed(seed)
        u = n // copies
        self.seq = torch.randint(0, S * S, (u, 700), generator=g).repeat(copies, 1)
        self.dir = torch.randint(0, 4, (u,), generator=g).repeat(copies)
        self.n, self.ar = n, torch.arange(n)
        self.stamp = torch.full((n, S * S), -10 ** 9)                 # the move on which the head entered each cell
        self.r, self.c = torch.full((n,), S // 2), torch.full((n,), S // 2)
        self.stamp[:, (S // 2) * S + S // 2] = 0
        z = lambda: torch.zeros(n, dtype=torch.long)
        self.t, self.length, self.score, self.hunger, self.ptr, self.moves, self.near = 0, z() + 3, z(), z(), z(), z(), z()
        self.alive, self.food = torch.ones(n, dtype=torch.bool), z()
        self._new_food(self.alive.clone())

    def _body(self, idx):                                             # is the cell snake, once the next move is made
        return self.stamp[self.ar, idx] > self.t + 1 - self.length

    def _new_food(self, need):
        for _ in range(8):                                            # next cell of the game's food list that is free
            cand = self.seq[self.ar, self.ptr % 700]
            self.ptr += need
            self.food = torch.where(need, cand, self.food)
            need = need & (self.stamp[self.ar, cand] > self.t - self.length)

    def _look(self, rel):
        d = (self.dir + rel) % 4
        r, c = self.r + DR[d], self.c + DC[d]
        out = (r < 0) | (r >= S) | (c < 0) | (c >= S)
        idx = r.clamp(0, S - 1) * S + c.clamp(0, S - 1)
        return r, c, idx, out | self._body(idx)

    def senses(self):
        fr, fc = self.food // S - self.r, self.food % S - self.c
        d2 = (self.dir + 1) % 4
        fwd, rgt = fr * DR[self.dir] + fc * DC[self.dir], fr * DR[d2] + fc * DC[d2]
        return torch.stack([self._look(-1)[3], self._look(0)[3], self._look(1)[3],
                            fwd > 0, fwd < 0, rgt < 0, rgt > 0], 1).double()

    def step(self, turn):
        """turn: (n,) -1 left / 0 straight / +1 right."""
        self.dir = torch.where(self.alive, (self.dir + turn) % 4, self.dir)
        r, c, idx, dead = self._look(0)
        go = self.alive & ~dead
        before = (self.food // S - self.r).abs() + (self.food % S - self.c).abs()
        self.t += 1
        self.r, self.c = torch.where(go, r, self.r), torch.where(go, c, self.c)
        self.stamp[self.ar[go], idx[go]] = self.t
        after = (self.food // S - self.r).abs() + (self.food % S - self.c).abs()
        self.near += go * (before - after)                            # +1 a step toward the food, -1 a step away
        eat = go & (idx == self.food)
        self.length += eat
        self.score += eat
        self.moves += go
        self.hunger = torch.where(eat, 0, self.hunger + 1)
        self._new_food(eat)
        self.alive = go & (self.hunger < HUNGER)


def hand_rule(x):
    """the reference player: toward the food unless that cell kills; never into a wall or body if a free cell exists."""
    dl, da, dr, fa, fb, fl, fr = (x[:, i] > 0.5 for i in range(E))
    turn = torch.where(~dr, 1, -1)                                    # 6. last resort: any free side
    turn = torch.where(~da, 0, turn)                                  # 5. straight on if free
    turn = torch.where(fb & ~fl & ~fr & ~dr, 1, turn)                 # 4. food straight behind: turn round
    turn = torch.where(fl & ~dl, -1, turn)                            # 3. food to the left and left is free
    turn = torch.where(fr & ~dr, 1, turn)                             # 2. food to the right and right is free
    return torch.where(fa & ~da, 0, turn)                             # 1. food ahead and ahead is free


# ---------------------------------------------------------------------------------- the batched copy, for evolution
def play_batched(pop, games_each, seed, max_moves):
    """pop: dict of (P, ...) tensors. -> food eaten (P, games), steps toward food (P, games)."""
    n = pop["thr"].shape[0]
    gm = Games(n * games_each, seed, copies=n)
    leak = torch.exp(-1 / torch.tensor(TAUS, dtype=torch.float64))[pop["tau"]][:, None]      # (P, 1, H)
    thr, bias = pop["thr"][:, None], pop["bias"][:, None]
    wi, wr = pop["win"].double() * S_IN, pop["wrec"].double() * S_REC
    v = torch.zeros(n, games_each, H, dtype=torch.float64)
    z = torch.zeros_like(v)
    for _ in range(max_moves):
        x = gm.senses().view(n, games_each, E)
        for _ in range(TICKS):
            inp = torch.einsum("phe,pge->pgh", wi, x) + torch.einsum("phk,pgk->pgh", wr, z) + bias
            v = leak * v + (1 - leak) * inp
            z = (v > thr).double() - (v < -thr).double()
        gm.step(z[..., MOTOR].long().view(-1))
        if not gm.alive.any():
            break
    return gm.score.view(n, games_each).double(), gm.near.view(n, games_each).double()


def evolve(job):
    name, seed, GENS = job                                            # (a new process does not see a changed global)
    wiring, capacitor = VARIANTS[name]
    torch.set_num_threads(1)
    g = torch.Generator().manual_seed(seed)
    mi, mr = masks(wiring)
    rt = lambda *s: torch.randint(-1, 2, s, generator=g)              # random -1 / 0 / +1
    pop = dict(win=rt(P, H, E) * mi.long(), wrec=rt(P, H, H) * mr.long(), thr=torch.ones(P, H, dtype=torch.float64),
               bias=torch.zeros(P, H, dtype=torch.float64),
               tau=torch.randint(0, len(TAUS), (P, H), generator=g) if capacitor else torch.zeros(P, H, dtype=torch.long))
    hist = []
    for gen in range(GENS):
        food, near = play_batched(pop, G, 1000 * seed + gen, TRAIN_MOVES)      # new games every generation
        fit = food.mean(1) + 0.002 * near.mean(1)                     # the small second term only orders snakes
        order = fit.argsort(descending=True)                          # that have not found any food yet
        hist.append(float(food.mean(1)[order[0]]))
        if gen == GENS - 1:
            break
        el = {k: t[order[:ELITE]] for k, t in pop.items()}
        a, b = (torch.randint(0, ELITE, (P - ELITE,), generator=g) for _ in range(2))
        kid = {}
        for k, t in el.items():                                       # each number from one of two kept parents
            take = torch.rand(t[a].shape, generator=g) < 0.5
            kid[k] = torch.where(take, t[a], t[b])
        ch = lambda t, p: torch.rand(t.shape, generator=g) < p
        kid["win"] = torch.where(ch(kid["win"], 0.03), rt(*kid["win"].shape), kid["win"]) * mi.long()
        kid["wrec"] = torch.where(ch(kid["wrec"], 0.03), rt(*kid["wrec"].shape), kid["wrec"]) * mr.long()
        kid["thr"] = (kid["thr"] * torch.exp(0.15 * torch.randn(kid["thr"].shape, generator=g, dtype=torch.float64)
                                             * ch(kid["thr"], 0.2))).clamp(0.05, 20)
        kid["bias"] = kid["bias"] + 0.15 * torch.randn(kid["bias"].shape, generator=g, dtype=torch.float64) * ch(kid["bias"], 0.2)
        if capacitor:
            kid["tau"] = torch.where(ch(kid["tau"], 0.03), torch.randint(0, len(TAUS), kid["tau"].shape, generator=g), kid["tau"])
        pop = {k: torch.cat([el[k], kid[k]]) for k in pop}
    best = {k: t[order[:ELITE]] for k, t in pop.items()}              # the champion = best of the last 16 on 64
    pick = play_batched(best, 64, PICK_SEED, 6000)[0].mean(1)         # games used for nothing else
    i = int(pick.argmax())
    return name, seed, {k: t[i] for k, t in best.items()}, hist


# ---------------------------------------------------------------------------------- the real neuron, for every score
def board_of(br):
    neurons = {}
    for i in range(H):
        w = {f"s{e}": int(br["win"][i, e]) for e in range(E) if br["win"][i, e] != 0}
        w.update({f"n{k}": int(br["wrec"][i, k]) for k in range(H) if br["wrec"][i, k] != 0})
        neurons[f"n{i}"] = dict(w=w, thr=float(br["thr"][i]), bias=float(br["bias"][i]), tau=TAUS[int(br["tau"][i])])
    return Board([f"s{e}" for e in range(E)], neurons, s_in=S_IN, s_rec=S_REC)


def play_real(br, noise=0.0, games=TEST_GAMES, seed=TEST_SEED, max_moves=TEST_MOVES, show=False):
    """br: one brain (or None for the hand rule), run on the real Universal neuron. noise: added to every sense."""
    gm = Games(games, seed)
    bd = board_of(br).start(games) if br else None
    g = torch.Generator().manual_seed(1)
    for _ in range(max_moves):
        x = gm.senses()
        if noise:
            x = x + noise * torch.randn(x.shape, generator=g, dtype=torch.float64)
        if bd:
            for _ in range(TICKS):
                z = bd.tick({f"s{e}": x[:, e] for e in range(E)})
            turn = z[f"n{MOTOR}"].long()
        else:
            turn = hand_rule(x)
        gm.step(turn)
        if show:
            draw(gm)
        if not gm.alive.any():
            break
    return gm


def draw(gm):
    body = (gm.stamp[0] > gm.t - gm.length[0]).view(S, S)
    rows = []
    for r in range(S):
        rows.append("".join("O" if (r, c) == (int(gm.r[0]), int(gm.c[0])) else "o" if body[r, c]
                            else "*" if r * S + c == int(gm.food[0]) else "." for c in range(S)))
    print("\x1b[H\x1b[J" + "\n".join(rows) + f"\nfood {int(gm.score[0])}   move {gm.t}", flush=True)
    time.sleep(0.02)


def stats(gm):
    s = gm.score.double()
    return dict(mean=float(s.mean()), median=float(s.median()), best=int(s.max()), worst=int(s.min()),
                moves=float(gm.moves.double().mean()), still_alive=int(gm.alive.sum()))


def score():
    saved = torch.load(HERE / "models" / "champions.pt")
    R = {"hand rule": {0.0: stats(play_real(None))}}
    print(f"food eaten per game, {TEST_GAMES} games the evolution never saw, real Universal neurons (board.py)")
    print(f"  {'brain':28s} {'evo seed':>8s} {'mean':>7s} {'median':>7s} {'best':>5s} {'worst':>6s} {'moves':>8s} {'links':>6s}   batched copy agrees")
    h = R["hand rule"][0.0]
    print(f"  {'hand rule':28s} {'-':>8s} {h['mean']:7.1f} {h['median']:7.0f} {h['best']:5d} {h['worst']:6d} {h['moves']:8.0f} {'-':>6s}")
    top = {}
    for name in VARIANTS:
        for seed, br in sorted(saved[name].items()):
            gm = play_real(br)
            st = stats(gm)
            fast = play_batched({k: t[None] for k, t in br.items()}, TEST_GAMES, TEST_SEED, TEST_MOVES)[0][0]
            st["same"] = int((fast == gm.score).sum())
            st["links"] = int((br["win"] != 0).sum() + (br["wrec"] != 0).sum())
            R.setdefault(name, {})[f"seed {seed}"] = st
            print(f"  {name:28s} {seed:8d} {st['mean']:7.1f} {st['median']:7.0f} {st['best']:5d} {st['worst']:6d} {st['moves']:8.0f} "
                  f"{st['links']:6d}   {st['same']} of {TEST_GAMES} games" + (f"   ({st['still_alive']} still alive at the move limit)" if st["still_alive"] else ""))
            if name not in top or st["mean"] > top[name][1]:
                top[name] = (seed, st["mean"], br)
    print("noise added to every sense (senses are 0 or 1); the best evolution seed of each brain; mean food per game")
    levels = (0.0, 0.1, 0.2, 0.4)
    print(f"  {'brain':28s} " + " ".join(f"{'noise ' + str(n):>10s}" for n in levels))
    for name, br in [("hand rule", None)] + [(n, top[n][2]) for n in VARIANTS]:
        row = [stats(play_real(br, n))["mean"] for n in levels]
        R.setdefault("noise", {})[name] = dict(zip(map(str, levels), row))
        print(f"  {name:28s} " + " ".join(f"{v:10.1f}" for v in row))
    br = top["worm wiring, capacitor"][2]
    print("leak chosen by evolution, worm wiring, capacitor (time constant in ticks: neurons): " +
          ", ".join(f"{t}: {int((br['tau'] == i).sum())}" for i, t in enumerate(TAUS)))
    R["history"] = saved["history"]
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "watch":
        best = torch.load(HERE / "models" / "champions.pt")["worm wiring, capacitor"]
        play_real(best[min(best)], games=1, show=True)
        sys.exit()
    if mode == "all":
        if len(sys.argv) > 2:                                         # a short trial run:  snake.py all <generations>
            GENS = int(sys.argv[2])
        t0, saved = time.time(), {"history": {}}
        with Pool(5) as pool:
            for name, seed, br, hist in pool.imap_unordered(evolve, [(n, s, GENS) for n in VARIANTS for s in (0, 1, 2)]):
                saved.setdefault(name, {})[seed] = br
                saved["history"][f"{name}, seed {seed}"] = hist
                print(f"evolved {name}, seed {seed}: best snake's mean food in training, generation 1 / {GENS // 2} / {GENS}: "
                      f"{hist[0]:.1f} / {hist[GENS // 2 - 1]:.1f} / {hist[-1]:.1f}   ({time.time() - t0:.0f} s)", flush=True)
        torch.save(saved, HERE / "models" / "champions.pt")
    score()
