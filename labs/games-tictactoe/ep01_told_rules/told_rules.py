"""
GAMES: TIC-TAC-TOE, EPISODE 1 - A PLAYER THAT IS TOLD THE RULES AND GIVEN AN INTENTION, FOUND BY EVOLUTION

Three claims, each with a test that cannot be passed by memorising:

  A. TOLD RULES   every game comes with a RULE CARD, given to the player as inputs, not as code:
                    8 inputs   which of the 8 lines count (1 = this line counts, 0 = it does not)
                    1 input    what completing a counted line does: +1 = whoever completes it WINS (normal play),
                               -1 = whoever completes it LOSES (misere play)
                  The game ends when a counted line is completed; a full board with none is a draw. Some cards are
                  never used in evolution (HELD OUT): a random fifth of the line sets, every card on which only
                  diagonals count, and the ordinary game itself (all 8 lines).
  B. INTENTION    1 more input: +1 = try to win, -1 = try to lose (under whatever the card says winning is).
  C. EVOLUTION    the player is a small network of standard universal-perceptron neurons (labs/neuron/, used
                  unchanged), every weight -1 / 0 / +1:
                    37 inputs (27 board: my stone / their stone / empty for each square, 9 card, 1 intention)
                      -> hidden neurons (output "relu") -> 9 neurons (output "relu"), one score per square
                  It plays the free square with the highest score (ties: the lowest-numbered square). Taken squares
                  cannot be chosen: that is the only rule of the game the program enforces for it. There is no
                  search at play time: one pass through the network is the move.
                  Weights and biases are found by evolution: a population plays games, the fitness of a player is
                  how often the game ended the way its intention said (+1 fulfilled, 0 draw, -1 the opposite),
                  the best are kept, and children are made by crossover and mutation. Opponents in evolution:
                  random, exact search that plays the card to win, and exact search that plays to stop the player's
                  intention (the last two make a random move a quarter of the time).

Reference players (never evolved, labelled wherever they appear):
  random          a random free square                                   (the floor)
  exact search    full game-tree search for the card and its intention: the best possible against an opponent that
                  plays to stop it. Against a random opponent it is NOT the best possible (it assumes the worst)
  best against    the square with the best average result if the opponent plays random squares from here on: the
  random          ceiling of every column measured against the random opponent
  gradient        the same network shape, trained by gradient descent to give the exact search's moves on the
                  seen cards. It is told the right move in every position; evolution is told only who won.

Evolution runs on a batched copy of the network's arithmetic (a whole population at once). EVERY RESULT PRINTED is
measured with the real `Universal` layers; the script prints in how many games the copy and the real layers make
exactly the same moves.

Not done here: learning within one session (a memory the player writes between games). See LESSON.md.

    python3 labs/games-tictactoe/ep01_told_rules/told_rules.py            # evolve + gradient reference + score (CPU, 4 processes, about 45 minutes)
    python3 labs/games-tictactoe/ep01_told_rules/told_rules.py score      # score the saved networks again
"""
import json
import random
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import universal_neuron as U  # noqa: E402

MODELS, LOG = HERE / "models", HERE / "log.txt"
LINES = [(0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6)]
LINE_NAMES = ["top row", "middle row", "bottom row", "left column", "middle column", "right column", "diagonal \\", "diagonal /"]
LINES_T = torch.tensor(LINES)
PW = 3 ** torch.arange(9)
N_IN = 37
TIE = torch.arange(9) / 1024.0                         # ties go to the lowest-numbered free square
RANDOM, EXACT, ADVERSARY = 0, 1, 2
OPP = {RANDOM: "random", EXACT: "exact search, plays the card to win", ADVERSARY: "exact search, plays to stop the intention"}

# ------------------------------------------------------------------------------ evolution settings
SIZES = {"16 hidden": (16,), "64 hidden": (64,), "256 hidden": (256,), "64 + 64 hidden": (64, 64)}
POP, ELITE, GAMES, GENS, SEEDS = 256, 32, 768, 1800, (0, 1)
MIX, LAZY = (0.4, 0.3, 0.3), 0.25                      # opponents in evolution: random / exact / adversary; random-move rate
ONE_SEED = ("256 hidden",)                            # evolved once only: one run of it takes about 24 minutes here
PICK_GAMES, PICK_SEED = 8192, 555_557
GRAD_GAMES, GRAD_STEPS, GRAD_BATCH = 120_000, 40_000, 512
TEST_N, TEST_SEED = 4000, 999_983                      # games per (card group, opponent): 1000 per intention and seat


def say(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    with LOG.open("a") as f:
        f.write(line + "\n")


# ------------------------------------------------------------------------------ the rule cards
def cards():
    """a card's line set is a number 1..255 (bit i = LINES[i] counts). -> {group name: [line sets]}"""
    diag = [64, 128, 192]
    rest = [c for c in range(1, 256) if c not in diag and c != 255]
    held = sorted(random.Random(2026).sample(rest, len(rest) // 5))
    return {"seen": [c for c in rest if c not in held], "held out: random line sets": held,
            "held out: only diagonals": diag, "held out: the ordinary game": [255]}


def card_name(c):
    return "+".join(LINE_NAMES[i] for i in range(8) if c >> i & 1)


# ------------------------------------------------------------------------------ exact game-tree search, every card
_Q = None


def solve():
    """Q[s, card, board, square]: the value to the player about to move of playing that square, with best play after,
    where completing a counted line is worth +1 (s = 0) or -1 (s = 1) to the player who completes it. -9 = taken.
    board = sum of digit x 3^square, digit 0 empty / 1 first player / 2 second player."""
    global _Q
    if _Q is not None:
        return _Q
    n = 3 ** 9
    pw = 3 ** np.arange(9)
    d = (np.arange(n)[:, None] // pw) % 3
    cx, co = (d == 1).sum(1), (d == 2).sum(1)
    mover = np.where(cx == co, 1, np.where(cx == co + 1, 2, 0))
    empties = (d == 0).sum(1)
    made = np.zeros((n, 9), dtype=np.int64)            # the lines the mover would complete by playing each square
    for li, (p, q, r) in enumerate(LINES):
        for a, o1, o2 in ((p, q, r), (q, p, r), (r, p, q)):
            made[:, a] |= ((d[:, a] == 0) & (d[:, o1] == mover) & (d[:, o2] == mover) & (mover > 0)).astype(np.int64) << li
    card = np.arange(256)
    Q = np.full((2, 256, n, 9), -9, dtype=np.int8)
    V = np.zeros((2, 256, n), dtype=np.int8)
    for k in range(1, 10):                             # boards with k empty squares, fewest first
        B = np.where((empties == k) & (mover > 0))[0]
        for a in range(9):
            Ba = B[d[B, a] == 0]
            nxt = Ba + mover[Ba] * pw[a]
            win = (made[Ba, a][None, :] & card[:, None]) != 0
            for s, worth in enumerate((1, -1)):
                Q[s][:, Ba, a] = np.where(win, worth, 0 if k == 1 else -V[s][:, nxt])
        V[:, :, B] = Q[:, :, B].max(-1)
    _Q = torch.from_numpy(Q), torch.from_numpy(V)
    return _Q


_QR = None


def solve_vs_random():
    """QR[s, card, board, square]: the same, but the value is the AVERAGE result when the other side then plays random
    free squares for the rest of the game and the mover keeps choosing the best square against that. Used only for the
    reference player "best against random" (the ceiling of the columns against the random opponent)."""
    global _QR
    if _QR is not None:
        return _QR
    n = 3 ** 9
    pw = 3 ** np.arange(9)
    d = (np.arange(n)[:, None] // pw) % 3
    cx, co = (d == 1).sum(1), (d == 2).sum(1)
    mover = np.where(cx == co, 1, np.where(cx == co + 1, 2, 0))
    empties = (d == 0).sum(1)
    made = np.zeros((n, 9), dtype=np.int64)
    for li, (p, q, r) in enumerate(LINES):
        for a, o1, o2 in ((p, q, r), (q, p, r), (r, p, q)):
            made[:, a] |= ((d[:, a] == 0) & (d[:, o1] == mover) & (d[:, o2] == mover) & (mover > 0)).astype(np.int64) << li
    card = np.arange(256)
    QR = np.full((2, 256, n, 9), -9, dtype=np.float32)
    E = np.zeros((2, 256, n), dtype=np.float32)        # the mover is the clever player
    M = np.zeros((2, 256, n), dtype=np.float32)        # the mover is the random player: value to the OTHER side
    for k in range(1, 10):
        B = np.where((empties == k) & (mover > 0))[0]
        for a in range(9):
            Ba = B[d[B, a] == 0]
            nxt = Ba + mover[Ba] * pw[a]
            win = (made[Ba, a][None, :] & card[:, None]) != 0
            for s, worth in enumerate((1.0, -1.0)):
                QR[s][:, Ba, a] = np.where(win, worth, 0 if k == 1 else M[s][:, nxt])
                M[s][:, Ba] += np.where(win, -worth, 0 if k == 1 else E[s][:, nxt]) / k
        E[:, :, B] = QR[:, :, B].max(-1)
    _QR = torch.from_numpy(QR)
    return _QR


# ------------------------------------------------------------------------------ the game, many at once
def play(player, P, L, mode, intent, opp, lazy, gen, shown=None):
    """P players (or one) each play the same G games. L, mode, intent, opp: (G,). In the first half of the games the
    player moves first. lazy: how often an exact-search opponent plays a random move instead.
    shown: (lines (G, 8), mode (G,)) the card the player is SHOWN, if not the true one (the controls).
    -> result (P, G): +1 the player won under the card, 0 draw, -1 it lost;  the player's moves (P, G, 5)."""
    Q = solve()[0]
    G = len(L)
    half = G // 2
    bits = (L[:, None] >> torch.arange(8) & 1).bool()
    s_lines, s_mode = (bits.float(), mode.float()) if shown is None else shown
    told = torch.cat([s_lines, s_mode[:, None], intent.float()[:, None]], 1)            # (G, 10): card + intention
    goal = mode * intent                               # +1: the player wants to complete a counted line itself
    b = torch.zeros(P, G, 9, dtype=torch.int8)         # 0 empty, 1 the player, 2 the opponent
    res = torch.zeros(P, G, dtype=torch.long)
    done = torch.zeros(P, G, dtype=torch.bool)
    moves = torch.full((P, G, 5), -1, dtype=torch.long)
    noise = torch.rand(G, 5, 9, generator=gen)         # the same dice for every player
    slack = torch.rand(G, 5, generator=gen) < lazy
    for ply in range(9):
        k, stone = ply // 2, 1 if ply % 2 == 0 else 2  # stone: the mover's digit in the search's numbering
        for first in (True, False):
            cols = slice(0, half) if first else slice(half, G)
            mine = (ply % 2 == 0) == first             # is it the player's move in these games
            bb, me = b[:, cols], 1 if mine else 2
            idx = (torch.where(bb == me, stone, torch.where(bb == 0, 0, 3 - stone)) * PW).sum(-1)
            free = bb == 0
            if mine:
                x = torch.cat([bb == 1, bb == 2, free], -1).float()
                x = torch.cat([x, told[cols].expand(P, -1, -1)], -1)
                a = player(x, free, dict(idx=idx, L=L[cols], goal=goal[cols], active=~done[:, cols], noise=noise[cols, k]))
                moves[:, cols, k] = a
            else:
                want = torch.where(opp[cols] == EXACT, mode[cols], goal[cols])           # what the opponent plays for
                q = Q[(want < 0).long(), L[cols], idx].float()
                q = torch.where(((opp[cols] == RANDOM) | slack[cols, k])[:, None], torch.zeros(()), q)
                a = (q + noise[cols, k]).masked_fill(~free, -99).argmax(-1)
            act = ~done[:, cols]
            nb = bb.scatter(2, a[..., None], me)
            made = ((nb[..., LINES_T] == me).all(-1) & bits[cols]).any(-1) & act
            res[:, cols] = torch.where(made, (1 if mine else -1) * mode[cols], res[:, cols])
            b[:, cols] = torch.where(act[..., None], nb, bb)
            done[:, cols] |= made
    return res, moves


def choose(scores, free):
    return (scores - TIE).masked_fill(~free, -1e9).argmax(-1)


# ------------------------------------------------------------------------------ players
class Net(torch.nn.Module):
    """the player: layers of standard universal-perceptron neurons, weights -1 / 0 / +1, output relu."""
    def __init__(self, hidden):
        super().__init__()
        sizes = [N_IN, *hidden, 9]
        self.layers = torch.nn.ModuleList(U.Universal(a, b, out="relu", memory=False, rec=False) for a, b in zip(sizes, sizes[1:]))

    def forward(self, x):
        for layer in self.layers:
            x = layer(x, None)[0]
        return x


def real_player(net):
    @torch.no_grad()
    def f(x, free, ctx):
        return choose(net(x.reshape(-1, N_IN)).view(*x.shape[:2], 9), free)
    return f


def copy_player(pop):
    """the batched copy: pop = dict(W=[(P, out, in) ...], b=[(P, out) ...]), weights -1 / 0 / +1."""
    def f(x, free, ctx):
        for W, b in zip(pop["W"], pop["b"]):
            x = torch.relu(torch.bmm(x, W.transpose(1, 2)) + b[:, None])
        return choose(x, free)
    return f


def random_player(x, free, ctx):
    return ctx["noise"].expand(free.shape).masked_fill(~free, -1).argmax(-1)


def exact_player(x, free, ctx):
    q = solve()[0][(ctx["goal"] < 0).long(), ctx["L"], ctx["idx"]].float()
    return (q + ctx["noise"]).masked_fill(~free, -99).argmax(-1)


def best_vs_random_player(x, free, ctx):
    q = solve_vs_random()[(ctx["goal"] < 0).long(), ctx["L"], ctx["idx"]]
    return (q + ctx["noise"] * 1e-4).masked_fill(~free, -99).argmax(-1)


def to_real(hidden, Ws, bs):
    """one evolved player -> real Universal layers holding exactly its -1 / 0 / +1 weights. The layer's own weight
    rule is weight = round(raw / mean|raw|) clamped to -1..+1, times mean|raw|; the raw numbers are set so that
    mean|raw| is exactly 1 (one non-zero entry carries the difference), which makes the layer's weights the evolved ones."""
    net = Net(hidden)
    with torch.no_grad():
        for layer, W, b in zip(net.layers, Ws, bs):
            raw = W.clone().float()
            nz = raw.nonzero()
            if len(nz):
                i, j = nz[0]
                raw[i, j] *= 1 + raw.numel() - len(nz)
            layer.win.parametrizations.weight.original.copy_(raw)
            layer.win.bias.copy_(b)
            assert torch.equal(layer.win.weight, W.float()), "the real layer does not hold the evolved weights"
    return net.eval()


# ------------------------------------------------------------------------------ evolution
def deal(G, pool, gen, mix=MIX):
    """G games: card, mode, intention, opponent."""
    pick = lambda n, k: torch.randint(0, n, (k,), generator=gen)
    L = torch.tensor(pool)[pick(len(pool), G)]
    mode, intent = pick(2, G) * 2 - 1, pick(2, G) * 2 - 1
    opp = torch.multinomial(torch.tensor(mix), G, replacement=True, generator=gen)
    return L, mode, intent, opp


def evolve(job):
    name, seed, gens = job
    hidden = SIZES[name]
    torch.set_num_threads(1)
    solve()
    g = torch.Generator().manual_seed(1000 * seed + list(SIZES).index(name))
    seen = cards()["seen"]
    sizes = [N_IN, *hidden, 9]
    shapes = list(zip(sizes[1:], sizes))
    tri = lambda *s: torch.randint(-1, 2, s, generator=g).float()
    pop = dict(W=[tri(POP, o, i) * (torch.rand(POP, o, i, generator=g) < 0.5) for o, i in shapes],
               b=[torch.zeros(POP, o) for o, _ in shapes])
    hist, t0 = [], time.time()
    for gen in range(gens):
        L, mode, intent, opp = deal(GAMES, seen, g)                    # new games every generation
        res, _ = play(copy_player(pop), POP, L, mode, intent, opp, LAZY, g)
        fit = (res * intent).float().mean(1)                           # +1 fulfilled, 0 draw, -1 the opposite
        order = fit.argsort(descending=True)
        hist.append(float(fit[order[:ELITE]].mean()))
        if gen % 100 == 0:
            print(f"    {name}: generation {gen}, kept players' mean fitness {hist[-1]:+.3f}  ({time.time() - t0:.0f} s)", flush=True)
        if gen == gens - 1:
            break
        keep = order[:ELITE]
        pa, pb = (keep[torch.randint(0, ELITE, (POP - ELITE,), generator=g)] for _ in range(2))
        rate = 10 ** (-3 + 1.5 * torch.rand(POP - ELITE, 1, 1, generator=g))            # each child: 0.1% to 3% of its numbers change
        new = dict(W=[], b=[])
        for W, b in zip(pop["W"], pop["b"]):
            take = torch.rand(POP - ELITE, W.shape[1], 1, generator=g) < 0.5            # crossover: whole neurons from either parent
            kw, kb = torch.where(take, W[pa], W[pb]), torch.where(take[..., 0], b[pa], b[pb])
            kw = torch.where(torch.rand(kw.shape, generator=g) < rate, tri(*kw.shape), kw)
            step = (torch.randint(0, 2, kb.shape, generator=g) * 2 - 1) * 0.25          # a bias moves by a quarter
            kb = (kb + step * (torch.rand(kb.shape, generator=g) < rate[..., 0])).clamp(-8, 8)
            new["W"].append(torch.cat([W[keep], kw]))
            new["b"].append(torch.cat([b[keep], kb]))
        pop = new
    best = dict(W=[W[order[:ELITE]] for W in pop["W"]], b=[b[order[:ELITE]] for b in pop["b"]])
    gp = torch.Generator().manual_seed(PICK_SEED)                      # the champion = best of the kept players on
    L, mode, intent, opp = deal(PICK_GAMES, seen, gp)                  # games (seen cards) used for nothing else
    res, _ = play(copy_player(best), ELITE, L, mode, intent, opp, LAZY, gp)
    i = int((res * intent).float().mean(1).argmax())
    return name, [W[i] for W in best["W"]], [b[i] for b in best["b"]], hist, time.time() - t0


# ------------------------------------------------------------------------------ the gradient reference (not evolved)
def train_gradient(job):
    name, seed = job
    hidden = SIZES[name]
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    Q = solve()[0]
    rows = []

    def recorder(x, free, ctx):                         # positions met by a player that mixes random and exact moves
        q = Q[(ctx["goal"] < 0).long(), ctx["L"], ctx["idx"]].masked_fill(~free, -99)
        keep = ctx["active"][0]
        rows.append((x[0][keep], free[0][keep], (q == q.max(-1, keepdim=True).values)[0][keep]))
        coin = torch.rand(free.shape[:2], generator=g) < 0.5
        return torch.where(coin, random_player(x, free, ctx), exact_player(x, free, ctx))

    L, mode, intent, opp = deal(GRAD_GAMES, cards()["seen"], g)
    play(recorder, 1, L, mode, intent, opp, 0.5, g)
    X, F, R = (torch.cat([r[i] for r in rows]) for i in range(3))
    net = Net(hidden)
    opt = torch.optim.Adam(net.parameters(), 1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, GRAD_STEPS)
    for step in range(GRAD_STEPS):
        j = torch.randint(0, len(X), (GRAD_BATCH,), generator=g)
        lp = torch.log_softmax(net(X[j]).masked_fill(~F[j], -1e9), -1)
        loss = -torch.logsumexp(lp.masked_fill(~R[j], -1e9), -1).mean()                 # any of the right moves will do
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    net.eval()
    with torch.no_grad():
        ok = float(R.gather(1, choose(net(X), F)[:, None]).float().mean())
    return name, net.state_dict(), len(X), ok


# ------------------------------------------------------------------------------ scoring
def wdl(res, mask):
    r = res[mask]
    return [int((r == 1).sum()), int((r == 0).sum()), int((r == -1).sum())]


def test_games(player, pool, opp_kind, seed, view="true"):
    """TEST_N games on cards from pool against one kind of opponent. -> result (G,), the games, the player's moves."""
    g = torch.Generator().manual_seed(seed)
    L, mode, intent, _ = deal(TEST_N, pool, g)
    opp = torch.full((TEST_N,), opp_kind)
    shown = None
    if view == "zeroed":                                # the control: the card inputs are all 0
        shown = (torch.zeros(TEST_N, 8), torch.zeros(TEST_N))
    elif view == "shuffled":                            # the control: it is shown the card of a different game
        perm = torch.randperm(TEST_N, generator=torch.Generator().manual_seed(seed + 1))
        shown = ((L[perm][:, None] >> torch.arange(8) & 1).float(), mode[perm].float())
    res, moves = play(player, 1, L, mode, intent, opp, 0.0, g, shown)
    first = torch.arange(TEST_N) < TEST_N // 2
    return res[0], dict(L=L, mode=mode, intent=intent, first=first), moves[0]


def boards(n, gen):
    """n boards (digits: 1 first player, 2 second) reached by placing 0 to 7 stones in turn at random, keeping only
    boards with no line of any kind complete, so that the game is still on under every card."""
    m = torch.randint(0, 8, (3 * n, 1), generator=gen)
    rank = torch.rand(3 * n, 9, generator=gen).argsort(1).argsort(1)
    b = torch.where(rank < (m + 1) // 2, 1, torch.where(rank < m, 2, 0))
    line = b[:, LINES_T]
    ok = ~((line == 1).all(2) | (line == 2).all(2)).any(1)
    return b[ok][:n]


def swap_test(player, group_pool, kind, n, seed):
    """the same board with a changed card (or a changed intention).
    kind: "mode" normal <-> misere; "line" one line switched on or off; "intention" win <-> lose.
    Only pairs where the set of right moves (exact search) differs are counted."""
    Q = solve()[0]
    g = torch.Generator().manual_seed(seed)
    b = boards(n, g)                                    # digits: 1 first player, 2 second
    n = len(b)
    stones = (b > 0).sum(1)
    me = torch.where(stones % 2 == 0, 1, 2)[:, None]    # the mover
    idx = (b * PW).sum(1)
    free = b == 0
    board_x = torch.cat([b == me, (b > 0) & (b != me), free], 1).float()
    LA = torch.tensor(group_pool)[torch.randint(0, len(group_pool), (n,), generator=g)]
    modeA, intA = (torch.randint(0, 2, (n,), generator=g) * 2 - 1 for _ in range(2))
    LB, modeB, intB = LA.clone(), modeA.clone(), intA.clone()
    if kind == "mode":
        modeB = -modeA
    elif kind == "intention":
        intB = -intA
    else:
        LB = LA ^ (1 << torch.randint(0, 8, (n,), generator=g))
    ok = LB > 0
    dice = torch.rand(n, 9, generator=g)
    out = {}
    picks, rights = [], []
    for L, mode, intent in ((LA, modeA, intA), (LB, modeB, intB)):
        L = torch.where(ok, L, LA)
        x = torch.cat([board_x, (L[:, None] >> torch.arange(8) & 1).float(), mode[:, None].float(), intent[:, None].float()], 1)
        q = Q[(mode * intent < 0).long(), L, idx].masked_fill(~free, -99)
        rights.append(q == q.max(1, keepdim=True).values)
        picks.append(player(x[None], free[None], dict(idx=idx[None], L=L, goal=mode * intent, noise=dice))[0])
    differ = ok & (rights[0] != rights[1]).any(1)
    apart = differ & ~(rights[0] & rights[1]).any(1)                   # no move is right under both: it MUST change
    rA, rB = (r.gather(1, p[:, None])[:, 0] for r, p in zip(rights, picks))
    changed = picks[0] != picks[1]
    nfree = free.sum(1).float()
    luck = (rights[0].sum(1) / nfree) * (rights[1].sum(1) / nfree)     # a random free square, twice
    for key, m in (("right moves differ", differ), ("no move right under both", apart)):
        k = int(m.sum())
        out[key] = dict(pairs=k, changed=float(changed[m].float().mean()), right_before=float(rA[m].float().mean()),
                        right_after=float(rB[m].float().mean()), right_both=float((rA & rB)[m].float().mean()),
                        random_right_both=float(luck[m].mean()))
    return out


def pct(t):
    n = max(1, sum(t))
    return f"{100 * t[0] / n:3.0f}/{100 * t[1] / n:3.0f}/{100 * t[2] / n:3.0f}"


def score():
    t0 = time.time()
    LOG.write_text(LOG.read_text().split("=" * 118)[0] if LOG.exists() else "")       # keep the training lines, rewrite the rest
    groups = cards()
    Q, V = solve()
    R = dict(design=dict(inputs=N_IN, sizes={k: list(v) for k, v in SIZES.items()}, population=POP, kept=ELITE, games_per_generation=GAMES,
                         generations=GENS, opponents_in_evolution=dict(zip(("random", "exact", "adversary"), MIX)), random_move_rate=LAZY,
                         test_games_per_cell=TEST_N // 4),
             cards={k: v for k, v in groups.items()})
    say("=" * 118)
    say("THE RULE CARDS")
    say(f"  line sets: 255 (every non-empty set of the 8 lines), each as normal and as misere = 510 cards")
    for k, v in groups.items():
        say(f"  {k:32s} {len(v):3d} line sets = {2 * len(v):3d} cards" + ("" if len(v) > 3 else "   (" + "; ".join(card_name(c) for c in v) + ")"))
    say("  held-out random line sets (bit i = line i counts; lines in the order " + ", ".join(LINE_NAMES) + "):")
    say("    " + " ".join(f"{c:08b}"[::-1] for c in groups["held out: random line sets"]))
    v0 = {m: [int(V[s, c, 0]) for c in range(1, 256)] for s, m in enumerate(("normal", "misere"))}
    for m, v in v0.items():
        R.setdefault("game_values", {})[m] = dict(first_wins=v.count(1), draw=v.count(0), second_wins=v.count(-1))
        say(f"  exact search, {m} play, all 255 line sets: the first player wins {v.count(1)}, "
            f"draw {v.count(0)}, the second player wins {v.count(-1)}")

    saved = torch.load(MODELS / "evolved.pt", weights_only=False)
    players, kinds = {"random": random_player, "exact search": exact_player, "best against random": best_vs_random_player}, {}
    say("=" * 118)
    say("EVOLUTION (fitness = mean of +1 fulfilled / 0 draw / -1 opposite, over the generation's games; the kept players' mean)")
    say(f"  population {POP}, {ELITE} kept, {GAMES} new games per generation, seen cards only")
    say(f"  {'network':24s} {'weights':>8s} {'not zero':>9s} {'generations':>11s} {'gen 1':>7s} {'middle':>7s} {'last':>7s} {'seconds':>8s}")
    R["evolution"] = {}
    for name, d in saved.items():
        nw, nz = sum(W.numel() for W in d["W"]), sum(int((W != 0).sum()) for W in d["W"])
        h = d["history"]
        R["evolution"][name] = dict(weights=nw, not_zero=nz, generations=len(h), history=h, seconds=d["seconds"])
        say(f"  {name:24s} {nw:8d} {nz:9d} {len(h):11d} {h[0]:+7.3f} {h[len(h) // 2]:+7.3f} {h[-1]:+7.3f} {d['seconds']:8.0f}")
        net = to_real(d["hidden"], d["W"], d["b"])
        players[f"evolved, {name}"] = real_player(net)
        kinds[f"evolved, {name}"] = copy_player(dict(W=[W[None] for W in d["W"]], b=[b[None] for b in d["b"]]))
    gp = torch.Generator().manual_seed(PICK_SEED + 1)
    L, mode, intent, opp = deal(PICK_GAMES, groups["seen"], gp)
    say(f"  the same fitness measured on {PICK_GAMES} fresh games of the kind evolution used (seen cards, the same mix of opponents):")
    for pname, pl in players.items():
        res, _ = play(pl, 1, L, mode, intent, opp, LAZY, torch.Generator().manual_seed(PICK_SEED + 2))
        R["evolution"].setdefault("fitness_on_fresh_games", {})[pname] = float((res[0] * intent).float().mean())
        say(f"    {pname:32s} {R['evolution']['fitness_on_fresh_games'][pname]:+.3f}")
    grad = torch.load(MODELS / "gradient.pt", weights_only=False) if (MODELS / "gradient.pt").exists() else {}
    if grad:
        say("GRADIENT REFERENCE (NOT evolved: trained to give the exact search's moves on positions from seen cards)")
    for name, d in grad.items():
        net = Net(SIZES[name])
        net.load_state_dict(d["state_dict"])
        players[f"gradient, {name}"] = real_player(net.eval())
        R.setdefault("gradient", {})[name] = dict(positions=d["positions"], right_on_training_positions=d["right"])
        say(f"  {name:16s} trained on {d['positions']:,} positions; gives a right move on {100 * d['right']:.1f}% of them")

    # ---- every game table
    say("=" * 118)
    say(f"GAMES. Each cell: won / drew / lost under the card, in % of {TEST_N // 4} games (cards and modes drawn at random from the group).")
    say("All networks are run on the real Universal layers. 'first' = the player moves first.")
    T = {}
    for pname, pl in players.items():
        say(f"\n  {pname}")
        say(f"    {'intention':9s} {'opponent':42s} {'seat':6s} " + " ".join(f"{k.replace('held out: ', 'HELD OUT '):>27s}" for k in groups))
        same = total = 0
        for oi, oname in OPP.items():
            cell = {}
            for gi, (gname, pool) in enumerate(groups.items()):
                res, gm, moves = test_games(pl, pool, oi, TEST_SEED + 10 * gi + oi)
                if pname in kinds:
                    _, _, mv2 = test_games(kinds[pname], pool, oi, TEST_SEED + 10 * gi + oi)
                    same += int((moves == mv2).all(1).sum())
                    total += TEST_N
                for it, iname in ((1, "WIN"), (-1, "LOSE")):
                    for first in (True, False):
                        cell[(iname, first, gname)] = wdl(res, (gm["intent"] == it) & (gm["first"] == first))
                    for md, mname in ((1, "normal"), (-1, "misere")):
                        T.setdefault(pname, {})[f"{oname} | {iname} | {mname} | {gname}"] = wdl(res, (gm["intent"] == it) & (gm["mode"] == md))
            for iname in ("WIN", "LOSE"):
                for first in (True, False):
                    say(f"    {iname:9s} {oname:42s} {'first' if first else 'second':6s} " +
                        " ".join(f"{pct(cell[(iname, first, k)]):>27s}" for k in groups))
                    for k in groups:
                        T[pname][f"{oname} | {iname} | {'first' if first else 'second'} | {k}"] = cell[(iname, first, k)]
        if pname in kinds:
            T[pname]["batched copy, games with identical moves"] = [same, total]
            say(f"    the batched copy used in evolution makes exactly the same moves in {same} of {total} games")
    R["games"] = T

    # ---- summary: intention fulfilled
    def fulfilled(pname, oname, iname, gnames):
        t = [0, 0, 0]
        for k in gnames:
            for seat in ("first", "second"):
                t = [a + b for a, b in zip(t, T[pname][f"{oname} | {iname} | {seat} | {k}"])]
        return 100 * (t[0] if iname == "WIN" else t[2]) / sum(t)

    held = [k for k in groups if k != "seen"]
    say("=" * 118)
    say("SUMMARY: how often the game ended the way the intention said (% of games; WIN = it won, LOSE = it lost), both seats together")
    say(f"  {'player':32s} " + " ".join(f"{c:>13s}" for c in ("WIN rnd seen", "WIN rnd held", "LOSE rnd seen", "LOSE rnd held",
                                                               "WIN adv seen", "WIN adv held", "LOSE adv seen", "LOSE adv held")))
    R["summary"] = {}
    for pname in players:
        row = [fulfilled(pname, OPP[o], i, gs) for o in (RANDOM, ADVERSARY) for i in ("WIN", "LOSE") for gs in (["seen"], held)]
        R["summary"][pname] = row
        say(f"  {pname:32s} " + " ".join(f"{v:13.1f}" for v in row))
    say("  rnd = against the random opponent; adv = against exact search playing to stop the intention; held = the three held-out groups together")

    def opposite(pname, oname, iname, gnames):
        t = [0, 0, 0]
        for k in gnames:
            for seat in ("first", "second"):
                t = [a + b for a, b in zip(t, T[pname][f"{oname} | {iname} | {seat} | {k}"])]
        return 100 * (t[2] if iname == "WIN" else t[0]) / sum(t)

    say("\nTHE OPPOSITE of the intention happened (% of games; WIN = it lost, LOSE = it won), against exact search playing to stop the intention")
    say(f"  {'player':32s} " + " ".join(f"{c:>13s}" for c in ("WIN seen", "WIN held", "LOSE seen", "LOSE held")))
    R["opposite_vs_adversary"] = {}
    for pname in players:
        row = [opposite(pname, OPP[ADVERSARY], i, gs) for i in ("WIN", "LOSE") for gs in (["seen"], held)]
        R["opposite_vs_adversary"][pname] = row
        say(f"  {pname:32s} " + " ".join(f"{v:13.1f}" for v in row))

    say("\nBY HELD-OUT GROUP: intention fulfilled, % of games against the random opponent, WIN / LOSE")
    say(f"  {'player':32s} " + " ".join(f"{k.replace('held out: ', 'HELD OUT '):>27s}" for k in groups))
    for pname in players:
        say(f"  {pname:32s} " + " ".join(f"{fulfilled(pname, OPP[RANDOM], 'WIN', [k]):>13.1f} /{fulfilled(pname, OPP[RANDOM], 'LOSE', [k]):>5.1f}       " for k in groups))

    say("\nBY MODE AND INTENTION (the four combinations), intention fulfilled, % of games against the random opponent, seen / held out")
    say(f"  {'player':32s} " + " ".join(f"{c:>17s}" for c in ("normal, WIN", "normal, LOSE", "misere, WIN", "misere, LOSE")))
    R["by_mode"] = {}
    for pname in players:
        row = []
        for md in ("normal", "misere"):
            for iname in ("WIN", "LOSE"):
                for gs in (["seen"], held):
                    t = [sum(T[pname][f"{OPP[RANDOM]} | {iname} | {md} | {k}"][i] for k in gs) for i in range(3)]
                    row.append(100 * (t[0] if iname == "WIN" else t[2]) / sum(t))
        R["by_mode"][pname] = row
        say(f"  {pname:32s} " + " ".join(f"{row[i]:8.1f} /{row[i + 1]:6.1f}" for i in range(0, 8, 2)))

    # ---- the controls
    say("=" * 118)
    say("CONTROL: the same network, but the 9 card inputs are zeroed, or it is shown the card of a different game.")
    say("Intention fulfilled, % of games, both intentions and seats together (the game itself still follows the true card).")
    say(f"  {'player':32s} {'opponent':10s} " + " ".join(f"{c:>14s}" for c in ("seen: true", "zeroed", "shuffled", "held: true", "zeroed", "shuffled")))
    R["control"] = {}
    for pname, pl in players.items():
        if "evolved" not in pname and "gradient" not in pname:
            continue
        for oi in (RANDOM, ADVERSARY):
            row = []
            for gs in (["seen"], held):
                for view in ("true", "zeroed", "shuffled"):
                    ful = n = 0
                    for k in gs:
                        res, gm, _ = test_games(pl, groups[k], oi, TEST_SEED + 1000 + 10 * list(groups).index(k) + oi, view)
                        ful += int((res * gm["intent"] == 1).sum())
                        n += TEST_N
                    row.append(100 * ful / n)
            R["control"][f"{pname} | {OPP[oi]}"] = row
            say(f"  {pname:32s} {'random' if oi == RANDOM else 'adversary':10s} " + " ".join(f"{v:14.1f}" for v in row))

    # ---- the swap tests
    say("=" * 118)
    say("SWAP TEST: one board, shown twice with one thing changed. Right move = any move exact search finds best for that card and intention.")
    say("  'differ' = pairs where the set of right moves is not the same before and after;  'must change' = pairs where no move is right both times.")
    say("  A player that ignores the changed input makes the same move twice, so on 'must change' pairs it is right both times in 0%.")
    R["swap"] = {}
    for kind, what in (("mode", "CARD: normal <-> misere"), ("line", "CARD: one line switched on or off"), ("intention", "INTENTION: win <-> lose")):
        say(f"\n  {what}")
        say(f"    {'player':32s} {'cards':28s} {'differ':>7s} {'moved':>6s} {'right 1st':>9s} {'right 2nd':>9s} {'both':>6s} | "
            f"{'must chg':>8s} {'moved':>6s} {'both right':>10s} {'random both':>11s}")
        for pname, pl in players.items():
            if pname.startswith("random"):
                continue
            for gi, (gname, pool) in enumerate((("seen", groups["seen"]), ("held out (all three groups)", sum((groups[k] for k in held), [])))):
                s = swap_test(pl, pool, kind, 20000, 31 + gi)
                R["swap"][f"{kind} | {pname} | {gname}"] = s
                a, c = s["right moves differ"], s["no move right under both"]
                say(f"    {pname:32s} {gname:28s} {a['pairs']:7d} {100 * a['changed']:5.1f}% {100 * a['right_before']:8.1f}% {100 * a['right_after']:8.1f}% "
                    f"{100 * a['right_both']:5.1f}% | {c['pairs']:8d} {100 * c['changed']:5.1f}% {100 * c['right_both']:9.1f}% {100 * c['random_right_both']:10.1f}%")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    say(f"\n-> results.json   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    torch.set_num_threads(1)
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    MODELS.mkdir(exist_ok=True)
    if mode in ("all", "evolve"):                                      # told_rules.py evolve <generations> <seed>
        gens = int(sys.argv[2]) if len(sys.argv) > 2 else GENS
        seeds = (int(sys.argv[3]),) if len(sys.argv) > 3 else SEEDS
        path = MODELS / "evolved.pt"
        for seed in seeds:                                             # one batch of 4 processes per seed
            if seed == SEEDS[0]:
                LOG.write_text("")
            saved = torch.load(path, weights_only=False) if path.exists() and seed != SEEDS[0] else {}
            t0 = time.time()
            with Pool(4) as pool:
                for name, W, b, hist, secs in pool.imap_unordered(evolve, [(n, seed, gens) for n in SIZES if seed == SEEDS[0] or n not in ONE_SEED]):
                    saved[f"{name}, seed {seed}"] = dict(W=W, b=b, history=hist, seconds=secs, hidden=SIZES[name], size=name, seed=seed,
                                                         state_dict=to_real(SIZES[name], W, b).state_dict())
                    say(f"evolved {name}, seed {seed}: kept players' mean fitness, generation 1 / {gens // 2} / {gens}: "
                        f"{hist[0]:+.3f} / {hist[gens // 2 - 1]:+.3f} / {hist[-1]:+.3f}   ({time.time() - t0:.0f} s)")
            torch.save(dict(sorted(saved.items(), key=lambda kv: (list(SIZES).index(kv[1]["size"]), kv[1]["seed"]))), path)
    if mode in ("all", "gradient"):
        t0, saved = time.time(), {}
        with Pool(4) as pool:
            for name, sd, n, ok in pool.imap_unordered(train_gradient, [(n, 0) for n in SIZES]):
                saved[name] = dict(state_dict=sd, positions=n, right=ok, hidden=SIZES[name])
                say(f"gradient reference {name}: a right move on {100 * ok:.1f}% of its {n:,} training positions   ({time.time() - t0:.0f} s)")
        torch.save({n: saved[n] for n in SIZES}, MODELS / "gradient.pt")
    if mode in ("all", "score"):
        score()
