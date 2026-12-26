"""
STACKS EPISODE 8, PART 2 - THE LEARNING STACK PLAYS TIC-TAC-TOE. Standard library only.

The standard module (module.py) is given the rules only as "these are the squares you may take". For every square it
may take, the option is the board as it would be after taking it, described by cues at up to three levels:

    level 1  cell    "square 4 is mine"                         27 cues   (9 squares x mine / theirs / empty)
    level 2  line    "the top row reads mine, mine, empty"     216 cues   (8 lines x 27 fillings): 3 cells on together
    level 3  board   the whole board                         up to 5478   9 cells on together
    grow             level 1, and the module makes its own pairs of cells where its surprise stays high (module.py)

The board is always described from the learner's side (mine / theirs), so it plays first or second with one table.
Outcome: +1 a win, -1 a loss, 0 a draw, given at the end of the game; 0 after every other move.
Each ARM is a different set of levels. A life = GAMES games against one opponent, learning all the way, with the same
curiosity noise as episode 10 (EXPLORE 0.1: a random legal square instead of the best one). Then learning and
curiosity are switched off and it plays TEST games against the random player and TEST against the perfect player
(minimax; picks at random among its best moves), going first in half of them.
Control: the same module with an empty table. Its ties are broken at random, so it plays at random.
GOAL FLIP: the trained module, table untouched, is told goal = -1 (get the least) and plays the random player again.

    python3 labs/stacks/ep08_learning_module/tictactoe.py          # CPU, 4 processes, some minutes
    python3 labs/stacks/ep08_learning_module/tictactoe.py 500      # a short trial: 500 games per life
"""
import json
import random
import sys
from functools import lru_cache
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from module import Module  # noqa: E402

GAMES, TEST, SEEDS, EXPLORE, TINY, BIG = 20000, 2000, (0, 1, 2), 0.1, 0.001, 100.0
BLOCKS = (100, 300, 1000, 3000, 10000, 20000)
LINES = ((0, 1, 2), (3, 4, 5), (6, 7, 8), (0, 3, 6), (1, 4, 7), (2, 5, 8), (0, 4, 8), (2, 4, 6))
ARMS = {"cells": ("cell",), "lines": ("line",), "board": ("board",), "cells + lines": ("cell", "line"),
        "cells + lines + board": ("cell", "line", "board"), "cells, grows its own pairs": ("cell", "grow"),
        "cells, grows to triples": ("cell", "grow", "deep")}
TRAINERS = ("random", "perfect", "both", "itself")      # both: random or perfect, a coin per game; itself: its own table


def winner(b):
    for i, j, k in LINES:
        if b[i] != "." and b[i] == b[j] == b[k]:
            return b[i]
    return "draw" if "." not in b else None


@lru_cache(maxsize=None)
def minimax(b, turn):
    """-> (value for X: +1 / 0 / -1, the best squares for the player to move)."""
    w = winner(b)
    if w:
        return {"X": 1, "O": -1, "draw": 0}[w], ()
    vals = {i: minimax(b[:i] + turn + b[i + 1:], "O" if turn == "X" else "X")[0] for i in range(9) if b[i] == "."}
    best = (max if turn == "X" else min)(vals.values())
    return best, tuple(i for i, v in vals.items() if v == best)


def cues(b, me, levels):
    """the board from `me`'s side: m = mine, t = theirs, . = empty."""
    s = "".join("." if c == "." else "m" if c == me else "t" for c in b)
    out = {}
    if "cell" in levels:
        out.update({f"c{i}{s[i]}": 1.0 for i in range(9)})
    if "line" in levels:
        out.update({f"l{n}{s[i]}{s[j]}{s[k]}": 1.0 for n, (i, j, k) in enumerate(LINES)})
    if "board" in levels:
        out["b" + s] = 1.0
    return out


def game(M, levels, opponent, rng, first, goal=1, explore=EXPLORE, twin=None):
    """one game. M plays `first` ("X" moves first). -> +1 M won, 0 draw, -1 M lost.
    opponent "itself": `twin` (a second module reading and writing the SAME table) plays the other side and learns too."""
    me, b, turn = first, "." * 9, "X"
    if opponent == "both":
        opponent = rng.choice(("random", "perfect"))
    while True:
        free = [i for i in range(9) if b[i] == "."]
        if turn == me:
            noise = [rng.choice((-TINY, TINY)) for _ in free]
            if rng.random() < explore:
                noise[rng.randrange(len(free))] = BIG
            pick, _, _ = M.moment([cues(b[:i] + me + b[i + 1:], me, levels) for i in free], goal, noise, 0.0)
            move = free[pick]
        elif opponent == "itself":
            noise = [rng.choice((-TINY, TINY)) for _ in free]
            if rng.random() < explore:
                noise[rng.randrange(len(free))] = BIG
            move = free[twin.moment([cues(b[:i] + turn + b[i + 1:], turn, levels) for i in free], goal, noise, 0.0)[0]]
        else:
            move = rng.choice(free) if opponent == "random" else rng.choice(minimax(b, turn)[1])
        b = b[:move] + turn + b[move + 1:]
        w = winner(b)
        if w:
            result = 0 if w == "draw" else 1 if w == me else -1
            M.moment([], goal, None, float(result))                    # the end: no options, the outcome arrives
            if opponent == "itself":
                twin.moment([], goal, None, float(-result))
            return result
        turn = "O" if turn == "X" else "X"


def tally(results):
    n = len(results)
    return dict(win=100 * results.count(1) / n, draw=100 * results.count(0) / n, loss=100 * results.count(-1) / n)


def test(M, levels, seed, goal=1):
    was, M.learning = M.learning, False
    out = {}
    for opp in ("random", "perfect"):
        rng = random.Random(7_000_000 + seed)
        out[opp] = tally([game(M, levels, opp, rng, "XO"[g % 2], goal, explore=0.0) for g in range(TEST)])
    M.learning = was
    return out


def life(job):
    arm, trainer, seed, games = job
    levels = ARMS[arm]
    M, rng = Module(grow="grow" in levels, depth=3 if "deep" in levels else 2, max_pairs=3000), random.Random(seed)
    twin = Module(grow=False)
    twin.V, twin.pairs, twin.by = M.V, M.pairs, M.by                   # one table, two seats
    results, curve = [], {}
    for g in range(games):
        results.append(game(M, levels, trainer, rng, "XO"[g % 2], twin=twin))
        if g + 1 in BLOCKS:
            a = {b: p for b, p in zip(BLOCKS, (0,) + BLOCKS)}[g + 1]
            curve[g + 1] = tally(results[a:g + 1])
    return dict(arm=arm, trainer=trainer, seed=seed, curve=curve, after=test(M, levels, seed),
                flipped=test(M, levels, seed, goal=-1)["random"], entries=M.entries(), pairs=len(M.pairs), updates=M.updates,
                updates_per_game=M.updates / games)


def mean(xs):
    return sum(xs) / len(xs)


def main():
    games = int(sys.argv[1]) if len(sys.argv) > 1 else GAMES
    jobs = [(arm, tr, s, games) for arm in ARMS for tr in TRAINERS for s in SEEDS]
    with Pool(4) as pool:
        lives = pool.map(life, jobs)
    fresh = [test(Module(), ("cell",), s) for s in SEEDS]
    print(f"TIC-TAC-TOE - the standard learning module, {games} games per life, {len(SEEDS)} lives per row (seeds {SEEDS}), "
          f"then {TEST} test games per opponent with learning and curiosity off. Each number is the mean of the lives.")
    for tr in TRAINERS:
        print(f"\nLEARNED AGAINST {dict(random='THE RANDOM PLAYER', perfect='THE PERFECT PLAYER', both='BOTH (A COIN PER GAME)', itself='ITSELF')[tr]}")
        print("  levels                        entries   pairs  | test v random: win  draw  loss | test v perfect: draw  loss | "
              "worst life: loss v random, loss v perfect")
        for arm in ARMS:
            L = [x for x in lives if x["arm"] == arm and x["trainer"] == tr]
            r, p = [x["after"]["random"] for x in L], [x["after"]["perfect"] for x in L]
            print(f"  {arm:28s} {mean([x['entries'] for x in L]):8.0f} {mean([x['pairs'] for x in L]):7.0f}  |"
                  f"          {mean([x['win'] for x in r]):6.1f} {mean([x['draw'] for x in r]):5.1f} {mean([x['loss'] for x in r]):5.1f} |"
                  f"          {mean([x['draw'] for x in p]):6.1f} {mean([x['loss'] for x in p]):5.1f} |"
                  f"          {max(x['loss'] for x in r):5.1f}  {max(x['loss'] for x in p):5.1f}")
    r, p = [x["random"] for x in fresh], [x["perfect"] for x in fresh]
    print(f"\n  control, an empty table (plays at random): v random win {mean([x['win'] for x in r]):.1f} draw {mean([x['draw'] for x in r]):.1f} "
          f"loss {mean([x['loss'] for x in r]):.1f} | v perfect draw {mean([x['draw'] for x in p]):.1f} loss {mean([x['loss'] for x in p]):.1f}")
    print("\nTHE LEARNING CURVE while learning against the random player (curiosity on): losses, % of the games in each stretch")
    print("  levels                      " + "".join(f"  to {b:>6d}" for b in BLOCKS if b <= games))
    for arm in ARMS:
        L = [x for x in lives if x["arm"] == arm and x["trainer"] == "random"]
        print(f"  {arm:28s}" + "".join(f"  {mean([x['curve'][b]['loss'] for x in L]):9.1f}" for b in BLOCKS if b <= games))
    print("\nGOAL FLIP - the table learned against the random player, untouched, told to get the LEAST (goal -1), v the random player")
    print("  levels                         win  draw  loss      (trying to win, the same table lost this often)")
    for arm in ARMS:
        L = [x for x in lives if x["arm"] == arm and x["trainer"] == "random"]
        f = [x["flipped"] for x in L]
        print(f"  {arm:28s} {mean([x['win'] for x in f]):5.1f} {mean([x['draw'] for x in f]):5.1f} {mean([x['loss'] for x in f]):5.1f}"
              f"      {mean([x['after']['random']['loss'] for x in L]):5.1f}")
    print("\nWORK - table entries changed per game while learning against the random player")
    for arm in ARMS:
        L = [x for x in lives if x["arm"] == arm and x["trainer"] == "random"]
        print(f"  {arm:28s} {mean([x['updates_per_game'] for x in L]):8.1f}")
    out = Path(__file__).with_name("results.json")
    data = json.loads(out.read_text()) if out.exists() else {}
    data["tictactoe" if games == GAMES else f"tictactoe trial {games}"] = dict(games=games, test=TEST, lives=lives, empty_table=fresh)
    out.write_text(json.dumps(data, indent=1))


if __name__ == "__main__":
    main()
