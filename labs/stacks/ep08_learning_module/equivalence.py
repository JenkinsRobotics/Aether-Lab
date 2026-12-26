"""
STACKS EPISODE 8, PART 5 - IS THE WIRED MODULE THE PROGRAM?

The program (module.py's Module) and the wiring (wired.py's Wired, real Universal neurons) are each run through the
same lives, separately, from the same seeds, and every choice is compared.
  A  Perceptron episode 10's own five tasks (20 lives each), through episode 10's interface.
  B  Tic-tac-toe (tictactoe.py, unchanged): every level arm, learning against the random and the perfect player,
     GAMES games per life, 3 lives; then TEST test games per opponent with learning off.
  C  Drive (drive_learner.py, unchanged): "level 1 only" and "all pairs", ROADS roads per life, 3 lives.
     (The "grows pairs" arm is left out: in Drive the cues are graded, and a grown AND neuron equals the program's
     product only for 0 / 1 cues; wired.py refuses it.)
If the two ever choose differently, their worlds part from there; the script prints where.

    python3 labs/stacks/ep08_learning_module/equivalence.py       # CPU, 4 processes
"""
import json
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "perceptron" / "ep10_learning_loop")]
import drive_learner as DL  # noqa: E402
import tictactoe as TT  # noqa: E402
from module import Module  # noqa: E402
from wired import Comparator, PairComparator, Wired  # noqa: E402

GAMES, TEST, ROADS, SEEDS = 1000, 200, 20, (0, 1, 2)
TT.TEST = TEST


class Logged:
    """passes every moment through to the learner and writes down what it chose."""
    def __init__(self, learner):
        self.L, self.picks = learner, []

    learning = property(lambda self: self.L.learning, lambda self, v: setattr(self.L, "learning", v))

    def moment(self, *a):
        out = self.L.moment(*a)
        self.picks.append(out[0])
        return out

    def __getattr__(self, name):
        return getattr(self.L, name)


class Ep10:
    """episode 10's interface over any module (as module.AsEpisode10)."""
    def __init__(self, make, things, learning=True, fade=0.8):
        self.M, self.things = make(fade=fade, learning=learning), list(things)

    learning = property(lambda self: self.M.learning, lambda self, v: setattr(self.M, "learning", v))

    def moment(self, thing, goal, noise, outcome):
        if thing is None:
            _, now, surprise = self.M.moment([], goal, None, outcome)
            return False, now, surprise
        pick, now, surprise = self.M.moment([{}, {thing: 1.0}], goal, [0.0, noise], outcome)
        return pick == 1, now, surprise

    def values(self):
        return {t: self.M.V.get(t, 0.0) for t in self.things}


def compare(a, b):
    """two lists of choices -> same, total, first moment they differ (None)."""
    n = min(len(a), len(b))
    first = next((i for i in range(n) if a[i] != b[i]), None if len(a) == len(b) else n)
    return sum(x == y for x, y in zip(a, b)), max(len(a), len(b)), first


def table_gap(a, b):
    return max([abs(a.get(c, 0.0) - b.get(c, 0.0)) for c in set(a) | set(b)] or [0.0])


def ep10(job):
    import program as P
    name, seed = job
    fn, kw = {"T1 learn": (P.life, dict(n=P.T1_N)), "T2 away and back": (P.life, dict(n=P.T2["n"], away=("red", P.T2["learn"], P.T2["back"]))),
              "T3 worths dealt again": (P.life, dict(n=P.T3["n"], redeal_at=P.T3["change"])),
              "T4 goal flips": (P.life, dict(n=P.T4["n"], flips=P.T4["flips"])), "T5 corridor": (P.corridor, dict(n=P.T5_N))}[name]
    things = P.HALL if fn is P.corridor else P.COLOURS
    ra, rb = fn(Ep10(Module, things), seed, **kw), fn(Ep10(Wired, things), seed, **kw)
    same, total, first = compare([r["take"] for r in ra], [r["take"] for r in rb])
    return dict(task=name, seed=seed, same=same, total=total, first=first, gap=max(table_gap(x["V"], y["V"]) for x, y in zip(ra, rb)))


def ttt(job):
    arm, trainer, seed, kind = job
    levels = TT.ARMS[arm]
    make = Module if kind == "program" else Wired
    M = Logged(make(grow="grow" in levels, depth=3 if "deep" in levels else 2, max_pairs=3000))
    rng = random.Random(seed)
    results = [TT.game(M, levels, trainer, rng, "XO"[g % 2]) for g in range(GAMES)]
    life = list(M.picks)
    after = TT.test(M, levels, seed)
    return dict(arm=arm, trainer=trainer, seed=seed, kind=kind, picks=life, test_picks=M.picks[len(life):], results=results,
                after=after, V=dict(M.V), pairs=len(M.pairs))


def drive(job):
    arm, seed, kind = job
    kw = dict(DL.ARMS[arm])
    named = kw.pop("named", False)
    M = Logged((Module if kind == "program" else Wired)(rate=DL.RATE, fade=DL.FADE, gamma=DL.GAMMA, **kw))
    rng, metres = random.Random(seed), []
    for r in range(ROADS):
        rd = DL.DR.Roads(1, DL.LEVEL, 10_000 * (seed + 1) + r)
        metres.append(DL.drive_road(M, rd, rng, named, DL.EXPLORE)[0])
    return dict(arm=arm, seed=seed, kind=kind, picks=M.picks, metres=metres, V=dict(M.V))


def main():
    torch.set_num_threads(1)
    out = {}
    with Pool(4) as pool:
        A = pool.map(ep10, [(t, s) for t in ("T1 learn", "T2 away and back", "T3 worths dealt again", "T4 goal flips", "T5 corridor") for s in range(20)])
        B = pool.map(ttt, [(a, tr, s, k) for a in TT.ARMS for tr in ("random", "perfect") for s in SEEDS for k in ("program", "wired")])
        C = pool.map(drive, [(a, s, k) for a in ("level 1 only", "all pairs") for s in SEEDS for k in ("program", "wired")])

    print("A. PERCEPTRON EPISODE 10'S LIVES - the program module and the wired module, 20 lives per task")
    print("  task                       choices the same    lives that ever differ   largest table difference")
    out["episode 10"] = {}
    for t in dict.fromkeys(r["task"] for r in A):
        R = [r for r in A if r["task"] == t]
        s, n = sum(r["same"] for r in R), sum(r["total"] for r in R)
        print(f"  {t:25s} {s:7d} of {n:7d}    {sum(r['first'] is not None for r in R):10d}            {max(r['gap'] for r in R):.3g}")
        out["episode 10"][t] = dict(same=s, total=n, differ=sum(r["first"] is not None for r in R), gap=max(r["gap"] for r in R))

    print(f"\nB. TIC-TAC-TOE - {GAMES} games of learning per life, then {TEST} test games against each opponent with learning off")
    print("  levels                       taught by   choices the same (life)   choices the same (tests)   first difference   "
          "largest table difference   test losses v random / v perfect: program | wired")
    out["tictactoe"] = []
    for arm in TT.ARMS:
        for tr in ("random", "perfect"):
            for s in SEEDS:
                p, w = (next(r for r in B if (r["arm"], r["trainer"], r["seed"], r["kind"]) == (arm, tr, s, k)) for k in ("program", "wired"))
                same, total, first = compare(p["picks"], w["picks"])
                tsame, ttotal, tfirst = compare(p["test_picks"], w["test_picks"])
                gap = table_gap(p["V"], w["V"])
                print(f"  {arm:28s} {tr:8s} {s}   {same:7d} of {total:7d}      {tsame:7d} of {ttotal:7d}      {str(first):>12s}      {gap:12.3g}"
                      f"            {p['after']['random']['loss']:5.1f} / {p['after']['perfect']['loss']:5.1f} | "
                      f"{w['after']['random']['loss']:5.1f} / {w['after']['perfect']['loss']:5.1f}")
                out["tictactoe"].append(dict(arm=arm, trainer=tr, seed=s, same=same, total=total, first=first, test_same=tsame, test_total=ttotal,
                                             gap=gap, program=p["after"], wired=w["after"], pairs=(p["pairs"], w["pairs"])))

    print(f"\nC. DRIVE - {ROADS} roads of learning per life (curiosity on, as in drive_learner.py)")
    print("  arm            life   choices the same     first difference   largest table difference   metres per road: program | wired")
    out["drive"] = []
    for arm in ("level 1 only", "all pairs"):
        for s in SEEDS:
            p, w = (next(r for r in C if (r["arm"], r["seed"], r["kind"]) == (arm, s, k)) for k in ("program", "wired"))
            same, total, first = compare(p["picks"], w["picks"])
            gap = table_gap(p["V"], w["V"])
            print(f"  {arm:14s} {s:4d}   {same:7d} of {total:7d}   {str(first):>14s}   {gap:20.3g}         "
                  f"{sum(p['metres']) / ROADS:7.1f} | {sum(w['metres']) / ROADS:7.1f}")
            out["drive"].append(dict(arm=arm, seed=s, same=same, total=total, first=first, gap=gap, program=p["metres"], wired=w["metres"]))

    W = Wired()
    for K in (2, 5, 9):
        W.moment([{f"x{j}": 1.0 for j in range(18)} for _ in range(K)], 1, [0.0] * K, 0.0)
    print("\nD. WHAT THE WIRING COSTS (counted from the boards; 18 cue slots per option)")
    print("  options K   comparator neurons / wires   value + took + now, per option row: neurons / wires   trace: neurons / wires per cue")
    out["cost"] = {}
    for K in (2, 5, 9):
        c = W.count(K)
        print(f"  {K:9d}   {c['comparator'][0]:10d} / {c['comparator'][1]:5d}           {c['value, took, now (per option row)'][0]:10d} / {c['value, took, now (per option row)'][1]:5d}"
              f"                                 {c['trace (per cue row)'][0]} / {c['trace (per cue row)'][1]}")
        out["cost"][K] = c
    print("\n  the comparator alone, linear (now) against pairwise (before): neurons / wires, and boards one after another")
    wires = lambda b: int((b.layer.win.weight != 0).sum()) + int((b.layer.wrec.weight != 0).sum())
    out["comparators"] = {}
    for K in (2, 5, 9, 16, 32, 64):
        row = {}
        for name, make in (("linear", Comparator), ("pairwise", PairComparator)):
            c = make(K)
            bs = [*c.boards, c.pick]
            row[name] = (sum(len(b.names) for b in bs), sum(wires(b) for b in bs), len(bs))
        out["comparators"][K] = row
        print(f"  K = {K:2d}   linear {row['linear'][0]:5d} / {row['linear'][1]:6d}, {row['linear'][2]:2d} boards"
              f"    pairwise {row['pairwise'][0]:6d} / {row['pairwise'][1]:7d}, {row['pairwise'][2]:2d} boards")
    (HERE / "wired_results.json").write_text(json.dumps(out, indent=1, default=str))
    print("\n-> wired_results.json")


if __name__ == "__main__":
    main()
