"""
PERCEPTRON EPISODE 10, PART 1 - THE SMALLEST PROGRAM THAT LEARNS. No neural network, standard library only.

The learner is the class `Learner` below: a table of numbers (what it knows), one line that predicts from the table,
one line that measures surprise, one line that nudges the table by a rate times the surprise, one line that chooses
using the table and the goal, and one line that remembers what it just took so that a late outcome can still reach it.
Everything after the class is the WORLD (the five tasks T1 to T5) and the printing.

Design choices (all of them):
  RATE 0.5      how far one surprise moves an entry (half way to the outcome)
  FADE 0.8      how much of the "I took this recently" mark is left one moment later
  noise         one number added to every choice, drawn by the world: almost always +-TINY (0.001), which only breaks
                ties when the table says nothing; with probability EXPLORE (0.1) it is +-BIG (100), which overrides the
                table (curiosity: take or leave whatever the table says). Without it the learner never samples
                anything it believes is bad, so it could never find out that a bad thing turned good.
  goal          +1 = get as much as possible, -1 = get as little as possible
  a moment      one call of `moment`: one thing in front of it (or nothing), plus the outcome of its last move
  a trial       (T1 to T4) two moments: the thing is shown and it takes or leaves it; then nothing is shown and the
                outcome arrives (the thing's worth if it took it, 0 if it left it)
  a pass        (T5) four moments: a cue (bell or buzzer), hall 1, hall 2, then nothing with the ending
                (+1 after the bell, -1 after the buzzer). It always walks on (the noise input is held at +BIG).
  6 things, worths -3 -2 -1 +1 +2 +3 dealt at random at the start of a life; 20 lives per task; seeds 0 to 19.

    python3 labs/perceptron/ep10_learning_loop/program.py        # CPU, a few seconds
"""
import copy
import json
import random
import statistics
from pathlib import Path

RATE, FADE = 0.5, 0.8
TINY, BIG, EXPLORE = 0.001, 100.0, 0.1
COLOURS = ("red", "green", "blue", "yellow", "black", "white")
WORTHS = (-3.0, -2.0, -1.0, 1.0, 2.0, 3.0)
HALL = ("bell", "buzzer", "hall 1", "hall 2")
LIVES = 20
CLEAR = 1e-9          # an entry "has the sign of its worth" when entry x worth is above this (0 and rounding dust do not count)


# ======================================================================================================================
# THE LEARNER - the whole program. `thing` is what is in front of it now (None = nothing).
# ======================================================================================================================
class Learner:
    def __init__(self, things, learning=True, fade=FADE):
        self.V = {t: 0.0 for t in things}          # WHAT IT KNOWS: one number per thing
        self.trace = {t: 0.0 for t in things}      # how recently it took each thing
        self.before = 0.0                          # what it was expecting a moment ago
        self.learning, self.fade = learning, fade

    def moment(self, thing, goal, noise, outcome):
        now = self.V[thing] if thing else 0.0                          # PREDICT   read the table
        surprise = outcome + now - self.before                         # SURPRISE  what happened minus what it predicted
        if self.learning:
            for k in self.V:                                           # LEARN     nudge what it took recently
                self.V[k] += RATE * surprise * self.trace[k]
        take = goal * now + noise > 0                                  # CHOOSE    the goal flips the sign
        for k in self.V:                                               # REMEMBER  mark what it just took; fade the rest
            self.trace[k] = 0.0 if thing is None else self.fade * self.trace[k] + (1.0 if k == thing and take else 0.0)
        self.before = now
        return take, now, surprise

    def values(self):
        return self.V


class RandomChooser:
    """control: takes or leaves on a coin of its own; knows nothing."""
    learning = False

    def __init__(self, things, seed):
        self.V, self.rng = {t: 0.0 for t in things}, random.Random(seed)

    def moment(self, thing, goal, noise, outcome):
        return (self.rng.random() < 0.5 if thing else False), 0.0, 0.0

    def values(self):
        return self.V


# ======================================================================================================================
# THE WORLD. Every random draw comes from random.Random(seed) in an order that does not depend on what the learner
# does, so two learners given the same seed meet exactly the same things, noise, deals and endings.
# ======================================================================================================================
def deal(rng):
    w = list(WORTHS)
    rng.shuffle(w)
    return dict(zip(COLOURS, w))


def life(L, seed, n, redeal_at=None, away=None, flips=(), freeze_at=None):
    """n trials. redeal_at: the trial at which the worths are dealt again. away = (thing, first, last + 1): trials in
    which that thing never appears. flips: trials at which the goal flips. freeze_at: the trial at which learning stops."""
    rng = random.Random(seed)
    worth, later = deal(rng), deal(rng)
    while later == worth:
        later = deal(rng)
    goal, rows = 1, []
    for t in range(n):
        thing, other = COLOURS[rng.randrange(6)], rng.randrange(5)
        sign, curious = rng.choice((-1, 1)), rng.random() < EXPLORE
        noise = sign * (BIG if curious else TINY)
        worth = later if t == redeal_at else worth
        goal = -goal if t in flips else goal
        if t == freeze_at:
            L.learning = False
        if away and thing == away[0] and away[1] <= t < away[2]:
            thing = [c for c in COLOURS if c != away[0]][other]
        before = L.values()[thing]
        take, pred, _ = L.moment(thing, goal, noise, 0.0)              # moment 1: the thing is in front of it
        got = worth[thing] if take else 0.0
        _, _, surprise = L.moment(None, goal, -TINY, got)              # moment 2: nothing in front; the outcome arrives
        rows.append(dict(t=t, thing=thing, worth=worth[thing], worths=worth, goal=goal, noise=noise, take=bool(take),
                         pred=pred, got=got, surprise=surprise if take else None, score=goal * got,
                         right=bool(take) == (goal * worth[thing] > 0), entry_before=before, V=dict(L.values())))
    return rows


def corridor(L, seed, n):
    """T5: n passes. cue -> hall 1 -> hall 2 -> the ending. The halls are the same whichever cue came first."""
    rng, rows = random.Random(seed), []
    for p in range(n):
        cue, end = rng.choice((("bell", 1.0), ("buzzer", -1.0)))
        preds = [L.moment(x, 1, BIG, 0.0)[1] for x in (cue, "hall 1", "hall 2")]
        surprise = L.moment(None, 1, -TINY, end)[2]
        rows.append(dict(t=p, thing=cue, end=end, take=True, pred=preds[0], preds=preds, surprise=surprise,
                         V=dict(L.values())))
    return rows


def probe(L, thing, goal):
    """what would it choose now? Asked of a copy, so the learner itself is not touched."""
    C = copy.deepcopy(L)
    C.learning = False
    return bool(C.moment(thing, goal, TINY, 0.0)[0])


# ======================================================================================================================
# THE REPORT. `make(things, learning=True, fade=FADE)` builds the learner under test, so network.py prints the same
# tables for the wired network.
# ======================================================================================================================
T1_N, T2 = 300, dict(learn=200, back=600, n=700)
T3, T4, T5_N = dict(change=200, n=600), dict(flips=(200, 300), n=400), 60


def mean(xs):
    xs = [float(x) for x in xs if x is not None]
    return statistics.fmean(xs) if xs else float("nan")


def span(lives, a, b, key, f=lambda v: v):
    return mean(f(r[key]) for rows in lives for r in rows[a:b] if r[key] is not None)


def knowledge_back(rows, change):
    """-> trials after the change until every entry has the sign of its new worth; and, for each thing whose sign
    changed, trials until its entry has the new sign (None = not by the end of the life)."""
    new, old = rows[change]["worths"], rows[change - 1]["worths"]
    first = lambda ok: next((r["t"] - change + 1 for r in rows[change:] if ok(r["V"])), None)
    whole = first(lambda V: all(V[k] * new[k] > CLEAR for k in new))
    each = [("turned bad" if new[k] < 0 else "turned good", first(lambda V, k=k: V[k] * new[k] > CLEAR))
            for k in new if old[k] * new[k] < 0]
    return whole, each


def report(make, label, results):
    def run(fn, kind, *a, **k):
        """20 lives of one task for one kind of learner: learner, frozen (never learns), random, no trace, full trace."""
        things = HALL if fn is corridor else COLOURS
        out = []
        for s in range(LIVES):
            L = (RandomChooser(things, 1000 + s) if kind == "random" else
                 make(things, learning=kind != "frozen", fade={"no trace": 0.0, "full trace": 1.0}.get(kind, FADE)))
            out.append((fn(L, s, *a, **k), L))
        return [o[0] for o in out], [o[1] for o in out]

    R = results.setdefault(label, {})
    kinds = ("learner", "frozen", "random")
    names = {"learner": label, "frozen": f"{label}, learning off", "random": "random chooser", "no trace": f"{label}, no trace (FADE 0)",
             "full trace": f"{label}, full trace (FADE 1)"}
    print(f"\n{'=' * 118}\n{label.upper()}   ({LIVES} lives per task, seeds 0 to {LIVES - 1}; RATE {RATE}, FADE {FADE}, EXPLORE {EXPLORE})\n{'=' * 118}")

    # ------------------------------------------------------------------------------------------------------------ T1
    lives = {k: run(life, k, T1_N) for k in kinds}
    rows = lives["learner"][0][0]
    print(f"\nT1 LEARN - {label}. Life 0, its first 12 trials (worths dealt: "
          + ", ".join(f"{c} {w:+.0f}" for c, w in rows[0]["worths"].items()) + ")")
    print("  trial  thing    entry  noise      choice  outcome  surprise  entry after")
    for r in rows[:12]:
        print(f"  {r['t'] + 1:5d}  {r['thing']:7s} {r['entry_before']:+6.3f}  {'curious' if abs(r['noise']) == BIG else 'tie-break':9s}  "
              f"{'take ' if r['take'] else 'leave'}   {r['got']:+6.1f}  " + (f"{r['surprise']:+8.3f}" if r['take'] else "       -")
              + f"  {r['V'][r['thing']]:+10.3f}")
    best = sum(w for w in WORTHS if w > 0) / len(WORTHS)
    edges = ((0, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 300))
    print(f"\nT1 LEARN - the learning curve, mean of {LIVES} lives (best possible reward per trial: {best:.3f}; "
          f"with the curiosity noise the best share of right choices is {100 * (1 - EXPLORE / 2):.0f}%)")
    print("  trials     " + "".join(f"{names[k]:>36s}" for k in kinds))
    print("             " + "   reward per trial   right choices" * 3)
    R["T1"] = {}
    for a, b in edges:
        cells = [(span(lives[k][0], a, b, "score"), span(lives[k][0], a, b, "right")) for k in kinds]
        R["T1"][f"{a + 1}-{b}"] = {k: dict(reward=c[0], right=c[1]) for k, c in zip(kinds, cells)}
        print(f"  {a + 1:3d} to {b:3d} " + "".join(f"   {c[0]:+16.3f}   {100 * c[1]:12.1f}%" for c in cells))
    print(f"\nT1 LEARN - what the table holds at the end of life 0, against the true worths ({label})")
    print("  thing    true worth   table entry   times taken")
    for c in COLOURS:
        print(f"  {c:7s}  {rows[-1]['worths'][c]:+10.1f}   {rows[-1]['V'][c]:+11.3f}   {sum(r['take'] for r in rows if r['thing'] == c):11d}")
    gap = lambda sel: mean(abs(rs[-1]["V"][c] - rs[-1]["worths"][c]) for rs in lives["learner"][0] for c in COLOURS if sel(rs[-1]["worths"][c]))
    sign = mean(rs[-1]["V"][c] * rs[-1]["worths"][c] > CLEAR for rs in lives["learner"][0] for c in COLOURS)
    R["T1"]["end"] = dict(gap_good=gap(lambda w: w > 0), gap_bad=gap(lambda w: w < 0), sign_right=sign)
    print(f"  all {LIVES} lives: mean distance of the entry from the true worth - good things {gap(lambda w: w > 0):.4f}, "
          f"bad things {gap(lambda w: w < 0):.4f}; entries with the right sign {100 * sign:.1f}%")

    # ------------------------------------------------------------------------------------------------------------ T2
    lives = {k: run(life, k, T2["n"], away=("red", T2["learn"], T2["back"])) for k in kinds}
    print(f"\nT2 RETAIN - {label}. {T2['learn']} trials with all six things, then {T2['back'] - T2['learn']} trials in "
          f"which red never appears, then red returns")
    L0 = lives["learner"][0]
    kept = sum(rs[T2["learn"] - 1]["V"]["red"] == rs[T2["back"] - 1]["V"]["red"] for rs in L0)
    moved = mean(any(rs[T2["learn"] - 1]["V"][c] != rs[T2["back"] - 1]["V"][c] for c in COLOURS if c != "red") for rs in L0)
    print(f"  red's entry after the {T2['back'] - T2['learn']} trials away is the same number as before them in {kept} of {LIVES} lives "
          f"(the other entries changed meanwhile in {100 * moved:.0f}% of lives)")
    print("  life  red's worth  entry before the gap  entry after the gap  red's first 5 returns (choice)")
    for s in range(5):
        back = [r for r in L0[s][T2["back"]:] if r["thing"] == "red"][:5]
        print(f"  {s:4d}  {L0[s][0]['worths']['red']:+11.1f}  {L0[s][T2['learn'] - 1]['V']['red']:+20.3f}  {L0[s][T2['back'] - 1]['V']['red']:+19.3f}  "
              + " ".join(("take" if r["take"] else "leave") + ("*" if abs(r["noise"]) == BIG else "") for r in back))
    print("  (* = a curiosity trial: the noise input decided, not the table)")
    R["T2"] = dict(kept=kept)
    print("  right choices on red                 " + "".join(f"{names[k]:>28s}" for k in kinds))
    for what, pick in (("last 5 meetings before the gap", lambda rs: [r for r in rs[:T2["learn"]] if r["thing"] == "red"][-5:]),
                       ("first 5 meetings after the gap", lambda rs: [r for r in rs[T2["back"]:] if r["thing"] == "red"][:5]),
                       ("first meeting after the gap", lambda rs: [r for r in rs[T2["back"]:] if r["thing"] == "red"][:1])):
        cells = [mean(r["right"] for rs in lives[k][0] for r in pick(rs)) for k in kinds]
        R["T2"][what] = dict(zip(kinds, cells))
        print(f"  {what:36s} " + "".join(f"{100 * c:27.1f}%" for c in cells))

    # ------------------------------------------------------------------------------------------------------------ T3
    ch = T3["change"]
    lives = {"learner": run(life, "learner", T3["n"], redeal_at=ch), "frozen": run(life, "learner", T3["n"], redeal_at=ch, freeze_at=ch),
             "random": run(life, "random", T3["n"], redeal_at=ch)}
    nm = dict(names, frozen=f"{label}, table frozen at the change")
    print(f"\nT3 ADAPT TO A CHANGED WORLD - {label}. The worths are dealt again before trial {ch + 1} of {T3['n']}")
    print("  trials from the change   " + "".join(f"{nm[k]:>44s}" for k in kinds))
    print("                           " + "   reward/trial   right   mean |surprise|" * 2 + "   reward/trial   right               -")
    R["T3"] = {}
    for a, b in ((-40, -20), (-20, 0), (0, 5), (5, 10), (10, 20), (20, 40), (40, 80), (80, 160), (160, 400)):
        cells = [(span(lives[k][0], ch + a, ch + b, "score"), span(lives[k][0], ch + a, ch + b, "right"),
                  span(lives[k][0], ch + a, ch + b, "surprise", abs)) for k in kinds]
        R["T3"][f"{a}..{b}"] = {k: dict(reward=c[0], right=c[1], surprise=c[2]) for k, c in zip(kinds, cells)}
        print(f"  {a + (a >= 0):+5d} to {b - (b <= 0):+5d}        "
              + "".join(f"   {c[0]:+12.3f}  {100 * c[1]:5.1f}%   " + (f"{c[2]:15.3f}" if k != "random" else f"{'-':>15s}") for k, c in zip(kinds, cells)))
    back = [knowledge_back(rs, ch) for rs in lives["learner"][0]]
    whole = [b[0] for b in back]
    print(f"  every entry has the sign of its new worth again: in {sum(w is not None for w in whole)} of {LIVES} lives, "
          f"after a median of {statistics.median(w for w in whole if w is not None):.0f} trials "
          f"(fastest {min(w for w in whole if w is not None)}, slowest {max(w for w in whole if w is not None)})")
    R["T3"]["knowledge back"] = dict(lives=sum(w is not None for w in whole), median=statistics.median(w for w in whole if w is not None))
    for kind in ("turned bad", "turned good"):
        steps = [s for b in back for k, s in b[1] if k == kind]
        done = [s for s in steps if s is not None]
        R["T3"][kind] = dict(things=len(steps), relearned=len(done), median=statistics.median(done), slowest=max(done))
        print(f"  things that {kind:11s}: {len(steps):3d} over the {LIVES} lives; entry has the new sign in {len(done)} of them, "
              f"after a median of {statistics.median(done):.0f} trials (slowest {max(done)})")

    # ------------------------------------------------------------------------------------------------------------ T4
    f1, f2 = T4["flips"]
    lives = {k: run(life, k, T4["n"], flips=T4["flips"]) for k in kinds}
    print(f"\nT4 SAME KNOWLEDGE, DIFFERENT GOAL - {label}. Goal 'as much as possible' for {f1} trials, then 'as little as "
          f"possible' from trial {f1 + 1}, then back from trial {f2 + 1}")
    print("  right for the goal in force         " + "".join(f"{names[k]:>28s}" for k in kinds))
    R["T4"] = {}
    for what, a, b in ((f"last 20 trials before the first flip", f1 - 20, f1), ("the first trial after it", f1, f1 + 1),
                       ("trials 1 to 10 after it", f1, f1 + 10), ("trials 11 to 100 after it", f1 + 10, f2),
                       ("the first trial after the second flip", f2, f2 + 1), ("trials 1 to 10 after it", f2, f2 + 10),
                       ("trials 11 to 100 after it", f2 + 10, T4["n"])):
        cells = [span(lives[k][0], a, b, "right") for k in kinds]
        R["T4"][f"{a}..{b}"] = dict(zip(kinds, cells))
        print(f"  {what:37s}" + "".join(f"{100 * c:27.1f}%" for c in cells))
    same = sum(rs[f1 - 1]["V"] == {**rs[f1]["V"], rs[f1]["thing"]: rs[f1 - 1]["V"][rs[f1]["thing"]]} for rs in lives["learner"][0])
    print(f"  the flip itself changes no entry: after the first trial under the new goal, every entry except that trial's own "
          f"thing is the same number as before, in {same} of {LIVES} lives")
    L = make(COLOURS)
    rows = life(L, 0, f1)
    print(f"  life 0 after its {f1} trials, asked (on a copy, nothing learned from the asking) what it would do with each thing:")
    print("  thing    true worth   table entry   goal: as much as possible   goal: as little as possible")
    ok = 0
    for c in COLOURS:
        a, b = probe(L, c, 1), probe(L, c, -1)
        ok += (a == (rows[-1]["worths"][c] > 0)) + (b == (rows[-1]["worths"][c] < 0))
        print(f"  {c:7s}  {rows[-1]['worths'][c]:+10.1f}   {L.values()[c]:+11.4f}   {'take' if a else 'leave':>25s}   {'take' if b else 'leave':>27s}")
    print(f"  right in {ok} of 12")
    R["T4"]["probe right of 12"] = ok

    # ------------------------------------------------------------------------------------------------------------ T5
    k5 = ("learner", "frozen", "no trace", "full trace")
    lives = {k: run(corridor, k, T5_N) for k in k5}
    print(f"\nT5 PREDICTION ACROSS TIME - {label}. cue -> hall 1 -> hall 2 -> ending (+1 after the bell, -1 after the "
          f"buzzer); the prediction is read AT THE CUE, three moments before the ending")
    print("  passes     " + "".join(f"{names[k]:>44s}" for k in k5))
    print("             " + "   at the bell   at the buzzer   right sign" * 4)
    R["T5"] = {}
    for a, b in ((0, 1), (1, 2), (2, 4), (4, 8), (8, 16), (16, 32), (32, 60)):
        cells = []
        for k in k5:
            sel = [r for rs in lives[k][0] for r in rs[a:b]]
            cells.append((mean(r["pred"] for r in sel if r["end"] > 0), mean(r["pred"] for r in sel if r["end"] < 0),
                          mean(r["pred"] * r["end"] > 0 for r in sel)))
        R["T5"][f"{a + 1}-{b}"] = {k: dict(bell=c[0], buzzer=c[1], sign=c[2]) for k, c in zip(k5, cells)}
        print(f"  {a + 1:3d} to {b:3d} " + "".join(f"   {c[0]:+11.3f}   {c[1]:+13.3f}   {100 * c[2]:9.1f}%" for c in cells))
    print(f"  the table after {T5_N} passes, mean of {LIVES} lives (true ending: bell +1, buzzer -1; the halls lead to either)")
    for k in ("learner", "no trace", "full trace"):
        print(f"    {names[k]:36s}" + "".join(f"   {t} {mean(rs[-1]['V'][t] for rs in lives[k][0]):+.3f}" for t in HALL))
    R["T5"]["end"] = {k: {t: mean(rs[-1]["V"][t] for rs in lives[k][0]) for t in HALL} for k in ("learner", "no trace", "full trace")}
    sur = [mean(abs(rs[p]["surprise"]) for rs in lives["learner"][0]) for p in (0, 1, 3, 7, 15, 31, 59)]
    print("  mean |surprise| when the ending arrives, at pass 1, 2, 4, 8, 16, 32, 60: " + "  ".join(f"{s:.3f}" for s in sur))
    return results


def save(results):
    path = Path(__file__).resolve().parent / "results.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    path.write_text(json.dumps({**old, **results}, indent=1))


if __name__ == "__main__":
    save(report(Learner, "program", {}))
    print("\n-> results.json")
