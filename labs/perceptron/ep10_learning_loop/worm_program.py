"""
PERCEPTRON EPISODE 10, PART 5a - THE TABLE LEARNER INSIDE THE WORM'S LIFE (the program version).

The world is the snake world of Games: Worm episode 3, copied unchanged into worm_world.py: only hunger kills; food,
a timed bonus, poison and a slow predator are each dealt one of four tones at random per game, so no tone means
anything until the worm has met the thing that makes it. The worm's 17 senses are the only thing the learner reads.

THE LEARNER is `WormLearner` below: the same three lines as program.py (predict, surprise, nudge), with one table
entry per TONE, plus the plainest steering rule that uses the table.
    predict    add up the entries of the tones that are NEAR (both ears together louder than NEAR: within 3 cells)
    surprise   what the last move gave minus what it took (senses 16 and 17, in units of 50 health), minus the
               prediction made one move ago
    nudge      only on a move where something is felt: every tone that was near one move ago moves by RATE x surprise
    steer      pull = sum over tones of entry x (loudness in the right ear - loudness in the left ear). Turn right
               if pull is above a small dead band, left if below, else straight. The goal flips which way.
    reflexes   (no learning in them) something solid straight ahead: turn to the side with more room; never turn
               into a wall or body that is touching that side.
Design choices (all of them):
    CURIOUS 0.5    every entry starts at +0.5, not 0: an unknown tone attracts, so the worm goes and meets what it does
                   not know ("explore when nothing is known"). A table of zeros would never steer anywhere.
    RATE 0.5       as in program.py
    EXPLORE 0.1    on one move in ten the noise input is +-BIG and decides the turn (as in program.py)
    NEAR 0.9       both ears together: 1.25 / (1 + distance / 8) > 0.9 means a distance of 3 cells or less
    the chain part of program.py (the fading trace and the "+ now" in the surprise) is NOT used here: the mark is one
    move old and is used only when something is felt. Why (reasoned, not measured): a predator that has just bitten
    is still near, so with the chain rule each bite would be judged against the worm's own expectation of the next one.
What the table cannot hold, by construction: food fills health UP TO 90, so a meal gives much when the worm is hungry
and nothing when it is full; one number per tone can only hold the average of what the worm happened to get.

Controls on the same 200 games (the test games of the worm episode, seed 999,983, at most 6,000 moves):
    learning off    the same program, table frozen at birth (every tone +0.5: it steers toward everything, for ever)
    random walker   the same reflexes and the same noise, an empty table (all 0, frozen): it never steers by sound

    python3 labs/perceptron/ep10_learning_loop/worm_program.py        # CPU, under a minute
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import program as P  # noqa: E402
import worm_world as W  # noqa: E402

RATE, BIG, EXPLORE = P.RATE, P.BIG, P.EXPLORE
CURIOUS, NEAR, FEEL, DEAD = 0.5, 0.9, 0.002, 0.001
AHEAD, SIDE, EDGE = 0.85, 0.9, 0.001
TONES = ("low", "middle", "high", "top")
THINGS = ("food", "bonus", "poison", "predator")
FLIP_AT = 1500


# ======================================================================================================================
# THE LEARNER - the whole program. x = the worm's 17 senses this move.
# ======================================================================================================================
class WormLearner:
    def __init__(self, learning=True, start=CURIOUS):
        self.V = [start] * 4                       # WHAT IT KNOWS: one number per tone
        self.was = [False] * 4                     # which tones were near one move ago
        self.before = 0.0                          # what it was expecting one move ago
        self.learning = learning

    def move(self, x, goal, noise):
        red, green, white, left, right = x[0], x[1], x[3], x[4:8], x[8:12]
        wall_left, wall_right, gave, took = x[12], x[13], x[15], x[16]
        near = [left[k] + right[k] > NEAR for k in range(4)]
        now = sum(self.V[k] for k in range(4) if near[k])                  # PREDICT   read the table
        surprise = gave - took - self.before                               # SURPRISE  what happened minus what it predicted
        tag = [self.was[k] and gave + took > FEEL for k in range(4)]
        if self.learning:
            for k in range(4):                                             # LEARN     nudge what was near when it was felt
                if tag[k]:
                    self.V[k] += RATE * surprise
        pull = sum(self.V[k] * right[k] for k in range(4)) - sum(self.V[k] * left[k] for k in range(4))
        want = pull + noise                                                # USE       steer by the table
        go_right, go_left = (want > DEAD, -want > DEAD) if goal > 0 else (-want > DEAD, want > DEAD)   # the goal flips it
        if white > AHEAD or green - red > AHEAD:                           # REFLEX    wall or own body straight ahead
            go_left = wall_right - wall_left > EDGE
            go_right = not go_left
        turn = int(go_right and wall_right <= SIDE) - int(go_left and wall_left <= SIDE)
        self.was, self.before = near, now
        return turn, surprise, tag


class ProgramBrain:
    """one WormLearner per game."""
    def __init__(self, games, learning=True, start=CURIOUS):
        self.L = [WormLearner(learning, start) for _ in range(games)]

    def move(self, x, goal, noise, alive):
        n = len(self.L)
        turn, surprise, tag = torch.zeros(n, dtype=torch.long), torch.zeros(n, dtype=torch.float64), torch.zeros(n, 4, dtype=torch.bool)
        xs, nz = x.tolist(), noise.tolist()
        for g in range(n):
            if alive[g]:
                t, s, k = self.L[g].move(xs[g], goal, nz[g])
                turn[g], surprise[g] = t, s
                tag[g] = torch.tensor(k)
        return turn, surprise, tag

    def table(self):
        return torch.tensor([l.V for l in self.L], dtype=torch.float64)


# ======================================================================================================================
# A LIFE. The noise comes from its own generator, so two brains given the same seed meet the same games and noise.
# ======================================================================================================================
def play(brain, games=W.TEST_GAMES, seed=W.TEST_SEED, moves=W.TEST_MOVES, flip_at=None):
    gm, gen = W.Games(games, seed), torch.Generator().manual_seed(seed + 1)
    turns, tables, events, alive_log, meets = [], [], [], [], []
    boxed_bumps, last_boxed = 0, torch.full((games,), -10 ** 9)
    for t in range(moves):
        u = torch.rand(games, 2, generator=gen)
        noise = torch.where(u[:, 0] < EXPLORE, torch.where(u[:, 1] < 0.5, -BIG, BIG), 0.0).double()
        goal = -1 if flip_at is not None and t >= flip_at else 1
        alive = gm.alive.clone()
        x = gm.senses()
        turn, surprise, tag = brain.move(x, goal, noise, alive)
        learned = tag.any(1) & alive
        for g in learned.nonzero().flatten().tolist():           # a meeting: (move, game, tones marked, surprise, what was felt)
            meets.append((t, g, [k for k in range(4) if tag[g, k]], float(surprise[g]), float(x[g, 15] - x[g, 16])))
        c0, h0 = gm.count.clone(), gm.hurt.sum(1)
        gm.step(turn)
        events.append(torch.cat([gm.count - c0, gm.hurt.sum(1) - h0], 1))    # ate food, bonus, poison; bitten; bumped
        boxed = ((x[:, 3] > AHEAD) | (x[:, 1] - x[:, 0] > AHEAD)) & (x[:, 12] > SIDE) & (x[:, 13] > SIDE) & (events[-1][:, 4] > 0)
        boxed_bumps, last_boxed = boxed_bumps + int(boxed.sum()), torch.where(boxed, t, last_boxed)   # a bump with no way out
        turns.append(turn.clone())
        tables.append(brain.table().clone())
        alive_log.append(alive)
        if not gm.alive.any():
            break
    return dict(gm=gm, turns=torch.stack(turns), tables=torch.stack(tables), events=torch.stack(events),
                alive=torch.stack(alive_log), meets=meets, life=gm.life.clone(), tone_of=gm.colour.clone(),
                boxed_bumps=boxed_bumps, ended_boxed=int((gm.life - last_boxed <= 20).sum()))


# ======================================================================================================================
# THE TABLES
# ======================================================================================================================
def mean(xs):
    return P.mean(xs)


def quarters(run, a, b):
    """meals and hurts per 100 moves in the part of each life from fraction a to fraction b; lives that part exists in."""
    meals = hurts = moves = lives = 0
    for g, n in enumerate(run["life"].tolist()):
        lo, hi = int(a * n), int(b * n)
        if hi > lo:
            e = run["events"][lo:hi, g]
            meals, hurts, moves, lives = meals + int(e[:, :2].sum()), hurts + int(e[:, 2:].sum()), moves + hi - lo, lives + 1
    return 100 * meals / max(moves, 1), 100 * hurts / max(moves, 1), lives


def by_thing(run):
    """-> meetings[thing] = list over lives of that life's list of (move, surprise, felt); a meeting counts for the thing
    whose tone was marked (one meeting can mark two tones if two things were near)."""
    n = len(run["life"])
    out = [[[] for _ in range(n)] for _ in THINGS]
    for t, g, tones, s, felt in run["meets"]:
        for k in tones:
            out[run["tone_of"][g].tolist().index(k)][g].append((t, s, felt))
    return out


def totals(run):
    n = len(run["life"])
    e = run["events"].sum(0).double()
    return dict(lives=n, moves=float(run["life"].double().mean()), food=float(e[:, 0].mean()), bonus=float(e[:, 1].mean()),
                poison=float(e[:, 2].mean()), bites=float(e[:, 3].mean()), bumps=float(e[:, 4].mean()),
                alive_at_end=int(run["gm"].alive.sum()), median=float(run["life"].double().median()))


def report(make, label, results):
    """make(games, learning, start) -> a brain. Prints every Part 5 table for it; returns the learner's run."""
    R = results.setdefault(label, {})
    n = W.TEST_GAMES
    runs = {"learner": play(make(n, True, CURIOUS)), "learning off": play(make(n, False, CURIOUS)),
            "random walker": play(make(n, False, 0.0))}
    names = {"learner": label, "learning off": f"{label}, learning off", "random walker": "random walker (empty table)"}
    run = runs["learner"]
    meet = by_thing(run)
    print(f"\n{'=' * 118}\n{label.upper()} IN THE WORM'S LIFE   ({n} games, seed {W.TEST_SEED}, at most {W.TEST_MOVES} moves; the world is "
          f"the worm episode's, copied unchanged: {W.same_as_source()})\n{'=' * 118}")

    print(f"\n5.1 WHOLE LIVES - {label} against the controls, per life, mean of {n} lives (the same {n} games for each)")
    print(f"  {'':34s} {'moves lived':>11s} {'median':>7s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>6s}   still alive at move {W.TEST_MOVES}")
    for k, r in runs.items():
        t = R.setdefault("lives", {})[k] = totals(r)
        print(f"  {names[k]:34s} {t['moves']:11.1f} {t['median']:7.0f} {t['food']:6.2f} {t['bonus']:6.2f} {t['poison']:7.2f} {t['bites']:6.2f} "
              f"{t['bumps']:6.2f}   {t['alive_at_end']} of {t['lives']}")

    bumps = int(run["events"][..., 4].sum())
    R["boxed"] = dict(bumps=bumps, boxed=run["boxed_bumps"], lives_ended_boxed=run["ended_boxed"])
    print(f"  {label}'s bumps: {run['boxed_bumps']} of {bumps} happened with something solid straight ahead AND touching both sides (boxed in by wall and "
          f"own body; it cannot back out, so it bumps until it starves); lives whose last 20 moves hold such a bump: {run['ended_boxed']} of {n}")

    print(f"\n5.2 DOES IT IMPROVE WITHIN ONE LIFE? meals (food + bonus) and hurts (poison + bites + bumps) per 100 moves, by quarter of each life")
    print(f"  {'quarter of the life':22s}" + "".join(f"{names[k]:>40s}" for k in runs))
    print(f"  {'':22s}" + "   meals/100   hurts/100   lives it rests on" * 3)
    R["quarters"] = {}
    for q in range(4):
        cells = [quarters(r, q / 4, (q + 1) / 4) for r in runs.values()]
        R["quarters"][str(q + 1)] = dict(zip(runs, cells))
        print(f"  {['first', 'second', 'third', 'fourth'][q]:22s}" + "".join(f"   {c[0]:9.3f}   {c[1]:9.3f}   {c[2]:17d}" for c in cells))
    print(f"  the same for the learner, by MOVES instead of quarters (only lives that reached that stretch):")
    for a, b in ((0, 100), (100, 200), (200, 400), (400, 800), (800, 1600), (1600, 3200), (3200, 6000)):
        ok = [g for g, v in enumerate(run["life"].tolist()) if v >= b]
        if ok:
            e = run["events"][a:b][:, ok]
            R["quarters"][f"moves {a}-{b}"] = (100 * int(e[..., :2].sum()) / (len(ok) * (b - a)), 100 * int(e[..., 2:].sum()) / (len(ok) * (b - a)), len(ok))
            print(f"    moves {a + 1:5d} to {b:5d}: meals {R['quarters'][f'moves {a}-{b}'][0]:6.3f}   hurts {R['quarters'][f'moves {a}-{b}'][1]:6.3f}   per 100 moves   ({len(ok)} lives)")

    print(f"\n5.3 THE TABLE - {label}. The entry for each thing's tone at the end of the life, against what meeting that thing really gave")
    print(f"  (what it gave = the mean of 'gave - took' felt at its meetings, in units of 50 health; lives = lives that met it at all)")
    print(f"  {'thing':10s} {'lives':>6s} {'entry at birth':>15s} {'entry at the end':>17s} {'what meetings gave':>19s} {'entry has the right sign':>25s}   nominal")
    nominal = {"food": "fills health to 90: 0 if full", "bonus": "fills health to 110", "poison": f"-{W.POISON / 50:.1f} (30 health)", "predator": f"-{W.BITE / 50:.1f} (20 health)"}
    R["table"] = {}
    for i, thing in enumerate(THINGS):
        met = [g for g in range(n) if meet[i][g]]
        end = [float(run["tables"][max(int(run["life"][g]) - 1, 0), g, run["tone_of"][g, i]]) for g in met]
        sign = mean((v > 0) == (i < 2) for v in end)
        gave = mean(f for g in met for _, _, f in meet[i][g])
        R["table"][thing] = dict(lives=len(met), end=mean(end), gave=gave, sign=sign, meetings=sum(len(meet[i][g]) for g in met))
        print(f"  {thing:10s} {len(met):6d} {CURIOUS:+15.3f} {mean(end):+17.3f} {gave:+19.3f} {100 * sign:24.1f}%   {nominal[thing]}")

    print(f"\n5.4 SURPRISE AT EACH MEETING - {label}. Mean size of the surprise at the 1st, 2nd, 3rd and later meetings with each thing (lives it rests on)")
    print(f"  {'thing':10s}" + "".join(f"{h:>22s}" for h in ("1st meeting", "2nd", "3rd", "4th to 10th", "11th and later")))
    R["surprise"] = {}
    for i, thing in enumerate(THINGS):
        cells = []
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 10), (10, 10 ** 9)):
            per_life = [mean(abs(s) for _, s, _ in m[a:b]) for m in meet[i] if len(m) > a]
            cells.append((mean(per_life), len(per_life)))
        R["surprise"][thing] = cells
        print(f"  {thing:10s}" + "".join(f"{c[0]:12.3f} ({c[1]:3d} lives)" for c in cells))

    print(f"\n5.5 INDIVIDUAL LIVES - {label}. The table through each of the first 5 lives (entry for the tone of: food / bonus / poison / predator)")
    print(f"  {'life':>4s} {'moves':>6s} {'food':>5s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>6s}   tones dealt (food bonus poison predator)   "
          f"table at 25% of the life          at 50%                           at 75%                           at the end")
    for g in range(5):
        L, e = int(run["life"][g]), run["events"][:, g].sum(0).tolist()
        tone = run["tone_of"][g].tolist()
        tab = lambda f: " ".join(f"{float(run['tables'][max(int(f * L) - 1, 0), g, tone[i]]):+7.3f}" for i in range(4))
        print(f"  {g:4d} {L:6d} {e[0]:5d} {e[1]:6d} {e[2]:7d} {e[3]:6d} {e[4]:6d}   {' '.join(f'{TONES[k]:6s}' for k in tone):42s} "
              f"{tab(0.25)}  {tab(0.5)}  {tab(0.75)}  {tab(1.0)}")
    print(f"  life 0, its first 12 meetings: " + "; ".join(
        f"move {t + 1} {'+'.join(THINGS[run['tone_of'][0].tolist().index(k)] for k in tones)} surprise {s:+.2f}"
        for t, g, tones, s, _ in [m for m in run["meets"] if m[1] == 0][:12]))
    return runs


def flip_report(make, label, results, base):
    """the same lives, told at move FLIP_AT to avoid everything good. base = the learner's ordinary run."""
    n = W.TEST_GAMES
    run = play(make(n, True, CURIOUS), flip_at=FLIP_AT)
    there = [g for g in range(n) if int(base["life"][g]) > FLIP_AT + 100]
    print(f"\n5.6 SAME KNOWLEDGE, OPPOSITE GOAL - {label}. From move {FLIP_AT + 1} the goal input says 'get as little as possible' (lives that reached "
          f"move {FLIP_AT + 100} without the flip: {len(there)} of {n})")
    if not there:
        print("  no life reached the flip")
        return run
    g = there[0]
    tone = run["tone_of"][g].tolist()
    tab = lambda t: " ".join(f"{THINGS[i]} {float(run['tables'][t, g, tone[i]]):+.2f}" for i in range(4))
    print(f"  life {g}: table just before the flip: {tab(FLIP_AT - 1)}")
    print(f"  life {g}: table 1 move after it:      {tab(FLIP_AT)}")
    print(f"  {'':46s} {'food':>6s} {'bonus':>6s} {'poison':>7s} {'bites':>6s} {'bumps':>6s}   per 100 moves")
    R = results.setdefault(label, {}).setdefault("flip", {})
    for what, r, a, b in ((f"life {g}, the 300 moves before the flip", run, FLIP_AT - 300, FLIP_AT),
                          (f"life {g}, after the flip, to its death", run, FLIP_AT, int(run["life"][g])),
                          (f"life {g} without the flip, the same moves", base, FLIP_AT, int(run["life"][g]))):
        e = (100 * r["events"][a:b, g].sum(0).double() / max(b - a, 1)).tolist()
        R[what] = e
        print(f"  {what:46s} " + " ".join(f"{v:6.2f}" for v in e) + f"   ({b - a} moves)")
    print(f"  life {g} lived {int(run['life'][g])} moves with the flip, {int(base['life'][g])} without it")
    after = lambda r: [(100 * r["events"][FLIP_AT:int(min(r["life"][q], base["life"][q], run["life"][q])), q].sum(0).double()
                        / max(int(min(r["life"][q], base["life"][q], run["life"][q])) - FLIP_AT, 1)).tolist() for q in there]
    for what, r in (("flipped", run), ("not flipped", base)):
        rows = after(r)
        R[f"all {what}"] = [mean(x[i] for x in rows) for i in range(5)]
        print(f"  all {len(there)} such lives, {what:11s}, from the flip on: " + "  ".join(f"{nm} {mean(x[i] for x in rows):.2f}" for i, nm in enumerate(("food", "bonus", "poison", "bites", "bumps")))
              + f"  per 100 moves;  moves lived {mean(float(r['life'][q]) for q in there):.0f}")
    return run


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    runs = report(lambda n, learning, start: ProgramBrain(n, learning, start), "worm program", results)
    flip_report(lambda n, learning, start: ProgramBrain(n, learning, start), "worm program", results, runs["learner"])
    P.save(results)
    print("\n-> results.json")
