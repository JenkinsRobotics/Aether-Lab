"""
STACKS EPISODE 8 - THE STANDARD LEARNING MODULE. Standard library only.

Perceptron episode 10's learner (a table, a prediction, a surprise, one update rule), with the same five lines, made
general enough to be the one learning part of any stack:

  cue       a named line that is on with a strength (a colour in front, "ray 2 is in bin 3", "X holds the centre").
  option    one thing it could do now, described by the cues that would be on if it did it.
  table     ONE number per cue (what it knows). An option's worth = the sum of its cues' numbers x their strengths.
  moment    it is shown the options and the outcome of its last move; it picks one.

    PREDICT    worth of each option = sum of table entries of its cues
    CHOOSE     the option with the largest  goal x worth + noise   (goal +1 = get the most, -1 = get the least)
    SURPRISE   outcome + GAMMA x worth of what it picked - what it expected a moment ago
    LEARN      every entry += RATE x surprise x its mark / (the summed squared strength of the cues it last picked)
    REMEMBER   marks fade by FADE x GAMMA; the cues of the option it picked are marked

Episode 10's learner is this module with two options per moment, "leave" (no cues) and "take" (the one cue of the thing
in front): check_against_episode_10() below runs both on episode 10's own lives and counts the differences.

LEVELS (the stack). A level-2 cue is two level-1 cues on together (an AND); a level-3 cue is three; and so on up to
"the whole situation". Every level writes into the same table and they all learn from the same surprise, so a higher
level only has to hold what the lower ones get wrong. Which higher cues exist is the stack's cost:
  the world may name them (tic-tac-toe names a line of three, and the whole board), or
  GROW: the module makes a pair by itself, only where it is needed. A cue that has been picked GROW_AFTER times and
  whose surprise is still above GROW_ABOVE on average cannot be right alone (what it means depends on something else),
  so the next time it is picked, a pair cue is made from it and each other cue picked with it. With depth=3 a pair
  that stays surprised is joined with a third cue in the same way, and so on: the stack deepens only where it must.
  Cue names must sort together (all strings, or all tuples of the same shape).

    python3 labs/stacks/ep08_learning_module/module.py        # the check against episode 10, a few seconds
"""
import sys
from pathlib import Path

RATE, FADE, GAMMA = 0.5, 0.8, 1.0
GROW_AFTER, GROW_ABOVE, SMOOTH = 30, 0.5, 0.05      # SMOOTH: how fast a cue's "usual surprise" follows the latest one


class Module:
    def __init__(self, rate=RATE, fade=FADE, gamma=GAMMA, learning=True, grow=False, grow_after=GROW_AFTER,
                 grow_above=GROW_ABOVE, max_pairs=10 ** 9, depth=2):
        self.V, self.trace = {}, {}                 # WHAT IT KNOWS, and how recently each cue was picked
        self.before = 0.0                           # what it expected a moment ago
        self.rate, self.fade, self.gamma, self.learning = rate, fade, gamma, learning
        self.grow, self.grow_after, self.grow_above, self.max_pairs = grow, grow_after, grow_above, max_pairs
        self.depth, self.by = depth, {}             # the most cues a grown cue may join; grown cues listed by first member
        self.seen, self.usual, self.pairs = {}, {}, set()   # per cue: times picked, usual size of surprise; pairs made
        self.last, self.norm, self.updates = {}, 1.0, 0     # cues of the last pick; work counter (entries changed)

    def expand(self, cues):
        """add the grown cues that are on (every member on); strength = the product of the members'."""
        if not self.pairs:
            return cues
        out = dict(cues)
        for a in cues:
            for group in self.by.get(a, ()):
                strength = 1.0
                for m in group:
                    if m not in cues:
                        break
                    strength *= cues[m]
                else:
                    out[group] = strength
        return out

    def worth(self, cues):
        return sum(self.V.get(c, 0.0) * s for c, s in cues.items())

    def moment(self, options, goal=1, noise=None, outcome=0.0):
        """options: a list of {cue: strength}; an empty list = nothing to do (the end of an episode).
        -> index picked (None if no options), its worth, the surprise."""
        options = [self.expand(o) for o in options]
        worths = [self.worth(o) for o in options]                                       # PREDICT
        pick = None
        for i, w in enumerate(worths):                                                  # CHOOSE (first wins a tie)
            score = goal * w + (noise[i] if noise else 0.0)
            if pick is None or score > best:
                pick, best = i, score
        now = worths[pick] if options else 0.0
        surprise = outcome + self.gamma * now - self.before                             # SURPRISE
        if self.learning and surprise != 0.0:
            step = self.rate * surprise / self.norm
            for c, m in self.trace.items():                                             # LEARN
                if m:
                    self.V[c] = self.V.get(c, 0.0) + step * m
                    self.updates += 1
        if self.learning and self.grow:
            self._grow(abs(surprise))
        if options:                                                                     # REMEMBER
            keep = self.fade * self.gamma
            self.trace = {c: m * keep for c, m in self.trace.items() if m * keep != 0.0}   # every mark kept, as a neuron keeps it
            for c, s in options[pick].items():
                self.trace[c] = self.trace.get(c, 0.0) + s
            self.last, self.norm = options[pick], max(sum(s * s for s in options[pick].values()), 1e-9)
        else:
            self.trace, self.last, self.norm = {}, {}, 1.0
        self.before = now
        return pick, now, surprise

    def _grow(self, size):
        """the surprise that just arrived belongs to the cues of the last pick. A cue that stays surprised is joined
        with each single cue picked with it: a single becomes pairs, and (depth 3) a pair becomes triples."""
        singles = [c for c in self.last if c not in self.pairs]
        stuck = []
        for c in self.last:
            self.seen[c] = self.seen.get(c, 0) + 1
            self.usual[c] = self.usual.get(c, size) + SMOOTH * (size - self.usual.get(c, size))
            members = c if c in self.pairs else (c,)
            if self.seen[c] >= self.grow_after and self.usual[c] > self.grow_above and len(members) < self.depth:
                stuck.append(members)
        for members in stuck:
            for b in singles:
                if b not in members and len(self.pairs) < self.max_pairs:
                    group = tuple(sorted(members + (b,)))
                    if group not in self.pairs:
                        self.pairs.add(group)
                        self.by.setdefault(group[0], []).append(group)

    def entries(self):
        """how many table entries hold something."""
        return sum(1 for v in self.V.values() if v != 0.0)


# ----------------------------------------------------------------------------------------------------------------------
class AsEpisode10:
    """the module behind episode 10's interface: moment(thing, goal, noise, outcome) -> take, now, surprise."""
    def __init__(self, things, learning=True, fade=FADE):
        self.M, self.things = Module(fade=fade, learning=learning), list(things)

    learning = property(lambda self: self.M.learning, lambda self, v: setattr(self.M, "learning", v))

    def moment(self, thing, goal, noise, outcome):
        if thing is None:
            _, now, surprise = self.M.moment([], goal, None, outcome)
            return False, now, surprise
        pick, now, surprise = self.M.moment([{}, {thing: 1.0}], goal, [0.0, noise], outcome)
        return pick == 1, now, surprise

    def values(self):
        return {t: self.M.V.get(t, 0.0) for t in self.things}


def check_against_episode_10():
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "perceptron" / "ep10_learning_loop"))
    import program as P
    same = total = 0
    worst = 0.0
    runs = [("T1 learn", P.life, dict(n=P.T1_N)), ("T2 away and back", P.life, dict(n=P.T2["n"], away=("red", P.T2["learn"], P.T2["back"]))),
            ("T3 worths dealt again", P.life, dict(n=P.T3["n"], redeal_at=P.T3["change"])),
            ("T4 goal flips", P.life, dict(n=P.T4["n"], flips=P.T4["flips"])), ("T5 corridor", P.corridor, dict(n=P.T5_N))]
    print("the standard module against episode 10's learner, on episode 10's own lives (20 lives per task)")
    print("  task                       choices the same      largest difference between the two tables")
    for name, fn, kw in runs:
        things = P.HALL if fn is P.corridor else P.COLOURS
        s = t = 0
        gap = 0.0
        for seed in range(P.LIVES):
            a, b = fn(P.Learner(things), seed, **kw), fn(AsEpisode10(things), seed, **kw)
            for ra, rb in zip(a, b):
                t += 1
                s += ra["take"] == rb["take"]
                gap = max(gap, max(abs(ra["V"][k] - rb["V"][k]) for k in ra["V"]))
        print(f"  {name:25s}  {s:6d} of {t:6d}        {gap:.3g}")
        same, total, worst = same + s, total + t, max(worst, gap)
    print(f"  all                        {same:6d} of {total:6d}        {worst:.3g}")
    return dict(same=same, total=total, largest_table_difference=worst)


if __name__ == "__main__":
    check_against_episode_10()
