"""
STACKS EPISODE 8, PART 4 - THE STANDARD LEARNING MODULE, WIRED FROM NEURONS.

module.py's `Module`, rebuilt out of standard Universal Perceptron neurons on `Board`s (labs/perceptron/board.py,
the real neuron, unchanged; every wire -1 or +1), the way Perceptron episode 10 wired its learner. Same interface:
moment(options, goal, noise, outcome) -> (index picked, worth, surprise).

    program line                                  wiring
    V[cue]              (what it knows)           one learned amount per cue, kept beside a +1 wire (episode 10's
                                                  "decimal" store). Every option that shows that cue has a synapse
                                                  that uses the same amount.
    worth of option k = sum V[c] x strength       "val+" and "val-", one pair per option: the positive and negative part
                                                  of what that option's synapses deliver (a level neuron cannot send
                                                  below 0). The options run side by side through one pair of neurons.
    pick = largest goal x worth + noise,          THE COMPARATOR, one per number of options K. `Comparator` (used) grows
           the first wins a tie                   with K: a tree of max neurons finds the top score, each option asks
                                                  "am I at the top?", the first one at the top fires (see the class).
                                                  `PairComparator` (the first version, kept to compare) grows with K x K:
                                                    "gt+ i j" / "gt- i j": the sign of score i - score j, for goal +1 and
                                                    goal -1 (three levels: +1, 0 for a tie, -1)
                                                    "ge" neurons: "i beats j" (i earlier: a tie is enough; i later: it must
                                                    be strictly larger)
                                                    "and": the beats of the goal in force ("win" / "lose", as episode 10)
                                                    "beats i>j" = either; "pick k" = beats every other option
    now = worth of the option picked              "took j": slot j's cue strength, passed only by the picked option's
                                                  row; the same synapses deliver amount x took to "np" / "nm"; one
                                                  neuron pair sums the rows: "now+" / "now-"
    surprise = outcome + GAMMA x now - before     "g+" / "g-" hold GAMMA x now; "bef+" / "bef-" read them one moment late
                                                  (a one-tick wire, scale 1 / GAMMA); "better" / "worse" = the positive
                                                  and negative part of outcome + g - bef
    trace[c] = FADE x GAMMA x trace[c] + took     "tr", one per cue the module has ever picked, all built the same:
                                                  took in, its own last output in (scale FADE x GAMMA)
    trace cleared at the end of an episode        INHIBIT "end" lines, each a -1 wire to every tr neuron. The world says
                                                  when an episode ends (there is nothing to choose).
    grown cue (two or three cues on together)     an AND neuron reading its members' lines (exact when cues are 0 or 1,
                                                  so used only in tic-tac-toe)
    V[c] += RATE x surprise x trace[c] / norm     THE SYNAPSE RULE, the one added mechanism, as in episode 10. norm =
                                                  the summed squared took of the last pick, read by the rule.
    which cues to grow                            the growth rule (module.py's `_grow`, the same code), a second added
                                                  mechanism: it adds AND neurons, it does not compute a choice.

Every neuron is instant (time constant 0.01 ticks: no charge kept). Each board is read once per moment, in order;
what lasts from one moment to the next is on one-tick wires inside a board (bef, tr).

    python3 labs/stacks/ep08_learning_module/wired.py          # a quick self-check, seconds
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[1] / "perceptron")]
from board import Board  # noqa: E402
from module import FADE, GAMMA, GROW_ABOVE, GROW_AFTER, RATE, Module  # noqa: E402

INSTANT, INHIBIT = 0.01, 8
ONE = dict(s_in=1.0, s_rec=1.0)
D = torch.float64
EPS = float(torch.nn.functional.softplus(torch.tensor(-30.0, dtype=D)))      # what a threshold of "0" really is


def n(w, thr, bias=0.0):
    return dict(w=w, thr=thr, bias=bias, tau=INSTANT)


def column(values):
    return torch.tensor(values, dtype=D)


class Comparator:
    """THE LINEAR COMPARATOR. Same job as PairComparator, cost growing with K instead of K x K: a knockout tournament.

    For each goal (+ / -), score k = goal x (val+ k - val- k) + noise k. Neighbours meet in matches, winners meet
    again, until one is left. A match between a and b (each a score, or the larger of an earlier match):
      "f"    the sign of a - b (steady band, threshold 0)
      "ge"   the left one won: f >= 0 (left = the earlier options, so a tie goes to the earlier one)
      "r", "M+", "M-"   the winner's value carried to the next match: relu(a - b), then the two parts of b + r
    "top k" = k won every match on its way up and the goal is in force (an AND of its ge lines: +1 wire when k was
    on the left, -1 when on the right); "pick k" = top+ k or top- k. Exactly one option wins the tournament, so
    exactly one pick fires, by construction.
    """
    def __init__(self, K):
        self.K, self.boards = K, []
        x_lines = {"win", "lose", *(f"{s} {k}" for k in range(K) for s in ("val+", "val-", "noise"))}
        trees = {g: [({f"val+ {k}": sg, f"val- {k}": -sg, f"noise {k}": 1}, [k]) for k in range(K)] for g, sg in (("+", 1), ("-", -1))}
        path = {(g, k): {} for g in trees for k in range(K)}                       # ge line -> +1 (k on the left) / -1
        sub = lambda a, b: {**a, **{k: -v for k, v in b.items()}}                    # a - b (a and b share no lines)
        flags, level = {}, 0
        # ponytail: a graded neuron's "0" threshold is EPS, so each level can shift a carried value by about 2 EPS; f
        # forgives that much (bias), so a left value that equals the right one still wins. Rounding of a carried value
        # grows with its size (about 1e-10 at a million): two finalists closer than that may be judged either way.
        slack = 2 * EPS * (len(bin(max(K - 1, 1))) - 1)
        while len(trees["+"]) > 1:
            rs, ms = {}, {}
            for g, nodes in trees.items():
                nxt = []
                for i in range(0, len(nodes) - 1, 2):
                    (a, left), (b, right), tag = nodes[i], nodes[i + 1], f"{g} {level}.{i}"
                    flags[f"f{tag}"] = n(sub(a, b), 0.0, bias=slack)
                    for k in left:
                        path[g, k][f"ge{tag}"] = 1
                    for k in right:
                        path[g, k][f"ge{tag}"] = -1
                    if len(nodes) > 2:                                               # the final match carries nothing on
                        rs[f"r{tag}"] = n(sub(a, b), 0.0)
                        ms[f"M+{tag}"] = n({**b, f"r{tag}": 1}, 0.0)
                        ms[f"M-{tag}"] = n({**{k: -v for k, v in b.items()}, f"r{tag}": -1}, 0.0)
                    nxt.append(({f"M+{tag}": 1, f"M-{tag}": -1}, left + right))
                trees[g] = nxt + nodes[len(nodes) - len(nodes) % 2:]                    # an odd one out waits a level
            if rs:
                self.boards += [self._board(rs, x_lines, "graded"), self._board(ms, x_lines | set(rs), "graded")]
                x_lines |= {*rs, *ms}
            level += 1
        ge = {f"ge{f[1:]}": n({f: 1}, 0.5, bias=1.0) for f in flags}                  # f + 1 > 0.5: 1 if f >= 0, else 0
        top = {f"top{g} {k}": n({**w, "win" if g == "+" else "lose": 1}, len(w) + 0.5, bias=float(sum(v < 0 for v in w.values())))
               for (g, k), w in path.items()}
        if flags:
            self.boards += [self._board(flags, x_lines, "steady band"), self._board(ge, set(flags), "steady band")]
        self.boards.append(self._board(top, set(ge) | {"win", "lose"}, "steady band"))
        self.pick = self._board({f"pick {k}": n({f"top+ {k}": 1, f"top- {k}": 1}, 0.5) for k in range(K)}, set(top), "steady band")

    @staticmethod
    def _board(neurons, lines, out):
        used = sorted({w for nn in neurons.values() for w in nn["w"]})
        assert set(used) <= set(lines), set(used) - set(lines)
        return Board(used, neurons, out=out, **ONE).start(1)

    def __call__(self, x, win, lose):
        rest(self)
        x = {**x, "win": win, "lose": lose}
        for b in [*self.boards, self.pick]:
            x |= {k: float(v) for k, v in b.tick({k: x[k] for k in b.inputs}).items()}
        return [x[f"pick {k}"] for k in range(self.K)]


def rest(comparator):
    """start the comparator from rest before each choice. The real neuron adapts: its threshold rises by beta x a running
    sum of its output that fades about 1.6% a tick, and beta's floor is softplus(-30) = 9.4e-14, not 0. After curiosity's
    1e6 that leaves ~1.4e-9 for hundreds of ticks, enough to break the next moments' exact ties. Quiet ticks do not
    clear it; a rest (the boards' state set back to the start) does."""
    for b in [*comparator.boards, comparator.pick]:
        b.start(1)

class PairComparator:
    """K options in; "pick k" fires for exactly one k: the largest goal x worth + noise, the first on a tie."""
    def __init__(self, K):
        self.K = K
        pairs = [(i, j) for i in range(K) for j in range(i + 1, K)]
        order = [(a, b) for a in range(K) for b in range(K) if a != b]
        inputs = [f"{s} {k}" for k in range(K) for s in ("val+", "val-", "noise")]
        self.boards = []
        if pairs:
            gt = {}
            for i, j in pairs:
                gt[f"gt+ {i} {j}"] = n({f"val+ {i}": 1, f"val- {i}": -1, f"val+ {j}": -1, f"val- {j}": 1, f"noise {i}": 1, f"noise {j}": -1}, 0.0)
                gt[f"gt- {i} {j}"] = n({f"val+ {i}": -1, f"val- {i}": 1, f"val+ {j}": 1, f"val- {j}": -1, f"noise {i}": 1, f"noise {j}": -1}, 0.0)
            ge = {}
            for g in ("+", "-"):
                for i, j in pairs:
                    ge[f"ge{g} {i}>{j}"] = n({f"gt{g} {i} {j}": 1}, 0.25, bias=0.5)       # earlier option: a tie is enough
                    ge[f"ge{g} {j}>{i}"] = n({f"gt{g} {i} {j}": -1}, 0.25, bias=-0.5)     # later option: strictly larger
            both = {f"and{g} {a}>{b}": n({f"ge{g} {a}>{b}": 1, "win" if g == "+" else "lose": 1}, 1.5) for g in ("+", "-") for a, b in order}
            beats = {f"beats {a}>{b}": n({f"and+ {a}>{b}": 1, f"and- {a}>{b}": 1}, 0.5) for a, b in order}
            self.boards = [Board(inputs, gt, **ONE), Board(list(gt), ge, **ONE), Board([*ge, "win", "lose"], both, **ONE), Board(list(both), beats, **ONE)]
        self.pick = Board([f"beats {a}>{b}" for a, b in order] or ["nothing"],
                          {f"pick {k}": n({f"beats {k}>{j}": 1 for j in range(K) if j != k}, K - 0.5, bias=1.0) for k in range(K)}, **ONE)
        for b in [*self.boards, self.pick]:
            b.start(1)

    def __call__(self, x, win, lose):
        rest(self)
        for i, b in enumerate(self.boards):
            x = {k: float(v) for k, v in b.tick({k: v for k, v in {**x, "win": win, "lose": lose}.items() if k in b.inputs}).items()}
        out = self.pick.tick({k: v for k, v in x.items() if k in self.pick.inputs})
        return [float(out[f"pick {k}"]) for k in range(self.K)]


class Wired:
    """the wired module. Same interface and options as module.Module."""
    def __init__(self, rate=RATE, fade=FADE, gamma=GAMMA, learning=True, grow=False, grow_after=GROW_AFTER,
                 grow_above=GROW_ABOVE, max_pairs=10 ** 9, depth=2, comparator=None):
        self.make_comparator = comparator or Comparator
        self.rate, self.gamma, self.learning = rate, gamma, learning
        self.rule = Module(rate, fade, gamma, learning, grow, grow_after, grow_above, max_pairs, depth)   # growth bookkeeping only
        self.V = {}                                               # the learned amounts, one per cue
        self.sense = Board(["goal"], {"win": n({"goal": 1}, 1.0, bias=1.0), "lose": n({"goal": -1}, 1.0, bias=1.0)}, **ONE).start(1)
        self.memory = Board(["now+", "now-"], {"g+": n({"now+": 1, "now-": -1}, 0.0), "g-": n({"now+": -1, "now-": 1}, 0.0),
                                               "bef+": n({"g+": 1}, 0.0), "bef-": n({"g-": 1}, 0.0)},
                            out="graded", s_in=gamma, s_rec=1.0 / gamma).start(1)
        self.surprise = Board(["outcome", "g+", "g-", "bef+", "bef-"],
                              {"better": n({"outcome": 1, "g+": 1, "g-": -1, "bef+": -1, "bef-": 1}, 0.0),
                               "worse": n({"outcome": -1, "g+": -1, "g-": 1, "bef+": 1, "bef-": -1}, 0.0)}, out="graded", **ONE).start(1)
        ends = [f"end {i}" for i in range(INHIBIT)]
        self.trace_board = Board(["took", *ends], {"tr": n({"took": 1, **{e: -1 for e in ends}, "tr": 1}, 0.0)},
                                 out="graded", s_in=1.0, s_rec=fade * gamma).start(0)
        self.rows, self.tr = {}, torch.zeros(0, dtype=D)          # trace neuron of each cue; their last outputs
        self.norm, self.updates = 1.0, 0
        self.slots, self.comparators, self.ands, self.sums = 0, {}, {}, {}

    # ------------------------------------------------------------------------------------------------- the parts
    def _slots(self, S):
        """the boards whose size is the number of cue slots in one option. They keep nothing between moments."""
        if S > self.slots:
            self.slots = S
            lines = [f"syn {j}" for j in range(S)]
            level = lambda: Board(lines, {"val+": n({k: 1 for k in lines}, 0.0), "val-": n({k: -1 for k in lines}, 0.0)}, out="graded", **ONE)
            self.value, self.now = level(), level()
            self.took = Board([*(f"s {j}" for j in range(S)), "pick"], {f"took {j}": n({f"s {j}": 1, "pick": 1}, 0.0, bias=-1.0) for j in range(S)},
                              out="graded", **ONE)

    def _sum(self, K):
        if K not in self.sums:
            ins = [f"{s} {k}" for k in range(K) for s in ("np", "nm")]
            self.sums[K] = Board(ins, {"now+": n({f"np {k}": 1 for k in range(K)} | {f"nm {k}": -1 for k in range(K)}, 0.0),
                                       "now-": n({f"np {k}": -1 for k in range(K)} | {f"nm {k}": 1 for k in range(K)}, 0.0)}, out="graded", **ONE).start(1)
        return self.sums[K]

    def _and(self, m):
        if m not in self.ands:
            self.ands[m] = Board([f"a {i}" for i in range(m)], {"and": n({f"a {i}": 1 for i in range(m)}, m - 0.5)}, **ONE)
        return self.ands[m]

    def expand(self, options):
        """grown cues, each an AND neuron reading its members' lines (options as rows)."""
        R = self.rule
        if not R.pairs:
            return options
        out = [dict(o) for o in options]
        rows = [(k, g) for k, o in enumerate(options) for a in o for g in R.by.get(a, ())]
        for m in sorted({len(g) for _, g in rows}):
            todo = [(k, g) for k, g in rows if len(g) == m]
            b = self._and(m).start(len(todo))
            for k, g in todo:
                assert all(options[k].get(c, 0.0) in (0.0, 1.0) for c in g), "the AND neuron equals the product only for 0 / 1 cues"
            fired = b.tick({f"a {i}": column([options[k].get(g[i], 0.0) for k, g in todo]) for i in range(m)})["and"]
            for (k, g), f in zip(todo, fired.tolist()):
                if f > 0:
                    out[k][g] = 1.0
        return out

    def worth(self, cues):
        """what the value neurons say for one option (the test drives use it directly)."""
        cues = list(cues.items())
        self._slots(max(len(cues), 1))
        b = self.value.start(1)
        v = b.tick({f"syn {j}": self.V.get(c, 0.0) * s for j, (c, s) in enumerate(cues)})
        return float(v["val+"] - v["val-"])

    # ------------------------------------------------------------------------------------------------- one moment
    def moment(self, options, goal=1, noise=None, outcome=0.0):
        K = len(options)
        win, lose = (float(v) for v in self.sense.tick({"goal": float(goal)}).values())
        now_p = now_m = 0.0
        pick, worth_pick, took_rows = None, 0.0, {}
        if K:
            options = self.expand(options)
            cues = [list(o.items()) for o in options]
            S = max(max(len(c) for c in cues), 1)
            self._slots(S)
            grid = lambda f: {f"{name} {j}": column([f(row[j]) if j < len(row) else 0.0 for row in cues]) for j in range(S) for name in ("syn",)}
            v = self.value.start(K).tick(grid(lambda cs: self.V.get(cs[0], 0.0) * cs[1]))            # PREDICT, every option at once
            if K not in self.comparators:
                self.comparators[K] = self.make_comparator(K)
            x = {}
            for k in range(K):
                x |= {f"val+ {k}": float(v["val+"][k]), f"val- {k}": float(v["val-"][k]), f"noise {k}": float(noise[k]) if noise else 0.0}
            picks = self.comparators[K](x, win, lose)                                               # CHOOSE
            assert sum(p > 0 for p in picks) == 1, picks
            pick = next(k for k, p in enumerate(picks) if p > 0)
            t = self.took.start(K).tick({**{f"s {j}": column([row[j][1] if j < len(row) else 0.0 for row in cues]) for j in range(S)},
                                         "pick": column(picks)})
            took = torch.stack([t[f"took {j}"] for j in range(S)], 1)                                  # (K, S)
            d = self.now.start(K).tick({f"syn {j}": column([self.V.get(row[j][0], 0.0) * float(took[k, j]) if j < len(row) else 0.0
                                                            for k, row in enumerate(cues)]) for j in range(S)})
            s = self._sum(K).tick({**{f"np {k}": float(d["val+"][k]) for k in range(K)}, **{f"nm {k}": float(d["val-"][k]) for k in range(K)}})
            now_p, now_m = float(s["now+"]), float(s["now-"])
            worth_pick = now_p - now_m
            took_rows = {c: float(took[pick, j]) for j, (c, _) in enumerate(cues[pick])}
        m = {k: float(v) for k, v in self.memory.tick({"now+": now_p, "now-": now_m}).items()}
        e = {k: float(v) for k, v in self.surprise.tick({"outcome": float(outcome), **m}).items()}
        surprise = e["better"] - e["worse"]
        if self.learning and surprise != 0.0:                                                       # THE SYNAPSE RULE
            step = self.rate * surprise / self.norm
            for c, r in self.rows.items():
                mark = float(self.tr[r])
                if mark:
                    self.V[c] = self.V.get(c, 0.0) + step * mark
                    self.updates += 1
        if self.learning and self.rule.grow:                                                        # THE GROWTH RULE
            self.rule._grow(abs(surprise))
        new = [c for c in took_rows if c not in self.rows]                                          # a tr neuron per new cue
        if new:
            grown = self.trace_board.layer.init(len(new))
            self.trace_board.st = tuple(torch.cat([a, b.double()]) for a, b in zip(self.trace_board.st, grown))
            for c in new:
                self.rows[c] = len(self.rows)
        took_in = torch.zeros(len(self.rows), dtype=D)
        for c, v in took_rows.items():
            took_in[self.rows[c]] = v
        if len(self.rows):                                                                          # REMEMBER
            assert (float(self.tr.detach().max()) if len(self.tr) else 0.0) * float(self.trace_board.layer.wrec.weight.detach().abs().max()) < INHIBIT, "a mark would survive the end lines"
            end = 0.0 if K else 1.0
            self.tr = self.trace_board.tick({"took": took_in, **{f"end {i}": end for i in range(INHIBIT)}})["tr"]
        if K:
            self.norm = max(sum(v * v for v in took_rows.values()), 1e-9)
            self.rule.last = dict(options[pick])
        else:
            self.norm, self.rule.last = 1.0, {}
        return pick, worth_pick, surprise

    # ------------------------------------------------------------------------------------------------- reporting
    @property
    def pairs(self):
        return self.rule.pairs

    def entries(self):
        return sum(1 for v in self.V.values() if v != 0.0)

    def count(self, K):
        """neurons and -1 / +1 wires of the parts used for K options with S cue slots (read off the boards)."""
        parts = {"comparator": [*self.comparators[K].boards, self.comparators[K].pick] if K in self.comparators else [],
                 "value, took, now (per option row)": [self.value, self.took, self.now],
                 "sum, memory, surprise, goal": [self._sum(K), self.memory, self.surprise, self.sense],
                 "trace (per cue row)": [self.trace_board]}
        wires = lambda b: int((b.layer.win.weight != 0).sum()) + int((b.layer.wrec.weight != 0).sum())
        return {k: (sum(len(b.names) for b in bs), sum(wires(b) for b in bs)) for k, bs in parts.items()}


def self_check(moments=400, seed=0):
    """program and wiring fed the same random moments (2 to 5 options, graded cues, ends, both goals)."""
    import random
    a, b, rng = Module(gamma=0.9), Wired(gamma=0.9), random.Random(seed)
    same, gap = 0, 0.0
    for _ in range(moments):
        end = rng.random() < 0.15
        opts = [] if end else [{f"c{rng.randrange(8)}": rng.choice((1.0, 0.5, 0.25)), f"d{rng.randrange(5)}": 1.0} for _ in range(rng.randrange(2, 6))]
        noise = None if end else [rng.choice((-1e-3, 1e-3)) for _ in opts]
        goal, outcome = rng.choice((1, 1, -1)), rng.choice((-1.0, 0.0, 0.5, 1.0))
        pa, pb = a.moment(opts, goal, noise, outcome), b.moment(opts, goal, noise, outcome)
        same += pa[0] == pb[0]
        gap = max([gap, abs(pa[2] - pb[2])] + [abs(a.V.get(c, 0.0) - b.V.get(c, 0.0)) for c in set(a.V) | set(b.V)])
    print(f"self-check: {same} of {moments} choices the same; largest difference in surprise or table {gap:.3g}")
    return same == moments


def comparator_check(trials=3000, seed=0):
    """both comparators against the program's choice (largest goal x worth + noise, first on a tie), K = 1 to 9, with
    exact ties, ties up to sums of float dust, both goals, and curiosity's huge noise."""
    import random
    out = {}
    for make in (Comparator, PairComparator):
        rng, cs, wrong = random.Random(seed), {}, 0                     # the same trials for both
        for _ in range(trials):
            K, goal = rng.randrange(1, 10), rng.choice((1, -1))
            pool = [rng.choice((0.0, 0.25, -0.5, 1.0)) + rng.choice((0.0, 0.0, 1e-3, 1e-9)) for _ in range(3)]
            worth = [rng.choice(pool) for _ in range(K)]
            vp, vm = [max(w, 0.0) for w in worth], [max(-w, 0.0) for w in worth]
            noise = [rng.choice((0.0, 0.0, 1e-3, -1e-3)) for _ in range(K)]
            if rng.random() < 0.2:                                      # curiosity forcing a pick: one option, as in the worlds
                noise[rng.randrange(K)] = 1e6
            score = [goal * (p - m) + e for p, m, e in zip(vp, vm, noise)]
            want = max(range(K), key=lambda k: (score[k], -k))
            c = cs.setdefault(K, make(K))
            x = {f"{s} {k}": v for k in range(K) for s, v in (("val+", vp[k]), ("val-", vm[k]), ("noise", noise[k]))}
            picks = c(x, float(goal == 1), float(goal == -1))
            wrong += [k for k, p in enumerate(picks) if p > 0] != [want]
        out[make.__name__] = wrong
        print(f"comparator check, {make.__name__:15s}: {trials - wrong} of {trials} picks equal the program's")
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    comparator_check()
    self_check()
