"""
PERCEPTRON EPISODE 10, PART 2 - THE SAME LEARNER, WIRED FROM NEURONS.

program.py's `Learner`, rebuilt one line at a time out of standard Universal Perceptron neurons on `Board`s
(labs/perceptron/board.py; every wire -1 or +1, one scale per weight matrix, here 1 so the numbers read in worth units).

    program line                              wiring
    V[thing]            (what it knows)       one PLASTIC SYNAPSE from each "front <thing>" neuron to the value neurons
    now = V[thing]      (predict)             "val+" and "val-": the weighted sum of what the synapses deliver, as its
                                              positive part and its negative part (a level neuron cannot send below 0)
    self.before = now                         "bef+" and "bef-": read val+ / val- one moment late (a one-tick wire)
    surprise = outcome + now - before         "better" = the positive part, "worse" = the negative part of
                                              outcome + val+ - val- - bef+ + bef-
    take = goal * now + noise > 0             "pos" fires if val+ - val- + noise > 0, "neg" if val- - val+ + noise > 0;
                                              "win" / "lose" say which goal is in force; "and win" = win AND pos,
                                              "and lose" = lose AND neg; "take" = either. The goal picks the comparison.
    trace[k] = fade * trace[k] + took         "took <thing>" = front AND take; "tr <thing>" adds it to FADE x its own
                                              last output (a wire to itself)
    trace = 0 when nothing is in front        "none" (no front neuron on) switches every tr neuron off (a -1 wire)
    V[k] += RATE * surprise * trace[k]        THE ONE ADDED MECHANISM, the synapse rule: each plastic synapse changes by
                                              RATE x (better - worse) x its own tr neuron's last output

The neurons are 4 kinds of the one neuron: "steady band" with a threshold for the yes / no ones, "graded" (level out)
for val, bef, better, worse and tr. Every neuron's time constant is 0.01 ticks: no charge is kept (leak e^-100).

HOW A MOMENT RUNS (a design choice, stated): the network is a clocked circuit. The neurons sit on 8 small boards, read
in order within one moment, each fed by the ones before it, as episode 4 feeds its count board into its read board.
What has to last from one moment to the next sits on wires inside a board, which are one tick late: bef reads val,
tr reads itself, and the synapse rule reads tr's output of the moment before.

HOW A SYNAPSE HOLDS A GRADED STRENGTH (the -1 / 0 / +1 rule): two ways, both built.
  store="decimal"   the wire is +1 and a decimal "learned amount" is kept beside it, as the worm's plastic synapses
                    keep one; the synapse delivers amount x sender and the neuron reads that as a graded input.
  store="bank"      BANK synapses per thing (16), each -1 / 0 / +1 and nothing else, read through one scale QUANTUM
                    (0.25); the strength is QUANTUM x their sum. A nudge moves round(nudge / QUANTUM) of them one step.
                    Purely trinary; coarser (steps of 0.25, limits +-4).

    python3 labs/perceptron/ep10_learning_loop/network.py        # CPU, about 4 minutes
"""
import math
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import program as P  # noqa: E402
from board import Board  # noqa: E402

INSTANT, BANK, QUANTUM = 0.01, 16, 0.25


def n(w, thr, bias=0.0):
    return dict(w=w, thr=thr, bias=bias, tau=INSTANT)


class Decimal:
    """(i) one synapse per thing: a +1 wire with a decimal learned amount beside it."""
    per_thing, scale = 1, 1.0

    def __init__(self, things, start=0.0):
        self.m = {t: start for t in things}

    def deliver(self, t, sender):
        return {f"syn {t}": self.m[t] * sender}

    def nudge(self, t, amount):
        self.m[t] += amount

    def value(self, t):
        return self.m[t]


class Bank:
    """(ii) BANK synapses per thing, each -1 / 0 / +1; the strength is QUANTUM x their sum."""
    per_thing, scale = BANK, QUANTUM

    def __init__(self, things, start=0.0):
        self.m = {t: [0] * BANK for t in things}
        for t in things:
            self.nudge(t, start)

    def deliver(self, t, sender):
        return {f"syn {t} {j}": w * sender for j, w in enumerate(self.m[t])}

    def nudge(self, t, amount):
        steps = math.floor(amount / QUANTUM + 0.5)                     # whole synapse steps, to the nearest
        for _ in range(abs(steps)):
            free = [j for j, w in enumerate(self.m[t]) if (w < 1 if steps > 0 else w > -1)]
            if not free:
                break                                                  # every synapse already at its limit
            self.m[t][free[0]] += 1 if steps > 0 else -1

    def value(self, t):
        return QUANTUM * sum(self.m[t])


class Network:
    """the wired learner. Same interface as program.Learner: moment(thing, goal, noise, outcome) -> take, now, surprise."""
    def __init__(self, things, learning=True, fade=P.FADE, store="decimal"):
        T = self.things = list(things)
        self.learning = learning
        self.syn = (Bank if store == "bank" else Decimal)(T)
        lines = [k for t in T for k in self.syn.deliver(t, 0.0)]
        front, took = [f"front {t}" for t in T], [f"took {t}" for t in T]
        one = dict(s_in=1.0, s_rec=1.0)
        self.boards = dict(
            sense=Board([*T, "goal"], {**{f"front {t}": n({t: 1}, 0.5) for t in T},
                                       "win": n({"goal": 1}, 1.0, bias=1.0), "lose": n({"goal": -1}, 1.0, bias=1.0)}, **one),
            value=Board(lines, {"val+": n({k: 1 for k in lines}, 0.0), "val-": n({k: -1 for k in lines}, 0.0),
                                "bef+": n({"val+": 1}, 0.0), "bef-": n({"val-": 1}, 0.0)}, out="graded", s_in=self.syn.scale, s_rec=1.0),
            compare=Board(["val+", "val-", "noise", *front],
                          {"pos": n({"val+": 1, "val-": -1, "noise": 1}, 0.0), "neg": n({"val+": -1, "val-": 1, "noise": 1}, 0.0),
                           "none": n({f: -1 for f in front}, 0.5, bias=1.0)}, **one),
            gate=Board(["pos", "neg", "win", "lose"], {"and win": n({"win": 1, "pos": 1}, 1.5),
                                                       "and lose": n({"lose": 1, "neg": 1}, 1.5)}, **one),
            act=Board(["and win", "and lose"], {"take": n({"and win": 1, "and lose": 1}, 0.5)}, **one),
            took=Board([*front, "take"], {f"took {t}": n({f"front {t}": 1, "take": 1}, 1.5) for t in T}, **one),
            surprise=Board(["outcome", "val+", "val-", "bef+", "bef-"],
                           {"better": n({"outcome": 1, "val+": 1, "val-": -1, "bef+": -1, "bef-": 1}, 0.0),
                            "worse": n({"outcome": -1, "val+": -1, "val-": 1, "bef+": 1, "bef-": -1}, 0.0)}, out="graded", **one),
            trace=Board([*took, "none"], {f"tr {t}": n({f"took {t}": 1, "none": -1, f"tr {t}": 1}, 0.0) for t in T},
                        out="graded", s_in=1.0, s_rec=fade))
        for b in self.boards.values():
            b.start(1)
        self.tr = {t: 0.0 for t in T}

    def moment(self, thing, goal, noise, outcome):
        B = self.boards
        tick = lambda name, x: {k: float(v) for k, v in B[name].tick({i: x[i] for i in B[name].inputs}).items()}
        s = tick("sense", {**{t: float(t == thing) for t in self.things}, "goal": float(goal)})
        syn = {k: v for t in self.things for k, v in self.syn.deliver(t, s[f"front {t}"]).items()}     # the synapses deliver
        v = tick("value", syn)
        c = tick("compare", {**v, "noise": noise, **s})
        g = tick("gate", {**c, **s})
        a = tick("act", g)
        k = tick("took", {**s, **a})
        e = tick("surprise", {"outcome": outcome, **v})
        if self.learning:                                              # THE SYNAPSE RULE - the one added mechanism
            for t in self.things:
                if self.tr[t] > 0 and (e["better"] > 0 or e["worse"] > 0):
                    self.syn.nudge(t, P.RATE * (e["better"] - e["worse"]) * self.tr[t])
        r = tick("trace", {**k, **c})
        assert all(x <= 1.25 for x in r.values()), "a mark above 1.25 would survive the 'none' wire"
        self.tr = {t: r[f"tr {t}"] for t in self.things}
        return a["take"] > 0, v["val+"] - v["val-"], e["better"] - e["worse"]

    def values(self):
        return {t: self.syn.value(t) for t in self.things}


def cost(things=P.COLOURS):
    """count what the wiring needs, read off the boards themselves."""
    out = {}
    for store in ("decimal", "bank"):
        net, small = Network(things, store=store), Network(things[:-1], store=store)
        count = lambda N: (sum(len(b.names) for b in N.boards.values()),
                           sum(int((b.layer.win.weight != 0).sum()) + int((b.layer.wrec.weight != 0).sum()) for b in N.boards.values()))
        (neurons, wires), (n1, w1) = count(net), count(small)
        per = dict(neurons=neurons - n1, wires=wires - w1, plastic=net.syn.per_thing)
        fixed = dict(neurons=neurons - len(things) * per["neurons"], wires=wires - len(things) * per["wires"])
        out[store] = dict(things=len(things), neurons=neurons, wires=wires, plastic=len(things) * net.syn.per_thing, per_thing=per, fixed=fixed)
    print("\nPART 4 - WHAT THE WIRING COSTS (counted from the boards)")
    print("  how a strength is stored         things   neurons   fixed wires (-1 / +1)   plastic synapses   "
          "per extra thing: neurons / wires / plastic   needed whatever the number of things: neurons / wires")
    for store, c in out.items():
        name = "decimal amount beside a +1 wire" if store == "decimal" else f"bank of {BANK} synapses, -1 / 0 / +1"
        print(f"  {name:32s} {c['things']:6d}   {c['neurons']:7d}   {c['wires']:21d}   {c['plastic']:16d}   "
              f"{c['per_thing']['neurons']:21d} / {c['per_thing']['wires']:3d} / {c['per_thing']['plastic']:3d}   "
              f"{c['fixed']['neurons']:38d} / {c['fixed']['wires']:3d}")
    kinds = {}
    for name, b in Network(things).boards.items():
        kinds[name] = (len(b.names), "level (graded)" if b.layer.out == "graded" else "yes / no (steady band)")
    print("  the boards, in the order a moment reads them: " + "; ".join(f"{k} {v[0]} {v[1]}" for k, v in kinds.items()))
    fixed = out["decimal"]["fixed"]["neurons"]
    acts = [k for k in ("val+", "val-", "bef+", "bef-", "pos", "neg", "and win", "and lose", "take")]
    print(f"  one action (take / leave) uses {len(acts)} of the {fixed} fixed neurons ({', '.join(acts)}); a second action with "
          f"its own worths would need those again, plus its own synapse and its own took / tr pair per thing")
    print("  a step of delay costs no neuron: the tr neuron's wire to itself carries the mark; what a delay costs is strength - "
          "the mark left after 1, 2, 3, 5, 10 moments is " + ", ".join(f"{P.FADE ** k:.3f}" for k in (1, 2, 3, 5, 10)))
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = P.report(lambda things, learning=True, fade=P.FADE: Network(things, learning, fade), "network", {})
    results["cost"] = cost()
    P.save(results)
    print("\n-> results.json")
