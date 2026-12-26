"""
PERCEPTRON EPISODE 10, PART 5b and 5c - THE WORM'S TABLE LEARNER, WIRED FROM NEURONS, playing the same lives.

worm_program.py's `WormLearner`, line for line, as standard Universal Perceptron neurons on `Board`s (every wire -1 or
+1, every scale 1), with the ONE synapse rule of network.py. One network plays all 200 games side by side (a board
holds one copy of the neurons per game); each game has its own synapse amounts.

    program line                                  wiring
    V[k]                                          per tone, ONE learned amount, delivered by three plastic synapses
                                                  that get the same nudges: "near k" -> val, right ear k -> P / N,
                                                  left ear k -> P / N (decimal amount beside a +1 wire, as in network.py)
    near = left + right > NEAR                    "near k": both ear lines of tone k, threshold NEAR
    self.was = near                               "was k": reads near k one move late (a wire inside the board)
    now = sum of V[k] for near tones              "val+", "val-" (positive and negative part of what the synapses deliver)
    self.before = now                             "bef+", "bef-": read val one move late
    surprise = gave - took - before               "better" / "worse": positive / negative part of gave - took - bef+ + bef-
    tag = was and something felt                  "felt": gave + took above FEEL;  "tag k" = was k AND felt
    V[k] += RATE * surprise  if tag[k]            THE SYNAPSE RULE: each of tone k's synapses moves by
                                                  RATE x (better - worse) x tag k
    want = pull + noise                           "P" fires if sum of (amount x right ear) - sum of (amount x left ear)
    want > DEAD,  -want > DEAD                    + noise is above DEAD; "N" if its negative is
    the goal flips which way                      "win" / "lose"; "win P", "lose N", "win N", "lose P" (four ANDs)
    something solid straight ahead                "wall" (white light above AHEAD), "body" (green minus red above AHEAD),
                                                  "blocked" = either
    go_left = wall_right - wall_left > EDGE       "pick left"; "pick right" = NOT pick left
    reflex overrides the table                    "free right" = (win P OR lose N) AND NOT blocked;
                                                  "forced right" = blocked AND pick right  (the same for left)
    ... and wall_right <= SIDE                    "side right": right whisker above SIDE; "right" = (free right OR forced
                                                  right) AND NOT side right
    turn = right - left                           "turn": +1 wire from right, -1 from left; sends +1 / 0 / -1

A move runs through 9 boards in order (a clocked circuit, as in network.py). A yes / no neuron that has a -1 wire is
given bias 1 per -1 wire and its threshold raised by the same, so its charge is never negative and it never sends -1.

    python3 labs/perceptron/ep10_learning_loop/worm_network.py        # CPU, about 2 minutes
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import program as P  # noqa: E402
import worm_program as WP  # noqa: E402
import worm_world as W  # noqa: E402
from board import Board  # noqa: E402

INSTANT = 0.01
SENSE = ["red", "green", "blue", "white", *[f"left {t}" for t in WP.TONES], *[f"right {t}" for t in WP.TONES],
         "whisker left", "whisker right", "health", "gave", "took"]


def n(w, thr, bias=0.0):
    return dict(w=w, thr=thr, bias=bias, tau=INSTANT)


def yes(w, thr):
    """a yes / no neuron over 0 / 1 inputs: bias 1 per -1 wire, threshold raised by the same (never sends -1)."""
    neg = sum(1 for v in w.values() if v < 0)
    return n(w, thr + neg, bias=float(neg))


class WormNetwork:
    """the wired worm learner for `games` games at once. Same interface as worm_program.ProgramBrain."""
    def __init__(self, games, learning=True, start=WP.CURIOUS):
        T = WP.TONES
        self.learning, self.games = learning, games
        self.m = torch.full((games, 4), float(start), dtype=torch.float64)        # the learned amounts: one per tone per game
        one = dict(s_in=1.0, s_rec=1.0)
        sense = {**{f"near {t}": n({f"left {t}": 1, f"right {t}": 1}, WP.NEAR) for t in T},
                 **{f"was {t}": n({f"near {t}": 1}, 0.5) for t in T},
                 "felt": n({"gave": 1, "took": 1}, WP.FEEL),
                 "win": n({"goal": 1}, 1.0, bias=1.0), "lose": n({"goal": -1}, 1.0, bias=1.0),
                 "wall": n({"white": 1}, WP.AHEAD), "body": n({"green": 1, "red": -1}, WP.AHEAD + 1, bias=1.0),
                 "side left": n({"whisker left": 1}, WP.SIDE), "side right": n({"whisker right": 1}, WP.SIDE),
                 "pick left": n({"whisker right": 1, "whisker left": -1}, WP.EDGE)}
        val = [f"syn near {t}" for t in T]
        ears = [f"syn right {t}" for t in T], [f"syn left {t}" for t in T]
        self.boards = dict(
            sense=Board([*SENSE, "goal"], sense, **one),
            value=Board(val, {"val+": n({k: 1 for k in val}, 0.0), "val-": n({k: -1 for k in val}, 0.0),
                              "bef+": n({"val+": 1}, 0.0), "bef-": n({"val-": 1}, 0.0)}, out="graded", **one),
            logic=Board([*[f"was {t}" for t in T], "felt", "wall", "body", "pick left"],
                        {**{f"tag {t}": yes({f"was {t}": 1, "felt": 1}, 1.5) for t in T},
                         "blocked": yes({"wall": 1, "body": 1}, 0.5), "pick right": n({"pick left": -1}, 0.5, bias=1.0)}, **one),
            surprise=Board(["gave", "took", "bef+", "bef-"], {"better": n({"gave": 1, "took": -1, "bef+": -1, "bef-": 1}, 0.0),
                                                              "worse": n({"gave": -1, "took": 1, "bef+": 1, "bef-": -1}, 0.0)}, out="graded", **one),
            pull=Board([*ears[0], *ears[1], "noise"],
                       {"P": n({**{k: 1 for k in ears[0]}, **{k: -1 for k in ears[1]}, "noise": 1}, WP.DEAD),
                        "N": n({**{k: -1 for k in ears[0]}, **{k: 1 for k in ears[1]}, "noise": -1}, WP.DEAD)}, **one),
            gate=Board(["P", "N", "win", "lose", "blocked", "pick left", "pick right"],
                       {"win P": yes({"win": 1, "P": 1}, 1.5), "lose N": yes({"lose": 1, "N": 1}, 1.5),
                        "win N": yes({"win": 1, "N": 1}, 1.5), "lose P": yes({"lose": 1, "P": 1}, 1.5),
                        "forced right": yes({"blocked": 1, "pick right": 1}, 1.5), "forced left": yes({"blocked": 1, "pick left": 1}, 1.5)}, **one),
            free=Board(["win P", "lose N", "win N", "lose P", "blocked"],
                       {"free right": yes({"win P": 1, "lose N": 1, "blocked": -1}, 0.5),
                        "free left": yes({"win N": 1, "lose P": 1, "blocked": -1}, 0.5)}, **one),
            side=Board(["free right", "forced right", "side right", "free left", "forced left", "side left"],
                       {"right": yes({"free right": 1, "forced right": 1, "side right": -1}, 0.5),
                        "left": yes({"free left": 1, "forced left": 1, "side left": -1}, 0.5)}, **one),
            motor=Board(["right", "left"], {"turn": n({"right": 1, "left": -1}, 0.5)}, **one))
        for b in self.boards.values():
            b.start(games)

    def move(self, x, goal, noise, alive):
        B, T = self.boards, WP.TONES
        tick = lambda name, s: B[name].tick({i: s[i] for i in B[name].inputs})
        s = {k: x[:, i] for i, k in enumerate(SENSE)}
        s["goal"], s["noise"] = torch.full((self.games,), float(goal), dtype=torch.float64), noise
        s.update(tick("sense", s))
        s.update({f"syn near {t}": self.m[:, k] * s[f"near {t}"] for k, t in enumerate(T)})          # the synapses deliver
        s.update(tick("value", s))
        s.update(tick("logic", s))
        s.update(tick("surprise", s))
        tag = torch.stack([s[f"tag {t}"] for t in T], 1)
        if self.learning:                                              # THE SYNAPSE RULE - the one added mechanism
            self.m = self.m + P.RATE * (s["better"] - s["worse"])[:, None] * tag
        s.update({f"syn right {t}": self.m[:, k] * s[f"right {t}"] for k, t in enumerate(T)})
        s.update({f"syn left {t}": self.m[:, k] * s[f"left {t}"] for k, t in enumerate(T)})
        for name in ("pull", "gate", "free", "side", "motor"):
            s.update(tick(name, s))
        return s["turn"].long(), s["better"] - s["worse"], tag > 0

    def table(self):
        return self.m


def equivalence(a, b, label, results):
    """a = the program's run, b = the network's, on the same games and noise."""
    n = len(a["life"])
    T = min(len(a["turns"]), len(b["turns"]))
    both = a["alive"][:T] & b["alive"][:T]
    same = (a["turns"][:T] == b["turns"][:T]) & both
    whole = [bool((a["turns"][:int(a["life"][g]), g] == b["turns"][:int(a["life"][g]), g]).all()) if a["life"][g] == b["life"][g] else False
             for g in range(n)]
    gap = float(((a["tables"][:T] - b["tables"][:T]).abs() * both[..., None]).max())
    ev = bool((a["events"][:T] == b["events"][:T]).all())
    R = results[label] = dict(moves=int(both.sum()), same=int(same.sum()), lives_same_turns=sum(whole),
                              lives_same_length=int((a["life"] == b["life"]).sum()), max_table_gap=gap, same_events=ev,
                              meetings=(len(a["meets"]), len(b["meets"])),
                              max_surprise_gap=max((abs(x[3] - y[3]) for x, y in zip(a["meets"], b["meets"])), default=0.0)
                              if [m[:3] for m in a["meets"]] == [m[:3] for m in b["meets"]] else None)
    print(f"  {label:34s} same turn on {R['same']} of {R['moves']} moves;  every turn of the life the same in {R['lives_same_turns']} of {n} lives;  "
          f"same number of moves lived in {R['lives_same_length']} of {n};")
    print(f"  {'':34s} largest gap between a table entry and its synapse amount, any move: {gap:.3e};  the same meals, hurts and bumps on every move: {ev};  "
          f"learning events {R['meetings'][0]} / {R['meetings'][1]}, largest gap in a surprise: "
          + (f"{R['max_surprise_gap']:.3e}" if R["max_surprise_gap"] is not None else "the events differ"))


def cost():
    net = WormNetwork(1)
    rows = []
    for name, b in net.boards.items():
        wires = int((b.layer.win.weight != 0).sum()) + int((b.layer.wrec.weight != 0).sum())
        rows.append((name, len(b.names), "level" if b.layer.out == "graded" else "yes / no", wires))
    neurons, wires = sum(r[1] for r in rows), sum(r[3] for r in rows)
    learn = [k for k in ("near", "was", "tag")]
    per_tone = sum(sum(1 for nm in b.names if nm.split()[0] in learn and nm.split()[-1] == WP.TONES[0]) for b in net.boards.values())
    print("\n5c WHAT THE WIRED WORM LEARNER USES (counted from the boards)")
    print("  board (in the order a move reads them)   neurons   kind       fixed wires (-1 / +1)")
    for r in rows:
        print(f"  {r[0]:40s} {r[1]:7d}   {r[2]:9s} {r[3]:21d}")
    print(f"  {'all':40s} {neurons:7d}   {'':9s} {wires:21d}")
    plastic = 3 * len(WP.TONES)
    print(f"  plastic synapses: {plastic} (per tone: near -> val, right ear -> P / N, left ear -> P / N), holding {len(WP.TONES)} learned amounts "
          f"(the three of a tone get the same nudges, so one number is stored)")
    print(f"  per tone: {per_tone} neurons (near, was, tag) and 3 plastic synapses; the other {neurons - per_tone * len(WP.TONES)} neurons do not grow with the number of tones")
    sb = net.boards["sense"]
    used = [k for i, k in enumerate(sb.inputs) if k != "goal" and bool((sb.layer.win.weight[:, i] != 0).any())]
    print(f"  senses read: {len(used)} of the worm's {W.E} (not: {', '.join(k for k in SENSE if k not in used)}), plus the goal line and the noise line")
    return dict(neurons=neurons, wires=wires, plastic=plastic, amounts=len(WP.TONES), per_tone_neurons=per_tone, boards={r[0]: r[1:] for r in rows})


if __name__ == "__main__":
    torch.set_num_threads(1)
    results = {}
    wired = lambda n, learning, start: WormNetwork(n, learning, start)
    prog = lambda n, learning, start: WP.ProgramBrain(n, learning, start)
    runs = WP.report(wired, "worm network", results)
    flip = WP.flip_report(wired, "worm network", results, runs["learner"])

    print(f"\n5b ARE THE WORM PROGRAM AND THE WIRED WORM NETWORK THE SAME? The same {W.TEST_GAMES} games and the same noise, move by move")
    G = W.TEST_GAMES
    E = results["worm equivalence"] = {}
    equivalence(WP.play(prog(G, True, WP.CURIOUS)), runs["learner"], "learning", E)
    equivalence(WP.play(prog(G, False, WP.CURIOUS)), runs["learning off"], "learning off", E)
    equivalence(WP.play(prog(G, False, 0.0)), runs["random walker"], "random walker (empty table)", E)
    equivalence(WP.play(prog(G, True, WP.CURIOUS), flip_at=WP.FLIP_AT), flip, f"goal flipped at move {WP.FLIP_AT + 1}", E)
    results["worm cost"] = cost()
    P.save(results)
    print("\n-> results.json")
