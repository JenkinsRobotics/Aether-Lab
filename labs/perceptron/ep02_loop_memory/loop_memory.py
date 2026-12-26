"""
UNIVERSAL PERCEPTRON MODULE DEMO 2 - REWRITABLE LOOP MEMORY, READ BY ANOTHER LAYER

The counterpart of bio demo 9, same test. Three standard universal-perceptron neurons ("steady band": leaky charge,
output +1 / 0 / -1), weights -1 / 0 / +1, one tick = 1 ms:

    M   +1 from itself (the loop), +1 from SET, -1 from CLEAR, bias 0.4, slow leak (16 ms)   holds the bit
    Y   +1 from A, +1 from B, -1 from M                                             M = 0: A OR B     M = 1: A AND B
    Z   +1 from A, +1 from M, threshold 2.25 (needs both)                           M = 0: silent     M = 1: passes A

First build (M with bias 0.6, a 4 ms leak, loop scale 1.5): right without noise, but at noise 0.44 a stored 0 flipped
to 1 within 5 s in every trial and only 15 of 20 writes were right. The 0 state sat 0.4 under the threshold and the
1 state 1.1 over it. This build evens the two margins (0.6 and 0.75) and slows M's leak, which averages noise away.

Part A  20 random writes in a row (40 ms each); after each, is M right and are Y and Z right on all 4 inputs?
Part B  hold: write 1 once, nothing for 5 s; write 0, nothing for 5 s.
Part C  the shortest write that works.
Part D  noise on every neuron (fraction of the threshold): Part A again, plus how long a stored 1 and a stored 0 last.

    python3 "labs/perceptron/ep02_loop_memory/loop_memory.py"      # CPU, ~1 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board import Board  # noqa: E402

NOISE = (0.0, 0.11, 0.22, 0.44, 0.89)          # the bio noise test's levels 0, 0.5, 1, 2, 4 as fractions of the firing onset 4.5
S_REC = 1.35                                    # the scale of neuron-to-neuron weights (inputs use 1.5)
NEURONS = {"M": dict(w={"SET": 1, "CLEAR": -1, "M": 1}, bias=0.4, tau=16.0),
           "Y": dict(w={"A": 1, "B": 1, "M": -1}),
           "Z": dict(w={"A": 1, "M": 1}, thr=2.25)}


def board(B=1):
    """-> the wired board: M holds the bit, Y and Z read it."""
    return Board(["SET", "CLEAR", "A", "B"], NEURONS, s_rec=S_REC).start(B)


def run(lines, T, noise=0.0, B=1):
    """lines: {input: [(start, end), ...]} in ticks -> {neuron: (T, B) outputs}."""
    b = board(B)
    on = {k: torch.zeros(T) for k in b.inputs}
    for k, spans in lines.items():
        for s, e in spans:
            on[k][s:e] = 1
    out = {n: torch.zeros(T, B) for n in b.names}
    for t in range(T):
        z = b.tick({k: float(v[t]) for k, v in on.items()}, noise)
        for n in b.names:
            out[n][t] = z[n]
    return out


def is_on(out, n, a, b):
    """was the neuron at +1 for more than half of ticks a..b? -> (B,)"""
    return ((out[n][a:b] > 0).float().mean(0) > 0.5).int()


def writes(noise=0.0, n=20, show=False):
    torch.manual_seed(1)
    bits = torch.randint(0, 2, (n,)).tolist()
    EP, AB = 500, [(0, 0), (0, 1), (1, 0), (1, 1)]
    lines = {k: [] for k in ("SET", "CLEAR", "A", "B")}
    for e, bit in enumerate(bits):
        lines["SET" if bit else "CLEAR"].append((e * EP, e * EP + 40))
        for j, (a, b) in enumerate(AB):
            t0 = e * EP + 100 + j * 100
            if a:
                lines["A"].append((t0, t0 + 60))
            if b:
                lines["B"].append((t0, t0 + 60))
    out = run(lines, n * EP, noise)
    right = 0
    for e, bit in enumerate(bits):
        m, held = int(is_on(out, "M", e * EP + 60, e * EP + 100)), int(is_on(out, "M", e * EP + 460, e * EP + 500))
        y = [int(is_on(out, "Y", e * EP + 120 + j * 100, e * EP + 160 + j * 100)) for j in range(4)]
        z = [int(is_on(out, "Z", e * EP + 120 + j * 100, e * EP + 160 + j * 100)) for j in range(4)]
        ok = m == bit == held and y == [int(a and b) if bit else int(a or b) for a, b in AB] and z == [a if bit else 0 for a, b in AB]
        right += ok
        if show:
            print(f"    write {bit}   M {m}   Y {' '.join(map(str, y))}   Z {' '.join(map(str, z))}   {'ok' if ok else 'WRONG'}")
    return right


def hold(noise, trials=200, ms=5000):
    """share of trials in which a written 1 is still 1, and a written 0 is still 0, after ms with no input."""
    torch.manual_seed(0)
    one = run({"SET": [(0, 40)]}, ms + 40, noise, trials)
    zero = run({"SET": [(0, 40)], "CLEAR": [(100, 140)]}, ms + 140, noise, trials)
    return float(is_on(one, "M", ms, ms + 40).float().mean()), float(1 - is_on(zero, "M", ms + 100, ms + 140).float().mean())


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("Part A - 20 writes in a row; Y and Z tried on A,B = 00 01 10 11 after each")
    R = {"A": writes(show=True)}
    print(f"  {R['A']} of 20 writes fully right")
    h1, h0 = hold(0.0, trials=1)
    R["B"] = {"one_held_5s": h1, "zero_held_5s": h0}
    print(f"Part B - written 1 once, still 1 after 5 s: {'yes' if h1 else 'NO'}.  Written 0, still 0 after 5 s: {'yes' if h0 else 'NO'}.")
    print("Part C - the shortest write that works")
    R["C"] = {}
    for k in (1, 2, 3, 4, 6, 8, 12):
        out = run({"SET": [(0, k)], "CLEAR": [(350, 350 + k)]}, 700)
        s, c = int(is_on(out, "M", 250, 350)), 1 - int(is_on(out, "M", 600, 700))
        R["C"][k] = {"set": s, "cleared": c}
        print(f"  {k:2d} ms: write 1 {'works' if s else 'fails'},  write 0 {('works' if c else 'fails') if s else '(nothing stored)'}")
    print("Part D - noise on every neuron")
    R["D"] = {}
    for s in NOISE:
        h1, h0 = hold(s)
        R["D"][s] = {"writes_right_of_20": writes(s), "one_still_1_after_5s": h1, "zero_still_0_after_5s": h0}
        print(f"  noise {s:4.2f}: {R['D'][s]['writes_right_of_20']:2d} of 20 writes right;  a 1 lasts 5 s in {100 * h1:5.1f}% of 200 trials,  a 0 in {100 * h0:5.1f}%")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
