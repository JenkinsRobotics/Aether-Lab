"""
UNIVERSAL PERCEPTRON MODULE DEMO 4 - THE SELECTOR: ONE WIRE, THREE DESTINATIONS

The counterpart of bio demo 2 Part D, same test: 3 inputs; one counting neuron puts "how many are on" on ONE wire;
exactly one of three destinations must switch on per count. In the bio demo the wire carried a spike frequency and
resonator neurons read it. Here the wire carries a level, and threshold neurons read it. 7 standard
universal-perceptron neurons, weights -1 / 0 / +1, one tick = 1 ms:

    count        1 neuron, "graded" (leaky charge, decimal out): +1 from each of the 3 inputs
    at least k   3 neurons, "steady band": +1 from the count wire, thresholds between the levels (k = 1, 2, 3)
    exactly k    3 neurons, "steady band": +1 from "at least k", -1 from "at least k + 1"      the destinations

All 8 input patterns x 50 trials, each held 100 ms; a destination counts as chosen if it is on for most of the last
60 ms. Right = exactly the destination of the count is on (none for count 0).

    python3 "labs/perceptron/ep04_selector/selector.py"      # CPU, ~20 s
"""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board import Board  # noqa: E402

NOISE = (0.0, 0.11, 0.22, 0.44, 0.89)
STEP = 1.5 * 1.5                     # the count wire's level per active input, as the readers see it (two scales of 1.5)


def boards(B=1):
    """-> the counting board (3 inputs -> the wire) and the reading board (the wire -> 3 destinations)."""
    count = Board(["a", "b", "c"], {"count": dict(w={"a": 1, "b": 1, "c": 1}, thr=0.0)}, out="graded").start(B)
    n = {f">={k}": dict(w={"wire": 1}, thr=STEP * (k - 0.5)) for k in (1, 2, 3)}
    n.update({f"={k}": dict(w={f">={k}": 1, **({f">={k + 1}": -1} if k < 3 else {})}, thr=0.675) for k in (1, 2, 3)})
    return count, Board(["wire"], n, s_rec=1.35).start(B)


def run(noise, trials=50):
    torch.manual_seed(0)
    x = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=torch.float64).repeat(trials, 1)       # (8 * trials, 3)
    B = len(x)
    count, read = boards(B)
    on = torch.zeros(3, B)
    for t in range(100):
        wire = count.tick({k: x[:, i] for i, k in enumerate("abc")}, noise)["count"]
        z = read.tick({"wire": wire}, noise)
        if t >= 40:
            on += torch.stack([(z[f"={k}"] > 0).float() for k in (1, 2, 3)])
    chosen = on > 30                                                           # on for most of the last 60 ms
    k = x.sum(1).long()
    want = torch.stack([k == 1, k == 2, k == 3])
    right = (chosen == want).all(0)
    return {"all": float(right.double().mean()), **{f"count {c}": float(right[k == c].double().mean()) for c in range(4)}}


if __name__ == "__main__":
    torch.set_num_threads(1)
    print("noise on every neuron; right = exactly the right destination on, over 8 patterns x 50 trials")
    R = {}
    for s in NOISE:
        R[s] = run(s)
        print(f"  noise {s:4.2f}: {100 * R[s]['all']:5.1f}% right   (count 0: {100 * R[s]['count 0']:3.0f}%  1: {100 * R[s]['count 1']:3.0f}%  "
              f"2: {100 * R[s]['count 2']:3.0f}%  3: {100 * R[s]['count 3']:3.0f}%)")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
