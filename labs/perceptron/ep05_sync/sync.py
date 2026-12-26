"""
UNIVERSAL PERCEPTRON MODULE DEMO 5 - A THIRD NETWORK PULLS TWO OTHERS INTO STEP

The counterpart of bio demo 8, same test. Every neuron is a standard universal-perceptron neuron in its "spike"
setting (leaky charge; a spike when it passes the threshold, then the charge drops by the threshold: JR-LIF), driven
by a steady input, so it fires at a regular rate. One tick = 0.25 ms.

    network A   4 neurons near 148 Hz          network B   4 neurons near 175 Hz          (not connected to each other)
    third network, on from 400 ms, wired to all 8 with one weight:
        pacemaker +1, between the two rates  ·  pacemaker +1, faster than both  ·  pacemaker -1, slower than both
        hub: no drive of its own; +1 from all 8, +1 back to all 8
    strength    the scale of that wiring (the charge one spike adds, as a share of the threshold, is strength / 40)

Measured 600-1,400 ms: the frequency of A and B, and "together" = the share of A's spikes with a B spike within 0.5 ms.
Part C  noise, for the pacemaker that locks.
Part B  the same test with the universal neuron's knob reset="empty" (added 2026-11-21 because of this demo): a spike
        empties the charge. The default rule only lowers it by the threshold, so the neuron keeps its own timing
        through a spike and cannot be pulled into step.

    python3 "labs/perceptron/ep05_sync/sync.py"      # CPU, ~2 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board import Board  # noqa: E402

TICK, TAU = 0.25, 40.0
DRIVE = [2.05, 2.07, 2.09, 2.105, 2.30, 2.325, 2.35, 2.37]           # A (4), B (4): steady input, in thresholds
KINDS = {"pacemaker +1, between": (2.18, 1), "pacemaker +1, faster than both": (2.61, 1), "pacemaker -1, slower than both": (1.955, -1), "hub": (0.0, 1)}
STRENGTH = (0.0, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
NOISE = (0.0, 0.11, 0.22, 0.44, 0.89)
ON, T0, T1 = int(400 / TICK), int(600 / TICK), int(1400 / TICK)


def board(kind, strength, reset="subtract"):
    """-> the wired board: networks A and B (n0-n3, n4-n7), each neuron with its own steady input, and the third network."""
    w = KINDS[kind][1]
    n = {f"n{i}": dict(w={f"d{i}": 1, "third": w}, tau=TAU) for i in range(8)}
    n["third"] = dict(w={"d8": 1, **({f"n{i}": 1 for i in range(8)} if kind == "hub" else {})}, tau=TAU)
    return Board([f"d{i}" for i in range(9)], n, out="spike", s_in=1.0, s_rec=max(strength, 1e-9), reset=reset)


def run(kind, strength, noise=0.0, reset="subtract"):
    own = KINDS[kind][0]
    b = board(kind, strength, reset).start(1)
    out = torch.zeros(T1, 9, dtype=torch.bool)
    for t in range(T1):
        x = {f"d{i}": d for i, d in enumerate(DRIVE)}
        x["d8"] = own if t >= ON else 0.0
        z = b.tick(x, noise * (1 / TICK) ** 0.5)                               # the noise level is per ms
        if t < ON:                                                             # before 400 ms the third network is cut off
            b.st = (*b.st[:4], b.st[4] * torch.tensor([1.0] * 8 + [0.0], dtype=torch.float64))
        out[t] = torch.stack([z[k][0] > 0 for k in b.names])
    return out[T0:]


def together(a, b, k=int(0.5 / TICK)):
    near = torch.nn.functional.max_pool1d(b.float()[None, None], 2 * k + 1, 1, k)[0, 0] > 0
    return float((a & near).sum() / a.sum().clamp(min=1)), float(near.float().mean())


def measure(out):
    hz = out.sum(0).double() / ((T1 - T0) * TICK / 1000)
    pairs = [together(out[:, a], out[:, 4 + b]) for a in range(4) for b in range(4)]
    return {"A_hz": hz[:4].tolist(), "B_hz": hz[4:8].tolist(), "third_hz": float(hz[8]),
            "together": sum(p[0] for p in pairs) / 16, "chance": sum(p[1] for p in pairs) / 16}


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": {}, "B": {}}
    for kind in KINDS:
        print(kind)
        R["A"][kind] = []
        for s in STRENGTH:
            m = measure(run(kind, s))
            R["A"][kind].append({"strength": s, **m})
            print(f"  strength {s:4.0f}   A {min(m['A_hz']):3.0f}-{max(m['A_hz']):3.0f} Hz   B {min(m['B_hz']):3.0f}-{max(m['B_hz']):3.0f} Hz   "
                  f"third {m['third_hz']:3.0f} Hz   together {100 * m['together']:3.0f}%  (chance {100 * m['chance']:2.0f}%)")
    print("RESULT: with the default reset nothing locks. A pulse only adds charge, so the networks run faster, not in step.")
    print('Part B - the same test with the neuron knob reset="empty": a spike EMPTIES the charge instead of lowering it by the threshold')
    R["B"] = {}
    for kind in KINDS:
        print("  " + kind)
        R["B"][kind] = []
        for st in STRENGTH:
            m = measure(run(kind, st, reset="empty"))
            R["B"][kind].append({"strength": st, **m})
            print(f"    strength {st:4.0f}   A {min(m['A_hz']):3.0f}-{max(m['A_hz']):3.0f} Hz   B {min(m['B_hz']):3.0f}-{max(m['B_hz']):3.0f} Hz   "
                  f"third {m['third_hz']:3.0f} Hz   together {100 * m['together']:3.0f}%  (chance {100 * m['chance']:2.0f}%)")
    kind = "pacemaker +1, faster than both"
    print(f"Part C - noise on every neuron: {kind}, reset empty, strength 16")
    R["C"] = {}
    for sg in NOISE:
        torch.manual_seed(0)
        m = measure(run(kind, 16.0, sg, reset="empty"))
        R["C"][sg] = m
        print(f"  noise {sg:4.2f}: A {min(m['A_hz']):3.0f}-{max(m['A_hz']):3.0f} Hz   B {min(m['B_hz']):3.0f}-{max(m['B_hz']):3.0f} Hz   "
              f"together {100 * m['together']:5.1f}%  (chance {100 * m['chance']:2.0f}%)")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
