"""
UNIVERSAL PERCEPTRON MODULE DEMO 3 - A SEQUENCE STEERED BY ANOTHER NETWORK (LATCHES + CAPACITOR TIMERS)

The counterpart of bio demo 5, same test: a ring A B C D passes one "on" around; two command lines, FWD and REV,
steer it. 12 standard universal-perceptron neurons ("steady band"), weights -1 / 0 / +1, one tick = 1 ms:

    stage (A-D)       a latch: +1 from itself, +1 from the timer that hands it the turn (either direction),
                      -1 from its own two timers (it switches off when it has handed on)
    forward timer     one per stage: +1 from its stage, +1 from FWD, a SLOW leak (30 ms). It is the PLC on-delay timer:
                      its charge climbs while its stage is on and FWD is active, and it fires when it crosses the
                      threshold. FWD is a pulse train; the more often it pulses, the faster the charge climbs.
    reverse timer     the same, listening to REV and handing the turn the other way.

    FWD pulses        A -> B -> C -> D          REV pulses     D -> C -> B -> A
    how OFTEN         how fast                  neither        the ring keeps its place

Part A  the command changes six times.
Part B  the speed dial: FWD at one pulse rate for 1.5 s.
Part C  noise on every neuron: how many of the dial's speeds still step in order.

    python3 "labs/perceptron/ep03_sequence_ring/sequence_ring.py"      # CPU, ~1 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from board import Board  # noqa: E402

NAMES = "ABCD"
NOISE = (0.0, 0.11, 0.22, 0.44, 0.89)
DIAL = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.80)       # share of ticks on which FWD pulses
PLAN = [(600, 0.6, 0, "forward"), (800, 0.35, 0, "forward, slow"), (300, 0, 0, "hold"), (600, 0, 0.6, "reverse"),
        (800, 0, 0.35, "reverse, slow"), (500, 0.7, 0, "forward, fast")]


def build():
    n = {}
    for i, s in enumerate(NAMES):
        nxt, prv = NAMES[(i + 1) % 4], NAMES[(i - 1) % 4]
        n[s] = dict(w={s: 1, f"{prv}>": 1, f"<{nxt}": 1, f"{s}>": -1, f"<{s}": -1, **({"START": 1} if i == 0 else {})}, bias=0.55, tau=8.0)
        n[f"{s}>"] = dict(w={s: 1, "FWD": 1}, bias=-0.75, tau=30.0)          # forward timer of stage s
        n[f"<{s}"] = dict(w={s: 1, "REV": 1}, bias=-0.75, tau=30.0)          # reverse timer of stage s
    return Board(["START", "FWD", "REV"], n, s_rec=1.35)


def run(fwd, rev, noise=0.0):
    """fwd, rev (T, B): pulse rate per tick -> which stages are on (T, B, 4)."""
    T, B = fwd.shape
    b = build().start(B)
    acc_f, acc_r = torch.zeros(B, dtype=torch.float64), torch.zeros(B, dtype=torch.float64)
    on = torch.zeros(T, B, 4, dtype=torch.bool)
    for t in range(T):
        acc_f, acc_r = acc_f + fwd[t], acc_r + rev[t]
        pf, pr = (acc_f >= 1).double(), (acc_r >= 1).double()                 # a pulse each time the rate adds up to 1
        acc_f, acc_r = acc_f - pf, acc_r - pr
        z = b.tick({"START": 1.0 if t < 20 else 0.0, "FWD": pf, "REV": pr}, noise)
        on[t] = torch.stack([z[s] > 0 for s in NAMES], 1)
    return on


def visits(on, a, b):
    """on (T, 4) -> order visited from a to b ms, mean ms per step, share of the time two stages are on, share with none."""
    seq, at = [], []
    for t in range(a, b, 5):
        c = on[t:t + 5].sum(0)
        if c.sum() > 0 and (not seq or seq[-1] != int(c.argmax())):
            seq.append(int(c.argmax()))
            at.append(t)
    gaps = [y - x for x, y in zip(at, at[1:])]
    k = on[a:b].sum(1)
    return "".join(NAMES[i] for i in seq), (sum(gaps) / len(gaps) if gaps else None), float((k > 1).double().mean()), float((k == 0).double().mean())


def part_a():
    fwd = torch.cat([torch.full((ms, 1), f, dtype=torch.float64) for ms, f, r, _ in PLAN])
    rev = torch.cat([torch.full((ms, 1), r, dtype=torch.float64) for ms, f, r, _ in PLAN])
    on = run(fwd, rev)[:, 0]
    print("Part A - the command changes six times; 20 ms per character, | = the stage is on")
    for i, s in enumerate(NAMES):
        print(f"  {s}    " + "".join("|" if on[t:t + 20, i].any() else "." for t in range(0, len(on), 20)))
    R, t = {}, 0
    for ms, f, r, label in PLAN:
        order, step, _, _ = visits(on, t, t + ms)
        R[label] = {"pulse_rate": f or r, "order": order, "ms_per_step": step}
        print(f"  {label:14s} pulses on {100 * (f or r):3.0f}% of ticks   order {order:18s}"
              + (f"   {step:.0f} ms per step" if len(order) > 2 else "   it holds its place"))
        t += ms
    return R


def dial(noise=0.0, ms=1500):
    torch.manual_seed(0)
    fwd = torch.tensor(DIAL, dtype=torch.float64).expand(ms, -1).clone()
    on = run(fwd, torch.zeros_like(fwd), noise)
    R = []
    for b, rate in enumerate(DIAL):
        order, step, two, none = visits(on[:, b], 0, ms)
        R.append({"pulse_rate": rate, "in_order": order in "ABCD" * 60 and len(order) > 2, "steps": len(order) - 1, "ms_per_step": step,
                  "two_on": two, "none_on": none})
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": part_a()}
    print("Part B - the speed dial: FWD at one pulse rate for 1.5 s")
    R["B"] = dial()
    for r in R["B"]:
        print(f"  pulses on {100 * r['pulse_rate']:3.0f}% of ticks   " + (f"{r['ms_per_step']:4.0f} ms per step, in order" if r["in_order"] else
              f"BREAKS: {r['steps']} steps, two stages on {100 * r['two_on']:.0f}% of the time, none on {100 * r['none_on']:.0f}%"))
    print("Part C - noise on every neuron: dial speeds that still step in order, of 10")
    R["C"] = {}
    for s in NOISE:
        d = dial(s)
        R["C"][s] = {"in_order": sum(r["in_order"] for r in d), "rows": d}
        print(f"  noise {s:4.2f}: {R['C'][s]['in_order']:2d} of 10   " + " ".join("ok" if r["in_order"] else "x " for r in d))
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
