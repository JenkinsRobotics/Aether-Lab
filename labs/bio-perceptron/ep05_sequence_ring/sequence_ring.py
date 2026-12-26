"""
SPIKING FREQUENCY DEMO 5 - A SEQUENCE STEERED BY ANOTHER NETWORK

A ring of four neurons A B C D passes one burst of firing around: A, B, C, D, A, ... A second network of two neurons,
FWD and REV, steers it with nothing but its own firing:

    FWD fires            the burst moves A -> B -> C -> D
    REV fires            it moves D -> C -> B -> A
    how FAST it fires    how fast the burst moves
    neither fires        the burst stays where it is (the ring remembers its place)

Everything runs in continuous time: no clock, no ticks. All weights are -1 / 0 / +1.
    stage (A-D)   +1 from itself (keeps firing), -1 from the three other stages (strong arm: one burst at a time),
                  +1 from the gate behind it on a SLOW arm: that arm fills over tens of ms and the stage switches on
                  when it is full enough. The slower the gate fires, the longer the fill, the slower the sequence.
    gate          one per stage and direction: +1 from its stage, +1 from FWD (or REV); fires only when both do, and
                  faster when the controller fires faster. It feeds the next stage in its direction.
    controller    two bio neurons driven by a current; their frequency is the command.

    python3 "labs/bio-perceptron/ep05_sequence_ring/sequence_ring.py"      # CPU, ~20 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
from bio_neuron import SPIKE_MV, BioNeuron  # noqa: E402

F64 = torch.float64
DT = 0.1
CELL = BioNeuron()
ONSET, REST = CELL.onset_current()[0], CELL.rest()
TAU_FAST, K_FAST = 20.0, 0.8        # fast arm: one spike nearly fills it
TAU_SLOW, K_SLOW = 40.0, 0.05       # slow arm: fills a little per spike, so its level follows the sender's frequency
U, U_INH, U_SLOW, U_GATE = 20.0, 60.0, 330.0, 40.0     # one scale per arm: fast, neighbour inhibition, slow, controller
NAMES = "ABCD"
# the command: (ms, FWD current, REV current). Current 5 -> ~60 Hz, 23 -> ~190 Hz, 35 -> ~225 Hz.
PLAN = [(600, 23, 0, "forward"), (800, 5, 0, "forward, slow"), (300, 0, 0, "hold"), (600, 0, 23, "reverse"),
        (800, 0, 5, "reverse, slow"), (500, 35, 0, "forward, fast")]
DIAL = (4.6, 5.0, 5.5, 6.3, 8, 11, 15, 23, 35, 50, 65, 90)      # Part B: the FWD currents of the speed dial


def build():
    """wires: 0 START, 1 FWD, 2 REV, then neurons: 4 stages, 4 forward gates, 4 reverse gates."""
    N, M = 12, 15
    fast, inh, slow = torch.zeros(N, M, dtype=F64), torch.zeros(N, M, dtype=F64), torch.zeros(N, M, dtype=F64)
    st, fw, rv = (lambda i: 3 + i % 4), (lambda i: 7 + i % 4), (lambda i: 11 + i % 4)          # wire numbers
    for i in range(4):
        fast[i, st(i)] = 1                                   # stage keeps itself firing
        inh[i, st(i + 1)] = inh[i, st(i + 2)] = inh[i, st(i + 3)] = -1      # one burst at a time
        slow[i, fw(i - 1)] = slow[i, rv(i + 1)] = 1          # handed the burst by the gate behind it (either direction)
        fast[4 + i, st(i)] = fast[8 + i, st(i)] = 1          # gates listen to their stage ...
        slow[4 + i, 1] = slow[8 + i, 2] = 1                  # ... and to their controller
    fast[0, 0] = 1                                           # START switches A on
    bias = torch.cat([torch.full((4,), ONSET - U * 0.8 * 0.5), torch.full((8,), ONSET - U * 0.8 - 1.0)]).double()
    slow_scale = torch.cat([torch.full((4,), U_SLOW), torch.full((8,), U_GATE)]).double()
    return fast, inh, slow, bias, slow_scale


def controller(plan=PLAN):
    """two bio neurons, FWD and REV, driven by the plan's currents -> spikes (T, 2), plus the START pulse train."""
    I = torch.cat([torch.tensor([[f, r]], dtype=F64).expand(int(ms / DT), 2) for ms, f, r, _ in plan])
    out = CELL.run(I, DT, "exp2")[1].to(F64)
    start = torch.zeros(len(I), 1, dtype=F64)
    start[torch.arange(0, int(30 / DT), int(5 / DT))] = 1    # 6 spikes in the first 30 ms
    return torch.cat([start, out], 1)


def run(ext):
    fast, inh, slow, bias, slow_scale = build()
    T, N = len(ext), 12
    V, n = torch.full((N,), REST[0], dtype=F64), torch.full((N,), REST[1], dtype=F64)
    sf, sl, z = torch.zeros(15, dtype=F64), torch.zeros(15, dtype=F64), torch.zeros(N, dtype=F64)
    ff, fl = torch.exp(torch.tensor(-DT / TAU_FAST, dtype=F64)), torch.exp(torch.tensor(-DT / TAU_SLOW, dtype=F64))
    out = torch.zeros(T, N, dtype=F64)
    for t in range(T):
        x = torch.cat([ext[t], z])
        sf, sl = sf * ff, sl * fl
        sf, sl = sf + K_FAST * (1 - sf) * x, sl + K_SLOW * (1 - sl) * x
        V2, n = CELL.step(V, n, U * (fast @ sf) + U_INH * (inh @ sf) + slow_scale * (slow @ sl) + bias, DT, "exp2")
        z = ((V2 >= SPIKE_MV) & (V < SPIKE_MV)).to(F64)
        out[t], V = z, V2
    return out


def raster(sp, ms_per_char=20):
    k = int(ms_per_char / DT)
    return "".join("|" if sp[i:i + k].any() else "." for i in range(0, len(sp), k))


def visits(out, a, b):
    """which stage holds the burst, every 5 ms from a to b ms -> (order visited, mean ms per step, share of the time
    two stages fire at once)."""
    k = int(5 / DT)
    counts = torch.stack([out[i:i + k, :4].sum(0) for i in range(int(a / DT), int(b / DT), k)])
    seq, at = [], []
    for j, c in enumerate(counts):
        if c.sum() > 0 and (not seq or seq[-1] != int(c.argmax())):
            seq.append(int(c.argmax()))
            at.append(j * 5)
    gaps = [y - x for x, y in zip(at, at[1:])]
    return "".join(NAMES[i] for i in seq), (sum(gaps) / len(gaps) if gaps else None), float(((counts > 0).sum(1) > 1).double().mean())


def part_a():
    ext = controller()
    out = run(ext)
    print("Part A - the command changes six times; 20 ms per character, | = the neuron fired")
    edges, t = [], 0
    for ms, _, _, label in PLAN:
        edges.append((t, t + ms, label))
        t += ms
    print(f"  {'':5s}" + "".join(f"{label:{int((b - a) / 20)}s}" for a, b, label in edges))
    for name, tr in (("FWD", ext[:, 1]), ("REV", ext[:, 2]), *((NAMES[i], out[:, i]) for i in range(4))):
        print(f"  {name:5s}{raster(tr)}")
    R = {}
    for a, b, label in edges:
        order, ms, _ = visits(out, a, b)
        R[label] = {"order": order, "controller_hz": float(ext[int(a / DT):int(b / DT), 1:].sum() / (b - a) * 1000), "ms_per_step": ms}
        print(f"  {label:14s} controller {R[label]['controller_hz']:3.0f} Hz   order {order:20s}"
              + (f"   {ms:.0f} ms per step" if len(order) > 2 else "   it holds its place"))
    fwd, rev = "ABCD" * 9, "DCBA" * 9
    # after a change of direction the step already in progress finishes first, so the first 2 visits are not checked
    assert all(R[k]["order"][2:] in fwd for k in R if k.startswith("forward")) and all(R[k]["order"][2:] in rev for k in R if k.startswith("reverse")), R
    assert len(R["hold"]["order"]) <= 2 and visits(out, edges[2][0] + 100, edges[2][1])[1] is None            # holds after the step in progress
    assert R["forward, slow"]["ms_per_step"] > R["forward"]["ms_per_step"] > R["forward, fast"]["ms_per_step"], R
    return R


def part_b():
    print("Part B - the speed dial: FWD held at one frequency for 800 ms")
    R = []
    for cur in DIAL:
        ext = controller([(800, cur, 0, "")])
        order, ms, two = visits(run(ext), 0, 800)
        ok = order in "ABCD" * 60
        R.append({"controller_hz": float(ext[:, 1].sum() / 0.8), "in_order": ok, "steps": len(order) - 1, "ms_per_step": ms, "two_at_once": two})
        print(f"  FWD {R[-1]['controller_hz']:3.0f} Hz   " + (f"{ms:3.0f} ms per step, in order" if ok and ms else
              "no step" if ok else f"BREAKS: two stages fire at once {100 * two:.0f}% of the time"))
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": part_a(), "B": part_b()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
