"""
SPIKING FREQUENCY DEMO 7 - THE TWO-STATE NEURON: MEMORY AND A TOGGLE IN ONE CELL

With fast potassium (tau_n 0.152 ms) the bio membrane has a band of input current where BOTH resting and firing are
stable. Which one it is in depends on its past, not on its input: one neuron, no wiring to itself, holds a bit.
(Demo 3's latch needed a neuron wired to itself; a static neuron has no state at all.)

Part A  the band: the memory test (rest, + pulse, - pulse) at every holding current.
Part B  memory: the input is held in the middle of the band. A short + pulse switches firing on, a short - pulse
        switches it off, and each state lasts with no further input.
Part C  toggle: the SAME + pulse that starts the neuron from rest stops it when it arrives at the right moment of
        its firing cycle. What a pulse does depends on when it lands.

    python3 "labs/bio-perceptron/ep07_two_state_neuron/two_state.py"      # CPU, ~4 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
from bio_neuron import BioNeuron  # noqa: E402

F64, DT = torch.float64, 0.005      # ms. The band's lower edge moves with the step: -, 4.0 and 1.0 at 0.05, 0.01 and 0.005; 1.0 again at 0.0025
CELL = BioNeuron(tau_n=0.152)


def spikes(up, a, b):
    return up[int(a / DT):int(b / DT)].sum(0)


def memory(hold, amp=20.0):
    """+ pulse (2 ms) at 200 ms, - pulse at 700 ms -> spikes in [0, 200), [200, 700), [710, 1200) for each hold (B,)."""
    hold = torch.as_tensor(hold, dtype=F64).flatten()
    I = hold.expand(int(1200 / DT), -1).clone()
    I[int(200 / DT):int(202 / DT)] += amp
    I[int(700 / DT):int(702 / DT)] -= amp
    up = CELL.run(I, DT, "exp2", *CELL.rest(float(hold.min())))[1]
    return spikes(up, 0, 200), spikes(up, 200, 700), spikes(up, 710, 1200)


def part_a():
    hold = torch.arange(-1.0, 6.01, 0.25, dtype=F64)
    before, on, off = memory(hold)
    works = (before == 0) & (on > 50) & (off == 0)
    kind = ["memory" if w else "always firing" if b > 0 else "always silent" for w, b in zip(works, before)]
    print("Part A - rest, + pulse, - pulse at each holding current (* = it remembers, - = always silent, F = always firing)")
    print("  " + "  ".join(f"{h:.2f}{'*' if k == 'memory' else 'F' if k == 'always firing' else '-'}" for h, k in zip(hold, kind)))
    ok = hold[works]
    print(f"  both states are stable from {float(ok.min()):.2f} to {float(ok.max()):.2f}.")
    assert works.any() and not works[0] and not works[-1]
    return {"hold": hold.tolist(), "kind": kind, "band": [float(ok.min()), float(ok.max())]}


def part_b(hold):
    before, on, off = (int(v) for v in memory([hold]))
    print(f"Part B - input held at {hold:.2f}. Before any pulse: {before} spikes in 200 ms.  After a 2 ms + pulse: {on} spikes in "
          f"500 ms ({2 * on} Hz, it does not stop).  After a 2 ms - pulse: {off} spikes in 490 ms.")
    assert before == 0 and on > 50 and off == 0
    return {"hold": hold, "spikes_before": before, "spikes_after_set_500ms": on, "spikes_after_reset": off}


def part_c(hold):
    print("Part C - the neuron is firing; one more + pulse (0.5 ms) arrives, 0.1 ms later in each column. S = it stopped.")
    n = 60
    R = {}
    for amp in (20.0, 40.0, 80.0):
        I = torch.full((int(400 / DT), n), hold, dtype=F64)
        I[int(100 / DT):int(102 / DT)] += 20                                      # switch on
        for b in range(n):
            t0 = int((200 + b * 0.1) / DT)
            I[t0:t0 + int(0.5 / DT), b] += amp
        up = CELL.run(I, DT, "exp2", *CELL.rest(hold))[1]
        stop = spikes(up, 220, 400) == 0
        R[amp] = stop.tolist()
        print(f"  + pulse {amp:3.0f}:  {''.join('S' if s else '.' for s in stop)}   stops at {100 * float(stop.double().mean()):.0f}% of arrival times")
    I = torch.full((int(300 / DT), 1), hold, dtype=F64)
    I[int(100 / DT):int(100.5 / DT)] += 40
    started = int(spikes(CELL.run(I, DT, "exp2", *CELL.rest(hold))[1], 100, 300)) > 50
    print(f"  the same + pulse 40 on the resting neuron: {'starts it' if started else 'does not start it'}.")
    return {"stops": R, "pulse_40_starts_from_rest": started}


if __name__ == "__main__":
    torch.set_num_threads(1)
    A = part_a()
    hold = sum(A["band"]) / 2
    R = {"A": A, "B": part_b(hold), "C": part_c(hold)}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
