"""
SPIKING FREQUENCY DEMO 3 - THE LOGIC CIRCUITS, ON SPIKING NEURONS

labs/neuron/circuits.py builds gates, adders, a multiplexer, a comparator, a latch, a clock and a
counter from static step neurons with fixed -1 / 0 / +1 weights. Here the SAME library and its SAME exhaustive checks
run on a board where every neuron is the active bio membrane and every wire carries a spike train:

    a wire is 1    it carries spikes (an input held at 1 fires at ONE_HZ)
    a wire is 0    it is silent
    synapse        each spike moves the synapse a fraction K of the way to full, then it fades over TAU_S ms. A fast
                   train and a slower train both fill it, so "1" has one size whatever frequency the sender fires at.
    a neuron       current = U * (sum of w * synapse) + bias; the static threshold becomes the bias
    one tick       every neuron listens to the trains its inputs fired during the previous tick (the project's
                   single-cycle standard) and fires its own train. A tick has two halves of TICK ms:
                   SETTLE  the synapses fill from the trains while the neurons are held at rest
                   LISTEN  the neurons are released and fire
                   Without the settle half, XOR's output neuron fires a wrong spike in the few ms before its
                   inhibition arrives (a race hazard, as in electronics), and the full adder gets 2 of 8 sums wrong.

    python3 "labs/bio-perceptron/ep03_spiking_circuits/spiking_circuits.py"      # CPU, a few minutes
"""
import json
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import circuits as CI  # noqa: E402
from bio_neuron import SPIKE_MV, BioNeuron  # noqa: E402

DT = 0.1          # ms per step
TICK = 40.0       # ms per half tick (settle, then listen)
ONE_HZ = 200.0    # an input held at 1
TAU_S, K = 20.0, 0.8
U = 20.0          # current of one full synapse
FULL = 0.8        # about how full a synapse sits while its wire is 1
CELL = BioNeuron()
ONSET = CELL.onset_current()[0]          # the input current at which the membrane starts firing (4.51)
REST = CELL.rest()
F64 = torch.float64
STEPS = int(TICK / DT)
FADE = torch.exp(torch.tensor(-DT / TAU_S, dtype=F64))
HELD = torch.zeros(STEPS, dtype=F64)
HELD[torch.arange(0, STEPS, int(1000 / ONE_HZ / DT))] = 1          # the train of an input held at 1
SILENT = torch.zeros(STEPS, dtype=F64)


class SpikeBoard(CI.Circuit):
    """circuits.Circuit with the same wiring and the same tick() answer, but every neuron spikes."""
    ticks = 0
    settle = True          # False skips the settle half of every tick (the Aether Lab lesson's switch; the checks use True)

    def tick(self, inputs):
        if not hasattr(self, "W"):
            self.wires = sorted(set(inputs) | set(self.neurons))
            missing = {s for ws, _ in self.neurons.values() for s in ws} - set(self.wires)
            assert not missing, f"unknown wires: {sorted(missing)}"
            self.W = torch.tensor([[ws.get(s, 0) for s in self.wires] for ws, _ in self.neurons.values()], dtype=F64)
            # static rule: fire if sum - threshold > 0. Here: the current passes ONSET when the sum passes the threshold.
            self.bias = torch.tensor([ONSET - U * FULL * th for _, th in self.neurons.values()], dtype=F64)
            self.trains = {n: SILENT for n in self.neurons}
        x = torch.stack([(HELD if inputs[s] else SILENT) if s in inputs else self.trains[s] for s in self.wires], 1)
        N = len(self.neurons)
        V, n = torch.full((N,), REST[0], dtype=F64), torch.full((N,), REST[1], dtype=F64)
        s, out = torch.zeros(len(self.wires), dtype=F64), torch.zeros(STEPS, N, dtype=F64)
        for t in range(STEPS if self.settle else 0):         # settle: the synapses fill while the neurons are held at rest
            s = s * FADE
            s = s + K * (1 - s) * x[t]
        for t in range(STEPS):                               # listen: the same trains again, the neurons released
            s = s * FADE
            s = s + K * (1 - s) * x[t]
            V2, n = CELL.step(V, n, U * (self.W @ s) + self.bias, DT, "exp2")
            out[t] = (V2 >= SPIKE_MV) & (V < SPIKE_MV)
            V = V2
        self.trains = dict(zip(self.neurons, out.T))
        self.state = {name: int(tr.any()) for name, tr in self.trains.items()}
        SpikeBoard.ticks += 1
        return self.state


def levels():
    """what a spiking 1 looks like: one neuron, k of its 3 inputs held at 1, threshold 0.5."""
    print("A neuron with 3 inputs (+1 +1 +1, threshold 0.5): its output frequency by how many inputs are 1")
    R = {}
    for k in range(4):
        b = SpikeBoard()
        b.neuron("y", {"a": 1, "b": 1, "c": 1}, 0.5)
        b.tick({"a": k > 0, "b": k > 1, "c": k > 2})
        tr = b.trains["y"]
        first = float(torch.nonzero(tr)[0]) * DT if tr.any() else None
        R[k] = {"hz": float(tr.sum() / TICK * 1000), "first_spike_ms": first}
        print(f"  {k} on: {R[k]['hz']:3.0f} Hz" + (f", first spike after {first:.1f} ms" if first else ", silent"))
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"levels": levels()}
    print("circuits.py's own checks, every neuron spiking:")
    CI.Circuit = SpikeBoard
    t0 = time.time()
    R["passed"] = CI.check()
    R["ticks"], R["tick_ms"], R["minutes"] = SpikeBoard.ticks, TICK, (time.time() - t0) / 60
    print(f"  {len(R['passed'])} of 13 circuit checks passed, {SpikeBoard.ticks:,} ticks of 2 x {TICK:.0f} ms simulated ({R['minutes']:.1f} min)")
    assert len(R["passed"]) == 13
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
