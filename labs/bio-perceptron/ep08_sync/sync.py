"""
SPIKING FREQUENCY DEMO 8 - A THIRD NETWORK PULLS TWO OTHERS INTO STEP

Network A: 4 bio neurons firing near 150 Hz.  Network B: 4 bio neurons firing near 175 Hz. They are not connected, so
they drift past each other. A third network is switched on at 400 ms and connects to both with +1 synapses:

    pacemaker +1, 162 Hz   one neuron with its own beat, between A and B, that only SENDS to A and B
    pacemaker +1, 205 Hz   the same, faster than both networks
    pacemaker -1, 138 Hz   the same, slower than both, with -1 synapses
    hub                    one neuron with no beat of its own: it LISTENS to A and B (+1) and sends back (+1)

Measured from 600 to 1,400 ms, for a range of synapse strengths:
    frequency of A and of B        in step means the same frequency
    together                       share of A's spikes that have a spike from B within 0.5 ms
                                   (the value expected by chance is printed beside it)

    python3 "labs/bio-perceptron/ep08_sync/sync.py"      # CPU, ~1 min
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

F64, DT = torch.float64, 0.05
CELL = BioNeuron()
TAU_S = 1.0                                                   # ms: a short synapse, so the timing of a spike is kept
DRIVE = torch.tensor([11.4, 11.7, 12.0, 12.3, 16.5, 17.0, 17.5, 18.0], dtype=F64)      # A (4 neurons), B (4 neurons)
ON_MS, MS = 400.0, 1400.0
KINDS = {"pacemaker +1, 162 Hz": (14.0, 1), "pacemaker +1, 205 Hz": (25.0, 1), "pacemaker -1, 138 Hz": (10.0, -1), "hub": (0.0, 1)}   # (own current, weight)
STRENGTH = (0.0, 4.0, 8.0, 16.0, 24.0, 32.0, 48.0, 64.0)


def run(kind):
    """every synapse strength at once (rows). -> spikes (T, strengths, 9): 8 network neurons + the third network."""
    q = torch.tensor(STRENGTH, dtype=F64)[:, None]
    rest = CELL.rest()
    V, n = torch.full((len(STRENGTH), 9), rest[0], dtype=F64), torch.full((len(STRENGTH), 9), rest[1], dtype=F64)
    s, fade = torch.zeros(len(STRENGTH), 9, dtype=F64), torch.exp(torch.tensor(-DT / TAU_S, dtype=F64))
    out = torch.zeros(int(MS / DT), len(STRENGTH), 9, dtype=torch.bool)
    own, w = KINDS[kind]
    base = torch.cat([DRIVE, torch.tensor([own], dtype=F64)]).expand(len(STRENGTH), -1)
    for t in range(len(out)):
        on = float(t * DT >= ON_MS)
        I = base.clone()
        I[:, :8] += on * w * q * s[:, 8:9]                                        # the third network sends to A and B
        if kind == "hub":
            I[:, 8] += on * q[:, 0] * s[:, :8].sum(1) / 4                      # ... and the hub listens to them (+1 each)
        V2, n = CELL.step(V, n, I, DT, "exp2")
        z = (V2 >= SPIKE_MV) & (V < SPIKE_MV)
        s, V, out[t] = s * fade + z, V2, z
    return out


def together(a, b, win=0.5):
    """a, b (T,) spikes -> share of a's spikes with a b spike within win ms, and the share expected by chance."""
    k = int(win / DT)
    near = torch.nn.functional.max_pool1d(b.float()[None, None], 2 * k + 1, 1, k)[0, 0] > 0
    return float((a & near).sum() / a.sum().clamp(min=1)), float(near.float().mean())


def main():
    R = {}
    a0, a1 = int(600 / DT), int(MS / DT)
    for kind in KINDS:
        out = run(kind)[a0:a1]
        sec = (a1 - a0) * DT / 1000
        print(f"{kind}: third network on from {ON_MS:.0f} ms; measured 600-{MS:.0f} ms")
        R[kind] = []
        for i, q in enumerate(STRENGTH):
            hz = out[:, i].sum(0).double() / sec
            pairs = [together(out[:, i, a], out[:, i, 4 + b]) for a in range(4) for b in range(4)]
            tog, chance = sum(p[0] for p in pairs) / 16, sum(p[1] for p in pairs) / 16
            R[kind].append({"strength": q, "A_hz": hz[:4].tolist(), "B_hz": hz[4:8].tolist(), "third_hz": float(hz[8]), "together": tog, "chance": chance})
            print(f"  strength {q:4.0f}   A {hz[:4].min():3.0f}-{hz[:4].max():3.0f} Hz   B {hz[4:8].min():3.0f}-{hz[4:8].max():3.0f} Hz   "
                  f"third {hz[8]:3.0f} Hz   together {100 * tog:3.0f}%  (chance {100 * chance:2.0f}%)")
    off = R["hub"][0]
    assert max(off["A_hz"]) < min(off["B_hz"])                                  # unconnected: two different frequencies
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")


if __name__ == "__main__":
    torch.set_num_threads(1)
    main()
