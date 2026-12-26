"""
SPIKING FREQUENCY DEMO 4 - RESONANCE, AND A NEURON THAT WATCHES OTHER NEURONS

What a static neuron cannot see: it adds up how MUCH input it gets. A spiking neuron also feels WHEN the input arrives.

Part A  resonance: 3 pulses of the same size, only the gap between them changes. The resonator setting fires only
        when the gap matches its own ring. A static neuron gets the same sum every time.
Part B  the monitors: 8 bio neurons (the watched population) go through 5 states, 200 ms each. Three single neurons
        listen to all 8 with weight +1 and each reports one thing about the population, over time:
            amount     slow synapse: its output frequency follows HOW MUCH the population fires
            together   short synapse: fires only when the population fires IN STEP
            rhythm     resonator: fires only when the population's beat is in its band
        A static neuron reading the population's firing rates gets the same number for states 2 and 3.

    python3 "labs/bio-perceptron/ep04_resonance_monitors/resonance_monitor.py"      # CPU, ~30 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ep01_spiking_perceptron"))
import spiking_perceptron as S  # noqa: E402
from bio_neuron import BioNeuron  # noqa: E402

F64, DT = S.F64, S.DT
RES = BioNeuron(V_n=-45.0, E_L=-78.0)          # the resonator setting (rings every ~3 ms)
RES_REST = 10.0                                # its resting input (it starts firing by itself at 14.66)
SEG = 200.0                                    # ms per population state
STATES = ["quiet", "3 of 8 fire, out of step", "8 fire, out of step", "8 fire in step", "8 fire in step, faster"]
MONITORS = {"amount": dict(q=1.0, tau_s=10.0), "together": dict(q=4.0, tau_s=0.5),
            "rhythm": dict(q=4.0, tau_s=0.5, bias=RES_REST, cell=RES, rest_at=RES_REST)}


def part_a():
    print("Part A - 3 pulses, 0.5 ms each, same size; only the gap changes. Does the neuron fire?")
    gaps = torch.arange(1.0, 9.01, 0.25, dtype=F64)
    T, w = int(60 / DT), int(0.5 / DT)
    R = {"gap_ms": gaps.tolist()}
    for label, cell, rest in (("resonator", RES, RES_REST), ("demo 1 neuron (integrator)", S.CELL, 0.0)):
        best = None
        for amp in torch.arange(5, 400, 5).tolist():                        # the smallest pulse size that fires at any gap
            I = torch.full((T, len(gaps)), rest, dtype=F64)
            for b, g in enumerate(gaps):
                for k in range(3):
                    t0 = int((5 + k * float(g)) / DT)
                    I[t0:t0 + w, b] += amp
            f = cell.run(I, DT, "exp2", *cell.rest(rest))[1].any(0)
            if f.any():
                best = (amp, f)
                break
        amp, f = best
        R[label] = {"pulse": amp, "fires": f.tolist()}
        print(f"  {label:27s} pulse {amp:5.0f}   gap 1 ms {''.join('#' if x else '.' for x in f)} 9 ms"
              f"   fires at {float(gaps[f].min()):.2f}-{float(gaps[f].max()):.2f} ms")
    print("  static neuron: 3 pulses always sum to the same input, so it answers the same at every gap.")
    f = torch.tensor(R["resonator"]["fires"])
    assert f.any() and not f[0] and not f[-1]                               # a band: quiet for short gaps and for long gaps
    return R


def population():
    """8 bio neurons driven by steady currents -> spikes (T, 8). Out of step: staggered starts, slightly different
    currents. In step: one shared current switched on for all at once."""
    T = int(SEG / DT)
    I = torch.zeros(5 * T, 8, dtype=F64)
    gap = int(10 / DT)                                                       # 10 ms of rest before the next state
    for k in range(8):
        late, cur = int(k * 1.7 / DT), 17.0 * (1 + 0.02 * k)
        if k < 3:
            I[T + late:2 * T - gap, k] = cur
        I[2 * T + late:3 * T - gap, k] = cur
    I[3 * T:4 * T - gap] = 17.0
    I[4 * T:5 * T - gap] = 60.0
    return S.CELL.run(I, DT, "exp2")[1].to(F64)


def part_b():
    print("Part B - 8 watched neurons, 5 states of 200 ms; one line per neuron, 5 ms per character, | = spike")
    pop, T = population(), int(SEG / DT)
    print(f"  {'':10s}" + "".join(f"{i}: {s:36s}"[:40] for i, s in enumerate(STATES)))
    for k in range(8):
        print(f"  {'watched ' + str(k):10s}{S.raster(pop[:, k])}")
    R = {"states": STATES, "population_hz": [float(pop[i * T:(i + 1) * T].sum() / 8 / SEG * 1000) for i in range(5)]}
    for name, kw in MONITORS.items():
        out = S.perceptron(pop[:, None, :], [1] * 8, **kw)[2][:, 0]
        R[name] = [float(out[i * T:(i + 1) * T].sum() / SEG * 1000) for i in range(5)]
        print(f"  {name:10s}{S.raster(out)}")
    print("  mean frequency per state (Hz):        " + "   ".join(f"state {i}" for i in range(5)))
    for name in ("population_hz", *MONITORS):
        print(f"    {name.replace('population_hz', 'watched (each)'):34s}" + "   ".join(f"{v:7.0f}" for v in R[name]))
    a, t, r = R["amount"], R["together"], R["rhythm"]
    assert a[0] == 0 < a[1] < a[2] and t[:3] == [0, 0, 0] and t[3] > 0 and r[:4] == [0, 0, 0, 0] and r[4] > 0, R
    print("  states 2 and 3 have the same firing rates, so a static neuron cannot tell them apart; 'together' can.")
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": part_a(), "B": part_b()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
