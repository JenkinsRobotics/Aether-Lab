"""Hand recordings of the REAL bio membrane (labs/neuron/bio_neuron.py) to the Aether Lab app, so the app's copy
(src/kit/bio.ts) can be tested against it step for step. Every lesson's export_lesson.py uses these helpers.

    record_current(cell, I, dt, ...)        a list of input currents, one per step -> voltage, potassium gate, spikes
    record_perceptron(hz, ms, w, ...)       episode 1's spiking perceptron: regular input trains -> synapse -> membrane
    geometry(cell, currents)                rest, fixed points and firing onset of a knob setting

A recording keeps every spike (the step it happened on) and every `every`-th voltage at full precision.

    python3 labs/bio-perceptron/export_bio.py      # writes src/kit/bio.rec.json (for src/kit/bio.test.ts), seconds
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "ep01_spiking_perceptron"))
import spiking_perceptron as S  # noqa: E402  (also puts labs/neuron on the path)
from bio_neuron import SPIKE_MV, BioNeuron  # noqa: E402

F64 = torch.float64
SRC = HERE.parents[1] / "src"


def knobs(cell):
    return {k: float(v) for k, v in cell.p.items()}


def rle(values):
    """[4, 4, 4, 9] -> [[4, 3], [9, 1]]: steady stretches of input stay small in the file."""
    out = []
    for v in values:
        if out and out[-1][0] == v:
            out[-1][1] += 1
        else:
            out.append([float(v), 1])
    return out


def record_current(cell, I, dt, method="exp2", rest_at=0.0, every=10):
    """I: one input current per step. The cell starts at its rest for a steady input rest_at."""
    I = torch.as_tensor(I, dtype=F64).flatten()
    V0, n0 = cell.rest(rest_at)
    V, n = torch.tensor([V0], dtype=F64), torch.tensor([n0], dtype=F64)
    Vs, ns = [], []
    for t in range(len(I)):
        V, n = cell.step(V, n, I[t], dt, method)                # the real membrane, one step
        Vs.append(float(V))
        ns.append(float(n))
    Vrun, up = cell.run(I[:, None], dt, method, V0, n0)         # the membrane's own run(): same voltages, and its spikes
    assert Vrun[:, 0].tolist() == Vs
    return dict(knobs=knobs(cell), dt=dt, method=method, rest_at=rest_at, V0=V0, n0=n0, steps=len(I), I=rle(I.tolist()),
                every=every, V=Vs[every - 1::every], n=ns[every - 1::every], up=torch.nonzero(up[:, 0]).flatten().tolist())


def record_perceptron(hz, ms, w, bias=0.0, cell=S.CELL, q=S.Q, tau_s=S.TAU_S, rest_at=0.0, start=None, every=10):
    """hz: one frequency per input, or a list of (ms, [frequencies]) stretches played one after another."""
    parts = hz if isinstance(hz[0], (tuple, list)) else [(ms, hz)]
    n_in = len(parts[0][1])
    f = torch.cat([torch.tensor(p, dtype=F64).expand(int(d / S.DT), 1, n_in) for d, p in parts])
    start = torch.arange(n_in, dtype=F64) * 0.37 % 1 if start is None else torch.as_tensor(start, dtype=F64)
    spikes = S.trains(f, sum(d for d, _ in parts), start)
    I, V, out = S.perceptron(spikes, w, bias, cell=cell, q=q, tau_s=tau_s, rest_at=rest_at)
    rec = record_current(cell, I[:, 0], S.DT, "exp2", rest_at, every)
    assert rec["up"] == torch.nonzero(out[:, 0]).flatten().tolist()
    rec.pop("I")
    return dict(rec, parts=[[int(d / S.DT), list(map(float, p))] for d, p in parts], start=start.tolist(), w=list(w),
                bias=float(bias), q=float(q), tau_s=float(tau_s), I=I[every - 1::every, 0].tolist(),
                x_up=[torch.nonzero(spikes[:, 0, i]).flatten().tolist() for i in range(n_in)])


def geometry(cell, currents=(0.0,)):
    fp = {str(float(i)): [dict(V=f["V"], n=f["n"], kind=f["kind"]) for f in cell.fixed_points(i)] for i in currents}
    try:
        onset = list(cell.onset_current())
    except IndexError:                                           # this setting has no such point between -80 and -30 mV
        onset = None
    return dict(knobs=knobs(cell), fixed_points=fp, onset=onset)


def pulses(steps, dt, at, width, amp, base=0.0):
    I = torch.full((steps,), base, dtype=F64)
    for a in at:
        I[int(a / dt):int(a / dt) + max(1, int(width / dt))] += amp
    return I


if __name__ == "__main__":
    torch.set_num_threads(1)
    cell, res, two = BioNeuron(), BioNeuron(V_n=-45.0, E_L=-78.0), BioNeuron(tau_n=0.152)
    T = int(100 / 0.05)
    steady = lambda i, steps=T: torch.full((steps,), i, dtype=F64)  # noqa: E731
    runs = {f"default, steady {i}": record_current(cell, steady(i, int(ms / 0.05)), 0.05)
            for i, ms in ((0.0, 50), (3.0, 100), (4.4, 200), (4.6, 300), (10.0, 100), (40.0, 100), (150.0, 100))}
    runs["default, steady 10, exp"] = record_current(cell, steady(10.0), 0.05, "exp")
    runs["default, steady 10, euler"] = record_current(cell, steady(10.0, 6000), 0.01, "euler")
    runs["default, pulse train"] = record_current(cell, pulses(T, 0.05, range(5, 100, 10), 1.0, 150.0), 0.05)
    for i in (16.0, 30.0):
        runs[f"resonator, steady {i}"] = record_current(res, steady(i), 0.05, rest_at=10.0)
    for gap in (2.0, 3.75, 7.0):
        runs[f"resonator, 3 pulses {gap} ms apart"] = record_current(
            res, pulses(1200, 0.05, [5 + k * gap for k in range(3)], 0.5, 20.0, 10.0), 0.05, rest_at=10.0)
    for tau in (0.7, 1.4):
        runs[f"resonator tau_n {tau}, pulse train"] = record_current(
            BioNeuron(V_n=-45.0, E_L=-78.0, tau_n=tau), pulses(T, 0.05, [5 + 3.5 * k for k in range(20)], 0.5, 30.0, 8.0), 0.05, rest_at=8.0)
    I = steady(3.0, int(100 / 0.005))                                # the two-state setting: + pulse on, - pulse off
    I[int(20 / 0.005):int(22 / 0.005)] += 20.0
    I[int(70 / 0.005):int(72 / 0.005)] -= 20.0
    runs["two-state, hold 3, + then - pulse"] = record_current(two, I, 0.005, rest_at=3.0, every=50)
    perceptrons = {
        "one input 150 Hz": record_perceptron([150.0], 200, [1]),
        "three inputs, weights +1 +1 -1": record_perceptron([194.0, 141.5, 91.9], 200, [1, 1, -1]),
        "step 150 -> 300 Hz, bias 2": record_perceptron([(100, [150.0]), (100, [300.0])], 0, [1], bias=2.0),
        "strong synapse, own start": record_perceptron([200.0, 200.0], 200, [1, 1], q=90.0, start=[0.2, 0.71]),
    }
    geo = [geometry(cell, (0.0, 3.0, 10.0)), geometry(res, (0.0, 10.0, 16.0)), geometry(two, (0.0, 3.0)),
           geometry(BioNeuron(V_n=-45.0, E_L=-78.0, tau_n=1.4), (0.0, 8.0))]
    out = SRC / "kit" / "bio.rec.json"
    out.write_text(json.dumps(dict(spike_mV=SPIKE_MV, currents=runs, perceptrons=perceptrons, geometry=geo)))
    print(f"-> {out} ({out.stat().st_size // 1024} KB)")
    for name, r in {**runs, **perceptrons}.items():
        print(f"   {name:40s} {len(r['up']):3d} spikes in {r['steps']} steps")
