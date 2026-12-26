"""Write what the Aether Lab lesson shows (src/bio/equations.json: every neuron equation equations.py scored, its
constants taken from the episode's own objects, and the numbers measured in results.json) and recordings of the REAL
Python models for the app's ports to reproduce (src/bio/equations.rec.json, replayed by src/bio/equations.test.ts):
each equation on a current that steps up and down, without noise and with the episode's noise (samples kept).

    python3 labs/bio-perceptron/ep12_equations/export_lesson.py      # CPU, seconds. Does NOT retrain anything.
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import equations as E  # noqa: E402
from export_noise import keep  # noqa: E402

K, TS = E.K, E.K.TS
F64 = torch.float64
SRC = HERE.parents[2] / "src" / "bio"
QUIET = ", quiet outputs"
LABELS = {"bio membrane (as it is)": "Bio membrane, as it is", "bio membrane, x 10 slower": "Bio membrane, 10 times slower",
          "cortical, regular spiking": "Cortical, regular spiking", "cortical, fast spiking": "Cortical, fast spiking",
          "leaky integrate-and-fire, 20 ms": "Leaky integrate-and-fire"}
QUIET_ROW = {"bio membrane (as it is)": "bio membrane, quiet outputs", "cortical, regular spiking": "cortical, regular spiking, quiet outputs",
             "cortical, fast spiking": "cortical, fast spiking, quiet outputs", "leaky integrate-and-fire, 20 ms": "leaky integrate-and-fire, quiet outputs"}
EVERY = 5                                                    # every spike is kept, and every 5th voltage
CURVE = dict(ms=500, settle=100, current=50)                 # train_spiking.measure_curve(): how hz_at_current_50 was measured


def setting(name):
    k = {**K.BASE, **E.EQUATIONS[name]}
    return k, k.get("model") or E.K.BioNeuron(**k["cell"])


def measured(r):
    return dict(as_trained=r["as_trained"], listen=[r[f"listen_{ms}"] for ms in K.READ], events_at_100=r["events_at_100"],
                first_spike=r["first_spike"], first_spike_ms=r["first_spike_ms"], output_hz=r["output_hz"],
                noise=[dict(frac=float(f), **v) for f, v in r["noise"].items()])


def record(name, parts, frac=0.0):
    """parts: [(ms, current), ...] played one after another. frac: noise, as a fraction of the cell's onset current."""
    k, cell = setting(name)
    dt = k["dt"]
    I = torch.cat([torch.full((int(ms / dt),), float(i), dtype=F64) for ms, i in parts])
    model = K.Noisy(cell, frac * cell.onset_current()[0], k["time"]) if frac else cell
    V0, u0 = cell.rest()
    V, u = torch.tensor([V0], dtype=F64), torch.tensor([u0], dtype=F64)
    Vs, us, up = [], [], []
    torch.manual_seed(0)
    with keep("randn_like") as z:
        for t in range(len(I)):
            V2, u = model.step(V, u, I[t], dt, "exp2")       # as train_spiking.run_spikes steps a layer
            if bool((V2 >= TS.SPIKE_MV) & (V < TS.SPIKE_MV)):
                up.append(t)
            V = V2
            Vs.append(float(V))
            us.append(float(u))
    if not frac:                                             # the model's own run(): same voltages, same spikes
        Vrun, urun = cell.run(I[:, None], dt, "exp2", V0, u0)
        assert Vrun[:, 0].tolist() == Vs and torch.nonzero(urun[:, 0]).flatten().tolist() == [t for t in up if t]
    return dict(name=name, frac=frac, steps=len(I), parts=[[int(ms / dt), float(i)] for ms, i in parts], every=EVERY,
                V=Vs[EVERY - 1::EVERY], u=us[EVERY - 1::EVERY], up=up, z=[v[0] for v in z])


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    eqs = []
    for name, label in LABELS.items():
        k, cell = setting(name)
        kind = "bio" if isinstance(cell, E.K.BioNeuron) else "cortical" if isinstance(cell, E.Cortical) else "lif"
        eqs.append(dict(name=name, label=label, kind=kind, p={a: float(b) for a, b in cell.p.items()}, dt=k["dt"], time=k["time"],
                        tau_s=k["tau_s"], max_hz=k["max_hz"], rest=list(map(float, cell.rest())), onset=float(cell.onset_current()[0]),
                        hz_at_current_50=R[name]["hz_at_current_50"], **measured(R[name]),
                        quiet=measured(R[QUIET_ROW[name]]) if name in QUIET_ROW else None))
    lesson = dict(spike_mV=TS.SPIKE_MV, peak=E.PEAK, read=list(K.READ), fracs=list(K.NOISE), curve=CURVE, equations=eqs,
                  n_test=500)
    runs = {}
    for name in LABELS:
        t = setting(name)[0]["time"]
        steps = [(20 * t, 0.0), (40 * t, 10.0), (60 * t, 50.0), (30 * t, 0.0), (40 * t, 25.0), (30 * t, 120.0)]
        runs[f"{name}: current steps"] = record(name, steps)
        frac = K.NOISE[-1]
        runs[f"{name}: current steps, noise {frac}"] = record(name, steps[:4], frac)
    (SRC / "equations.json").write_text(json.dumps(lesson))
    (SRC / "equations.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'equations.json'}, equations.rec.json")
    for e in eqs:
        print(f"   {e['label']:32s} {e['kind']:8s} dt {e['dt']}  time {e['time']}  rest {e['rest']}  onset {e['onset']:.3f}  p {e['p']}")
    for name, r in runs.items():
        print(f"   {name:60s} {len(r['up']):3d} spikes in {r['steps']} steps")
