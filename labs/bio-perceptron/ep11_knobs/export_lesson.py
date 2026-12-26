"""Write what the Aether Lab lesson shows (src/bio/bioKnobs.json: every setting knobs.py scored, with the numbers
measured in results.json and confirm.json) and recordings of the REAL neuron at several knob settings for the app's
live single-neuron view to reproduce (src/bio/bioKnobs.rec.json, replayed by src/bio/bioKnobs.test.ts).

The live view is one neuron of the kind the episode's network is made of: one input train -> synapse (its time is a
knob) -> the bio membrane (its potassium time tau_n is a knob). The pulse one input spike adds is scaled so the
average current is the same at every synapse time (q = Q * 10 / synapse ms); training does that job in the episode.

    python3 labs/bio-perceptron/ep11_knobs/export_lesson.py      # CPU, seconds. Does NOT retrain anything.
"""
import inspect
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import knobs as K  # noqa: E402
from export_bio import SRC, S, record_perceptron  # noqa: E402
from bio_neuron import BioNeuron  # noqa: E402

LABELS = {                                                   # on-screen names for results.json's rows
    "demo 6 as it is": "Episode 6 as it is",
    "slower x 10 (C 10, tau_n 10, synapse 100 ms, 20 Hz)": "Everything 10 times slower",
    "synapse 20 ms": "Synapse 20 ms", "synapse 40 ms": "Synapse 40 ms", "synapse 5 ms": "Synapse 5 ms", "synapse 80 ms": "Synapse 80 ms",
    "input range 100 Hz": "Input up to 100 Hz", "input range 400 Hz": "Input up to 400 Hz",
    "potassium tau_n 2 ms": "Potassium 2 ms", "potassium tau_n 4 ms": "Potassium 4 ms", "potassium tau_n 0.5 ms": "Potassium 0.5 ms",
    "synapse 40 ms + tau_n 0.5 ms": "Synapse 40 ms + potassium 0.5 ms",
    "synapse 40 ms + input range 400 Hz": "Synapse 40 ms + input up to 400 Hz",
    "synapse 40 ms + tau_n 0.5 ms + input range 400 Hz": "All three",
}


def pulse(tau_s, time=1.0):
    """the live view's pulse size: the same average current at every synapse time."""
    return S.Q * S.TAU_S * time / tau_s


def record(hz, tau_s=10.0, tau_n=1.0, slow=False):
    time = 10.0 if slow else 1.0
    cell = BioNeuron(C=time, tau_n=tau_n * time)
    dt, S.DT = S.DT, S.DT * time                               # the slow neuron takes 10 times longer steps
    try:
        return dict(record_perceptron([hz / time], 200 * time, [1], cell=cell, q=pulse(tau_s * time, time), tau_s=tau_s * time),
                    view=dict(hz=hz, tau_s=tau_s, tau_n=tau_n, slow=slow))
    finally:
        S.DT = dt


if __name__ == "__main__":
    R = json.loads((HERE / "results.json").read_text())
    C = json.loads((HERE / "confirm.json").read_text())
    import confirm  # noqa: E402  (only for the name of the setting it re-ran)
    settings = []
    for name, kw in K.SETTINGS.items():
        k, r = {**K.BASE, **kw}, R[name]
        cell = {"C": 1.0, "tau_n": 1.0, **k["cell"]}
        settings.append(dict(
            name=name, label=LABELS[name], tau_s=k["tau_s"], max_hz=k["max_hz"], tau_n=cell["tau_n"], C=cell["C"], time=k["time"],
            as_trained=r["as_trained"], listen=[r[f"listen_{ms}"] for ms in K.READ], events_at_100=r["events_at_100"],
            first_spike=r["first_spike"], first_spike_ms=r["first_spike_ms"], output_hz=r["output_hz"], hz_at_current_50=r["hz_at_current_50"],
            noise=[dict(frac=float(f), **v) for f, v in r["noise"].items()] if r.get("noise") else None))
    lesson = dict(
        dt=S.DT, q=S.Q, tau_s=S.TAU_S, rest=list(S.CELL.rest()), onset=S.CELL.onset_current()[0], read=list(K.READ),
        n_test=inspect.signature(K.score).parameters["n_test"].default, settings=settings,
        static=R["BitNet-style (static relu)"],
        confirm=dict(name=confirm.BEST, label=LABELS[confirm.BEST], static=C["BitNet-style"],
                     runs=[dict(as_trained=r["as_trained"], listen=[r[f"listen_{ms}"] for ms in K.READ], first_spike=r["first_spike"],
                                first_spike_ms=r["first_spike_ms"]) for r in C[confirm.BEST]]))
    runs = {
        "episode 6 neuron, 200 Hz": record(200.0),
        "synapse 40 ms, 200 Hz": record(200.0, 40.0),
        "synapse 5 ms, 200 Hz": record(200.0, 5.0),
        "synapse 80 ms, 120 Hz": record(120.0, 80.0),
        "potassium 4 ms, 200 Hz": record(200.0, tau_n=4.0),
        "potassium 0.5 ms, 300 Hz": record(300.0, tau_n=0.5),
        "synapse 40 ms + potassium 0.5 ms, 400 Hz": record(400.0, 40.0, 0.5),
        "synapse 20 ms + potassium 2 ms, 100 Hz": record(100.0, 20.0, 2.0),
        "10 times slower, 200 Hz": record(200.0, slow=True),
        "10 times slower, synapse 40 ms + potassium 0.5 ms, 300 Hz": record(300.0, 40.0, 0.5, slow=True),
    }
    (SRC / "bio" / "bioKnobs.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "bioKnobs.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'bio' / 'bioKnobs.json'}, bioKnobs.rec.json")
    print({k: v for k, v in lesson.items() if k != "settings"})
    for name, r in runs.items():
        print(f"   {name:60s} {len(r['up']):3d} spikes in {r['steps']} steps, dt {r['dt']}, q {r['q']}")
