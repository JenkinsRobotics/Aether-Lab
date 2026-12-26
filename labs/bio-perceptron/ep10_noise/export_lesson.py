"""Write what the Aether Lab lesson shows (src/bio/bioNoise.json: the episode's whole measured table from results.json
and the settings of the two small live setups) and recordings of the REAL neuron with the episode's own noise for the
app's copy to reproduce (src/bio/bioNoise.rec.json, replayed by src/bio/bioNoise.test.ts). The app cannot reproduce
torch's random numbers, so each recording carries the samples that were drawn.

The live setups are episode 1's neuron (one input, weight +1) and episode 2's one-neuron XOR (weights +1 +1, strong
synapse), run through noise.py's noisy_step and irregular_trains.

    python3 labs/bio-perceptron/ep10_noise/export_lesson.py      # CPU, seconds. Does NOT re-run the episode.
"""
import inspect
import json
import re
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import noise as N  # noqa: E402  (also imports episodes 1 to 9 and puts the membrane noise inside BioNeuron.step)
from export_noise import keep  # noqa: E402

S, L = N.S, N.spiking_logic
SRC = HERE.parents[2] / "src" / "bio"
EVERY = 10
# The measurements the challenge asks the learner to sort: one headline number per episode where higher is better.
SORT = ["1 frequency follows relu (correlation)", "2 XOR by over-drive, % of timings", "2 selector picks the right destination, %",
        "3 circuit cases right (gates, full adder, latch), of 37", "5 ring speeds that stay in order, of 10",
        "6 digits right, listen 100 ms, %", "6 digits right, first spike, %", "7 holding currents that still remember, of 15",
        "8 A and B fire together (pacemaker 208 Hz, strength 32), %", "9 memory writes fully right, of 20"]


def record(hz, ms, q, s=0.0, irregular=False, start=None):
    """one neuron, every weight +1, inputs at hz -> what the real neuron did, and the random numbers it was given."""
    f = torch.tensor([hz], dtype=S.F64)
    torch.manual_seed(0)
    N.NOISE["s"], u = 0.0, []
    if irregular:
        with keep("rand") as u:
            spikes = N.irregular_trains(f, ms)
    else:
        start = [i * 0.37 % 1 for i in range(len(hz))] if start is None else start
        spikes = S.trains(f, ms, torch.tensor(start, dtype=S.F64))
    N.NOISE["s"] = s
    try:
        with keep("randn_like") as z:
            I, V, out = S.perceptron(spikes, [1] * len(hz), q=q)
    finally:
        N.NOISE["s"] = 0.0
    return dict(hz=hz, q=q, s=s, irregular=irregular, start=start, steps=len(I), every=EVERY,
                u=u[0] if u else [], z=[v[0] for v in z],
                x_up=[torch.nonzero(spikes[:, 0, i]).flatten().tolist() for i in range(len(hz))],
                up=torch.nonzero(out[:, 0]).flatten().tolist(), V=V[EVERY - 1::EVERY, 0].tolist(), I=I[EVERY - 1::EVERY, 0].tolist(),
                fires=bool(L.fires(out)[0]) if ms > S.SETTLE else None)


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    cols = list(R)
    labels = sorted({k for r in R.values() for k in r if "CRASHED" not in k}, key=lambda k: (int(k.split(" ")[0]), k))
    crashed = [dict(episode=int(k.split(" ")[0]), col=c) for c, r in R.items() for k in r if "CRASHED" in k]
    assert set(SORT) <= set(labels)
    table = [dict(label=k, episode=int(k.split(" ")[0]), text=re.sub(r"^\d+ ", "", k), sort=k in SORT,
                  values=[R[c].get(k) if isinstance(R[c].get(k), (int, float)) else None for c in cols]) for k in labels]
    lesson = dict(
        dt=S.DT, tau_s=S.TAU_S, q=S.Q, strong_q=L.STRONG_Q, one_hz=L.ONE_HZ, settle_ms=S.SETTLE, ms=400, rest=list(S.CELL.rest()),
        onset=S.CELL.onset_current()[0], levels=list(N.LEVELS), trials=inspect.signature(L.part_b).parameters["trials"].default,
        cols=[dict(key=c, s=float(c.rsplit(" ", 1)[1]) if c.startswith("membrane") else None) for c in cols],
        table=table, crashed=crashed, xor_row="2 XOR by over-drive, % of timings")
    Q, Q2, F = S.Q, L.STRONG_Q, L.ONE_HZ
    runs = {
        "one input 150 Hz, membrane noise 0.5": record([150.0], 100, Q, 0.5),
        "one input 150 Hz, membrane noise 2": record([150.0], 100, Q, 2.0),
        "one input 60 Hz, membrane noise 4": record([60.0], 100, Q, 4.0),
        "one input 150 Hz, irregular": record([150.0], 200, Q, irregular=True),
        "one input 300 Hz, irregular, membrane noise 1": record([300.0], 100, Q, 1.0, irregular=True),
        "XOR neuron, both on, membrane noise 4": record([F, F], 200, Q2, 4.0, start=[0.2, 0.71]),
        "XOR neuron, one on, membrane noise 2": record([0.0, F], 150, Q2, 2.0, start=[0.2, 0.71]),
        "XOR neuron, both on, irregular": record([F, F], 200, Q2, irregular=True),
        "XOR neuron, one on, irregular, membrane noise 1": record([F, 0.0], 150, Q2, 1.0, irregular=True),
    }
    (SRC / "bioNoise.json").write_text(json.dumps(lesson))
    (SRC / "bioNoise.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'bioNoise.json'}, bioNoise.rec.json")
    print({k: v for k, v in lesson.items() if k != "table"})
    for name, r in runs.items():
        print(f"   {name:48s} {len(r['up']):3d} spikes in {r['steps']} steps   noise draws {len(r['z'])}   fires {r['fires']}")
