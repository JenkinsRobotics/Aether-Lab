"""Write what the Aether Lab lesson shows (src/bio/bioSync.json: the episode's settings and the numbers measured in
results.json) and recordings of the REAL networks for the app's copy to reproduce (src/bio/bioSync.rec.json, replayed
by src/bio/bioSync.test.ts): for each of the four third networks, at two synapse strengths, every spike of all 9
neurons over the episode's 1,400 ms, and voltages along the way.

    python3 labs/bio-perceptron/ep08_sync/export_lesson.py      # ~15 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sync as S  # noqa: E402

SRC = HERE.parents[2] / "src"
EVERY = 1000                                                     # keep every 1,000th voltage (50 ms)
PICK = [2, 5]                                                    # the strengths recorded: 8 and 32


class Tap:
    """the real membrane, with every EVERY-th voltage and potassium gate of the recorded strengths written down."""

    def __init__(self, cell):
        self.cell, self.t, self.V, self.n = cell, 0, [], []

    def __getattr__(self, name):
        return getattr(self.cell, name)

    def step(self, V, n, I, dt, method):
        V, n = self.cell.step(V, n, I, dt, method)
        self.t += 1
        if self.t % EVERY == 0:
            self.V.append(V[PICK].tolist())
            self.n.append(n[PICK].tolist())
        return V, n


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    assert list(R) == list(S.KINDS)
    cell = S.CELL
    lesson = dict(
        dt=S.DT, tau_s=S.TAU_S, drive=S.DRIVE.tolist(), rest=list(cell.rest()), on_ms=S.ON_MS, ms=S.MS, measure_from_ms=600.0,
        together_ms=S.together.__defaults__[0], strengths=list(S.STRENGTH),
        kinds=[dict(name=k, own=own, w=w, hub=k == "hub", runs=R[k]) for k, (own, w) in S.KINDS.items()])
    rec = dict(every=EVERY, pick=PICK, kinds={})
    for kind in S.KINDS:
        tap = S.CELL = Tap(cell)
        out = S.run(kind)
        S.CELL = cell
        rec["kinds"][kind] = dict(V=tap.V, n=tap.n, up=[[torch.nonzero(out[:, i, k]).flatten().tolist() for k in range(9)] for i in PICK])
        print(f"   {kind:22s} {int(out[:, PICK].sum()):6d} spikes recorded")
    (SRC / "bio" / "bioSync.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "bioSync.rec.json").write_text(json.dumps(rec))
    print(f"-> {SRC / 'bio' / 'bioSync.json'}, bioSync.rec.json")
