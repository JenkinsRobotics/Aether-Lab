"""Write the ring the Aether Lab lesson runs (src/bio/bioSequenceRing.json: the wiring exactly as build() makes it, the
episode's settings and the numbers measured in results.json) and a recording of the REAL ring for the app's copy to
reproduce (src/bio/bioSequenceRing.rec.json, replayed by src/bio/bioSequenceRing.test.ts): Part A's whole command
plan, every spike of the 2 controller neurons and the 12 ring neurons, and voltages along the way.

    python3 labs/bio-perceptron/ep05_sequence_ring/export_lesson.py      # ~10 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sequence_ring as S  # noqa: E402

SRC = HERE.parents[2] / "src"
EVERY = 200                                                      # keep every 200th voltage (20 ms)


class Tap:
    """the real membrane, with every EVERY-th voltage and potassium gate of the ring written down."""

    def __init__(self, cell):
        self.cell, self.t, self.V, self.n = cell, 0, [], []

    def __getattr__(self, name):
        return getattr(self.cell, name)

    def step(self, V, n, I, dt, method):
        V, n = self.cell.step(V, n, I, dt, method)
        self.t += 1
        if self.t % EVERY == 0:
            self.V.append(V.tolist())
            self.n.append(n.tolist())
        return V, n


def steps(train):
    return torch.nonzero(train).flatten().tolist()


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    fast, inh, slow, bias, slow_scale = S.build()
    ints = lambda m: [[int(v) for v in row] for row in m.tolist()]  # noqa: E731
    assert len(R["B"]) == len(S.DIAL)
    lesson = dict(
        dt=S.DT, names=S.NAMES, rest=list(S.REST), onset=S.ONSET, tau_fast=S.TAU_FAST, k_fast=S.K_FAST, tau_slow=S.TAU_SLOW,
        k_slow=S.K_SLOW, u=S.U, u_inh=S.U_INH, fast=ints(fast), inh=ints(inh), slow=ints(slow), bias=bias.tolist(),
        slow_scale=slow_scale.tolist(), start=steps(S.controller([(40, 0, 0, "")])[:, 0]),
        plan=[dict(ms=ms, fwd=f, rev=r, label=label, **R["A"][label]) for ms, f, r, label in S.PLAN],
        dial=[dict(current=float(c), **r) for c, r in zip(S.DIAL, R["B"])])
    ext = S.controller()
    cell = S.CELL
    tap = S.CELL = Tap(cell)
    out = S.run(ext)
    S.CELL = cell
    assert torch.equal(out, S.run(ext))                          # the tap changed nothing
    rec = dict(every=EVERY, steps=len(ext), ext=[steps(ext[:, k]) for k in range(3)], up=[steps(out[:, k]) for k in range(12)],
               V=tap.V, n=tap.n)
    (SRC / "bio" / "bioSequenceRing.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "bioSequenceRing.rec.json").write_text(json.dumps(rec))
    print(f"-> {SRC / 'bio' / 'bioSequenceRing.json'}, bioSequenceRing.rec.json")
    print(f"   {len(ext)} steps, {int(out.sum())} ring spikes, {int(ext[:, 1:].sum())} controller spikes")
