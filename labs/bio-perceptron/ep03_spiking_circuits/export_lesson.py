"""Write the spiking circuit boards the Aether Lab lesson runs (src/bio/spikingCircuits.json: XOR and the full adder,
built by labs/neuron/circuits.py on the episode's SpikeBoard, plus the numbers measured in results.json) and
recordings of the REAL board for the app's copy to reproduce (src/bio/spikingCircuits.rec.json, replayed by
src/bio/spikingCircuits.test.ts): every tick of circuits.check()'s own input rows, with the settle half and without.

    python3 labs/bio-perceptron/ep03_spiking_circuits/export_lesson.py      # ~20 s
"""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import spiking_circuits as C  # noqa: E402

SRC = HERE.parents[2] / "src"
EVERY = 40                                                       # keep every 40th voltage of the listen half


class Tap:
    """the real membrane, with every step's voltage and potassium gate written down."""

    def __init__(self, cell):
        self.cell, self.V, self.n = cell, [], []

    def step(self, V, n, I, dt, method):
        V, n = self.cell.step(V, n, I, dt, method)
        self.V.append(V.tolist())
        self.n.append(n.tolist())
        return V, n


def xor():
    b = C.SpikeBoard()
    out = C.CI.XOR(b, "g", "x0", "x1")
    return b, ["x0", "x1"], [out], 3, lambda a, c: [a ^ c]


def adder():
    b = C.SpikeBoard()
    s, co = C.CI.full_adder(b, "fa", "a", "b", "ci")
    return b, ["a", "b", "ci"], [s, co], 6, lambda a, c, ci: [(a + c + ci) & 1, (a + c + ci) >> 1]


def run(make, settle):
    """circuits.check()'s loop: one board, every input row in order, held for the check's number of ticks."""
    b, inputs, outputs, ticks, truth = make()
    b.settle = settle
    tap = C.CELL = Tap(CELL)
    rows, rec = [], []
    for xs in itertools.product((0, 1), repeat=len(inputs)):
        for _ in range(ticks):
            tap.V, tap.n = [], []
            state = b.tick(dict(zip(inputs, xs)))
            rec.append(dict(x=xs, up=[torch.nonzero(b.trains[n]).flatten().tolist() for n in b.neurons],
                            V=tap.V[EVERY - 1::EVERY], n=tap.n[EVERY - 1::EVERY]))
        rows.append(dict(x=xs, got=[state[o] for o in outputs], want=truth(*xs)))
    C.CELL = CELL
    board = dict(inputs=inputs, outputs=outputs, ticks=ticks, wires=b.wires, names=list(b.neurons), W=b.W.tolist(), bias=b.bias.tolist())
    return board, rows, rec


if __name__ == "__main__":
    torch.set_num_threads(1)
    CELL = C.CELL
    R = json.loads((HERE / "results.json").read_text())
    lesson = dict(dt=C.DT, tick_ms=C.TICK, steps=C.STEPS, one_hz=C.ONE_HZ, tau_s=C.TAU_S, k=C.K, u=C.U, full=C.FULL, onset=C.ONSET,
                  rest=list(C.REST), held=torch.nonzero(C.HELD).flatten().tolist(), circuits={},
                  measured=dict(levels=R["levels"], passed=R["passed"], ticks=R["ticks"]))
    recs = {}
    for name, make in (("xor", xor), ("adder", adder)):
        recs[name] = {}
        for settle in (True, False):
            board, rows, rec = run(make, settle)
            lesson["circuits"][name] = board
            recs[name]["settle" if settle else "no settle"] = dict(rows=rows, ticks=rec, every=EVERY)
            wrong = [r["x"] for r in rows if r["got"] != r["want"]]
            print(f"{name:6s} settle {settle!s:5s}: {len(rows) - len(wrong)} of {len(rows)} rows right" + (f", wrong: {wrong}" if wrong else ""))
    (SRC / "bio" / "spikingCircuits.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "spikingCircuits.rec.json").write_text(json.dumps(recs))
    print(f"-> {SRC / 'bio' / 'spikingCircuits.json'}, spikingCircuits.rec.json")
