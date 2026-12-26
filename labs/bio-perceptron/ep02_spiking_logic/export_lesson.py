"""Write what the Aether Lab lesson shows (src/bio/spikingLogic.json: the episode's settings and the numbers measured
in results.json) and what the REAL neuron does for the app's copy to reproduce (src/bio/spikingLogic.rec.json,
replayed by src/bio/spikingLogic.test.ts): full recordings, and the truth table one neuron makes at several synapse
strengths and input timings, found with the episode's own perceptron() and fires().

    python3 labs/bio-perceptron/ep02_spiking_logic/export_lesson.py
"""
import inspect
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from export_bio import SRC, S, record_perceptron  # noqa: E402
import spiking_logic as L  # noqa: E402

MS = 400                                                         # the episode holds every input pattern for 400 ms
STARTS = [[0.0, 0.37], [0.2, 0.71], [0.5, 0.5], [0.05, 0.93], [0.61, 0.13], [0.33, 0.34]]

if __name__ == "__main__":
    R = json.loads((HERE / "results.json").read_text())
    trials = lambda fn: inspect.signature(fn).parameters["trials"].default  # noqa: E731
    every = L.names({"".join(t) for t in itertools.product("01", repeat=4)})
    A = R["A"]
    lesson = dict(
        dt=S.DT, tau_s=S.TAU_S, q=S.Q, strong_q=L.STRONG_Q, one_hz=L.ONE_HZ, settle_ms=S.SETTLE, ms=MS, rest=list(S.CELL.rest()),
        A=dict(static=len(A["static step neuron"]), spiking=len(A["spiking neuron"]), strong=len(A["spiking neuron, strong synapse"]),
               strong_has_xor="XOR" in A["spiking neuron, strong synapse"], either=len(A["spiking neuron, either synapse"]),
               static_missing=sorted(set(every) - set(A["static step neuron"])),
               either_missing=sorted(set(every) - set(A["spiking neuron, either synapse"]))),
        B=dict(trials=trials(L.part_b), overdrive=R["B"]["over-drive (strong synapse)"]["all four rows right"],
               band=R["B"]["band (resonator, 1 = 300 Hz)"]["all four rows right"],
               band_rows=R["B"]["band (resonator, 1 = 300 Hz)"]["per row 00 01 10 11"]),
        D=dict(trials=trials(L.part_d), all=R["D"]["all"]))
    tables = []                                                  # what the real neuron answers: rows 00 01 10 11
    for q in (S.Q, 40.0, 75.0, L.STRONG_Q, 150.0):
        start = torch.tensor(STARTS, dtype=L.F64).repeat_interleave(4, 0)
        out = S.perceptron(S.trains((L.AB * L.ONE_HZ).repeat(len(STARTS), 1), MS, start), [1, 1], q=q)[2]
        for s, row in zip(STARTS, L.fires(out).view(-1, 4).tolist()):
            tables.append(dict(q=q, start=s, fires=row))
    three = []                                                   # three inputs, all weights +1
    x = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=L.F64)
    for q in (60.0, L.STRONG_Q):
        out = S.perceptron(S.trains(x * L.ONE_HZ, MS), [1, 1, 1], q=q)[2]
        three.append(dict(q=q, rows=x.int().tolist(), fires=L.fires(out).tolist()))
    runs = {
        "strong synapse, one input": record_perceptron([0.0, L.ONE_HZ], 200, [1, 1], q=L.STRONG_Q, start=STARTS[1]),
        "strong synapse, two inputs": record_perceptron([L.ONE_HZ, L.ONE_HZ], 200, [1, 1], q=L.STRONG_Q, start=STARTS[1]),
        "episode 1 synapse, two inputs": record_perceptron([L.ONE_HZ, L.ONE_HZ], 200, [1, 1], start=STARTS[3]),
        "strength 60, three inputs": record_perceptron([L.ONE_HZ] * 3, 200, [1, 1, 1], q=60.0),
    }
    (SRC / "bio" / "spikingLogic.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "spikingLogic.rec.json").write_text(json.dumps(dict(tables=tables, three=three, runs=runs)))
    print(f"-> {SRC / 'bio' / 'spikingLogic.json'}, spikingLogic.rec.json")
    print(lesson)
    for t in tables:
        print("  ", t)
