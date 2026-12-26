"""Write what the Aether Lab lesson shows (src/bio/bioLoopMemory.json: the episode's wiring and settings, taken from
loop_memory.py itself, and the numbers measured in results.json) and recordings of the REAL neurons for the app's
copy to reproduce (src/bio/bioLoopMemory.rec.json, replayed by src/bio/bioLoopMemory.test.ts): Part A's first write,
a write / read / erase / read / rewrite run, and two runs with membrane noise (episode 10's noise, samples kept).

    python3 labs/bio-perceptron/ep09_loop_memory/export_lesson.py      # CPU, seconds
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ep10_noise"), str(HERE)]
import noise as N  # noqa: E402  (episode 10: puts its membrane noise inside BioNeuron.step; level 0 = no noise)
import loop_memory as L  # noqa: E402
from export_noise import Logged, keep  # noqa: E402

SRC = HERE.parents[2] / "src" / "bio"
LINES = ("SET", "CLEAR", "A", "B")
# part_a()'s timetable, as numbers (ms). The app's test rebuilds Part A from these and must get results.json's rows.
PART_A = dict(episode=500, write=40, stored=[60, 100], first_try=100, try_every=100, try_on=60, read=[20, 60], end=[460, 500])
PART_B = dict(hold=5000, write=[0, 40], clear=[5050, 5090], measure_from=100, silent_from=5150)
PART_C = dict(ms=700, gap=5, clear_at=350, stored=[250, 350], cleared=[600, 700])
EVERY = 10
CUT = 400                                                    # ms of Part A that are replayed step for step (see below)


def record(spans, ms, s=0.0):
    """spans: {line: [(start ms, end ms), ...]} -> the real neurons' spikes and voltages, and the noise they got."""
    T = int(ms / L.DT)
    ext = torch.stack([L.line(T, spans.get(k, [])) for k in LINES], 1)
    cell, L.CELL = L.CELL, Logged(L.CELL)
    N.NOISE["s"] = s
    torch.manual_seed(0)
    try:
        with keep("randn_like") as z:
            out = L.run(ext)
        V, n = L.CELL.V, L.CELL.n
    finally:
        L.CELL, N.NOISE["s"] = cell, 0.0
    return dict(s=s, steps=T, spans={k: [list(map(float, p)) for p in v] for k, v in spans.items()},
                x_up=[torch.nonzero(ext[:, i]).flatten().tolist() for i in range(4)],
                up=[torch.nonzero(out[:, i]).flatten().tolist() for i in range(3)],
                every=EVERY, V=V[EVERY - 1::EVERY], n=n[EVERY - 1::EVERY], z=z)


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    R10 = json.loads((HERE.parent / "ep10_noise" / "results.json").read_text())
    noise = [dict(s=float(k.rsplit(" ", 1)[1]), right=v["9 memory writes fully right, of 20"], gap=v["9 longest gap while holding a 1 for 5 s, ms"])
             for k, v in R10.items() if k.startswith("membrane noise")]
    lesson = dict(
        dt=L.DT, tau=L.TAU, k=L.K, u=L.U, u_clear=L.U_CLEAR, one_hz=L.ONE_HZ, rest=list(L.REST), onset=L.ONSET,
        wires=[*LINES, "M", "Y", "Z"], names=["M", "Y", "Z"], W=L.W.int().tolist(), W_clear=L.W_CLEAR.int().tolist(), bias=L.BIAS.tolist(),
        part_a=PART_A, part_b=PART_B, part_c=PART_C,
        A=R["A"], B=R["B"], C=[dict(spikes=int(k), **v) for k, v in R["C"].items()], noise=noise)
    # Part A's first write with its four tries, as part_a() lays it out. Only the first 400 ms: while M holds a 1 its
    # spikes feed back into itself, so the last-bit difference between torch's and JavaScript's exp() grows about ten
    # times every 100 ms, and after about 0.9 s the two runs are a step (0.1 ms) apart. Up to 400 ms they agree to 1e-6.
    bit, spans = R["A"]["rows"][0]["write"], {k: [] for k in LINES}
    spans["SET" if bit else "CLEAR"].append((0, PART_A["write"]))
    for j, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        t = PART_A["first_try"] + j * PART_A["try_every"]
        if a and t < CUT:
            spans["A"].append((t, t + PART_A["try_on"]))
        if b and t < CUT:
            spans["B"].append((t, t + PART_A["try_on"]))
    runs = {"part A, first write and its first three tries (400 ms)": record(spans, CUT),
            "write, read, erase, read, rewrite": record({"SET": [(0, 40), (600, 640)], "CLEAR": [(300, 340)],
                                                         "A": [(140, 200), (220, 280), (440, 500), (520, 580), (660, 720)],
                                                         "B": [(60, 120), (220, 280), (360, 420), (520, 580), (700, 760)]}, 800),
            "write then erase, membrane noise 2": record({"SET": [(0, 40)], "CLEAR": [(150, 190)], "A": [(60, 120)]}, 300, 2.0),
            "one spike writes, one erases, membrane noise 1": record({"SET": [(10, 14)], "CLEAR": [(110, 114)], "A": [(40, 200)], "B": [(60, 200)]}, 200, 1.0)}
    (SRC / "bioLoopMemory.json").write_text(json.dumps(lesson))
    (SRC / "bioLoopMemory.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'bioLoopMemory.json'}, bioLoopMemory.rec.json")
    for name, r in runs.items():
        print(f"   {name:48s} spikes M Y Z: {[len(u) for u in r['up']]}   noise draws: {len(r['z'])}")
