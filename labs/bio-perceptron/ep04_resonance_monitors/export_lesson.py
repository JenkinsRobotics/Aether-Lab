"""Write what the Aether Lab lesson shows (src/bio/resonanceMonitors.json: the episode's settings and the numbers
measured in results.json) and recordings of the REAL neurons for the app's copy to reproduce
(src/bio/resonanceMonitors.rec.json, replayed by src/bio/resonanceMonitors.test.ts): the pulse runs of Part A, and
Part B's 8 watched neurons with the three monitors over all 5 states.

    python3 labs/bio-perceptron/ep04_resonance_monitors/export_lesson.py
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from export_bio import SRC, S, knobs, record_current  # noqa: E402
import resonance_monitor as M  # noqa: E402

DT, F64 = S.DT, S.F64
# population()'s five states as numbers: how many of the 8 are driven, how much later each neighbour starts (ms), how
# much more current each neighbour gets, and the current. Checked below against population() itself.
STATES = [dict(count=0, late=0.0, detune=0.0, current=0.0), dict(count=3, late=1.7, detune=0.02, current=17.0),
          dict(count=8, late=1.7, detune=0.02, current=17.0), dict(count=8, late=0.0, detune=0.0, current=17.0),
          dict(count=8, late=0.0, detune=0.0, current=60.0)]
GAP_MS = 10.0                                                   # rest at the end of every state
PULSES = dict(ms=60.0, first=5.0, width=0.5, count=3)           # part_a()'s pulses


def pulse_current(gap, amp, rest):
    I = torch.full((int(PULSES["ms"] / DT),), rest, dtype=F64)
    for k in range(PULSES["count"]):
        t0 = int((PULSES["first"] + k * gap) / DT)
        I[t0:t0 + int(PULSES["width"] / DT)] += amp
    return I


def state_current():
    T, gap = int(M.SEG / DT), int(GAP_MS / DT)
    I = torch.zeros(len(STATES) * T, 8, dtype=F64)
    for i, st in enumerate(STATES):
        for k in range(st["count"]):
            I[i * T + int(k * st["late"] / DT):(i + 1) * T - gap, k] = st["current"] * (1 + st["detune"] * k)
    return I


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    cells = {"resonator": (M.RES, M.RES_REST), "demo 1 neuron (integrator)": (S.CELL, 0.0)}
    pop = M.population()
    assert torch.equal(S.CELL.run(state_current(), DT, "exp2")[1].to(F64), pop)          # STATES is what population() does
    monitors, rec_mon = {}, {}
    for name, kw in M.MONITORS.items():
        cell, rest_at = kw.get("cell", S.CELL), kw.get("rest_at", 0.0)
        monitors[name] = dict(q=kw["q"], tau_s=kw["tau_s"], bias=kw.get("bias", 0.0), knobs=knobs(cell), rest=list(cell.rest(rest_at)))
        _, V, out = S.perceptron(pop[:, None, :], [1] * 8, **kw)
        rec_mon[name] = dict(up=torch.nonzero(out[:, 0]).flatten().tolist(), V=V[19::20, 0].tolist())
    lesson = dict(
        dt=DT, seg_ms=M.SEG, gap_ms=GAP_MS, pulses=PULSES, states=[dict(name=n, **s) for n, s in zip(M.STATES, STATES)],
        cells={k: dict(knobs=knobs(c), rest_at=r, rest=list(c.rest(r)), pulse=R["A"][k]["pulse"], fires=R["A"][k]["fires"]) for k, (c, r) in cells.items()},
        gaps=R["A"]["gap_ms"], monitors=monitors, pop_rest=list(S.CELL.rest()),
        measured={k: R["B"][k] for k in ("population_hz", *M.MONITORS)})
    runs = {}
    for k, (c, r) in cells.items():
        for gap in (1.0, 2.5, 3.75, 4.25, 4.5, 9.0):
            runs[f"{k}, gap {gap}"] = record_current(c, pulse_current(gap, R["A"][k]["pulse"], r), DT, rest_at=r)
    (SRC / "bio" / "resonanceMonitors.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "resonanceMonitors.rec.json").write_text(json.dumps(dict(
        pulses=runs, pop=[torch.nonzero(pop[:, k]).flatten().tolist() for k in range(8)], monitors=rec_mon, every=20)))
    print(f"-> {SRC / 'bio' / 'resonanceMonitors.json'}, resonanceMonitors.rec.json")
    print({k: v for k, v in lesson.items() if k not in ("cells", "gaps")})
