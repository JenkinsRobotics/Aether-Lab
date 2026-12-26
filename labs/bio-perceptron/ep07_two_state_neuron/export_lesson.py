"""Write what the Aether Lab lesson shows (src/bio/twoState.json: the episode's settings and the numbers measured in
results.json) and recordings of the REAL membrane for the app's copy to reproduce (src/bio/twoState.rec.json,
replayed by src/bio/twoState.test.ts): set and reset pulses inside the band, a holding current below it and one
above it, and the toggle pulse arriving at a moment that stops the firing neuron and at one that does not.

    python3 labs/bio-perceptron/ep07_two_state_neuron/export_lesson.py      # ~30 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from export_bio import SRC, knobs, record_current  # noqa: E402
import two_state as T  # noqa: E402

F64, DT = T.F64, T.DT
# memory()'s test as numbers (ms): a 2 ms + pulse at 200, a 2 ms - pulse at 700, spikes counted in [0, 200),
# [200, 700) and [710, 1200). Checked below against memory() itself.
TEST = dict(set_ms=200.0, reset_ms=700.0, pulse_ms=2.0, off_from_ms=710.0, total_ms=1200.0, amp=T.memory.__defaults__[0])
TOGGLE = dict(amp=40.0, pulse_ms=0.5, on_ms=100.0, first_ms=200.0, apart_ms=0.1, quiet_from_ms=220.0, total_ms=400.0)   # part_c()


def current(steps, hold, pulses):
    """a steady holding current with (ms, width ms, amp) pulses added."""
    I = torch.full((steps,), hold, dtype=F64)
    for at, width, amp in pulses:
        I[int(at / DT):int((at + width) / DT)] += amp
    return I


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    A, B, C = R["A"], R["B"], R["C"]
    hold, amp = B["hold"], TEST["amp"]
    low = min(A["hold"])
    # TEST is what memory() does: the same spike counts as the episode measured at Part B's holding current
    up = T.CELL.run(current(int(TEST["total_ms"] / DT), hold, [(TEST["set_ms"], TEST["pulse_ms"], amp), (TEST["reset_ms"], TEST["pulse_ms"], -amp)])[:, None],
                    DT, "exp2", *T.CELL.rest(hold))[1]
    got = [int(T.spikes(up, a, b)) for a, b in ((0, TEST["set_ms"]), (TEST["set_ms"], TEST["reset_ms"]), (TEST["off_from_ms"], TEST["total_ms"]))]
    assert got == [B["spikes_before"], B["spikes_after_set_500ms"], B["spikes_after_reset"]], got
    stops = C["stops"][str(TOGGLE["amp"])]
    lesson = dict(
        dt=DT, knobs=knobs(T.CELL), start_at=low, start=list(T.CELL.rest(low)), test=TEST, toggle=TOGGLE,
        A=A, B=dict(B, rest=list(T.CELL.rest(hold)), hz_after_set=B["spikes_after_set_500ms"] / (TEST["reset_ms"] - TEST["set_ms"]) * 1000),
        C=dict(stops=stops, share=sum(stops) / len(stops), starts_from_rest=C["pulse_40_starts_from_rest"],
               share_by_amp={k: sum(v) / len(v) for k, v in C["stops"].items()}))
    T100 = int(100 / DT)
    runs = {
        f"hold {hold}: + pulse at 20 ms, - pulse at 70 ms": record_current(T.CELL, current(T100, hold, [(20, 2, amp), (70, 2, -amp)]), DT, rest_at=hold, every=50),
        "hold 0.5 (below the band): + pulse, then silent again": record_current(T.CELL, current(T100, 0.5, [(20, 2, amp)]), DT, rest_at=0.5, every=50),
        "hold 5.0 (above the band): fires with no pulse": record_current(T.CELL, current(T100, 5.0, []), DT, rest_at=low, every=50),
    }
    # the toggle pulse on a neuron switched on at 10 ms: one arrival time that stops it and one that does not
    toggle = lambda at: current(int(60 / DT), hold, [(10, 2, amp), (at, TOGGLE["pulse_ms"], TOGGLE["amp"])])  # noqa: E731
    ats = [30 + b * TOGGLE["apart_ms"] for b in range(14)]
    up = T.CELL.run(torch.stack([toggle(at) for at in ats], 1), DT, "exp2", *T.CELL.rest(hold))[1]
    stopped = (T.spikes(up, 40, 60) == 0).tolist()
    for name, want in (("stops it", True), ("does not stop it", False)):
        at = ats[stopped.index(want)]
        runs[f"toggle pulse {TOGGLE['amp']:.0f} at {at:.1f} ms: {name}"] = record_current(T.CELL, toggle(at), DT, rest_at=hold, every=50)
    (SRC / "bio" / "twoState.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "twoState.rec.json").write_text(json.dumps(runs))
    print(f"-> {SRC / 'bio' / 'twoState.json'}, twoState.rec.json")
    for name, r in runs.items():
        print(f"   {name:60s} {len(r['up']):3d} spikes in {r['steps']} steps")
