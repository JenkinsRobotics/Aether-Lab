"""Write the board the Aether Lab lesson runs and the numbers results.json holds (src/perceptron/loopmemory.json), and
beside it loopmemory.replay.json: recordings of the REAL neuron that the app's copy must reproduce
(src/perceptron/loopmemory.test.ts):
    "writes"   write 1, try A,B = 00 01 10 11, write 0, try them again (the timing of Part A, two writes)
    "short"    an 8 ms SET (too short, nothing stored), then a 12 ms SET (stored), then a 12 ms CLEAR (Part C)

    python3 labs/perceptron/ep02_loop_memory/export_lesson.py      # CPU, about a second
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import loop_memory as L  # noqa: E402
from export_board import dump, record  # noqa: E402

OUT = HERE.parents[2] / "src" / "perceptron" / "loopmemory.json"


def steps(lines, T):
    """{input: [(start, end), ...]} -> one {input: 0 / 1} per tick, as loop_memory.run() feeds them."""
    return [{k: float(any(s <= t < e for s, e in spans)) for k, spans in lines.items()} for t in range(T)]


def on(rec, names, n, a, b):
    """loop_memory.is_on on a recording: at +1 for more than half of ticks a..b?"""
    i = names.index(n)
    return int(sum(z[i] > 0 for z in rec["z"][a:b]) / (b - a) > 0.5)


if __name__ == "__main__":
    b = L.board()
    EP, AB = 500, [(0, 0), (0, 1), (1, 0), (1, 1)]
    lines = {k: [] for k in b.inputs}
    for e, bit in enumerate((1, 0)):
        lines["SET" if bit else "CLEAR"].append((e * EP, e * EP + 40))
        for j, (x, y) in enumerate(AB):
            t0 = e * EP + 100 + j * 100
            lines["A"] += [(t0, t0 + 60)] if x else []
            lines["B"] += [(t0, t0 + 60)] if y else []
    writes = record(b, steps(lines, 2 * EP))
    for e, bit in enumerate((1, 0)):                         # the recording shows what Part A measured
        assert on(writes, b.names, "M", e * EP + 60, e * EP + 100) == bit == on(writes, b.names, "M", e * EP + 460, e * EP + 500)
        assert [on(writes, b.names, "Y", e * EP + 120 + j * 100, e * EP + 160 + j * 100) for j in range(4)] == [int(x and y) if bit else int(x or y) for x, y in AB]
        assert [on(writes, b.names, "Z", e * EP + 120 + j * 100, e * EP + 160 + j * 100) for j in range(4)] == [x if bit else 0 for x, y in AB]
    short = record(b, steps({"SET": [(0, 8), (350, 362)], "CLEAR": [(700, 712)], "A": [], "B": []}, 1050))
    held = [on(short, b.names, "M", t, t + 100) for t in (250, 600, 950)]
    R = json.loads((HERE / "results.json").read_text())
    assert held == [R["C"]["8"]["set"], R["C"]["12"]["set"], 1 - R["C"]["12"]["cleared"]] == [0, 1, 0], held
    works = [int(k) for k, v in R["C"].items() if v["set"] and v["cleared"]]
    fails = [int(k) for k, v in R["C"].items() if not (v["set"] and v["cleared"])]
    OUT.write_text(json.dumps(dict(
        board=dump(b),
        writes_right=R["A"], held=R["B"], shortest_write_ms=min(works), longest_failing_ms=max(fails), noise=R["D"])))
    OUT.with_suffix(".replay.json").write_text(json.dumps(dict(writes=writes, short=short, short_held=held)))
    print(f"-> {OUT} and loopmemory.replay.json")
