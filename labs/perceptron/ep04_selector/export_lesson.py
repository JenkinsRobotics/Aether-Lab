"""Write the boards the Aether Lab lesson runs (src/perceptron/selector.json), with a recording of the REAL neuron
for all 8 input patterns, 100 ticks each, that the app's copy must reproduce (src/perceptron/selector.test.ts).

    python3 labs/perceptron/ep04_selector/export_lesson.py
"""
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import selector as S  # noqa: E402
from export_board import dump, record  # noqa: E402

OUT = HERE.parents[2] / "src" / "perceptron" / "selector.json"

if __name__ == "__main__":
    count, read = S.boards(1)
    runs = []
    for bits in itertools.product((0, 1), repeat=3):
        c = record(count, [dict(zip("abc", bits))] * 100)
        r = record(read, [{"wire": z[0]} for z in c["z"]])
        runs.append(dict(bits=bits, count=c, read=r))
    measured = json.loads((HERE / "results.json").read_text())
    OUT.write_text(json.dumps(dict(count=dump(count), read=dump(read), step=S.STEP, runs=runs,
                                   measured={k: v["all"] for k, v in measured.items()})))
    print(f"-> {OUT}")
