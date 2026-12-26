"""Write the boards the Aether Lab lesson runs (src/perceptron/sync.json) and a recording of the REAL neuron that
the app's copy must reproduce (src/perceptron/sync.replay.json, read only by src/perceptron/sync.test.ts).

The lesson uses the pacemaker wired +1 to all 8 neurons, in both reset settings. The app sets the strength by
multiplying the dumped -1 / 0 / +1 wiring (dumped at strength 1) by the slider; the test checks that against boards
dumped here at other strengths. Each recording follows sync.py's run(): the pacemaker is cut off at first (no input
of its own, its output held at 0), then connected.

    python3 labs/perceptron/ep05_sync/export_lesson.py      # CPU, a few seconds
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import sync as S  # noqa: E402
from export_board import dump  # noqa: E402

SRC = HERE.parents[2] / "src" / "perceptron"
KIND = "pacemaker +1, faster than both"
T, ON = 1000, 300                                  # ticks recorded; the pacemaker is connected from tick ON


def record(strength, reset, own):
    b = S.board(KIND, strength, reset).start(1)
    z, v = [], []
    for t in range(T):
        x = {f"d{i}": d for i, d in enumerate(S.DRIVE)}
        x["d8"] = own if t >= ON else 0.0
        out = b.tick(x)
        if t < ON:
            b.st = (*b.st[:4], b.st[4] * torch.tensor([1.0] * 8 + [0.0], dtype=torch.float64))
        z.append([float(out[n][0]) for n in b.names])
        v.append(b.st[2][0].tolist())
    spikes = torch.tensor(z)[ON + 200:] > 0          # measured as sync.py measures, on the ticks after the lock settles
    pairs = [S.together(spikes[:, a], spikes[:, 4 + k]) for a in range(4) for k in range(4)]
    return dict(strength=strength, reset=reset, own=own, on=ON, z=z, v=v, measure_from=ON + 200,
                together=sum(p[0] for p in pairs) / 16, chance=sum(p[1] for p in pairs) / 16,
                hz=(spikes.sum(0).double() / (len(spikes) * S.TICK / 1000)).tolist(), board=dump(S.board(KIND, strength, reset)))


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    row = lambda part, s: next(r for r in R[part][KIND] if r["strength"] == s)
    lesson = dict(
        subtract=dump(S.board(KIND, 1.0, "subtract")), empty=dump(S.board(KIND, 1.0, "empty")),
        drive=S.DRIVE, tick_ms=S.TICK, pacemaker={k: v[0] for k, v in S.KINDS.items() if v[1] == 1 and v[0]},
        measured=dict(
            alone=dict(A_hz=row("A", 0.0)["A_hz"], B_hz=row("A", 0.0)["B_hz"], together=row("A", 0.0)["together"], chance=row("A", 0.0)["chance"]),
            subtract={str(int(r["strength"])): dict(A_hz=r["A_hz"], B_hz=r["B_hz"], third_hz=r["third_hz"], together=r["together"]) for r in R["A"][KIND]},
            empty={str(int(r["strength"])): dict(A_hz=r["A_hz"], B_hz=r["B_hz"], third_hz=r["third_hz"], together=r["together"]) for r in R["B"][KIND]},
            noise={k: v["together"] for k, v in R["C"].items()}, noise_strength=16))
    (SRC / "sync.json").write_text(json.dumps(lesson))
    runs = [record(16.0, "subtract", S.KINDS[KIND][0]), record(16.0, "empty", S.KINDS[KIND][0]),
            record(2.0, "empty", S.KINDS["pacemaker +1, between"][0])]
    (SRC / "sync.replay.json").write_text(json.dumps(dict(runs=runs)))
    for r in runs:
        print(f"  recorded {r['reset']:8s} strength {r['strength']:4.0f}: together {100 * r['together']:.0f}%")
    print(f"-> {SRC / 'sync.json'}, sync.replay.json")
