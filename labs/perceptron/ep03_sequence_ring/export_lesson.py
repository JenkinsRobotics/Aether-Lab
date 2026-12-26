"""Write the board the Aether Lab lesson runs and the numbers results.json holds (src/perceptron/sequencering.json),
and beside it sequencering.replay.json: a recording of the REAL neuron that the app's copy must reproduce
(src/perceptron/sequencering.test.ts): forwards, hold, backwards, forwards slowly. The recording is checked here against the episode's own run().

    python3 labs/perceptron/ep03_sequence_ring/export_lesson.py      # CPU, about a second
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import sequence_ring as S  # noqa: E402
from export_board import dump, record  # noqa: E402

OUT = HERE.parents[2] / "src" / "perceptron" / "sequencering.json"
PLAN = [(300, 0.6, 0.0), (100, 0.0, 0.0), (300, 0.0, 0.6), (300, 0.35, 0.0)]       # ticks, FWD pulse rate, REV pulse rate
START = 20                                                                          # run() holds START on for this many ticks


def steps(fwd, rev):
    """the input lines per tick, exactly as sequence_ring.run() makes them: a pulse each time the rate adds up to 1."""
    acc_f, acc_r, out = torch.zeros(1, dtype=torch.float64), torch.zeros(1, dtype=torch.float64), []
    for t in range(len(fwd)):
        acc_f, acc_r = acc_f + fwd[t], acc_r + rev[t]
        pf, pr = (acc_f >= 1).double(), (acc_r >= 1).double()
        acc_f, acc_r = acc_f - pf, acc_r - pr
        out.append({"START": 1.0 if t < START else 0.0, "FWD": float(pf), "REV": float(pr)})
    return out


if __name__ == "__main__":
    torch.set_num_threads(1)
    fwd = torch.cat([torch.full((ms, 1), f, dtype=torch.float64) for ms, f, r in PLAN])
    rev = torch.cat([torch.full((ms, 1), r, dtype=torch.float64) for ms, f, r in PLAN])
    b = S.build()
    rec = record(b, steps(fwd, rev))
    on = S.run(fwd, rev)[:, 0]                                                       # the episode's own run of the same plan
    mine = torch.tensor([[z[b.names.index(s)] > 0 for s in S.NAMES] for z in rec["z"]])
    assert torch.equal(on, mine)
    orders, t = [], 0
    for ms, f, r in PLAN:
        orders.append(S.visits(on, t, t + ms)[0])
        t += ms
    R = json.loads((HERE / "results.json").read_text())
    OUT.write_text(json.dumps(dict(
        board=dump(b), stages=list(S.NAMES), start_ticks=START,
        commands=[dict(label=k, **v) for k, v in R["A"].items()],
        dial=[{k: r[k] for k in ("pulse_rate", "in_order", "ms_per_step", "two_on")} for r in R["B"]],
        noise={k: v["in_order"] for k, v in R["C"].items()}, dial_speeds=len(S.DIAL))))
    OUT.with_suffix(".replay.json").write_text(json.dumps(dict(plan=PLAN, orders=orders, run=rec)))
    print(f"-> {OUT} and sequencering.replay.json  orders {orders}")
