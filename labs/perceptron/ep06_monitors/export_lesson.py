"""Write the boards the Aether Lab lesson runs (src/perceptron/monitors.json) and a recording of the REAL neurons
that the app's copy must reproduce (src/perceptron/monitors.replay.json, read only by src/perceptron/monitors.test.ts).

The recording plays four of monitors.py's own states (3 of 8 out of step, 8 out of step, 8 in step, 8 in step and
faster; 75 ms each, 15 ms of rest between) through monitors.py's own boards, with its own loop, without noise.

    python3 labs/perceptron/ep06_monitors/export_lesson.py      # CPU, a few seconds
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import monitors as M  # noqa: E402
from export_board import dump  # noqa: E402
from export_layer import dump_resonator  # noqa: E402

SRC = HERE.parents[2] / "src" / "perceptron"
LEN, GAP = 300, 60                                   # ticks played of each state, and of rest between them


def rises(v):
    return int(((v[1:] > 0) & (v[:-1] == 0)).sum())


@torch.no_grad()
def record():
    d = M.drives()
    rest = torch.zeros(GAP, 8, dtype=torch.float64)
    parts = [d[k * M.SEG:k * M.SEG + LEN] for k in (1, 2, 3, 4)]
    x = torch.cat([parts[0], rest, parts[1], rest, parts[2], rest, parts[3]])
    pop, amount, tog, res = M.boards()
    ins = pop.names
    st, st2 = tuple(s.double() for s in res.ring.init(1)), tuple(s.double() for s in res.read.init(1))
    rec = {k: dict(z=[], v=[]) for k in ("pop", "amount", "together", "ring", "beat")}

    def keep(name, z, v):
        rec[name]["z"].append([float(q) for q in z])
        rec[name]["v"].append([float(q) for q in v])
    for t in range(len(x)):                           # monitors.py's loop, without noise
        z = pop.tick({f"d{i}": float(x[t, i]) for i in range(8)})
        zin = {k: z[k] for k in ins}
        spikes = torch.stack([z[k][0] for k in ins]).float()
        keep("pop", spikes, pop.st[2][0])
        keep("amount", amount.tick(zin)["amount"], amount.st[2][0])
        keep("together", tog.tick(zin)["together"], tog.st[2][0])
        ring, st = res.ring(spikes.sum().double().view(1, 1) * M.BEAT_GAIN, st)
        out, st2 = res.read(ring, st2)
        keep("ring", ring[0], st[2][0])
        keep("beat", out[0], st2[2][0])
    starts = [0, LEN + GAP, 2 * (LEN + GAP), 3 * (LEN + GAP)]
    col = lambda name: torch.tensor(rec[name]["z"])[:, 0]
    seg = lambda v, f: [f(v[s:s + LEN]) for s in starts]
    pz = torch.tensor(rec["pop"]["z"])
    return dict(drive=x.tolist(), starts=starts, len=LEN, states=[M.STATES[k] for k in (1, 2, 3, 4)], **rec,
                together_rises=seg(col("together"), rises), beat_rises=seg(col("beat"), rises),
                amount_mean=seg(col("amount"), lambda v: float(v.double().mean())),
                in_step=seg(pz, lambda v: float((v.sum(1) >= 6).sum() / (v.sum(1) > 0).sum().clamp(min=1))))


if __name__ == "__main__":
    torch.set_num_threads(1)
    pop, amount, tog, res = M.boards()
    R = json.loads((HERE / "results.json").read_text())
    lesson = dict(
        pop=dump(pop), amount=dump(amount), together=dump(tog),
        ring=dump_resonator(res)[0], beat=dump_resonator(res)[1],
        slow=M.SLOW, fast=M.FAST, beat_gain=M.BEAT_GAIN, beat_ticks=M.BEAT_TICKS, tick_ms=M.TICK, late=3, detune=0.01,
        states=M.STATES, measured=R)
    (SRC / "monitors.json").write_text(json.dumps(lesson))
    r = record()
    (SRC / "monitors.replay.json").write_text(json.dumps(r))
    print("  recorded states:", r["states"])
    print("  together switches on:", r["together_rises"], " beat fires:", r["beat_rises"], " amount:", [round(a, 3) for a in r["amount_mean"]])
    print(f"-> {SRC / 'monitors.json'}, monitors.replay.json")
