"""Write what the Aether Lab lesson runs (src/perceptron/resonatorTag.json) and the REAL resonators' answers that
the app's copy must reproduce (src/perceptron/resonatorTag.replay.json, read only by resonatorTag.test.ts).

The lesson shows the first 8 of resonator_tag.py's 50 stored patterns, with their one-shot synapses and pulse sizes
exactly as resonator_tag.py makes them, and the capacitor resonator dumped from the real neuron. The full
50-memory experiment is NOT run here (15 minutes); its numbers are read from results.json. The firing constant C is
measured again (a second) and must equal the one in results.json.

    python3 labs/perceptron/ep07_resonator_tag/export_lesson.py      # CPU, a few seconds
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import resonator_tag as T  # noqa: E402
from export_layer import dump_resonator  # noqa: E402

SRC = HERE.parents[2] / "src" / "perceptron"
NAME, BIO = "capacitor module (5 universal neurons each)", "bio resonator (1 neuron each)"
SHOWN, RING_MS, WRONG_MS, TOTAL_MS = 8, T.MODELS[NAME][1], 4.5, 50.0
TOLS = (0, 1, 2)


def cue(pats, i, flips):
    c = pats[i].clone()
    c[:flips] = 1 - c[:flips]                       # the first `flips` inputs, flipped
    return c


@torch.no_grad()
def trace(push, gap):
    """one resonator through cap_fires' own input, tick by tick -> its ring's and reader's outputs and charges."""
    Tn = int(TOTAL_MS / T.TICK)
    on = torch.zeros(Tn, dtype=T.F64)
    for k in range(3):
        t0 = int(round((5 + k * gap) / T.TICK))
        on[t0:t0 + int(round(T.BH.W / T.TICK))] = 1
    st, st2 = tuple(s.double() for s in T.CAP.ring.init(1)), tuple(s.double() for s in T.CAP.read.init(1))
    rec = dict(x=[], ring=dict(z=[], v=[]), beat=dict(z=[], v=[]))
    for t in range(Tn):
        x = on[t] * push
        z, st = T.CAP.ring(x.view(1, 1), st)
        out, st2 = T.CAP.read(z, st2)
        rec["x"].append(float(x))
        rec["ring"]["z"].append(z[0].tolist()), rec["ring"]["v"].append(st[2][0].tolist())
        rec["beat"]["z"].append(out[0].tolist()), rec["beat"]["v"].append(st2[2][0].tolist())
    return rec


if __name__ == "__main__":
    torch.set_num_threads(2)
    R = json.loads((HERE / "results.json").read_text())
    C = T.constant(T.cap_fires, RING_MS)
    assert C == R[NAME]["C"], (C, R[NAME]["C"])
    made = {tol: T.stored(C, tol) for tol in TOLS}
    pats, Wt = made[0][1][:SHOWN], made[0][2][:SHOWN]
    ring, beat = dump_resonator(T.CAP)
    lesson = dict(
        ring=ring, beat=beat, C=C, patterns=pats.int().tolist(), synapses=Wt.int().tolist(),
        pulse={str(tol): made[tol][3][:SHOWN].tolist() for tol in TOLS},
        tick_ms=T.TICK, start_ms=5, pulse_ms=T.BH.W, pulses=3, total_ms=TOTAL_MS, beat_ms=RING_MS, wrong_beat_ms=WRONG_MS,
        stored=len(made[0][1]), noise_levels=list(T.NOISE),
        measured={("capacitor" if name == NAME else "bio"): {k: v for k, v in R[name].items() if k != "C"} for name in (NAME, BIO)})
    (SRC / "resonatorTag.json").write_text(json.dumps(lesson))

    cases = []
    for tol in (0, 2):
        A = made[tol][3][:SHOWN]
        for i in range(SHOWN):
            for flips, gap in ((0, RING_MS), (1, RING_MS), (2, RING_MS), (3, RING_MS), (4, RING_MS), (0, WRONG_MS), (0, 2.5), (0, 6.0)):
                c = cue(pats, i, flips)
                push = (c @ Wt.T) * A               # resonator_tag.py's test(): every shown resonator hears this cue
                cases.append(dict(tol=tol, memory=i, cue=c.int().tolist(), gap_ms=gap, push=push.tolist(),
                                  fired=T.cap_fires(push, gap).tolist()))
    A = made[0][3][:SHOWN]
    traces = [dict(memory=0, gap_ms=g, **trace(float((pats[0] @ Wt[0]) * A[0]), g)) for g in (RING_MS, WRONG_MS)]
    (SRC / "resonatorTag.replay.json").write_text(json.dumps(dict(cases=cases, traces=traces)))
    own = lambda tol, flips, gap: sum(c["fired"][c["memory"]] for c in cases if c["tol"] == tol and sum(a != b for a, b in zip(c["cue"], lesson["patterns"][c["memory"]])) == flips and c["gap_ms"] == gap)
    other = sum(sum(c["fired"]) - c["fired"][c["memory"]] for c in cases)
    print(f"  C = {C:.4f} (equals results.json).  Of the {SHOWN} shown memories, own tag fires: tolerance 0 exact {own(0, 0, RING_MS)}, 1 bit off {own(0, 1, RING_MS)}, "
          f"wrong beat {own(0, 0, WRONG_MS)};  tolerance 2: 1 bit off {own(2, 1, RING_MS)}, 2 off {own(2, 2, RING_MS)}, 3 off {own(2, 3, RING_MS)}.  Any other tag fired: {other}")
    print(f"-> {SRC / 'resonatorTag.json'}, resonatorTag.replay.json")
