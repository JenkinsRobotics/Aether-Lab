"""Write the boards the Aether Lab lesson runs (src/perceptron/resonator.json): the capacitor resonator at each
tuning of Part C that the lesson offers, each with its pulse size (Part C's own rule, found again here on the real
neuron) and the gaps results.json says fire. Beside it, resonator.replay.json: recordings of the REAL neuron at a gap
that fires and one that does not, for every tuning (src/perceptron/resonator.test.ts replays them).

    python3 labs/perceptron/ep01_capacitor_resonator/export_lesson.py      # CPU, a few seconds
"""
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import capacitor_resonator as C  # noqa: E402

OUT = HERE.parents[2] / "src" / "perceptron" / "resonator.json"
TUNINGS = ((8, 0.54), (12, 0.3), (12, 0.54), (12, 0.8), (24, 0.54), (48, 0.54))     # Part C's, without the 30 ms beat
RING, READ = ["A+", "A-", "B+", "B-"], ["reader"]


def dump(layer, inputs, names, memory):
    """the same fields as export_board.dump, for a bare Universal layer (the episode does not use board.py)."""
    H = len(names)
    return dict(inputs=inputs, names=names, out=layer.out, reset="empty" if layer.empty else "subtract",
                win=layer.win.weight.detach().tolist(), wrec=layer.wrec.weight.detach().tolist() if layer.rec else [[0.0] * H] * H,
                bias=layer.win.bias.detach().tolist(), leak=torch.sigmoid(layer.alpha).tolist() if memory else [0.0] * H,
                thr=F.softplus(layer.theta).tolist())


@torch.no_grad()
def record(m, x):
    """x: input per tick -> what the real ring and reader did, tick by tick (CapResonator.fires's loop, kept whole)."""
    st, st2 = tuple(s.double() for s in m.ring.init(1)), tuple(s.double() for s in m.read.init(1))
    ring, read = dict(x=[], z=[], v=[]), dict(x=[], z=[], v=[])
    for xt in x:
        z, st = m.ring(torch.tensor([[xt]], dtype=torch.float64), st)
        out, st2 = m.read(z, st2)
        for rec, xin, zz, s in ((ring, [xt], z, st), (read, z[0].tolist(), out, st2)):
            rec["x"].append(xin), rec["z"].append(zz[0].tolist()), rec["v"].append(s[2][0].tolist())
    return dict(ring=ring, read=read, fired=bool(any(z[0] > 0 for z in read["z"])))


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    tunings, replay = [], []
    for beat, keep in TUNINGS:
        m = C.CapResonator(beat, keep)
        fire = lambda I: m.fires(I)[0]
        gaps = [g * C.TICK for g in range(max(4, beat // 3), 120)]                       # exactly Part C's lines
        amp = next(a * 0.02 for a in range(1, 4000) if fire(C.pulses(gaps, C.TICK, 120.0, a * 0.02)).any())
        f = fire(C.pulses(gaps, C.TICK, 120.0, C.MARGIN * amp))
        on = [g for g, x in zip(gaps, f) if x]
        saved = R["C"][f"{beat} ticks, keep {keep}"]
        assert on == saved["fires_at_ms"], (beat, keep, on, saved["fires_at_ms"])        # same answer as the episode's run
        hit, miss = on[len(on) // 2], next(g for g in gaps if g not in on and g >= 1.5 * on[-1])
        runs = []
        for gap in (hit, miss):
            x = C.pulses([gap], C.TICK, 5.0 + 2 * gap + 4 * beat * C.TICK, C.MARGIN * amp)[:, 0].tolist()
            runs.append(dict(gap_ms=gap, **record(m, x)))
        assert runs[0]["fired"] and not runs[1]["fired"]
        tunings.append(dict(beat_ticks=beat, keep=keep, beat_ms=saved["asked_ms"], leak=saved["leak"], wiring_scale=saved["wiring_scale"],
                            fires_at_ms=saved["fires_at_ms"], pulse=C.MARGIN * amp, min_gap_ms=gaps[0],
                            ring=dump(m.ring, ["in"], RING, True), read=dump(m.read, RING, READ, False)))
        replay.append(runs)
    cap, bio = R["A"]["capacitor module (5 universal neurons)"], R["A"]["bio resonator (1 neuron)"]
    OUT.write_text(json.dumps(dict(
        tick_ms=C.TICK, level=C.LEVEL, margin=C.MARGIN, pulse_ticks=round(0.5 / C.TICK), start_ticks=round(5.0 / C.TICK), tunings=tunings,
        part_a=dict(cap=cap["fires_at_ms"], bio=bio["fires_at_ms"], cap_together=cap["fires_at_gaps_under_1ms"]),
        noise={k: v for k, v in R["B"]["capacitor module (5 universal neurons)"].items()},
        cost=dict(bio=R["D"]["bio_updates_per_ms"], cap=R["D"]["capacitor_updates_per_ms"]))))
    OUT.with_suffix(".replay.json").write_text(json.dumps(dict(runs=replay)))
    print(f"-> {OUT} and resonator.replay.json")
