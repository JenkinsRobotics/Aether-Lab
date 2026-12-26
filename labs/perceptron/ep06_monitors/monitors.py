"""
UNIVERSAL PERCEPTRON MODULE DEMO 6 - NEURONS THAT WATCH OTHER NEURONS

The counterpart of bio demo 4 Part B, same test. The watched population is 8 standard universal-perceptron neurons
in the "spike" setting, driven by steady inputs. They go through 5 states of 300 ms (the last 60 ms of each is rest).
Three monitors listen to all 8 with weight +1. One tick = 0.25 ms.

    amount     1 neuron, "graded", slow leak (10 ms): its level follows HOW MUCH the population fires
    together   1 neuron, "steady band", fast leak (0.5 ms), high threshold: on only when most of the 8 fire IN STEP
    beat       the capacitor resonator of demo 1 (5 neurons), tuned to the beat of the last state: fires only on it

Reported per state: the amount level, and how many times per second `together` and `beat` switch on.
Then the same with noise on every neuron (population and monitors).

    python3 "labs/perceptron/ep06_monitors/monitors.py"      # CPU, ~2 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / "ep01_capacitor_resonator")]
from board import Board  # noqa: E402
from capacitor_resonator import CapResonator  # noqa: E402

TICK, SEG, REST = 0.25, int(300 / 0.25), int(60 / 0.25)
STATES = ["quiet", "3 of 8 fire, out of step", "8 fire, out of step", "8 fire in step", "8 fire in step, faster"]
NOISE = (0.0, 0.11, 0.22, 0.44, 0.89)
SLOW, FAST = 2.26, 3.28              # steady inputs that make a neuron fire near 170 Hz and near 280 Hz
BEAT_TICKS = 14                      # the beat of the last state, in ticks (measured: 280 Hz = 14.3 ticks)
BEAT_GAIN = 0.075                    # how strongly one watched spike pushes the resonator: one volley of 8 alone must not
                                     # fire it (at 0.2 it fired on every volley, at any beat)


def drives():
    """(T, 8) steady input per watched neuron."""
    d = torch.zeros(5 * SEG, 8, dtype=torch.float64)
    for k in range(8):
        late, lvl = k * 3, SLOW * (1 + 0.01 * k)                              # out of step: staggered starts, slightly different inputs
        if k < 3:
            d[SEG + late:2 * SEG - REST, k] = lvl
        d[2 * SEG + late:3 * SEG - REST, k] = lvl
    d[3 * SEG:4 * SEG - REST] = SLOW                                          # in step: one input, switched on for all at once
    d[4 * SEG:5 * SEG - REST] = FAST
    return d


def boards():
    """-> the watched population, the amount monitor, the together monitor (all started), and the beat resonator."""
    pop = Board([f"d{i}" for i in range(8)], {f"p{i}": dict(w={f"d{i}": 1}, tau=40.0) for i in range(8)}, out="spike", s_in=1.0).start(1)
    ins = [f"p{i}" for i in range(8)]
    amount = Board(ins, {"amount": dict(w={k: 1 for k in ins}, thr=0.0, tau=40.0)}, out="graded", s_in=1.0).start(1)
    tog = Board(ins, {"together": dict(w={k: 1 for k in ins}, thr=2.4, tau=2.0)}, s_in=1.0).start(1)     # 2.4: 6 of 8 in one tick
    return pop, amount, tog, CapResonator(BEAT_TICKS)


def run(noise=0.0):
    d = drives()
    pop, amount, tog, res = boards()
    ins = pop.names
    st, st2 = tuple(s.double() for s in res.ring.init(1)), tuple(s.double() for s in res.read.init(1))
    sig = noise * (1 / TICK) ** 0.5                                           # the noise level is per ms
    T = len(d)
    spikes, lvl, tg, bt = torch.zeros(T, 8), torch.zeros(T), torch.zeros(T), torch.zeros(T)
    with torch.no_grad():
        for t in range(T):
            z = pop.tick({f"d{i}": float(d[t, i]) for i in range(8)}, sig)
            x = {k: z[k] for k in ins}
            spikes[t] = torch.stack([z[k][0] for k in ins])
            lvl[t] = amount.tick(x, sig)["amount"][0]
            tg[t] = tog.tick(x, sig)["together"][0] > 0
            ring, st = res.ring(spikes[t].sum().double().view(1, 1) * BEAT_GAIN + sig * torch.randn(1, 1, dtype=torch.float64) * (1 - res.a), st)
            out, st2 = res.read(ring, st2)
            bt[t] = out[0, 0] > 0
    sec = SEG * TICK / 1000
    seg = lambda v, f: [f(v[i * SEG:(i + 1) * SEG]) for i in range(5)]
    edges = lambda v: float(((v[1:] > 0) & (v[:-1] == 0)).sum() / sec)
    return {"watched_hz_each": seg(spikes, lambda v: float(v.sum() / 8 / sec)), "amount_level": seg(lvl, lambda v: float(v[:SEG - REST].mean())),
            "together_per_s": seg(tg, edges), "beat_per_s": seg(bt, edges),
            # are the watched neurons really in step? share of the ticks with any spike on which at least 6 of the 8 fire
            "watched_in_step": seg(spikes, lambda v: float((v.sum(1) >= 6).sum() / (v.sum(1) > 0).sum().clamp(min=1)))}


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {}
    for s in NOISE:
        torch.manual_seed(0)
        R[s] = run(s)
        if s == 0:
            print("no noise:                         " + "   ".join(f"state {i}" for i in range(5)) + "      states: " + "; ".join(f"{i} {n}" for i, n in enumerate(STATES)))
            for k, v in R[s].items():
                print(f"  {k:30s}" + "   ".join(f"{x:7.1f}" for x in v))
            print("with noise on every neuron:   together per s: out of step (should be 0) / in step      beat per s: wrong beat (should be 0) / right beat"
                  "      watched neurons truly in step (states 3, 4)")
        print(f"  noise {s:4.2f}:                     {R[s]['together_per_s'][2]:6.0f} / {R[s]['together_per_s'][3]:6.0f}"
              f"                                 {R[s]['beat_per_s'][3]:6.0f} / {R[s]['beat_per_s'][4]:6.0f}"
              f"                      {100 * R[s]['watched_in_step'][3]:3.0f}% / {100 * R[s]['watched_in_step'][4]:3.0f}%")
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
