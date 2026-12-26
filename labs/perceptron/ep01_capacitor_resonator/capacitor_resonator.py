"""
UNIVERSAL PERCEPTRON MODULE DEMO 1 - A RESONATOR BUILT FROM THE STANDARD UNIVERSAL PERCEPTRON

The bio membrane's resonator setting fires only when pulses arrive at its own beat. Can the same job be done by
standard universal-perceptron neurons (labs/neuron/universal_neuron.py), more robustly and cheaper?

One neuron's capacitor arms are not enough: their response only adds up, so pulses close together always score
highest (checked while building this). Ringing needs a LOOP. The module is 5 universal neurons, all weights -1 / 0 / +1:

    ring     4 neurons, setting "graded" (leaky charge, decimal out, no spikes), wired to each other:
             A is pushed by the input and held back by B (-1);  B is pushed by A (+1).
             Charge passes A -> B -> back to A with the sign turned, so it swings back and forth and dies away.
             Each of A and B is a pair (one neuron for the positive half, one for the negative), because a graded
             output cannot go below 0.
    reader   1 neuron, setting "spike": +1 from A, fires when the swing is big enough.

Two knobs set it, by formula (no search): the leak `a` of the ring neurons and the scale `g` of their wiring.
    beat   = 360 / atan((1 - a) g / a) ticks per swing          share of a swing that survives one tick: a / cos(angle)
    The module is set by the beat and by how much of a swing should survive one whole beat (default 0.54).
One tick = 0.25 ms here, so 12 ticks = a 3 ms beat, the bio resonator's (2.98 ms at resting input 14.0).

Both are given the same test: 3 pulses of 0.5 ms, pulse size = 1.1 x the smallest that fires at the best gap (the
project's own margin, modules.py MARGIN).
Part A  which gaps fire. The pulse size is set from SEPARATE pulses (gaps of 1 ms and up); under 1 ms the 0.5 ms
        pulses run together into one bigger pulse, and that case is reported on its own.
Part B  noise: a random current on the input all the time, sized as a fraction of the pulse. Hits at the right gap,
        false alarms at wrong gaps and with no pulses at all.
Part C  retuning: the capacitor module set to other beats and sharpness from the formula.
Part D  cost per ms of neuron time.

    python3 "labs/perceptron/ep01_capacitor_resonator/capacitor_resonator.py"      # CPU, ~3 min
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import universal_neuron as U  # noqa: E402
from bio_neuron import BioNeuron  # noqa: E402

TICK = 0.25                          # ms per tick of the capacitor module
MARGIN = 1.1
BIO, BIO_REST, BIO_DT = BioNeuron(V_n=-45.0, E_L=-78.0), 14.0, 0.005       # the project's resonator, Euler as in bio_pattern_hebbian.py
GAPS = [g * 0.25 for g in range(1, 37)]                                    # 0.25 ... 9 ms
LEVEL = 1.0                          # the reader fires when A's charge passes this


class CapResonator:
    def __init__(self, beat_ticks=12, keep=0.95 ** 12):
        """beat_ticks: ticks per swing. keep: how much of a swing survives one whole beat (closer to 1 = sharper)."""
        ang = 2 * math.pi / beat_ticks
        a = keep ** (1 / beat_ticks) * math.cos(ang)                            # the ring neurons' leak
        g = a * math.tan(ang) / (1 - a)                      # the scale of the ring's wiring
        self.a, self.g = a, g
        ring = U.Universal(1, 4, out="graded", taus=(0,), memory=True, rec=True)       # A+, A-, B+, B-
        read = U.Universal(4, 1, out="spike", taus=(0,), memory=False, rec=False)
        with torch.no_grad():
            ring.alpha.fill_(math.log(a / (1 - a)))          # leak a
            ring.theta.fill_(-30.0)                          # threshold 0: the output is the charge itself (when positive)
            ring.win.bias.zero_()
            # the trinary rule gives every non-zero weight the size mean|w|, so the numbers below only set that size
            s_in = 1 / (1 - a)                               # a unit pulse lifts A's charge by exactly 1
            ring.win.parametrizations.weight.original.copy_(torch.tensor([[1.0], [-1.0], [0.0], [0.0]]) * s_in * 2)
            sign = torch.tensor([[0, 0, -1, 1], [0, 0, 1, -1], [1, -1, 0, 0], [-1, 1, 0, 0]], dtype=torch.float32)
            ring.wrec.parametrizations.weight.original.copy_(sign * g * 2)
            read.win.parametrizations.weight.original.copy_(torch.tensor([[4.0, 0.0, 0.0, 0.0]]))      # +1 from A+
            read.win.bias.fill_(1.0 - LEVEL)                 # the spike rule fires above 1
        self.ring, self.read = ring.double(), read.double()
        assert set(ring.win.weight.sign().flatten().tolist()) <= {-1.0, 0.0, 1.0}

    @torch.no_grad()
    def fires(self, x):
        """x (T, B) input per tick -> did the reader fire? (B,), and A's charge over time (T, B)."""
        B = x.shape[1]
        st, st2 = self.ring.init(B), self.read.init(B)
        st, st2 = tuple(s.double() for s in st), tuple(s.double() for s in st2)
        fired, swing = torch.zeros(B, dtype=torch.bool), []
        for t in range(len(x)):
            z, st = self.ring(x[t][:, None], st)
            out, st2 = self.read(z, st2)
            fired |= out[:, 0] > 0
            swing.append(z[:, 0] - z[:, 1])
        return fired, torch.stack(swing)


def pulses(gaps_ms, dt, total_ms, amp, n=3, width=0.5, start=5.0):
    """(T, B) current: n pulses of `amp` (per batch row or one number), `width` ms wide, each row's gap apart."""
    T, w = int(total_ms / dt), max(1, int(round(width / dt)))
    I = torch.zeros(T, len(gaps_ms), dtype=torch.float64)
    amp = torch.as_tensor(amp, dtype=torch.float64).expand(len(gaps_ms))
    for b, g in enumerate(gaps_ms):
        for k in range(n):
            t0 = int(round((start + k * g) / dt))
            I[t0:t0 + w, b] += amp[b]
    return I


def noise(shape, sigma, dt):
    """a random current whose standard deviation is sigma when averaged over 1 ms."""
    return sigma * (1 / dt) ** 0.5 * torch.randn(shape, dtype=torch.float64) if sigma else 0.0


def bio_fires(I):
    V0, n0 = BIO.rest(BIO_REST)
    return BIO.run(I + BIO_REST, BIO_DT, "euler", V0, n0)[1].any(0)


MODELS = {"bio resonator (1 neuron)": (lambda I: bio_fires(I), BIO_DT),
          "capacitor module (5 universal neurons)": (lambda I, m=CapResonator(): m.fires(I)[0], TICK)}


def smallest_pulse(fire, dt, total=60.0):
    """the smallest pulse size that fires at any gap of separate pulses (1 ms and up: closer than that, 0.5 ms pulses
    run together into one bigger pulse), and the gap it fires at."""
    apart = [g for g in GAPS if g >= 1.0]
    for amp in [a * 0.05 for a in range(1, 4000)]:
        f = fire(pulses(apart, dt, total, amp))
        if f.any():
            return amp, [g for g, x in zip(apart, f) if x]
    raise RuntimeError("never fires")


def part_a():
    print("Part A - 3 pulses, pulse size 1.1 x the smallest that fires; which gaps fire (# = fires, 0.25 ms per character)")
    R = {}
    for name, (fire, dt) in MODELS.items():
        amp, best = smallest_pulse(fire, dt)
        f = fire(pulses(GAPS, dt, 60.0, MARGIN * amp))
        on = [g for g, x in zip(GAPS, f) if x and g >= 1.0]
        close = [g for g, x in zip(GAPS, f) if x and g < 1.0]
        R[name] = {"smallest_pulse": amp, "best_gap_ms": best, "fires_at_ms": on, "fires_at_gaps_under_1ms": close}
        print(f"  {name:40s} 0.25 ms {''.join('#' if x else '.' for x in f)} 9 ms   separate pulses fire at: {', '.join(f'{g:.2f}' for g in on)} ms;"
              f"  pulses run together (under 1 ms): {'fires at ' + ', '.join(f'{g:.2f}' for g in close) if close else 'silent'}")
    return R


def part_b(RA, trials=200):
    print(f"Part B - noise on the input the whole time (size = a fraction of the pulse, averaged over 1 ms); {trials} trials each")
    print(f"  {'':40s} noise   right gap   half gap   1.5 x gap   2 x gap   no pulses")
    R = {}
    for name, (fire, dt) in MODELS.items():
        amp = MARGIN * RA[name]["smallest_pulse"]
        best = RA[name]["best_gap_ms"][len(RA[name]["best_gap_ms"]) // 2]
        R[name] = {}
        for frac in (0.0, 0.05, 0.1, 0.2, 0.4):
            torch.manual_seed(0)
            row = {}
            for label, gap, a in (("right gap", best, amp), ("half gap", best / 2, amp), ("1.5 x gap", best * 1.5, amp),
                                  ("2 x gap", best * 2, amp), ("no pulses", best, 0.0)):
                I = pulses([gap] * trials, dt, 60.0, a)
                row[label] = float(fire(I + noise(I.shape, frac * amp / 2, dt)).double().mean())     # a 0.5 ms pulse averages amp / 2 over 1 ms
            R[name][frac] = row
            print(f"  {name:40s} {frac:4.2f}   " + "   ".join(f"{100 * v:7.1f}%" for v in row.values()))
    return R


def part_c():
    print("Part C - the capacitor module retuned from the formula (pulse size 1.1 x smallest, as before)")
    R = {}
    for beat, keep in ((8, 0.54), (12, 0.3), (12, 0.54), (12, 0.8), (24, 0.54), (48, 0.54), (120, 0.54)):
        m = CapResonator(beat, keep)
        fire = lambda I: m.fires(I)[0]
        gaps = [g * TICK for g in range(max(4, beat // 3), 120)]             # separate pulses: at least a third of a beat apart
        amp = next(a * 0.02 for a in range(1, 4000) if fire(pulses(gaps, TICK, 120.0, a * 0.02)).any())
        f = fire(pulses(gaps, TICK, 120.0, MARGIN * amp))
        on = [g for g, x in zip(gaps, f) if x]
        R[f"{beat} ticks, keep {keep}"] = {"leak": m.a, "wiring_scale": m.g, "asked_ms": beat * TICK, "fires_at_ms": on}
        print(f"  asked for a {beat * TICK:5.2f} ms beat, keep {keep}: leak {m.a:.3f}, wiring scale {m.g:.2f}   fires at gaps (ms): {', '.join(f'{g:.2f}' for g in on)}")
    return R


def part_d():
    I = pulses([3.0] * 1000, BIO_DT, 60.0, 5.0)
    t0 = time.time()
    bio_fires(I)
    bio = (time.time() - t0) / 1000 / 60.0
    m = CapResonator()
    I = pulses([3.0] * 1000, TICK, 60.0, 5.0)
    t0 = time.time()
    m.fires(I)
    cap = (time.time() - t0) / 1000 / 60.0
    R = {"bio_updates_per_ms": int(1 / BIO_DT), "capacitor_updates_per_ms": int(5 / TICK),
         "bio_seconds_per_neuron_ms": bio, "capacitor_seconds_per_module_ms": cap}
    print(f"Part D - per ms of neuron time:  bio resonator {R['bio_updates_per_ms']} membrane steps (2 sigmoids each), {1e6 * bio:.2f} microseconds here;  "
          f"capacitor module {R['capacitor_updates_per_ms']} neuron updates (adds and one multiply each), {1e6 * cap:.2f} microseconds here")
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    A = part_a()
    R = {"A": A, "B": part_b(A), "C": part_c(), "D": part_d()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
