"""
UNIVERSAL PERCEPTRON MODULE DEMO 7 - THE RESONATOR TAG, CAPACITOR MODULE AGAINST BIO RESONATOR

labs/neuron/bio_pattern_hebbian.py stores 50 random patterns of a 64-input array, one bio resonator per
pattern, learned in one exposure: +1 synapse from every input that fired, -1 from every input that stayed quiet. A cue
is played 3 times as 0.5 ms pulses; a resonator fires only for its own pattern at its own beat.

Here that test (its Part B) is run twice, the same way: on the bio resonator, and on demo 1's capacitor resonator
(5 standard universal-perceptron neurons). The synapses, the patterns and the cues are identical; only the resonator
differs. As in the original, each resonator's pulse size is A = C / (k - tolerance - 0.4): k = the pattern's number
of 1s, C = the push x pulse size that just fires that kind of resonator at its beat (measured once).

    hit           the cue's own resonator fires
    false alarm   any OTHER resonator fires
Cues: the stored pattern exact, with 1 / 2 / 4 bits flipped, and exact but at the wrong beat (4.5 ms).
New here: noise on the input the whole time, as a fraction of the full pattern's pulse (averaged over 1 ms).

    python3 "labs/perceptron/ep07_resonator_tag/resonator_tag.py"      # CPU, ~15 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path[:0] = [str(HERE.parent / "ep01_capacitor_resonator"), str(NEURON)]
import bio_neuron as BN  # noqa: E402
import bio_pattern_hebbian as BH  # noqa: E402
from capacitor_resonator import TICK, CapResonator  # noqa: E402

NOISE = (0.0, 0.01, 0.02, 0.05, 0.1)
F64 = torch.float64


def bio_fires(push, gap, sigma=0.0, total=50.0):
    """as bio_pattern_hebbian.fires, with a random current of standard deviation sigma (averaged over 1 ms) added."""
    n, T, dt = len(push), int(total / BH.DT), BH.DT
    on = torch.zeros(T, dtype=F64)
    for k in range(3):
        t0 = int(round((5 + k * gap) / dt))
        on[t0:t0 + int(round(BH.W / dt))] = 1
    V0, n0 = BH.CELL.rest(BH.REST)
    V, n_ = torch.full((n,), V0, dtype=F64), torch.full((n,), n0, dtype=F64)
    spiked = torch.zeros(n, dtype=torch.bool)
    for t in range(T):
        I = BH.REST + on[t] * push + (sigma * (1 / dt) ** 0.5 * torch.randn(n, dtype=F64) if sigma else 0.0)
        Vn, n_ = BH.CELL.step(V, n_, I, dt, "euler")
        spiked |= (Vn >= BN.SPIKE_MV) & (V < BN.SPIKE_MV)
        V = Vn
    return spiked


CAP = CapResonator()


def cap_fires(push, gap, sigma=0.0, total=50.0):
    T = int(total / TICK)
    on = torch.zeros(T, dtype=F64)
    for k in range(3):
        t0 = int(round((5 + k * gap) / TICK))
        on[t0:t0 + int(round(BH.W / TICK))] = 1
    x = on[:, None] * push[None] + (sigma * (1 / TICK) ** 0.5 * torch.randn(T, len(push), dtype=F64) if sigma else 0.0)
    return CAP.fires(x)[0]


MODELS = {"bio resonator (1 neuron each)": (bio_fires, BH.RING), "capacitor module (5 universal neurons each)": (cap_fires, 3.0)}


def constant(fire, ring):
    lo, hi = 0.0, 100.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if bool(fire(torch.tensor([mid], dtype=F64), ring)[0]) else (mid, hi)
    return hi


def stored(C, tol, n_in=64, P=50):
    """-> the generator (the cues go on drawing from it), the P stored patterns, their one-shot synapses (+1 fired,
    -1 quiet), and each resonator's pulse size."""
    g = torch.Generator().manual_seed(0)
    pats = (torch.rand(P, n_in, generator=g) < 0.5).double()
    Wt, k = BH.hebbian(pats), pats.sum(1)
    return g, pats, Wt, C / (k - tol - 0.4)


def test(fire, ring, C, tol, frac, n_in=64, P=50):
    g, pats, Wt, A = stored(C, tol, n_in, P)
    torch.manual_seed(0)
    rows = {}
    for name, flips, gap in (("exact", 0, ring), ("1 bit off", 1, ring), ("2 bits off", 2, ring), ("4 bits off", 4, ring), ("exact, wrong beat", 0, 4.5)):
        cues = pats.clone()
        for i in range(P):
            idx = torch.randperm(n_in, generator=g)[:flips]
            cues[i, idx] = 1 - cues[i, idx]
        f = fire(((cues @ Wt.T) * A[None]).flatten(), gap, frac * C / 2).view(P, P)        # a 0.5 ms pulse of C averages C / 2 over 1 ms
        rows[name] = {"hit": float(f.diagonal().double().mean()),
                      "false_alarm": float((f.sum(1) - f.diagonal().long()).clamp(max=1).double().mean())}
    return rows


if __name__ == "__main__":
    torch.set_num_threads(4)
    R = {}
    for name, (fire, ring) in MODELS.items():
        C = constant(fire, ring)
        R[name] = {"C": C}
        print(f"{name}: constant C = {C:.2f}, beat {ring} ms.   own resonator fires % / any other fires %")
        print(f"  {'tolerance':9s} {'noise':5s}   exact       1 bit off   2 bits off  4 bits off  exact, wrong beat")
        for tol in (0, 2):
            for frac in NOISE:
                rows = test(fire, ring, C, tol, frac)
                R[name][f"tolerance {tol}, noise {frac}"] = rows
                print(f"  {tol:9d} {frac:5.2f}   " + "  ".join(f"{100 * r['hit']:3.0f} / {100 * r['false_alarm']:3.0f}  " for r in rows.values()), flush=True)
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
