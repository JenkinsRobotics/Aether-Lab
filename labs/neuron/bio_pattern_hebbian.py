"""
JR-BIO RESONATOR MEMORY, HEBBIAN ONE-SHOT (memory track, Mk0). Each memory is ONE resonator. Learning = one exposure:
while the pattern plays and the resonator is "taught" (it is the one meant to hold it), every input that FIRES gets a +1
synapse and every input that stays QUIET gets -1 ("fire together, wire together"; the -1s are the inputs that must be
quiet). Then the resonator's pulse size is scaled to its new synapses (synaptic scaling, homeostasis):
    A = C / (k - t - 0.4)      k = the pattern's 1s (its full push), t = the tolerance in bits, C = the push x pulse size
                               this neuron needs to fire on 3 pulses at its ring (measured once, a property of the cell)
so the stored pattern (push k) fires it, and anything more than t bits away (push <= k - t - 1) does not.
Neuron: bio_neuron.py resonator setting (V_n -45, E_L -78), resting input 14.0, ring ~2.98 ms. A cue = the pattern
played 3 times as 0.5 ms pulses; scored with the exact integrator (Euler, dt 0.005 ms): did it spike?

  A  8-input array, the 4 targets of bio_pattern_learn.py, t = 0: every resonator x 256 patterns x 6 rhythms.
  B  64-input array, 50 random patterns stored (half the inputs on), 50 resonators. Cues: each stored pattern with
     0 / 1 / 2 / 4 bits flipped at the ring rhythm, and with 0 bits flipped at a wrong rhythm (4.5 ms). Tolerance
     t = 0, 1, 2. Measured: hits (its own resonator fires) and false alarms (any other resonator fires).

    python3 bio_pattern_hebbian.py
"""
import json
from pathlib import Path

import torch

import bio_neuron as B

OUT = Path(__file__).resolve().parent / "artifacts" / "bio_pattern_hebbian.json"
KNOBS, REST, DT, W = dict(V_n=-45.0, E_L=-78.0), 14.0, 0.005, 0.5
GAPS, RING = [1.5, 2.25, 2.98, 4.5, 6.0, 9.0], 2.98
CELL = B.BioNeuron(**KNOBS)


def hebbian(pattern):
    """one exposure -> synapses: +1 where the input fired, -1 where it stayed quiet."""
    return pattern * 2 - 1


def fires(push, gaps, total=50.0):
    """push (n,) = A x (w . cue), gaps (n,) ms: 3 pulses from 5 ms -> did each spike?"""
    n, T = len(push), int(total / DT)
    on = torch.zeros(T, n, dtype=torch.float64)
    for b, g in enumerate(gaps.tolist()):
        for k in range(3):
            t0 = int(round((5 + k * g) / DT))
            on[t0:t0 + int(round(W / DT)), b] = 1
    V0, n0 = CELL.rest(REST)
    V, n_ = torch.full((n,), V0, dtype=torch.float64), torch.full((n,), n0, dtype=torch.float64)
    spiked = torch.zeros(n, dtype=torch.bool)
    for t in range(T):
        Vn, n_ = CELL.step(V, n_, REST + on[t] * push, DT, "euler")
        spiked |= (Vn >= B.SPIKE_MV) & (V < B.SPIKE_MV)
        V = Vn
    return spiked


def cell_constant():
    """C: the push x pulse size that fires this resonator on 3 pulses at its ring (bisection on a push of 5)."""
    lo, hi = 0.0, 20.0
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if bool(fires(torch.tensor([5.0 * mid], dtype=torch.float64), torch.tensor([RING]))[0]) else (mid, hi)
    return 5.0 * hi


def part_a(C):
    targets = ["11011001", "10100110", "11110000", "00111011"]
    pats = torch.tensor([[int(c) for c in f"{i:08b}"] for i in range(256)], dtype=torch.float64)
    out = {}
    for t in targets:
        p = torch.tensor([int(c) for c in t], dtype=torch.float64)
        w, k = hebbian(p), float(p.sum())
        A = C / (k - 0.4)
        push = (pats @ w).repeat_interleave(len(GAPS)) * A
        f = fires(push, torch.tensor(GAPS * 256, dtype=torch.float64)).view(256, len(GAPS))
        own = bool(f[int(t, 2), GAPS.index(RING)])
        wrong = int(f.sum()) - int(own)
        syn = "".join("+" if v > 0 else "-" for v in w)
        out[t] = {"synapses": syn, "fires_on_its_ring": own, "wrong_cases_fired": wrong}
        print(f"  A  target {t}  learned in one exposure: {syn}  fires on its ring: {'YES' if own else 'no'}  wrong cases fired: {wrong} of 1535")
    return out


def part_b(C, n_in=64, P=50):
    g = torch.Generator().manual_seed(0)
    pats = (torch.rand(P, n_in, generator=g) < 0.5).double()
    Wt = hebbian(pats)                                                        # (P, n_in): one resonator per memory
    k = pats.sum(1)
    out = {}
    for tol in (0, 1, 2):
        A = C / (k - tol - 0.4)
        rows = {}
        for name, flips, gap in (("exact", 0, RING), ("1 bit off", 1, RING), ("2 bits off", 2, RING), ("4 bits off", 4, RING),
                                 ("exact, wrong rhythm", 0, 4.5)):
            cues = pats.clone()
            for i in range(P):                                                # flip `flips` random bits of each cue
                idx = torch.randperm(n_in, generator=g)[:flips]
                cues[i, idx] = 1 - cues[i, idx]
            push = (cues @ Wt.T) * A[None]                                    # (cue, resonator)
            f = fires(push.flatten(), torch.full((P * P,), gap, dtype=torch.float64)).view(P, P)
            hits = float(f.diagonal().double().mean())
            false = float((f.sum(1) - f.diagonal().long()).clamp(max=1).double().mean())   # cues where ANY other fired
            rows[name] = {"hit": hits, "false_alarm": false}
        out[f"tolerance {tol}"] = rows
        print(f"  B  64 inputs, {P} memories, tolerance {tol} bit(s):  " + "  ".join(
            f"{n}: hit {100 * r['hit']:.0f}% / false {100 * r['false_alarm']:.0f}%" for n, r in rows.items()), flush=True)
    return out


def main():
    torch.set_num_threads(8)
    C = cell_constant()
    print(f"cell constant C = {C:.2f} (push x pulse size that fires it on 3 pulses at its {RING} ms ring)")
    R = {"protocol": __doc__.split("\n\n")[1].strip(), "C": C, "A": part_a(C), "B": part_b(C)}
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps(R, indent=1))


if __name__ == "__main__":
    main()
