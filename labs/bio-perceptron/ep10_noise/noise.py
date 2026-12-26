"""
SPIKING FREQUENCY DEMO 10 - DO DEMOS 1-9 SURVIVE NOISE?

Demos 1-9 used perfectly regular spike trains and noiseless membranes. Here the same demo code is rerun, unchanged,
with two kinds of noise, and each demo's headline number is measured again.

    membrane noise   every neuron, every step, gets a random extra current. Level s = its standard deviation when
                     averaged over 1 ms, in the same units as the input current (the neuron starts firing at 4.5).
                     It is added inside BioNeuron.step, so it reaches every neuron of every demo.
    irregular input  input spikes arrive at random moments (Poisson) with the same mean frequency, instead of
                     evenly spaced. Only demos 1, 2 and 6 have frequency-coded inputs to make irregular.

The asserts inside demos 1-9 are switched off for this run (python -O), so a demo that breaks is measured, not stopped.

    python3 "labs/bio-perceptron/ep10_noise/noise.py"      # CPU, ~15 min
"""
import contextlib
import io
import itertools
import json
import os
import sys
from pathlib import Path

if __debug__ and __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, "-O", *sys.argv])

import torch

HERE = Path(__file__).resolve().parent
for d in sorted(HERE.parent.glob("ep0[1-9]_*")):
    sys.path.insert(0, str(d))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import bio_neuron  # noqa: E402
import circuits as CI  # noqa: E402
import loop_memory  # noqa: E402
import resonance_monitor  # noqa: E402
import sequence_ring  # noqa: E402
import spiking_circuits  # noqa: E402
import spiking_logic  # noqa: E402
import spiking_perceptron as S  # noqa: E402
import sync  # noqa: E402
import train_spiking  # noqa: E402
import two_state  # noqa: E402

LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0)
NOISE = {"s": 0.0, "inside": False}
_step = bio_neuron.BioNeuron.step


def noisy_step(self, V, n, I, dt, method="exp"):
    if NOISE["s"] == 0 or NOISE["inside"] or dt == float("inf"):
        return _step(self, V, n, I, dt, method)
    NOISE["inside"] = True                                   # the half step inside "exp2" reuses this step's noise
    try:
        return _step(self, V, n, I + NOISE["s"] * (1 / dt) ** 0.5 * torch.randn_like(V), dt, method)
    finally:
        NOISE["inside"] = False


bio_neuron.BioNeuron.step = noisy_step
_trains = S.trains


def irregular_trains(hz, ms, start=None):
    T = int(ms / S.DT)
    hz = torch.as_tensor(hz, dtype=S.F64)
    hz = hz.expand(T, *hz.shape) if hz.dim() == 2 else hz
    return (torch.rand(hz.shape, dtype=S.F64) < hz * S.DT / 1000).to(S.F64)


def quiet(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


# ---- one headline measurement per demo: each returns {label: number} ----
def d1():
    c = quiet(S.part_c)
    want = {"OR": [0, 1, 1, 1], "AND": [0, 0, 0, 1], "A and not B": [0, 0, 1, 0]}
    rows = sum(int((h > 0) == bool(w)) for g in want for h, w in zip(c[g], want[g]))
    return {"1 frequency follows relu (correlation)": quiet(S.part_b)["correlation"], "1 gate rows right, of 12": rows}


def d2():
    a = quiet(spiking_logic.part_a)
    return {"2 gates one neuron makes, of 16": len(a["spiking neuron, either synapse"]),
            "2 XOR by over-drive, % of timings": 100 * quiet(spiking_logic.part_b)["over-drive (strong synapse)"]["all four rows right"],
            "2 selector picks the right destination, %": 100 * quiet(spiking_logic.part_d)["all"]}


def d3():
    B = spiking_circuits.SpikeBoard
    right = total = 0
    gates = {"NOT": (CI.NOT, 1, lambda a: 1 - a), "AND": (CI.AND, 2, lambda a, b: a & b), "OR": (CI.OR, 2, lambda a, b: a | b),
             "NAND": (CI.NAND, 2, lambda a, b: 1 - (a & b)), "NOR": (CI.NOR, 2, lambda a, b: 1 - (a | b)), "XOR": (CI.XOR, 2, lambda a, b: a ^ b)}
    for fn, k, truth in gates.values():
        c = B()
        fn(c, "g", *["x0", "x1"][:k])
        for xs in itertools.product((0, 1), repeat=k):
            right += c.settle({f"x{i}": v for i, v in enumerate(xs)}, 3)["g"] == truth(*xs)
            total += 1
    c = B()
    s, co = CI.full_adder(c, "fa", "a", "b", "ci")
    for a, b, ci in itertools.product((0, 1), repeat=3):
        st = c.settle({"a": a, "b": b, "ci": ci}, 6)
        right += st[s] + 2 * st[co] == a + b + ci
        total += 1
    c = B()
    q = CI.latch(c, "q", "S", "R")
    for (S_, R_), want in (((1, 0), 1), ((0, 0), 1), ((0, 0), 1), ((0, 1), 0), ((0, 0), 0), ((1, 0), 1), ((1, 1), 1)):
        right += c.tick({"S": S_, "R": R_})[q] == want
        total += 1
    return {f"3 circuit cases right (gates, full adder, latch), of {total}": int(right)}


def d4():
    r = quiet(resonance_monitor.part_b)
    return {"4 'together' Hz: out of step (should be 0)": r["together"][2], "4 'together' Hz: in step": r["together"][3],
            "4 'rhythm' Hz: wrong beat (should be 0)": r["rhythm"][3], "4 'rhythm' Hz: right beat": r["rhythm"][4]}


def d5():
    r = quiet(sequence_ring.part_b)[:10]                     # the 10 controller frequencies that work without noise
    return {"5 ring speeds that stay in order, of 10": sum(x["in_order"] and x["steps"] > 0 for x in r)}


def d7():
    r = quiet(two_state.part_a)
    band = [k for h, k in zip(r["hold"], r["kind"]) if 1.0 <= h <= 4.5]
    return {"7 holding currents that still remember, of 15": sum(k == "memory" for k in band)}


def d8():
    out = sync.run("pacemaker +1, 205 Hz")[int(600 / sync.DT):]
    i = sync.STRENGTH.index(32.0)
    pairs = [sync.together(out[:, i, a], out[:, i, 4 + b])[0] for a in range(4) for b in range(4)]
    return {"8 A and B fire together (pacemaker 208 Hz, strength 32), %": 100 * sum(pairs) / 16}


def d9():
    r = {"9 memory writes fully right, of 20": quiet(loop_memory.part_a)["right"]}
    try:
        b = quiet(loop_memory.part_b)
        r["9 longest gap while holding a 1 for 5 s, ms"] = b["longest_gap_ms"]
        r["9 spikes in 5 s after writing 0 (should be 0)"] = b["spikes_in_5s_after_clear"]
    except Exception as e:                                   # the bit was lost before it could be measured
        r["9 longest gap while holding a 1 for 5 s, ms"] = f"lost ({type(e).__name__})"
    return r


def d6(nets):
    def m(**kw):
        counts, _, who, _ = train_spiking.run_spikes(nets["spiking"], nets["X"], **kw)
        def acc(i):
            c = counts[i]
            return 100 * float(((c.argmax(1) == nets["y"]) & ((c == c.max(1).values[:, None]).sum(1) == 1)).double().mean())
        return acc(train_spiking.LISTEN.index(20)), acc(train_spiking.LISTEN.index(100)), 100 * float((who == nets["y"]).double().mean())
    a20, a100, first = m()
    return {"6 digits right, listen 20 ms, %": a20, "6 digits right, listen 100 ms, %": a100, "6 digits right, first spike, %": first}, m


def main():
    import digits_data as A
    (X, y), _, (Xt, yt) = A.mnist_splits()
    curve = train_spiking.measure_curve()                    # training is done without noise
    torch.manual_seed(0)
    nets = {"spiking": train_spiking.train(train_spiking.Net(True, curve), X, y), "X": Xt[:500], "y": yt[:500]}
    R = {}
    for s in LEVELS:
        NOISE["s"] = s
        torch.manual_seed(0)
        row = {}
        for fn in (d1, d2, d3, d4, d5, d7, d8, d9):
            try:
                row.update(fn())
            except Exception as e:
                row[f"{fn.__name__[1:]} CRASHED"] = f"{type(e).__name__}: {e}"[:60]
            print(f"  noise {s}: {fn.__name__} done", flush=True)
        with torch.no_grad():
            r6, m = d6(nets)
        row.update(r6)
        R[f"membrane noise {s}"] = row
    NOISE["s"] = 0.0
    torch.manual_seed(0)
    S.trains = irregular_trains
    row = {}
    for fn in (d1, d2):
        row.update(fn())
    S.trains = _trains
    with torch.no_grad():
        a20, a100, first = m(irregular=True)
    row.update({"6 digits right, listen 20 ms, %": a20, "6 digits right, listen 100 ms, %": a100, "6 digits right, first spike, %": first})
    R["irregular input"] = row
    cols = list(R)
    labels = sorted({k for r in R.values() for k in r})
    print(f"\n{'':62s}" + "".join(f"{c.replace('membrane noise ', 's = '):>12s}"[:12] + " " for c in cols))
    for k in labels:
        cells = [R[c].get(k, "") for c in cols]
        print(f"{k:62s}" + "".join(f"{(f'{v:.3g}' if isinstance(v, float) else str(v)):>12s} " for v in cells))
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")


if __name__ == "__main__":
    torch.set_num_threads(4)
    main()
