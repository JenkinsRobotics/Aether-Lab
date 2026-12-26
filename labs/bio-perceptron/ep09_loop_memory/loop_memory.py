"""
SPIKING FREQUENCY DEMO 9 - A LOOPING NEURON AS REWRITABLE MEMORY FOR ANOTHER LAYER

M is one bio neuron wired to itself (+1): once it fires, its own spikes keep it firing. That loop is one stored bit.

    write 1     a 40 ms burst on the SET line (+1)
    write 0     a 40 ms burst on the CLEAR line (-1, strong arm)
    read        two neurons of another layer listen to M all the time, with fixed -1 / 0 / +1 weights:
                    Y = A + B - M     M = 0: Y is  A OR B        M = 1: Y is  A AND B
                    Z = A + M  (needs both)     M = 0: Z is silent    M = 1: Z passes A through
                The stored bit changes what the layer computes, and nothing in the layer is changed to do it.

Everything runs in continuous time (no ticks). Synapses as in demo 5 (each spike fills a fraction, then it fades).

Part A  20 random writes in a row (rewrites included). After each: is M right, and are Y and Z right on all 4 inputs?
Part B  how long does it hold: write 1 once, then nothing for 5 seconds; write 0, nothing for 5 seconds.
Part C  how short can a write be: bursts of 1 to 8 spikes.

    python3 "labs/bio-perceptron/ep09_loop_memory/loop_memory.py"      # CPU, ~1 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
from bio_neuron import SPIKE_MV, BioNeuron  # noqa: E402

F64, DT = torch.float64, 0.1
CELL = BioNeuron()
ONSET, REST = CELL.onset_current()[0], CELL.rest()
TAU, K = 20.0, 0.8
U, U_CLEAR = 20.0, 60.0
ONE_HZ = 200.0
# wires: 0 SET, 1 CLEAR, 2 A, 3 B, 4 M, 5 Y, 6 Z.   rows: M, Y, Z
W = torch.tensor([[1, 0, 0, 0, 1, 0, 0],
                  [0, 0, 1, 1, -1, 0, 0],
                  [0, 0, 1, 0, 1, 0, 0]], dtype=F64)
W_CLEAR = torch.tensor([[0, -1, 0, 0, 0, 0, 0], [0] * 7, [0] * 7], dtype=F64)
BIAS = torch.tensor([ONSET - U * 0.8 * 0.5, ONSET - U * 0.8 * 0.5, ONSET - U * 0.8 * 1.5], dtype=F64)   # thresholds 0.5, 0.5, 1.5


def line(T, spans, hz=ONE_HZ):
    """a wire that fires at hz during each (start ms, end ms) span."""
    x = torch.zeros(T, dtype=F64)
    for a, b in spans:
        x[torch.arange(int(a / DT), int(b / DT), int(1000 / hz / DT))] = 1
    return x


def run(ext):
    """ext (T, 4): SET, CLEAR, A, B trains -> spikes (T, 3) of M, Y, Z."""
    V, n = torch.full((3,), REST[0], dtype=F64), torch.full((3,), REST[1], dtype=F64)
    s, z, fade = torch.zeros(7, dtype=F64), torch.zeros(3, dtype=F64), torch.exp(torch.tensor(-DT / TAU, dtype=F64))
    out = torch.zeros(len(ext), 3, dtype=F64)
    for t in range(len(ext)):
        s = s * fade
        s = s + K * (1 - s) * torch.cat([ext[t], z])
        V2, n = CELL.step(V, n, U * (W @ s) + U_CLEAR * (W_CLEAR @ s) + BIAS, DT, "exp2")
        z = ((V2 >= SPIKE_MV) & (V < SPIKE_MV)).to(F64)
        out[t], V = z, V2
    return out


def fired(out, col, a, b):
    return int(out[int(a / DT):int(b / DT), col].sum() >= 2)


def part_a(writes=20):
    torch.manual_seed(1)
    bits = torch.randint(0, 2, (writes,)).tolist()
    EP, AB = 500, [(0, 0), (0, 1), (1, 0), (1, 1)]
    T = int(writes * EP / DT)
    spans = {k: [] for k in ("set", "clear", "a", "b")}
    for e, bit in enumerate(bits):
        spans["set" if bit else "clear"].append((e * EP, e * EP + 40))
        for j, (a, b) in enumerate(AB):
            t0 = e * EP + 100 + j * 100
            if a:
                spans["a"].append((t0, t0 + 60))
            if b:
                spans["b"].append((t0, t0 + 60))
    out = run(torch.stack([line(T, spans[k]) for k in ("set", "clear", "a", "b")], 1))
    print(f"Part A - {writes} writes in a row; after each, the layer is tried on A,B = 00 01 10 11")
    print("  write  M holds   Y (OR if M = 0, AND if M = 1)   Z (A if M = 1, else silent)")
    rows, ok_all = [], True
    for e, bit in enumerate(bits):
        m = fired(out, 0, e * EP + 60, e * EP + 100)
        y = [fired(out, 1, e * EP + 100 + j * 100 + 20, e * EP + 100 + j * 100 + 60) for j in range(4)]
        z = [fired(out, 2, e * EP + 100 + j * 100 + 20, e * EP + 100 + j * 100 + 60) for j in range(4)]
        held = fired(out, 0, e * EP + 460, e * EP + 500)
        want_y = [int(a and b) if bit else int(a or b) for a, b in AB]
        want_z = [a if bit else 0 for a, b in AB]
        ok = m == bit == held and y == want_y and z == want_z
        ok_all &= ok
        rows.append({"write": bit, "M": m, "M_at_end": held, "Y": y, "Z": z, "right": ok})
        print(f"    {bit}      {m}        {' '.join(map(str, y))}   {'ok' if y == want_y else 'WRONG'}                  "
              f"{' '.join(map(str, z))}   {'ok' if z == want_z else 'WRONG'}")
    right = sum(r["right"] for r in rows)
    print(f"  {right} of {writes} writes fully right (M stored, held to the end of its 500 ms, Y and Z right on all 4 inputs)")
    return {"rows": rows, "right": right, "of": writes}


def part_b(hold_ms=5000):
    T = int((2 * hold_ms + 100) / DT)
    out = run(torch.stack([line(T, [(0, 40)]), line(T, [(hold_ms + 50, hold_ms + 90)]), torch.zeros(T, dtype=F64), torch.zeros(T, dtype=F64)], 1))
    on = out[int(100 / DT):int(hold_ms / DT), 0]
    gaps = torch.nonzero(on).flatten().diff().double() * DT
    after = int(out[int((hold_ms + 150) / DT):, 0].sum())
    R = {"hz_while_1": float(on.sum() / (hold_ms - 100) * 1000), "longest_gap_ms": float(gaps.max()), "spikes_in_5s_after_clear": after}
    print(f"Part B - written 1 once: M fires at {R['hz_while_1']:.0f} Hz for the whole {hold_ms / 1000:.0f} s (longest gap {R['longest_gap_ms']:.1f} ms). "
          f"Written 0: {after} spikes in the next {hold_ms / 1000:.0f} s.")
    assert R["longest_gap_ms"] < 20 and after == 0
    return R


def part_c():
    print("Part C - the shortest write that works (spikes in the burst, 5 ms apart)")
    R = {}
    for k in range(1, 9):
        T = int(700 / DT)
        burst = lambda t0: [(t0, t0 + 5 * k - 1)]
        out = run(torch.stack([line(T, burst(0)), line(T, burst(350)), torch.zeros(T, dtype=F64), torch.zeros(T, dtype=F64)], 1))
        R[k] = {"set": fired(out, 0, 250, 350), "cleared": 1 - fired(out, 0, 600, 700)}
        print(f"  {k} spike{'s' if k > 1 else ' '}: write 1 {'works' if R[k]['set'] else 'fails'},  write 0 {'works' if R[k]['set'] and R[k]['cleared'] else 'fails' if R[k]['set'] else '(not tested: nothing stored)'}")
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": part_a(), "B": part_b(), "C": part_c()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
