"""
SPIKING FREQUENCY DEMO 2 - SPIKING LOGIC: WHAT DOES SPIKING BUY?

A static perceptron (weights, bias, step) makes 14 of the 16 two-input gates; XOR and XNOR need a second layer.
Does one SPIKING neuron (demo 1: frequencies in, -1 / 0 / +1 weights, frequency out) do better, and can its
output frequency carry more than one answer?

Part A  the classic test: how many of the 16 gates can ONE neuron make (answer 1 = it fires)?
        static step neuron  vs  spiking neuron  vs  spiking neuron with a strong synapse.
Part B  XOR in one neuron, two ways, each replayed with random input timing:
        over-drive   too much input holds the voltage high and the neuron stops firing
        band         the resonator setting fires only when the input frequency is in its band
Part C  f(x) can vary: the same neuron with a different potassium speed (tau_n) answers a different frequency band.
Part D  the selector: one neuron counts its active inputs as an output frequency; three band neurons listen to
        that one output and exactly one fires per count. One wire, three destinations, chosen by frequency.

    python3 "labs/bio-perceptron/ep02_spiking_logic/spiking_logic.py"      # CPU, ~1 min
"""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ep01_spiking_perceptron"))
import spiking_perceptron as S  # noqa: E402
from bio_neuron import BioNeuron  # noqa: E402

F64, DT = S.F64, S.DT
AB = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=F64)
WEIGHTS = torch.tensor(list(itertools.product((-1, 0, 1), repeat=2)), dtype=F64)
ONE_HZ = 200.0          # a logic 1 on an input line (0 = silent)
STRONG_Q = 90.0         # the strong synapse (demo 1's is 5)
FAST_S = 0.5            # ms: the band neurons' synapse is a short pulse, so the rhythm of the input survives
BANDS = {"low": (1.4, 16.0), "mid": (1.0, 24.0), "high": (0.7, 40.0)}      # name: (tau_n ms, synapse q)
COUNT_Q, COUNT_BIAS = 20.0, -5.0                                          # Part D's counting neuron
torch.manual_seed(0)


def fires(out, min_spikes=1):
    return out[int(S.SETTLE / DT):].sum(0) >= min_spikes


def names(tables):
    known = {"0001": "AND", "0111": "OR", "0110": "XOR", "1001": "XNOR", "1110": "NAND", "1000": "NOR"}
    return sorted(known.get(t, t) for t in tables)


def resonator(tau_n):
    """the bio-perceptron's resonator setting with potassium speed tau_n, held just under the input where it starts
    firing by itself (0.95 x): a quiet rest that rings. -> (cell, resting input)"""
    cell = BioNeuron(V_n=-45.0, E_L=-78.0, tau_n=tau_n)
    lo, hi = 0.0, 60.0
    for _ in range(14):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if any(f["kind"] == "stable" for f in cell.fixed_points(mid)) else (lo, mid)
    return cell, 0.95 * lo


def band_neuron(name, spikes):
    """spikes (T, B) on one line -> does the named band neuron fire? (B,)"""
    cell, rest = RES[name]
    return fires(S.perceptron(spikes[..., None], [1], rest, cell=cell, q=BANDS[name][1], tau_s=FAST_S, rest_at=rest)[2], 4)


RES = {k: resonator(tn) for k, (tn, _) in BANDS.items()}


# ---- Part A ----
def part_a():
    print("Part A - the classic test: gates one neuron can make (weights -1 / 0 / +1, any bias; 1 = it fires)")
    static = {"".join(str(int(v)) for v in (AB @ w + b > 0)) for w in WEIGHTS for b in (-1.5, -0.5, 0.5, 1.5)}
    biases = torch.tensor([-16, -12, -8, -4, 0, 3, 8, 12, 20], dtype=F64)
    w = WEIGHTS.repeat_interleave(len(biases) * 4, 0)                       # (9 * biases * 4, 2)
    b = biases.repeat_interleave(4).repeat(9)
    spikes = S.trains((AB * ONE_HZ).repeat(9 * len(biases), 1), 400)
    R = {"static step neuron": static}
    for label, q in (("spiking neuron", S.Q), ("spiking neuron, strong synapse", STRONG_Q)):
        f = fires(S.perceptron(spikes, w, b, q=q)[2]).view(-1, 4)
        R[label] = {"".join(str(int(v)) for v in row) for row in f}
    R["spiking neuron, either synapse"] = R["spiking neuron"] | R["spiking neuron, strong synapse"]
    for label, t in R.items():
        extra = sorted(set(names(t)) - set(names(static)))
        print(f"  {label:32s} {len(t):2d} of 16" + (f"   new: {', '.join(extra)}" if extra else ""))
    assert len(static) == 14 and "0110" not in static and "0110" in R["spiking neuron, strong synapse"]
    return {k: names(v) for k, v in R.items()}


# ---- Part B ----
def part_b(trials=50):
    print(f"Part B - XOR in one neuron, weights +1 +1, {trials} replays with random input timing")
    start = torch.rand(trials, 1, 2, dtype=F64).expand(-1, 4, -1).reshape(-1, 2)
    want = torch.tensor([0, 1, 1, 0], dtype=torch.bool)
    R = {}
    cell, rest = RES["mid"]
    for label, hz, kw in (("over-drive (strong synapse)", ONE_HZ, dict(q=STRONG_Q)),
                          ("band (resonator, 1 = 300 Hz)", 300.0, dict(bias=rest, cell=cell, q=BANDS["mid"][1], tau_s=FAST_S, rest_at=rest))):
        out = S.perceptron(S.trains((AB * hz).repeat(trials, 1), 400, start), [1, 1], **kw)[2]
        got = fires(out, 4 if "band" in label else 1).view(trials, 4)
        rows = (got == want).double().mean(0)
        R[label] = {"all four rows right": float((got == want).all(1).double().mean()), "per row 00 01 10 11": rows.tolist()}
        print(f"  {label:30s} whole truth table right in {100 * R[label]['all four rows right']:5.1f}% of replays"
              f"   (rows 00 01 10 11: {' '.join(f'{100 * r:3.0f}%' for r in rows)})")
    assert R["over-drive (strong synapse)"]["all four rows right"] == 1
    return R


# ---- Part C ----
def part_c():
    print("Part C - one input line swept 50-600 Hz: which frequencies make each neuron fire (# = fires, 10 Hz per char)")
    hz = torch.arange(50, 601, 10, dtype=F64)
    spikes = S.trains(hz[:, None], 300)[..., 0]
    R = {"hz": hz.tolist()}
    print(f"  {'':34s}50 Hz{' ' * 20}300 Hz{' ' * 19}550 Hz")
    f = fires(S.perceptron(spikes[..., None], [1])[2])
    R["demo 1 neuron (integrator)"] = f.tolist()
    print(f"  {'demo 1 neuron (integrator)':34s}{''.join('#' if x else '.' for x in f)}")
    for name, (tn, q) in BANDS.items():
        f = band_neuron(name, spikes)
        R[name] = f.tolist()
        on = hz[f]
        print(f"  {f'band neuron {name} (tau_n {tn} ms)':34s}{''.join('#' if x else '.' for x in f)}   {on.min():.0f}-{on.max():.0f} Hz")
    assert R["demo 1 neuron (integrator)"][-1] and not all(R["mid"]) and any(R["mid"])
    return R


# ---- Part D ----
def part_d(trials=50):
    print(f"Part D - the selector: 3 inputs (1 = {ONE_HZ:.0f} Hz), weights +1 +1 +1 -> one counting neuron -> 3 band neurons")
    x = torch.tensor(list(itertools.product((0, 1), repeat=3)), dtype=F64)             # all 8 input patterns
    start = torch.rand(trials, 1, 3, dtype=F64).expand(-1, 8, -1).reshape(-1, 3)
    _, _, out = S.perceptron(S.trains((x * ONE_HZ).repeat(trials, 1), 400, start), [1, 1, 1], COUNT_BIAS, q=COUNT_Q)
    hz = S.rate_hz(out, DT, S.SETTLE).view(trials, 8)
    listen = torch.stack([band_neuron(n, out) for n in BANDS], -1).view(trials, 8, 3)   # which band neurons fire
    count = x.sum(1).long()
    want = torch.stack([count == k for k in (1, 2, 3)], -1)
    right = (listen == want).all(-1)                                                    # (trials, 8)
    R = {}
    for k in range(4):
        m = count == k
        R[k] = {"count neuron Hz": [float(hz[:, m].min()), float(hz[:, m].max())],
                "band neurons fire (low mid high)": listen[:, m].double().mean((0, 1)).tolist(), "right": float(right[:, m].double().mean())}
        print(f"  {k} inputs on: counting neuron {R[k]['count neuron Hz'][0]:3.0f}-{R[k]['count neuron Hz'][1]:3.0f} Hz   band neurons fire  "
              + "  ".join(f"{n} {100 * p:3.0f}%" for n, p in zip(BANDS, R[k]["band neurons fire (low mid high)"]))
              + f"   right {100 * R[k]['right']:5.1f}%")
    R["all"] = float(right.double().mean())
    print(f"  exactly one destination chosen by the count, over all 8 patterns x {trials} timings: {100 * R['all']:.1f}% right")
    return R


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"A": part_a(), "B": part_b(), "C": part_c(), "D": part_d()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
