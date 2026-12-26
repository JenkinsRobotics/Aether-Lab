"""
SPIKING FREQUENCY DEMO 1 - THE SPIKING PERCEPTRON

The multimodal model uses the bio-perceptron BitNet-style: the membrane settles at once and is read as one number.
Here the same neuron is used the way the brain uses it: the message is a spike FREQUENCY, over TIME.

    inputs     spike trains; the value of an input is how often it fires (Hz)
    weights    -1 / 0 / +1 (as everywhere in this project)
    synapse    every input spike adds a pulse of current that fades over TAU_S ms (a capacitor arm)
    body       the active bio membrane (bio_neuron.py, default knobs): spikes emerge, nothing about firing is written in
    output     a spike train; its value is how often it fires (Hz)

Part A  frequency in -> frequency out: one input, weight +1.
Part B  weights: +1 adds frequency, -1 takes it away; the output frequency follows relu(sum of w * f - threshold),
        the BitNet-style answer. The static perceptron is this neuron averaged over time.
Part C  it is a perceptron: OR, AND, A-and-not-B in frequency (1 = 200 Hz, 0 = silent); only weights and bias change.
Part D  time: the input frequency changes mid-run and the output follows; a stronger input answers sooner.

    python3 "labs/bio-perceptron/ep01_spiking_perceptron/spiking_perceptron.py"      # CPU, ~1 min
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
from bio_neuron import BioNeuron, rate_hz  # noqa: E402

DT = 0.05        # ms per step, exponential-midpoint integrator (bio_neuron.py: < 5% rate error at this step)
TAU_S = 10.0     # ms, how long one input spike's current lasts
Q = 5.0          # current added per input spike (the synapse's one scale)
SETTLE = 100.0   # ms skipped before a frequency is measured
CELL = BioNeuron()
F64 = torch.float64


def trains(hz, ms, start=None):
    """hz: (T, B, n) or (B, n) input frequencies -> (T, B, n) regular spike trains (1.0 at a spike).
    start: where in its cycle each input begins (0-1), (n,) or (B, n). Default: a different point per input, so equal
    frequencies do not fire in step."""
    T = int(ms / DT)
    hz = torch.as_tensor(hz, dtype=F64)
    hz = hz.expand(T, *hz.shape) if hz.dim() == 2 else hz
    start = torch.arange(hz.shape[-1], dtype=F64) * 0.37 % 1 if start is None else start
    cycles = torch.cumsum(hz * DT / 1000, 0) + start
    return (cycles.floor() > (cycles - hz * DT / 1000).floor()).to(F64)


def perceptron(spikes, w, bias=0.0, cell=CELL, q=Q, tau_s=TAU_S, rest_at=0.0):
    """spikes (T, B, n), w (n,) or (B, n) of -1 / 0 / +1, bias a number or (B,)
    -> input current I (T, B), voltage V (T, B), output spikes (T, B). The cell starts at its rest for input rest_at."""
    drive = (spikes * torch.as_tensor(w, dtype=F64)).sum(-1)
    I, s, fade = torch.empty_like(drive), torch.zeros_like(drive[0]), torch.exp(torch.tensor(-DT / tau_s, dtype=F64))
    for t in range(len(drive)):
        s = s * fade + drive[t]
        I[t] = q * s + bias
    V, out = cell.run(I, DT, "exp2", *cell.rest(rest_at))
    return I, V, out


def raster(sp, ms_per_char=5):
    k = int(ms_per_char / DT)
    return "".join("|" if sp[i:i + k].any() else "." for i in range(0, len(sp), k))


def part_a():
    print("Part A - frequency in -> frequency out (one input, weight +1), 600 ms each; first 200 ms shown, | = spike")
    f_in = torch.tensor([0, 10, 20, 40, 60, 80, 100, 150, 200, 300, 400], dtype=F64)
    spikes = trains(f_in[:, None], 600)
    _, _, out = perceptron(spikes, [1])
    f_out = rate_hz(out, DT, SETTLE)
    for b in (1, 3, 6, 9):
        print(f"  in  {f_in[b]:4.0f} Hz  {raster(spikes[:int(200 / DT), b, 0])}")
        print(f"  out {f_out[b]:4.0f} Hz  {raster(out[:int(200 / DT), b])}")
    print("  in Hz : " + " ".join(f"{f:4.0f}" for f in f_in))
    print("  out Hz: " + " ".join(f"{f:4.0f}" for f in f_out))
    assert f_out[0] == 0 and (f_out[1:] >= f_out[:-1]).all() and f_out[-1] > f_out[1], f_out
    return {"in_hz": f_in.tolist(), "out_hz": f_out.tolist()}


def part_b(n=200):
    print("Part B - three inputs, weights +1 +1 -1, 200 random frequency mixes (0-200 Hz each)")
    torch.manual_seed(0)
    w = torch.tensor([1, 1, -1], dtype=F64)
    f_in = torch.rand(n, 3, dtype=F64) * 200
    _, _, out = perceptron(trains(f_in, 600), w)
    f_out, net = rate_hz(out, DT, SETTLE), f_in @ w
    best = max(((torch.corrcoef(torch.stack([(net - th).clamp(min=0), f_out]))[0, 1].item(), th) for th in range(0, 150, 5)))
    r, th = best
    on = f_out > 0
    print(f"  silent when the weighted sum is low: {int((~on).sum())} of {n} mixes, highest silent sum {net[~on].max():.0f} Hz")
    print(f"  firing: {int(on.sum())} mixes, lowest firing sum {net[on].min():.0f} Hz")
    print(f"  output Hz vs relu(sum w*f - {th}):  correlation {r:.3f}   <- the BitNet-style answer, read as a frequency")
    for i in net.argsort()[torch.linspace(0, n - 1, 6).long()]:
        print(f"    in {f_in[i, 0]:3.0f} + {f_in[i, 1]:3.0f} - {f_in[i, 2]:3.0f} = {net[i]:4.0f} Hz  ->  out {f_out[i]:3.0f} Hz")
    assert r > 0.9 and net[~on].mean() < net[on].mean(), r
    return {"in_hz": f_in.tolist(), "net_hz": net.tolist(), "out_hz": f_out.tolist(), "relu_threshold_hz": th, "correlation": r}


GATES = {"OR": ([1, 1], 0.0), "AND": ([1, 1], -8.0), "A and not B": ([1, -1], 0.0)}


def part_c():
    print("Part C - logic in frequency: 1 = 200 Hz, 0 = silent; answer 1 = the output fires")
    ab = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=F64)
    want = {"OR": [0, 1, 1, 1], "AND": [0, 0, 0, 1], "A and not B": [0, 0, 1, 0]}
    R = {}
    for name, (w, bias) in GATES.items():
        _, _, out = perceptron(trains(ab * 200, 400), w, bias)
        hz = rate_hz(out, DT, SETTLE)
        got = (hz > 0).int().tolist()
        print(f"  {name:12s} weights {w} bias {bias:5.1f}   A,B = 00 01 10 11 -> " + "  ".join(f"{h:3.0f} Hz" for h in hz) + f"   = {got}")
        assert got == want[name], (name, got)
        R[name] = hz.tolist()
    return R


def part_d():
    print("Part D - time. Input steps 150 -> 300 -> 150 Hz (300 ms each); output frequency = 1 / gap between spikes")
    T = int(300 / DT)
    hz = torch.cat([torch.full((T, 1, 1), f, dtype=F64) for f in (150, 300, 150)])
    I, V, out = perceptron(trains(hz, 900), [1])
    t = torch.nonzero(out[:, 0]).flatten().double() * DT
    inst = 1000 / (t[1:] - t[:-1])
    mid = [float(inst[(t[1:] > a) & (t[1:] <= a + 300)].median()) for a in (0, 300, 600)]
    follow = float(t[t > 300][1] - 300)
    print(f"  output: {mid[0]:.0f} Hz -> {mid[1]:.0f} Hz -> {mid[2]:.0f} Hz;  already at the new frequency {follow:.1f} ms after the step")
    f_in = torch.tensor([120, 150, 200, 300, 400], dtype=F64)
    _, _, o = perceptron(trains(f_in[:, None], 200), [1])
    first = torch.tensor([float(torch.nonzero(o[:, b])[0]) * DT for b in range(len(f_in))])
    print("  time to the first output spike: " + "   ".join(f"{f:.0f} Hz in {x:.1f} ms" for f, x in zip(f_in, first)))
    print("  a stronger input answers sooner: the first spike's timing already carries the value.")
    assert mid[1] > mid[0] and mid[1] > mid[2] and (first[1:] <= first[:-1]).all(), (mid, first)
    return {"step_out_hz": mid, "ms_to_follow_step": follow, "first_spike_ms": dict(zip(f_in.tolist(), first.tolist())),
            "trace": (t.tolist(), inst.tolist(), I[:, 0], V[:, 0], out[:, 0])}


def figure(R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    a.plot(R["A"]["in_hz"], R["A"]["out_hz"], "o-", color="tomato")
    a.set(xlabel="input frequency (Hz)", ylabel="output frequency (Hz)", title="A. Frequency in -> frequency out (weight +1)")
    a = ax[0, 1]
    B = R["B"]
    a.plot(B["net_hz"], B["out_hz"], ".", color="steelblue", label="spiking perceptron, weights +1 +1 -1")
    a.axvline(B["relu_threshold_hz"], color="grey", ls=":", label=f"relu threshold {B['relu_threshold_hz']} Hz (r = {B['correlation']:.3f})")
    a.set(xlabel="weighted sum of input frequencies (Hz)", ylabel="output frequency (Hz)", title="B. The output frequency is the perceptron's answer")
    a.legend(fontsize=8)
    t, inst, I, V, out = R["D"].pop("trace")
    ms = torch.arange(len(V)) * DT
    a = ax[1, 0]
    a.plot(ms, V, color="tomato", lw=.6)
    a.set(xlim=(250, 400), xlabel="time (ms)", ylabel="membrane voltage (mV)", title="D. The step from 150 to 300 Hz at 300 ms: voltage")
    a = ax[1, 1]
    a.step(t[1:], inst, where="post", color="k", label="output frequency (1 / gap)")
    a.plot([0, 300, 300, 600, 600, 900], [150, 150, 300, 300, 150, 150], color="steelblue", ls="--", label="input frequency")
    a.set(xlabel="time (ms)", ylabel="Hz", title="D. Output frequency follows the input in time")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "spiking_perceptron.png", dpi=110)


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = {"knobs": {"dt_ms": DT, "tau_s_ms": TAU_S, "q": Q, "cell": CELL.p}, "A": part_a(), "B": part_b(), "C": part_c(), "D": part_d()}
    figure(R)
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> spiking_perceptron.png, results.json")
