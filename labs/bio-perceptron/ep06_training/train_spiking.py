"""
SPIKING FREQUENCY DEMO 6 - TRAINING, AND SPIKING AGAINST THE BITNET-STYLE NEURON

Demos 1-5 set every weight by hand. Here the weights are LEARNED, then the trained network runs on real spikes.

Part A  one spiking neuron learns a gate from examples with the perceptron rule (no gradients, the neuron is in the
        loop): after each try, a weight moves toward the inputs that were on when the answer was wrong.
        Weights stay -1 / 0 / +1; the bias is a current.
Part B  handwritten digits, 784 -> 64 -> 10, weights -1 / 0 / +1 with one scale per layer, trained two ways:
            BitNet-style   the static neuron: output = relu(weighted sum). One pass, one number.
            spiking        trained as FREQUENCIES: a neuron's output frequency = F(its mean input current), F being
                           the bio membrane's measured frequency-vs-current curve. Then run on the real membrane
                           with real spike trains (pixel brightness = input frequency) and read by counting output
                           spikes.
        Measured: accuracy of each, how the spiking answer improves the longer you listen, how early the first
        output spike is already right, and what each answer costs.
        The spiking network (seed 0) is saved in models/ (see save() and load()); the Aether Lab lesson runs it.

    python3 "labs/bio-perceptron/ep06_training/train_spiking.py"      # CPU, ~10 min
"""
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as Fn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path[:0] = [str(HERE.parent / "ep01_spiking_perceptron"), str(NEURON)]
import spiking_perceptron as S  # noqa: E402
from bio_neuron import SPIKE_MV, BioNeuron, rate_hz  # noqa: E402

F64 = torch.float64
DT = 0.1                 # ms per step in Part B
TAU_S = 10.0             # ms, synapse
MAX_HZ = 200.0           # a white pixel
HIDDEN = 64
TIME = 1.0               # demo 11 stretches time: every duration here is multiplied by it
LISTEN = (10, 20, 30, 50, 75, 100, 150, 200)       # ms at which the spiking answer is read
CELL = BioNeuron()
ONSET = CELL.onset_current()[0]
MODELS = HERE / "models"


# ---- Part A ----
def part_a(max_tries=40):
    print("Part A - one spiking neuron learns each two-input gate from its 4 examples (perceptron rule)")
    ab = torch.tensor([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=F64)
    spikes = S.trains(ab * 200, 300)
    R = {}
    for code in range(16):
        target = torch.tensor([code >> 3 & 1, code >> 2 & 1, code >> 1 & 1, code & 1], dtype=F64)
        w, bias, tries = torch.zeros(2, dtype=F64), 0.0, None
        for k in range(max_tries):
            wt = w.round().clamp(-1, 1)
            out = (S.perceptron(spikes, wt, bias)[2][int(S.SETTLE / S.DT):].sum(0) > 0).double()
            err = target - out
            if not err.any():
                tries = k
                break
            w, bias = w + 0.5 * (err[:, None] * ab).sum(0), bias + 4.0 * float(err.sum())
        name = "".join(str(int(v)) for v in target)
        R[name] = {"tries": tries, "weights": wt.tolist(), "bias": bias}
        print(f"  outputs for 00 01 10 11 = {name}   " + (f"learned after {tries:2d} corrections: weights {[int(v) for v in wt]}, bias {bias:+.0f}"
                                                            if tries is not None else f"NOT learned in {max_tries} tries"))
    learned = [k for k, v in R.items() if v["tries"] is not None]
    print(f"  learned {len(learned)} of 16; not learned: {[k for k in R if k not in learned]}  (0110 = XOR, 1001 = XNOR)")
    assert len(learned) == 14
    return R


# ---- Part B ----
def measure_curve():
    """the membrane's frequency for a steady input current -> (currents, Hz)."""
    I = torch.arange(-20, 200.5, 0.5, dtype=F64)
    T = int(500 * TIME / DT)
    return I, rate_hz(CELL.run(I.expand(T, -1).clone(), DT, "exp2")[1], DT, 100 * TIME)


def trinary(w):                                              # -1 / 0 / +1 with one scale (lesson 2)
    s = w.abs().mean().clamp(min=1e-5)
    return w + ((w / s).round().clamp(-1, 1) * s - w).detach()


class Net(nn.Module):
    """784 -> HIDDEN -> 10. spiking=True: activities are frequencies (Hz) and the activation is the membrane's curve.
    spiking=False: the BitNet-style static twin (relu)."""
    def __init__(self, spiking, curve, gain=1.0):            # gain: this membrane's frequencies relative to the default one's
        super().__init__()
        self.spiking, self.gain, (self.cI, self.cHz) = spiking, gain, (curve[0].float(), curve[1].float())
        self.l1, self.l2 = nn.Linear(784, HIDDEN), nn.Linear(HIDDEN, 10)
        if spiking:
            with torch.no_grad():
                self.l1.bias.fill_(ONSET)
                self.l2.bias.fill_(ONSET)

    def freq(self, I):
        """answer: the measured curve (straight lines between measured points). learning: the slope of a smooth
        stand-in, 28 * sqrt(softplus(I - onset) + 1), because the real curve is flat (0 Hz) below the onset."""
        x = ((I.clamp(-20, 199.9) + 20) / 0.5)
        i = x.floor().long()
        real = self.cHz[i] + (x - i) * (self.cHz[i + 1] - self.cHz[i])
        smooth = 28 * self.gain * torch.sqrt(Fn.softplus(I - ONSET) + 1)
        return smooth + (real - smooth).detach()

    def forward(self, x):
        if not self.spiking:
            return Fn.linear(Fn.relu(Fn.linear(x, trinary(self.l1.weight), self.l1.bias)), trinary(self.l2.weight), self.l2.bias)
        k = TAU_S / 1000                                     # a train at f Hz holds the synapse at f * tau / 1000 on average
        self.I1 = Fn.linear(x * MAX_HZ * k, trinary(self.l1.weight), self.l1.bias)
        self.I2 = Fn.linear(self.freq(self.I1) * k, trinary(self.l2.weight), self.l2.bias)
        return self.freq(self.I2) / (20 * self.gain)                      # output frequencies, scaled for the loss


def train(net, X, y, passes=3, quiet=False):
    """quiet: keep every output neuron's bias under the onset current, so it is silent until the input arrives."""
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    for _ in range(passes):
        for idx in torch.randperm(len(y)).split(128):
            loss = Fn.cross_entropy(net(X[idx]), y[idx])
            if net.spiking:                                  # keep currents out of the range where the membrane stops firing
                loss = loss + 0.01 * (Fn.relu(net.I1 - 150).mean() + Fn.relu(net.I2 - 150).mean())
            opt.zero_grad()
            loss.backward()
            opt.step()
            if quiet:
                net.l2.bias.data.clamp_(max=0.9 * ONSET)
    return net


def save(net, path=None):
    """the trained spiking network -> models/spiking_digits.pt: its weights (a torch state_dict) and the measured
    frequency-against-current curve it was trained on."""
    MODELS.mkdir(exist_ok=True)
    path = path or MODELS / "spiking_digits.pt"
    torch.save({"state_dict": net.state_dict(), "curve_I": net.cI, "curve_hz": net.cHz, "seed": 0,
                "layers": f"784 -> {HIDDEN} -> 10, weights -1 / 0 / +1 with one scale per layer, activities in Hz"}, path)
    return path


def load(path=None):
    """a file written by save() -> the network, ready to answer."""
    d = torch.load(path or MODELS / "spiking_digits.pt", weights_only=True)
    net = Net(True, (d["curve_I"], d["curve_hz"]))
    net.load_state_dict(d["state_dict"])
    return net.eval()


def spiking_net(X, y, curve):
    """Part B's spiking network: seed 0, trained on the curve, saved in models/."""
    torch.manual_seed(0)
    net = train(Net(True, curve), X, y)
    save(net)
    return net


def run_spikes(net, X, ms=LISTEN[-1], seed=0, irregular=False):
    """the trained network on the real membrane. X (B, 784) -> output spike counts at each LISTEN time (len, B, 10),
    ms of each image's first output spike and which neuron fired it, synapse events per image at each LISTEN time."""
    g = torch.Generator().manual_seed(seed)
    W1, b1 = trinary(net.l1.weight).detach().double(), net.l1.bias.detach().double()
    W2, b2 = trinary(net.l2.weight).detach().double(), net.l2.bias.detach().double()
    fan1, fan2 = (W1 != 0).sum(0).double(), (W2 != 0).sum(0).double()             # synapses each sender feeds
    B = len(X)
    hz, cyc = X.double() * MAX_HZ, torch.rand(X.shape, generator=g, dtype=F64)     # each pixel starts somewhere in its cycle
    rest, fade = CELL.rest(), torch.exp(torch.tensor(-DT / TAU_S, dtype=F64))
    V1, n1 = torch.full((B, HIDDEN), rest[0], dtype=F64), torch.full((B, HIDDEN), rest[1], dtype=F64)
    V2, n2 = torch.full((B, 10), rest[0], dtype=F64), torch.full((B, 10), rest[1], dtype=F64)
    s0, s1 = torch.zeros(B, 784, dtype=F64), torch.zeros(B, HIDDEN, dtype=F64)
    count, events = torch.zeros(B, 10, dtype=F64), torch.zeros(B, dtype=F64)
    first_ms, first_who = torch.full((B,), float("inf"), dtype=F64), torch.full((B,), -1)
    counts, evs = [], []
    for t in range(int(ms / DT)):
        nxt = cyc + hz * DT / 1000
        x = (nxt.floor() > cyc.floor()).double()
        if irregular:                                        # random (Poisson) spikes at the same mean frequency
            x = (torch.rand(X.shape, generator=g, dtype=F64) < hz * DT / 1000).double()
        cyc = nxt
        s0 = s0 * fade + x
        Va, n1 = CELL.step(V1, n1, s0 @ W1.T + b1, DT, "exp2")
        z1 = ((Va >= SPIKE_MV) & (V1 < SPIKE_MV)).double()
        V1 = Va
        s1 = s1 * fade + z1
        Vb, n2 = CELL.step(V2, n2, s1 @ W2.T + b2, DT, "exp2")
        z2 = ((Vb >= SPIKE_MV) & (V2 < SPIKE_MV)).double()
        V2 = Vb
        count += z2
        events += x @ fan1 + z1 @ fan2
        new = (z2.sum(1) == 1) & (first_who < 0)                                    # a single first spike (a tie does not count)
        first_ms[new], first_who[new] = (t + 1) * DT, z2[new].argmax(1)
        if round((t + 1) * DT, 6) in LISTEN:
            counts.append(count.clone())
            evs.append(events.clone())
    return torch.stack(counts), first_ms, first_who, torch.stack(evs)


def part_b(n_test=1000):
    import digits_data as A
    (X, y), _, (Xt, yt) = A.mnist_splits()
    curve = measure_curve()
    print(f"Part B - digits, 784 -> {HIDDEN} -> 10, weights -1 / 0 / +1, 3 passes over 54,000 training digits")
    R = {}
    torch.manual_seed(0)
    static = train(Net(False, curve), X, y)
    spiking = spiking_net(X, y, curve)
    with torch.no_grad():
        R["BitNet-style (static relu), 10,000 test digits"] = float((static(Xt).argmax(1) == yt).float().mean())
        R["spiking, as trained (frequencies only), 10,000 test digits"] = float((spiking(Xt).argmax(1) == yt).float().mean())
        Xs, ys = Xt[:n_test], yt[:n_test]
        R[f"BitNet-style, first {n_test} test digits"] = float((static(Xs).argmax(1) == ys).float().mean())
        R[f"spiking, as trained, first {n_test} test digits"] = float((spiking(Xs).argmax(1) == ys).float().mean())
        t0 = time.time()
        for _ in range(20):
            static(Xs)
        static_s = (time.time() - t0) / 20 / n_test
        t0 = time.time()
        counts, first_ms, first_who, events = run_spikes(spiking, Xs)
        spike_s = (time.time() - t0) / n_test
    for k, v in R.items():
        print(f"  {k:60s} {100 * v:6.2f}%")
    print(f"  the spiking network on the real membrane, first {n_test} test digits, read by counting output spikes:")
    R["listen"] = {}
    for i, ms in enumerate(LISTEN):
        top = counts[i].max(1).values
        clear = (counts[i] == top[:, None]).sum(1) == 1                             # one clear winner (no tie)
        right = clear & (counts[i].argmax(1) == ys)
        R["listen"][ms] = {"right": float(right.double().mean()), "tie_or_silent": float((~clear).double().mean()),
                           "synapse_events_per_digit": float(events[i].mean())}
        print(f"    listen {ms:3d} ms: right {100 * R['listen'][ms]['right']:5.1f}%   no clear winner {100 * R['listen'][ms]['tie_or_silent']:5.1f}%"
              f"   {R['listen'][ms]['synapse_events_per_digit']:9,.0f} synapse events per digit")
    got = first_who >= 0
    R["first spike"] = {"answered": float(got.double().mean()), "right_of_answered": float((first_who[got] == ys[got]).double().mean()),
                        "right_of_all": float(((first_who == ys) & got).double().mean()), "median_ms": float(first_ms[got].median())}
    f = R["first spike"]
    print(f"    first output spike as the answer: right {100 * f['right_of_all']:.1f}% of all digits "
          f"({100 * f['right_of_answered']:.1f}% of the {100 * f['answered']:.1f}% that fired), median {f['median_ms']:.1f} ms")
    adds = int((trinary(static.l1.weight) != 0).sum() + (trinary(static.l2.weight) != 0).sum())
    R["cost"] = {"BitNet-style additions per digit (non-zero weights)": adds, "static_seconds_per_digit": static_s,
                 "spiking_seconds_per_digit_simulated": spike_s, "membrane_steps_per_digit": int(LISTEN[-1] / DT) * (HIDDEN + 10)}
    print(f"  cost per digit: BitNet-style {adds:,} additions, {1e6 * static_s:.1f} microseconds here;  spiking {LISTEN[-1]} ms of membrane"
          f" = {R['cost']['membrane_steps_per_digit']:,} membrane steps, {1e3 * spike_s:.0f} ms to simulate here")
    return R


if __name__ == "__main__":
    torch.set_num_threads(4)
    R = {"A": part_a(), "B": part_b()}
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json")
