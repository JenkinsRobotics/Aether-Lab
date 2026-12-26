"""Write what the Aether Lab lesson runs (src/bio/spikeTraining.json: the trained spiking digits network as -1 / 0 / +1
weights with one scale per layer, a handful of test digits with the moment each pixel's spike train starts, and the
numbers measured in results.json) and a recording of the REAL network reading those digits
(src/bio/spikeTraining.rec.json, replayed by src/bio/spikeTraining.test.ts): every spike of the 64 hidden and 10 output
neurons over 200 ms, voltages along the way, the spike counts at every listening time and the first output spike.

The network is models/spiking_digits.pt, saved by train_spiking.py. If the file is missing it is trained here, with
the episode's own spiking_net() (about 6 s). Before anything is written, the network is checked against results.json:
its accuracy as trained, and the whole listening table of run_spikes() on the first 1,000 test digits.

    python3 labs/bio-perceptron/ep06_training/export_lesson.py      # CPU, ~40 s
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import train_spiking as T  # noqa: E402
import digits_data as D  # noqa: E402

SRC = HERE.parents[2] / "src"
EVERY, N_TEST = 250, 1000                                        # keep every 250th voltage (25 ms)
SPIKE_MV = T.SPIKE_MV


class Tap:
    """the real membrane, with every spike of both layers and every EVERY-th voltage written down."""

    def __init__(self, cell):
        self.cell, self.t, self.up, self.V = cell, {64: 0, 10: 0}, {64: [], 10: []}, {64: [], 10: []}

    def __getattr__(self, name):
        return getattr(self.cell, name)

    def step(self, V, n, I, dt, method):
        V2, n = self.cell.step(V, n, I, dt, method)
        k = V.shape[1]
        up = torch.nonzero((V2 >= SPIKE_MV) & (V < SPIKE_MV))    # (digit, neuron) of every spike on this step
        self.up[k].append(torch.cat([torch.full((len(up), 1), self.t[k]), up], 1))
        self.t[k] += 1
        if self.t[k] % EVERY == 0:
            self.V[k].append(V2.clone())
        return V2, n

    def spikes(self, k, digit):
        """-> for each neuron of layer k, the steps it spiked on while reading `digit`."""
        up = torch.cat(self.up[k])
        up = up[up[:, 1] == digit]
        return [up[up[:, 2] == j, 0].tolist() for j in range(k)]


LETTERS = "0+-abcd"                                              # 0, +1, -1, then +1 / -1 a hair under (a, c) or over (b, d) the scale


def signs(w, scale):
    """a trinary weight matrix -> (one letter per weight, row after row; the three sizes a weight comes in).
    Every weight is -1, 0 or +1 times the layer's scale. trinary() works that out in 32-bit numbers as
    w + (sign * scale - w), which lands one last digit under or over the scale for about one weight in seven; the
    letters a-d keep those exactly, so the app adds up the very same numbers as the episode."""
    s = float(scale)
    sizes = sorted(set(w.abs().flatten().tolist()) - {0.0})
    assert s in sizes and len(sizes) <= 3 and max(abs(v - s) for v in sizes) < 1e-7 * s, sizes
    under, over = min(sizes), max(sizes)
    letter = {0.0: "0", s: "+", -s: "-"}
    if under < s:
        letter.update({under: "a", -under: "c"})
    if over > s:
        letter.update({over: "b", -over: "d"})
    return "".join(letter[v] for v in w.flatten().tolist()), [under, s, over]


def scale(w):
    return w.abs().mean().clamp(min=1e-5)                        # trinary()'s own scale


if __name__ == "__main__":
    torch.set_num_threads(1)                                     # results.json's numbers are the one-thread run's (see the report)
    R = json.loads((HERE / "results.json").read_text())["B"]
    A = json.loads((HERE / "results.json").read_text())["A"]
    (X, y), _, (Xt, yt) = D.mnist_splits()
    if not (T.MODELS / "spiking_digits.pt").exists():
        print("training the spiking network (seed 0) ...")
        T.spiking_net(X, y, T.measure_curve())
    net = T.load()
    Xs, ys = Xt[:N_TEST], yt[:N_TEST]
    with torch.no_grad():
        as_trained = float((net(Xt).argmax(1) == yt).float().mean())
        want = R["spiking, as trained (frequencies only), 10,000 test digits"]
        assert as_trained == want, (f"models/spiking_digits.pt scores {as_trained}, results.json says {want}: it is not the network "
                                    "results.json was measured on. Delete it and run this script again (it trains with one thread).")
        guess = net(Xs).argmax(1)
        cell = T.CELL
        tap = T.CELL = Tap(cell)
        counts, first_ms, first_who, events = T.run_spikes(net, Xs)                 # the real membrane, real spike trains
        T.CELL = cell
    # the listening table, worked out as part_b() does, must be the one in results.json
    for i, ms in enumerate(T.LISTEN):
        top = counts[i].max(1).values
        clear = (counts[i] == top[:, None]).sum(1) == 1
        right = clear & (counts[i].argmax(1) == ys)
        got = {"right": float(right.double().mean()), "tie_or_silent": float((~clear).double().mean()), "synapse_events_per_digit": float(events[i].mean())}
        assert got == R["listen"][str(ms)], (ms, got)
    answered = first_who >= 0
    assert float(((first_who == ys) & answered).double().mean()) == R["first spike"]["right_of_all"]
    print(f"the saved network is the episode's: {100 * as_trained:.2f}% as trained, and the same listening table on {N_TEST} digits")

    # the lesson's digits: the first test digit of every label, then the first three whose first output spike is wrong
    # while the 200 ms count is right, then the first whose 200 ms count is wrong or has no clear winner
    top = counts[-1].max(1).values
    count_right = ((counts[-1] == top[:, None]).sum(1) == 1) & (counts[-1].argmax(1) == ys)
    pick = [int(torch.nonzero(ys == d)[0]) for d in range(10)]
    pick += torch.nonzero((first_who != ys) & count_right)[:3, 0].tolist() + torch.nonzero(~count_right)[:1, 0].tolist()
    pick = list(dict.fromkeys(pick))
    cyc = torch.rand(Xs.shape, generator=torch.Generator().manual_seed(0), dtype=T.F64)   # run_spikes()'s own first draw (seed 0)
    W1, W2 = T.trinary(net.l1.weight).detach().double(), T.trinary(net.l2.weight).detach().double()
    (w1, s1), (w2, s2) = signs(W1, scale(net.l1.weight.detach())), signs(W2, scale(net.l2.weight.detach()))
    print(f"weights: -1 / 0 / +1 times one scale per layer ({s1[1]:.4f}, {s2[1]:.4f}); "
          f"{sum(w1.count(c) + w2.count(c) for c in 'abcd')} of {len(w1) + len(w2) - w1.count('0') - w2.count('0')} are one last digit off the scale")
    px = (Xs[pick] * 255).round().long()
    assert torch.equal(px.float() / 255, Xs[pick])
    digits, rec = [], []
    for k, i in enumerate(pick):
        on = px[k] > 0
        digits.append(dict(index=i, label=int(ys[i]), as_trained=int(guess[i]), px=px[k].tolist(), start=cyc[i][on].tolist()))
        rec.append(dict(index=i, counts=counts[:, i].long().tolist(), events=events[:, i].tolist(), first_ms=float(first_ms[i]),
                        first_who=int(first_who[i]), hidden_up=tap.spikes(64, i), out_up=tap.spikes(10, i),
                        V1=[v[i].tolist() for v in tap.V[64]], V2=[v[i].tolist() for v in tap.V[10]]))
    d = torch.load(T.MODELS / "spiking_digits.pt", weights_only=True)
    keep = slice(0, None, 4)                                     # the measured curve, every 2 units of current
    lesson = dict(
        dt=T.DT, tau_s=T.TAU_S, max_hz=T.MAX_HZ, hidden=T.HIDDEN, listen=list(T.LISTEN), rest=list(cell.rest()), onset=T.ONSET,
        w1=w1, s1=s1, b1=net.l1.bias.detach().double().tolist(), w2=w2, s2=s2, b2=net.l2.bias.detach().double().tolist(),
        curve=dict(I=d["curve_I"][keep].tolist(), hz=d["curve_hz"][keep].tolist()), digits=digits,
        measured=dict(static=R["BitNet-style (static relu), 10,000 test digits"], as_trained=as_trained,
                      static_first=R[f"BitNet-style, first {N_TEST} test digits"], as_trained_first=R[f"spiking, as trained, first {N_TEST} test digits"],
                      n_test=N_TEST, listen=R["listen"], first_spike=R["first spike"], cost=R["cost"],
                      gates_learned=sum(v["tries"] is not None for v in A.values()), gates=len(A),
                      most_corrections=max(v["tries"] for v in A.values() if v["tries"] is not None)))
    (SRC / "bio" / "spikeTraining.json").write_text(json.dumps(lesson))
    (SRC / "bio" / "spikeTraining.rec.json").write_text(json.dumps(dict(every=EVERY, digits=rec)))
    print(f"-> {SRC / 'bio' / 'spikeTraining.json'}, spikeTraining.rec.json")
    for dg, r in zip(digits, rec):
        print(f"   test digit {dg['index']:3d} is a {dg['label']}: first spike says {r['first_who']} at {r['first_ms']:.1f} ms, counts at 200 ms {r['counts'][-1]}")
