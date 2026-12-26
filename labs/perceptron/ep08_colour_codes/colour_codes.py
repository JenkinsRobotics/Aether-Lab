"""
UNIVERSAL PERCEPTRON MODULE DEMO 9 - PARALLEL CODES: ONE NEURON PER COLOUR, OR A CODE SHARED ACROSS NEURONS?

A colour reaches the network through 12 light sensors (each a fixed random mix of red, green and blue light, plus
noise). The network is two layers of standard universal-perceptron neurons, weights -1 / 0 / +1:
    12 sensors -> 16 hidden neurons (relu) -> the CODE neurons, whose outputs are the answer
Three ways to code the answer are trained the same way and compared:
    one per colour   one neuron per colour, output 0 / 1 ("step"); the right one is on
    shared, 3        3 neurons, output -1 / 0 / +1 ("band"): much-or-little red, green, blue. red = + - -, white = + + +
    shared, 12       12 neurons, -1 / 0 / +1; every colour has a random pattern with 4 neurons not zero (the kind
                     of pattern the memory standard uses)

Part A  trained on 5 colours (red, green, blue, black, white): how many are named right as sensor noise rises.
Part B  the same networks shown yellow, cyan and magenta, which they never saw. The 3-neuron code has a natural
        pattern for them (yellow = + + -); the one-per-colour code has no neuron for them.
Part C  trained on all 8 colours, then TWO colours at once: each is seen on its own, the two code patterns are added
        on one set of wires (kept to -1 / 0 / +1), and a reader must name both. A pair is right only if the wires
        match that pair best and no other pair equally well.
A pattern is read by finding the nearest known pattern. 5 trainings of each network (seeds 0 to 4); every number is
the mean, with the lowest and highest training where shown.

The first training (seed 0) of every network is saved in models/ (see save() and load()); the Aether Lab lesson
runs those five networks (export_lesson.py).

    python3 "labs/perceptron/ep08_colour_codes/colour_codes.py"      # CPU, a few minutes
"""
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import universal_neuron as U  # noqa: E402

RGB = {"red": (1, 0, 0), "green": (0, 1, 0), "blue": (0, 0, 1), "black": (0, 0, 0), "white": (1, 1, 1),
       "yellow": (1, 1, 0), "cyan": (0, 1, 1), "magenta": (1, 0, 1)}
FIVE, NEW, ALL = list(RGB)[:5], list(RGB)[5:], list(RGB)
NOISE, SEEDS, TRIALS = (0.0, 0.1, 0.2, 0.4), range(5), 2000
MIX = torch.rand(12, 3, generator=torch.Generator().manual_seed(7)) / 1.5        # the 12 sensors, the same for every run
MODELS = HERE / "models"


def tables(names):
    """the pattern every code gives each colour: {code name: (colours, neurons)}."""
    rgb = torch.tensor([RGB[n] for n in names], dtype=torch.float32)
    g = torch.Generator().manual_seed(11)
    wide = torch.zeros(len(ALL), 12)
    for row in wide:                                                  # 4 of 12 neurons not zero, each + or -
        row[torch.randperm(12, generator=g)[:4]] = torch.randint(0, 2, (4,), generator=g).float() * 2 - 1
    return {"one per colour": torch.eye(len(names)), "shared, 3": rgb * 2 - 1,
            "shared, 12": wide[[ALL.index(n) for n in names]]}


def sense(rgb, noise, g):
    x = rgb @ MIX.T
    return x + noise * torch.randn(x.shape, generator=g)


class Net(torch.nn.Module):
    def __init__(self, code_neurons, out):
        super().__init__()
        self.hid = U.Universal(12, 16, out="relu", memory=False, rec=False)
        self.code = U.Universal(16, code_neurons, out=out, memory=False, rec=False)

    def forward(self, x):
        return self.code(self.hid(x, None)[0], None)[0]


def train(names, table, seed):
    torch.manual_seed(seed)
    g = torch.Generator().manual_seed(seed)
    net = Net(table.shape[1], "step" if table.min() == 0 else "band")
    opt = torch.optim.Adam(net.parameters(), 3e-3)
    rgb = torch.tensor([RGB[n] for n in names], dtype=torch.float32)
    for _ in range(3000):
        i = torch.randint(0, len(names), (256,), generator=g)
        loss = ((net(sense(rgb[i], 0.05, g)) - table[i]) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    return net.eval()


@torch.no_grad()
def look(net, name, noise, g, n=TRIALS):
    return net(sense(torch.tensor(RGB[name], dtype=torch.float32).repeat(n, 1), noise, g))


def nearest(out, table):
    """-> (index of the nearest pattern, True where no other pattern is equally near)."""
    d = (out[:, None] - table[None]).abs().sum(2)
    best = d.min(1).values
    return d.argmin(1), (d == best[:, None]).sum(1) == 1


def pair_table(table, pairs):
    """two colours at once: their two patterns added on one set of wires, kept to -1 / 0 / +1. One row per pair."""
    return torch.stack([(table[a] + table[b]).clamp(-1, 1) for a, b in pairs])


def save(net, names, code, table, seed=0):
    """one trained network -> models/<how many colours>_colours_<code>.pt: its weights (a torch state_dict), the
    output rule of its code neurons, the colours it was trained on and the pattern it was trained to give each."""
    MODELS.mkdir(exist_ok=True)
    path = MODELS / f"{len(names)}_colours_{code.replace(',', '').replace(' ', '_')}.pt"
    torch.save({"state_dict": net.state_dict(), "code": code, "out": "step" if table.min() == 0 else "band", "colours": list(names),
                "table": table, "seed": seed, "layers": "12 sensors -> 16 hidden (relu) -> code neurons, weights -1 / 0 / +1"}, path)
    return path


def load(path):
    """a file written by save() -> (the network, ready to answer; everything else saved with it)."""
    d = torch.load(path, weights_only=True)
    net = Net(d["table"].shape[1], d["out"])
    net.load_state_dict(d["state_dict"])
    return net.eval(), d


def mm(v):
    return f"{100 * sum(v) / len(v):5.1f}% ({100 * min(v):.0f} to {100 * max(v):.0f})"


if __name__ == "__main__":
    torch.set_num_threads(2)
    R = {}
    # ------------------------------------------------------------------ Parts A and B: trained on 5 colours
    T5 = tables(FIVE)
    nets5 = {c: [train(FIVE, T5[c], s) for s in SEEDS] for c in ("one per colour", "shared, 3")}
    for c, nets in nets5.items():
        save(nets[0], FIVE, c, T5[c])
    print("Part A - trained on red, green, blue, black, white; named right as sensor noise rises (mean of 5 trainings, lowest to highest)")
    print(f"  {'code':16s} {'neurons':>7s}  " + "  ".join(f"{'noise ' + str(n):>20s}" for n in NOISE))
    for c, nets in nets5.items():
        row = []
        for nz in NOISE:
            per = []
            for s, net in enumerate(nets):
                g = torch.Generator().manual_seed(100 + s)
                ok = [(nearest(look(net, n, nz, g), T5[c])[0] == i).float().mean() for i, n in enumerate(FIVE)]
                per.append(float(sum(ok) / len(ok)))
            row.append(per)
        R[f"A {c}"] = dict(zip(map(str, NOISE), row))
        print(f"  {c:16s} {T5[c].shape[1]:7d}  " + "  ".join(f"{mm(p):>20s}" for p in row))

    print("Part B - colours never seen in training (no sensor noise beyond the training level 0.05)")
    natural = tables(NEW)["shared, 3"]
    for i, n in enumerate(NEW):
        per = []
        for s, net in enumerate(nets5["shared, 3"]):
            per.append(float((look(net, n, 0.05, torch.Generator().manual_seed(200 + s)) == natural[i]).all(1).float().mean()))
        R[f"B shared {n}"] = per
        want = " ".join("+" if v > 0 else "-" for v in natural[i])
        print(f"  shared, 3        {n:8s} gives its natural pattern ({want}): {mm(per)}")
    for n in NEW:
        on = torch.stack([look(net, n, 0.05, torch.Generator().manual_seed(300 + s))
                          for s, net in enumerate(nets5["one per colour"])])            # (seeds, trials, 5)
        k = on.sum(2)
        each = ", ".join(f"{FIVE[j]} {100 * float(on[..., j].mean()):.0f}%" for j in range(5))
        R[f"B one per colour {n}"] = dict(none=float((k == 0).float().mean()), one=float((k == 1).float().mean()),
                                          several=float((k > 1).float().mean()))
        print(f"  one per colour   {n:8s} no neuron on {100 * float((k == 0).float().mean()):.0f}%, one on {100 * float((k == 1).float().mean()):.0f}%, "
              f"several on {100 * float((k > 1).float().mean()):.0f}%   (how often each is on: {each})")

    # ------------------------------------------------------------------ Part C: 8 colours, then two at once
    T8 = tables(ALL)
    pairs = list(itertools.combinations(range(8), 2))
    print("Part C - trained on all 8 colours; one colour, then two colours at once on the same wires")
    print(f"  {'code':16s} {'neurons':>7s} {'pairs with a pattern of their own':>34s}")
    sums = {}
    for c, t in T8.items():
        sums[c] = pair_table(t, pairs)
        own = sum(int((sums[c] == p).all(1).sum()) == 1 for p in sums[c])
        R[f"C own {c}"] = own
        print(f"  {c:16s} {t.shape[1]:7d} {own:>27d} of 28")
    print(f"  {'code':16s} {'what':>10s}  " + "  ".join(f"{'noise ' + str(n):>20s}" for n in NOISE))
    for c, t in T8.items():
        nets = [train(ALL, t, s) for s in SEEDS]
        save(nets[0], ALL, c, t)
        one, two = [], []
        for nz in NOISE:
            p1, p2 = [], []
            for s, net in enumerate(nets):
                g = torch.Generator().manual_seed(400 + s)
                outs = [look(net, n, nz, g, 500) for n in ALL]
                p1.append(float(sum((nearest(o, t)[0] == i).float().mean() for i, o in enumerate(outs)) / 8))
                ok = []
                for j, (a, b) in enumerate(pairs):
                    idx, alone = nearest((outs[a] + outs[b]).clamp(-1, 1), sums[c])
                    ok.append(((idx == j) & alone).float().mean())
                p2.append(float(sum(ok) / len(ok)))
            one.append(p1)
            two.append(p2)
        R[f"C one {c}"], R[f"C two {c}"] = dict(zip(map(str, NOISE), one)), dict(zip(map(str, NOISE), two))
        print(f"  {c:16s} {'1 colour':>10s}  " + "  ".join(f"{mm(p):>20s}" for p in one))
        print(f"  {c:16s} {'2 at once':>10s}  " + "  ".join(f"{mm(p):>20s}" for p in two))
    (HERE / "results.json").write_text(json.dumps(R, indent=1))
    print("-> results.json, models/ (the seed-0 network of each code)")
