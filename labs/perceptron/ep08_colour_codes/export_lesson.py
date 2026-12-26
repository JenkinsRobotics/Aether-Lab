"""Write what the Aether Lab lesson runs (src/perceptron/colourCodes.json) and the REAL networks' answers that the
app's copy must reproduce (src/perceptron/colourCodes.replay.json, read only by colourCodes.test.ts).

The lesson runs the five networks colour_codes.py saved in models/ (its first training, seed 0, of each code). Each
layer is written as the real layer holds it: its -1 / 0 / +1 weights times the layer's one scale, its biases, and for
"band" code neurons their learned thresholds. The answers are taken from the real networks in 64-bit, after checking
that they give the same code outputs as the saved 32-bit networks on every recorded input.

    python3 labs/perceptron/ep08_colour_codes/colour_codes.py     # first, if models/ is missing (about 40 s)
    python3 labs/perceptron/ep08_colour_codes/export_lesson.py    # CPU, a second
"""
import copy
import itertools
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import colour_codes as CC  # noqa: E402

SRC = HERE.parents[2] / "src" / "perceptron"
PAIRS = list(itertools.combinations(range(8), 2))
SAMPLES = 4


def baked(layer, out, check):
    """one static layer as the real neuron holds it. Every weight is -1, 0 or +1 times the layer's one scale."""
    W = layer.win.weight.detach()
    scale = float(W.abs().max())
    assert set((W / scale).round().flatten().tolist()) <= {-1.0, 0.0, 1.0} and torch.allclose((W / scale).round() * scale, W)
    d = dict(out=out, w=W.tolist(), scale=scale, bias=layer.win.bias.detach().tolist())
    if out == "band":
        d["band"] = layer.g.band.t.detach().abs().tolist()             # -1 below -t, 0 inside, +1 above t
    assert check(layer)
    return d


@torch.no_grad()
def one(path):
    net32, saved = CC.load(path)
    net = copy.deepcopy(net32).double()
    names, table, code = saved["colours"], saved["table"], saved["code"]
    g = torch.Generator().manual_seed(8)
    looks, same = [], True
    for colour in CC.ALL:                             # also the colours a 5-colour network never saw
        for noise in CC.NOISE:
            x = CC.sense(torch.tensor(CC.RGB[colour], dtype=torch.float32).repeat(SAMPLES, 1), noise, g)
            hidden = net.hid(x.double(), None)[0]
            out = net.code(hidden, None)[0]
            same &= bool((out.float() == net32(x)).all())
            idx, alone = CC.nearest(out.float(), table)
            for k in range(SAMPLES):
                looks.append(dict(colour=colour, noise=noise, x=x[k].tolist(), hidden=hidden[k].tolist(), code=out[k].tolist(),
                                  nearest=int(idx[k]), alone=bool(alone[k])))
    assert same, f"{path.name}: the 64-bit copy answers differently from the saved network"
    d = dict(code=code, colours=names, table=table.tolist(), seed=saved["seed"],
             hid=baked(net.hid, "relu", lambda L: L.g.kind == "float 0..any (ReLU)"),
             out=baked(net.code, saved["out"], lambda L: L.g.kind == ("0 / 1" if saved["out"] == "step" else "-1 / 0 / +1")))
    rec = dict(file=path.name, looks=looks)
    if len(names) == 8:                               # two colours at once: colour_codes.py's Part C reader
        sums = CC.pair_table(table, PAIRS)
        d["pairs"] = sums.tolist()
        d["pairs_own"] = [int((sums == p).all(1).sum()) == 1 for p in sums]
        by = {(q["colour"], q["noise"]): [r for r in looks if r["colour"] == q["colour"] and r["noise"] == q["noise"]] for q in looks}
        two = []
        for j, (a, b) in enumerate(PAIRS):
            for noise in CC.NOISE:
                for k in range(SAMPLES):
                    wires = (torch.tensor(by[CC.ALL[a], noise][k]["code"]) + torch.tensor(by[CC.ALL[b], noise][(k + 1) % SAMPLES]["code"])).clamp(-1, 1)[None].float()
                    idx, alone = CC.nearest(wires, sums)
                    two.append(dict(a=by[CC.ALL[a], noise][k]["code"], b=by[CC.ALL[b], noise][(k + 1) % SAMPLES]["code"], pair=j,
                                    nearest=int(idx[0]), alone=bool(alone[0])))
        rec["two"] = two
    return d, rec


if __name__ == "__main__":
    torch.set_num_threads(1)
    R = json.loads((HERE / "results.json").read_text())
    nets, recs = {}, {}
    for path in sorted(CC.MODELS.glob("*.pt")):
        d, rec = one(path)
        key = f"{len(d['colours'])} {d['code']}"
        nets[key], recs[key] = d, rec
        # how this saved network (seed 0) scored in colour_codes.py itself, without noise
        part = "A" if len(d["colours"]) == 5 else "C one"
        d["scored"] = dict(one=R[f"{part} {d['code']}"]["0.0"][d["seed"]], two=R[f"C two {d['code']}"]["0.0"][d["seed"]] if len(d["colours"]) == 8 else None)
        ok = sum(r["nearest"] == CC.ALL.index(r["colour"]) for r in rec["looks"] if r["noise"] == 0 and r["colour"] in d["colours"]) / (SAMPLES * len(d["colours"]))
        print(f"  {path.name:32s} {len(d['hid']['w'])} hidden, {len(d['out']['w'])} code neurons ({d['out']['out']});  its own colours without noise: {100 * ok:.0f}% here, {100 * d['scored']['one']:.0f}% in results.json")
    mean = lambda v: sum(v) / len(v)
    lesson = dict(
        nets=nets, colours=CC.ALL, rgb=[CC.RGB[n] for n in CC.ALL], mix=CC.MIX.tolist(), pairs=PAIRS, noise_levels=list(CC.NOISE),
        trained_noise=0.05, trainings=len(CC.SEEDS),
        measured=dict(
            five={c: {n: mean(v) for n, v in R[f"A {c}"].items()} for c in ("one per colour", "shared, 3")},
            unseen={n: dict(natural=R[f"B shared {n}"], one_per_colour=R[f"B one per colour {n}"]) for n in CC.NEW},
            own={c: R[f"C own {c}"] for c in ("one per colour", "shared, 3", "shared, 12")},
            one={c: {n: mean(v) for n, v in R[f"C one {c}"].items()} for c in ("one per colour", "shared, 3", "shared, 12")},
            two={c: {n: mean(v) for n, v in R[f"C two {c}"].items()} for c in ("one per colour", "shared, 3", "shared, 12")},
            one_runs={c: R[f"C one {c}"]["0.0"] for c in ("one per colour", "shared, 3", "shared, 12")}))
    (SRC / "colourCodes.json").write_text(json.dumps(lesson))
    sensed = [dict(colour=n, x=CC.sense(torch.tensor(CC.RGB[n], dtype=torch.float32)[None], 0.0, None)[0].tolist()) for n in CC.ALL]
    (SRC / "colourCodes.replay.json").write_text(json.dumps(dict(nets=recs, sensed=sensed)))
    print(f"-> {SRC / 'colourCodes.json'}, colourCodes.replay.json")
