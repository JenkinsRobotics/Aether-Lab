"""
EVERY DESIGN on digits (MNIST) and letters (EMNIST): the evidence before any design is cut.

Same network for every design: 784 raw pixels (0..1) -> 256 neurons of the design -> linear readout -> softmax. Time
designs see the picture held for 8 steps and the readout reads their mean output over the last 4 (as in ladder V1).
Adam lr 2e-3, batch 128, 10 epochs, best-validation epoch tested once.
Data (official splits): digits = MNIST train 54,000 / validation 6,000 (Demo 1's split) / test 10,000;
letters = EMNIST letters (26 classes) train 112,320 / validation 12,480 (10% of the official training set, fixed seed)
/ official test 20,800.
Designs (46): the 8 static designs, all 16 time designs of Demo 0.1, the 13 synapse / arm formats of Neuron B, the 5
single-trace-arm variants of B2, and 4 wiring variants of Neuron C (sparse 25%, rewire-swap, rewire-grow, dense + L1).
Arms that prune / regrow or rewire do so every 50 steps in the first 80% of training, as in Demo 0.
The 5 HEAVY designs (micro arms x2, single-trace arms with learned decays x3) keep a state for every neuron x input at
every sub-step: 10-100 s per batch here, days to weeks for a full run. They get the ladder's quick check only (--heavy:
10% of the training data, 3 epochs; saved apart and labelled as such), with each batch split into 8 parts and the
gradients added up (the same update, less memory).
Seeds: 1 per design and dataset (a screen with the full data and full training); the leading and borderline designs
get 3 seeds afterwards. Columns: test accuracy, training time, weight bytes, ONNEE.

    python3 all_designs_mlp.py --data digits|letters [--quick] [--only names]
"""
import argparse
import copy
import gzip
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "demo_0_logic_neuron"))
from neurons import STATIC, TAUS, TIME, SpikingCell, StaticLayer, run_time  # noqa: E402
from ladder_v1_mlp import accuracy, onnee, splits as mnist_splits  # noqa: E402

DATA = next((p for p in HERE.parents if (p / "artifacts" / "datasets").exists()), HERE.parents[1]) / "artifacts" / "datasets"
H, HOLD, READ = 256, 8, 4
CAP = dict(adapt=True, learn=True)
ARMS = {   # Neuron B / B2 / C formats as a layer of 256 neurons (sub-steps as in Demo 0.1: the input is a held picture)
    "JR-Spike-SignGain-1bit": dict(trinary="arm", gain_bits=1), "JR-Spike-SignGain-2bit": dict(trinary="arm", gain_bits=2),
    "JR-Spike-SignGain-4bit": dict(trinary="arm", gain_bits=4), "JR-Spike-SignGain-Float": dict(trinary="arm", gain_bits=None),
    "JR-Spike-SignGain-1bit-ArmGain": dict(trinary="arm", arm_gain=True),
    "JR-Spike-TraceSign-1bit": dict(trinary="trace", gain_bits=1), "JR-Spike-TraceSign-4bit": dict(trinary="trace", gain_bits=4),
    "JR-Spike-TraceSign-Float": dict(trinary="trace", gain_bits=None),
    "JR-Spike-BranchArms2": dict(branches=2), "JR-Spike-BranchArms4": dict(branches=4),
    "JR-Spike-BranchArms4-2bit": dict(branches=4, arm_bits=2), "JR-Spike-BranchArms4-2bit-Prune": dict(branches=4, arm_bits=2, regrow=True),
    "JR-Spike-MicroArms-2bit-Prune": dict(dendrites=2, arm_bits=2, regrow=True),
    "JR-Spike-SingleTraceArms-EI": dict(arms="ei"), "JR-Spike-SingleTraceArms-SameSign": dict(arms="same"),
    "JR-Spike-SingleTraceArms-Liquid": dict(arms="random", arm_liquid=True),
    "JR-Spike-SingleTraceArms-EI-Liquid": dict(arms="ei", arm_liquid=True),
    "JR-Spike-SingleTraceArms-SameSign-Liquid": dict(arms="same", arm_liquid=True),
    "JR-Spike-Cap-Sparse25": dict(wiring=196), "JR-Spike-Cap-Rewire25-Swap": dict(wiring=196, rewire="swap"),
    "JR-Spike-Cap-Rewire25-Grow": dict(wiring=196, rewire="grow"), "JR-Spike-Cap-L1": dict(),
}
DESIGNS = [*STATIC, *TIME, *ARMS]
HEAVY = {"JR-Spike-MicroArms", "JR-Spike-MicroArms-2bit-Prune", "JR-Spike-SingleTraceArms-Liquid",
         "JR-Spike-SingleTraceArms-EI-Liquid", "JR-Spike-SingleTraceArms-SameSign-Liquid"}
BITS = {"BitNet (ternary w + ReLU)": 2, "JR-Tri-Band-TriW": 2, "JR-Spike-SignGain-1bit": 2, "JR-Spike-SignGain-1bit-ArmGain": 2,
        "JR-Spike-SignGain-2bit": 3, "JR-Spike-SignGain-4bit": 5, "JR-Spike-TraceSign-1bit": 2, "JR-Spike-TraceSign-4bit": 5,
        "JR-Spike-BranchArms4-2bit": 3, "JR-Spike-BranchArms4-2bit-Prune": 3, "JR-Spike-MicroArms-2bit-Prune": 3}


def letters():
    def load(split):
        p = DATA / "emnist" / "gzip" / f"emnist-letters-{split}-"
        X = np.frombuffer(gzip.open(f"{p}images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 28, 28).transpose(0, 2, 1)
        y = np.frombuffer(gzip.open(f"{p}labels-idx1-ubyte.gz").read(), np.uint8, offset=8).astype(np.int64) - 1   # 1..26 -> 0..25
        return torch.tensor(X.reshape(-1, 784), dtype=torch.float32) / 255, torch.tensor(y)
    X, y = load("train")
    perm = torch.tensor(np.random.default_rng(123).permutation(len(y)))
    nv = len(y) // 10
    return (X[perm[nv:]], y[perm[nv:]]), (X[perm[:nv]], y[perm[:nv]]), load("test")


class Net(nn.Module):
    def __init__(self, design, n_out):
        super().__init__()
        self.time = design not in STATIC
        if design in STATIC:
            self.hid = StaticLayer(design, 784, H)
        elif design in TIME:
            self.hid = TIME[design](784, H)
        else:
            self.hid = SpikingCell(784, H, TAUS, **CAP, **ARMS[design])
        self.out = nn.Linear(H, n_out)

    def forward(self, x):
        f = run_time(self.hid, x[:, None].expand(-1, HOLD, -1))[:, -READ:].mean(1) if self.time else self.hid(x)
        return self.out(f)


def job(args):
    design, data, sd, quick = args
    torch.set_num_threads(1)
    (X, y), (Xv, yv), (Xt, yt) = mnist_splits() if data == "digits" else letters()
    if quick:
        X, y = X[:len(y) // 10], y[:len(y) // 10]
    torch.manual_seed(sd)
    net = Net(design, int(y.max()) + 1)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    parts, cell, step = (8 if design in HEAVY else 1), net.hid, 0
    total = (3 if quick else 10) * (len(y) // 128 + 1)
    best, state, t0 = -1.0, None, time.time()
    for ep in range(3 if quick else 10):
        for idx in torch.randperm(len(y)).split(128):
            opt.zero_grad()
            for sub in idx.chunk(parts):                     # same gradient as one batch, in parts
                loss = F.cross_entropy(net(X[sub]), y[sub]) * len(sub) / len(idx)
                if design == "JR-Spike-Cap-L1":
                    loss = loss + 1e-5 * cell.win.weight.abs().sum() * len(sub) / len(idx)
                loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if step % 50 == 0 and step < 0.8 * total:
                if getattr(cell, "regrow", False):
                    cell.prune_regrow()
                if getattr(cell, "rewire_mode", None):
                    cell.rewire(n=10)
        va = accuracy(net, Xv, yv)
        if va > best:
            best, state = va, copy.deepcopy(net.state_dict())
    secs = time.time() - t0
    net.load_state_dict(state)
    te = accuracy(net, Xt, yt)                                           # scored once
    w = [p for p in net.hid.parameters() if p.dim() > 1]
    n_hid = sum(p.numel() for p in w)
    if getattr(cell, "wiring", 0):
        n_hid -= int((1 - cell.wmask.mean()) * cell.win.weight.numel())  # unwired input weights are not stored
    kb = (n_hid * BITS.get(design, 32) + net.out.weight.numel() * 32) / 8 / 1024
    macs = (n_hid + net.out.weight.numel()) * (HOLD if net.time else 1)
    return design, sd, {"test": te, "val": best, "train_s": secs, "weight_kb": kb, "macs": macs, "onnee": onnee(te, kb, macs, secs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["digits", "letters"], required=True)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--heavy", action="store_true", help="the 5 heavy designs only (use with --quick)")
    a = ap.parse_args()
    designs = [d for d in DESIGNS if d in a.only] if a.only else [d for d in DESIGNS if (d in HEAVY) == a.heavy]
    jobs = sorted([(d, a.data, s, a.quick) for d in designs for s in range(a.seeds)],
                  key=lambda j: (-(j[0] in HEAVY), -(j[0] not in STATIC)))           # slow jobs first
    out = HERE / "artifacts" / f"all_designs_{a.data}{'_quick' if a.quick else ''}.json"
    t0 = time.time()
    R = json.loads(out.read_text()) if out.exists() else {"runs": {}}
    with Pool(8) as pool:
        for d, s, r in pool.imap_unordered(job, jobs):
            R["runs"].setdefault(d, {})[str(s)] = r
            R |= {"protocol": __doc__.split("\n\n")[1].strip(), "minutes": (time.time() - t0) / 60}
            out.write_text(json.dumps(R, indent=1))                              # saved as each design finishes
            print(f"  {d:42s} seed {s}  test {100 * r['test']:.2f}%  ({r['train_s'] / 60:.1f} min)", flush=True)
    print(f"\n{a.data} · every design · ranked by test accuracy\n")
    rows = sorted(R["runs"].items(), key=lambda kv: -np.mean([r["test"] for r in kv[1].values()]))
    for i, (d, rs) in enumerate(rows, 1):
        t = [r["test"] for r in rs.values()]
        print(f"{i:3d}. {d:42s} {100 * np.mean(t):6.2f}%  ({len(t)} seed{'s' if len(t) > 1 else ''})"
              f"  {np.mean([r['train_s'] for r in rs.values()]) / 60:6.1f} min  {np.mean([r['weight_kb'] for r in rs.values()]):7.0f} kB")
    print(f"\n({(time.time() - t0) / 60:.1f} min)")


if __name__ == "__main__":
    main()
