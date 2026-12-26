"""
Track C ladder · V1: handwritten digits (MNIST) with a plain MLP, every retained neuron design as the hidden layer.

Network: 784 raw pixels (0..1, nothing else) -> 256 neurons of the design -> linear readout -> softmax. Time designs
(capacitor / PID arms) see the picture held for 8 steps; the readout reads their mean output over the last 4.
Data: official MNIST, train 54,000 / validation 6,000 (the same split as Demo 1 and Mk00e) / test 10,000, scored once
with the best-validation epoch. Adam lr 2e-3, batch 128, 10 epochs.
Designs (GOALS.md Track C): Standard = ReLU; size baseline = BitNet (ternary weights + ReLU); ours = the retained
Demo 0 designs JR-Tri-PID, JR-Tri-Cap (time, band output) and JR-Tri-Band (static, band output).
Columns: test accuracy (ranked), training time, weight bytes (2 bits for ternary weights, else 32), ONNEE.
The ladder's quick check first (--quick: 10% of the training data, 1 seed), then the full run (3 seeds).

    python3 ladder_v1_mlp.py [--quick] [--only names]
"""
import argparse
import copy
import gzip
import json
import math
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
from neurons import TAUS, SpikingCell, StaticLayer, run_time  # noqa: E402

DATA = next((p for p in HERE.parents if (p / "artifacts" / "datasets").exists()), HERE.parents[1]) / "artifacts" / "datasets" / "mnist"
OUT = HERE / "artifacts" / "ladder_v1_mlp.json"
H, HOLD, READ = 256, 8, 4
TIME = {"JR-Tri-PID": dict(pid=True, output="band"), "JR-Tri-Cap": dict(output="band")}
DESIGNS = ["ReLU", "BitNet (ternary w + ReLU)", "JR-Tri-Band", "JR-Tri-PID", "JR-Tri-Cap"]
INT_ADD_PJ, ANCHORS = 0.1, {"size_kb": (1, 10000), "energy_uj": (0.01, 1000), "train_min": (0.1, 1000)}   # = Mk00e


def mnist(split):
    X = np.frombuffer(gzip.open(DATA / f"{split}-images-idx3-ubyte.gz").read(), np.uint8, offset=16).reshape(-1, 784)
    y = np.frombuffer(gzip.open(DATA / f"{split}-labels-idx1-ubyte.gz").read(), np.uint8, offset=8).astype(np.int64)
    return torch.tensor(X, dtype=torch.float32) / 255, torch.tensor(y)


def splits():
    X, y = mnist("train")
    perm = torch.tensor(np.random.default_rng(123).permutation(len(y)))       # same split as Demo 1 / Mk00e
    return (X[perm[6000:]], y[perm[6000:]]), (X[perm[:6000]], y[perm[:6000]]), mnist("t10k")


class Net(nn.Module):
    def __init__(self, design):
        super().__init__()
        self.time = design in TIME
        self.hid = SpikingCell(784, H, TAUS, adapt=True, learn=True, **TIME[design]) if self.time else StaticLayer(design, 784, H)
        self.out = nn.Linear(H, 10)

    def forward(self, x):
        f = run_time(self.hid, x[:, None].expand(-1, HOLD, -1))[:, -READ:].mean(1) if self.time else self.hid(x)
        return self.out(f)


@torch.no_grad()
def accuracy(net, X, y, bs=2000):
    return sum(int((net(X[i:i + bs]).argmax(1) == y[i:i + bs]).sum()) for i in range(0, len(y), bs)) / len(y)


def onnee(acc, kb, macs, train_s):
    band = lambda v, best, worst: float(np.clip((math.log10(worst) - math.log10(max(v, 1e-12))) / (math.log10(worst) - math.log10(best)), 0, 1))
    return max(0.0, (acc - 0.1) / 0.9) * band(kb, *ANCHORS["size_kb"]) * band(macs * INT_ADD_PJ / 1e6, *ANCHORS["energy_uj"]) \
        * band(train_s / 60, *ANCHORS["train_min"])


def job(args):
    design, sd, quick = args
    torch.set_num_threads(1)
    (X, y), (Xv, yv), (Xt, yt) = splits()
    if quick:
        X, y = X[:5400], y[:5400]
    torch.manual_seed(sd)
    net = Net(design)
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    best, state, t0 = -1.0, None, time.time()
    for ep in range(3 if quick else 10):
        for idx in torch.randperm(len(y)).split(128):
            loss = F.cross_entropy(net(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
        va = accuracy(net, Xv, yv)
        if va > best:
            best, state = va, copy.deepcopy(net.state_dict())
    secs = time.time() - t0
    net.load_state_dict(state)
    te = accuracy(net, Xt, yt)                                           # scored once
    n_w = sum(p.numel() for p in net.hid.parameters() if p.dim() > 1) + net.out.weight.numel()
    bits = 2 if "BitNet" in design else 32
    kb = (sum(p.numel() for p in net.hid.parameters() if p.dim() > 1) * bits + net.out.weight.numel() * 32) / 8 / 1024
    macs = n_w * (HOLD if design in TIME else 1)
    return design, sd, {"test": te, "val": best, "train_s": secs, "weight_kb": kb, "macs": macs, "onnee": onnee(te, kb, macs, secs)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    seeds = range(1) if a.quick else range(3)
    designs = [d for d in DESIGNS if not a.only or d in a.only]
    jobs = sorted([(d, s, a.quick) for d in designs for s in seeds], key=lambda j: -(j[0] in TIME))
    t0 = time.time()
    with Pool(min(len(jobs), 8)) as pool:
        rows = pool.map(job, jobs, chunksize=1)
    out = OUT.with_name(OUT.stem + "_quick.json") if a.quick else OUT
    R = json.loads(out.read_text()) if a.only and out.exists() else {"runs": {}}
    for d, s, r in rows:
        R["runs"].setdefault(d, {})[str(s)] = r
    R |= {"protocol": __doc__.split("\n\n")[1].strip(), "minutes": (time.time() - t0) / 60}
    out.write_text(json.dumps(R, indent=1))
    print(f"\nTrack C · V1 · MNIST, 784 -> 256 -> 10 · {'quick check (10% data, 1 seed)' if a.quick else '3 seeds'} · test scored once\n")
    print(f"{'design':28s} {'test':>14s} {'train min':>9s} {'weights kB':>10s} {'ONNEE':>6s}")
    summ = {d: {k: [r[k] for r in rs.values()] for k in ("test", "train_s", "weight_kb", "onnee")} for d, rs in R["runs"].items()}
    for d, s in sorted(summ.items(), key=lambda kv: -np.mean(kv[1]["test"])):
        print(f"{d:28s} {100 * np.mean(s['test']):6.2f} ±{100 * np.std(s['test']):5.2f}% {np.mean(s['train_s']) / 60:9.1f}"
              f" {np.mean(s['weight_kb']):10.0f} {100 * np.mean(s['onnee']):5.1f}%")
    print(f"\n({R['minutes']:.1f} min)")


if __name__ == "__main__":
    main()
