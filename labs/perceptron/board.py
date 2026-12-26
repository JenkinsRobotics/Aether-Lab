"""
A BOARD OF STANDARD UNIVERSAL-PERCEPTRON NEURONS, wired by name. Shared by the module demos in this folder.

Every neuron is labs/neuron/universal_neuron.py's Universal, unchanged, in one setting per board:
    "steady band"   leaky charge; output +1 above its threshold, -1 below minus its threshold, 0 between (JR-Tri-Cap)
    "graded"        leaky charge; output = how far the charge is above the threshold (JR-ReLU)
    "spike"         leaky charge; a 1 when it passes the threshold, then the charge drops by the threshold (JR-LIF),
                    or is emptied with reset="empty"
Per tick, for every neuron at once (single-cycle: each reads the others' outputs of the previous tick):
    charge = leak * charge + (1 - leak) * (s_in * sum(w * input) + s_rec * sum(w * neuron output) + bias)
Every w is -1 / 0 / +1. s_in and s_rec are the one scale the trinary rule gives each weight matrix.
A neuron's own knobs: its leak (as a time constant tau, in ticks), its threshold, its bias.
Noise: a random extra input on every neuron every tick (standard deviation `noise`, in threshold units when the
threshold is 1).
"""
import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from neuron_path import NEURON  # noqa: E402
sys.path.insert(0, str(NEURON))
import neurons as N  # noqa: E402
import universal_neuron as U  # noqa: E402


class Board:
    def __init__(self, inputs, neurons, out="steady band", s_in=1.5, s_rec=1.5, reset="subtract"):
        """inputs: names of the input lines. neurons: {name: dict(w={source name: -1 / +1}, thr=1.0, bias=0.0, tau=4.0)}."""
        self.inputs, self.names = list(inputs), list(neurons)
        E, H = len(self.inputs), len(self.names)
        self.layer = U.Universal(max(E, 1), H, out=out, taus=(0,), memory=True, rec=True, reset=reset).double()
        win, rec = torch.zeros(H, max(E, 1), dtype=torch.float64), torch.zeros(H, H, dtype=torch.float64)
        for i, (name, n) in enumerate(neurons.items()):
            for src, w in n.get("w", {}).items():
                assert w in (-1, 1), f"{name}: weights are -1 / 0 / +1"
                (win if src in self.inputs else rec)[i, (self.inputs if src in self.inputs else self.names).index(src)] = w
        leak = torch.tensor([math.exp(-1 / n.get("tau", 4.0)) for n in neurons.values()], dtype=torch.float64)
        with torch.no_grad():
            for lin, w, s in ((self.layer.win, win, s_in), (self.layer.wrec, rec, s_rec)):
                nz = int((w != 0).sum())                      # the trinary rule sets every non-zero weight to mean|w|:
                lin.parametrizations.weight.original.copy_(w * s * w.numel() / max(nz, 1))     # make that mean equal s
                assert nz == 0 or torch.allclose(lin.weight.abs().max(), torch.tensor(s, dtype=torch.float64))
            self.layer.win.bias.copy_(torch.tensor([n.get("bias", 0.0) for n in neurons.values()], dtype=torch.float64))
            self.layer.alpha.copy_(torch.log(leak / (1 - leak)))
            self.layer.theta.copy_(torch.tensor([N._inv_softplus(n.get("thr", 1.0)) if n.get("thr", 1.0) > 1e-6 else -30.0
                                                 for n in neurons.values()], dtype=torch.float64))
        self.leak, self.E = leak, E

    def start(self, B=1):
        self.st = tuple(s.double() for s in self.layer.init(B))
        return self

    @torch.no_grad()
    def tick(self, x=None, noise=0.0):
        """x: {input name: value or (B,) tensor} -> {neuron name: (B,) output}."""
        B = self.st[2].shape[0]
        xin = torch.zeros(B, max(self.E, 1), dtype=torch.float64)
        for k, v in (x or {}).items():
            xin[:, self.inputs.index(k)] = v
        z, (xi, zi, v, a, zz) = self.layer(xin, self.st)
        if noise:                                            # enters the next tick's charge exactly as an input would
            v = v + (1 - self.leak) / self.leak * noise * torch.randn_like(v)
        self.st = (xi, zi, v, a, zz)
        return {n: z[:, i] for i, n in enumerate(self.names)}
