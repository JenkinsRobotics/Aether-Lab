"""
OUTPUT LEVELS: does it matter what a perceptron's output can be?

Network: 4 layers - 1 input layer (784 bits: digits + letters, every pixel a 0 / 1), 2 hidden layers (32 or 256
neurons each, all the same design), 1 output layer (36: 0-9 then A-Z). Only the hidden neurons' output rule and weight
format change:
  output   -1 / 0 / +1      3 steps, learned band (JR-Tri-Band's rule)
           0 / 1            2 steps (the classic perceptron)
           float 0..1       any value from 0 to 1 (clamped sum)
           integer 0..100   101 steps: the 0..1 value rounded to a whole number out of 100 (7 bits); the next layer
                            reads it as n / 100, a fixed scale
           float 0..any     ReLU, the standard (reference)
           integer 0..any   ReLU rounded to a whole number after a learned gain per layer (fixed-point: the gain
                            sets the step size); the next layer reads the whole number as it is
           ... + dead band  the same output, but exactly 0 inside a learned band (t per neuron, starts at 0.5) and the
                            full value outside it: the smallest output that is not 0 is t (a jump, not a slope)
           signed float + dead band   0 inside +-t, the value itself (+ or -) outside
           NO ZERO (a floor instead of 0): float 0.1..1, float 0.1..any, integer 1..any, -1 / +1 (the band without 0)
           leaky ReLU: a above 0, 0.01 a below · inverted ReLU: a below 0, 0 above (0 to -any) · inverted leaky ReLU:
           a below 0, 0.01 a above · inverted, no zero: never above -1 (-1 to -any) · the same, shifted: -1 + min(a, 0)
  weights  float (32 bit) or -1 / 0 / +1 (2 bit, BitNet's rule)
Steps are trained through a smooth stand-in (straight-through); the forward pass is always the stepped value.
Adam lr 2e-3, batch 128, 5 epochs, best-validation epoch tested once, 2 seeds. Fits the 5-minute test rule.

    python3 output_levels.py
"""
import copy
import math
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.utils.parametrize  # noqa: F401


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "demo_0_logic_neuron"))
from neurons import Band, Step, ste, ternary  # noqa: E402

OUT = Path(__file__).resolve().parent / "artifacts" / "output_levels.json"
OUTPUTS = ["-1 / 0 / +1", "0 / 1", "float 0..any (ReLU)", "integer 0..any", "float 0..any + dead band", "leaky ReLU", "tanh",
           "integer sum"]   # integer sum: -1 / 0 / +1 weights with NO scale, output floor(ReLU(sum) / 2^k): integer adds and a shift only
RETIRED = ["float 0..1", "integer 0..100", "integer 0..any + dead band", "float 0..1 + dead band",           # user, 2026-11-17:
           "signed float + dead band",                                                                   # no edge over a kept design
           "float 0.1..1 (no zero)", "float 0.1..any (no zero)", "integer 1..any (no zero)", "-1 / +1 (no zero)",   # no zero: no use
           "inverted ReLU (-any..0)", "inverted leaky ReLU", "inverted, no zero (-any..-1)",   # user, 2026-11-17: inversion gave
           "inverted, no zero, shifted (-1 + min(a, 0))"]                                    # no benefit; code and results kept
WEIGHTS = ["float", "-1 / 0 / +1"]
RETIRED_PAIRS = {("integer 0..any", "float"),              # Integer Out (float w): float weights still multiply; -15 pts on CIFAR
                 ("leaky ReLU", "-1 / 0 / +1"),            # Leaky BitNet: never ahead of BitNet
                 ("float 0..any + dead band", "-1 / 0 / +1"),   # BitNet + dead band: behind BitNet everywhere
                 ("tanh", "-1 / 0 / +1"),
                 ("integer sum", "float")}                 # integer sum is trinary-weight by definition                  # Trinary In, tanh: worst function fitter
# user, 2026-11-17; code and results kept


def kept(o, w):
    return (o, w) not in RETIRED_PAIRS
WIDTHS = (32, 256)


class Out(nn.Module):
    def __init__(self, kind, n):
        super().__init__()
        self.kind, self.band, self.gain = kind, Band(n), nn.Parameter(torch.tensor(4.0))
        self.t = nn.Parameter(torch.full((n,), 0.5))

    def gate(self, a):
        """1 outside the dead band, 0 inside (learned t per neuron)."""
        t = self.t.abs()
        x = a.abs() if self.kind.startswith("signed") else a
        if not torch.is_grad_enabled():                    # answering only: no smooth stand-in
            return (x > t).float()
        return ste((x > t).float(), torch.sigmoid(8 * (x - t)))

    def forward(self, a):
        if self.kind.endswith("+ dead band"):
            base = {"float 0..any + dead band": "float 0..any (ReLU)", "integer 0..any + dead band": "integer 0..any",
                    "float 0..1 + dead band": "float 0..1", "signed float + dead band": None}[self.kind]
            kind, self.kind = self.kind, base or "signed"
            v = a if base is None else self.forward(a)
            self.kind = kind
            return v * self.gate(a)
        if self.kind == "-1 / 0 / +1":
            return self.band(a)
        if self.kind == "tanh":
            return torch.tanh(a)
        if self.kind == "leaky ReLU":
            return F.leaky_relu(a, 0.01)
        if self.kind == "inverted ReLU (-any..0)":
            return a.clamp(max=0)
        if self.kind == "inverted leaky ReLU":
            return -F.leaky_relu(-a, 0.01)
        if self.kind == "inverted, no zero (-any..-1)":
            return a.clamp(max=-1)
        if self.kind == "inverted, no zero, shifted (-1 + min(a, 0))":
            return a.clamp(max=0) - 1
        if self.kind == "float 0.1..1 (no zero)":
            return a.clamp(0.1, 1)
        if self.kind == "float 0.1..any (no zero)":
            return a.clamp(min=0.1)
        if self.kind == "integer 1..any (no zero)":
            r = (a * self.gain).clamp(min=1)
            return ste(r.round(), r)
        if self.kind == "-1 / +1 (no zero)":
            return torch.where(a > 0, 1.0, -1.0) if not torch.is_grad_enabled() else ste(torch.where(a > 0, 1.0, -1.0), torch.tanh(4 * a))
        if self.kind == "0 / 1":
            return Step()(a)
        if self.kind == "float 0..any (ReLU)":
            return F.relu(a)
        if self.kind == "integer sum":
            if self.shift is None:    # set ONCE from the first sums seen: a power of two near their spread (any input scale)
                self.shift = 2.0 ** max(0, round(math.log2(max(float(a.detach().std()), 1.0))))
            r = F.relu(a) / self.shift
            return ste(r.floor(), r)
        if self.kind == "integer 0..any":
            r = F.relu(a * self.gain)
            return ste(torch.round(r), r)
        c = a.clamp(0, 1)
        return c if self.kind == "float 0..1" else ste(torch.round(c * 100) / 100, c)


class _TernaryNoScale(nn.Module):
    """-1 / 0 / +1 weights used as they are (no scale): with whole-number inputs every sum is a whole number."""
    def forward(self, w):
        s = w.abs().mean().clamp(min=1e-5)
        return ste((w / s).round().clamp(-1, 1), w / s)


class _RoundBias(nn.Module):
    def forward(self, b):
        return ste(b.round(), b)


def layer(out, w, n_in, h):
    lin = nn.Linear(n_in, h)
    o = Out(out, h)
    if out == "integer sum":
        nn.utils.parametrize.register_parametrization(lin, "weight", _TernaryNoScale())
        nn.utils.parametrize.register_parametrization(lin, "bias", _RoundBias())
        o.shift = None              # cifar_conv.py's fixed 2^round(log2(sqrt(n_in))) assumed 0..255 inputs: on 0 / 1 bits it
                                    # silenced 99% of layer 1 (4.8%, 2026-11-17), so the shift is now set from the first sums
        return nn.Sequential(lin, o)
    return nn.Sequential(ternary(lin) if w != "float" else lin, o)
