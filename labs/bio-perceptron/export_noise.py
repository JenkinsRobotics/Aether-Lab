"""Keep the random numbers the REAL code draws, so the Aether Lab app can replay a noisy run exactly (the app cannot
reproduce torch's generator, so it is handed the samples). Used by the export_lesson.py of episodes 9, 10 and 12;
the app's side is src/bio/bioNoise.ts.

    with keep("randn_like") as z:        # every torch.randn_like(...) drawn inside is also appended to z, in order
        out = episode_code()
    with keep("rand") as u:              # the same for torch.rand(...)
        spikes = irregular_trains(...)
"""
import contextlib

import torch


@contextlib.contextmanager
def keep(name):
    real, kept = getattr(torch, name), []

    def draw(*a, **k):
        v = real(*a, **k)
        kept.append(v.flatten().tolist())
        return v

    setattr(torch, name, draw)
    try:
        yield kept
    finally:
        setattr(torch, name, real)


class Logged:
    """Stands in for a cell: every step's result (V, second state) is kept. Everything else is the cell's own."""
    def __init__(self, cell):
        self.cell, self.V, self.n = cell, [], []

    def step(self, V, n, I, dt, method="exp"):
        V2, n2 = self.cell.step(V, n, I, dt, method)
        self.V.append(V2.flatten().tolist())
        self.n.append(n2.flatten().tolist())
        return V2, n2

    def __getattr__(self, name):
        return getattr(self.cell, name)
