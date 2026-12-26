"""Where a program life and a wired life part ways, how far apart were the options the choice depended on?
    python3 labs/stacks/ep08_learning_module/dust.py ARM TRAINER SEED"""
import random
import sys

import torch

import tictactoe as TT
from module import Module
from wired import Wired


class Spy:
    def __init__(self, L):
        self.L, self.log = L, []

    learning = property(lambda s: s.L.learning, lambda s, v: setattr(s.L, "learning", v))

    def moment(self, options, goal=1, noise=None, outcome=0.0):
        ex = self.L.expand(options) if options else []
        scores = [goal * self.L.worth(o) + (noise[k] if noise else 0.0) for k, o in enumerate(ex)]
        out = self.L.moment(options, goal, noise, outcome)
        self.log.append((out[0], scores))
        return out


def where(arm, trainer, seed, games=3000):
    levels = TT.ARMS[arm]
    a, b = (Spy(M(grow="grow" in levels, depth=3 if "deep" in levels else 2, max_pairs=3000)) for M in (Module, Wired))
    for M in (a, b):
        rng = random.Random(seed)
        for g in range(games):
            TT.game(M, levels, trainer, rng, "XO"[g % 2])
            if len(M.log) > 10 ** 6:
                break
    i = next((k for k, (x, y) in enumerate(zip(a.log, b.log)) if x[0] != y[0]), None)
    if i is None:
        return print(f"{arm}, {trainer}, life {seed}: no difference in {len(a.log)} moments")
    (pa, sa), (pb, _) = a.log[i], b.log[i]
    print(f"{arm}, {trainer}, life {seed}: first difference at moment {i}. Program picked option {pa}, wiring option {pb}; "
          f"in the program their scores differ by {sa[pa] - sa[pb]:.3g}")


if __name__ == "__main__":
    torch.set_num_threads(1)
    where(sys.argv[1], sys.argv[2], int(sys.argv[3]))
