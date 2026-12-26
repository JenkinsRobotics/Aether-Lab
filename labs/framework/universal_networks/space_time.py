"""
Space-time cortex: the brain region that learns WHERE and WHEN from the body's own senses.

It gets only what an animal gets: what it sees, hears and feels each step, plus a copy of the move it just made.
No GPS, no compass, no coordinates and no step-counting rule are built in. It is a plain trinary recurrent region
trained to PREDICT WHAT IT WILL SENSE NEXT given the move it is about to make. To predict well it has to keep
track of where it is and which way it faces, in two frames:

    self frame   (egocentric)  "the wall is ahead, home is behind me to the left"
    world frame  (allocentric) "I am 3 cells from where I started, facing the way I started"
    and time                   "how long since I set off"

Whether those frames really formed is checked from outside with simple linear readouts on unseen mazes
(Emergence demo 28). Optionally the region can also be taught with world-side position labels (`teach=True`
heads), as a fallback if prediction alone is not enough; demos must say which one they used.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .core import BitLinearRMS


class SpaceTimeCortexUP(nn.Module):
    """Trinary gated recurrent region (GRU-style gates on BitLinearRMS layers) + prediction / teaching heads."""

    bio = False

    def __init__(self, d_in: int = 26, d: int = 128, n_act: int = 4, d_pred: int = 22) -> None:
        super().__init__()
        self.d, self.n_act = d, n_act
        self.inp = BitLinearRMS(d_in, 3 * d, bias=True, norm=True)
        self.rec = BitLinearRMS(d, 3 * d, bias=False, norm=True)
        self.h0 = nn.Parameter(torch.zeros(1, d))
        # predict next senses from (state, the move about to be made)
        self.pred = nn.Sequential(BitLinearRMS(d + n_act, 2 * d, bias=True, norm=True), nn.GELU(),
                                  BitLinearRMS(2 * d, d_pred, bias=True, norm=True))
        # optional teaching heads (world position 2, world heading 4, home vector in body frame 2)
        self.teach_head = BitLinearRMS(d, 2 + 4 + 2, bias=True, norm=True)

    def step(self, x: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        ir, iz, inn = self.inp(x).chunk(3, -1)
        hr, hz, hn = self.rec(h).chunk(3, -1)
        r, z = torch.sigmoid(ir + hr), torch.sigmoid(iz + hz)
        n = torch.tanh(inn + r * hn)
        return (1 - z) * n + z * h

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs (B, T, d_in) -> states (B, T, d)."""
        h = self.h0.expand(obs.shape[0], -1)
        hs = []
        for t in range(obs.shape[1]):
            h = self.step(obs[:, t], h)
            hs.append(h)
        return torch.stack(hs, 1)

    def predict_next(self, H: torch.Tensor, next_act: torch.Tensor) -> torch.Tensor:
        return self.pred(torch.cat([H, F.one_hot(next_act, self.n_act).to(H.dtype)], -1))


if __name__ == "__main__":                                   # self-check: shapes and that learning signal flows
    m = SpaceTimeCortexUP()
    obs, act = torch.rand(3, 7, 26), torch.randint(0, 4, (3, 7))
    H = m(obs)
    p = m.predict_next(H, act)
    assert H.shape == (3, 7, 128) and p.shape == (3, 7, 22)
    p.square().mean().backward()
    assert m.inp.weight.grad is not None and m.rec.weight.grad.abs().sum() > 0
    print("SpaceTimeCortexUP ok:", sum(q.numel() for q in m.parameters()), "weights")
