"""Hand a bare Universal layer (not wrapped in a Board) to the Aether Lab app, in the shape export_board.dump()
gives a Board, so src/kit/board.ts can run it. Used for episode 1's capacitor resonator (its ring and its reader)
where episodes 6 and 7 build on it."""
import torch
import torch.nn.functional as F


def dump_layer(L, inputs, names):
    """A layer without memory takes this tick's sum as its charge: that is a leak of exactly 0."""
    H = len(names)
    return dict(inputs=inputs, names=names, out=L.out, reset="empty" if L.empty else "subtract",
                win=L.win.weight.detach().tolist(), wrec=L.wrec.weight.detach().tolist() if L.rec else [[0.0] * H for _ in range(H)],
                bias=L.win.bias.detach().tolist(), leak=torch.sigmoid(L.alpha).tolist() if L.memory else [0.0] * H,
                thr=F.softplus(L.theta).detach().tolist())


RING, READER = ["A+", "A-", "B+", "B-"], ["beat"]


def dump_resonator(res):
    """a CapResonator -> its ring board (one input line) and its reader board (reads the ring)."""
    return dump_layer(res.ring, ["in"], RING), dump_layer(res.read, RING, READER)
