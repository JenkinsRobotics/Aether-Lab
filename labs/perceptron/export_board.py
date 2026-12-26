"""Hand a wired Board to the Aether Lab app. dump() writes the board exactly as the real Universal neuron holds it
(its -1 / 0 / +1 weights times their scale, thresholds, leaks), and record() plays inputs through the REAL neuron so
the app's copy can be tested against it tick for tick (src/kit/board.ts, and each lesson's *.test.ts)."""
import torch
import torch.nn.functional as F


def dump(board):
    L = board.layer
    return dict(inputs=board.inputs, names=board.names, out=L.out, reset="empty" if L.empty else "subtract",
                win=L.win.weight.detach()[:, :len(board.inputs)].tolist(), wrec=L.wrec.weight.detach().tolist(),
                bias=L.win.bias.detach().tolist(), leak=board.leak.tolist(), thr=F.softplus(L.theta).detach().tolist())


def record(board, steps):
    """steps: a list of {input name: value}, one per tick, no noise -> every neuron's output and charge per tick."""
    board.start(1)
    z, v = [], []
    for x in steps:
        out = board.tick(x)
        z.append([float(out[n][0]) for n in board.names])
        v.append(board.st[2][0].tolist())
    return dict(x=[[float(s.get(k, 0.0)) for k in board.inputs] for s in steps], z=z, v=v)
