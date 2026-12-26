"""
SPIKING FREQUENCY DEMO 11 - SLOWER, OR A DIFFERENT SHAPE? TUNING THE NEURON ON THE DIGITS TEST

Demos 1-9 run at 100-300 Hz; most brain neurons fire below 20 Hz. Does slowing down help? And which knobs do?
The test is demo 6's: digits, 784 -> 64 -> 10, weights -1 / 0 / +1, trained as frequencies, then run on real spikes.
Each setting is trained from scratch on its own membrane curve and scored on the same 500 test digits.

    slower          every time constant x 10 (C, tau_n, synapse) and every frequency / 10. The equations say this
                    is the same network stretched in time; the row is here to check that, not to hope for a gain.
    synapse         how long one spike's current lasts. Longer = smoother current, slower to react.
    input range     the frequency of a white pixel.
    potassium       tau_n, how fast the potassium gate opens: it sets how the frequency rises with current.

Columns: accuracy as trained (frequencies only), on real spikes after 20 / 50 / 100 / 200 ms of listening (x 10 for
the slower row), with the first output spike as the answer, and the output neurons' mean frequency.

    python3 "labs/bio-perceptron/ep11_knobs/knobs.py"      # CPU, ~1.5 min per setting
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ep06_training"))
import train_spiking as TS  # noqa: E402
from bio_neuron import BioNeuron  # noqa: E402

BASE = dict(cell={}, tau_s=10.0, max_hz=200.0, dt=0.1, time=1.0)
SETTINGS = {
    "demo 6 as it is": {},
    "slower x 10 (C 10, tau_n 10, synapse 100 ms, 20 Hz)": dict(cell=dict(C=10.0, tau_n=10.0), tau_s=100.0, max_hz=20.0, dt=1.0, time=10.0),
    "synapse 20 ms": dict(tau_s=20.0),
    "synapse 40 ms": dict(tau_s=40.0),
    "synapse 5 ms": dict(tau_s=5.0),
    "input range 100 Hz": dict(max_hz=100.0),
    "input range 400 Hz": dict(max_hz=400.0),
    "potassium tau_n 2 ms": dict(cell=dict(tau_n=2.0)),
    "potassium tau_n 4 ms": dict(cell=dict(tau_n=4.0)),
    "potassium tau_n 0.5 ms": dict(cell=dict(tau_n=0.5)),
    "synapse 80 ms": dict(tau_s=80.0),
    "synapse 40 ms + tau_n 0.5 ms": dict(tau_s=40.0, cell=dict(tau_n=0.5)),
    "synapse 40 ms + input range 400 Hz": dict(tau_s=40.0, max_hz=400.0),
    "synapse 40 ms + tau_n 0.5 ms + input range 400 Hz": dict(tau_s=40.0, max_hz=400.0, cell=dict(tau_n=0.5)),
}
READ = (20, 50, 100, 200)
NOISE = (0.25, 0.5)


class Noisy:
    """a neuron with a random extra current on every step: standard deviation s when averaged over `time` ms."""
    def __init__(self, cell, s, time=1.0):
        self.cell, self.s, self.time = cell, s, time

    def step(self, V, n, I, dt, method="exp"):
        return self.cell.step(V, n, I + self.s * (self.time / dt) ** 0.5 * torch.randn_like(V), dt, method)

    def __getattr__(self, name):
        return getattr(self.cell, name)


def score(name, kw, data, base_hz, n_test=500, seed=0):
    (X, y), (Xt, yt) = data
    k = {**BASE, **kw}
    cell = TS.CELL = k.get("model") or BioNeuron(**k["cell"])
    TS.ONSET, TS.DT, TS.TAU_S, TS.MAX_HZ, TS.TIME = TS.CELL.onset_current()[0], k["dt"], k["tau_s"], k["max_hz"], k["time"]
    TS.LISTEN = tuple(ms * k["time"] for ms in (10, 20, 30, 50, 75, 100, 150, 200))
    curve = TS.measure_curve()
    hz50 = float(curve[1][int((50 + 20) / 0.5)])                                # this membrane's frequency at current 50
    torch.manual_seed(seed)
    net = TS.train(TS.Net(True, curve, gain=hz50 / (base_hz or hz50)), X, y, quiet=k.get("quiet", False))
    with torch.no_grad():
        R = {"onset_current": TS.ONSET, "hz_at_current_50": hz50, "as_trained": float((net(Xt).argmax(1) == yt).float().mean())}
        counts, first_ms, who, events = TS.run_spikes(net, Xt[:n_test], ms=TS.LISTEN[-1])
    ys = yt[:n_test]
    for ms in READ:
        i = TS.LISTEN.index(ms * k["time"])
        c = counts[i]
        R[f"listen_{ms}"] = float(((c.argmax(1) == ys) & ((c == c.max(1).values[:, None]).sum(1) == 1)).double().mean())
    R["events_at_100"] = float(events[TS.LISTEN.index(100 * k["time"])].mean())
    got = who >= 0
    R["first_spike"] = float(((who == ys) & got).double().mean())
    R["first_spike_ms"] = float(first_ms[got].median()) if got.any() else None
    R["output_hz"] = float(counts[-1].mean() / TS.LISTEN[-1] * 1000)
    R["noise"] = {}
    for frac in NOISE:                                       # membrane noise, as a fraction of this neuron's onset current
        TS.CELL = Noisy(cell, frac * TS.ONSET, k["time"])
        torch.manual_seed(0)
        with torch.no_grad():
            c, _, w, _ = TS.run_spikes(net, Xt[:n_test], ms=TS.LISTEN[-1])
        c = c[TS.LISTEN.index(100 * k["time"])]
        R["noise"][frac] = {"listen_100": float(((c.argmax(1) == ys) & ((c == c.max(1).values[:, None]).sum(1) == 1)).double().mean()),
                            "first_spike": float((w == ys).double().mean())}
    print(f"  {name:52s} {100 * R['as_trained']:6.2f}  " + "  ".join(f"{100 * R[f'listen_{ms}']:5.1f}" for ms in READ)
          + f"   {100 * R['first_spike']:5.1f} @ {R['first_spike_ms'] or float('nan'):6.1f} ms   {R['events_at_100']:9,.0f}   {R['output_hz']:6.1f}   | "
          + "   ".join(f"{100 * v['listen_100']:5.1f} / {100 * v['first_spike']:5.1f}" for v in R["noise"].values()), flush=True)
    return R


if __name__ == "__main__":
    torch.set_num_threads(4)
    import digits_data as A
    (X, y), _, (Xt, yt) = A.mnist_splits()
    print(f"  {'setting':52s} trained  " + "  ".join(f"{ms:3d}ms" for ms in READ) + "   first spike          events@100   out Hz   | with noise 0.25 / 0.5 of onset: listen 100 / first spike")
    R, base_hz = {}, None
    names = sys.argv[1:] or list(SETTINGS)
    torch.manual_seed(0)
    static = TS.train(TS.Net(False, TS.measure_curve()), X, y)                  # the BitNet-style twin, on the same 500 digits
    with torch.no_grad():
        b500, b10k = float((static(Xt[:500]).argmax(1) == yt[:500]).float().mean()), float((static(Xt).argmax(1) == yt).float().mean())
    print(f"  {'BitNet-style (static relu)':52s} {100 * b10k:6.2f}  on all 10,000;  {100 * b500:.1f} on the same 500 digits", flush=True)
    for name in names:
        R[name] = score(name, SETTINGS[name], ((X, y), (Xt, yt)), base_hz)
        base_hz = base_hz or R[name]["hz_at_current_50"]
    out = HERE / "results.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **R, "BitNet-style (static relu)": {"test_10000": b10k, "same_500": b500}}, indent=1))
    print("-> results.json")
