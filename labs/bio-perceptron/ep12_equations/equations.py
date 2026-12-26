"""
SPIKING FREQUENCY DEMO 12 - A DIFFERENT GOVERNING EQUATION, AT BRAIN SPEED

Demos 1-11 use one membrane: the 2-variable Hodgkin-Huxley reduction from Izhikevich's book (bio_neuron.py). It is
fast: it cannot fire below ~66 Hz and runs at 100-300 Hz. Here the same digits test (demo 6, through demo 11's
harness) is run on other neuron equations that fire at brain rates:

    bio membrane             bio_neuron.py as it is (the reference)
    bio membrane, x 10 slow  the same equations with every time constant x 10
    cortical (Izhikevich)    v' = 0.04 v^2 + 5 v + 140 - u + I,  u' = a (b v - u);  at v = 30: v = c, u = u + d
                             "regular spiking" a 0.02, b 0.2, c -65, d 8: the standard cortex cell. u is a slow
                             brake that builds with every spike (adaptation). The spike reset is written in.
    cortical, fast spiking   the same with a 0.1, d 2: the cortex's fast interneuron, little adaptation
    leaky integrate-and-fire v' = (rest - v + I) / 20 ms; at threshold: one spike, back to rest (the project's JR-LIF
                             idea at a 20 ms membrane). No brake, no spike shape.

Each is trained from scratch on its own measured frequency-against-current curve, then run on real spikes.
Brain-speed rows use a 100 ms synapse, a white pixel = 20 Hz, and listening times x 10 (200 ms to 2 s).
Noise is a random current on every neuron, sized as a fraction of that neuron's own onset current.

    python3 "labs/bio-perceptron/ep12_equations/equations.py"      # CPU, ~2 min per equation
"""
import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "ep11_knobs"))
import knobs as K  # noqa: E402

PEAK = 30.0          # mV a written-in spike is drawn at for one step, so the usual "voltage crosses -20 mV" counts it


class Written:
    """shared by the two models whose spike is written in: run() as bio_neuron.BioNeuron.run."""
    def run(self, I, dt, method=None, V0=None, n0=None):
        V0, n0 = self.rest() if V0 is None else (V0, n0)
        V, n = torch.full_like(I[0], V0), torch.full_like(I[0], n0)
        Vs = torch.empty_like(I)
        for t in range(len(I)):
            V, n = self.step(V, n, I[t], dt)
            Vs[t] = V
        up = torch.zeros_like(Vs, dtype=torch.bool)
        up[1:] = (Vs[1:] >= K.TS.SPIKE_MV) & (Vs[:-1] < K.TS.SPIKE_MV)
        return Vs, up


class Cortical(Written):
    """Izhikevich's simple model (2003). State: v (mV), u (the brake)."""
    def __init__(self, a=0.02, b=0.2, c=-65.0, d=8.0):
        self.a, self.b, self.c, self.d = a, b, c, d
        self.p = dict(a=a, b=b, c=c, d=d)

    def step(self, V, u, I, dt, method=None):
        fired = V >= PEAK
        V, u = torch.where(fired, self.c, V), torch.where(fired, u + self.d, u)
        for _ in range(2):                                   # the model's usual two half steps for the voltage
            V = V + dt / 2 * (0.04 * V * V + 5 * V + 140 - u + I)
        return V.clamp(max=PEAK), u + dt * self.a * (self.b * V.clamp(max=PEAK) - u)

    def onset_current(self):                                 # the input at which the resting point disappears
        return (5 - self.b) ** 2 / 0.16 - 140, -(5 - self.b) / 0.08

    def rest(self, I=0.0):
        v = (-(5 - self.b) - max((5 - self.b) ** 2 - 0.16 * (140 + I), 0.0) ** 0.5) / 0.08
        return v, self.b * v


class LIF(Written):
    """leaky integrate-and-fire: rest -70 mV, threshold -50 mV, membrane 20 ms. The second state is unused."""
    p = dict(rest=-70.0, threshold=-50.0, tau_ms=20.0)

    def step(self, V, n, I, dt, method=None):
        V = torch.where(V >= PEAK, torch.full_like(V, -70.0), V)
        V = V + dt / 20.0 * (-70.0 - V + I)
        return torch.where(V >= -50.0, torch.full_like(V, PEAK), V), n

    def onset_current(self):
        return 20.0, -50.0

    def rest(self, I=0.0):
        return -70.0, 0.0


SLOW = dict(tau_s=100.0, max_hz=20.0, time=10.0)
EQUATIONS = {
    "bio membrane (as it is)": {},
    "bio membrane, x 10 slower": dict(cell=dict(C=10.0, tau_n=10.0), dt=1.0, **SLOW),
    "cortical, regular spiking": dict(model=Cortical(), dt=0.5, **SLOW),
    "cortical, fast spiking": dict(model=Cortical(a=0.1, d=2.0), dt=0.5, **SLOW),
    "leaky integrate-and-fire, 20 ms": dict(model=LIF(), dt=0.5, **SLOW),
    # quiet outputs: every output neuron's bias is kept under its onset current, so it is silent until input arrives
    "bio membrane, quiet outputs": dict(quiet=True),
    "cortical, regular spiking, quiet outputs": dict(model=Cortical(), dt=0.5, quiet=True, **SLOW),
    "cortical, fast spiking, quiet outputs": dict(model=Cortical(a=0.1, d=2.0), dt=0.5, quiet=True, **SLOW),
    "leaky integrate-and-fire, quiet outputs": dict(model=LIF(), dt=0.5, quiet=True, **SLOW),
}


if __name__ == "__main__":
    torch.set_num_threads(4)
    import digits_data as A
    (X, y), _, (Xt, yt) = A.mnist_splits()
    print("  listening times are 20 / 50 / 100 / 200 ms for the first row and 200 / 500 / 1,000 / 2,000 ms for the others")
    print(f"  {'equation':52s} trained  " + "  ".join(f"{ms:3d}ms" for ms in K.READ)
          + "   first spike          events@100   out Hz   | with noise 0.25 / 0.5 of onset: listen 100 / first spike")
    R, base_hz = {}, None
    for name in sys.argv[1:] or list(EQUATIONS):
        R[name] = K.score(name, EQUATIONS[name], ((X, y), (Xt, yt)), base_hz)
        base_hz = base_hz or R[name]["hz_at_current_50"]
    out = HERE / "results.json"
    old = json.loads(out.read_text()) if out.exists() else {}
    out.write_text(json.dumps({**old, **R}, indent=1))
    print("-> results.json")
