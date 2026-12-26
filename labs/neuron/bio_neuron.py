"""
JR-BIO (Mk0): THE UNIVERSAL NEURON'S BIOPHYSICAL BRANCH. The body is a real membrane instead of a threshold: the
2-variable reduction of Hodgkin-Huxley (persistent sodium + potassium, "I_Na,p + I_K", Izhikevich 2007, ch. 4):

    C dV/dt = I - g_L (V - E_L) - g_Na m_inf(V) (V - E_Na) - g_K n (V - E_K)     membrane voltage V (mV), time in ms
      dn/dt = (n_inf(V) - n) / tau_n                                           n = fraction of open potassium channels
    m_inf(V) = 1 / (1 + exp((V_m - V) / k_m))      sodium channels open instantly (m(t) ~ m_inf: fast variable removed)
    n_inf(V) = 1 / (1 + exp((V_n - V) / k_n))

Nothing about firing is written in: threshold, spike shape, refractory period, highest firing rate, and whether the
neuron rests / fires once / fires repeatedly all come out of these two equations (where the nullclines cross). A spike
is counted when V crosses SPIKE_MV upward. F(input now, past input) = the state (V, n) carries the past.

Knobs (the cell's real controls; defaults = Izhikevich's high-threshold set, the nullclines in the user's video):
    C 1                        membrane capacitance: how fast charge moves the voltage
    g_L 8, E_L -80             leak conductance and its resting pull
    g_Na 20, E_Na 60           sodium: the positive feedback that makes the upstroke
    V_m -20, k_m 15            sodium activation: half-open voltage, steepness
    g_K 10, E_K -90            potassium: the slower negative feedback that ends the spike
    V_n -25, k_n 5, tau_n 1    potassium activation: half-open voltage, steepness, opening speed (sets recovery)
Integrators: "euler" (reference, needs dt <= ~0.01 ms), "exp" (exponential Euler: the voltage relaxes exactly toward
its momentary target each step, stable at any dt) and "exp2" (the same with conductances taken at the half step:
2 evaluations per step, ~3x less error - the candidate for running in a network).

    python3 bio_neuron.py      # Mk0: rest / single spike / repetitive firing, f-I curve, refractoriness, integrator error
"""
import json
import math
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
OUT = HERE / "artifacts" / "bio_neuron_mk0"
SPIKE_MV = -20.0
DEFAULT = dict(C=1.0, g_L=8.0, E_L=-80.0, g_Na=20.0, E_Na=60.0, V_m=-20.0, k_m=15.0,
               g_K=10.0, E_K=-90.0, V_n=-25.0, k_n=5.0, tau_n=1.0)


class BioNeuron:
    def __init__(self, **knobs):
        self.p = {**DEFAULT, **knobs}

    def m_inf(self, V):
        return torch.sigmoid((V - self.p["V_m"]) / self.p["k_m"])

    def n_inf(self, V):
        return torch.sigmoid((V - self.p["V_n"]) / self.p["k_n"])

    def step(self, V, n, I, dt, method="exp"):
        p = self.p
        if dt == math.inf and method == "exp" and all(isinstance(p[k], float) and p[k] == 0 for k in ("g_Na", "g_K")):
            return p["E_L"] + I / p["g_L"], n                                 # passive membrane, infinite step: the exact
                                                                              # steady state (no gates to evaluate)
        m = self.m_inf(V)
        ni = self.n_inf(V)
        if method == "euler":
            dV = I - p["g_L"] * (V - p["E_L"]) - p["g_Na"] * m * (V - p["E_Na"]) - p["g_K"] * n * (V - p["E_K"])
            return V + dt * dV / p["C"], n + dt * (ni - n) / p["tau_n"]
        if method == "exp2":                       # exponential midpoint: conductances taken half a step ahead
            Vh, nh = self.step(V, n, I, dt / 2, "exp")
            m, n_mid = self.m_inf(Vh), nh
            ni = self.n_inf(Vh)
        else:
            n_mid = n
        g = p["g_L"] + p["g_Na"] * m + p["g_K"] * n_mid                             # total conductance now
        target = (I + p["g_L"] * p["E_L"] + p["g_Na"] * m * p["E_Na"] + p["g_K"] * n_mid * p["E_K"]) / g
        return target + (V - target) * torch.exp(-g * dt / p["C"]), ni + (n - ni) * self.n_fade(dt, V)

    def n_fade(self, dt, V):
        """the K gate's fade over dt, exp(-dt / tau_n): a constant for a fixed tau_n, so made once, not every sub-step."""
        tau = self.p["tau_n"]
        if torch.is_tensor(tau):                   # a learned tau_n: keep it in the graph
            return torch.exp(-dt / torch.as_tensor(tau, dtype=V.dtype))
        cache = self.__dict__.setdefault("_fades", {})
        key = (dt, tau, V.dtype, V.device)
        if key not in cache:
            cache[key] = torch.exp(-dt / torch.as_tensor(tau, dtype=V.dtype, device=V.device))
        return cache[key]

    def passive_step(self, V, I, decay):
        """a PASSIVE membrane (no Na, no K) over one tick, solved exactly: it relaxes toward E_L + I / g_L by the factor
        decay = exp(-g_L dt / C) - the membrane time constant C / g_L expressed per tick."""
        return decay * V + (1 - decay) * (self.p["E_L"] + I / self.p["g_L"])

    def rest(self, I=0.0):
        """the resting state for steady input I (lowest stable fixed point)."""
        fps = [f for f in self.fixed_points(I) if f["kind"] == "stable"]
        return fps[0]["V"], fps[0]["n"]

    def run(self, I, dt, method="exp", V0=None, n0=None):
        """I: (T, B) input current per step -> V (T, B), spike times as a bool (T, B)."""
        T, B = I.shape
        V0, n0 = (self.rest()) if V0 is None else (V0, n0)
        V, n = torch.full((B,), V0, dtype=I.dtype), torch.full((B,), n0, dtype=I.dtype)
        Vs = torch.empty(T, B, dtype=I.dtype)
        for t in range(T):
            V, n = self.step(V, n, I[t], dt, method)
            Vs[t] = V
        up = torch.zeros_like(Vs, dtype=torch.bool)
        up[1:] = (Vs[1:] >= SPIKE_MV) & (Vs[:-1] < SPIKE_MV)
        return Vs, up

    # ---- the geometry in the video: nullclines and fixed points ----
    def v_nullcline(self, V, I=0.0):
        p = self.p
        return (I - p["g_L"] * (V - p["E_L"]) - p["g_Na"] * self.m_inf(V) * (V - p["E_Na"])) / (p["g_K"] * (V - p["E_K"]))

    def steady_I(self, V):
        """input current that holds the cell still at voltage V (both derivatives 0)."""
        p = self.p
        return p["g_L"] * (V - p["E_L"]) + p["g_Na"] * self.m_inf(V) * (V - p["E_Na"]) + p["g_K"] * self.n_inf(V) * (V - p["E_K"])

    def fixed_points(self, I=0.0):
        p = self.p
        V = torch.linspace(-89.9, 40, 200001, dtype=torch.float64)
        f = I - self.steady_I(V)
        out = []
        for i in torch.nonzero(torch.sign(f[1:]) != torch.sign(f[:-1])).flatten().tolist():
            v = float(V[i])
            vt = torch.tensor(v, dtype=torch.float64)
            m, n = self.m_inf(vt), self.n_inf(vt)
            dm = m * (1 - m) / p["k_m"]
            dn = n * (1 - n) / p["k_n"]
            J = torch.tensor([[(-p["g_L"] - p["g_Na"] * (dm * (vt - p["E_Na"]) + m) - p["g_K"] * n) / p["C"], -p["g_K"] * (vt - p["E_K"]) / p["C"]],
                              [dn / p["tau_n"], -1 / p["tau_n"]]], dtype=torch.float64)
            ev = torch.linalg.eigvals(J)
            re = ev.real
            kind = "stable" if (re < 0).all() else "saddle" if (re[0] * re[1] < 0) else "unstable"
            out.append({"V": v, "n": float(n), "kind": kind, "eigenvalues": [complex(e).__repr__() for e in ev.tolist()]})
        return out

    def onset_current(self):
        """the input at which rest disappears (rest and saddle merge): steady_I's first local maximum."""
        V = torch.linspace(-80, -30, 50001, dtype=torch.float64)
        s = self.steady_I(V)
        i = int(torch.nonzero(s[1:] < s[:-1])[0])
        return float(s[i]), float(V[i])


def rate_hz(up, dt, settle_ms):
    k = int(settle_ms / dt)
    return up[k:].sum(0).double() / ((up.shape[0] - k) * dt / 1000)


def pulse(T, B, at, width, amp, dt, base=0.0):
    I = torch.full((T, B), base, dtype=torch.float64)
    a, w = int(at / dt), max(1, int(width / dt))
    I[a:a + w] += amp
    return I


def threshold_pulse(cell, dt, method, at, width=1.0, after_spike_at=None, total=60.0, lo=0.0, hi=400.0, iters=24):
    """smallest pulse amplitude (1 ms) that makes a spike after `at`; optional conditioning spike at after_spike_at.
    Batched over `at` (a list)."""
    B, T = len(at), int(total / dt)
    lo, hi = torch.full((B,), lo, dtype=torch.float64), torch.full((B,), hi, dtype=torch.float64)
    for _ in range(iters):
        mid = (lo + hi) / 2
        I = torch.zeros(T, B, dtype=torch.float64)
        if after_spike_at is not None:
            I[int(after_spike_at / dt):int((after_spike_at + 1) / dt)] += 150.0         # a sure spike first
        for b, t0 in enumerate(at):
            I[int(t0 / dt):int((t0 + width) / dt), b] += mid[b]
        _, up = cell.run(I, dt, method)
        fired = torch.stack([up[int(t0 / dt):, b].any() for b, t0 in enumerate(at)])
        hi, lo = torch.where(fired, mid, hi), torch.where(fired, lo, mid)
    return hi


STYLES = {   # knob presets: the same equations, nullclines moved -> different spiking styles (measured below, not assumed)
    "default: high-threshold K": {},
    "low-threshold K (V_n -45, E_L -78)": dict(V_n=-45.0, E_L=-78.0),
    "fast K (tau_n 0.152)": dict(tau_n=0.152),
    "slow K (tau_n 3)": dict(tau_n=3.0),
}


def style(cell, dt=0.01, top=40.0):
    """what kind of spiker this knob setting makes. Firing ONSET going up from rest vs firing STOPPING going down from
    a firing state: if they differ, rest and repetitive firing coexist (bistable) - otherwise only one stable behaviour
    exists at each input (monostable)."""
    Ig = torch.arange(0, top, 0.1, dtype=torch.float64)
    B, T, warm = len(Ig), int(400 / dt), int(100 / dt)
    _, up = cell.run(Ig.expand(T, -1).clone(), dt, "euler")
    r_up = rate_hz(up, dt, 200)
    I = Ig.expand(warm + T, -1).clone()
    I[:warm] = top                                                          # start every neuron firing hard
    _, dn = cell.run(I, dt, "euler")
    r_dn = rate_hz(dn[warm:], dt, 200)
    on, off = int(torch.nonzero(r_up > 0)[0]), int(torch.nonzero(r_dn > 0)[0])
    fp = cell.fixed_points(0.0)
    rest = [f for f in fp if f["kind"] == "stable"]
    rings = bool(rest) and "j" in rest[0]["eigenvalues"][0] and not rest[0]["eigenvalues"][0].endswith("+0j)")
    return {"fixed points at I = 0": [f"{f['kind']} {f['V']:.1f}" for f in fp], "rest rings (damped subthreshold oscillation)": rings,
            "firing starts (from rest)": float(Ig[on]), "rate at start Hz": float(r_up[on]),
            "firing stops (from firing)": float(Ig[off]), "bistable window": [float(Ig[off]), float(Ig[on])] if off < on else None,
            "class": "1 (starts at low rate: integrator)" if r_up[on] < 30 else "2 (starts at a high rate)"}


def main():
    torch.set_num_threads(1)
    cell = BioNeuron()
    R = {"model": "2-variable Hodgkin-Huxley reduction (I_Na,p + I_K, Izhikevich 2007)", "knobs": cell.p, "spike_mV": SPIKE_MV}
    t0 = time.time()

    # 1. geometry: fixed points at rest, and the input where firing starts
    R["fixed_points_I0"] = cell.fixed_points(0.0)
    I_on, V_on = cell.onset_current()
    R["onset_current"] = {"I": I_on, "V": V_on}
    Vr, nr = cell.rest()
    print(f"1 GEOMETRY  rest {Vr:.1f} mV (n {nr:.3f})   fixed points: " +
          ", ".join(f"{f['kind']} {f['V']:.1f} mV" for f in R["fixed_points_I0"]) + f"   repetitive firing from I = {I_on:.2f}")

    # 2. three behaviours from the same equations (reference integrator)
    dt = 0.005
    th = float(threshold_pulse(cell, dt, "euler", [10.0], total=40.0)[0])
    T = int(60 / dt)
    I = torch.stack([pulse(T, 1, 10, 1, 0.5 * th, dt)[:, 0], pulse(T, 1, 10, 1, 1.2 * th, dt)[:, 0],
                     torch.full((T,), I_on + 5.0, dtype=torch.float64)], 1)
    V3, up3 = cell.run(I, dt, "euler")
    R["behaviours"] = {"pulse threshold (1 ms)": th, "half-threshold pulse spikes": int(up3[:, 0].sum()),
                       "1.2x threshold pulse spikes": int(up3[:, 1].sum()), f"steady I = {I_on + 5:.1f} spikes in 60 ms": int(up3[:, 2].sum())}
    print(f"2 BEHAVIOURS  1 ms pulse threshold {th:.1f}:  half -> {int(up3[:, 0].sum())} spikes (rest)   1.2x -> "
          f"{int(up3[:, 1].sum())} spike (single)   steady I {I_on + 5:.1f} -> {int(up3[:, 2].sum())} spikes / 60 ms (repetitive)")
    assert up3[:, 0].sum() == 0 and up3[:, 1].sum() == 1 and up3[:, 2].sum() >= 3

    # 3. f-I curve: rate vs steady input; the natural ceiling; integrator error
    Igrid = torch.cat([torch.linspace(0, I_on, 6), I_on + torch.tensor([0.01, 0.04, 0.1, 0.2, 0.5, 1, 2]),
                       torch.linspace(I_on + 2.5, 200, 60)]).double()
    T = int(600 / dt)
    _, up = cell.run(Igrid.expand(T, -1).clone(), dt, "euler")
    ref = rate_hz(up, dt, 100)
    R["fI"] = {"I": Igrid.tolist(), "reference_hz": ref.tolist()}
    fired = ref > 0
    print(f"3 F-I CURVE (reference)  first firing at I = {float(Igrid[fired][0]):.2f}: {float(ref[fired][0]):.1f} Hz   "
          f"I {float(Igrid[fired][4]):.1f}: {float(ref[fired][4]):.0f} Hz   highest {float(ref.max()):.0f} Hz at I {float(Igrid[ref.argmax()]):.0f}"
          + (f"   stops (voltage stuck high) from I {float(Igrid[(Igrid > Igrid[ref.argmax()]) & (ref == 0)][0]):.0f}"
             if ((Igrid > Igrid[ref.argmax()]) & (ref == 0)).any() else ""))
    R["integrators"] = {}
    for meth in ("exp", "exp2"):
        for d in (0.05, 0.1, 0.25):
            T = int(600 / d)
            _, upd = cell.run(Igrid.expand(T, -1).clone(), d, meth)
            r = rate_hz(upd, d, 100)
            err = float(((r - ref).abs() / ref.clamp(min=1))[fired].median())
            R["integrators"][f"{meth} {d}"] = {"hz": r.tolist(), "median_rel_error": err, "steps_per_10ms_tick": int(10 / d)}
            print(f"     {meth:4s} dt {d:4.2f} ms ({int(10 / d):3d} steps per 10 ms tick): median rate error {100 * err:5.1f}%")
    assert R["integrators"]["exp2 0.05"]["median_rel_error"] < 0.05

    # 4. history: how hard it is to fire again, by time since the last spike (refractoriness from the equations)
    gaps = [2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 20.0]
    thr = threshold_pulse(cell, dt, "euler", [10.0 + g for g in gaps], after_spike_at=10.0, total=50.0)
    R["refractory"] = {"ms_after_spike": gaps, "pulse_threshold": thr.tolist(), "at_rest": th}
    print("4 PAST INPUT  pulse needed to fire again, by ms since last spike: " +
          "  ".join(f"{g:.0f} ms {float(v):.1f}" for g, v in zip(gaps, thr)) + f"   (at rest {th:.1f})")

    # 5. moving the nullclines: spiking styles from the knobs
    R["styles"] = {}
    for name, kn in STYLES.items():
        st = R["styles"][name] = style(BioNeuron(**kn))
        print(f"5 STYLE  {name:36s} {', '.join(st['fixed points at I = 0'])} | fires from I {st['firing starts (from rest)']:.1f} at "
              f"{st['rate at start Hz']:.0f} Hz, stops below {st['firing stops (from firing)']:.1f} | "
              + (f"BISTABLE {st['bistable window'][0]:.1f}-{st['bistable window'][1]:.1f}" if st["bistable window"] else "monostable")
              + (" | rest rings" if st["rest rings (damped subthreshold oscillation)"] else ""), flush=True)

    # 6. the knobs can be learned: the learning signal reaches every one of them through the membrane equations
    kn = {k: torch.tensor(v, dtype=torch.float64, requires_grad=True) for k, v in DEFAULT.items()}
    c = BioNeuron(**kn)
    Vs, _ = c.run(torch.full((int(30 / 0.05), 1), 10.0, dtype=torch.float64), 0.05, "exp2", *cell.rest())
    Vs.mean().backward()
    R["knob_gradients"] = {k: float(v.grad) for k, v in kn.items()}
    print("6 LEARNABLE  d(mean voltage)/d(knob): " + "  ".join(f"{k} {float(v.grad):+.2g}" for k, v in kn.items()))
    assert all(math.isfinite(float(v.grad)) for v in kn.values())

    OUT.parent.mkdir(exist_ok=True)
    OUT.with_suffix(".json").write_text(json.dumps(R, indent=1, default=str))
    figure(cell, R, V3, I_on, dt)
    print(f"({(time.time() - t0) / 60:.1f} min)  -> {OUT.with_suffix('.png').name}")


def figure(cell, R, V3, I_on, dt):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    V = torch.linspace(-85, 20, 1000, dtype=torch.float64)
    a = ax[0, 0]
    a.plot(V, cell.v_nullcline(V), color="crimson", label="V-nullcline (dV/dt = 0), I = 0")
    a.plot(V, cell.v_nullcline(V, I_on + 5), color="crimson", ls="--", alpha=.6, label=f"V-nullcline, I = {I_on + 5:.1f}")
    a.plot(V, cell.n_inf(V), color="mediumseagreen", label="n-nullcline (dn/dt = 0)")
    for f in R["fixed_points_I0"]:
        a.plot(f["V"], f["n"], "o" if f["kind"] == "stable" else "x" if f["kind"] == "saddle" else "s", ms=9,
               mfc="white" if f["kind"] == "stable" else "none", mec="k", label=f"{f['kind']} point")
    a.set(xlim=(-85, 20), ylim=(-0.05, 1.05), xlabel="voltage V (mV)", ylabel="fraction of open K channels n",
          title="Phase plane (rest / threshold / spike come from where these cross)")
    a.legend(fontsize=8, loc="upper left")
    a = ax[0, 1]
    t = torch.arange(V3.shape[0]) * dt
    for i, (lab, c) in enumerate((("half-threshold pulse: rest", "steelblue"), ("1.2x threshold pulse: single spike", "orchid"),
                                  (f"steady input {I_on + 5:.1f}: repetitive firing", "tomato"))):
        a.plot(t, V3[:, i] + 110 * (2 - i), color=c, label=lab)
    a.set(xlabel="time (ms)", ylabel="V (mV, traces offset)", title="Three behaviours, one set of equations", yticks=[])
    a.legend(fontsize=8, loc="upper right")
    a = ax[1, 0]
    fI = R["fI"]
    a.plot(fI["I"], fI["reference_hz"], "k-", lw=2, label="reference (Euler, dt 0.005 ms)")
    for d, c in (("exp2 0.05", "tab:blue"), ("exp2 0.1", "tab:orange"), ("exp 0.1", "tab:red")):
        a.plot(fI["I"], R["integrators"][d]["hz"], ".", color=c, label=f"{d.replace('exp2', 'exp. midpoint').replace('exp ', 'exp. Euler ')} ms")
    a.axvline(I_on, color="grey", ls=":", label=f"firing starts, I = {I_on:.2f}")
    a.set(xlabel="steady input current I", ylabel="firing rate (Hz)", title="Output frequency vs input (f-I curve)")
    a.legend(fontsize=8)
    a = ax[1, 1]
    r = R["refractory"]
    a.plot(r["ms_after_spike"], r["pulse_threshold"], "o-", color="purple", label="after a spike")
    a.axhline(r["at_rest"], color="grey", ls="--", label="at rest")
    a.set(xlabel="ms since the last spike", ylabel="1 ms pulse needed to fire", title="Past input changes the threshold (refractoriness)")
    a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT.with_suffix(".png"), dpi=110)


if __name__ == "__main__":
    main()
