/** The app's copy of the spiking ("bio") neuron: labs/neuron/bio_neuron.py and the synapse / spike-train helpers of
 *  labs/bio-perceptron/ep01_spiking_perceptron/spiking_perceptron.py. Tested step for step against recordings of the
 *  real Python membrane (labs/bio-perceptron/export_bio.py -> bio.rec.json -> bio.test.ts): spikes exact, volts 1e-6.
 *
 *  The membrane (time in ms, voltage in mV):
 *      C dV/dt = I - g_L (V - E_L) - g_Na m_inf(V) (V - E_Na) - g_K n (V - E_K)
 *        dn/dt = (n_inf(V) - n) / tau_n               n = the fraction of open potassium channels
 *  A spike is the voltage crossing SPIKE_MV upward. Nothing else about firing is written in.
 *
 *  How to build a lesson on it:
 *      const cell = new BioNeuron(RESONATOR);                    // a knob setting; {} = the default cell
 *      const body = new Membrane(cell, 8, 0.05, "exp2", 10);     // 8 neurons, 0.05 ms steps, resting at input 10
 *      body.step(currents);  body.V[i];  body.up[i];             // one step; voltage; 1 where neuron i just spiked
 *      const unit = new SpikingNeuron({ w: [1, 1, -1] });        // episode 1's perceptron: trains -> synapse -> body
 *      const trains = [0, 1, 2].map(i => new Train(startOf(i)));
 *      unit.step(trains.map((t, i) => t.tick(hz[i], unit.dt)));  // true when the neuron spikes
 *  Run a fixed number of steps per animation frame (20 steps of 0.05 ms = 1 ms of neuron time is a good pace) and keep
 *  the traces in typed arrays (SpikeScope.tsx has Trace and the voltage / spike strip).
 *
 *  Not ported: the "euler"-only analysis helpers (f-I curve, style(), threshold_pulse), learned (tensor) knobs, the
 *  infinite-step passive membrane, and random noise (the app cannot replay torch's random numbers). */

export const SPIKE_MV = -20;
export type Knobs = { C: number; g_L: number; E_L: number; g_Na: number; E_Na: number; V_m: number; k_m: number;
  g_K: number; E_K: number; V_n: number; k_n: number; tau_n: number };
export const DEFAULT: Knobs = { C: 1, g_L: 8, E_L: -80, g_Na: 20, E_Na: 60, V_m: -20, k_m: 15, g_K: 10, E_K: -90, V_n: -25, k_n: 5, tau_n: 1 };
/** The resonator setting (episodes 2 and 4): a quiet rest that rings. */
export const RESONATOR: Partial<Knobs> = { V_n: -45, E_L: -78 };
/** The two-state setting (episode 7): fast potassium, rest and firing both stable. Needs dt 0.005. */
export const TWO_STATE: Partial<Knobs> = { tau_n: 0.152 };
export type Method = "euler" | "exp" | "exp2";
export type FixedPoint = { V: number; n: number; kind: "stable" | "saddle" | "unstable" };

const sigmoid = (x: number) => 1 / (1 + Math.exp(-x));
/** torch.linspace's values (it counts up from the start in the first half and down from the end in the second). */
const linspace = (a: number, b: number, count: number, i: number) => {
  const step = (b - a) / (count - 1);
  return i < count / 2 ? a + step * i : b - step * (count - 1 - i);
};

/** One knob setting of the membrane: its equations, one integration step, and where it rests. */
export class BioNeuron {
  p: Knobs;
  private fades = new Map<number, number>();
  constructor(knobs: Partial<Knobs> = {}) { this.p = { ...DEFAULT, ...knobs }; }
  /** Fraction of sodium channels open at voltage V (they open at once). */
  mInf(V: number) { return sigmoid((V - this.p.V_m) / this.p.k_m); }
  /** Fraction of potassium channels that would be open if V were held. */
  nInf(V: number) { return sigmoid((V - this.p.V_n) / this.p.k_n); }
  /** How much of the potassium gate's distance to its target is left after dt: exp(-dt / tau_n). */
  nFade(dt: number) {
    let f = this.fades.get(dt);
    if (f === undefined) this.fades.set(dt, f = Math.exp(-dt / this.p.tau_n));
    return f;
  }
  /** One step of dt ms from (V, n) with input current I -> [V, n]. "exp" relaxes the voltage toward its momentary
   *  target, "exp2" does the same with the channels taken half a step ahead, "euler" is the plain reference. */
  step(V: number, n: number, I: number, dt: number, method: Method = "exp"): [number, number] {
    const p = this.p;
    let m = this.mInf(V), ni = this.nInf(V), nMid = n;
    if (method === "euler") {
      const dV = I - p.g_L * (V - p.E_L) - p.g_Na * m * (V - p.E_Na) - p.g_K * n * (V - p.E_K);
      return [V + dt * dV / p.C, n + dt * (ni - n) / p.tau_n];
    }
    if (method === "exp2") {
      const [Vh, nh] = this.step(V, n, I, dt / 2, "exp");
      m = this.mInf(Vh); nMid = nh; ni = this.nInf(Vh);
    }
    const g = p.g_L + p.g_Na * m + p.g_K * nMid;
    const target = (I + p.g_L * p.E_L + p.g_Na * m * p.E_Na + p.g_K * nMid * p.E_K) / g;
    return [target + (V - target) * Math.exp(-g * dt / p.C), ni + (n - ni) * this.nFade(dt)];
  }
  /** The input current that holds the cell still at voltage V. */
  steadyI(V: number) {
    const p = this.p;
    return p.g_L * (V - p.E_L) + p.g_Na * this.mInf(V) * (V - p.E_Na) + p.g_K * this.nInf(V) * (V - p.E_K);
  }
  /** Where the cell can sit still under a steady input I, lowest voltage first, and whether each point holds. */
  fixedPoints(I = 0): FixedPoint[] {
    const p = this.p, count = 200001, out: FixedPoint[] = [];
    let last = Math.sign(I - this.steadyI(linspace(-89.9, 40, count, 0)));
    for (let i = 1; i < count; i++) {
      const sign = Math.sign(I - this.steadyI(linspace(-89.9, 40, count, i)));
      if (sign !== last) {
        const V = linspace(-89.9, 40, count, i - 1), m = this.mInf(V), n = this.nInf(V);
        const dm = m * (1 - m) / p.k_m, dn = n * (1 - n) / p.k_n;
        const a = (-p.g_L - p.g_Na * (dm * (V - p.E_Na) + m) - p.g_K * n) / p.C, b = -p.g_K * (V - p.E_K) / p.C;
        const tr = a - 1 / p.tau_n, det = -a / p.tau_n - b * dn / p.tau_n, disc = tr * tr - 4 * det;
        const kind = disc < 0 ? (tr < 0 ? "stable" : "unstable") : det < 0 ? "saddle" : tr < 0 ? "stable" : "unstable";
        out.push({ V, n, kind });
      }
      last = sign;
    }
    return out;
  }
  /** The resting state [V, n] for a steady input I: the lowest point that holds. */
  rest(I = 0): [number, number] {
    const f = this.fixedPoints(I).find(f => f.kind === "stable");
    if (!f) throw new Error(`no resting state at input ${I}`);
    return [f.V, f.n];
  }
  /** [I, V] where rest disappears and firing starts (steadyI's first peak between -80 and -30 mV), or null if none. */
  onsetCurrent(): [number, number] | null {
    let prev = this.steadyI(linspace(-80, -30, 50001, 0));
    for (let i = 1; i < 50001; i++) {
      const s = this.steadyI(linspace(-80, -30, 50001, i));
      if (s < prev) return [prev, linspace(-80, -30, 50001, i - 1)];
      prev = s;
    }
    return null;
  }
}

/** `count` neurons of one knob setting, stepped together. `start` is the steady input they rest at, or a [V, n]. */
export class Membrane {
  V: Float64Array; n: Float64Array; up: Uint8Array;
  private V0: number; private n0: number;
  constructor(public cell: BioNeuron, public count = 1, public dt = 0.05, public method: Method = "exp2", start: number | [number, number] = 0) {
    [this.V0, this.n0] = typeof start === "number" ? cell.rest(start) : start;
    this.V = new Float64Array(count); this.n = new Float64Array(count); this.up = new Uint8Array(count);
    this.reset();
  }
  /** Put every neuron back at rest. */
  reset() { this.V.fill(this.V0); this.n.fill(this.n0); this.up.fill(0); }
  /** One step. I: one current per neuron, or one number for all. Sets up[i] = 1 where neuron i just spiked (its
   *  voltage crossed SPIKE_MV upward) and returns how many did. */
  step(I: ArrayLike<number> | number): number {
    let spikes = 0;
    for (let i = 0; i < this.count; i++) {
      const before = this.V[i], [V, n] = this.cell.step(before, this.n[i], typeof I === "number" ? I : I[i], this.dt, this.method);
      this.V[i] = V; this.n[i] = n;
      spikes += this.up[i] = V >= SPIKE_MV && before < SPIKE_MV ? 1 : 0;
    }
    return spikes;
  }
}

/** Where in its cycle input number i starts by default (0-1), so equal frequencies do not fire in step. */
export const startOf = (i: number) => i * 0.37 % 1;

/** A regular spike train whose frequency can change while it runs (spiking_perceptron.py's trains()). */
export class Train {
  private sum = 0;
  constructor(public start = 0) {}
  reset() { this.sum = 0; }
  /** One step of dt ms at `hz`: 1 if the train spikes on this step, else 0. */
  tick(hz: number, dt: number): number {
    const add = hz * dt / 1000;
    this.sum += add;
    const cycles = this.sum + this.start;
    return Math.floor(cycles) > Math.floor(cycles - add) ? 1 : 0;
  }
}

/** A synapse's level. Each step it fades (time constant tau ms), then the arriving spikes are added. With `fill`
 *  set, a spike instead moves it that fraction of the way to full (1), so a "1" has one size at any frequency
 *  (episodes 3, 5 and 9). */
export class Synapse {
  s = 0; fade: number;
  constructor(dt: number, tau: number, public fill?: number) { this.fade = Math.exp(-dt / tau); }
  reset() { this.s = 0; }
  step(x: number): number {
    const s = this.s * this.fade;
    return (this.s = this.fill === undefined ? s + x : s + this.fill * (1 - s) * x);
  }
}

/** Episode 1's spiking perceptron: every input spike adds a pulse of current q through its -1 / 0 / +1 weight, the
 *  pulses fade over tauS ms, and the membrane does the rest. w, bias and q may be changed while it runs. */
export class SpikingNeuron {
  w: number[]; bias: number; q: number; dt: number; I = 0;
  syn: Synapse; body: Membrane;
  constructor({ w, bias = 0, cell = new BioNeuron(), q = 5, tauS = 10, restAt = 0, dt = 0.05, start }: {
    w: number[]; bias?: number; cell?: BioNeuron; q?: number; tauS?: number; restAt?: number; dt?: number; start?: [number, number];
  }) {
    this.w = w; this.bias = bias; this.q = q; this.dt = dt;
    this.syn = new Synapse(dt, tauS); this.body = new Membrane(cell, 1, dt, "exp2", start ?? restAt);
  }
  get V() { return this.body.V[0]; }
  reset() { this.syn.reset(); this.body.reset(); this.I = 0; }
  /** One step. spikes: 0 or 1 per input. Returns true when the neuron spikes. */
  step(spikes: ArrayLike<number>): boolean {
    let drive = 0;
    for (let i = 0; i < this.w.length; i++) drive += spikes[i] * this.w[i];
    this.I = this.q * this.syn.step(drive) + this.bias;
    return this.body.step(this.I) > 0;
  }
}

/** Live frequency of a spike train: mark() each spike, then hz() over the last `window` ms, or gapHz() = 1 / the
 *  last gap between two spikes. */
export class Rate {
  times: number[] = [];
  reset() { this.times = []; }
  mark(ms: number) { this.times.push(ms); if (this.times.length > 4096) this.times.splice(0, 2048); }
  /** Spikes in (from, to], counted from the newest back. */
  count(from: number, to: number) {
    let k = 0;
    for (let i = this.times.length - 1; i >= 0 && this.times[i] > from; i--) if (this.times[i] <= to) k++;
    return k;
  }
  hz(now: number, window = 200) { return this.count(now - window, now) / window * 1000; }
  gapHz() { const t = this.times, k = t.length; return k < 2 ? 0 : 1000 / (t[k - 1] - t[k - 2]); }
}

/** How brightly to draw a neuron `since` ms after its last spike (1 fading to 0 over a few ms). */
export const glow = (since: number, ms = 4) => since < 0 ? 0 : Math.exp(-since / ms);

// ---- replaying recordings of the real membrane (labs/bio-perceptron/export_bio.py) ----
export type CurrentRec = { knobs: Knobs; dt: number; method: string; V0: number; n0: number; steps: number;
  I: number[][]; every: number; V: number[]; n: number[]; up: number[] };
export type PerceptronRec = Omit<CurrentRec, "I"> & { I: number[]; parts: (number | number[])[][]; start: number[];
  w: number[]; bias: number; q: number; tau_s: number; x_up: number[][] };
/** What a replay found: the largest gap in any recorded voltage, gate or current, and how many spikes differ. */
export type Replayed = { volts: number; spikes: number };

const compare = (rec: Omit<CurrentRec, "I">, run: (t: number) => { V: number; n: number; up: boolean; I?: number }, I?: number[]): Replayed => {
  const want = new Set(rec.up);
  let volts = 0, spikes = 0;
  for (let t = 0; t < rec.steps; t++) {
    const got = run(t);
    if (got.up !== want.has(t)) spikes++;
    if ((t + 1) % rec.every === 0) {
      const k = (t + 1) / rec.every - 1;
      volts = Math.max(volts, Math.abs(got.V - rec.V[k]), Math.abs(got.n - rec.n[k]), I ? Math.abs(got.I! - I[k]) : 0);
    }
  }
  return { volts, spikes };
};

/** Replay record_current(): the recorded input currents through this copy of the membrane. */
export function replayCurrent(rec: CurrentRec): Replayed {
  const body = new Membrane(new BioNeuron(rec.knobs), 1, rec.dt, rec.method as Method, [rec.V0, rec.n0]);
  const I = rec.I.flatMap(([v, k]) => Array<number>(k).fill(v));
  return compare(rec, t => { const up = body.step(I[t]) > 0; return { V: body.V[0], n: body.n[0], up }; });
}

/** Replay record_perceptron(): this copy's trains, synapse and membrane against the real ones. Input spikes count too. */
export function replayPerceptron(rec: PerceptronRec): Replayed {
  const unit = new SpikingNeuron({ w: rec.w, bias: rec.bias, cell: new BioNeuron(rec.knobs), q: rec.q, tauS: rec.tau_s, dt: rec.dt, start: [rec.V0, rec.n0] });
  const trains = rec.start.map(s => new Train(s)), hz: number[][] = [], x = new Float64Array(rec.w.length);
  for (const [steps, f] of rec.parts) for (let t = 0; t < (steps as number); t++) hz.push(f as number[]);
  const want = rec.x_up.map(u => new Set(u));
  let wrong = 0;
  const r = compare(rec, t => {
    trains.forEach((tr, i) => { x[i] = tr.tick(hz[t][i], rec.dt); if (!!x[i] !== want[i].has(t)) wrong++; });
    const up = unit.step(x);
    return { V: unit.V, n: unit.body.n[0], up, I: unit.I };
  }, rec.I);
  return { volts: r.volts, spikes: r.spikes + wrong };
}
