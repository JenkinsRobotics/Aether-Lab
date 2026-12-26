import { BioNeuron, Membrane } from "../kit/bio";
import data from "./bioSequenceRing.json";

/** The app's copy of labs/bio-perceptron/ep05_sequence_ring/sequence_ring.py: a ring of four stage neurons with eight
 *  gate neurons, steered by two controller neurons. The wiring (data.fast / inh / slow, all −1 / 0 / +1) is dumped
 *  from the episode's own build(); nothing is wired here. Tested step for step against the real ring. */
export const DT = data.dt, STAGES = data.names.split(""), N = data.fast.length, WIRES = data.fast[0].length;
/** Wire names, in the episode's order: START, the two controller neurons, then the 12 ring neurons. */
export const WIRE_NAMES = ["START", "FWD", "REV", ...STAGES, ...STAGES.map(s => `f${s}`), ...STAGES.map(s => `r${s}`)];
export const NEURONS = WIRE_NAMES.slice(3);
const START = new Set(data.start), REST = data.rest as [number, number];
const FF = Math.exp(-DT / data.tau_fast), FL = Math.exp(-DT / data.tau_slow);
/** Steps in one 5 ms slice of visits(). */
export const BIN = Math.trunc(5 / DT);

export class Ring {
  ctrl = new Membrane(new BioNeuron(), 2, DT, "exp2", REST);      // FWD, REV: their frequency is the command
  body = new Membrane(new BioNeuron(), N, DT, "exp2", REST);      // 4 stages, 4 forward gates, 4 reverse gates
  sf = new Float64Array(WIRES); sl = new Float64Array(WIRES);     // the fast and the slow arm of every wire
  I = new Float64Array(N); t = 0;
  private x = new Float64Array(WIRES); private drive = new Float64Array(2);
  get ms() { return this.t * DT; }
  /** Back to rest; the START pulses come again. */
  reset() { this.ctrl.reset(); this.body.reset(); this.sf.fill(0); this.sl.fill(0); this.I.fill(0); this.t = 0; }
  /** One step. fwd, rev: the currents into the two controller neurons. */
  step(fwd: number, rev: number) {
    const x = this.x, { sf, sl } = this;
    for (let i = 0; i < N; i++) x[3 + i] = this.body.up[i];        // what the ring fired on the step before
    this.drive[0] = fwd; this.drive[1] = rev;
    this.ctrl.step(this.drive);
    x[0] = START.has(this.t) ? 1 : 0; x[1] = this.ctrl.up[0]; x[2] = this.ctrl.up[1];
    for (let w = 0; w < WIRES; w++) {
      const f = sf[w] * FF, l = sl[w] * FL;
      sf[w] = f + data.k_fast * (1 - f) * x[w]; sl[w] = l + data.k_slow * (1 - l) * x[w];
    }
    for (let i = 0; i < N; i++) {
      let a = 0, b = 0, c = 0;
      const fast = data.fast[i], inh = data.inh[i], slow = data.slow[i];
      for (let w = 0; w < WIRES; w++) { if (fast[w]) a += fast[w] * sf[w]; if (inh[w]) b += inh[w] * sf[w]; if (slow[w]) c += slow[w] * sl[w]; }
      this.I[i] = data.u * a + data.u_inh * b + data.slow_scale[i] * c + data.bias[i];
    }
    this.body.step(this.I);
    this.t++;
  }
}

/** Which stage holds the burst, as the episode's visits() reads it: in every 5 ms slice the stage that fired most;
 *  a visit is each time that changes. */
export class Visits {
  seq: number[] = []; at: number[] = []; bins = 0; two = 0;
  private c = [0, 0, 0, 0]; private k = 0;
  /** One step of the ring's spikes (the first four are the stages). */
  push(up: ArrayLike<number>) {
    for (let i = 0; i < 4; i++) this.c[i] += up[i];
    if (++this.k < BIN) return;
    const c = this.c, sum = c[0] + c[1] + c[2] + c[3], top = c.indexOf(Math.max(...c));
    if (sum > 0 && this.seq[this.seq.length - 1] !== top) { this.seq.push(top); this.at.push(this.bins * 5); }
    if (c.filter(v => v > 0).length > 1) this.two++;
    this.bins++; this.k = 0; c.fill(0);
  }
  get order() { return this.seq.map(i => STAGES[i]).join(""); }
  /** Mean ms from one visit to the next, or null with fewer than two visits. */
  get msPerStep() { const k = this.at.length; return k < 2 ? null : (this.at[k - 1] - this.at[0]) / (k - 1); }
  /** Share of the slices in which two stages fired. */
  get twoAtOnce() { return this.bins ? this.two / this.bins : 0; }
}

const FORWARD = STAGES.join("").repeat(60), REVERSE = [...STAGES].reverse().join("").repeat(60);
/** Is this order of visits the ring going round one way (+1 forward, −1 reverse)? */
export const inOrder = (order: string, dir: number) => (dir > 0 ? FORWARD : REVERSE).includes(order);

/** The episode's Part B: FWD held at one current for `ms` from rest. */
export function dialRun(current: number, ms = 800) {
  const ring = new Ring(), v = new Visits();
  let fwd = 0;
  for (let t = 0; t < Math.trunc(ms / DT); t++) { ring.step(current, 0); fwd += ring.ctrl.up[0]; v.push(ring.body.up); }
  return { hz: fwd / ms * 1000, visits: v };
}

/** Steps in the right order that count as one played run in the lesson's challenge. */
export const NEED = 4;
/** One stretch of the lesson with the command unchanged (dir: +1 forward, −1 reverse, 0 hold). As in the episode's
 *  own check, the first two visits after a change are not judged: the step in progress finishes first. A run is
 *  played once NEED steps in a row are in the right order. (While the burst is handed over, two stages fire for a
 *  few ms and the 5 ms reading can flick back and forth; that breaks the row, and the count starts again.) */
export class Stretch {
  v = new Visits();
  played = false;
  /** Mean ms per step over the last row of NEED steps in order. */
  msPerStep: number | null = null;
  constructor(public dir: number, public dial: number) {}
  get tail() { return this.v.order.slice(2); }
  /** Are the latest visits (up to NEED steps) in order? */
  get ok() { return this.dir !== 0 && inOrder(this.tail.slice(-NEED - 1), this.dir); }
  push(up: ArrayLike<number>) {
    const before = this.v.seq.length;
    this.v.push(up);
    if (this.v.seq.length === before || this.tail.length <= NEED || !this.ok) return;
    const at = this.v.at.slice(-NEED - 1);
    this.played = true; this.msPerStep = (at[NEED] - at[0]) / NEED;
  }
}
/** The challenge's rule: runs played in order at two speeds forwards and two speeds backwards. keys: "dir:dial". */
export const playedBoth = (keys: string[]) => [1, -1].every(dir => new Set(keys.filter(k => k.startsWith(`${dir}:`))).size >= 2);
