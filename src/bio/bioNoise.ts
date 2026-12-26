import { SpikingNeuron, Train, startOf } from "../kit/bio";
import data from "./bioNoise.json";

/** Episode 10's two kinds of noise for the app's spiking neurons (labs/bio-perceptron/ep10_noise/noise.py):
 *
 *      membrane noise    a random extra current on a neuron at every step. Level s = its size averaged over 1 ms, in
 *                        input-current units: the extra current of one step is  s * sqrt(1 / dt) * (a normal sample).
 *      irregular input   an input at f Hz spikes on a step when a uniform sample is under f * dt / 1000 (Poisson),
 *                        instead of at even spacing.
 *
 *  The random numbers come from a `Draws`. `Random` is a seeded generator for the live pages (same seed, same run).
 *  `Recorded` plays back the samples the REAL Python run drew, which is how bioNoise.test.ts, bioLoopMemory.test.ts and
 *  equations.test.ts check a noisy run step for step: the app cannot reproduce torch's generator, so the export scripts
 *  keep the samples (labs/bio-perceptron/export_noise.py). */
export interface Draws { normal(): number; uniform(): number }

/** A seeded generator (mulberry32; normal samples by Box-Muller). */
export class Random implements Draws {
  private a: number; private spare: number | null = null;
  constructor(public seed = 1) { this.a = seed >>> 0; }
  reset() { this.a = this.seed >>> 0; this.spare = null; }
  uniform(): number {
    let t = this.a = this.a + 0x6D2B79F5 | 0;
    t = Math.imul(t ^ t >>> 15, t | 1);
    t ^= t + Math.imul(t ^ t >>> 7, t | 61);
    return ((t ^ t >>> 14) >>> 0) / 4294967296;
  }
  normal(): number {
    if (this.spare !== null) { const v = this.spare; this.spare = null; return v; }
    const r = Math.sqrt(-2 * Math.log(1 - this.uniform())), a = 2 * Math.PI * this.uniform();
    this.spare = r * Math.sin(a);
    return r * Math.cos(a);
  }
}

/** The samples a recorded Python run drew, played back in order. */
export class Recorded implements Draws {
  private i = 0; private j = 0;
  constructor(private z: number[], private u: number[] = []) {}
  normal() { if (this.i >= this.z.length) throw new Error("no more recorded normal samples"); return this.z[this.i++]; }
  uniform() { if (this.j >= this.u.length) throw new Error("no more recorded uniform samples"); return this.u[this.j++]; }
}

/** How much one normal sample is multiplied by to give one step's extra current. `time` is 1, or 10 for the neurons
 *  of episodes 11 and 12 that run 10 times slower (their noise is averaged over 10 ms). */
export const noiseAmp = (s: number, dt: number, time = 1) => s * Math.sqrt(time / dt);
/** Irregular input: does an input at `hz` spike on this step, given a uniform sample? */
export const irregular = (u: number, hz: number, dt: number) => u < hz * dt / 1000 ? 1 : 0;

/** One step of a kit SpikingNeuron with `extra` current added at the membrane (unit.I stays the current without it). */
export function stepNoisy(unit: SpikingNeuron, spikes: ArrayLike<number>, extra: number): boolean {
  let drive = 0;
  for (let i = 0; i < unit.w.length; i++) drive += spikes[i] * unit.w[i];
  unit.I = unit.q * unit.syn.step(drive) + unit.bias;
  return unit.body.step(unit.I + extra) > 0;
}

// ---- the lesson's two live setups: episode 1's neuron (one input) and episode 2's one-neuron XOR (two inputs) ----
export const DT = data.dt;

/** One neuron, every weight +1, with both kinds of noise. */
export class NoisyNeuron {
  unit: SpikingNeuron; trains: Train[]; x: Float64Array; extra = 0;
  constructor(inputs: number, q: number, start: number[] = Array.from({ length: inputs }, (_, i) => startOf(i))) {
    this.unit = new SpikingNeuron({ w: Array<number>(inputs).fill(1), q, tauS: data.tau_s, dt: DT, start: data.rest as [number, number] });
    this.trains = start.map(s => new Train(s)); this.x = new Float64Array(inputs);
  }
  reset() { this.unit.reset(); this.trains.forEach(t => t.reset()); this.extra = 0; }
  /** One step. hz: each input's frequency. s: membrane noise level. Returns true when the neuron spikes. */
  step(hz: ArrayLike<number>, s: number, irregularInput: boolean, draws: Draws): boolean {
    for (let i = 0; i < this.x.length; i++) this.x[i] = irregularInput ? irregular(draws.uniform(), hz[i], DT) : this.trains[i].tick(hz[i], DT);
    this.extra = s ? noiseAmp(s, DT) * draws.normal() : 0;
    return stepNoisy(this.unit, this.x, this.extra);
  }
}

export const ROWS = [[0, 0], [0, 1], [1, 0], [1, 1]];
export const XOR = [false, true, true, false];

/** Episode 2's test of one input pattern, with noise: hold it for 400 ms (on = 200 Hz); the answer is 1 if the neuron
 *  spikes at all after the first 100 ms. */
export function fires(on: number[], q: number, s: number, irregularInput: boolean, draws: Draws, start?: number[]): boolean {
  const cell = new NoisyNeuron(on.length, q, start), hz = on.map(v => v * data.one_hz);
  const steps = Math.floor(data.ms / DT), settle = Math.floor(data.settle_ms / DT);
  let fired = false;
  for (let t = 0; t < steps; t++) if (cell.step(hz, s, irregularInput, draws) && t >= settle) fired = true;   // every step runs, so the draws stay in order
  return fired;
}

/** The over-drive XOR measured as the episode does: `trials` input timings, each tried on all four rows.
 *  -> how many timings got the whole table right, and how often each row was right. */
export function xorScore(s: number, irregularInput: boolean, draws: Draws, trials: number): { right: number; rows: number[] } {
  const rows = [0, 0, 0, 0];
  let right = 0;
  for (let k = 0; k < trials; k++) {
    const start = [draws.uniform(), draws.uniform()];
    const got = ROWS.map(row => fires(row, data.strong_q, s, irregularInput, draws, start));
    got.forEach((g, i) => { rows[i] += g === XOR[i] ? 1 : 0; });
    right += got.every((g, i) => g === XOR[i]) ? 1 : 0;
  }
  return { right, rows };
}

// ---- the episode's measured table (results.json) ----
export type Row = typeof data.table[number];
export const COLS = data.cols, TABLE = data.table as (Omit<Row, "values"> & { values: (number | null)[] })[];
const QUIET = COLS.findIndex(c => c.s === 0), LOUD = COLS.findIndex(c => c.s === 2), IRREGULAR = COLS.findIndex(c => c.s === null);
/** How much of its noiseless score a measurement must keep to count as holding. */
export const KEEP = 0.9;
/** The challenge's rule, worked out from the measured numbers: a result holds if it keeps at least 90% of its noiseless
 *  score at membrane noise 2, and also with irregular input where that was measured. */
export function holds(row: { values: (number | null)[] }): boolean {
  const base = row.values[QUIET]!, loud = row.values[LOUD], odd = row.values[IRREGULAR];
  return loud !== null && loud >= KEEP * base && (odd === null || odd >= KEEP * base);
}

// ---- replaying a recording of the real neuron (labs/bio-perceptron/ep10_noise/export_lesson.py) ----
export type NoisyRec = { hz: number[]; q: number; s: number; irregular: boolean; start: number[] | null; steps: number; every: number;
  u: number[]; z: number[]; x_up: number[][]; up: number[]; V: number[]; I: number[]; fires: boolean | null };

/** -> the largest gap in any recorded voltage or current, how many spikes (in or out) differ, and the episode's answer. */
export function replayNoisy(rec: NoisyRec): { volts: number; spikes: number; fires: boolean } {
  const cell = new NoisyNeuron(rec.hz.length, rec.q, rec.start ?? undefined), draws = new Recorded(rec.z, rec.u);
  const want = new Set(rec.up), wantIn = rec.x_up.map(u => new Set(u)), settle = Math.floor(data.settle_ms / DT);
  let volts = 0, spikes = 0, fired = false;
  for (let t = 0; t < rec.steps; t++) {
    const up = cell.step(rec.hz, rec.s, rec.irregular, draws);
    if (up !== want.has(t)) spikes++;
    if (up && t >= settle) fired = true;
    wantIn.forEach((w, i) => { if (!!cell.x[i] !== w.has(t)) spikes++; });
    if ((t + 1) % rec.every === 0) {
      const k = (t + 1) / rec.every - 1;
      volts = Math.max(volts, Math.abs(cell.unit.V - rec.V[k]), Math.abs(cell.unit.I - rec.I[k]));
    }
  }
  return { volts, spikes, fires: fired };
}
