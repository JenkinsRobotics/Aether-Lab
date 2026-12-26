import { BioNeuron, Membrane } from "../kit/bio";
import data from "./bioSync.json";

/** The app's copy of labs/bio-perceptron/ep08_sync/sync.py: network A (4 neurons) and network B (4 neurons), each
 *  neuron driven by its own steady current, and a third network of one neuron that sends to all 8 through a short
 *  synapse. Tested spike for spike against the real networks. */
export const DT = data.dt, DRIVE = data.drive, STRENGTHS = data.strengths, KINDS = data.kinds;
/** The third network: its own current, the sign of its synapses (+1 / −1), whether it also listens to A and B (the
 *  episode's hub), and the synapse strength. */
export type Third = { own: number; w: number; hub: boolean; q: number };
const FADE = Math.exp(-DT / data.tau_s), REST = data.rest as [number, number];
/** Steps on either side that count as "at the same moment". */
export const NEAR = Math.trunc(data.together_ms / DT);
export const SETTLE_MS = data.measure_from_ms - data.on_ms, MEASURE_MS = data.ms - data.measure_from_ms;

export class Sync {
  body = new Membrane(new BioNeuron(), 9, DT, "exp2", REST);      // 0-3 network A, 4-7 network B, 8 the third network
  s = new Float64Array(9); I = new Float64Array(9); t = 0;
  get ms() { return this.t * DT; }
  reset() { this.body.reset(); this.s.fill(0); this.I.fill(0); this.t = 0; }
  /** One step. on: is the third network connected? Returns how many neurons spiked (body.up says which). */
  step(third: Third, on: boolean): number {
    const s = this.s, I = this.I, f = on ? 1 : 0;
    for (let k = 0; k < 8; k++) I[k] = DRIVE[k] + f * third.w * third.q * s[8];
    I[8] = third.own;
    // the hub's sum is added in the order the episode's maths library adds it (even places, odd places, then both): a
    // network that feeds back on itself is sensitive to the last digit, and any other order drifts off the recording
    if (third.hub) I[8] += f * third.q * ((s[0] + s[2] + s[4] + s[6]) + (s[1] + s[3] + s[5] + s[7])) / 4;
    const spikes = this.body.step(I);
    for (let k = 0; k < 9; k++) s[k] = s[k] * FADE + this.body.up[k];
    this.t++;
    return spikes;
  }
}

export type Reading = { hz: number[]; together: number; chance: number };
/** The episode's measurement over steps [from, to). up[k]: the steps neuron k spiked on, in order.
 *  together: the share of an A neuron's spikes with a spike of a B neuron within 0.5 ms, averaged over all 16 pairs.
 *  chance: the share of all moments that are within 0.5 ms of a B spike. */
export function measure(up: number[][], from: number, to: number): Reading {
  const T = to - from, sec = T * DT / 1000, f32 = Math.fround;
  const inside = up.map(u => u.filter(t => t >= from && t < to));
  const near = inside.slice(4, 8).map(b => {
    const m = new Uint8Array(T);
    for (const t of b) m.fill(1, Math.max(0, t - from - NEAR), Math.min(T, t - from + NEAR + 1));
    return m;
  });
  let together = 0, chance = 0;
  for (let a = 0; a < 4; a++) for (let b = 0; b < 4; b++) {
    let hit = 0, all = 0;
    for (const t of inside[a]) hit += near[b][t - from];
    for (let t = 0; t < T; t++) all += near[b][t];
    together += f32(hit / Math.max(1, inside[a].length)); chance += f32(all / T);
  }
  return { hz: inside.map(u => u.length / sec), together: together / 16, chance: chance / 16 };
}

/** One run as the episode makes it: from rest, the third network connected at 400 ms, measured from 600 to 1,400 ms. */
export function episodeRun(third: Third) {
  const net = new Sync(), up: number[][] = Array.from({ length: 9 }, () => []), steps = Math.trunc(data.ms / DT);
  for (let t = 0; t < steps; t++) if (net.step(third, t * DT >= data.on_ms)) for (let k = 0; k < 9; k++) if (net.body.up[k]) up[k].push(t);
  return { up, reading: measure(up, Math.trunc(data.measure_from_ms / DT), steps) };
}

const spread = (v: number[]) => Math.max(...v) - Math.min(...v);
/** Do all 8 network neurons fire at one frequency? (their spike counts over the measurement differ by at most 1) */
export const sameBeat = (r: Reading) => Math.min(...r.hz.slice(0, 8)) > 0 && spread(r.hz.slice(0, 8)) <= 1000 / MEASURE_MS + 1e-9;
/** The challenge's rule: one frequency, and at least 9 in 10 of A's spikes land with a spike from B. */
export const inStep = (r: Reading) => sameBeat(r) && r.together >= 0.9;
