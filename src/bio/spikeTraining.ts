import { BioNeuron, Membrane } from "../kit/bio";
import data from "./spikeTraining.json";

/** The app's copy of run_spikes() in labs/bio-perceptron/ep06_training/train_spiking.py: the trained digits network
 *  (784 pixels -> 64 hidden -> 10 outputs) on the spiking membrane. A pixel's brightness is its spike train's
 *  frequency; every spike adds to a synapse that fades; each neuron's input current is the weighted sum of its
 *  synapses (weights −1 / 0 / +1 times one scale per layer) plus its bias. Tested spike for spike against the real run.
 *
 *  The weights arrive as one letter each. The episode works them out in 32-bit numbers, which leaves about one weight
 *  in seven a last digit under or over its layer's scale; letters a-d carry those, so this copy adds up exactly the
 *  numbers the episode adds up (data.s1 / data.s2 = [a hair under, the scale, a hair over]). */
export const DT = data.dt, LISTEN = data.listen, PIXELS = 784, HIDDEN = data.hidden, OUT = 10;
export const STEPS = Math.round(LISTEN[LISTEN.length - 1] / DT);
/** The step each listening time ends on. */
export const LISTEN_STEPS = LISTEN.map(ms => Math.round(ms / DT));
const FADE = Math.exp(-DT / data.tau_s), REST = data.rest as [number, number];
const signs = (text: string) => Int8Array.from(text, c => "+ab".includes(c) ? 1 : c === "0" ? 0 : -1);
const sizes = (text: string, s: number[]) => Float64Array.from(text, c => c === "0" ? 0 : c === "+" ? s[1] : c === "-" ? -s[1] : c === "a" ? s[0] : c === "c" ? -s[0] : c === "b" ? s[2] : -s[2]);
/** W1[j * 784 + i]: pixel i -> hidden j.  W2[k * 64 + j]: hidden j -> output k. All −1 / 0 / +1. */
export const W1 = signs(data.w1), W2 = signs(data.w2);
/** The same weights as the numbers the neurons add up: sign times the layer's scale. */
const V1 = sizes(data.w1, data.s1), V2 = sizes(data.w2, data.s2);
export const SCALE = [data.s1[1], data.s2[1]];
/** How many synapses each sender feeds (its non-zero weights): what one of its spikes costs. */
const FAN1 = new Int32Array(PIXELS), FAN2 = new Int32Array(HIDDEN);
W1.forEach((w, at) => { if (w) FAN1[at % PIXELS]++; });
W2.forEach((w, at) => { if (w) FAN2[at % HIDDEN]++; });
export type Digit = typeof data.digits[number];
export const DIGITS = data.digits;

/** The network reading one digit, a step (0.1 ms) at a time. */
export class Reader {
  hidden = new Membrane(new BioNeuron(), HIDDEN, DT, "exp2", REST);
  out = new Membrane(new BioNeuron(), OUT, DT, "exp2", REST);
  /** The lit pixels (the others never spike), each one's frequency, and whether it spiked on this step. */
  pixels: Int32Array; hz: Float64Array; x: Uint8Array;
  count = new Int32Array(OUT); events = 0; firstMs = Infinity; firstWho = -1; t = 0;
  /** The output spike counts and the synapse events so far at each listening time already passed. */
  counts: number[][] = []; eventsAt: number[] = [];
  private cyc: Float64Array; private s0: Float64Array; private s1 = new Float64Array(HIDDEN);
  private w: Float64Array; private I1 = new Float64Array(HIDDEN); private I2 = new Float64Array(OUT);
  constructor(public digit: Digit) {
    const lit = digit.px.flatMap((p, i) => p > 0 ? [i] : []), k = lit.length;
    this.pixels = Int32Array.from(lit); this.x = new Uint8Array(k); this.s0 = new Float64Array(k);
    this.hz = Float64Array.from(lit, i => Math.fround(digit.px[i] / 255) * data.max_hz);   // brightness 0-1, kept as the episode keeps it
    this.cyc = Float64Array.from(digit.start);            // where in its cycle each pixel's train starts (the episode's own draw)
    this.w = new Float64Array(HIDDEN * k);
    for (let j = 0; j < HIDDEN; j++) for (let a = 0; a < k; a++) this.w[j * k + a] = V1[j * PIXELS + lit[a]];
  }
  get ms() { return this.t * DT; }
  get done() { return this.t >= STEPS; }
  step() {
    const k = this.pixels.length, { s0, s1, cyc, x, w } = this;
    for (let a = 0; a < k; a++) {
      const next = cyc[a] + this.hz[a] * DT / 1000;
      x[a] = Math.floor(next) > Math.floor(cyc[a]) ? 1 : 0;
      cyc[a] = next; s0[a] = s0[a] * FADE + x[a];
      if (x[a]) this.events += FAN1[this.pixels[a]];
    }
    for (let j = 0; j < HIDDEN; j++) {
      let sum = 0;
      for (let a = 0, at = j * k; a < k; a++, at++) if (w[at]) sum += w[at] * s0[a];
      this.I1[j] = sum + data.b1[j];
    }
    this.hidden.step(this.I1);
    for (let j = 0; j < HIDDEN; j++) { const z = this.hidden.up[j]; s1[j] = s1[j] * FADE + z; if (z) this.events += FAN2[j]; }
    for (let o = 0; o < OUT; o++) {
      let sum = 0;
      for (let j = 0, at = o * HIDDEN; j < HIDDEN; j++, at++) if (V2[at]) sum += V2[at] * s1[j];
      this.I2[o] = sum + data.b2[o];
    }
    const fired = this.out.step(this.I2);
    for (let o = 0; o < OUT; o++) this.count[o] += this.out.up[o];
    this.t++;
    if (fired === 1 && this.firstWho < 0) { this.firstMs = this.t * DT; this.firstWho = this.out.up.indexOf(1); }   // two at once do not count
    if (LISTEN_STEPS.includes(this.t)) { this.counts.push([...this.count]); this.eventsAt.push(this.events); }
  }
}

/** The answer read from spike counts: the output neuron that fired most, or −1 with no clear winner (a tie, or silence). */
export function winner(count: ArrayLike<number>): number {
  let top = -1, who = -1, ties = 0;
  for (let o = 0; o < count.length; o++) { if (count[o] > top) { top = count[o]; who = o; ties = 1; } else if (count[o] === top) ties++; }
  return ties === 1 ? who : -1;
}

export type Read = { counts: number[][]; eventsAt: number[]; firstMs: number; firstWho: number };
/** Read one digit for the full 200 ms. */
export function read(digit: Digit): Read {
  const r = new Reader(digit);
  while (!r.done) r.step();
  return { counts: r.counts, eventsAt: r.eventsAt, firstMs: r.firstMs, firstWho: r.firstWho };
}

/** How many of these digits the counted-spikes readout gets right at listening time number `li`. */
export const score = (reads: Read[], li: number) => reads.filter((r, i) => winner(r.counts[li]) === DIGITS[i].label).length;
/** The challenge's target: the shortest listening time that gets as many right as the best listening time does. */
export function shortestBest(reads: Read[]): number {
  const s = LISTEN.map((_, li) => score(reads, li));
  return s.indexOf(Math.max(...s));
}
