import { BioNeuron, Membrane, Synapse } from "../kit/bio";
import { noiseAmp, type Draws } from "./bioNoise";
import data from "./bioLoopMemory.json";

/** The app's copy of labs/bio-perceptron/ep09_loop_memory/loop_memory.py's run(). The wiring (W, W_clear, bias) is
 *  dumped from the episode by its export_lesson.py; nothing is wired here.
 *
 *      wires   SET, CLEAR, A, B (the four lines from outside), then the spikes of M, Y, Z themselves
 *      M       the memory: one neuron wired to itself (+1). SET (+1) starts it, CLEAR (-1, a stronger arm) stops it.
 *      Y, Z    two neurons of another layer that listen to A, B and M. */
export const DT = data.dt, LINES = ["SET", "CLEAR", "A", "B"] as const, NAMES = data.names;
/** Steps between two spikes of a line that is firing (200 Hz). */
export const PERIOD = Math.trunc(1000 / data.one_hz / DT);
const step = (ms: number) => Math.trunc(ms / DT);

/** One neuron's weights times the synapse levels. The terms are added in the order torch added them when the
 *  recordings were made (even wires, odd wires, then the last wire), so this copy matches the real run to the last bit;
 *  a loop feeds its own rounding back, and any other order drifts by a step after about a second. */
function dot(w: number[], syn: Synapse[]): number {
  let even = 0, odd = 0;
  for (let k = 0; k + 1 < w.length; k += 2) { even += w[k] * syn[k].s; odd += w[k + 1] * syn[k + 1].s; }
  return even + odd + (w.length % 2 ? w[w.length - 1] * syn[w.length - 1].s : 0);
}

export class LoopMemory {
  body = new Membrane(new BioNeuron(), 3, DT, "exp2", data.rest as [number, number]);
  syn = data.wires.map(() => new Synapse(DT, data.tau, data.k));
  I = new Float64Array(3);                                   // each neuron's input current, before noise
  private drive = new Float64Array(3);
  reset() { this.body.reset(); this.syn.forEach(s => s.reset()); this.I.fill(0); }
  /** One step. ext: 0 / 1 for SET, CLEAR, A, B. With `draws`, membrane noise of level s is added (episode 10).
   *  Afterwards body.up[i] is 1 where M, Y or Z just spiked. */
  step(ext: ArrayLike<number>, s = 0, draws?: Draws) {
    const { W, W_clear, u, u_clear, bias } = data, up = this.body.up;
    for (let w = 0; w < 4; w++) this.syn[w].step(ext[w]);
    for (let j = 0; j < 3; j++) this.syn[4 + j].step(up[j]);  // the neurons' own spikes of the step before
    for (let i = 0; i < 3; i++) {
      this.I[i] = u * dot(W[i], this.syn) + u_clear * dot(W_clear[i], this.syn) + bias[i];
      this.drive[i] = this.I[i] + (s && draws ? noiseAmp(s, DT) * draws.normal() : 0);
    }
    this.body.step(this.drive);
  }
}

export type Spans = Partial<Record<typeof LINES[number], number[][]>>;
/** loop_memory.py's line(): the steps at which a wire spikes when it fires at 200 Hz during each (start ms, end ms). */
export function line(spans: number[][] = []): number[] {
  const out: number[] = [];
  for (const [a, b] of spans) for (let t = step(a); t < step(b); t += PERIOD) out.push(t);
  return out;
}

/** Run the episode's network over a timetable. -> spike steps of M, Y, Z. `watch` sees every step. */
export function run(spans: Spans, ms: number, s = 0, draws?: Draws, watch?: (t: number, net: LoopMemory) => void): number[][] {
  const net = new LoopMemory(), T = step(ms), ext = LINES.map(() => new Uint8Array(T)), x = new Uint8Array(4), up: number[][] = [[], [], []];
  LINES.forEach((k, i) => { for (const t of line(spans[k])) if (t < T) ext[i][t] = 1; });
  for (let t = 0; t < T; t++) {
    for (let i = 0; i < 4; i++) x[i] = ext[i][t];
    net.step(x, s, draws);
    for (let i = 0; i < 3; i++) if (net.body.up[i]) up[i].push(t);
    watch?.(t, net);
  }
  return up;
}

/** loop_memory.py's fired(): 1 if the neuron spiked at least twice between two times (ms). */
export const fired = (up: number[], a: number, b: number) => up.filter(t => t >= step(a) && t < step(b)).length >= 2 ? 1 : 0;

const AB = [[0, 0], [0, 1], [1, 0], [1, 1]];
/** What the readers should answer on A,B = 00 01 10 11 for a stored bit. */
export const wantY = (bit: number) => AB.map(([a, b]) => bit ? a & b : a | b);
export const wantZ = (bit: number) => AB.map(([a]) => bit ? a : 0);

export type WriteRow = { write: number; M: number; M_at_end: number; Y: number[]; Z: number[]; right: boolean };
/** Part A: these writes one after another; after each, the layer is tried on all four inputs. */
export function partA(bits: number[]): WriteRow[] {
  const p = data.part_a, spans: Required<Spans> = { SET: [], CLEAR: [], A: [], B: [] };
  bits.forEach((bit, e) => {
    spans[bit ? "SET" : "CLEAR"].push([e * p.episode, e * p.episode + p.write]);
    AB.forEach(([a, b], j) => {
      const t0 = e * p.episode + p.first_try + j * p.try_every;
      if (a) spans.A.push([t0, t0 + p.try_on]);
      if (b) spans.B.push([t0, t0 + p.try_on]);
    });
  });
  const up = run(spans, bits.length * p.episode);
  return bits.map((bit, e) => {
    const t0 = e * p.episode, read = (col: number) => AB.map((_, j) => fired(up[col], t0 + p.first_try + j * p.try_every + p.read[0], t0 + p.first_try + j * p.try_every + p.read[1]));
    const M = fired(up[0], t0 + p.stored[0], t0 + p.stored[1]), end = fired(up[0], t0 + p.end[0], t0 + p.end[1]), Y = read(1), Z = read(2);
    return { write: bit, M, M_at_end: end, Y, Z, right: M === bit && end === bit && `${Y}` === `${wantY(bit)}` && `${Z}` === `${wantZ(bit)}` };
  });
}

/** Part B: write 1 once and leave it, then write 0 and leave it. */
export function partB() {
  const p = data.part_b, up = run({ SET: [p.write], CLEAR: [p.clear] }, 2 * p.hold + 100)[0];
  const on = up.filter(t => t >= step(p.measure_from) && t < step(p.hold));
  let gap = 0;
  for (let i = 1; i < on.length; i++) gap = Math.max(gap, (on[i] - on[i - 1]) * DT);
  return { hz_while_1: on.length / (p.hold - p.measure_from) * 1000, longest_gap_ms: gap, spikes_in_5s_after_clear: up.filter(t => t >= step(p.silent_from)).length };
}

/** Part C: a write of `spikes` spikes, then an erase of the same length. */
export function partC(spikes: number) {
  const p = data.part_c, burst = (t0: number) => [t0, t0 + p.gap * spikes - 1];
  const up = run({ SET: [burst(0)], CLEAR: [burst(p.clear_at)] }, p.ms)[0];
  return { set: fired(up, p.stored[0], p.stored[1]), cleared: 1 - fired(up, p.cleared[0], p.cleared[1]) };
}
