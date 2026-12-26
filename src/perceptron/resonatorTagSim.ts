import { Board, gauss, type BoardData } from "../kit/board";
import data from "./resonatorTag.json";

export const TICKS = Math.round(data.total_ms / data.tick_ms);           // one trial: 50 ms
const START = data.start_ms / data.tick_ms, WIDTH = Math.round(data.pulse_ms / data.tick_ms);

/** Is a pulse on at tick t? The cue is played 3 times, 0.5 ms each, `gapMs` apart, the first at 5 ms (resonator_tag.py's cap_fires). */
export function pulseOn(t: number, gapMs: number): boolean {
  for (let k = 0; k < data.pulses; k++) { const t0 = Math.round(START + k * gapMs / data.tick_ms); if (t >= t0 && t < t0 + WIDTH) return true; }
  return false;
}

/** What a cue pushes each tag with: (its synapses . the cue) x its pulse size. Synapses are +1 from every input
 *  that fired when the memory was stored and -1 from every input that stayed quiet. */
export const pushes = (cue: number[], tolerance: number): number[] =>
  data.synapses.map((w, j) => w.reduce((a, s, i) => a + s * cue[i], 0) * (data.pulse as Record<string, number[]>)[`${tolerance}`][j]);

/** One capacitor resonator per shown memory: a ring of 4 neurons and a reader (5 standard neurons each). */
export class Tags {
  rings = data.synapses.map(() => new Board(data.ring as BoardData));
  readers = data.synapses.map(() => new Board(data.beat as BoardData));
  fired = data.synapses.map(() => false);
  t = 0;
  reset() { this.rings.forEach(b => b.reset()); this.readers.forEach(b => b.reset()); this.fired.fill(false); this.t = 0; }
  /** One tick of the trial. noise: the Python test's level, a fraction of the full pattern's pulse (averaged over 1 ms). */
  tick(push: number[], gapMs: number, noise = 0) {
    const on = pulseOn(this.t, gapMs) ? 1 : 0, sigma = noise * data.C / 2 / Math.sqrt(data.tick_ms);
    this.rings.forEach((ring, j) => {
      const z = this.readers[j].tick(Array.from(ring.tick([on * push[j] + (sigma ? sigma * gauss() : 0)])));
      if (z[0] > 0) this.fired[j] = true;
    });
    this.t++;
  }
  /** the swing of tag j: its ring's A neuron, positive half minus negative half. The reader fires when it passes 1. */
  swing(j: number) { return this.rings[j].z[0] - this.rings[j].z[1]; }
}

/** A whole trial without noise: which tags fire for this cue at this beat. */
export function play(cue: number[], gapMs: number, tolerance: number): boolean[] {
  const tags = new Tags(), push = pushes(cue, tolerance);
  for (let t = 0; t < TICKS; t++) tags.tick(push, gapMs);
  return tags.fired;
}
