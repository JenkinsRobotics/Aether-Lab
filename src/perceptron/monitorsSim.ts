import { Board, gauss, type BoardData } from "../kit/board";
import data from "./monitors.json";

/** The steady input of watched neuron k, `t` ticks after a restart, as monitors.py's drives() makes its states.
 *  late = 0: in step - every neuron gets the same input from the same tick.
 *  late > 0: out of step - neuron k starts k * late ticks after the first and gets 1% more input per position. */
export const driveAt = (k: number, t: number, on: boolean, level: number, late: number) =>
  !on || t < k * late ? 0 : late ? level * (1 + data.detune * k) : level;

/** How many times a 0 / 1 signal switches on (monitors.py's edges, before it divides by the time). */
export function rises(v: ArrayLike<number>): number {
  let n = 0;
  for (let t = 1; t < v.length; t++) if (v[t] > 0 && v[t - 1] === 0) n++;
  return n;
}

/** monitors.py's "watched neurons truly in step": of the ticks with any spike, the share on which 6 or more fire. */
export function inStep(count: ArrayLike<number>): number {
  let any = 0, most = 0;
  for (let t = 0; t < count.length; t++) { if (count[t] > 0) any++; if (count[t] >= 6) most++; }
  return most / Math.max(any, 1);
}

/** monitors.py's loop: 8 watched neurons, and three monitors that listen to all of them with weight +1. */
export class Monitors {
  pop = new Board(data.pop as BoardData); amount = new Board(data.amount as BoardData); together = new Board(data.together as BoardData);
  ring = new Board(data.ring as BoardData); beat = new Board(data.beat as BoardData);
  count = 0; // how many watched neurons fired this tick
  /** drive: one steady input per watched neuron. noise is per ms (a tick is 0.25 ms), on the watched neurons and the monitors. */
  tick(drive: number[], noise = 0) {
    const sig = noise * 2, z = Array.from(this.pop.tick(drive, sig));
    this.count = z.reduce((a, v) => a + v, 0);
    this.amount.tick(z, sig); this.together.tick(z, sig);
    const ring = this.ring.tick([this.count * data.beat_gain + (sig ? sig * gauss() * (1 - data.ring.leak[0]) : 0)]);
    this.beat.tick(Array.from(ring));        // the reader keeps no charge (leak 0), and the Python test gives it no noise
  }
  restart() { this.pop.reset(); }
  reset() { for (const b of [this.pop, this.amount, this.together, this.ring, this.beat]) b.reset(); }
}
