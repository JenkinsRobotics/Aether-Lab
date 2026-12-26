import { Board, type BoardData } from "../kit/board";

/** The dumped board has its -1 / 0 / +1 wiring at strength 1; sync.py's strength is the one scale of that wiring. */
export const scaled = (d: BoardData, strength: number): BoardData =>
  ({ ...d, wrec: d.wrec.map(row => row.map(w => w * Math.max(strength, 1e-9))) });

/** sync.py's together(): the share of a's spikes that have a b spike within k ticks (0.5 ms at k = 2). */
export function together(a: ArrayLike<number>, b: ArrayLike<number>, k = 2): number {
  let hit = 0, n = 0;
  for (let t = 0; t < a.length; t++) if (a[t] > 0) {
    n++;
    for (let u = Math.max(0, t - k); u <= Math.min(b.length - 1, t + k); u++) if (b[u] > 0) { hit++; break; }
  }
  return hit / Math.max(n, 1);
}

/** Every network-A neuron against every network-B neuron, as sync.py's measure() averages them. */
export function togetherAB(trains: ArrayLike<number>[]): number {
  let sum = 0;
  for (let a = 0; a < 4; a++) for (let b = 4; b < 8; b++) sum += together(trains[a], trains[b]);
  return sum / 16;
}

/** One tick of sync.py's run(): 8 neurons with their own steady inputs, and the pacemaker. While it is not
 *  connected it gets no input of its own and its output is held at 0. Noise is per ms; a tick is 0.25 ms. */
export function tickSync(board: Board, drive: number[], own: number, connected: boolean, noise = 0): Float64Array {
  const z = board.tick([...drive, connected ? own : 0], noise * 2);
  if (!connected) z[8] = 0;
  return z;
}
