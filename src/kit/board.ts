/** A board of universal-perceptron neurons, as labs/perceptron/export_board.py dumps it from the real neuron. */
export type BoardData = {
  inputs: string[]; names: string[]; out: "band" | "graded" | "spike" | "signed"; reset: "subtract" | "empty";
  win: number[][]; wrec: number[][]; bias: number[]; leak: number[]; thr: number[];
};
export type Recording = { x: number[][]; z: number[][]; v: number[][] };

export const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());

/** The app's copy of board.py's Board. Per tick, every neuron at once, each reading the others' last outputs:
 *    charge = leak * charge + (1 - leak) * (sum(w * input) + sum(w * neuron output) + bias)
 *  then the output rule: band (-1 / 0 / +1, no reset), graded (how far above the threshold), spike (1, then the
 *  charge drops by the threshold or is emptied) or signed (+1 / -1 spikes). Every lesson tests this against a
 *  recording of the real neuron. */
export class Board {
  v: Float64Array; z: Float64Array;
  constructor(public d: BoardData) { this.v = new Float64Array(d.names.length); this.z = new Float64Array(d.names.length); }
  reset() { this.v.fill(0); this.z.fill(0); }
  out(name: string) { return this.z[this.d.names.indexOf(name)]; }
  /** x: one value per input line, in d.inputs order. noise: a random extra input on every neuron (threshold units). */
  tick(x: number[], noise = 0): Float64Array {
    const { win, wrec, bias, leak, thr, out, reset } = this.d, n = thr.length, next = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      let a = bias[i];
      for (let e = 0; e < x.length; e++) a += win[i][e] * x[e];
      for (let k = 0; k < n; k++) a += wrec[i][k] * this.z[k];
      let v = leak[i] * this.v[i] + (1 - leak[i]) * a, z = 0;
      if (out === "graded") z = Math.max(0, v - thr[i]);
      else {
        z = v > thr[i] ? 1 : v < -thr[i] && out !== "spike" ? -1 : 0;
        if (out !== "band" && z) v = reset === "empty" ? 0 : v - z * thr[i];
      }
      if (noise) v += (1 - leak[i]) / leak[i] * noise * gauss();
      this.v[i] = v; next[i] = z;
    }
    return (this.z = next);
  }
}

/** Replay a recording made by the real neuron; returns the largest difference seen in any output or charge. */
export function replay(d: BoardData, rec: Recording): number {
  const b = new Board(d);
  let worst = 0;
  rec.x.forEach((x, t) => {
    b.tick(x);
    for (let i = 0; i < d.names.length; i++) worst = Math.max(worst, Math.abs(b.z[i] - rec.z[t][i]), Math.abs(b.v[i] - rec.v[t][i]));
  });
  return worst;
}
