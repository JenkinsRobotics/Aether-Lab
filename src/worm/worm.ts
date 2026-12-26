import data from "./brain.json";

/** The evolved 19-neuron brain, exported by labs/games-worm/ep01_snake/export_brain.py. */
export const BRAIN = data;
export const S = BRAIN.grid, H = BRAIN.thr.length, E = BRAIN.senses.length;
export const INTER = BRAIN.layers.inter, COMMAND = BRAIN.layers.command, MOTOR = H - 1;
const DR = [-1, 0, 1, 0], DC = [0, 1, 0, -1]; // up, right, down, left
const mod4 = (n: number) => ((n % 4) + 4) % 4;

/** One game of Snake, the same rules as snake.py's Games. `foods` is the game's fixed list of food cells. */
export class Game {
  stamp = new Int32Array(S * S).fill(-1e9); // the move on which the head entered each cell
  r = S / 2; c = S / 2; t = 0; length = 3; score = 0; hunger = 0; moves = 0; ptr = 0; food = 0; alive = true;
  constructor(public foods: number[], public dir: number) {
    this.stamp[this.r * S + this.c] = 0;
    this.newFood();
  }
  private newFood() {
    let need = true;
    for (let i = 0; i < 8; i++) { // the next cell of the food list that is free
      const cand = this.foods[this.ptr % this.foods.length];
      if (need) { this.ptr++; this.food = cand; }
      need = need && this.stamp[cand] > this.t - this.length;
    }
  }
  /** the cell one step to the left (-1), ahead (0) or right (+1), and whether stepping there kills. */
  look(rel: number) {
    const d = mod4(this.dir + rel), r = this.r + DR[d], c = this.c + DC[d];
    const out = r < 0 || r >= S || c < 0 || c >= S;
    const idx = Math.min(S - 1, Math.max(0, r)) * S + Math.min(S - 1, Math.max(0, c));
    return { r, c, idx, danger: out || this.stamp[idx] > this.t + 1 - this.length };
  }
  /** the 7 senses, each 0 or 1, relative to the heading. */
  senses(): number[] {
    const fr = Math.floor(this.food / S) - this.r, fc = (this.food % S) - this.c, d2 = mod4(this.dir + 1);
    const fwd = fr * DR[this.dir] + fc * DC[this.dir], rgt = fr * DR[d2] + fc * DC[d2];
    return [+this.look(-1).danger, +this.look(0).danger, +this.look(1).danger, +(fwd > 0), +(fwd < 0), +(rgt < 0), +(rgt > 0)];
  }
  /** turn: -1 left, 0 straight, +1 right. */
  step(turn: number) {
    if (!this.alive) return;
    this.dir = mod4(this.dir + turn);
    const { r, c, idx, danger } = this.look(0);
    this.t++;
    if (danger) { this.alive = false; return; }
    this.r = r; this.c = c; this.stamp[idx] = this.t; this.moves++;
    const eat = idx === this.food;
    if (eat) { this.length++; this.score++; this.hunger = 0; this.newFood(); } else this.hunger++;
    this.alive = this.hunger < BRAIN.hunger;
  }
  isBody(idx: number) { return this.stamp[idx] > this.t - this.length; }
}

/** What makes one brain: its wires (-1 / 0 / +1), and each neuron's threshold, bias and leak. */
export type Weights = {
  win: ArrayLike<ArrayLike<number>>; wrec: ArrayLike<ArrayLike<number>>;
  thr: ArrayLike<number>; bias: ArrayLike<number>; leak: ArrayLike<number>;
};

/** One brain's state: every neuron's charge and its output (-1 / 0 / +1). `w` is the brain it runs: the evolved
 *  one from brain.json unless another is given (the evolution lesson runs thousands of its own). */
export class Brain {
  v = new Float64Array(H); z = new Float64Array(H);
  private next = new Float64Array(H);
  // the wires that exist, listed once per neuron: a wire of weight 0 adds nothing, so skipping it changes no sum
  private inAt = new Int32Array(H + 1); private inFrom: Int32Array; private inW: Float64Array;
  private recAt = new Int32Array(H + 1); private recFrom: Int32Array; private recW: Float64Array;
  constructor(public w: Weights = BRAIN) {
    const inFrom: number[] = [], inW: number[] = [], recFrom: number[] = [], recW: number[] = [];
    for (let i = 0; i < H; i++) {
      for (let e = 0; e < E; e++) if (w.win[i][e]) { inFrom.push(e); inW.push(w.win[i][e]); }
      for (let k = 0; k < H; k++) if (w.wrec[i][k]) { recFrom.push(k); recW.push(w.wrec[i][k]); }
      this.inAt[i + 1] = inFrom.length; this.recAt[i + 1] = recFrom.length;
    }
    this.inFrom = Int32Array.from(inFrom); this.inW = Float64Array.from(inW);
    this.recFrom = Int32Array.from(recFrom); this.recW = Float64Array.from(recW);
  }
  /** one game move = BRAIN.ticks neuron ticks; every neuron reads the others' outputs of the tick before.
   *  `off` = neurons switched off by the viewer (their output is held at 0). Returns the motor's turn. */
  move(x: ArrayLike<number>, off?: Set<number>): number {
    const { thr, bias, leak } = this.w, v = this.v;
    for (let tick = 0; tick < BRAIN.ticks; tick++) {
      const z = this.z, next = this.next;
      for (let i = 0; i < H; i++) {
        let a = 0, b = 0;
        for (let j = this.inAt[i]; j < this.inAt[i + 1]; j++) a += this.inW[j] * x[this.inFrom[j]];
        for (let j = this.recAt[i]; j < this.recAt[i + 1]; j++) b += this.recW[j] * z[this.recFrom[j]];
        v[i] = leak[i] * v[i] + (1 - leak[i]) * (BRAIN.sIn * a + BRAIN.sRec * b + bias[i]);
        next[i] = off?.has(i) ? 0 : v[i] > thr[i] ? 1 : v[i] < -thr[i] ? -1 : 0;
      }
      this.z = next; this.next = z;
    }
    return this.z[MOTOR];
  }
}

/** a fresh random game (the reference game in brain.json is the one fixed game used by the test). */
export function randomGame(): Game {
  return new Game(Array.from({ length: 700 }, () => Math.floor(Math.random() * S * S)), Math.floor(Math.random() * 4));
}
