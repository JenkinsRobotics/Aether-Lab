import data from "./life.json";

/** What labs/games-worm/ep03_snake_predator/export_lesson.py writes. `measured` and `handRule` exist only when the
 *  long evolution has finished and been scored; a trial export has neither. */
export type Measured = { life: number; health: number; food: number; bonus: number; poison: number; still_alive: number;
  bites: number[]; bumps: number[]; same: number; changed: number; plastic_synapses: number };
export type Check = { move: number; health: number; learned: number; learnedAbs: number; changed: number; senses: number[] };
export type Deal = { startDir: number; seq: number[]; bseq: number[]; colour: number[]; hunter: number };
export type Reference = Deal & { turns: number[]; checks: Check[]; life: number; alive: boolean; health: number;
  count: number[]; hurt: number[][]; lived: number[]; length: number };
export type BrainData = { name: string; body: string; learning: string; seed: number; ticks: number;
  win: number[][]; wrec: number[][]; thr: number[]; bias: number[]; leak: number[]; tau: number[]; plastic: number[][];
  rate: number; fade: number; measured?: Measured; reference: Reference };
export type LifeData = { trial: boolean; grid: number; sIn: number; sRec: number; inter: number; command: number; colours: string[];
  rules: { every: number; lasts: number; fade: number; health: number; decay: number; foodTo: number; bonusTo: number; poison: number;
    stuck: number; huntEvery: number; bite: number; rest: number; bump: number; floor: number };
  train: { population: number; kept: number; games: number; moves: number; generations: number };
  test: { games: number; moves: number };
  /** a game steered by predator.py's hand rule, no neuron: checks the game rules alone. */
  rulesGame: Deal & { turns: number[]; checks: { move: number; health: number; senses: number[] }[]; life: number; alive: boolean;
    health: number; count: number[]; hurt: number[][]; lived: number[]; length: number };
  brains: BrainData[]; history: { name: string; best: number[] }[];
  handRule?: { life: number; health: number; food: number; bonus: number; poison: number; bites: number[]; bumps: number[] } };

export const LIFE = data as unknown as LifeData;
export const S = LIFE.grid, INTER = LIFE.inter, COMMAND = LIFE.command, H = INTER + COMMAND + 1, MOTOR = H - 1, E = 17;
const R = LIFE.rules;
const DR = [-1, 0, 1, 0], DC = [0, 1, 0, -1]; // up, right, down, left
const mod4 = (n: number) => ((n % 4) + 4) % 4;
const f32 = Math.fround;                      // predator.py's eye and whiskers are 32-bit numbers
/** torch.round: halves go to the even whole number. */
export const roundEven = (v: number) => { const r = Math.round(v); return r - v === 0.5 && r % 2 !== 0 ? r - 1 : r; };

export const FOOD = 0, BONUS = 1, POISON = 2, PREDATOR = 3;
/** What one move did to the snake. `thing` is which of the four things did it (bump: none). */
export type Event = { move: number; kind: "ate" | "poisoned" | "bitten" | "bumped"; thing?: number; health: number };

/** One life, the same rules as predator.py's Games (one game, no colour swap). */
export class Game {
  stamp = new Int32Array(S * S).fill(-1e9);   // the snake's own move count when it entered each cell
  r = S / 2; c = S / 2; t = 0; own = 0; length = 3; ptr = 0; stuck = 0; rest = 0;
  health = R.health; felt = 0; alive = true; taken = false; life = 0;
  food = 0; poison = 0; hunter: number; dir: number; colour: number[];
  count = [0, 0, 0];                           // food, bonus, poison eaten
  hurt = [[0, 0], [0, 0], [0, 0]];             // [first 500 moves, 500-1,500, later] x [bites, bumps]
  lived = [0, 0, 0];                           // moves alive in each of those
  constructor(public deal: Deal) {
    this.dir = deal.startDir; this.colour = deal.colour; this.hunter = deal.hunter;
    this.stamp[this.r * S + this.c] = 0;
    this.food = this.place(true, 0);
    this.poison = this.place(true, 0);
  }
  private place(need: boolean, old: number) {
    for (let i = 0; i < 8; i++) {              // the next cell of the list that the snake is not on
      const cand = this.deal.seq[this.ptr % this.deal.seq.length];
      if (need) { this.ptr++; old = cand; }
      need = need && this.stamp[cand] > this.own - this.length;
    }
    return old;
  }
  get bonusCell() { return this.deal.bseq[Math.floor(this.t / R.every) % this.deal.bseq.length]; }
  get bonusThere() { return R.lasts - this.t % R.every > 0 && !this.taken; }
  /** cells of food / bonus / poison / predator, and which are on the grid now. */
  items(): [number[], boolean[]] {
    return [[this.food, this.bonusCell, this.poison, this.hunter], [true, this.bonusThere, true, true]];
  }
  isBody(idx: number) { return this.stamp[idx] > this.own - this.length; }
  /** look along a line from the head: distance to the first thing, whether it is body, and which items are there. */
  private ray(rel: number, items?: [number[], boolean[]]) {
    const d = mod4(this.dir + rel);
    for (let k = 1; ; k++) {
      const r = this.r + k * DR[d], c = this.c + k * DC[d];
      if (r < 0 || r >= S || c < 0 || c >= S) return { dist: k, body: false, item: [false, false, false, false] };
      const idx = r * S + c, body = this.stamp[idx] > this.own + 1 - this.length;
      const item = items ? items[0].map((cell, i) => items[1][i] && cell === idx) : [false, false, false, false];
      if (body || item.some(Boolean)) return { dist: k, body, item };
    }
  }
  /** the 17 senses: eye (red, green, blue, white), left ear and right ear (4 tones each), 2 whiskers, 3 inside. */
  senses(): number[] {
    const [cells, there] = this.items();
    const eye = this.ray(0, [cells, there]);
    const seen = eye.item.some(Boolean), col = eye.item.reduce((a, on, i) => a + (on ? this.colour[i] : 0), 0);
    const dim = f32(1 + eye.dist / R.fade);
    const light = [seen && col !== 1, (eye.body && !seen) || (seen && col === 3), seen && (col === 1 || col === 2), !seen && !eye.body]
      .map(on => f32((on ? 1 : 0) / dim));
    const left = [0, 0, 0, 0], right = [0, 0, 0, 0], d2 = mod4(this.dir + 1);
    cells.forEach((cell, i) => {
      const fr = Math.floor(cell / S) - this.r, fc = cell % S - this.c, far = Math.sqrt(fr * fr + fc * fc);
      const side = (fr * DR[d2] + fc * DC[d2]) / Math.max(far, 1e-9);   // -1 fully to the left ... +1 fully to the right
      const loud = (there[i] ? 1 : 0) / (1 + far / R.fade);
      left[this.colour[i]] += loud * (1 - 0.6 * side) / 1.6;
      right[this.colour[i]] += loud * (1 + 0.6 * side) / 1.6;
    });
    return [...light, ...left, ...right, f32(1 / this.ray(-1).dist), f32(1 / this.ray(1).dist),
      this.health / 100, Math.max(this.felt, 0) / 50, Math.max(-this.felt, 0) / 50];
  }
  /** turn: -1 left, 0 straight, +1 right. Returns what happened to the snake on this move. */
  step(turn: number): Event[] {
    const events: Event[] = [];
    if (!this.alive) return events;
    const mover = this.stuck === 0;
    if (mover) this.dir = mod4(this.dir + turn);
    const r = this.r + DR[this.dir], c = this.c + DC[this.dir];
    const out = r < 0 || r >= S || c < 0 || c >= S, idx = out ? -1 : r * S + c;
    const crash = out || this.stamp[idx] > this.own + 1 - this.length, go = mover && !crash;
    this.t++;
    if (this.t % R.every === 0) this.taken = false;
    if (go) { this.own++; this.r = r; this.c = c; this.stamp[idx] = this.own; }
    const [cells, there] = this.items();
    const e = [0, 1, 2].map(k => go && there[k] && cells[k] === idx);
    e.forEach((on, k) => { if (on) this.count[k]++; });
    const old = this.health;
    let h = old;
    const note = (kind: Event["kind"], thing: number | undefined, before: number) => events.push({ move: this.t, kind, thing, health: h - before });
    const hurt = (amount: number) => Math.min(h, Math.max(h - amount, R.floor));     // never below the floor
    if (e[FOOD]) { const b = h; h = Math.max(h, R.foodTo); note("ate", FOOD, b); }
    if (e[BONUS]) { const b = h; h = Math.max(h, R.bonusTo); note("ate", BONUS, b); }
    if (e[POISON]) { const b = h; h = hurt(R.poison); note("poisoned", POISON, b); }
    const bump = mover && crash;
    if (bump) { const b = h; h = hurt(R.bump); note("bumped", undefined, b); }
    let hr = Math.floor(this.hunter / S), hc = this.hunter % S;                      // the predator
    const dr = this.r - hr, dc = this.c - hc, hunt = this.rest === 0 && this.t % R.huntEvery === 0;
    if (hunt) { if (Math.abs(dr) >= Math.abs(dc)) hr += Math.sign(dr); else hc += Math.sign(dc); }
    this.hunter = hr * S + hc;
    const bite = this.rest === 0 && Math.abs(this.r - hr) + Math.abs(this.c - hc) <= 1;
    if (bite) { const b = h; h = hurt(R.bite); note("bitten", PREDATOR, b); }
    this.rest = bite ? R.rest : Math.max(this.rest - 1, 0);
    const when = this.t <= 500 ? 0 : this.t <= 1500 ? 1 : 2;
    if (bite) this.hurt[when][0]++;
    if (bump) this.hurt[when][1]++;
    this.lived[when]++;
    this.felt = h - old;                       // what this move gave or took; sensed on the next move
    this.health = h - R.decay;
    this.stuck = e[POISON] ? R.stuck : Math.max(this.stuck - 1, 0);
    this.length += (e[FOOD] ? 1 : 0) + (e[BONUS] ? 2 : 0);
    if (e[BONUS]) this.taken = true;
    this.food = this.place(e[FOOD], this.food);
    this.poison = this.place(e[POISON], this.poison);
    this.alive = this.health > 0;              // only hunger kills
    if (this.alive) this.life++;
    return events;
  }
}

/** The 19 neurons and the plastic sense-to-inter synapses, as predator.py's play_real runs them on the real neuron. */
export class Brain {
  v = new Float64Array(H); z = new Float64Array(H);
  acc: Float64Array; trace: Float64Array;      // per sense-to-inter synapse: the learned amount, and how busy it just was
  on: boolean;
  constructor(public b: BrainData) {
    this.acc = new Float64Array(INTER * E); this.trace = new Float64Array(INTER * E);
    this.on = b.learning === "plastic";
  }
  /** a sense-to-inter weight now: -1 / 0 / +1. */
  weight(i: number, e: number) {
    const base = this.b.win[i][e];
    return this.on ? Math.min(1, Math.max(-1, roundEven(base + this.acc[i * E + e]))) : base;
  }
  /** how many plastic synapses hold a different weight from the one the snake was born with. */
  changed() {
    let n = 0;
    if (this.on) for (let i = 0; i < INTER; i++) for (let e = 0; e < E; e++) if (this.b.plastic[i][e] > 0 && this.weight(i, e) !== this.b.win[i][e]) n++;
    return n;
  }
  learned() { let sum = 0, abs = 0; for (const a of this.acc) { sum += a; abs += Math.abs(a); } return { sum, abs }; }
  /** one game move: `ticks` neuron ticks on senses `x`, then the learning rule with `felt` (what the last move gave
   *  or took). Every neuron reads the others' outputs of the tick before. Returns the turn: -1 / 0 / +1. */
  move(x: number[], felt: number): number {
    const { b } = this, drive = new Float64Array(H);
    for (let i = 0; i < H; i++) {
      let a = 0;
      for (let e = 0; e < E; e++) a += b.win[i][e] * x[e];
      if (i < INTER) {                         // the extra input line: what this neuron's plastic synapses add or remove
        let extra = 0;
        for (let e = 0; e < E; e++) extra += (this.weight(i, e) - b.win[i][e]) * x[e];
        a += extra;
      }
      drive[i] = LIFE.sIn * a + b.bias[i];
    }
    let motor = 0;
    for (let tick = 0; tick < b.ticks; tick++) {
      const next = new Float64Array(H);
      for (let i = 0; i < H; i++) {
        let rec = 0;
        for (let k = 0; k < H; k++) rec += b.wrec[i][k] * this.z[k];
        this.v[i] = b.leak[i] * this.v[i] + (1 - b.leak[i]) * (drive[i] + LIFE.sRec * rec);
        next[i] = this.v[i] > b.thr[i] ? 1 : this.v[i] < -b.thr[i] ? -1 : 0;
      }
      this.z = next;
      motor += next[MOTOR];
    }
    if (this.on) for (let i = 0; i < INTER; i++) for (let e = 0; e < E; e++) {
      const j = i * E + e;
      this.acc[j] = Math.min(2, Math.max(-2, this.acc[j] + b.rate * (felt / 50) * this.trace[j] * b.plastic[i][e]));
      this.trace[j] = b.fade * this.trace[j] + this.z[i] * x[e];
    }
    return Math.sign(motor);
  }
}

/** a fresh random deal: where food, poison and bonus will appear, which way the snake starts, which colour each
 *  thing gets, and where the predator starts. */
export function randomDeal(): Deal {
  const cell = () => Math.floor(Math.random() * S * S);
  const colour = [0, 1, 2, 3];
  for (let i = 3; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [colour[i], colour[j]] = [colour[j], colour[i]]; }
  return { startDir: Math.floor(Math.random() * 4), seq: Array.from({ length: 700 }, cell), bseq: Array.from({ length: 200 }, cell), colour, hunter: cell() };
}

/** bites and bumps per 1,000 moves alive, in the first 500 moves and after them (predator.py's stats, two windows). */
export function hurtRates(g: Game) {
  const per = (n: number, moves: number) => moves ? 1000 * n / moves : NaN;
  const late = g.lived[1] + g.lived[2];
  return { early: { moves: g.lived[0], bites: per(g.hurt[0][0], g.lived[0]), bumps: per(g.hurt[0][1], g.lived[0]) },
    late: { moves: late, bites: per(g.hurt[1][0] + g.hurt[2][0], late), bumps: per(g.hurt[1][1] + g.hurt[2][1], late) } };
}
