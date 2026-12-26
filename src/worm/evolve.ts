import spec from "./evolution.json";
import { BRAIN, Brain, E, Game, H, S, type Weights } from "./worm";

/** Evolution of the 19-neuron worm brain, in the browser. It mirrors evolve() in
 *  labs/games-worm/ep01_snake/snake.py for the "worm wiring, instant" brain, and it plays every game with the
 *  tested Game and Brain of worm.ts. The settings, the wiring mask and the leak come from that script through
 *  export_evolution.py (evolution.json). What differs from the Python run is listed in the lesson:
 *  the random numbers are this file's own generator, not torch's, so a run here is a new run, not a replay. */
export const SPEC = spec;
export const MASK_IN: number[][] = spec.maskIn, MASK_REC: number[][] = spec.maskRec;

export type Config = { population: number; kept: number; mutation: number; games: number; seed: number; moveCap: number };
export const DEFAULTS: Config = { population: spec.population, kept: spec.kept, mutation: 0.03, games: spec.games, seed: 0, moveCap: spec.moveCap };

/** One brain: wires of -1 / 0 / +1 inside the mask, a threshold and a bias per neuron. */
export type Genome = { win: Int8Array[]; wrec: Int8Array[]; thr: Float64Array; bias: Float64Array };
const LEAK = new Float64Array(H).fill(spec.leak);                 // "instant": the same leak for every neuron
export const weights = (g: Genome): Weights => ({ ...g, leak: LEAK });

/** A random generator you can repeat: the same seed gives the same numbers (mulberry32). */
export function rng(seed: number) {
  let a = seed >>> 0;
  const next = () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
  return {
    next,
    int: (n: number) => Math.floor(next() * n),
    wire: () => Math.floor(next() * 3) - 1,                       // -1, 0 or +1
    gauss: () => Math.sqrt(-2 * Math.log(1 - next())) * Math.cos(2 * Math.PI * next()),
  };
}
type Rng = ReturnType<typeof rng>;

/** One snake plays one game. -> food eaten, steps toward the food minus steps away, moves made. */
export function play(g: Genome, foods: number[], startDir: number, moveCap: number) {
  const game = new Game(foods, startDir), brain = new Brain(weights(g));
  let near = 0;
  const far = () => Math.abs(Math.floor(game.food / S) - game.r) + Math.abs(game.food % S - game.c);
  for (let m = 0; m < moveCap && game.alive; m++) {
    const turn = brain.move(game.senses()), before = far(), food = game.food, made = game.moves;
    game.step(turn);
    if (game.moves > made) near += before - (Math.abs(Math.floor(food / S) - game.r) + Math.abs(food % S - game.c));
  }
  return { food: game.score, near, moves: game.moves };
}

const rows = (n: number, width: number, fill: (i: number, j: number) => number) =>
  Array.from({ length: n }, (_, i) => Int8Array.from({ length: width }, (_, j) => fill(i, j)));

export type Generation = { generation: number; best: number; average: number; moves: number; ms: number; brain: Genome };

export class Evolution {
  cfg: Config; generation = 0; pop: Genome[];
  private r: Rng;
  constructor(cfg: Partial<Config> = {}) {
    const c = { ...DEFAULTS, ...cfg };
    c.population = Math.max(2, Math.round(c.population));
    c.kept = Math.min(c.population, Math.max(1, Math.round(c.kept)));
    c.games = Math.max(1, Math.round(c.games));
    this.cfg = c;
    this.r = rng(c.seed);
    const r = this.r;                                              // random wires inside the mask; threshold 1, bias 0
    this.pop = Array.from({ length: c.population }, () => ({
      win: rows(H, E, (i, e) => r.wire() * MASK_IN[i][e]), wrec: rows(H, H, (i, k) => r.wire() * MASK_REC[i][k]),
      thr: new Float64Array(H).fill(1), bias: new Float64Array(H),
    }));
  }

  /** Play one generation, then breed the next. After it, pop[0] is the best snake of the generation just played. */
  step(): Generation {
    const { population: P, kept, games, mutation, moveCap } = this.cfg, t0 = performance.now();
    const gr = rng(Math.imul(this.cfg.seed + 1, 1000003) + this.generation);   // new games every generation,
    const set = Array.from({ length: games }, () => ({                         // the same games for every snake
      foods: Array.from({ length: spec.foodList }, () => gr.int(S * S)), dir: gr.int(4) }));
    const food = new Float64Array(P), fit = new Float64Array(P);
    let moves = 0;
    this.pop.forEach((g, p) => {
      let near = 0;
      for (const s of set) { const o = play(g, s.foods, s.dir, moveCap); food[p] += o.food; near += o.near; moves += o.moves; }
      food[p] /= games;
      fit[p] = food[p] + 0.002 * near / games;                     // the small second term only orders snakes
    });                                                            // that have not found any food yet
    const order = Array.from({ length: P }, (_, i) => i).sort((a, b) => fit[b] - fit[a] || a - b);
    const best = food[order[0]], average = food.reduce((a, b) => a + b, 0) / P;
    const el = order.slice(0, kept).map(i => this.pop[i]), r = this.r;
    const kids = Array.from({ length: P - kept }, (): Genome => {
      const a = el[r.int(kept)], b = el[r.int(kept)];                // each number from one of two kept parents
      const pick = <T,>(x: T, y: T) => r.next() < 0.5 ? x : y;
      const wire = (x: number, y: number, mask: number) => (r.next() < mutation ? r.wire() : pick(x, y)) * mask;
      const jolt = () => r.next() < 0.2 ? 0.15 * r.gauss() : 0;    // 1 number in 5 is nudged
      return {
        win: rows(H, E, (i, e) => wire(a.win[i][e], b.win[i][e], MASK_IN[i][e])),
        wrec: rows(H, H, (i, k) => wire(a.wrec[i][k], b.wrec[i][k], MASK_REC[i][k])),
        thr: Float64Array.from({ length: H }, (_, i) => Math.min(20, Math.max(0.05, pick(a.thr[i], b.thr[i]) * Math.exp(jolt())))),
        bias: Float64Array.from({ length: H }, (_, i) => pick(a.bias[i], b.bias[i]) + jolt()),
      };
    });
    this.pop = [...el, ...kids];
    return { generation: ++this.generation, best, average, moves, ms: performance.now() - t0, brain: el[0] };
  }
}

/** The messages between the page and the evolution (a Web Worker, see evolve.worker.ts). `run` numbers the run, so
 *  the page can drop an answer that arrives after a Reset. */
export type Request = { type: "reset"; run: number; config: Config } | { type: "step"; run: number };
export type Reply = Generation & { run: number };
export function serve(post: (reply: Reply) => void) {
  let evo: Evolution | null = null, run = -1;
  return (m: Request) => {
    if (m.type === "reset") { evo = new Evolution(m.config); run = m.run; }
    else if (evo && m.run === run) post({ ...evo.step(), run });
  };
}

/** Ticks per move and weight scales are the game's, shared with the evolved brain of lesson 1. */
export const TICKS = BRAIN.ticks;
