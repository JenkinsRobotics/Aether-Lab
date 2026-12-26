import { expect, test } from "vitest";
import { DEFAULTS, Evolution, MASK_IN, MASK_REC, SPEC, play, serve, type Genome, type Reply } from "./evolve";
import { BRAIN, Brain, Game, H, INTER, COMMAND, MOTOR, E } from "./worm";

const TINY = { population: 16, kept: 4, games: 2, moveCap: 300 };
const flat = (g: Genome) => [...g.win.flatMap(r => [...r]), ...g.wrec.flatMap(r => [...r]), ...g.thr, ...g.bias];

test("the same seed gives the same run; another seed gives another", () => {
  const run = (seed: number) => {
    const evo = new Evolution({ ...TINY, seed }), gens = [1, 2, 3, 4].map(() => evo.step());
    return { scores: gens.map(g => [g.best, g.average, g.moves]), pop: evo.pop.map(flat) };
  };
  const a = run(5), b = run(5), c = run(6);
  expect(a).toEqual(b);
  expect(c.pop).not.toEqual(a.pop);
});

test("a few generations run on a tiny population and keep the best snakes", () => {
  const evo = new Evolution({ ...TINY, seed: 1 });
  let bestYet = -1;
  for (let i = 1; i <= 6; i++) {
    const before = evo.pop, g = evo.step();
    expect(g.generation).toBe(i);
    expect(Number.isFinite(g.best) && Number.isFinite(g.average)).toBe(true);
    expect(g.best).toBeGreaterThanOrEqual(0);
    expect(g.moves).toBeGreaterThan(0);
    expect(evo.pop.length).toBe(TINY.population);
    expect(evo.pop[0]).toBe(g.brain);                                        // the best snake is kept, unchanged
    for (const kept of evo.pop.slice(0, TINY.kept)) expect(before).toContain(kept);
    bestYet = Math.max(bestYet, g.best);
  }
  expect(bestYet).toBeGreaterThanOrEqual(0);
});

test("no wire ever appears outside the worm's wiring mask", () => {
  const evo = new Evolution({ ...TINY, seed: 2, mutation: 0.5 });             // heavy mutation, to try hard to break it
  for (let i = 0; i < 5; i++) evo.step();
  let wires = 0;
  for (const g of evo.pop) {
    for (let i = 0; i < H; i++) {
      for (let e = 0; e < E; e++) { expect([-1, 0, 1]).toContain(g.win[i][e]); if (!MASK_IN[i][e]) expect(g.win[i][e]).toBe(0); else wires += Math.abs(g.win[i][e]); }
      for (let k = 0; k < H; k++) { expect([-1, 0, 1]).toContain(g.wrec[i][k]); if (!MASK_REC[i][k]) expect(g.wrec[i][k]).toBe(0); else wires += Math.abs(g.wrec[i][k]); }
      expect(g.thr[i]).toBeGreaterThanOrEqual(0.05); expect(g.thr[i]).toBeLessThanOrEqual(20);
    }
  }
  expect(wires).toBeGreaterThan(0);
});

test("the mask from Python is the worm layout: senses -> inter -> command (a loop) -> motor", () => {
  for (let i = 0; i < H; i++) {
    for (let e = 0; e < E; e++) expect(MASK_IN[i][e]).toBe(i < INTER ? 1 : 0);
    for (let k = 0; k < H; k++) expect(MASK_REC[i][k]).toBe(
      i >= INTER && i < MOTOR ? (k < INTER + COMMAND ? 1 : 0) : i === MOTOR ? (k >= INTER && k < MOTOR ? 1 : 0) : 0);
  }
  expect(DEFAULTS).toMatchObject({ population: 128, kept: 16, games: 8, moveCap: 2000, mutation: 0.03 });
  expect(SPEC.leak).toBe(BRAIN.leak[0]);                                      // "instant": the leak the evolved brain has
});

// The evolution scores snakes with play(). It must be the tested game and neuron: given the brain evolved in Python,
// play() has to reach the score of the game the REAL neuron played (brain.json's reference game).
test("play() replays the real Python neuron's game", () => {
  const ref = BRAIN.reference;
  const g: Genome = { win: BRAIN.win.map(r => Int8Array.from(r)), wrec: BRAIN.wrec.map(r => Int8Array.from(r)), thr: Float64Array.from(BRAIN.thr), bias: Float64Array.from(BRAIN.bias) };
  const out = play(g, ref.foods, ref.startDir, 1e9);
  expect(out.food).toBe(ref.food);
  expect(out.moves).toBe(ref.moves);
  const capped = play(g, ref.foods, ref.startDir, 50);                        // the move cap stops a game early
  expect(capped.moves).toBe(50);
});

test("a brain given its weights plays like the built-in one", () => {
  const ref = BRAIN.reference, game = new Game(ref.foods, ref.startDir), brain = new Brain({ ...BRAIN }), turns: number[] = [];
  while (game.alive) { const turn = brain.move(game.senses()); turns.push(turn); game.step(turn); }
  expect(turns).toEqual(ref.turns);
});

test("the worker protocol: reset, step, and answers to an old run are dropped", () => {
  const got: Reply[] = [], handle = serve(r => got.push(r));
  handle({ type: "step", run: 1 });                                           // nothing to step yet
  handle({ type: "reset", run: 1, config: { ...DEFAULTS, ...TINY, seed: 3 } });
  handle({ type: "step", run: 1 }); handle({ type: "step", run: 1 });
  handle({ type: "step", run: 0 });                                           // an old run: ignored
  expect(got.map(r => [r.run, r.generation])).toEqual([[1, 1], [1, 2]]);
  const direct = new Evolution({ ...TINY, seed: 3 });
  expect(got.map(r => r.best)).toEqual([direct.step().best, direct.step().best]);
});
