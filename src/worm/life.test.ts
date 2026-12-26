import { expect, test } from "vitest";
import { Brain, Game, LIFE, S, hurtRates, randomDeal, roundEven } from "./life";

// The app's copy of the game, the 19 neurons and the plastic synapses must replay, turn for turn, a whole life that
// the REAL Universal neuron lived in Python (labs/games-worm/ep03_snake_predator/export_lesson.py).
test("there is at least one brain, and a trial export carries no measured numbers", () => {
  expect(LIFE.brains.length).toBeGreaterThan(0);
  if (LIFE.trial) { expect(LIFE.brains.every(b => b.measured === undefined)).toBe(true); expect(LIFE.handRule).toBeUndefined(); }
});

for (const b of LIFE.brains) test(`${b.name}: the browser replays the real neuron's life exactly`, () => {
  const ref = b.reference, game = new Game(ref), brain = new Brain(b), turns: number[] = [];
  const checks = new Map(ref.checks.map(c => [c.move, c]));
  const check = () => {
    const c = checks.get(turns.length);
    if (!c) return;
    const x = game.senses(), learned = brain.learned();
    c.senses.forEach((v, e) => expect(x[e], `sense ${e} at move ${c.move}`).toBeCloseTo(v, 9));
    expect(game.health).toBeCloseTo(c.health, 9);
    expect(learned.sum).toBeCloseTo(c.learned, 6);
    expect(learned.abs).toBeCloseTo(c.learnedAbs, 6);
    expect(brain.changed()).toBe(c.changed);
  };
  while (game.alive && turns.length < ref.turns.length) {
    check();
    const turn = brain.move(game.senses(), game.felt);
    turns.push(turn);
    game.step(turn);
  }
  check();
  expect(turns).toEqual(ref.turns);
  expect(game.alive).toBe(ref.alive);
  expect(game.life).toBe(ref.life);
  expect(game.health).toBeCloseTo(ref.health, 9);
  expect(game.count).toEqual(ref.count);
  expect(game.hurt).toEqual(ref.hurt);
  expect(game.lived).toEqual(ref.lived);
  expect(game.length).toBe(ref.length);
});

test("the browser game replays a Python game steered by the hand rule: meals, poison, bites, bumps, past move 500", () => {
  const ref = LIFE.rulesGame, game = new Game(ref), checks = new Map(ref.checks.map(c => [c.move, c]));
  ref.turns.forEach((turn, move) => {
    const c = checks.get(move);
    if (c) {
      game.senses().forEach((v, e) => expect(v, `sense ${e} at move ${move}`).toBeCloseTo(c.senses[e], 9));
      expect(game.health).toBeCloseTo(c.health, 9);
    }
    game.step(turn);
  });
  expect(Math.min(...ref.count, ref.hurt.flat().reduce((a, v) => a + v))).toBeGreaterThan(0);
  expect(game.alive).toBe(ref.alive);
  expect(game.life).toBe(ref.life);
  expect(game.health).toBeCloseTo(ref.health, 9);
  expect(game.count).toEqual(ref.count);
  expect(game.hurt).toEqual(ref.hurt);
  expect(game.lived).toEqual(ref.lived);
  expect(game.length).toBe(ref.length);
});

test("round matches torch.round: halves go to the even number", () => {
  expect([0.5, 1.5, 2.5, -0.5, -1.5, -2.5, 0.49, 0.51, -0.51, 1.2, -1.7].map(roundEven).map(v => v + 0))
    .toEqual([0, 2, 2, 0, -2, -2, 0, 1, -1, 1, -2]);
});

test("bites per 1,000 moves are counted over the moves lived in each window", () => {
  const game = new Game(LIFE.brains[0].reference);
  game.lived = [500, 1000, 250]; game.hurt = [[5, 10], [4, 0], [1, 5]];
  const r = hurtRates(game);
  expect(r.early.bites).toBe(10); expect(r.late.bites).toBe(4); expect(r.early.bumps).toBe(20); expect(r.late.bumps).toBe(4);
  expect(r.late.moves).toBe(1250);
});

test("random lives stay inside the rules: health never above the bonus level, head on the grid, only hunger ends a life", () => {
  for (const b of LIFE.brains) for (let n = 0; n < 5; n++) {
    const game = new Game(randomDeal()), brain = new Brain(b);
    while (game.alive && game.t < 3000) {
      const before = game.health;
      game.step(brain.move(game.senses(), game.felt));
      expect(game.health).toBeLessThanOrEqual(LIFE.rules.bonusTo);
      expect(game.r >= 0 && game.r < S && game.c >= 0 && game.c < S).toBe(true);
      if (!game.alive) expect(before).toBeLessThanOrEqual(LIFE.rules.floor);   // a hurt alone cannot kill: it stops at the floor
    }
  }
});
