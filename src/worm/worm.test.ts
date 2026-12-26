import { expect, test } from "vitest";
import { BRAIN, Brain, Game } from "./worm";

// The app's copy of the neuron and the game must replay, turn for turn, a whole game that the REAL Universal
// neuron played in Python (labs/games-worm/ep01_snake/export_brain.py). If the two ever differ, this fails.
test("the browser brain replays the real neuron's game exactly", () => {
  const ref = BRAIN.reference, game = new Game(ref.foods, ref.startDir), brain = new Brain(), turns: number[] = [];
  while (game.alive) { const turn = brain.move(game.senses()); turns.push(turn); game.step(turn); }
  expect(turns).toEqual(ref.turns);
  expect(game.score).toBe(ref.food);
  expect(game.moves).toBe(ref.moves);
});

test("a neuron switched off sends 0", () => {
  const brain = new Brain(), game = new Game(BRAIN.reference.foods, BRAIN.reference.startDir);
  const off = new Set(Array.from({ length: BRAIN.thr.length }, (_, i) => i));
  expect(brain.move(game.senses(), off)).toBe(0);
});
