import { expect, test } from "vitest";
import { POINTS, START, accuracy } from "./neuron";

test("the lesson starts unsolved and is solvable", () => {
  expect(accuracy(START, POINTS)).toBeLessThan(1);
  expect(accuracy({ w1: -1, w2: 1, b: 0 }, POINTS)).toBe(1);
});

import { POINTS as PTS, accuracy as acc, through } from "./neuron";
test("a line drawn between the two groups separates every point, whichever way it is drawn", () => {
  for (const [a, b] of [[{ x: -0.9, y: -0.75 }, { x: 0.9, y: 0.95 }], [{ x: 0.9, y: 0.95 }, { x: -0.9, y: -0.75 }]]) {
    const n = through(a, b, PTS)!;
    expect(acc(n, PTS)).toBe(1);
    expect(Math.max(Math.abs(n.w1), Math.abs(n.w2))).toBeCloseTo(1);
    expect(n.w1 * a.x + n.w2 * a.y + n.b).toBeCloseTo(0); // the line passes through what was drawn
    expect(n.w1 * b.x + n.w2 * b.y + n.b).toBeCloseTo(0);
  }
  expect(through({ x: 0, y: 0 }, { x: 0.001, y: 0 }, PTS)).toBeNull(); // a click is not a line
});
