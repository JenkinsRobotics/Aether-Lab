import { expect, test } from "vitest";
import { Board, replay, type BoardData, type Recording } from "../kit/board";
import data from "./loopmemory.json";
import recorded from "./loopmemory.replay.json";

const BOARD = data.board as BoardData;

// The app's board must reproduce the REAL neuron tick for tick: a write of 1 and a write of 0, each read on all four
// A, B inputs, and writes that are too short and just long enough (labs/perceptron/ep02_loop_memory/export_lesson.py).
test("the loop memory's board replays the real neuron", () => {
  expect(replay(BOARD, recorded.writes as Recording)).toBeLessThan(1e-9);
  expect(replay(BOARD, recorded.short as Recording)).toBeLessThan(1e-9);
});

// The same thing the lesson shows: the loop stays on after the write pulse ends, and a pulse that is too short stores nothing.
test("the app's copy holds the bit as the real neuron did", () => {
  const b = new Board(BOARD), on: number[] = [];
  recorded.short.x.forEach(x => on.push(b.tick(x)[0] > 0 ? 1 : 0));
  const held = [250, 600, 950].map(t => +(on.slice(t, t + 100).reduce((a, v) => a + v, 0) > 50));
  expect(held).toEqual(recorded.short_held);
  expect(held).toEqual([0, 1, 0]);
});
