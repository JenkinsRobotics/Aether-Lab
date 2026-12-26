import { expect, test } from "vitest";
import { replay, type BoardData, type Recording } from "../kit/board";
import data from "./selector.json";

// The app's board must reproduce the REAL neuron's recording for all 8 input patterns, 100 ticks each
// (labs/perceptron/ep04_selector/export_lesson.py).
test("the selector's boards replay the real neuron", () => {
  for (const run of data.runs) {
    expect(replay(data.count as BoardData, run.count as Recording)).toBeLessThan(1e-9);
    expect(replay(data.read as BoardData, run.read as Recording)).toBeLessThan(1e-9);
  }
});
