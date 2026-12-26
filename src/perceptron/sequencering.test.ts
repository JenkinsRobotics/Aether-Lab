import { expect, test } from "vitest";
import { Board, replay, type BoardData, type Recording } from "../kit/board";
import data from "./sequencering.json";
import recorded from "./sequencering.replay.json";
import { Pulser, StepWatcher } from "./sequenceRingSim";

const BOARD = data.board as BoardData;

// The app's board must reproduce the REAL neuron tick for tick through forwards, hold, backwards and forwards slowly
// (labs/perceptron/ep03_sequence_ring/export_lesson.py, which also checks the recording against the episode's run()).
test("the sequence ring's board replays the real neuron", () => {
  expect(replay(BOARD, recorded.run as Recording)).toBeLessThan(1e-9);
});

// The lesson's own loop: its pulse trains, its board and its step reader give the order the Python run measured.
test("the lesson's pulse trains and step reader match the Python run", () => {
  const b = new Board(BOARD), fwd = new Pulser(), rev = new Pulser(), stage = data.stages.map(s => BOARD.names.indexOf(s));
  let t = 0;
  recorded.plan.forEach(([ticks, f, r], i) => {
    const watch = new StepWatcher(data.stages.length);
    let order = "";
    for (let k = 0; k < ticks; k++, t++) {
      const x = [t < data.start_ticks ? 1 : 0, fwd.next(f), rev.next(r)];
      expect(x).toEqual(recorded.run.x[t]);
      const z = b.tick(x), step = watch.push(stage.map(n => z[n] > 0));
      if (step >= 0) order += data.stages[step];
    }
    expect(order).toBe(recorded.orders[i]);
  });
});
