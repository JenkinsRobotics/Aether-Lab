import { expect, test } from "vitest";
import { Board, replay, type BoardData, type Recording } from "../kit/board";
import data from "./resonator.json";
import recorded from "./resonator.replay.json";
import { pulseAt } from "./resonatorSim";

// The app's boards must reproduce the REAL neuron for every tuning the lesson offers, at a pulse gap that makes the
// reader fire and at one that does not (labs/perceptron/ep01_capacitor_resonator/export_lesson.py).
test("the resonator's loop and reader replay the real neuron", () => {
  expect(recorded.runs.length).toBe(data.tunings.length);
  data.tunings.forEach((t, i) => {
    expect(recorded.runs[i].map(r => r.fired)).toEqual([true, false]);
    for (const run of recorded.runs[i]) {
      expect(replay(t.ring as BoardData, run.ring as Recording)).toBeLessThan(1e-9);
      expect(replay(t.read as BoardData, run.read as Recording)).toBeLessThan(1e-9);
    }
  });
});

// The lesson's own loop: the pulses it builds from the gap, the loop feeding the reader inside one tick.
test("the lesson's pulse train gives the real neuron's answer", () => {
  data.tunings.forEach((t, i) => recorded.runs[i].forEach(run => {
    const ring = new Board(t.ring as BoardData), read = new Board(t.read as BoardData), gap = Math.round(run.gap_ms / data.tick_ms);
    let fired = false;
    run.ring.x.forEach((x, k) => {
      const mine = pulseAt(k, gap, t.pulse, data.start_ticks, data.pulse_ticks);
      expect(mine).toBeCloseTo(x[0], 12);
      fired = read.tick([...ring.tick([mine])])[0] > 0 || fired;
    });
    expect(fired).toBe(run.fired);
  }));
});
