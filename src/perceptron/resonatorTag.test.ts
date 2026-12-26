import { expect, test } from "vitest";
import { replay, type BoardData } from "../kit/board";
import data from "./resonatorTag.json";
import rec from "./resonatorTag.replay.json";
import { play, pulseOn, pushes, TICKS } from "./resonatorTagSim";

// One real capacitor resonator, tick for tick, on its own memory at the right beat (it fires) and at the wrong beat
// (it stays quiet): the ring's 4 neurons and the reader (labs/perceptron/ep07_resonator_tag/export_lesson.py).
test("the tag's ring and reader replay the real neurons", () => {
  for (const tr of rec.traces) {
    expect(tr.x.length).toBe(TICKS);
    tr.x.forEach((x, t) => expect(x !== 0).toBe(pulseOn(t, tr.gap_ms)));          // the app's pulse times = Python's
    expect(replay(data.ring as BoardData, { x: tr.x.map(x => [x]), ...tr.ring })).toBeLessThan(1e-9);
    expect(replay(data.beat as BoardData, { x: tr.ring.z, ...tr.beat })).toBeLessThan(1e-9);
  }
});

// 128 cues through the real resonators (8 memories x exact, 1 to 4 bits off, three wrong beats; tolerance 0 and 2):
// the app must give the same push on every tag, and the same tags must fire.
test("the same tags fire as in Python, for every recorded cue", () => {
  expect(rec.cases.length).toBe(128);
  for (const c of rec.cases) {
    pushes(c.cue, c.tol).forEach((p, j) => expect(Math.abs(p - c.push[j])).toBeLessThan(1e-9));
    expect(play(c.cue, c.gap_ms, c.tol)).toEqual(c.fired);
  }
});
