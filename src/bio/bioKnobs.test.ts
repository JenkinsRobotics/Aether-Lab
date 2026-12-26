import { expect, test } from "vitest";
import { Train, replayPerceptron, type PerceptronRec } from "../kit/bio";
import { SETTINGS, confirmed, matchesStatic, neuron, viewOf, type View } from "./bioKnobs";
import data from "./bioKnobs.json";
import recs from "./bioKnobs.rec.json";

// Recordings of the REAL neuron at several knob settings (labs/bio-perceptron/ep11_knobs/export_lesson.py).
for (const [name, r] of Object.entries(recs)) {
  const rec = r as unknown as PerceptronRec & { view: View };
  test(`the kit's neuron replays the real one: ${name}`, () => {
    const got = replayPerceptron(rec);
    expect(got.spikes).toBe(0);
    expect(got.volts).toBeLessThan(1e-6);
  });
  test(`the lesson's own neuron for these knobs is that neuron: ${name}`, () => {
    const { unit, dt, hz } = neuron(rec.view), train = new Train(rec.start[0]), want = new Set(rec.up), up: number[] = [];
    expect(dt).toBeCloseTo(rec.dt, 12);
    expect(unit.q).toBeCloseTo(rec.q, 12);
    expect(hz).toBeCloseTo((rec.parts[0][1] as number[])[0], 12);
    expect([rec.V0, rec.n0]).toEqual(data.rest);
    let worst = 0;
    for (let t = 0; t < rec.steps; t++) {
      if (unit.step([train.tick(hz, dt)])) up.push(t);
      if ((t + 1) % rec.every === 0) worst = Math.max(worst, Math.abs(unit.V - rec.V[(t + 1) / rec.every - 1]), Math.abs(unit.I - rec.I[(t + 1) / rec.every - 1]));
    }
    expect(up).toEqual([...want]);
    expect(worst).toBeLessThan(1e-6);
  });
}

test("every measured setting loads a live view inside the sliders' range", () => {
  for (const s of SETTINGS) {
    const v = viewOf(s);
    expect(v.tau_s).toBeGreaterThanOrEqual(5); expect(v.tau_s).toBeLessThanOrEqual(80);
    expect(v.tau_n).toBeGreaterThanOrEqual(0.5); expect(v.tau_n).toBeLessThanOrEqual(4);
    expect(v.hz).toBeGreaterThan(0); expect(v.hz).toBeLessThanOrEqual(400);
  }
});

test("the challenge can be passed from the measured numbers", () => {
  expect(SETTINGS.filter(matchesStatic).map(s => s.name)).toContain(data.confirm.name);
  expect(matchesStatic(SETTINGS[0])).toBe(false);
  expect(["level", "ahead", "behind"]).toContain(confirmed().verdict);
});
