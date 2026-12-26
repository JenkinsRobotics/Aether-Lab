import { expect, test } from "vitest";
import data from "./monitors.json";
import rec from "./monitors.replay.json";
import { driveAt, inStep, Monitors, rises } from "./monitorsSim";

const worst = (b: { z: Float64Array; v: Float64Array }, r: { z: number[][]; v: number[][] }, t: number) =>
  Math.max(...Array.from(b.z, (z, i) => Math.abs(z - r.z[t][i])), ...Array.from(b.v, (v, i) => Math.abs(v - r.v[t][i])));

// The app's copy must reproduce the REAL neurons tick for tick through four of monitors.py's states: the 8 watched
// neurons, the amount and together monitors, and the 5-neuron beat resonator (labs/perceptron/ep06_monitors/export_lesson.py).
test("the watched neurons and all three monitors replay the real neurons", () => {
  const m = new Monitors(), tog: number[] = [], beat: number[] = [], amount: number[] = [], count: number[] = [];
  let off = 0;
  rec.drive.forEach((x, t) => {
    m.tick(x);
    expect(Array.from(m.pop.z)).toEqual(rec.pop.z[t]);              // spikes: exact
    expect(m.together.z[0]).toBe(rec.together.z[t][0]);
    expect(m.beat.z[0]).toBe(rec.beat.z[t][0]);
    off = Math.max(off, worst(m.pop, rec.pop, t), worst(m.amount, rec.amount, t), worst(m.together, rec.together, t), worst(m.ring, rec.ring, t), worst(m.beat, rec.beat, t));
    tog.push(m.together.z[0]); beat.push(m.beat.z[0]); amount.push(m.amount.z[0]); count.push(m.count);
  });
  expect(off).toBeLessThan(1e-9);
  rec.starts.forEach((s, i) => {                                    // the lesson's measurements = Python's, per state
    const cut = (v: number[]) => v.slice(s, s + rec.len);
    expect(rises(cut(tog))).toBe(rec.together_rises[i]);
    expect(rises(cut(beat))).toBe(rec.beat_rises[i]);
    expect(Math.abs(cut(amount).reduce((a, v) => a + v, 0) / rec.len - rec.amount_mean[i])).toBeLessThan(1e-6);
    expect(Math.abs(inStep(cut(count)) - rec.in_step[i])).toBeLessThan(1e-6);
  });
});

// The lesson's switches make the watched neurons' inputs the way monitors.py's drives() makes its states.
test("the lesson's inputs are monitors.py's states", () => {
  const cases = [{ on: 3, level: data.slow, late: data.late }, { on: 8, level: data.slow, late: data.late }, { on: 8, level: data.slow, late: 0 }, { on: 8, level: data.fast, late: 0 }];
  cases.forEach((c, i) => {
    for (let t = 0; t < rec.len; t++) for (let k = 0; k < 8; k++)
      expect(Math.abs(driveAt(k, t, k < c.on, c.level, c.late) - rec.drive[rec.starts[i] + t][k])).toBeLessThan(1e-12);
  });
});
