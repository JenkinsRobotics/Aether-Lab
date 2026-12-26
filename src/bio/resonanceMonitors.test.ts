import { expect, test } from "vitest";
import { replayCurrent, type CurrentRec } from "../kit/bio";
import { CELLS, DT, MONITORS, STATES, WATCHED, Watch, measure, pulseFires, separated } from "./resonanceMonitors";
import data from "./resonanceMonitors.json";
import recs from "./resonanceMonitors.rec.json";

// Recordings of the REAL neurons (labs/bio-perceptron/ep04_resonance_monitors/export_lesson.py).
for (const [name, rec] of Object.entries(recs.pulses)) {
  test(`pulse run replays the real membrane: ${name}`, () => {
    const r = replayCurrent(rec as unknown as CurrentRec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
}

test("which pulse gaps make each cell fire: the same as the episode's results.json, at every gap", () => {
  for (const name of CELLS) expect(data.gaps.map(g => pulseFires(name, g)), name).toEqual(data.cells[name].fires);
});

test("the 8 watched neurons and the three monitors replay the real ones through all 5 states", () => {
  const w = new Watch(STATES[0]), seg = Math.trunc(data.seg_ms / DT), gap = Math.trunc(data.gap_ms / DT);
  const pop: number[][] = Array.from({ length: WATCHED }, () => []), mon = MONITORS.map(() => [] as number[]);
  let worst = 0;
  STATES.forEach((state, i) => {
    const keep = { V: w.pop.V.slice(), n: w.pop.n.slice() };            // the episode runs the states one after another,
    w.state = state; w.t = 0;                                           // without putting the neurons back at rest
    w.pop.V.set(keep.V); w.pop.n.set(keep.n);
    for (let t = 0; t < seg; t++) {
      w.step(t >= seg - gap);
      const at = i * seg + t;
      for (let k = 0; k < WATCHED; k++) if (w.pop.up[k]) pop[k].push(at);
      MONITORS.forEach((m, j) => {
        if (w.up[m]) mon[j].push(at);
        if ((at + 1) % recs.every === 0) worst = Math.max(worst, Math.abs(w.mon[m].V - recs.monitors[m].V[(at + 1) / recs.every - 1]));
      });
    }
  });
  expect(pop).toEqual(recs.pop);
  MONITORS.forEach((m, j) => expect(mon[j], m).toEqual(recs.monitors[m].up));
  expect(worst).toBeLessThan(1e-6);
});

test("the challenge can be passed: 8 out of step and 8 in step fire at the same rate, and only `together` tells them apart", () => {
  const out = measure(STATES[2]), inStep = measure(STATES[3]);
  expect(out.together).toBe(0);
  expect(inStep.together).toBeGreaterThan(0);
  expect(out.amount).toBeGreaterThan(0);
  expect(inStep.amount).toBeGreaterThan(0);
  expect(separated(out, inStep)).toBe(true);
  expect(separated(measure(STATES[1]), inStep)).toBe(false);          // 3 of 8 firing is not the same rate
});
