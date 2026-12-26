import { expect, test } from "vitest";
import { replayCurrent, type CurrentRec } from "../kit/bio";
import { DT, TEST, TOGGLE, TwoState, edges, memory, toggleStarts, toggleStops, type Kind } from "./twoState";
import data from "./twoState.json";
import recs from "./twoState.rec.json";

// Recordings of the REAL membrane at the two-state setting (labs/bio-perceptron/ep07_two_state_neuron/export_lesson.py).
for (const [name, raw] of Object.entries(recs)) {
  const rec = raw as unknown as CurrentRec & { rest_at: number };
  test(`the membrane replays the real one: ${name}`, () => {
    const r = replayCurrent(rec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
  test(`the lesson's live neuron, pulsed at the same moments, fires on the same steps: ${name}`, () => {
    const hold = rec.I[0][0], cell = new TwoState(data.knobs.tau_n, [rec.V0, rec.n0]), up: number[] = [];
    const starts = new Map<number, [number, number]>();                // step -> [amp, steps]: where the recorded input leaves `hold`
    let t = 0;
    for (const [v, k] of rec.I) { if (v !== hold) starts.set(t, [v - hold, k]); t += k; }
    for (let s = 0; s < rec.steps; s++) {
      const p = starts.get(s);
      if (p) cell.pulse(p[0], p[1] * DT);
      if (cell.step(hold)) up.push(s);
    }
    expect(up).toEqual(rec.up);
  });
}

test("the memory test gives the episode's answer at every one of its holding currents (results.json, Part A)", () => {
  const kinds = data.A.hold.map(h => memory(h).kind);
  expect(kinds).toEqual(data.A.kind);
  const band = data.A.hold.filter((_, i) => kinds[i] === "memory");
  expect([Math.min(...band), Math.max(...band)]).toEqual(data.A.band);
  const found = edges(Object.fromEntries(data.A.hold.map((h, i) => [h, kinds[i] as Kind])));
  expect(found.low![1]).toBe(data.A.band[0]);                          // the challenge's edges are the band's edges
  expect(found.high![0]).toBe(data.A.band[1]);
  expect(edges({ 0: "always silent", 2: "memory", 6: "always firing" })).toEqual({});   // too far apart to count
});

test("set and reset in the middle of the band: the episode's spike counts (Part B)", () => {
  const m = memory(data.B.hold, undefined, data.B.rest as [number, number]);
  expect([m.before, m.on, m.off]).toEqual([data.B.spikes_before, data.B.spikes_after_set_500ms, data.B.spikes_after_reset]);
  expect(TEST.reset_ms - TEST.set_ms).toBe(500);
});

test("the toggle pulse stops the firing neuron at the same arrival times as in the episode (Part C)", () => {
  expect(data.C.stops.map((_, b) => toggleStops(b))).toEqual(data.C.stops);
  expect(toggleStarts()).toBe(data.C.starts_from_rest);
  expect(TOGGLE.amp).toBe(40);
});
