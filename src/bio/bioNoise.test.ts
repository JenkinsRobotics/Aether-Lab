import { expect, test } from "vitest";
import { COLS, Random, TABLE, holds, noiseAmp, replayNoisy, xorScore, type NoisyRec } from "./bioNoise";
import data from "./bioNoise.json";
import recs from "./bioNoise.rec.json";

// Recordings of the REAL neuron run through episode 10's own noise (labs/bio-perceptron/ep10_noise/export_lesson.py).
// Each carries the random samples Python drew; the app's copy is given the same samples.
for (const [name, r] of Object.entries(recs)) {
  const rec = r as unknown as NoisyRec;
  test(`the noisy neuron replays the real one: ${name}`, () => {
    const got = replayNoisy(rec);
    expect(got.spikes).toBe(0);
    expect(got.volts).toBeLessThan(1e-6);
    if (rec.fires !== null) expect(got.fires).toBe(rec.fires);
  });
}

test("the recordings use noise: the same run without it gives different spikes", () => {
  const rec = recs["XOR neuron, one on, membrane noise 2"] as unknown as NoisyRec;
  expect(replayNoisy({ ...rec, s: 0 }).spikes).toBeGreaterThan(0);
});

test("the seeded generator: same seed, same numbers; normal samples have mean 0 and size 1", () => {
  const a = new Random(7), b = new Random(7), n = 20000;
  let sum = 0, sq = 0;
  for (let i = 0; i < n; i++) { const v = a.normal(); expect(v).toBe(b.normal()); sum += v; sq += v * v; }
  expect(Math.abs(sum / n)).toBeLessThan(0.03);
  expect(Math.abs(sq / n - 1)).toBeLessThan(0.05);
  expect(noiseAmp(2, 0.05)).toBeCloseTo(2 * Math.sqrt(20), 12);
});

test("without noise the one-neuron XOR is right at every timing, as the episode measured", () => {
  const quiet = TABLE.find(r => r.label === data.xor_row)!.values[COLS.findIndex(c => c.s === 0)];
  expect(quiet).toBe(100);
  expect(xorScore(0, false, new Random(3), 5).right).toBe(5);
});

test("the challenge's sorting rule gives both kinds of answer", () => {
  const sort = TABLE.filter(r => r.sort);
  expect(sort.length).toBe(10);
  expect(sort.filter(holds).length).toBeGreaterThan(2);
  expect(sort.filter(r => !holds(r)).length).toBeGreaterThan(2);
});
