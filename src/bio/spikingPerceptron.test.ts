import { expect, test } from "vitest";
import { BioNeuron, replayPerceptron, type PerceptronRec } from "../kit/bio";
import data from "./spikingPerceptron.json";
import recs from "./spikingPerceptron.rec.json";

// The app's trains, synapse and membrane must reproduce the REAL spiking perceptron for every recorded setup
// (labs/bio-perceptron/ep01_spiking_perceptron/export_lesson.py): input spikes and output spikes exact, volts 1e-6.
for (const [name, rec] of Object.entries(recs)) {
  test(`the spiking perceptron replays the real one: ${name}`, () => {
    const r = replayPerceptron(rec as unknown as PerceptronRec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
}

test("the lesson starts the membrane at the real resting state", () => {
  const [V, n] = new BioNeuron().rest();
  expect(V).toBeCloseTo(data.rest[0], 9);
  expect(n).toBeCloseTo(data.rest[1], 9);
});
