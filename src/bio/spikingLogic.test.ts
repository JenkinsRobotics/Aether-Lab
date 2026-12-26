import { expect, test } from "vitest";
import { replayPerceptron, startOf, type PerceptronRec } from "../kit/bio";
import { fires, truthTable } from "./spikingLogic";
import recs from "./spikingLogic.rec.json";

// What the REAL neuron did (labs/bio-perceptron/ep02_spiking_logic/export_lesson.py), reproduced by the app's copy.
for (const [name, rec] of Object.entries(recs.runs)) {
  test(`the neuron replays the real one: ${name}`, () => {
    const r = replayPerceptron(rec as unknown as PerceptronRec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
}

test("the truth table matches the real neuron at every recorded synapse strength and input timing", () => {
  for (const t of recs.tables) expect(truthTable(t.q, t.start), `strength ${t.q}, timing ${t.start}`).toEqual(t.fires);
});

test("three inputs: the same answers as the real neuron for all 8 patterns", () => {
  for (const t of recs.three) expect(t.rows.map(row => fires(row, t.q, [0, 1, 2].map(startOf)))).toEqual(t.fires);
});
