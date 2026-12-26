import { expect, test } from "vitest";
import { BioNeuron, SPIKE_MV, replayCurrent, replayPerceptron, type CurrentRec, type FixedPoint, type Knobs, type PerceptronRec } from "./bio";
import data from "./bio.rec.json";

// Every recording was made by the REAL Python membrane (labs/bio-perceptron/export_bio.py): steady inputs below and
// above the firing onset, pulse trains, all three integrators, the resonator setting and the two-state setting.
test("the spike voltage is the real one", () => expect(SPIKE_MV).toBe(data.spike_mV));

for (const [name, rec] of Object.entries(data.currents)) {
  test(`membrane replays the real one: ${name}`, () => {
    const r = replayCurrent(rec as unknown as CurrentRec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
}

for (const [name, rec] of Object.entries(data.perceptrons)) {
  test(`trains, synapse and membrane replay the real ones: ${name}`, () => {
    const r = replayPerceptron(rec as unknown as PerceptronRec);
    expect(r.spikes).toBe(0);
    expect(r.volts).toBeLessThan(1e-6);
  });
}

test("rest, fixed points and firing onset match the real ones", () => {
  for (const g of data.geometry) {
    const cell = new BioNeuron(g.knobs as Knobs);
    for (const [I, want] of Object.entries(g.fixed_points as unknown as Record<string, FixedPoint[]>)) {
      const got = cell.fixedPoints(Number(I));
      expect(got.map(f => f.kind)).toEqual(want.map(f => f.kind));
      got.forEach((f, i) => { expect(f.V).toBeCloseTo(want[i].V, 9); expect(f.n).toBeCloseTo(want[i].n, 9); });
    }
    const onset = cell.onsetCurrent();
    if (g.onset) { expect(onset![0]).toBeCloseTo(g.onset[0], 9); expect(onset![1]).toBeCloseTo(g.onset[1], 9); }
    else expect(onset).toBeNull();
  }
});
