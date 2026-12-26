import { expect, test } from "vitest";
import { SPIKE_MV } from "../kit/bio";
import { Recorded, noiseAmp } from "./bioNoise";
import { Cell, PEAK, equation, rateAt, type Kind } from "./neuronEquations";
import data from "./equations.json";
import recs from "./equations.rec.json";

type Rec = { name: string; frac: number; steps: number; parts: number[][]; every: number; V: number[]; u: number[]; up: number[]; z: number[] };
const cellOf = (name: string) => {
  const e = data.equations.find(e => e.name === name)!;
  return { e, cell: new Cell(equation(e.kind as Kind, e.p as unknown as Record<string, number>), e.dt, e.rest as [number, number]) };
};

test("the spike voltage and the written-in peak are the episode's", () => { expect(SPIKE_MV).toBe(data.spike_mV); expect(PEAK).toBe(data.peak); });

// Recordings of the REAL Python models (labs/bio-perceptron/ep12_equations/export_lesson.py), stepped as the episode
// steps them; the noisy ones carry the random samples Python drew.
for (const [name, r] of Object.entries(recs)) {
  const rec = r as unknown as Rec;
  test(`the equation replays the Python one: ${name}`, () => {
    const { e, cell } = cellOf(rec.name), draws = new Recorded(rec.z), amp = noiseAmp(rec.frac * e.onset, e.dt, e.time);
    const I = rec.parts.flatMap(([steps, v]) => Array<number>(steps).fill(v)), up: number[] = [];
    let worst = 0;
    for (let t = 0; t < rec.steps; t++) {
      if (cell.step(I[t] + (rec.frac ? amp * draws.normal() : 0))) up.push(t);
      if ((t + 1) % rec.every === 0) { const k = (t + 1) / rec.every - 1; worst = Math.max(worst, Math.abs(cell.V - rec.V[k]), Math.abs(cell.u - rec.u[k])); }
    }
    expect(up).toEqual(rec.up);
    expect(worst).toBeLessThan(1e-6);
  });
}

test("each equation's frequency at input current 50 is the one in the episode's results.json", () => {
  const c = data.curve;
  for (const e of data.equations) expect(rateAt(cellOf(e.name).cell, c.current, c.ms * e.time, c.settle * e.time), e.name).toBeCloseTo(e.hz_at_current_50, 9);
});
