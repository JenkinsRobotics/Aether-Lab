import { expect, test } from "vitest";
import { Recorded } from "./bioNoise";
import { LINES, line, partA, partB, partC, run, type Spans } from "./bioLoopMemory";
import data from "./bioLoopMemory.json";
import recs from "./bioLoopMemory.rec.json";

type Rec = { s: number; steps: number; spans: Spans; x_up: number[][]; up: number[][]; every: number; V: number[][]; n: number[][]; z: number[][] };

// Recordings of the REAL neurons (labs/bio-perceptron/ep09_loop_memory/export_lesson.py): loop_memory.py's run().
for (const [name, r] of Object.entries(recs)) {
  const rec = r as unknown as Rec;
  test(`M, Y and Z replay the real ones: ${name}`, () => {
    LINES.forEach((k, i) => expect(line(rec.spans[k]), k).toEqual(rec.x_up[i]));
    let worst = 0;
    const up = run(rec.spans, rec.steps * data.dt, rec.s, new Recorded(rec.z.flat()), (t, net) => {
      if ((t + 1) % rec.every) return;
      const k = (t + 1) / rec.every - 1;
      for (let i = 0; i < 3; i++) worst = Math.max(worst, Math.abs(net.body.V[i] - rec.V[k][i]), Math.abs(net.body.n[i] - rec.n[k][i]));
    });
    expect(up).toEqual(rec.up);
    expect(worst).toBeLessThan(1e-6);
  });
}

test("Part A: all 20 writes give the rows in the episode's results.json", () => {
  const rows = partA(data.A.rows.map(r => r.write));
  expect(rows).toEqual(data.A.rows);
  expect(rows.filter(r => r.right).length).toBe(data.A.right);
});

test("Part B: holding a 1 for 5 s and then a 0, the same numbers as results.json", () => {
  const b = partB();
  expect(b.hz_while_1).toBeCloseTo(data.B.hz_while_1, 9);
  expect(b.longest_gap_ms).toBeCloseTo(data.B.longest_gap_ms, 9);
  expect(b.spikes_in_5s_after_clear).toBe(data.B.spikes_in_5s_after_clear);
});

test("Part C: writes of 1 to 8 spikes, the same answers as results.json", () => {
  for (const c of data.C) expect(partC(c.spikes), `${c.spikes} spikes`).toEqual({ set: c.set, cleared: c.cleared });
});
