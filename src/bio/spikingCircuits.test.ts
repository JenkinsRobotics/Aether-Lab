import { expect, test } from "vitest";
import { BioNeuron } from "../kit/bio";
import { CIRCUITS, SpikeBoard, check } from "./spikeBoard";
import data from "./spikingCircuits.json";
import recs from "./spikingCircuits.rec.json";

type Tick = { x: number[]; up: number[][]; V: number[][]; n: number[][] };
type Rec = { rows: { x: number[]; got: number[]; want: number[] }[]; ticks: Tick[]; every: number };

// The REAL SpikeBoard ran circuits.check()'s input rows for XOR and the full adder, with the settle half and without
// (labs/bio-perceptron/ep03_spiking_circuits/export_lesson.py). The app's board must fire the same spikes on the same
// steps in every tick, with the same voltages, and so give the same answers - including the wrong ones without settle.
for (const [id, both] of Object.entries(recs)) for (const [mode, raw] of Object.entries(both)) {
  const rec = raw as unknown as Rec, settle = mode === "settle", d = CIRCUITS[id];
  test(`${id}, ${mode}: every tick replays the real board`, () => {
    const board = new SpikeBoard(d);
    let worst = 0;
    for (const tick of rec.ticks) {
      board.begin(Object.fromEntries(d.inputs.map((n, i) => [n, tick.x[i]])), settle);
      board.advance(board.listenFrom);                                   // the settle half
      for (let k = 0; !board.done; k++) {
        board.advance(rec.every);
        d.names.forEach((_, i) => { worst = Math.max(worst, Math.abs(board.body.V[i] - tick.V[k][i]), Math.abs(board.body.n[i] - tick.n[k][i])); });
      }
      d.names.forEach((_, i) => expect([...board.trains[i]].flatMap((v, t) => v ? [t] : [])).toEqual(tick.up[i]));
    }
    expect(worst).toBeLessThan(1e-6);
  });
  test(`${id}, ${mode}: the check gives the real board's answers`, () => {
    const rows = check(id, settle);
    expect(rows.map(r => r.got)).toEqual(rec.rows.map(r => r.got));
    expect(rows.map(r => r.want)).toEqual(rec.rows.map(r => r.want));
    if (settle) expect(rows.every(r => r.got.join() === r.want.join())).toBe(true);
  });
}

test("the board uses the real membrane's rest and firing onset", () => {
  const cell = new BioNeuron();
  expect(cell.rest()[0]).toBeCloseTo(data.rest[0], 9);
  expect(cell.onsetCurrent()![0]).toBeCloseTo(data.onset, 9);
});
