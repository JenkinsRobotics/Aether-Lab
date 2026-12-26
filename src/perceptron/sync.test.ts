import { expect, test } from "vitest";
import { Board, type BoardData } from "../kit/board";
import data from "./sync.json";
import replay from "./sync.replay.json";
import { scaled, tickSync, togetherAB } from "./syncSim";

// The app's copy must reproduce the REAL neuron tick for tick: 1,000 ticks per run, the pacemaker cut off and then
// connected, both reset rules (labs/perceptron/ep05_sync/export_lesson.py).
test("the sync board replays the real neuron, in both reset settings", () => {
  for (const run of replay.runs) {
    const d = scaled(data[run.reset as "subtract" | "empty"] as BoardData, run.strength);
    expect(d.wrec.flat().every((w, i) => Math.abs(w - run.board.wrec.flat()[i]) < 1e-12)).toBe(true); // the slider's scale = Python's
    const b = new Board(d), trains: number[][] = d.names.map(() => []);
    let worst = 0;
    run.z.forEach((z, t) => {
      tickSync(b, data.drive, run.own, t >= run.on);
      for (let i = 0; i < 9; i++) {
        expect(b.z[i]).toBe(z[i]);                                   // spikes: exact
        worst = Math.max(worst, Math.abs(b.v[i] - run.v[t][i]));
        if (t >= run.measure_from) trains[i].push(b.z[i]);
      }
    });
    expect(worst).toBeLessThan(1e-9);
    expect(Math.abs(togetherAB(trains) - run.together)).toBeLessThan(1e-6); // the "fire together" share = sync.py's
  }
});
