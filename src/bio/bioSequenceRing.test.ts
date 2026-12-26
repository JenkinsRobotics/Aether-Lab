import { expect, test } from "vitest";
import { DT, N, Ring, Stretch, Visits, dialRun, inOrder, playedBoth } from "./bioSequenceRing";
import data from "./bioSequenceRing.json";
import rec from "./bioSequenceRing.rec.json";

// The REAL ring ran Part A's whole command plan (labs/bio-perceptron/ep05_sequence_ring/export_lesson.py). The app's
// copy must fire every controller spike and every ring spike on the same step, with the same voltages.
test("the ring replays the real one through the whole command plan, and reads the same order and speed", () => {
  const ring = new Ring(), ext: number[][] = [[], [], []], up: number[][] = Array.from({ length: N }, () => []);
  let worst = 0;
  for (const part of data.plan) {
    const v = new Visits(), from = ring.t;
    let ctrl = 0;
    for (let k = 0; k < Math.trunc(part.ms / DT); k++) {
      const t = ring.t;
      ring.step(part.fwd, part.rev);
      if (data.start.includes(t)) ext[0].push(t);
      for (let c = 0; c < 2; c++) if (ring.ctrl.up[c]) { ext[c + 1].push(t); ctrl++; }
      for (let i = 0; i < N; i++) if (ring.body.up[i]) up[i].push(t);
      v.push(ring.body.up);
      if ((t + 1) % rec.every === 0) {
        const k = (t + 1) / rec.every - 1;
        for (let i = 0; i < N; i++) worst = Math.max(worst, Math.abs(ring.body.V[i] - rec.V[k][i]), Math.abs(ring.body.n[i] - rec.n[k][i]));
      }
    }
    expect(v.order, part.label).toBe(part.order);                                  // results.json, Part A
    expect(ctrl / ((ring.t - from) * DT) * 1000, part.label).toBeCloseTo(part.controller_hz, 9);
    if (part.ms_per_step === null) expect(v.msPerStep === null || v.seq.length <= 2).toBe(true);
    else expect(v.msPerStep).toBeCloseTo(part.ms_per_step, 9);
  }
  expect(ring.t).toBe(rec.steps);
  expect(ext).toEqual(rec.ext);
  expect(up).toEqual(rec.up);
  expect(worst).toBeLessThan(1e-6);
});

test("the speed dial gives the episode's results.json at every setting, including where it breaks", () => {
  for (const d of data.dial) {
    const r = dialRun(d.current), v = r.visits;
    expect(r.hz, `${d.current}`).toBeCloseTo(d.controller_hz, 9);
    expect(inOrder(v.order, 1), `${d.current}`).toBe(d.in_order);
    expect(v.seq.length - 1).toBe(d.steps);
    if (d.ms_per_step === null) expect(v.msPerStep).toBeNull(); else expect(v.msPerStep).toBeCloseTo(d.ms_per_step, 9);
    expect(v.twoAtOnce).toBeCloseTo(d.two_at_once, 9);
  }
});

test("the challenge can be passed: forwards and backwards at two speeds without a reset, and the broken speed does not count", () => {
  const ring = new Ring(), keys: string[] = [];
  const dial = (hz: number) => data.dial.findIndex(d => Math.round(d.controller_hz) === hz);
  const play = (dir: number, d: number, ms: number) => {
    const st = new Stretch(dir, d), c = data.dial[d].current;
    for (let t = 0; t < ms / DT; t++) { ring.step(dir > 0 ? c : 0, dir < 0 ? c : 0); st.push(ring.body.up); }
    if (st.played) keys.push(`${dir}:${d}`);
    return st;
  };
  expect(play(1, dial(191), 500).played).toBe(true);
  expect(playedBoth(keys)).toBe(false);
  expect(play(-1, dial(191), 500).played).toBe(true);
  expect(play(-1, dial(61), 800).played).toBe(true);
  expect(play(1, dial(61), 800).played).toBe(true);
  expect(playedBoth(keys)).toBe(true);
  const hold = play(0, dial(191), 300);
  expect(hold.played).toBe(false);
  expect(hold.v.seq.length).toBeLessThanOrEqual(2);                    // it keeps its place
  for (const hz of [281, 315]) expect(play(1, dial(hz), 800).played, `${hz}`).toBe(false);   // too fast: never 4 steps in order
});
