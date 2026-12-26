import { expect, test } from "vitest";
import { DT, KINDS, Sync, episodeRun, inStep, sameBeat, type Third } from "./bioSync";
import data from "./bioSync.json";
import rec from "./bioSync.rec.json";

type Rec = { V: number[][][]; n: number[][][]; up: number[][][] };
const third = (kind: typeof KINDS[number], q: number): Third => ({ own: kind.own, w: kind.w, hub: kind.hub, q });

// The REAL networks (labs/bio-perceptron/ep08_sync/export_lesson.py). The app's copy must fire every spike of all 9
// neurons on the same step for 1,400 ms, with the same voltages, at the recorded synapse strengths.
for (const kind of KINDS) {
  test(`${kind.name}: every spike and voltage of the real networks`, () => {
    const r = (rec.kinds as unknown as Record<string, Rec>)[kind.name];
    rec.pick.forEach((si, p) => {
      const net = new Sync(), th = third(kind, data.strengths[si]), up: number[][] = Array.from({ length: 9 }, () => []);
      let worst = 0;
      for (let t = 0; t < Math.trunc(data.ms / DT); t++) {
        net.step(th, t * DT >= data.on_ms);
        for (let k = 0; k < 9; k++) if (net.body.up[k]) up[k].push(t);
        if ((t + 1) % rec.every === 0) {
          const i = (t + 1) / rec.every - 1;
          for (let k = 0; k < 9; k++) worst = Math.max(worst, Math.abs(net.body.V[k] - r.V[i][p][k]), Math.abs(net.body.n[k] - r.n[i][p][k]));
        }
      }
      expect(up, `strength ${th.q}`).toEqual(r.up[p]);
      expect(worst).toBeLessThan(1e-6);
    });
  });

  test(`${kind.name}: the episode's results.json at every strength (frequencies, together, chance)`, () => {
    for (const want of kind.runs) {
      const got = episodeRun(third(kind, want.strength)).reading;
      // The hub listens to the networks it drives. From strength 48 up that loop magnifies the last digit of every
      // number about tenfold each 30 ms, so no second copy of the arithmetic can keep its spikes on the same steps for
      // 1,400 ms: measured, this copy leaves the real run at 802 ms (step 16,036) at strength 48, having agreed to
      // 1e-10 mV until 600 ms. There the frequencies are held to 2 spikes and "together" to 0.05; all else is exact.
      if (kind.hub && want.strength >= 48) {
        got.hz.forEach((f, k) => expect(Math.abs(f - [...want.A_hz, ...want.B_hz, want.third_hz][k]), `strength ${want.strength}`).toBeLessThanOrEqual(2.5));
        expect(Math.abs(got.together - want.together)).toBeLessThan(0.05);
        expect(Math.abs(got.chance - want.chance)).toBeLessThan(0.01);
        continue;
      }
      expect(got.hz.slice(0, 4), `strength ${want.strength}`).toEqual(want.A_hz);
      expect(got.hz.slice(4, 8)).toEqual(want.B_hz);
      expect(got.hz[8]).toBe(want.third_hz);
      expect(Math.abs(got.together - want.together)).toBeLessThan(1e-6);
      expect(Math.abs(got.chance - want.chance)).toBeLessThan(1e-6);
    }
  });
}

test("the challenge can be passed only by the faster +1 pacemaker, as the episode found", () => {
  const best = (name: string, q: number) => episodeRun(third(KINDS.find(k => k.name === name)!, q)).reading;
  expect(inStep(best("pacemaker +1, 205 Hz", 32))).toBe(true);
  expect(inStep(best("pacemaker +1, 205 Hz", 8))).toBe(false);
  expect(inStep(best("pacemaker +1, 162 Hz", 64))).toBe(false);
  expect(inStep(best("hub", 64))).toBe(false);
  const slow = best("pacemaker -1, 138 Hz", 64);                       // one frequency, but never at the same moment
  expect(slow.together).toBeLessThan(0.1);
  expect(inStep(slow)).toBe(false);
  expect(sameBeat(best("hub", 0))).toBe(false);
});
