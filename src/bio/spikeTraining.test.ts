import { expect, test } from "vitest";
import { DIGITS, HIDDEN, LISTEN, OUT, Reader, W1, W2, read, score, shortestBest, winner } from "./spikeTraining";
import data from "./spikeTraining.json";
import rec from "./spikeTraining.rec.json";

// The REAL network read the first 1,000 test digits on the real membrane (run_spikes() in the episode, called by
// labs/bio-perceptron/ep06_training/export_lesson.py, which first checks the saved network against results.json).
// For each of the lesson's digits the app's copy must fire every hidden and output spike on the same step.
DIGITS.forEach((digit, d) => {
  const want = rec.digits[d];
  test(`test digit ${digit.index} (a ${digit.label}): every spike, voltage and count of the real run`, () => {
    expect(want.index).toBe(digit.index);
    const r = new Reader(digit), hidden: number[][] = Array.from({ length: HIDDEN }, () => []), out: number[][] = Array.from({ length: OUT }, () => []);
    let worst = 0;
    while (!r.done) {
      const t = r.t;
      r.step();
      for (let j = 0; j < HIDDEN; j++) if (r.hidden.up[j]) hidden[j].push(t);
      for (let o = 0; o < OUT; o++) if (r.out.up[o]) out[o].push(t);
      if (r.t % rec.every === 0) {
        const k = r.t / rec.every - 1;
        for (let j = 0; j < HIDDEN; j++) worst = Math.max(worst, Math.abs(r.hidden.V[j] - want.V1[k][j]));
        for (let o = 0; o < OUT; o++) worst = Math.max(worst, Math.abs(r.out.V[o] - want.V2[k][o]));
      }
    }
    expect(hidden).toEqual(want.hidden_up);
    expect(out).toEqual(want.out_up);
    expect(worst).toBeLessThan(1e-6);
    expect(r.counts).toEqual(want.counts);
    expect(r.eventsAt).toEqual(want.events);
    expect(r.firstMs).toBe(want.first_ms);
    expect(r.firstWho).toBe(want.first_who);
  });
});

test("the weights are −1 / 0 / +1 and the readouts follow the episode's rules", () => {
  expect(W1.length).toBe(HIDDEN * 784);
  expect(W2.length).toBe(OUT * HIDDEN);
  expect(new Set([...W1, ...W2])).toEqual(new Set([-1, 0, 1]));
  expect(winner([0, 3, 1])).toBe(1);
  expect(winner([2, 2, 0])).toBe(-1);                                  // a tie is not an answer
  expect(winner([0, 0, 0])).toBe(-1);                                  // nor is silence
  expect(Object.keys(data.measured.listen).map(Number)).toEqual(LISTEN);
});

test("the challenge has an answer: a shortest listening time that reads as many digits as the best one", () => {
  const reads = DIGITS.map(read), best = shortestBest(reads);
  const scores = LISTEN.map((_, li) => score(reads, li));
  expect(scores[best]).toBe(Math.max(...scores));
  expect(scores.slice(0, best).every(s => s < scores[best])).toBe(true);
  expect(best).toBeGreaterThan(0);                                     // listening 10 ms is not enough
  console.log("right of", DIGITS.length, "at", LISTEN.join(" / "), "ms:", scores.join(" / "), "· first spike right:", reads.filter((r, i) => r.firstWho === DIGITS[i].label).length);
});
