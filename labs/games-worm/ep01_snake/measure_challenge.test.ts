// Measures the lesson's challenge by running the browser evolution itself (src/worm/evolve.ts) at the Python run's
// settings: for each seed, the first generation whose best snake averages TARGET food or more.
// Writes src/worm/challenge.json, which the lesson shows. Skipped in the normal test run (it takes about a minute):
//
//     MEASURE=1 npx vitest run labs/games-worm/ep01_snake/measure_challenge
import { writeFileSync } from "node:fs";
import { expect, test } from "vitest";
import { DEFAULTS, Evolution } from "../../../src/worm/evolve";

const TARGET = 20, LIMIT = 10, SEEDS = Array.from({ length: 12 }, (_, i) => i), GIVE_UP = 40;

test.skipIf(!process.env.MEASURE)("measure the challenge", () => {
  let ms = 0, generations = 0;
  const first = SEEDS.map(seed => {
    const evo = new Evolution({ seed });
    for (let i = 0; i < GIVE_UP; i++) { const g = evo.step(); ms += g.ms; generations++; if (g.best >= TARGET) return g.generation; }
    return null;
  });
  const reached = first.filter((g): g is number => g !== null && g <= LIMIT);
  writeFileSync(new URL("../../../src/worm/challenge.json", import.meta.url), JSON.stringify({
    target: TARGET, limit: LIMIT, settings: DEFAULTS, seeds: SEEDS, firstGeneration: first,
    reachedInLimit: reached.length, slowest: Math.max(...first.map(g => g ?? GIVE_UP + 1)), fastest: Math.min(...first.map(g => g ?? GIVE_UP + 1)),
  }));
  console.log("first generation at", TARGET, "food, per seed:", first.join(" "), "| mean", (ms / generations).toFixed(0), "ms per generation over", generations, "generations");
  expect(first.length).toBe(SEEDS.length);
}, 900_000);
