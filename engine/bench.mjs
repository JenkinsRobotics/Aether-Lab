// Measure evolution speed of the WebAssembly build under Node (the same file the browser loads):
//   node engine/bench.mjs [generations] [seed] [game 0|1] [population] [kept] [games] [move cap] [plastic 1|0] [capacitor 1|0]
// Defaults are predator.py's run: 128 snakes x 8 games x at most 1,500 moves, plastic capacitor brains.
// The native twin is `cargo run --release --example bench`; both print the same best / average for a seed.
import { readFileSync } from "node:fs";
import init, { Evolution } from "../src/engine/pkg/aether_lab_engine.js";

await init({ module_or_path: readFileSync(new URL("../src/engine/pkg/aether_lab_engine_bg.wasm", import.meta.url)) });
const a = process.argv.slice(2).map(Number), arg = (i, d) => a[i] ?? d;
const gens = arg(0, 10);
const evo = new Evolution(arg(2, 0), arg(3, 128), arg(4, 16), arg(5, 8), arg(6, 1500), arg(1, 0), arg(7, 1) === 1, arg(8, 1) === 1);
const t0 = performance.now(), cpu0 = process.cpuUsage();
let moves = 0;
for (let g = 0; g < gens; g++) {
  const t = performance.now(), [best, average, bestYet] = evo.step_generation();
  moves += evo.moves_played;
  console.log(`generation ${String(evo.generation).padStart(3)}  best ${best.toFixed(3).padStart(8)}  average ${average.toFixed(3).padStart(8)}  best yet ${bestYet.toFixed(3).padStart(8)}  moves ${String(evo.moves_played).padStart(8)}  ${(performance.now() - t).toFixed(1).padStart(7)} ms`);
}
const s = (performance.now() - t0) / 1000, cpu = process.cpuUsage(cpu0).user / 1e6;
console.log(`wasm (node ${process.version}): ${gens} generations in ${s.toFixed(3)} s (${cpu.toFixed(3)} s of processor time) = ${(gens / s).toFixed(2)} generations per second, ${(moves / s / 1e6).toFixed(2)} million game moves per second`);
