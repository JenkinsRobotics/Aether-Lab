import { readFileSync } from "node:fs";
import { beforeAll, expect, test } from "vitest";
import recordings from "../worm/life.json";
import { ARM, ARMS, Brain, EVENT, Evolution, GAME, Life, loadEngine, STRUCTURE, STRUCTURES } from "./index";

// The WebAssembly build of the engine (engine/, built by engine/build.sh into ./pkg) must replay, turn for turn, the
// lives that the REAL Universal neuron lived in Python (src/worm/life.json). `cargo test` in engine/ proves the same
// of the native build, on more recordings; this proves the file the browser loads.
type Check = { move: number; health: number; senses: number[]; learned?: number; learnedAbs?: number; changed?: number };
type Game = { startDir: number; seq: number[]; bseq: number[]; colour: number[]; hunter: number; turns: number[]; checks: Check[];
  life: number; alive: boolean; health: number; count: number[]; hurt: number[][]; lived: number[]; length: number };
type Recorded = { name: string; learning: string; ticks: number; win: number[][]; wrec: number[][]; thr: number[]; bias: number[];
  leak: number[]; plastic: number[][]; rate: number; fade: number; reference: Game };
const DATA = recordings as unknown as { brains: Recorded[]; rulesGame: Game };

beforeAll(async () => { await loadEngine(readFileSync(new URL("./pkg/aether_lab_engine_bg.wasm", import.meta.url))); });

const brainOf = (b: Recorded) => new Brain(GAME.predator, Int8Array.from(b.win.flat()), Int8Array.from(b.wrec.flat()), Float64Array.from(b.thr),
  Float64Array.from(b.bias), Float64Array.from(b.leak), Uint8Array.from(b.plastic.flat()), b.learning === "plastic" ? b.rate : 0, b.fade, b.ticks);
const lifeOf = (brain: Brain, g: Game) => Life.from_deal(brain, Uint16Array.from(g.seq), Uint16Array.from(g.bseq), g.startDir, Uint8Array.from(g.colour), g.hunter);

/** play the recording's game (the brain decides, or the recording's turns steer) and compare everything recorded */
function replay(life: Life, g: Game, steer: boolean) {
  const checks = new Map(g.checks.map(c => [c.move, c])), turns: number[] = [];
  const check = () => {
    const c = checks.get(turns.length);
    if (!c) return;
    Array.from(life.senses_now()).forEach((v, e) => expect(v, `sense ${e} at move ${c.move}`).toBeCloseTo(c.senses[e], 12));
    expect(life.health).toBeCloseTo(c.health, 12);
    if (c.learned === undefined) return;
    expect(life.learned()[0]).toBeCloseTo(c.learned, 9);
    expect(life.learned()[1]).toBeCloseTo(c.learnedAbs!, 9);
    expect(life.changed).toBe(c.changed);
  };
  while (life.alive && turns.length < g.turns.length) {
    check();
    if (steer) life.steer(g.turns[turns.length]); else life.step();
    turns.push(life.turn);
  }
  check();
  expect(turns).toEqual(g.turns);
  expect(life.alive).toBe(g.alive);
  expect(life.life).toBe(g.life);
  expect(life.health).toBeCloseTo(g.health, 12);
  expect(Array.from(life.eaten())).toEqual(g.count);
  expect(Array.from(life.hurts())).toEqual([...g.hurt.flat(), ...g.lived]);
  expect(life.length).toBe(g.length);
}

test("there is at least one recorded brain", () => { expect(DATA.brains.length).toBeGreaterThan(0); });

for (const b of DATA.brains) test(`${b.name}: the WebAssembly engine replays the real neuron's life exactly`, () => {
  const brain = brainOf(b), life = lifeOf(brain, b.reference);
  replay(life, b.reference, false);
  life.free(); brain.free();
});

test("the WebAssembly game replays the Python game steered by the hand rule: meals, poison, bites, bumps", () => {
  const brain = brainOf(DATA.brains[0]), life = lifeOf(brain, DATA.rulesGame);
  replay(life, DATA.rulesGame, true);
  life.free(); brain.free();
});

test("a life gives a picture everything it needs, every move", () => {
  const brain = brainOf(DATA.brains[0]), life = new Life(brain, 12345);
  let events = 0;
  expect(Array.from(life.colours()).sort()).toEqual([0, 1, 2, 3]);
  for (let m = 0; m < 400 && life.step(); m++) {
    const body = life.body(), things = life.things();
    expect(body[0]).toBe(life.head);
    expect(body.length).toBeLessThanOrEqual(life.length);
    expect(things.length).toBe(4);
    expect(Array.from(things).every(c => c >= -1 && c < 4096)).toBe(true);
    expect(things[0]).toBeGreaterThanOrEqual(0);                  // food is always on the grid
    expect(life.senses().length).toBe(17);
    expect(Array.from(life.outputs()).every(z => z === -1 || z === 0 || z === 1)).toBe(true);
    expect(life.outputs().length).toBe(19);
    expect(life.weights().length).toBe(12 * 17);
    expect(life.health).toBeLessThanOrEqual(110);
    expect(typeof life.predator_resting).toBe("boolean");
    if (life.event & (EVENT.bitten | EVENT.bumped | EVENT.food | EVENT.bonus | EVENT.poison)) events++;
  }
  expect(life.moves).toBeGreaterThan(100);
  expect(events).toBeGreaterThan(0);
  life.free(); brain.free();
});

test("evolution in WebAssembly: a seed gives the same run again, and the same numbers as the native build", () => {
  const run = () => {
    const evo = new Evolution(GAME.predator, 32, 6, 2, 400, 2026, true, true);
    let out: Float64Array = new Float64Array(3);
    for (let g = 0; g < 5; g++) out = evo.step_generation();
    const b = evo.champion(4, 400, 555_557), sum = (a: ArrayLike<number>) => Array.from(a).reduce((x, y) => x + y, 0);
    const print = [out[0], out[1], out[2], evo.moves_played, sum(b.thr), sum(b.bias), sum(b.leak), sum(b.win) + sum(b.wrec), b.rate, b.fade];
    b.free(); evo.free();
    return print;
  };
  const first = run();
  expect(run()).toEqual(first);
  // engine/tests/evolution.rs asserts these same numbers from the native build
  expect(first).toEqual([299.0, 203.015625, 299.0, 13057.0, 18.60792548254753, 0.13448246501768868, 9.765512241797307, 17.0, 0.25, 0.0]);
});

test("the first Snake evolves too, and its best brain plays a game", () => {
  const evo = new Evolution(GAME.snake, 32, 6, 2, 300, 1, false, false);
  const [best, average, bestYet] = evo.step_generation();
  expect(best).toBeGreaterThanOrEqual(average);
  expect(bestYet).toBe(best);
  const brain = evo.best_brain(), life = new Life(brain, evo.game_seed(0, 0));
  expect(brain.senses).toBe(7);
  while (life.step() && life.moves < 300);
  expect(life.senses().length).toBe(7);
  expect(Array.from(life.things()).slice(1)).toEqual([-1, -1, -1]);
  life.free(); brain.free(); evo.free();
});

// ---------------------------------------------------------------------------------------------- the memory world
// engine/tests/real_memory.json (made by engine/tests/record_memory.py): lives in the memory world played by the REAL
// neuron through labs/games-worm/ep04_snake_memory/memory.py, and one game steered by its hand rule. Besides the
// turns and senses, the 4 remembered values are compared after EVERY move and the loudest tone at every checkpoint.
type MemoryCheck = Check & { memory: number[]; loudest: number };
type MemoryGame = Omit<Game, "checks"> & { checks: MemoryCheck[]; writes: [number, number, number][]; memory: number[] };
type MemoryRecorded = Omit<Recorded, "reference"> & { memory: boolean; reference: MemoryGame };
const MEMORY_DATA = JSON.parse(readFileSync(new URL("../../engine/tests/real_memory.json", import.meta.url), "utf8")) as
  { brains: MemoryRecorded[]; rulesGame: MemoryGame };

const memoryBrainOf = (b: MemoryRecorded, memory = b.memory) => Brain.memory_world(Int8Array.from(b.win.flat()), Int8Array.from(b.wrec.flat()),
  Float64Array.from(b.thr), Float64Array.from(b.bias), Float64Array.from(b.leak), Uint8Array.from(b.plastic.flat()), 0, b.fade, b.ticks, memory);

function replayMemory(life: Life, g: MemoryGame, steer: boolean) {
  const checks = new Map(g.checks.map(c => [c.move, c])), turns: number[] = [], expected = [0, 0, 0, 0];
  let written = 0;
  const check = () => {
    const c = checks.get(turns.length);
    if (!c) return;
    const now = Array.from(life.senses_now());
    expect(now.length).toBe(20);
    now.forEach((v, e) => expect(v, `sense ${e} at move ${c.move}`).toBeCloseTo(c.senses[e], 12));
    expect(life.health).toBeCloseTo(c.health, 12);
    expect(Array.from(life.remembered()), `remembered at move ${c.move}`).toEqual(c.memory);
    expect(life.loudest, `loudest tone at move ${c.move}`).toBe(c.loudest);
  };
  while (life.alive && turns.length < g.turns.length) {
    const m = turns.length;
    check();
    if (steer) life.steer(g.turns[m]); else life.step();
    turns.push(life.turn);
    for (const [move, tone, value] of g.writes) if (move === m) { expected[tone] = value; written++; }
    const have = life.remembered();
    if (have[0] !== expected[0] || have[1] !== expected[1] || have[2] !== expected[2] || have[3] !== expected[3])
      expect(Array.from(have), `remembered after move ${m}`).toEqual(expected);
  }
  check();
  expect(turns).toEqual(g.turns);
  expect(written).toBe(g.writes.length);
  expect(Array.from(life.remembered())).toEqual(g.memory);
  expect(life.alive).toBe(g.alive);
  expect(life.life).toBe(g.life);
  expect(life.health).toBeCloseTo(g.health, 12);
  expect(Array.from(life.eaten())).toEqual(g.count);
  expect(Array.from(life.hurts())).toEqual([...g.hurt.flat(), ...g.lived]);
  expect(life.length).toBe(g.length);
}

test("the memory-world recordings hold brains with the memory on and off, memory writes, and every kind of event", () => {
  const lives = MEMORY_DATA.brains.map(b => b.reference);
  expect(MEMORY_DATA.brains.some(b => b.memory) && MEMORY_DATA.brains.some(b => !b.memory)).toBe(true);
  expect(MEMORY_DATA.brains.filter(b => b.memory).reduce((n, b) => n + b.reference.writes.length, 0)).toBeGreaterThan(0);
  expect(MEMORY_DATA.brains.filter(b => !b.memory).every(b => b.reference.writes.length === 0)).toBe(true);
  for (const k of [0, 1, 2]) expect(lives.reduce((n, g) => n + g.count[k], 0), `food / bonus / poison ${k}`).toBeGreaterThan(0);
  for (const k of [0, 1]) expect(lives.reduce((n, g) => n + g.hurt.reduce((a, row) => a + row[k], 0), 0), `bites / bumps ${k}`).toBeGreaterThan(0);
});

for (const b of MEMORY_DATA.brains) test(`memory world, ${b.name}: the WebAssembly engine replays the real neuron's life exactly`, () => {
  const brain = memoryBrainOf(b), life = lifeOf(brain, b.reference);
  expect([brain.game, brain.senses, brain.memory]).toEqual([GAME.memory, 20, b.memory]);
  replayMemory(life, b.reference, false);
  life.free(); brain.free();
});

test("the WebAssembly memory world replays the Python game steered by the hand rule, every memory write included", () => {
  const g = MEMORY_DATA.rulesGame, brain = memoryBrainOf(MEMORY_DATA.brains[0], true), life = lifeOf(brain, g);
  expect(g.count.every(n => n > 0) && g.writes.some(w => w[2] > 0) && g.writes.some(w => w[2] < 0)).toBe(true);
  replayMemory(life, g, true);
  // the same brain with its memory off, in the same game: nothing is ever remembered
  const off = brain.with_memory(false), blank = lifeOf(off, g);
  expect(off.memory).toBe(false);
  for (const turn of g.turns) blank.steer(turn);
  expect(Array.from(blank.remembered())).toEqual([0, 0, 0, 0]);
  expect(Array.from(blank.senses_now()).slice(17)).toEqual([0, 0, 0]);
  expect(blank.life).toBe(g.life);
  life.free(); blank.free(); off.free(); brain.free();
});

test("the memory world evolves in WebAssembly with the memory on or off; the other games are unchanged", () => {
  for (const memory of [true, false]) {
    const run = () => {
      const evo = Evolution.memory_world(24, 4, 2, 400, 7, memory, false, true);
      let out: Float64Array = new Float64Array(3);
      for (let g = 0; g < 3; g++) out = evo.step_generation();
      const brain = evo.best_brain(), life = new Life(brain, evo.game_seed(2, 0));
      expect([evo.game, evo.memory, brain.game, brain.senses, brain.memory, brain.rate]).toEqual([GAME.memory, memory, GAME.memory, 20, memory, 0]);
      while (life.step() && life.moves < 400);
      expect(life.senses().length).toBe(20);
      expect(life.weights().length).toBe(12 * 20);
      expect(life.loudest).toBeLessThan(4);
      if (!memory) expect(Array.from(life.remembered())).toEqual([0, 0, 0, 0]);
      const print = [out[0], out[1], out[2], evo.moves_played, life.life, ...life.remembered()];
      life.free(); brain.free(); evo.free();
      return print;
    };
    expect(run()).toEqual(run());
  }
  const on = new Evolution(GAME.memory, 8, 2, 1, 50, 0, false, false), old = new Evolution(GAME.predator, 8, 2, 1, 50, 0, false, false);
  expect([on.game, on.memory, old.game, old.memory]).toEqual([GAME.memory, true, GAME.predator, false]);
  const brain = old.best_brain(), life = new Life(brain, 3);
  expect([brain.senses, life.senses().length, Array.from(life.remembered())]).toEqual([17, 17, [0, 0, 0, 0]]);
  life.free(); brain.free(); on.free(); old.free();
});

// ---------------------------------------------------------------------------------------------- the needs world
// engine/tests/real_needs.json (made by engine/tests/record_needs.py): lives in the needs world (game 3) played by the
// REAL neuron through labs/games-worm/ep05_snake_needs/needs.py, with the memory on and off, and one game steered by
// its hand rule. Compared: every turn; at checkpoints the 23 senses, energy, water, the 5 remembered values and the
// loudest tone; the remembered values after EVERY move; and the end of the game.
type NeedsCheck = { move: number; energy: number; water: number; senses: number[]; memory: number[]; loudest: number };
type NeedsGame = { startDir: number; seq: number[]; bseq: number[]; colour: number[]; hunter: number; pond: number; turns: number[]; checks: NeedsCheck[];
  writes: [number, number, number][]; life: number; alive: boolean; energy: number; water: number; count: number[]; bites: number; bumps: number;
  length: number; memory: number[] };
type NeedsRecorded = { name: string; memory: boolean; ticks: number; win: number[][]; wrec: number[][]; thr: number[]; bias: number[]; leak: number[];
  reference: NeedsGame };
const NEEDS_DATA = JSON.parse(readFileSync(new URL("../../engine/tests/real_needs.json", import.meta.url), "utf8")) as
  { brains: NeedsRecorded[]; rulesGame: NeedsGame };

const needsBrainOf = (b: NeedsRecorded, memory = b.memory) => Brain.needs_world(Int8Array.from(b.win.flat()), Int8Array.from(b.wrec.flat()),
  Float64Array.from(b.thr), Float64Array.from(b.bias), Float64Array.from(b.leak), b.ticks, memory);
const needsLifeOf = (brain: Brain, g: NeedsGame) =>
  Life.needs_from_deal(brain, Uint16Array.from(g.seq), Uint16Array.from(g.bseq), g.startDir, Uint8Array.from(g.colour), g.hunter, g.pond);

function replayNeeds(life: Life, g: NeedsGame, steer: boolean) {
  const checks = new Map(g.checks.map(c => [c.move, c])), turns: number[] = [], expected = [0, 0, 0, 0, 0];
  let written = 0, drank = 0;
  const check = () => {
    const c = checks.get(turns.length);
    if (!c) return;
    const now = Array.from(life.senses_now());
    expect(now.length).toBe(23);
    now.forEach((v, e) => expect(v, `sense ${e} at move ${c.move}`).toBeCloseTo(c.senses[e], 12));
    expect(life.energy).toBeCloseTo(c.energy, 12);
    expect(life.water).toBeCloseTo(c.water, 12);
    expect(Array.from(life.remembered()), `remembered at move ${c.move}`).toEqual(c.memory);
    expect(life.loudest, `loudest tone at move ${c.move}`).toBe(c.loudest);
  };
  while (life.alive && turns.length < g.turns.length) {
    const m = turns.length;
    check();
    if (steer) life.steer(g.turns[m]); else life.step();
    turns.push(life.turn);
    if (life.event & EVENT.drank) drank++;
    for (const [move, tone, value] of g.writes) if (move === m) { expected[tone] = value; written++; }
    const have = life.remembered();
    if (expected.some((v, k) => have[k] !== v)) expect(Array.from(have), `remembered after move ${m}`).toEqual(expected);
  }
  check();
  expect(turns).toEqual(g.turns);
  expect(written).toBe(g.writes.length);
  expect(Array.from(life.remembered())).toEqual(g.memory);
  expect(life.alive).toBe(g.alive);
  expect(life.life).toBe(g.life);
  expect(life.energy).toBeCloseTo(g.energy, 12);
  expect(life.water).toBeCloseTo(g.water, 12);
  expect(life.health).toBeCloseTo(Math.min(g.energy, g.water), 12);
  expect([...life.eaten(), life.drinks]).toEqual(g.count);
  expect(drank).toBe(g.count[3]);
  expect(Array.from(life.hurts())).toEqual([g.bites, g.bumps]);
  expect(life.length).toBe(g.length);
}

test("the needs-world recordings hold brains with the memory on and off, memory writes, and every kind of event", () => {
  const lives = NEEDS_DATA.brains.map(b => b.reference);
  expect(NEEDS_DATA.brains.some(b => b.memory) && NEEDS_DATA.brains.some(b => !b.memory)).toBe(true);
  expect(NEEDS_DATA.brains.filter(b => b.memory).reduce((n, b) => n + b.reference.writes.length, 0)).toBeGreaterThan(0);
  expect(NEEDS_DATA.brains.filter(b => !b.memory).every(b => b.reference.writes.length === 0)).toBe(true);
  for (const k of [0, 1, 2, 3]) expect(lives.reduce((n, g) => n + g.count[k], 0), `food / bonus / poison / drinks ${k}`).toBeGreaterThan(0);
  expect(lives.reduce((n, g) => n + g.bites, 0)).toBeGreaterThan(0);
  expect(lives.reduce((n, g) => n + g.bumps, 0)).toBeGreaterThan(0);
});

for (const b of NEEDS_DATA.brains) test(`needs world, ${b.name}: the WebAssembly engine replays the real neuron's life exactly`, () => {
  const brain = needsBrainOf(b), life = needsLifeOf(brain, b.reference);
  expect([brain.game, brain.senses, brain.memory]).toEqual([GAME.needs, 23, b.memory]);
  expect([life.things().length, life.things()[4], Array.from(life.colours())]).toEqual([5, b.reference.pond, b.reference.colour]);
  replayNeeds(life, b.reference, false);
  life.free(); brain.free();
});

test("the WebAssembly needs world replays the Python game steered by the hand rule: meals, drinks, poison, a bite", () => {
  const g = NEEDS_DATA.rulesGame, brain = needsBrainOf(NEEDS_DATA.brains[0], true), life = needsLifeOf(brain, g);
  expect(g.count.every(n => n > 0) && g.bites > 0 && g.writes.some(w => w[2] > 0) && g.writes.some(w => w[2] < 0)).toBe(true);
  replayNeeds(life, g, true);
  // the same brain with its memory off, in the same game: nothing is ever remembered
  const off = brain.with_memory(false), blank = needsLifeOf(off, g);
  expect(off.memory).toBe(false);
  for (const turn of g.turns) blank.steer(turn);
  expect(Array.from(blank.remembered())).toEqual([0, 0, 0, 0, 0]);
  expect(Array.from(blank.senses_now()).slice(20)).toEqual([0, 0, 0]);
  expect(blank.life).toBe(g.life);
  life.free(); blank.free(); off.free(); brain.free();
});

test("the needs world evolves in WebAssembly with the memory on or off; the other games are unchanged", () => {
  for (const memory of [true, false]) {
    const run = () => {
      const evo = Evolution.needs_world(24, 4, 2, 400, 7, memory, true);
      let out: Float64Array = new Float64Array(3);
      for (let g = 0; g < 3; g++) out = evo.step_generation();
      const brain = evo.best_brain(), life = new Life(brain, evo.game_seed(2, 0));
      expect([evo.game, evo.memory, brain.game, brain.senses, brain.memory, brain.rate]).toEqual([GAME.needs, memory, GAME.needs, 23, memory, 0]);
      while (life.step() && life.moves < 400);
      expect(life.senses().length).toBe(23);
      expect(life.weights().length).toBe(12 * 23);
      expect(life.loudest).toBeLessThan(5);
      expect(life.health).toBe(Math.min(life.energy, life.water));
      if (!memory) expect(Array.from(life.remembered())).toEqual([0, 0, 0, 0, 0]);
      const print = [out[0], out[1], out[2], evo.moves_played, life.life, life.energy, life.water, life.drinks, ...life.remembered()];
      life.free(); brain.free(); evo.free();
      return print;
    };
    expect(run()).toEqual(run());
  }
  const on = new Evolution(GAME.needs, 8, 2, 1, 50, 0, false, false), old = new Evolution(GAME.memory, 8, 2, 1, 50, 0, false, false);
  expect([on.game, on.memory, old.game, old.memory]).toEqual([GAME.needs, true, GAME.memory, true]);
  const brain = old.best_brain(), life = new Life(brain, 3);
  expect([brain.senses, life.senses().length, life.things().length, life.drinks, Number.isNaN(life.water)]).toEqual([20, 20, 4, 0, true]);
  expect(() => Life.needs_from_deal(brain, Uint16Array.from([1]), Uint16Array.from([2]), 0, Uint8Array.from([0, 1, 2, 3, 4]), 5, 6)).toThrow();
  life.free(); brain.free(); on.free(); old.free();
});

// ---------------------------------------------------------------------------------- brains of other sizes and structures
// engine/tests/real_sizes.json (made by engine/tests/record_sizes.py): lives in the memory world played by the REAL
// neuron through labs/games-worm/ep06_brain_sizes/sizes.py, by brains of all four structures and of 19 to 145 neurons,
// memory on and off, fixed and plastic, leaky and no-leak. Compared: every turn; at checkpoints the 20 senses, health,
// the remembered values, the loudest tone and what the plastic synapses learned; the remembered values after EVERY
// move; the end of the game; and which neuron may read which (Python's masks against the engine's).
type SizesCheck = MemoryCheck & { learned: number; learnedAbs: number; changed: number };
type SizesGame = Omit<MemoryGame, "checks"> & { checks: SizesCheck[] };
type SizesRecorded = Omit<Recorded, "reference"> & { memory: boolean; inter: number; command: number; middle: number; loops: number; neurons: number;
  structure: typeof STRUCTURES[number]; structureNumber: number; mayRead: number[][]; maySense: number[]; lives: { gameSeed: number; reference: SizesGame }[] };
const SIZES_DATA = JSON.parse(readFileSync(new URL("../../engine/tests/real_sizes.json", import.meta.url), "utf8")) as { brains: SizesRecorded[] };

const shapedBrainOf = (b: SizesRecorded) => Brain.shaped(GAME.memory, b.memory, b.inter, b.command, b.structureNumber, b.middle, b.loops,
  Int8Array.from(b.win.flat()), Int8Array.from(b.wrec.flat()), Float64Array.from(b.thr), Float64Array.from(b.bias), Float64Array.from(b.leak),
  Uint8Array.from(b.plastic.flat()), b.learning === "plastic" ? b.rate : 0, b.fade, b.ticks);

test("the size recordings hold every structure, brains of one, two and three words of neurons, and every kind of brain", () => {
  const all = SIZES_DATA.brains;
  expect(new Set(all.map(b => b.structure))).toEqual(new Set(STRUCTURES));
  expect(all.every(b => STRUCTURE[b.structure] === b.structureNumber && b.neurons === b.inter + b.middle + b.command + 1)).toBe(true);
  expect(new Set(all.filter(b => b.structure === "worm").map(b => b.neurons)).size).toBeGreaterThanOrEqual(3);
  for (const [low, high] of [[0, 64], [64, 128], [128, 1024]]) expect(all.some(b => b.neurons > low && b.neurons <= high), `${low}-${high} neurons`).toBe(true);
  for (const learning of ["memory", "fixed", "plastic"]) expect(all.some(b => b.learning === learning), learning).toBe(true);
  expect(all.filter(b => b.learning === "plastic").some(b => b.lives.some(l => l.reference.checks.some(c => c.changed > 0)))).toBe(true);
  expect(all.filter(b => b.memory).reduce((n, b) => n + b.lives.reduce((m, l) => m + l.reference.writes.length, 0), 0)).toBeGreaterThan(0);
});

for (const b of SIZES_DATA.brains) test(`sizes, ${b.name}: the WebAssembly engine replays the real neuron's lives exactly`, () => {
  const brain = shapedBrainOf(b);
  expect([brain.game, brain.senses, brain.memory, brain.neurons, brain.inter, brain.middle, brain.command, brain.loops, brain.structure])
    .toEqual([GAME.memory, 20, b.memory, b.neurons, b.inter, b.middle, b.command, b.loops, b.structureNumber]);
  let allowed = 0;
  for (let to = 0; to < b.neurons; to++) {
    if (brain.may_sense(to) !== (b.maySense[to] === 1)) expect.fail(`may neuron ${to} read the senses`);
    allowed += 20 * b.maySense[to];
    for (let from = 0; from < b.neurons; from++) {
      if (brain.may_read(to, from) !== (b.mayRead[to][from] === 1)) expect.fail(`may neuron ${to} read neuron ${from}`);
      allowed += b.mayRead[to][from];
    }
  }
  expect(brain.wires_allowed).toBe(allowed);
  for (const { reference: g } of b.lives) {
    const life = lifeOf(brain, g), checks = new Map(g.checks.map(c => [c.move, c]));
    const twin = lifeOf(brain, g);                            // what the memory replay does not look at: the plastic synapses
    for (;;) {
      const c = checks.get(twin.moves);
      if (c) {
        expect(twin.changed, `synapses changed at move ${c.move}`).toBe(c.changed);
        expect(twin.learned()[0]).toBeCloseTo(c.learned, 9);
        expect(twin.learned()[1]).toBeCloseTo(c.learnedAbs, 9);
      }
      if (twin.moves >= g.turns.length) break;
      twin.step();
    }
    expect([twin.outputs().length, twin.charges().length, twin.weights().length]).toEqual([b.neurons, b.neurons, b.inter * 20]);
    replayMemory(life, g, false);
    life.free(); twin.free();
  }
  brain.free();
});

test("a shaped brain evolves in WebAssembly; the worm shape is the 19-neuron run; a wire outside the structure is refused", () => {
  const shaped = Evolution.shaped(GAME.memory, true, 12, 6, STRUCTURE.worm, 0, 0, 24, 4, 2, 400, 7, false, true), old = Evolution.memory_world(24, 4, 2, 400, 7, true, false, true);
  for (let g = 0; g < 3; g++) expect(Array.from(shaped.step_generation())).toEqual(Array.from(old.step_generation()));
  const a = shaped.best_brain(), z = old.best_brain();
  expect([a.neurons, a.inter, a.command, a.middle, a.loops, a.structure, shaped.neurons, shaped.wires_allowed]).toEqual([19, 12, 6, 0, 1, 0, 19, 354]);
  expect([Array.from(a.win), Array.from(a.wrec), Array.from(a.thr), Array.from(a.bias)]).toEqual([Array.from(z.win), Array.from(z.wrec), Array.from(z.thr), Array.from(z.bias)]);
  expect([z.neurons, z.structure, z.wires_allowed]).toEqual([19, 0, 354]);
  a.free(); z.free(); shaped.free(); old.free();
  for (const [structure, middle, loops, neurons] of [[STRUCTURE.deep, 9, 0, 110], [STRUCTURE.dense, 0, 0, 101], [STRUCTURE.modular, 0, 4, 101]]) {
    const run = () => {
      const evo = Evolution.shaped(GAME.memory, true, 60, 40, structure, middle, loops, 12, 3, 2, 300, 5, false, false);
      let out: Float64Array = new Float64Array(3);
      for (let g = 0; g < 2; g++) out = evo.step_generation();
      const brain = evo.best_brain(), life = new Life(brain, evo.game_seed(1, 0));
      expect([brain.neurons, brain.structure, brain.middle, evo.neurons]).toEqual([neurons, structure, middle, neurons]);
      while (life.step() && life.moves < 300);
      expect([life.outputs().length, life.weights().length, life.senses().length]).toEqual([neurons, 60 * 20, 20]);
      const win = brain.win, wrec = brain.wrec;
      for (let to = 0; to < neurons; to++) {
        if (!brain.may_sense(to)) for (let s = 0; s < 20; s++) if (win[to * 20 + s] !== 0) expect.fail(`neuron ${to} reads a sense`);
        for (let from = 0; from < neurons; from++) if (wrec[to * neurons + from] !== 0 && !brain.may_read(to, from)) expect.fail(`neuron ${to} reads neuron ${from}`);
      }
      const print = [out[0], out[1], out[2], evo.moves_played, life.life, ...life.remembered()];
      life.free(); brain.free(); evo.free();
      return print;
    };
    expect(run()).toEqual(run());
  }
  const zeros = (n: number) => new Float64Array(n), ones = new Float64Array(19).fill(1), win = new Int8Array(19 * 20), wrec = new Int8Array(19 * 19);
  const make = (inter: number, structure: number, w: Int8Array, r: Int8Array) => Brain.shaped(GAME.memory, true, inter, 6, structure, 0, 0, w, r, ones, zeros(19), zeros(19), new Uint8Array(0), 0, 0, 4);
  make(12, STRUCTURE.worm, win, wrec).free();
  expect(() => make(12, 4, win, wrec)).toThrow();             // there are four structures
  expect(() => make(13, STRUCTURE.worm, win, wrec)).toThrow(); // 20 neurons need longer lists
  const stray = Int8Array.from(wrec);
  stray[18 * 19] = 1;                                         // the motor reads an inter neuron
  expect(() => make(12, STRUCTURE.worm, win, stray)).toThrow();
  make(12, STRUCTURE.dense, win, stray).free();
  expect(() => Evolution.shaped(GAME.memory, true, 600, 600, STRUCTURE.worm, 0, 0, 8, 2, 1, 50, 0, false, false)).toThrow();
});

// ---------------------------------------------------------------------------------- the prediction world
// engine/tests/real_prediction.json (made by engine/tests/record_prediction.py): lives in the prediction world played
// by the REAL neuron through labs/games-worm/ep07_prediction/prediction.py, by brains of all four arms (fixed, critic,
// critic + actor, raw reward), with the ablated lives (learning off; learning frozen at a move). Compared: every turn;
// at checkpoints the health, the critic's 17 weights and what the plastic synapses learned, as they are before the
// move, and the 20 senses read on that move with the prediction p, the surprise delta and r; and the end of the game.
type PredictionCheck = { move: number; health: number; w: number[]; learned: number; learnedAbs: number; changed: number;
  senses?: number[]; p?: number; delta?: number; r?: number };
type PredictionGame = { startDir: number; seq: number[]; bseq: number[]; colour: number[]; hunter: number; learnUntil: number | null; turns: number[];
  checks: PredictionCheck[]; life: number; alive: boolean; health: number; count: number[]; hurt: number[][]; lived: number[]; length: number };
type PredictionRecorded = { name: string; arm: string; armNumber: number; ticks: number; win: number[][]; wrec: number[][]; thr: number[]; bias: number[];
  leak: number[]; plastic: number[][]; rate: number; fade: number; criticRate: number; gamma: number; reference: PredictionGame };
const PREDICTION_DATA = JSON.parse(readFileSync(new URL("../../engine/tests/real_prediction.json", import.meta.url), "utf8")) as { brains: PredictionRecorded[] };

const predictionBrainOf = (b: PredictionRecorded) => Brain.prediction_world(b.armNumber, Int8Array.from(b.win.flat()), Int8Array.from(b.wrec.flat()),
  Float64Array.from(b.thr), Float64Array.from(b.bias), Float64Array.from(b.leak), Uint8Array.from(b.plastic.flat()), b.rate, b.fade, b.criticRate, b.gamma, b.ticks);

test("the prediction-world recordings hold every arm, ablated lives, critics that learned, synapses that changed, and every kind of event", () => {
  const lives = PREDICTION_DATA.brains.map(b => b.reference), last = (g: PredictionGame) => g.checks[g.checks.length - 1];
  expect(new Set(PREDICTION_DATA.brains.map(b => b.armNumber)).size).toBe(4);
  expect(lives.some(g => g.learnUntil === 0) && lives.some(g => (g.learnUntil ?? 0) > 0)).toBe(true);
  expect(lives.some(g => last(g).w.some(w => w !== 0)) && lives.some(g => last(g).changed > 0)).toBe(true);
  for (const k of [0, 1, 2]) expect(lives.reduce((n, g) => n + g.count[k], 0), `food / bonus / poison ${k}`).toBeGreaterThan(0);
  for (const k of [0, 1]) expect(lives.reduce((n, g) => n + g.hurt.reduce((m, h) => m + h[k], 0), 0), `bites / bumps ${k}`).toBeGreaterThan(0);
});

for (const b of PREDICTION_DATA.brains) test(`prediction world, ${b.name}: the WebAssembly engine replays the real neuron's life exactly`, () => {
  const brain = predictionBrainOf(b), g = b.reference;
  expect([brain.game, brain.senses, brain.arm, ARMS[brain.arm]]).toEqual([GAME.prediction, 20, b.armNumber, b.arm]);
  const life = Life.from_deal(brain, Uint16Array.from(g.seq), Uint16Array.from(g.bseq), g.startDir, Uint8Array.from(g.colour), g.hunter);
  if (g.learnUntil !== null) life.stop_learning_at(g.learnUntil);
  const checks = new Map(g.checks.map(c => [c.move, c])), turns: number[] = [];
  let checked = 0;
  for (;;) {
    const c = checks.get(turns.length);
    if (c) {                                                         // as things are before this move
      expect(life.health, `health at move ${c.move}`).toBeCloseTo(c.health, 12);
      Array.from(life.critic_weights()).forEach((w, e) => expect(w, `critic weight ${e} at move ${c.move}`).toBeCloseTo(c.w[e], 12));
      expect(life.learned()[0], `learned at move ${c.move}`).toBeCloseTo(c.learned, 9);
      expect(life.learned()[1]).toBeCloseTo(c.learnedAbs, 9);
      expect(life.changed, `synapses changed at move ${c.move}`).toBe(c.changed);
      checked++;
    }
    if (!life.alive || turns.length === g.turns.length) break;
    life.step();
    turns.push(life.turn);
    if (c?.senses) {                                                 // what the brain read on this move
      Array.from(life.senses()).forEach((v, e) => expect(v, `sense ${e} on move ${c.move}`).toBeCloseTo(c.senses![e], 12));
      expect(life.prediction, `p on move ${c.move}`).toBeCloseTo(c.p!, 12);
      expect(life.surprise, `delta on move ${c.move}`).toBeCloseTo(c.delta!, 12);
      expect(life.reward).toBeCloseTo(c.r!, 12);
    }
  }
  expect(turns).toEqual(g.turns);
  expect(checked).toBe(g.checks.length);
  expect([life.alive, life.life, life.length]).toEqual([g.alive, g.life, g.length]);
  expect(life.health).toBeCloseTo(g.health, 12);
  expect(Array.from(life.eaten())).toEqual(g.count);
  expect(Array.from(life.hurts())).toEqual([...g.hurt.flat(), ...g.lived]);
  life.free(); brain.free();
});

test("the prediction world evolves in WebAssembly in every arm; learning can be switched off; the other games are unchanged", () => {
  for (const arm of [ARM.fixed, ARM.critic, ARM.criticActor, ARM.rawReward]) {
    const run = () => {
      const evo = Evolution.prediction_world(arm, 24, 4, 2, 400, 7);
      let out: Float64Array = new Float64Array(3);
      for (let g = 0; g < 3; g++) out = evo.step_generation();
      const brain = evo.best_brain(), life = new Life(brain, evo.game_seed(2, 0));
      const critic = arm === ARM.critic || arm === ARM.criticActor, actor = arm === ARM.criticActor || arm === ARM.rawReward;
      expect([evo.game, brain.game, brain.senses, brain.arm, brain.rate > 0, brain.critic_rate > 0, brain.gamma > 0]).toEqual([GAME.prediction, GAME.prediction, 20, arm, actor, critic, critic]);
      while (life.step() && life.moves < 400) {
        const x = life.senses(), p = life.prediction, d = life.surprise;
        expect([x.length, x[17], x[18], x[19] + 0]).toEqual([20, Math.max(-1, Math.min(1, p)), Math.max(0, Math.min(1, d)), Math.max(0, Math.min(1, -d)) + 0]);
        if (!critic) expect([p, d]).toEqual([0, 0]);
      }
      expect(life.critic_weights().length).toBe(17);
      expect(life.weights().length).toBe(12 * 20);
      const off = new Life(brain, evo.game_seed(2, 0));
      off.stop_learning_at(0);
      while (off.step() && off.moves < 200) expect([off.changed, off.prediction, off.surprise === (critic ? off.reward : 0)]).toEqual([0, 0, true]);
      expect(Array.from(off.critic_weights()).every(w => w === 0)).toBe(true);
      const print = [out[0], out[1], out[2], evo.moves_played, life.life, life.health, life.changed, ...life.critic_weights(), off.life];
      life.free(); off.free(); brain.free(); evo.free();
      return print;
    };
    expect(run()).toEqual(run());
  }
  expect(() => Evolution.prediction_world(4, 8, 2, 1, 50, 0)).toThrow();
  const old = new Evolution(GAME.predator, 8, 2, 1, 50, 0, true, false), brain = old.best_brain(), life = new Life(brain, 3);
  life.step();
  expect([old.game, brain.game, brain.senses, brain.arm, brain.critic_rate, life.senses().length, life.critic_weights().length, life.prediction, life.surprise]).toEqual([GAME.predator, GAME.predator, 17, 0, 0, 17, 0, 0, 0]);
  life.free(); brain.free(); old.free();
});
