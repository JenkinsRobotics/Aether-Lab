import { readFileSync } from "node:fs";
import { beforeAll, expect, test } from "vitest";
import { EVENT, Life, loadEngine } from "../engine";
import { LIFE, S } from "../worm/life";
import { WorldAnim, cellX, cellY } from "../worm/worldScene";
import { buildAtlas } from "../worm/worldArt";
import { DEFAULTS, KINDS, Lab, type FromWorker, type Gen, type MakeWorker, type Run, type Settings, type ToWorker,
  bestYetGen, challenge, concurrencyCap, gensPerSecond, kindIndex, kindName, record, tidy, toStart, totals } from "./labCore";
import { LifeSim, brainOf, eventsOf, serve } from "./labEngine";

beforeAll(async () => { await loadEngine(readFileSync(new URL("../engine/pkg/aether_lab_engine_bg.wasm", import.meta.url))); });

const SMALL: Settings = { ...DEFAULTS, population: 16, kept: 4, games: 2, moveCap: 300, generations: 3, seed: 7 };

// ---- the queue and the concurrency cap ------------------------------------------------------------------------
test("the cap leaves two processor threads free, and is never below one", () => {
  expect(concurrencyCap(10)).toBe(8);
  expect(concurrencyCap(4)).toBe(2);
  expect(concurrencyCap(2)).toBe(1);
  expect(concurrencyCap(1)).toBe(1);
  expect(concurrencyCap(undefined)).toBe(1);
});

test("queued runs start oldest first, only while there is room", () => {
  const runs = [{ id: 1, status: "evolving" }, { id: 2, status: "paused" }, { id: 3, status: "queued" }, { id: 4, status: "queued" }, { id: 5, status: "queued" }] as const;
  expect(toStart(runs, 3)).toEqual([3, 4]);
  expect(toStart(runs, 1)).toEqual([]);
  expect(toStart(runs, 9)).toEqual([3, 4, 5]);
});

/** a stand-in for the workers: every "step" waits in `asked` until the test answers it */
function fakeWorkers() {
  const asked: { id: number; reply: (m: FromWorker) => void }[] = [], inits: Settings[] = [];
  let made = 0, stopped = 0;
  const make: MakeWorker = onMessage => {
    const id = ++made;
    let live = true, generation = 0;
    return {
      post: (m: ToWorker) => {
        if (m.type === "init") { inits.push(m.settings); return; }
        asked.push({ id, reply: r => { if (live) onMessage(r); } });
      },
      stop: () => { live = false; stopped++; },
      // a generation with made-up numbers: these tests are about the queue, not the engine
      get next() { return ++generation; },
    } as ReturnType<MakeWorker>;
  };
  const gen = (generation: number, best = generation): Gen => ({ generation, best, average: best / 2, bestYet: best, moves: 1000, ms: 100, seeds: [1, 2],
    brain: undefined as unknown as Gen["brain"] });
  /** answer the oldest waiting step of every worker once */
  const answerAll = (lab: Lab) => { for (const a of asked.splice(0)) { const run = lab.runs[a.id - 1]; a.reply({ type: "gen", gen: gen((run?.history.length ?? 0) + 1) }); } };
  return { make, asked, inits, gen, answerAll, get made() { return made; }, get stopped() { return stopped; } };
}

test("the lab never plays more runs at once than the cap, and the queue moves up as runs finish", () => {
  const w = fakeWorkers(), lab = new Lab(w.make, 2);
  lab.addFour({ ...DEFAULTS, generations: 2 });
  expect(lab.runs.map(r => r.status)).toEqual(["evolving", "evolving", "queued", "queued"]);
  expect(lab.runs.map(r => kindIndex(r.settings))).toEqual([0, 1, 2, 3]);
  expect(w.made).toBe(2);
  w.answerAll(lab);
  expect(lab.runs.map(r => r.history.length)).toEqual([1, 1, 0, 0]);
  w.answerAll(lab);                                      // generation 2 of 2: the first two are done
  expect(lab.runs.map(r => r.status)).toEqual(["done", "done", "evolving", "evolving"]);
  expect(w.stopped).toBe(2);
  w.answerAll(lab); w.answerAll(lab);
  expect(lab.runs.every(r => r.status === "done" && r.history.length === 2)).toBe(true);
  expect(w.asked.length).toBe(0);
  expect(totals(lab.runs).generations).toBe(8);
});

test("pause frees a place, resume waits for one, and a run is never asked for two generations at once", () => {
  const w = fakeWorkers(), lab = new Lab(w.make, 1);
  const a = lab.add({ ...DEFAULTS, generations: 5 }), b = lab.add({ ...DEFAULTS, generations: 5 });
  expect([a.status, b.status]).toEqual(["evolving", "queued"]);
  lab.pause(a.id);
  expect([a.status, b.status]).toEqual(["paused", "evolving"]);
  lab.resume(a.id);
  expect(a.status).toBe("queued");                       // no room: it waits
  lab.pause(b.id);                                       // a starts again while its first generation is still out
  expect([a.status, b.status]).toEqual(["evolving", "paused"]);
  expect(w.asked.filter(x => x.id === 1).length).toBe(1);
  w.answerAll(lab);
  expect([a.history.length, b.history.length]).toEqual([1, 1]);
  expect(w.asked.map(x => x.id)).toEqual([1]);           // only a goes on; b is paused
  lab.pauseAll();
  expect(lab.runs.map(r => r.status)).toEqual(["paused", "paused"]);
  w.answerAll(lab);
  expect(w.asked.length).toBe(0);
  lab.resumeAll();
  expect(lab.runs.map(r => r.status)).toEqual(["evolving", "queued"]);
});

test("stop keeps what was played and ends the run; remove takes it away; both free the place", () => {
  const w = fakeWorkers(), lab = new Lab(w.make, 1);
  const a = lab.add(DEFAULTS), b = lab.add(DEFAULTS), c = lab.add(DEFAULTS);
  w.answerAll(lab);
  lab.stop(a.id);
  expect([a.status, a.history.length, b.status]).toEqual(["stopped", 1, "evolving"]);
  lab.resume(a.id);
  expect(a.status).toBe("stopped");
  lab.remove(b.id);
  expect(lab.runs.map(r => r.id)).toEqual([a.id, c.id]);
  expect(c.status).toBe("evolving");
  expect(w.stopped).toBe(2);
  let told = 0;
  const off = lab.subscribe(() => told++);
  const v = lab.snapshot();
  lab.pause(c.id);
  expect(told).toBe(1);
  expect(lab.snapshot()).toBeGreaterThan(v);
  off();
});

test("a worker that fails marks its run failed and frees the place", () => {
  const w = fakeWorkers(), lab = new Lab(w.make, 1);
  const a = lab.add(DEFAULTS), b = lab.add(DEFAULTS);
  w.asked.splice(0)[0].reply({ type: "failed", message: "no engine" });
  expect([a.status, a.error, b.status]).toEqual(["failed", "no engine", "evolving"]);
});

// ---- the history ----------------------------------------------------------------------------------------------
test("history: generations are kept in order, and the best yet and the speed are read from them", () => {
  const w = fakeWorkers(), run: Run = { id: 1, name: "x", settings: DEFAULTS, status: "evolving", history: [] };
  expect(record(run, w.gen(2))).toBe(false);
  expect(record(run, w.gen(1, 40))).toBe(true);
  expect(record(run, w.gen(1, 99))).toBe(false);          // a repeat is not added
  expect(record(run, w.gen(2, 70))).toBe(true);
  expect(record(run, w.gen(3, 70))).toBe(true);
  expect(record(run, w.gen(4, 55))).toBe(true);
  expect(run.history.map(g => g.generation)).toEqual([1, 2, 3, 4]);
  expect(bestYetGen(run)!.generation).toBe(2);            // the earliest of a tie
  expect(gensPerSecond(run)).toBeCloseTo(10, 9);          // every generation took 100 ms
  expect(totals([run]).movesPerSecond).toBeCloseTo(10_000, 6);
  expect(gensPerSecond({ ...run, history: [] })).toBe(0);
});

test("settings are made safe, and the four kinds have four names", () => {
  expect(tidy({ ...DEFAULTS, population: 2.4, kept: 99, games: 0, generations: 0, seed: -3 })).toMatchObject({ population: 4, kept: 3, games: 1, generations: 1, seed: 0 });
  expect(new Set(KINDS.map(kindName)).size).toBe(4);
  expect(KINDS.map(kindIndex)).toEqual([0, 1, 2, 3]);
});

test("the challenge knows the winner only when all four kinds have played enough, and reads it at that generation", () => {
  const w = fakeWorkers();
  const run = (k: number, bests: number[]): Run => {
    const r: Run = { id: k, name: "x", settings: { ...DEFAULTS, ...KINDS[k] }, status: "done", history: [] };
    let top = 0;
    bests.forEach((b, i) => { top = Math.max(top, b); record(r, { ...w.gen(i + 1, b), bestYet: top }); });
    return r;
  };
  const three = [run(0, [10, 20, 30]), run(1, [50, 40, 30]), run(2, [5, 5, 5])];
  expect(challenge(three, 3).ready).toBe(false);
  const four = [...three, run(3, [10, 20, 900])];
  expect(challenge(four, 2)).toMatchObject({ ready: true, winners: [1], best: [20, 50, 5, 20] });   // generation 3's 900 is not counted
  expect(challenge(four, 3).winners).toEqual([3]);
  expect(challenge(four, 4).ready).toBe(false);
  expect(challenge([...four, run(0, [50, 1])], 2).winners).toEqual([0, 1]);                         // a tie: both are right
});

// ---- the engine: a run through the lab, and a kept brain's life -------------------------------------------------
/** workers that are the real engine, answering on the spot */
const engineWorkers: MakeWorker = onMessage => {
  let live = true;
  const handle = serve(m => { if (live) queueMicrotask(() => { if (live) onMessage(m); }); });
  return { post: m => handle(m), stop: () => { live = false; } };
};
const settle = async (lab: Lab) => { for (let i = 0; i < 2000 && lab.runs.some(r => r.status === "evolving" || r.status === "queued"); i++) await Promise.resolve(); };

test("a run through the lab with the real engine: every generation is kept with its best brain and its games", async () => {
  const lab = new Lab(engineWorkers, 2);
  const [a, b] = [lab.add(SMALL), lab.add({ ...SMALL, plastic: false, capacitor: false })];
  await settle(lab);
  for (const run of [a, b]) {
    expect(run.status).toBe("done");
    expect(run.history.map(g => g.generation)).toEqual([1, 2, 3]);
    let top = 0;
    for (const g of run.history) {
      top = Math.max(top, g.best);
      expect(g.bestYet).toBe(top);
      expect(g.best).toBeGreaterThanOrEqual(g.average);
      expect(g.seeds.length).toBe(SMALL.games);
      expect(g.moves).toBeGreaterThan(0);
      expect(g.brain.win.length).toBe(19 * 17);
      // the kept brain, played again in the generation's own games, lives exactly as long as evolution scored it
      const brain = brainOf(g.brain);
      let lived = 0;
      for (const seed of g.seeds) {
        const life = new Life(brain, seed);
        while (life.moves < SMALL.moveCap && life.step());
        lived += life.life;
        life.free();
      }
      brain.free();
      expect(lived / g.seeds.length).toBe(g.best);
    }
  }
  expect(a.history[0].brain.rate).toBeGreaterThan(0);     // plastic: it has a learning rate
  expect(b.history[0].brain.rate).toBe(0);                // fixed: none
  // the same settings give the same run again
  const again = new Lab(engineWorkers, 1), c = again.add(SMALL);
  await settle(again);
  expect(c.history.map(g => [g.best, g.average])).toEqual(a.history.map(g => [g.best, g.average]));
});

test("a life from the engine, as the world view needs it: the adapter matches the engine on every move", async () => {
  const lab = new Lab(engineWorkers, 1), run = lab.add(SMALL);
  await settle(lab);
  const g = run.history[2], sim = new LifeSim(g.brain, g.seeds[0]), twin = new Life(sim.brain, g.seeds[0]);
  const anim = new WorldAnim(buildAtlas());
  expect(sim.game.colour.slice().sort()).toEqual([0, 1, 2, 3]);
  expect(sim.born.length).toBe(12 * 17);
  let checked = 0, seen = 0;
  for (let m = 0; m < 1200 && sim.alive; m++) {
    const before = sim.life.health;
    sim.step(); sim.refresh(); twin.step();
    const game = sim.game, body = Array.from(twin.body()), things = Array.from(twin.things());
    // the health the page's rules give for the engine's events is the engine's health
    const told = eventsOf(sim.life.event, sim.moves, before);
    expect(told.after).toBeCloseTo(sim.life.health, 9);
    if (told.events.length) seen++;
    expect(game.t).toBe(twin.moves);
    expect(game.health).toBe(twin.health);
    expect(game.alive).toBe(twin.alive);
    expect(game.r * S + game.c).toBe(twin.head);
    expect(game.dir).toBe(twin.heading);
    expect(game.length).toBe(twin.length);
    expect(game.stuck).toBe(twin.stuck);
    expect(game.rest > 0).toBe(twin.predator_resting);
    expect([game.food, game.bonusThere ? game.bonusCell : -1, game.poison, game.hunter]).toEqual(things);
    expect(game.count).toEqual(Array.from(twin.eaten()));
    // what the view reads the body from: cell k of the snake has stamp own - k, and no other cell is body
    body.forEach((cell, k) => expect(game.own - game.stamp[cell]).toBe(k));
    expect(game.stamp.reduce((n, s) => n + (game.own - s < game.length ? 1 : 0), 0)).toBe(body.length);
    expect(Array.from(sim.outputs)).toEqual(Array.from(twin.outputs()));
    expect(Array.from(sim.weights)).toEqual(Array.from(twin.weights()));
    if (m % 97 === 0) {                                   // and the view's own code places the snake on those cells
      anim.sync(game, sim.events, m, 600);
      expect(anim.n).toBe(game.length);
      body.forEach((cell, k) => { expect(anim.segX[k]).toBe(cellX(cell)); expect(anim.segY[k]).toBe(cellY(cell)); });
      checked++;
    }
  }
  expect(checked).toBeGreaterThan(0);
  expect(sim.health.length).toBeGreaterThan(1);
  expect(sim.events.length).toBeGreaterThanOrEqual(Math.min(seen, 1));
  const counted = sim.tally.reduce((n, t) => n + t.helped + t.hurt, 0) + sim.bumps;
  expect(counted).toBeGreaterThanOrEqual(sim.events.length);
  twin.free(); sim.free(); sim.free();                    // freeing twice is safe
  expect(sim.step()).toBe(false);
});

test("event bits become the log's lines with the rules' health changes", () => {
  const R = LIFE.rules;
  expect(eventsOf(0, 5, 50)).toEqual({ events: [], after: 50 - R.decay });
  const meal = eventsOf(EVENT.food | EVENT.bitten, 9, 40);
  expect(meal.events).toEqual([{ move: 9, kind: "ate", thing: 0, health: R.foodTo - 40 }, { move: 9, kind: "bitten", thing: 3, health: -R.bite }]);
  expect(meal.after).toBe(R.foodTo - R.bite - R.decay);
  expect(eventsOf(EVENT.bumped, 1, R.floor + 1).events[0].health).toBe(-1);            // never below the floor
  expect(eventsOf(EVENT.poison, 1, 3).events[0]).toMatchObject({ kind: "poisoned", health: 0 });
});
