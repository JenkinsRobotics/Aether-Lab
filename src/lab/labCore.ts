/** The evolution lab: the parts with no picture. A lab is a list of runs. Each run is one evolution of the 19-neuron
 *  brain in the predator world, played by the WebAssembly engine in its own background worker. This file holds the
 *  settings, the per-generation history, the queue that decides which runs may play now, and the challenge's answer.
 *  Nothing here touches the page, so all of it is unit-tested (lab.test.ts). */

/** The four kinds of brain: may synapses learn during a life, and do neurons hold charge. */
export type Kind = { plastic: boolean; capacitor: boolean };
export const KINDS: readonly Kind[] = [
  { plastic: true, capacitor: true }, { plastic: true, capacitor: false },
  { plastic: false, capacitor: true }, { plastic: false, capacitor: false },
];
export const kindIndex = (k: Kind) => (k.plastic ? 0 : 2) + (k.capacitor ? 0 : 1);
export const synapseWord = (k: Kind) => k.plastic ? "Plastic" : "Fixed";
export const neuronWord = (k: Kind) => k.capacitor ? "Capacitor" : "No leak";
export const kindName = (k: Kind) => `${synapseWord(k)}, ${neuronWord(k).toLowerCase()}`;

export type Settings = Kind & { seed: number; population: number; kept: number; games: number; moveCap: number; generations: number };
/** predator.py's run: 128 snakes, the best 16 kept, 8 games each of at most 1,500 moves. */
export const PYTHON = { population: 128, kept: 16, games: 8, moveCap: 1500 } as const;
export const DEFAULTS: Settings = { plastic: true, capacitor: true, seed: 1, ...PYTHON, generations: 150 };
/** the same share of snakes kept as the Python run (1 in 8), for any population */
export const keptFor = (population: number) => Math.max(2, Math.round(population / 8));
/** make any settings safe to hand to the engine */
export function tidy(s: Settings): Settings {
  const population = Math.max(4, Math.round(s.population));
  return { ...s, population, kept: Math.min(Math.max(1, Math.round(s.kept)), population - 1), games: Math.max(1, Math.round(s.games)),
    moveCap: Math.max(1, Math.round(s.moveCap)), generations: Math.max(1, Math.round(s.generations)), seed: Math.max(0, Math.round(s.seed)) >>> 0 };
}

/** One brain as plain numbers, so it can cross from a worker to the page and be kept: exactly what the engine's
 *  `Brain` constructor takes. */
export type BrainData = { game: number; win: Int8Array; wrec: Int8Array; thr: Float64Array; bias: Float64Array; leak: Float64Array;
  plastic: Uint8Array; rate: number; fade: number; ticks: number };

/** What one generation left behind. `best` and `average` are moves lived (the mean over the generation's games);
 *  `seeds` are the seeds of those games, so the best snake's games can be played again. */
export type Gen = { generation: number; best: number; average: number; bestYet: number; moves: number; ms: number; seeds: number[]; brain: BrainData };

export type Status = "queued" | "evolving" | "paused" | "done" | "stopped" | "failed";
export const STATUS_WORD: Record<Status, string> = { queued: "Queued", evolving: "Evolving", paused: "Paused", done: "Done", stopped: "Stopped", failed: "Failed" };
export type Run = { id: number; name: string; settings: Settings; status: Status; history: Gen[]; error?: string };

export type ToWorker = { type: "init"; settings: Settings } | { type: "step" };
export type FromWorker = { type: "gen"; gen: Gen } | { type: "failed"; message: string };
/** the little of a Worker the lab uses, so a test can stand in for one */
export type WorkerLike = { post: (m: ToWorker) => void; stop: () => void };
export type MakeWorker = (onMessage: (m: FromWorker) => void) => WorkerLike;

/** how many runs may play at once: leave two processor threads for the page and the rest of the computer */
export const concurrencyCap = (threads: number | undefined) => Math.max(1, Math.floor(threads || 1) - 2);

/** Which queued runs may start now: the oldest first, up to the cap. */
export function toStart(runs: readonly Pick<Run, "id" | "status">[], cap: number): number[] {
  let free = cap - runs.filter(r => r.status === "evolving").length;
  const out: number[] = [];
  for (const r of runs) if (r.status === "queued" && free-- > 0) out.push(r.id);
  return out;
}

/** Add a generation to a run's history. Returns false (and adds nothing) unless it is the next one in order. */
export function record(run: Run, gen: Gen): boolean {
  if (gen.generation !== run.history.length + 1) return false;
  run.history.push(gen);
  return true;
}
export const latest = (run: Run): Gen | undefined => run.history[run.history.length - 1];
/** the generation whose best snake lived longest (the earliest one, if several tie) */
export function bestYetGen(run: Run): Gen | undefined {
  let top: Gen | undefined;
  for (const g of run.history) if (!top || g.best > top.best) top = g;
  return top;
}
/** generations per second, measured over the last few generations played */
export function gensPerSecond(run: Run, over = 5): number {
  const last = run.history.slice(-over), ms = last.reduce((a, g) => a + g.ms, 0);
  return ms > 0 ? 1000 * last.length / ms : 0;
}
/** game moves per second in the last generation played */
export const movesPerSecond = (run: Run) => { const g = latest(run); return g && g.ms > 0 ? 1000 * g.moves / g.ms : 0; };

export function totals(runs: readonly Run[]) {
  const live = runs.filter(r => r.status === "evolving");
  return { runs: runs.length, evolving: live.length, queued: runs.filter(r => r.status === "queued").length,
    generations: runs.reduce((a, r) => a + r.history.length, 0),
    movesPerSecond: live.reduce((a, r) => a + movesPerSecond(r), 0), gensPerSecond: live.reduce((a, r) => a + gensPerSecond(r), 0) };
}

/** The challenge: once every one of the four kinds has a run that played at least `generations` generations, which
 *  kind's best snake lived longest? Read at generation `generations` exactly (the best yet up to there), so runs
 *  that went on longer are compared fairly. `ready` is false until all four kinds are there. */
export function challenge(runs: readonly Run[], generations: number) {
  const best: (number | undefined)[] = [undefined, undefined, undefined, undefined];
  for (const r of runs) {
    if (r.history.length < generations) continue;
    const k = kindIndex(r.settings), v = r.history[generations - 1].bestYet;
    if (best[k] === undefined || v > best[k]!) best[k] = v;
  }
  const ready = best.every(v => v !== undefined), top = ready ? Math.max(...(best as number[])) : NaN;
  return { ready, best, winners: ready ? best.flatMap((v, k) => v === top ? [k] : []) : [] };
}

const NAMES = ["Alder", "Birch", "Cedar", "Dune", "Ember", "Fern", "Gale", "Heath", "Iris", "Juniper", "Kelp", "Lark", "Moss", "Nettle", "Oak", "Pine",
  "Quartz", "Reed", "Sage", "Thorn", "Umber", "Vale", "Willow", "Yarrow"];

/** The lab: its runs, and the workers playing them. Kept in memory only. */
export class Lab {
  runs: Run[] = [];
  version = 0;
  private nextID = 1;
  private workers = new Map<number, WorkerLike>();
  private busy = new Set<number>();          // runs with a generation being played right now
  private listeners = new Set<() => void>();
  constructor(private make: MakeWorker, public cap: number) {}

  subscribe = (fn: () => void) => { this.listeners.add(fn); return () => { this.listeners.delete(fn); }; };
  snapshot = () => this.version;
  private changed() { this.version++; this.listeners.forEach(fn => fn()); }
  find(id: number) { return this.runs.find(r => r.id === id); }

  add(settings: Settings): Run {
    const id = this.nextID++, run: Run = { id, name: `${NAMES[(id - 1) % NAMES.length]}${id > NAMES.length ? ` ${Math.ceil(id / NAMES.length)}` : ""}`, settings: tidy(settings), status: "queued", history: [] };
    this.runs.push(run);
    this.pump();
    return run;
  }
  /** one run of each of the four kinds, with the same seed and sizes */
  addFour(base: Settings): Run[] { return KINDS.map(k => this.add({ ...base, ...k })); }

  pause(id: number) { const r = this.find(id); if (r && (r.status === "evolving" || r.status === "queued")) { r.status = "paused"; this.pump(); } }
  resume(id: number) { const r = this.find(id); if (r && r.status === "paused") { r.status = "queued"; this.pump(); } }
  pauseAll() { for (const r of this.runs) if (r.status === "evolving" || r.status === "queued") r.status = "paused"; this.pump(); }
  resumeAll() { for (const r of this.runs) if (r.status === "paused") r.status = "queued"; this.pump(); }
  /** end a run early: what it has played is kept, and it cannot go on */
  stop(id: number) { const r = this.find(id); if (r && r.status !== "done" && r.status !== "failed") { r.status = "stopped"; this.release(id); this.pump(); } }
  remove(id: number) { this.release(id); this.runs = this.runs.filter(r => r.id !== id); this.pump(); }
  /** stop every worker (the lab is going away) */
  dispose() { for (const id of [...this.workers.keys()]) this.release(id); }

  private release(id: number) { this.workers.get(id)?.stop(); this.workers.delete(id); this.busy.delete(id); }
  private step(id: number) { if (!this.busy.has(id)) { this.busy.add(id); this.workers.get(id)!.post({ type: "step" }); } }
  /** start queued runs while there is room, and tell everyone the lab changed */
  private pump() {
    for (const id of toStart(this.runs, this.cap)) {
      const run = this.find(id)!;
      run.status = "evolving";
      let worker = this.workers.get(id);
      try {
        if (!worker) {
          worker = this.make(m => this.heard(id, m));
          this.workers.set(id, worker);
          worker.post({ type: "init", settings: run.settings });
        }
        this.step(id);
      } catch (error) { this.fail(run, String(error)); }
    }
    this.changed();
  }
  private fail(run: Run, message: string) { run.status = "failed"; run.error = message; this.release(run.id); }
  private heard(id: number, m: FromWorker) {
    const run = this.find(id);
    if (!run) return;
    this.busy.delete(id);
    if (m.type === "failed") { this.fail(run, m.message); this.pump(); return; }
    if (!record(run, m.gen)) return;
    if (run.history.length >= run.settings.generations) { if (run.status !== "stopped") run.status = "done"; this.release(id); }
    else if (run.status === "evolving") { this.step(id); this.changed(); return; }
    this.pump();   // this run stopped playing (done, paused, or waiting): its place is free
  }
}
