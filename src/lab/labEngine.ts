/** The evolution lab's use of the WebAssembly engine: one evolution answering a worker's messages, a brain as plain
 *  numbers and back, and one life of one brain in the shape the world view draws. */
import { Brain, EVENT, Evolution, GAME, Life } from "../engine";
import { type Deal, type Event, FOOD, BONUS, POISON, PREDATOR, Game, LIFE, S } from "../worm/life";
import type { BrainData, FromWorker, Gen, ToWorker } from "./labCore";

const R = LIFE.rules;

/** copy an engine brain's numbers out of the engine */
export const brainData = (b: Brain): BrainData => ({ game: b.game, win: b.win, wrec: b.wrec, thr: b.thr, bias: b.bias, leak: b.leak,
  plastic: b.plastic, rate: b.rate, fade: b.fade, ticks: b.ticks });
/** an engine brain from kept numbers (call .free() on it when done) */
export const brainOf = (d: BrainData) => new Brain(d.game, d.win, d.wrec, d.thr, d.bias, d.leak, d.plastic, d.rate, d.fade, d.ticks);

/** One evolution, driven by messages: "init" makes it, each "step" plays one generation and reports it.
 *  The engine must be loaded before the first message is handled. */
export function serve(post: (m: FromWorker) => void, now: () => number = () => performance.now()) {
  let evo: Evolution | undefined, games = 0;
  return (m: ToWorker) => {
    try {
      if (m.type === "init") {
        const s = m.settings;
        evo?.free();
        evo = new Evolution(GAME.predator, s.population, s.kept, s.games, s.moveCap, s.seed, s.plastic, s.capacitor);
        games = s.games;
        return;
      }
      if (!evo) throw new Error("the run was asked to play before it was set up");
      const t = now(), [best, average, bestYet] = evo.step_generation(), ms = now() - t;
      const brain = evo.best_brain(), generation = evo.generation;
      const gen: Gen = { generation, best, average, bestYet, moves: evo.moves_played, ms, brain: brainData(brain),
        seeds: Array.from({ length: games }, (_, k) => evo!.game_seed(generation - 1, k)) };
      brain.free();
      post({ type: "gen", gen });
    } catch (error) { post({ type: "failed", message: error instanceof Error ? error.message : String(error) }); }
  };
}

/** The engine's `Life`, in the shape of the page's own `Game`, which is what the world view draws. It is a `Game`
 *  only so the view accepts it: nothing of the page's game rules runs. `sync` copies the engine's state in. */
export class EngineGame extends Game {
  private bonusAt = -1;
  private cells: Int32Array = new Int32Array(0);
  constructor(life: Life, seed: number) {
    const colour = Array.from(life.colours()), things = life.things();
    // the view only reads `deal` to choose the look of the ground: give it numbers that differ from game to game
    const deal: Deal = { startDir: life.heading, seq: [seed & 0xfff, (seed >>> 12) & 0xfff, seed >>> 24], bseq: [0], colour, hunter: Math.max(0, things[PREDATOR]) };
    super(deal);
    this.own = 1_000_000;                     // any number larger than a snake is long
    this.stamp.fill(-1e9);
    this.sync(life);
  }
  override get bonusCell() { return Math.max(0, this.bonusAt); }
  override get bonusThere() { return this.bonusAt >= 0; }
  /** copy the engine life's state: where everything is, health, counts */
  sync(life: Life) {
    const things = life.things(), body = life.body(), head = life.head, eaten = life.eaten();
    for (const cell of this.cells) this.stamp[cell] = -1e9;
    for (let k = body.length - 1; k >= 0; k--) this.stamp[body[k]] = this.own - k;       // cell k of the snake, head first
    this.cells = body;
    this.r = Math.floor(head / S); this.c = head % S; this.dir = life.heading; this.length = life.length;
    this.t = life.moves; this.life = life.life; this.alive = life.alive; this.health = life.health; this.stuck = life.stuck;
    this.rest = life.predator_resting ? 1 : 0;
    this.food = things[FOOD]; this.poison = things[POISON]; this.bonusAt = things[BONUS];
    if (things[PREDATOR] >= 0) this.hunter = things[PREDATOR];
    this.count = [eaten[0], eaten[1], eaten[2]];
  }
}

/** What the engine's event bits did to health, one entry per thing that happened, in the order the game applies
 *  them. `before` is the health before the move. Also returns the health the rules give after the move, which a
 *  test compares with the engine's own. */
export function eventsOf(bits: number, move: number, before: number): { events: Event[]; after: number } {
  const events: Event[] = [];
  let h = before;
  const note = (kind: Event["kind"], thing: number | undefined, next: number) => { events.push({ move, kind, thing, health: next - h }); h = next; };
  const hurt = (amount: number) => Math.min(h, Math.max(h - amount, R.floor));           // no hurt takes health below the floor
  if (bits & EVENT.food) note("ate", FOOD, Math.max(h, R.foodTo));
  if (bits & EVENT.bonus) note("ate", BONUS, Math.max(h, R.bonusTo));
  if (bits & EVENT.poison) note("poisoned", POISON, hurt(R.poison));
  if (bits & EVENT.bumped) note("bumped", undefined, hurt(R.bump));
  if (bits & EVENT.bitten) note("bitten", PREDATOR, hurt(R.bite));
  return { events, after: h - R.decay };
}

/** One life of one kept brain in one seeded game, a move at a time, with everything the page shows about it. */
export class LifeSim {
  readonly brain: Brain; readonly life: Life; readonly game: EngineGame;
  readonly colours: number[];
  /** the sense-to-inter weights the snake was born with, 12 x 17 */
  readonly born: Int8Array;
  events: Event[] = []; health: number[]; stride = 1;
  tally = [0, 1, 2, 3].map(() => ({ helped: 0, hurt: 0 })); bumps = 0;
  senses!: Float64Array; outputs!: Float64Array; charges!: Float64Array; weights!: Int8Array;
  private freed = false;
  constructor(readonly data: BrainData, readonly seed: number) {
    this.brain = brainOf(data);
    this.life = new Life(this.brain, seed);
    this.colours = Array.from(this.life.colours());
    this.born = this.life.weights();
    this.game = new EngineGame(this.life, seed);
    this.health = [this.life.health];
    this.refresh();
  }
  get alive() { return this.life.alive; }
  get moves() { return this.life.moves; }
  /** one game move. -> is the snake still alive */
  step(): boolean {
    const life = this.life;
    if (this.freed || !life.alive) return false;
    const before = life.health, alive = life.step();
    for (const ev of eventsOf(life.event, life.moves, before).events) {
      this.events.push(ev);
      if (this.events.length > 400) this.events.shift();
      if (ev.thing === undefined) this.bumps++; else this.tally[this.colours[ev.thing]][ev.kind === "ate" ? "helped" : "hurt"]++;
    }
    if (life.moves % this.stride === 0) {
      this.health.push(Math.max(life.health, 0));
      if (this.health.length > 600) { this.health = this.health.filter((_, i) => i % 2 === 0); this.stride *= 2; }   // keep the whole life in the strip
    }
    return alive;
  }
  /** read the picture's numbers out of the engine: once a frame is enough */
  refresh() {
    if (this.freed) return;
    const life = this.life;
    this.game.sync(life);
    this.senses = life.senses(); this.outputs = life.outputs(); this.charges = life.charges(); this.weights = life.weights();
  }
  /** give the engine its memory back */
  free() { if (!this.freed) { this.freed = true; this.life.free(); this.brain.free(); } }
}
