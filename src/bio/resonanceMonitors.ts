import { BioNeuron, Membrane, Rate, SpikingNeuron, type Knobs } from "../kit/bio";
import data from "./resonanceMonitors.json";

export const DT = data.dt, WATCHED = 8;
export const MONITORS = ["amount", "together", "rhythm"] as const;
export type Monitor = typeof MONITORS[number];
/** One state of the watched group: how many are driven, how much later each neighbour starts (ms), how much more
 *  current each neighbour gets (a fraction), and the current. */
export type State = { count: number; late: number; detune: number; current: number };
export const STATES = data.states as (State & { name: string })[];
export type CellName = keyof typeof data.cells;
export const CELLS = Object.keys(data.cells) as CellName[];
const P = data.pulses;
export const PULSE_STEPS = Math.trunc(P.ms / DT);

// ---- Part A: three pulses of the same size, only the gap between them changes ----
/** The input current at step t of a pulse run: the cell's resting input, plus `amp` during each pulse. */
export function pulseCurrent(gap: number, amp: number, rest: number, t: number): number {
  let I = rest;
  for (let k = 0; k < P.count; k++) { const t0 = Math.trunc((P.first + k * gap) / DT); if (t >= t0 && t < t0 + Math.trunc(P.width / DT)) I += amp; }
  return I;
}
/** A fresh membrane of one of Part A's two cells, at its real resting state. */
export const pulseCell = (name: CellName) => new Membrane(new BioNeuron(data.cells[name].knobs as Knobs), 1, DT, "exp2", data.cells[name].rest as [number, number]);
/** Does the cell fire at all during one 60 ms pulse run with this gap? (the episode's test) */
export function pulseFires(name: CellName, gap: number): boolean {
  const body = pulseCell(name), c = data.cells[name];
  let fired = false;
  for (let t = 0; t < PULSE_STEPS; t++) if (body.step(pulseCurrent(gap, c.pulse, c.rest_at, t))) fired = true;
  return fired;
}

// ---- Part B: 8 watched neurons, and three single neurons that listen to all 8 ----
/** The current into watched neuron k at step t since its state began. */
export const watchedCurrent = (s: State, k: number, t: number) =>
  k < s.count && t >= Math.trunc(k * s.late / DT) ? s.current * (1 + s.detune * k) : 0;

export type Reading = { watched: number; amount: number; together: number; rhythm: number };

/** The watched group and its monitors, stepped together. `state` may be changed with restart(). */
export class Watch {
  pop = new Membrane(new BioNeuron(), WATCHED, DT, "exp2", data.pop_rest as [number, number]);
  mon = Object.fromEntries(MONITORS.map(m => { const p = data.monitors[m];
    return [m, new SpikingNeuron({ w: Array<number>(WATCHED).fill(1), bias: p.bias, cell: new BioNeuron(p.knobs as Knobs), q: p.q, tauS: p.tau_s, dt: DT, start: p.rest as [number, number] })]; })) as Record<Monitor, SpikingNeuron>;
  up = Object.fromEntries(MONITORS.map(m => [m, false])) as Record<Monitor, boolean>;
  rate = Object.fromEntries(MONITORS.map(m => [m, new Rate()])) as Record<Monitor, Rate>;
  popRate = new Rate();
  private I = new Float64Array(WATCHED);
  t = 0;                                                   // steps since the state began
  constructor(public state: State) {}
  get ms() { return this.t * DT; }
  /** Start again from rest in a new state. */
  restart(state: State) {
    this.state = state; this.t = 0; this.pop.reset(); this.popRate.reset();
    for (const m of MONITORS) { this.mon[m].reset(); this.rate[m].reset(); this.up[m] = false; }
  }
  /** One step. off: force the watched group's input to 0 (the rest at the end of a state in the episode). */
  step(off = false) {
    for (let k = 0; k < WATCHED; k++) this.I[k] = off ? 0 : watchedCurrent(this.state, k, this.t);
    const spikes = this.pop.step(this.I), now = ++this.t * DT;
    for (let k = 0; k < spikes; k++) this.popRate.mark(now);
    for (const m of MONITORS) if ((this.up[m] = this.mon[m].step(this.pop.up))) this.rate[m].mark(now);
  }
  /** Mean frequencies (Hz) between two times: each watched neuron, and every monitor. */
  reading(from: number, to: number): Reading {
    const hz = (r: Rate) => r.count(from, to) / (to - from) * 1000;
    return { watched: hz(this.popRate) / WATCHED, amount: hz(this.rate.amount), together: hz(this.rate.together), rhythm: hz(this.rate.rhythm) };
  }
}

/** ms one measurement of a state takes: the episode's 200 ms, counted from the moment the state starts from rest. */
export const HOLD = data.seg_ms;
/** Measure one state from rest, as the lesson's challenge does. */
export function measure(state: State): Reading {
  const w = new Watch(state);
  while (w.ms < HOLD) w.step();
  return w.reading(0, HOLD);
}
/** The challenge's rule: the watched neurons fire at the same rate (within 5%) in both, and only one makes `together` fire. */
export const separated = (a: Reading, b: Reading) =>
  a.watched > 0 && b.watched > 0 && Math.abs(a.watched - b.watched) <= 0.05 * Math.max(a.watched, b.watched) && (a.together > 0) !== (b.together > 0);
