import { BioNeuron, Membrane, type Knobs } from "../kit/bio";
import data from "./twoState.json";

/** The app's side of labs/bio-perceptron/ep07_two_state_neuron/two_state.py: one membrane with fast potassium, a
 *  holding current, and short pulses. Runs in steps of 0.005 ms, as the episode does (the band moves with the step). */
export const DT = data.dt, TEST = data.test, TOGGLE = data.toggle, TAU_N = data.knobs.tau_n;
export type Kind = "memory" | "always silent" | "always firing";
export const cellOf = (tauN = TAU_N) => new BioNeuron({ ...(data.knobs as Knobs), tau_n: tauN });
const steps = (ms: number) => Math.trunc(ms / DT);

/** The live neuron: a holding current plus one pulse at a time. */
export class TwoState {
  body: Membrane; t = 0; I = 0;
  private amp = 0; private left = 0;
  constructor(public tauN = TAU_N, start = data.start as [number, number]) { this.body = new Membrane(cellOf(tauN), 1, DT, "exp2", start); }
  get V() { return this.body.V[0]; }
  get n() { return this.body.n[0]; }
  get ms() { return this.t * DT; }
  get pulsing() { return this.left > 0 ? this.amp : 0; }
  /** Change the potassium time constant; the voltage and the gate stay where they are. */
  setTau(tauN: number) { this.tauN = tauN; this.body = new Membrane(cellOf(tauN), 1, DT, "exp2", [this.V, this.n]); }
  /** Add `amp` to the input for the next `ms`. */
  pulse(amp: number, ms: number) { this.amp = amp; this.left = steps(ms); }
  /** One step at holding current `hold`; true when the neuron spikes. */
  step(hold: number): boolean {
    this.I = hold + (this.left > 0 ? this.amp : 0);
    if (this.left > 0) this.left--;
    this.t++;
    return this.body.step(this.I) > 0;
  }
}

export type Memory = { before: number; on: number; off: number; kind: Kind };
/** The episode's memory test at one holding current: rest, a + pulse, a − pulse, and the spikes counted before,
 *  between and after. `start` is the state the neuron begins in (Part A begins every current at the rest of its
 *  lowest one). */
export function memory(hold: number, cell = cellOf(), start = data.start as [number, number]): Memory {
  const body = new Membrane(cell, 1, DT, "exp2", start);
  const set = steps(TEST.set_ms), setEnd = steps(TEST.set_ms + TEST.pulse_ms), reset = steps(TEST.reset_ms), resetEnd = steps(TEST.reset_ms + TEST.pulse_ms);
  const offFrom = steps(TEST.off_from_ms), total = steps(TEST.total_ms);
  let before = 0, on = 0, off = 0;
  for (let t = 0; t < total; t++) {
    const up = body.step(hold + (t >= set && t < setEnd ? TEST.amp : 0) - (t >= reset && t < resetEnd ? TEST.amp : 0));
    if (t < set) before += up; else if (t < reset) on += up; else if (t >= offFrom) off += up;
  }
  const kind = before === 0 && on > 50 && off === 0 ? "memory" : before > 0 ? "always firing" : "always silent";
  return { before, on, off, kind };
}

/** Part C: the neuron is switched on, then one more + pulse arrives `b` tenths of a ms after 200 ms. Did it stop? */
export function toggleStops(b: number, amp = TOGGLE.amp, hold = data.B.hold): boolean {
  const body = new Membrane(cellOf(), 1, DT, "exp2", data.B.rest as [number, number]);
  const on = steps(TOGGLE.on_ms), onEnd = steps(TOGGLE.on_ms + TEST.pulse_ms), t0 = steps(TOGGLE.first_ms + b * TOGGLE.apart_ms), t1 = t0 + steps(TOGGLE.pulse_ms);
  const quiet = steps(TOGGLE.quiet_from_ms), total = steps(TOGGLE.total_ms);
  let late = 0;
  for (let t = 0; t < total; t++) {
    const up = body.step(hold + (t >= on && t < onEnd ? TEST.amp : 0) + (t >= t0 && t < t1 ? amp : 0));
    if (t >= quiet) late += up;
  }
  return late === 0;
}

/** Part C's last line: the same toggle pulse on the resting neuron. Does it start firing? */
export function toggleStarts(hold = data.B.hold): boolean {
  const body = new Membrane(cellOf(), 1, DT, "exp2", data.B.rest as [number, number]);
  const t0 = steps(100), t1 = steps(100 + TOGGLE.pulse_ms);
  let spikes = 0;
  for (let t = 0; t < steps(300); t++) { const up = body.step(hold + (t >= t0 && t < t1 ? TOGGLE.amp : 0)); if (t >= t0) spikes += up; }
  return spikes > 50;
}

/** The challenge's rule: among the tested currents, a pair one slider step apart on each edge of the band. */
export function edges(tested: Record<string, Kind>, step = 0.25): { low?: [number, number]; high?: [number, number] } {
  const holds = Object.keys(tested).map(Number).sort((a, b) => a - b), out: { low?: [number, number]; high?: [number, number] } = {};
  for (let i = 1; i < holds.length; i++) {
    const a = holds[i - 1], b = holds[i];
    if (b - a > step + 1e-9) continue;
    if (tested[a] === "always silent" && tested[b] === "memory") out.low = [a, b];
    if (tested[a] === "memory" && tested[b] === "always firing") out.high = [a, b];
  }
  return out;
}
