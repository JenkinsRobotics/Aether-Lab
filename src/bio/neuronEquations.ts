import { BioNeuron, SPIKE_MV, type Knobs } from "../kit/bio";

/** The app's ports of the other neuron equations of labs/bio-perceptron/ep12_equations/equations.py, each tested
 *  against a recording of the Python model (equations.test.ts). A neuron has a voltage V and one second state u.
 *
 *      Bio        the kit's membrane (bio_neuron.py), stepped with "exp2". u = the open potassium channels.
 *      Cortical   Izhikevich's simple model:  v' = 0.04 v² + 5 v + 140 - u + I,   u' = a (b v - u).
 *                 At v = 30 the spike is written in: v goes back to c, and the brake u grows by d.
 *      LIF        leaky integrate-and-fire:  v' = (rest - v + I) / tau.  At the threshold: one spike, back to rest.
 *                 u is not used.
 *
 *  A written-in spike is drawn at PEAK mV for one step, so the usual "voltage crosses -20 mV upward" counts it. */
export const PEAK = 30;
export interface Equation { step(V: number, u: number, I: number, dt: number): [number, number] }

export class Bio implements Equation {
  cell: BioNeuron;
  constructor(knobs: Partial<Knobs> = {}) { this.cell = new BioNeuron(knobs); }
  step(V: number, u: number, I: number, dt: number) { return this.cell.step(V, u, I, dt, "exp2"); }
}

export type CorticalKnobs = { a: number; b: number; c: number; d: number };
export class Cortical implements Equation {
  constructor(public p: CorticalKnobs) {}
  step(V: number, u: number, I: number, dt: number): [number, number] {
    const { a, b, c, d } = this.p;
    if (V >= PEAK) { V = c; u = u + d; }                      // the written-in reset after a spike
    for (let k = 0; k < 2; k++) V = V + dt / 2 * (0.04 * V * V + 5 * V + 140 - u + I);   // two half steps for the voltage
    V = Math.min(V, PEAK);
    return [V, u + dt * a * (b * V - u)];
  }
}

export type LIFKnobs = { rest: number; threshold: number; tau_ms: number };
export class LIF implements Equation {
  constructor(public p: LIFKnobs) {}
  step(V: number, u: number, I: number, dt: number): [number, number] {
    const { rest, threshold, tau_ms } = this.p;
    if (V >= PEAK) V = rest;
    V = V + dt / tau_ms * (rest - V + I);
    return [V >= threshold ? PEAK : V, u];
  }
}

export type Kind = "bio" | "cortical" | "lif";
export const equation = (kind: Kind, p: Record<string, number>): Equation =>
  kind === "bio" ? new Bio(p as Knobs) : kind === "cortical" ? new Cortical(p as CorticalKnobs) : new LIF(p as LIFKnobs);

/** One neuron of any equation, stepped dt ms at a time from its resting state. */
export class Cell {
  V: number; u: number; up = false;
  constructor(public eq: Equation, public dt: number, public rest: [number, number]) { [this.V, this.u] = rest; }
  reset() { [this.V, this.u] = this.rest; this.up = false; }
  /** One step with input current I. Returns true when the neuron spikes (its voltage crosses -20 mV upward). */
  step(I: number): boolean {
    const before = this.V;
    [this.V, this.u] = this.eq.step(before, this.u, I, this.dt);
    return this.up = this.V >= SPIKE_MV && before < SPIKE_MV;
  }
}

/** The neuron's frequency (Hz) for a steady input current, measured as the episode does (train_spiking.py's
 *  measure_curve): run `ms`, count the spikes after the first `settle` ms. */
export function rateAt(cell: Cell, I: number, ms: number, settle: number): number {
  const T = Math.trunc(ms / cell.dt), skip = Math.trunc(settle / cell.dt);
  let spikes = 0;
  cell.reset();
  for (let t = 0; t < T; t++) if (cell.step(I) && t >= skip && t > 0) spikes++;
  return spikes / ((T - skip) * cell.dt / 1000);
}
