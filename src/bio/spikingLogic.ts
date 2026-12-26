import { SpikingNeuron, Train } from "../kit/bio";
import data from "./spikingLogic.json";

export const ROWS = [[0, 0], [0, 1], [1, 0], [1, 1]];
export const XOR = [false, true, true, false];

/** The episode's neuron: every weight +1, synapse strength q, starting at the real membrane's rest. */
export const neuron = (inputs: number, q: number) =>
  new SpikingNeuron({ w: Array<number>(inputs).fill(1), q, tauS: data.tau_s, dt: data.dt, start: data.rest as [number, number] });

/** The episode's test of one input pattern: hold it for 400 ms (on = 200 Hz, off = silent); the answer is 1 if the
 *  neuron spikes at all after the first 100 ms. start: where in its cycle each input begins (0-1). */
export function fires(on: number[], q: number, start: number[]): boolean {
  const unit = neuron(on.length, q), trains = start.map(s => new Train(s)), x = new Float64Array(on.length);
  const steps = Math.floor(data.ms / data.dt), settle = Math.floor(data.settle_ms / data.dt);
  for (let t = 0; t < steps; t++) {
    for (let i = 0; i < on.length; i++) x[i] = trains[i].tick(on[i] * data.one_hz, data.dt);
    if (unit.step(x) && t >= settle) return true;
  }
  return false;
}

/** One neuron's answers to 00, 01, 10, 11 at one input timing. */
export const truthTable = (q: number, start: number[]) => ROWS.map(row => fires(row, q, start));
