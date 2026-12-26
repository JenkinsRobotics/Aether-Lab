import { BioNeuron, SpikingNeuron } from "../kit/bio";
import data from "./bioKnobs.json";

/** Episode 11's live single neuron: one input train -> synapse -> the bio membrane, with the episode's knobs.
 *      tau_s   synapse time (ms): how long one input spike's current lasts
 *      tau_n   potassium time (ms): how fast the potassium channels open
 *      slow    everything 10 times slower: membrane, potassium, synapse, input frequency and the time step
 *  The pulse one input spike adds is scaled so the average current is the same at every synapse time
 *  (pulse = 5 * 10 / synapse ms). In the episode, training sets the weights and does that job. */
export type View = { hz: number; tau_s: number; tau_n: number; slow: boolean };
export type Setting = typeof data.settings[number];
export const SETTINGS = data.settings, BASE = SETTINGS[0];

export const timeOf = (v: { slow: boolean }) => v.slow ? 10 : 1;
export const pulse = (tauS: number) => data.q * data.tau_s / tauS;
/** The neuron for a view, its time step (ms) and its input frequency (Hz). */
export function neuron(v: View): { unit: SpikingNeuron; dt: number; hz: number } {
  const time = timeOf(v), dt = data.dt * time;
  const unit = new SpikingNeuron({ w: [1], cell: new BioNeuron({ C: time, tau_n: v.tau_n * time }), q: pulse(v.tau_s), tauS: v.tau_s * time, dt, start: data.rest as [number, number] });
  return { unit, dt, hz: v.hz / time };
}
/** The live view a measured setting loads. */
export const viewOf = (s: Setting, hz?: number): View => ({ hz: Math.min(hz ?? s.max_hz * s.time, s.max_hz * s.time), tau_s: s.tau_s / s.time, tau_n: s.tau_n / s.time, slow: s.time > 1 });

const mean = (v: number[]) => v.reduce((a, b) => a + b, 0) / v.length;
const LAST = data.read.length - 1;
/** Does this setting, after the longest listen, match the static network on the same 500 digits? */
export const matchesStatic = (s: Setting) => s.listen[LAST] >= data.static.same_500;
/** The confirmation on all 10,000 digits, 3 trainings each: the two means, and the verdict. "level" = the difference is
 *  smaller than the spread between the static network's own three trainings. */
export function confirmed() {
  const c = data.confirm, statics = mean(c.static), spiking = mean(c.runs.map(r => r.listen[LAST]));
  const spread = Math.max(...c.static) - Math.min(...c.static), gap = spiking - statics;
  return { statics, spiking, spread, gap, verdict: Math.abs(gap) <= spread ? "level" as const : gap > 0 ? "ahead" as const : "behind" as const };
}
