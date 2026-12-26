import { BioNeuron, Membrane, Synapse } from "../kit/bio";
import data from "./spikingCircuits.json";

/** A circuit as labs/bio-perceptron/ep03_spiking_circuits/export_lesson.py dumps it from the episode's SpikeBoard:
 *  W[neuron][wire] is -1 / 0 / +1, bias is the static threshold turned into a current. */
export type CircuitData = { inputs: string[]; outputs: string[]; ticks: number; wires: string[]; names: string[]; W: number[][]; bias: number[] };
export const CIRCUITS = data.circuits as Record<string, CircuitData>;
export const STEPS = data.steps, DT = data.dt;
/** The spike train of an input held at 1, one entry per step of a half tick. */
export const HELD = new Uint8Array(STEPS);
for (const t of data.held) HELD[t] = 1;

/** The app's copy of the episode's SpikeBoard. One tick: every neuron listens to the trains its inputs fired during
 *  the previous tick. Settle half: the synapses fill while the neurons are held at rest. Listen half: the same
 *  trains again, the neurons released. begin() + advance() run a tick a few steps at a time for the live view. */
export class SpikeBoard {
  body: Membrane; syn: Synapse[]; current: Float64Array;
  trains: Uint8Array[]; next: Uint8Array[]; state: number[];
  step = 0; total = 0; listenFrom = 0;
  private x: (Uint8Array | null)[] = [];
  constructor(public d: CircuitData) {
    const n = d.names.length;
    this.body = new Membrane(new BioNeuron(), n, DT, "exp2", data.rest as [number, number]);
    this.syn = d.wires.map(() => new Synapse(DT, data.tau_s, data.k));
    this.current = new Float64Array(n); this.state = Array<number>(n).fill(0);
    this.trains = d.names.map(() => new Uint8Array(STEPS)); this.next = d.names.map(() => new Uint8Array(STEPS));
  }
  /** Forget everything: every wire silent. */
  reset() { this.trains.forEach(t => t.fill(0)); this.state.fill(0); this.step = this.total = 0; this.body.reset(); this.syn.forEach(s => s.reset()); }
  get listening() { return this.step >= this.listenFrom; }
  get done() { return this.step >= this.total; }
  out(name: string) { return this.state[this.d.names.indexOf(name)]; }
  /** Start a tick with these inputs (0 / 1 per input name) held. */
  begin(inputs: Record<string, number>, settle = true) {
    this.x = this.d.wires.map(w => w in inputs ? (inputs[w] ? HELD : null) : this.trains[this.d.names.indexOf(w)]);
    this.body.reset(); this.syn.forEach(s => s.reset());
    this.next.forEach(t => t.fill(0));
    this.step = 0; this.listenFrom = settle ? STEPS : 0; this.total = this.listenFrom + STEPS;
  }
  /** Run up to `count` steps of the tick; true when the tick is finished. */
  advance(count: number): boolean {
    const { W, bias, names } = this.d;
    for (; count > 0 && this.step < this.total; count--, this.step++) {
      const t = this.step % STEPS, listen = this.listening;
      for (let w = 0; w < this.syn.length; w++) this.syn[w].step(this.x[w] ? this.x[w]![t] : 0);
      for (let i = 0; i < names.length; i++) {
        let sum = 0;
        for (let w = 0; w < this.syn.length; w++) if (W[i][w]) sum += W[i][w] * this.syn[w].s;
        this.current[i] = data.u * sum + bias[i];
      }
      if (!listen) continue;                               // settle half: neurons held at rest
      this.body.step(this.current);
      for (let i = 0; i < names.length; i++) this.next[i][t] = this.body.up[i];
    }
    if (!this.done) return false;
    if (this.total) {
      [this.trains, this.next] = [this.next, this.trains];
      this.state = this.trains.map(t => t.includes(1) ? 1 : 0);
      this.total = 0; this.step = 0;
    }
    return true;
  }
  /** One whole tick. */
  tick(inputs: Record<string, number>, settle = true) { this.begin(inputs, settle); this.advance(Infinity); return this.state; }
}

export type Row = { x: number[]; got: number[]; want: number[] };
/** The answer the circuit should give for one input row. */
export const truth = (id: string, x: number[]) => { const k = x.reduce((a, v) => a + v, 0); return id === "xor" ? [k & 1] : [k & 1, k >> 1]; };

/** circuits.py's own check, as the episode runs it: one board, every input row in order, each held for d.ticks ticks. */
export function check(id: string, settle: boolean): Row[] {
  const d = CIRCUITS[id], board = new SpikeBoard(d), rows: Row[] = [];
  for (let r = 0; r < 1 << d.inputs.length; r++) {
    const x = d.inputs.map((_, i) => r >> (d.inputs.length - 1 - i) & 1);
    const held = Object.fromEntries(d.inputs.map((n, i) => [n, x[i]]));
    for (let k = 0; k < d.ticks; k++) board.tick(held, settle);
    rows.push({ x, got: d.outputs.map(o => board.out(o)), want: truth(id, x) });
  }
  return rows;
}
