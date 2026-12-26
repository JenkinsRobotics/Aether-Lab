import { gauss } from "../kit/board";
import data from "./colourCodes.json";

/** One static layer of the universal neuron, as the real layer holds it (labs/neuron/universal_neuron.py, the
 *  `static` branch): no charge, no leak. Every weight in `w` is -1, 0 or +1 times the layer's one `scale`.
 *    sum = w . x + bias
 *    relu: max(0, sum)  ·  step: 1 if sum > 0, else 0  ·  band: +1 above t, -1 below -t, 0 between (t per neuron) */
export type StaticLayer = { out: string; w: number[][]; scale: number; bias: number[]; band?: number[] };
export type Net = { code: string; colours: string[]; table: number[][]; hid: StaticLayer; out: StaticLayer; pairs?: number[][]; pairs_own?: boolean[]; scored: { one: number; two: number | null } };

export function layer(L: StaticLayer, x: number[]): number[] {
  return L.w.map((row, i) => {
    let a = L.bias[i];
    for (let j = 0; j < row.length; j++) a += row[j] * x[j];
    if (L.out === "relu") return Math.max(0, a);
    if (L.out === "step") return a > 0 ? 1 : 0;
    const t = L.band![i];
    return a > t ? 1 : a < -t ? -1 : 0;
  });
}

/** 12 sensors -> 16 hidden neurons (relu) -> the code neurons. */
export function forward(net: Net, x: number[]) {
  const hidden = layer(net.hid, x);
  return { hidden, code: layer(net.out, hidden) };
}

/** What the 12 light sensors give for a colour: each is a fixed mix of its red, green and blue light, plus noise. */
export const sense = (rgb: number[], noise = 0): number[] =>
  data.mix.map(m => m[0] * rgb[0] + m[1] * rgb[1] + m[2] * rgb[2] + (noise ? noise * gauss() : 0));

/** colour_codes.py's reader: the nearest known pattern (smallest sum of differences; the first one on a tie),
 *  and whether no other pattern is equally near. */
export function nearest(out: number[], table: number[][]) {
  const d = table.map(row => row.reduce((a, v, i) => a + Math.abs(out[i] - v), 0)), best = Math.min(...d);
  return { index: d.indexOf(best), alone: d.filter(v => v === best).length === 1 };
}

/** Two colours at once: their two code patterns added on one set of wires, kept to -1 / 0 / +1. */
export const onWires = (a: number[], b: number[]) => a.map((v, i) => Math.max(-1, Math.min(1, v + b[i])));

export const NETS = data.nets as unknown as Record<string, Net>;
/** the row of data.pairs for two colour numbers, in either order */
export const pairIndex = (a: number, b: number) => data.pairs.findIndex(p => p[0] === Math.min(a, b) && p[1] === Math.max(a, b));
