/** The digit lesson's network: 784 → 16 → 16 → 10, trained by tools/train-digits.py. */
import trained from "./net.json";

export type Layer = { weights: number[][]; bias: number[] };
export type Net = { sizes: number[]; testAccuracy: number; layers: Layer[]; samples: string[] };
export const NET = trained as Net;

const sigmoid = (z: number) => 1 / (1 + Math.exp(-z));

/** Every layer's activations: [input, hidden 1, hidden 2, output]. Hidden layers are sigmoid; the output is softmax. */
export function forward(net: Net, input: readonly number[]): number[][] {
  const acts = [Array.from(input)];
  net.layers.forEach((layer, i) => {
    const prev = acts[i];
    const z = layer.weights.map((row, j) => row.reduce((s, w, k) => s + w * prev[k], layer.bias[j]));
    if (i < net.layers.length - 1) acts.push(z.map(sigmoid));
    else { const m = Math.max(...z), e = z.map(v => Math.exp(v - m)), t = e.reduce((a, b) => a + b); acts.push(e.map(v => v / t)); }
  });
  return acts;
}

export const argmax = (v: readonly number[]) => v.indexOf(Math.max(...v));

/** A stored test image (hex bytes) as 784 inputs in [0, 1]. */
export const sample = (hex: string) => Array.from({ length: 784 }, (_, i) => parseInt(hex.slice(i * 2, i * 2 + 2), 16) / 255);

/** MNIST's last step: shift a 28×28 image so its centre of mass sits at (14, 14). */
export function centre(img: readonly number[]): number[] {
  let m = 0, sx = 0, sy = 0;
  img.forEach((v, i) => { m += v; sx += v * (i % 28); sy += v * Math.floor(i / 28); });
  if (m === 0) return Array.from(img);
  const dx = Math.round(13.5 - sx / m), dy = Math.round(13.5 - sy / m);
  return Array.from({ length: 784 }, (_, i) => {
    const x = (i % 28) - dx, y = Math.floor(i / 28) - dy;
    return x >= 0 && x < 28 && y >= 0 && y < 28 ? img[y * 28 + x] : 0;
  });
}
