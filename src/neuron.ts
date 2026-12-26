/** Lesson 1: a single neuron. out = step(w1·x + w2·y + b). */
export type Neuron = { w1: number; w2: number; b: number };
export type Point = { x: number; y: number; label: 0 | 1 };

export const fire = (n: Neuron, x: number, y: number): 0 | 1 => (n.w1 * x + n.w2 * y + n.b > 0 ? 1 : 0);

export const accuracy = (n: Neuron, points: readonly Point[]) =>
  points.filter(p => fire(n, p.x, p.y) === p.label).length / points.length;

/** The neuron whose line passes through two points you drew. Of the two ways round (which side fires), it takes
 *  the one that gets more of `points` right. Weights are scaled so the larger is 1, to stay on the sliders. */
export function through(a: { x: number; y: number }, b: { x: number; y: number }, points: readonly Point[]): Neuron | null {
  const w1 = -(b.y - a.y), w2 = b.x - a.x, size = Math.max(Math.abs(w1), Math.abs(w2));
  if (size < 0.02) return null; // a click, not a line
  const one = { w1: w1 / size, w2: w2 / size, b: -(w1 * a.x + w2 * a.y) / size };
  const other = { w1: -one.w1, w2: -one.w2, b: -one.b };
  return accuracy(other, points) > accuracy(one, points) ? other : one;
}

/** Two linearly separable clusters in [-1, 1]². */
export const POINTS: readonly Point[] = [
  { x: -0.7, y: 0.5, label: 1 }, { x: -0.4, y: 0.8, label: 1 }, { x: -0.1, y: 0.6, label: 1 },
  { x: -0.6, y: 0.1, label: 1 }, { x: 0.1, y: 0.85, label: 1 }, { x: -0.85, y: -0.1, label: 1 },
  { x: 0.6, y: -0.4, label: 0 }, { x: 0.3, y: -0.75, label: 0 }, { x: 0.8, y: 0.1, label: 0 },
  { x: 0.05, y: -0.3, label: 0 }, { x: 0.5, y: 0.35, label: 0 }, { x: -0.2, y: -0.8, label: 0 },
];

/** Starting point: right idea, wrong angle — about two thirds correct. */
export const START: Neuron = { w1: 0, w2: 1, b: -0.2 };
