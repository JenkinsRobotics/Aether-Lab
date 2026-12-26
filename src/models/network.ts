/** A trained network's shape, read from a file without running it. */
export type Dim = number | string; // string = a named dimension such as "batch"
export type Tensor = { name: string; shape: Dim[]; dtype: string };
export type Layer = { name: string; op: string; params: Tensor[]; attrs?: Record<string, number>; out?: Dim[] };
export type Network = { format: string; producer?: string; inputs: Tensor[]; outputs: Tensor[]; layers: Layer[]; params: number };

export const size = (shape: Dim[]) => shape.reduce<number>((n, d) => n * (typeof d === "number" ? d : 1), 1);
/** Learned weights are floats; integer tensors in a graph are constants such as a Reshape's target shape. */
export const isWeight = (t: Tensor) => !/^(u?int|bool|[iu]\d)/.test(t.dtype);
export const learned = (l: Layer) => l.params.some(isWeight);
export const shapeText = (shape: Dim[]) => shape.length ? shape.join(" × ") : "scalar";

export function network(format: string, layers: Layer[], extra: Partial<Network> = {}): Network {
  return { format, inputs: [], outputs: [], layers, params: layers.reduce((n, l) => n + l.params.reduce((m, t) => m + size(t.shape), 0), 0), ...extra };
}

/** Weights-only files (a state dict): group tensors by their layer prefix and name each layer from its weight's shape. */
export function fromTensors(format: string, tensors: Tensor[]): Network {
  const groups = new Map<string, Tensor[]>();
  for (const t of tensors) {
    const cut = t.name.lastIndexOf("."), key = cut < 0 ? t.name : t.name.slice(0, cut);
    groups.set(key, [...(groups.get(key) ?? []), t]);
  }
  const layers = [...groups].map(([name, params]): Layer => {
    const w = params.find(t => t.name.endsWith("weight"))?.shape.length;
    const has = (s: string) => params.some(t => t.name.endsWith(s));
    const op = has("running_mean") ? "BatchNorm" : w === 2 ? (/embed/i.test(name) ? "Embedding" : "Linear")
      : w === 3 ? "Conv1d" : w === 4 ? "Conv2d" : w === 5 ? "Conv3d" : w === 1 ? "Norm" : "Parameters";
    return { name, op, params };
  });
  return network(format, layers);
}

/** For a plain stack of fully connected layers, the width of every column of neurons (input first); otherwise null. */
export function widths(net: Network): number[] | null {
  const dense = net.layers.filter(learned);
  const cols: number[] = [];
  for (const l of dense) {
    const w = l.params.find(t => t.shape.length === 2)?.shape;
    if (!w || typeof w[0] !== "number" || typeof w[1] !== "number" || !/^(Linear|Gemm|MatMul)$/.test(l.op)) return null;
    // PyTorch and ONNX Gemm with transB store [out, in]; MatMul and Gemm without transB store [in, out].
    const [inn, out] = l.op === "MatMul" || (l.op === "Gemm" && !l.attrs?.transB) ? [w[0], w[1]] : [w[1], w[0]];
    if (cols.length && cols.at(-1) !== inn) return null;
    if (!cols.length) cols.push(inn);
    cols.push(out);
  }
  return cols.length > 1 ? cols : null;
}
