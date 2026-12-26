/** ONNX: the model is a protobuf; read just the graph's nodes, weights and shapes with a minimal decoder. */
import { network, size, type Dim, type Layer, type Network, type Tensor } from "./network";

type Field = [number, number | Uint8Array]; // [field number, varint value or bytes]
const utf8 = new TextDecoder();
const DTYPE: Record<number, string> = { 1: "float32", 2: "uint8", 3: "int8", 4: "uint16", 5: "int16", 6: "int32", 7: "int64", 9: "bool", 10: "float16", 11: "float64", 12: "uint32", 13: "uint64", 16: "bfloat16" };

function fields(b: Uint8Array): Field[] {
  const out: Field[] = [];
  let p = 0;
  const varint = () => { let r = 0, s = 1, x; do { x = b[p++]; r += (x & 127) * s; s *= 128; } while (x & 128 && p < b.length); return r; };
  while (p < b.length) {
    const key = varint(), wire = key % 8, field = Math.floor(key / 8);
    if (wire === 0) out.push([field, varint()]);
    else if (wire === 2) { const n = varint(); out.push([field, b.subarray(p, p + n)]); p += n; }
    else if (wire === 1) p += 8;
    else if (wire === 5) p += 4;
    else throw new Error("This is not an ONNX file (bad protobuf data).");
  }
  return out;
}
const all = (fs: Field[], n: number) => fs.filter(f => f[0] === n).map(f => f[1]);
const bytes = (fs: Field[], n: number) => all(fs, n).filter((v): v is Uint8Array => typeof v !== "number");
const text = (fs: Field[], n: number) => { const v = bytes(fs, n)[0]; return v ? utf8.decode(v) : ""; };
const num = (fs: Field[], n: number) => all(fs, n).find((v): v is number => typeof v === "number");

/** Repeated int64 fields arrive packed (one bytes field of varints) or as one varint each. */
const ints = (fs: Field[], n: number) => all(fs, n).flatMap(v => typeof v === "number" ? [v] : packed(v));
function packed(v: Uint8Array) { const out: number[] = []; let p = 0; while (p < v.length) { let r = 0, s = 1, x; do { x = v[p++]; r += (x & 127) * s; s *= 128; } while (x & 128); out.push(r); } return out; }

function valueInfo(b: Uint8Array): Tensor {
  const v = fields(b), tensor = fields(bytes(fields(bytes(v, 2)[0] ?? new Uint8Array()), 1)[0] ?? new Uint8Array());
  const dims = bytes(fields(bytes(tensor, 2)[0] ?? new Uint8Array()), 1).map((d): Dim => { const f = fields(d); return num(f, 1) ?? (text(f, 2) || "?"); });
  return { name: text(v, 1), shape: dims, dtype: DTYPE[num(tensor, 1) ?? 0] ?? "?" };
}

export function readOnnx(file: Uint8Array): Network {
  const model = fields(file), graphBytes = bytes(model, 7)[0];
  if (!graphBytes) throw new Error("This is not an ONNX model: it has no graph.");
  const graph = fields(graphBytes);
  const weights = new Map(bytes(graph, 5).map(b => {
    const t = fields(b), name = text(t, 8);
    return [name, { name, shape: ints(t, 1), dtype: DTYPE[num(t, 2) ?? 0] ?? "?" } as Tensor];
  }));
  const shapes = new Map([...bytes(graph, 13), ...bytes(graph, 12)].map(b => { const t = valueInfo(b); return [t.name, t.shape]; }));
  const layers = bytes(graph, 1).map((b): Layer => {
    const n = fields(b), inputs = bytes(n, 1).map(v => utf8.decode(v)), output = bytes(n, 2).map(v => utf8.decode(v))[0];
    const attrs = Object.fromEntries(bytes(n, 5).map(a => fields(a)).filter(a => num(a, 3) !== undefined).map(a => [text(a, 1), num(a, 3)!]));
    return { name: text(n, 3) || output || "", op: text(n, 4), params: inputs.flatMap(i => weights.get(i) ?? []), attrs, out: shapes.get(output) };
  });
  return network("ONNX", layers, {
    producer: [text(model, 2), text(model, 3)].filter(Boolean).join(" "),
    inputs: bytes(graph, 11).map(valueInfo).filter(t => !weights.has(t.name)),
    outputs: bytes(graph, 12).map(valueInfo),
    params: [...weights.values()].reduce((s, t) => s + size(t.shape), 0), // shared weights count once
  });
}
