import type { Layer, Network } from "./network";
import { size } from "./network";
import { readOnnx } from "./onnx";
import { readSafetensors, readTorch } from "./torch";

export const ACCEPT = ".onnx,.pt,.pth,.bin,.safetensors,.json";

/** Read an exported Aether Lab trained network (.json) into the unified Network viewer shape. */
function readAetherJson(file: Uint8Array): Network {
  const parsed = JSON.parse(new TextDecoder().decode(file)) as {
    format?: string;
    name?: string;
    sizes?: number[];
    regime?: string;
    activation?: string;
    layers?: { weights: number[][]; bias: number[] }[];
  };
  if (parsed.format !== "aether-lab-json-v1" || !Array.isArray(parsed.layers) || !Array.isArray(parsed.sizes)) {
    throw new Error("Unrecognised JSON network file. Export a trained network from Aether Lab, or drop an ONNX / PyTorch / safetensors file.");
  }
  const dtype = parsed.regime === "float32" ? "float32" : parsed.regime ?? "trinary";
  const layers: Layer[] = [];
  let totalParams = 0;
  parsed.layers.forEach((l, i) => {
    const outDim = l.weights.length;
    const inDim = l.weights[0]?.length ?? 0;
    const wShape = [outDim, inDim];
    const bShape = [outDim];
    totalParams += size(wShape) + size(bShape);
    layers.push({
      name: `layer_${i + 1}`,
      op: parsed.regime && parsed.regime !== "float32" ? "BitLinear" : "Linear",
      params: [
        { name: `layer_${i + 1}.weight`, shape: wShape, dtype },
        { name: `layer_${i + 1}.bias`, shape: bShape, dtype: "float32" },
      ],
      out: [1, outDim],
    });
    if (i < parsed.layers!.length - 1) {
      layers.push({
        name: `act_${i + 1}`,
        op: parsed.regime === "jr-tri-band" ? "TriBand" : (parsed.activation ?? "tanh"),
        params: [],
        out: [1, outDim],
      });
    }
  });
  return {
    format: "Aether Lab JSON",
    producer: `${parsed.name ?? "Trained network"} (${dtype})`,
    inputs: [{ name: "input", shape: [1, parsed.sizes[0]], dtype: "float32" }],
    outputs: [{ name: "output", shape: [1, parsed.sizes[parsed.sizes.length - 1]], dtype: "float32" }],
    layers,
    params: totalParams,
  };
}

/** Pick the reader from the file's contents, not just its name: zips are PyTorch, JSON is Aether Lab or safetensors, else ONNX. */
export function readNetwork(name: string, file: Uint8Array): Network {
  if (file[0] === 0x50 && file[1] === 0x4b) return readTorch(file);
  if (/\.json$/i.test(name) || file[0] === 0x7b) return readAetherJson(file);
  if (/\.safetensors$/i.test(name) || file[8] === 0x7b) return readSafetensors(file);
  if (/\.(pt|pth|bin)$/i.test(name)) throw new Error("This PyTorch file isn't a zip archive. Files saved before PyTorch 1.6 aren't supported; re-save it with torch.save.");
  return readOnnx(file);
}
