import { readFileSync } from "node:fs";
import { expect, test } from "vitest";
import { widths } from "./network";
import { readNetwork } from "./open";

const read = (path: string) => readNetwork(path, new Uint8Array(readFileSync(new URL(path, import.meta.url))));

// The same digit network (784 → 16 → 16 → 10) saved four ways by tools/export-digits.py.
test.each([
  ["../../public/networks/digits.onnx", "ONNX"],
  ["fixtures/digits.pt", "PyTorch weights"],
  ["fixtures/digits-model.pt", "PyTorch module"],
  ["fixtures/digits.safetensors", "safetensors"],
])("%s shows the digit network's shape", (path, format) => {
  const net = read(path);
  expect(net.format).toBe(format);
  expect(net.params).toBe(13002);
  expect(widths(net)).toEqual([784, 16, 16, 10]);
  expect(net.layers.find(l => l.params.length)?.params.map(t => t.shape)).toEqual([[16, 784], [16]]);
});

test("ONNX keeps the operations and the graph's input and output shapes", () => {
  const net = read("../../public/networks/digits.onnx");
  expect(net.layers.map(l => l.op)).toEqual(["Gemm", "Sigmoid", "Gemm", "Sigmoid", "Gemm"]);
  expect(net.inputs).toEqual([{ name: "pixels", shape: [1, 784], dtype: "float32" }]);
  expect(net.outputs[0].shape).toEqual([1, 10]);
});

test("a whole saved module keeps its class names, activations included", () => {
  expect(read("fixtures/digits-model.pt").layers.map(l => l.op)).toEqual(["Linear", "Sigmoid", "Linear", "Sigmoid", "Linear"]);
});

test("files that aren't networks fail with a message", () => {
  expect(() => readNetwork("x.pt", new Uint8Array([1, 2, 3, 4, 5, 6, 7, 8, 9]))).toThrow(/zip/);
  expect(() => readNetwork("x.onnx", new TextEncoder().encode("hello world"))).toThrow();
});

test("integer constants in a graph don't count as weights or break the neuron view", () => {
  const w = (shape: number[], dtype = "float32") => ({ name: "t", shape, dtype });
  expect(widths({ format: "ONNX", inputs: [], outputs: [], params: 0, layers: [
    { name: "flatten", op: "Reshape", params: [w([2], "int64")] },
    { name: "fc", op: "Gemm", attrs: { transB: 1 }, params: [w([8, 4]), w([8])] },
    { name: "fc2", op: "MatMul", params: [w([8, 3])] },
  ] })).toEqual([4, 8, 3]);
});
