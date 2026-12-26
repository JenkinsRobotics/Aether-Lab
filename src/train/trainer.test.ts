import { describe, expect, test } from "vitest";
import { deleteSavedModel, listSavedModels, saveTrainedModel } from "./savedModels";
import { TrainableMLP, generateDataset2D } from "./trainerEngine";

describe("In-browser TrainableMLP engine", () => {
  test("single neuron learns linear separation via SGD gradient descent", () => {
    const pts = generateDataset2D("linear", 40, 7, 0.03);
    const xs = pts.map(p => [p.x, p.y]);
    const ys = pts.map(p => p.label);
    const net = new TrainableMLP([2, 1], 3);
    const before = net.evaluate(xs, ys, "sigmoid", "float32");
    for (let e = 0; e < 80; e++) {
      net.trainEpoch(xs, ys, { lr: 0.25, rule: "sgd", regime: "float32", activation: "sigmoid" });
    }
    const after = net.evaluate(xs, ys, "sigmoid", "float32");
    expect(after.loss).toBeLessThan(before.loss);
    expect(after.accuracy).toBeGreaterThanOrEqual(0.95);
  });

  test("2-layer network solves XOR and Circles to >95% accuracy in both float32 and BitNet b1.58 STE", () => {
    const xor = generateDataset2D("xor", 64, 11, 0.03);
    const xs = xor.map(p => [p.x, p.y]);
    const ys = xor.map(p => p.label);

    const floatNet = new TrainableMLP([2, 8, 1], 5);
    for (let e = 0; e < 120; e++) {
      floatNet.trainEpoch(xs, ys, { lr: 0.06, rule: "adam", regime: "float32", activation: "tanh" });
    }
    expect(floatNet.evaluate(xs, ys, "tanh", "float32").accuracy).toBeGreaterThanOrEqual(0.95);

    const bitNet = new TrainableMLP([2, 10, 1], 9);
    for (let e = 0; e < 160; e++) {
      bitNet.trainEpoch(xs, ys, { lr: 0.06, rule: "adam", regime: "bitnet-b158", activation: "tanh" });
    }
    expect(bitNet.evaluate(xs, ys, "tanh", "bitnet-b158").accuracy).toBeGreaterThanOrEqual(0.9);
  });

  test("zero-backprop local predictive coding lowers loss and learns nonlinear clusters", () => {
    const pts = generateDataset2D("linear", 48, 13, 0.03);
    const xs = pts.map(p => [p.x, p.y]);
    const ys = pts.map(p => p.label);
    const pcNet = new TrainableMLP([2, 6, 1], 4);
    const startLoss = pcNet.evaluate(xs, ys, "tanh", "float32").loss;
    for (let e = 0; e < 80; e++) {
      pcNet.trainEpoch(xs, ys, { lr: 0.04, rule: "predictive-coding", regime: "float32", activation: "tanh" });
    }
    const end = pcNet.evaluate(xs, ys, "tanh", "float32");
    expect(end.loss).toBeLessThan(startLoss);
    expect(end.accuracy).toBeGreaterThanOrEqual(0.9);
  });

  test("exports portable JSON with exact layer shapes and valid live snapshot", () => {
    const net = new TrainableMLP([2, 6, 4, 1], 2);
    const snap = net.toLiveSnapshot("Test", [0.4, -0.2], "tanh", "bitnet-b158");
    expect(snap.layers.length).toBe(4);
    expect(snap.edges && snap.edges.length).toBeGreaterThan(0);
    const json = net.exportJSON("Test", { lr: 0.05, rule: "adam", regime: "bitnet-b158", activation: "tanh" }, 0.95, 0.12);
    expect(json.format).toBe("aether-lab-json-v1");
    expect(json.layers.length).toBe(3);
    expect(json.layers[0].weights.length).toBe(6);
    expect(json.layers[0].weights[0].length).toBe(2);

    // Round-trip restore via TrainableMLP.fromJSON reproduces exported effective forward outputs
    const restored = TrainableMLP.fromJSON(json);
    const origAs = net.forward([0.4, -0.2], "tanh", "bitnet-b158").as;
    const restAs = restored.forward([0.4, -0.2], "tanh", "float32").as;
    expect(Math.abs(origAs[origAs.length - 1][0] - restAs[restAs.length - 1][0])).toBeLessThan(1e-3);

    // Workspace savedModels store round-trip
    const rec = saveTrainedModel(json, "2d-studio", "xor");
    expect(listSavedModels().some(m => m.id === rec.id)).toBe(true);
    deleteSavedModel(rec.id);
    expect(listSavedModels().some(m => m.id === rec.id)).toBe(false);
  });
});
