import { describe, expect, test } from "vitest";
import { readNetwork } from "../models/open";
import { NETWORK_CATALOG, networkById } from "../networks/catalog";
import {
  ActiveFovealClassifySession,
  CLASSIFY_DATASETS,
  CLASSIFY_NETWORKS,
  TEST_SAMPLES,
  benchmarkLiveDigitTrainer,
  createLiveDigitTrainer,
  downsample14,
  runClassifyBenchmark,
  runClassifyInference,
  runRealConvBenchmark,
  runRealConvClassify,
} from "./classify/classifyEngine";
import {
  MAZE_NETWORKS,
  createLiveMazeTrainer,
  evaluateMazeTick,
  generateMaze,
  inferLiveMazeTrainer,
  runMazeBenchmark,
  shortestPath,
  trainMazeEpoch,
} from "./maze/mazeEngine";
import {
  ActiveFovealSegSession,
  REAL_PET_SCENES,
  SEGMENT_NETWORKS,
  SEG_H,
  SEG_W,
  createLiveSegmentTrainer,
  inferLiveSegmentTrainer,
  runSegmentInference,
  trainSegmentStep,
} from "./segment/segmentEngine";

describe("Networks catalog", () => {
  test("contains simple through frontier networks with unique ids and valid topologies", () => {
    const ids = new Set(NETWORK_CATALOG.map(n => n.id));
    expect(ids.size).toBe(NETWORK_CATALOG.length);
    expect(NETWORK_CATALOG.length).toBeGreaterThanOrEqual(14);
    for (const tier of ["simple", "trinary", "bio", "frontier"] as const) {
      expect(NETWORK_CATALOG.some(n => n.tier === tier)).toBe(true);
    }
    expect(networkById("jr-tri-ctm")?.name).toContain("CTM");
    expect(networkById("float-mlp")?.tier).toBe("simple");
  });
});

describe("Maze navigation & CTM engine", () => {
  test("procedural mazes are solvable and Tolman Block B forces detour", () => {
    for (const mode of ["procedural-9", "procedural-13", "procedural-17", "tolman-detour"] as const) {
      const g = generateMaze(mode, 7, true);
      const path = shortestPath(g);
      expect(path.length).toBeGreaterThan(2);
      expect(path[0]).toBe(g.start);
      expect(path[path.length - 1]).toBe(g.goal);
    }
  });

  test("JR-Tri-CTM and Vicarious WM outperform 1-tick CNN on 24-maze multi-scale benchmark", () => {
    const ctm = runMazeBenchmark("jr-tri-ctm", 0);
    const cnn = runMazeBenchmark("cnn-1tick", 0);
    expect(ctm.testedCount).toBe(24);
    expect(ctm.solveRate).toBeGreaterThan(0.9);
    expect(ctm.solveRate).toBeGreaterThan(cnn.solveRate);
    expect(ctm.modelComparison.length).toBe(MAZE_NETWORKS.length);
    // Walled-off goal triggers Kleene 0 abstention on CTM
    const blocked = generateMaze("tolman-detour", 1, true);
    blocked.walls[1 * blocked.size + 3] = 1;
    const st = evaluateMazeTick(blocked, "specialist-brain", 12, 24, 0);
    expect(st.reachable).toBe(false);
    expect(st.abstained).toBe(true);
  });
});

describe("Image classification engine", () => {
  test("runs real forward passes across all 5 architectures and produces valid 10x10 confusion matrix", () => {
    const s = TEST_SAMPLES[0];
    for (const net of CLASSIFY_NETWORKS) {
      const inf = runClassifyInference(net.id, s.pixels, 0, false, 1, 1);
      expect(inf.probs.length).toBe(10);
      expect(inf.prediction).toBeGreaterThanOrEqual(0);
      expect(inf.prediction).toBeLessThan(10);
      expect(inf.snapshot.layers.length).toBeGreaterThanOrEqual(3);
    }
    const clean = runClassifyBenchmark("float-mlp", 0, false);
    expect(clean.accuracy).toBeGreaterThan(0.85);
    expect(clean.confusionMatrix.length).toBe(10);
    // Specialist Cortical Column L6 healing maintains high accuracy under bottom-50% occlusion
    const colOcc = runClassifyBenchmark("specialist-column", 0, true);
    const mlpOcc = runClassifyBenchmark("float-mlp", 0, true);
    expect(colOcc.accuracy).toBeGreaterThan(mlpOcc.accuracy);

    // Official Fashion-MNIST and CIFAR-10 real PyTorch ConvNets execute cleanly in-browser
    const fmRes = runRealConvBenchmark("fashion", "float-conv", 0, false);
    const c10Res = runRealConvBenchmark("cifar10", "float-conv", 0, false);
    expect(fmRes.accuracy).toBeGreaterThanOrEqual(0.75);
    expect(c10Res.accuracy).toBeGreaterThanOrEqual(0.65);
    const oneC10 = runRealConvClassify("cifar10", "bitnet-conv", CLASSIFY_DATASETS.cifar10.samples[0].bytes, 0, false, { x: 16, y: 16 }, true);
    expect(oneC10.snapshot.mode).toBe("scan");
    expect(oneC10.snapshot.edges && oneC10.snapshot.edges.length).toBeGreaterThan(0);
    expect(oneC10.probs.length).toBe(10);

    // Real Active-Vision Foveal Saccade classifier starts at 0% high-res, accumulates glimpses, and auto-halts
    const fCls = new ActiveFovealClassifySession("cifar10", CLASSIFY_DATASETS.cifar10.samples[0].bytes, "float-conv", "float-mlp", 0, false);
    expect(fCls.observedFraction()).toBe(0);
    let clsSteps = 0;
    while (!fCls.halted && clsSteps < 12) { fCls.stepGlimpse(); clsSteps++; }
    expect(fCls.halted).toBe(true);
    expect(fCls.observedFraction()).toBeGreaterThan(0.15);
    expect(fCls.confidence).toBeGreaterThan(0.6);
  });
});

describe("Image pixel segmentation engine (Real Oxford-IIIT Pets 2D Conv U-Nets & Active Foveal Vision)", () => {
  test("runs real 2D Conv U-Nets with real kernel edges and genuine entropy-guided active foveal saccades", () => {
    expect(REAL_PET_SCENES.length).toBe(8);
    for (const scene of REAL_PET_SCENES.slice(0, 4)) {
      expect(scene.gt.length).toBe(SEG_W * SEG_H);
      expect(scene.rgb.length).toBe(SEG_W * SEG_H * 3);
      const unet = runSegmentInference(scene, "float-unet", 0, 0, 24, 24, false);
      const bitnet = runSegmentInference(scene, "bitnet-unet", 0, 0, 24, 24, true);
      expect(unet.pred.length).toBe(SEG_W * SEG_H);
      expect(unet.confusionMatrix.length).toBe(3);
      expect(unet.mIoU).toBeGreaterThan(0.55);
      expect(unet.snapshot.mode).toBe("hold");
      expect(unet.snapshot.edges && unet.snapshot.edges.length).toBeGreaterThan(10);
      expect(bitnet.mIoU).toBeGreaterThan(0.45);
      expect(bitnet.snapshot.mode).toBe("scan");
      expect(unet.modelComparison.length).toBe(SEGMENT_NETWORKS.length);
    }

    // Real Active-Vision Foveal Saccade segmentation on Shiba Inu:
    // Starts at 0% observed peripheral gist -> jumps to highest Shannon entropy -> improves mIoU -> auto-halts!
    const shiba = REAL_PET_SCENES[6];
    const sess = new ActiveFovealSegSession(shiba, "float-unet", 0, 0);
    const mIoU0 = sess.currentPass.mIoU;
    expect(sess.observedFraction()).toBe(0);
    let steps = 0;
    while (!sess.halted && steps < 20) { sess.stepGlimpse(); steps++; }
    expect(sess.halted).toBe(true);
    expect(sess.observedFraction()).toBeGreaterThan(0.2);
    expect(sess.observedFraction()).toBeLessThan(0.85);
    expect(sess.currentPass.mIoU).toBeGreaterThan(mIoU0);
    expect(sess.currentPass.mIoU).toBeGreaterThan(0.62);
  });
});

describe("Live in-browser training across demos and JSON export/import", () => {
  test("live digit classifier trains from random weights and exports a valid Aether Lab JSON network", () => {
    const trainer = createLiveDigitTrainer(7);
    const xs = TEST_SAMPLES.map(s => downsample14(s.pixels));
    const ys = TEST_SAMPLES.map(s => s.label);
    const before = benchmarkLiveDigitTrainer(trainer, [], 0, false, "bitnet-b158");
    for (let e = 0; e < 35; e++) {
      trainer.trainEpoch(xs, ys, { lr: 0.03, rule: "adam", regime: "bitnet-b158", activation: "tanh" });
    }
    const after = benchmarkLiveDigitTrainer(trainer, [], 0, false, "bitnet-b158");
    expect(after.accuracy).toBeGreaterThan(before.accuracy);
    expect(after.accuracy).toBeGreaterThanOrEqual(0.8);

    const exported = trainer.exportJSON("Digits-BitNet", { lr: 0.03, rule: "adam", regime: "bitnet-b158", activation: "tanh" }, after.accuracy, 0.2);
    const parsed = readNetwork("digits.json", new TextEncoder().encode(JSON.stringify(exported)));
    expect(parsed.format).toBe("Aether Lab JSON");
    expect(parsed.params).toBeGreaterThan(4000);
    expect(parsed.outputs[0].shape).toEqual([1, 10]);
  });

  test("live pixel segmentation decoder trains on a real Oxford-IIIT Pet photo and improves accuracy", () => {
    const scene = REAL_PET_SCENES[0];
    const trainer = createLiveSegmentTrainer(scene.classes.length, 11);
    const before = inferLiveSegmentTrainer(trainer, scene, 0, "float32");
    for (let e = 0; e < 45; e++) {
      trainSegmentStep(trainer, scene, 0, 0.05, "float32");
    }
    const after = inferLiveSegmentTrainer(trainer, scene, 0, "float32");
    expect(after.pixelAcc).toBeGreaterThan(before.pixelAcc);
    expect(after.pixelAcc).toBeGreaterThanOrEqual(0.75);
    expect(after.mIoU).toBeGreaterThan(before.mIoU);
  });

  test("live neural maze policy trains across procedural mazes and lowers loss", () => {
    const trainer = createLiveMazeTrainer(23);
    const g = generateMaze("procedural-9", 100, true);
    const first = trainMazeEpoch(trainer, "procedural-9", 0.05, "bitnet-b158");
    let last = first;
    for (let e = 0; e < 40; e++) {
      last = trainMazeEpoch(trainer, "procedural-9", 0.05, "bitnet-b158");
    }
    expect(last.loss).toBeLessThan(first.loss);
    expect(last.accuracy).toBeGreaterThan(0.75);
    const state = inferLiveMazeTrainer(trainer, g, "bitnet-b158");
    expect(state.probs.length).toBe(81);
  });
});
