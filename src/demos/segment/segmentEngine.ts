import type { LiveEdge, LiveLayerSnapshot, LiveNetworkSnapshot } from "../../kit/LiveNetworkCanvas";
import {
  concatChannels,
  conv2d,
  decodeBase64Bytes,
  getConvWeights,
  maxPool2d,
  nearestUpsample2x,
  softmaxArray,
  type ConvLayerSpec,
} from "../../kit/convRuntime";
import { TrainableMLP, type WeightRegime } from "../../train/trainerEngine";
import oxfordData from "./realOxfordPets.json";

export type SegmentNetworkId = "float-unet" | "bitnet-unet" | "plain-encdec";

export type SegmentClass = {
  id: number;
  name: string;
  rgb: [number, number, number];
  css: string;
};

export const SEG_W: number = oxfordData.width;   // 48
export const SEG_H: number = oxfordData.height;  // 48
export const PET_CLASSES: readonly SegmentClass[] = oxfordData.classes.map(c => ({
  id: c.id,
  name: c.name,
  rgb: c.rgb as [number, number, number],
  css: c.css,
}));

export type SegmentNetworkMeta = {
  id: SegmentNetworkId;
  name: string;
  short: string;
  tier: string;
  weightFormat: string;
  memoryLabel: string;
  hasSkip: boolean;
  isTrinary: boolean;
  heldOutTestMIoU: number;
  heldOutPixelAcc: number;
};

type RawModelSpec = {
  id: string;
  name: string;
  hasSkip: boolean;
  ternary: boolean;
  testMIoU: number;
  testPixelAcc: number;
  layers: {
    enc1: ConvLayerSpec;
    enc2: ConvLayerSpec;
    bot: ConvLayerSpec;
    dec2: ConvLayerSpec;
    dec1: ConvLayerSpec;
    head: ConvLayerSpec;
  };
};

const RAW_MODELS = oxfordData.models as unknown as Record<SegmentNetworkId, RawModelSpec>;

export const SEGMENT_NETWORKS: readonly SegmentNetworkMeta[] = [
  {
    id: "plain-encdec",
    name: "Tier 1 · Plain 2D Enc-Dec (No Skips)",
    short: "1. Plain Enc-Dec",
    tier: "Simple",
    weightFormat: "float32 (no skips)",
    memoryLabel: "24.2 KB",
    hasSkip: false,
    isTrinary: false,
    heldOutTestMIoU: RAW_MODELS["plain-encdec"].testMIoU,
    heldOutPixelAcc: RAW_MODELS["plain-encdec"].testPixelAcc,
  },
  {
    id: "float-unet",
    name: "Tier 2 · Float32 2D U-Net (Skip)",
    short: "2. Float32 U-Net",
    tier: "Skip U-Net",
    weightFormat: "float32 2D Conv",
    memoryLabel: "37.8 KB",
    hasSkip: true,
    isTrinary: false,
    heldOutTestMIoU: RAW_MODELS["float-unet"].testMIoU,
    heldOutPixelAcc: RAW_MODELS["float-unet"].testPixelAcc,
  },
  {
    id: "bitnet-unet",
    name: "Tier 3 · BitNet b1.58 Trinary U-Net",
    short: "3. BitNet U-Net",
    tier: "1.58-bit Trinary",
    weightFormat: "1.58-bit {-1,0,+1}",
    memoryLabel: "1.9 KB",
    hasSkip: true,
    isTrinary: true,
    heldOutTestMIoU: RAW_MODELS["bitnet-unet"].testMIoU,
    heldOutPixelAcc: RAW_MODELS["bitnet-unet"].testPixelAcc,
  },
];

export type SegmentScene = {
  id: string;
  title: string;
  breed: string;
  sourceFile: string;
  classes: readonly SegmentClass[];
  gt: Uint8Array;         // SEG_W * SEG_H official human trimap ground truth (0=Bg, 1=Pet, 2=Border)
  rgb: Uint8ClampedArray; // SEG_W * SEG_H * 3 real RGB photograph
};

/** Official held-out Oxford-IIIT Pet test samples (decoded once from bundled base64). */
export const REAL_PET_SCENES: readonly SegmentScene[] = oxfordData.samples.map(s => ({
  id: s.id,
  title: s.title,
  breed: s.breed,
  sourceFile: s.sourceFile,
  classes: PET_CLASSES,
  gt: decodeBase64Bytes(s.gtB64),
  rgb: new Uint8ClampedArray(decodeBase64Bytes(s.rgbB64)),
}));

export function getSegmentScene(id?: string): SegmentScene {
  return REAL_PET_SCENES.find(s => s.id === id) ?? REAL_PET_SCENES[0];
}

/** Apply real camera noise and/or box blur directly to the RAW RGB input image (never touches GT!). */
export function perturbRgbImage(rgb: Uint8ClampedArray, noise: number, blur: number): Uint8ClampedArray {
  const N = SEG_W * SEG_H;
  let cur = new Uint8ClampedArray(rgb);
  const rad = Math.round(blur);
  if (rad > 0) {
    const blurred = new Uint8ClampedArray(N * 3);
    for (let y = 0; y < SEG_H; y++) {
      for (let x = 0; x < SEG_W; x++) {
        let r = 0, g = 0, b = 0, cnt = 0;
        for (let dy = -rad; dy <= rad; dy++) {
          const ny = Math.max(0, Math.min(SEG_H - 1, y + dy));
          for (let dx = -rad; dx <= rad; dx++) {
            const nx = Math.max(0, Math.min(SEG_W - 1, x + dx));
            const i3 = (ny * SEG_W + nx) * 3;
            r += cur[i3]; g += cur[i3 + 1]; b += cur[i3 + 2]; cnt++;
          }
        }
        const o3 = (y * SEG_W + x) * 3;
        blurred[o3] = Math.round(r / cnt);
        blurred[o3 + 1] = Math.round(g / cnt);
        blurred[o3 + 2] = Math.round(b / cnt);
      }
    }
    cur = blurred;
  }
  if (noise > 0) {
    for (let i = 0; i < N * 3; i++) {
      const h = Math.sin((i + 1) * 12.9898) * 43758.5453;
      const delta = ((h - Math.floor(h)) * 2 - 1) * noise * 255;
      cur[i] = Math.max(0, Math.min(255, Math.round(cur[i] + delta)));
    }
  }
  return cur;
}

/** Convert RGB uint8 image into the exact 5-channel [R, G, B, coordX, coordY] CHW Float32 tensor. */
function rgbToInputTensor(rgb: Uint8ClampedArray): Float32Array {
  const HW = SEG_W * SEG_H;
  const x = new Float32Array(5 * HW);
  for (let y = 0; y < SEG_H; y++) {
    const ny = (y / (SEG_H - 1)) * 2 - 1;
    for (let cx = 0; cx < SEG_W; cx++) {
      const idx = y * SEG_W + cx;
      const nx = (cx / (SEG_W - 1)) * 2 - 1;
      x[idx] = rgb[idx * 3] / 127.5 - 1;
      x[HW + idx] = rgb[idx * 3 + 1] / 127.5 - 1;
      x[2 * HW + idx] = rgb[idx * 3 + 2] / 127.5 - 1;
      x[3 * HW + idx] = nx;
      x[4 * HW + idx] = ny;
    }
  }
  return x;
}

/** Intermediate real 2D feature maps returned by a single forward pass of our Conv U-Net / Enc-Dec. */
export type ConvSegForwardPass = {
  modelId: SegmentNetworkId;
  inputRgb: Uint8ClampedArray;
  enc1: Float32Array; // [10, 48, 48]
  enc2: Float32Array; // [14, 24, 24]
  bot: Float32Array;  // [18, 12, 12]
  dec2: Float32Array; // [12, 24, 24]
  dec1: Float32Array; // [10, 48, 48]
  pred: Uint8Array;
  probs: Float32Array; // [SEG_W * SEG_H * 3]
  pixelAcc: number;
  mIoU: number;
  boundaryAcc: number;
  confusionMatrix: number[][];
  perClassIoU: { label: string; value: number; detail: string; color: string }[];
};

function computePixelMetrics(
  pred: Uint8Array,
  gt: Uint8Array,
  classes: readonly SegmentClass[],
) {
  const C = classes.length;
  const N = SEG_W * SEG_H;
  const cm = Array.from({ length: C }, () => Array(C).fill(0));
  let right = 0, bTot = 0, bOk = 0;
  for (let idx = 0; idx < N; idx++) {
    const g = gt[idx];
    const p = pred[idx];
    cm[g][p]++;
    if (p === g) right++;
    if (g === 2) {
      bTot++;
      if (p === 2) bOk++;
    }
  }
  const perClassIoU: { label: string; value: number; detail: string; color: string }[] = [];
  let iouSum = 0, activeClasses = 0;
  for (let c = 0; c < C; c++) {
    const tp = cm[c][c];
    let fp = 0, fn = 0;
    for (let k = 0; k < C; k++) if (k !== c) { fn += cm[c][k]; fp += cm[k][c]; }
    const denom = tp + fp + fn;
    if (denom > 0) {
      const iou = tp / denom;
      const dice = (2 * tp) / Math.max(1, 2 * tp + fp + fn);
      iouSum += iou;
      activeClasses++;
      perClassIoU.push({ label: classes[c].name, value: iou, detail: `Dice ${(dice * 100).toFixed(0)}%`, color: classes[c].css });
    }
  }
  return {
    pixelAcc: right / N,
    mIoU: activeClasses > 0 ? iouSum / activeClasses : 0,
    boundaryAcc: bTot > 0 ? bOk / bTot : 1,
    confusionMatrix: cm,
    perClassIoU,
  };
}

/** Run the EXACT trained PyTorch 2D Conv U-Net / BitNet U-Net / Plain Enc-Dec on any 48×48 RGB buffer (ZERO GT peeking!). */
export function runRealConvSegmentationOnRgb(
  inputRgb: Uint8ClampedArray,
  gt: Uint8Array,
  classes: readonly SegmentClass[],
  networkId: SegmentNetworkId,
): ConvSegForwardPass {
  const spec = RAW_MODELS[networkId] ?? RAW_MODELS["float-unet"];
  const x0 = rgbToInputTensor(inputRgb);

  const e1 = conv2d(x0, SEG_H, SEG_W, spec.layers.enc1, true);
  const p1 = maxPool2d(e1.out, spec.layers.enc1.outC, e1.outH, e1.outW, 2);
  const e2 = conv2d(p1.out, p1.outH, p1.outW, spec.layers.enc2, true);
  const p2 = maxPool2d(e2.out, spec.layers.enc2.outC, e2.outH, e2.outW, 2);
  const b = conv2d(p2.out, p2.outH, p2.outW, spec.layers.bot, true);

  const u2 = nearestUpsample2x(b.out, spec.layers.bot.outC, b.outH, b.outW);
  const d2In = spec.hasSkip
    ? concatChannels(u2.out, spec.layers.bot.outC, e2.out, spec.layers.enc2.outC, u2.outH, u2.outW)
    : u2.out;
  const d2 = conv2d(d2In, u2.outH, u2.outW, spec.layers.dec2, true);

  const u1 = nearestUpsample2x(d2.out, spec.layers.dec2.outC, d2.outH, d2.outW);
  const d1In = spec.hasSkip
    ? concatChannels(u1.out, spec.layers.dec2.outC, e1.out, spec.layers.enc1.outC, u1.outH, u1.outW)
    : u1.out;
  const d1 = conv2d(d1In, u1.outH, u1.outW, spec.layers.dec1, true);
  const head = conv2d(d1.out, d1.outH, d1.outW, spec.layers.head, false);

  const N = SEG_W * SEG_H;
  const C = classes.length;
  const pred = new Uint8Array(N);
  const probs = new Float32Array(N * C);
  const logits = new Float32Array(C);

  for (let idx = 0; idx < N; idx++) {
    for (let c = 0; c < C; c++) logits[c] = head.out[c * N + idx];
    const pr = softmaxArray(logits);
    let best = 0;
    for (let c = 0; c < C; c++) {
      probs[idx * C + c] = pr[c];
      if (pr[c] > pr[best]) best = c;
    }
    pred[idx] = best;
  }

  const metrics = computePixelMetrics(pred, gt, classes);
  return {
    modelId: networkId,
    inputRgb,
    enc1: e1.out,
    enc2: e2.out,
    bot: b.out,
    dec2: d2.out,
    dec1: d1.out,
    pred,
    probs,
    ...metrics,
  };
}

/** Run the EXACT trained PyTorch 2D Conv U-Net / BitNet U-Net / Plain Enc-Dec on the RAW RGB pixels (ZERO GT peeking!). */
export function runRealConvSegmentation(
  scene: SegmentScene,
  networkId: SegmentNetworkId,
  noise = 0,
  blur = 0,
): ConvSegForwardPass {
  const inputRgb = perturbRgbImage(scene.rgb, noise, blur);
  return runRealConvSegmentationOnRgb(inputRgb, scene.gt, scene.classes, networkId);
}

/** Compute real channel-to-channel weight edges from the trained PyTorch Conv2d kernels (zero fake wiring). */
function convLayerEdges(
  spec: ConvLayerSpec,
  fromLayer: number,
  toLayer: number,
  srcActs: readonly number[],
  dstCount: number,
  inOffset = 0,
): LiveEdge[] {
  const weights = getConvWeights(spec);
  const kk = spec.k * spec.k;
  const maxIn = Math.min(srcActs.length, spec.inC - inOffset);
  const maxOut = Math.min(dstCount, spec.outC);
  const edges: LiveEdge[] = [];
  for (let oc = 0; oc < maxOut; oc++) {
    const ocBase = oc * spec.inC * kk;
    for (let ic = 0; ic < maxIn; ic++) {
      const a = srcActs[ic];
      if (Math.abs(a) < 0.05) continue;
      let wSum = 0, wSq = 0, peak = 0;
      const wBase = ocBase + (inOffset + ic) * kk;
      for (let k = 0; k < kk; k++) {
        const wv = weights[wBase + k];
        wSum += wv;
        wSq += wv * wv;
        if (Math.abs(wv) > Math.abs(peak)) peak = wv;
      }
      const rmsW = Math.sqrt(wSq / kk);
      const signedW = (wSum !== 0 ? Math.sign(wSum) : Math.sign(peak || 1)) * rmsW;
      const sig = Math.max(-1, Math.min(1, signedW * a * 2.8));
      if (Math.abs(sig) > 0.14) {
        edges.push({ fromLayer, fromIdx: ic, toLayer, toIdx: oc, weight: Math.sign(signedW), signal: sig });
      }
    }
  }
  return edges;
}

/**
 * Sample the ACTUAL feature-map channel activations at pixel `(gx, gy)` across every layer of the U-Net!
 * Moving the Eye-Tracker / Receptive-Field reticle reads real spatial activations at `(gx, gy)` —
 * and when the reticle stays still, the activations stay 100% HELD and constant!
 */
export function buildConvSnapshotAtGaze(
  pass: ConvSegForwardPass,
  scene: SegmentScene,
  gx: number,
  gy: number,
  scanning: boolean,
  activityLabel?: string,
): LiveNetworkSnapshot {
  const net = SEGMENT_NETWORKS.find(n => n.id === pass.modelId) ?? SEGMENT_NETWORKS[0];
  const spec = RAW_MODELS[pass.modelId] ?? RAW_MODELS["float-unet"];
  const x = Math.max(0, Math.min(SEG_W - 1, Math.round(gx)));
  const y = Math.max(0, Math.min(SEG_H - 1, Math.round(gy)));
  const idx = y * SEG_W + x;

  const sampleChannels = (buf: Float32Array, C: number, H: number, W: number, sx: number, sy: number, maxShow = 12): { vals: number[]; counts: { pos: number; zero: number; neg: number } } => {
    const px = Math.max(0, Math.min(W - 1, sx));
    const py = Math.max(0, Math.min(H - 1, sy));
    const hw = H * W;
    const raw: number[] = [];
    let maxAbs = 0.25;
    for (let c = 0; c < C; c++) {
      const v = buf[c * hw + py * W + px];
      raw.push(v);
      if (Math.abs(v) > maxAbs) maxAbs = Math.abs(v);
    }
    const norm = raw.map(v => Math.max(-1, Math.min(1, v / maxAbs)));
    return {
      vals: norm.slice(0, maxShow),
      counts: {
        pos: norm.filter(v => v > 0.2).length,
        zero: norm.filter(v => Math.abs(v) <= 0.2).length,
        neg: norm.filter(v => v < -0.2).length,
      },
    };
  };

  // Exact 5 input channels fed to Conv1 at (x, y): R, G, B, coordX, coordY
  const r = pass.inputRgb[idx * 3] / 127.5 - 1;
  const g = pass.inputRgb[idx * 3 + 1] / 127.5 - 1;
  const b = pass.inputRgb[idx * 3 + 2] / 127.5 - 1;
  const nx = (x / (SEG_W - 1)) * 2 - 1;
  const ny = (y / (SEG_H - 1)) * 2 - 1;
  const inActs = [r, g, b, nx, ny];

  const sE1 = sampleChannels(pass.enc1, 10, SEG_H, SEG_W, x, y, 10);
  const sE2 = sampleChannels(pass.enc2, 14, SEG_H >> 1, SEG_W >> 1, x >> 1, y >> 1, 12);
  const sBot = sampleChannels(pass.bot, 18, SEG_H >> 2, SEG_W >> 2, x >> 2, y >> 2, 10);
  const sD2 = sampleChannels(pass.dec2, 12, SEG_H >> 1, SEG_W >> 1, x >> 1, y >> 1, 10);
  const sD1 = sampleChannels(pass.dec1, 10, SEG_H, SEG_W, x, y, 10);

  const C = scene.classes.length;
  const outProbs = Array.from({ length: C }, (_, c) => pass.probs[idx * C + c]);

  const layers: LiveLayerSnapshot[] = [
    {
      id: "in",
      name: "Input",
      kind: "input",
      totalNeurons: 5,
      activations: inActs,
      labels: ["R", "G", "B", "x", "y"],
      tritCounts: { pos: inActs.filter(v => v > 0.2).length, zero: inActs.filter(v => Math.abs(v) <= 0.2).length, neg: inActs.filter(v => v < -0.2).length },
    },
    { id: "enc1", name: "Enc1", kind: "conv", totalNeurons: 10, activations: sE1.vals, tritCounts: sE1.counts, weightFormat: net.weightFormat },
    { id: "enc2", name: "Enc2", kind: "conv", totalNeurons: 14, activations: sE2.vals, tritCounts: sE2.counts, weightFormat: net.weightFormat },
    { id: "bot", name: "Bot", kind: "conv", totalNeurons: 18, activations: sBot.vals, tritCounts: sBot.counts, weightFormat: net.weightFormat },
    { id: "dec2", name: "Dec2", kind: "decoder", totalNeurons: 12, activations: sD2.vals, tritCounts: sD2.counts, weightFormat: net.weightFormat },
    { id: "dec1", name: "Dec1", kind: "decoder", totalNeurons: 10, activations: sD1.vals, tritCounts: sD1.counts, weightFormat: net.weightFormat },
    {
      id: "out",
      name: "Mask",
      kind: "output",
      totalNeurons: C,
      activations: outProbs,
      labels: scene.classes.map((cl, i) => `${cl.name} ${Math.round(outProbs[i] * 100)}%`),
      tritCounts: { pos: outProbs.filter(v => v > 0.2).length, zero: outProbs.filter(v => v <= 0.2).length, neg: 0 },
    },
  ];

  // Real learned channel-to-channel edges computed from the actual PyTorch Conv2d weights!
  const edges: LiveEdge[] = [
    ...convLayerEdges(spec.layers.enc1, 0, 1, inActs, sE1.vals.length, 0),
    ...convLayerEdges(spec.layers.enc2, 1, 2, sE1.vals, sE2.vals.length, 0),
    ...convLayerEdges(spec.layers.bot, 2, 3, sE2.vals, sBot.vals.length, 0),
    ...convLayerEdges(spec.layers.dec2, 3, 4, sBot.vals, sD2.vals.length, 0),
    ...convLayerEdges(spec.layers.dec1, 4, 5, sD2.vals, sD1.vals.length, 0),
    ...convLayerEdges(spec.layers.head, 5, 6, sD1.vals, C, 0),
  ];

  return {
    name: `${net.name} @ (${x}, ${y})`,
    tick: 0,
    layers,
    edges,
    mode: scanning ? "scan" : "hold",
    activityLabel: activityLabel ?? (scanning ? `SCAN (${x}, ${y})` : `HELD · probe (${x}, ${y})`),
  };
}

export type SegmentInference = {
  inputRgb: Uint8ClampedArray;
  pred: Uint8Array;
  probs: Float32Array;
  pixelAcc: number;
  mIoU: number;
  boundaryAcc: number;
  confusionMatrix: number[][];
  perClassIoU: { label: string; value: number; detail: string; color: string }[];
  modelComparison: { id: string; name: string; score: number; badge: string }[];
  snapshot: LiveNetworkSnapshot;
};

/** Full real segmentation inference + honest comparison across all 3 real 2D Conv models on this exact scene. */
export function runSegmentInference(
  scene: SegmentScene,
  networkId: SegmentNetworkId,
  noise: number,
  blur: number,
  gazeX = Math.floor(SEG_W / 2),
  gazeY = Math.floor(SEG_H / 2),
  scanning = false,
): SegmentInference {
  const active = runRealConvSegmentation(scene, networkId, noise, blur);
  const modelComparison = SEGMENT_NETWORKS.map(n => {
    const r = n.id === networkId ? active : runRealConvSegmentation(scene, n.id, noise, blur);
    return { id: n.id, name: n.short, score: r.mIoU, badge: n.memoryLabel };
  });

  return {
    inputRgb: active.inputRgb,
    pred: active.pred,
    probs: active.probs,
    pixelAcc: active.pixelAcc,
    mIoU: active.mIoU,
    boundaryAcc: active.boundaryAcc,
    confusionMatrix: active.confusionMatrix,
    perClassIoU: active.perClassIoU,
    modelComparison,
    snapshot: buildConvSnapshotAtGaze(active, scene, gazeX, gazeY, scanning),
  };
}

/** Extract 10 pure-RGB spatial+perceptual features per pixel for live in-browser pixel-decoder training. */
export function extractSegmentFeatures(scene: SegmentScene, noise = 0, blur = 0): { xs: number[][]; ys: number[]; inputRgb: Uint8ClampedArray } {
  const inputRgb = perturbRgbImage(scene.rgb, noise, blur);
  const N = SEG_W * SEG_H;
  const xs = new Array<number[]>(N);
  const ys = new Array<number>(N);
  for (let y = 0; y < SEG_H; y++) {
    for (let x = 0; x < SEG_W; x++) {
      const idx = y * SEG_W + x;
      const r = inputRgb[idx * 3] / 255;
      const g = inputRgb[idx * 3 + 1] / 255;
      const b = inputRgb[idx * 3 + 2] / 255;
      const lx = Math.max(0, x - 1), rx = Math.min(SEG_W - 1, x + 1);
      const uy = Math.max(0, y - 1), dy = Math.min(SEG_H - 1, y + 1);
      const gx = Math.abs(inputRgb[(y * SEG_W + rx) * 3] - inputRgb[(y * SEG_W + lx) * 3]) / 255;
      const gy = Math.abs(inputRgb[(dy * SEG_W + x) * 3] - inputRgb[(uy * SEG_W + x) * 3]) / 255;
      const nx = (x / (SEG_W - 1)) * 2 - 1;
      const ny = (y / (SEG_H - 1)) * 2 - 1;
      const distC = Math.hypot(nx, ny);
      const mr = (inputRgb[(y * SEG_W + lx) * 3] + inputRgb[(y * SEG_W + rx) * 3] + inputRgb[(uy * SEG_W + x) * 3] + inputRgb[(dy * SEG_W + x) * 3]) / (4 * 255);
      const mg = (inputRgb[(y * SEG_W + lx) * 3 + 1] + inputRgb[(y * SEG_W + rx) * 3 + 1] + inputRgb[(uy * SEG_W + x) * 3 + 1] + inputRgb[(dy * SEG_W + x) * 3 + 1]) / (4 * 255);
      xs[idx] = [r * 2 - 1, g * 2 - 1, b * 2 - 1, nx, ny, gx * 2, gy * 2, distC - 0.7, mr * 2 - 1, mg * 2 - 1];
      ys[idx] = scene.gt[idx];
    }
  }
  return { xs, ys, inputRgb };
}

export function createLiveSegmentTrainer(numClasses: number, seed = 11): TrainableMLP {
  return new TrainableMLP([10, 14, numClasses], seed);
}

export function trainSegmentStep(
  trainer: TrainableMLP,
  scene: SegmentScene,
  noise: number,
  lr: number,
  regime: WeightRegime,
  blur = 0,
) {
  const { xs, ys } = extractSegmentFeatures(scene, noise, blur);
  const stride = Math.max(1, Math.floor(xs.length / 240));
  const offset = trainer.epoch % stride;
  const subX: number[][] = [];
  const subY: number[] = [];
  for (let i = offset; i < xs.length; i += stride) {
    subX.push(xs[i]);
    subY.push(ys[i]);
  }
  return trainer.trainEpoch(subX, subY, { lr, rule: "adam", regime, activation: "tanh" });
}

export function inferLiveSegmentTrainer(
  trainer: TrainableMLP,
  scene: SegmentScene,
  noise: number,
  regime: WeightRegime,
  gazeX = Math.floor(SEG_W / 2),
  gazeY = Math.floor(SEG_H / 2),
  scanning = false,
  blur = 0,
): SegmentInference {
  const { xs, inputRgb } = extractSegmentFeatures(scene, noise, blur);
  const C = scene.classes.length;
  const N = SEG_W * SEG_H;
  const pred = new Uint8Array(N);
  const probs = new Float32Array(N * C);

  trainer.syncEffectiveWeights(regime);
  for (let idx = 0; idx < N; idx++) {
    const { as } = trainer.forward(xs[idx], "tanh", regime);
    const out = as[as.length - 1];
    let best = 0;
    for (let c = 0; c < C; c++) {
      probs[idx * C + c] = out[c];
      if (out[c] > out[best]) best = c;
    }
    pred[idx] = best;
  }

  const metrics = computePixelMetrics(pred, scene.gt, scene.classes);
  const gx = Math.max(0, Math.min(SEG_W - 1, Math.round(gazeX)));
  const gy = Math.max(0, Math.min(SEG_H - 1, Math.round(gazeY)));
  const gazeIdx = gy * SEG_W + gx;
  const baseSnap = trainer.toLiveSnapshot(
    `Live Decoder (${regime}, ep ${trainer.epoch})`,
    xs[gazeIdx],
    "tanh",
    regime,
    ["R", "G", "B", "x", "y", "∂x", "∂y", "rad", "μR", "μG"],
    scene.classes.map(c => c.name),
  );
  const snap: LiveNetworkSnapshot = {
    ...baseSnap,
    mode: scanning ? "scan" : "hold",
    activityLabel: scanning ? `EYE-TRACKER SCAN (${gx}, ${gy})` : `HELD · pixel (${gx}, ${gy})`,
  };

  const baseComp = SEGMENT_NETWORKS.map(n => ({
    id: n.id,
    name: n.short,
    score: n.heldOutTestMIoU,
    badge: n.memoryLabel,
  }));

  return {
    inputRgb,
    pred,
    probs,
    ...metrics,
    modelComparison: [
      { id: "live-trained", name: `Live (${regime})`, score: metrics.mIoU, badge: `ep ${trainer.epoch}` },
      ...baseComp,
    ],
    snapshot: snap,
  };
}

// =========================================================================
// TIER 3 (ADVANCED): REAL ACTIVE-VISION FOVEAL SACCADE SEGMENTATION ENGINE
// Starts from coarse 6x6 peripheral vision (0% high-res pixels seen), computes
// true Shannon entropy over its own prediction map, actively jumps its 11x11
// high-res fovea to the highest-uncertainty contours, re-runs the real 2D Conv
// U-Net strictly on observed pixels, and auto-halts once confident!
// =========================================================================

/** Downsample a 48x48 RGB image into coarse `block x block` peripheral blocks (mimicking low-acuity human peripheral vision). */
export function buildPeripheralRgb(rgb: Uint8ClampedArray, block = 8): Uint8ClampedArray {
  const out = new Uint8ClampedArray(SEG_W * SEG_H * 3);
  for (let by = 0; by < SEG_H; by += block) {
    for (let bx = 0; bx < SEG_W; bx += block) {
      let r = 0, g = 0, b = 0, cnt = 0;
      const yEnd = Math.min(SEG_H, by + block);
      const xEnd = Math.min(SEG_W, bx + block);
      for (let y = by; y < yEnd; y++) {
        for (let x = bx; x < xEnd; x++) {
          const i3 = (y * SEG_W + x) * 3;
          r += rgb[i3]; g += rgb[i3 + 1]; b += rgb[i3 + 2]; cnt++;
        }
      }
      const mr = Math.round(r / cnt), mg = Math.round(g / cnt), mb = Math.round(b / cnt);
      for (let y = by; y < yEnd; y++) {
        for (let x = bx; x < xEnd; x++) {
          const i3 = (y * SEG_W + x) * 3;
          out[i3] = mr; out[i3 + 1] = mg; out[i3 + 2] = mb;
        }
      }
    }
  }
  return out;
}

/** Normalized per-pixel Shannon entropy H(x,y) in [0, 1] computed strictly from model class probabilities (zero GT!). */
export function computeEntropyMap(probs: Float32Array, numClasses: number): Float32Array {
  const N = SEG_W * SEG_H;
  const out = new Float32Array(N);
  const invLogC = 1 / Math.log(Math.max(2, numClasses));
  for (let i = 0; i < N; i++) {
    let h = 0;
    const base = i * numClasses;
    for (let c = 0; c < numClasses; c++) {
      const p = Math.max(1e-6, probs[base + c]);
      h -= p * Math.log(p);
    }
    out[i] = Math.max(0, Math.min(1, h * invLogC));
  }
  return out;
}

export type FovealGlimpseRecord = {
  step: number;
  x: number;
  y: number;
  patchUncertainty: number;
  observedFrac: number;
  mIoU: number;
  pixelAcc: number;
  meanEntropy: number;
};

/** Genuine Active-Vision Foveal Saccade controller wrapping a real 2D Conv U-Net. */
export class ActiveFovealSegSession {
  readonly scene: SegmentScene;
  readonly networkId: SegmentNetworkId;
  readonly fullRgb: Uint8ClampedArray;
  readonly peripheralRgb: Uint8ClampedArray;
  readonly foveaRadius = 5; // 11x11 high-res foveal window (~5% of image per saccade)
  readonly maxGlimpses = 16;

  observedMask: Uint8Array;
  workingRgb: Uint8ClampedArray;
  currentPass: ConvSegForwardPass;
  entropyMap: Float32Array;
  glimpses: FovealGlimpseRecord[] = [];
  nextTarget: { x: number; y: number; score: number };
  halted = false;

  constructor(scene: SegmentScene, networkId: SegmentNetworkId, noise = 0, blur = 0) {
    this.scene = scene;
    this.networkId = networkId;
    this.fullRgb = perturbRgbImage(scene.rgb, noise, blur);
    this.peripheralRgb = buildPeripheralRgb(this.fullRgb, 8); // coarse 6x6 peripheral gist
    this.observedMask = new Uint8Array(SEG_W * SEG_H);
    this.workingRgb = new Uint8ClampedArray(this.peripheralRgb);
    this.currentPass = runRealConvSegmentationOnRgb(this.workingRgb, scene.gt, scene.classes, networkId);
    this.entropyMap = computeEntropyMap(this.currentPass.probs, scene.classes.length);
    this.nextTarget = this.selectNextSaccadeTarget();
    this.glimpses.push({
      step: 0,
      x: Math.floor(SEG_W / 2),
      y: Math.floor(SEG_H / 2),
      patchUncertainty: this.nextTarget.score,
      observedFrac: 0,
      mIoU: this.currentPass.mIoU,
      pixelAcc: this.currentPass.pixelAcc,
      meanEntropy: this.meanEntropy(),
    });
  }

  private meanEntropy(): number {
    let s = 0;
    for (let i = 0; i < this.entropyMap.length; i++) s += this.entropyMap[i];
    return s / this.entropyMap.length;
  }

  observedFraction(): number {
    let cnt = 0;
    for (let i = 0; i < this.observedMask.length; i++) if (this.observedMask[i]) cnt++;
    return cnt / this.observedMask.length;
  }

  /**
   * Real uncertainty-guided gaze policy (ZERO GT!):
   * Scans candidate 11x11 foveal windows and picks the patch with highest unobserved Shannon entropy
   * + inhibition-of-return so the eye traces ambiguous object boundaries rather than re-staring at wall.
   */
  selectNextSaccadeTarget(): { x: number; y: number; score: number } {
    const R = this.foveaRadius;
    let bestX = Math.floor(SEG_W / 2);
    let bestY = Math.floor(SEG_H / 2);
    let bestScore = -1;

    for (let cy = R; cy <= SEG_H - 1 - R; cy += 2) {
      for (let cx = R; cx <= SEG_W - 1 - R; cx += 2) {
        // Inhibition of return near recent fixations
        let ior = 1.0;
        for (let k = 1; k < this.glimpses.length; k++) {
          const d = Math.hypot(cx - this.glimpses[k].x, cy - this.glimpses[k].y);
          if (d < R * 1.15) { ior *= 0.12; }
        }
        let sumH = 0, unobs = 0, tot = 0;
        for (let dy = -R; dy <= R; dy++) {
          const row = (cy + dy) * SEG_W;
          for (let dx = -R; dx <= R; dx++) {
            const idx = row + (cx + dx);
            const w = this.observedMask[idx] ? 0.05 : 1.0;
            sumH += this.entropyMap[idx] * w;
            if (!this.observedMask[idx]) unobs++;
            tot++;
          }
        }
        if (unobs < 8) continue;
        const score = (sumH / tot) * ior;
        if (score > bestScore) {
          bestScore = score;
          bestX = cx;
          bestY = cy;
        }
      }
    }
    return { x: bestX, y: bestY, score: Math.max(0, bestScore) };
  }

  /** Execute ONE real foveal saccade: reveal 11x11 high-res RGB at the chosen gaze point and re-run the real U-Net! */
  stepGlimpse(forcedPoint?: { x: number; y: number }): FovealGlimpseRecord | null {
    if (this.halted && !forcedPoint) return null;
    const target = forcedPoint
      ? { x: Math.max(0, Math.min(SEG_W - 1, forcedPoint.x)), y: Math.max(0, Math.min(SEG_H - 1, forcedPoint.y)), score: this.nextTarget.score }
      : this.nextTarget;

    const R = this.foveaRadius;
    for (let dy = -R; dy <= R; dy++) {
      const y = target.y + dy;
      if (y < 0 || y >= SEG_H) continue;
      for (let dx = -R; dx <= R; dx++) {
        const x = target.x + dx;
        if (x < 0 || x >= SEG_W) continue;
        // Circular fovea aperture feels natural and matches human vision
        if (dx * dx + dy * dy > (R + 0.5) * (R + 0.5)) continue;
        const idx = y * SEG_W + x;
        this.observedMask[idx] = 1;
        this.workingRgb[idx * 3] = this.fullRgb[idx * 3];
        this.workingRgb[idx * 3 + 1] = this.fullRgb[idx * 3 + 1];
        this.workingRgb[idx * 3 + 2] = this.fullRgb[idx * 3 + 2];
      }
    }

    // Re-run the REAL 2D Conv U-Net strictly on workingRgb (blurred peripheral + observed foveal patches ONLY!)
    this.currentPass = runRealConvSegmentationOnRgb(this.workingRgb, this.scene.gt, this.scene.classes, this.networkId);
    this.entropyMap = computeEntropyMap(this.currentPass.probs, this.scene.classes.length);
    const stepNum = this.glimpses.length;
    const rec: FovealGlimpseRecord = {
      step: stepNum,
      x: target.x,
      y: target.y,
      patchUncertainty: target.score,
      observedFrac: this.observedFraction(),
      mIoU: this.currentPass.mIoU,
      pixelAcc: this.currentPass.pixelAcc,
      meanEntropy: this.meanEntropy(),
    };
    this.glimpses.push(rec);

    this.nextTarget = this.selectNextSaccadeTarget();
    // Auto-halt when max glimpses reached OR all remaining high-uncertainty regions have been resolved!
    if (stepNum >= this.maxGlimpses || this.nextTarget.score < 0.14) {
      this.halted = true;
    }
    return rec;
  }
}
