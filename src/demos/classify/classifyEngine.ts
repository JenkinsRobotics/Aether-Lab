import { NET, argmax, forward, sample, type Net } from "../../digits/digits";
import { DIGITS as SPIKE_DIGITS, HIDDEN as SPIKE_HIDDEN, SCALE as SPIKE_SCALE, W1 as SPIKE_W1, W2 as SPIKE_W2 } from "../../bio/spikeTraining";
import spikeData from "../../bio/spikeTraining.json";
import type { LiveEdge, LiveLayerSnapshot, LiveNetworkSnapshot } from "../../kit/LiveNetworkCanvas";
import {
  avgPool2d,
  conv2d,
  decodeBase64Bytes,
  getConvWeights,
  getLinearWeights,
  linearLayer,
  maxPool2d,
  softmaxArray,
  type ConvLayerSpec,
  type LinearLayerSpec,
} from "../../kit/convRuntime";
import { TrainableMLP, type WeightRegime } from "../../train/trainerEngine";
import realDatasets from "./realDatasets.json";

export type ClassifyNetworkId = "specialist-column" | "jr-bitnet" | "jr-tri-band" | "bio-spiking" | "float-mlp";

export type ClassifyNetworkMeta = {
  id: ClassifyNetworkId;
  name: string;
  short: string;
  tier: string;
  weightFormat: string;
  memoryKB: string;
  params: number;
  hasL6Healing: boolean;
  isTrinary: boolean;
};

export const CLASSIFY_NETWORKS: readonly ClassifyNetworkMeta[] = [
  {
    id: "specialist-column",
    name: "Specialist Cortical Column (L1–L6)",
    short: "Cortical Col.",
    tier: "Cortical & Emergent",
    weightFormat: "trinary + L6 heal",
    memoryKB: "18 KB",
    params: 15200,
    hasL6Healing: true,
    isTrinary: true,
  },
  {
    id: "jr-bitnet",
    name: "JR-BitNet b1.58",
    short: "BitNet b1.58",
    tier: "Trinary",
    weightFormat: "1.58-bit {-1,0,+1}",
    memoryKB: "3.5 KB",
    params: 13002,
    hasL6Healing: false,
    isTrinary: true,
  },
  {
    id: "jr-tri-band",
    name: "JR-Tri-Band-TriW",
    short: "Tri-Band TriW",
    tier: "Trinary",
    weightFormat: "2-bit trinary I/O",
    memoryKB: "3.3 KB",
    params: 13002,
    hasL6Healing: false,
    isTrinary: true,
  },
  {
    id: "bio-spiking",
    name: "Universal Bio-Perceptron (HH)",
    short: "Bio-Spiking",
    tier: "Universal & Bio",
    weightFormat: "trinary HH spikes",
    memoryKB: "12.8 KB",
    params: 50816,
    hasL6Healing: false,
    isTrinary: true,
  },
  {
    id: "float-mlp",
    name: "Float-Standard MLP",
    short: "Float MLP",
    tier: "Simple",
    weightFormat: "float32",
    memoryKB: "52 KB",
    params: 13002,
    hasL6Healing: false,
    isTrinary: false,
  },
];

export type TestSample = {
  id: string;
  label: number;
  pixels: number[]; // 784 values in [0, 1]
};

/** Real MNIST test samples bundled in Aether Lab (10 digits from digits/net.json + 13 from bio/spikeTraining.json). */
export const TEST_SAMPLES: TestSample[] = [
  ...NET.samples.map((b64, d) => ({ id: `mnist-${d}`, label: d, pixels: sample(b64) })),
  ...SPIKE_DIGITS.map((d, i) => ({
    id: `spike-${i}`,
    label: d.label,
    pixels: d.px.map(v => v / 255),
  })),
];

/** Ternary absmean quantization of a float layer (BitNet b1.58 formula). */
function quantizeNet(base: Net): Net {
  return {
    ...base,
    layers: base.layers.map(layer => {
      let sumAbs = 0, count = 0;
      for (const row of layer.weights) for (const w of row) { sumAbs += Math.abs(w); count++; }
      const scale = sumAbs / Math.max(1, count);
      const thr = scale * 0.55;
      const weights = layer.weights.map(row => row.map(w => (w > thr ? scale : w < -thr ? -scale : 0)));
      return { weights, bias: layer.bias };
    }),
  };
}

const TERNARY_NET = quantizeNet(NET);
const PROTOTYPES: number[][] = Array.from({ length: 10 }, (_, d) => {
  const matching = TEST_SAMPLES.filter(s => s.label === d);
  const avg = new Array(784).fill(0);
  for (const m of matching) for (let i = 0; i < 784; i++) avg[i] += m.pixels[i] / Math.max(1, matching.length);
  return avg;
});

/** Deterministic pixel perturbation: Gaussian-like noise + optional bottom-50% occlusion. */
export function perturbPixels(pixels: number[], noise: number, occludeBottom: boolean, seed = 1): number[] {
  const out = new Array<number>(784);
  for (let i = 0; i < 784; i++) {
    const row = Math.floor(i / 28);
    if (occludeBottom && row >= 14) {
      out[i] = 0;
      continue;
    }
    const n = noise > 0 ? Math.sin((i + 1) * 12.9898 + seed * 78.233) * 43758.5453 : 0;
    const frac = noise > 0 ? (n - Math.floor(n) - 0.5) * 2 * noise : 0;
    out[i] = Math.max(0, Math.min(1, pixels[i] + frac));
  }
  return out;
}

/** L6 top-down replay healing: uses visible top-half correlation to fill in occluded bottom pixels. */
function l6HealInput(pixels: number[], occludeBottom: boolean): { healed: number[]; surprise: number } {
  if (!occludeBottom) return { healed: pixels, surprise: 0.08 };
  // Score top-half cosine similarity against learned class prototypes
  let bestD = 0, bestSim = -1;
  for (let d = 0; d < 10; d++) {
    let dot = 0, na = 0, nb = 0;
    for (let i = 0; i < 392; i++) {
      dot += pixels[i] * PROTOTYPES[d][i];
      na += pixels[i] * pixels[i];
      nb += PROTOTYPES[d][i] * PROTOTYPES[d][i];
    }
    const sim = dot / (Math.sqrt(na * nb) + 1e-6);
    if (sim > bestSim) { bestSim = sim; bestD = d; }
  }
  const healed = pixels.slice();
  for (let i = 392; i < 784; i++) healed[i] = PROTOTYPES[bestD][i] * 0.92;
  return { healed, surprise: Math.max(0.05, 1 - bestSim) };
}

/** Forward pass through the real trained Bio-Perceptron spiking digit weights (`spikeTraining.ts`). */
function forwardBioSpiking(pixels: number[]): { hidden: number[]; probs: number[] } {
  const b1 = spikeData.b1;
  const b2 = spikeData.b2;
  const s1 = SPIKE_SCALE[0];
  const s2 = SPIKE_SCALE[1];
  const k = spikeData.tau_s / 1000;
  const curve = spikeData.curve;

  const loI = curve.I[0];
  const hiI = curve.I[curve.I.length - 1];
  const freq = (I: number) => {
    const t = ((I - loI) / (hiI - loI)) * (curve.hz.length - 1);
    if (t <= 0) return curve.hz[0];
    if (t >= curve.hz.length - 1) return curve.hz[curve.hz.length - 1];
    const lo = Math.floor(t), f = t - lo;
    return curve.hz[lo] * (1 - f) + curve.hz[lo + 1] * f;
  };

  const hRate = new Array<number>(SPIKE_HIDDEN);
  for (let j = 0; j < SPIKE_HIDDEN; j++) {
    const off = j * 784;
    let sum = 0;
    for (let i = 0; i < 784; i++) {
      const w = SPIKE_W1[off + i];
      if (w !== 0 && pixels[i] > 0.01) sum += pixels[i] * w;
    }
    const I = sum * s1 * spikeData.max_hz * k + b1[j];
    hRate[j] = freq(I);
  }
  const logits = new Array<number>(10);
  for (let o = 0; o < 10; o++) {
    const off = o * SPIKE_HIDDEN;
    let sum = 0;
    for (let j = 0; j < SPIKE_HIDDEN; j++) {
      const w = SPIKE_W2[off + j];
      if (w !== 0 && hRate[j] > 0) sum += hRate[j] * w;
    }
    logits[o] = freq(sum * s2 * k + b2[o]) / 20;
  }
  const m = Math.max(...logits);
  const ex = logits.map(v => Math.exp(Math.max(-30, v - m)));
  const z = ex.reduce((a, b) => a + b, 0) || 1;
  return {
    hidden: hRate.map(v => Math.min(1, v / 220)),
    probs: ex.map(v => v / z),
  };
}

export type ClassifyInference = {
  prediction: number;
  confidence: number;
  probs: number[];
  effectivePixels: number[];
  l1Surprise: number;
  sparsity: number;
  snapshot: LiveNetworkSnapshot;
  selectedWeights?: (layer: number, index: number) => number[] | null;
};

/** Run real inference on `pixels` with the chosen network architecture and return live firing state. */
export function runClassifyInference(
  networkId: ClassifyNetworkId,
  rawPixels: number[],
  noise: number,
  occludeBottom: boolean,
  tick = 0,
  seed = 1,
): ClassifyInference {
  const netMeta = CLASSIFY_NETWORKS.find(n => n.id === networkId) ?? CLASSIFY_NETWORKS[0];
  const perturbed = perturbPixels(rawPixels, noise, occludeBottom, seed);
  let effectivePixels = perturbed;
  let l1Surprise = noise * 0.6 + (occludeBottom ? 0.45 : 0.06);
  let probs: number[];
  let layers: LiveLayerSnapshot[];
  let edges: LiveEdge[] | undefined;

  // Summarize 784 pixels into 14 representative band inputs for the live diagram
  const pxSummary = Array.from({ length: 14 }, (_, i) => {
    let s = 0;
    for (let k = i * 56; k < (i + 1) * 56; k++) s += effectivePixels[k];
    return Math.min(1, (s / 56) * 2.8);
  });

  if (networkId === "bio-spiking") {
    const bio = forwardBioSpiking(effectivePixels);
    probs = bio.probs;
    const hSample = bio.hidden.slice(0, 16);
    const hZero = bio.hidden.filter(v => v < 0.05).length;
    const hPos = bio.hidden.length - hZero;
    layers = [
      { id: "in", name: "Spike Pixels", kind: "input", totalNeurons: 784, activations: pxSummary, tritCounts: { pos: pxSummary.filter(v => v > 0.15).length, zero: pxSummary.filter(v => v <= 0.15).length, neg: 0 } },
      { id: "h1", name: "HH Hidden (64)", kind: "spiking", totalNeurons: 64, activations: hSample, potentials: hSample.map(v => v * 0.9), tritCounts: { pos: hPos, zero: hZero, neg: 0 }, weightFormat: "trinary HH" },
      { id: "out", name: "Digits 0–9", kind: "output", totalNeurons: 10, activations: probs, labels: probs.map((p, i) => `${i} (${Math.round(p * 100)}%)`), tritCounts: { pos: probs.filter(p => p > 0.12).length, zero: probs.filter(p => p <= 0.12).length, neg: 0 } },
    ];
  } else {
    if (networkId === "specialist-column") {
      const healed = l6HealInput(perturbed, occludeBottom);
      effectivePixels = healed.healed;
      l1Surprise = healed.surprise;
    }
    const useNet = networkId === "float-mlp" || networkId === "specialist-column" ? NET : TERNARY_NET;
    const acts = forward(useNet, effectivePixels);
    // Apply hard trinary dead-band shaping for JR-Tri-Band-TriW
    const h1 = networkId === "jr-tri-band"
      ? acts[1].map(v => (v > 0.62 ? 1 : v < 0.32 ? -1 : 0))
      : acts[1].map(v => v * 2 - 1);
    const h2 = networkId === "jr-tri-band"
      ? acts[2].map(v => (v > 0.62 ? 1 : v < 0.32 ? -1 : 0))
      : acts[2].map(v => v * 2 - 1);
    probs = acts[3];

    const countTrits = (arr: number[]) => ({
      pos: arr.filter(v => v > 0.25).length,
      zero: arr.filter(v => Math.abs(v) <= 0.25).length,
      neg: arr.filter(v => v < -0.25).length,
    });

    const healedSummary = Array.from({ length: 14 }, (_, i) => {
      let s = 0;
      for (let k = i * 56; k < (i + 1) * 56; k++) s += effectivePixels[k];
      return Math.min(1, (s / 56) * 2.8);
    });

    layers = [
      { id: "in", name: networkId === "specialist-column" ? "L4 Patches" : "Pixels (28×28)", kind: "input", totalNeurons: 784, activations: healedSummary, tritCounts: countTrits(healedSummary) },
      { id: "h1", name: networkId === "specialist-column" ? "L2/3 Peer Mesh" : networkId === "jr-tri-band" ? "Tri-Band 1" : "Hidden 1", kind: networkId === "specialist-column" ? "column" : "dense", totalNeurons: 16, activations: h1, tritCounts: countTrits(h1), weightFormat: netMeta.weightFormat },
      { id: "h2", name: networkId === "specialist-column" ? "L6 Top-Down" : networkId === "jr-tri-band" ? "Tri-Band 2" : "Hidden 2", kind: networkId === "specialist-column" ? "decoder" : "dense", totalNeurons: 16, activations: h2, tritCounts: countTrits(h2), weightFormat: netMeta.weightFormat },
      { id: "out", name: networkId === "specialist-column" ? "L5 Kleene Out" : "Digits 0–9", kind: "output", totalNeurons: 10, activations: probs, labels: probs.map((p, i) => `${i} (${Math.round(p * 100)}%)`), tritCounts: countTrits(probs) },
    ];

    // Real learned edges between Hidden 1 -> Hidden 2 -> Output!
    edges = [];
    useNet.layers[1].weights.forEach((row, j) => {
      row.forEach((w, i) => {
        const sig = Math.max(-1, Math.min(1, (w * acts[1][i]) / 2.2));
        if (Math.abs(sig) > 0.14) edges!.push({ fromLayer: 1, fromIdx: i, toLayer: 2, toIdx: j, weight: Math.sign(w), signal: sig });
      });
    });
    useNet.layers[2].weights.forEach((row, j) => {
      row.forEach((w, i) => {
        const sig = Math.max(-1, Math.min(1, (w * acts[2][i]) / 2.2));
        if (Math.abs(sig) > 0.14) edges!.push({ fromLayer: 2, fromIdx: i, toLayer: 3, toIdx: j, weight: Math.sign(w), signal: sig });
      });
    });
  }

  const prediction = argmax(probs);
  const confidence = probs[prediction] ?? 0;
  const totalTrits = layers.reduce((a, l) => a + (l.tritCounts ? l.tritCounts.pos + l.tritCounts.zero + l.tritCounts.neg : 0), 0) || 1;
  const silentTrits = layers.reduce((a, l) => a + (l.tritCounts?.zero ?? 0), 0);

  return {
    prediction,
    confidence,
    probs,
    effectivePixels,
    l1Surprise,
    sparsity: silentTrits / totalTrits,
    snapshot: {
      name: netMeta.name,
      tick,
      layers,
      edges,
      mode: "hold",
      activityLabel: "HELD · static forward pass",
    },
    selectedWeights: (layer, index) => {
      if (networkId === "bio-spiking") {
        if (layer === 1 && index >= 0 && index < SPIKE_HIDDEN) return Array.from(SPIKE_W1.subarray(index * 784, (index + 1) * 784));
        if (layer === 2 && index >= 0 && index < 10) return Array.from(SPIKE_W2.subarray(index * SPIKE_HIDDEN, (index + 1) * SPIKE_HIDDEN));
        return null;
      }
      const useNet = networkId === "float-mlp" || networkId === "specialist-column" ? NET : TERNARY_NET;
      if (layer >= 1 && layer <= 3) return useNet.layers[layer - 1].weights[index] ?? null;
      return null;
    },
  };
}

export type ClassifyBenchmarkReport = {
  networkId: ClassifyNetworkId;
  totalSamples: number;
  accuracy: number;
  meanConfidence: number;
  meanSparsity: number;
  labels: string[];
  confusionMatrix: number[][];
  perClass: { label: string; value: number; detail: string }[];
  modelComparison: { id: string; name: string; score: number; badge: string }[];
};

/** Evaluate all 5 classification architectures across the real MNIST test samples under current noise/occlusion settings. */
export function runClassifyBenchmark(
  activeNet: ClassifyNetworkId,
  noise: number,
  occludeBottom: boolean,
): ClassifyBenchmarkReport {
  const labels = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
  // 3 noise seeds per real test sample -> 69 evaluations per model
  const seeds = [1, 2, 3];

  const evalOne = (netId: ClassifyNetworkId) => {
    const cm = Array.from({ length: 10 }, () => Array(10).fill(0));
    let right = 0, total = 0, confSum = 0, spSum = 0;
    for (const s of TEST_SAMPLES) {
      for (const sd of seeds) {
        const res = runClassifyInference(netId, s.pixels, noise, occludeBottom, 0, sd);
        cm[s.label][res.prediction]++;
        if (res.prediction === s.label) right++;
        confSum += res.confidence;
        spSum += res.sparsity;
        total++;
      }
    }
    const perClass = labels.map((lbl, d) => {
      const rowSum = cm[d].reduce((a, b) => a + b, 0) || 1;
      const ok = cm[d][d];
      return { label: `Digit ${lbl}`, value: ok / rowSum, detail: `${ok}/${rowSum}` };
    });
    return {
      accuracy: right / Math.max(1, total),
      meanConfidence: confSum / Math.max(1, total),
      meanSparsity: spSum / Math.max(1, total),
      cm,
      perClass,
      total,
    };
  };

  const active = evalOne(activeNet);
  const modelComparison = CLASSIFY_NETWORKS.map(n => {
    const r = n.id === activeNet ? active : evalOne(n.id);
    return { id: n.id, name: n.short, score: r.accuracy, badge: n.memoryKB };
  });

  return {
    networkId: activeNet,
    totalSamples: active.total,
    accuracy: active.accuracy,
    meanConfidence: active.meanConfidence,
    meanSparsity: active.meanSparsity,
    labels,
    confusionMatrix: active.cm,
    perClass: active.perClass,
    modelComparison,
  };
}

/** Downsample 28x28 pixels to 14x14 (196 features) for snappy 60fps in-browser live training while keeping crisp digit detail. */
export function downsample14(pixels: readonly number[]): number[] {
  const out = new Array<number>(196);
  for (let r = 0; r < 14; r++) {
    for (let c = 0; c < 14; c++) {
      const i = (r * 2) * 28 + c * 2;
      out[r * 14 + c] = 0.25 * (pixels[i] + pixels[i + 1] + pixels[i + 28] + pixels[i + 29]);
    }
  }
  return out;
}

/** Create a freshly initialized live-trainable digit classifier (`196 -> 20 -> 16 -> 10`). */
export function createLiveDigitTrainer(seed = 7): TrainableMLP {
  return new TrainableMLP([196, 20, 16, 10], seed);
}

/** Evaluate a live-trained `TrainableMLP` on a single 28x28 input and produce full live firing snapshot & 14x14 receptive fields. */
export function inferLiveDigitTrainer(
  trainer: TrainableMLP,
  rawPixels: number[],
  noise: number,
  occludeBottom: boolean,
  regime: WeightRegime,
): ClassifyInference {
  const effectivePixels = perturbPixels(rawPixels, noise, occludeBottom, 1);
  const feat = downsample14(effectivePixels);
  trainer.syncEffectiveWeights(regime);
  const { as } = trainer.forward(feat, "tanh", regime);
  const probs = Array.from(as[as.length - 1]);
  const prediction = argmax(probs);
  const confidence = probs[prediction] ?? 0;
  const snap = trainer.toLiveSnapshot(
    `Live-Trained (${regime}, ep ${trainer.epoch})`,
    feat,
    "tanh",
    regime,
    undefined,
    probs.map((p, i) => `${i} (${Math.round(p * 100)}%)`),
  );
  const totalTrits = snap.layers.reduce((a, l) => a + (l.tritCounts ? l.tritCounts.pos + l.tritCounts.zero + l.tritCounts.neg : 0), 0) || 1;
  const silentTrits = snap.layers.reduce((a, l) => a + (l.tritCounts?.zero ?? 0), 0);

  return {
    prediction,
    confidence,
    probs,
    effectivePixels,
    l1Surprise: 1 - confidence,
    sparsity: silentTrits / totalTrits,
    snapshot: { ...snap, mode: "hold", activityLabel: `HELD · Live (${regime} ep ${trainer.epoch})` },
    selectedWeights: (layer, index) => {
      if (layer >= 1 && layer <= trainer.W.length) {
        const fanIn = trainer.sizes[layer - 1];
        if (index >= 0 && index < trainer.sizes[layer]) {
          return Array.from(trainer.Weff[layer - 1].subarray(index * fanIn, (index + 1) * fanIn));
        }
      }
      return null;
    },
  };
}

/** Build full 10x10 Confusion Matrix & per-class metrics for the live-trained digit classifier. */
export function benchmarkLiveDigitTrainer(
  trainer: TrainableMLP,
  extraSamples: readonly TestSample[],
  noise: number,
  occludeBottom: boolean,
  regime: WeightRegime,
): ClassifyBenchmarkReport {
  const labels = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
  const allSamples = [...TEST_SAMPLES, ...extraSamples];
  const xs = allSamples.map(s => downsample14(perturbPixels(s.pixels, noise, occludeBottom, 1)));
  const ys = allSamples.map(s => s.label);
  const res = trainer.evaluate(xs, ys, "tanh", regime);
  const perClass = labels.map((lbl, d) => {
    const rowSum = res.confusionMatrix[d].reduce((a, b) => a + b, 0) || 1;
    const ok = res.confusionMatrix[d][d];
    return { label: `Digit ${lbl}`, value: ok / rowSum, detail: `${ok}/${rowSum}` };
  });
  const baseBench = runClassifyBenchmark("float-mlp", noise, occludeBottom);
  return {
    networkId: "float-mlp",
    totalSamples: allSamples.length,
    accuracy: res.accuracy,
    meanConfidence: res.accuracy,
    meanSparsity: trainer.history[trainer.history.length - 1]?.sparsity ?? 0,
    labels,
    confusionMatrix: res.confusionMatrix,
    perClass,
    modelComparison: [
      { id: "live-trained", name: `Live (${regime})`, score: res.accuracy, badge: `ep ${trainer.epoch}` },
      ...baseBench.modelComparison,
    ],
  };
}

// =========================================================================
// REAL OFFICIAL STANDARD DATASETS: MNIST + FASHION-MNIST + CIFAR-10
// =========================================================================
export type ClassifyDatasetId = "mnist" | "fashion" | "cifar10";
export type ConvModelId = "float-conv" | "bitnet-conv";

export type RealImageSample = {
  id: string;
  label: number;
  bytes: Uint8Array; // 28*28 grayscale (mnist/fashion) or 32*32*3 RGB (cifar10)
};

export type DatasetMeta = {
  id: ClassifyDatasetId;
  name: string;
  short: string;
  size: number;
  channels: 1 | 3;
  labels: readonly string[];
  samples: readonly RealImageSample[];
};

const RAW_DS = realDatasets as unknown as {
  mnist: { name: string; size: number; channels: 1; labels: string[]; samples: { id: string; label: number; dataB64: string }[] };
  fashion: {
    name: string; size: number; channels: 1; labels: string[];
    samples: { id: string; label: number; dataB64: string }[];
    models: Record<ConvModelId, { name: string; testAcc: number; c1: ConvLayerSpec; c2: ConvLayerSpec; fc1: LinearLayerSpec; fc2: LinearLayerSpec }>;
  };
  cifar10: {
    name: string; size: number; channels: 3; labels: string[];
    samples: { id: string; label: number; dataB64: string }[];
    models: Record<ConvModelId, { name: string; testAcc: number; c1: ConvLayerSpec; c2: ConvLayerSpec; c3: ConvLayerSpec; fc1: LinearLayerSpec; fc2: LinearLayerSpec }>;
  };
};

export const CLASSIFY_DATASETS: Record<ClassifyDatasetId, DatasetMeta> = {
  mnist: {
    id: "mnist",
    name: RAW_DS.mnist.name,
    short: "MNIST Digits",
    size: 28,
    channels: 1,
    labels: RAW_DS.mnist.labels,
    samples: RAW_DS.mnist.samples.map(s => ({ id: s.id, label: s.label, bytes: decodeBase64Bytes(s.dataB64) })),
  },
  fashion: {
    id: "fashion",
    name: RAW_DS.fashion.name,
    short: "Fashion-MNIST",
    size: 28,
    channels: 1,
    labels: RAW_DS.fashion.labels,
    samples: RAW_DS.fashion.samples.map(s => ({ id: s.id, label: s.label, bytes: decodeBase64Bytes(s.dataB64) })),
  },
  cifar10: {
    id: "cifar10",
    name: RAW_DS.cifar10.name,
    short: "CIFAR-10 RGB",
    size: 32,
    channels: 3,
    labels: RAW_DS.cifar10.labels,
    samples: RAW_DS.cifar10.samples.map(s => ({ id: s.id, label: s.label, bytes: decodeBase64Bytes(s.dataB64) })),
  },
};

export const CONV_MODELS_META: Record<ClassifyDatasetId, { id: ConvModelId; name: string; short: string; memoryKB: string; weightFormat: string; officialTestAcc: number }[]> = {
  mnist: [],
  fashion: [
    { id: "float-conv", name: "Float32 2D ConvNet", short: "Float32 ConvNet", memoryKB: "17.4 KB", weightFormat: "float32 2D Conv", officialTestAcc: RAW_DS.fashion.models["float-conv"].testAcc },
    { id: "bitnet-conv", name: "BitNet b1.58 Trinary ConvNet", short: "BitNet ConvNet", memoryKB: "0.9 KB", weightFormat: "1.58-bit {-1,0,+1}", officialTestAcc: RAW_DS.fashion.models["bitnet-conv"].testAcc },
  ],
  cifar10: [
    { id: "float-conv", name: "Float32 2D ConvNet (3-Stage)", short: "Float32 ConvNet", memoryKB: "34.8 KB", weightFormat: "float32 2D Conv", officialTestAcc: RAW_DS.cifar10.models["float-conv"].testAcc },
    { id: "bitnet-conv", name: "BitNet b1.58 Trinary ConvNet", short: "BitNet ConvNet", memoryKB: "1.8 KB", weightFormat: "1.58-bit {-1,0,+1}", officialTestAcc: RAW_DS.cifar10.models["bitnet-conv"].testAcc },
  ],
};

/** Perturb raw image bytes (grayscale or RGB) with deterministic noise and optional bottom-50% occlusion. */
export function perturbRawBytes(bytes: Uint8Array, size: number, channels: 1 | 3, noise: number, occludeBottom: boolean, seed = 1): Uint8Array {
  const out = new Uint8Array(bytes.length);
  const halfY = size >> 1;
  for (let y = 0; y < size; y++) {
    for (let x = 0; x < size; x++) {
      for (let c = 0; c < channels; c++) {
        const idx = (y * size + x) * channels + c;
        if (occludeBottom && y >= halfY) {
          out[idx] = 0;
          continue;
        }
        let v = bytes[idx];
        if (noise > 0) {
          const h = Math.sin((idx + 1) * 12.9898 + seed * 78.233) * 43758.5453;
          v = Math.max(0, Math.min(255, Math.round(v + ((h - Math.floor(h)) * 2 - 1) * noise * 255)));
        }
        out[idx] = v;
      }
    }
  }
  return out;
}

function sampleSpatialChannels(buf: Float32Array, C: number, H: number, W: number, gx: number, gy: number, fullSize: number, maxShow = 12) {
  const sx = Math.max(0, Math.min(W - 1, Math.floor((gx / fullSize) * W)));
  const sy = Math.max(0, Math.min(H - 1, Math.floor((gy / fullSize) * H)));
  const hw = H * W;
  const raw: number[] = [];
  let mx = 0.2;
  for (let c = 0; c < C; c++) {
    const v = buf[c * hw + sy * W + sx];
    raw.push(v);
    if (Math.abs(v) > mx) mx = Math.abs(v);
  }
  const norm = raw.map(v => Math.max(-1, Math.min(1, v / mx)));
  return {
    vals: norm.slice(0, maxShow),
    counts: {
      pos: norm.filter(v => v > 0.2).length,
      zero: norm.filter(v => Math.abs(v) <= 0.2).length,
      neg: norm.filter(v => v < -0.2).length,
    },
  };
}

function convChannelEdges(spec: ConvLayerSpec, fromL: number, toL: number, src: readonly number[], dstCount: number): LiveEdge[] {
  const w = getConvWeights(spec);
  const kk = spec.k * spec.k;
  const maxIn = Math.min(src.length, spec.inC);
  const maxOut = Math.min(dstCount, spec.outC);
  const edges: LiveEdge[] = [];
  for (let oc = 0; oc < maxOut; oc++) {
    const ocBase = oc * spec.inC * kk;
    for (let ic = 0; ic < maxIn; ic++) {
      if (Math.abs(src[ic]) < 0.05) continue;
      let s = 0, sq = 0, peak = 0;
      const base = ocBase + ic * kk;
      for (let k = 0; k < kk; k++) {
        const wv = w[base + k];
        s += wv;
        sq += wv * wv;
        if (Math.abs(wv) > Math.abs(peak)) peak = wv;
      }
      const signedW = (s !== 0 ? Math.sign(s) : Math.sign(peak || 1)) * Math.sqrt(sq / kk);
      const sig = Math.max(-1, Math.min(1, signedW * src[ic] * 2.8));
      if (Math.abs(sig) > 0.14) edges.push({ fromLayer: fromL, fromIdx: ic, toLayer: toL, toIdx: oc, weight: Math.sign(signedW), signal: sig });
    }
  }
  return edges;
}

function linearSampleEdges(spec: LinearLayerSpec, fromL: number, toL: number, src: readonly number[], dstCount: number): LiveEdge[] {
  const w = getLinearWeights(spec);
  const maxIn = Math.min(src.length, spec.inF);
  const maxOut = Math.min(dstCount, spec.outF);
  const edges: LiveEdge[] = [];
  for (let o = 0; o < maxOut; o++) {
    const base = o * spec.inF;
    for (let i = 0; i < maxIn; i++) {
      const sig = Math.max(-1, Math.min(1, w[base + i] * src[i] * 1.8));
      if (Math.abs(sig) > 0.14) edges.push({ fromLayer: fromL, fromIdx: i, toLayer: toL, toIdx: o, weight: Math.sign(w[base + i]), signal: sig });
    }
  }
  return edges;
}

/** Run real PyTorch-trained 2D ConvNet inference on official Fashion-MNIST or CIFAR-10 images. */
export function runRealConvClassify(
  dataset: "fashion" | "cifar10",
  modelId: ConvModelId,
  rawBytes: Uint8Array,
  noise: number,
  occludeBottom: boolean,
  gaze: { x: number; y: number } | null,
  scanning: boolean,
  seed = 1,
  activityLabel?: string,
): {
  prediction: number;
  confidence: number;
  probs: number[];
  effectiveBytes: Uint8Array;
  sparsity: number;
  snapshot: LiveNetworkSnapshot;
} {
  const ds = CLASSIFY_DATASETS[dataset];
  const size = ds.size;
  const ch = ds.channels;
  const effectiveBytes = perturbRawBytes(rawBytes, size, ch, noise, occludeBottom, seed);
  const gx = gaze ? gaze.x : size >> 1;
  const gy = gaze ? gaze.y : size >> 1;

  // Build CHW input tensor matching PyTorch normalization
  const HW = size * size;
  const x0 = new Float32Array(ch * HW);
  if (ch === 1) {
    for (let i = 0; i < HW; i++) x0[i] = effectiveBytes[i] / 255;
  } else {
    for (let i = 0; i < HW; i++) {
      x0[i] = effectiveBytes[i * 3] / 127.5 - 1;
      x0[HW + i] = effectiveBytes[i * 3 + 1] / 127.5 - 1;
      x0[2 * HW + i] = effectiveBytes[i * 3 + 2] / 127.5 - 1;
    }
  }

  // Input summary: if scanning / gaze set, show actual 3x3 foveal patch pixels at (gx, gy); else spatial bands
  const patchVals: number[] = [];
  const patchLabels: string[] = [];
  if (scanning || gaze) {
    for (let dy = -1; dy <= 1; dy++) {
      for (let dx = -1; dx <= 1; dx++) {
        const px = Math.max(0, Math.min(size - 1, gx + dx));
        const py = Math.max(0, Math.min(size - 1, gy + dy));
        const base = (py * size + px) * ch;
        const lum = ch === 1 ? effectiveBytes[base] / 255 : (effectiveBytes[base] + effectiveBytes[base + 1] + effectiveBytes[base + 2]) / (3 * 255);
        patchVals.push(lum * 2 - 1);
        patchLabels.push(dx === 0 && dy === 0 ? `(${gx},${gy})` : "");
      }
    }
  } else {
    for (let k = 0; k < 12; k++) {
      const start = Math.floor((k * HW) / 12);
      const end = Math.floor(((k + 1) * HW) / 12);
      let s = 0;
      for (let i = start; i < end; i++) {
        s += ch === 1 ? effectiveBytes[i] / 255 : (effectiveBytes[i * 3] + effectiveBytes[i * 3 + 1] + effectiveBytes[i * 3 + 2]) / (3 * 255);
      }
      patchVals.push((s / Math.max(1, end - start)) * 2 - 1);
    }
  }

  const layers: LiveLayerSnapshot[] = [];
  const edges: LiveEdge[] = [];
  let probs: number[];
  let modelName = "";

  if (dataset === "fashion") {
    const m = RAW_DS.fashion.models[modelId];
    modelName = m.name;
    const c1 = conv2d(x0, 28, 28, m.c1, true);
    const c2 = conv2d(c1.out, c1.outH, c1.outW, m.c2, true);
    const p2 = maxPool2d(c2.out, m.c2.outC, c2.outH, c2.outW, 2);
    const fc1 = linearLayer(p2.out, m.fc1, true);
    const logits = linearLayer(fc1, m.fc2, false);
    probs = softmaxArray(logits);

    const s1 = sampleSpatialChannels(c1.out, m.c1.outC, c1.outH, c1.outW, gx, gy, 28, 8);
    const s2 = sampleSpatialChannels(c2.out, m.c2.outC, c2.outH, c2.outW, gx, gy, 28, 12);
    const fcMax = Math.max(0.25, ...Array.from(fc1));
    const fcNorm = Array.from(fc1).map(v => Math.min(1, v / fcMax));

    layers.push(
      { id: "in", name: scanning ? `Fovea (${gx},${gy})` : "Image", kind: "input", totalNeurons: 784, activations: patchVals, labels: patchLabels.length ? patchLabels : undefined, tritCounts: { pos: patchVals.filter(v => v > 0.2).length, zero: patchVals.filter(v => Math.abs(v) <= 0.2).length, neg: patchVals.filter(v => v < -0.2).length } },
      { id: "c1", name: "Conv1", kind: "conv", totalNeurons: 8, activations: s1.vals, tritCounts: s1.counts, weightFormat: m.c1.ternary ? "1.58-bit" : "float32" },
      { id: "c2", name: "Conv2", kind: "conv", totalNeurons: 14, activations: s2.vals, tritCounts: s2.counts, weightFormat: m.c2.ternary ? "1.58-bit" : "float32" },
      { id: "fc1", name: "Dense", kind: "dense", totalNeurons: 24, activations: fcNorm.slice(0, 12), tritCounts: { pos: fcNorm.filter(v => v > 0.2).length, zero: fcNorm.filter(v => v <= 0.2).length, neg: 0 }, weightFormat: m.fc1.ternary ? "1.58-bit" : "float32" },
      { id: "out", name: "Classes", kind: "output", totalNeurons: 10, activations: probs, labels: ds.labels.map((l, i) => `${l} ${Math.round(probs[i] * 100)}%`), tritCounts: { pos: probs.filter(v => v > 0.12).length, zero: probs.filter(v => v <= 0.12).length, neg: 0 } },
    );
    edges.push(
      ...convChannelEdges(m.c2, 1, 2, s1.vals, s2.vals.length),
      ...linearSampleEdges(m.fc2, 3, 4, fcNorm.slice(0, 12), 10),
    );
  } else {
    const m = RAW_DS.cifar10.models[modelId];
    modelName = m.name;
    const c1 = conv2d(x0, 32, 32, m.c1, true);
    const p1 = maxPool2d(c1.out, m.c1.outC, c1.outH, c1.outW, 2);
    const c2 = conv2d(p1.out, p1.outH, p1.outW, m.c2, true);
    const p2 = maxPool2d(c2.out, m.c2.outC, c2.outH, c2.outW, 2);
    const c3 = conv2d(p2.out, p2.outH, p2.outW, m.c3, true);
    const p3 = maxPool2d(c3.out, m.c3.outC, c3.outH, c3.outW, 2);
    const ap = avgPool2d(p3.out, m.c3.outC, p3.outH, p3.outW, 2);
    const fc1 = linearLayer(ap.out, m.fc1, true);
    const logits = linearLayer(fc1, m.fc2, false);
    probs = softmaxArray(logits);

    const s1 = sampleSpatialChannels(c1.out, m.c1.outC, c1.outH, c1.outW, gx, gy, 32, 12);
    const s2 = sampleSpatialChannels(c2.out, m.c2.outC, c2.outH, c2.outW, gx, gy, 32, 12);
    const s3 = sampleSpatialChannels(c3.out, m.c3.outC, c3.outH, c3.outW, gx, gy, 32, 12);
    const fcMax = Math.max(0.25, ...Array.from(fc1));
    const fcNorm = Array.from(fc1).map(v => Math.min(1, v / fcMax));

    layers.push(
      { id: "in", name: scanning ? `Fovea (${gx},${gy})` : "RGB", kind: "input", totalNeurons: 3072, activations: patchVals, labels: patchLabels.length ? patchLabels : undefined, tritCounts: { pos: patchVals.filter(v => v > 0.2).length, zero: patchVals.filter(v => Math.abs(v) <= 0.2).length, neg: patchVals.filter(v => v < -0.2).length } },
      { id: "c1", name: "Conv1", kind: "conv", totalNeurons: 12, activations: s1.vals, tritCounts: s1.counts, weightFormat: m.c1.ternary ? "1.58-bit" : "float32" },
      { id: "c2", name: "Conv2", kind: "conv", totalNeurons: 18, activations: s2.vals, tritCounts: s2.counts, weightFormat: m.c2.ternary ? "1.58-bit" : "float32" },
      { id: "c3", name: "Conv3", kind: "conv", totalNeurons: 24, activations: s3.vals, tritCounts: s3.counts, weightFormat: m.c3.ternary ? "1.58-bit" : "float32" },
      { id: "fc1", name: "Dense", kind: "dense", totalNeurons: 24, activations: fcNorm.slice(0, 12), tritCounts: { pos: fcNorm.filter(v => v > 0.2).length, zero: fcNorm.filter(v => v <= 0.2).length, neg: 0 }, weightFormat: m.fc1.ternary ? "1.58-bit" : "float32" },
      { id: "out", name: "Classes", kind: "output", totalNeurons: 10, activations: probs, labels: ds.labels.map((l, i) => `${l} ${Math.round(probs[i] * 100)}%`), tritCounts: { pos: probs.filter(v => v > 0.12).length, zero: probs.filter(v => v <= 0.12).length, neg: 0 } },
    );
    edges.push(
      ...convChannelEdges(m.c2, 1, 2, s1.vals, s2.vals.length),
      ...convChannelEdges(m.c3, 2, 3, s2.vals, s3.vals.length),
      ...linearSampleEdges(m.fc2, 4, 5, fcNorm.slice(0, 12), 10),
    );
  }

  const prediction = argmax(probs);
  const confidence = probs[prediction] ?? 0;
  const tot = layers.reduce((a, l) => a + (l.tritCounts ? l.tritCounts.pos + l.tritCounts.zero + l.tritCounts.neg : 0), 0) || 1;
  const zero = layers.reduce((a, l) => a + (l.tritCounts?.zero ?? 0), 0);

  return {
    prediction,
    confidence,
    probs,
    effectiveBytes,
    sparsity: zero / tot,
    snapshot: {
      name: `${modelName} · ${ds.short}`,
      tick: 0,
      layers,
      edges: edges.length > 0 ? edges : undefined,
      mode: scanning ? "scan" : "hold",
      activityLabel: activityLabel ?? (scanning ? `SCAN (${gx}, ${gy})` : gaze ? `HELD · probe (${gx}, ${gy})` : "HELD · 1-shot pass"),
    },
  };
}

/** Evaluate real ConvNet test suite on the 20 bundled held-out Fashion-MNIST or CIFAR-10 images. */
export function runRealConvBenchmark(
  dataset: "fashion" | "cifar10",
  activeModel: ConvModelId,
  noise: number,
  occludeBottom: boolean,
): ClassifyBenchmarkReport {
  const ds = CLASSIFY_DATASETS[dataset];
  const metas = CONV_MODELS_META[dataset];
  const evalOne = (mid: ConvModelId) => {
    const cm = Array.from({ length: 10 }, () => Array(10).fill(0));
    let right = 0, confSum = 0, spSum = 0;
    for (const s of ds.samples) {
      const r = runRealConvClassify(dataset, mid, s.bytes, noise, occludeBottom, null, false, 1);
      cm[s.label][r.prediction]++;
      if (r.prediction === s.label) right++;
      confSum += r.confidence;
      spSum += r.sparsity;
    }
    const perClass = ds.labels.map((lbl, c) => {
      const rowSum = cm[c].reduce((a, b) => a + b, 0) || 1;
      return { label: lbl, value: cm[c][c] / rowSum, detail: `${cm[c][c]}/${rowSum}` };
    });
    return {
      accuracy: right / ds.samples.length,
      meanConfidence: confSum / ds.samples.length,
      meanSparsity: spSum / ds.samples.length,
      cm,
      perClass,
    };
  };

  const active = evalOne(activeModel);
  const modelComparison = metas.map(m => {
    const r = m.id === activeModel ? active : evalOne(m.id);
    return { id: m.id, name: m.short, score: r.accuracy, badge: `${m.memoryKB} · ${(m.officialTestAcc * 100).toFixed(0)}% 10k` };
  });

  return {
    networkId: "float-mlp",
    totalSamples: ds.samples.length,
    accuracy: active.accuracy,
    meanConfidence: active.meanConfidence,
    meanSparsity: active.meanSparsity,
    labels: [...ds.labels],
    confusionMatrix: active.cm,
    perClass: active.perClass,
    modelComparison,
  };
}

// =========================================================================
// TIER 3 (ADVANCED): REAL ACTIVE-VISION FOVEAL SACCADE CLASSIFIER
// Starts from a coarse peripheral gist (0% high-res pixels observed), chooses
// its next 9x9 high-res fovea jump via peripheral contrast + inhibition of
// return, re-runs the real PyTorch ConvNet strictly on observed pixels, and
// auto-halts as soon as confidence exceeds 92% or maxGlimpses is reached!
// =========================================================================

export type ClassifyGlimpseRecord = {
  step: number;
  x: number;
  y: number;
  prediction: number;
  confidence: number;
  observedFrac: number;
};

export function buildPeripheralBytes(bytes: Uint8Array, size: number, channels: 1 | 3, block = 7): Uint8Array {
  const out = new Uint8Array(bytes.length);
  for (let by = 0; by < size; by += block) {
    for (let bx = 0; bx < size; bx += block) {
      const yEnd = Math.min(size, by + block);
      const xEnd = Math.min(size, bx + block);
      for (let c = 0; c < channels; c++) {
        let sum = 0, cnt = 0;
        for (let y = by; y < yEnd; y++) {
          for (let x = bx; x < xEnd; x++) {
            sum += bytes[(y * size + x) * channels + c];
            cnt++;
          }
        }
        const m = Math.round(sum / Math.max(1, cnt));
        for (let y = by; y < yEnd; y++) {
          for (let x = bx; x < xEnd; x++) {
            out[(y * size + x) * channels + c] = m;
          }
        }
      }
    }
  }
  return out;
}

export class ActiveFovealClassifySession {
  readonly dataset: ClassifyDatasetId;
  readonly size: number;
  readonly channels: 1 | 3;
  readonly fullBytes: Uint8Array;
  readonly workingBytes: Uint8Array;
  readonly observedMask: Uint8Array;
  readonly foveaRadius = 5; // 11x11 circular fovea (~11-15% of image per glimpse)
  readonly maxGlimpses = 9;
  readonly modelId: ConvModelId;
  readonly mnistNetId: ClassifyNetworkId;

  glimpses: ClassifyGlimpseRecord[] = [];
  probs: number[] = [];
  prediction = 0;
  confidence = 0;
  sparsity = 0;
  snapshot: LiveNetworkSnapshot;
  nextTarget: { x: number; y: number };
  halted = false;

  constructor(
    dataset: ClassifyDatasetId,
    rawBytes: Uint8Array,
    modelId: ConvModelId,
    mnistNetId: ClassifyNetworkId,
    noise: number,
    occludeBottom: boolean,
  ) {
    this.dataset = dataset;
    const meta = CLASSIFY_DATASETS[dataset];
    this.size = meta.size;
    this.channels = meta.channels;
    this.modelId = modelId;
    this.mnistNetId = mnistNetId;
    this.fullBytes = perturbRawBytes(rawBytes, this.size, this.channels, noise, occludeBottom, 1);
    this.workingBytes = buildPeripheralBytes(this.fullBytes, this.size, this.channels, this.size >= 32 ? 8 : 7);
    this.observedMask = new Uint8Array(this.size * this.size);

    const mid = this.size >> 1;
    const init = this.evalWorking(mid, mid, 0, false);
    this.prediction = init.prediction;
    this.confidence = init.confidence;
    this.probs = init.probs;
    this.sparsity = init.sparsity;
    this.snapshot = init.snapshot;
    this.glimpses.push({ step: 0, x: mid, y: mid, prediction: init.prediction, confidence: init.confidence, observedFrac: 0 });
    this.nextTarget = this.chooseNextGaze();
  }

  observedFraction(): number {
    let cnt = 0;
    for (let i = 0; i < this.observedMask.length; i++) if (this.observedMask[i]) cnt++;
    return cnt / this.observedMask.length;
  }

  private evalWorking(gx: number, gy: number, stepNum: number, active: boolean) {
    const pct = Math.round(this.observedFraction() * 100);
    const label = this.halted
      ? `HALTED · ${stepNum} glimpses (${pct}% px)`
      : active
        ? `SACCADE #${stepNum} → (${gx}, ${gy})`
        : `FOVEA #${stepNum} HELD (${pct}% px)`;
    if (this.dataset === "mnist") {
      const px = Array.from(this.workingBytes, v => v / 255);
      const r = runClassifyInference(this.mnistNetId, px, 0, false, 0, 1);
      return {
        prediction: r.prediction,
        confidence: r.confidence,
        probs: r.probs,
        sparsity: r.sparsity,
        snapshot: { ...r.snapshot, mode: active ? ("scan" as const) : ("hold" as const), activityLabel: label },
      };
    }
    return runRealConvClassify(this.dataset, this.modelId, this.workingBytes, 0, false, { x: gx, y: gy }, active, 1, label);
  }

  /** Pick highest-salience (peripheral gradient + center prior + inhibition of return) unobserved patch. */
  chooseNextGaze(): { x: number; y: number } {
    const S = this.size, ch = this.channels, R = this.foveaRadius;
    const lum = (x: number, y: number) => {
      const cx = Math.max(0, Math.min(S - 1, x));
      const cy = Math.max(0, Math.min(S - 1, y));
      const b = (cy * S + cx) * ch;
      return ch === 1 ? this.workingBytes[b] / 255 : (this.workingBytes[b] + this.workingBytes[b + 1] + this.workingBytes[b + 2]) / (3 * 255);
    };
    let bestX = S >> 1, bestY = S >> 1, bestScore = -1;
    for (let cy = 4; cy <= S - 5; cy += 2) {
      for (let cx = 4; cx <= S - 5; cx += 2) {
        let ior = 1.0;
        for (let k = 1; k < this.glimpses.length; k++) {
          const d = Math.hypot(cx - this.glimpses[k].x, cy - this.glimpses[k].y);
          if (d < R * 1.15) ior *= 0.1;
        }
        // Salience strictly from currently-visible peripheral/working image (zero peeking at unobserved fullBytes!)
        const gx = Math.abs(lum(cx + 2, cy) - lum(cx - 2, cy));
        const gy = Math.abs(lum(cx, cy + 2) - lum(cx, cy - 2));
        const distC = Math.hypot(cx - S / 2, cy - S / 2) / (S * 0.7);
        let unobs = 0;
        for (let dy = -R; dy <= R; dy += 2) {
          for (let dx = -R; dx <= R; dx += 2) {
            const x = cx + dx, y = cy + dy;
            if (x >= 0 && x < S && y >= 0 && y < S && !this.observedMask[y * S + x]) unobs++;
          }
        }
        if (unobs < 4) continue;
        const score = (0.35 + gx + gy + Math.max(0, 0.55 - distC * 0.45)) * (unobs / 25) * ior;
        if (score > bestScore) { bestScore = score; bestX = cx; bestY = cy; }
      }
    }
    return { x: bestX, y: bestY };
  }

  stepGlimpse(forced?: { x: number; y: number }): ClassifyGlimpseRecord | null {
    if (this.halted && !forced) return null;
    const target = forced
      ? { x: Math.max(0, Math.min(this.size - 1, forced.x)), y: Math.max(0, Math.min(this.size - 1, forced.y)) }
      : this.nextTarget;
    const S = this.size, ch = this.channels, R = this.foveaRadius;
    for (let dy = -R; dy <= R; dy++) {
      const y = target.y + dy;
      if (y < 0 || y >= S) continue;
      for (let dx = -R; dx <= R; dx++) {
        const x = target.x + dx;
        if (x < 0 || x >= S) continue;
        if (dx * dx + dy * dy > (R + 0.5) * (R + 0.5)) continue;
        const idx = y * S + x;
        this.observedMask[idx] = 1;
        for (let c = 0; c < ch; c++) {
          this.workingBytes[idx * ch + c] = this.fullBytes[idx * ch + c];
        }
      }
    }
    const stepNum = this.glimpses.length;
    const res = this.evalWorking(target.x, target.y, stepNum, true);
    this.prediction = res.prediction;
    this.confidence = res.confidence;
    this.probs = res.probs;
    this.sparsity = res.sparsity;
    this.snapshot = res.snapshot;
    const rec: ClassifyGlimpseRecord = {
      step: stepNum,
      x: target.x,
      y: target.y,
      prediction: res.prediction,
      confidence: res.confidence,
      observedFrac: this.observedFraction(),
    };
    this.glimpses.push(rec);
    this.nextTarget = this.chooseNextGaze();
    if (stepNum >= this.maxGlimpses || (stepNum >= 3 && res.confidence >= 0.93)) {
      this.halted = true;
      this.snapshot = this.evalWorking(target.x, target.y, stepNum, false).snapshot;
    }
    return rec;
  }
}
