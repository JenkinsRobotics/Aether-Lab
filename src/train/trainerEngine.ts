import type { LiveEdge, LiveLayerSnapshot, LiveNetworkSnapshot } from "../kit/LiveNetworkCanvas";

export type ActivationKind = "tanh" | "relu" | "sigmoid" | "trinary";
export type WeightRegime = "float32" | "bitnet-b158" | "jr-tri-band";
export type LearningRule = "adam" | "sgd" | "predictive-coding";
export type Dataset2DKind = "linear" | "xor" | "circles" | "spiral" | "moons";

export type Point2D = { x: number; y: number; label: 0 | 1 };

export type TrainConfig = {
  lr: number;
  rule: LearningRule;
  regime: WeightRegime;
  activation: ActivationKind;
  l2?: number;
};

export type EpochMetrics = {
  epoch: number;
  loss: number;
  accuracy: number;
  gradNorm: number;
  sparsity: number;
};

export type ExportedAetherNet = {
  format: "aether-lab-json-v1";
  name: string;
  sizes: number[];
  regime: WeightRegime;
  activation: ActivationKind;
  rule: LearningRule;
  epoch: number;
  accuracy: number;
  loss: number;
  layers: { weights: number[][]; bias: number[] }[];
};

/** Deterministic mulberry32 PRNG */
export function makeRng(seed: number) {
  let s = (seed + 0x6d2b79f5) | 0;
  return () => {
    s = Math.imul(s ^ (s >>> 15), 1 | s);
    s = (s + Math.imul(s ^ (s >>> 7), 61 | s)) ^ s;
    return ((s ^ (s >>> 14)) >>> 0) / 4294967296;
  };
}

function gauss(rand: () => number) {
  return Math.sqrt(-2 * Math.log(Math.max(1e-9, 1 - rand()))) * Math.cos(2 * Math.PI * rand());
}

/** Generate clean 2D classification datasets in [-1, 1]^2. */
export function generateDataset2D(kind: Dataset2DKind, count = 80, seed = 42, noise = 0.06): Point2D[] {
  const rand = makeRng(seed * 997 + kind.length * 37);
  const pts: Point2D[] = [];
  const half = Math.floor(count / 2);

  if (kind === "linear") {
    for (let i = 0; i < count; i++) {
      const label: 0 | 1 = i < half ? 1 : 0;
      const cx = label ? -0.45 : 0.45;
      const cy = label ? 0.35 : -0.35;
      const x = Math.max(-0.92, Math.min(0.92, cx + gauss(rand) * (0.24 + noise)));
      const y = Math.max(-0.92, Math.min(0.92, cy + gauss(rand) * (0.24 + noise)));
      pts.push({ x, y, label });
    }
    return pts;
  }

  if (kind === "xor") {
    for (let i = 0; i < count; i++) {
      const q = i % 4;
      const sx = q === 0 || q === 2 ? -1 : 1;
      const sy = q === 0 || q === 1 ? 1 : -1;
      const label: 0 | 1 = sx * sy < 0 ? 1 : 0;
      const x = Math.max(-0.92, Math.min(0.92, sx * (0.22 + rand() * 0.62) + gauss(rand) * noise));
      const y = Math.max(-0.92, Math.min(0.92, sy * (0.22 + rand() * 0.62) + gauss(rand) * noise));
      pts.push({ x, y, label });
    }
    return pts;
  }

  if (kind === "circles") {
    for (let i = 0; i < count; i++) {
      const label: 0 | 1 = i < half ? 1 : 0;
      const angle = rand() * Math.PI * 2;
      const r = label ? rand() * 0.42 : 0.62 + rand() * 0.28;
      const x = Math.max(-0.94, Math.min(0.94, Math.cos(angle) * r + gauss(rand) * noise));
      const y = Math.max(-0.94, Math.min(0.94, Math.sin(angle) * r + gauss(rand) * noise));
      pts.push({ x, y, label });
    }
    return pts;
  }

  if (kind === "moons") {
    for (let i = 0; i < count; i++) {
      const label: 0 | 1 = i < half ? 1 : 0;
      const t = (i % half) / Math.max(1, half - 1) * Math.PI;
      const bx = label ? Math.cos(t) * 0.56 - 0.22 : 0.22 - Math.cos(t) * 0.56;
      const by = label ? Math.sin(t) * 0.56 - 0.12 : 0.12 - Math.sin(t) * 0.56;
      const x = Math.max(-0.94, Math.min(0.94, bx + gauss(rand) * (0.07 + noise)));
      const y = Math.max(-0.94, Math.min(0.94, by + gauss(rand) * (0.07 + noise)));
      pts.push({ x, y, label });
    }
    return pts;
  }

  // Two intertwined spirals
  for (let i = 0; i < count; i++) {
    const label: 0 | 1 = i < half ? 1 : 0;
    const k = i % half;
    const r = (k / Math.max(1, half)) * 0.78 + 0.08;
    const theta = (k / Math.max(1, half)) * 2.4 * Math.PI + (label ? 0 : Math.PI);
    const x = Math.max(-0.94, Math.min(0.94, r * Math.cos(theta) + gauss(rand) * (0.04 + noise * 0.5)));
    const y = Math.max(-0.94, Math.min(0.94, r * Math.sin(theta) + gauss(rand) * (0.04 + noise * 0.5)));
    pts.push({ x, y, label });
  }
  return pts;
}

const sigmoid = (z: number) => 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));

function actForward(z: number, kind: ActivationKind): number {
  if (kind === "relu") return z > 0 ? z : 0.01 * z;
  if (kind === "sigmoid") return sigmoid(z);
  if (kind === "trinary") return z > 0.35 ? 1 : z < -0.35 ? -1 : 0;
  return Math.tanh(z);
}

function actDeriv(z: number, a: number, kind: ActivationKind): number {
  if (kind === "relu") return z > 0 ? 1 : 0.01;
  if (kind === "sigmoid") return a * (1 - a);
  if (kind === "trinary") {
    // STE surrogate derivative around dead-band ±0.35 (matches JR-Tri-Band)
    const p = sigmoid(6 * (z - 0.35));
    const n = sigmoid(6 * (-z - 0.35));
    return Math.max(0.05, 6 * (p * (1 - p) + n * (1 - n)));
  }
  return 1 - a * a;
}

/** BitNet b1.58 absmean ternary quantization for a weight matrix (flattened row-major out x in). */
function quantizeAbsmean(src: Float64Array, dst: Float64Array): number {
  let sumAbs = 0;
  for (let i = 0; i < src.length; i++) sumAbs += Math.abs(src[i]);
  const scale = sumAbs / Math.max(1, src.length);
  const thr = scale * 0.5;
  for (let i = 0; i < src.length; i++) {
    const v = src[i];
    dst[i] = v > thr ? scale : v < -thr ? -scale : 0;
  }
  return scale;
}

/** Real multi-layer neural network trainable live in the browser via Adam, SGD, or zero-backprop Predictive Coding. */
export class TrainableMLP {
  sizes: number[];
  /** Shadow float weights per layer: W[l] has length sizes[l+1] * sizes[l] */
  W: Float64Array[];
  /** Effective weights used in forward pass (identical to W in float32, ternary quantized in bitnet/trinary) */
  Weff: Float64Array[];
  b: Float64Array[];
  /** Last gradients (for Inspector visualization!) */
  lastdW: Float64Array[];
  lastdb: Float64Array[];
  /** Adam optimizer moments */
  mW: Float64Array[];
  vW: Float64Array[];
  mb: Float64Array[];
  vb: Float64Array[];
  epoch = 0;
  stepCount = 0;
  history: EpochMetrics[] = [];

  constructor(sizes: number[], seed = 1) {
    this.sizes = [...sizes];
    const rand = makeRng(seed * 1337 + sizes.reduce((a, b) => a * 31 + b, 7));
    const L = sizes.length - 1;
    this.W = [];
    this.Weff = [];
    this.b = [];
    this.lastdW = [];
    this.lastdb = [];
    this.mW = [];
    this.vW = [];
    this.mb = [];
    this.vb = [];

    for (let l = 0; l < L; l++) {
      const fanIn = sizes[l], fanOut = sizes[l + 1];
      const scale = Math.sqrt(2 / (fanIn + fanOut));
      const w = new Float64Array(fanOut * fanIn);
      for (let i = 0; i < w.length; i++) w[i] = gauss(rand) * scale;
      this.W.push(w);
      this.Weff.push(new Float64Array(w));
      const bias = new Float64Array(fanOut);
      for (let j = 0; j < fanOut; j++) bias[j] = gauss(rand) * 0.08;
      this.b.push(bias);
      this.lastdW.push(new Float64Array(w.length));
      this.lastdb.push(new Float64Array(fanOut));
      this.mW.push(new Float64Array(w.length));
      this.vW.push(new Float64Array(w.length));
      this.mb.push(new Float64Array(fanOut));
      this.vb.push(new Float64Array(fanOut));
    }
  }

  /** Sync effective weights (float32 or absmean ternary STE). */
  syncEffectiveWeights(regime: WeightRegime) {
    for (let l = 0; l < this.W.length; l++) {
      if (regime === "float32") this.Weff[l].set(this.W[l]);
      else quantizeAbsmean(this.W[l], this.Weff[l]);
    }
  }

  /** Forward pass returning pre-activations `zs` and activations `as` across all layers. */
  forward(x: ArrayLike<number>, activation: ActivationKind, regime: WeightRegime): { zs: Float64Array[]; as: Float64Array[] } {
    const L = this.W.length;
    const effAct: ActivationKind = regime === "jr-tri-band" ? "trinary" : activation;
    const as: Float64Array[] = [Float64Array.from(x)];
    const zs: Float64Array[] = [];

    for (let l = 0; l < L; l++) {
      const prev = as[l];
      const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
      const w = this.Weff[l];
      const bias = this.b[l];
      const z = new Float64Array(fanOut);
      const a = new Float64Array(fanOut);
      const isOut = l === L - 1;

      for (let j = 0; j < fanOut; j++) {
        let sum = bias[j];
        const off = j * fanIn;
        for (let i = 0; i < fanIn; i++) sum += w[off + i] * prev[i];
        z[j] = sum;
        if (!isOut) a[j] = actForward(sum, effAct);
      }

      if (isOut) {
        if (fanOut === 1) {
          a[0] = sigmoid(z[0]);
        } else {
          // Softmax over multiclass output
          let maxZ = -Infinity;
          for (let j = 0; j < fanOut; j++) if (z[j] > maxZ) maxZ = z[j];
          let sumExp = 0;
          for (let j = 0; j < fanOut; j++) { a[j] = Math.exp(Math.max(-30, z[j] - maxZ)); sumExp += a[j]; }
          for (let j = 0; j < fanOut; j++) a[j] /= sumExp || 1;
        }
      }
      zs.push(z);
      as.push(a);
    }
    return { zs, as };
  }

  /** Run one full epoch over dataset `(xs, ys)` where `ys[n]` is class index (`0..C-1` or `0|1`). */
  trainEpoch(xs: readonly (readonly number[])[], ys: readonly number[], cfg: TrainConfig): EpochMetrics {
    const N = xs.length;
    const L = this.W.length;
    const outDim = this.sizes[L];
    const effAct: ActivationKind = cfg.regime === "jr-tri-band" ? "trinary" : cfg.activation;
    const l2 = cfg.l2 ?? 1e-4;

    this.syncEffectiveWeights(cfg.regime);

    const gW = this.W.map(w => new Float64Array(w.length));
    const gb = this.b.map(b => new Float64Array(b.length));
    let lossSum = 0;
    let correct = 0;
    let totalHid = 0;
    let silentHid = 0;

    for (let n = 0; n < N; n++) {
      const { zs, as } = this.forward(xs[n], cfg.activation, cfg.regime);
      const out = as[L];
      const y = ys[n];

      // Measure hidden sparsity
      for (let l = 1; l < L; l++) {
        for (let j = 0; j < as[l].length; j++) {
          totalHid++;
          if (Math.abs(as[l][j]) < 0.15) silentHid++;
        }
      }

      // Compute loss & output delta dL/dz_L
      const deltaOut = new Float64Array(outDim);
      if (outDim === 1) {
        const p = Math.max(1e-7, Math.min(1 - 1e-7, out[0]));
        lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
        if ((p >= 0.5 ? 1 : 0) === y) correct++;
        deltaOut[0] = p - y;
      } else {
        const p = Math.max(1e-7, Math.min(1 - 1e-7, out[y] ?? 1e-7));
        lossSum += -Math.log(p);
        let best = 0;
        for (let c = 1; c < outDim; c++) if (out[c] > out[best]) best = c;
        if (best === y) correct++;
        for (let c = 0; c < outDim; c++) deltaOut[c] = out[c] - (c === y ? 1 : 0);
      }

      if (cfg.rule === "predictive-coding" && L > 1) {
        // Zero-backprop Local Predictive Coding: iterative local value-node settling (T=5)
        const vNodes = as.map(arr => new Float64Array(arr));
        const errs = as.map(arr => new Float64Array(arr.length));
        const etaV = 0.25;
        for (let iter = 0; iter < 5; iter++) {
          // Output prediction error clamped to target
          if (outDim === 1) {
            errs[L][0] = vNodes[L][0] - y;
          } else {
            for (let c = 0; c < outDim; c++) errs[L][c] = vNodes[L][c] - (c === y ? 1 : 0);
          }
          // Hidden prediction errors: e_l = v_l - f(W_{l-1} v_{l-1} + b_{l-1})
          for (let l = L - 1; l >= 1; l--) {
            const fanIn = this.sizes[l - 1], fanOut = this.sizes[l];
            const wPrev = this.Weff[l - 1], bPrev = this.b[l - 1];
            const wNext = this.Weff[l];
            const nextDim = this.sizes[l + 1];
            for (let j = 0; j < fanOut; j++) {
              let pred = bPrev[j];
              const off = j * fanIn;
              for (let i = 0; i < fanIn; i++) pred += wPrev[off + i] * vNodes[l - 1][i];
              const fa = actForward(pred, effAct);
              errs[l][j] = vNodes[l][j] - fa;
              let feedback = 0;
              for (let k = 0; k < nextDim; k++) feedback += wNext[k * fanOut + j] * errs[l + 1][k];
              vNodes[l][j] = Math.max(-2, Math.min(2, vNodes[l][j] - etaV * (errs[l][j] - feedback * actDeriv(pred, fa, effAct))));
            }
          }
        }
        // Purely local Hebbian weight updates: dW_l = errs[l+1] * vNodes[l]^T
        for (let l = 0; l < L; l++) {
          const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
          for (let j = 0; j < fanOut; j++) {
            const e = errs[l + 1][j];
            gb[l][j] += e;
            const off = j * fanIn;
            for (let i = 0; i < fanIn; i++) gW[l][off + i] += e * vNodes[l][i];
          }
        }
      } else {
        // Exact Reverse-Mode Backpropagation (with STE for BitNet / Trinary)
        let delta = deltaOut;
        for (let l = L - 1; l >= 0; l--) {
          const prev = as[l];
          const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
          for (let j = 0; j < fanOut; j++) {
            const dj = delta[j];
            gb[l][j] += dj;
            const off = j * fanIn;
            for (let i = 0; i < fanIn; i++) gW[l][off + i] += dj * prev[i];
          }
          if (l > 0) {
            const nextDelta = new Float64Array(fanIn);
            const w = this.Weff[l];
            for (let i = 0; i < fanIn; i++) {
              let sum = 0;
              for (let j = 0; j < fanOut; j++) sum += w[j * fanIn + i] * delta[j];
              nextDelta[i] = sum * actDeriv(zs[l - 1][i], prev[i], effAct);
            }
            delta = nextDelta;
          }
        }
      }
    }

    // Average gradients, clip for numerical safety, and apply Adam / SGD update
    let gradSq = 0;
    this.stepCount++;
    const t = this.stepCount;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const invN = 1 / Math.max(1, N);

    for (let l = 0; l < L; l++) {
      const w = this.W[l], dw = gW[l], mW = this.mW[l], vW = this.vW[l];
      for (let i = 0; i < w.length; i++) {
        const g = Math.max(-5, Math.min(5, dw[i] * invN + l2 * w[i]));
        this.lastdW[l][i] = g;
        gradSq += g * g;
        if (cfg.rule === "sgd") {
          mW[i] = 0.6 * mW[i] + g;
          w[i] -= cfg.lr * mW[i];
        } else {
          mW[i] = b1 * mW[i] + (1 - b1) * g;
          vW[i] = b2 * vW[i] + (1 - b2) * g * g;
          const mHat = mW[i] / (1 - Math.pow(b1, t));
          const vHat = vW[i] / (1 - Math.pow(b2, t));
          w[i] -= (cfg.lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
      const bias = this.b[l], dbi = gb[l], mb = this.mb[l], vb = this.vb[l];
      for (let j = 0; j < bias.length; j++) {
        const g = Math.max(-5, Math.min(5, dbi[j] * invN));
        this.lastdb[l][j] = g;
        gradSq += g * g;
        if (cfg.rule === "sgd") {
          mb[j] = 0.6 * mb[j] + g;
          bias[j] -= cfg.lr * mb[j];
        } else {
          mb[j] = b1 * mb[j] + (1 - b1) * g;
          vb[j] = b2 * vb[j] + (1 - b2) * g * g;
          const mHat = mb[j] / (1 - Math.pow(b1, t));
          const vHat = vb[j] / (1 - Math.pow(b2, t));
          bias[j] -= (cfg.lr * mHat) / (Math.sqrt(vHat) + eps);
        }
      }
    }

    this.syncEffectiveWeights(cfg.regime);
    this.epoch++;

    const metrics: EpochMetrics = {
      epoch: this.epoch,
      loss: lossSum * invN,
      accuracy: correct * invN,
      gradNorm: Math.sqrt(gradSq),
      sparsity: totalHid > 0 ? silentHid / totalHid : 0,
    };
    this.history.push(metrics);
    if (this.history.length > 250) this.history.shift();
    return metrics;
  }

  /** Evaluate confusion matrix & accuracy over dataset without modifying weights. */
  evaluate(xs: readonly (readonly number[])[], ys: readonly number[], activation: ActivationKind, regime: WeightRegime) {
    this.syncEffectiveWeights(regime);
    const outDim = this.sizes[this.sizes.length - 1];
    const C = outDim === 1 ? 2 : outDim;
    const cm = Array.from({ length: C }, () => Array(C).fill(0));
    let right = 0, lossSum = 0;

    for (let n = 0; n < xs.length; n++) {
      const { as } = this.forward(xs[n], activation, regime);
      const out = as[as.length - 1];
      const y = ys[n];
      let pred = 0;
      if (outDim === 1) {
        const p = Math.max(1e-7, Math.min(1 - 1e-7, out[0]));
        pred = p >= 0.5 ? 1 : 0;
        lossSum += -(y * Math.log(p) + (1 - y) * Math.log(1 - p));
      } else {
        for (let c = 1; c < outDim; c++) if (out[c] > out[pred]) pred = c;
        lossSum += -Math.log(Math.max(1e-7, out[y] ?? 1e-7));
      }
      cm[y][pred]++;
      if (pred === y) right++;
    }
    return {
      accuracy: right / Math.max(1, xs.length),
      loss: lossSum / Math.max(1, xs.length),
      confusionMatrix: cm,
    };
  }

  /** Produce a live zoomable network snapshot for `LiveNetworkCanvas` with real learned weights & activations. */
  toLiveSnapshot(
    name: string,
    input: readonly number[],
    activation: ActivationKind,
    regime: WeightRegime,
    inputLabels?: string[],
    outputLabels?: string[],
  ): LiveNetworkSnapshot {
    this.syncEffectiveWeights(regime);
    const { as } = this.forward(input, activation, regime);
    const maxDisplay = 16;
    const layers: LiveLayerSnapshot[] = this.sizes.map((width, li) => {
      const full = Array.from(as[li]);
      const display = Math.min(width, maxDisplay);
      let acts: number[];
      if (width <= maxDisplay) {
        acts = full;
      } else {
        const stride = width / display;
        acts = Array.from({ length: display }, (_, i) => {
          const a = Math.floor(i * stride), b = Math.max(a + 1, Math.floor((i + 1) * stride));
          let s = 0;
          for (let k = a; k < b; k++) s += full[k];
          return Math.max(-1, Math.min(1, s / (b - a)));
        });
      }
      const pos = full.filter(v => v > 0.2).length;
      const neg = full.filter(v => v < -0.2).length;
      const zero = full.length - pos - neg;
      const isOut = li === this.sizes.length - 1;
      const isIn = li === 0;
      const labels = isIn ? inputLabels : isOut ? outputLabels : undefined;
      return {
        id: `train-l${li}`,
        name: isIn ? "Input" : isOut ? "Output" : `Hidden ${li}`,
        kind: isIn ? "input" : isOut ? "output" : regime === "jr-tri-band" ? "column" : "dense",
        totalNeurons: width,
        activations: acts,
        labels,
        weightFormat: regime === "float32" ? "float32" : regime === "bitnet-b158" ? "1.58-bit {-1,0,+1}" : "trinary I/O",
        tritCounts: { pos, zero, neg },
      };
    });

    // Real edges where both adjacent layers are displayed directly
    const edges: LiveEdge[] = [];
    for (let l = 0; l < this.W.length; l++) {
      const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
      if (fanIn > maxDisplay || fanOut > maxDisplay) continue;
      const w = this.Weff[l];
      let maxW = 1e-6;
      for (let i = 0; i < w.length; i++) if (Math.abs(w[i]) > maxW) maxW = Math.abs(w[i]);
      for (let j = 0; j < fanOut; j++) {
        for (let i = 0; i < fanIn; i++) {
          const wij = w[j * fanIn + i];
          if (Math.abs(wij) < 1e-4) continue;
          const sig = Math.max(-1, Math.min(1, (wij / maxW) * Math.max(0.25, Math.abs(as[l][i]))));
          edges.push({ fromLayer: l, fromIdx: i, toLayer: l + 1, toIdx: j, weight: Math.sign(wij), signal: sig });
        }
      }
    }

    return { name, tick: this.epoch, layers, edges };
  }

  /** Export trained weights as a portable Aether Lab JSON file (readable by Network Viewer). */
  exportJSON(name: string, cfg: TrainConfig, accuracy: number, loss: number): ExportedAetherNet {
    this.syncEffectiveWeights(cfg.regime);
    const layers = this.W.map((_, l) => {
      const fanIn = this.sizes[l], fanOut = this.sizes[l + 1];
      const weights: number[][] = [];
      for (let j = 0; j < fanOut; j++) {
        const row: number[] = [];
        for (let i = 0; i < fanIn; i++) row.push(Number(this.Weff[l][j * fanIn + i].toFixed(5)));
        weights.push(row);
      }
      const bias = Array.from(this.b[l], v => Number(v.toFixed(5)));
      return { weights, bias };
    });
    return {
      format: "aether-lab-json-v1",
      name,
      sizes: [...this.sizes],
      regime: cfg.regime,
      activation: cfg.activation,
      rule: cfg.rule,
      epoch: this.epoch,
      accuracy,
      loss,
      layers,
    };
  }

  /** Restore a TrainableMLP directly from an exported Aether Lab JSON network (preserves weights, biases, and epoch). */
  static fromJSON(data: ExportedAetherNet): TrainableMLP {
    if (data.format !== "aether-lab-json-v1" || !Array.isArray(data.sizes) || data.sizes.length < 2) {
      throw new Error("Unsupported Aether Lab network JSON format.");
    }
    const net = new TrainableMLP(data.sizes, 1);
    for (let l = 0; l < net.W.length; l++) {
      const src = data.layers[l];
      if (!src) continue;
      const fanIn = net.sizes[l], fanOut = net.sizes[l + 1];
      for (let j = 0; j < fanOut; j++) {
        const row = src.weights[j];
        if (row) {
          for (let i = 0; i < fanIn; i++) net.W[l][j * fanIn + i] = Number(row[i] ?? 0);
        }
        net.b[l][j] = Number(src.bias[j] ?? 0);
      }
      net.Weff[l].set(net.W[l]);
    }
    net.epoch = Number(data.epoch ?? 0);
    return net;
  }
}

/** Trigger a clean browser download of an exported Aether Lab JSON network file. */
export function downloadTrainedNetwork(data: ExportedAetherNet, filename = "aether-trained-net.json") {
  const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}
