/** Fast, zero-dependency 2D Conv / Pool / Upsample / Linear runtime executing real PyTorch & BitNet b1.58 weights in-browser. */

export type ConvLayerSpec = {
  inC: number;
  outC: number;
  k: number;
  s: number;
  p: number;
  ternary: boolean;
  scale?: number;
  trits?: number[];
  w?: number[];
  b: number[];
};

export type LinearLayerSpec = {
  inF: number;
  outF: number;
  ternary: boolean;
  scale?: number;
  trits?: number[];
  w?: number[];
  b: number[];
};

/** Decode base64 bytes identically in browser (`atob`) and Node/Vitest (`Buffer`). */
export function decodeBase64Bytes(b64: string): Uint8Array {
  if (typeof atob === "function") {
    const bin = atob(b64);
    const out = new Uint8Array(bin.length);
    for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
    return out;
  }
  return Uint8Array.from(Buffer.from(b64, "base64"));
}

// Cache unpacked Float32 weight arrays per layer spec so repeated inferences are zero-allocation
const convWeightCache = new WeakMap<ConvLayerSpec, Float32Array>();
const linWeightCache = new WeakMap<LinearLayerSpec, Float32Array>();

export function getConvWeights(spec: ConvLayerSpec): Float32Array {
  let arr = convWeightCache.get(spec);
  if (arr) return arr;
  if (spec.ternary && spec.trits) {
    const sc = spec.scale ?? 1;
    arr = new Float32Array(spec.trits.length);
    for (let i = 0; i < spec.trits.length; i++) arr[i] = spec.trits[i] * sc;
  } else {
    arr = Float32Array.from(spec.w ?? []);
  }
  convWeightCache.set(spec, arr);
  return arr;
}

export function getLinearWeights(spec: LinearLayerSpec): Float32Array {
  let arr = linWeightCache.get(spec);
  if (arr) return arr;
  if (spec.ternary && spec.trits) {
    const sc = spec.scale ?? 1;
    arr = new Float32Array(spec.trits.length);
    for (let i = 0; i < spec.trits.length; i++) arr[i] = spec.trits[i] * sc;
  } else {
    arr = Float32Array.from(spec.w ?? []);
  }
  linWeightCache.set(spec, arr);
  return arr;
}

/** 2D Convolution on CHW Float32 tensor (`[inC, H, W] -> [outC, outH, outW]`). */
export function conv2d(
  input: Float32Array,
  H: number,
  W: number,
  spec: ConvLayerSpec,
  relu = true,
): { out: Float32Array; outH: number; outW: number } {
  const { inC, outC, k, s, p, b } = spec;
  const weights = getConvWeights(spec);
  const outH = Math.floor((H + 2 * p - k) / s) + 1;
  const outW = Math.floor((W + 2 * p - k) / s) + 1;
  const out = new Float32Array(outC * outH * outW);
  const inHW = H * W;
  const outHW = outH * outW;
  const kk = k * k;

  if (k === 1 && s === 1 && p === 0) {
    // Fast 1x1 pointwise conv path
    for (let oc = 0; oc < outC; oc++) {
      const bias = b[oc];
      const oBase = oc * outHW;
      const wBase = oc * inC;
      for (let idx = 0; idx < outHW; idx++) {
        let sum = bias;
        for (let ic = 0; ic < inC; ic++) {
          sum += weights[wBase + ic] * input[ic * inHW + idx];
        }
        out[oBase + idx] = relu && sum < 0 ? 0 : sum;
      }
    }
    return { out, outH, outW };
  }

  for (let oc = 0; oc < outC; oc++) {
    const bias = b[oc];
    const oBase = oc * outHW;
    const wOcBase = oc * inC * kk;
    for (let oy = 0; oy < outH; oy++) {
      const iy0 = oy * s - p;
      const oRow = oBase + oy * outW;
      for (let ox = 0; ox < outW; ox++) {
        const ix0 = ox * s - p;
        let sum = bias;
        for (let ic = 0; ic < inC; ic++) {
          const iBase = ic * inHW;
          const wBase = wOcBase + ic * kk;
          for (let ky = 0; ky < k; ky++) {
            const iy = iy0 + ky;
            if (iy < 0 || iy >= H) continue;
            const iRow = iBase + iy * W;
            const wRow = wBase + ky * k;
            for (let kx = 0; kx < k; kx++) {
              const ix = ix0 + kx;
              if (ix < 0 || ix >= W) continue;
              const wv = weights[wRow + kx];
              if (wv !== 0) sum += wv * input[iRow + ix];
            }
          }
        }
        out[oRow + ox] = relu && sum < 0 ? 0 : sum;
      }
    }
  }
  return { out, outH, outW };
}

export function maxPool2d(input: Float32Array, C: number, H: number, W: number, pool = 2): { out: Float32Array; outH: number; outW: number } {
  const outH = Math.floor(H / pool);
  const outW = Math.floor(W / pool);
  const out = new Float32Array(C * outH * outW);
  const inHW = H * W;
  const outHW = outH * outW;
  for (let c = 0; c < C; c++) {
    const iBase = c * inHW;
    const oBase = c * outHW;
    for (let oy = 0; oy < outH; oy++) {
      for (let ox = 0; ox < outW; ox++) {
        let best = -Infinity;
        for (let py = 0; py < pool; py++) {
          const row = iBase + (oy * pool + py) * W + ox * pool;
          for (let px = 0; px < pool; px++) {
            const v = input[row + px];
            if (v > best) best = v;
          }
        }
        out[oBase + oy * outW + ox] = best;
      }
    }
  }
  return { out, outH, outW };
}

export function avgPool2d(input: Float32Array, C: number, H: number, W: number, pool = 2): { out: Float32Array; outH: number; outW: number } {
  const outH = Math.floor(H / pool);
  const outW = Math.floor(W / pool);
  const out = new Float32Array(C * outH * outW);
  const inHW = H * W;
  const outHW = outH * outW;
  const inv = 1 / (pool * pool);
  for (let c = 0; c < C; c++) {
    const iBase = c * inHW;
    const oBase = c * outHW;
    for (let oy = 0; oy < outH; oy++) {
      for (let ox = 0; ox < outW; ox++) {
        let sum = 0;
        for (let py = 0; py < pool; py++) {
          const row = iBase + (oy * pool + py) * W + ox * pool;
          for (let px = 0; px < pool; px++) sum += input[row + px];
        }
        out[oBase + oy * outW + ox] = sum * inv;
      }
    }
  }
  return { out, outH, outW };
}

export function nearestUpsample2x(input: Float32Array, C: number, H: number, W: number): { out: Float32Array; outH: number; outW: number } {
  const outH = H * 2;
  const outW = W * 2;
  const out = new Float32Array(C * outH * outW);
  const inHW = H * W;
  const outHW = outH * outW;
  for (let c = 0; c < C; c++) {
    const iBase = c * inHW;
    const oBase = c * outHW;
    for (let y = 0; y < outH; y++) {
      const sy = y >> 1;
      const iRow = iBase + sy * W;
      const oRow = oBase + y * outW;
      for (let x = 0; x < outW; x++) {
        out[oRow + x] = input[iRow + (x >> 1)];
      }
    }
  }
  return { out, outH, outW };
}

export function concatChannels(a: Float32Array, cA: number, b: Float32Array, cB: number, H: number, W: number): Float32Array {
  const out = new Float32Array((cA + cB) * H * W);
  out.set(a, 0);
  out.set(b, cA * H * W);
  return out;
}

export function linearLayer(input: Float32Array, spec: LinearLayerSpec, relu = false): Float32Array {
  const { inF, outF, b } = spec;
  const w = getLinearWeights(spec);
  const out = new Float32Array(outF);
  for (let o = 0; o < outF; o++) {
    let sum = b[o];
    const off = o * inF;
    for (let i = 0; i < inF; i++) {
      const wv = w[off + i];
      if (wv !== 0) sum += wv * input[i];
    }
    out[o] = relu && sum < 0 ? 0 : sum;
  }
  return out;
}

export function softmaxArray(logits: ArrayLike<number>): number[] {
  let mx = -Infinity;
  for (let i = 0; i < logits.length; i++) if (logits[i] > mx) mx = logits[i];
  const ex = new Array<number>(logits.length);
  let sum = 0;
  for (let i = 0; i < logits.length; i++) {
    const v = Math.exp(Math.max(-30, logits[i] - mx));
    ex[i] = v;
    sum += v;
  }
  const inv = 1 / (sum || 1);
  for (let i = 0; i < ex.length; i++) ex[i] *= inv;
  return ex;
}
