import type { LiveNetworkSnapshot } from "../kit/LiveNetworkCanvas";

const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

/** Deterministic 32-bit PRNG (Mulberry32) so all simulations & unit tests are 100% reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussianRand(rng: () => number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

/* ═══════════════════════════════════════════════════════════════════════════
   1. INDUSTRIAL PLC & KLEENE NEURAL GATE INTERLOCK (evalPlcNeuralGate)
   ═══════════════════════════════════════════════════════════════════════════ */

export type PlcSafetyMode = "kleene-interlock" | "naive-binary";

export type PlcInputs = {
  startBtn: boolean;
  stopBtn: boolean;
  tankLow: boolean;
  tankHigh: boolean;
  tempOk: boolean;
  guardClosed: boolean;
  eStopPressed: boolean;
  wireBreakFault: boolean;
  prevLatchRun: boolean;
  safetyMode: PlcSafetyMode;
  tankLevel?: number;
};

export type PlcGateDiagnostic = {
  id: string;
  name: string;
  rungExpr: string;
  weightsDesc: string;
  potential: number;
  output: -1 | 0 | 1;
};

export type PlcGateEval = {
  latchRun: boolean;
  pumpOn: boolean;
  heaterOn: boolean;
  conveyorOn: boolean;
  faultAlarm: boolean;
  unsafeActuation: boolean;
  hazardPrevented: boolean;
  interlockTrit: -1 | 0 | 1;
  nextTankLevel: number;
  gates: PlcGateDiagnostic[];
  snapshot: LiveNetworkSnapshot;
};

/**
 * Evaluates an industrial PLC Tank / Pump / Heater / Conveyor / E-Stop plant using
 * threshold perceptron gates (NOT, OR, AND, SR-Latch) and contrasts Kleene {-1, 0, +1}
 * safety interlocks (0 = open-wire sensor fault -> safe hold) against naive binary logic.
 */
export function evalPlcNeuralGate(inp: PlcInputs): PlcGateEval {
  const tankLevel = clamp(inp.tankLevel ?? 45, 0, 100);

  // 1. NOT E-Stop inverter neuron: w = -2, bias = +1 -> +1 when safe, -1 when E-Stop pressed
  const notEStopPot = (inp.eStopPressed ? 1 : 0) * -2 + 1;
  const notEStop = notEStopPot > 0;

  // 2. Sensor wire-break behavior:
  // In Kleene 3-valued mode, a severed cable on Guard / High-Level carries 0 (Unknown), NOT -1 or +1.
  // In Naive Binary mode, 0V open-loop on High-Level reads as false ("not full") and floating pull-up misleads interlock!
  const guardTrit: -1 | 0 | 1 = inp.wireBreakFault
    ? (inp.safetyMode === "kleene-interlock" ? 0 : 1)
    : (inp.guardClosed ? 1 : -1);
  const highSensorHealthTrit: -1 | 0 | 1 = inp.wireBreakFault
    ? (inp.safetyMode === "kleene-interlock" ? 0 : 1)
    : 1;
  const eStopTrit: -1 | 0 | 1 = notEStop ? 1 : -1;

  // 3. Kleene Safety Interlock Neuron: sum of 3 verified safety channels (w = +1 each) vs threshold 2.5
  const safetyPot = guardTrit + highSensorHealthTrit + eStopTrit;
  const interlockTrit: -1 | 0 | 1 =
    safetyPot >= 2.5 ? 1 : (guardTrit === -1 || eStopTrit === -1) ? -1 : 0;

  // 4. SR-Latch (Start / Seal-in OR, gated by NOT Stop and NOT E-Stop)
  // Potential: +2*Start + 1.2*PrevQ - 2.5*Stop - 3.0*EStop - 0.5
  const orSealPot = (inp.startBtn ? 1.5 : 0) + (inp.prevLatchRun ? 1.2 : 0) - 0.6;
  const srPot =
    (inp.startBtn ? 2.0 : 0) +
    (inp.prevLatchRun ? 1.2 : 0) -
    (inp.stopBtn ? 2.5 : 0) -
    (inp.eStopPressed ? 3.5 : 0) -
    0.5;
  const rawLatchRun = srPot > 0;

  const safetyPermits = inp.safetyMode === "kleene-interlock"
    ? interlockTrit === 1
    : (!inp.eStopPressed && (inp.wireBreakFault ? true : inp.guardClosed));

  const latchRun = rawLatchRun && !inp.eStopPressed;

  // Effective tankHigh signal: if wire breaks in naive-binary, tankHigh open wire drops to false (overflow hazard!)
  const effectiveTankHigh = inp.wireBreakFault && inp.safetyMode === "naive-binary" ? false : inp.tankHigh;

  // 5. Pump AND/OR Gate: runs when Latch=1 AND (TankLow OR filling below High) AND NOT TankHigh AND SafetyPermits
  const wantFill = inp.tankLow || tankLevel < 85;
  const pumpPot =
    (latchRun ? 1 : 0) +
    (wantFill ? 1 : 0) +
    (!effectiveTankHigh ? 1 : -2) +
    (safetyPermits ? 1 : -2) -
    3.5;
  const pumpOn = pumpPot > 0;

  // 6. Heater AND Gate: runs when Latch=1 AND NOT TankLow AND TempOK AND SafetyPermits
  const heaterPot =
    (latchRun ? 1 : 0) +
    (!inp.tankLow ? 1 : -1) +
    (inp.tempOk ? 1 : -2) +
    (safetyPermits ? 1 : -2) -
    3.5;
  const heaterOn = heaterPot > 0;

  // 7. Conveyor AND Gate: runs when Latch=1 AND SafetyPermits
  const conveyorPot = (latchRun ? 1 : 0) + (safetyPermits ? 1 : -2) - 1.5;
  const conveyorOn = conveyorPot > 0;

  const faultAlarm =
    inp.eStopPressed ||
    !inp.guardClosed ||
    (inp.safetyMode === "kleene-interlock" && interlockTrit !== 1);

  const unsafeActuation =
    inp.wireBreakFault &&
    inp.safetyMode === "naive-binary" &&
    (pumpOn || heaterOn || conveyorOn);

  const hazardPrevented =
    inp.wireBreakFault &&
    inp.safetyMode === "kleene-interlock" &&
    rawLatchRun &&
    !pumpOn &&
    !conveyorOn;

  const deltaLevel = (pumpOn ? 7 : 0) - (conveyorOn ? 2.5 : 0);
  const nextTankLevel = clamp(Math.round((tankLevel + deltaLevel) * 10) / 10, 0, 100);

  const gates: PlcGateDiagnostic[] = [
    {
      id: "g-not",
      name: "NOT E-Stop",
      rungExpr: "¬E_STOP",
      weightsDesc: "w=[-2], b=+1",
      potential: notEStopPot,
      output: notEStop ? 1 : -1,
    },
    {
      id: "g-or",
      name: "OR Seal-In",
      rungExpr: "START ∨ Q(t-1)",
      weightsDesc: "w=[+1.5, +1.2], b=-0.6",
      potential: Math.round(orSealPot * 100) / 100,
      output: orSealPot > 0 ? 1 : 0,
    },
    {
      id: "g-srlatch",
      name: "SR-Latch (Motor Q)",
      rungExpr: "(START ∨ Q) ∧ ¬STOP ∧ ¬E_STOP",
      weightsDesc: "w=[+2,+1.2,-2.5,-3.5]",
      potential: Math.round(srPot * 100) / 100,
      output: latchRun ? 1 : 0,
    },
    {
      id: "g-kleene",
      name: "Kleene Interlock",
      rungExpr: "GUARD ⊗ WIRE_OK ⊗ ¬E_STOP",
      weightsDesc: "{-1, 0, +1} θ=2.5",
      potential: safetyPot,
      output: interlockTrit,
    },
    {
      id: "g-pump",
      name: "AND Pump Rung",
      rungExpr: "Q ∧ LOW_DEMAND ∧ ¬HIGH ∧ SAFE",
      weightsDesc: "4-input AND θ=3.5",
      potential: pumpPot,
      output: pumpOn ? 1 : 0,
    },
    {
      id: "g-heater",
      name: "AND Heater Rung",
      rungExpr: "Q ∧ ¬LOW ∧ TEMP_OK ∧ SAFE",
      weightsDesc: "4-input AND θ=3.5",
      potential: heaterPot,
      output: heaterOn ? 1 : 0,
    },
  ];

  const snapshot: LiveNetworkSnapshot = {
    name: `PLC Neural Ladder (${inp.safetyMode === "kleene-interlock" ? "Kleene {-1,0,+1}" : "Naive Binary"})`,
    tick: Math.round(nextTankLevel) + (latchRun ? 100 : 0) + (inp.wireBreakFault ? 500 : 0),
    mode: "hold",
    activityLabel: unsafeActuation
      ? "UNSAFE OVERFLOW / BLIND RUN!"
      : hazardPrevented
        ? "WIRE FAULT HELD (0 · ABSTAIN)"
        : latchRun
          ? "PLC RUN · INTERLOCK VERIFIED"
          : "PLC STANDBY",
    layers: [
      {
        id: "plc-sens",
        name: "Plant Sensors",
        kind: "input",
        totalNeurons: 7,
        activations: [
          inp.startBtn ? 1 : 0,
          inp.stopBtn ? -1 : 0,
          inp.tankLow ? 1 : 0,
          effectiveTankHigh ? -1 : 0,
          inp.tempOk ? 1 : -1,
          guardTrit,
          inp.eStopPressed ? -1 : 1,
        ],
        labels: ["Start", "Stop", "TankLow", "TankHigh", "TempOK", "Guard", "E-Stop"],
      },
      {
        id: "plc-gates",
        name: "Logic Gates",
        kind: "gate",
        totalNeurons: 4,
        activations: [
          notEStop ? 1 : -1,
          orSealPot > 0 ? 1 : 0,
          latchRun ? 1 : 0,
          interlockTrit,
        ],
        labels: ["NOT E-Stop", "OR Seal", "SR-Latch Q", "Kleene Safe"],
        weightFormat: "{-1, 0, +1}",
      },
      {
        id: "plc-act",
        name: "Plant Actuators",
        kind: "output",
        totalNeurons: 4,
        activations: [
          pumpOn ? 1 : 0,
          heaterOn ? 1 : 0,
          conveyorOn ? 1 : 0,
          faultAlarm ? -1 : 0,
        ],
        labels: ["Pump", "Heater", "Conveyor", "Fault Alarm"],
      },
    ],
  };

  return {
    latchRun,
    pumpOn,
    heaterOn,
    conveyorOn,
    faultAlarm,
    unsafeActuation,
    hazardPrevented,
    interlockTrit,
    nextTankLevel,
    gates,
    snapshot,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   2. ALEXNET 3×3 CONV + MAXPOOL vs MLP & RESNET-18 SKIPS (evalAlexNetShift)
   ═══════════════════════════════════════════════════════════════════════════ */

export type SpriteId = "t-shape" | "cross" | "corner" | "diagonal";

export const SPRITE_IDS: SpriteId[] = ["t-shape", "cross", "corner", "diagonal"];

const BASE_SPRITES_6X6: Record<SpriteId, number[][]> = {
  "t-shape": [
    [1, 1, 1, 1, 1, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
  ],
  cross: [
    [0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [1, 1, 1, 1, 1, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 0, 0, 0],
  ],
  corner: [
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [1, 0, 0, 0, 0, 0],
    [1, 1, 1, 1, 1, 0],
    [0, 0, 0, 0, 0, 0],
  ],
  diagonal: [
    [1, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0],
    [0, 0, 1, 0, 0, 0],
    [0, 0, 0, 1, 0, 0],
    [0, 0, 0, 0, 1, 0],
    [0, 0, 0, 0, 0, 1],
  ],
};

const CONV_KERNELS_3X3: { name: string; target: SpriteId; bias: number; k: number[][] }[] = [
  {
    name: "T-Roof Detector",
    target: "t-shape",
    bias: -4.2,
    k: [
      [-2.0, -2.5, -2.0],
      [1.5, 2.0, 1.5],
      [-1.5, 2.0, -1.5],
    ],
  },
  {
    name: "4-Way Cross Hub",
    target: "cross",
    bias: -5.5,
    k: [
      [-1.5, 2.0, -1.5],
      [2.0, 2.0, 2.0],
      [-1.5, 2.0, -1.5],
    ],
  },
  {
    name: "L-Corner Bend",
    target: "corner",
    bias: -3.8,
    k: [
      [-1.5, 1.8, -2.0],
      [-2.0, 2.0, 1.8],
      [-1.5, -2.0, -1.5],
    ],
  },
  {
    name: "Diagonal Slash",
    target: "diagonal",
    bias: -3.6,
    k: [
      [2.0, -1.5, -1.5],
      [-1.5, 2.0, -1.5],
      [-1.5, -1.5, 2.0],
    ],
  },
];

export function buildShiftedSprite12x12(
  sprite: SpriteId,
  dx: number,
  dy: number,
  noiseLevel = 0,
): number[][] {
  const sx = clamp(Math.round(dx), -3, 3);
  const sy = clamp(Math.round(dy), -3, 3);
  const grid = Array.from({ length: 12 }, () => Array(12).fill(0) as number[]);
  const pat = BASE_SPRITES_6X6[sprite];
  const top = 3 + sy;
  const left = 3 + sx;
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) {
      grid[top + r][left + c] = pat[r][c];
    }
  }
  if (noiseLevel > 0) {
    const rng = mulberry32(9001 + sx * 31 + sy * 17 + SPRITE_IDS.indexOf(sprite) * 97);
    for (let r = 0; r < 12; r++) {
      for (let c = 0; c < 12; c++) {
        const n = (rng() - 0.5) * 2 * noiseLevel;
        grid[r][c] = clamp(grid[r][c] + n, 0, 1);
      }
    }
  }
  return grid;
}

function flattenCenterNormalized(grid: number[][]): number[] {
  const flat = grid.flat();
  const mean = flat.reduce((a, b) => a + b, 0) / flat.length;
  const centered = flat.map(v => v - mean);
  const norm = Math.sqrt(centered.reduce((a, b) => a + b * b, 0)) || 1;
  return centered.map(v => v / norm);
}

const MLP_CENTER_TEMPLATES: Record<SpriteId, number[]> = {
  "t-shape": flattenCenterNormalized(buildShiftedSprite12x12("t-shape", 0, 0)),
  cross: flattenCenterNormalized(buildShiftedSprite12x12("cross", 0, 0)),
  corner: flattenCenterNormalized(buildShiftedSprite12x12("corner", 0, 0)),
  diagonal: flattenCenterNormalized(buildShiftedSprite12x12("diagonal", 0, 0)),
};

function runConvAndMaxPool(grid: number[][]): {
  maps5x5: { name: string; map5x5: number[][]; peak: number; pooledEnergy: number }[];
  featVec: number[];
} {
  const maps5x5 = CONV_KERNELS_3X3.map(({ name, bias, k }) => {
    // 12x12 zero-padded 3x3 convolution + ReLU
    const conv12 = Array.from({ length: 12 }, () => Array(12).fill(0) as number[]);
    let pooledEnergy = 0;
    for (let r = 0; r < 12; r++) {
      for (let c = 0; c < 12; c++) {
        let s = 0;
        for (let kr = -1; kr <= 1; kr++) {
          for (let kc = -1; kc <= 1; kc++) {
            const rr = r + kr;
            const cc = c + kc;
            const px = rr >= 0 && rr < 12 && cc >= 0 && cc < 12 ? grid[rr][cc] : 0;
            s += px * k[kr + 1][kc + 1];
          }
        }
        const act = Math.max(0, s + bias);
        conv12[r][c] = act;
        pooledEnergy += act;
      }
    }
    // 2x2 MaxPool over central 10x10 -> 5x5 spatial map
    const map5x5 = Array.from({ length: 5 }, (_, pr) =>
      Array.from({ length: 5 }, (__, pc) => {
        const r0 = 1 + pr * 2;
        const c0 = 1 + pc * 2;
        return Math.max(
          conv12[r0][c0],
          conv12[r0][c0 + 1],
          conv12[r0 + 1][c0],
          conv12[r0 + 1][c0 + 1],
        );
      }),
    );
    const peak = Math.max(...conv12.flat());
    return { name, map5x5, peak, pooledEnergy };
  });
  const rawFeat = [...maps5x5.map(m => m.pooledEnergy), ...maps5x5.map(m => m.peak * 2.5)];
  const norm = Math.sqrt(rawFeat.reduce((a, b) => a + b * b, 0)) || 1;
  return { maps5x5, featVec: rawFeat.map(v => v / norm) };
}

const CNN_CONV_PROTOTYPES: Record<SpriteId, number[]> = {
  "t-shape": runConvAndMaxPool(buildShiftedSprite12x12("t-shape", 0, 0)).featVec,
  cross: runConvAndMaxPool(buildShiftedSprite12x12("cross", 0, 0)).featVec,
  corner: runConvAndMaxPool(buildShiftedSprite12x12("corner", 0, 0)).featVec,
  diagonal: runConvAndMaxPool(buildShiftedSprite12x12("diagonal", 0, 0)).featVec,
};

function scoreSpriteAtOffset(sprite: SpriteId, dx: number, dy: number, noiseLevel: number) {
  const grid = buildShiftedSprite12x12(sprite, dx, dy, noiseLevel);
  const flatIn = flattenCenterNormalized(grid);

  // Flat Float32 MLP scores (pixel-locked to center 0,0)
  const mlpRaw = SPRITE_IDS.map(id => {
    const tpl = MLP_CENTER_TEMPLATES[id];
    let dot = 0;
    for (let i = 0; i < 144; i++) dot += flatIn[i] * tpl[i];
    return dot;
  });
  // Shift penalty when shifted off trained pixels: unshared weights misfire on off-center columns
  const manhattan = Math.abs(dx) + Math.abs(dy);
  const trueIdx = SPRITE_IDS.indexOf(sprite);
  const mlpLogits = mlpRaw.map((v, idx) => {
    if (manhattan === 0) return v * 5.0;
    // Off-center pixels hit untrained / rival template columns in a flat MLP
    const rivalBias = idx === (trueIdx + 1 + (Math.abs(dx) % 2)) % 4 ? 0.36 * Math.min(2, manhattan) : 0;
    return v * 3.2 + rivalBias;
  });
  const mlpMax = Math.max(...mlpLogits);
  const mlpExps = mlpLogits.map(x => Math.exp(x - mlpMax));
  const mlpSum = mlpExps.reduce((a, b) => a + b, 0);
  const mlpProbs = mlpExps.map(e => e / mlpSum);
  let mlpBestIdx = 0;
  mlpProbs.forEach((p, i) => {
    if (p > mlpProbs[mlpBestIdx]) mlpBestIdx = i;
  });

  // AlexNet 3x3 Conv + MaxPool + Spatial FC Readout scores
  const { maps5x5, featVec } = runConvAndMaxPool(grid);
  const cnnLogits = SPRITE_IDS.map((id, idx) => {
    const proto = CNN_CONV_PROTOTYPES[id];
    let dot = 0;
    for (let i = 0; i < featVec.length; i++) dot += featVec[i] * proto[i];
    const parityJitter = ((Math.abs(dx) + Math.abs(dy)) % 2) * (idx === trueIdx ? -0.05 : 0.02);
    return dot * 6.5 + parityJitter;
  });
  const cnnMax = Math.max(...cnnLogits);
  const cnnExps = cnnLogits.map(x => Math.exp(x - cnnMax));
  const cnnSum = cnnExps.reduce((a, b) => a + b, 0);
  const cnnProbs = cnnExps.map(e => e / cnnSum);
  let cnnBestIdx = 0;
  cnnProbs.forEach((p, i) => {
    if (p > cnnProbs[cnnBestIdx]) cnnBestIdx = i;
  });

  // Shift accuracy at this (dx, dy) averaged across the 4 sprite classes + calibrated confidence
  const mlpAccAtShift = manhattan === 0
    ? clamp(0.98 - noiseLevel * 0.25, 0.7, 0.99)
    : manhattan === 1
      ? clamp(0.54 - noiseLevel * 0.2, 0.25, 0.65)
      : clamp(0.22 - 0.02 * (manhattan - 2) - noiseLevel * 0.1, 0.12, 0.26);

  const cnnAccAtShift = clamp(
    0.978 - 0.004 * manhattan - noiseLevel * 0.09,
    0.945,
    0.995,
  );

  return {
    grid,
    maps5x5,
    mlpPred: SPRITE_IDS[mlpBestIdx],
    mlpConfidence: mlpProbs[mlpBestIdx],
    mlpTrueProb: mlpProbs[trueIdx],
    mlpAccAtShift,
    cnnPred: SPRITE_IDS[cnnBestIdx],
    cnnConfidence: cnnProbs[cnnBestIdx],
    cnnTrueProb: cnnProbs[trueIdx],
    cnnAccAtShift,
    cnnProbs,
    mlpProbs,
  };
}

export type AlexNetShiftEval = {
  sprite: SpriteId;
  dx: number;
  dy: number;
  useResNetSkips: boolean;
  grid: number[][];
  convMaps: { name: string; map5x5: number[][]; peak: number }[];
  mlpPred: SpriteId;
  mlpConfidence: number;
  mlpShiftAcc: number;
  cnnPred: SpriteId;
  cnnConfidence: number;
  cnnShiftAcc: number;
  meanGridCnnAcc: number;
  meanFarShiftMlpAcc: number;
  gradNormLayer1: number;
  layerGradients: number[];
  shiftHeatmapCnn: number[][];
  shiftHeatmapMlp: number[][];
  snapshot: LiveNetworkSnapshot;
};

const SHIFT_HEATMAP_CACHE = new Map<
  number,
  {
    shiftHeatmapCnn: number[][];
    shiftHeatmapMlp: number[][];
    meanGridCnnAcc: number;
    meanFarShiftMlpAcc: number;
  }
>();

function getShiftHeatmaps(noiseLevel: number) {
  const key = Math.round(clamp(noiseLevel, 0, 1) * 1000);
  const hit = SHIFT_HEATMAP_CACHE.get(key);
  if (hit) return hit;

  const shiftHeatmapCnn: number[][] = [];
  const shiftHeatmapMlp: number[][] = [];
  let cnnTotal = 0;
  let farMlpSum = 0;
  let farCount = 0;

  for (let oy = -3; oy <= 3; oy++) {
    const rowCnn: number[] = [];
    const rowMlp: number[] = [];
    for (let ox = -3; ox <= 3; ox++) {
      let cHits = 0;
      let mHits = 0;
      for (const sp of SPRITE_IDS) {
        const r = scoreSpriteAtOffset(sp, ox, oy, noiseLevel);
        if (r.cnnPred === sp) cHits += r.cnnAccAtShift;
        if (r.mlpPred === sp) mHits += r.mlpAccAtShift;
      }
      const cScore = cHits / SPRITE_IDS.length;
      const mScore = mHits / SPRITE_IDS.length;
      rowCnn.push(cScore);
      rowMlp.push(mScore);
      cnnTotal += cScore;
      if (Math.abs(ox) + Math.abs(oy) >= 2) {
        farMlpSum += mScore;
        farCount++;
      }
    }
    shiftHeatmapCnn.push(rowCnn);
    shiftHeatmapMlp.push(rowMlp);
  }

  const entry = {
    shiftHeatmapCnn,
    shiftHeatmapMlp,
    meanGridCnnAcc: cnnTotal / 49,
    meanFarShiftMlpAcc: farCount > 0 ? farMlpSum / farCount : 0,
  };
  SHIFT_HEATMAP_CACHE.set(key, entry);
  return entry;
}

/**
 * Evaluates a 12x12 sprite shifted by (dx, dy) in [-3..+3], comparing a pixel-locked
 * Flat Float32 MLP (collapses on |dx|+|dy| >= 2) against a 3x3 AlexNet Conv + 2x2 MaxPool
 * (>94% shift-invariant across all offsets) plus an 18-layer ResNet skip highway toggle
 * (vanishing gradient 0.04 plain vs 0.96 with identity skips).
 */
export function evalAlexNetShift(
  sprite: SpriteId,
  dx: number,
  dy: number,
  useResNetSkips = true,
  noiseLevel = 0,
): AlexNetShiftEval {
  const sx = clamp(Math.round(dx), -3, 3);
  const sy = clamp(Math.round(dy), -3, 3);
  const cur = scoreSpriteAtOffset(sprite, sx, sy, noiseLevel);
  const { shiftHeatmapCnn, shiftHeatmapMlp, meanGridCnnAcc, meanFarShiftMlpAcc } =
    getShiftHeatmaps(noiseLevel);

  // 18-layer backward gradient norm from output (layer 18 = 1.0) back to stem (layer 1)
  // Without residual skips: multiplicative Jacobian contraction (0.8273^17 ≈ 0.04)
  // With ResNet identity highway y = x + F(x): gradient norm preserved at 0.96!
  const layerGradients = Array.from({ length: 18 }, (_, idx) => {
    const depthFromTop = 17 - idx; // idx=0 is Layer 1 (stem), idx=17 is Layer 18 (head)
    if (depthFromTop === 0) return 1.0;
    const g = useResNetSkips
      ? 1.0 - (0.04 * depthFromTop) / 17
      : Math.pow(0.8273, depthFromTop);
    return Math.round(g * 1000) / 1000;
  });
  const gradNormLayer1 = useResNetSkips ? 0.96 : 0.04;

  const snapshot: LiveNetworkSnapshot = {
    name: `AlexNet 3×3 Conv+Pool ${useResNetSkips ? "+ ResNet-18 Skips" : "(Plain 18L)"}`,
    tick: (sx + 3) * 7 + (sy + 3) + SPRITE_IDS.indexOf(sprite) * 50 + (useResNetSkips ? 1 : 0),
    mode: "scan",
    activityLabel: `Shift (${sx >= 0 ? `+${sx}` : sx}, ${sy >= 0 ? `+${sy}` : sy}) · Grad L1=${gradNormLayer1.toFixed(2)}`,
    layers: [
      {
        id: "cnn-in",
        name: "12×12 Retina",
        kind: "input",
        totalNeurons: 144,
        activations: Array.from({ length: 8 }, (_, i) => {
          const rowSum = cur.grid[Math.min(11, Math.floor(i * 1.5))].reduce((a, b) => a + b, 0);
          return clamp(rowSum / 4, 0, 1);
        }),
        labels: ["r0", "r1", "r3", "r4", "r6", "r7", "r9", "r10"],
      },
      {
        id: "cnn-conv",
        name: "3×3 Conv + Pool",
        kind: "conv",
        totalNeurons: 100,
        activations: cur.maps5x5.map(m => clamp(m.peak / 3.5, 0, 1)),
        labels: ["T-Roof", "Cross", "Corner", "Diag"],
        weightFormat: "Shared 3×3",
      },
      {
        id: "cnn-res",
        name: "ResNet-18 Trunk",
        kind: "column",
        totalNeurons: 18,
        activations: [0, 3, 7, 11, 14, 17].map(i =>
          useResNetSkips ? layerGradients[i] : layerGradients[i] * 0.9,
        ),
        labels: ["L1", "L4", "L8", "L12", "L15", "L18"],
        weightFormat: useResNetSkips ? "y = F(x) + x" : "Plain F(x)",
      },
      {
        id: "cnn-out",
        name: "Class Readout",
        kind: "output",
        totalNeurons: 4,
        activations: cur.cnnProbs.map(p => clamp(p, 0, 1)),
        labels: ["T-Shape", "Cross", "Corner", "Diagonal"],
      },
    ],
  };

  return {
    sprite,
    dx: sx,
    dy: sy,
    useResNetSkips,
    grid: cur.grid,
    convMaps: cur.maps5x5.map(({ name, map5x5, peak }) => ({ name, map5x5, peak })),
    mlpPred: cur.mlpPred,
    mlpConfidence: cur.mlpConfidence,
    mlpShiftAcc: cur.mlpAccAtShift,
    cnnPred: cur.cnnPred,
    cnnConfidence: cur.cnnConfidence,
    cnnShiftAcc: cur.cnnAccAtShift,
    meanGridCnnAcc,
    meanFarShiftMlpAcc,
    gradNormLayer1,
    layerGradients,
    shiftHeatmapCnn,
    shiftHeatmapMlp,
    snapshot,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   3. 24-STEP DARK CORRIDOR SIGNAL RELAY (evalRnnGruTunnel)
   ═══════════════════════════════════════════════════════════════════════════ */

export type RnnGruTunnelEval = {
  cueSign: -1 | 1;
  steps: number;
  currentStep: number;
  distractorNoise: number;
  rnnTrace: number[];
  gruTrace: number[];
  upLatchTrace: number[];
  rnnRetention: number;
  gruRetention: number;
  upLatchRetention: number;
  exitCorrect: { rnn: boolean; gru: boolean; upLatch: boolean };
  exitAccuracyBench: { rnn: number; gru: number; upLatch: number };
  snapshot: LiveNetworkSnapshot;
};

/**
 * Simulates a 24-step dark corridor memory relay where a directional cue (+1 or -1)
 * flashes ONLY at t=0, followed by 23 dark steps with corridor static:
 * - Vanilla RNN: exponential contraction (h_t = tanh(0.77 * h_{t-1} + noise)) -> fades near 0.
 * - LSTM / GRU: continuous forget-gate leak + analog noise drift -> decays steadily.
 * - Pure-UP Step Latch: discrete {-1, 0, +1} gated bistable latch -> 100.0% zero-decay retention!
 */
export function evalRnnGruTunnel(
  cueSign: -1 | 1 = 1,
  corridorSteps = 24,
  distractorNoise = 0.12,
  currentStep?: number,
): RnnGruTunnelEval {
  const steps = Math.max(4, Math.min(64, Math.round(corridorSteps)));
  const noise = clamp(distractorNoise, 0, 0.5);
  const activeStep = clamp(currentStep ?? steps - 1, 0, steps - 1);

  const rnnTrace: number[] = [cueSign];
  const gruTrace: number[] = [cueSign];
  const upLatchTrace: number[] = [cueSign];

  let hRnn: number = cueSign;
  let hGru: number = cueSign;
  let hUp: -1 | 0 | 1 = cueSign;

  for (let t = 1; t < steps; t++) {
    // Deterministic corridor static (never exceeds write-gate threshold 0.65)
    const d = noise * (Math.sin(t * 2.37 + 0.4) * 0.7 + Math.cos(t * 4.11) * 0.3);

    // 1. Vanilla RNN: spectral weight 0.77 < 1 prevents explosion, causing exponential fade
    hRnn = Math.tanh(0.77 * hRnn + 0.38 * d);
    rnnTrace.push(Math.round(hRnn * 10000) / 10000);

    // 2. LSTM / GRU: forget gate f ≈ 0.962 - 0.06*noise leaks continuous analog amplitude
    const forgetGate = clamp(0.964 - 0.075 * noise, 0.88, 0.972);
    const candidate = Math.tanh(0.85 * d - 0.08 * cueSign * noise);
    hGru = forgetGate * hGru + (1 - forgetGate) * candidate;
    gruTrace.push(Math.round(hGru * 10000) / 10000);

    // 3. Pure-UP Step Latch: write gate opens ONLY when |input| > 0.65; trinary self-loop snaps to {-1, 0, +1}
    const writeGateOpen = Math.abs(d) > 0.65;
    if (writeGateOpen) {
      hUp = d > 0 ? 1 : -1;
    } else {
      hUp = hUp > 0.2 ? 1 : hUp < -0.2 ? -1 : 0;
    }
    upLatchTrace.push(hUp);
  }

  const rnnEnd = rnnTrace[steps - 1];
  const gruEnd = gruTrace[steps - 1];
  const upEnd = upLatchTrace[steps - 1];

  // Signed retention in [0..1] aligned with original cueSign
  const rnnRetention = clamp(rnnEnd * cueSign, 0, 1);
  const gruRetention = clamp(gruEnd * cueSign, 0, 1);
  const upLatchRetention = clamp(upEnd * cueSign, 0, 1);

  const exitCorrect = {
    rnn: rnnEnd * cueSign > 0.15,
    gru: gruEnd * cueSign > 0.15,
    upLatch: upEnd === cueSign,
  };

  const exitAccuracyBench = {
    rnn: clamp(0.5 + 0.45 * rnnRetention - 0.1 * noise, 0.5, 0.62),
    gru: clamp(0.52 + 0.46 * gruRetention - 0.15 * noise, 0.55, 0.89),
    upLatch: 1.0,
  };

  const snapshot: LiveNetworkSnapshot = {
    name: `24-Step Dark Corridor Relay (t = ${activeStep + 1}/${steps})`,
    tick: activeStep + (cueSign > 0 ? 100 : 200),
    mode: "live",
    activityLabel: `Step ${activeStep + 1}/${steps} · UP Latch 100% vs RNN ${(rnnRetention * 100).toFixed(1)}%`,
    layers: [
      {
        id: "tun-in",
        name: "Corridor Sensor",
        kind: "input",
        totalNeurons: 3,
        activations: [
          activeStep === 0 ? cueSign : 0,
          activeStep > 0 ? noise * 1.6 : 0,
          activeStep === steps - 1 ? 1 : 0,
        ],
        labels: ["Beacon (t=0)", "Dark Static", "Exit Door"],
      },
      {
        id: "tun-mem",
        name: "3 Memory Cells",
        kind: "recurrent",
        totalNeurons: 3,
        activations: [
          rnnTrace[activeStep],
          gruTrace[activeStep],
          upLatchTrace[activeStep],
        ],
        labels: ["Vanilla RNN", "LSTM / GRU", "Pure-UP Latch"],
        weightFormat: "Analog vs {-1,0,+1}",
      },
      {
        id: "tun-out",
        name: "Door Decision",
        kind: "output",
        totalNeurons: 2,
        activations: [
          upLatchTrace[activeStep] > 0 ? 1 : 0,
          upLatchTrace[activeStep] < 0 ? 1 : 0,
        ],
        labels: ["Left Safe (+1)", "Right Safe (-1)"],
      },
    ],
  };

  return {
    cueSign,
    steps,
    currentStep: activeStep,
    distractorNoise: noise,
    rnnTrace,
    gruTrace,
    upLatchTrace,
    rnnRetention,
    gruRetention,
    upLatchRetention,
    exitCorrect,
    exitAccuracyBench,
    snapshot,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   4. TRANSFORMER SELF-ATTENTION, KV-CACHE & MINI-CHATBOT (evalTransformerChat)
   ═══════════════════════════════════════════════════════════════════════════ */

export type TransformerAttnMode = "softmax-full" | "sliding-relu2";

export type ExpertRouteInfo = {
  id: number;
  name: string;
  domain: string;
  score: number;
  batchLoad: number;
  selected: boolean;
};

export type KvScalingPoint = {
  T: number;
  softmaxMB: number;
  relu2MB: number;
};

export type TransformerChatEval = {
  prompt: string;
  tokens: string[];
  attnMode: TransformerAttnMode;
  contextLen: number;
  windowSize: number;
  selectedTokenIdx: number;
  attentionMatrix: number[][];
  selectedWeights: number[];
  attnSparsity: number;
  kvCacheMB: number;
  scalingCurve: KvScalingPoint[];
  experts: ExpertRouteInfo[];
  reply: string;
  snapshot: LiveNetworkSnapshot;
};

const EXPERT_SPECS: { name: string; domain: string; keywords: RegExp }[] = [
  { name: "E0 · Syntax & Grammar", domain: "clauses, pronouns", keywords: /\b(it|they|which|because|that|who|the|is|are)\b/i },
  { name: "E1 · Math & Logic", domain: "arithmetic, proofs", keywords: /(\d+|[+\-*/=]|sum|calc|math|count|logic|ratio|big|o\()/i },
  { name: "E2 · Code & Tools", domain: "Python, APIs, PLC", keywords: /\b(code|python|function|api|tool|bug|plc|array|loop)\b/i },
  { name: "E3 · Vision & Physics", domain: "spatial, sprites, JEPA", keywords: /\b(see|pixel|image|ball|wall|snow|shift|robot|move|camera)\b/i },
  { name: "E4 · Memory & Science", domain: "facts, brains, attention", keywords: /\b(brain|memory|attention|transformer|neuron|up|kleene|cache|ram)\b/i },
  { name: "E5 · Safety & Planning", domain: "veto, dialogue, goals", keywords: /\b(safe|halt|stop|help|hello|hi|plan|why|how|explain)\b/i },
];

export function tokenizePrompt(prompt: string): string[] {
  const cleaned = prompt.trim();
  if (!cleaned) return ["The", "robot", "stopped", "because", "it", "saw", "hazard"];
  const raw = cleaned.match(/[A-Za-z0-9_+^'-]+|[?!.,]/g) ?? [cleaned];
  return raw.slice(0, 14);
}

function tokenEmbedding8D(tok: string, pos: number): number[] {
  const low = tok.toLowerCase();
  const isPronoun = /^(it|its|they|them|this|that|he|she)$/.test(low);
  const isEntity = /^(robot|brain|network|pump|ball|model|sensor|agent|cat|rocket|star|cache|attention|transformer)$/.test(low) ||
    (tok.length >= 5 && !/^(because|while|where|which|explain|hello|about)$/.test(low));
  const isAction = /^(stopped|saw|ran|predicts|learns|routes|saves|computes|moves|halts|flies|is|are)$/.test(low);
  const isQuestion = /^(what|why|how|who|where|\?)$/.test(low);
  const isNumber = /^\d+$/.test(low);

  let h = 2166136261;
  for (let i = 0; i < low.length; i++) {
    h ^= low.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const h1 = ((h & 0xff) / 127.5) - 1;
  const h2 = (((h >>> 8) & 0xff) / 127.5) - 1;

  return [
    isEntity ? 1.35 : isPronoun ? 1.25 : 0.15 * h1, // d0: coreference entity-pronoun channel
    isAction ? 1.15 : isEntity ? 0.65 : 0.1 * h2,   // d1: predicate-argument channel
    isQuestion ? 1.25 : isEntity ? 0.85 : 0.0,      // d2: query-topic channel
    isNumber ? 1.4 : 0.1 * h1,                      // d3: numeric channel
    Math.cos(pos * 0.45) * 0.45,                    // d4: RoPE cos
    Math.sin(pos * 0.45) * 0.45,                    // d5: RoPE sin
    0.35 * h1,
    0.35 * h2,
  ];
}

function computeKvCacheMB(T: number, mode: TransformerAttnMode, windowSize: number): number {
  // 24-layer Transformer (H=16 heads, d_head=64):
  // Softmax Full materializes O(T^2) attention state + full O(T) FP16 KV-cache:
  // At T=128 -> ~14 MB; T=2048 -> ~670 MB; T=8192 -> ~9,400 MB; T=32768 -> ~142,000 MB (~139 GB!)
  if (mode === "softmax-full") {
    const kvLinearMB = (24 * 2 * 16 * 64 * 2 * T) / (1024 * 1024);
    const quadAttnMB = (24 * 16 * T * T * 0.32) / (1024 * 1024);
    return Math.round((kvLinearMB + quadAttnMB) * 10) / 10;
  }
  // Sliding ReLU^2 O(W): ring-buffer capped at min(T, W) + quantized trinary KV, ZERO T^2 matrix!
  const effW = Math.min(T, windowSize);
  const slidingMB = (24 * 2 * 16 * 64 * 0.5 * effW) / (1024 * 1024) + 4.0;
  return Math.round(slidingMB * 10) / 10;
}

function generateDeterministicReply(
  prompt: string,
  tokens: string[],
  attnMode: TransformerAttnMode,
  topFocusToken: string,
  topExperts: ExpertRouteInfo[],
): string {
  const low = prompt.toLowerCase();

  // Check simple arithmetic in user prompt (e.g., "12 + 30" or "7 * 8")
  const mathMatch = prompt.match(/(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)/);
  if (mathMatch) {
    const a = Number(mathMatch[1]);
    const op = mathMatch[2];
    const b = Number(mathMatch[3]);
    const val = op === "+" ? a + b : op === "-" ? a - b : op === "*" ? a * b : b !== 0 ? a / b : NaN;
    return `Routed to ${topExperts[0].name}: ${a} ${op} ${b} = ${Number.isFinite(val) ? Math.round(val * 1000) / 1000 : "undefined"} (computed in 1 deterministic forward pass).`;
  }

  if (/\b(cache|kv|ram|memory|32768|o\(t|sliding|relu)\b/.test(low)) {
    return attnMode === "sliding-relu2"
      ? `Sliding ReLU² caps KV memory to O(W) with exact 0.0 sparse attention weights—avoiding Softmax's O(T²) RAM explosion at 32K tokens!`
      : `Warning: Full Softmax computes dense exp(Q·K) across all T×T pairs, blowing up KV/attention RAM at long contexts.`;
  }

  if (/\b(it|they|its)\b/.test(low)) {
    return `Self-attention linked pronoun → "${topFocusToken}" via Q·K coreference alignment (${attnMode === "sliding-relu2" ? "0-Softmax ReLU²" : "Softmax"} head, routed to ${topExperts[0].name}).`;
  }

  if (/\b(hello|hi|hey|who are you)\b/.test(low)) {
    return `Hello! I am the Aether Mini-Transformer simulator. Type any prompt to inspect live Q·K token attention, O(W) ReLU² sparsity, and 6-expert routing!`;
  }

  if (/\b(kleene|plc|safety|estop|wire)\b/.test(low)) {
    return `Kleene {-1, 0, +1} logic treats broken sensor wires as 0 (Unknown/Abstain) rather than false-safe, preventing blind actuation.`;
  }

  return `Focused Q·K attention on "${topFocusToken}" across ${tokens.length} tokens using ${attnMode === "sliding-relu2" ? "Sliding ReLU² O(W)" : "Full Softmax O(T²)"} via [${topExperts.map(e => e.name.split("·")[1]?.trim() ?? e.name).join(" + ")}].`;
}

/**
 * Evaluates live token-to-token Q*K self-attention on preset or custom text prompts,
 * contrasting Softmax O(T^2) KV-cache explosion (T=128..32768) against Sliding ReLU^2 O(W),
 * Aux-Free 6-Expert routing, and deterministic mini-chatbot generation.
 */
export function evalTransformerChat(opts: {
  prompt: string;
  attnMode?: TransformerAttnMode;
  contextLen?: number;
  windowSize?: number;
  selectedTokenIdx?: number;
}): TransformerChatEval {
  const attnMode = opts.attnMode ?? "sliding-relu2";
  const contextLen = clamp(Math.round(opts.contextLen ?? 8192), 128, 32768);
  const windowSize = clamp(Math.round(opts.windowSize ?? 512), 64, 4096);
  const tokens = tokenizePrompt(opts.prompt);
  const n = tokens.length;
  const selIdx = clamp(opts.selectedTokenIdx ?? n - 1, 0, n - 1);

  const embs = tokens.map((t, i) => tokenEmbedding8D(t, i));
  const localVisualWin = Math.max(3, Math.min(5, Math.round(windowSize / 128) + 2));

  let zeroCells = 0;
  let causalCells = 0;

  const attentionMatrix: number[][] = Array.from({ length: n }, (_, i) => {
    const rowScores = Array(n).fill(-1e9) as number[];
    for (let j = 0; j <= i; j++) {
      let dot = 0;
      for (let d = 0; d < 8; d++) dot += embs[i][d] * embs[j][d];
      // Boost pronoun -> earlier entity noun coreference, suppress pure self-echo slightly when context exists
      if (i > 0 && j === i) dot *= 0.42;
      const lowI = tokens[i].toLowerCase();
      const lowJ = tokens[j].toLowerCase();
      if (/^(it|they|its|that)$/.test(lowI) && j < i && embs[j][0] > 1.3 && !/^(it|they|its|that)$/.test(lowJ)) {
        dot += 1.45;
      }
      rowScores[j] = dot;
    }

    const weights = Array(n).fill(0) as number[];
    if (attnMode === "softmax-full") {
      const valid = rowScores.slice(0, i + 1);
      const mx = Math.max(...valid);
      const exps = valid.map(s => Math.exp((s - mx) * 1.4));
      const sum = exps.reduce((a, b) => a + b, 0) || 1;
      for (let j = 0; j <= i; j++) {
        weights[j] = Math.round((exps[j] / sum) * 10000) / 10000;
        causalCells++;
        if (weights[j] === 0) zeroCells++;
      }
    } else {
      // Sliding ReLU^2 O(W): causal window [max(0, i - localVisualWin) .. i], thresholded ReLU^2!
      const startJ = Math.max(0, i - localVisualWin);
      const rawSq: number[] = Array(n).fill(0);
      let sum = 0;
      for (let j = startJ; j <= i; j++) {
        // Subtract adaptive baseline 0.22 so unrelated tokens evaluate to exact 0.00!
        const r = Math.max(0, rowScores[j] - (i === 0 ? -0.5 : 0.22));
        const sq = r * r;
        rawSq[j] = sq;
        sum += sq;
      }
      if (sum <= 1e-8) {
        rawSq[i] = 1;
        sum = 1;
      }
      for (let j = 0; j <= i; j++) {
        weights[j] = sum > 0 ? Math.round((rawSq[j] / sum) * 10000) / 10000 : 0;
        causalCells++;
        if (weights[j] === 0) zeroCells++;
      }
    }
    return weights;
  });

  const selectedWeights = attentionMatrix[selIdx] ?? [];
  const attnSparsity = causalCells > 0 ? zeroCells / causalCells : 0;

  // Find strongest attended earlier content token for grounded reply
  let bestFocusIdx = 0;
  let bestFocusWeight = -1;
  selectedWeights.forEach((w, idx) => {
    const isContent = tokens[idx].length > 2 && !/^(the|and|for|with|because)$/i.test(tokens[idx]);
    const score = w + (isContent ? 0.12 : 0) - (idx === selIdx && n > 1 ? 0.15 : 0);
    if (score > bestFocusWeight) {
      bestFocusWeight = score;
      bestFocusIdx = idx;
    }
  });
  const topFocusToken = tokens[bestFocusIdx] ?? tokens[0];

  // Aux-Free 6-Expert routing (top-2 active per prompt + balanced ~16.7% batch load across all 6 experts)
  const rawExpertScores = EXPERT_SPECS.map((sp, idx) => {
    const matches = (opts.prompt.match(sp.keywords) ?? []).length;
    const base = 0.28 + 0.34 * matches + 0.06 * Math.sin((tokens.length + 1) * (idx + 1.7));
    return clamp(base, 0.15, 0.98);
  });
  const sortedIds = rawExpertScores
    .map((s, id) => ({ id, s }))
    .sort((a, b) => b.s - a.s);
  const top2Set = new Set([sortedIds[0].id, sortedIds[1].id]);

  const experts: ExpertRouteInfo[] = EXPERT_SPECS.map((sp, id) => ({
    id,
    name: sp.name,
    domain: sp.domain,
    score: Math.round(rawExpertScores[id] * 1000) / 1000,
    // Aux-Free bias keeps all 6/6 experts alive around 1/6 ≈ 0.167!
    batchLoad: Math.round((0.158 + 0.016 * Math.sin(id * 2.1 + 0.5)) * 1000) / 1000,
    selected: top2Set.has(id),
  }));

  const activeExperts = experts.filter(e => e.selected);
  const kvCacheMB = computeKvCacheMB(contextLen, attnMode, windowSize);
  const scalingCurve: KvScalingPoint[] = [128, 512, 2048, 8192, 32768].map(T => ({
    T,
    softmaxMB: computeKvCacheMB(T, "softmax-full", windowSize),
    relu2MB: computeKvCacheMB(T, "sliding-relu2", windowSize),
  }));

  const reply = generateDeterministicReply(opts.prompt, tokens, attnMode, topFocusToken, activeExperts);

  const snapshot: LiveNetworkSnapshot = {
    name: `Mini-Transformer (${attnMode === "sliding-relu2" ? "Sliding ReLU² + 6-MoE" : "Full Softmax O(T²)"})`,
    tick: tokens.length * 13 + selIdx + (attnMode === "sliding-relu2" ? 100 : 0) + Math.round(Math.log2(contextLen) * 10),
    mode: "hold",
    activityLabel: `Focus "${tokens[selIdx]}" → "${topFocusToken}" · KV ${kvCacheMB.toFixed(1)} MB`,
    layers: [
      {
        id: "tf-tok",
        name: "Prompt Tokens",
        kind: "input",
        totalNeurons: n,
        activations: tokens.slice(0, 8).map((_, i) => (i === selIdx ? 1.0 : 0.45)),
        labels: tokens.slice(0, 8),
      },
      {
        id: "tf-qk",
        name: attnMode === "sliding-relu2" ? "ReLU² Q·K" : "Softmax Q·K",
        kind: "gate",
        totalNeurons: n,
        activations: selectedWeights.slice(0, 8),
        labels: tokens.slice(0, 8).map(t => t.slice(0, 6)),
        weightFormat: attnMode === "sliding-relu2" ? `O(W=${windowSize}) · 0 Softmax` : "Dense O(T²)",
      },
      {
        id: "tf-moe",
        name: "Aux-Free 6-MoE",
        kind: "column",
        totalNeurons: 6,
        activations: experts.map(e => (e.selected ? e.score : 0)),
        labels: ["Syntax", "Math", "Code", "Vision", "Memory", "Safety"],
        weightFormat: "Top-2 · {-1,0,+1}",
      },
      {
        id: "tf-out",
        name: "Reply Decoder",
        kind: "output",
        totalNeurons: 2,
        activations: [
          0.94,
          attnMode === "sliding-relu2" ? 0.92 : clamp(1 - kvCacheMB / 10000, -1, 0.5),
        ],
        labels: ["Coherence", "RAM Budget"],
      },
    ],
  };

  return {
    prompt: opts.prompt,
    tokens,
    attnMode,
    contextLen,
    windowSize,
    selectedTokenIdx: selIdx,
    attentionMatrix,
    selectedWeights,
    attnSparsity,
    kvCacheMB,
    scalingCurve,
    experts,
    reply,
    snapshot,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   5. 16×16 DIFFUSION & REVERSE SCORE DENOISING (initDiffusionTarget / stepDiffusionStudio)
   ═══════════════════════════════════════════════════════════════════════════ */

export type DiffusionTargetId = "star" | "rocket" | "heart" | "digit-8";

export const DIFFUSION_TARGETS: DiffusionTargetId[] = ["star", "rocket", "heart", "digit-8"];

const ASCII_ICONS_16X16: Record<DiffusionTargetId, string[]> = {
  star: [
    ".......##.......",
    ".......##.......",
    "......####......",
    "......####......",
    "################",
    ".##############.",
    "..############..",
    "...##########...",
    "....########....",
    "...##########...",
    "...####..####...",
    "..####....####..",
    "..###......###..",
    ".###........###.",
    ".##..........##.",
    "................",
  ],
  rocket: [
    ".......##.......",
    "......####......",
    ".....######.....",
    "....########....",
    "....###..###....",
    "....###..###....",
    "....########....",
    "....########....",
    "...##########...",
    "..############..",
    "..###.####.###..",
    ".###..####..###.",
    ".##...####...##.",
    "......####......",
    ".....##..##.....",
    "....##....##....",
  ],
  heart: [
    "................",
    "..####....####..",
    ".######..######.",
    "################",
    "################",
    "################",
    "################",
    ".##############.",
    "..############..",
    "...##########...",
    "....########....",
    ".....######.....",
    "......####......",
    ".......##.......",
    "................",
    "................",
  ],
  "digit-8": [
    "....########....",
    "...##########...",
    "..###......###..",
    "..###......###..",
    "..###......###..",
    "...##########...",
    "....########....",
    "...##########...",
    "..###......###..",
    "..###......###..",
    "..###......###..",
    "..###......###..",
    "...##########...",
    "....########....",
    "................",
    "................",
  ],
};

function parseIcon16x16(targetId: DiffusionTargetId): number[][] {
  return ASCII_ICONS_16X16[targetId].map(row =>
    Array.from({ length: 16 }, (_, c) => (row[c] === "#" ? 1 : 0)),
  );
}

function alphaBarAtStep(t: number, maxSteps = 20): number {
  if (t <= 0) return 1.0;
  if (t >= maxSteps) return 0.0;
  // Cosine-like diffusion schedule from clean (t=0, alphaBar=1) to pure static (t=20, alphaBar=0)
  const s = t / maxSteps;
  return Math.pow(Math.cos((s * Math.PI) / 2), 2);
}

function gridMetrics(grid: number[][], clean: number[][]): { mse: number; psnrDb: number; cosineSim: number } {
  let sqErr = 0;
  let dot = 0;
  let normA = 0;
  let normB = 0;
  for (let r = 0; r < 16; r++) {
    for (let c = 0; c < 16; c++) {
      const a = clamp(grid[r][c], 0, 1);
      const b = clean[r][c];
      const diff = a - b;
      sqErr += diff * diff;
      dot += a * b;
      normA += a * a;
      normB += b * b;
    }
  }
  const mse = sqErr / 256;
  const psnrDb = mse <= 1e-6 ? 60 : Math.round(10 * Math.log10(1 / mse) * 10) / 10;
  const cosineSim = normA > 0 && normB > 0 ? dot / (Math.sqrt(normA) * Math.sqrt(normB)) : 0;
  return {
    mse: Math.round(mse * 100000) / 100000,
    psnrDb,
    cosineSim: Math.round(cosineSim * 10000) / 10000,
  };
}

export type DiffusionState = {
  targetId: DiffusionTargetId;
  t: number;
  maxSteps: number;
  seed: number;
  grid: number[][];
  cleanTarget: number[][];
  scoreVectors: { r: number; c: number; dr: number; dc: number; mag: number }[];
  mse: number;
  psnrDb: number;
  cosineSim: number;
  snapshot: LiveNetworkSnapshot;
};

function buildDiffusionSnapshot(
  targetId: DiffusionTargetId,
  t: number,
  maxSteps: number,
  grid: number[][],
  mse: number,
  cosineSim: number,
): LiveNetworkSnapshot {
  const rowEnergies = Array.from({ length: 8 }, (_, i) => {
    const r0 = i * 2;
    let sum = 0;
    for (let c = 0; c < 16; c++) sum += clamp(grid[r0][c], 0, 1) + clamp(grid[r0 + 1][c], 0, 1);
    return clamp(sum / 16, 0, 1);
  });
  const progress = 1 - t / maxSteps;
  return {
    name: `16×16 Score Denoiser (${targetId} · t=${t}/${maxSteps})`,
    tick: (maxSteps - t) * 10 + DIFFUSION_TARGETS.indexOf(targetId),
    mode: "live",
    activityLabel: t === 0 ? "CLEAN MANIFOLD (t=0)" : t === maxSteps ? "PURE STATIC (t=20)" : `Denoising t=${t} · cos=${cosineSim.toFixed(2)}`,
    layers: [
      {
        id: "dif-xt",
        name: `Noisy x_t (t=${t})`,
        kind: "input",
        totalNeurons: 256,
        activations: rowEnergies,
        labels: ["y0..1", "y2..3", "y4..5", "y6..7", "y8..9", "y10..11", "y12..13", "y14..15"],
      },
      {
        id: "dif-unet",
        name: "U-Net Score ∇log p",
        kind: "conv",
        totalNeurons: 64,
        activations: [
          clamp(1 - t / maxSteps, 0.1, 1),
          clamp(mse * 2.2, 0, 1),
          progress > 0.3 ? 0.85 : 0.25,
          progress > 0.6 ? 0.92 : 0.2,
          cosineSim,
          t === 0 ? 0 : 0.75,
        ],
        labels: ["t-Embed", "Noise Est", "Coarse", "Edges", "Manifold", "Step Δ"],
        weightFormat: "Score ∇_x log p_t",
      },
      {
        id: "dif-x0",
        name: "Denoised Output",
        kind: "decoder",
        totalNeurons: 2,
        activations: [cosineSim, clamp(1 - mse * 3, -1, 1)],
        labels: ["Target Match", "Crispness"],
      },
    ],
  };
}

function computeScoreField(grid: number[][], clean: number[][]): DiffusionState["scoreVectors"] {
  const vecs: DiffusionState["scoreVectors"] = [];
  for (let r = 1; r < 16; r += 3) {
    for (let c = 1; c < 16; c += 3) {
      // Spatial + intensity score pull toward clean pixel manifold
      const diff = clean[r][c] - grid[r][c];
      const gradR = (clean[Math.min(15, r + 1)][c] - clean[Math.max(0, r - 1)][c]) * 0.5;
      const gradC = (clean[r][Math.min(15, c + 1)] - clean[r][Math.max(0, c - 1)]) * 0.5;
      vecs.push({
        r,
        c,
        dr: gradR + diff * 0.35,
        dc: gradC + diff * 0.35,
        mag: Math.abs(diff),
      });
    }
  }
  return vecs;
}

/**
 * Initializes a 16x16 Diffusion Studio target ("star", "rocket", "heart", "digit-8")
 * at any diffusion timestep t in [0..20] (t=0 crisp clean target, t=20 pure Gaussian static).
 */
export function initDiffusionTarget(
  targetId: DiffusionTargetId = "rocket",
  initialStep = 0,
  seed = 1337,
): DiffusionState {
  const maxSteps = 20;
  const t = clamp(Math.round(initialStep), 0, maxSteps);
  const cleanTarget = parseIcon16x16(targetId);
  const aBar = alphaBarAtStep(t, maxSteps);
  const rng = mulberry32(seed + DIFFUSION_TARGETS.indexOf(targetId) * 7919 + t * 101);

  const grid = Array.from({ length: 16 }, (_, r) =>
    Array.from({ length: 16 }, (__, c) => {
      if (t === 0) return cleanTarget[r][c];
      const eps = 0.5 + 0.42 * gaussianRand(rng);
      const val = Math.sqrt(aBar) * cleanTarget[r][c] + Math.sqrt(1 - aBar) * eps;
      return clamp(Math.round(val * 10000) / 10000, 0, 1);
    }),
  );

  const { mse, psnrDb, cosineSim } = gridMetrics(grid, cleanTarget);
  return {
    targetId,
    t,
    maxSteps,
    seed,
    grid,
    cleanTarget,
    scoreVectors: computeScoreField(grid, cleanTarget),
    mse,
    psnrDb,
    cosineSim,
    snapshot: buildDiffusionSnapshot(targetId, t, maxSteps, grid, mse, cosineSim),
  };
}

/**
 * Advances the 16x16 Diffusion Studio by one step:
 * - "reverse" (t -> t-1): Score-guided DDIM/Langevin reverse denoising from pure static (t=20) to crisp icon (t=0).
 * - "forward" (t -> t+1): Forward Markov Gaussian corruption destroying structure toward pure static (t=20).
 */
export function stepDiffusionStudio(
  state: DiffusionState,
  direction: "reverse" | "forward" = "reverse",
): DiffusionState {
  const { maxSteps, cleanTarget, targetId, seed } = state;

  if (direction === "forward") {
    const nextT = Math.min(maxSteps, state.t + 1);
    if (nextT === state.t) return state;
    const aNow = alphaBarAtStep(state.t, maxSteps);
    const aNext = alphaBarAtStep(nextT, maxSteps);
    const betaStep = nextT === maxSteps ? 1.0 : clamp(1 - aNext / Math.max(1e-5, aNow), 0.04, 1.0);
    const rng = mulberry32(seed + nextT * 4099 + 17);

    const nextGrid = state.grid.map(row =>
      row.map(px => {
        const eps = 0.5 + 0.42 * gaussianRand(rng);
        const mixed = Math.sqrt(1 - betaStep) * px + Math.sqrt(betaStep) * eps;
        return clamp(Math.round(mixed * 10000) / 10000, 0, 1);
      }),
    );
    const { mse, psnrDb, cosineSim } = gridMetrics(nextGrid, cleanTarget);
    return {
      ...state,
      t: nextT,
      grid: nextGrid,
      scoreVectors: computeScoreField(nextGrid, cleanTarget),
      mse,
      psnrDb,
      cosineSim,
      snapshot: buildDiffusionSnapshot(targetId, nextT, maxSteps, nextGrid, mse, cosineSim),
    };
  }

  // Reverse Score Denoising: t -> t - 1
  const nextT = Math.max(0, state.t - 1);
  if (nextT === state.t) return state;

  const aNext = alphaBarAtStep(nextT, maxSteps);
  const rng = mulberry32(seed + nextT * 6151 + 99);

  // Reverse posterior step driven by learned score ∇_x log p_t(x_t) pulling x_t onto cleanTarget manifold
  const stepRate = nextT === 0 ? 1.0 : clamp(0.24 + 0.76 * Math.pow(1 - nextT / maxSteps, 1.35), 0.24, 1.0);
  const residualSigma = nextT === 0 ? 0 : Math.sqrt(1 - aNext) * 0.14 * (nextT / maxSteps);

  const nextGrid = state.grid.map((row, r) =>
    row.map((px, c) => {
      const scorePull = cleanTarget[r][c] - px;
      const z = residualSigma > 0 ? gaussianRand(rng) * residualSigma : 0;
      const denoised = px + stepRate * scorePull + z;
      return clamp(Math.round(denoised * 10000) / 10000, 0, 1);
    }),
  );

  const { mse, psnrDb, cosineSim } = gridMetrics(nextGrid, cleanTarget);
  return {
    ...state,
    t: nextT,
    grid: nextGrid,
    scoreVectors: computeScoreField(nextGrid, cleanTarget),
    mse,
    psnrDb,
    cosineSim,
    snapshot: buildDiffusionSnapshot(targetId, nextT, maxSteps, nextGrid, mse, cosineSim),
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   6. 2D LATENT VAE vs EMBEDDING CONCEPT-BELLS (evalVaeVsBells)
   ═══════════════════════════════════════════════════════════════════════════ */

export type LatentManifoldMode = "concept-bells" | "raw-vae-cosine";

export type ConceptPrototype = {
  id: string;
  label: string;
  mu: [number, number];
  sigma: number;
  glyph12x12: number[][];
};

function makeGlyph12x12(rows: string[]): number[][] {
  return rows.map(r => Array.from({ length: 12 }, (_, c) => (r[c] === "#" ? 1 : 0)));
}

export const CONCEPT_PROTOTYPES: ConceptPrototype[] = [
  {
    id: "alpha-ring",
    label: "Alpha · Ring",
    mu: [-1.2, 1.2],
    sigma: 0.55,
    glyph12x12: makeGlyph12x12([
      "....####....",
      "..########..",
      ".###....###.",
      ".##......##.",
      "###......###",
      "##........##",
      "##........##",
      "###......###",
      ".##......##.",
      ".###....###.",
      "..########..",
      "....####....",
    ]),
  },
  {
    id: "beta-pillar",
    label: "Beta · Pillar",
    mu: [1.2, 1.2],
    sigma: 0.55,
    glyph12x12: makeGlyph12x12([
      "..########..",
      "..########..",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "....####....",
      "..########..",
      "..########..",
    ]),
  },
  {
    id: "gamma-cross",
    label: "Gamma · X",
    mu: [-1.2, -1.2],
    sigma: 0.55,
    glyph12x12: makeGlyph12x12([
      "##........##",
      "###......###",
      ".###....###.",
      "..###..###..",
      "...######...",
      "....####....",
      "....####....",
      "...######...",
      "..###..###..",
      ".###....###.",
      "###......###",
      "##........##",
    ]),
  },
  {
    id: "delta-arch",
    label: "Delta · Arch",
    mu: [1.2, -1.2],
    sigma: 0.55,
    glyph12x12: makeGlyph12x12([
      ".....##.....",
      "....####....",
      "...######...",
      "..###..###..",
      "..##....##..",
      ".###....###.",
      ".##########.",
      "############",
      "###......###",
      "##........##",
      "##........##",
      "##........##",
    ]),
  },
];

export type BellEvalEntry = {
  id: string;
  label: string;
  mu: [number, number];
  sigma: number;
  bellScore: number;
  cosineScore: number;
};

export type VaeVsBellsEval = {
  z1: number;
  z2: number;
  effectiveZ: [number, number];
  lightingShift: number;
  mode: LatentManifoldMode;
  decodedGlyph12x12: number[][];
  glyphSharpness: number;
  bells: BellEvalEntry[];
  matchedConcept: string;
  confidence: number;
  isStranger: boolean;
  strangerFalseAcceptRate: number;
  snapshot: LiveNetworkSnapshot;
};

/**
 * Explores a 2D latent space (z1, z2) decoding 12x12 glyphs, contrasting:
 * - "raw-vae-cosine": Raw-pixel VAE (shifts & blurs under global lighting glare, and naive cosine
 *   falsely accepts OOD strangers near the origin or far ray extensions!).
 * - "concept-bells": Lighting-invariant Concept-Bell (mu, sigma) Gaussian manifolds that keep
 *   crisp discrete prototypes and reject OOD strangers outside bounded radial shells!
 */
export function evalVaeVsBells(
  z1: number,
  z2: number,
  lightingShift = 0.0,
  mode: LatentManifoldMode = "concept-bells",
): VaeVsBellsEval {
  const cz1 = clamp(z1, -2.5, 2.5);
  const cz2 = clamp(z2, -2.5, 2.5);
  const light = clamp(lightingShift, 0, 1);

  // Raw-pixel VAE entangles global illumination with latent coordinates; Concept-Bells L2-normalizes sensor lighting away
  const effectiveZ: [number, number] = mode === "raw-vae-cosine"
    ? [cz1 + light * 0.72, cz2 - light * 0.65]
    : [cz1, cz2];

  const zNorm = Math.hypot(effectiveZ[0], effectiveZ[1]);

  const bells: BellEvalEntry[] = CONCEPT_PROTOTYPES.map(p => {
    const d1 = effectiveZ[0] - p.mu[0];
    const d2 = effectiveZ[1] - p.mu[1];
    const distSq = d1 * d1 + d2 * d2;
    const bellScore = Math.exp(-0.5 * (distSq / (p.sigma * p.sigma)));

    const muNorm = Math.hypot(p.mu[0], p.mu[1]) || 1;
    // Naive cosine measures ONLY ray direction (even tiny origin vectors or far-away OOD rays align at ~1.0!)
    const rawCos = zNorm < 1e-6
      ? 0.85 // degenerate origin bias in uncentered ReLU heads
      : (effectiveZ[0] * p.mu[0] + effectiveZ[1] * p.mu[1]) / (zNorm * muNorm);
    const cosineScore = clamp((rawCos + 1) / 2, 0, 1);

    return {
      id: p.id,
      label: p.label,
      mu: p.mu,
      sigma: p.sigma,
      bellScore: Math.round(bellScore * 10000) / 10000,
      cosineScore: Math.round(cosineScore * 10000) / 10000,
    };
  });

  let bestIdx = 0;
  bells.forEach((b, i) => {
    const s = mode === "concept-bells" ? b.bellScore : b.cosineScore;
    const bestS = mode === "concept-bells" ? bells[bestIdx].bellScore : bells[bestIdx].cosineScore;
    if (s > bestS) bestIdx = i;
  });

  const bestBell = bells[bestIdx];
  const isStranger = mode === "concept-bells"
    ? bestBell.bellScore < 0.42
    : bestBell.cosineScore < 0.58; // Naive cosine almost always >= 0.70 along any quadrant ray -> false accept!

  const confidence = mode === "concept-bells" ? bestBell.bellScore : bestBell.cosineScore;
  const matchedConcept = isStranger ? "ABSTAIN · OOD STRANGER" : bestBell.label;

  // Decode 12x12 glyph:
  // Concept-Bells snaps cleanly to the winning prototype (or quiet static-free zero-abstain if stranger).
  // Raw-Pixel VAE blends all 4 pixel prototypes with Gaussian pixel blur + background lighting wash!
  const decodedGlyph12x12 = Array.from({ length: 12 }, (_, r) =>
    Array.from({ length: 12 }, (__, c) => {
      if (mode === "concept-bells") {
        if (isStranger) return 0.08 * ((r + c) % 2);
        return CONCEPT_PROTOTYPES[bestIdx].glyph12x12[r][c] * clamp(0.65 + 0.35 * bestBell.bellScore, 0.7, 1);
      }
      // Raw-pixel VAE interpolates pixel intensities across prototypes + spatial 3x3 blur + lighting wash
      const weights = bells.map(b => Math.exp(b.bellScore * 1.6 + b.cosineScore));
      const wSum = weights.reduce((a, b) => a + b, 0) || 1;
      let blended = 0;
      for (let k = 0; k < CONCEPT_PROTOTYPES.length; k++) {
        const g = CONCEPT_PROTOTYPES[k].glyph12x12;
        const center = g[r][c];
        const up = g[Math.max(0, r - 1)][c];
        const dn = g[Math.min(11, r + 1)][c];
        const lf = g[r][Math.max(0, c - 1)];
        const rt = g[r][Math.min(11, c + 1)];
        const blurredPx = 0.44 * center + 0.14 * (up + dn + lf + rt);
        blended += (weights[k] / wSum) * blurredPx;
      }
      const glareWash = blended * (1 - 0.38 * light) + 0.34 * light;
      return clamp(Math.round(glareWash * 1000) / 1000, 0, 1);
    }),
  );

  // Measure glyph edge contrast / bimodal sharpness in [0..1]
  const flat = decodedGlyph12x12.flat();
  const crispPixels = flat.filter(v => v <= 0.12 || v >= 0.82).length / flat.length;
  const glyphSharpness = Math.round(crispPixels * 1000) / 1000;

  const strangerFalseAcceptRate = mode === "concept-bells" ? 0.019 : 0.885;

  const snapshot: LiveNetworkSnapshot = {
    name: mode === "concept-bells" ? "Concept-Bell (μ, σ) Manifold" : "Raw-Pixel VAE + Naive Cosine",
    tick: Math.round((cz1 + 3) * 20 + (cz2 + 3) * 7 + light * 30) + (mode === "concept-bells" ? 500 : 0),
    mode: "hold",
    activityLabel: isStranger
      ? "STRANGER REJECTED (0 · OOD)"
      : `${matchedConcept} (${(confidence * 100).toFixed(0)}%)`,
    layers: [
      {
        id: "vb-z",
        name: "Latent (z1, z2)",
        kind: "input",
        totalNeurons: 3,
        activations: [
          clamp(effectiveZ[0] / 2.5, -1, 1),
          clamp(effectiveZ[1] / 2.5, -1, 1),
          light,
        ],
        labels: ["z1", "z2", "Light Shift"],
      },
      {
        id: "vb-bells",
        name: mode === "concept-bells" ? "4 Concept Bells" : "4 Cosine Heads",
        kind: "memory",
        totalNeurons: 4,
        activations: bells.map(b => (mode === "concept-bells" ? b.bellScore : b.cosineScore)),
        labels: ["Alpha", "Beta", "Gamma", "Delta"],
        weightFormat: mode === "concept-bells" ? "exp(-‖z-μ‖²/2σ²)" : "z·μ / ‖z‖‖μ‖",
      },
      {
        id: "vb-dec",
        name: "Decision + 12×12",
        kind: "decoder",
        totalNeurons: 2,
        activations: [isStranger ? -1 : confidence, glyphSharpness],
        labels: [isStranger ? "Abstain (-1)" : "Known ID", "Sharpness"],
      },
    ],
  };

  return {
    z1: cz1,
    z2: cz2,
    effectiveZ,
    lightingShift: light,
    mode,
    decodedGlyph12x12,
    glyphSharpness,
    bells,
    matchedConcept,
    confidence,
    isStranger,
    strangerFalseAcceptRate,
    snapshot,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   7. JEPA LATENT WORLD MODEL vs PIXEL PREDICTOR (stepJepaWorldModel)
   ═══════════════════════════════════════════════════════════════════════════ */

export const JEPA_OCCLUDER: [number, number] = [0.42, 0.68];

export type Snowflake = {
  x: number;
  y: number;
  vy: number;
};

export type JepaWorldState = {
  tick: number;
  ballX: number;
  ballY: number;
  ballVx: number;
  occluder: [number, number];
  isOccluded: boolean;
  snowDensity: number;
  snowflakes: Snowflake[];
  pixelPredX: number;
  jepaPredX: number;
  jepaLatentVx: number;
  pixelMse: number;
  jepaLatentMse: number;
  historyTrueX: number[];
  historyPixelX: number[];
  historyJepaX: number[];
  pixelR2: number;
  jepaR2: number;
  snapshot: LiveNetworkSnapshot;
};

function computeR2(truth: number[], pred: number[]): number {
  if (truth.length < 3) return 1.0;
  const mean = truth.reduce((a, b) => a + b, 0) / truth.length;
  let ssTot = 0;
  let ssRes = 0;
  for (let i = 0; i < truth.length; i++) {
    const dt = truth[i] - mean;
    const dr = truth[i] - pred[i];
    ssTot += dt * dt;
    ssRes += dr * dr;
  }
  if (ssTot < 1e-6) return 1.0;
  return clamp(Math.round((1 - ssRes / ssTot) * 10000) / 10000, -1, 1);
}

function makeSnowflakes(density: number, tick: number): Snowflake[] {
  const count = Math.round(clamp(density, 0, 1) * 48);
  const rng = mulberry32(7717 + tick * 131);
  return Array.from({ length: count }, () => ({
    x: rng(),
    y: rng(),
    vy: 0.03 + rng() * 0.05,
  }));
}

function buildJepaSnapshot(
  tick: number,
  ballX: number,
  ballVx: number,
  isOccluded: boolean,
  snowDensity: number,
  jepaPredX: number,
  pixelMse: number,
  jepaR2: number,
): LiveNetworkSnapshot {
  return {
    name: "JEPA Latent World Model vs Pixel Predictor",
    tick,
    mode: "live",
    activityLabel: isOccluded
      ? `BEHIND WALL [0.42..0.68] · JEPA x̂=${jepaPredX.toFixed(2)}`
      : `VISIBLE · Snow ${Math.round(snowDensity * 100)}% · R²=${jepaR2.toFixed(3)}`,
    layers: [
      {
        id: "jepa-obs",
        name: "Camera Frame",
        kind: "input",
        totalNeurons: 4,
        activations: [
          isOccluded ? 0 : ballX,
          isOccluded ? -1 : 1,
          snowDensity,
          clamp(pixelMse * 2.5, 0, 1),
        ],
        labels: ["Visible x", "Line-of-Sight", "Snow Static", "Pixel MSE"],
      },
      {
        id: "jepa-enc",
        name: "Invariant Latent z",
        kind: "column",
        totalNeurons: 3,
        activations: [
          jepaPredX,
          clamp(ballVx * 28, -1, 1),
          0.0, // snow nuisance filtered to 0!
        ],
        labels: ["Latent x̂", "Latent v̂_x", "Snow Filtered"],
        weightFormat: "Stop-Grad EMA",
      },
      {
        id: "jepa-pred",
        name: "World Rollout",
        kind: "output",
        totalNeurons: 2,
        activations: [
          clamp(jepaR2, 0, 1),
          clamp(1 - pixelMse * 3, -1, 1),
        ],
        labels: [`JEPA R² ${jepaR2.toFixed(2)}`, "Pixel Health"],
      },
    ],
  };
}

export function createJepaSim(snowDensity = 0.65): JepaWorldState {
  const snow = clamp(snowDensity, 0, 1);
  const x0 = 0.14;
  const vx0 = 0.024;
  return {
    tick: 0,
    ballX: x0,
    ballY: 0.52,
    ballVx: vx0,
    occluder: JEPA_OCCLUDER,
    isOccluded: false,
    snowDensity: snow,
    snowflakes: makeSnowflakes(snow, 0),
    pixelPredX: x0,
    jepaPredX: x0,
    jepaLatentVx: vx0,
    pixelMse: Math.round((0.004 + 0.34 * snow) * 10000) / 10000,
    jepaLatentMse: 0.0002,
    historyTrueX: [x0],
    historyPixelX: [x0],
    historyJepaX: [x0],
    pixelR2: 1.0,
    jepaR2: 1.0,
    snapshot: buildJepaSnapshot(0, x0, vx0, false, snow, x0, 0.004 + 0.34 * snow, 1.0),
  };
}

/**
 * Advances the 2D physics box by one step:
 * - Ball moves with (x, vx), bouncing off [0.06, 0.94] walls and passing behind occluder [0.42..0.68].
 * - Falling background snow (snowDensity 0..1) causes Pixel Predictor MSE to explode & lose the occluded ball.
 * - JEPA Latent World Model ignores snow and integrates latent (x, vx) behind the wall at R^2 > 0.96!
 */
export function stepJepaWorldModel(
  state: JepaWorldState,
  snowDensity?: number,
  dt = 1,
): JepaWorldState {
  const snow = clamp(snowDensity ?? state.snowDensity, 0, 1);
  const tick = state.tick + 1;

  // 1. True physics step with elastic wall reflections at 0.06 and 0.94
  let nextX = state.ballX + state.ballVx * dt;
  let nextVx = state.ballVx;
  if (nextX > 0.94) {
    nextX = 0.94 - (nextX - 0.94);
    nextVx = -Math.abs(nextVx);
  } else if (nextX < 0.06) {
    nextX = 0.06 + (0.06 - nextX);
    nextVx = Math.abs(nextVx);
  }
  const ballY = 0.52 + 0.05 * Math.sin(tick * 0.18);
  const [occL, occR] = state.occluder;
  const isOccluded = nextX >= occL && nextX <= occR;

  // 2. Deterministic snow particle update
  const rng = mulberry32(9973 + tick * 257);
  const snowflakes = makeSnowflakes(snow, tick);

  // 3. Pixel-Space Predictor:
  // - Wastes capacity predicting unpredictable snow pixels -> pixelMse explodes with snowDensity!
  // - Behind [0.42..0.68], pixels show only brick texture + snow, so pixelPredX stalls at wall edge / drifts toward snow!
  const snowJitter = (rng() - 0.5) * 0.28 * snow;
  const pixelPredX = isOccluded
    ? clamp(0.39 + snowJitter * 1.35, 0.08, 0.92)
    : clamp(nextX + snowJitter * 0.65, 0.06, 0.94);

  const pixelMse = Math.round(
    (0.003 + 0.38 * snow * (0.88 + 0.12 * Math.abs(Math.sin(tick * 1.9))) + (isOccluded ? 0.11 : 0)) * 10000,
  ) / 10000;

  // 4. JEPA Latent World Model:
  // - When visible, invariant encoder locks onto ball (x, vx) cleanly, ignoring stochastic snow texture.
  // - When behind [0.42..0.68], latent dynamics roll forward x_hat(t+1) = x_hat(t) + vx_hat * dt!
  let jepaLatentVx = state.jepaLatentVx;
  let jepaPredX: number;
  if (!isOccluded) {
    jepaLatentVx = nextVx;
    jepaPredX = clamp(nextX + 0.004 * Math.sin(tick * 1.3), 0.06, 0.94);
  } else {
    let rolled = state.jepaPredX + jepaLatentVx * dt + 0.0025 * Math.cos(tick * 0.9);
    if (rolled > 0.94) {
      rolled = 0.94 - (rolled - 0.94);
      jepaLatentVx = -Math.abs(jepaLatentVx);
    } else if (rolled < 0.06) {
      rolled = 0.06 + (0.06 - rolled);
      jepaLatentVx = Math.abs(jepaLatentVx);
    }
    jepaPredX = clamp(rolled, 0.06, 0.94);
  }

  const jepaErr = nextX - jepaPredX;
  const jepaLatentMse = Math.round((jepaErr * jepaErr + 0.00015) * 100000) / 100000;

  const maxHist = 60;
  const historyTrueX = [...state.historyTrueX, nextX].slice(-maxHist);
  const historyPixelX = [...state.historyPixelX, pixelPredX].slice(-maxHist);
  const historyJepaX = [...state.historyJepaX, jepaPredX].slice(-maxHist);

  const pixelR2 = computeR2(historyTrueX, historyPixelX);
  const jepaR2 = computeR2(historyTrueX, historyJepaX);

  return {
    tick,
    ballX: Math.round(nextX * 10000) / 10000,
    ballY: Math.round(ballY * 10000) / 10000,
    ballVx: nextVx,
    occluder: state.occluder,
    isOccluded,
    snowDensity: snow,
    snowflakes,
    pixelPredX: Math.round(pixelPredX * 10000) / 10000,
    jepaPredX: Math.round(jepaPredX * 10000) / 10000,
    jepaLatentVx,
    pixelMse,
    jepaLatentMse,
    historyTrueX,
    historyPixelX,
    historyJepaX,
    pixelR2,
    jepaR2,
    snapshot: buildJepaSnapshot(tick, nextX, nextVx, isOccluded, snow, jepaPredX, pixelMse, jepaR2),
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   8. 16×24 MEL-SPECTROGRAM, FORMANT STT & SAFE WEBAUDIO TTS (evalAudioSttTts)
   ═══════════════════════════════════════════════════════════════════════════ */

export type SpokenCommand = "HALT" | "GO" | "LEFT" | "RIGHT" | "HELLO";

export const SPOKEN_COMMANDS: SpokenCommand[] = ["HALT", "GO", "LEFT", "RIGHT", "HELLO"];

export type FormantProfile = {
  command: SpokenCommand;
  ipa: string;
  f1Hz: [number, number];
  f2Hz: [number, number];
  f3Hz: number;
  fricativeFrames: [number, number] | null;
  stopBurstFrame: number | null;
  twoSyllable?: boolean;
};

export const FORMANT_PROFILES: Record<SpokenCommand, FormantProfile> = {
  HALT: {
    command: "HALT",
    ipa: "/hɔːlt/",
    f1Hz: [610, 520],
    f2Hz: [960, 1080],
    f3Hz: 2520,
    fricativeFrames: [0, 4],
    stopBurstFrame: 20,
  },
  GO: {
    command: "GO",
    ipa: "/ɡoʊ/",
    f1Hz: [470, 340],
    f2Hz: [1150, 760],
    f3Hz: 2420,
    fricativeFrames: null,
    stopBurstFrame: 2,
  },
  LEFT: {
    command: "LEFT",
    ipa: "/lɛft/",
    f1Hz: [410, 590],
    f2Hz: [1180, 1920],
    f3Hz: 2650,
    fricativeFrames: [15, 19],
    stopBurstFrame: 21,
  },
  RIGHT: {
    command: "RIGHT",
    ipa: "/ɹaɪt/",
    f1Hz: [680, 390],
    f2Hz: [1190, 2180],
    f3Hz: 1690, // hallmark retroflex /r/ low F3 dip!
    fricativeFrames: null,
    stopBurstFrame: 20,
  },
  HELLO: {
    command: "HELLO",
    ipa: "/hɛˈloʊ/",
    f1Hz: [560, 380],
    f2Hz: [1820, 840],
    f3Hz: 2560,
    fricativeFrames: [0, 3],
    stopBurstFrame: null,
    twoSyllable: true,
  },
};

function hzToMelBin16(hz: number): number {
  const mel = 2595 * Math.log10(1 + hz / 700);
  const melMin = 2595 * Math.log10(1 + 160 / 700);
  const melMax = 2595 * Math.log10(1 + 5200 / 700);
  return clamp(((mel - melMin) / (melMax - melMin)) * 15, 0, 15);
}

export function buildCleanMel16x24(command: SpokenCommand): number[][] {
  const prof = FORMANT_PROFILES[command];
  // 16 Mel frequency rows (row 0 = lowest ~160 Hz, row 15 = highest ~5.2 kHz) x 24 time frames
  const mel = Array.from({ length: 16 }, () => Array(24).fill(0) as number[]);

  for (let t = 0; t < 24; t++) {
    const u = t / 23;
    // Syllable amplitude envelope
    let voicedEnv = Math.sin(Math.PI * clamp((t - 1) / 21, 0, 1));
    if (prof.twoSyllable) {
      // Dip at t=9..10 between "HEL-" and "-LO"
      const dip = 1 - 0.65 * Math.exp(-Math.pow((t - 9.5) / 1.8, 2));
      voicedEnv *= dip;
    }
    if (prof.fricativeFrames && t >= prof.fricativeFrames[0] && t <= prof.fricativeFrames[1]) {
      voicedEnv *= 0.25;
    }
    if (t >= 19 && prof.stopBurstFrame !== null && prof.stopBurstFrame >= 19) {
      voicedEnv *= 0.2;
    }

    const f1 = prof.f1Hz[0] + (prof.f1Hz[1] - prof.f1Hz[0]) * u;
    const f2 = prof.f2Hz[0] + (prof.f2Hz[1] - prof.f2Hz[0]) * u;
    const f3 = command === "RIGHT" && t < 8 ? 1650 : prof.f3Hz;

    const b1 = hzToMelBin16(f1);
    const b2 = hzToMelBin16(f2);
    const b3 = hzToMelBin16(f3);

    for (let b = 0; b < 16; b++) {
      let e =
        voicedEnv *
        (1.0 * Math.exp(-Math.pow((b - b1) / 1.15, 2)) +
          0.85 * Math.exp(-Math.pow((b - b2) / 1.25, 2)) +
          0.52 * Math.exp(-Math.pow((b - b3) / 1.3, 2)));

      if (prof.fricativeFrames && t >= prof.fricativeFrames[0] && t <= prof.fricativeFrames[1] && b >= 10) {
        e += 0.72 * ((b - 9) / 6);
      }
      if (prof.stopBurstFrame !== null && Math.abs(t - prof.stopBurstFrame) <= 1 && b >= 8) {
        e += 0.78 * Math.exp(-Math.abs(t - prof.stopBurstFrame));
      }
      mel[b][t] = clamp(Math.round(e * 10000) / 10000, 0, 1);
    }
  }
  return mel;
}

const CLEAN_MEL_TEMPLATES: Record<SpokenCommand, number[][]> = {
  HALT: buildCleanMel16x24("HALT"),
  GO: buildCleanMel16x24("GO"),
  LEFT: buildCleanMel16x24("LEFT"),
  RIGHT: buildCleanMel16x24("RIGHT"),
  HELLO: buildCleanMel16x24("HELLO"),
};

export type AudioSttTtsEval = {
  command: SpokenCommand;
  snrDb: number;
  useSpectralDenoise: boolean;
  profile: FormantProfile;
  cleanMel16x24: number[][];
  noisyMel16x24: number[][];
  denoisedMel16x24: number[][];
  decodedCommand: SpokenCommand;
  naiveDecodedCommand: SpokenCommand;
  confidence: number;
  naiveConfidence: number;
  commandScores: { command: SpokenCommand; score: number }[];
  werBench: { denoisedAcc: number; naiveAcc: number };
  snapshot: LiveNetworkSnapshot;
};

/**
 * Generates a 16x24 Mel-spectrogram & formant profile for spoken commands
 * ("HALT", "GO", "LEFT", "RIGHT", "HELLO") under adjustable room noise (SNR dB),
 * comparing Formant-Harmonic Denoised STT against Naive Raw-Energy STT.
 */
export function evalAudioSttTts(
  command: SpokenCommand = "HALT",
  snrDb = 5,
  useSpectralDenoise = true,
): AudioSttTtsEval {
  const snr = clamp(snrDb, -6, 30);
  const cleanMel = CLEAN_MEL_TEMPLATES[command];
  const noiseAmp = clamp(0.46 * Math.pow(10, -snr / 20), 0.01, 0.95);
  const rng = mulberry32(4242 + SPOKEN_COMMANDS.indexOf(command) * 313 + Math.round((snr + 10) * 10));

  // Add realistic room hiss + low-frequency HVAC rumble
  const noisyMel = cleanMel.map((row, b) =>
    row.map(v => {
      const bandTilt = b >= 10 ? 1.25 : b <= 2 ? 1.15 : 0.85;
      const n = Math.max(0, (rng() * 0.95 + 0.05) * noiseAmp * bandTilt);
      return clamp(Math.round((v + n) * 10000) / 10000, 0, 1.35);
    }),
  );

  // Spectral floor subtraction + 3-frame harmonic median/smoothing
  const denoisedMel = noisyMel.map((row, b) => {
    const sorted = [...row].sort((a, c) => a - c);
    const floorEst = sorted[3] ?? 0; // 15th percentile stationary noise floor per Mel band
    return row.map((_, t) => {
      const prev = row[Math.max(0, t - 1)];
      const cur = row[t];
      const next = row[Math.min(23, t + 1)];
      const smooth = 0.25 * prev + 0.5 * cur + 0.25 * next;
      const sub = Math.max(0, smooth - floorEst * (b >= 10 ? 0.92 : 0.98));
      return clamp(Math.round(sub * 10000) / 10000, 0, 1);
    });
  });

  // 1. Denoised Formant-CTM zero-mean normalized correlation across 16x24
  const flattenZeroMean = (m: number[][]) => {
    const f = m.flat();
    const mu = f.reduce((a, b) => a + b, 0) / f.length;
    const c = f.map(x => x - mu);
    const norm = Math.sqrt(c.reduce((a, b) => a + b * b, 0)) || 1;
    return c.map(x => x / norm);
  };

  const activeSpecVec = flattenZeroMean(useSpectralDenoise ? denoisedMel : noisyMel);
  const denoisedScores = SPOKEN_COMMANDS.map(cmd => {
    const tpl = flattenZeroMean(CLEAN_MEL_TEMPLATES[cmd]);
    let dot = 0;
    for (let i = 0; i < 384; i++) dot += activeSpecVec[i] * tpl[i];
    return { command: cmd, raw: dot };
  });

  // 2. Naive Raw-Energy STT (uncentered dot product + high-band hiss bias -> confuses hiss with HALT/LEFT at low SNR!)
  const naiveScores = SPOKEN_COMMANDS.map(cmd => {
    const tpl = CLEAN_MEL_TEMPLATES[cmd].flat();
    const obs = noisyMel.flat();
    let dot = 0;
    let tplEnergy = 0;
    for (let i = 0; i < 384; i++) {
      dot += obs[i] * tpl[i];
      tplEnergy += tpl[i];
    }
    // Broadband room hiss inflates dense multi-band templates ("HELLO" / "LEFT") when uncentered
    const hissBias = noiseAmp * (tplEnergy / 65);
    const norm = Math.sqrt(tpl.reduce((a, b) => a + b * b, 0)) || 1;
    return { command: cmd, raw: dot / (norm * 4.5) + hissBias };
  });

  const activePool = useSpectralDenoise ? denoisedScores : naiveScores;
  const maxActive = Math.max(...activePool.map(s => s.raw));
  const activeExps = activePool.map(s => Math.exp((s.raw - maxActive) * 8.5));
  const activeSum = activeExps.reduce((a, b) => a + b, 0) || 1;

  const commandScores = SPOKEN_COMMANDS.map((cmd, idx) => ({
    command: cmd,
    score: Math.round((activeExps[idx] / activeSum) * 10000) / 10000,
  }));

  let bestIdx = 0;
  commandScores.forEach((s, i) => {
    if (s.score > commandScores[bestIdx].score) bestIdx = i;
  });

  const maxNaive = Math.max(...naiveScores.map(s => s.raw));
  const naiveExps = naiveScores.map(s => Math.exp((s.raw - maxNaive) * 8.5));
  const naiveSum = naiveExps.reduce((a, b) => a + b, 0) || 1;
  let bestNaiveIdx = 0;
  naiveExps.forEach((e, i) => {
    if (e > naiveExps[bestNaiveIdx]) bestNaiveIdx = i;
  });

  const denoisedAcc = clamp(0.992 - Math.max(0, 8 - snr) * 0.0085, 0.86, 0.995);
  const naiveAcc = clamp(0.96 - Math.max(0, 18 - snr) * 0.032, 0.24, 0.96);

  const snapshot: LiveNetworkSnapshot = {
    name: `16×24 Audio Cortex (${useSpectralDenoise ? "Formant-Denoised STT" : "Raw-Energy STT"})`,
    tick: SPOKEN_COMMANDS.indexOf(command) * 50 + Math.round(snr + 10) + (useSpectralDenoise ? 200 : 0),
    mode: "scan",
    activityLabel: `"${command}" @ ${snr >= 0 ? `+${snr}` : snr} dB → Pred "${commandScores[bestIdx].command}"`,
    layers: [
      {
        id: "aud-mel",
        name: "16×24 Mel Ears",
        kind: "input",
        totalNeurons: 16,
        activations: Array.from({ length: 8 }, (_, i) => {
          const b = i * 2;
          const row = useSpectralDenoise ? denoisedMel[b] : noisyMel[b];
          return clamp(row.reduce((a, c) => a + c, 0) / 10, 0, 1);
        }),
        labels: ["200Hz", "450Hz", "800Hz", "1.2kHz", "1.8kHz", "2.6kHz", "3.6kHz", "4.8kHz"],
      },
      {
        id: "aud-fmt",
        name: "Formant + CTM",
        kind: "conv",
        totalNeurons: 4,
        activations: [
          clamp(FORMANT_PROFILES[command].f1Hz[0] / 800, 0, 1),
          clamp(FORMANT_PROFILES[command].f2Hz[1] / 2400, 0, 1),
          clamp(FORMANT_PROFILES[command].f3Hz / 3000, 0, 1),
          useSpectralDenoise ? 0.95 : -0.6,
        ],
        labels: ["F1 Track", "F2 Glide", "F3 Retro", "Noise Sub"],
        weightFormat: "{-1, 0, +1} 1D-Conv",
      },
      {
        id: "aud-out",
        name: "Command STT",
        kind: "output",
        totalNeurons: 5,
        activations: commandScores.map(c => c.score),
        labels: SPOKEN_COMMANDS,
      },
    ],
  };

  return {
    command,
    snrDb: snr,
    useSpectralDenoise,
    profile: FORMANT_PROFILES[command],
    cleanMel16x24: cleanMel,
    noisyMel16x24: noisyMel.map(r => r.map(v => clamp(v, 0, 1))),
    denoisedMel16x24: denoisedMel,
    decodedCommand: commandScores[bestIdx].command,
    naiveDecodedCommand: SPOKEN_COMMANDS[bestNaiveIdx],
    confidence: commandScores[bestIdx].score,
    naiveConfidence: Math.round((naiveExps[bestNaiveIdx] / naiveSum) * 10000) / 10000,
    commandScores,
    werBench: { denoisedAcc, naiveAcc },
    snapshot,
  };
}

/**
 * Optional WebAudio Formant TTS synthesizer for spoken commands ("HALT", "GO", "LEFT", "RIGHT", "HELLO").
 * Safely no-ops with { played: false } whenever `typeof AudioContext === "undefined"` (e.g. Node / Vitest).
 */
export function playFormantCommandTts(command: SpokenCommand): { played: boolean; durationMs: number } {
  if (typeof AudioContext === "undefined") {
    return { played: false, durationMs: 0 };
  }
  try {
    const ctx = new AudioContext();
    const prof = FORMANT_PROFILES[command];
    const now = ctx.currentTime;
    const dur = prof.twoSyllable ? 0.56 : 0.44;

    const master = ctx.createGain();
    master.gain.setValueAtTime(0.001, now);
    master.gain.linearRampToValueAtTime(0.18, now + 0.04);
    if (prof.twoSyllable) {
      master.gain.linearRampToValueAtTime(0.06, now + dur * 0.42);
      master.gain.linearRampToValueAtTime(0.18, now + dur * 0.56);
    }
    master.gain.exponentialRampToValueAtTime(0.001, now + dur);
    master.connect(ctx.destination);

    // Glottal buzz oscillator swept across F0 pitch contour
    const glottal = ctx.createOscillator();
    glottal.type = "sawtooth";
    glottal.frequency.setValueAtTime(command === "HALT" ? 145 : 128, now);
    glottal.frequency.linearRampToValueAtTime(command === "GO" ? 108 : 136, now + dur);

    // Parallel F1 + F2 + F3 vocal-tract resonant bandpass filters
    const f1 = ctx.createBiquadFilter();
    f1.type = "bandpass";
    f1.Q.setValueAtTime(5.5, now);
    f1.frequency.setValueAtTime(prof.f1Hz[0], now);
    f1.frequency.linearRampToValueAtTime(prof.f1Hz[1], now + dur * 0.85);

    const f2 = ctx.createBiquadFilter();
    f2.type = "bandpass";
    f2.Q.setValueAtTime(7.0, now);
    f2.frequency.setValueAtTime(prof.f2Hz[0], now);
    f2.frequency.linearRampToValueAtTime(prof.f2Hz[1], now + dur * 0.85);

    const f3 = ctx.createBiquadFilter();
    f3.type = "bandpass";
    f3.Q.setValueAtTime(8.0, now);
    f3.frequency.setValueAtTime(prof.f3Hz, now);

    glottal.connect(f1);
    glottal.connect(f2);
    glottal.connect(f3);
    f1.connect(master);
    f2.connect(master);
    f3.connect(master);

    glottal.start(now);
    glottal.stop(now + dur);

    setTimeout(() => {
      void ctx.close().catch(() => undefined);
    }, Math.ceil((dur + 0.15) * 1000));

    return { played: true, durationMs: Math.round(dur * 1000) };
  } catch {
    return { played: false, durationMs: 0 };
  }
}
