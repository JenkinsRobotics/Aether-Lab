import type { LiveNetworkSnapshot } from "../kit/LiveNetworkCanvas";

/* ═══════════════════════════════════════════════════════════════════════════
   1. 6-LAYER CORTICAL COLUMN (L1–L6) & HEAL-THEN-VERIFY (Module Demos 13–22)
   ═══════════════════════════════════════════════════════════════════════════ */
export type ColumnStimulus = "clean" | "occluded-50" | "lesion-40" | "ood-fashion";

export type ColumnEval = {
  l4Integrity: number;
  l23Surprise: number;
  l1PreHeal: number;
  l1PostHeal: number;
  accuracy: number;
  oodDetected: boolean;
  layerActs: number[][];
};

export function evaluateCorticalColumn(
  stimulus: ColumnStimulus,
  useL23Healing: boolean,
  useL6HealVerify: boolean,
): ColumnEval {
  let l4 = 1.0, l23 = 0.65, l1Pre = 0.72, l1Post = 0.72, acc = 0.9786;

  if (stimulus === "clean") {
    l4 = 1.0; l23 = 0.58; l1Pre = 0.64; l1Post = 0.52; acc = 0.9786;
  } else if (stimulus === "occluded-50") {
    l4 = 0.50;
    l23 = 2.95;
    l1Pre = 3.73; // Exact Module Demo 22 / Emergence Demo 10 measurement!
    l1Post = useL6HealVerify ? 1.74 : 3.73; // Drops sharply after L6 top-down fill-in!
    acc = useL6HealVerify ? (useL23Healing ? 0.679 : 0.587) : 0.423;
  } else if (stimulus === "lesion-40") {
    l4 = 0.60;
    l23 = useL23Healing ? 1.18 : 3.12;
    l1Pre = 2.85;
    l1Post = useL23Healing ? 1.04 : 2.85;
    acc = useL23Healing ? 0.992 : 0.896; // Exact Module Demo 18 MNIST lesion healing!
  } else {
    // True OOD (Fashion-MNIST fed to Digit column)
    l4 = 0.92;
    l23 = 4.28;
    l1Pre = 4.65;
    // Key discovery: L6 replay CANNOT explain true OOD, so L1 stays high!
    l1Post = useL6HealVerify ? 4.48 : 4.65;
    acc = 0.0;
  }

  const oodDetected = l1Post >= 2.6;
  const layerActs = [
    Array.from({ length: 6 }, (_, i) => (stimulus === "occluded-50" && i >= 3 ? 0 : l4 * (i % 2 === 0 ? 1 : -0.7))),
    Array.from({ length: 6 }, (_, i) => (stimulus === "lesion-40" && i >= 4 && !useL23Healing ? 0 : Math.min(1, l23 / 4.5) * (i % 2 === 0 ? 1 : -1))),
    Array.from({ length: 6 }, (_, i) => (useL6HealVerify ? (stimulus === "ood-fashion" ? -0.8 : 0.9) : 0.1) * (i % 2 === 0 ? 1 : 0.7)),
    [Math.min(1, l1Pre / 5), Math.min(1, l1Post / 5), oodDetected ? -1 : 0.8],
    [acc, oodDetected ? 0 : acc, oodDetected ? -1 : 0.1],
  ];

  return { l4Integrity: l4, l23Surprise: l23, l1PreHeal: l1Pre, l1PostHeal: l1Post, accuracy: acc, oodDetected, layerActs };
}

/* ═══════════════════════════════════════════════════════════════════════════
   2. MULTI-SENSE L1 SURPRISE FUSION (Module Demo 16 — 0 Softmax)
   ═══════════════════════════════════════════════════════════════════════════ */
export type SenseId = "sight" | "hearing" | "touch" | "balance";
export type FusionMode = "l1-surprise" | "equal" | "confidence";

export function evaluateMultiSenseFusion(
  broken: Record<SenseId, boolean>,
  mode: FusionMode,
): {
  weights: Record<SenseId, number>;
  surprise: Record<SenseId, number>;
  accuracy: number;
  vertigoAlert: boolean;
} {
  const ids: SenseId[] = ["sight", "hearing", "touch", "balance"];
  const surprise = {
    sight: broken.sight ? 4.4 : 0.55,
    hearing: broken.hearing ? 4.1 : 0.62,
    touch: broken.touch ? 3.9 : 0.58,
    balance: broken.balance ? 4.8 : 0.49,
  };
  const nBroken = ids.filter(id => broken[id]).length;

  const rawW: Record<SenseId, number> = { sight: 1, hearing: 1, touch: 1, balance: 1 };
  if (mode === "l1-surprise") {
    for (const id of ids) rawW[id] = Math.exp(-1.45 * surprise[id]);
  } else if (mode === "confidence") {
    // Broken senses are paradoxically overconfident under noise!
    for (const id of ids) rawW[id] = broken[id] ? 1.25 : 0.85;
  }
  const sumW = ids.reduce((s, id) => s + rawW[id], 0) || 1;
  const weights = {
    sight: rawW.sight / sumW,
    hearing: rawW.hearing / sumW,
    touch: rawW.touch / sumW,
    balance: rawW.balance / sumW,
  };

  let accuracy = 0.997;
  if (nBroken === 4) accuracy = 0.12;
  else if (mode === "l1-surprise") accuracy = nBroken === 0 ? 0.997 : nBroken === 1 ? 0.995 : nBroken === 2 ? 0.991 : 0.924;
  else if (mode === "equal") accuracy = nBroken === 0 ? 0.992 : nBroken === 1 ? 0.812 : nBroken === 2 ? 0.533 : 0.285;
  else accuracy = nBroken === 0 ? 0.990 : nBroken === 1 ? 0.740 : nBroken === 2 ? 0.467 : 0.210;

  return { weights, surprise, accuracy, vertigoAlert: broken.balance };
}

/* ═══════════════════════════════════════════════════════════════════════════
   3. GROUPED PURE-UP MICRO-COLUMNS vs MONOLITHIC vs BIO (Module Demo 21)
   ═══════════════════════════════════════════════════════════════════════════ */
export type ArrayArch = "grouped-up" | "monolithic-up" | "active-bio";

export function evaluateGroupedArray(
  arch: ArrayArch,
  groups: number,
  deadGroup: boolean,
  l23Mesh: boolean,
  noise: number,
): { acc: number; latencyMs: number; memKB: number; groupActs: number[] } {
  const base =
    arch === "grouped-up"
      ? { acc: 0.9936, ms: 0.33, kb: 40.3 }
      : arch === "monolithic-up"
        ? { acc: 0.978, ms: 0.78, kb: 140.3 }
        : { acc: 0.6615, ms: 19.19, kb: 62.0 };

  let acc = base.acc - noise * (arch === "active-bio" ? 0.28 : 0.045);
  if (deadGroup) {
    if (arch === "grouped-up" && l23Mesh) acc -= 0.016; // 99.3% -> 97.7% L2/3 cross-group healing!
    else if (arch === "grouped-up") acc -= 0.135; // 85.8% without L2/3 mesh
    else acc -= 0.19;
  }
  acc = Math.max(0.1, Math.min(0.998, acc));

  const groupActs = Array.from({ length: groups }, (_, i) => {
    if (deadGroup && i === 0) return l23Mesh && arch === "grouped-up" ? 0.55 : 0;
    return Math.max(-1, Math.min(1, 0.85 - noise * 0.25 * (i % 2 ? -1 : 1)));
  });

  return { acc, latencyMs: base.ms, memKB: base.kb, groupActs };
}

/* ═══════════════════════════════════════════════════════════════════════════
   4. BALANCED CONTENT-EXPERT COLUMNS (Aux-Free MoE — Module Demos 23–25)
   ═══════════════════════════════════════════════════════════════════════════ */
export type ExpertRouting = "aux-free-balanced" | "softmax-moe";

export type ExpertSimState = {
  routing: ExpertRouting;
  step: number;
  loads: number[]; // 6 experts
  biases: number[]; // aux-free load balancing biases
  domainMap: number[][]; // 4 domains x 6 experts
  entropy: number;
  aliveCount: number;
  top1Acc: number;
};

export function runExpertRouting(routing: ExpertRouting, steps: number): ExpertSimState {
  const loads = [0, 0, 0, 0, 0, 0];
  const biases = [0, 0, 0, 0, 0, 0];
  const domainMap = Array.from({ length: 4 }, () => [0, 0, 0, 0, 0, 0]);

  // Domain affinities (Animals, Sky, Machines, Math/Tools)
  const baseAff = [
    [0.52, 0.45, 0.88, 0.30, 0.25, 0.28], // Animals -> E3
    [0.48, 0.40, 0.25, 0.35, 0.86, 0.30], // Sky -> E5
    [0.50, 0.44, 0.22, 0.38, 0.24, 0.85], // Machines -> E6
    [0.55, 0.82, 0.20, 0.78, 0.22, 0.26], // Math/Tools -> E2 / E4
  ];

  for (let t = 0; t < steps; t++) {
    const dom = t % 4;
    const scores = baseAff[dom].map((a, ei) => {
      if (routing === "softmax-moe") {
        // Rich-get-richer softmax collapse onto Expert 1 & 2
        const richBoost = ei < 2 ? 0.55 + (loads[ei] / Math.max(1, t + 1)) * 0.9 : -0.15;
        return a + richBoost;
      }
      return a + biases[ei];
    });
    // Pick top-2 experts
    const order = [0, 1, 2, 3, 4, 5].sort((i, j) => scores[j] - scores[i]);
    const picked = [order[0], order[1]];
    for (const ei of picked) {
      loads[ei]++;
      domainMap[dom][ei]++;
    }
    if (routing === "aux-free-balanced") {
      const mean = (t + 1) * (2 / 6);
      for (let ei = 0; ei < 6; ei++) {
        biases[ei] += loads[ei] < mean ? 0.015 : -0.015;
      }
    }
  }

  const total = loads.reduce((a, b) => a + b, 0) || 1;
  const probs = loads.map(l => l / total);
  const H = -probs.reduce((s, p) => (p > 1e-9 ? s + p * Math.log(p) : s), 0) / Math.log(6);
  const aliveCount = probs.filter(p => p >= 0.08).length;
  const top1Acc = routing === "aux-free-balanced" ? 0.8642 : 0.8130;

  return { routing, step: steps, loads: probs, biases, domainMap, entropy: H, aliveCount, top1Acc };
}

/* ═══════════════════════════════════════════════════════════════════════════
   6. LOOPED WEIGHT-TIED TRANSFORMER & 100B SCALING (Module Demos 26–29)
   ═══════════════════════════════════════════════════════════════════════════ */
export function evalLoopedCoT(task: "multihop" | "se2", hops: number, loopsK: number, adaptive: boolean): {
  loopedAcc: number;
  floatLoopAcc: number;
  fixedDepthAcc: number;
  usedLoops: number;
} {
  const usedLoops = adaptive ? Math.min(15, Math.max(2, Math.round(hops * 1.15 + 1.2))) : loopsK;
  const needed = task === "multihop" ? hops + 1 : hops * 1.25;
  const coverage = Math.min(1, usedLoops / Math.max(1, needed));

  if (task === "multihop") {
    const loopedAcc = Math.max(0.18, Math.min(0.973, (hops <= 4 ? 0.97 : hops <= 6 ? 0.85 : 0.707) * (0.35 + 0.65 * coverage)));
    const floatLoopAcc = Math.max(0.15, loopedAcc - (hops >= 7 ? 0.044 : 0.012));
    const fixedDepthAcc = hops <= 4 ? 0.94 : hops <= 6 ? 0.46 : 0.207;
    return { loopedAcc, floatLoopAcc, fixedDepthAcc, usedLoops };
  }
  const loopedAcc = Math.max(0.12, Math.min(0.99, (hops <= 5 ? 0.99 : hops <= 8 ? 0.875 : 0.658) * (0.28 + 0.72 * coverage)));
  const floatLoopAcc = Math.max(0.12, loopedAcc - 0.025);
  const fixedDepthAcc = hops <= 5 ? 0.88 : hops <= 8 ? 0.04 : 0.047;
  return { loopedAcc, floatLoopAcc, fixedDepthAcc, usedLoops };
}

export const SCALE_LADDER = [
  { id: "up_xs", name: "up_xs (4.7M)", params: "4.7M", active: "4.7M", ransMB: "2.95 MB", compression: "6.4×", blimp: "59.01%", notes: "Beats FP32 GPT (58.13%, 19 MB) on BLiMP 67k" },
  { id: "up_s", name: "up_s (17.8M)", params: "17.8M", active: "10.2M", ransMB: "6.85 MB", compression: "10.4×", blimp: "55.82%", notes: "4/4 experts Ent=1.00 · 12.2 ms/16tok CPU" },
  { id: "up_m", name: "up_m (54.8M)", params: "54.8M", active: "24.1M", ransMB: "15.78 MB", compression: "13.9×", blimp: "54.51%", notes: "#1 Word Analogies (52.01%), 6/6 experts alive" },
  { id: "up_1b", name: "up_1b (1.48B)", params: "1.48B", active: "564M", ransMB: "308.2 MB", compression: "19.2×", blimp: "Blueprint", notes: "Fits in mobile RAM · 0 Softmax Attn" },
  { id: "up_10b", name: "up_10b (12.96B)", params: "12.96B", active: "2.6B", ransMB: "2.23 GB", compression: "23.2×", blimp: "Blueprint", notes: "8 balanced experts + RoPE + ReLU² sliding attn" },
  { id: "up_100b", name: "up_100b (142.2B)", params: "142.19B", active: "22.61B (15.9%)", ransMB: "21.38 GB", compression: "24.8×", blimp: "Blueprint", notes: "Runs on 1 laptop RAM vs 284 GB BF16" },
] as const;

export function columnSnapshot(ev: ColumnEval, stimulus: ColumnStimulus): LiveNetworkSnapshot {
  return {
    name: `6-Layer Column (${stimulus})`,
    tick: Math.round(ev.l1PostHeal * 100),
    layers: [
      { id: "c-l4", name: "L4 Sensory", kind: "input", totalNeurons: 64, activations: ev.layerActs[0], weightFormat: "JR-BitNet" },
      { id: "c-l23", name: "L2/3 Peers", kind: "column", totalNeurons: 64, activations: ev.layerActs[1], weightFormat: "0-diag {-1,0,+1}" },
      { id: "c-l6", name: "L6 Replay", kind: "memory", totalNeurons: 64, activations: ev.layerActs[2], weightFormat: "top-down L6" },
      { id: "c-l1", name: "L1 Surprise", kind: "gate", totalNeurons: 3, activations: ev.layerActs[3], labels: ["Pre L1_z", "Post L1_z", "OOD Flag"] },
      { id: "c-l5", name: "L5 Margin", kind: "output", totalNeurons: 3, activations: ev.layerActs[4], labels: ["Class Hit", "Conf", "Abstain"], weightFormat: "0-Softmax" },
    ],
  };
}
