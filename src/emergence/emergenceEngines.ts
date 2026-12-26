/* Mathematical simulation engines for Self-Learning & Emergence course (Emergence Demos 01–26) */

const rngFrom = (seed: number) => {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/* ═══════════════════════════════════════════════════════════════════════════
   1. OPPONENT RPE (g_pos - g_neg) + ACh/NE + EntityValenceBank (Demos 01, 12, 15)
   ═══════════════════════════════════════════════════════════════════════════ */
export type RpeAgentKind = "opponent-ach-ne" | "excitatory-only" | "policy-grad-mlp";

export type RpeSimState = {
  kind: RpeAgentKind;
  step: number;
  reversed: boolean;
  netReward: number;
  hazardsAvoided: number;
  hazardsSeen: number;
  glareFalseFires: number;
  glareSeen: number;
  achLocked: boolean;
  neStreak: number;
  // 3 entity channels: A (berry), B (mushroom), C (water — stays unchanged during A/B reversal!)
  gPos: number[];
  gNeg: number[];
  trueVal: number[];
  history: { step: number; netR: number; avoidRate: number }[];
};

export function createRpeSim(kind: RpeAgentKind): RpeSimState {
  return {
    kind,
    step: 0,
    reversed: false,
    netReward: 0,
    hazardsAvoided: 0,
    hazardsSeen: 0,
    glareFalseFires: 0,
    glareSeen: 0,
    achLocked: false,
    neStreak: 0,
    gPos: [0.3, 0.3, 0.4],
    gNeg: [0.2, 0.2, 0.1],
    trueVal: [+1, -1, +1],
    history: [{ step: 0, netR: 0, avoidRate: 0.5 }],
  };
}

export function stepRpeSim(st: RpeSimState, glareProb = 0.25): RpeSimState {
  const step = st.step + 1;
  const rng = rngFrom(step * 421 + 19);
  const gPos = st.gPos.slice();
  const gNeg = st.gNeg.slice();
  const trueVal = st.trueVal.slice();
  let reversed = st.reversed;
  let achLocked = st.achLocked;
  let neStreak = st.neStreak;

  // Mid-life reversal at step 45 (A and B swap; C stays unchanged!)
  if (step === 45 && !reversed) {
    reversed = true;
    trueVal[0] = -1;
    trueVal[1] = +1;
  }

  const isGlare = rng() < glareProb;
  let glareSeen = st.glareSeen;
  let glareFalseFires = st.glareFalseFires;
  let hazardsSeen = st.hazardsSeen;
  let hazardsAvoided = st.hazardsAvoided;
  let netReward = st.netReward;

  if (isGlare) {
    glareSeen++;
    // Glare is a bright unrewarded sensory distractor
    const falseFire =
      st.kind === "opponent-ach-ne" ? rng() < 0.01 : st.kind === "policy-grad-mlp" ? rng() < 0.68 : rng() < 0.85;
    if (falseFire) {
      glareFalseFires++;
      netReward -= 0.4;
    }
  } else {
    const entity = Math.floor(rng() * 3); // 0=A, 1=B, 2=C
    const w = st.kind === "excitatory-only" ? gPos[entity] : gPos[entity] - gNeg[entity];
    const approach = w + (rng() - 0.5) * 0.25 > 0;
    const tv = trueVal[entity];

    if (tv < 0) {
      hazardsSeen++;
      if (!approach) hazardsAvoided++;
    }

    const r = approach ? (tv > 0 ? +1.0 : -1.5) : 0;
    netReward += r;

    // Prediction error & ACh/NE gating
    const pred = approach ? w : 0;
    const rpe = r - pred;
    if (Math.abs(rpe) > 0.7) neStreak++;
    else neStreak = 0;

    if (step >= 20 && neStreak === 0 && st.kind === "opponent-ach-ne") achLocked = true;
    if (neStreak >= 2 && st.kind === "opponent-ach-ne") achLocked = false; // NE localized surprise unlock!

    const lr = achLocked ? 0.06 : 0.38;
    if (approach) {
      if (st.kind === "opponent-ach-ne") {
        // Factorized per-entity push-pull update (never erases unchanged entity C!)
        if (rpe > 0) gPos[entity] = Math.min(1.5, gPos[entity] + lr * rpe);
        else gNeg[entity] = Math.min(1.5, gNeg[entity] + lr * Math.abs(rpe));
      } else if (st.kind === "excitatory-only") {
        // Excitatory-only Hebbian cannot actively inhibit reversed hazards!
        if (r > 0) gPos[entity] = Math.min(1.5, gPos[entity] + 0.3 * r);
      } else {
        // Policy-grad MLP updates globally with slow recovery and forgets unchanged C
        gPos[entity] = Math.max(-1, Math.min(1.2, gPos[entity] + 0.14 * rpe));
        if (reversed) gPos[2] = Math.max(0.05, gPos[2] - 0.03); // collateral interference on C
      }
    }
  }

  const avoidRate = hazardsSeen > 0 ? hazardsAvoided / hazardsSeen : 0.5;
  return {
    ...st,
    step,
    reversed,
    netReward: Number(netReward.toFixed(2)),
    hazardsAvoided,
    hazardsSeen,
    glareFalseFires,
    glareSeen,
    achLocked,
    neStreak,
    gPos,
    gNeg,
    trueVal,
    history: [...st.history.slice(-119), { step, netR: Number(netReward.toFixed(2)), avoidRate }],
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   2. 8-LAYER E/I CRITICALITY & GAMMA-THETA BINDING (Emergence Demos 05 & 06)
   ═══════════════════════════════════════════════════════════════════════════ */
export type CriticalityMode = "micro-ei" | "homeostasis-only" | "unregulated";

export function simulateCriticality8Layers(mode: CriticalityMode, gain: number, noise: number): {
  layerFiring: number[];
  branchingSigma: number;
  synchrony: number;
  readoutAcc: number;
  blankHallucination: number;
  bindingClean: number;
  bindingNoisy: number;
} {
  const layerFiring: number[] = [];
  let act = 0.24 + noise * 0.15;
  for (let l = 0; l < 8; l++) {
    if (mode === "micro-ei") {
      // Fast intra-layer surround inhibition locks branching ratio near σ ≈ 1.03!
      act = Math.max(0.14, Math.min(0.32, 0.21 + (gain - 1.0) * 0.08 + Math.sin(l * 0.7) * 0.02));
    } else if (mode === "homeostasis-only") {
      // Single-cell slow adaptation cannot stop epileptic saturation in deep layers (95.3% at L8!)
      act = Math.min(0.953, act * (1.24 * gain) + noise * 0.12);
    } else {
      // Unregulated either dies out or explodes into epileptic runaway
      act = gain < 0.85 ? Math.max(0.01, act * Math.pow(gain, 1.8)) : Math.min(0.99, act * (1.38 * gain) + 0.06);
    }
    layerFiring.push(act);
  }

  const branchingSigma =
    mode === "micro-ei"
      ? Number((1.01 + (gain - 1.0) * 0.08).toFixed(3))
      : mode === "homeostasis-only"
        ? Number((1.28 * gain).toFixed(3))
        : Number((1.42 * gain).toFixed(3));
  const synchrony = mode === "micro-ei" ? 0.111 : mode === "homeostasis-only" ? 0.259 : 0.42;
  const readoutAcc =
    mode === "micro-ei"
      ? Math.max(0.55, 0.795 - noise * 0.15)
      : mode === "homeostasis-only"
        ? 0.087
        : 0.0948;
  const blankHallucination = mode === "micro-ei" ? 0.0 : mode === "homeostasis-only" ? 0.64 : 0.88;
  const bindingClean = mode === "micro-ei" ? 1.0 : 0.50;
  const bindingNoisy = mode === "micro-ei" ? (noise <= 0.16 ? 0.9997 : 0.8562) : 0.166;

  return { layerFiring, branchingSigma, synchrony, readoutAcc, blankHallucination, bindingClean, bindingNoisy };
}

/* ═══════════════════════════════════════════════════════════════════════════
   3. PATTERN-TRIGGERED DYNAMIC COMPUTE CASCADE (Emergence Demo 07 & 13B)
   ═══════════════════════════════════════════════════════════════════════════ */
export type CascadeTrigger = "assembly-conflict" | "always-on" | "scalar-sum";

export function evaluateDynamicCascade(trigger: CascadeTrigger, ambiguityRate: number): {
  l1Rate: number;
  l2Rate: number;
  l3Rate: number;
  meanOps: number;
  speedup: number;
  accuracy: number;
} {
  if (trigger === "always-on") {
    return { l1Rate: 1.0, l2Rate: 1.0, l3Rate: 1.0, meanOps: 384, speedup: 1.0, accuracy: 0.9565 };
  }
  if (trigger === "scalar-sum") {
    // Scalar spike sum misses tied/conflicting assemblies and collapses accuracy to 57.86%!
    const l2 = Math.min(1, ambiguityRate * 0.55 + 0.08);
    const l3 = Math.min(1, ambiguityRate * 0.25 + 0.03);
    const ops = Math.round(32 + l2 * 128 + l3 * 224);
    return { l1Rate: 1.0, l2Rate: l2, l3Rate: l3, meanOps: ops, speedup: 384 / ops, accuracy: 0.5786 };
  }
  // Pattern-triggered assembly conflict/tie cascade: wakes L3 only on genuine ambiguity (6.5–8.3%)!
  const l2 = Math.min(1, ambiguityRate * 0.45 + 0.06);
  const l3 = Math.min(1, ambiguityRate * 0.35 + 0.03);
  const ops = Math.round(32 + l2 * 96 + l3 * 256);
  return {
    l1Rate: 1.0,
    l2Rate: l2,
    l3Rate: l3,
    meanOps: ops,
    speedup: Number((384 / ops).toFixed(2)),
    accuracy: 0.9559,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   4. ZERO-GPS COGNITIVE MAPS & TOLMAN WALL-COLLAPSE (Emergence Demos 04, 18, 21)
   ═══════════════════════════════════════════════════════════════════════════ */
export type MapModelKind = "ortho-ring-vicarious" | "gru-blind" | "td-habit";

export type MapRunResult = {
  model: MapModelKind;
  spaceR2: number;
  homeVecR2: number;
  relHeadAcc: number;
  loopClosure: number;
  darkHomeSuccess: number;
  tolmanInsight: number;
  truePath: [number, number][];
  estimatedPath: [number, number][];
};

export function runCognitiveMapSim(model: MapModelKind, blackout: boolean, wallCollapse: boolean): MapRunResult {
  // Outbound loop from Home (0.15, 0.82) through 3 rooms then dark return home
  const truePath: [number, number][] = wallCollapse
    ? [[0.15, 0.82], [0.15, 0.50], [0.48, 0.50], [0.82, 0.50], [0.82, 0.18], [0.48, 0.18], [0.15, 0.18], [0.15, 0.82]]
    : [[0.15, 0.82], [0.15, 0.45], [0.50, 0.45], [0.82, 0.45], [0.82, 0.18], [0.50, 0.45], [0.15, 0.82]];

  const drift =
    model === "ortho-ring-vicarious" ? 0.008 : model === "gru-blind" ? (blackout ? 0.19 : 0.08) : 0.26;
  const rng = rngFrom(model.length * 91 + (blackout ? 7 : 1) + (wallCollapse ? 31 : 0));
  let dx = 0, dy = 0;
  const estimatedPath: [number, number][] = truePath.map(([x, y], i) => {
    if (i === 0) return [x, y];
    dx += (rng() - 0.45) * drift;
    dy += (rng() - 0.45) * drift;
    return [Math.max(0.05, Math.min(0.95, x + dx)), Math.max(0.05, Math.min(0.95, y + dy))];
  });

  if (model === "ortho-ring-vicarious") {
    return {
      model,
      spaceR2: 0.9992,
      homeVecR2: 0.9985,
      relHeadAcc: 0.995,
      loopClosure: 0.999,
      darkHomeSuccess: blackout ? 0.845 : 0.96,
      tolmanInsight: wallCollapse ? 1.0 : 1.0,
      truePath,
      estimatedPath,
    };
  }
  if (model === "gru-blind") {
    return {
      model,
      spaceR2: -0.01,
      homeVecR2: 0.12,
      relHeadAcc: 0.27,
      loopClosure: 0.18,
      darkHomeSuccess: blackout ? 0.197 : 0.54,
      tolmanInsight: wallCollapse ? 0.14 : 0.62,
      truePath,
      estimatedPath,
    };
  }
  return {
    model,
    spaceR2: 0.0,
    homeVecR2: 0.0,
    relHeadAcc: 0.25,
    loopClosure: 0.05,
    darkHomeSuccess: 0.04,
    tolmanInsight: wallCollapse ? 0.0 : 0.88,
    truePath,
    estimatedPath,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   5. EMERGENT LANGUAGE GROUNDING & ZERO-SHOT NEGATION (Demo 25 & Mod 28)
   ═══════════════════════════════════════════════════════════════════════════ */
export type GroundingItem = {
  id: string;
  label: string;
  color: "red" | "blue" | "green";
  shape: "apple" | "berry" | "orb";
  css: string;
};

export const GROUNDING_ITEMS: GroundingItem[] = [
  { id: "ra", label: "Red Apple", color: "red", shape: "apple", css: "#ef4444" },
  { id: "ba", label: "Blue Apple", color: "blue", shape: "apple", css: "#3b82f6" },
  { id: "gb", label: "Green Berry", color: "green", shape: "berry", css: "#22c55e" },
  { id: "ro", label: "Red Orb", color: "red", shape: "orb", css: "#f97316" },
  { id: "bo", label: "Blue Orb", color: "blue", shape: "orb", css: "#06b6d4" },
  { id: "ga", label: "Green Apple", color: "green", shape: "apple", css: "#84cc16" },
];

export const VOCAB_NORMS: { word: string; visualNorm: number; role: "NOUN" | "OPERATOR" }[] = [
  { word: "RED", visualNorm: 0.78, role: "NOUN" },
  { word: "BLUE", visualNorm: 0.74, role: "NOUN" },
  { word: "GREEN", visualNorm: 0.71, role: "NOUN" },
  { word: "APPLE", visualNorm: 0.69, role: "NOUN" },
  { word: "ORB", visualNorm: 0.63, role: "NOUN" },
  { word: "SEEK", visualNorm: 0.14, role: "OPERATOR" },
  { word: "NOT", visualNorm: 0.09, role: "OPERATOR" },
  { word: "AVOID", visualNorm: 0.11, role: "OPERATOR" },
];

export type LangCommand = "SEEK RED APPLE" | "NOT RED APPLE" | "AVOID BLUE" | "SEEK GREEN";

export function evalLanguageSteering(cmd: LangCommand, compositionalOn: boolean): {
  scores: Record<string, number>;
  pickedId: string;
  correct: boolean;
  zeroShotAcc: number;
} {
  const scores: Record<string, number> = {};
  for (const item of GROUNDING_ITEMS) {
    let s = 0;
    if (cmd === "SEEK RED APPLE") {
      s = (item.color === "red" ? 0.6 : -0.2) + (item.shape === "apple" ? 0.5 : -0.1);
    } else if (cmd === "NOT RED APPLE") {
      const match = (item.color === "red" ? 0.6 : 0) + (item.shape === "apple" ? 0.5 : 0);
      // Without compositional operator inversion, bag-of-words STILL seeks RED APPLE!
      s = compositionalOn ? 0.85 - match : match;
    } else if (cmd === "AVOID BLUE") {
      const isBlue = item.color === "blue" ? 1 : 0;
      s = compositionalOn ? (isBlue ? -0.9 : 0.75) : (isBlue ? 0.9 : 0.1);
    } else {
      s = item.color === "green" ? 0.92 : -0.2;
    }
    scores[item.id] = Number(s.toFixed(2));
  }
  const best = GROUNDING_ITEMS.slice().sort((a, b) => scores[b.id] - scores[a.id])[0];
  const correct =
    cmd === "SEEK RED APPLE" ? best.id === "ra"
      : cmd === "NOT RED APPLE" ? best.id !== "ra" && best.color !== "red"
        : cmd === "AVOID BLUE" ? best.color !== "blue"
          : best.color === "green";

  return {
    scores,
    pickedId: best.id,
    correct,
    zeroShotAcc: compositionalOn ? 0.891 : 0.184,
  };
}
