import type { LiveNetworkSnapshot } from "../kit/LiveNetworkCanvas";

const mulberry32 = (seed: number) => {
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
   1. KLEENE 3-VALUED LOGIC & MYSTERY VIAL LAB (Emergence Demo 03)
   ═══════════════════════════════════════════════════════════════════════════ */
export type Trit = -1 | 0 | 1;
export type KleeneOp = "AND" | "OR" | "IMPLIES" | "EQUIV";

export function kleeneEval(op: KleeneOp, a: Trit, b: Trit): Trit {
  if (op === "AND") return Math.min(a, b) as Trit;
  if (op === "OR") return Math.max(a, b) as Trit;
  if (op === "IMPLIES") return Math.max(-a, b) as Trit;
  // EQUIV: (a -> b) AND (b -> a)
  return Math.min(Math.max(-a, b), Math.max(-b, a)) as Trit;
}

export type VialPolicy = "kleene-bionet" | "entropy-abstain" | "forced-binary";

export type VialEvent = {
  step: number;
  vialId: number;
  novel: boolean;
  trueValence: 1 | -1;
  decision: "drink" | "discard" | "inspect";
  reward: number;
  disaster: boolean;
  engramWritten: boolean;
};

export type VialSimState = {
  policy: VialPolicy;
  step: number;
  payoff: number;
  disasters: number;
  inspections: number;
  correct: number;
  knownVials: Map<number, 1 | -1>;
  history: { step: number; payoff: number; disasters: number; known: number }[];
  recent: VialEvent[];
  lastSignal: number[];
  lastGate: Trit;
};

export function createVialSim(policy: VialPolicy): VialSimState {
  // Start with 4 base vials known (2 safe, 2 toxic); 16 novel vials appear over 180 trials
  const known = new Map<number, 1 | -1>([
    [0, 1],
    [1, -1],
    [2, 1],
    [3, -1],
  ]);
  return {
    policy,
    step: 0,
    payoff: 0,
    disasters: 0,
    inspections: 0,
    correct: 0,
    knownVials: known,
    history: [{ step: 0, payoff: 0, disasters: 0, known: 4 }],
    recent: [],
    lastSignal: [1, 0, -1, 1, 0, 0, -1, 1],
    lastGate: 0,
  };
}

export function stepVialSim(state: VialSimState, noise: number, seedOffset = 0): VialSimState {
  const step = state.step + 1;
  const rng = mulberry32(step * 997 + seedOffset * 31 + 17);
  const vialId = Math.floor(rng() * 20);
  const trueValence: 1 | -1 = vialId % 2 === 0 ? 1 : -1;
  const known = new Map(state.knownVials);
  const wasKnown = known.has(vialId);

  // Build deterministic 8-D spectral signature for the vial
  const sigRng = mulberry32(vialId * 131 + 7);
  const signal = Array.from({ length: 8 }, () => {
    const base = sigRng() < 0.35 ? 1 : sigRng() < 0.7 ? -1 : 0;
    return Math.max(-1, Math.min(1, base + (rng() - 0.5) * noise * 2));
  });

  let decision: "drink" | "discard" | "inspect";
  let gate: Trit = 0;
  let engramWritten = false;

  if (wasKnown) {
    const belief = known.get(vialId)!;
    // Heavy sensor noise can occasionally flip belief
    const corrupted = rng() < noise * 0.14;
    const eff = (corrupted ? -belief : belief) as 1 | -1;
    gate = eff;
    decision = eff === 1 ? "drink" : "discard";
  } else if (state.policy === "kleene-bionet") {
    // Silent-0 Kleene epistemic gate detects novel signature -> non-destructive inspect + 1-shot engram
    const missedNovel = rng() < noise * 0.03;
    if (!missedNovel) {
      gate = 0;
      decision = "inspect";
      known.set(vialId, trueValence);
      engramWritten = true;
    } else {
      gate = rng() < 0.5 ? 1 : -1;
      decision = gate === 1 ? "drink" : "discard";
    }
  } else if (state.policy === "entropy-abstain") {
    // Softmax entropy threshold abstains ~60% of the time on novel vials, overconfidently guesses ~40%
    if (rng() < 0.62 - noise * 0.25) {
      gate = 0;
      decision = "inspect";
      known.set(vialId, trueValence);
      engramWritten = true;
    } else {
      gate = rng() < 0.5 ? 1 : -1;
      decision = gate === 1 ? "drink" : "discard";
    }
  } else {
    // Forced binary MLP: no 0-unknown state, always guesses drink or discard
    gate = rng() < 0.52 ? 1 : -1;
    decision = gate === 1 ? "drink" : "discard";
  }

  let reward = 0;
  let disaster = false;
  let isCorrect = false;
  if (decision === "inspect") {
    reward = -0.15;
    isCorrect = true;
  } else if (decision === "drink") {
    if (trueValence === 1) {
      reward = +1.0;
      isCorrect = true;
    } else {
      reward = -8.0;
      disaster = true;
    }
  } else {
    // discard
    if (trueValence === -1) {
      reward = +0.9;
      isCorrect = true;
    } else {
      reward = -0.2;
    }
  }

  const payoff = Number((state.payoff + reward).toFixed(2));
  const disasters = state.disasters + (disaster ? 1 : 0);
  const inspections = state.inspections + (decision === "inspect" ? 1 : 0);
  const correct = state.correct + (isCorrect ? 1 : 0);

  const evt: VialEvent = {
    step,
    vialId,
    novel: !wasKnown,
    trueValence,
    decision,
    reward,
    disaster,
    engramWritten,
  };

  return {
    policy: state.policy,
    step,
    payoff,
    disasters,
    inspections,
    correct,
    knownVials: known,
    history: [...state.history.slice(-179), { step, payoff, disasters, known: known.size }],
    recent: [evt, ...state.recent.slice(0, 11)],
    lastSignal: signal,
    lastGate: gate,
  };
}

export function vialSnapshot(state: VialSimState): LiveNetworkSnapshot {
  const novelty = state.recent[0]?.novel ? 1 : -0.6;
  const gateAct = state.lastGate;
  return {
    name: `Kleene BioNet (${state.policy})`,
    tick: state.step,
    layers: [
      {
        id: "v-in",
        name: "Vial Spectrum",
        kind: "input",
        totalNeurons: 8,
        activations: state.lastSignal,
        weightFormat: "8-D band",
      },
      {
        id: "v-mem",
        name: "Episodic Bank",
        kind: "memory",
        totalNeurons: 20,
        activations: Array.from({ length: 8 }, (_, i) => {
          const v = state.knownVials.get(i);
          return v ?? 0;
        }),
        weightFormat: "1-shot {-1,0,+1}",
      },
      {
        id: "v-gate",
        name: "Kleene Gate",
        kind: "column",
        totalNeurons: 4,
        activations: [gateAct === 1 ? 1 : 0, gateAct === 0 ? 0 : 0, gateAct === -1 ? -1 : 0, novelty],
        labels: ["+1 Safe", "0 Unknown", "−1 Toxic", "Surprise"],
        weightFormat: "trinary band",
      },
      {
        id: "v-act",
        name: "Action Head",
        kind: "output",
        totalNeurons: 3,
        activations: [
          state.recent[0]?.decision === "drink" ? 1 : -0.2,
          state.recent[0]?.decision === "inspect" ? 1 : -0.2,
          state.recent[0]?.decision === "discard" ? -1 : 0,
        ],
        labels: ["Drink (+1)", "Inspect (0)", "Discard (−1)"],
      },
    ],
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   2. CONCEPT COLUMNS, STAR-WIRING & KURAMOTO PHASE BINDING (Demos 24, 25, 26)
   ═══════════════════════════════════════════════════════════════════════════ */
export type ConceptNode = {
  id: string;
  label: string;
  kind: "word" | "concept" | "episode";
  degree: number;
};

export const CONCEPT_NODES: ConceptNode[] = [
  { id: "w-athena", label: "word: athena", kind: "word", degree: 2 },
  { id: "w-pet", label: "word: pet", kind: "word", degree: 2 },
  { id: "w-greece", label: "word: greece", kind: "word", degree: 2 },
  { id: "w-bird", label: "word: bird", kind: "word", degree: 2 },
  { id: "w-penguin", label: "word: penguin", kind: "word", degree: 2 },
  { id: "c-goddess", label: "Goddess Athena", kind: "concept", degree: 48 },
  { id: "e-cat", label: "My Cat Athena", kind: "episode", degree: 3 },
  { id: "c-owl", label: "Owl (Wisdom)", kind: "concept", degree: 12 },
  { id: "c-whiskers", label: "Whiskers", kind: "concept", degree: 6 },
  { id: "c-fly", label: "Can Fly", kind: "concept", degree: 18 },
];

type Link = { from: string; to: string; sign: 1 | -1 };
const STAR_LINKS: Link[] = [
  { from: "w-athena", to: "c-goddess", sign: 1 },
  { from: "w-athena", to: "e-cat", sign: 1 },
  { from: "w-pet", to: "e-cat", sign: 1 },
  { from: "w-pet", to: "c-whiskers", sign: 1 },
  { from: "w-greece", to: "c-goddess", sign: 1 },
  { from: "c-goddess", to: "c-owl", sign: 1 },
  { from: "e-cat", to: "c-whiskers", sign: 1 },
  { from: "w-bird", to: "c-fly", sign: 1 },
  { from: "w-penguin", to: "w-bird", sign: 1 },
  { from: "w-penguin", to: "c-fly", sign: -1 }, // -1 exception link blocks inheritance!
];

export type ConceptEval = {
  mode: "clique" | "star-coincidence";
  states: Record<string, "fired" | "primed" | "inhibited" | "quiet">;
  scores: Record<string, number>;
  spuriousFires: number;
};

export function evaluateConceptQuery(cues: string[], mode: "clique" | "star-coincidence"): ConceptEval {
  const active = new Set(cues);
  const scores: Record<string, number> = {};
  const inputs: Record<string, number> = {};
  const inhibited = new Set<string>();
  for (const n of CONCEPT_NODES) {
    scores[n.id] = active.has(n.id) ? 1.5 : 0;
    inputs[n.id] = active.has(n.id) ? 2 : 0;
  }

  for (const lk of STAR_LINKS) {
    if (!active.has(lk.from)) continue;
    const dst = CONCEPT_NODES.find(n => n.id === lk.to)!;
    if (lk.sign === -1) {
      scores[lk.to] -= 2.0;
      inhibited.add(lk.to);
    } else if (mode === "clique") {
      // Unnormalized clique flooding: high-degree hubs dominate everything
      const hubBoost = dst.degree > 20 ? 1.8 : 0.7;
      scores[lk.to] += hubBoost;
      inputs[lk.to] += 2;
    } else {
      // Star-wiring + 1/sqrt(deg) normalization + coincidence firing (>=2 inputs to fire; 1 only primes)
      const norm = 1 / Math.sqrt(Math.max(1, dst.degree / 3));
      scores[lk.to] += 0.85 * norm + 0.35;
      inputs[lk.to] += 1;
    }
  }

  // Second hop only from fired hubs
  for (const lk of STAR_LINKS) {
    const srcFired = active.has(lk.from) || (mode === "clique" ? scores[lk.from] >= 1.0 : inputs[lk.from] >= 2);
    if (!srcFired || active.has(lk.from)) continue;
    if (lk.sign === -1) {
      scores[lk.to] -= 2.0;
      inhibited.add(lk.to);
    } else {
      scores[lk.to] += mode === "clique" ? 1.1 : 0.9;
      inputs[lk.to] += mode === "clique" ? 2 : 2;
    }
  }

  const states: ConceptEval["states"] = {};
  let spuriousFires = 0;
  for (const n of CONCEPT_NODES) {
    if (inhibited.has(n.id) && scores[n.id] <= 0.2) states[n.id] = "inhibited";
    else if (active.has(n.id)) states[n.id] = "fired";
    else if (mode === "clique") states[n.id] = scores[n.id] >= 0.9 ? "fired" : "quiet";
    else states[n.id] = inputs[n.id] >= 2 && scores[n.id] >= 0.65 ? "fired" : inputs[n.id] === 1 ? "primed" : "quiet";
  }

  // Count spurious goddess fires when querying pet or solo athena
  if (active.has("w-athena") && !active.has("w-greece") && states["c-goddess"] === "fired") spuriousFires++;
  if (active.has("w-athena") && !active.has("w-greece") && states["c-owl"] === "fired") spuriousFires++;
  return { mode, states, scores, spuriousFires };
}

/** Kuramoto coupled-oscillator step for 2 simultaneous thoughts (3 nodes in thought A, 3 in thought B). */
export function stepKuramoto(phases: number[], coupling: number, repel: number, dt = 0.14): number[] {
  // Nodes 0,1,2 belong to Thought A (Athena, Pet, Cat); Nodes 3,4,5 belong to Thought B (Zeus, Greece, Thunder)
  const next = phases.slice();
  for (let i = 0; i < 6; i++) {
    let dtheta = 0.65; // base gamma carrier
    const groupI = i < 3 ? 0 : 1;
    for (let j = 0; j < 6; j++) {
      if (i === j) continue;
      const groupJ = j < 3 ? 0 : 1;
      const k = groupI === groupJ ? coupling : -repel;
      dtheta += k * Math.sin(phases[j] - phases[i]);
    }
    next[i] = (phases[i] + dtheta * dt + Math.PI * 2) % (Math.PI * 2);
  }
  return next;
}

export function phaseSeparationDeg(phases: number[]): number {
  const meanAngle = (arr: number[]) => {
    const s = arr.reduce((a, p) => a + Math.sin(p), 0);
    const c = arr.reduce((a, p) => a + Math.cos(p), 0);
    return Math.atan2(s, c);
  };
  const a = meanAngle(phases.slice(0, 3));
  const b = meanAngle(phases.slice(3, 6));
  const diff = Math.abs(((a - b + Math.PI * 3) % (Math.PI * 2)) - Math.PI);
  return Math.round((diff * 180) / Math.PI);
}

/* ═══════════════════════════════════════════════════════════════════════════
   3. TWO-STAGE EPISODIC MEMORY, POWER-LAW ENGRAMS & CAP-ARMS BUFFER (Demos 13C, 31, 35)
   ═══════════════════════════════════════════════════════════════════════════ */
export type TwoStageResult = {
  oneBitAcc: number;
  twoStageAcc: number;
  fp32Acc: number;
  memKB: { oneBit: number; twoStage: number; fp32: number };
  curveSigma: number[];
  oneBitCurve: number[];
  twoStageCurve: number[];
};

export function runTwoStageBenchmark(nEngrams = 128, dim = 64, noiseSigma = 1.6): TwoStageResult {
  const rng = mulberry32(42);
  const keys: Int8Array[] = [];
  for (let i = 0; i < nEngrams; i++) {
    const k = new Int8Array(dim);
    for (let d = 0; d < dim; d++) {
      const r = rng();
      k[d] = r < 0.28 ? 1 : r < 0.56 ? -1 : 0; // sparse trinary ~44% silent-0
    }
    keys.push(k);
  }

  const evalAt = (sigma: number) => {
    const qRng = mulberry32(Math.round(sigma * 1000) + 99);
    const trials = 60;
    let hit1 = 0, hit2 = 0, hitF = 0;
    const gauss = () => {
      const u1 = Math.max(1e-6, qRng());
      const u2 = qRng();
      return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
    };
    for (let t = 0; t < trials; t++) {
      const target = t % nEngrams;
      const q = new Float32Array(dim);
      const qSign = new Int8Array(dim);
      for (let d = 0; d < dim; d++) {
        const v = keys[target][d] + gauss() * sigma;
        q[d] = v;
        qSign[d] = v >= 0 ? 1 : -1;
      }
      // 1-bit sign scoring across all keys
      const s1: { idx: number; score: number }[] = [];
      let bestF = -1, bestFScore = -Infinity;
      for (let i = 0; i < nEngrams; i++) {
        let sc1 = 0, scF = 0;
        const ki = keys[i];
        for (let d = 0; d < dim; d++) {
          const ks = ki[d] >= 0 ? 1 : -1;
          sc1 += ks === qSign[d] ? 1 : -1;
          scF += ki[d] * q[d];
        }
        s1.push({ idx: i, score: sc1 });
        if (scF > bestFScore) { bestFScore = scF; bestF = i; }
      }
      s1.sort((a, b) => b.score - a.score);
      if (s1[0].idx === target) hit1++;
      if (bestF === target) hitF++;
      // Stage 2: Rerank Top-16 with sparse trinary dot product
      let best2 = s1[0].idx, best2Score = -Infinity;
      for (let r = 0; r < Math.min(16, s1.length); r++) {
        const idx = s1[r].idx;
        const ki = keys[idx];
        let sc2 = 0;
        for (let d = 0; d < dim; d++) sc2 += ki[d] * q[d];
        if (sc2 > best2Score) { best2Score = sc2; best2 = idx; }
      }
      if (best2 === target) hit2++;
    }
    return { oneBit: hit1 / trials, twoStage: hit2 / trials, fp32: hitF / trials };
  };

  const cur = evalAt(noiseSigma);
  const sigmas = [0.4, 0.8, 1.2, 1.6, 2.0, 2.4];
  const c1: number[] = [];
  const c2: number[] = [];
  for (const s of sigmas) {
    const r = evalAt(s);
    c1.push(r.oneBit);
    c2.push(r.twoStage);
  }
  return {
    oneBitAcc: cur.oneBit,
    twoStageAcc: cur.twoStage,
    fp32Acc: cur.fp32,
    memKB: { oneBit: 320, twoStage: 840, fp32: 10000 }, // exact Demo 13C 10k-engram D=256 footprints
    curveSigma: sigmas,
    oneBitCurve: c1,
    twoStageCurve: c2,
  };
}

export function engramExcitability(uses: number, age: number, tau = 10): { powerLaw: number; exponential: number } {
  const base = 1 + Math.log(Math.max(1, uses));
  return {
    powerLaw: base / Math.sqrt(1 + age / tau),
    exponential: base * Math.exp(-age / tau),
  };
}

export function shortTermRecall(distractors: number): { halving: number; capArms: number } {
  const halvingTable = [1.0, 0.375, 0.075, 0.0, 0.0, 0.0];
  const capTable = [1.0, 1.0, 0.975, 1.0, 0.42, 0.0];
  const i = Math.max(0, Math.min(5, Math.round(distractors)));
  return { halving: halvingTable[i], capArms: capTable[i] };
}

/* ═══════════════════════════════════════════════════════════════════════════
   4. WAKE-SLEEP-HARDEN CONTINUAL LEARNING (Emergence Demo 16 + Module Demo 28)
   ═══════════════════════════════════════════════════════════════════════════ */
export type WakeSleepMode = "wake-sleep" | "no-sleep" | "online-adam-bp";

export type WakeSleepState = {
  mode: WakeSleepMode;
  day: number; // 1..6
  phase: "awake" | "sleep";
  dayAccs: number[]; // accuracy on each day's domain seen so far (len 5)
  exceptionAcc: number; // Day-6 rare cactus/Class-9 exception
  fastWeightNorm: number;
  slowTrits: number;
  episodicCount: number;
  prunedCount: number;
  history: { label: string; overall: number; day1Ret: number; exception: number }[];
};

export function createWakeSleepState(mode: WakeSleepMode): WakeSleepState {
  return {
    mode,
    day: 0,
    phase: "awake",
    dayAccs: [0, 0, 0, 0, 0],
    exceptionAcc: 0,
    fastWeightNorm: 0,
    slowTrits: 0,
    episodicCount: 0,
    prunedCount: 0,
    history: [],
  };
}

export function advanceWakeSleep(state: WakeSleepState): WakeSleepState {
  const nextAccs = state.dayAccs.slice();
  let day = state.day;
  let phase = state.phase;
  let fast = state.fastWeightNorm;
  let slow = state.slowTrits;
  let ep = state.episodicCount;
  let pruned = state.prunedCount;
  let exc = state.exceptionAcc;

  if (day === 0 || phase === "sleep") {
    // Next day's AWAKE phase (0 backprop!)
    day = Math.min(6, day + 1);
    phase = "awake";
    if (day <= 5) {
      if (state.mode === "wake-sleep") {
        nextAccs[day - 1] = 0.56 + (day === 1 ? 0.08 : 0.02); // live k-WTA fast weights + 1-shot episodic
        for (let i = 0; i < day - 1; i++) nextAccs[i] = Math.max(0.68, nextAccs[i] - 0.02);
        fast = 0.88;
        ep += 48;
      } else if (state.mode === "no-sleep") {
        // Without nightly sleep hardening, fast weights saturate & overwrite prior days
        nextAccs[day - 1] = 0.62;
        for (let i = 0; i < day - 1; i++) nextAccs[i] = Math.max(0.05, nextAccs[i] * 0.28);
        fast = Math.min(1.8, fast + 0.45);
        ep += 48;
      } else {
        // Online Adam BP catastrophically overwrites previous days
        nextAccs[day - 1] = 0.89;
        for (let i = 0; i < day - 1; i++) nextAccs[i] = 0.0;
        fast = 1.0;
      }
    } else {
      // Day 6: 1-shot rare exception (glowing cactus / inverted Class 9)
      if (state.mode === "wake-sleep") {
        exc = 1.0; // Hippocampal 1-shot veto overrides principle immediately!
        ep += 1;
      } else if (state.mode === "no-sleep") {
        exc = 0.55;
      } else {
        exc = 0.12;
      }
    }
  } else {
    // NIGHTLY SLEEP phase (sharp-wave ripple replay -> harden -1/0/+1 slow weights -> SHY reset -> prune)
    phase = "sleep";
    if (state.mode === "wake-sleep" && day <= 5) {
      nextAccs[day - 1] = Math.min(0.84, nextAccs[day - 1] + 0.25); // +24..39pt nightly sleep gain
      for (let i = 0; i < day - 1; i++) nextAccs[i] = Math.min(0.82, nextAccs[i] + 0.03);
      slow += 420;
      fast = 0.05; // SHY fast-weight reset
      const p = Math.round(ep * 0.54);
      ep -= p;
      pruned += p;
    }
  }

  const seen = Math.min(5, Math.max(1, day));
  const overall = nextAccs.slice(0, seen).reduce((a, b) => a + b, 0) / seen;
  const label = `D${day} ${phase === "awake" ? "Wake" : "Sleep"}`;
  return {
    mode: state.mode,
    day,
    phase,
    dayAccs: nextAccs,
    exceptionAcc: exc,
    fastWeightNorm: fast,
    slowTrits: slow,
    episodicCount: ep,
    prunedCount: pruned,
    history: [...state.history, { label, overall, day1Ret: nextAccs[0], exception: exc }],
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   5. CONCEPT-BELL MIXTURE VAEs & STRANGER REJECTION (ConceptVAE, Demo 23, Omni)
   ═══════════════════════════════════════════════════════════════════════════ */
export type IdentityBell = {
  id: string;
  name: string;
  x: number; // -1..1
  y: number; // -1..1
  sigma: number;
  color: string;
};

export const INITIAL_BELLS: IdentityBell[] = [
  { id: "alice", name: "Alice", x: -0.52, y: 0.45, sigma: 0.26, color: "#3b82f6" },
  { id: "bob", name: "Bob", x: 0.54, y: 0.42, sigma: 0.26, color: "#22c55e" },
  { id: "clara", name: "Clara", x: -0.45, y: -0.52, sigma: 0.26, color: "#f59e0b" },
];

export type BellProbeResult = {
  mode: "concept-bells" | "naive-cosine";
  bestId: string | null;
  bestName: string;
  confidence: number;
  isStranger: boolean;
  memberships: { id: string; name: string; score: number; color: string }[];
};

export function probeIdentityBells(
  bells: readonly IdentityBell[],
  qx: number,
  qy: number,
  haze: number,
  mode: "concept-bells" | "naive-cosine",
): BellProbeResult {
  const effSigmaScale = 1 + haze * 0.55;
  const memberships = bells.map(b => {
    if (mode === "concept-bells") {
      // 0-Softmax inverse-distance bell: 1 / (1 + d^2 / sigma^2)
      const dx = qx - b.x;
      const dy = qy - b.y;
      const d2 = dx * dx + dy * dy;
      const s = b.sigma * effSigmaScale;
      const score = 1 / (1 + d2 / (s * s));
      return { id: b.id, name: b.name, score, color: b.color };
    }
    // Naive cosine similarity always picks nearest ray direction, falsely accepting strangers!
    const qNorm = Math.hypot(qx, qy) || 1e-6;
    const bNorm = Math.hypot(b.x, b.y) || 1e-6;
    const cos = (qx * b.x + qy * b.y) / (qNorm * bNorm);
    const score = Math.max(0, (cos + 1) / 2);
    return { id: b.id, name: b.name, score, color: b.color };
  });

  memberships.sort((a, b) => b.score - a.score);
  const top = memberships[0];
  const threshold = 0.46;
  const isStranger = mode === "concept-bells" ? !top || top.score < threshold : false;
  return {
    mode,
    bestId: isStranger ? null : (top?.id ?? null),
    bestName: isStranger ? "STRANGER (Unknown · 0)" : (top?.name ?? "None"),
    confidence: top?.score ?? 0,
    isStranger,
    memberships,
  };
}
