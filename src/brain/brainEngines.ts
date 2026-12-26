/* Simulation engines & exact measured Playground metrics for The Unified Brain course */

/* ═══════════════════════════════════════════════════════════════════════════
   1. 5-REGION SPECIALIST CTM BRAIN (Emergence Demo 10)
   ═══════════════════════════════════════════════════════════════════════════ */
export function evalFiveRegionBrain(opts: {
  visionBroken: boolean;
  hearingBroken: boolean;
  textBroken: boolean;
  absentLandmark: boolean;
  grownFashion: boolean;
  architecture: "5-region-ctm" | "monolithic-convgru";
}) {
  const { visionBroken, hearingBroken, textBroken, absentLandmark, grownFashion, architecture } = opts;
  const nBroken = [visionBroken, hearingBroken, textBroken].filter(Boolean).length;

  if (architecture === "5-region-ctm") {
    const solve13 =
      nBroken === 0 ? 0.899 : nBroken === 1 ? 0.891 : nBroken === 2 ? 0.732 : 0.14;
    const abstainAcc = absentLandmark ? 0.994 : 0.98;
    const digitAcc = 0.971; // 0.00% forgetting when Fashion Region 1B is grown!
    const fashionAcc = grownFashion ? 0.638 : 0.0;
    const memoryKB = grownFashion ? 86.3 : 64.3;
    return { solve13, abstainAcc, digitAcc, fashionAcc, memoryKB, forgetting: 0.0 };
  }

  // Monolithic ConvGRU baseline (Demo 10 published results)
  const solve13 = nBroken === 0 ? 0.44 : nBroken === 1 ? 0.12 : 0.01;
  const abstainAcc = absentLandmark ? 0.111 : 0.62;
  const digitAcc = grownFashion ? 0.486 : 0.971; // -48.53 pts catastrophic forgetting!
  const fashionAcc = grownFashion ? 0.61 : 0.0;
  return { solve13, abstainAcc, digitAcc, fashionAcc, memoryKB: 185, forgetting: grownFashion ? 48.53 : 0.0 };
}

/* ═══════════════════════════════════════════════════════════════════════════
   2. PERSISTENT GROWINGBRAIN & SHARED KNOWLEDGE POOL (Module Demos 20–28)
   ═══════════════════════════════════════════════════════════════════════════ */
export type GrowthStage = {
  stage: number;
  title: string;
  regions: number;
  seals: number;
  paramsM: number;
  fp32MB: number;
  ransMB: number;
  headline: string;
};

export const GROWING_STAGES: GrowthStage[] = [
  { stage: 1, title: "S1 · Core Vision & Digits", regions: 4, seals: 4, paramsM: 0.85, fp32MB: 3.4, ransMB: 0.42, headline: "MNIST 99.55% · Fashion 93.16% · 0% drift" },
  { stage: 3, title: "S3 · 6–8 Human Senses", regions: 11, seals: 12, paramsM: 3.1, fp32MB: 12.4, ransMB: 1.48, headline: "6-Sense Grouped UP 99.36% · 2-broken L1 fusion 99.7%" },
  { stage: 6, title: "S6 · Spatial Conv L6 + CIFAR", regions: 16, seals: 18, paramsM: 5.8, fp32MB: 23.2, ransMB: 2.65, headline: "CIFAR Cutout 76.46% (+8.7 vs FP32) · Split-CIFAR 55.3%" },
  { stage: 9, title: "S9 · Balanced Photo Experts", regions: 22, seals: 25, paramsM: 9.6, fp32MB: 38.4, ransMB: 4.35, headline: "Imagenette 86.42% (448 kB) · 6/6 experts alive" },
  { stage: 11, title: "S11 · 12-Way White Matter + COCO/SQuAD", regions: 27, seals: 31, paramsM: 14.2, fp32MB: 56.8, ransMB: 6.40, headline: "COCO 47.8/48.9% (146 kB) · 12-way mesh 92.68%" },
  { stage: 13, title: "S13 · Pure-UP Language (BLiMP 67k)", regions: 31, seals: 35, paramsM: 19.0, fp32MB: 76.0, ransMB: 8.35, headline: "BLiMP 67k 59.01% (#1, beats FP32 GPT 58.13%)" },
  { stage: 14, title: "S14 · Wake-Sleep + Living Agency", regions: 34, seals: 39, paramsM: 20.89, fp32MB: 86.51, ransMB: 9.19, headline: "39/39 SHA-256 seals · 0.00 pts regression · 79.90 vs 40.35" },
  { stage: 15, title: "S15 · Looped CoT Weight-Tied Trunk", regions: 35, seals: 40, paramsM: 22.15, fp32MB: 89.2, ransMB: 9.48, headline: "OOD 7–9 hops 70.7% · SE(2) 65.8% · 0.00% forgetting" },
];

export const GRAND_TOURNAMENT_AXES = [
  { label: "Continual (0-Forget)", modular: 0.914, mono: 0.142 },
  { label: "0-GPS Spatial Nav", modular: 0.834, mono: 0.487 },
  { label: "Language & COCO/ZS", modular: 0.658, mono: 0.456 },
  { label: "Live 5-Shock Surv.", modular: 0.656, mono: 0.407 },
  { label: "Compact Speed", modular: 0.926, mono: 0.120 },
  { label: "Grand Mean / 100", modular: 0.799, mono: 0.4035 },
];

/* ═══════════════════════════════════════════════════════════════════════════
   3. STANDARDBRAIN v4: 5-ROLE LIVING ADAPTIVE ORGANISM (Emergence Demos 19–26)
   ═══════════════════════════════════════════════════════════════════════════ */
export type ShockId = "vision-static" | "wall-collapse" | "toxin-flip" | "novel-oasis" | "blackout";

export function evalStandardBrainV4(opts: {
  activeShocks: Record<ShockId, boolean>;
  selfHealOn: boolean;
  sparseBridgeOn: boolean;
  baseline: "standard-brain-v4" | "gru-48" | "autograd-mlp";
}) {
  const { activeShocks, selfHealOn, sparseBridgeOn, baseline } = opts;
  const nShocks = (Object.values(activeShocks) as boolean[]).filter(Boolean).length;

  if (baseline === "standard-brain-v4") {
    const visionAcc = activeShocks["vision-static"] ? (selfHealOn ? 0.865 : 0.586) : 0.966;
    const mazesCleared =
      !selfHealOn && activeShocks["vision-static"]
        ? 11.2
        : Math.max(14, 29.4 - nShocks * 1.56 - (sparseBridgeOn ? 0 : 3.2));
    const fullLifeSurvival =
      !selfHealOn && activeShocks["vision-static"] ? 0.0 : Math.max(0.2, 0.85 - nShocks * 0.095);
    const gauntletMean = sparseBridgeOn ? 77.75 : 75.71;
    return { visionAcc, mazesCleared, fullLifeSurvival, gauntletMean, ramKB: 6.5 };
  }

  if (baseline === "gru-48") {
    return {
      visionAcc: activeShocks["vision-static"] ? 0.34 : 0.82,
      mazesCleared: Math.max(4, 15.5 - nShocks * 2.3),
      fullLifeSurvival: 0.0,
      gauntletMean: 42.68,
      ramKB: 36.4,
    };
  }

  return {
    visionAcc: activeShocks["vision-static"] ? 0.41 : 0.86,
    mazesCleared: Math.max(6, 20.0 - nShocks * 1.25),
    fullLifeSurvival: nShocks >= 4 ? 0.0 : 0.062,
    gauntletMean: 39.92,
    ramKB: 128.0,
  };
}

/* ═══════════════════════════════════════════════════════════════════════════
   4. JR GEN1 OMNI: SINGLE-STACK 6-AREA BRAIN & DUPLEX BARGE-IN
   ═══════════════════════════════════════════════════════════════════════════ */
export function evalOmniBrain(opts: {
  selfSpeaking: boolean;
  duplexCancelOn: boolean;
  callerKnown: boolean;
  screenDamage: boolean;
  scalePreset: "gen1-24m" | "gen1-1b";
}) {
  const { selfSpeaking, duplexCancelOn, callerKnown, screenDamage, scalePreset } = opts;

  const speechCmdAcc = !selfSpeaking ? 0.965 : duplexCancelOn ? 0.9367 : 0.424;
  const bargeInCatch = duplexCancelOn ? 1.0 : 0.31;
  const selfFalseTrigger = duplexCancelOn ? 0.0 : 0.48;
  const identityAccepted = callerKnown;
  const strangerAuroc = 0.9813;
  const screenDamageAuroc = 0.9905;
  const motorAction =
    !callerKnown ? "REJECTED (Stranger Gate)"
      : selfSpeaking && !duplexCancelOn ? "DROWNED BY ECHO"
        : screenDamage ? "L6 HEAL + OBEY"
          : "EXECUTE BARGE-IN";

  return {
    speechCmdAcc,
    bargeInCatch,
    selfFalseTrigger,
    identityAccepted,
    strangerAuroc,
    screenDamageAuroc,
    motorAction,
    params: scalePreset === "gen1-24m" ? "23.66M (16.6M act)" : "1.07B (563.5M act)",
    ransSize: scalePreset === "gen1-24m" ? "11.50 MB" : "204.8 MB (419.9× < 43B)",
  };
}
