import { describe, expect, test } from "vitest";
import { evalFiveRegionBrain, evalOmniBrain, evalStandardBrainV4, GROWING_STAGES } from "./brain/brainEngines";
import { MASTER_BENCHMARKS } from "./demos/benchmarks/benchmarksData";
import { DualTTTArena } from "./demos/tictactoe/tttEngine";
import {
  createRpeSim,
  evalLanguageSteering,
  evaluateDynamicCascade,
  runCognitiveMapSim,
  simulateCriticality8Layers,
  stepRpeSim,
} from "./emergence/emergenceEngines";
import {
  advanceWakeSleep,
  createVialSim,
  createWakeSleepState,
  engramExcitability,
  evaluateConceptQuery,
  INITIAL_BELLS,
  kleeneEval,
  phaseSeparationDeg,
  probeIdentityBells,
  runTwoStageBenchmark,
  shortTermRecall,
  stepKuramoto,
  stepVialSim,
} from "./memory/memoryEngines";
import { NETWORK_CATALOG } from "./networks/catalog";
import {
  evalLoopedCoT,
  evaluateCorticalColumn,
  evaluateGroupedArray,
  evaluateMultiSenseFusion,
  runExpertRouting,
} from "./stacks/stacksEngines";

describe("Playground Curriculum Engines (Memory, Stacks, Emergence, Brain, Games)", () => {
  test("Memory Systems: Kleene logic, 180-vial safety, Star-Wiring, Kuramoto, Two-Stage, Wake-Sleep & Concept Bells", () => {
    // Kleene 3-valued truth table
    expect(kleeneEval("AND", 1, 0)).toBe(0);
    expect(kleeneEval("AND", -1, 0)).toBe(-1);
    expect(kleeneEval("OR", 1, 0)).toBe(1);
    expect(kleeneEval("IMPLIES", -1, 0)).toBe(1);

    // 180-vial lab: Kleene BioNet achieves far higher payoff & fewer disasters than Forced Binary
    let kb = createVialSim("kleene-bionet");
    let fb = createVialSim("forced-binary");
    for (let i = 0; i < 120; i++) {
      kb = stepVialSim(kb, 0.05);
      fb = stepVialSim(fb, 0.05);
    }
    expect(kb.payoff).toBeGreaterThan(fb.payoff);
    expect(kb.disasters).toBeLessThan(fb.disasters);

    // Star-Wiring vs Clique Hub Flooding & Penguin -1 exception
    const star = evaluateConceptQuery(["w-athena", "w-pet"], "star-coincidence");
    expect(star.states["e-cat"]).toBe("fired");
    expect(star.states["c-goddess"]).not.toBe("fired");
    expect(star.spuriousFires).toBe(0);
    const peng = evaluateConceptQuery(["w-bird", "w-penguin"], "star-coincidence");
    expect(peng.states["c-fly"]).toBe("inhibited");

    // Kuramoto phase separation
    let ph = [0.2, 2.3, 4.5, 0.8, 3.1, 5.2];
    for (let t = 0; t < 40; t++) ph = stepKuramoto(ph, 1.5, 1.0);
    expect(phaseSeparationDeg(ph)).toBeGreaterThan(120);

    // Two-stage episodic, power-law engrams & Cap-Arms STM
    const ts = runTwoStageBenchmark(96, 64, 1.8);
    expect(ts.twoStageAcc).toBeGreaterThanOrEqual(ts.oneBitAcc);
    expect(engramExcitability(6, 40).powerLaw).toBeGreaterThan(engramExcitability(6, 40).exponential);
    expect(shortTermRecall(3).capArms).toBeGreaterThan(shortTermRecall(3).halving);

    // Wake-Sleep continual learning + Day-6 exception
    let ws = createWakeSleepState("wake-sleep");
    let bp = createWakeSleepState("online-adam-bp");
    for (let i = 0; i < 11; i++) {
      ws = advanceWakeSleep(ws);
      bp = advanceWakeSleep(bp);
    }
    expect(ws.dayAccs[0]).toBeGreaterThan(0.7);
    expect(bp.dayAccs[0]).toBe(0);
    expect(ws.exceptionAcc).toBe(1.0);

    // Concept Bells reject strangers where naive cosine falsely accepts
    const bellRes = probeIdentityBells(INITIAL_BELLS, 0.05, -0.05, 0, "concept-bells");
    const cosRes = probeIdentityBells(INITIAL_BELLS, 0.05, -0.05, 0, "naive-cosine");
    expect(bellRes.isStranger).toBe(true);
    expect(cosRes.isStranger).toBe(false);
  });

  test("Cortical Columns & Stacks: Heal-Then-Verify, Multi-Sense L1, Grouped UP, Aux-Free MoE & Looped CoT", () => {
    const occHeal = evaluateCorticalColumn("occluded-50", true, true);
    const oodHeal = evaluateCorticalColumn("ood-fashion", true, true);
    expect(occHeal.l1PostHeal).toBeLessThan(2.0);
    expect(occHeal.oodDetected).toBe(false);
    expect(oodHeal.oodDetected).toBe(true);

    const fuseL1 = evaluateMultiSenseFusion({ sight: true, hearing: true, touch: false, balance: false }, "l1-surprise");
    const fuseEq = evaluateMultiSenseFusion({ sight: true, hearing: true, touch: false, balance: false }, "equal");
    expect(fuseL1.accuracy).toBeGreaterThan(0.95);
    expect(fuseL1.accuracy).toBeGreaterThan(fuseEq.accuracy);

    const grp = evaluateGroupedArray("grouped-up", 4, true, true, 0.2);
    const bio = evaluateGroupedArray("active-bio", 4, true, false, 0.2);
    expect(grp.acc).toBeGreaterThan(0.95);
    expect(grp.latencyMs).toBeLessThan(bio.latencyMs / 10);

    const aux = runExpertRouting("aux-free-balanced", 120);
    const sm = runExpertRouting("softmax-moe", 120);
    expect(aux.aliveCount).toBe(6);
    expect(aux.entropy).toBeGreaterThan(sm.entropy);

    const cot = evalLoopedCoT("multihop", 8, 12, true);
    expect(cot.loopedAcc).toBeGreaterThan(cot.fixedDepthAcc + 0.4);
  });

  test("Self-Learning & Emergence: Opponent RPE, E/I Criticality, Cascade, Cognitive Map & Language Grounding", () => {
    let opp = createRpeSim("opponent-ach-ne");
    let exc = createRpeSim("excitatory-only");
    for (let i = 0; i < 90; i++) {
      opp = stepRpeSim(opp, 0.25);
      exc = stepRpeSim(exc, 0.25);
    }
    expect(opp.netReward).toBeGreaterThan(exc.netReward);

    const crit = simulateCriticality8Layers("micro-ei", 1.1, 0.15);
    const epil = simulateCriticality8Layers("homeostasis-only", 1.1, 0.15);
    expect(crit.branchingSigma).toBeGreaterThan(0.95);
    expect(crit.branchingSigma).toBeLessThan(1.15);
    expect(crit.readoutAcc).toBeGreaterThan(epil.readoutAcc * 5);

    const cas = evaluateDynamicCascade("assembly-conflict", 0.12);
    expect(cas.speedup).toBeGreaterThan(4);
    expect(cas.accuracy).toBeGreaterThan(0.95);

    const map = runCognitiveMapSim("ortho-ring-vicarious", true, true);
    expect(map.spaceR2).toBeGreaterThan(0.99);
    expect(map.tolmanInsight).toBe(1.0);

    const negOn = evalLanguageSteering("NOT RED APPLE", true);
    const negOff = evalLanguageSteering("NOT RED APPLE", false);
    expect(negOn.correct).toBe(true);
    expect(negOff.correct).toBe(false);
  });

  test("The Unified Brain, Tic-Tac-Toe Self-Learner, Benchmarks Ledger & 23-Architecture Catalog", () => {
    const b5 = evalFiveRegionBrain({ visionBroken: true, hearingBroken: true, textBroken: false, absentLandmark: true, grownFashion: true, architecture: "5-region-ctm" });
    expect(b5.solve13).toBeGreaterThan(0.7);
    expect(b5.forgetting).toBe(0);

    expect(GROWING_STAGES.length).toBeGreaterThanOrEqual(7);

    const v4On = evalStandardBrainV4({ activeShocks: { "vision-static": true, "wall-collapse": true, "toxin-flip": true, "novel-oasis": true, blackout: true }, selfHealOn: true, sparseBridgeOn: true, baseline: "standard-brain-v4" });
    const v4Off = evalStandardBrainV4({ activeShocks: { "vision-static": true, "wall-collapse": true, "toxin-flip": true, "novel-oasis": true, blackout: true }, selfHealOn: false, sparseBridgeOn: true, baseline: "standard-brain-v4" });
    expect(v4On.fullLifeSurvival).toBeGreaterThan(v4Off.fullLifeSurvival);

    const omni = evalOmniBrain({ selfSpeaking: true, duplexCancelOn: true, callerKnown: true, screenDamage: false, scalePreset: "gen1-24m" });
    expect(omni.speechCmdAcc).toBeGreaterThan(0.9);
    expect(omni.bargeInCatch).toBe(1.0);

    // Live Dual-Network Tic-Tac-Toe arena co-evolves Net X (Float32) vs Net O (BitNet b1.58) from random weights
    const arena = new DualTTTArena("float32", "bitnet-b158");
    const xBefore = arena.evaluateNetVsRandom(arena.netX, 80, 1);
    arena.fastForward(1500);
    const xAfter = arena.evaluateNetVsRandom(arena.netX, 80, 1);
    const oAfter = arena.evaluateNetVsRandom(arena.netO, 80, 1);
    const oFlipped = arena.evaluateNetVsRandom(arena.netO, 80, -1);
    expect(xAfter.loss).toBeLessThan(xBefore.loss);
    expect(xAfter.loss).toBeLessThan(0.1);
    expect(oAfter.loss).toBeLessThan(0.22);
    expect(oFlipped.loss).toBeGreaterThan(oAfter.loss + 0.35);

    expect(MASTER_BENCHMARKS.length).toBe(18);
    expect(NETWORK_CATALOG.length).toBe(28);
  });
});
