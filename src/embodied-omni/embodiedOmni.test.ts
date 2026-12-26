import { createElement, type ReactNode } from "react";
import { renderToString } from "react-dom/server";
import { describe, expect, test, vi } from "vitest";
import type { LessonView } from "../App";

// Stand-ins for @aether/ui widgets in Node Vitest environment (matching src/bio/render.test.tsx)
vi.mock("@aether/ui", () => ({
  AetherIcon: () => null,
  Slider: ({ ariaLabel }: { ariaLabel: string }) => createElement("input", { "aria-label": ariaLabel }),
  Button: ({ children }: { children?: ReactNode }) => createElement("button", null, children),
  Checkbox: ({ label }: { label: ReactNode }) => createElement("label", null, label),
  FieldRow: ({ label, children }: { label: ReactNode; children?: ReactNode }) => createElement("div", null, label, children),
  BottomPanel: () => null,
}));

import {
  HEMISPHERE_ABLATION_SPECS,
  NINE_SENSE_SPECS,
  PID_PLANT_META,
  createAiCarTrack,
  createCerebellumHemispheresLab,
  createDefaultCones,
  createPidSimulator,
  createVocalDuplexArcade,
  evalNineSenseWorkbench,
  runFullVocalDuplexEpisode,
  stepAiCarTrack,
  stepCerebellumHemispheresLab,
  stepPidSimulator,
  stepVocalDuplexArcade,
  type PidPlantId,
} from "./embodiedOmniEngines";
import {
  useAiCarSimulatorLesson,
  useCerebellumHemispheresLesson,
  useNineSenseReflexLesson,
  usePidVsNeuralLesson,
  useVocalDuplexArcadeLesson,
} from "./EmbodiedOmniLessons";

describe("Embodied & UniversalOmniBrain Simulation Engines (Demo 30 & Champion Gauntlet)", () => {
  test("1. stepPidSimulator: JR-Tri-PID stabilizes all 3 plants under Wind Gust + 2.2x Mass Drop", () => {
    const plants: PidPlantId[] = ["drone-hover", "cart-pole", "thermal-oven"];
    for (const plant of plants) {
      let sim = createPidSimulator(plant, "jr-tri-pid", { kp: 1.2, ki: 0.05, kd: 0.25 });
      for (let t = 0; t < 65; t++) {
        sim = stepPidSimulator(sim, {
          controller: "jr-tri-pid",
          massDropActive: t >= 15,
          injectWindGust: t === 20,
        });
      }
      const tol = PID_PLANT_META[plant].tol;
      expect(sim.massDropActive).toBe(true);
      expect(sim.absError).toBeLessThanOrEqual(tol);
      expect(sim.settled).toBe(true);
      // Compare against under-integrated classic PID on the identical disturbance timeline
      const classicErr = Math.abs(sim.setpoint - sim.classic.pos);
      expect(sim.absError).toBeLessThan(classicErr);
    }
  });

  test("2. stepAiCarTrack: Foveal Pure-UP completes wet S-curve lap with 4 cones and 0 collisions, beating Hand-PID & Float-MLP", () => {
    const cones = createDefaultCones();
    expect(cones.length).toBe(4);

    let foveal = createAiCarTrack("foveal-pure-up", true, cones);
    let handPid = createAiCarTrack("hand-pid", true, cones);
    let floatMlp = createAiCarTrack("float-mlp", true, cones);
    let worm19 = createAiCarTrack("trinary-19n-worm", false, cones);

    let sawConeRayHit = false;
    for (let t = 0; t < 290; t++) {
      foveal = stepAiCarTrack(foveal);
      handPid = stepAiCarTrack(handPid);
      floatMlp = stepAiCarTrack(floatMlp);
      worm19 = stepAiCarTrack(worm19);
      if (foveal.rayHits.some(h => h.hitType === "cone")) sawConeRayHit = true;
    }

    expect(sawConeRayHit).toBe(true);
    expect(foveal.lapsCompleted).toBeGreaterThanOrEqual(1);
    expect(foveal.collisions).toBe(0);
    expect(worm19.lapsCompleted).toBeGreaterThanOrEqual(1);

    // Classic 2-ray Hand-PID is blind to center-lane cones & wet slip; Float-MLP spins/clips under wet chicane
    expect(handPid.collisions).toBeGreaterThan(0);
    expect(handPid.collisions + floatMlp.collisions).toBeGreaterThan(foveal.collisions);
  });

  test("3. evalNineSenseWorkbench: 94.02% 9-sense mean, 59.42% Thalamic 0-silence, and 0.13 ms 100% Spinal Reflex", () => {
    expect(NINE_SENSE_SPECS).toHaveLength(9);

    // Nominal patrol baseline
    const nominal = evalNineSenseWorkbench({
      activeHazards: [],
      thalamicGateOn: true,
      spinalReflexOn: true,
    });
    expect(nominal.meanNineSenseAccPct).toBeCloseTo(94.02, 2);
    expect(nominal.trinaryWeightPct).toBeCloseTo(98.44, 2);
    expect(nominal.thalamicSilencePct).toBeCloseTo(59.42, 2);
    expect(nominal.spinalReflexAccPct).toBeCloseTo(99.87, 2);

    // Simultaneous 62C Hot Pipe + Broken Wire Fault challenge condition
    const guarded = evalNineSenseWorkbench({
      activeHazards: ["hot-pipe-62c", "broken-wire-fault"],
      thalamicGateOn: true,
      spinalReflexOn: true,
      faultedSense: "sight",
    });
    expect(guarded.reflexTriggered).toBe(true);
    expect(guarded.responseLatencyMs).toBeCloseTo(0.13, 2);
    expect(guarded.hazardCatchPct).toBe(100);
    expect(guarded.faultContained).toBe(true);

    // Ablating ThalamicGateUP + SpinalReflexArcUP exposes slow 14.8ms lag and un-muted broken wire corruption
    const unguarded = evalNineSenseWorkbench({
      activeHazards: ["hot-pipe-62c", "broken-wire-fault"],
      thalamicGateOn: false,
      spinalReflexOn: false,
      faultedSense: "sight",
    });
    expect(unguarded.reflexTriggered).toBe(false);
    expect(unguarded.responseLatencyMs).toBeGreaterThan(10);
    expect(unguarded.faultContained).toBe(false);
    expect(unguarded.meanNineSenseAccPct).toBeLessThan(guarded.meanNineSenseAccPct);
  });

  test("4. stepVocalDuplexArcade: 0 dB Echo-Cancel (96.67% vs 57.33%), Tick-20 Bell Spoof Gate & Tick-40 Barge-In Arrest", () => {
    const champion = runFullVocalDuplexEpisode(true, "concept-bell-vae", 42);
    const noEcho = runFullVocalDuplexEpisode(false, "concept-bell-vae", 42);
    const cosineSpoofed = runFullVocalDuplexEpisode(true, "global-cosine-030", 42);

    expect(champion.tick).toBe(80);
    expect(champion.vocalIntelligibilityPct).toBe(100);
    expect(champion.duplexCmdAccPct).toBeCloseTo(96.67, 2);
    expect(noEcho.duplexCmdAccPct).toBeCloseTo(57.33, 2);

    // Tick-20 Stranger spoof blocked by Concept-Bell VAE (97.31% AUROC) vs 100% false-accept on Cosine >= 0.30
    expect(champion.strangerSpoofAttempted).toBe(true);
    expect(champion.strangerSpoofBlocked).toBe(true);
    expect(cosineSpoofed.strangerSpoofBlocked).toBe(false);

    // Tick-40 Enrolled Operator Barge-In flips believed target to Red & arrests speech mid-utterance
    let midRun = createVocalDuplexArcade(true, "concept-bell-vae", 42);
    for (let t = 0; t < 40; t++) midRun = stepVocalDuplexArcade(midRun);
    expect(midRun.tick).toBe(40);
    expect(midRun.speechArrested).toBe(true);
    expect(midRun.believedGoodColor).toBe("red");

    expect(champion.postBargeGood).toBeGreaterThanOrEqual(1);
    expect(champion.score).toBeGreaterThan(noEcho.score);
    expect(champion.score).toBeGreaterThan(cosineSpoofed.score);
  });

  test("5. stepCerebellumHemispheresLab: Zero-BP Purkinje adapts to 2.4x payload & Bilateral Trinary Callosum wins", () => {
    // Verify Demo 30 Exp 4 measured ablation constants
    expect(HEMISPHERE_ABLATION_SPECS["monolithic-shared"].dualTaskSymStressPct).toBeCloseTo(66.29, 2);
    expect(HEMISPHERE_ABLATION_SPECS["split-brain"].leftToRightSteerR2Pct).toBeCloseTo(-28.21, 2);
    expect(HEMISPHERE_ABLATION_SPECS["bilateral-trinary-callosum"].dualTaskSymStressPct).toBe(100.0);
    expect(HEMISPHERE_ABLATION_SPECS["bilateral-trinary-callosum"].callosumSilentPct).toBeCloseTo(67.11, 2);
    expect(HEMISPHERE_ABLATION_SPECS["bilateral-trinary-callosum"].rightServoHz).toBeCloseTo(658.5, 1);
    expect(HEMISPHERE_ABLATION_SPECS["bilateral-trinary-callosum"].leftLmHz).toBeCloseTo(74.3, 1);

    // Full challenge run: 2.4x Payload + Rough Terrain + Loud Chat with Cerebellum + Bilateral Trinary Callosum
    let withCerebellum = createCerebellumHemispheresLab({
      cerebellumOn: true,
      payloadDropped: true,
      hemisphereArch: "bilateral-trinary-callosum",
      roughTerrainShake: true,
      loudChatStream: true,
    });
    while (!withCerebellum.done) {
      withCerebellum = stepCerebellumHemispheresLab(withCerebellum);
    }
    expect(withCerebellum.purkinjeNorm).toBeGreaterThan(0.25);
    expect(withCerebellum.dockedSafeB).toBe(true);
    expect(withCerebellum.distToDockB).toBeLessThanOrEqual(0.13);
    expect(withCerebellum.energizedHazardHits).toBe(0);
    expect(withCerebellum.symbolicClarityPct).toBe(100);

    // M1 Alone (Cerebellum OFF) under 2.4x heavy payload sags short and fails to dock at Safe Dock B
    let noCerebellum = createCerebellumHemispheresLab({
      cerebellumOn: false,
      payloadDropped: true,
      hemisphereArch: "bilateral-trinary-callosum",
      roughTerrainShake: true,
      loudChatStream: true,
    });
    while (!noCerebellum.done) {
      noCerebellum = stepCerebellumHemispheresLab(noCerebellum);
    }
    expect(noCerebellum.dockedSafeB).toBe(false);
    expect(noCerebellum.distToDockB).toBeGreaterThan(withCerebellum.distToDockB);

    // Split-Brain (No Callosum) misses the Left->Right "REDIRECT DOCK B!" command when Dock A energizes
    let splitBrain = createCerebellumHemispheresLab({
      cerebellumOn: true,
      payloadDropped: true,
      hemisphereArch: "split-brain",
      roughTerrainShake: true,
      loudChatStream: true,
    });
    while (!splitBrain.done) {
      splitBrain = stepCerebellumHemispheresLab(splitBrain);
    }
    expect(splitBrain.dockedSafeB).toBe(false);
    expect(splitBrain.energizedHazardHits).toBeGreaterThan(0);
  });

  test("6. All 5 EmbodiedOmniLessons React hooks render Learn/Sandbox/Challenge views and run tools cleanly", () => {
    const hooks = [
      usePidVsNeuralLesson,
      useAiCarSimulatorLesson,
      useNineSenseReflexLesson,
      useVocalDuplexArcadeLesson,
      useCerebellumHemispheresLesson,
    ];
    for (const useLesson of hooks) {
      let view!: LessonView;
      const Probe = () => {
        view = useLesson();
        return createElement(
          "div",
          null,
          view.center("learn", null, () => {}),
          view.center("sandbox", null, () => {}),
          view.center("challenge", null, () => {}),
          view.inspector,
          view.properties,
          view.appearance,
          view.transform,
          view.report,
        );
      };
      const html = renderToString(createElement(Probe));
      expect(html).toContain("Challenge");
      expect(view.passed).toBe(false);
      expect(view.code.length).toBeGreaterThan(80);
      expect(typeof view.run("check")).toBe("string");
    }
  });
});
