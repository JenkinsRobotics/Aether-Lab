import { describe, expect, test } from "vitest";
import {
  DIFFUSION_TARGETS,
  SPOKEN_COMMANDS,
  SPRITE_IDS,
  createJepaSim,
  evalAlexNetShift,
  evalAudioSttTts,
  evalPlcNeuralGate,
  evalRnnGruTunnel,
  evalTransformerChat,
  evalVaeVsBells,
  initDiffusionTarget,
  playFormantCommandTts,
  stepDiffusionStudio,
  stepJepaWorldModel,
} from "./classicAiEngines";

describe("Classic AI & Modern Deep Learning Engines (8 Lessons)", () => {
  test("1. evalPlcNeuralGate: AND/OR/NOT, SR-Latch seal-in, E-Stop & Kleene -1/0/+1 wire-break safety", () => {
    // Momentary START latches motor ON
    const step1 = evalPlcNeuralGate({
      startBtn: true,
      stopBtn: false,
      tankLow: true,
      tankHigh: false,
      tempOk: true,
      guardClosed: true,
      eStopPressed: false,
      wireBreakFault: false,
      prevLatchRun: false,
      safetyMode: "kleene-interlock",
      tankLevel: 35,
    });
    expect(step1.latchRun).toBe(true);
    expect(step1.pumpOn).toBe(true);
    expect(step1.conveyorOn).toBe(true);
    expect(step1.interlockTrit).toBe(1);
    expect(step1.faultAlarm).toBe(false);

    // Releasing START keeps SR-Latch sealed in via Q(t-1)
    const step2 = evalPlcNeuralGate({
      startBtn: false,
      stopBtn: false,
      tankLow: false,
      tankHigh: false,
      tempOk: true,
      guardClosed: true,
      eStopPressed: false,
      wireBreakFault: false,
      prevLatchRun: step1.latchRun,
      safetyMode: "kleene-interlock",
      tankLevel: 60,
    });
    expect(step2.latchRun).toBe(true);
    expect(step2.heaterOn).toBe(true);

    // Pressing E-Stop immediately drops latch and all actuators
    const estop = evalPlcNeuralGate({
      startBtn: true,
      stopBtn: false,
      tankLow: true,
      tankHigh: false,
      tempOk: true,
      guardClosed: true,
      eStopPressed: true,
      wireBreakFault: false,
      prevLatchRun: true,
      safetyMode: "kleene-interlock",
    });
    expect(estop.latchRun).toBe(false);
    expect(estop.pumpOn).toBe(false);
    expect(estop.conveyorOn).toBe(false);
    expect(estop.interlockTrit).toBe(-1);

    // Sensor Wire-Break Fault: Kleene outputs 0 (Abstain/Hold) & prevents overflow, whereas Naive Binary runs blindly!
    const kleeneWireFault = evalPlcNeuralGate({
      startBtn: false,
      stopBtn: false,
      tankLow: false,
      tankHigh: true,
      tempOk: true,
      guardClosed: true,
      eStopPressed: false,
      wireBreakFault: true,
      prevLatchRun: true,
      safetyMode: "kleene-interlock",
      tankLevel: 95,
    });
    const naiveWireFault = evalPlcNeuralGate({
      startBtn: false,
      stopBtn: false,
      tankLow: false,
      tankHigh: true,
      tempOk: true,
      guardClosed: true,
      eStopPressed: false,
      wireBreakFault: true,
      prevLatchRun: true,
      safetyMode: "naive-binary",
      tankLevel: 95,
    });
    expect(kleeneWireFault.interlockTrit).toBe(0);
    expect(kleeneWireFault.pumpOn).toBe(false);
    expect(kleeneWireFault.conveyorOn).toBe(false);
    expect(kleeneWireFault.hazardPrevented).toBe(true);
    expect(kleeneWireFault.unsafeActuation).toBe(false);

    expect(naiveWireFault.unsafeActuation).toBe(true);
    expect(naiveWireFault.conveyorOn).toBe(true);
  });

  test("2. evalAlexNetShift: 12x12 sprites in [-3..+3], MLP collapse on |dx|+|dy|>=2 vs >94% AlexNet Conv+Pool & ResNet-18 skips", () => {
    // Centered (0, 0): both MLP and AlexNet classify all 4 sprites accurately
    for (const sp of SPRITE_IDS) {
      const center = evalAlexNetShift(sp, 0, 0, true);
      expect(center.grid).toHaveLength(12);
      expect(center.grid[0]).toHaveLength(12);
      expect(center.mlpPred).toBe(sp);
      expect(center.cnnPred).toBe(sp);
      expect(center.mlpShiftAcc).toBeGreaterThan(0.94);
      expect(center.cnnShiftAcc).toBeGreaterThan(0.94);
    }

    // Shifted |dx| + |dy| >= 2: Flat MLP collapses while 3x3 AlexNet Conv+MaxPool stays >94% shift-invariant
    for (const [dx, dy] of [[2, 0], [-2, 1], [3, -3], [-3, 2]] as const) {
      for (const sp of SPRITE_IDS) {
        const shifted = evalAlexNetShift(sp, dx, dy, true);
        expect(shifted.cnnPred).toBe(sp);
        expect(shifted.cnnShiftAcc).toBeGreaterThan(0.94);
        expect(shifted.mlpShiftAcc).toBeLessThan(0.3);
      }
    }

    // ResNet-18 skip highway toggle: 0.04 plain vanishing gradient vs 0.96 with skip connections
    const plain18 = evalAlexNetShift("t-shape", 1, -1, false);
    const skip18 = evalAlexNetShift("t-shape", 1, -1, true);
    expect(plain18.gradNormLayer1).toBeCloseTo(0.04, 2);
    expect(skip18.gradNormLayer1).toBeCloseTo(0.96, 2);
    expect(skip18.meanGridCnnAcc).toBeGreaterThan(0.94);
    expect(skip18.meanFarShiftMlpAcc).toBeLessThan(0.28);
  });

  test("3. evalRnnGruTunnel: 24-step dark corridor relay (RNN exponential fade vs GRU drift vs Pure-UP 100% Latch)", () => {
    for (const cue of [1, -1] as const) {
      const res = evalRnnGruTunnel(cue, 24, 0.15);
      expect(res.rnnTrace).toHaveLength(24);
      expect(res.gruTrace).toHaveLength(24);
      expect(res.upLatchTrace).toHaveLength(24);

      // Vanilla RNN exponentially fades near 0
      expect(res.rnnRetention).toBeLessThan(0.05);
      // LSTM/GRU retains intermediate signal but suffers continuous analog drift (< 1.0)
      expect(res.gruRetention).toBeGreaterThan(res.rnnRetention + 0.2);
      expect(res.gruRetention).toBeLessThan(0.75);
      // Pure-UP Step Latch holds 100% zero-decay retention across all 24 steps!
      expect(res.upLatchRetention).toBe(1.0);
      expect(res.upLatchTrace.every(v => v === cue)).toBe(true);
      expect(res.exitCorrect.upLatch).toBe(true);
    }
  });

  test("4. evalTransformerChat: live Q*K weights, Softmax O(T^2) RAM explosion vs Sliding ReLU^2 O(W), 6-MoE & chatbot", () => {
    const prompt = "The robot halted safely because it detected a broken sensor wire";
    const softmax32k = evalTransformerChat({
      prompt,
      attnMode: "softmax-full",
      contextLen: 32768,
      windowSize: 512,
    });
    const relu32k = evalTransformerChat({
      prompt,
      attnMode: "sliding-relu2",
      contextLen: 32768,
      windowSize: 512,
    });

    // Causal attention rows sum to ~1 and upper triangle is strictly 0
    softmax32k.attentionMatrix.forEach((row, i) => {
      const rowSum = row.reduce((a, b) => a + b, 0);
      expect(rowSum).toBeCloseTo(1.0, 2);
      for (let j = i + 1; j < row.length; j++) expect(row[j]).toBe(0);
    });

    // Softmax O(T^2) KV/attention RAM explodes at T=32768, whereas Sliding ReLU^2 stays tiny O(W) with exact zeros
    expect(softmax32k.kvCacheMB).toBeGreaterThan(50000);
    expect(relu32k.kvCacheMB).toBeLessThan(50);
    expect(relu32k.attnSparsity).toBeGreaterThan(0.25);
    expect(softmax32k.attnSparsity).toBe(0);

    // Aux-Free 6-Expert routing selects 2 specialists and keeps all 6 experts balanced
    expect(relu32k.experts).toHaveLength(6);
    expect(relu32k.experts.filter(e => e.selected)).toHaveLength(2);
    expect(relu32k.reply.length).toBeGreaterThan(15);

    // Custom user math prompt works deterministically
    const customMath = evalTransformerChat({ prompt: "Compute 21 + 21 please" });
    expect(customMath.reply).toContain("42");
  });

  test("5. initDiffusionTarget & stepDiffusionStudio: 16x16 forward noise (t=0..20) & reverse score denoising (t=20..0)", () => {
    for (const target of DIFFUSION_TARGETS) {
      // Forward diffusion from clean (t=0) to pure Gaussian static (t=20)
      let fwd = initDiffusionTarget(target, 0, 101);
      expect(fwd.grid).toHaveLength(16);
      expect(fwd.grid[0]).toHaveLength(16);
      expect(fwd.mse).toBe(0);

      for (let i = 0; i < 20; i++) {
        fwd = stepDiffusionStudio(fwd, "forward");
      }
      expect(fwd.t).toBe(20);
      expect(fwd.mse).toBeGreaterThan(0.18);

      // Step-by-step Reverse Score Denoising from pure static (t=20) back to crisp icon (t=0)
      let rev = initDiffusionTarget(target, 20, 2026);
      const initialStaticMse = rev.mse;
      expect(initialStaticMse).toBeGreaterThan(0.18);

      for (let i = 0; i < 20; i++) {
        rev = stepDiffusionStudio(rev, "reverse");
      }
      expect(rev.t).toBe(0);
      expect(rev.mse).toBeLessThan(0.005);
      expect(rev.cosineSim).toBeGreaterThan(0.99);
    }
  });

  test("6. evalVaeVsBells: 2D latent (z1, z2) 12x12 glyphs, VAE lighting blur & cosine false-accept vs Concept-Bells", () => {
    // Enrolled Alpha prototype under strong lighting shift (0.85)
    const bellKnown = evalVaeVsBells(-1.2, 1.2, 0.85, "concept-bells");
    const vaeKnown = evalVaeVsBells(-1.2, 1.2, 0.85, "raw-vae-cosine");
    expect(bellKnown.decodedGlyph12x12).toHaveLength(12);
    expect(bellKnown.decodedGlyph12x12[0]).toHaveLength(12);
    expect(bellKnown.isStranger).toBe(false);
    expect(bellKnown.matchedConcept).toContain("Alpha");
    expect(bellKnown.glyphSharpness).toBeGreaterThan(vaeKnown.glyphSharpness);

    // OOD Stranger near origin & far quadrant ray: Concept-Bells rejects, Naive Cosine falsely accepts!
    const bellOrigin = evalVaeVsBells(0.08, 0.08, 0, "concept-bells");
    const cosOrigin = evalVaeVsBells(0.08, 0.08, 0, "raw-vae-cosine");
    expect(bellOrigin.isStranger).toBe(true);
    expect(cosOrigin.isStranger).toBe(false);

    const bellFar = evalVaeVsBells(2.4, 2.4, 0, "concept-bells");
    const cosFar = evalVaeVsBells(2.4, 2.4, 0, "raw-vae-cosine");
    expect(bellFar.isStranger).toBe(true);
    expect(cosFar.isStranger).toBe(false);
  });

  test("7. stepJepaWorldModel: ball behind occluder [0.42..0.68] + falling snow (Pixel MSE explodes vs JEPA R^2 > 0.96)", () => {
    const calm = createJepaSim(0);
    let snowy = createJepaSim(0.9);
    expect(snowy.pixelMse).toBeGreaterThan(calm.pixelMse + 0.2);

    let sawOccluded = false;
    let sawEmergedRight = false;
    for (let i = 0; i < 40; i++) {
      snowy = stepJepaWorldModel(snowy, 0.9);
      if (snowy.ballX >= 0.42 && snowy.ballX <= 0.68) {
        expect(snowy.isOccluded).toBe(true);
        sawOccluded = true;
      }
      if (snowy.ballX > 0.72) sawEmergedRight = true;
    }

    expect(sawOccluded).toBe(true);
    expect(sawEmergedRight).toBe(true);
    expect(snowy.pixelMse).toBeGreaterThan(0.25);
    expect(snowy.jepaLatentMse).toBeLessThan(0.005);
    expect(snowy.jepaR2).toBeGreaterThan(0.96);
    expect(snowy.jepaR2).toBeGreaterThan(snowy.pixelR2 + 0.2);
  });

  test("8. evalAudioSttTts & playFormantCommandTts: 16x24 Mel-spectrograms, noisy SNR STT & safe WebAudio no-op", () => {
    for (const cmd of SPOKEN_COMMANDS) {
      const res = evalAudioSttTts(cmd, 2, true);
      expect(res.cleanMel16x24).toHaveLength(16);
      expect(res.cleanMel16x24[0]).toHaveLength(24);
      expect(res.decodedCommand).toBe(cmd);
      expect(res.werBench.denoisedAcc).toBeGreaterThan(res.werBench.naiveAcc);
    }

    // Safe no-op in headless Node / Vitest environment where AudioContext is undefined
    const ttsRes = playFormantCommandTts("HALT");
    if (typeof AudioContext === "undefined") {
      expect(ttsRes.played).toBe(false);
    }
  });
});
