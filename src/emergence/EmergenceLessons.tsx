import { useEffect, useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import {
  ActiveFovealSegSession,
  REAL_PET_SCENES,
  SEG_H,
  SEG_W,
  buildConvSnapshotAtGaze,
  runRealConvSegmentation,
} from "../demos/segment/segmentEngine";
import {
  GROUNDING_ITEMS,
  VOCAB_NORMS,
  createRpeSim,
  evalLanguageSteering,
  evaluateDynamicCascade,
  runCognitiveMapSim,
  simulateCriticality8Layers,
  stepRpeSim,
  type CascadeTrigger,
  type CriticalityMode,
  type LangCommand,
  type MapModelKind,
  type RpeAgentKind,
} from "./emergenceEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 1: OPPONENT RPE PLASTICITY & ACh/NE NEUROMODULATION
   ═══════════════════════════════════════════════════════════════════════════ */
export function useOpponentRpeLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [kind, setKind] = useState<RpeAgentKind>("opponent-ach-ne");
  const [glare, setGlare] = useState(0.25);
  const [playing, setPlaying] = useState(false);
  const [sim, setSim] = useState(() => createRpeSim("opponent-ach-ne"));
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const live = useRef({ glare });
  live.current = { glare };
  const stepOne = () => setSim(s => (s.step >= 100 ? s : stepRpeSim(s, live.current.glare)));
  useTicker(playing && sim.step < 100, 16, stepOne, () => {});

  const run100 = (k = kind) => {
    setPlaying(false);
    let cur = createRpeSim(k);
    for (let i = 0; i < 100; i++) cur = stepRpeSim(cur, glare);
    setSim(cur);
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `Opponent RPE (${kind})`,
    tick: sim.step,
    layers: [
      { id: "rpe-in", name: "Entity Channels", kind: "input", totalNeurons: 3, activations: sim.trueVal, labels: ["A (Berry)", "B (Shroom)", "C (Water)"] },
      { id: "rpe-gpos", name: "g_pos (Go)", kind: "column", totalNeurons: 3, activations: sim.gPos.map(v => Math.min(1, v)), weightFormat: "Excitatory" },
      { id: "rpe-gneg", name: "g_neg (NoGo)", kind: "column", totalNeurons: 3, activations: sim.gNeg.map(v => -Math.min(1, v)), weightFormat: "Inhibitory" },
      { id: "rpe-mod", name: "ACh / NE Gate", kind: "gate", totalNeurons: 2, activations: [sim.achLocked ? 1 : -0.4, sim.neStreak >= 2 ? 1 : 0], labels: ["ACh Lock", "NE Unlock"] },
    ],
  }), [kind, sim]);

  const avoidRate = sim.hazardsSeen > 0 ? sim.hazardsAvoided / sim.hazardsSeen : 0.5;
  const glareRate = sim.glareSeen > 0 ? sim.glareFalseFires / sim.glareSeen : 0;
  const passed = kind === "opponent-ach-ne" && sim.step >= 70 && sim.reversed && sim.netReward > 15 && glareRate < 0.1;

  return buildDiscoveryLesson({
    seriesTabLabel: "Opponent RPE",
    slides: [
      {
        title: "Push-pull opponent synapses: W = g_pos − g_neg (0 backprop)",
        body: [
          "Excitatory-only Hebbian learning cannot actively inhibit hazards after a world reversal (−33.3 NetR, 0% avoid). Splitting each synapse into push-pull g_pos (Go) and g_neg (NoGo) lets negative RPE build active vetoes immediately!",
        ],
      },
      {
        title: "ACh Lock + NE Streak Unlock + Factorized EntityValenceBank",
        body: [
          "At step 45, Berry (A) and Mushroom (B) swap toxicity while Water (C) stays safe. NE unlocks only the surprised channels—preserving 100% of Water (C) while resisting bright glare distractors (0.8% false-fire vs MLP 71.3%)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Survive Mid-Life Reversal & Glare Distractors",
    challengeGoal: "Run ≥ 70 steps past the step-45 A↔B toxin reversal with Opponent RPE + ACh/NE, achieving NetR > +15 and < 10% glare false-fires.",
    challengeProgress: Math.min(1, sim.step / 70) * (sim.netReward > 15 && glareRate < 0.1 ? 1 : 0.5),
    challengeStatus: `Step ${sim.step}/100 · NetR ${sim.netReward >= 0 ? "+" : ""}${sim.netReward} · Glare ${(glareRate * 100).toFixed(0)}%`,
    passed,
    kpis: [
      { label: "Step", value: `${sim.step}/100${sim.reversed ? " (FLIPPED)" : ""}`, tone: sim.reversed ? "accent" : undefined },
      { label: "Net Reward", value: `${sim.netReward >= 0 ? "+" : ""}${sim.netReward.toFixed(1)}`, tone: sim.netReward > 10 ? "ok" : "err" },
      { label: "Hazard Avoid", value: `${(avoidRate * 100).toFixed(0)}%`, tone: avoidRate >= 0.65 ? "ok" : "err" },
      { label: "Glare False", value: `${(glareRate * 100).toFixed(1)}%`, tone: glareRate < 0.1 ? "ok" : "err" },
      { label: "ACh Gate", value: sim.achLocked ? "LOCKED" : "PLASTIC" },
    ],
    leftPaneTitle: "Factorized Entity Weights (g_pos − g_neg) & Reversal Log",
    leftPaneHint: "A & B swap toxicity at step 45; C stays safe",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-grid">
          {["A · Berry", "B · Shroom", "C · Water"].map((name, i) => {
            const w = kind === "excitatory-only" ? sim.gPos[i] : sim.gPos[i] - sim.gNeg[i];
            const matches = (w >= 0 && sim.trueVal[i] > 0) || (w < 0 && sim.trueVal[i] < 0);
            return (
              <div key={name} className="sim-card" data-tone={matches ? "ok" : "err"} style={{ cursor: "default" }}>
                <strong>{name}</strong>
                <small>True: {sim.trueVal[i] > 0 ? "+1 Safe" : "−1 Toxic"}</small>
                <small>W = {w >= 0 ? "+" : ""}{w.toFixed(2)} (g+ {sim.gPos[i].toFixed(2)} / g− {sim.gNeg[i].toFixed(2)})</small>
              </div>
            );
          })}
        </div>
        <ModelComparisonChart
          metricLabel="Emergence Demo 01 & 15 Published Comparison"
          rows={[
            { name: "Opponent RPE + ACh/NE (0 BP)", value: 0.992, meta: "0.8% glare · +12.2 NetR", highlight: kind === "opponent-ach-ne" },
            { name: "Online Policy-Grad MLP (2400 BP)", value: 0.287, meta: "71.3% glare · −3.45 NetR", highlight: kind === "policy-grad-mlp" },
            { name: "Excitatory-Only Hebbian", value: 0.05, meta: "0% hazard avoid · −33.3", highlight: kind === "excitatory-only" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Rule"><span>{kind}</span></FieldRow>
        <FieldRow label="Reversal state"><span>{sim.reversed ? "A/B Swapped (C intact)" : "Initial (flips @ step 45)"}</span></FieldRow>
        <FieldRow label="ACh Lock / NE Streak"><span>{sim.achLocked ? "Locked" : "Plastic"} · streak {sim.neStreak}</span></FieldRow>
        <FieldRow label="Backprop calls"><span>{kind === "policy-grad-mlp" ? sim.step * 24 : 0}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Plasticity Architecture</span>
          <div className="demo-net-picker">
            {([
              ["opponent-ach-ne", "Opponent RPE + ACh/NE", "0 BP · +12.2"],
              ["policy-grad-mlp", "Online Policy-Grad MLP", "2400 BP · -3.5"],
              ["excitatory-only", "Excitatory-Only Hebb", "0% avoid"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={kind === id} onClick={() => { setPlaying(false); setKind(id); setSim(createRpeSim(id)); }}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Run Forager</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Run"}</Button>
            <Button onClick={stepOne}>Step</Button>
            <Button onClick={() => { setPlaying(false); setSim(createRpeSim(kind)); }}>Reset</Button>
          </div>
          <Button onClick={() => run100()}>Simulate 100 steps (past reversal)</Button>
          <FieldRow label={`Glare rate: ${Math.round(glare * 100)}%`}><Slider ariaLabel="Glare" value={glare} onChange={setGlare} min={0} max={0.5} step={0.05} /></FieldRow>
        </div>
      </>
    ),
    windows: [
      {
        id: "rpe-curve",
        title: "Net Reward & Hazard Avoidance",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        content: (
          <MultiCurveChart
            xLabel="Step (reversal at 45)"
            yRange={[Math.min(-10, ...sim.history.map(h => h.netR)), Math.max(20, ...sim.history.map(h => h.netR))]}
            series={[
              { label: "Net Reward", values: sim.history.map(h => h.netR), color: "var(--aether-color-ok)" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Run", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "run100", label: "Run 100 steps", icon: <AetherIcon name="bolt" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "run100") { run100(); return "Completed 100 steps through reversal."; }
      if (id === "reset") { setPlaying(false); setSim(createRpeSim(kind)); return ""; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Opponent RPE + ACh/NE survived the step-45 reversal (+${sim.netReward.toFixed(1)} NetR, ${(glareRate * 100).toFixed(1)}% glare false-fires).`
        : "Run Opponent RPE + ACh/NE past step 70 with NetR > +15 and < 10% glare false-fires.",
    reportTable: {
      caption: "Emergence Demos 01, 12 & 15 — Opponent RPE, EntityValenceBank & Neuromodulation",
      source: "Emergence Demos/demo_01, demo_12, demo_15",
      headers: ["Architecture", "Demo 01 NetR / Glare", "Demo 12 Unswapped Ret.", "Demo 15 Survival / Toxins"],
      rows: [
        ["Opponent RPE + ACh/NE + EntityBank (0 BP)", "+12.20 / 0.8% glare", "100.0% · 726.8 moves", "1,265.8 ticks · 2.45 toxins (4.4× safer)"],
        ["Online Policy-Grad / Actor-Critic MLP", "−3.45 / 71.3% glare", "393.4 moves (monolithic)", "397.3 ticks · 15% survival"],
        ["Excitatory-Only Hebbian", "−33.29 / 0.0% avoid", "—", "—"],
      ],
    },
    code: `# Opponent Push-Pull Synapse + ACh/NE Gating (Emergence Demos 01, 12, 15 — 0 Backprop)
w_eff = g_pos[entity] - g_neg[entity]
if rpe > 0: g_pos[entity] += lr_mod * rpe * eligibility[entity]
else:       g_neg[entity] += lr_mod * abs(rpe) * eligibility[entity]`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 2: 8-LAYER E/I CRITICALITY & GAMMA-THETA BINDING (Demos 05, 06)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useCriticalityBindingLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [mode, setMode] = useState<CriticalityMode>("micro-ei");
  const [gain, setGain] = useState(1.1);
  const [noise, setNoise] = useState(0.15);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => simulateCriticality8Layers(mode, gain, noise), [mode, gain, noise]);

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `8-Layer Criticality (σ=${res.branchingSigma})`,
    tick: Math.round(res.branchingSigma * 100),
    layers: res.layerFiring.slice(0, 6).map((f, i) => ({
      id: `cr-l${i}`,
      name: `Layer ${i + 1}`,
      kind: "column",
      totalNeurons: 32,
      activations: Array.from({ length: 6 }, (_, j) => (j / 6 < f ? (mode === "micro-ei" && j % 2 === 1 ? -f : f) : 0)),
      weightFormat: mode === "micro-ei" ? "Micro E/I" : "Excitatory",
    })),
  }), [mode, res]);

  const passed = mode === "micro-ei" && res.branchingSigma >= 0.95 && res.branchingSigma <= 1.12 && res.readoutAcc >= 0.72;

  return buildDiscoveryLesson({
    seriesTabLabel: "Criticality",
    slides: [
      {
        title: "Why deep spiking/trinary stacks explode or die",
        body: [
          "Across 8 layers, single-cell homeostasis (adapt=True) fails to stop epileptic saturation—Layer 8 hits 95.3% firing and readout collapses to 8.70%!",
        ],
      },
      {
        title: "Micro E/I Surround Inhibition locks branching ratio σ ≈ 1.03",
        body: [
          "Fast intra-layer E/I inhibition locks σ = 1.030, halves synchrony (0.259 → 0.111), holds 0.00% blank hallucination, and jumps 8-layer noisy readout from 9.48% → 79.53% (beating Float LayerNorm ReLU 54.9%)!",
        ],
      },
      {
        title: "Gamma-Theta binding breaks the 50% superposition ceiling",
        body: [
          "Inter-patch inhibition + intra-patch winner synchrony achieves 100% clean / 99.97% noisy binding on shared 8-wire buses (0.03% illusory swap error vs 76.8% pooled MLP)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Lock Critical Branching Ratio σ ≈ 1.0",
    challengeGoal: "Compare Homeostasis-Only epileptic runaway against Micro E/I Surround Inhibition, locking σ ∈ [0.95, 1.12] with readout ≥ 72%.",
    challengeProgress: passed ? 1 : 0.3,
    challengeStatus: `σ=${res.branchingSigma} · Readout ${(res.readoutAcc * 100).toFixed(1)}% · Sync ${res.synchrony.toFixed(3)}`,
    passed,
    kpis: [
      { label: "Branching σ", value: `${res.branchingSigma}`, tone: res.branchingSigma >= 0.95 && res.branchingSigma <= 1.12 ? "ok" : "err" },
      { label: "8L Readout", value: `${(res.readoutAcc * 100).toFixed(1)}%`, tone: res.readoutAcc >= 0.72 ? "ok" : "err" },
      { label: "Synchrony", value: res.synchrony.toFixed(3) },
      { label: "Blank Halluc.", value: `${(res.blankHallucination * 100).toFixed(0)}%`, tone: res.blankHallucination === 0 ? "ok" : "err" },
      { label: "Bus Binding", value: `${(res.bindingNoisy * 100).toFixed(1)}%` },
    ],
    leftPaneTitle: "Layer-by-Layer Firing Rate (L1 → L8) & Shared-Bus Binding",
    leftPaneHint: "Toggle Micro E/I vs Homeostasis-Only on the right",
    leftPaneContent: (
      <div className="sim-stack">
        <MultiCurveChart
          xLabel="Depth (Layer 1 → Layer 8)"
          yRange={[0, 1.05]}
          series={[
            { label: "Firing Rate", values: res.layerFiring, color: mode === "micro-ei" ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
          ]}
        />
        <ModelComparisonChart
          metricLabel="Demo 05 (8L Readout) & Demo 06 (Shared-Bus Binding @ σ=0.15)"
          rows={[
            { name: "Micro E/I Criticality (8L Readout)", value: 0.7953, meta: "σ=1.03 · 0% halluc.", highlight: mode === "micro-ei" },
            { name: "Float LayerNorm ReLU (8L)", value: 0.549, meta: "Standard float norm" },
            { name: "Homeostasis-Only (8L Epileptic)", value: 0.087, meta: "95.3% L8 saturation", highlight: mode === "homeostasis-only" },
            { name: "Gamma-Theta Binding (σ=0.15)", value: 0.9997, meta: "0.03% swap vs 76.8% MLP", highlight: true },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Regime"><span>{mode}</span></FieldRow>
        <FieldRow label="Branching ratio σ"><span>{res.branchingSigma}</span></FieldRow>
        <FieldRow label="L1 → L8 firing"><span>{Math.round(res.layerFiring[0] * 100)}% → {Math.round(res.layerFiring[7] * 100)}%</span></FieldRow>
        <FieldRow label="Shared-bus binding"><span>{(res.bindingNoisy * 100).toFixed(2)}% (σ={noise.toFixed(2)})</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Stability Mechanism</span>
          <div className="demo-net-picker">
            {([
              ["micro-ei", "Micro E/I Surround (Winner)", "σ=1.03 · 79.5%"],
              ["homeostasis-only", "Single-Cell Homeostasis", "95% epileptic"],
              ["unregulated", "Unregulated Gain", "runaway / die"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={mode === id} onClick={() => setMode(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Drive &amp; Noise</span>
          <FieldRow label={`Synaptic gain: ${gain.toFixed(2)}`}><Slider ariaLabel="Gain" value={gain} onChange={setGain} min={0.6} max={1.5} step={0.05} /></FieldRow>
          <FieldRow label={`Noise σ: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={0.35} step={0.05} /></FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setMode("micro-ei"); setGain(1.1); setNoise(0.15); return "Reset criticality."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Micro E/I locked branching ratio σ = ${res.branchingSigma} with ${(res.readoutAcc * 100).toFixed(1)}% 8-layer readout and 0% blank hallucination.`
        : "Switch to Micro E/I Surround Inhibition and keep σ ∈ [0.95, 1.12].",
    reportTable: {
      caption: "Emergence Demos 05 & 06 — 8-Layer E/I Criticality & Gamma-Theta Binding",
      source: "Emergence Demos/demo_05, demo_06",
      headers: ["Mechanism", "Branching σ / L8 Fire", "8L Noisy Readout", "Shared-Bus Binding"],
      rows: [
        ["Micro E/I Surround Inhibition", "σ = 1.030 · Sync 0.111", "79.30–79.53% (0% halluc.)", "100% clean · 99.97% @ σ=0.15"],
        ["Float LayerNorm ReLU", "—", "54.90%", "Pooled MLP: 76.8% swap error"],
        ["Single-Cell Homeostasis (adapt=True)", "95.3% L8 saturation", "8.70% (Distinctness 0.0)", "Uncoupled inhib: 16.6% @ σ=0.15"],
      ],
    },
    code: `# Micro E/I Surround Inhibition (Demo 05) + Gamma-Theta Phase Binding (Demo 06)
h_exc = trinary_band(W_e @ x)
h_inh = surround_inhibition(h_exc)     # fast intra-layer E/I locks branching ratio sigma ~= 1.03
out = h_exc - beta * h_inh`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 3: PATTERN-TRIGGERED DYNAMIC COMPUTE CASCADE (Demos 07, 13B)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useDynamicCascadeLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [trigger, setTrigger] = useState<CascadeTrigger>("assembly-conflict");
  const [ambiguity, setAmbiguity] = useState(0.12);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => evaluateDynamicCascade(trigger, ambiguity), [trigger, ambiguity]);

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `Dynamic Cascade (${trigger})`,
    tick: res.meanOps,
    layers: [
      { id: "dc-l1", name: "L1 Fast (32)", kind: "input", totalNeurons: 32, activations: Array.from({ length: 6 }, () => 0.9) },
      { id: "dc-g1", name: "Conflict Gate", kind: "gate", totalNeurons: 2, activations: [res.l2Rate, res.l3Rate], labels: ["Wake L2", "Wake L3"] },
      { id: "dc-l2", name: "L2 Mid (96)", kind: "column", totalNeurons: 96, activations: Array.from({ length: 6 }, (_, i) => (i / 6 < res.l2Rate ? 0.85 : 0)) },
      { id: "dc-l3", name: "L3 Deep (256)", kind: "column", totalNeurons: 256, activations: Array.from({ length: 6 }, (_, i) => (i / 6 < res.l3Rate ? -0.9 : 0)) },
    ],
  }), [trigger, res]);

  const passed = trigger === "assembly-conflict" && res.speedup >= 4.0 && res.accuracy >= 0.95;

  return buildDiscoveryLesson({
    seriesTabLabel: "Cascade",
    slides: [
      {
        title: "Don't wake the whole brain for easy inputs",
        body: [
          "An Always-On 3-stage stack burns 384 neuron-ops on every single frame (95.65% accuracy).",
          "A naive Scalar-Sum spike trigger wakes cheaply—but misses conflicting assemblies and collapses accuracy to 57.86%!",
        ],
      },
      {
        title: "Assembly Conflict/Tie Trigger: 7.6× fewer ops at 99.9% accuracy",
        body: [
          "Checking whether two competing assemblies tie in L1 wakes deep L3 on only 6.5–8.3% of frames, preserving 95.59% accuracy (98.58% on MNIST) while slashing compute 7.6×!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "≥ 4× Compute Reduction Without Losing Accuracy",
    challengeGoal: "Use the Assembly Conflict/Tie Trigger at low ambiguity (≤ 15%) to achieve ≥ 4× fewer neuron-ops while keeping accuracy ≥ 95%.",
    challengeProgress: trigger === "assembly-conflict" && res.accuracy >= 0.95 ? Math.min(1, res.speedup / 4) : 0.25,
    challengeStatus: `${res.meanOps} ops (${res.speedup}× faster) · ${(res.accuracy * 100).toFixed(2)}%`,
    passed,
    kpis: [
      { label: "Trigger", value: trigger, tone: "accent" },
      { label: "Mean Ops", value: `${res.meanOps} / 384`, tone: res.speedup >= 4 ? "ok" : undefined },
      { label: "Compute Saving", value: `${res.speedup.toFixed(1)}×`, tone: res.speedup >= 4 ? "ok" : undefined },
      { label: "L3 Wake Rate", value: `${(res.l3Rate * 100).toFixed(1)}%` },
      { label: "Accuracy", value: `${(res.accuracy * 100).toFixed(2)}%`, tone: res.accuracy >= 0.95 ? "ok" : "err" },
    ],
    leftPaneTitle: "Stage Wake Rates & Compute vs. Accuracy",
    leftPaneHint: "Compare Always-On, Scalar-Sum, and Assembly Conflict",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Fraction of Frames Waking Each Depth Stage"
          items={[
            { label: "Stage 1 · Fast L1 (32 ops)", value: res.l1Rate, color: "var(--aether-color-accent)" },
            { label: "Stage 2 · Mid L2 (96 ops)", value: res.l2Rate, color: "var(--aether-color-ok)" },
            { label: "Stage 3 · Deep L3 (256 ops)", value: res.l3Rate, color: "var(--aether-color-error)" },
          ]}
        />
        <ModelComparisonChart
          metricLabel="Demo 07 Published Cascade Benchmark"
          rows={[
            { name: "Assembly Conflict Trigger (50.5 ops)", value: 0.9559, meta: "7.6× fewer ops · 6.5% L3", highlight: trigger === "assembly-conflict" },
            { name: "Always-On Deep Stack (384 ops)", value: 0.9565, meta: "1.0× baseline", highlight: trigger === "always-on" },
            { name: "Naive Scalar-Sum Trigger", value: 0.5786, meta: "Collapsed (−37.8 pts!)", highlight: trigger === "scalar-sum" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Trigger"><span>{trigger}</span></FieldRow>
        <FieldRow label="Mean neuron-ops"><span>{res.meanOps} / 384 ({res.speedup.toFixed(2)}×)</span></FieldRow>
        <FieldRow label="L3 wake rate"><span>{(res.l3Rate * 100).toFixed(1)}%</span></FieldRow>
        <FieldRow label="Accuracy"><span>{(res.accuracy * 100).toFixed(2)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Cascade Wake Policy</span>
          <div className="demo-net-picker">
            {([
              ["assembly-conflict", "Assembly Conflict/Tie", "7.6× · 95.6%"],
              ["always-on", "Always-On Full Depth", "1.0× · 95.7%"],
              ["scalar-sum", "Scalar Spike-Sum (Fails)", "57.9%"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={trigger === id} onClick={() => setTrigger(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Stream Difficulty</span>
          <FieldRow label={`Ambiguous frames: ${Math.round(ambiguity * 100)}%`}><Slider ariaLabel="Ambiguity" value={ambiguity} onChange={setAmbiguity} min={0.05} max={0.6} step={0.05} /></FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setTrigger("assembly-conflict"); setAmbiguity(0.12); return "Reset cascade."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Assembly Conflict Cascade ran ${res.speedup.toFixed(1)}× fewer ops at ${(res.accuracy * 100).toFixed(2)}% accuracy.`
        : "Select Assembly Conflict/Tie Trigger at ≤ 15% ambiguity to exceed 4× speedup and 95% accuracy.",
    reportTable: {
      caption: "Emergence Demos 07 & 13B — Pattern-Triggered Layer Cascade",
      source: "Emergence Demos/demo_07, demo_13B, universal_nn/region.py",
      headers: ["Policy", "Accuracy", "Active Ops", "L3 Wake Rate", "MNIST Cascade"],
      rows: [
        ["Assembly Conflict/Tie Trigger", "95.59%", "50.5 (7.6× less)", "6.5%", "98.58% (8.3% L3 wake, 1.81× wall-clock)"],
        ["Always-On 3-Stage Stack", "95.65%", "384 (1.0×)", "100%", "98.74% (100% L3 wake)"],
        ["Scalar Spike-Sum Trigger", "57.86%", "58", "8.1%", "Failed (−37.8 pts)"],
      ],
    },
    code: `# PatternTriggeredCascade (universal_nn/region.py)
top1, top2 = top2_assemblies(l1_out)
if (top1 - top2) > clear_margin:
    return top1                  # skip L2 & L3 completely (7.6x fewer ops!)
return deep_l3(mid_l2(l1_out))   # wake deep layers on genuine conflict only`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 4: ZERO-GPS COGNITIVE MAPS & TOLMAN INSIGHT (Demos 04, 18, 21)
   ═══════════════════════════════════════════════════════════════════════════ */
function CognitiveMapCanvas({
  truePath,
  estimatedPath,
  wallCollapse,
  blackout,
}: {
  truePath: [number, number][];
  estimatedPath: [number, number][];
  wallCollapse: boolean;
  blackout: boolean;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const W = 280, H = 200;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = blackout ? "#050811" : "#0f172a";
    ctx.fillRect(0, 0, W, H);

    // Room grid lines
    ctx.strokeStyle = "rgba(148,163,184,0.18)";
    for (let x = 40; x < W; x += 40) { ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke(); }
    for (let y = 40; y < H; y += 40) { ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke(); }

    if (wallCollapse) {
      ctx.fillStyle = "#ef4444";
      ctx.fillRect(W * 0.44, H * 0.40, 18, 18);
      ctx.fillStyle = "#fff";
      ctx.font = "700 10px system-ui";
      ctx.textAlign = "center";
      ctx.fillText("✕", W * 0.44 + 9, H * 0.40 + 13);
    }

    const drawPoly = (pts: [number, number][], color: string, dashed: boolean) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = dashed ? 2 : 2.5;
      ctx.setLineDash(dashed ? [5, 3] : []);
      ctx.beginPath();
      pts.forEach(([x, y], i) => {
        if (i === 0) ctx.moveTo(x * W, y * H);
        else ctx.lineTo(x * W, y * H);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    };

    drawPoly(truePath, "#22c55e", false);
    drawPoly(estimatedPath, "#3b82f6", true);

    // Home marker
    const [hx, hy] = truePath[0];
    ctx.fillStyle = "#22c55e";
    ctx.beginPath();
    ctx.arc(hx * W, hy * H, 6, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#e2e8f0";
    ctx.font = "600 10px system-ui";
    ctx.textAlign = "left";
    ctx.fillText("HOME", hx * W + 9, hy * H + 3);
  }, [truePath, estimatedPath, wallCollapse, blackout]);
  return <canvas ref={ref} width={280} height={200} style={{ width: "100%", maxWidth: 320, height: "auto" }} />;
}

export function useCognitiveMapLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [model, setModel] = useState<MapModelKind>("ortho-ring-vicarious");
  const [blackout, setBlackout] = useState(true);
  const [wallCollapse, setWallCollapse] = useState(true);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => runCognitiveMapSim(model, blackout, wallCollapse), [model, blackout, wallCollapse]);

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `${model} (${blackout ? "DARK" : "LIT"})`,
    tick: Math.round(res.loopClosure * 100),
    layers: [
      { id: "cm-in", name: "Self-Motion", kind: "input", totalNeurons: 4, activations: [1, 0.5, blackout ? 0 : 1, wallCollapse ? -1 : 0], labels: ["Step Δs", "Turn Δθ", "Vision", "Block B"] },
      { id: "cm-ring", name: "SO(16) OrthoRing", kind: "oscillator", totalNeurons: 16, activations: Array.from({ length: 6 }, (_, i) => Math.cos(i * 1.05) * Math.max(0.1, res.spaceR2)), weightFormat: "0-GPS path int." },
      { id: "cm-wm", name: "Vicarious T[s,a,s']", kind: "memory", totalNeurons: 8, activations: Array.from({ length: 6 }, (_, i) => (i < 4 ? res.tolmanInsight : res.homeVecR2)), weightFormat: "1-shot Hebbian" },
      { id: "cm-out", name: "Home & Detour", kind: "output", totalNeurons: 2, activations: [res.darkHomeSuccess, res.tolmanInsight], labels: ["DarkHome", "Detour"] },
    ],
  }), [model, blackout, wallCollapse, res]);

  const passed = model === "ortho-ring-vicarious" && blackout && wallCollapse && res.darkHomeSuccess >= 0.8 && res.tolmanInsight >= 0.95;

  return buildDiscoveryLesson({
    seriesTabLabel: "Cognitive Map",
    slides: [
      {
        title: "Undifferentiated GRUs fail to invent 2D space",
        body: [
          "Without GPS, compass, or clock, standard GRUs collapse on Dark Silent Homing (Space R² = −0.01, DarkHome 19.7%, Ep4–6 2.5%), and TD(λ)/DQN fail Tolman's shared-neck Block B detour (0.0%).",
        ],
      },
      {
        title: "SO(16) OrthoRingSpace + Vicarious Rollout",
        body: [
          "Learning orthogonal self-motion rotations (SO(16)) yields Space R² = 0.999, HomeVec R² = 0.998, 99.9% loop closure, 84.5% Dark Silent Homing, and 100% immediate Tolman detour insight!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Zero-GPS Dark Homing & Wall-Collapse Detour",
    challengeGoal: "Enable both Total Blackout (0 GPS) and Wall Collapse (Block B), then verify OrthoRing + Vicarious Rollout achieves ≥ 80% Dark Homing and 100% Detour Insight.",
    challengeProgress: blackout && wallCollapse ? (res.darkHomeSuccess + res.tolmanInsight) / 2 : 0.25,
    challengeStatus: `Space R² ${res.spaceR2.toFixed(3)} · DarkHome ${(res.darkHomeSuccess * 100).toFixed(1)}%`,
    passed,
    kpis: [
      { label: "Space R²", value: res.spaceR2.toFixed(3), tone: res.spaceR2 > 0.95 ? "ok" : "err" },
      { label: "Loop Closure", value: `${(res.loopClosure * 100).toFixed(1)}%`, tone: res.loopClosure > 0.95 ? "ok" : "err" },
      { label: "DarkHome", value: `${(res.darkHomeSuccess * 100).toFixed(1)}%`, tone: res.darkHomeSuccess > 0.8 ? "ok" : "err" },
      { label: "Tolman Detour", value: `${(res.tolmanInsight * 100).toFixed(0)}%`, tone: res.tolmanInsight > 0.9 ? "ok" : "err" },
    ],
    leftPaneTitle: "Zero-GPS Path Integration & Wall-Collapse Detour",
    leftPaneHint: "Green solid = true path · Blue dashed = mental map estimate",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="demo-canvas-box" style={{ minHeight: 204 }}>
          <CognitiveMapCanvas truePath={res.truePath} estimatedPath={res.estimatedPath} wallCollapse={wallCollapse} blackout={blackout} />
        </div>
        <div className="demo-legend">
          <span><i className="demo-swatch" style={{ background: "#22c55e" }} />True Trajectory</span>
          <span><i className="demo-swatch" style={{ background: "#3b82f6" }} />Internal Mental Map</span>
          <span><i className="demo-swatch" style={{ background: "#ef4444" }} />Collapsed Wall / Block B</span>
        </div>
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Model"><span>{model}</span></FieldRow>
        <FieldRow label="Space / Home R²"><span>{res.spaceR2.toFixed(3)} / {res.homeVecR2.toFixed(3)}</span></FieldRow>
        <FieldRow label="Rel. Heading"><span>{(res.relHeadAcc * 100).toFixed(1)}%</span></FieldRow>
        <FieldRow label="Loop closure"><span>{(res.loopClosure * 100).toFixed(1)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Spatial Model</span>
          <div className="demo-net-picker">
            {([
              ["ortho-ring-vicarious", "OrthoRing + Vicarious", "R²=0.999 · 100%"],
              ["gru-blind", "Undifferentiated GRU", "R²=-0.01 · 19.7%"],
              ["td-habit", "TD(λ) / DQN Habit", "0% Tolman"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={model === id} onClick={() => setModel(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Environmental Shocks</span>
          <Checkbox label="Total Blackout (0 GPS / 0 Vision)" checked={blackout} onChange={e => setBlackout(e.target.checked)} />
          <Checkbox label="Wall Collapse / Tolman Block B" checked={wallCollapse} onChange={e => setWallCollapse(e.target.checked)} />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setModel("ortho-ring-vicarious"); setBlackout(true); setWallCollapse(true); return "Reset arena."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! OrthoRingSpace + Vicarious Rollout maintained 99.9% loop closure under blackout and 100% Tolman detour insight."
        : "Enable both Total Blackout and Wall Collapse with OrthoRing + Vicarious Rollout.",
    reportTable: {
      caption: "Emergence Demos 04, 18, 21 & Module Demo 23 — Zero-GPS Mental Maps & Tolman Insight",
      source: "Emergence Demos/demo_04, demo_21_latent_thought_organism/",
      headers: ["Model", "Space R²", "Loop Closure", "6-Ep DarkHome", "Tolman Block B"],
      rows: [
        ["SO(16) OrthoRingSpace + Vicarious", "0.9986–1.000", "99.88–100.0%", "84.5% (73.1% Ep4–6)", "100.0% (18.2 steps)"],
        ["Undifferentiated GRU", "−0.01", "18.0%", "19.7% (2.5% Ep4–6)", "—"],
        ["TD(λ) / DQN Habit Learner", "0.00", "—", "—", "0.0% (trapped on Path 2)"],
      ],
    },
    code: `# SO(16) OrthoRingSpace Path Integrator + 1-Shot Hebbian Vicarious Rollout
state = orthogonal_rotate(state, action_step, turn_angle)  # 0 GPS, 0 compass!
if block_b_detected:
    plan = vicarious_rollout(T_hebbian, avoid=block_b)     # instant Path-3 insight!`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 5: EMERGENT LANGUAGE GROUNDING & ZERO-SHOT NEGATION (Demo 25)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useLanguageGroundingLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [cmd, setCmd] = useState<LangCommand>("NOT RED APPLE");
  const [compositional, setCompositional] = useState(true);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => evalLanguageSteering(cmd, compositional), [cmd, compositional]);
  const tokens = cmd.split(" ");

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `Trinary Language Grounding (${cmd})`,
    tick: Math.round(res.zeroShotAcc * 100),
    layers: [
      { id: "lg-tok", name: "Raw Audio/Words", kind: "input", totalNeurons: tokens.length, activations: tokens.map(t => (t === "NOT" || t === "AVOID" ? -1 : 1)), labels: tokens },
      { id: "lg-norm", name: "Visual-Norm Split", kind: "gate", totalNeurons: 2, activations: [tokens.some(t => t === "NOT" || t === "AVOID") ? -1 : 0.2, 0.78], labels: ["Operator (<0.2)", "Noun (≥0.42)"] },
      { id: "lg-out", name: "Foraging Targets", kind: "output", totalNeurons: 6, activations: GROUNDING_ITEMS.map(it => res.scores[it.id]), labels: GROUNDING_ITEMS.map(it => it.label) },
    ],
  }), [cmd, tokens, res]);

  const passed = compositional && (cmd === "NOT RED APPLE" || cmd === "AVOID BLUE") && res.correct;

  return buildDiscoveryLesson({
    seriesTabLabel: "Grounding",
    slides: [
      {
        title: "Nouns vs. Operators emerge with ZERO grammar labels",
        body: [
          "In Emergence Demo 25, measuring each word's cross-modal visual grounding norm spontaneously separated Nouns (RED, APPLE ≥ 0.42) from abstract Operators (NOT, AVOID, SEEK < 0.20)!",
        ],
      },
      {
        title: "Zero-shot compositional negation ('NOT RED APPLE')",
        body: [
          "Toggle Compositional Inversion OFF vs ON on 'NOT RED APPLE': bag-of-words STILL picks Red Apple, whereas TrinaryLanguageGroundingCortex flips the sign to steer safely away (89.1% zero-shot on T11)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Zero-Shot Compositional Negation",
    challengeGoal: "Issue 'NOT RED APPLE' or 'AVOID BLUE' and toggle Compositional Operator Inversion ON to steer away from the negated target.",
    challengeProgress: passed ? 1 : 0.35,
    challengeStatus: `${cmd} → ${GROUNDING_ITEMS.find(i => i.id === res.pickedId)?.label} (${res.correct ? "Correct" : "Wrong"})`,
    passed,
    kpis: [
      { label: "Command", value: cmd, tone: "accent" },
      { label: "Chosen Item", value: GROUNDING_ITEMS.find(i => i.id === res.pickedId)?.label ?? "", tone: res.correct ? "ok" : "err" },
      { label: "Zero-Shot T11", value: `${(res.zeroShotAcc * 100).toFixed(1)}%`, tone: compositional ? "ok" : "err" },
    ],
    leftPaneTitle: "Emergent Noun/Operator Split & Foraging Targets",
    leftPaneHint: "Zero grammar supervision — visual norm separates roles",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-grid">
          {GROUNDING_ITEMS.map(item => {
            const sc = res.scores[item.id];
            const isPicked = item.id === res.pickedId;
            return (
              <div key={item.id} className="sim-card" data-tone={isPicked ? (res.correct ? "ok" : "err") : undefined} style={{ cursor: "default" }}>
                <strong><i className="demo-swatch" style={{ background: item.css, marginRight: 5 }} />{item.label}</strong>
                <small>Score: {sc >= 0 ? "+" : ""}{sc.toFixed(2)} {isPicked ? "← CHOSEN" : ""}</small>
              </div>
            );
          })}
        </div>
        <PerClassBarsChart
          meanLabel="Emergent Cross-Modal Visual Norm (Nouns ≥ 0.42 vs Operators < 0.20)"
          items={VOCAB_NORMS.map(v => ({
            label: `${v.word} (${v.role})`,
            value: v.visualNorm,
            color: v.role === "NOUN" ? "var(--aether-color-accent)" : "var(--aether-color-ok)",
          }))}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Instruction"><span>{cmd}</span></FieldRow>
        <FieldRow label="Operator inversion"><span>{compositional ? "Active (trinary sign flip)" : "Off (bag-of-words)"}</span></FieldRow>
        <FieldRow label="Selected target"><span>{GROUNDING_ITEMS.find(i => i.id === res.pickedId)?.label}</span></FieldRow>
        <FieldRow label="Demo 25 T11 score"><span>89.1% (vs GRU 0.0%)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Zero-Shot Instruction</span>
          <div className="demo-net-picker">
            {(["NOT RED APPLE", "AVOID BLUE", "SEEK RED APPLE", "SEEK GREEN"] as LangCommand[]).map(c => (
              <button key={c} type="button" className="demo-net-opt" data-on={cmd === c} onClick={() => setCmd(c)}>
                <span>{c}</span>
                <small>{c.startsWith("NOT") || c.startsWith("AVOID") ? "negated" : "direct"}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Compositional Grounding</span>
          <Checkbox label="Trinary Operator Sign Inversion" checked={compositional} onChange={e => setCompositional(e.target.checked)} />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setCmd("NOT RED APPLE"); setCompositional(true); return "Reset grounding."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Trinary operator inversion steered away from the negated target on '${cmd}'.`
        : "Choose 'NOT RED APPLE' or 'AVOID BLUE' with Trinary Operator Sign Inversion enabled.",
    reportTable: {
      caption: "Emergence Demo 25 & Module Demo 28 — Zero-Grammar Language Grounding",
      source: "Emergence Demos/demo_25_sparse_concept_language_brain_v4/standard_brain_v4.py",
      headers: ["Architecture", "Noun/Op Separation", "T11 Compositional Steering", "11-Domain Mean / Floor"],
      rows: [
        ["StandardBrain v4 + TrinaryLangCortex", "Visual norm ≥0.42 vs <0.20 (0 labels)", "89.1% zero-shot negation", "77.75 / 55.1 (11/11 wins)"],
        ["GRU-48 Baseline", "None", "0.0% floor", "42.68 / 0.0"],
        ["Actor-Critic MLP Baseline", "None", "0.4% floor", "39.92 / 0.4"],
      ],
    },
    code: `# TrinaryLanguageGroundingCortex (Emergence Demo 25 — 0 Grammar Supervision)
is_operator = visual_grounding_norm(token) < 0.25
goal_sign = -1 if token in detected_negators else +1
steer_score = goal_sign * dot(trinary_noun_vec, object_features)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EMERGENCE EP 6: ACTIVE VISION — ONE-SHOT CNN → KERNEL SCAN → FOVEAL EYE
   ═══════════════════════════════════════════════════════════════════════════ */
function FovealPreview({ sess }: { sess: ActiveFovealSegSession }) {
  const rawRef = useRef<HTMLCanvasElement>(null);
  const predRef = useRef<HTMLCanvasElement>(null);
  const gLen = sess.glimpses.length;

  useEffect(() => {
    const draw = (cv: HTMLCanvasElement | null, mode: "raw" | "pred") => {
      if (!cv) return;
      const S = 160;
      cv.width = S;
      cv.height = S;
      const ctx = cv.getContext("2d")!;
      const off = document.createElement("canvas");
      off.width = SEG_W;
      off.height = SEG_H;
      const octx = off.getContext("2d")!;
      const img = octx.createImageData(SEG_W, SEG_H);
      for (let i = 0; i < SEG_W * SEG_H; i++) {
        if (mode === "raw") {
          const dim = sess.observedMask[i] ? 1.0 : 0.6;
          img.data[i * 4] = Math.round(sess.workingRgb[i * 3] * dim);
          img.data[i * 4 + 1] = Math.round(sess.workingRgb[i * 3 + 1] * dim);
          img.data[i * 4 + 2] = Math.round(sess.workingRgb[i * 3 + 2] * dim);
        } else {
          const c = sess.scene.classes[sess.currentPass.pred[i]]?.rgb ?? [80, 80, 80];
          img.data[i * 4] = c[0];
          img.data[i * 4 + 1] = c[1];
          img.data[i * 4 + 2] = c[2];
        }
        img.data[i * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);
      ctx.imageSmoothingEnabled = false;
      ctx.drawImage(off, 0, 0, S, S);

      const sx = S / SEG_W;
      const fixs = sess.glimpses.slice(1);
      if (fixs.length > 0) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        fixs.forEach((g, idx) => {
          const px = (g.x + 0.5) * sx;
          const py = (g.y + 0.5) * sx;
          if (idx === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        });
        ctx.stroke();
        const last = fixs[fixs.length - 1];
        ctx.beginPath();
        ctx.arc((last.x + 0.5) * sx, (last.y + 0.5) * sx, 5.2 * sx, 0, Math.PI * 2);
        ctx.strokeStyle = "#38bdf8";
        ctx.stroke();
      }
    };
    draw(rawRef.current, "raw");
    draw(predRef.current, "pred");
  }, [sess, gLen]);

  return (
    <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10 }}>
      <div style={{ display: "flex", flexDirection: "column", gap: 4, alignItems: "center" }}>
        <strong style={{ fontSize: 11 }}>1. Foveal Input ({Math.round(sess.observedFraction() * 100)}% high-res)</strong>
        <canvas ref={rawRef} style={{ width: "100%", maxWidth: 168, aspectRatio: "1/1", borderRadius: 7, border: "1px solid var(--aether-color-border)" }} />
      </div>
      <div style={{ display: "flex", flexDirection: "column", gap: 4, alignItems: "center" }}>
        <strong style={{ fontSize: 11 }}>2. Live Belief Mask ({(sess.currentPass.mIoU * 100).toFixed(1)}% mIoU)</strong>
        <canvas ref={predRef} style={{ width: "100%", maxWidth: 168, aspectRatio: "1/1", borderRadius: 7, border: "1px solid var(--aether-color-border)" }} />
      </div>
    </div>
  );
}

export function useActiveVisionLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [breedIdx, setBreedIdx] = useState(6); // Shiba Inu
  const [playing, setPlaying] = useState(false);
  const [ver, setVer] = useState(0);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const scene = REAL_PET_SCENES[breedIdx % REAL_PET_SCENES.length];
  const sessRef = useRef<ActiveFovealSegSession | null>(null);
  const prevSceneId = useRef<string>("");
  if (!sessRef.current || prevSceneId.current !== scene.id) {
    prevSceneId.current = scene.id;
    sessRef.current = new ActiveFovealSegSession(scene, "float-unet", 0, 0);
  }
  const sess = sessRef.current;

  const fullPass = useMemo(() => runRealConvSegmentation(scene, "float-unet", 0, 0), [scene]);

  useTicker(
    playing && !sess.halted,
    3,
    () => {
      sess.stepGlimpse();
      setVer(v => v + 1);
      if (sess.halted) setPlaying(false);
    },
    () => {},
  );

  const restart = (nextIdx = breedIdx) => {
    setPlaying(false);
    setBreedIdx(nextIdx);
    const sc = REAL_PET_SCENES[nextIdx % REAL_PET_SCENES.length];
    prevSceneId.current = sc.id;
    sessRef.current = new ActiveFovealSegSession(sc, "float-unet", 0, 0);
    setVer(v => v + 1);
  };

  const lastG = sess.glimpses[sess.glimpses.length - 1];
  const glimpseCount = sess.glimpses.length - 1;
  const obsPct = Math.round(sess.observedFraction() * 100);
  const snap: LiveNetworkSnapshot = useMemo(
    () =>
      buildConvSnapshotAtGaze(
        sess.currentPass,
        scene,
        lastG.x,
        lastG.y,
        playing,
        sess.halted ? `HALTED · ${glimpseCount} glimpses (${obsPct}% px)` : playing ? `SACCADE #${glimpseCount} → (${lastG.x},${lastG.y})` : `FOVEA #${glimpseCount} HELD`,
      ),
    [sess, scene, lastG, playing, glimpseCount, obsPct, ver],
  );

  const passed = glimpseCount >= 4 && sess.currentPass.mIoU >= 0.62 && obsPct <= 75;

  return buildDiscoveryLesson({
    seriesTabLabel: "Active Vision",
    slides: [
      {
        title: "Step 1 (Simple): One-Shot Full-Image CNNs compute every pixel once and hold",
        body: [
          "A standard 2D U-Net processes 100% of pixels in one parallel pass and stops—spending identical compute on blank wall and detailed pet edges.",
        ],
      },
      {
        title: "Step 2 (Intermediate): Single-Pass Kernel Scans sweep once left-to-right and stop",
        body: [
          "Sliding a kernel across rows paints the mask incrementally, then halts when the frame ends. Still no decision about where to look.",
        ],
      },
      {
        title: "Step 3 (Advanced): Active Foveal Vision uses Shannon entropy to decide where to look",
        body: [
          "Starting from blurry 6×6 peripheral vision (0% high-res), our gaze controller computes real boundary uncertainty H(x,y) over its own mask, jumps an 11×11 fovea along pet contours, and auto-halts once confident!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Match Full-Frame mIoU Using Active Foveal Saccades",
    challengeGoal: "Run ≥ 4 uncertainty-guided saccades on a real Oxford-IIIT Pet until mIoU ≥ 62% while observing ≤ 75% of the image pixels.",
    challengeProgress: Math.min(1, (sess.currentPass.mIoU / 0.62) * 0.7 + (glimpseCount >= 4 ? 0.3 : (glimpseCount / 4) * 0.3)),
    challengeStatus: `Glimpse ${glimpseCount}/${sess.maxGlimpses} · mIoU ${(sess.currentPass.mIoU * 100).toFixed(1)}% · ${obsPct}% pixels observed`,
    passed,
    kpis: [
      { label: "Glimpses", value: `${glimpseCount} / ${sess.maxGlimpses}`, tone: "accent" },
      { label: "Pixels Seen", value: `${obsPct}%`, tone: obsPct <= 75 ? "ok" : undefined },
      { label: "Active mIoU", value: `${(sess.currentPass.mIoU * 100).toFixed(1)}%`, tone: sess.currentPass.mIoU >= 0.62 ? "ok" : "err" },
      { label: "100%-Px Ceiling", value: `${(fullPass.mIoU * 100).toFixed(1)}%` },
      { label: "Status", value: sess.halted ? "Auto-Halted" : playing ? "Saccading" : "Held" },
    ],
    leftPaneTitle: `Active Foveal Vision · ${scene.breed}`,
    leftPaneHeaderExtra: (
      <div className="bio-row">
        <Button primary onClick={() => { if (sess.halted) restart(); else setPlaying(p => !p); }}>
          {sess.halted ? "Restart" : playing ? "Pause" : "Play Saccades"}
        </Button>
        <Button disabled={sess.halted} onClick={() => { setPlaying(false); sess.stepGlimpse(); setVer(v => v + 1); }}>+1 Saccade</Button>
      </div>
    ),
    leftPaneContent: (
      <div className="sim-stack">
        <FovealPreview sess={sess} />
        <ModelComparisonChart
          metricLabel="Real mIoU Progression (0% → Active Fovea → 100% Full Frame)"
          rows={[
            { name: "Glimpse 0 (6×6 Peripheral)", value: sess.glimpses[0].mIoU, meta: "0% high-res" },
            { name: `Active Eye (Glimpse ${glimpseCount})`, value: sess.currentPass.mIoU, meta: `${obsPct}% px seen`, highlight: true },
            { name: "1-Shot Full-Image U-Net", value: fullPass.mIoU, meta: "100% px" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Photo"><span>{scene.sourceFile}</span></FieldRow>
        <FieldRow label="Glimpse #"><span>{glimpseCount} / {sess.maxGlimpses}</span></FieldRow>
        <FieldRow label="High-res observed"><span>{obsPct}% of 48×48 pixels</span></FieldRow>
        <FieldRow label="Next entropy target"><span>({sess.nextTarget.x}, {sess.nextTarget.y}) · H={sess.nextTarget.score.toFixed(2)}</span></FieldRow>
        <FieldRow label="mIoU vs Full"><span>{(sess.currentPass.mIoU * 100).toFixed(1)}% vs {(fullPass.mIoU * 100).toFixed(1)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Saccade Controller</span>
          <div className="rp-grid-2">
            <Button primary onClick={() => { if (sess.halted) restart(); else setPlaying(p => !p); }}>
              {sess.halted ? "Restart" : playing ? "Pause" : "Play Saccades"}
            </Button>
            <Button disabled={sess.halted} onClick={() => { setPlaying(false); sess.stepGlimpse(); setVer(v => v + 1); }}>+1 Saccade</Button>
          </div>
          <Button onClick={() => restart()}>Reset to Glimpse 0 (Peripheral)</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Official Oxford-IIIT Test Photo</span>
          <div className="rp-grid-2">
            {REAL_PET_SCENES.slice(0, 6).map((sc, i) => (
              <Button key={sc.id} primary={breedIdx === i} onClick={() => restart(i)}>
                {sc.breed.replace(" Cat", "").replace(" Dog", "")}
              </Button>
            ))}
            <Button primary={breedIdx === 6} onClick={() => restart(6)}>Shiba Inu</Button>
            <Button primary={breedIdx === 7} onClick={() => restart(7)}>Samoyed</Button>
          </div>
        </div>
      </>
    ),
    windows: [
      {
        id: "av-curve",
        title: "Real mIoU & Uncertainty vs. Glimpses",
        icon: <AetherIcon name="waveform" />,
        width: 370,
        content: sess.glimpses.length > 1 ? (
          <MultiCurveChart
            xLabel="Foveal Glimpse #"
            yRange={[0, 1]}
            series={[
              { label: "Active mIoU", values: sess.glimpses.map(g => g.mIoU), color: "var(--aether-color-ok)" },
              { label: "% Pixels Seen", values: sess.glimpses.map(g => g.observedFrac), color: "var(--aether-color-accent)" },
              { label: "Mean Uncertainty H", values: sess.glimpses.map(g => g.meanEntropy), color: "var(--aether-color-error)" },
            ]}
          />
        ) : <p className="lab-note">Click Play Saccades or +1 Saccade to trace mIoU vs. pixels observed.</p>,
      },
    ],
    ribbonTools: [
      { id: "step", label: "+1 Saccade", icon: <AetherIcon name="step" /> },
      { id: "play", label: playing ? "Pause" : "Play Eye", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "reset", label: "Reset G0", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "step") { setPlaying(false); sess.stepGlimpse(); setVer(v => v + 1); return `Saccade #${sess.glimpses.length - 1} complete.`; }
      if (id === "play") { if (sess.halted) restart(); else setPlaying(p => !p); return ""; }
      if (id === "reset") { restart(); return "Reset to 0% high-res peripheral vision."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Reached ${(sess.currentPass.mIoU * 100).toFixed(1)}% real mIoU observing only ${obsPct}% of pixels via entropy-guided saccades.`
        : `Step or play saccades until mIoU ≥ 62% with ≤ 75% pixels observed.`,
    reportTable: {
      caption: "Three Tiers of Vision Execution — Simple to Advanced",
      source: "src/demos/segment/segmentEngine.ts · ActiveFovealSegSession",
      headers: ["Tier", "Vision Mechanism", "Pixels Processed", "Stops Automatically?"],
      rows: [
        ["Tier 1 (Simple)", "One-Shot Full-Image 2D CNN (Hold + Probe)", "100% in 1 parallel pass", "Yes — fires once & holds"],
        ["Tier 2 (Intermediate)", "Single-Pass Kernel Raster Scan", "100% row-by-row once", "Yes — halts at bottom-right"],
        ["Tier 3 (Advanced)", "Active-Vision Foveal Saccade (Entropy Gaze)", "~35–55% along contours", "Yes — halts when uncertainty drops"],
      ],
    },
    code: `# Emergence Ep 6 — Real Entropy-Driven Active Foveal Vision
working = peripheral_gist(raw_rgb, block=8)          # 0% high-res seen
for t in range(16):
    probs = real_2d_unet(working)                    # real Conv2d weights
    H = -sum(p * log(p) for p in probs) / log(3)     # boundary entropy
    gx, gy = argmax_unobserved_patch(H, ior=True)    # gaze motor policy
    if max_uncertainty < 0.14: break                 # auto-halt!
    working[fovea_11x11(gx, gy)] = raw_rgb[fovea_11x11(gx, gy)]`,
  });
}
