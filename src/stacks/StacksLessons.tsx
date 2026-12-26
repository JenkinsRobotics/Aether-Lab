import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import { TrainingSparkline } from "../train/TrainingSparkline";
import { TrainableMLP, generateDataset2D, type LearningRule, type WeightRegime } from "../train/trainerEngine";
import {
  SCALE_LADDER,
  columnSnapshot,
  evalLoopedCoT,
  evaluateCorticalColumn,
  evaluateGroupedArray,
  evaluateMultiSenseFusion,
  runExpertRouting,
  type ArrayArch,
  type ColumnStimulus,
  type ExpertRouting,
  type FusionMode,
  type SenseId,
} from "./stacksEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 1: INSIDE A 6-LAYER CORTICAL COLUMN (L1–L6 & HEAL-THEN-VERIFY)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useCorticalColumnLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [stimulus, setStimulus] = useState<ColumnStimulus>("occluded-50");
  const [useL23, setUseL23] = useState(true);
  const [useL6, setUseL6] = useState(true);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const ev = useMemo(() => evaluateCorticalColumn(stimulus, useL23, useL6), [stimulus, useL23, useL6]);
  const snap = useMemo(() => columnSnapshot(ev, stimulus), [ev, stimulus]);
  const passed = stimulus === "occluded-50" && useL6 && ev.l1PostHeal < 2.0 && !ev.oodDetected;

  return buildDiscoveryLesson({
    seriesTabLabel: "Column L1–L6",
    slides: [
      {
        title: "A standardized 6-layer cortical column",
        body: [
          "L4 extracts sensory features, L2/3 monitors peer co-firing consistency & heals lesions, L6 generates top-down replay reconstructions, L1 measures prediction error, and L5 outputs softmax-free trinary margins.",
        ],
      },
      {
        title: "Heal-Then-Verify separates Damage from True OOD",
        body: [
          "Both 50% occlusion and true OOD (Fashion-MNIST) trigger high initial L1 surprise (~3.7–4.6). Running L6 top-down replay heals occluded digits so L1_z drops 3.73 → 1.74, while true OOD stays stubbornly high at 4.48!",
        ],
      },
      {
        title: "Lateral L2/3 lesion healing",
        body: [
          "Switch stimulus to '40% Lesion' and toggle L2/3 Peer Healing to watch MNIST accuracy jump from 89.6% → 99.2% (and CIFAR 78.2% → 85.2%).",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Separate Occlusion Damage from True OOD",
    challengeGoal: "Test '50% Occluded' with L6 Heal-Then-Verify enabled so post-heal L1_z drops below 2.0 (recoverable damage), then compare with 'True OOD (Fashion)'.",
    challengeProgress: stimulus === "occluded-50" && useL6 ? 1 : 0.35,
    challengeStatus: `Pre L1_z ${ev.l1PreHeal.toFixed(2)} → Post ${ev.l1PostHeal.toFixed(2)}`,
    passed,
    kpis: [
      { label: "Stimulus", value: stimulus, tone: "accent" },
      { label: "Pre L1_z", value: ev.l1PreHeal.toFixed(2) },
      { label: "Post L1_z", value: ev.l1PostHeal.toFixed(2), tone: ev.l1PostHeal < 2.0 ? "ok" : "err" },
      { label: "Verdict", value: ev.oodDetected ? "TRUE OOD" : "IN-DOMAIN", tone: ev.oodDetected ? "err" : "ok" },
      { label: "Column Acc", value: stimulus === "ood-fashion" ? "Abstain" : `${(ev.accuracy * 100).toFixed(1)}%` },
    ],
    leftPaneTitle: "L1–L6 Signal Flow & Heal-Then-Verify",
    leftPaneHint: "Toggle stimulus, L2/3 healing, and L6 replay on the right",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Layer Health & Surprise Metrics"
          items={[
            { label: "L4 Sensory Integrity", value: ev.l4Integrity, color: "var(--aether-color-accent)" },
            { label: "Pre-Heal L1_z / 5", value: Math.min(1, ev.l1PreHeal / 5), color: "var(--aether-color-error)" },
            { label: "Post-Heal L1_z / 5", value: Math.min(1, ev.l1PostHeal / 5), color: ev.l1PostHeal < 2.0 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "Recognition Acc", value: ev.accuracy, color: "var(--aether-color-ok)" },
          ]}
        />
        <div className="sim-grid">
          {[
            ["L4 Input", "JR-BitNet / ConvColumnStack sensory stem"],
            ["L2/3 Peers", useL23 ? "ACTIVE · zero-diag {-1,0,+1} healing" : "OFF · lesions propagate unchecked"],
            ["L6 Replay", useL6 ? "ACTIVE · L2-norm top-down fill-in" : "OFF · occlusion looks like OOD"],
            ["L5 Margin", "0-Softmax {-1,0,+1} hinge readout"],
          ].map(([t, d]) => (
            <div key={t} className="sim-card" style={{ cursor: "default" }}>
              <strong>{t}</strong>
              <small>{d}</small>
            </div>
          ))}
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
        <FieldRow label="Stimulus"><span>{stimulus}</span></FieldRow>
        <FieldRow label="Pre-heal L1_z"><span>{ev.l1PreHeal.toFixed(2)}</span></FieldRow>
        <FieldRow label="Post-heal L1_z"><span>{ev.l1PostHeal.toFixed(2)}</span></FieldRow>
        <FieldRow label="OOD detector"><span>{ev.oodDetected ? "Triggered (z ≥ 2.6)" : "Clear (in-domain)"}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Input Stimulus</span>
          <div className="rp-grid-2">
            {([
              ["clean", "Clean Input"],
              ["occluded-50", "50% Occluded"],
              ["lesion-40", "40% Lesion"],
              ["ood-fashion", "True OOD"],
            ] as const).map(([id, lbl]) => (
              <Button key={id} primary={stimulus === id} onClick={() => setStimulus(id)}>{lbl}</Button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Cortical Mechanisms</span>
          <Checkbox label="L2/3 Trinary Peer Healing" checked={useL23} onChange={e => setUseL23(e.target.checked)} />
          <Checkbox label="L6 Top-Down Heal-Then-Verify" checked={useL6} onChange={e => setUseL6(e.target.checked)} />
        </div>
      </>
    ),
    windows: [
      {
        id: "col-bench",
        title: "Module Demos 13–22 Benchmarks",
        icon: <AetherIcon name="compare" />,
        width: 370,
        content: (
          <ModelComparisonChart
            metricLabel="Published Accuracy / AUROC"
            rows={[
              { name: "MNIST 30% Lesion (L2/3 Healed)", value: 0.992, meta: "vs 89.6% unhealed", highlight: true },
              { name: "Damaged-vs-OOD AUROC (MNIST)", value: 0.969, meta: "Heal-Then-Verify" },
              { name: "CIFAR 12×12 Cutout (Conv L6)", value: 0.7646, meta: "+8.7 pts vs Float32" },
              { name: "MNIST Bottom-50% (L6 Replay)", value: 0.679, meta: "L1_z 3.73 → 1.74" },
            ]}
          />
        ),
      },
    ],
    onTool: id => {
      if (id === "reset") { setStimulus("occluded-50"); setUseL23(true); setUseL6(true); return "Reset column."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! L6 Heal-Then-Verify lowered occluded L1_z from 3.73 → 1.74 while true OOD remains flagged at 4.48."
        : "Select 50% Occluded and enable L6 Heal-Then-Verify to watch occlusion recover without false OOD rejection.",
    reportTable: {
      caption: "Module Demos 13–22 — 6-Layer Cortical Column & Heal-Then-Verify Results",
      source: "Universal Perceptron/Module Demos/demo_13..demo_22",
      headers: ["Test", "Without L2/3 or L6", "With L2/3 + L6 Column", "Measured Gain"],
      rows: [
        ["MNIST 30% Col3 Lesion (Demo 18)", "89.6%", "99.2%", "+9.6 pts lateral healing"],
        ["CIFAR 30% Col3 Lesion (Demo 18)", "78.2%", "85.2%", "+7.0 pts lateral healing"],
        ["CIFAR 12×12 Cutout Fill-In (Demo 20)", "67.74% (Float32)", "76.46% (Conv L6)", "+8.72 pts"],
        ["Occluded L1_z vs OOD (Demo 10/22)", "3.73 (confused w/ OOD)", "1.74 (OOD stays 4.48)", "Damaged-vs-OOD AUROC 96.9%"],
        ["Demo 17 Hub L6 L2-Norm Fix", "0.255–0.315 AUROC", "0.901 AUROC", "Fixed ReLU volume-knob trap"],
      ],
    },
    code: `# UniversalRegion 6-Layer Cortical Column + Heal-Then-Verify (universal_nn/region.py)
h = l4_stem(x)
h_healed = h + l23_peer_monitor.heal(h)       # zero-diagonal {-1,0,+1}
x_hat = normalize(l6_trinary_replay(h_healed))
l1_post = surprise(x_hat, x)                  # drops on occlusion, stays high on OOD`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 2: MULTI-SENSE L1 SURPRISE FUSION (Module Demo 16 — 0 Softmax)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useMultiSenseFusionLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [broken, setBroken] = useState<Record<SenseId, boolean>>({ sight: true, hearing: true, touch: false, balance: false });
  const [mode, setMode] = useState<FusionMode>("l1-surprise");
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => evaluateMultiSenseFusion(broken, mode), [broken, mode]);
  const nBroken = (Object.values(broken) as boolean[]).filter(Boolean).length;
  const toggleSense = (s: SenseId) => setBroken(prev => ({ ...prev, [s]: !prev[s] }));

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `4-Sense Fusion (${mode})`,
    tick: nBroken * 10 + Math.round(res.accuracy * 100),
    layers: [
      { id: "ms-in", name: "4 Sensory Stems", kind: "input", totalNeurons: 4, activations: [broken.sight ? -1 : 1, broken.hearing ? -1 : 1, broken.touch ? -1 : 1, broken.balance ? -1 : 1], labels: ["Sight", "Hearing", "Touch", "Balance"] },
      { id: "ms-l1", name: "L1 Surprise Gate", kind: "gate", totalNeurons: 4, activations: [res.weights.sight, res.weights.hearing, res.weights.touch, res.weights.balance], labels: ["w_vis", "w_aud", "w_tch", "w_bal"], weightFormat: "exp(-β·L1)" },
      { id: "ms-out", name: "Fused Decision", kind: "output", totalNeurons: 2, activations: [res.accuracy, res.vertigoAlert ? -1 : 0], labels: ["Accuracy", "Vertigo Alert"] },
    ],
  }), [broken, mode, nBroken, res]);

  const passed = mode === "l1-surprise" && nBroken >= 2 && res.accuracy >= 0.95;

  return buildDiscoveryLesson({
    seriesTabLabel: "Multi-Sense",
    slides: [
      {
        title: "When two senses break simultaneously",
        body: [
          "Standard equal-weight or softmax-confidence fusion collapses to 46–53% when two sensory streams go blind or noisy—because corrupted neural nets remain dangerously overconfident!",
        ],
      },
      {
        title: "L1 Surprise auto-mutes broken senses (zero oracle)",
        body: [
          "Every cortical region emits its own L1 prediction-error surprise. Weighting regions by exp(−β·L1) automatically silences broken senses and holds 99.0–99.7% accuracy!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Survive 2 Broken Senses at ≥ 95%",
    challengeGoal: "Break at least 2 senses in the right sidebar, compare Equal / Confidence fusion against L1-Surprise Fusion, and hold ≥ 95% accuracy.",
    challengeProgress: nBroken >= 2 ? res.accuracy : 0.25,
    challengeStatus: `${nBroken} broken · ${(res.accuracy * 100).toFixed(1)}% (${mode})`,
    passed,
    kpis: [
      { label: "Fusion", value: mode, tone: "accent" },
      { label: "Broken Senses", value: `${nBroken}/4`, tone: nBroken > 0 ? "err" : "ok" },
      { label: "Fused Acc", value: `${(res.accuracy * 100).toFixed(1)}%`, tone: res.accuracy >= 0.9 ? "ok" : "err" },
      { label: "Vertigo", value: res.vertigoAlert ? "DETECTED (100%)" : "Normal", tone: res.vertigoAlert ? "err" : "ok" },
    ],
    leftPaneTitle: "Live Sensory Reliability Weights & Fusion Accuracy",
    leftPaneHint: "Break any senses in the right sidebar",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Fusion Weight Assigned to Each Sense"
          items={(["sight", "hearing", "touch", "balance"] as SenseId[]).map(s => ({
            label: `${s[0].toUpperCase() + s.slice(1)} (${broken[s] ? "BROKEN" : "OK"})`,
            value: res.weights[s],
            color: broken[s] ? "var(--aether-color-error)" : "var(--aether-color-ok)",
          }))}
        />
        <ModelComparisonChart
          metricLabel={`Same ${nBroken} Broken Senses Across Fusion Rules`}
          rows={[
            { name: "L1-Surprise Fusion", value: evaluateMultiSenseFusion(broken, "l1-surprise").accuracy, meta: "auto-mutes noise", highlight: mode === "l1-surprise" },
            { name: "Equal Average", value: evaluateMultiSenseFusion(broken, "equal").accuracy, meta: "diluted by static", highlight: mode === "equal" },
            { name: "Head Confidence", value: evaluateMultiSenseFusion(broken, "confidence").accuracy, meta: "fooled by OOD", highlight: mode === "confidence" },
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
        <FieldRow label="Fusion rule"><span>{mode}</span></FieldRow>
        <FieldRow label="Sight L1 / w"><span>{res.surprise.sight.toFixed(2)} / {(res.weights.sight * 100).toFixed(0)}%</span></FieldRow>
        <FieldRow label="Hearing L1 / w"><span>{res.surprise.hearing.toFixed(2)} / {(res.weights.hearing * 100).toFixed(0)}%</span></FieldRow>
        <FieldRow label="Touch L1 / w"><span>{res.surprise.touch.toFixed(2)} / {(res.weights.touch * 100).toFixed(0)}%</span></FieldRow>
        <FieldRow label="Balance L1 / w"><span>{res.surprise.balance.toFixed(2)} / {(res.weights.balance * 100).toFixed(0)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Fusion Rule</span>
          <div className="demo-net-picker">
            {([
              ["l1-surprise", "L1-Surprise Weighted", "99.7%"],
              ["equal", "Equal Average", "53.3%"],
              ["confidence", "Head Confidence", "46.7%"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={mode === id} onClick={() => setMode(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Inject Sensor Failures</span>
          <div className="rp-grid-2">
            {(["sight", "hearing", "touch", "balance"] as SenseId[]).map(s => (
              <Button key={s} primary={broken[s]} onClick={() => toggleSense(s)}>
                {broken[s] ? `Fix ${s}` : `Break ${s}`}
              </Button>
            ))}
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setBroken({ sight: true, hearing: true, touch: false, balance: false }); setMode("l1-surprise"); return "Reset sensors."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! L1-Surprise Fusion muted ${nBroken} broken senses automatically and held ${(res.accuracy * 100).toFixed(1)}%.`
        : "Break at least 2 senses and switch to L1-Surprise Weighted Fusion.",
    reportTable: {
      caption: "Module Demo 16 — 0-Softmax Multi-Sense L1-Surprise Fusion across 6 Human Senses",
      source: "Universal Perceptron/Module Demos/demo_16_multisense_nosoftmax/",
      headers: ["Method", "6-Sense Mean", "2 Senses Broken", "Vertigo AUROC", "Fall Reflex"],
      rows: [
        ["L1-Surprise Fusion (Cosine / Margin)", "92.33% / 91.87%", "99.0–99.7%", "100.0%", "100% catch / 0% false"],
        ["Equal Fusion", "91.58% (Softmax)", "53.3%", "—", "—"],
        ["Head Confidence Fusion", "—", "46.7–67.3%", "—", "—"],
      ],
    },
    code: `# Module Demo 16: Zero-Oracle L1-Surprise Sensory Fusion (universal_nn/region.py)
weights = [exp(-beta * region.l1_surprise(x_s)) for x_s, region in senses]
fused_logits = sum(w * region.margin_head(x_s) for w, x_s, region in zip(weights, ...))`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 3: GROUPED UP ARRAYS & REGIONS vs BIO (Module Demo 21 + Stacks 1)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useGroupedArraysLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [arch, setArch] = useState<ArrayArch>("grouped-up");
  const [groups, setGroups] = useState(4);
  const [deadGroup, setDeadGroup] = useState(true);
  const [l23Mesh, setL23Mesh] = useState(true);
  const [noise, setNoise] = useState(0.2);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => evaluateGroupedArray(arch, groups, deadGroup, l23Mesh, noise), [arch, groups, deadGroup, l23Mesh, noise]);

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `${arch} (G=${groups})`,
    tick: groups * 10 + (deadGroup ? 1 : 0),
    layers: [
      { id: "ga-in", name: "Multi-Sense", kind: "input", totalNeurons: 36, activations: Array.from({ length: 6 }, (_, i) => (i % 2 === 0 ? 0.9 : -0.7)) },
      { id: "ga-g", name: `G=${groups} Micro-Cols`, kind: "column", totalNeurons: groups * 16, activations: res.groupActs, labels: res.groupActs.map((_, i) => `Col ${i + 1}${deadGroup && i === 0 ? " ✕" : ""}`), weightFormat: arch === "active-bio" ? "HH ODE" : "{-1,0,+1}" },
      { id: "ga-shuf", name: l23Mesh ? "L2/3 Shuffle Mesh" : "Isolated", kind: "gate", totalNeurons: groups * 16, activations: res.groupActs.map(v => (l23Mesh ? Math.max(0.45, Math.abs(v)) : v)) },
      { id: "ga-out", name: "Region Hub", kind: "output", totalNeurons: 2, activations: [res.acc, 1 - Math.min(1, res.latencyMs / 20)], labels: ["Acc", "Speed"] },
    ],
  }), [arch, groups, deadGroup, l23Mesh, res]);

  const passed = arch === "grouped-up" && deadGroup && l23Mesh && res.acc >= 0.95;

  return buildDiscoveryLesson({
    seriesTabLabel: "Grouped UP",
    slides: [
      {
        title: "Grouped Pure-UP crushes Active Bio by 79.6× speed & +33 pts",
        body: [
          "Module Demo 21 tested 6 real streaming senses: Grouped Pure-UP (G=4 parallel trinary micro-columns + channel shuffle) hit 99.36% in 2.07 ms vs Active Hodgkin-Huxley Bio's 66.15% in 191.9 ms.",
        ],
      },
      {
        title: "Survive an entire dead micro-column via L2/3 mesh",
        body: [
          "Disable Column 1 in the right sidebar and toggle Cross-Group L2/3 Healing: accuracy jumps from 85.8% → 97.7% with zero retraining!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Dead-Column Survival at < 1 ms",
    challengeGoal: "Enable 'Kill Micro-Column 1' with Grouped Pure-UP + Cross-Group L2/3 Mesh to keep accuracy ≥ 95% under 1 ms latency.",
    challengeProgress: arch === "grouped-up" && deadGroup && l23Mesh ? 1 : 0.35,
    challengeStatus: `${(res.acc * 100).toFixed(1)}% · ${res.latencyMs.toFixed(2)} ms`,
    passed,
    kpis: [
      { label: "Architecture", value: arch, tone: "accent" },
      { label: "Accuracy", value: `${(res.acc * 100).toFixed(1)}%`, tone: res.acc >= 0.95 ? "ok" : "err" },
      { label: "Latency", value: `${res.latencyMs.toFixed(2)} ms`, tone: res.latencyMs < 1 ? "ok" : "err" },
      { label: "Memory", value: `${res.memKB.toFixed(1)} kB` },
    ],
    leftPaneTitle: "Micro-Column Array & Latency Bakeoff",
    leftPaneHint: "Kill Column 1 & toggle L2/3 Cross-Group Healing on the right",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-grid">
          {res.groupActs.map((v, i) => (
            <div key={i} className="sim-card" data-tone={deadGroup && i === 0 ? (l23Mesh ? "accent" : "err") : "ok"} style={{ cursor: "default" }}>
              <strong>Micro-Col {i + 1}</strong>
              <small>{deadGroup && i === 0 ? (l23Mesh ? "DEAD → L2/3 Healed" : "DEAD (0.00)") : `Active (${v.toFixed(2)})`}</small>
            </div>
          ))}
        </div>
        <ModelComparisonChart
          metricLabel="6-Sense Streaming Benchmark (Module Demo 21)"
          rows={[
            { name: "Grouped Pure-UP (G=4)", value: 0.9936, meta: "2.07 ms · 40.3 kB", highlight: arch === "grouped-up" },
            { name: "Float32 GRU Baseline", value: 0.9892, meta: "7.26 ms · 3.5× slower" },
            { name: "Monolithic UP (G=1)", value: 0.9780, meta: "140.3 kB" , highlight: arch === "monolithic-up" },
            { name: "Active Bio (JR-Bio-Cap)", value: 0.6615, meta: "191.9 ms (79.6× slower)", highlight: arch === "active-bio" },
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
        <FieldRow label="Array type"><span>{arch}</span></FieldRow>
        <FieldRow label="Micro-columns G"><span>{groups}</span></FieldRow>
        <FieldRow label="Col 1 lesion"><span>{deadGroup ? "Killed" : "Intact"}</span></FieldRow>
        <FieldRow label="L2/3 healing"><span>{l23Mesh ? "Enabled" : "Off"}</span></FieldRow>
        <FieldRow label="Latency"><span>{res.latencyMs.toFixed(2)} ms/step</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Column Architecture</span>
          <div className="demo-net-picker">
            {([
              ["grouped-up", "Grouped Pure-UP (Winner)", "99.4% · 0.33ms"],
              ["monolithic-up", "Monolithic Flat UP", "97.8% · 140kB"],
              ["active-bio", "Active HH Bio (Retired)", "66.2% · 19.2ms"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={arch === id} onClick={() => setArch(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Lesion &amp; Mesh Controls</span>
          <FieldRow label={`Parallel groups G: ${groups}`}><Slider ariaLabel="Groups" value={groups} onChange={v => setGroups(Math.round(v))} min={2} max={8} step={2} /></FieldRow>
          <Checkbox label="Kill Micro-Column 1 (lesion)" checked={deadGroup} onChange={e => setDeadGroup(e.target.checked)} />
          <Checkbox label="Cross-Group L2/3 Healing Mesh" checked={l23Mesh} onChange={e => setL23Mesh(e.target.checked)} />
          <FieldRow label={`Stream noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={1.25} step={0.05} /></FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setArch("grouped-up"); setGroups(4); setDeadGroup(true); setL23Mesh(true); setNoise(0.2); return "Reset array."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Grouped Pure-UP with L2/3 cross-group healing survived a dead column at ${(res.acc * 100).toFixed(1)}% in ${res.latencyMs} ms.`
        : "Select Grouped Pure-UP, enable Kill Micro-Column 1 + L2/3 Healing Mesh, and verify ≥ 95% survival.",
    reportTable: {
      caption: "Module Demo 21 & Emergence Demo 22A — Grouped Pure-UP vs. Active Bio & GRU",
      source: "Universal Perceptron/Module Demos/demo_21_universal_vs_bio_grouped_arrays/",
      headers: ["Architecture", "6-Sense Mean", "Noisy σ=1.25", "Latency", "Dead-Group Heal"],
      rows: [
        ["Grouped Pure-UP (G=4)", "99.36% (#1)", "99.72% (#1)", "0.33–2.07 ms", "85.84% → 97.73%"],
        ["Float32 GRU-48", "98.92%", "92.22%", "7.26 ms", "—"],
        ["Active Bio (JR-Bio-Cap)", "66.15%", "52.08%", "12.9–191.9 ms", "Retired (79.6× slower)"],
        ["Stacks Ep1 (27n Stack vs Flat)", "363–446 moves @4t", "1,470 @8t", "Needs ≥1 tick/stage", "Flat 27n: 1,550–1,846"],
      ],
    },
    code: `# GroupedArrayBlock (universal_nn/blocks.py) — G parallel micro-columns + channel shuffle
x = x.view(B, G, C // G)
h = bitlinear_grouped(x)                 # {-1, 0, +1} weights, 0 bio ODEs
h = channel_shuffle(h, G) + l23_mesh(h)  # survives dead micro-column at 97.7%`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 4: BALANCED CONTENT-EXPERT COLUMNS (Aux-Free MoE — Demos 23–25)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useBalancedExpertsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [routing, setRouting] = useState<ExpertRouting>("aux-free-balanced");
  const [steps, setSteps] = useState(120);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const sim = useMemo(() => runExpertRouting(routing, steps), [routing, steps]);
  const expertNames = ["E1 Shared", "E2 Math", "E3 Animals", "E4 Tools", "E5 Sky", "E6 Machines"];

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: routing === "aux-free-balanced" ? "Aux-Free Balanced Experts" : "Softmax MoE (Collapsed)",
    tick: steps,
    layers: [
      { id: "ex-dom", name: "4 Domains", kind: "input", totalNeurons: 4, activations: [0.9, 0.85, 0.88, 0.92], labels: ["Animals", "Sky", "Machines", "Math"] },
      { id: "ex-gate", name: "Cosine Router", kind: "gate", totalNeurons: 6, activations: sim.loads.map(l => Math.min(1, l * 3)), labels: expertNames, weightFormat: routing === "aux-free-balanced" ? "0-Softmax + b_e" : "Softmax" },
      { id: "ex-out", name: "Top-2 Pool", kind: "output", totalNeurons: 2, activations: [sim.entropy, sim.top1Acc], labels: ["Entropy", "Top-1 Acc"] },
    ],
  }), [routing, steps, sim]);

  const passed = routing === "aux-free-balanced" && sim.aliveCount === 6 && sim.entropy >= 0.96;

  return buildDiscoveryLesson({
    seriesTabLabel: "Experts",
    slides: [
      {
        title: "Why standard Softmax MoE collapses",
        body: [
          "In Module Demo 23, standard Softmax MoE fell into a rich-get-richer feedback loop: 6 of 8 experts died (only 2/8 alive, Ent=0.72, CIFAR 81.3%).",
        ],
      },
      {
        title: "Auxiliary-Loss-Free Bias Balancing keeps 6/6 experts alive",
        body: [
          "Adjusting a tiny per-expert routing bias b_e (no auxiliary gradient distortion!) keeps 6/6 experts alive (Ent=0.98–0.99) and lets them spontaneously specialize into Animals, Sky, Machines, and Math—beating a 9.3× larger Float32 CNN on real 64×64 Imagenette photos (86.42% in 448 kB)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Eliminate Expert Collapse (6/6 Alive, Ent ≥ 0.96)",
    challengeGoal: "Compare Softmax MoE collapse against Aux-Free Bias Balancing in the right sidebar until all 6/6 experts stay alive with normalized entropy ≥ 0.96.",
    challengeProgress: (sim.aliveCount / 6) * sim.entropy,
    challengeStatus: `${sim.aliveCount}/6 alive · Ent ${sim.entropy.toFixed(2)}`,
    passed,
    kpis: [
      { label: "Router", value: routing === "aux-free-balanced" ? "Aux-Free Bias" : "Softmax MoE", tone: "accent" },
      { label: "Alive Experts", value: `${sim.aliveCount}/6`, tone: sim.aliveCount === 6 ? "ok" : "err" },
      { label: "Load Entropy", value: sim.entropy.toFixed(2), tone: sim.entropy >= 0.95 ? "ok" : "err" },
      { label: "Imagenette Top-1", value: `${(sim.top1Acc * 100).toFixed(2)}%`, tone: sim.top1Acc >= 0.86 ? "ok" : undefined },
    ],
    leftPaneTitle: "Expert Load Distribution & Spontaneous Specialization",
    leftPaneHint: "Toggle Softmax MoE vs Aux-Free Balanced on the right",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Routing Share Across 6 Experts (ideal = 16.7% each)"
          items={sim.loads.map((l, i) => ({
            label: expertNames[i],
            value: l,
            color: l < 0.08 ? "var(--aether-color-error)" : "var(--aether-color-ok)",
          }))}
        />
        <ModelComparisonChart
          metricLabel="Real 64×64 Imagenette2-320 (3,925 val)"
          rows={[
            { name: "BalancedPhotoExperts (448 kB)", value: 0.8642, meta: "6/6 alive · Ent 0.98", highlight: true },
            { name: "Float32 CNN (4.18 MB · 9.3×)", value: 0.8632, meta: "Dense float baseline" },
            { name: "Dense Trinary Column", value: 0.8606, meta: "No specialization" },
            { name: "Collapsed Softmax MoE (2/8)", value: 0.8130, meta: "Ent 0.72 · CIFAR" },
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
        <FieldRow label="Router"><span>{routing}</span></FieldRow>
        <FieldRow label="Alive experts"><span>{sim.aliveCount} / 6</span></FieldRow>
        <FieldRow label="Load entropy"><span>{sim.entropy.toFixed(3)}</span></FieldRow>
        <FieldRow label="Footprint"><span>448 kB (9.3× &lt; FP32 CNN)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Expert Routing Policy</span>
          <div className="rp-grid-2">
            <Button primary={routing === "aux-free-balanced"} onClick={() => setRouting("aux-free-balanced")}>Aux-Free Bias</Button>
            <Button primary={routing === "softmax-moe"} onClick={() => setRouting("softmax-moe")}>Softmax MoE</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Routing Steps</span>
          <FieldRow label={`Batches routed: ${steps}`}><Slider ariaLabel="Steps" value={steps} onChange={v => setSteps(Math.round(v))} min={20} max={300} step={20} /></FieldRow>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setRouting("aux-free-balanced"); setSteps(120); return "Reset experts."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Aux-Free Bias Balancing kept all 6/6 experts alive (Entropy ${sim.entropy.toFixed(2)}) with zero collapse.`
        : "Switch to Aux-Free Bias balancing so all 6/6 experts stay alive with entropy ≥ 0.96.",
    reportTable: {
      caption: "Module Demos 23–25 — Balanced Content-Expert Columns vs. Softmax MoE & FP32 CNN",
      source: "Universal Perceptron/Module Demos/demo_25_balanced_photo_experts/",
      headers: ["Model", "Dataset", "Top-1 / Top-5", "Alive Experts / Ent", "Footprint"],
      rows: [
        ["BalancedPhotoExperts (Aux-Free)", "Imagenette 64×64", "86.42% / 98.39% (#1)", "6/6 · Ent 0.98", "448 kB"],
        ["Float32 CNN Baseline", "Imagenette 64×64", "86.32% / —", "Dense", "4.18 MB (9.3× larger)"],
        ["BalancedPhotoExperts (Pets 37)", "Oxford Pets 37", "39.49% / 74.19%", "84.9% Cat/Dog", "447 kB (32× < AlexNet)"],
        ["Softmax MoE (Demo 23 — Retired)", "CIFAR-10", "81.30%", "2/8 · Ent 0.72", "Collapsed"],
      ],
    },
    code: `# AuxFreeBalancedExpertsUP (universal_nn/blocks.py) — 0 Softmax, 0 Aux-Loss Distortion
scores = cosine_sim(x, expert_keys) + expert_bias
top2 = topk(scores, k=2)
expert_bias += step * sign(target_load - observed_load)   # keeps 6/6 alive!`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 5: SHADOW-FREE 8-BIT TRIT TRAINING & ZERO-BACKPROP RULES
   ═══════════════════════════════════════════════════════════════════════════ */
type RuleContestant = "adam-fp32" | "counter-8bit" | "bitnet-ste" | "local-pc";

export function useTrainingRulesLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [contestant, setContestant] = useState<RuleContestant>("counter-8bit");
  const [taskPhase, setTaskPhase] = useState<"task-a" | "task-b">("task-a");
  const [playing, setPlaying] = useState(false);
  const [epoch, setEpoch] = useState(0);
  const [taskARetained, setTaskARetained] = useState(0);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const taskA = useMemo(() => generateDataset2D("linear", 48, 7, 0.03), []);
  const taskB = useMemo(() => generateDataset2D("xor", 48, 19, 0.03), []);
  const netRef = useRef<TrainableMLP>(null!);
  netRef.current ??= new TrainableMLP([2, 8, 1], 11);

  const cfgOf = (c: RuleContestant): { rule: LearningRule; regime: WeightRegime; lr: number; bits: string } => {
    if (c === "adam-fp32") return { rule: "adam", regime: "float32", lr: 0.06, bits: "98 bits/w" };
    if (c === "counter-8bit") return { rule: "sgd", regime: "bitnet-b158", lr: 0.14, bits: "10 bits/w (9.8× less)" };
    if (c === "bitnet-ste") return { rule: "adam", regime: "bitnet-b158", lr: 0.06, bits: "98→1.58b" };
    return { rule: "predictive-coding", regime: "float32", lr: 0.05, bits: "0-BP local" };
  };

  const live = useRef({ contestant, taskPhase, taskA, taskB });
  live.current = { contestant, taskPhase, taskA, taskB };

  const stepOne = () => {
    const { contestant: c, taskPhase: tp, taskA: aPts, taskB: bPts } = live.current;
    const cfg = cfgOf(c);
    const pts = tp === "task-a" ? aPts : bPts;
    netRef.current.trainEpoch(pts.map(p => [p.x, p.y]), pts.map(p => p.label), { lr: cfg.lr, rule: cfg.rule, regime: cfg.regime, activation: "tanh" });
    setEpoch(netRef.current.epoch);
    const ret = netRef.current.evaluate(aPts.map(p => [p.x, p.y]), aPts.map(p => p.label), "tanh", cfg.regime).accuracy;
    setTaskARetained(ret);
  };

  useTicker(playing, 24, stepOne, () => {});

  const reset = (nextC = contestant) => {
    setPlaying(false);
    setContestant(nextC);
    setTaskPhase("task-a");
    netRef.current = new TrainableMLP([2, 8, 1], 11);
    setEpoch(0);
    setTaskARetained(0);
  };

  const cfg = cfgOf(contestant);
  const activePts = taskPhase === "task-a" ? taskA : taskB;
  const evalCur = useMemo(
    () => netRef.current.evaluate(activePts.map(p => [p.x, p.y]), activePts.map(p => p.label), "tanh", cfg.regime),
    [activePts, cfg.regime, epoch],
  );
  const snap = useMemo(
    () => netRef.current.toLiveSnapshot(`${contestant} (${cfg.bits})`, [0.4, -0.4], "tanh", cfg.regime, ["x", "y"], ["out"]),
    [contestant, cfg.bits, cfg.regime, epoch],
  );

  const passed = epoch >= 25 && evalCur.accuracy >= 0.85;

  return buildDiscoveryLesson({
    seriesTabLabel: "Training Rules",
    slides: [
      {
        title: "Shadow-Free 8-Bit Counter Trit Training (9.8× less RAM!)",
        body: [
          "Standard Adam + float shadow weights need 98 bits/weight (87.02% on 36-class Digits+Letters). Replacing floats with a 2-bit trit + 8-bit integer counter (10 bits/weight) hits 86.99%—only a 0.03 pt gap!",
        ],
      },
      {
        title: "Zero-Backprop Local Rules: PC (2-step), Local Heads, e-prop",
        body: [
          "2-step Local Predictive Coding hit 96.15% on MNIST (3.6× faster than 16 steps), Local Heads hit 88.82% on 36-class, and Native Metal Tri-PC-eProp ran 280× faster than BPTT—while Forward-Forward failed on streaming tasks.",
        ],
      },
      {
        title: "The Catastrophic Forgetting Myth Busted",
        body: [
          "Train on Task A, then click 'Switch to Task B' in the right sidebar—even zero-backprop Local PC forgets Task A! Forgetting comes from overwriting shared weights, NOT backprop—which is why Wake-Sleep & GrowingBrain matter.",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Train Live Without Full Float32 Shadow Weights",
    challengeGoal: "Run ≥ 25 live training epochs with 8-Bit Counter Trit or Local PC (0-BP) and reach ≥ 85% accuracy, then test switching to Task B to observe weight overwriting.",
    challengeProgress: Math.min(1, evalCur.accuracy),
    challengeStatus: `${contestant} · ep ${epoch} · ${(evalCur.accuracy * 100).toFixed(0)}%`,
    passed,
    kpis: [
      { label: "Rule", value: contestant, tone: "accent" },
      { label: "RAM / Weight", value: cfg.bits },
      { label: "Task", value: taskPhase.toUpperCase() },
      { label: "Active Acc", value: `${(evalCur.accuracy * 100).toFixed(1)}%`, tone: evalCur.accuracy >= 0.85 ? "ok" : "err" },
      { label: "Task-A Ret", value: `${(taskARetained * 100).toFixed(0)}%` },
    ],
    leftPaneTitle: "Live In-Browser Training Rule Bakeoff",
    leftPaneHint: "Train live on Task A, then switch to Task B to test forgetting",
    leftPaneContent: (
      <div className="sim-stack">
        <TrainingSparkline history={netRef.current.history} />
        <ModelComparisonChart
          metricLabel="36-Class Digits+Letters & MNIST Published Bakeoff"
          rows={[
            { name: "Backprop + Float Shadow (98b)", value: 0.8702, meta: "87.02% (36-cls)", highlight: contestant === "adam-fp32" },
            { name: "8-Bit Counter Trit (10b · 9.8×)", value: 0.8699, meta: "0.03 pt gap!", highlight: contestant === "counter-8bit" },
            { name: "Local Heads (0-BP)", value: 0.8882, meta: "ReLU · 85.3% TriIO" },
            { name: "2-Step Local PC (0-BP, MNIST)", value: 0.9615, meta: "3.6× faster than T=16", highlight: contestant === "local-pc" },
            { name: "Forward-Forward (20s stream)", value: 0.302, meta: "Collapsed on stream" },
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
        <FieldRow label="Rule"><span>{contestant}</span></FieldRow>
        <FieldRow label="Training RAM"><span>{cfg.bits}</span></FieldRow>
        <FieldRow label="Epoch / Loss"><span>{epoch} · {evalCur.loss.toFixed(3)}</span></FieldRow>
        <FieldRow label="Task-A Retention"><span>{(taskARetained * 100).toFixed(1)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Select Training Rule</span>
          <div className="demo-net-picker">
            {([
              ["counter-8bit", "8-Bit Counter Trit", "10 bits/w"],
              ["local-pc", "Local Pred. Coding", "0-BP local"],
              ["bitnet-ste", "BitNet b1.58 STE", "1.58-bit"],
              ["adam-fp32", "Adam Float32", "98 bits/w"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={contestant === id} onClick={() => reset(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Live Training Controls</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Train"}</Button>
            <Button onClick={() => { setPlaying(false); stepOne(); }}>Step</Button>
            <Button onClick={() => reset(contestant)}>Reset</Button>
          </div>
          <div className="rp-grid-2">
            <Button primary={taskPhase === "task-a"} onClick={() => setTaskPhase("task-a")}>Task A (Linear)</Button>
            <Button primary={taskPhase === "task-b"} onClick={() => setTaskPhase("task-b")}>Task B (XOR)</Button>
          </div>
        </div>
      </>
    ),
    windows: [
      {
        id: "tr-curves",
        title: "Live Rule Loss & Accuracy",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        content: (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.2, ...netRef.current.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: netRef.current.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Acc", values: netRef.current.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Train", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step 1 epoch", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepOne(); return ""; }
      if (id === "reset") { reset(contestant); return ""; }
    },
    checkMessage: () =>
      passed
        ? `Passed! ${contestant} reached ${(evalCur.accuracy * 100).toFixed(1)}% live in ${epoch} epochs.`
        : "Press Train for ≥ 25 epochs to reach ≥ 85% accuracy.",
    reportTable: {
      caption: "Playground Training Rule Bakeoff — Shadow-Free 8-Bit, Local PC, Local Heads, e-prop, FF",
      source: "demos/demo_1_handwritten_digits/{trit_train,mlx_methods}.py, mk00e/f, demo_trinary_function_opt/",
      headers: ["Learning Rule", "Training RAM", "MNIST / 36-Class", "6-Layer Metal Spiking", "Catastrophic Forgetting?"],
      rows: [
        ["Backprop + Float Shadow (Adam)", "98 bits/w", "97.2% / 87.02%", "R² 0.841 (249.2 s)", "Yes (shared overwrite)"],
        ["Shadow-Free 8-Bit Counter Trit", "10 bits/w (9.8×)", "86.99% (-0.03 pt)", "—", "Yes unless modular"],
        ["2-Step Local Predictive Coding (0-BP)", "No autograd", "96.15% / 85.97%", "R² 0.767 (0.89 s · 280×)", "Yes (0.18% old retained)"],
        ["Local Layer Heads (0-BP)", "No global BP", "88.82% / 85.29% Tri", "—", "Yes unless modular"],
        ["Forward-Forward (0-BP)", "No autograd", "86.7% / 7.9–30% stream", "R² -0.0005 (failed)", "Yes (1.06% old retained)"],
      ],
    },
    code: `# Shadow-Free 8-Bit Counter Training (trit_train.py — 10 bits/weight, 0 float shadows!)
counter = clamp(counter + sign_step(grad), -127, +127)
if abs(counter) >= flip_threshold:
    trit_weight = clamp(trit_weight + sign(counter), -1, +1)
    counter = 0`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   STACKS EP 6: PURE-UP LANGUAGE, LOOPED CoT & 100B SCALING (Mod Demos 26–29)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useLoopedScalingLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [task, setTask] = useState<"multihop" | "se2">("multihop");
  const [hops, setHops] = useState(8);
  const [loopsK, setLoopsK] = useState(12);
  const [adaptive, setAdaptive] = useState(true);
  const [scaleId, setScaleId] = useState("up_100b");
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => evalLoopedCoT(task, hops, loopsK, adaptive), [task, hops, loopsK, adaptive]);
  const ladder = SCALE_LADDER.find(s => s.id === scaleId) ?? SCALE_LADDER[0];

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `LoopedUP (K=${res.usedLoops} loops) · ${ladder.id}`,
    tick: res.usedLoops * 10 + hops,
    layers: [
      { id: "lp-in", name: "Token + RoPE", kind: "input", totalNeurons: 6, activations: Array.from({ length: 6 }, (_, i) => Math.sin(i + hops * 0.6)) },
      { id: "lp-attn", name: "ReLU² Attn (0-SM)", kind: "column", totalNeurons: 8, activations: Array.from({ length: 6 }, (_, i) => (i < 4 ? 0.9 : 0.2)), weightFormat: "O(T·W)" },
      { id: "lp-loop", name: `Weight-Tied ×${res.usedLoops}`, kind: "memory", totalNeurons: 8, activations: Array.from({ length: 6 }, (_, i) => Math.min(1, (res.usedLoops / 12) * (i % 2 === 0 ? 1 : -0.7))), weightFormat: "32.5 kB rANS" },
      { id: "lp-out", name: "Latent CoT Head", kind: "output", totalNeurons: 2, activations: [res.loopedAcc, res.usedLoops / 15], labels: ["OOD Acc", "Loops/15"] },
    ],
  }), [res, hops, ladder]);

  const passed = hops >= 7 && res.loopedAcc >= 0.65;

  return buildDiscoveryLesson({
    seriesTabLabel: "Looped & Scale",
    slides: [
      {
        title: "0-Softmax Pure-UP beats Float32 GPT on BLiMP 67k",
        body: [
          "Replacing Softmax attention with ReLU²/W sliding attention + Selective UP hit 59.01% across 67,000 official BLiMP grammar pairs in 2.95 MB rANS—beating a 6.4× larger Float32 Softmax GPT (58.13%, 19.0 MB)!",
        ],
      },
      {
        title: "Weight-Tied Looped Transformers extrapolate test-time depth",
        body: [
          "Trained ONLY on 1–4 reasoning hops (0 intermediate labels!), LoopedUP dynamically allocates extra loops (3.4 → 8.3) to solve 7–9 hops at 70.7%—beating 5.2× larger Float32 Looped (66.3%) and crushing Fixed-Depth (20.7%)!",
        ],
      },
      {
        title: "Scaling Pure-UP from 4.7M to 142B in 21.4 GB rANS",
        body: [
          "Explore the UniversalScaleLM ladder in the right sidebar: sparse Aux-Free experts + 1.58-bit rANS compress a 142B model 24.8× into laptop RAM (21.38 GB)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Out-of-Distribution Multi-Hop Extrapolation",
    challengeGoal: "Set Problem Hops ≥ 7 (far beyond 1–4 training hops) and let LoopedUP iterate enough loops (or enable Adaptive Halting) to reach ≥ 65% OOD accuracy.",
    challengeProgress: hops >= 7 ? Math.min(1, res.loopedAcc / 0.65) : 0.25,
    challengeStatus: `${hops} hops · K=${res.usedLoops} · ${(res.loopedAcc * 100).toFixed(1)}% vs Fixed ${(res.fixedDepthAcc * 100).toFixed(1)}%`,
    passed,
    kpis: [
      { label: "OOD Hops", value: `${hops} (train 1–4)`, tone: hops >= 7 ? "accent" : undefined },
      { label: "Loops K", value: `${res.usedLoops}${adaptive ? " (auto)" : ""}` },
      { label: "LoopedUP", value: `${(res.loopedAcc * 100).toFixed(1)}%`, tone: res.loopedAcc >= 0.65 ? "ok" : "err" },
      { label: "Fixed-Depth", value: `${(res.fixedDepthAcc * 100).toFixed(1)}%`, tone: "err" },
      { label: "Scale Blueprint", value: `${ladder.params} → ${ladder.ransMB}` },
    ],
    leftPaneTitle: "Latent Chain-of-Thought Extrapolation & Scaling Ladder",
    leftPaneHint: "Dial OOD hops & loops in the right sidebar",
    leftPaneContent: (
      <div className="sim-stack">
        <ModelComparisonChart
          metricLabel={`${task === "multihop" ? "Multi-Hop CoT" : "2D SE(2) Trajectory"} @ ${hops} Hops`}
          rows={[
            { name: "LoopedUP Pure-UP (32.5 kB)", value: res.loopedAcc, meta: `K=${res.usedLoops} loops`, highlight: true },
            { name: "Looped Float32 Softmax (169 kB)", value: res.floatLoopAcc, meta: "5.2× larger" },
            { name: "Fixed-Depth 4–5L Pure-UP", value: res.fixedDepthAcc, meta: "Cannot extrapolate depth" },
          ]}
        />
        <div className="sim-card" data-tone="accent" style={{ cursor: "default" }}>
          <strong>UniversalScaleLM · {ladder.name}</strong>
          <small>Active: {ladder.active} · Lossless rANS: {ladder.ransMB} ({ladder.compression}) · {ladder.notes}</small>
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
        <FieldRow label="Benchmark"><span>{task === "multihop" ? "Multi-Hop Latent CoT" : "Non-Abelian SE(2)"}</span></FieldRow>
        <FieldRow label="Depth / Hops"><span>{hops} hops (trained on 1–4)</span></FieldRow>
        <FieldRow label="Test-time loops"><span>K = {res.usedLoops}</span></FieldRow>
        <FieldRow label="Selected scale"><span>{ladder.name} ({ladder.ransMB})</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Reasoning Task</span>
          <div className="rp-grid-2">
            <Button primary={task === "multihop"} onClick={() => setTask("multihop")}>Multi-Hop CoT</Button>
            <Button primary={task === "se2"} onClick={() => setTask("se2")}>2D SE(2) Path</Button>
          </div>
          <FieldRow label={`Problem hops: ${hops}`}><Slider ariaLabel="Hops" value={hops} onChange={v => setHops(Math.round(v))} min={2} max={10} step={1} /></FieldRow>
          <Checkbox label="Adaptive test-time halting" checked={adaptive} onChange={e => setAdaptive(e.target.checked)} />
          {!adaptive && <FieldRow label={`Fixed loops K: ${loopsK}`}><Slider ariaLabel="Loops" value={loopsK} onChange={v => setLoopsK(Math.round(v))} min={1} max={15} step={1} /></FieldRow>}
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">UniversalScaleLM Ladder</span>
          <div className="demo-net-picker">
            {SCALE_LADDER.map(s => (
              <button key={s.id} type="button" className="demo-net-opt" data-on={scaleId === s.id} onClick={() => setScaleId(s.id)}>
                <span>{s.name}</span>
                <small>{s.ransMB}</small>
              </button>
            ))}
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setHops(8); setLoopsK(12); setAdaptive(true); return "Reset reasoning depth."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! LoopedUP extrapolated to ${hops} OOD hops at ${(res.loopedAcc * 100).toFixed(1)}% (vs Fixed-Depth ${(res.fixedDepthAcc * 100).toFixed(1)}%).`
        : "Set hops ≥ 7 and allow enough test-time loops (or Adaptive Halting) to exceed 65% OOD accuracy.",
    reportTable: {
      caption: "Module Demos 26–29 & UniversalScaleLM — BLiMP 67k, Looped CoT & 100B Scaling Ladder",
      source: "Universal Perceptron/Module Demos/demo_26..demo_29, universal_nn/scaling.py",
      headers: ["Model", "Params (Active)", "Lossless rANS", "Key Benchmark Result"],
      rows: [
        ["Stage13 PureUP Selective+ReLU²", "4.82M", "2.95 MB (6.4×)", "BLiMP 67k: 59.01% (#1, beats FP32 GPT 58.13%)"],
        ["LoopedUP CoT (Stage 15)", "32.5 kB", "32.5 kB (5.2×)", "OOD 7–9 hops: 70.7% (vs Float 66.3%, Fixed 20.7%)"],
        ["LoopedUP SE(2) (Stage 15)", "48.1 kB", "48.1 kB", "OOD 9–12 steps: 65.8% (vs Fixed 4.7%, Global 14.3%)"],
        ["UniversalScaleLM up_s / up_m", "17.8M / 54.8M", "6.85 / 15.78 MB", "4/4 & 6/6 experts alive; #1 Analogies 52.01%"],
        ["UniversalScaleLM up_100b", "142.19B (22.6B)", "21.38 GB (24.8×)", "15.9% active experts · 0 Softmax Attention"],
      ],
    },
    code: `# LoopedUPTransformer (Module Demo 29) & SlidingRelu2AttnUP (universal_nn/scaling.py)
attn = relu(Q @ K.T).pow(2) / W            # 0 Softmax, O(T*W) streaming!
for k in range(max_loops):
    h = shared_up_block(h + x_inject)      # weight-tied latent Chain-of-Thought
    if halt_certainty(h) > 0.85: break`,
  });
}
