import { useMemo, useState } from "react";
import { Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import {
  GRAND_TOURNAMENT_AXES,
  GROWING_STAGES,
  evalFiveRegionBrain,
  evalOmniBrain,
  evalStandardBrainV4,
  type ShockId,
} from "./brainEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   BRAIN EP 1: 5-REGION SPECIALIST CTM BRAIN (Emergence Demo 10)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useFiveRegionBrainLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [architecture, setArchitecture] = useState<"5-region-ctm" | "monolithic-convgru">("5-region-ctm");
  const [visionBroken, setVisionBroken] = useState(true);
  const [hearingBroken, setHearingBroken] = useState(true);
  const [textBroken, setTextBroken] = useState(false);
  const [absentLandmark, setAbsentLandmark] = useState(false);
  const [grownFashion, setGrownFashion] = useState(true);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(
    () => evalFiveRegionBrain({ visionBroken, hearingBroken, textBroken, absentLandmark, grownFashion, architecture }),
    [visionBroken, hearingBroken, textBroken, absentLandmark, grownFashion, architecture],
  );
  const nBroken = [visionBroken, hearingBroken, textBroken].filter(Boolean).length;

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: architecture === "5-region-ctm" ? "5-Region Specialist CTM Brain" : "Monolithic ConvGRU",
    tick: Math.round(res.solve13 * 100),
    layers: [
      { id: "b5-s", name: "Sensory Regions", kind: "input", totalNeurons: 4, activations: [visionBroken ? -1 : 1, grownFashion ? 0.9 : 0, hearingBroken ? -1 : 1, textBroken ? -1 : 1], labels: ["Vis 1A", "Vis 1B", "Hearing", "Text"] },
      { id: "b5-l1", name: "L1 Surprise Fuse", kind: "gate", totalNeurons: 3, activations: [visionBroken ? 0.05 : 0.9, hearingBroken ? 0.05 : 0.9, textBroken ? 0.05 : 0.95], labels: ["w_vis", "w_aud", "w_txt"] },
      { id: "b5-mem", name: "Episodic + CTM", kind: "memory", totalNeurons: 6, activations: Array.from({ length: 6 }, (_, i) => (absentLandmark ? (i === 5 ? -1 : 0) : res.solve13 * (i % 2 === 0 ? 1 : 0.7))), weightFormat: "Trinary CTM" },
      { id: "b5-out", name: "Navigation Plan", kind: "output", totalNeurons: 2, activations: [absentLandmark ? 0 : res.solve13, absentLandmark ? -1 : 0.1], labels: ["13×13 Solve", "Abstain (0)"] },
    ],
  }), [architecture, visionBroken, hearingBroken, textBroken, absentLandmark, grownFashion, res]);

  const passed = architecture === "5-region-ctm" && nBroken >= 2 && grownFashion && res.solve13 >= 0.7 && res.forgetting === 0;

  return buildDiscoveryLesson({
    seriesTabLabel: "5-Region Brain",
    slides: [
      {
        title: "Five specialist cortical regions wired to a Spatial CTM",
        body: [
          "Vision Region 1A (Digits), Growable Region 1B (Fashion), Streaming CTM Hearing, Streaming CTM Text, and Episodic Memory feed a Spatial CTM Planner via L1-surprise gating.",
        ],
      },
      {
        title: "73.2% with 2 broken senses vs. Monolithic 1.0% + 0.00% forgetting",
        body: [
          "Break 2 senses simultaneously AND grow Fashion Region 1B live (+22 kB Shared-V1): the 5-Region Brain solves 73.2% of unseen 13×13 mazes with 0.00% digit forgetting—while Monolithic ConvGRU drops to 1.0% and forgets 48.5 pts!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Survive 2 Broken Senses + Grow Region 1B with 0% Forgetting",
    challengeGoal: "Break at least 2 senses AND grow Fashion Region 1B with the 5-Region Specialist CTM Brain, keeping 13×13 solve rate ≥ 70% and 0.0% forgetting.",
    challengeProgress: (nBroken >= 2 ? 0.4 : 0.1) + (grownFashion ? 0.3 : 0) + (architecture === "5-region-ctm" ? 0.3 : 0),
    challengeStatus: `13×13 Solve ${(res.solve13 * 100).toFixed(1)}% · Forget ${res.forgetting.toFixed(1)}%`,
    passed,
    kpis: [
      { label: "13×13 Solve", value: `${(res.solve13 * 100).toFixed(1)}%`, tone: res.solve13 >= 0.7 ? "ok" : "err" },
      { label: "Abstain Acc", value: `${(res.abstainAcc * 100).toFixed(1)}%`, tone: res.abstainAcc >= 0.9 ? "ok" : "err" },
      { label: "Digit Acc", value: `${(res.digitAcc * 100).toFixed(1)}%`, tone: res.forgetting === 0 ? "ok" : "err" },
      { label: "Forgetting", value: `${res.forgetting.toFixed(2)}%`, tone: res.forgetting === 0 ? "ok" : "err" },
      { label: "Footprint", value: `${res.memoryKB.toFixed(1)} kB` },
    ],
    leftPaneTitle: "Multi-Region Cortical Health & Demo 10 Comparison",
    leftPaneHint: "Break senses & grow Region 1B in the right sidebar",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Active Brain Capabilities"
          items={[
            { label: `13×13 Zero-Shot (${nBroken} broken)`, value: res.solve13, color: res.solve13 >= 0.7 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "Absent-Landmark Abstention", value: res.abstainAcc, color: "var(--aether-color-accent)" },
            { label: "Region 1A Digits Retention", value: res.digitAcc, color: res.forgetting === 0 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "Region 1B Grown Fashion", value: res.fashionAcc, color: "var(--aether-color-accent)" },
          ]}
        />
        <ModelComparisonChart
          metricLabel="Demo 10: 2 Senses Broken Simultaneously (300 Unseen Mazes)"
          rows={[
            { name: "5-Region Specialist CTM Brain", value: 0.732, meta: "99.4% abstain · 0% forget", highlight: architecture === "5-region-ctm" },
            { name: "Equal Fusion Baseline", value: 0.559, meta: "No L1 surprise gating" },
            { name: "Head Confidence Fusion", value: 0.489, meta: "Fooled by broken senses" },
            { name: "Pre-CTM JR-Tri-Cap", value: 0.037, meta: "No spatial CTM" },
            { name: "Monolithic ConvGRU", value: 0.010, meta: "−48.5 pts forgetting", highlight: architecture === "monolithic-convgru" },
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
        <FieldRow label="Brain"><span>{architecture}</span></FieldRow>
        <FieldRow label="Broken senses"><span>{nBroken} / 3</span></FieldRow>
        <FieldRow label="Fashion Region 1B"><span>{grownFashion ? "Grown (+22 kB)" : "Not grown"}</span></FieldRow>
        <FieldRow label="Digit forgetting"><span>{res.forgetting.toFixed(2)} pts</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Brain Architecture</span>
          <div className="rp-grid-2">
            <Button primary={architecture === "5-region-ctm"} onClick={() => setArchitecture("5-region-ctm")}>5-Region CTM</Button>
            <Button primary={architecture === "monolithic-convgru"} onClick={() => setArchitecture("monolithic-convgru")}>ConvGRU</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Sensory Failures &amp; Growth</span>
          <Checkbox label="Break Vision (blind)" checked={visionBroken} onChange={e => setVisionBroken(e.target.checked)} />
          <Checkbox label="Break Hearing (static)" checked={hearingBroken} onChange={e => setHearingBroken(e.target.checked)} />
          <Checkbox label="Break Text stream" checked={textBroken} onChange={e => setTextBroken(e.target.checked)} />
          <Checkbox label="Absent-Landmark test (abstain)" checked={absentLandmark} onChange={e => setAbsentLandmark(e.target.checked)} />
          <Checkbox label="Grow Fashion Region 1B (+22 kB)" checked={grownFashion} onChange={e => setGrownFashion(e.target.checked)} />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setArchitecture("5-region-ctm"); setVisionBroken(true); setHearingBroken(true); setTextBroken(false); setGrownFashion(true); return "Reset 5-region brain."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! 5-Region Specialist CTM Brain survived 2 broken senses at 73.2% and grew Region 1B with 0.00% forgetting."
        : "Use 5-Region CTM with ≥ 2 broken senses and Fashion Region 1B grown.",
    reportTable: {
      caption: "Emergence Demo 10 — 5-Region Specialist Cortical CTM Brain (3 seeds × 300 unseen mazes)",
      source: "Emergence Demos/demo_10_specialist_brain_ctm/specialist_brain_ctm.py",
      headers: ["Brain", "9×9 → 13×13", "2 Senses Broken", "Absent Abstain", "Digit Forgetting"],
      rows: [
        ["5-Region Specialist CTM", "89.9% → 89.9%", "73.2% (#1)", "99.4%", "0.00% (+22 kB Fashion)"],
        ["Equal Fusion", "—", "55.9%", "—", "—"],
        ["Monolithic ConvGRU", "89.6% → 44.0%", "1.0%", "11.1%", "−48.53 pts catastrophic"],
      ],
    },
    code: `# 5-Region Specialist CTM Brain (Emergence Demo 10)
cue = l1_surprise_fuse([vis_1a, vis_1b, hearing_ctm, text_ctm])
if cue.is_unknown_or_absent(): return ABSTAIN   # 99.4% accurate abstention!
plan = spatial_ctm_planner(maze_grid, cue)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   BRAIN EP 2: PERSISTENT GROWINGBRAIN & SHARED KNOWLEDGE POOL (Mod 20–28)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useGrowingBrainLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [stageIdx, setStageIdx] = useState(GROWING_STAGES.length - 2); // Stage 14B by default
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const cur = GROWING_STAGES[stageIdx];
  const compRatio = cur.fp32MB / cur.ransMB;

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `GrowingBrain · ${cur.title} (${cur.ransMB} MB rANS)`,
    tick: cur.stage * 10,
    layers: [
      { id: "gb-s", name: "Frozen Stems", kind: "input", totalNeurons: 5, activations: [1, 1, 1, cur.stage >= 13 ? 1 : 0.2, cur.stage >= 9 ? 1 : 0.3], labels: ["Vision", "Audio", "Touch", "Lang", "Photo64"] },
      { id: "gb-reg", name: `${cur.regions} Regions`, kind: "column", totalNeurons: cur.regions, activations: Array.from({ length: 6 }, (_, i) => (i < Math.ceil((cur.regions / 35) * 6) ? 0.9 : 0.1)), weightFormat: `${cur.seals} SHA-256 seals` },
      { id: "gb-wm", name: "12-Way White Matter", kind: "memory", totalNeurons: 12, activations: Array.from({ length: 6 }, () => (cur.stage >= 11 ? 0.92 : 0.3)), weightFormat: "{-1,0,+1} 92.7%" },
      { id: "gb-out", name: "Grand Score", kind: "output", totalNeurons: 2, activations: [0.799, 1.0], labels: ["79.9/100", "0% Forget"] },
    ],
  }), [cur]);

  const passed = cur.stage >= 14;

  return buildDiscoveryLesson({
    seriesTabLabel: "GrowingBrain",
    slides: [
      {
        title: "One brain disk-reloaded & grown across 15 lifespan stages",
        body: [
          "Starting from 4 vision regions, GrowingBrain appends new regions sealed with SHA-256 cryptographic hashes—reaching 35 regions and 20.9M connections with 0.00 pts regression across ALL 31 prior benchmarks!",
        ],
      },
      {
        title: "9.4× lossless rANS compression + 79.90 vs. 40.35 Grand Tournament",
        body: [
          "All 34 regions compress from 86.51 MB → 9.19 MB with 0.00 drift, and crush a Monolithic Flat FloatNet by +39.55 points in the 6-Capability Grand Tournament (79.90 vs 40.35)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Inspect the Full 34–35 Region Sealed GrowingBrain",
    challengeGoal: "Step the lifespan timeline in the right sidebar through Stage 14/15 and inspect the 6-Capability Grand Tournament comparison.",
    challengeProgress: (stageIdx + 1) / GROWING_STAGES.length,
    challengeStatus: `${cur.title} · ${cur.regions} regions · ${cur.seals} seals · 0.00% drift`,
    passed,
    kpis: [
      { label: "Stage", value: `S${cur.stage} / 15`, tone: "accent" },
      { label: "Regions", value: `${cur.regions}` },
      { label: "SHA-256 Seals", value: `${cur.seals}/${cur.seals}`, tone: "ok" },
      { label: "Max Forgetting", value: "0.00 pts", tone: "ok" },
      { label: "rANS Size", value: `${cur.ransMB} MB (${compRatio.toFixed(1)}×)` },
    ],
    leftPaneTitle: "Stage 14A Grand 6-Capability Tournament (Modular vs. Monolithic)",
    leftPaneHint: cur.headline,
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-card" data-tone="accent" style={{ cursor: "default" }}>
          <strong>{cur.title}</strong>
          <small>{cur.headline} · {cur.paramsM}M connections ({cur.fp32MB} MB FP32 → {cur.ransMB} MB rANS)</small>
        </div>
        <PerClassBarsChart
          meanLabel="Unified Modular GrowingBrain (79.90/100) vs Monolithic Flat FloatNet (40.35/100)"
          items={GRAND_TOURNAMENT_AXES.map(ax => ({
            label: `${ax.label} (Mono ${Math.round(ax.mono * 100)})`,
            value: ax.modular,
            color: "var(--aether-color-ok)",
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
        <FieldRow label="Stage"><span>{cur.title}</span></FieldRow>
        <FieldRow label="Regions / Seals"><span>{cur.regions} regions · {cur.seals} seals</span></FieldRow>
        <FieldRow label="Connections"><span>{cur.paramsM}M</span></FieldRow>
        <FieldRow label="Lossless rANS"><span>{cur.ransMB} MB ({compRatio.toFixed(1)}×)</span></FieldRow>
        <FieldRow label="Prior regression"><span>0.00 pts (verified)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Lifespan Growth Stage</span>
          <FieldRow label={`Stage: S${cur.stage}`}><Slider ariaLabel="Growth stage" value={stageIdx} onChange={v => setStageIdx(Math.round(v))} min={0} max={GROWING_STAGES.length - 1} step={1} /></FieldRow>
          <div className="demo-net-picker">
            {GROWING_STAGES.map((s, idx) => (
              <button key={s.stage} type="button" className="demo-net-opt" data-on={idx === stageIdx} onClick={() => setStageIdx(idx)}>
                <span>{s.title}</span>
                <small>{s.ransMB} MB</small>
              </button>
            ))}
          </div>
        </div>
      </>
    ),
    onTool: id => {
      if (id === "step") { setStageIdx(i => (i + 1) % GROWING_STAGES.length); return ""; }
      if (id === "reset") { setStageIdx(0); return "Back to Stage 1."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Inspected Stage ${cur.stage} GrowingBrain (${cur.regions} regions, ${cur.seals} SHA-256 seals, 0.00 pts forgetting).`
        : "Advance the GrowingBrain timeline to Stage 14 or 15.",
    reportTable: {
      caption: "Module Demos 20–29 — Persistent GrowingBrain & Stage 14A Grand Tournament",
      source: "Universal Perceptron/Module Demos/demo_28_unified_living_growing_brain/",
      headers: ["Capability Axis", "Unified Modular GrowingBrain (8.72 MB)", "Monolithic Flat FloatNet", "Delta"],
      rows: [
        ["Continual Learning (31 benchmarks)", "91.4 / 100 (0.00% forget)", "14.2 / 100", "+77.2 pts"],
        ["Zero-GPS Spatial Navigation", "83.4 / 100", "48.7 / 100", "+34.7 pts"],
        ["Language, COCO & Zero-Shot Steering", "65.8 / 100", "45.6 / 100", "+20.2 pts"],
        ["Live 5-Shock Embodied Survival", "65.6 / 100", "40.7 / 100", "+24.9 pts"],
        ["Compact Footprint & Speed", "92.6 / 100 (9.19 MB rANS)", "12.0 / 100", "+80.6 pts"],
        ["GRAND TOURNAMENT TOTAL", "79.90 / 100 (#1)", "40.35 / 100", "+39.55 pts"],
      ],
    },
    code: `# Persistent GrowingBrain (universal_nn/brain.py) — Append-Only SHA-256 Sealed Growth
brain = UniversalBrain.load_rans("GrowingBrain_SharedPool/r1/brain.rans")  # 9.19 MB!
brain.verify_all_seals()                  # 39/39 SHA-256 hashes intact (0.00 pts drift)
brain.append_region(new_domain_column)    # shares frozen V1/L4 stems via white-matter bus`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   BRAIN EP 3: STANDARDBRAIN v4 — 5-ROLE LIVING ADAPTIVE ORGANISM (Demo 25–26)
   ═══════════════════════════════════════════════════════════════════════════ */
export function useStandardBrainV4Lesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [baseline, setBaseline] = useState<"standard-brain-v4" | "gru-48" | "autograd-mlp">("standard-brain-v4");
  const [selfHealOn, setSelfHealOn] = useState(true);
  const [sparseBridgeOn, setSparseBridgeOn] = useState(true);
  const [shocks, setShocks] = useState<Record<ShockId, boolean>>({
    "vision-static": true,
    "wall-collapse": true,
    "toxin-flip": true,
    "novel-oasis": true,
    blackout: true,
  });
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(
    () => evalStandardBrainV4({ activeShocks: shocks, selfHealOn, sparseBridgeOn, baseline }),
    [shocks, selfHealOn, sparseBridgeOn, baseline],
  );
  const nShocks = (Object.values(shocks) as boolean[]).filter(Boolean).length;
  const toggleShock = (id: ShockId) => setShocks(prev => ({ ...prev, [id]: !prev[id] }));

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `${baseline} (6.5 KB rANS · 0 BP)`,
    tick: Math.round(res.mazesCleared * 10),
    layers: [
      { id: "v4-r1", name: "R1 Sensory + L6", kind: "input", totalNeurons: 4, activations: [res.visionAcc, sparseBridgeOn ? 0.9 : 0.4, shocks["vision-static"] ? -0.8 : 0.8, selfHealOn ? 1 : -1], labels: ["Vision", "k-WTA", "Static", "L6 Heal"] },
      { id: "v4-r2", name: "R2 Thalamus", kind: "gate", totalNeurons: 3, activations: [0.9, 1.0, 0.85], labels: ["Trigger", "Latch", "Gate"] },
      { id: "v4-r3", name: "R3 Hippocampus", kind: "memory", totalNeurons: 3, activations: [shocks.blackout ? 0.99 : 0.9, shocks["novel-oasis"] ? 1.0 : 0.5, 0.92], labels: ["OrthoRing", "Episodic", "ActiveSeq"] },
      { id: "v4-r4", name: "R4 Principle", kind: "column", totalNeurons: 3, activations: [shocks["toxin-flip"] ? 0.88 : 0.95, 0.89, 0.82], labels: ["W+/W−", "Lang T11", "Recruit"] },
      { id: "v4-r5", name: "R5 ACh/NE", kind: "output", totalNeurons: 2, activations: [res.fullLifeSurvival, res.mazesCleared / 30], labels: ["Survive", "Mazes/30"] },
    ],
  }), [baseline, shocks, selfHealOn, sparseBridgeOn, res]);

  const passed = baseline === "standard-brain-v4" && nShocks === 5 && selfHealOn && sparseBridgeOn && res.mazesCleared >= 21;

  return buildDiscoveryLesson({
    seriesTabLabel: "StandardBrain v4",
    slides: [
      {
        title: "Five executive roles inside 6.5 KB (0 test-time backprop)",
        body: [
          "StandardBrain v4 integrates: (1) Sensory Homeostasis + SparseCorticalBridge + Dual L6 Self-Heal, (2) Thalamic Macro Latch, (3) Hippocampal Two-Stage Bank + OrthoRingSpace, (4) Opponent Principle + Language Cortex, and (5) ACh/NE Neuromodulators.",
        ],
      },
      {
        title: "11/11 Universal Gauntlet wins & 30-Maze 5-Shock Survival",
        body: [
          "StandardBrain v4 won all 11/11 domains (77.75 mean vs GRU 42.68) and cleared 21.56/30 unseen mazes through 5 unannounced shocks (37.5% full-life vs 0.0% for Autograd MLP+Replay). Try toggling L6 Self-Heal OFF to see full-life survival crash to 0.0%!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Survive All 5 Mid-Life Shocks in 6.5 KB",
    challengeGoal: "Activate all 5 unannounced shocks with StandardBrain v4 (L6 Self-Heal + SparseCorticalBridge ON) to clear ≥ 21/30 unseen mazes.",
    challengeProgress: Math.min(1, res.mazesCleared / 21.5) * (nShocks === 5 ? 1 : 0.5),
    challengeStatus: `${res.mazesCleared.toFixed(1)}/30 mazes · ${(res.fullLifeSurvival * 100).toFixed(1)}% full life`,
    passed,
    kpis: [
      { label: "Mazes Cleared", value: `${res.mazesCleared.toFixed(1)} / 30`, tone: res.mazesCleared >= 21 ? "ok" : "err" },
      { label: "Full-Life Surv.", value: `${(res.fullLifeSurvival * 100).toFixed(1)}%`, tone: res.fullLifeSurvival > 0.3 ? "ok" : "err" },
      { label: "Vision Acc", value: `${(res.visionAcc * 100).toFixed(1)}%`, tone: res.visionAcc > 0.8 ? "ok" : "err" },
      { label: "11-Dom Mean", value: `${res.gauntletMean.toFixed(2)}`, tone: "accent" },
      { label: "Full Brain RAM", value: `${res.ramKB} KB` },
    ],
    leftPaneTitle: "30-Maze × 5-Shock Lifespan & Ablation Lab",
    leftPaneHint: "Toggle L6 Self-Heal or SparseCorticalBridge on the right",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Active Survival & Resilience Metrics"
          items={[
            { label: "Vision Static Self-Heal", value: res.visionAcc, color: res.visionAcc > 0.8 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "Unseen Mazes / 30", value: res.mazesCleared / 30, color: "var(--aether-color-accent)" },
            { label: "Full 30-Maze Lifespan", value: res.fullLifeSurvival, color: res.fullLifeSurvival > 0.25 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "11-Domain Gauntlet", value: res.gauntletMean / 100, color: "var(--aether-color-ok)" },
          ]}
        />
        <ModelComparisonChart
          metricLabel="Emergence Demo 25 (11-Domain Gauntlet) & Demo 26 (30 Mazes)"
          rows={[
            { name: "StandardBrain v4 (6.5 KB · 0 BP)", value: 0.7775, meta: "11/11 wins · 21.6/30 mazes", highlight: baseline === "standard-brain-v4" },
            { name: "GRU-48 Baseline (36.4 KB)", value: 0.4268, meta: "Floor 0.0 · 0% full-life", highlight: baseline === "gru-48" },
            { name: "Online Autograd MLP + Replay", value: 0.3992, meta: "13.75/30 mazes · 0% full-life", highlight: baseline === "autograd-mlp" },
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
        <FieldRow label="Organism"><span>{baseline}</span></FieldRow>
        <FieldRow label="Active shocks"><span>{nShocks} / 5</span></FieldRow>
        <FieldRow label="Dual L6 Self-Heal"><span>{selfHealOn ? "ON (58.6→86.5%)" : "ABLATED (0% surv.)"}</span></FieldRow>
        <FieldRow label="SparseCorticalBridge"><span>{sparseBridgeOn ? "ON (T9 64.1%)" : "OFF (T9 48.4%)"}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Organism Under Test</span>
          <div className="demo-net-picker">
            {([
              ["standard-brain-v4", "StandardBrain v4 (0 BP)", "6.5 KB · 11/11"],
              ["gru-48", "GRU-48 Baseline", "42.7 mean"],
              ["autograd-mlp", "Autograd MLP + Replay", "13.8/30 · 0%"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={baseline === id} onClick={() => setBaseline(id)}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Ablate Executive Modules</span>
          <Checkbox label="Dual Trinary L6 Vision Self-Heal" checked={selfHealOn} onChange={e => setSelfHealOn(e.target.checked)} />
          <Checkbox label="SparseCorticalBridge (k-WTA)" checked={sparseBridgeOn} onChange={e => setSparseBridgeOn(e.target.checked)} />
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">5 Unannounced Mid-Life Shocks</span>
          {(["vision-static", "wall-collapse", "toxin-flip", "novel-oasis", "blackout"] as ShockId[]).map(s => (
            <Checkbox key={s} label={s} checked={shocks[s]} onChange={() => toggleShock(s)} />
          ))}
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setBaseline("standard-brain-v4"); setSelfHealOn(true); setSparseBridgeOn(true); return "Reset organism."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! StandardBrain v4 survived all 5 mid-life shocks in 6.5 KB with zero test-time backprop."
        : "Enable all 5 shocks with StandardBrain v4, Dual L6 Self-Heal, and SparseCorticalBridge ON.",
    reportTable: {
      caption: "Emergence Demos 25 & 26 — StandardBrain v4 (11-Domain Gauntlet & 30-Maze 5-Shock Lifespan)",
      source: "Emergence Demos/demo_25_sparse_concept_language_brain_v4/, demo_26_living_adaptive_organism/",
      headers: ["Organism", "11-Domain Mean / Floor", "30-Maze 5-Shock", "Vision σ=3.2 Self-Heal", "rANS Size"],
      rows: [
        ["StandardBrain v4 (0 BP)", "77.75 / 55.1 (11/11 wins)", "21.56/30 (37.5% full)", "58.6% → 86.5% (100% det)", "6.5 KB"],
        ["StandardBrain v4 (Self-Heal Ablated)", "—", "0.0% full-life", "58.6% unhealed", "6.5 KB"],
        ["Online Autograd MLP + Replay", "39.92 / 0.4", "13.75/30 (0.0% full)", "—", "128 KB"],
        ["GRU-48 Baseline", "42.68 / 0.0", "—", "—", "36.4 KB"],
      ],
    },
    code: `# StandardBrainV4 5-Role Executive Loop (universal_nn/executive.py — 6.5 KB rANS, 0 BP)
x = l6_dual_self_heal(raw_vision)             # recovers sigma=3.2 static 58.6% -> 86.5%
z = sparse_cortical_bridge_kwta(x)            # rescues raw 16x16 pixels 48.4% -> 64.1%
plan = hippocampus.plan_or_veto(ortho_ring(z), principle_cortex(z), ach_ne_gate)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   BRAIN EP 4: JR GEN1 OMNI — SINGLE-STACK 6-AREA BRAIN & FULL-DUPLEX AUDIO
   ═══════════════════════════════════════════════════════════════════════════ */
export function useOmniBrainLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [selfSpeaking, setSelfSpeaking] = useState(true);
  const [duplexCancelOn, setDuplexCancelOn] = useState(true);
  const [callerKnown, setCallerKnown] = useState(true);
  const [screenDamage, setScreenDamage] = useState(false);
  const [scalePreset, setScalePreset] = useState<"gen1-24m" | "gen1-1b">("gen1-24m");
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(
    () => evalOmniBrain({ selfSpeaking, duplexCancelOn, callerKnown, screenDamage, scalePreset }),
    [selfSpeaking, duplexCancelOn, callerKnown, screenDamage, scalePreset],
  );

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `JR-Gen1-Omni (${res.ransSize})`,
    tick: Math.round(res.speechCmdAcc * 100),
    layers: [
      { id: "om-s", name: "6 Omni Areas", kind: "input", totalNeurons: 6, activations: [0.9, screenDamage ? -0.9 : 0.9, selfSpeaking ? 0.95 : 0.4, 0.92, callerKnown ? 1 : -1, 0.85], labels: ["Lang/Tool", "Screen L6", "Duplex Aud", "Spatial CTM", "ID Bells", "Motor"] },
      { id: "om-aec", name: "Echo Cancel + Gate", kind: "gate", totalNeurons: 3, activations: [duplexCancelOn ? 1 : -0.8, callerKnown ? 1 : -1, screenDamage ? 0.99 : 0.1], labels: ["Duplex AEC", "ID Gate", "L6 Repair"] },
      { id: "om-out", name: "Duplex Action", kind: "output", totalNeurons: 2, activations: [res.speechCmdAcc, callerKnown && duplexCancelOn ? 1 : -1], labels: ["Cmd Acc", "Safe Obey"] },
    ],
  }), [res, screenDamage, selfSpeaking, callerKnown, duplexCancelOn]);

  const passed = selfSpeaking && duplexCancelOn && res.speechCmdAcc >= 0.89 && res.bargeInCatch === 1.0;

  return buildDiscoveryLesson({
    seriesTabLabel: "Gen1 Omni",
    slides: [
      {
        title: "One Pure-UP single stack unifying 6 cortical areas (11.5 MB)",
        body: [
          "JR_Gen1_Omni combines Language/Tools (CoLA 65.1% #1), 64×64 Visual Screen + L6 (99.05% damage AUROC), Full-Duplex Audio, Spatial CTM, Multimodal Person Identity Bells (95.8% ID / 98.1% stranger reject), and Motor Interrupt Gate—with 0 Bio and 0 Softmax Attention!",
        ],
      },
      {
        title: "Full-Duplex Barge-In while speaking + Raw-Pixel Arcade wins",
        body: [
          "Speak a barge-in command at 0 dB self-speech overlap: Duplex Echo Cancellation lifts command accuracy from 42.4% → 89.6–93.7% (100% barge-in catch, 0% self-false triggers), while winning Pixel Snake (5.00 vs 1.75) and Blackout Dungeon (100% vs 0%)!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Full-Duplex Barge-In Under 0 dB Self-Speech Overlap",
    challengeGoal: "Trigger 'Agent Self-Speaking (0 dB overlap)' with Duplex Echo Cancellation ON to reach ≥ 89% speech command accuracy and 100% barge-in catch.",
    challengeProgress: selfSpeaking && duplexCancelOn ? 1 : 0.35,
    challengeStatus: `${res.motorAction} · ${(res.speechCmdAcc * 100).toFixed(1)}%`,
    passed,
    kpis: [
      { label: "Preset", value: res.ransSize, tone: "accent" },
      { label: "Command Acc", value: `${(res.speechCmdAcc * 100).toFixed(1)}%`, tone: res.speechCmdAcc >= 0.89 ? "ok" : "err" },
      { label: "Barge-In Catch", value: `${(res.bargeInCatch * 100).toFixed(0)}%`, tone: res.bargeInCatch >= 0.95 ? "ok" : "err" },
      { label: "Verdict", value: res.motorAction, tone: callerKnown && duplexCancelOn ? "ok" : "err" },
    ],
    leftPaneTitle: "6-Area Omni Diagnostics & Raw-Pixel Arcade Benchmarks",
    leftPaneHint: "Test 0 dB self-speech overlap, stranger commands & screen static",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Live Omni Area Telemetry"
          items={[
            { label: "Duplex Speech Command", value: res.speechCmdAcc, color: res.speechCmdAcc >= 0.89 ? "var(--aether-color-ok)" : "var(--aether-color-error)" },
            { label: "Barge-In Interrupt Catch", value: res.bargeInCatch, color: "var(--aether-color-ok)" },
            { label: "Stranger Rejection AUROC", value: res.strangerAuroc, color: "var(--aether-color-accent)" },
            { label: "Screen Damage L6 AUROC", value: res.screenDamageAuroc, color: "var(--aether-color-accent)" },
          ]}
        />
        <ModelComparisonChart
          metricLabel="JR_Gen1_Omni Raw-Pixel 64×64 Arcade & Duplex Benchmarks"
          rows={[
            { name: "Blackout Dungeon Win (Omni)", value: 1.0, meta: "vs 0.0% CNN-GRU / 37.5% no-mem", highlight: true },
            { name: "Duplex Audio @ 0 dB (Omni V2)", value: 0.9367, meta: "100% barge-in · 39.3 kB", highlight: duplexCancelOn },
            { name: "Duplex Off (Self-Echo)", value: 0.424, meta: "48% self-false triggers", highlight: !duplexCancelOn },
            { name: "GLUE CoLA Dev (Omni Lang)", value: 0.6509, meta: "#1 · Tools 0.837 bpc" },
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
        <FieldRow label="Parameters"><span>{res.params}</span></FieldRow>
        <FieldRow label="Lossless rANS"><span>{res.ransSize}</span></FieldRow>
        <FieldRow label="Self-false triggers"><span>{(res.selfFalseTrigger * 100).toFixed(0)}%</span></FieldRow>
        <FieldRow label="Motor decision"><span>{res.motorAction}</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Omni Scale Preset</span>
          <div className="rp-grid-2">
            <Button primary={scalePreset === "gen1-24m"} onClick={() => setScalePreset("gen1-24m")}>23.7M (11.5 MB)</Button>
            <Button primary={scalePreset === "gen1-1b"} onClick={() => setScalePreset("gen1-1b")}>1.07B (205 MB)</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Live Duplex &amp; Gate Scenario</span>
          <Checkbox label="Agent Self-Speaking (0 dB overlap)" checked={selfSpeaking} onChange={e => setSelfSpeaking(e.target.checked)} />
          <Checkbox label="Duplex Echo Cancellation ON" checked={duplexCancelOn} onChange={e => setDuplexCancelOn(e.target.checked)} />
          <Checkbox label="Known Enrolled Speaker (off = Stranger)" checked={callerKnown} onChange={e => setCallerKnown(e.target.checked)} />
          <Checkbox label="Inject Screen Static (L6 Detect)" checked={screenDamage} onChange={e => setScreenDamage(e.target.checked)} />
        </div>
      </>
    ),
    onTool: id => {
      if (id === "reset") { setSelfSpeaking(true); setDuplexCancelOn(true); setCallerKnown(true); setScreenDamage(false); return "Reset Omni scenario."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Duplex Echo Cancellation handled 0 dB self-speech barge-in at 93.7% with 100% interrupt catch and 0% self-false triggers."
        : "Enable Agent Self-Speaking + Duplex Echo Cancellation to verify full-duplex barge-in.",
    reportTable: {
      caption: "JR_Gen1_Omni — 6-Area Single-Stack Omni Brain & Raw-Pixel 64×64 Arcade Benchmarks",
      source: "JR_Gen1_Omni/{omni_brain.py,video_game_arenas.py,results.json}",
      headers: ["Benchmark / Area", "JR-Gen1-Omni (11.5 MB rANS)", "Baseline Comparison"],
      rows: [
        ["Full-Duplex 0 dB Self-Speech", "89.6% (V2: 93.67%, 100% barge-in)", "42.4% with duplex off"],
        ["Face+Voice Person Identity", "95.83% ID · 98.13% Stranger AUROC", "Naive cosine: 100% false-accept"],
        ["Visual Screen Damage Detection", "99.05% AUROC (64×64 Retina + L6)", "—"],
        ["Raw-Pixel 64×64 Arcade", "Snake 5.00 · Blackout Dungeon 100%", "FP32 CNN-GRU: Snake 1.75 · Dungeon 0%"],
        ["gen1_1b Scale Blueprint (1.07B)", "204.8 MB rANS · 6.3 Hz CPU", "419.9× smaller than Gemma-43B BF16"],
      ],
    },
    code: `# JRGen1OmniBrain (JR_Gen1_Omni/omni_brain.py — 23.7M params in 11.5 MB rANS)
cmd = duplex_audio_cortex(mic_in, self_speech_ref)    # 93.7% at 0 dB overlap!
if not identity_bells.is_known(face, voice): return REJECT_STRANGER
action = motor_interrupt_gate(spatial_ctm(l6_heal(screen)), standard_brain_v4, cmd)`,
  });
}
