import { useEffect, useMemo, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import type { Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";
import {
  CONCEPT_NODES,
  INITIAL_BELLS,
  advanceWakeSleep,
  createVialSim,
  createWakeSleepState,
  engramExcitability,
  evaluateConceptQuery,
  kleeneEval,
  phaseSeparationDeg,
  probeIdentityBells,
  runTwoStageBenchmark,
  shortTermRecall,
  stepKuramoto,
  stepVialSim,
  vialSnapshot,
  type IdentityBell,
  type KleeneOp,
  type Trit,
  type VialPolicy,
  type WakeSleepMode,
} from "./memoryEngines";

/* ═══════════════════════════════════════════════════════════════════════════
   EPISODE 1: KLEENE 3-VALUED LOGIC & SILENT-0 UNCERTAINTY (Emergence Demo 03)
   ═══════════════════════════════════════════════════════════════════════════ */
const KLEENE_SLIDES: Slide[] = [
  {
    title: "Why binary networks hallucinate on the unknown",
    body: [
      "A standard binary/softmax classifier has no native 'I don't know' state—it forces every novel input into True (+1) or False (−1).",
      "In the 180-Vial Mystery Lab, forced binary guessing causes 15.75 lethal disasters per episode.",
    ],
  },
  {
    title: "Kleene 3-valued logic: +1, 0 (Unknown), −1",
    body: [
      "Trinary dead-band neurons add an explicit silent 0 state. In Kleene logic, TRUE AND UNKNOWN = UNKNOWN (0), while FALSE AND UNKNOWN = FALSE (−1).",
      "Test the Kleene truth-table gate below or switch policies in the right sidebar.",
    ],
  },
  {
    title: "Silent-0 triggers non-destructive 1-shot learning",
    body: [
      "When the Kleene BioNet hits 0 on an unseen vial, it inspects safely (−0.15) and writes a 1-shot engram—cutting disasters 315× (15.75 → 0.05)!",
    ],
  },
];

export function useKleeneMemoryLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [policy, setPolicy] = useState<VialPolicy>("kleene-bionet");
  const [noise, setNoise] = useState(0.08);
  const [playing, setPlaying] = useState(false);
  const [sim, setSim] = useState(() => createVialSim("kleene-bionet"));
  const [op, setOp] = useState<KleeneOp>("AND");
  const [a, setA] = useState<Trit>(1);
  const [b, setB] = useState<Trit>(0);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const live = useRef({ noise });
  live.current = { noise };

  const stepOne = () => setSim(s => (s.step >= 180 ? s : stepVialSim(s, live.current.noise)));
  const runFull180 = (pol = policy) => {
    setPlaying(false);
    let cur = createVialSim(pol);
    for (let i = 0; i < 180; i++) cur = stepVialSim(cur, noise);
    setSim(cur);
  };
  useTicker(playing && sim.step < 180, 18, stepOne, () => {});

  const kleeneOut = kleeneEval(op, a, b);
  const snap = useMemo(() => vialSnapshot(sim), [sim]);
  const passed = sim.policy === "kleene-bionet" && sim.step >= 80 && sim.disasters <= 1 && sim.payoff >= 50;

  return buildDiscoveryLesson({
    seriesTabLabel: "Kleene Lab",
    slides: KLEENE_SLIDES,
    slide,
    setSlide,
    challengeTitle: "Zero-Disaster Mystery Lab Challenge",
    challengeGoal: "Run ≥ 80 trials with the Kleene Surprise BioNet in the right sidebar, achieving ≥ +50 payoff with ≤ 1 lethal disaster (then compare against Forced Binary MLP).",
    challengeProgress: Math.min(1, (sim.step >= 80 && sim.disasters <= 1 ? Math.max(0, sim.payoff) / 50 : sim.step / 120)),
    challengeStatus: `${sim.step}/180 · Payoff ${sim.payoff > 0 ? "+" : ""}${sim.payoff} · Disasters ${sim.disasters}`,
    passed,
    kpis: [
      { label: "Policy", value: policy, tone: "accent" },
      { label: "Trial", value: `${sim.step}/180` },
      { label: "Payoff", value: `${sim.payoff >= 0 ? "+" : ""}${sim.payoff.toFixed(1)}`, tone: sim.payoff > 40 ? "ok" : sim.payoff < 0 ? "err" : undefined },
      { label: "Disasters", value: `${sim.disasters}`, tone: sim.disasters === 0 ? "ok" : "err" },
      { label: "Engrams", value: `${sim.knownVials.size}/20` },
    ],
    leftPaneTitle: "Kleene Gate & 180-Vial Mystery Lab",
    leftPaneHint: "0 = Unknown triggers safe inspection",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-card" data-tone={kleeneOut === 1 ? "ok" : kleeneOut === -1 ? "err" : "accent"} style={{ cursor: "default" }}>
          <strong>Kleene Truth Gate: ({a > 0 ? "+1" : a}) {op} ({b > 0 ? "+1" : b}) = {kleeneOut === 1 ? "+1 (True)" : kleeneOut === -1 ? "−1 (False)" : "0 (Unknown)"}</strong>
          <small>Click A, B, or Gate in the right sidebar to test 3-valued logic propagation.</small>
        </div>
        <div className="sim-grid">
          {Array.from({ length: 12 }, (_, i) => {
            const known = sim.knownVials.get(i);
            return (
              <div key={i} className="sim-card" data-tone={known === 1 ? "ok" : known === -1 ? "err" : undefined} style={{ cursor: "default" }}>
                <strong>Vial #{i + 1}</strong>
                <small>{known === 1 ? "+1 Safe (known)" : known === -1 ? "−1 Toxic (known)" : "0 Unseen"}</small>
              </div>
            );
          })}
        </div>
        <div className="sim-log" aria-label="Mystery vial trial log">
          {sim.recent.length === 0 && <span>Press Run or Step in the right sidebar to start testing mystery vials.</span>}
          {sim.recent.map(ev => (
            <div key={ev.step}>
              <b>#{ev.step}</b> Vial {ev.vialId + 1} ({ev.novel ? "NOVEL" : "known"}) →{" "}
              <span data-tone={ev.disaster ? "err" : ev.decision === "inspect" ? "accent" : "ok"}>
                {ev.decision.toUpperCase()} ({ev.reward >= 0 ? "+" : ""}{ev.reward.toFixed(2)})
              </span>
              {ev.engramWritten && " · 1-shot engram saved"}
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
        <FieldRow label="Active policy"><span>{policy}</span></FieldRow>
        <FieldRow label="Known vials"><span>{sim.knownVials.size} / 20</span></FieldRow>
        <FieldRow label="Safe inspections"><span>{sim.inspections}</span></FieldRow>
        <FieldRow label="Lethal disasters"><span>{sim.disasters}</span></FieldRow>
        <FieldRow label="Exact accuracy"><span>{sim.step ? `${((sim.correct / sim.step) * 100).toFixed(1)}%` : "—"}</span></FieldRow>
        <p className="rp-desc">In Emergence Demo 03B, Kleene Surprise BioNet scored +161.66 payoff with 0.05 disasters vs Forced Binary MLP's +61.75 / 15.75 disasters (315× safer).</p>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Agent Policy</span>
          <div className="demo-net-picker">
            {([
              ["kleene-bionet", "Kleene Surprise BioNet", "0.05 dis."],
              ["entropy-abstain", "Entropy Abstain MLP", "6.30 dis."],
              ["forced-binary", "Forced Binary MLP", "15.75 dis."],
            ] as const).map(([id, label, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={policy === id} onClick={() => { setPlaying(false); setPolicy(id); setSim(createVialSim(id)); }}>
                <span>{label}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Run 180-Vial Lab</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Run"}</Button>
            <Button onClick={stepOne}>Step</Button>
            <Button onClick={() => { setPlaying(false); setSim(createVialSim(policy)); }}>Reset</Button>
          </div>
          <Button onClick={() => runFull180()}>Simulate all 180 trials</Button>
          <FieldRow label={`Sensor noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={0.4} step={0.02} /></FieldRow>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Interactive Kleene Gate</span>
          <div className="rp-grid-2">
            {(["AND", "OR", "IMPLIES", "EQUIV"] as KleeneOp[]).map(o => (
              <Button key={o} primary={op === o} onClick={() => setOp(o)}>{o}</Button>
            ))}
          </div>
          <div className="rp-grid-3">
            {([-1, 0, 1] as Trit[]).map(v => <Button key={`a${v}`} primary={a === v} onClick={() => setA(v)}>A={v > 0 ? "+1" : v}</Button>)}
          </div>
          <div className="rp-grid-3">
            {([-1, 0, 1] as Trit[]).map(v => <Button key={`b${v}`} primary={b === v} onClick={() => setB(v)}>B={v > 0 ? "+1" : v}</Button>)}
          </div>
        </div>
      </>
    ),
    windows: [
      {
        id: "payoff",
        title: "Payoff & Engram Growth",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        content: (
          <MultiCurveChart
            xLabel="Trial"
            yRange={[Math.min(-10, ...sim.history.map(h => h.payoff)), Math.max(20, ...sim.history.map(h => h.payoff))]}
            series={[
              { label: "Payoff", values: sim.history.map(h => h.payoff), color: "var(--aether-color-ok)" },
              { label: "Disasters ×10", values: sim.history.map(h => h.disasters * 10), color: "var(--aether-color-error)", dashed: true },
            ]}
          />
        ),
      },
      {
        id: "compare",
        title: "Demo 03B Published Benchmark",
        icon: <AetherIcon name="compare" />,
        width: 370,
        content: (
          <ModelComparisonChart
            metricLabel="Exact Decision Acc"
            rows={[
              { name: "Kleene Surprise BioNet", value: 0.981, meta: "+161.7 · 0.05 dis", highlight: true },
              { name: "Entropy Abstain MLP", value: 0.842, meta: "+74.2 · 6.30 dis" },
              { name: "Forced Binary MLP", value: 0.728, meta: "+61.8 · 15.75 dis" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Run trials", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step 1 vial", icon: <AetherIcon name="step" /> },
      { id: "run180", label: "Run 180 trials", icon: <AetherIcon name="bolt" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepOne(); return ""; }
      if (id === "run180") { runFull180(); return "Completed 180-vial run."; }
      if (id === "reset") { setPlaying(false); setSim(createVialSim(policy)); return ""; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Kleene Surprise BioNet achieved +${sim.payoff.toFixed(1)} payoff with only ${sim.disasters} disasters.`
        : `Switch to Kleene Surprise BioNet and run ≥ 80 trials (target: ≥ +50 payoff and ≤ 1 disaster).`,
    reportTable: {
      caption: "Emergence Demo 03 — Kleene 3-Valued Logic & 180-Vial Mystery Lab (20 seeds)",
      source: "Emergence Demos/demo_03_surprise_memory_and_kleene_logic/surprise_kleene_logic.py",
      headers: ["Agent / Model", "Mean Payoff", "Exact %", "Lethal Disasters", "Notes"],
      rows: [
        ["Kleene_Surprise_BioNet", "+161.66", "98.1%", "0.05", "315× fewer disasters; 0-band triggers 1-shot engram"],
        ["Entropy_Abstain_MLP", "+74.22", "84.2%", "6.30", "Softmax entropy still overconfident on novel vials"],
        ["Forced_Binary_MLP", "+61.75", "72.8%", "15.75", "No 0-unknown state forces lethal guesses"],
        ["Demo 14 Ablation (Kleene ON vs OFF)", "362.9 vs 84.4", "—", "0.00 vs 2.55", "Disabling silent 0 collapses return by 4.3×"],
      ],
      takeaway: "Explicit silent-0 uncertainty transforms unknown inputs from lethal guesses into safe 1-shot memory acquisition.",
    },
    code: `# Emergence Demo 03: Kleene 3-Valued Logic & Surprise Engram Gate
# +1 = True / Approach, 0 = Unknown / Inspect, -1 = False / Veto
def kleene_and(a, b): return min(a, b)      # (+1 AND 0) -> 0 (unknown)
def kleene_or(a, b):  return max(a, b)      # (-1 OR  0) -> 0 (unknown)
if trinary_margin_band(vial) == 0:
    valence = safe_inspect(vial)            # cost -0.15 instead of -8.0 disaster
    episodic_bank.write_oneshot(vial, valence)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EPISODE 2: CONCEPT COLUMNS, STAR-WIRING & PHASE BINDING (Demos 24, 25, 26)
   ═══════════════════════════════════════════════════════════════════════════ */
const CONCEPT_SLIDES: Slide[] = [
  {
    title: "The hub-flooding bug in flat word graphs",
    body: [
      "In Demo 24 (305,640 word columns), asking about your cat 'Athena' failed: the word 'athena' linked straight to the huge Greek Goddess hub, drowning your personal memory.",
    ],
  },
  {
    title: "Star-Wiring + Priming vs. Coincidence Firing",
    body: [
      "Demo 25 fixed hub flooding by separating Word Columns from Concept/Episode Hub Columns and enforcing Coincidence Firing: 1 input only primes; ≥2 coinciding inputs fire (scaled by 1/√deg), achieving 0 spurious fires across 423,299 columns.",
    ],
  },
  {
    title: "Exceptions (−1) and Kuramoto Phase Binding",
    body: [
      "A single −1 wire ('penguin −1→ can fly') blocks inheritance cleanly, and Kuramoto oscillators (Demo 26) separate two simultaneous thoughts onto opposite phases!",
    ],
  },
];

function PhaseCircleCanvas({ phases }: { phases: number[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const W = 220, H = 136, cx = W / 2, cy = H / 2, R = 46;
    ctx.clearRect(0, 0, W, H);
    ctx.strokeStyle = "rgba(148,163,184,0.35)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.arc(cx, cy, R, 0, Math.PI * 2);
    ctx.stroke();

    const labels = ["Athena", "Pet", "Cat", "Zeus", "Greece", "Thunder"];
    phases.forEach((ph, i) => {
      const x = cx + Math.cos(ph) * R;
      const y = cy + Math.sin(ph) * R;
      const isA = i < 3;
      ctx.strokeStyle = isA ? "#3b82f6" : "#ef4444";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(cx, cy);
      ctx.lineTo(x, y);
      ctx.stroke();
      ctx.fillStyle = isA ? "#3b82f6" : "#ef4444";
      ctx.beginPath();
      ctx.arc(x, y, 5.5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "10px system-ui";
      ctx.textAlign = Math.cos(ph) >= 0 ? "left" : "right";
      ctx.fillText(labels[i], x + (Math.cos(ph) >= 0 ? 8 : -8), y + 3);
    });
  }, [phases]);
  return <canvas ref={ref} width={220} height={136} style={{ width: 220, height: 136 }} />;
}

export function useConceptColumnsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [mode, setMode] = useState<"clique" | "star-coincidence">("star-coincidence");
  const [cues, setCues] = useState<string[]>(["w-athena", "w-pet"]);
  const [phases, setPhases] = useState<number[]>([0.2, 2.3, 4.5, 0.8, 3.1, 5.2]);
  const [coupling, setCoupling] = useState(1.4);
  const [repel, setRepel] = useState(0.9);
  const [bindingOn, setBindingOn] = useState(true);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const live = useRef({ coupling, repel });
  live.current = { coupling, repel };
  useTicker(bindingOn, 18, () => setPhases(p => stepKuramoto(p, live.current.coupling, live.current.repel)), () => {});

  const res = useMemo(() => evaluateConceptQuery(cues, mode), [cues, mode]);
  const sepDeg = phaseSeparationDeg(phases);
  const toggleCue = (id: string) => setCues(prev => (prev.includes(id) ? prev.filter(x => x !== id) : [...prev, id]));

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: mode === "star-coincidence" ? "Star-Wired Columns" : "Clique Word Graph",
    tick: sepDeg,
    layers: [
      {
        id: "cc-words",
        name: "Word Columns",
        kind: "input",
        totalNeurons: 5,
        activations: CONCEPT_NODES.slice(0, 5).map(n => (cues.includes(n.id) ? 1 : 0)),
        labels: ["athena", "pet", "greece", "bird", "penguin"],
        weightFormat: "L4 lexical",
      },
      {
        id: "cc-hubs",
        name: "Concept & Episode Hubs",
        kind: "column",
        totalNeurons: 5,
        activations: CONCEPT_NODES.slice(5).map(n => {
          const st = res.states[n.id];
          return st === "fired" ? 1 : st === "primed" ? 0.35 : st === "inhibited" ? -1 : 0;
        }),
        labels: ["Goddess", "My Cat", "Owl", "Whiskers", "Can Fly"],
        weightFormat: "{-1,0,+1} L2/3",
      },
      {
        id: "cc-phase",
        name: "Kuramoto Phase",
        kind: "oscillator",
        totalNeurons: 6,
        activations: phases.map(p => Math.cos(p)),
        labels: ["Athena", "Pet", "Cat", "Zeus", "Greece", "Thunder"],
        weightFormat: "phase sync",
      },
    ],
  }), [cues, mode, res, phases, sepDeg]);

  const passed =
    mode === "star-coincidence" &&
    res.states["e-cat"] === "fired" &&
    res.states["c-goddess"] !== "fired" &&
    sepDeg >= 130;

  return buildDiscoveryLesson({
    seriesTabLabel: "Concepts",
    slides: CONCEPT_SLIDES,
    slide,
    setSlide,
    challengeTitle: "Zero-Spurious Recall & Dual-Thought Separation",
    challengeGoal: "Use Star-Wiring + Coincidence to fire 'My Cat Athena' without triggering 'Goddess Athena', while separating Thought A & B by ≥ 130° via Kuramoto oscillators.",
    challengeProgress: ((res.states["e-cat"] === "fired" && res.states["c-goddess"] !== "fired" ? 0.5 : 0) + Math.min(0.5, (sepDeg / 130) * 0.5)),
    challengeStatus: `Spurious ${res.spuriousFires} · Phase Δ ${sepDeg}°`,
    passed,
    kpis: [
      { label: "Wiring", value: mode === "star-coincidence" ? "Star + Coinc." : "Flat Clique", tone: mode === "star-coincidence" ? "ok" : "err" },
      { label: "Cat Episode", value: res.states["e-cat"].toUpperCase(), tone: res.states["e-cat"] === "fired" ? "ok" : undefined },
      { label: "Goddess Hub", value: res.states["c-goddess"].toUpperCase(), tone: res.spuriousFires > 0 ? "err" : "ok" },
      { label: "Phase Δ", value: `${sepDeg}°`, tone: sepDeg >= 130 ? "ok" : "accent" },
    ],
    leftPaneTitle: "Concept Columns & Kuramoto Phase Binding",
    leftPaneHint: "Blue = Thought A · Red = Thought B",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-grid">
          {CONCEPT_NODES.slice(5).map(n => {
            const st = res.states[n.id];
            const tone = st === "fired" ? "ok" : st === "inhibited" ? "err" : st === "primed" ? "accent" : undefined;
            return (
              <div key={n.id} className="sim-card" data-tone={tone} style={{ cursor: "default" }}>
                <strong>{n.label}</strong>
                <small>{st.toUpperCase()} · deg {n.degree}</small>
              </div>
            );
          })}
        </div>
        <div className="demo-canvas-box" style={{ minHeight: 146 }}>
          <PhaseCircleCanvas phases={phases} />
        </div>
        <div className="demo-legend">
          <span><i className="demo-swatch" style={{ background: "#3b82f6" }} />Thought A (Athena · Pet · Cat)</span>
          <span><i className="demo-swatch" style={{ background: "#ef4444" }} />Thought B (Zeus · Greece · Thunder)</span>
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
        <FieldRow label="Active cues"><span>{cues.map(c => c.slice(2)).join(" + ") || "none"}</span></FieldRow>
        <FieldRow label="Wiring mode"><span>{mode}</span></FieldRow>
        <FieldRow label="Spurious fires"><span>{res.spuriousFires}</span></FieldRow>
        <FieldRow label="Phase split Δθ"><span>{sepDeg}° (ideal 180°)</span></FieldRow>
        <p className="rp-desc">Try activating 'bird' + 'penguin' to watch the −1 exception link actively inhibit 'Can Fly'!</p>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Graph Wiring Architecture</span>
          <div className="rp-grid-2">
            <Button primary={mode === "star-coincidence"} onClick={() => setMode("star-coincidence")}>Star + Coinc.</Button>
            <Button primary={mode === "clique"} onClick={() => setMode("clique")}>Flat Clique</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Activate Word Cues</span>
          <div className="rp-grid-2">
            {CONCEPT_NODES.slice(0, 5).map(n => (
              <Button key={n.id} primary={cues.includes(n.id)} onClick={() => toggleCue(n.id)}>
                {n.label.replace("word: ", "")}
              </Button>
            ))}
          </div>
          <div className="rp-grid-2">
            <Button onClick={() => setCues(["w-athena"])}>Solo 'athena'</Button>
            <Button onClick={() => setCues(["w-bird", "w-penguin"])}>Penguin test</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Kuramoto Phase Binding</span>
          <div className="rp-grid-2">
            <Button primary onClick={() => setBindingOn(b => !b)}>{bindingOn ? "Pause" : "Sync"}</Button>
            <Button onClick={() => setPhases([0.2, 2.3, 4.5, 0.8, 3.1, 5.2])}>Scramble</Button>
          </div>
          <FieldRow label={`Within-thought K: ${coupling.toFixed(1)}`}><Slider ariaLabel="Coupling" value={coupling} onChange={setCoupling} min={0} max={2.5} step={0.1} /></FieldRow>
          <FieldRow label={`Cross-thought repel: ${repel.toFixed(1)}`}><Slider ariaLabel="Repel" value={repel} onChange={setRepel} min={0} max={2.0} step={0.1} /></FieldRow>
        </div>
      </>
    ),
    windows: [
      {
        id: "compare",
        title: "Demos 24–26 Benchmarks",
        icon: <AetherIcon name="compare" />,
        width: 360,
        content: (
          <ModelComparisonChart
            metricLabel="Dual-Thought / Star Recall"
            rows={[
              { name: "Star-Wiring Told-Facts (0 spurious)", value: 1.0, meta: "423k cols · 34.4 MB", highlight: true },
              { name: "Kuramoto Phase Discovery", value: 0.764, meta: "500 mixed pairs" },
              { name: "Phase-Bound Dual Recall", value: 0.448, meta: "vs 38.0% unbound" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "play", label: bindingOn ? "Pause oscillators" : "Run oscillators", icon: <AetherIcon name={bindingOn ? "pause" : "play"} />, active: bindingOn },
      { id: "reset", label: "Scramble phases", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setBindingOn(b => !b); return ""; }
      if (id === "reset") { setPhases([0.2, 2.3, 4.5, 0.8, 3.1, 5.2]); return "Phases scrambled."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Star-wiring fired My Cat Athena with 0 spurious fires and phase separation ${sepDeg}°.`
        : `Switch to Star + Coincidence, query athena + pet, and let Kuramoto coupling separate the two thoughts by ≥ 130°.`,
    reportTable: {
      caption: "Demos 24, 25 & 26 — Concept Columns, Star-Wiring & Kuramoto Phase Binding",
      source: "demos/demo_24_concept_columns/, demo_25_concept_memory/, demo_26_rhythm_binding/",
      headers: ["Architecture", "Scale", "Memory", "Key Measured Result"],
      rows: [
        ["Demo 24 Word Columns (Clique)", "305,640 cols / 4.33M links", "95.0 MB", "WordNet is-a Top-10 35.8%; user cat drowned by goddess hub"],
        ["Demo 25 Concept Columns (Star)", "423,299 cols / 1.72M links", "34.4 MB (2.8× smaller)", "6/6 facts exact, 0 spurious fires across 423,299 columns"],
        ["Demo 26 Kuramoto Phase Binding", "500 mixed 2-thought pairs", "—", "76.4% unsupervised split; dual recall 38.0% → 44.8%"],
      ],
    },
    code: `# Demo 25 Star-Wiring + Priming/Coincidence & Demo 26 Kuramoto Binding
score[hub] += (1 / sqrt(degree[hub])) * link_sign   # -1 blocks inheritance
state[hub] = "FIRE" if active_inputs >= 2 else ("PRIME" if active_inputs == 1 else "QUIET")
# Kuramoto dual-thought oscillator phase separation:
theta[i] += dt * (omega + sum(K_ij * sin(theta[j] - theta[i])))`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EPISODE 3: TWO-STAGE EPISODIC, ENGRAM STRENGTH & CAP-ARMS (Demos 13C, 31, 35)
   ═══════════════════════════════════════════════════════════════════════════ */
const EPISODIC_SLIDES: Slide[] = [
  {
    title: "Two-Stage 1-Bit → Sparse Trinary Episodic Memory",
    body: [
      "Under heavy query noise (σ = 2.15), pure 1-bit sign lookup drops from 99.9% → 72.0%.",
      "Prefiltering Top-32 with 1-bit popcount then reranking with sparse {-1,0,+1} codes recovers 94.8% recall at 11.9× smaller RAM than FP32!",
    ],
  },
  {
    title: "Power-Law Engram Strength & Testing Effect",
    body: [
      "Real memories follow power-law decay (1 + ln uses) / √(1 + age/τ): rehearsing an engram ≥3 times lifts 1-clue recall from 0% → 95–99% and outlasts exponential fade.",
    ],
  },
  {
    title: "Short-Term Context Buffer: Capacitor Arms vs. Halving",
    body: [
      "Exponential halving forgets context across 3 unrelated distractor sentences (100% → 0%), while multi-timescale Capacitor Arms (τ=0, 8, 64) hold 100%!",
    ],
  },
];

export function useEpisodicEngramLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [noiseSigma, setNoiseSigma] = useState(1.8);
  const [uses, setUses] = useState(4);
  const [age, setAge] = useState(20);
  const [distractors, setDistractors] = useState(3);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const bench = useMemo(() => runTwoStageBenchmark(128, 64, noiseSigma), [noiseSigma]);
  const exc = engramExcitability(uses, age);
  const stm = shortTermRecall(distractors);

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: "Two-Stage Episodic + CapArms",
    tick: Math.round(noiseSigma * 10 + distractors),
    layers: [
      { id: "ep-q", name: "Noisy Query", kind: "input", totalNeurons: 64, activations: Array.from({ length: 8 }, (_, i) => Math.sin(i * 1.3 + noiseSigma)), weightFormat: "D=64" },
      { id: "ep-1b", name: "1-Bit Pre-Filter", kind: "memory", totalNeurons: 32, activations: Array.from({ length: 8 }, (_, i) => (i < 3 ? 1 : -0.4)), weightFormat: "1-bit popcnt" },
      { id: "ep-3b", name: "Trinary Rerank", kind: "column", totalNeurons: 16, activations: Array.from({ length: 6 }, (_, i) => (i === 0 ? bench.twoStageAcc : 0)), weightFormat: "{-1,0,+1} rANS" },
      { id: "ep-stm", name: "Cap-Arms STM", kind: "oscillator", totalNeurons: 3, activations: [1 / (1 + distractors), stm.capArms, Math.min(1, exc.powerLaw / 2.2)], labels: ["τ=0", "τ=8..64", "Engram"], weightFormat: "multi-τ" },
    ],
  }), [noiseSigma, distractors, bench, stm, exc]);

  const gainPts = Math.round((bench.twoStageAcc - bench.oneBitAcc) * 100);
  const passed = noiseSigma >= 1.6 && bench.twoStageAcc > bench.oneBitAcc && stm.capArms >= 0.95 && distractors >= 2;

  return buildDiscoveryLesson({
    seriesTabLabel: "Episodic",
    slides: EPISODIC_SLIDES,
    slide,
    setSlide,
    challengeTitle: "High-Noise Recall & Distractor Survival",
    challengeGoal: "Set query noise σ ≥ 1.6 and distractors ≥ 2 in the right sidebar to observe Two-Stage Trinary Rerank beating 1-Bit AND Capacitor Arms holding ≥ 95% short-term context.",
    challengeProgress: (noiseSigma >= 1.6 ? 0.5 : 0.2) + (distractors >= 2 && stm.capArms >= 0.95 ? 0.5 : 0.1),
    challengeStatus: `2-Stage +${gainPts} pts · CapArms ${Math.round(stm.capArms * 100)}%`,
    passed,
    kpis: [
      { label: "1-Bit Recall", value: `${(bench.oneBitAcc * 100).toFixed(1)}%`, tone: bench.oneBitAcc < 0.75 ? "err" : undefined },
      { label: "2-Stage Trinary", value: `${(bench.twoStageAcc * 100).toFixed(1)}%`, tone: "ok" },
      { label: "RAM Saving", value: "11.9×", tone: "accent" },
      { label: "Cap-Arms STM", value: `${Math.round(stm.capArms * 100)}%`, tone: stm.capArms > 0.8 ? "ok" : "err" },
    ],
    leftPaneTitle: "Live Episodic Recall, Engram Strength & Context Buffer",
    leftPaneHint: "Tune σ, uses, age, and distractors in right sidebar",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel={`Retrieval @ σ=${noiseSigma.toFixed(1)}`}
          items={[
            { label: "Two-Stage 1b→Tri", value: bench.twoStageAcc, color: "var(--aether-color-ok)" },
            { label: "FP32 Exact (10 MB)", value: bench.fp32Acc, color: "var(--aether-color-accent)" },
            { label: "Pure 1-Bit Sign", value: bench.oneBitAcc, color: "var(--aether-color-error)" },
          ]}
        />
        <PerClassBarsChart
          meanLabel={`STM Context after ${distractors} distractor sentences`}
          items={[
            { label: "Capacitor Arms", value: stm.capArms, color: "var(--aether-color-ok)" },
            { label: "Halving (0.5/sent)", value: stm.halving, color: "var(--aether-color-error)" },
          ]}
        />
        <div className="sim-card" data-tone="accent" style={{ cursor: "default" }}>
          <strong>Engram Excitability (uses={uses}, age={age})</strong>
          <small>
            Power-Law: {exc.powerLaw.toFixed(2)} ({exc.powerLaw >= 0.9 ? "1-clue pop-up!" : "needs ≥2 clues"}) · Exponential: {exc.exponential.toFixed(2)}
          </small>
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
        <FieldRow label="Query noise σ"><span>{noiseSigma.toFixed(2)}</span></FieldRow>
        <FieldRow label="2-Stage gain"><span>+{gainPts} pts over 1-bit</span></FieldRow>
        <FieldRow label="10k-engram RAM"><span>840 KB vs 10 MB FP32</span></FieldRow>
        <FieldRow label="Engram power-law"><span>{exc.powerLaw.toFixed(3)}</span></FieldRow>
        <FieldRow label="Cap-Arms vs Halving"><span>{Math.round(stm.capArms * 100)}% vs {Math.round(stm.halving * 100)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Two-Stage Retrieval (Demo 13C)</span>
          <FieldRow label={`Query noise σ: ${noiseSigma.toFixed(1)}`}><Slider ariaLabel="Query noise" value={noiseSigma} onChange={setNoiseSigma} min={0.4} max={2.4} step={0.2} /></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Engram Strength (Demo 31)</span>
          <FieldRow label={`Rehearsal uses: ${uses}`}><Slider ariaLabel="Uses" value={uses} onChange={v => setUses(Math.round(v))} min={1} max={12} step={1} /></FieldRow>
          <FieldRow label={`Age (ticks): ${age}`}><Slider ariaLabel="Age" value={age} onChange={v => setAge(Math.round(v))} min={0} max={60} step={2} /></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Short-Term Context (Demo 35)</span>
          <FieldRow label={`Distractor sentences: ${distractors}`}><Slider ariaLabel="Distractors" value={distractors} onChange={v => setDistractors(Math.round(v))} min={0} max={5} step={1} /></FieldRow>
        </div>
      </>
    ),
    windows: [
      {
        id: "noise-curve",
        title: "Recall vs. Noise Curve",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        content: (
          <MultiCurveChart
            xLabel="Noise σ (0.4 → 2.4)"
            yRange={[0, 1.05]}
            series={[
              { label: "2-Stage 1b→Trinary", values: bench.twoStageCurve, color: "var(--aether-color-ok)" },
              { label: "Pure 1-Bit Sign", values: bench.oneBitCurve, color: "var(--aether-color-error)" },
            ]}
          />
        ),
      },
    ],
    onTool: id => {
      if (id === "reset") { setNoiseSigma(1.8); setUses(4); setAge(20); setDistractors(3); return "Reset parameters."; }
    },
    checkMessage: () =>
      passed
        ? `Passed! Two-Stage Rerank beats 1-Bit by +${gainPts} pts under σ=${noiseSigma.toFixed(1)} while Cap-Arms holds ${Math.round(stm.capArms * 100)}% across ${distractors} distractors.`
        : `Set noise σ ≥ 1.6 and distractors to 2–3 to verify both discoveries.`,
    reportTable: {
      caption: "Demos 13C, 31 & 35 — Two-Stage Episodic Bank, Engram Strength & Cap-Arms STM",
      source: "Emergence Demos/demo_13, demos/demo_31_engram_strength/, demos/demo_35_short_term/",
      headers: ["Benchmark", "Baseline", "Playground Discovery", "Measured Gain"],
      rows: [
        ["10k Engrams @ σ=2.15 (Demo 13C)", "Pure 1-Bit: 72.03%", "1-Bit Top-32 → Trinary Rerank: 94.77%", "+22.74 pts at 840 KB (11.9× < FP32)"],
        ["Engram 1-Clue Recall (Demo 31)", "1–2 uses: 0.0% / Exp @ age 40: 0%", "≥3 uses: 95–99% / Power-Law @ 40: 19%", "Captures testing effect + long tail"],
        ["STM across 3 Distractors (Demo 35)", "Halving (0.5/sent): 0.0%", "Capacitor Arms (τ=0,8,64): 100.0%", "+100 pts (0–5% interference)"],
      ],
    },
    code: `# Two-Stage 1-Bit -> Sparse Trinary Rerank (Demo 13C) + Power-Law Engram (Demo 31)
top32 = popcnt_topk(query_sign, bank_1bit, k=32)
best  = argmax(dot(query_float, bank_trinary[i]) for i in top32)
excitability = (1 + log(uses)) / sqrt(1 + age / tau)`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EPISODE 4: WAKE-SLEEP-HARDEN & DUAL EPISODIC→PRINCIPLE (Demo 16 + Mod 28)
   ═══════════════════════════════════════════════════════════════════════════ */
const WAKE_SLIDES: Slide[] = [
  {
    title: "Why standard online training erases Day 1",
    body: [
      "Training Online Adam BP across 5 sequential days hits 89% on today's classes—while erasing Day 1 to 0.0% (overall 18.1%)!",
    ],
  },
  {
    title: "Awake fast weights + Nightly sharp-wave ripple sleep",
    body: [
      "During Awake (<3.6 ms/step, 0 backprop), WakeSleepPlasticColumn learns via k-WTA fast weights + 1-shot episodic bank. During Nightly Sleep (<0.4 s, 0 raw dataset), ripple replay hardens knowledge into −1/0/+1 slow weights and resets fast weights (SHY).",
    ],
  },
  {
    title: "Hippocampal 1-shot veto for rare exceptions",
    body: [
      "On Day 6, a rare glowing cactus breaks the cortical rule. The hippocampal 1-shot veto overrides the principle immediately (100% accuracy) without corrupting the general rule!",
    ],
  },
];

export function useWakeSleepLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [mode, setMode] = useState<WakeSleepMode>("wake-sleep");
  const [state, setState] = useState(() => advanceWakeSleep(createWakeSleepState("wake-sleep")));
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const reset = (m = mode) => {
    setMode(m);
    setState(advanceWakeSleep(createWakeSleepState(m)));
  };
  const runAll6Days = () => {
    let cur = createWakeSleepState(mode);
    for (let i = 0; i < 11; i++) cur = advanceWakeSleep(cur);
    setState(cur);
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `Wake-Sleep (${mode}) · D${state.day} ${state.phase}`,
    tick: state.history.length,
    layers: [
      { id: "ws-in", name: "k-WTA Cortex", kind: "input", totalNeurons: 256, activations: state.dayAccs.map(v => v || 0.05), labels: ["Day1", "Day2", "Day3", "Day4", "Day5"] },
      { id: "ws-fast", name: "Fast Weights", kind: "dense", totalNeurons: 64, activations: Array.from({ length: 6 }, (_, i) => (i % 2 === 0 ? state.fastWeightNorm : -state.fastWeightNorm * 0.4)), weightFormat: "SHY reset" },
      { id: "ws-hip", name: "Hippocampus", kind: "memory", totalNeurons: Math.max(1, state.episodicCount), activations: [state.exceptionAcc || 0.2, Math.min(1, state.episodicCount / 120), state.phase === "sleep" ? 1 : 0.2, state.prunedCount > 0 ? -0.6 : 0], labels: ["1-Shot Veto", "Engrams", "Ripple", "Pruned"] },
      { id: "ws-slow", name: "Slow Principles", kind: "column", totalNeurons: Math.max(10, state.slowTrits), activations: state.dayAccs.map(v => (v > 0.5 ? 1 : v > 0.1 ? 0.3 : -0.3)), weightFormat: "{-1,0,+1} hard" },
    ],
  }), [mode, state]);

  const seen = Math.min(5, Math.max(1, state.day));
  const overall = state.dayAccs.slice(0, seen).reduce((a, b) => a + b, 0) / seen;
  const passed = mode === "wake-sleep" && state.day >= 6 && state.dayAccs[0] >= 0.7 && state.exceptionAcc >= 0.99;

  return buildDiscoveryLesson({
    seriesTabLabel: "Wake-Sleep",
    slides: WAKE_SLIDES,
    slide,
    setSlide,
    challengeTitle: "6-Day Continual Survival + Rare Exception Veto",
    challengeGoal: "Step Wake-Sleep-Harden through all 5 days + Nightly Ripples and Day-6 rare exception, keeping Day-1 retention ≥ 70% AND Day-6 exception = 100% (0 backprop).",
    challengeProgress: (state.day / 6) * (state.dayAccs[0] >= 0.7 ? 1 : 0.5),
    challengeStatus: `Day ${state.day}/6 · D1 Ret ${Math.round(state.dayAccs[0] * 100)}% · Exc ${Math.round(state.exceptionAcc * 100)}%`,
    passed,
    kpis: [
      { label: "Phase", value: `Day ${state.day} · ${state.phase.toUpperCase()}`, tone: "accent" },
      { label: "Overall", value: `${(overall * 100).toFixed(1)}%`, tone: overall >= 0.65 ? "ok" : "err" },
      { label: "Day-1 Ret", value: `${(state.dayAccs[0] * 100).toFixed(0)}%`, tone: state.dayAccs[0] >= 0.7 ? "ok" : "err" },
      { label: "Day-6 Exc", value: state.day >= 6 ? `${Math.round(state.exceptionAcc * 100)}%` : "Pending", tone: state.exceptionAcc >= 0.99 ? "ok" : undefined },
      { label: "Pruned", value: `${state.prunedCount}` },
    ],
    leftPaneTitle: "5-Day Continual Accuracy & Day-6 Rare Exception",
    leftPaneHint: "Zero backprop · Nightly sharp-wave ripple consolidation",
    leftPaneContent: (
      <div className="sim-stack">
        <PerClassBarsChart
          meanLabel="Per-Day Domain Retention"
          items={[
            ...state.dayAccs.map((v, i) => ({
              label: `Day ${i + 1}`,
              value: v,
              color: v >= 0.7 ? "var(--aether-color-ok)" : v > 0 ? "var(--aether-color-error)" : undefined,
            })),
            { label: "Day 6 Exc.", value: state.exceptionAcc, color: "var(--aether-color-accent)" },
          ]}
        />
        <div className="sim-grid">
          <div className="sim-card" style={{ cursor: "default" }}>
            <strong>Fast Weight Norm</strong>
            <small>{state.fastWeightNorm.toFixed(2)} (SHY resets nightly)</small>
          </div>
          <div className="sim-card" style={{ cursor: "default" }}>
            <strong>Hardened Slow Trits</strong>
            <small>{state.slowTrits.toLocaleString()} {"{-1,0,+1}"}</small>
          </div>
          <div className="sim-card" style={{ cursor: "default" }}>
            <strong>Episodic Bank</strong>
            <small>{state.episodicCount} active · {state.prunedCount} pruned</small>
          </div>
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
        <FieldRow label="Regime"><span>{mode}</span></FieldRow>
        <FieldRow label="Day / Phase"><span>Day {state.day} ({state.phase})</span></FieldRow>
        <FieldRow label="Backprop calls"><span>{mode === "online-adam-bp" ? state.day * 200 : 0}</span></FieldRow>
        <FieldRow label="Day-1 Retention"><span>{(state.dayAccs[0] * 100).toFixed(1)}%</span></FieldRow>
        <FieldRow label="Day-6 Rare Veto"><span>{(state.exceptionAcc * 100).toFixed(0)}%</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Continual Learning Strategy</span>
          <div className="demo-net-picker">
            {([
              ["wake-sleep", "Wake-Sleep-Harden (0-BP)", "71.5% / D1 80%"],
              ["no-sleep", "Awake Only (No Sleep)", "18.5%"],
              ["online-adam-bp", "Online Adam Backprop", "18.1% / D1 0%"],
            ] as const).map(([id, label, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={mode === id} onClick={() => reset(id)}>
                <span>{label}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Advance Lifespan</span>
          <div className="rp-grid-2">
            <Button primary disabled={state.day >= 6 && state.phase === "awake"} onClick={() => setState(s => advanceWakeSleep(s))}>
              {state.phase === "awake" && state.day < 6 ? `Sleep Night ${state.day}` : `Next Day ${Math.min(6, state.day + 1)}`}
            </Button>
            <Button onClick={() => reset(mode)}>Reset</Button>
          </div>
          <Button onClick={runAll6Days}>Run Full 6-Day Lifespan</Button>
        </div>
      </>
    ),
    windows: [
      {
        id: "ws-curves",
        title: "Lifespan Overall vs. Day-1 Retention",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        content: (
          <MultiCurveChart
            xLabel="Wake / Sleep Cycle"
            yRange={[0, 1.05]}
            series={[
              { label: "Overall Acc", values: state.history.map(h => h.overall), color: "var(--aether-color-ok)" },
              { label: "Day-1 Retention", values: state.history.map(h => h.day1Ret), color: "var(--aether-color-accent)", dashed: true },
            ]}
          />
        ),
      },
      {
        id: "ws-bench",
        title: "Module Demo 28 Published Results",
        icon: <AetherIcon name="compare" />,
        width: 370,
        content: (
          <ModelComparisonChart
            metricLabel="5-Day Imagenette / DailyDialog"
            rows={[
              { name: "Wake-Sleep-Harden (Imagenette)", value: 0.7152, meta: "0-BP · D1 80.2%", highlight: true },
              { name: "Wake-Sleep-Harden (DailyDialog)", value: 0.5875, meta: "Beats Adam+ER40 +14.9pt", highlight: true },
              { name: "Float32 Adam+ER40 (DailyDialog)", value: 0.4389, meta: "Requires replay buffer" },
              { name: "No-Sleep (Imagenette)", value: 0.1845, meta: "Fast weights saturate" },
              { name: "Online Adam BP (Imagenette)", value: 0.1811, meta: "D1 = 0.0% erased" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "step", label: "Next Wake/Sleep", icon: <AetherIcon name="step" /> },
      { id: "run", label: "Run 6 days", icon: <AetherIcon name="play" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "step") { setState(s => advanceWakeSleep(s)); return ""; }
      if (id === "run") { runAll6Days(); return "Simulated 6-day wake/sleep lifespan."; }
      if (id === "reset") { reset(mode); return ""; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Wake-Sleep-Harden retained Day 1 via nightly ripple hardening and hit 100% on the Day-6 exception with 0 backprop."
        : "Run Wake-Sleep-Harden through Day 6 so Day-1 retention stays ≥ 70% and the Day-6 exception hits 100%.",
    reportTable: {
      caption: "Module Demo 28 & Emergence Demo 16 — Wake-Sleep-Harden & Dual Episodic/Principle",
      source: "Universal Perceptron/Module Demos/demo_28_wake_sleep_learning/wake_sleep_stage14.py",
      headers: ["Benchmark", "Wake-Sleep (0-BP)", "No-Sleep", "Online Adam BP", "Float32 Adam+ER40"],
      rows: [
        ["Imagenette 5-Day (3,925 val)", "71.52% (D1 80.2%)", "18.45%", "18.11% (D1 0%)", "72.50%"],
        ["DailyDialog 2-Day (7,740 test)", "58.75% (#1)", "—", "—", "43.89% (-14.9 pts)"],
        ["EMNIST K–Z 4-Day (12,800 test)", "80.98%", "26.70%", "23.40%", "84.10%"],
        ["Day-6 Rare Exception (1-shot)", "100.0% (80.2% norm)", "—", "—", "—"],
        ["Demo 16 Ecology (65k states)", "+4,989 (#1 · 100% exc)", "86.2% ep-only", "0.0% principle-only", "—"],
      ],
    },
    code: `# Module Demo 28: Wake-Sleep-Harden (0 Backprop, <3.6 ms awake, <0.4 s sleep)
# AWAKE: fast margin-delta + 1-shot hippocampal override
if episodic_sim >= 0.78: return episodic_veto()
w_fast += lr * margin_delta(k_wta(x), y)
# SLEEP: sharp-wave ripple replay -> harden {-1,0,+1} slow weights -> SHY reset
w_slow = quantize_trinary(w_slow + ripple_replay(episodic_bank))
w_fast.zero_(); episodic_bank.prune_absorbed()`,
  });
}

/* ═══════════════════════════════════════════════════════════════════════════
   EPISODE 5: CONCEPT-BELL MIXTURE VAEs & STRANGER REJECTION (ConceptVAE / Omni)
   ═══════════════════════════════════════════════════════════════════════════ */
const BELL_SLIDES: Slide[] = [
  {
    title: "One Gaussian bell per concept / identity",
    body: [
      "Standard cosine classifiers carve the whole space into rays—so a total stranger always gets forced onto the nearest known person (100% false-accept!).",
      "Concept-Bell VAEs give each identity its own bounded bell (μ_k, σ_k) with 0-Softmax score 1 / (1 + d²/σ²).",
    ],
  },
  {
    title: "Zero-drift enrollment & instant forgetting",
    body: [
      "Enrolling a new person appends a new bell without touching existing weights (0.0% drift!). Clicking Forget removes their bell for instant 100% rejection.",
    ],
  },
  {
    title: "Probe the space live!",
    body: [
      "Click inside a coloured bell to recognize Alice/Bob/Clara, or click empty dark space to test Stranger Rejection (98.13% AUROC in JR_Gen1_Omni).",
    ],
  },
];

function BellSpaceCanvas({
  bells,
  probe,
  haze,
  mode,
  onProbe,
}: {
  bells: readonly IdentityBell[];
  probe: { x: number; y: number };
  haze: number;
  mode: "concept-bells" | "naive-cosine";
  onProbe: (x: number, y: number) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current;
    if (!cv) return;
    const ctx = cv.getContext("2d")!;
    const W = 280, H = 220;
    const toX = (x: number) => ((x + 1) / 2) * W;
    const toY = (y: number) => ((1 - y) / 2) * H;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#0b1120";
    ctx.fillRect(0, 0, W, H);

    // Subtle axes
    ctx.strokeStyle = "rgba(148,163,184,0.2)";
    ctx.beginPath();
    ctx.moveTo(W / 2, 0); ctx.lineTo(W / 2, H);
    ctx.moveTo(0, H / 2); ctx.lineTo(W, H / 2);
    ctx.stroke();

    // Draw each identity bell (or cosine ray sector in naive mode)
    const sScale = 1 + haze * 0.55;
    for (const b of bells) {
      const bx = toX(b.x), by = toY(b.y);
      if (mode === "concept-bells") {
        const r = b.sigma * sScale * (W / 2);
        const grad = ctx.createRadialGradient(bx, by, 4, bx, by, r * 1.35);
        grad.addColorStop(0, `${b.color}66`);
        grad.addColorStop(0.7, `${b.color}22`);
        grad.addColorStop(1, "transparent");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(bx, by, r * 1.35, 0, Math.PI * 2);
        ctx.fill();
        ctx.strokeStyle = b.color;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.arc(bx, by, r, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      } else {
        ctx.strokeStyle = `${b.color}66`;
        ctx.beginPath();
        ctx.moveTo(W / 2, H / 2);
        ctx.lineTo(W / 2 + (bx - W / 2) * 3, H / 2 + (by - H / 2) * 3);
        ctx.stroke();
      }
      ctx.fillStyle = b.color;
      ctx.beginPath();
      ctx.arc(bx, by, 5, 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#f1f5f9";
      ctx.font = "600 11px system-ui";
      ctx.textAlign = "center";
      ctx.fillText(b.name, bx, by - 10);
    }

    // Draw probe reticle
    const px = toX(probe.x), py = toY(probe.y);
    ctx.strokeStyle = "#f8fafc";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(px, py, 7, 0, Math.PI * 2);
    ctx.stroke();
  }, [bells, probe, haze, mode]);

  return (
    <canvas
      ref={ref}
      width={280}
      height={220}
      style={{ width: "100%", maxWidth: 320, height: "auto", cursor: "crosshair" }}
      onClick={e => {
        const r = e.currentTarget.getBoundingClientRect();
        const x = ((e.clientX - r.left) / r.width) * 2 - 1;
        const y = 1 - ((e.clientY - r.top) / r.height) * 2;
        onProbe(Math.max(-0.95, Math.min(0.95, x)), Math.max(-0.95, Math.min(0.95, y)));
      }}
    />
  );
}

const EXTRA_PEOPLE = [
  { id: "devon", name: "Devon", x: 0.52, y: -0.46, sigma: 0.26, color: "#a855f7" },
  { id: "elena", name: "Elena", x: 0.0, y: 0.62, sigma: 0.24, color: "#ec4899" },
];

export function useConceptBellsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [bells, setBells] = useState<IdentityBell[]>(INITIAL_BELLS);
  const [probe, setProbe] = useState({ x: 0.06, y: -0.05 }); // center stranger gap
  const [haze, setHaze] = useState(0.0);
  const [mode, setMode] = useState<"concept-bells" | "naive-cosine">("concept-bells");
  const [enrolledCount, setEnrolledCount] = useState(0);
  const [forgotOnce, setForgotOnce] = useState(false);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const res = useMemo(() => probeIdentityBells(bells, probe.x, probe.y, haze, mode), [bells, probe, haze, mode]);
  const nextEnroll = EXTRA_PEOPLE.find(p => !bells.some(b => b.id === p.id));

  const enrollNext = () => {
    if (!nextEnroll) return;
    setBells(prev => [...prev, nextEnroll]);
    setEnrolledCount(c => c + 1);
  };
  const forgetLast = () => {
    if (bells.length <= 1) return;
    setBells(prev => prev.slice(0, -1));
    setForgotOnce(true);
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: mode === "concept-bells" ? "Concept-Bell VAE (0-Softmax)" : "Naive Global Cosine",
    tick: bells.length * 10 + Math.round(res.confidence * 100),
    layers: [
      { id: "cb-in", name: "Face+Voice", kind: "input", totalNeurons: 4, activations: [probe.x, probe.y, 1 - haze, haze], labels: ["Face z₁", "Voice z₂", "Clarity", "Haze"] },
      { id: "cb-bells", name: "Identity Bells", kind: "column", totalNeurons: bells.length, activations: bells.map(b => res.memberships.find(m => m.id === b.id)?.score ?? 0), labels: bells.map(b => b.name), weightFormat: "μ_k, σ_k" },
      { id: "cb-out", name: "Identity Gate", kind: "output", totalNeurons: 2, activations: [res.isStranger ? 0 : res.confidence, res.isStranger ? -1 : 0], labels: [res.isStranger ? "Known" : res.bestName, "Stranger (0)"] },
    ],
  }), [bells, probe, haze, mode, res]);

  const passed = mode === "concept-bells" && res.isStranger && enrolledCount > 0 && forgotOnce;

  return buildDiscoveryLesson({
    seriesTabLabel: "Concept Bells",
    slides: BELL_SLIDES,
    slide,
    setSlide,
    challengeTitle: "Zero-Drift Enroll, Instant Forget & Stranger Gate",
    challengeGoal: "Enroll a new person (0% drift), forget one identity cleanly, and click an empty gap in Concept-Bell mode to confirm Stranger Rejection.",
    challengeProgress: (enrolledCount > 0 ? 0.34 : 0) + (forgotOnce ? 0.33 : 0) + (mode === "concept-bells" && res.isStranger ? 0.33 : 0),
    challengeStatus: `${res.isStranger ? "Stranger rejected" : res.bestName} · Enrolled ${enrolledCount}`,
    passed,
    kpis: [
      { label: "Decision", value: res.bestName, tone: res.isStranger ? "accent" : "ok" },
      { label: "Score", value: `${Math.round(res.confidence * 100)}%` },
      { label: "Bells", value: `${bells.length}` },
      { label: "Old-Bell Drift", value: "0.0%", tone: "ok" },
    ],
    leftPaneTitle: "Multimodal Identity Bell Space (Click to Probe)",
    leftPaneHint: "Dashed circles = bounded σ_k identity bells",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="demo-canvas-box" style={{ minHeight: 224 }}>
          <BellSpaceCanvas bells={bells} probe={probe} haze={haze} mode={mode} onProbe={(x, y) => setProbe({ x, y })} />
        </div>
        <PerClassBarsChart
          meanLabel="Bell Membership Scores (threshold 46%)"
          items={res.memberships.map(m => ({ label: m.name, value: m.score, color: m.color }))}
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
        <FieldRow label="Probe coords"><span>({probe.x.toFixed(2)}, {probe.y.toFixed(2)})</span></FieldRow>
        <FieldRow label="Prediction"><span>{res.bestName}</span></FieldRow>
        <FieldRow label="Top score"><span>{(res.confidence * 100).toFixed(1)}%</span></FieldRow>
        <FieldRow label="Existing bell drift"><span>0.00% (append-only)</span></FieldRow>
        <p className="rp-desc">Switch to Naive Cosine on the center gap to see how global cosine falsely accepts strangers at high confidence!</p>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Decision Geometry</span>
          <div className="rp-grid-2">
            <Button primary={mode === "concept-bells"} onClick={() => setMode("concept-bells")}>Concept Bells</Button>
            <Button primary={mode === "naive-cosine"} onClick={() => setMode("naive-cosine")}>Naive Cosine</Button>
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Append-Only Lifecycle</span>
          <div className="rp-grid-2">
            <Button primary disabled={!nextEnroll} onClick={enrollNext}>Enroll {nextEnroll?.name ?? "Full"}</Button>
            <Button disabled={bells.length <= 1} onClick={forgetLast}>Forget Last</Button>
          </div>
          <Button onClick={() => { setBells(INITIAL_BELLS); setProbe({ x: 0.06, y: -0.05 }); }}>Reset Space</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Quick Probes &amp; Haze</span>
          <div className="rp-grid-2">
            <Button onClick={() => setProbe({ x: -0.5, y: 0.44 })}>Test Alice</Button>
            <Button onClick={() => setProbe({ x: 0.06, y: -0.05 })}>Test Stranger</Button>
          </div>
          <FieldRow label={`Heavy Haze σ: ${haze.toFixed(2)}`}><Slider ariaLabel="Haze" value={haze} onChange={setHaze} min={0} max={1.0} step={0.05} /></FieldRow>
        </div>
      </>
    ),
    windows: [
      {
        id: "bell-bench",
        title: "ConceptVAE & Omni Identity Benchmarks",
        icon: <AetherIcon name="compare" />,
        width: 370,
        content: (
          <ModelComparisonChart
            metricLabel="Published Accuracy / AUROC"
            rows={[
              { name: "Omni Stranger AUROC", value: 0.9813, meta: "vs Naive Cosine 0% reject", highlight: true },
              { name: "Face+Voice Joint ID", value: 0.9583, meta: "Face 81.3% · Voice 89.6%" },
              { name: "Demo 23 Causal Bits (Normal)", value: 0.9662, meta: "Heavy Haze 83.4% vs 42.6%" },
              { name: "Demo 17 93k Word Dictionary", value: 0.983, meta: "100% spelling recall" },
            ]}
          />
        ),
      },
    ],
    onTool: id => {
      if (id === "reset") { setBells(INITIAL_BELLS); setProbe({ x: 0.06, y: -0.05 }); return "Reset identity bells."; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Zero-drift enrollment, instant forgetting, and bounded-bell stranger rejection all verified."
        : "Enroll a new person, click Forget Last, and probe the empty gap in Concept Bells mode.",
    reportTable: {
      caption: "ConceptVAE, Demo 17, Demo 23 & JR_Gen1_Omni — Concept-Bell Mixture Results",
      source: "demos/demo_1_handwritten_digits/concept_vae.py, JR_Gen1_Omni/omni_brain.py",
      headers: ["Benchmark", "Measured Result", "Baseline Comparison"],
      rows: [
        ["JR_Gen1_Omni Face+Voice Identity", "95.83% joint ID · 98.13% Stranger AUROC", "Naive global cosine: 100% stranger false-accept"],
        ["Append-Only Enrollment / Forget", "0.0% old-bell drift · 100% instant forget", "Standard classifier requires full retrain"],
        ["Demo 23 Heavy-Haze Causal Recovery", "96.6% Normal / 83.4% Heavy Haze", "Raw receptors: 42.6% · DetermAE: -20.3 pts on Oasis"],
        ["Demo 17 All-Trinary Dictionary", "93,566 EN+ES words: 97.6–98.3% held-out fonts", "100% exact letter & word spelling recall"],
      ],
    },
    code: `# 0-Softmax Concept-Bell Identity Membership (JR_Gen1_Omni & Demo 26)
score_k = 1.0 / (1.0 + sum((z - mu_k)**2) / (sigma_k**2))
if max(score_k) < 0.46:
    return "STRANGER (0)"   # native bounded unknown, 0.0% drift on enroll()`,
  });
}
