import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { MultiCurveChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";

const ITEMS = [
  { id: "black", name: "Black", css: "#94a3b8", baseWorth: +3 },
  { id: "red", name: "Red", css: "#ef4444", baseWorth: +2 },
  { id: "white", name: "White", css: "#f8fafc", baseWorth: +1 },
  { id: "green", name: "Green", css: "#22c55e", baseWorth: -1 },
  { id: "blue", name: "Blue", css: "#3b82f6", baseWorth: -2 },
  { id: "yellow", name: "Yellow", css: "#eab308", baseWorth: -3 },
] as const;

type LearnerState = {
  trial: number;
  V: number[];
  worths: number[];
  taken: number[];
  lastIdx: number;
  lastSurprise: number;
  lastTake: boolean;
  lastRight: boolean;
  recentRight: number[];
  history: { trial: number; acc: number; surprise: number }[];
};

function createLearnerState(): LearnerState {
  return {
    trial: 0,
    V: [0, 0, 0, 0, 0, 0],
    worths: ITEMS.map(i => i.baseWorth),
    taken: [0, 0, 0, 0, 0, 0],
    lastIdx: 0,
    lastSurprise: 0,
    lastTake: false,
    lastRight: true,
    recentRight: [],
    history: [{ trial: 0, acc: 0.5, surprise: 0 }],
  };
}

function stepLearner(st: LearnerState, goal: 1 | -1, learning: boolean, rate: number, curiosity: boolean): LearnerState {
  const trial = st.trial + 1;
  // Deterministic LCG
  const h = Math.imul(trial * 1664525 + 1013904223, 2654435761) >>> 0;
  const idx = h % 6;
  const u = ((h >>> 8) % 1000) / 1000;
  const noise = curiosity && u < 0.1 ? (u < 0.05 ? 100 : -100) : (u - 0.5) * 0.002;

  const now = st.V[idx];
  const take = goal * now + noise > 0;
  const outcome = take ? st.worths[idx] : 0;
  const surprise = take ? outcome - now : 0;

  const V = st.V.slice();
  const taken = st.taken.slice();
  if (take) {
    taken[idx]++;
    if (learning) V[idx] = Number((V[idx] + rate * surprise).toFixed(4));
  }

  const shouldTake = goal * st.worths[idx] > 0;
  const isRight = take === shouldTake;
  const recentRight = [...st.recentRight.slice(-19), isRight ? 1 : 0];
  const acc = recentRight.reduce((a, b) => a + b, 0) / recentRight.length;

  return {
    trial,
    V,
    worths: st.worths,
    taken,
    lastIdx: idx,
    lastSurprise: surprise,
    lastTake: take,
    lastRight: isRight,
    recentRight,
    history: [...st.history.slice(-149), { trial, acc, surprise: Math.abs(surprise) }],
  };
}

/** Perceptron, episode 10 — Surprise-driven self-learner rebuilt as wired neurons (labs/perceptron/ep10_learning_loop). */
export function useLearningLoopLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [goal, setGoal] = useState<1 | -1>(1);
  const [learning, setLearning] = useState(true);
  const [curiosity, setCuriosity] = useState(true);
  const [rate, setRate] = useState(0.5);
  const [playing, setPlaying] = useState(false);
  const [st, setSt] = useState(createLearnerState);
  const [flippedGoalTested, setFlippedGoalTested] = useState(false);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const live = useRef({ goal, learning, rate, curiosity });
  live.current = { goal, learning, rate, curiosity };

  const stepOne = () => setSt(s => stepLearner(s, live.current.goal, live.current.learning, live.current.rate, live.current.curiosity));
  const runBatch = (n: number) => {
    setPlaying(false);
    setSt(prev => {
      let cur = prev;
      for (let i = 0; i < n; i++) cur = stepLearner(cur, goal, learning, rate, curiosity);
      return cur;
    });
  };
  useTicker(playing, 20, stepOne, () => {});

  const flipGoal = () => {
    setGoal(g => (g === 1 ? -1 : 1));
    if (st.trial >= 30) setFlippedGoalTested(true);
  };
  const flipWorldWorths = () => {
    setSt(prev => ({ ...prev, worths: prev.worths.map(w => -w) }));
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `Wired Surprise Learner (Goal ${goal > 0 ? "+1 Max" : "−1 Min"})`,
    tick: st.trial,
    layers: [
      { id: "ll-in", name: "6 Things", kind: "input", totalNeurons: 6, activations: ITEMS.map((_, i) => (i === st.lastIdx ? 1 : 0)), labels: ITEMS.map(i => i.name) },
      { id: "ll-val", name: "Synapse Table V", kind: "memory", totalNeurons: 6, activations: st.V.map(v => Math.max(-1, Math.min(1, v / 3))), labels: st.V.map(v => v.toFixed(1)), weightFormat: "1 synapse rule" },
      { id: "ll-sur", name: "Better / Worse", kind: "gate", totalNeurons: 2, activations: [Math.max(0, st.lastSurprise / 3), Math.min(0, st.lastSurprise / 3)], labels: ["Better (+)", "Worse (−)"] },
      { id: "ll-act", name: "Goal × V Choice", kind: "output", totalNeurons: 2, activations: [st.lastTake ? 1 : -0.2, goal], labels: [st.lastTake ? "TAKE" : "LEAVE", goal > 0 ? "Goal +1" : "Goal −1"] },
    ],
  }), [st, goal]);

  const rollAcc = st.recentRight.length > 0 ? st.recentRight.reduce((a, b) => a + b, 0) / st.recentRight.length : 0.5;
  const allSignsRight = st.V.every((v, i) => v !== 0 && Math.sign(v) === Math.sign(st.worths[i]));
  const passed = st.trial >= 40 && allSignsRight && flippedGoalTested && rollAcc >= 0.8;

  return buildDiscoveryLesson({
    seriesTabLabel: "Self-Learner",
    slides: [
      {
        title: "A 20-line surprise learner rebuilt as wired −1/+1 neurons",
        body: [
          "Knowledge is one synapse per thing (V). Prediction reads it, Surprise = outcome − V, and learning moves V += rate · surprise. Wired from real neurons, it matches the program on 41,200 of 41,200 choices!",
        ],
      },
      {
        title: "Goal is NOT stored — flip Maximize ↔ Minimize with zero relearning!",
        body: [
          "Press Run to learn all 6 coloured worths, then click 'Flip Goal (+1 ↔ −1)' in the right sidebar. Choice uses goal · V > 0, so it switches to minimizing on Trial 1 without touching a single learned weight!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Learn All 6 Worths & Flip Goal Without Relearning",
    challengeGoal: "Train until all 6 learned table signs match true worths, then click 'Flip Goal (+1 ↔ −1)' and confirm rolling accuracy stays ≥ 80% immediately.",
    challengeProgress: (allSignsRight ? 0.5 : Math.min(0.4, st.trial / 60)) + (flippedGoalTested && rollAcc >= 0.8 ? 0.5 : 0),
    challengeStatus: `Trial ${st.trial} · Acc ${(rollAcc * 100).toFixed(0)}% · Goal ${goal > 0 ? "+1" : "−1"}`,
    passed,
    kpis: [
      { label: "Trial", value: `${st.trial}` },
      { label: "Goal", value: goal > 0 ? "+1 MAX" : "−1 MIN", tone: "accent" },
      { label: "Rolling Acc", value: `${(rollAcc * 100).toFixed(0)}%`, tone: rollAcc >= 0.85 ? "ok" : "err" },
      { label: "Last Surprise", value: `${st.lastSurprise >= 0 ? "+" : ""}${st.lastSurprise.toFixed(2)}` },
      { label: "Signs Learned", value: `${st.V.filter((v, i) => v !== 0 && Math.sign(v) === Math.sign(st.worths[i])).length}/6`, tone: allSignsRight ? "ok" : undefined },
    ],
    leftPaneTitle: "Learned Synapse Table V vs. True Worths",
    leftPaneHint: "Knowledge V stays unchanged when you flip Goal (+1 ↔ −1)!",
    leftPaneContent: (
      <div className="sim-stack">
        <div className="sim-grid">
          {ITEMS.map((item, i) => {
            const matched = st.V[i] !== 0 && Math.sign(st.V[i]) === Math.sign(st.worths[i]);
            return (
              <div key={item.id} className="sim-card" data-tone={i === st.lastIdx ? "accent" : matched ? "ok" : undefined} style={{ cursor: "default" }}>
                <strong><i className="demo-swatch" style={{ background: item.css, marginRight: 5 }} />{item.name}</strong>
                <small>True: {st.worths[i] > 0 ? `+${st.worths[i]}` : st.worths[i]} · V: {st.V[i] >= 0 ? "+" : ""}{st.V[i].toFixed(2)}</small>
                <small>Taken {st.taken[i]}× {i === st.lastIdx ? `· ${st.lastTake ? "TOOK" : "LEFT"}` : ""}</small>
              </div>
            );
          })}
        </div>
        <MultiCurveChart
          xLabel="Trial"
          yRange={[0, 1.05]}
          series={[
            { label: "Rolling Right %", values: st.history.map(h => h.acc), color: "var(--aether-color-ok)" },
            { label: "|Surprise| / 3", values: st.history.map(h => Math.min(1, h.surprise / 3)), color: "var(--aether-color-error)", dashed: true },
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
        <FieldRow label="Goal"><span>{goal > 0 ? "+1 Maximize" : "−1 Minimize"}</span></FieldRow>
        <FieldRow label="Learning"><span>{learning ? "Active (rate " + rate.toFixed(2) + ")" : "Frozen"}</span></FieldRow>
        <FieldRow label="Curiosity"><span>{curiosity ? "10% exploration" : "Off (misses flipped good)"}</span></FieldRow>
        <FieldRow label="Worm Ep10 lifespans"><span>1,137 moves vs 175 (no learn)</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Run Self-Learner</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Run"}</Button>
            <Button onClick={stepOne}>Step</Button>
            <Button onClick={() => { setPlaying(false); setSt(createLearnerState()); setFlippedGoalTested(false); }}>Reset</Button>
          </div>
          <Button onClick={() => runBatch(40)}>Run +40 trials</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Experiments (T3 World Flip &amp; T4 Goal Flip)</span>
          <div className="rp-grid-2">
            <Button primary onClick={flipGoal}>Flip Goal ({goal > 0 ? "→ −1" : "→ +1"})</Button>
            <Button onClick={flipWorldWorths}>Flip World Worths</Button>
          </div>
          <Checkbox label="Plasticity learning ON" checked={learning} onChange={e => setLearning(e.target.checked)} />
          <Checkbox label="10% curiosity sampling" checked={curiosity} onChange={e => setCuriosity(e.target.checked)} />
          <FieldRow label={`Learning rate: ${rate.toFixed(2)}`}><Slider ariaLabel="Rate" value={rate} onChange={setRate} min={0.1} max={0.9} step={0.1} /></FieldRow>
        </div>
      </>
    ),
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Run", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "step", label: "Step 1 trial", icon: <AetherIcon name="step" /> },
      { id: "flip-goal", label: "Flip goal", icon: <AetherIcon name="compare" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { stepOne(); return ""; }
      if (id === "flip-goal") { flipGoal(); return "Flipped goal sign with zero weight changes!"; }
      if (id === "reset") { setPlaying(false); setSt(createLearnerState()); return ""; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Learned all 6 worths online and inverted behavior immediately on Goal Flip without touching V."
        : "Run until all 6 signs are learned, then click Flip Goal and confirm accuracy stays ≥ 80%.",
    reportTable: {
      caption: "Perceptron Episode 10 — Wired Surprise Learner (Equivalence: 41,200 / 41,200 choices)",
      source: "labs/perceptron/ep10_learning_loop/LESSON.md",
      headers: ["Task", "Wired Learner", "Learning Off / Frozen", "Discovery"],
      rows: [
        ["T1 Learn (trials 41–300)", "94.5% right (+0.905 reward)", "50.6% (−0.012)", "100% of entries learned exact sign"],
        ["T2 Retain (400 unseen trials)", "94.0% first 5 back (0 drift)", "51.0%", "Untouched synapses hold exact value"],
        ["T3 World Reversal", "91.6% recovered (surprise 2.1→0.03)", "47.7% (surprise 2.5)", "Lopsided: bad found in 11 trials, good in 69"],
        ["T4 Goal Flip (+1 ↔ −1)", "100% trial 1 · 95.1% trials 11–100", "49.9%", "Zero relearning — goal only flips choice sign"],
        ["Worm World (200 lives)", "1,137.1 moves lived", "174.9 moves (off)", "Same wired learner transfers directly to Snake"],
      ],
    },
    code: `# Perceptron Ep 10 (labs/perceptron/ep10_learning_loop/program.py)
now = V[thing]
surprise = outcome + now - before
if learning: V[k] += RATE * surprise * trace[k]
take = (goal * now + noise) > 0   # Goal flips sign with ZERO relearning!`,
  });
}
