import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ConfusionMatrixChart, MultiCurveChart } from "../kit/AnalyticsCharts";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { DecisionPlane } from "../train/DecisionPlane";
import { TrainingSparkline } from "../train/TrainingSparkline";
import { TrainableMLP, generateDataset2D, type Point2D } from "../train/trainerEngine";
import "../demos/demos.css";

const SLIDES: Slide[] = [
  {
    title: "Measure how wrong the line is",
    body: [
      "In Lesson 1 you moved the dividing line by hand. To let the computer move it, we turn mistakes into a single number called loss.",
      "Binary cross-entropy loss is tiny when every blue point is confident blue and every red point is confident red, and grows sharply for confident mistakes.",
    ],
  },
  {
    title: "The gradient points downhill",
    body: [
      "Calculus gives the exact slope of the loss for each parameter: ∂L/∂w₁, ∂L/∂w₂, and ∂L/∂b.",
      <>Stepping opposite the gradient nudges the line toward lower loss. Watch the <b style={{ color: "var(--aether-color-ok)" }}>green arrow</b> on the plot—it shows which way training is pulling the line right now.</>,
    ],
  },
  {
    title: "Learning rate sets the step size",
    body: [
      <span className="lab-formula">w ← w − η · ∂L/∂w</span>,
      "A tiny learning rate (η) crawls slowly. A huge learning rate overshoots and makes the line wobble. Adjust η in Properties while training runs.",
    ],
  },
  {
    title: "Your turn: train the neuron",
    body: [
      "Press Train (or Step 1 epoch) and watch gradient descent rotate and slide the line until every point sits on its own side.",
      "In the Challenge, reach 100% accuracy in 60 epochs or fewer by tuning the learning rate.",
    ],
  },
];

function makeInitialNeuron(): TrainableMLP {
  const net = new TrainableMLP([2, 1], 1);
  // Deliberately misaligned starting line so gradient descent visibly rotates and slides it
  net.W[0][0] = 0.25;
  net.W[0][1] = -0.9;
  net.b[0][0] = 0.35;
  net.syncEffectiveWeights("float32");
  return net;
}

/** Neural Networks, episode 3 — let gradient descent move the dividing line automatically. */
export function useTrainLineLesson(): LessonView {
  const netRef = useRef<TrainableMLP>(null!);
  netRef.current ??= makeInitialNeuron();

  const [points, setPoints] = useState<Point2D[]>(() => generateDataset2D("linear", 36, 7, 0.02));
  const [lr, setLr] = useState(0.35);
  const [speed, setSpeed] = useState(12);
  const [playing, setPlaying] = useState(false);
  const [shade, setShade] = useState(true);
  const [showGrad, setShowGrad] = useState(true);
  const [paintLabel, setPaintLabel] = useState<0 | 1 | null>(null);
  const [slide, setSlide] = useState(0);
  const [epoch, setEpoch] = useState(0);

  const live = useRef({ points, lr });
  live.current = { points, lr };

  const stepOne = () => {
    const { points: pts, lr: rate } = live.current;
    const xs = pts.map(p => [p.x, p.y]);
    const ys = pts.map(p => p.label);
    netRef.current.trainEpoch(xs, ys, { lr: rate, rule: "sgd", regime: "float32", activation: "sigmoid", l2: 0 });
    setEpoch(netRef.current.epoch);
  };

  useTicker(playing, speed, stepOne, () => {});

  const reset = () => {
    setPlaying(false);
    netRef.current = makeInitialNeuron();
    setEpoch(0);
  };

  const net = netRef.current;
  const evalRes = useMemo(
    () => net.evaluate(points.map(p => [p.x, p.y]), points.map(p => p.label), "sigmoid", "float32"),
    [net, points, epoch],
  );
  const correct = Math.round(evalRes.accuracy * points.length);
  const passed = evalRes.accuracy === 1 && epoch > 0 && epoch <= 60;
  const w1 = net.W[0][0], w2 = net.W[0][1], b = net.b[0][0];
  const gw1 = net.lastdW[0][0], gw2 = net.lastdW[0][1], gb = net.lastdb[0][0];

  return {
    passed,
    tabs: [
      {
        id: "train",
        label: "Training",
        groups: [
          {
            id: "run",
            label: "Gradient Descent",
            tools: [
              { id: "play", label: playing ? "Pause training" : "Train", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
              { id: "step", label: "Step 1 epoch", icon: <AetherIcon name="step" /> },
              { id: "reset", label: "Reset weights", icon: <AetherIcon name="refresh" /> },
            ],
          },
        ],
      },
      {
        id: "view",
        label: "View",
        groups: [
          {
            id: "plot",
            label: "Overlay",
            tools: [
              { id: "grad", label: "Gradient arrow", icon: <AetherIcon name="target" />, active: showGrad },
              { id: "shade", label: "Firing regions", icon: <AetherIcon name="palette" />, active: shade },
            ],
          },
        ],
      },
    ],
    windows: [
      {
        id: "curves",
        title: "Loss & Accuracy Curves",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        open: false,
        content: (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.2, ...net.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: net.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Accuracy", values: net.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ),
      },
      {
        id: "confusion",
        title: "2×2 Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 320,
        open: false,
        content: <ConfusionMatrixChart labels={["Red (0)", "Blue (1)"]} matrix={evalRes.confusionMatrix} />,
      },
    ],
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); stepOne(); return ""; }
      if (id === "reset") { reset(); return "Weights reset to initial line."; }
      if (id === "grad") { setShowGrad(v => !v); return ""; }
      if (id === "shade") { setShade(v => !v); return ""; }
      if (id === "check") {
        if (passed) return `Passed: converged to 100% accuracy in ${epoch} epochs (loss ${evalRes.loss.toFixed(3)}).`;
        if (epoch === 0) return "Press Train to let gradient descent move the line.";
        if (evalRes.accuracy === 1 && epoch > 60) return `Reached 100%, but took ${epoch} epochs. Reset, raise the learning rate slightly in Properties, and converge in ≤ 60 epochs.`;
        return `${correct} of ${points.length} correct after ${epoch} epochs (loss ${evalRes.loss.toFixed(3)}). Keep training or tune learning rate η.`;
      }
    },
    center: (workspace, notice, go) => (
      <div className="demo-stage">
        {workspace === "learn" && (
          <Slides layout="bar" slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />
        )}
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={passed} aria-label="Training challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>Challenge · Let training move the line</strong>
                <span className="lab-step">{passed ? `Passed in ${epoch} epochs` : "100% in ≤ 60 epochs"}</span>
              </div>
              <p>{passed ? "Gradient descent separated every point within the epoch budget." : "Use the right sidebar to press Train and tune learning rate η to reach 100% accuracy in 60 epochs or fewer."}</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={evalRes.accuracy} aria-label="Accuracy" />
              <span>{correct}/{points.length} · ep {epoch}/60</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Epoch <b>{epoch}</b></span>
          <span className="demo-chip" data-tone={evalRes.loss < 0.25 ? "ok" : "err"}>BCE Loss <b>{evalRes.loss.toFixed(3)}</b></span>
          <span className="demo-chip" data-tone={evalRes.accuracy === 1 ? "ok" : undefined}>Accuracy <b>{Math.round(evalRes.accuracy * 100)}%</b></span>
          <span className="demo-chip">Learning rate η <b>{lr.toFixed(2)}</b></span>
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-pane" style={{ flex: 1 }}>
          <div className="demo-pane-head">
            <strong>Live Gradient Descent Plot</strong>
            <span>{paintLabel === null ? "Green arrow = −∇L direction" : `Click plot to add ${paintLabel ? "Blue (1)" : "Red (0)"} point`}</span>
          </div>
          <div className="demo-canvas-box">
            <DecisionPlane
              net={net}
              points={points}
              activation="sigmoid"
              regime="float32"
              epoch={epoch}
              shade={shade}
              showGradient={showGrad}
              paintLabel={paintLabel}
              onAddPoint={pt => setPoints(prev => [...prev, pt])}
            />
          </div>
        </div>
      </div>
    ),
    inspector: (
      <div className="rp-panel">
        <div className="rp-tab-head">Neuron &amp; Gradient Inspector</div>
        <FieldRow label="Epoch"><span>{epoch}</span></FieldRow>
        <FieldRow label="BCE Loss"><span>{evalRes.loss.toFixed(4)}</span></FieldRow>
        <FieldRow label="Accuracy"><span>{correct} / {points.length} ({Math.round(evalRes.accuracy * 100)}%)</span></FieldRow>
        <FieldRow label="Weight w₁"><span>{w1.toFixed(3)} (∂L/∂w₁ = {gw1.toFixed(3)})</span></FieldRow>
        <FieldRow label="Weight w₂"><span>{w2.toFixed(3)} (∂L/∂w₂ = {gw2.toFixed(3)})</span></FieldRow>
        <FieldRow label="Bias b"><span>{b.toFixed(3)} (∂L/∂b = {gb.toFixed(3)})</span></FieldRow>
        <p className="rp-desc">Each epoch averages the gradient across all {points.length} points and moves w ← w − η·∇L.</p>
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Training &amp; Data Controls</div>
        <div className="rp-sec">
          <span className="rp-sec-title">Gradient Descent Loop</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Train"}</Button>
            <Button onClick={() => { setPlaying(false); stepOne(); }}>Step 1</Button>
            <Button onClick={reset}>Reset</Button>
          </div>
          <TrainingSparkline history={net.history} />
          <FieldRow label={`Learning rate η: ${lr.toFixed(2)}`}><Slider ariaLabel="Learning rate" value={lr} onChange={setLr} min={0.02} max={2.5} step={0.02} /></FieldRow>
          <FieldRow label={`Speed: ${speed} ep/s`}><Slider ariaLabel="Training speed" value={speed} onChange={v => setSpeed(Math.round(v))} min={1} max={40} step={1} /></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Paint Custom Points</span>
          <div className="rp-grid-3">
            <Button primary={paintLabel === null} onClick={() => setPaintLabel(null)}>Inspect</Button>
            <Button primary={paintLabel === 1} onClick={() => setPaintLabel(1)}>+ Blue</Button>
            <Button primary={paintLabel === 0} onClick={() => setPaintLabel(0)}>+ Red</Button>
          </div>
          <Button onClick={() => { setPoints(generateDataset2D("linear", 36, Math.floor(Math.random() * 999), 0.02)); reset(); }}>New random points</Button>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Plot Display</div>
        <FieldRow label="Regions"><Checkbox label="Shade firing probability" checked={shade} onChange={e => setShade(e.target.checked)} /></FieldRow>
        <FieldRow label="Gradient"><Checkbox label="Show −∇L pull arrow" checked={showGrad} onChange={e => setShowGrad(e.target.checked)} /></FieldRow>
      </div>
    ),
    effects: ({ toggleWindow, isWindowOpen }) => (
      <div className="rp-panel">
        <div className="rp-tab-head">Analytics &amp; Floating Windows</div>
        <div className="rp-sec">
          <FieldRow label="Epoch"><span>{epoch}</span></FieldRow>
          <FieldRow label="Loss"><span>{evalRes.loss.toFixed(4)}</span></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {[
              { id: "curves", label: "Loss & Accuracy Curves", icon: "waveform" as const },
              { id: "confusion", label: "2×2 Confusion Matrix", icon: "grid-2" as const },
            ].map(w => (
              <button key={w.id} type="button" className="demo-win-btn" data-open={isWindowOpen(w.id)} onClick={() => toggleWindow(w.id)}>
                <span><AetherIcon name={w.icon} /> {w.label}</span>
                <small>{isWindowOpen(w.id) ? "Open" : "Show"}</small>
              </button>
            ))}
          </div>
        </div>
      </div>
    ),
    code: `# Lesson 3: Gradient descent on one neuron (SGD)
w1, w2, b = ${w1.toFixed(3)}, ${w2.toFixed(3)}, ${b.toFixed(3)}
lr = ${lr.toFixed(2)}

for epoch in range(60):
    p = sigmoid(w1 * x + w2 * y + b)
    loss = -mean(label * log(p) + (1 - label) * log(1 - p))
    # Exact analytical gradients:
    dw1 = mean((p - label) * x)   # now ${gw1.toFixed(3)}
    dw2 = mean((p - label) * y)   # now ${gw2.toFixed(3)}
    db  = mean(p - label)         # now ${gb.toFixed(3)}
    w1 -= lr * dw1; w2 -= lr * dw2; b -= lr * db`,
  };
}
