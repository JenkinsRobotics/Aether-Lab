import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ConfusionMatrixChart, FiringDistributionChart, MultiCurveChart } from "../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type NeuronPick } from "../kit/LiveNetworkCanvas";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { DecisionPlane } from "../train/DecisionPlane";
import { getSavedModel, saveTrainedModel } from "../train/savedModels";
import { TrainingSparkline } from "../train/TrainingSparkline";
import {
  TrainableMLP,
  downloadTrainedNetwork,
  generateDataset2D,
  type ActivationKind,
  type Dataset2DKind,
  type LearningRule,
  type Point2D,
  type WeightRegime,
} from "../train/trainerEngine";
import "../demos/demos.css";

const SLIDES: Slide[] = [
  {
    title: "Build & train your own network",
    body: [
      "Now you control every piece of a real neural network: depth (1–3 hidden layers), width, weight precision (Float32 vs. BitNet b1.58 vs. JR-Tri-Band), and the learning algorithm itself.",
    ],
  },
  {
    title: "Backprop vs. Zero-Backprop",
    body: [
      "Compare standard Adam / SGD backpropagation against Local Predictive Coding—where each layer relaxes toward local prediction errors and updates weights purely via Hebbian co-activity.",
    ],
  },
  {
    title: "Save & inspect what you trained",
    body: [
      "Click Export .json to save your trained weights locally, then open that file in Networks → Open a network file… to inspect its full layer graph.",
      "Challenge: train a multi-layer network to ≥ 92% accuracy on the intertwined Spiral dataset!",
    ],
  },
];

const DATASETS: { id: Dataset2DKind; label: string }[] = [
  { id: "spiral", label: "Spiral" },
  { id: "circles", label: "Circles" },
  { id: "xor", label: "XOR" },
  { id: "moons", label: "Moons" },
];

const REGIMES: { id: WeightRegime; label: string }[] = [
  { id: "float32", label: "Float32" },
  { id: "bitnet-b158", label: "BitNet b1.58" },
  { id: "jr-tri-band", label: "Tri-Band" },
];

const RULES: { id: LearningRule; label: string }[] = [
  { id: "adam", label: "Adam BP" },
  { id: "sgd", label: "SGD BP" },
  { id: "predictive-coding", label: "Local PC (0-BP)" },
];

/** Neural Networks, episode 5 — full interactive in-browser network training studio (Float / BitNet / Tri-Band, Backprop / Predictive Coding, Save & Export JSON). */
export function useWatchLearnLesson(presetSavedId?: string | null): LessonView {
  const restored = presetSavedId ? getSavedModel(presetSavedId) : undefined;
  const restoredDs = (restored?.dataset as Dataset2DKind | undefined) ?? "spiral";
  const initialDs: Dataset2DKind = ["spiral", "circles", "xor", "moons"].includes(restoredDs) ? restoredDs : "spiral";
  const initialHidden = restored && restored.data.sizes.length >= 3 && restored.data.sizes[0] === 2 && restored.data.sizes[restored.data.sizes.length - 1] === 1
    ? restored.data.sizes.slice(1, -1)
    : [8, 8];

  const [dataset, setDataset] = useState<Dataset2DKind>(initialDs);
  const [points, setPoints] = useState<Point2D[]>(() => generateDataset2D(initialDs, 96, 17, 0.03));
  const [hiddenLayers, setHiddenLayers] = useState<number[]>(initialHidden);
  const [regime, setRegime] = useState<WeightRegime>(restored?.data.regime ?? "float32");
  const [activation, setActivation] = useState<ActivationKind>(restored?.data.activation ?? "tanh");
  const [rule, setRule] = useState<LearningRule>(restored?.data.rule ?? "adam");
  const [lr, setLr] = useState(0.05);
  const [speed, setSpeed] = useState(28);
  const [playing, setPlaying] = useState(false);
  const [paintLabel, setPaintLabel] = useState<0 | 1 | null>(null);
  const [shade, setShade] = useState(true);
  const [showWires, setShowWires] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [slide, setSlide] = useState(0);
  const [epoch, setEpoch] = useState(restored?.data.epoch ?? 0);
  const [spiralPassed, setSpiralPassed] = useState(false);
  const [saveToast, setSaveToast] = useState("");

  const netRef = useRef<TrainableMLP>(null!);
  if (!netRef.current) {
    if (restored && restored.data.sizes[0] === 2 && restored.data.sizes[restored.data.sizes.length - 1] === 1) {
      netRef.current = TrainableMLP.fromJSON(restored.data);
    } else {
      netRef.current = new TrainableMLP([2, 8, 8, 1], 19);
    }
  }

  const live = useRef({ points, lr, rule, regime, activation, dataset });
  live.current = { points, lr, rule, regime, activation, dataset };

  const rebuild = (nextHidden = hiddenLayers, seed = Math.floor(Math.random() * 999) + 1) => {
    setPlaying(false);
    setHiddenLayers(nextHidden);
    setPicked(null);
    netRef.current = new TrainableMLP([2, ...nextHidden, 1], seed);
    setEpoch(0);
  };

  const switchDataset = (ds: Dataset2DKind) => {
    setDataset(ds);
    setPoints(generateDataset2D(ds, 96, 17, 0.03));
    rebuild(hiddenLayers, 19);
  };

  const stepOne = () => {
    const { points: pts, lr: rate, rule: r, regime: reg, activation: act, dataset: ds } = live.current;
    const m = netRef.current.trainEpoch(
      pts.map(p => [p.x, p.y]),
      pts.map(p => p.label),
      { lr: rate, rule: r, regime: reg, activation: act },
    );
    setEpoch(netRef.current.epoch);
    if (ds === "spiral" && m.accuracy >= 0.92) setSpiralPassed(true);
  };

  useTicker(playing, speed, stepOne, () => {});

  const net = netRef.current;
  const evalRes = useMemo(
    () => net.evaluate(points.map(p => [p.x, p.y]), points.map(p => p.label), activation, regime),
    [net, points, activation, regime, epoch],
  );
  const snapshot = useMemo(
    () => net.toLiveSnapshot(`${regime} · ${net.sizes.join("→")}`, [points[0]?.x ?? 0.3, points[0]?.y ?? -0.3], activation, regime, ["x", "y"], ["out"]),
    [net, points, activation, regime, epoch],
  );

  const exportNet = (download = true) => {
    const data = net.exportJSON(`AetherLab-${dataset}-${regime}`, { lr, rule, regime, activation }, evalRes.accuracy, evalRes.loss);
    saveTrainedModel(data, "2d-studio", dataset);
    setSaveToast(`Saved ${data.name} (ep ${epoch}, ${(evalRes.accuracy * 100).toFixed(0)}%) to Workspace Files.`);
    if (download) downloadTrainedNetwork(data, `aether-${dataset}-${regime}-ep${epoch}.json`);
  };

  const totalParams = net.W.reduce((s, w) => s + w.length, 0) + net.b.reduce((s, b) => s + b.length, 0);
  const highlightHidden = picked?.layer === 1 ? picked.index : null;
  const passed = spiralPassed || (dataset === "spiral" && evalRes.accuracy >= 0.92);

  return {
    passed,
    tabs: [
      {
        id: "train",
        label: "Trainer",
        groups: [
          {
            id: "run",
            label: "Training Loop",
            tools: [
              { id: "play", label: playing ? "Pause training" : "Start training", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
              { id: "step", label: "Step 1 epoch", icon: <AetherIcon name="step" /> },
              { id: "reset", label: "Reset weights", icon: <AetherIcon name="refresh" /> },
              { id: "export", label: "Export trained .json", icon: <AetherIcon name="export" /> },
            ],
          },
        ],
      },
      {
        id: "view",
        label: "View",
        groups: [
          {
            id: "zoom",
            label: "Network Zoom",
            tools: [
              { id: "zoom-in", label: "Zoom in", icon: <AetherIcon name="zoom-in" /> },
              { id: "zoom-out", label: "Zoom out", icon: <AetherIcon name="zoom-out" /> },
              { id: "zoom-fit", label: "Fit view", icon: <AetherIcon name="fit" /> },
            ],
          },
        ],
      },
    ],
    environment: {
      actions: [
        { id: "zoom-in", label: "Zoom in", icon: <AetherIcon name="zoom-in" /> },
        { id: "zoom-out", label: "Zoom out", icon: <AetherIcon name="zoom-out" /> },
        { id: "zoom-fit", label: "Fit network", icon: <AetherIcon name="fit" /> },
      ],
    },
    windows: [
      {
        id: "curves",
        title: "Training Loss & Accuracy",
        icon: <AetherIcon name="waveform" />,
        width: 370,
        open: false,
        content: (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.1, ...net.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: net.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Accuracy", values: net.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
              { label: "Sparsity", values: net.history.map(h => h.sparsity), color: "var(--aether-color-accent)", dashed: true },
            ]}
          />
        ),
      },
      {
        id: "confusion",
        title: "Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 330,
        open: false,
        content: <ConfusionMatrixChart labels={["Red (0)", "Blue (1)"]} matrix={evalRes.confusionMatrix} />,
      },
      {
        id: "firing",
        title: "Layer Firing & Sparsity",
        icon: <AetherIcon name="layers" />,
        width: 350,
        open: false,
        content: (
          <FiringDistributionChart
            layers={snapshot.layers.map(l => ({
              name: l.name,
              pos: l.tritCounts?.pos ?? 0,
              zero: l.tritCounts?.zero ?? 0,
              neg: l.tritCounts?.neg ?? 0,
            }))}
          />
        ),
      },
    ],
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); stepOne(); return ""; }
      if (id === "reset") { rebuild(hiddenLayers); return "Weights re-initialized."; }
      if (id === "export") { exportNet(); return "Exported trained network (.json). Drop it into Networks → Open a network file… to inspect."; }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") {
        return passed
          ? `Passed: trained ${net.sizes.join("→")} (${regime}, ${rule}) to ≥ 92% on the Spiral dataset!`
          : `Currently ${(evalRes.accuracy * 100).toFixed(1)}% on ${dataset}. Pick Spiral, use 2 hidden layers (e.g. 8 → 8) with Adam BP, and train to ≥ 92%.`;
      }
    },
    center: (workspace, notice, go) => (
      <div className="demo-stage">
        {workspace === "learn" && (
          <Slides layout="bar" slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />
        )}
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={passed} aria-label="Spiral challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>Spiral Mastery Challenge</strong>
                <span className="lab-step">{passed ? "Passed" : "Target ≥ 92% on Spiral"}</span>
              </div>
              <p>{passed ? "You trained a multi-layer network to untangle both spirals!" : "Configure depth, width, weights, and optimizer in the right sidebar and train on Spiral to ≥ 92% accuracy."}</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={dataset === "spiral" ? evalRes.accuracy : 0} aria-label="Spiral accuracy" />
              <span>{dataset}: {(evalRes.accuracy * 100).toFixed(1)}% · ep {epoch}</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Net <b>{net.sizes.join("→")}</b></span>
          <span className="demo-chip">Epoch <b>{epoch}</b></span>
          <span className="demo-chip" data-tone={evalRes.loss < 0.2 ? "ok" : undefined}>Loss <b>{evalRes.loss.toFixed(3)}</b></span>
          <span className="demo-chip" data-tone={evalRes.accuracy >= 0.92 ? "ok" : "err"}>Acc <b>{(evalRes.accuracy * 100).toFixed(1)}%</b></span>
          <span className="demo-chip">Params <b>{totalParams}</b></span>
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Decision Boundary ({dataset})</strong>
              <div className="bio-row">
                <Button primary={paintLabel === null} onClick={() => setPaintLabel(null)}>View</Button>
                <Button primary={paintLabel === 1} onClick={() => setPaintLabel(1)}>+ Blue</Button>
                <Button primary={paintLabel === 0} onClick={() => setPaintLabel(0)}>+ Red</Button>
              </div>
            </div>
            <div className="demo-canvas-box">
              <DecisionPlane
                net={net}
                points={points}
                activation={activation}
                regime={regime}
                epoch={epoch}
                shade={shade}
                highlightHidden={highlightHidden}
                paintLabel={paintLabel}
                onAddPoint={pt => setPoints(prev => [...prev, pt])}
              />
            </div>
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Live Network · {regime} ({rule})</strong>
              <span>Scroll to zoom · click neuron</span>
            </div>
            <div className="demo-canvas-box">
              <LiveNetworkCanvas
                snapshot={snapshot}
                selected={picked}
                onSelect={setPicked}
                focusLayer={focusLayer}
                onFocusLayer={setFocusLayer}
                zoom={zoom}
                onZoomChange={setZoom}
                showWires={showWires}
              />
            </div>
          </div>
        </div>
      </div>
    ),
    inspector: (
      <div className="rp-panel">
        <div className="rp-tab-head">Neuron &amp; Gradient Inspector</div>
        {picked && snapshot.layers[picked.layer] ? (
          <>
            <FieldRow label="Neuron"><span>{snapshot.layers[picked.layer].name} · #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Live activation"><span>{(snapshot.layers[picked.layer].activations[picked.index] ?? 0).toFixed(3)}</span></FieldRow>
            {picked.layer > 0 && (
              <>
                <FieldRow label="Bias"><span>{net.b[picked.layer - 1][picked.index].toFixed(3)}</span></FieldRow>
                <FieldRow label="Bias grad ∂L/∂b"><span>{net.lastdb[picked.layer - 1][picked.index].toFixed(4)}</span></FieldRow>
              </>
            )}
            <FieldRow label="Regime"><span>{regime}</span></FieldRow>
          </>
        ) : (
          <>
            <FieldRow label="Architecture"><span>{net.sizes.join(" → ")} ({totalParams} params)</span></FieldRow>
            <FieldRow label="Weight regime"><span>{regime}</span></FieldRow>
            <FieldRow label="Learning rule"><span>{rule}</span></FieldRow>
            <FieldRow label="Epoch / Loss"><span>{epoch} · {evalRes.loss.toFixed(4)}</span></FieldRow>
            <FieldRow label="Accuracy"><span>{(evalRes.accuracy * 100).toFixed(1)}%</span></FieldRow>
            <FieldRow label="Grad norm ‖∇L‖"><span>{(net.history[net.history.length - 1]?.gradNorm ?? 0).toFixed(3)}</span></FieldRow>
            <p className="rp-desc">Click any neuron in the live network canvas to inspect its activation, bias, and live gradient.</p>
          </>
        )}
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Network Trainer Controls</div>

        <div className="rp-sec">
          <span className="rp-sec-title">Training Loop</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Train"}</Button>
            <Button onClick={() => { setPlaying(false); stepOne(); }}>Step</Button>
            <Button onClick={() => rebuild(hiddenLayers)}>Reset</Button>
          </div>
          <div className="rp-grid-2">
            <Button onClick={() => exportNet(false)}>Save to Files</Button>
            <Button onClick={() => exportNet(true)}>Export .json</Button>
          </div>
          <TrainingSparkline history={net.history} />
          {saveToast && <p className="rp-desc">{saveToast}</p>}
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Dataset</span>
          <div className="rp-grid-2">
            {DATASETS.map(d => (
              <Button key={d.id} primary={dataset === d.id} onClick={() => switchDataset(d.id)}>{d.label}</Button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Weights &amp; Learning Rule</span>
          <div className="rp-grid-3">
            {REGIMES.map(r => (
              <Button key={r.id} primary={regime === r.id} onClick={() => setRegime(r.id)}>{r.label}</Button>
            ))}
          </div>
          <div className="rp-grid-3">
            {RULES.map(r => (
              <Button key={r.id} primary={rule === r.id} onClick={() => setRule(r.id)}>{r.label}</Button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Architecture ({net.sizes.join(" → ")})</span>
          <div className="rp-grid-2">
            <Button disabled={hiddenLayers.length >= 3} onClick={() => rebuild([...hiddenLayers, 8])}>+ Layer</Button>
            <Button disabled={hiddenLayers.length <= 1} onClick={() => rebuild(hiddenLayers.slice(0, -1))}>− Layer</Button>
            <Button disabled={hiddenLayers[0] >= 12} onClick={() => rebuild(hiddenLayers.map(n => Math.min(12, n + 2)))}>Wider</Button>
            <Button disabled={hiddenLayers[0] <= 2} onClick={() => rebuild(hiddenLayers.map(n => Math.max(2, n - 2)))}>Narrower</Button>
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Hyperparameters</span>
          <FieldRow label={`Learning rate: ${lr.toFixed(3)}`}><Slider ariaLabel="Learning rate" value={lr} onChange={setLr} min={0.005} max={0.2} step={0.005} /></FieldRow>
          <FieldRow label={`Speed: ${speed} ep/s`}><Slider ariaLabel="Speed" value={speed} onChange={v => setSpeed(Math.round(v))} min={2} max={60} step={2} /></FieldRow>
          <div className="rp-grid-2">
            {(["tanh", "relu", "sigmoid", "trinary"] as ActivationKind[]).map(a => (
              <Button key={a} primary={activation === a} onClick={() => setActivation(a)}>{a}</Button>
            ))}
          </div>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Overlays</div>
        <FieldRow label="Boundary"><Checkbox label="Shade decision field" checked={shade} onChange={e => setShade(e.target.checked)} /></FieldRow>
        <FieldRow label="Network"><Checkbox label="Show active wires & pulses" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
      </div>
    ),
    transform: (
      <div className="rp-panel">
        <div className="rp-tab-head">Topology, Layers &amp; Zoom</div>
        <div className="rp-sec">
          <span className="rp-sec-title">Architecture ({net.sizes.join(" → ")})</span>
          <div className="rp-grid-2">
            <Button disabled={hiddenLayers.length >= 3} onClick={() => rebuild([...hiddenLayers, 8])}>+ Layer</Button>
            <Button disabled={hiddenLayers.length <= 1} onClick={() => rebuild(hiddenLayers.slice(0, -1))}>− Layer</Button>
            <Button disabled={hiddenLayers[0] >= 12} onClick={() => rebuild(hiddenLayers.map(n => Math.min(12, n + 2)))}>Wider</Button>
            <Button disabled={hiddenLayers[0] <= 2} onClick={() => rebuild(hiddenLayers.map(n => Math.max(2, n - 2)))}>Narrower</Button>
          </div>
        </div>
        <FieldRow label={`Zoom: ${Math.round(zoom * 100)}%`}><Slider ariaLabel="Zoom" value={zoom} onChange={setZoom} min={0.45} max={3.5} step={0.05} /></FieldRow>
        <div className="rp-grid-3">
          <Button onClick={() => setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100))}>−</Button>
          <Button onClick={() => { setZoom(1); setFocusLayer(null); }}>Fit</Button>
          <Button onClick={() => setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100))}>+</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Layers — click to focus</span>
          <div className="demo-layer-list">
            {snapshot.layers.map((l, idx) => (
              <button key={l.id} type="button" className="demo-layer-btn" data-on={focusLayer === idx} onClick={() => setFocusLayer(focusLayer === idx ? null : idx)}>
                <strong>{l.name}</strong>
                <span>{l.totalNeurons} · {l.kind}</span>
              </button>
            ))}
          </div>
        </div>
      </div>
    ),
    effects: ({ toggleWindow, isWindowOpen }) => (
      <div className="rp-panel">
        <div className="rp-tab-head">Analytics &amp; Floating Windows</div>
        <div className="rp-sec">
          <FieldRow label="Accuracy"><span>{(evalRes.accuracy * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="Loss"><span>{evalRes.loss.toFixed(4)}</span></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {[
              { id: "curves", label: "Training Loss & Accuracy", icon: "waveform" as const },
              { id: "confusion", label: "Confusion Matrix", icon: "grid-2" as const },
              { id: "firing", label: "Layer Firing & Sparsity", icon: "layers" as const },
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
    code: `# Lesson 5: Custom Neural Network Trainer (${regime} / ${rule})
sizes = [${net.sizes.join(", ")}]   # ${totalParams} parameters
for epoch in range(${Math.max(1, epoch)}):
    out = forward(X, weights="${regime}", act="${activation}")
    loss = binary_cross_entropy(out, y)   # now ${evalRes.loss.toFixed(4)}, acc ${(evalRes.accuracy * 100).toFixed(1)}%
    update_weights(loss, rule="${rule}", lr=${lr.toFixed(3)})`,
  };
}
