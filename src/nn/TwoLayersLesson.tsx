import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { ConfusionMatrixChart, FiringDistributionChart, MultiCurveChart } from "../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type NeuronPick } from "../kit/LiveNetworkCanvas";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { DecisionPlane } from "../train/DecisionPlane";
import { TrainingSparkline } from "../train/TrainingSparkline";
import {
  TrainableMLP,
  generateDataset2D,
  type ActivationKind,
  type Dataset2DKind,
  type WeightRegime,
} from "../train/trainerEngine";
import "../demos/demos.css";

const SLIDES: Slide[] = [
  {
    title: "Where one line fails",
    body: [
      "Look at the XOR pattern: opposite corners share the same colour. No single straight line can separate blue from red.",
      "With only 1 hidden neuron, training stalls near 75% accuracy no matter how long you wait.",
    ],
  },
  {
    title: "Hidden neurons draw separate lines",
    body: [
      "Each neuron in the hidden layer draws its own straight line across the plane.",
      "Click any hidden neuron in the live network canvas to see its dashed green line overlaid on the 2D plot.",
    ],
  },
  {
    title: "The output layer combines them",
    body: [
      "The output neuron takes a weighted sum of the hidden neurons' curved responses (Tanh, ReLU, or Trinary band).",
      "Combining 3 or more lines lets the boundary carve out corners, rings, and islands.",
    ],
  },
  {
    title: "Your turn: bend space",
    body: [
      "Raise the hidden neuron count, pick Tanh or Trinary STE, and press Train on XOR and Circles.",
      "Challenge: achieve ≥ 95% accuracy on BOTH XOR and Concentric Circles!",
    ],
  },
];

const DATASETS: { id: Dataset2DKind; label: string }[] = [
  { id: "xor", label: "XOR" },
  { id: "circles", label: "Circles" },
  { id: "moons", label: "Moons" },
];

/** Neural Networks, episode 4 — how a hidden layer combines linear cuts into curved decision boundaries. */
export function useTwoLayersLesson(): LessonView {
  const [dataset, setDataset] = useState<Dataset2DKind>("xor");
  const [hidden, setHidden] = useState(6);
  const [activation, setActivation] = useState<ActivationKind>("tanh");
  const [regime, setRegime] = useState<WeightRegime>("float32");
  const [lr, setLr] = useState(0.06);
  const [playing, setPlaying] = useState(false);
  const [shade, setShade] = useState(true);
  const [showWires, setShowWires] = useState(true);
  const [zoom, setZoom] = useState(1);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [slide, setSlide] = useState(0);
  const [epoch, setEpoch] = useState(0);
  const [solvedSets, setSolvedSets] = useState<Record<string, boolean>>({});

  const netRef = useRef<TrainableMLP>(null!);
  netRef.current ??= new TrainableMLP([2, 6, 1], 5);

  const points = useMemo(() => generateDataset2D(dataset, 64, 11, 0.03), [dataset]);
  const xs = useMemo(() => points.map(p => [p.x, p.y]), [points]);
  const ys = useMemo(() => points.map(p => p.label), [points]);

  const live = useRef({ xs, ys, lr, activation, regime, dataset });
  live.current = { xs, ys, lr, activation, regime, dataset };

  const rebuild = (nextHidden = hidden, seed = Math.floor(Math.random() * 100) + 1) => {
    setPlaying(false);
    setHidden(nextHidden);
    setPicked(null);
    netRef.current = new TrainableMLP([2, nextHidden, 1], seed);
    setEpoch(0);
  };

  const stepOne = () => {
    const { xs: X, ys: Y, lr: rate, activation: act, regime: reg, dataset: ds } = live.current;
    const m = netRef.current.trainEpoch(X, Y, { lr: rate, rule: "adam", regime: reg, activation: act });
    setEpoch(netRef.current.epoch);
    if (m.accuracy >= 0.95) setSolvedSets(prev => (prev[ds] ? prev : { ...prev, [ds]: true }));
  };

  useTicker(playing, 25, stepOne, () => {});

  const net = netRef.current;
  const evalRes = useMemo(() => net.evaluate(xs, ys, activation, regime), [net, xs, ys, activation, regime, epoch]);
  const snapshot = useMemo(
    () => net.toLiveSnapshot(`2 → ${hidden} → 1 (${regime})`, xs[0] ?? [0.5, -0.5], activation, regime, ["x", "y"], ["out"]),
    [net, hidden, xs, activation, regime, epoch],
  );

  const highlightHidden = picked?.layer === 1 ? picked.index : null;
  const passed = Boolean(solvedSets.xor && solvedSets.circles);

  return {
    passed,
    tabs: [
      {
        id: "train",
        label: "Two Layers",
        groups: [
          {
            id: "run",
            label: "Train",
            tools: [
              { id: "play", label: playing ? "Pause" : "Train", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
              { id: "step", label: "Step 1 epoch", icon: <AetherIcon name="step" /> },
              { id: "reset", label: "Re-initialize weights", icon: <AetherIcon name="refresh" /> },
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
        title: "Loss & Accuracy Curves",
        icon: <AetherIcon name="waveform" />,
        width: 360,
        open: false,
        content: (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.1, ...net.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: net.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Accuracy", values: net.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ),
      },
      {
        id: "confusion",
        title: "Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 320,
        open: false,
        content: <ConfusionMatrixChart labels={["Red (0)", "Blue (1)"]} matrix={evalRes.confusionMatrix} />,
      },
      {
        id: "firing",
        title: "Layer Firing & Sparsity",
        icon: <AetherIcon name="layers" />,
        width: 340,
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
      if (id === "reset") { rebuild(hidden); return "Weights re-initialized."; }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") {
        if (passed) return "Passed: your 2-layer network bent space to solve both XOR and Circles!";
        const missing = [!solvedSets.xor && "XOR", !solvedSets.circles && "Circles"].filter(Boolean).join(" and ");
        return `Still need ≥ 95% accuracy on ${missing}. Set Hidden neurons to 6+ and press Train.`;
      }
    },
    center: (workspace, notice, go) => (
      <div className="demo-stage">
        {workspace === "learn" && (
          <Slides layout="bar" slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />
        )}
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={passed} aria-label="2-layer challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>Challenge · Two layers bend the line</strong>
                <span className="lab-step">{passed ? "Passed" : "XOR & Circles ≥ 95%"}</span>
              </div>
              <p>Reach ≥ 95% accuracy on both XOR and Circles by training a 2-layer network from the right sidebar.</p>
            </div>
            <div className="demo-banner-meter">
              <span>XOR: {solvedSets.xor ? "✓ solved" : "pending"} · Circles: {solvedSets.circles ? "✓ solved" : "pending"}</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Topology <b>2 → {hidden} → 1</b></span>
          <span className="demo-chip">Epoch <b>{epoch}</b></span>
          <span className="demo-chip" data-tone={evalRes.loss < 0.2 ? "ok" : undefined}>Loss <b>{evalRes.loss.toFixed(3)}</b></span>
          <span className="demo-chip" data-tone={evalRes.accuracy >= 0.95 ? "ok" : "err"}>Acc <b>{Math.round(evalRes.accuracy * 100)}%</b></span>
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>2D Decision Boundary ({dataset.toUpperCase()})</strong>
              <span>{highlightHidden !== null ? `Dashed = Hidden #${highlightHidden + 1}` : "Click a hidden neuron →"}</span>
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
              />
            </div>
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Live 2-Layer Network</strong>
              <span>Click hidden neuron to see its line</span>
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
        <div className="rp-tab-head">Neuron &amp; Boundary Inspector</div>
        {picked && snapshot.layers[picked.layer] ? (
          <>
            <FieldRow label="Selection"><span>{snapshot.layers[picked.layer].name} · #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Activation"><span>{(snapshot.layers[picked.layer].activations[picked.index] ?? 0).toFixed(3)}</span></FieldRow>
            {picked.layer === 1 && (
              <>
                <FieldRow label="Weight x (w₁)"><span>{net.Weff[0][picked.index * 2].toFixed(3)}</span></FieldRow>
                <FieldRow label="Weight y (w₂)"><span>{net.Weff[0][picked.index * 2 + 1].toFixed(3)}</span></FieldRow>
                <FieldRow label="Bias"><span>{net.b[0][picked.index].toFixed(3)}</span></FieldRow>
                <p className="rp-desc">The dashed green line on the 2D plot is this hidden neuron's individual linear cut.</p>
              </>
            )}
          </>
        ) : (
          <>
            <FieldRow label="Topology"><span>2 → {hidden} → 1</span></FieldRow>
            <FieldRow label="Activation"><span>{regime === "jr-tri-band" ? "Trinary band ±t" : activation}</span></FieldRow>
            <FieldRow label="Weights"><span>{regime}</span></FieldRow>
            <FieldRow label="Epoch / Loss"><span>{epoch} · {evalRes.loss.toFixed(4)}</span></FieldRow>
            <FieldRow label="Accuracy"><span>{(evalRes.accuracy * 100).toFixed(1)}%</span></FieldRow>
            <p className="rp-desc">Click any hidden neuron in the live network canvas to inspect its straight-line cut on the 2D plane.</p>
          </>
        )}
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Dataset, Training &amp; Layer</div>

        <div className="rp-sec">
          <span className="rp-sec-title">Dataset</span>
          <div className="rp-grid-3">
            {DATASETS.map(d => (
              <Button key={d.id} primary={dataset === d.id} onClick={() => { setDataset(d.id); rebuild(hidden, 5); }}>
                {d.label}
              </Button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Live Training Loop</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Train"}</Button>
            <Button onClick={() => { setPlaying(false); stepOne(); }}>Step</Button>
            <Button onClick={() => rebuild(hidden)}>Reset</Button>
          </div>
          <TrainingSparkline history={net.history} />
          <FieldRow label={`Learning rate: ${lr.toFixed(3)}`}><Slider ariaLabel="Learning rate" value={lr} onChange={setLr} min={0.01} max={0.2} step={0.01} /></FieldRow>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Hidden Layer &amp; Precision</span>
          <FieldRow label={`Hidden neurons: ${hidden}`}><Slider ariaLabel="Hidden neurons" value={hidden} onChange={v => rebuild(Math.round(v))} min={1} max={12} step={1} /></FieldRow>
          <div className="rp-grid-3">
            {(["tanh", "relu", "trinary"] as ActivationKind[]).map(a => (
              <Button key={a} primary={activation === a} onClick={() => setActivation(a)}>{a}</Button>
            ))}
          </div>
          <div className="rp-grid-2">
            <Button primary={regime === "float32"} onClick={() => setRegime("float32")}>Float32</Button>
            <Button primary={regime === "bitnet-b158"} onClick={() => setRegime("bitnet-b158")}>BitNet b1.58</Button>
          </div>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Overlays</div>
        <FieldRow label="Plot"><Checkbox label="Shade decision plane" checked={shade} onChange={e => setShade(e.target.checked)} /></FieldRow>
        <FieldRow label="Network"><Checkbox label="Show live connections" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
      </div>
    ),
    transform: (
      <div className="rp-panel">
        <div className="rp-tab-head">Layers &amp; Network Zoom</div>
        <FieldRow label={`Hidden width: ${hidden}`}><Slider ariaLabel="Hidden width" value={hidden} onChange={v => rebuild(Math.round(v))} min={1} max={12} step={1} /></FieldRow>
        <FieldRow label={`Zoom: ${Math.round(zoom * 100)}%`}><Slider ariaLabel="Zoom" value={zoom} onChange={setZoom} min={0.45} max={3.5} step={0.05} /></FieldRow>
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
              { id: "curves", label: "Loss & Accuracy Curves", icon: "waveform" as const },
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
    code: `# Lesson 4: 2-layer MLP bending the decision plane
model = nn.Sequential(
    nn.Linear(2, ${hidden}), nn.${activation === "relu" ? "ReLU" : activation === "trinary" ? "TriBand" : "Tanh"}(),
    nn.Linear(${hidden}, 1), nn.Sigmoid(),
)
# Regime: ${regime} · Dataset: ${dataset} · Epoch ${epoch} · Acc ${(evalRes.accuracy * 100).toFixed(1)}%`,
  };
}
