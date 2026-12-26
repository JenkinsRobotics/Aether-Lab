import type { ReactNode } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView, LessonWindow } from "../App";
import { FiringDistributionChart } from "../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type LiveNetworkSnapshot, type NeuronPick } from "../kit/LiveNetworkCanvas";
import { Slides, type Slide } from "../kit/Slides";
import "../demos/demos.css";

export type KpiChip = {
  label: string;
  value: string;
  tone?: "ok" | "accent" | "err";
};

export type MeasuredTableSpec = {
  caption: string;
  source: string;
  headers: string[];
  rows: (string | number)[][];
  takeaway?: string;
};

/** Renders a clean measured-results table from the Neural Networks Playground / Aether Lab experiments. */
export function MeasuredTable({ spec }: { spec: MeasuredTableSpec }) {
  return (
    <div className="lab-mtable-wrap">
      <div className="lab-mtable-head">
        <strong>{spec.caption}</strong>
        <code>{spec.source}</code>
      </div>
      <div className="lab-mtable-scroll">
        <table className="lab-mtable">
          <thead>
            <tr>
              {spec.headers.map(h => <th key={h}>{h}</th>)}
            </tr>
          </thead>
          <tbody>
            {spec.rows.map((row, ri) => (
              <tr key={ri}>
                {row.map((cell, ci) => <td key={ci}>{cell}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      {spec.takeaway && <p className="lab-mtable-note">{spec.takeaway}</p>}
    </div>
  );
}

/** Shared right-sidebar + full-width center-stage factory for interactive Playground discovery lessons. */
export function buildDiscoveryLesson(opts: {
  seriesTabLabel: string;
  slides: Slide[];
  slide: number;
  setSlide: (i: number) => void;
  challengeTitle: string;
  challengeGoal: string;
  challengeProgress: number;
  challengeStatus: string;
  passed: boolean;
  kpis: KpiChip[];
  leftPaneTitle: string;
  leftPaneHint?: string;
  leftPaneHeaderExtra?: ReactNode;
  leftPaneContent: ReactNode;
  rightPaneTitle?: string;
  snapshot: LiveNetworkSnapshot;
  picked: NeuronPick;
  setPicked: (p: NeuronPick) => void;
  focusLayer: number | null;
  setFocusLayer: (l: number | null) => void;
  zoom: number;
  setZoom: (z: number | ((was: number) => number)) => void;
  showWires: boolean;
  setShowWires: (v: boolean) => void;
  showLabels?: boolean;
  setShowLabels?: (v: boolean) => void;
  colorMode?: "trinary" | "heat";
  setColorMode?: (m: "trinary" | "heat") => void;
  inspectorSummary: ReactNode;
  propertiesContent: ReactNode;
  extraAppearance?: ReactNode;
  extraTransform?: ReactNode;
  windows?: LessonWindow[];
  ribbonTools?: { id: string; label: string; icon: ReactNode; active?: boolean }[];
  onTool: (id: string) => string | void;
  checkMessage: () => string;
  reportTable: MeasuredTableSpec;
  code: string;
}): LessonView {
  const {
    seriesTabLabel, slides, slide, setSlide, challengeTitle, challengeGoal, challengeProgress, challengeStatus, passed,
    kpis, leftPaneTitle, leftPaneHint, leftPaneHeaderExtra, leftPaneContent, rightPaneTitle,
    snapshot, picked, setPicked, focusLayer, setFocusLayer, zoom, setZoom,
    showWires, setShowWires, showLabels = true, setShowLabels, colorMode = "trinary", setColorMode,
    inspectorSummary, propertiesContent, extraAppearance, extraTransform,
    windows = [], ribbonTools = [], onTool, checkMessage, reportTable, code,
  } = opts;

  const pickedLayer = picked ? snapshot.layers[picked.layer] : null;
  const pickedVal = pickedLayer && picked ? pickedLayer.activations[picked.index] : null;

  const firingWin: LessonWindow = {
    id: "firing",
    title: "Layer Firing & Sparsity",
    icon: <AetherIcon name="layers" />,
    width: 340,
    open: false,
    content: (
      <FiringDistributionChart
        layers={snapshot.layers.map(l => ({
          name: l.name,
          pos: l.tritCounts?.pos ?? l.activations.filter(v => v > 0.2).length,
          zero: l.tritCounts?.zero ?? l.activations.filter(v => Math.abs(v) <= 0.2).length,
          neg: l.tritCounts?.neg ?? l.activations.filter(v => v < -0.2).length,
        }))}
      />
    ),
  };
  const allWindows = windows.some(w => w.id === "firing") ? windows : [...windows, firingWin];

  return {
    passed,
    tabs: [
      {
        id: "lab",
        label: seriesTabLabel,
        groups: [
          {
            id: "controls",
            label: "Experiment",
            tools: ribbonTools.length > 0 ? ribbonTools : [
              { id: "step", label: "Step", icon: <AetherIcon name="step" /> },
              { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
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
    windows: allWindows,
    run: id => {
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") return checkMessage();
      return onTool(id);
    },
    center: (workspace, notice, go) => (
      <div className="demo-stage">
        {workspace === "learn" && (
          <Slides layout="bar" slides={slides} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />
        )}
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={passed} aria-label={challengeTitle}>
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>{challengeTitle}</strong>
                <span className="lab-step">{passed ? "Passed" : "Active Challenge"}</span>
              </div>
              <p>{challengeGoal}</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={Math.max(0, Math.min(1, challengeProgress))} aria-label={challengeTitle} />
              <span>{challengeStatus}</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          {kpis.map(k => (
            <span key={k.label} className="demo-chip" data-tone={k.tone}>
              {k.label} <b>{k.value}</b>
            </span>
          ))}
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>{leftPaneTitle}</strong>
              {leftPaneHeaderExtra ?? (leftPaneHint && <span>{leftPaneHint}</span>)}
            </div>
            {leftPaneContent}
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>{rightPaneTitle ?? `Live Network · ${snapshot.name}`}</strong>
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
                onZoomChange={z => setZoom(z)}
                showWires={showWires}
                showLabels={showLabels}
                colorMode={colorMode}
              />
            </div>
          </div>
        </div>
      </div>
    ),
    inspector: (
      <div className="rp-panel">
        <div className="rp-tab-head">Neuron &amp; Experiment Inspector</div>
        {pickedLayer && picked && pickedVal !== null ? (
          <>
            <FieldRow label="Neuron"><span>{pickedLayer.name} · #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Layer type"><span>{pickedLayer.kind} ({pickedLayer.totalNeurons})</span></FieldRow>
            <FieldRow label="Firing state">
              <span>{pickedVal.toFixed(2)} ({pickedVal > 0.2 ? "+1 active" : pickedVal < -0.2 ? "−1 inhibit" : "0 silent"})</span>
            </FieldRow>
            {pickedLayer.labels?.[picked.index] && <FieldRow label="Label"><span>{pickedLayer.labels[picked.index]}</span></FieldRow>}
            {pickedLayer.weightFormat && <FieldRow label="Weights"><span>{pickedLayer.weightFormat}</span></FieldRow>}
            <p className="rp-desc">Click empty canvas space to return to full experiment telemetry.</p>
          </>
        ) : inspectorSummary}
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Experiment Controls</div>
        {propertiesContent}
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Visualization</div>
        {extraAppearance}
        <FieldRow label="Connections"><Checkbox label="Show active wires & pulses" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
        {setShowLabels && <FieldRow label="Labels"><Checkbox label="Show neuron labels" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /></FieldRow>}
        {setColorMode && (
          <div className="rp-sec">
            <span className="rp-sec-title">Neuron Palette</span>
            <div className="rp-grid-2">
              <Button primary={colorMode === "trinary"} onClick={() => setColorMode("trinary")}>Trinary ±</Button>
              <Button primary={colorMode === "heat"} onClick={() => setColorMode("heat")}>Heat</Button>
            </div>
          </div>
        )}
      </div>
    ),
    transform: (
      <div className="rp-panel">
        <div className="rp-tab-head">Layers &amp; Network Zoom</div>
        {extraTransform}
        <FieldRow label={`Network zoom: ${Math.round(zoom * 100)}%`}><Slider ariaLabel="Network zoom" value={zoom} onChange={z => setZoom(z)} min={0.45} max={3.5} step={0.05} /></FieldRow>
        <div className="rp-grid-3">
          <Button onClick={() => setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100))}>−</Button>
          <Button onClick={() => { setZoom(1); setFocusLayer(null); }}>Fit</Button>
          <Button onClick={() => setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100))}>+</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Layers — click to zoom &amp; focus</span>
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
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {allWindows.map(w => (
              <button key={w.id} type="button" className="demo-win-btn" data-open={isWindowOpen(w.id)} onClick={() => toggleWindow(w.id)}>
                <span>{w.icon ?? <AetherIcon name="windows" />} {w.title}</span>
                <small>{isWindowOpen(w.id) ? "Open" : "Show"}</small>
              </button>
            ))}
          </div>
        </div>
        <p className="rp-desc">Open the Measured Results tab in the bottom bar (View → Measured results) for the full published Playground benchmark table.</p>
      </div>
    ),
    report: <MeasuredTable spec={reportTable} />,
    code,
  };
}
