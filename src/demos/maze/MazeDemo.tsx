import { useEffect, useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../../App";
import {
  ConfusionMatrixChart,
  FiringDistributionChart,
  ModelComparisonChart,
  MultiCurveChart,
  PerClassBarsChart,
} from "../../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type NeuronPick } from "../../kit/LiveNetworkCanvas";
import { useBoxSize } from "../../kit/useSafeFrame";
import { useTicker } from "../../kit/useTicker";
import { saveTrainedModel } from "../../train/savedModels";
import { TrainingSparkline } from "../../train/TrainingSparkline";
import { downloadTrainedNetwork, type TrainableMLP, type WeightRegime } from "../../train/trainerEngine";
import {
  MAZE_NETWORKS,
  createLiveMazeTrainer,
  evaluateMazeTick,
  generateMaze,
  inferLiveMazeTrainer,
  runMazeBenchmark,
  trainMazeEpoch,
  type MazeGrid,
  type MazeMode,
  type MazeNetworkId,
} from "./mazeEngine";
import "../demos.css";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

const MODES: { id: MazeMode; label: string }[] = [
  { id: "procedural-9", label: "9×9 Procedural" },
  { id: "procedural-13", label: "13×13 Zero-Shot" },
  { id: "procedural-17", label: "17×17 Deep" },
  { id: "tolman-detour", label: "Tolman 3-Path" },
];

/** Interactive 2D Maze Canvas with live path probability P(t), dead-end pruning, agent trail & wall editing. */
function MazeCanvas({
  grid,
  probs,
  optimalPath,
  agentTrail,
  agentPos,
  showHeatmap,
  showOptimal,
  editable,
  onToggleWall,
}: {
  grid: MazeGrid;
  probs: Float32Array;
  optimalPath: number[];
  agentTrail: number[];
  agentPos: number;
  showHeatmap: boolean;
  showOptimal: boolean;
  editable: boolean;
  onToggleWall: (cellIdx: number) => void;
}) {
  const cvRef = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(cvRef);
  const layout = useRef({ x0: 0, y0: 0, cell: 20 });

  useEffect(() => {
    const cv = cvRef.current;
    const box = cv?.parentElement;
    if (!cv || !box) return;
    const w = box.clientWidth;
    const h = box.clientHeight;
    if (w < 40 || h < 40) return;
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    cv.style.width = `${w}px`;
    cv.style.height = `${h}px`;

    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const side = Math.min(w - 20, h - 20);
    const cell = Math.floor(side / grid.size);
    const board = cell * grid.size;
    const x0 = Math.floor((w - board) / 2);
    const y0 = Math.floor((h - board) / 2);
    layout.current = { x0, y0, cell };

    const accent = css(cv, "--aether-color-accent") || "#3b82f6";
    const ok = css(cv, "--aether-color-ok") || "#22c55e";
    const err = css(cv, "--aether-color-error") || "#ef4444";
    const border = css(cv, "--aether-color-border") || "#334155";
    const inset = css(cv, "--aether-color-bg-inset") || "#0b1120";
    const panel = css(cv, "--aether-color-bg-panel") || "#182235";
    const text = css(cv, "--aether-color-text") || "#f8fafc";

    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = border;
    ctx.fillRect(x0 - 2, y0 - 2, board + 4, board + 4);

    for (let r = 0; r < grid.size; r++) {
      for (let c = 0; c < grid.size; c++) {
        const idx = r * grid.size + c;
        const x = x0 + c * cell;
        const y = y0 + r * cell;
        if (grid.walls[idx]) {
          ctx.fillStyle = idx === grid.blockBAt && grid.blockBActive ? err : panel;
          ctx.fillRect(x, y, cell, cell);
          if (idx === grid.blockBAt && grid.blockBActive) {
            ctx.fillStyle = "#fff";
            ctx.font = `700 ${Math.max(9, Math.floor(cell * 0.45))}px system-ui`;
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText("B", x + cell / 2, y + cell / 2);
          }
        } else {
          ctx.fillStyle = inset;
          ctx.fillRect(x, y, cell, cell);
          if (showHeatmap) {
            const p = probs[idx] ?? 0;
            if (p > 0.04) {
              ctx.save();
              ctx.globalAlpha = Math.min(0.85, p * 0.85);
              ctx.fillStyle = p > 0.6 ? accent : "#64748b";
              ctx.fillRect(x + 1, y + 1, cell - 2, cell - 2);
              ctx.restore();
            }
          }
        }
        ctx.strokeStyle = border;
        ctx.globalAlpha = 0.28;
        ctx.lineWidth = 0.5;
        ctx.strokeRect(x, y, cell, cell);
        ctx.globalAlpha = 1;
      }
    }

    // Optimal BFS path overlay
    if (showOptimal && optimalPath.length > 1) {
      ctx.strokeStyle = ok;
      ctx.globalAlpha = 0.55;
      ctx.lineWidth = Math.max(2, cell * 0.16);
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      optimalPath.forEach((idx, i) => {
        const px = x0 + (idx % grid.size + 0.5) * cell;
        const py = y0 + (Math.floor(idx / grid.size) + 0.5) * cell;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // Agent walked trail
    if (agentTrail.length > 1) {
      ctx.strokeStyle = text;
      ctx.lineWidth = Math.max(2.5, cell * 0.24);
      ctx.lineCap = "round";
      ctx.lineJoin = "round";
      ctx.beginPath();
      agentTrail.forEach((idx, i) => {
        const px = x0 + (idx % grid.size + 0.5) * cell;
        const py = y0 + (Math.floor(idx / grid.size) + 0.5) * cell;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }

    // Start (S), Goal (G), and Agent marker
    const badge = (idx: number, fill: string, label: string) => {
      const px = x0 + (idx % grid.size + 0.5) * cell;
      const py = y0 + (Math.floor(idx / grid.size) + 0.5) * cell;
      ctx.fillStyle = fill;
      ctx.beginPath();
      ctx.arc(px, py, Math.max(5, cell * 0.36), 0, Math.PI * 2);
      ctx.fill();
      ctx.fillStyle = "#fff";
      ctx.font = `700 ${Math.max(9, Math.floor(cell * 0.42))}px system-ui`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(label, px, py + 0.5);
    };
    badge(grid.start, accent, "S");
    badge(grid.goal, ok, "G");
    if (agentPos !== grid.start && agentPos !== grid.goal) {
      badge(agentPos, "#f59e0b", "•");
    }
  }, [grid, probs, optimalPath, agentTrail, agentPos, showHeatmap, showOptimal, boxSize]);

  return (
    <canvas
      ref={cvRef}
      style={{ cursor: editable ? "pointer" : "default" }}
      onClick={e => {
        if (!editable) return;
        const r = e.currentTarget.getBoundingClientRect();
        const { x0, y0, cell } = layout.current;
        const c = Math.floor((e.clientX - r.left - x0) / cell);
        const row = Math.floor((e.clientY - r.top - y0) / cell);
        if (row > 0 && row < grid.size - 1 && c > 0 && c < grid.size - 1) {
          const idx = row * grid.size + c;
          if (idx !== grid.start && idx !== grid.goal) onToggleWall(idx);
        }
      }}
      role="img"
      aria-label={`${grid.size} by ${grid.size} maze navigation grid. Click inner cells to toggle walls.`}
    />
  );
}

/** Interactive Maze Navigation & CTM Thought Demo (tests multiple networks on identical mazes + full analytics windows). */
export function useMazeDemo(initialNetwork?: string): LessonView {
  const validInitial = MAZE_NETWORKS.some(n => n.id === initialNetwork) ? (initialNetwork as MazeNetworkId) : "jr-tri-ctm";
  const [networkId, setNetworkId] = useState<MazeNetworkId>(validInitial);
  const [mode, setMode] = useState<MazeMode>("procedural-13");
  const [seed, setSeed] = useState(11);
  const [blockB, setBlockB] = useState(true);
  const [customWalls, setCustomWalls] = useState<Uint8Array | null>(null);
  const [maxTicks, setMaxTicks] = useState(32);
  const [tick, setTick] = useState(1);
  const [playing, setPlaying] = useState(true);
  const [speed, setSpeed] = useState(8);
  const [noise, setNoise] = useState(0);

  // Visualization & network zoom controls
  const [showHeatmap, setShowHeatmap] = useState(true);
  const [showOptimal, setShowOptimal] = useState(false);
  const [showWires, setShowWires] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [weightThreshold, setWeightThreshold] = useState(0.15);
  const [colorMode, setColorMode] = useState<"trinary" | "heat">("trinary");
  const [zoom, setZoom] = useState(1);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);

  const [report, setReport] = useState(() => runMazeBenchmark(validInitial, 0));

  // Live in-browser maze policy trainer
  const [liveMode, setLiveMode] = useState(false);
  const [trainRegime, setTrainRegime] = useState<WeightRegime>("bitnet-b158");
  const [trainLr, setTrainLr] = useState(0.05);
  const [training, setTraining] = useState(false);
  const [trainEpoch, setTrainEpoch] = useState(0);
  const trainerRef = useRef<TrainableMLP>(null!);
  trainerRef.current ??= createLiveMazeTrainer(23);
  const trainLive = useRef({ mode, trainLr, trainRegime });
  trainLive.current = { mode, trainLr, trainRegime };

  const grid = useMemo<MazeGrid>(() => {
    const base = generateMaze(mode, seed, blockB);
    if (customWalls && customWalls.length === base.walls.length) return { ...base, walls: customWalls };
    return base;
  }, [mode, seed, blockB, customWalls]);

  const net = MAZE_NETWORKS.find(n => n.id === networkId) ?? MAZE_NETWORKS[0];
  const sim = useMemo(
    () =>
      liveMode
        ? inferLiveMazeTrainer(trainerRef.current, grid, trainRegime)
        : evaluateMazeTick(grid, networkId, tick, maxTicks, noise),
    [liveMode, grid, networkId, tick, maxTicks, noise, trainEpoch, trainRegime],
  );

  useTicker(
    !liveMode && playing,
    speed,
    () => {
      setTick(t => {
        if (t >= maxTicks) { setPlaying(false); return maxTicks; }
        return t + 1;
      });
    },
    () => {},
  );

  useTicker(
    liveMode && training,
    18,
    () => {
      const { mode: m, trainLr: lr, trainRegime: reg } = trainLive.current;
      trainMazeEpoch(trainerRef.current, m, lr, reg);
      setTrainEpoch(trainerRef.current.epoch);
    },
    () => {},
  );

  const resetTrainer = (nextRegime = trainRegime) => {
    setTraining(false);
    setTrainRegime(nextRegime);
    trainerRef.current = createLiveMazeTrainer(Math.floor(Math.random() * 999) + 1);
    setTrainEpoch(0);
    setLiveMode(true);
  };

  const exportLiveNet = (download = true) => {
    const last = trainerRef.current.history[trainerRef.current.history.length - 1];
    const data = trainerRef.current.exportJSON(
      `AetherLab-Maze-${mode}-${trainRegime}`,
      { lr: trainLr, rule: "adam", regime: trainRegime, activation: "tanh" },
      last?.accuracy ?? 0,
      last?.loss ?? 0,
    );
    saveTrainedModel(data, "maze", mode);
    if (download) downloadTrainedNetwork(data, `aether-maze-${trainRegime}-ep${trainEpoch}.json`);
  };

  const restartRun = (nextMode = mode, nextSeed = seed, nextNet = networkId, nextBlockB = blockB) => {
    setMode(nextMode);
    setSeed(nextSeed);
    setNetworkId(nextNet);
    setBlockB(nextBlockB);
    setCustomWalls(null);
    const meta = MAZE_NETWORKS.find(n => n.id === nextNet) ?? MAZE_NETWORKS[0];
    setMaxTicks(nextMode === "procedural-17" ? 48 : nextMode === "procedural-13" ? 36 : meta.defaultTicks);
    setTick(1);
    setPlaying(true);
  };

  const runSuite = (targetNet = networkId) => {
    setReport(runMazeBenchmark(targetNet, noise));
  };

  const toggleWall = (idx: number) => {
    const next = new Uint8Array(grid.walls);
    next[idx] = next[idx] ? 0 : 1;
    setCustomWalls(next);
    setTick(1);
    setPlaying(true);
  };

  const pickedLayer = picked ? sim.networkState.layers[picked.layer] : null;
  const pickedVal = pickedLayer && picked ? pickedLayer.activations[picked.index] : null;
  const latestCert = sim.certainty[sim.certainty.length - 1] ?? 0;

  return {
    passed: report.solveRate >= 0.85,
    tabs: [
      {
        id: "demo",
        label: "Maze Test",
        groups: [
          {
            id: "run",
            label: "Simulation",
            tools: [
              { id: "play", label: playing ? "Pause thought ticks" : "Run solver", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
              { id: "step", label: "Step +1 tick", icon: <AetherIcon name="step" /> },
              { id: "reset", label: "Restart ticks", icon: <AetherIcon name="refresh" /> },
              { id: "new-maze", label: "New maze seed", icon: <AetherIcon name="grid-3" /> },
            ],
          },
          {
            id: "bench",
            label: "Train & Benchmark",
            tools: [
              { id: "train-toggle", label: training ? "Pause live training" : "Train maze policy", icon: <AetherIcon name={training ? "pause" : "play"} />, active: training },
              { id: "benchmark", label: "Run 24-maze test suite", icon: <AetherIcon name="chart-bars" /> },
              { id: "export", label: "Export trained .json", icon: <AetherIcon name="export" />, disabled: !liveMode, disabledReason: "Switch to Live-Trained mode to export weights." },
            ],
          },
        ],
      },
      {
        id: "view",
        label: "View",
        groups: [
          {
            id: "display",
            label: "Overlay",
            tools: [
              { id: "heatmap", label: "Probability heatmap", icon: <AetherIcon name="pulse" />, active: showHeatmap },
              { id: "optimal", label: "Oracle BFS path", icon: <AetherIcon name="target" />, active: showOptimal },
            ],
          },
        ],
      },
    ],
    environment: {
      actions: [
        { id: "zoom-in", label: "Zoom in network", icon: <AetherIcon name="zoom-in" /> },
        { id: "zoom-out", label: "Zoom out network", icon: <AetherIcon name="zoom-out" /> },
        { id: "zoom-fit", label: "Fit network", icon: <AetherIcon name="fit" /> },
        { id: "heatmap", label: "Toggle P(t) heatmap", icon: <AetherIcon name="pulse" />, pressed: showHeatmap },
      ],
    },
    windows: [
      {
        id: "confusion",
        title: "Maze Outcome Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 390,
        open: false,
        content: (
          <ConfusionMatrixChart
            title="Maze topology vs network outcome"
            labels={report.outcomeLabels}
            matrix={report.confusionMatrix}
          />
        ),
      },
      {
        id: "curves",
        title: liveMode ? "Live Training Loss & Path Acc" : "Thought Certainty & Pruning Curves",
        icon: <AetherIcon name="waveform" />,
        width: 370,
        open: false,
        content: liveMode && trainerRef.current.history.length > 0 ? (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.1, ...trainerRef.current.history.map(h => h.loss))]}
            series={[
              { label: "BCE Loss", values: trainerRef.current.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Path Acc", values: trainerRef.current.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ) : (
          <>
            <MultiCurveChart
              xLabel="Thought tick"
              markerX={tick - 1}
              series={[
                { label: "Certainty C(t)", values: sim.certainty, color: "var(--aether-color-accent)" },
                { label: "Active corridors", values: sim.activeFrac, color: "var(--aether-color-ok)", dashed: true },
              ]}
            />
            <PerClassBarsChart items={report.perDifficulty} meanLabel="Suite solve rate" />
          </>
        ),
      },
      {
        id: "compare",
        title: "Network Benchmark Comparison",
        icon: <AetherIcon name="chart-bars" />,
        width: 370,
        open: false,
        content: (
          <ModelComparisonChart
            rows={report.modelComparison}
            activeId={networkId}
            metricLabel="24-maze solve accuracy"
            onPick={id => { restartRun(mode, seed, id as MazeNetworkId, blockB); runSuite(id as MazeNetworkId); }}
          />
        ),
      },
      {
        id: "firing",
        title: "Layer Firing & Trinary Sparsity",
        icon: <AetherIcon name="layers" />,
        width: 360,
        open: false,
        content: (
          <FiringDistributionChart
            layers={sim.networkState.layers.map(l => ({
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
      if (id === "play") {
        if (tick >= maxTicks) setTick(1);
        setPlaying(p => !p);
        return "";
      }
      if (id === "step") { setPlaying(false); setTick(t => Math.min(maxTicks, t + 1)); return ""; }
      if (id === "reset") { setTick(1); setPlaying(true); return ""; }
      if (id === "train-toggle") { setLiveMode(true); setTraining(t => !t); return !training ? `Training live ${trainRegime} maze solver on procedural mazes…` : "Paused maze training."; }
      if (id === "export") { exportLiveNet(); return "Exported trained maze policy (.json)."; }
      if (id === "new-maze") { restartRun(mode, seed + 1, networkId, blockB); return `Generated new ${mode} maze (seed ${seed + 1}).`; }
      if (id === "benchmark") { runSuite(); return `Benchmarked ${net.short} across 24 mazes: ${(runMazeBenchmark(networkId, noise).solveRate * 100).toFixed(1)}% solved. Open Analytics windows from Effects or View.`; }
      if (id === "heatmap") { setShowHeatmap(v => !v); return ""; }
      if (id === "optimal") { setShowOptimal(v => !v); return ""; }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") {
        return report.solveRate >= 0.85
          ? `Passed: ${net.short} achieved ${(report.solveRate * 100).toFixed(1)}% across 9×9, 13×13, 17×17, and Tolman insight mazes.`
          : `${net.short} scored ${(report.solveRate * 100).toFixed(1)}%. Try switching to JR-Tri-CTM, 5-Region Brain, or Vicarious World Model and run the 24-maze benchmark.`;
      }
    },
    center: (workspace, notice) => (
      <div className="demo-stage">
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={report.solveRate >= 0.85} aria-label="Benchmark challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>Benchmark Goal</strong>
                <span className="lab-step">{report.solveRate >= 0.85 ? "Passed" : "Target ≥ 85%"}</span>
              </div>
              <p>Select or train a network in the right sidebar that solves ≥ 85% across 9×9, zero-shot 13×13, 17×17, and Tolman Block B detour mazes.</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={report.solveRate} aria-label="Benchmark solve rate" />
              <span>{liveMode ? `Live (${trainRegime})` : net.short}: {(report.solveRate * 100).toFixed(1)}%</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Network <b>{liveMode ? `Live (${trainRegime} · ep ${trainEpoch})` : net.short}</b></span>
          <span className="demo-chip">{liveMode ? "Epoch" : "Tick"} <b>{liveMode ? trainEpoch : `${tick}/${maxTicks}`}</b></span>
          <span className="demo-chip" data-tone={latestCert > 0.78 ? "ok" : undefined}>Certainty C(t) <b>{(latestCert * 100).toFixed(0)}%</b></span>
          <span className="demo-chip" data-tone={sim.solved || sim.abstained ? "ok" : "err"}>
            Verdict <b>{sim.abstained ? "Kleene 0 (Unreachable)" : sim.solved ? `Solved (${sim.optimalPath.length - 1} steps)` : "Searching / Trapped"}</b>
          </span>
          <span className="demo-chip">Suite <b>{(report.solveRate * 100).toFixed(1)}%</b></span>
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Maze Viewport ({grid.size}×{grid.size} · seed {seed})</strong>
              <span>Click inner cells to edit walls</span>
            </div>
            <div className="demo-canvas-box">
              <MazeCanvas
                grid={grid}
                probs={sim.probs}
                optimalPath={sim.optimalPath}
                agentTrail={sim.agentTrail}
                agentPos={sim.agentPos}
                showHeatmap={showHeatmap}
                showOptimal={showOptimal}
                editable
                onToggleWall={toggleWall}
              />
            </div>
            <div className="demo-legend">
              <span><i className="demo-swatch" style={{ background: "var(--aether-color-accent)" }} />Start / High P(t)</span>
              <span><i className="demo-swatch" style={{ background: "var(--aether-color-ok)" }} />Goal</span>
              <span><i className="demo-swatch" style={{ background: "var(--aether-color-error)" }} />Block B</span>
            </div>
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Real-Time Network Firing · {liveMode ? `Live-Trained (${trainRegime} · ep ${trainEpoch})` : net.short}</strong>
              <span>Scroll to zoom · click neuron</span>
            </div>
            <div className="demo-canvas-box">
              <LiveNetworkCanvas
                snapshot={sim.networkState}
                selected={picked}
                onSelect={setPicked}
                focusLayer={focusLayer}
                onFocusLayer={setFocusLayer}
                zoom={zoom}
                onZoomChange={setZoom}
                showWires={showWires}
                weightThreshold={weightThreshold}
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
        <div className="rp-tab-head">Neuron &amp; Maze Inspector</div>
        {pickedLayer && picked && pickedVal !== null ? (
          <>
            <FieldRow label="Selected neuron"><span>{pickedLayer.name} · #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Layer type"><span>{pickedLayer.kind} ({pickedLayer.totalNeurons} units)</span></FieldRow>
            <FieldRow label="Firing state"><span>{pickedVal.toFixed(2)} ({pickedVal > 0.2 ? "+1 excitatory" : pickedVal < -0.2 ? "−1 inhibitory" : "0 silent"})</span></FieldRow>
            {pickedLayer.potentials && <FieldRow label="Membrane / NLM trace"><span>{pickedLayer.potentials[picked.index].toFixed(2)}</span></FieldRow>}
            <FieldRow label="Weights"><span>{liveMode ? trainRegime : net.weightFormat}</span></FieldRow>
            <p className="rp-desc">Click empty space in the network canvas to return to full maze telemetry.</p>
          </>
        ) : (
          <>
            <FieldRow label="Active network"><span>{liveMode ? `Live-Trained (${trainRegime})` : net.name}</span></FieldRow>
            <FieldRow label={liveMode ? "Training epoch" : "Thought tick"}><span>{liveMode ? `ep ${trainEpoch}` : `${tick} of ${maxTicks} (halted ${sim.haltTick})`}</span></FieldRow>
            <FieldRow label="Certainty C(t)"><span>{(latestCert * 100).toFixed(1)}%</span></FieldRow>
            <FieldRow label="Dead-end depth"><span>{sim.maxDeadEnd} cells</span></FieldRow>
            <FieldRow label="Optimal path"><span>{sim.reachable ? `${sim.optimalPath.length - 1} steps` : "Unreachable"}</span></FieldRow>
            <FieldRow label="Silent 0 sparsity"><span>{Math.round(net.sparsityBase * 100)}%</span></FieldRow>
            <FieldRow label="Dead-end corr r"><span>+{report.deadEndCorr.toFixed(2)}</span></FieldRow>
            <p className="rp-desc">Click any neuron in the live network canvas to inspect its activation, potential, and layer role.</p>
          </>
        )}
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Network, Training &amp; Maze</div>

        <div className="rp-sec">
          <span className="rp-sec-title">Select Network Under Test</span>
          <div className="demo-net-picker">
            <button type="button" className="demo-net-opt" data-on={liveMode} onClick={() => setLiveMode(true)}>
              <span>Live-Trained ({trainRegime})</span>
              <small>ep {trainEpoch}</small>
            </button>
            {MAZE_NETWORKS.map(n => (
              <button
                key={n.id}
                type="button"
                className="demo-net-opt"
                data-on={!liveMode && n.id === networkId}
                onClick={() => { setLiveMode(false); setTraining(false); restartRun(mode, seed, n.id, blockB); runSuite(n.id); }}
              >
                <span>{n.short}</span>
                <small>{n.weightFormat}</small>
              </button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Live Maze Training</span>
          <div className="rp-grid-2">
            <Button primary onClick={() => { setLiveMode(true); setTraining(t => !t); }}>
              {training ? "Pause train" : trainEpoch > 0 ? "Resume train" : "Train solver"}
            </Button>
            <Button onClick={() => resetTrainer()}>Reset</Button>
          </div>
          <div className="rp-grid-2">
            <Button primary={trainRegime === "float32"} onClick={() => resetTrainer("float32")}>Float32</Button>
            <Button primary={trainRegime === "bitnet-b158"} onClick={() => resetTrainer("bitnet-b158")}>BitNet b1.58</Button>
          </div>
          {liveMode && trainEpoch > 0 && (
            <div className="rp-grid-2">
              <Button onClick={() => exportLiveNet(false)}>Save</Button>
              <Button onClick={() => exportLiveNet(true)}>Export .json</Button>
            </div>
          )}
          {liveMode && <TrainingSparkline history={trainerRef.current.history} accLabel="Path" />}
          <FieldRow label={`Learning rate: ${trainLr.toFixed(3)}`}><Slider ariaLabel="Training learning rate" value={trainLr} onChange={setTrainLr} min={0.01} max={0.15} step={0.01} /></FieldRow>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Environment &amp; Benchmark</span>
          <div className="rp-grid-2">
            {MODES.map(m => (
              <Button key={m.id} primary={mode === m.id} onClick={() => restartRun(m.id, seed, networkId, blockB)}>
                {m.label}
              </Button>
            ))}
          </div>
          {mode === "tolman-detour" && (
            <Checkbox label="Enable Block B at neck (insight test)" checked={blockB} onChange={e => restartRun(mode, seed, networkId, e.target.checked)} />
          )}
          <div className="rp-grid-2">
            <Button primary onClick={() => { if (tick >= maxTicks) setTick(1); setPlaying(p => !p); }}>
              {playing ? "Pause" : "Run ticks"}
            </Button>
            <Button onClick={() => restartRun(mode, seed + 1, networkId, blockB)}>New seed</Button>
          </div>
          <Button onClick={() => runSuite()}>Run 24-maze test suite</Button>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">Simulation Parameters</span>
          <FieldRow label={`Thought tick: ${tick} / ${maxTicks}`}><Slider ariaLabel="Thought tick" value={tick} onChange={v => { setPlaying(false); setTick(Math.round(v)); }} min={1} max={maxTicks} step={1} /></FieldRow>
          <FieldRow label={`Playback speed: ${speed} ticks/s`}><Slider ariaLabel="Playback speed" value={speed} onChange={v => setSpeed(Math.round(v))} min={1} max={30} step={1} /></FieldRow>
          <FieldRow label={`Sensor noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={0.6} step={0.05} /></FieldRow>
          <FieldRow label={`Maze seed: ${seed}`}><Slider ariaLabel="Maze seed" value={seed} onChange={v => restartRun(mode, Math.round(v), networkId, blockB)} min={1} max={60} step={1} /></FieldRow>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Overlays</div>
        <FieldRow label="Maze overlays"><Checkbox label="Show P(t) path heatmap" checked={showHeatmap} onChange={e => setShowHeatmap(e.target.checked)} /></FieldRow>
        <FieldRow label="Oracle path"><Checkbox label="Show BFS shortest path" checked={showOptimal} onChange={e => setShowOptimal(e.target.checked)} /></FieldRow>
        <FieldRow label="Network wires"><Checkbox label="Show active wires & pulses" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
        <FieldRow label="Labels"><Checkbox label="Show neuron labels" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /></FieldRow>
        <FieldRow label={`Wire cutoff: ${weightThreshold.toFixed(2)}`}><Slider ariaLabel="Wire cutoff" value={weightThreshold} onChange={setWeightThreshold} min={0} max={0.8} step={0.05} /></FieldRow>
        <div className="rp-sec">
          <span className="rp-sec-title">Neuron Palette</span>
          <div className="rp-grid-2">
            <Button primary={colorMode === "trinary"} onClick={() => setColorMode("trinary")}>Trinary ±</Button>
            <Button primary={colorMode === "heat"} onClick={() => setColorMode("heat")}>Heat</Button>
          </div>
        </div>
      </div>
    ),
    transform: (
      <div className="rp-panel">
        <div className="rp-tab-head">Layers &amp; Network Zoom</div>
        <FieldRow label={`Network zoom: ${Math.round(zoom * 100)}%`}><Slider ariaLabel="Network zoom" value={zoom} onChange={setZoom} min={0.45} max={3.5} step={0.05} /></FieldRow>
        <div className="rp-grid-3">
          <Button onClick={() => setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100))}>−</Button>
          <Button onClick={() => { setZoom(1); setFocusLayer(null); }}>Fit</Button>
          <Button onClick={() => setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100))}>+</Button>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Layers — click to zoom &amp; focus</span>
          <div className="demo-layer-list">
            {sim.networkState.layers.map((l, idx) => (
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
          <FieldRow label="24-maze solve rate"><span>{(report.solveRate * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="Dead-end pruning r"><span>+{report.deadEndCorr.toFixed(2)}</span></FieldRow>
          <FieldRow label="Mean halt tick"><span>{report.meanHaltTick.toFixed(1)}</span></FieldRow>
          <FieldRow label="Trinary sparsity"><span>{Math.round(report.meanSparsity * 100)}% silent</span></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {[
              { id: "train-curves", label: "Live Training Loss & Path Acc", icon: "waveform" as const },
              { id: "confusion", label: "Outcome Confusion Matrix", icon: "grid-2" as const },
              { id: "curves", label: "Certainty & Pruning Curves", icon: "waveform" as const },
              { id: "compare", label: "Model Comparison", icon: "chart-bars" as const },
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
    code: `# Maze Navigation & CTM Thought (Emergence Demos/demo_09_ctm_maze_emergence/ctm_maze_emergence.py)
# Active model: ${net.name} (${net.weightFormat}, ${net.params} params)
# Input: (3, ${grid.size}, ${grid.size}) -> [open_mask, start_mask, goal_mask]
for tick in range(${maxTicks}):
    h = spatial_conv(grid, state)
    z = private_nlm(history[-M:])          # per-neuron history trace -> trinary {-1, 0, +1}
    sync = trinary_sync(z)                 # multiplication-free z_i * z_j (skips silent 0s)
    path_prob, certainty = head(sync)      # adaptive halt when C(t) > 0.85`,
  };
}
