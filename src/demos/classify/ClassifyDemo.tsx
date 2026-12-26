import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../../App";
import { DigitPad } from "../../digits/DigitPad";
import { WeightMap } from "../../digits/NetworkView";
import {
  ConfusionMatrixChart,
  FiringDistributionChart,
  ModelComparisonChart,
  MultiCurveChart,
  PerClassBarsChart,
} from "../../kit/AnalyticsCharts";
import { LiveNetworkCanvas, type NeuronPick } from "../../kit/LiveNetworkCanvas";
import { useTicker } from "../../kit/useTicker";
import { saveTrainedModel } from "../../train/savedModels";
import { TrainingSparkline } from "../../train/TrainingSparkline";
import { downloadTrainedNetwork, type TrainableMLP, type WeightRegime } from "../../train/trainerEngine";
import {
  ActiveFovealClassifySession,
  CLASSIFY_DATASETS,
  CLASSIFY_NETWORKS,
  CONV_MODELS_META,
  TEST_SAMPLES,
  benchmarkLiveDigitTrainer,
  createLiveDigitTrainer,
  downsample14,
  inferLiveDigitTrainer,
  perturbPixels,
  runClassifyBenchmark,
  runClassifyInference,
  runRealConvBenchmark,
  runRealConvClassify,
  type ClassifyDatasetId,
  type ClassifyGlimpseRecord,
  type ClassifyNetworkId,
  type ConvModelId,
  type TestSample,
} from "./classifyEngine";
import "../demos.css";

type VisionMode = "oneshot" | "raster" | "foveal";

const VISION_MODES: { id: VisionMode; label: string; short: string; desc: string }[] = [
  { id: "oneshot", label: "1. One-Shot (Hold)", short: "1-Shot", desc: "Evaluates the entire image once and holds steady. Click image to manually probe Conv channels." },
  { id: "raster", label: "2. 1-Pass Kernel Scan", short: "Kernel Scan", desc: "Sweeps a receptive-field kernel left-to-right, top-to-bottom once across the image, then stops." },
  { id: "foveal", label: "3. Active Foveal Eye", short: "Active Eye", desc: "Starts from coarse blurred peripheral vision (0% high-res), takes 11×11 foveal saccades, updates confidence live, and auto-halts." },
];

/** Renders a real standard dataset image (28×28 gray or 32×32 RGB) with honest mode-specific overlays (probe, single-pass raster box, or real foveal saccade path). */
function RawDatasetViewport({
  bytes,
  size,
  channels,
  mode,
  probe,
  fovealGlimpses,
  nextTarget,
  observedMask,
  onClick,
}: {
  bytes: Uint8Array;
  size: number;
  channels: 1 | 3;
  mode: VisionMode;
  probe: { x: number; y: number } | null;
  fovealGlimpses?: readonly ClassifyGlimpseRecord[];
  nextTarget?: { x: number; y: number } | null;
  observedMask?: Uint8Array | null;
  onClick: (pt: { x: number; y: number }) => void;
}) {
  const cvRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = cvRef.current;
    if (!cv) return;
    const S = 176;
    cv.width = S;
    cv.height = S;
    const ctx = cv.getContext("2d")!;

    const off = document.createElement("canvas");
    off.width = size;
    off.height = size;
    const octx = off.getContext("2d")!;
    const img = octx.createImageData(size, size);
    for (let i = 0; i < size * size; i++) {
      const dim = mode === "foveal" && observedMask && !observedMask[i] ? 0.58 : 1.0;
      if (channels === 1) {
        const v = Math.round(bytes[i] * dim);
        img.data[i * 4] = v;
        img.data[i * 4 + 1] = v;
        img.data[i * 4 + 2] = v;
      } else {
        img.data[i * 4] = Math.round(bytes[i * 3] * dim);
        img.data[i * 4 + 1] = Math.round(bytes[i * 3 + 1] * dim);
        img.data[i * 4 + 2] = Math.round(bytes[i * 3 + 2] * dim);
      }
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);

    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, S, S);
    const sx = S / size;

    if (mode === "foveal" && fovealGlimpses && fovealGlimpses.length > 1) {
      const fixs = fovealGlimpses.slice(1);
      ctx.save();
      ctx.strokeStyle = "rgba(56, 189, 248, 0.85)";
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      fixs.forEach((g, i) => {
        const px = (g.x + 0.5) * sx;
        const py = (g.y + 0.5) * sx;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      fixs.forEach((g, i) => {
        const px = (g.x + 0.5) * sx;
        const py = (g.y + 0.5) * sx;
        const isLast = i === fixs.length - 1;
        ctx.beginPath();
        ctx.arc(px, py, isLast ? 4 : 2.2, 0, Math.PI * 2);
        ctx.fillStyle = isLast ? "#38bdf8" : "rgba(255,255,255,0.8)";
        ctx.fill();
        if (isLast) {
          ctx.beginPath();
          ctx.arc(px, py, 5.2 * sx, 0, Math.PI * 2);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      });
      if (nextTarget) {
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc((nextTarget.x + 0.5) * sx, (nextTarget.y + 0.5) * sx, 4.8 * sx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
      return;
    }

    if (probe) {
      const cx = (probe.x + 0.5) * sx;
      const cy = (probe.y + 0.5) * sx;
      const rf = 3.5 * sx;
      ctx.save();
      ctx.strokeStyle = mode === "raster" ? "#38bdf8" : "#22c55e";
      ctx.lineWidth = 1.6;
      ctx.setLineDash(mode === "raster" ? [] : [4, 3]);
      ctx.strokeRect(cx - rf, cy - rf, rf * 2, rf * 2);
      ctx.setLineDash([]);
      ctx.beginPath();
      ctx.arc(cx, cy, 4, 0, Math.PI * 2);
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 1.4;
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(cx, cy, 1.8, 0, Math.PI * 2);
      ctx.fillStyle = mode === "raster" ? "#38bdf8" : "#22c55e";
      ctx.fill();
      ctx.restore();
    }
  }, [bytes, size, channels, mode, probe, fovealGlimpses, nextTarget, observedMask]);

  const toPt = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * size);
    const y = Math.floor(((e.clientY - r.top) / r.height) * size);
    return { x: Math.max(0, Math.min(size - 1, x)), y: Math.max(0, Math.min(size - 1, y)) };
  };

  return (
    <canvas
      ref={cvRef}
      style={{
        width: 176,
        height: 176,
        borderRadius: 8,
        border: "1px solid var(--aether-color-border)",
        cursor: "crosshair",
        display: "block",
      }}
      onPointerDown={e => onClick(toPt(e))}
      role="img"
      aria-label="Official standard dataset image input"
    />
  );
}

/**
 * Interactive Image Classification Demo — Simple → Intermediate → Advanced:
 * Official CIFAR-10 RGB, Fashion-MNIST & MNIST datasets with real PyTorch Float32 / BitNet b1.58 models,
 * honest 1-Shot (Hold), Single-Pass Kernel Raster Scan, and Real Active-Vision Foveal Saccades.
 */
export function useClassifyDemo(initialNetwork?: string): LessonView {
  const validInit = CLASSIFY_NETWORKS.some(n => n.id === initialNetwork)
    ? (initialNetwork as ClassifyNetworkId)
    : "float-mlp";

  const [datasetId, setDatasetId] = useState<ClassifyDatasetId>("cifar10");
  const [networkId, setNetworkId] = useState<ClassifyNetworkId>(validInit);
  const [convModelId, setConvModelId] = useState<ConvModelId>("float-conv");
  const [sampleIdx, setSampleIdx] = useState(0);
  const [isCustomDrawing, setIsCustomDrawing] = useState(false);

  // Vision execution tier (Simple -> Intermediate -> Advanced)
  const [visionMode, setVisionMode] = useState<VisionMode>("oneshot");
  const [probe, setProbe] = useState<{ x: number; y: number } | null>(null);
  const [rasterRow, setRasterRow] = useState(32);
  const [rasterCol, setRasterCol] = useState(0);
  const [rasterRunning, setRasterRunning] = useState(false);

  // Tier 3 Active-Vision Foveal Session
  const [fovealRunning, setFovealRunning] = useState(false);
  const [fovealVer, setFovealVer] = useState(0);
  const fovealRef = useRef<ActiveFovealClassifySession | null>(null);

  // MNIST pixel pad buffer (28x28 floats in [0, 1])
  const [pixels, setPixels] = useState<number[]>(() => Array.from(CLASSIFY_DATASETS.mnist.samples[0].bytes, v => v / 255));
  const [load, setLoad] = useState<{ key: number; pixels: number[] | null }>(() => ({
    key: 1,
    pixels: Array.from(CLASSIFY_DATASETS.mnist.samples[0].bytes, v => v / 255),
  }));
  const [brush, setBrush] = useState(22);
  const [noise, setNoise] = useState(0);
  const [occludeBottom, setOccludeBottom] = useState(false);

  // Network canvas controls
  const [zoom, setZoom] = useState(1);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [showWires, setShowWires] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [weightThreshold, setWeightThreshold] = useState(0.15);
  const [colorMode, setColorMode] = useState<"trinary" | "heat">("trinary");

  // Live in-browser training state (for MNIST)
  const [liveMode, setLiveMode] = useState(false);
  const [trainRegime, setTrainRegime] = useState<WeightRegime>("bitnet-b158");
  const [trainLr, setTrainLr] = useState(0.03);
  const [training, setTraining] = useState(false);
  const [trainEpoch, setTrainEpoch] = useState(0);
  const [teachDigit, setTeachDigit] = useState(0);
  const [customSamples, setCustomSamples] = useState<TestSample[]>([]);
  const trainerRef = useRef<TrainableMLP>(null!);
  trainerRef.current ??= createLiveDigitTrainer(7);
  const trainLive = useRef({ trainRegime, trainLr, noise, occludeBottom, customSamples });
  trainLive.current = { trainRegime, trainLr, noise, occludeBottom, customSamples };

  const dataset = CLASSIFY_DATASETS[datasetId];
  const activeSample = dataset.samples[sampleIdx % dataset.samples.length];
  const currentRawBytes = useMemo(() => {
    if (datasetId !== "mnist") return activeSample.bytes;
    const out = new Uint8Array(784);
    for (let i = 0; i < 784; i++) out[i] = Math.round(Math.max(0, Math.min(1, pixels[i])) * 255);
    return out;
  }, [datasetId, activeSample, pixels]);

  const [report, setReport] = useState(() => runRealConvBenchmark("cifar10", "float-conv", 0, false));

  // Re-initialize Active Foveal Session when input/model changes
  useEffect(() => {
    fovealRef.current = new ActiveFovealClassifySession(datasetId, currentRawBytes, convModelId, networkId, noise, occludeBottom);
    setFovealRunning(false);
    setFovealVer(v => v + 1);
    setRasterRunning(false);
    setRasterRow(dataset.size);
    setRasterCol(0);
  }, [datasetId, currentRawBytes, convModelId, networkId, noise, occludeBottom, dataset.size]);

  // Mode 2 ticker: single-pass kernel raster sweep (left-to-right once, then stops!)
  useTicker(
    visionMode === "raster" && rasterRunning,
    22,
    () => {
      setRasterCol(c => {
        const nextC = c + 4;
        if (nextC < dataset.size) return nextC;
        setRasterRow(r => {
          const nextR = r + 3;
          if (nextR >= dataset.size) {
            setRasterRunning(false);
            return dataset.size;
          }
          return nextR;
        });
        return 0;
      });
    },
    () => {},
  );

  // Mode 3 ticker: real active-vision saccade loop (~2.5 glimpses/sec, auto-halts when confident!)
  useTicker(
    visionMode === "foveal" && fovealRunning && !liveMode,
    3,
    () => {
      const sess = fovealRef.current;
      if (!sess || sess.halted) {
        setFovealRunning(false);
        return;
      }
      sess.stepGlimpse();
      setFovealVer(v => v + 1);
      if (sess.halted) setFovealRunning(false);
    },
    () => {},
  );

  const trainStep = () => {
    const { trainRegime: reg, trainLr: lr, noise: n, occludeBottom: occ, customSamples: extra } = trainLive.current;
    const all = [...TEST_SAMPLES, ...extra];
    const xs = all.map(s => downsample14(perturbPixels(s.pixels, n * 0.5, occ, trainerRef.current.epoch + 1)));
    const ys = all.map(s => s.label);
    trainerRef.current.trainEpoch(xs, ys, { lr, rule: "adam", regime: reg, activation: "tanh" });
    setTrainEpoch(trainerRef.current.epoch);
    if (trainerRef.current.epoch % 4 === 0) {
      setReport(benchmarkLiveDigitTrainer(trainerRef.current, extra, n, occ, reg));
    }
  };
  useTicker(datasetId === "mnist" && liveMode && training, 14, trainStep, () => {});

  const startRasterPass = () => {
    setFovealRunning(false);
    setVisionMode("raster");
    setRasterRow(0);
    setRasterCol(0);
    setRasterRunning(true);
  };

  const startFovealVision = (autoPlay = true) => {
    setLiveMode(false);
    setRasterRunning(false);
    setVisionMode("foveal");
    fovealRef.current = new ActiveFovealClassifySession(datasetId, currentRawBytes, convModelId, networkId, noise, occludeBottom);
    setFovealVer(v => v + 1);
    setFovealRunning(autoPlay);
  };

  const stepOneFoveal = (forced?: { x: number; y: number }) => {
    setLiveMode(false);
    setVisionMode("foveal");
    setFovealRunning(false);
    if (!fovealRef.current) fovealRef.current = new ActiveFovealClassifySession(datasetId, currentRawBytes, convModelId, networkId, noise, occludeBottom);
    fovealRef.current.stepGlimpse(forced);
    setFovealVer(v => v + 1);
  };

  const rasterDone = visionMode === "raster" && rasterRow >= dataset.size;
  const activeCoord = useMemo(() => {
    if (visionMode === "raster") {
      return rasterDone ? { x: dataset.size - 1, y: dataset.size - 1 } : { x: Math.min(dataset.size - 1, rasterCol), y: Math.min(dataset.size - 1, rasterRow) };
    }
    return probe;
  }, [visionMode, rasterDone, rasterCol, rasterRow, probe, dataset.size]);

  const fovealSess = fovealRef.current;
  const useFoveal = visionMode === "foveal" && !liveMode && fovealSess !== null;

  const mnistInf = useMemo(() => {
    if (datasetId !== "mnist" || useFoveal) return null;
    return liveMode
      ? inferLiveDigitTrainer(trainerRef.current, pixels, noise, occludeBottom, trainRegime)
      : runClassifyInference(networkId, pixels, noise, occludeBottom, 0, 1);
  }, [datasetId, useFoveal, liveMode, networkId, pixels, noise, occludeBottom, trainEpoch, trainRegime]);

  const convInf = useMemo(() => {
    if (datasetId === "mnist" || useFoveal) return null;
    const lbl = visionMode === "raster"
      ? (rasterDone ? "HELD · 1-pass scan complete" : `KERNEL SCAN row ${rasterRow + 1}/${dataset.size}`)
      : activeCoord ? `HELD · probe (${activeCoord.x}, ${activeCoord.y})` : "HELD · 1-shot pass";
    return runRealConvClassify(datasetId, convModelId, activeSample.bytes, noise, occludeBottom, activeCoord, visionMode === "raster" && rasterRunning, 1, lbl);
  }, [datasetId, useFoveal, convModelId, activeSample, noise, occludeBottom, activeCoord, visionMode, rasterRunning, rasterDone, rasterRow, dataset.size]);

  const prediction = useFoveal ? fovealSess!.prediction : datasetId === "mnist" ? mnistInf!.prediction : convInf!.prediction;
  const confidence = useFoveal ? fovealSess!.confidence : datasetId === "mnist" ? mnistInf!.confidence : convInf!.confidence;
  const probs = useFoveal ? fovealSess!.probs : datasetId === "mnist" ? mnistInf!.probs : convInf!.probs;
  const sparsity = useFoveal ? fovealSess!.sparsity : datasetId === "mnist" ? mnistInf!.sparsity : convInf!.sparsity;
  const snapshot = useFoveal ? fovealSess!.snapshot : datasetId === "mnist" ? mnistInf!.snapshot : convInf!.snapshot;

  const displayBytes = useMemo(() => {
    if (useFoveal) return fovealSess!.workingBytes;
    if (datasetId !== "mnist") return convInf!.effectiveBytes;
    const arr = new Uint8Array(784);
    const ep = mnistInf!.effectivePixels;
    for (let i = 0; i < 784; i++) arr[i] = Math.round(Math.max(0, Math.min(1, ep[i])) * 255);
    return arr;
  }, [useFoveal, fovealSess, fovealVer, datasetId, convInf, mnistInf]);

  const groundTruthIdx = datasetId === "mnist" && isCustomDrawing ? null : activeSample.label;
  const groundTruthLabel = groundTruthIdx !== null ? dataset.labels[groundTruthIdx] : "Custom drawing";
  const predLabel = dataset.labels[prediction] ?? `${prediction}`;
  const isCorrect = groundTruthIdx === null ? null : prediction === groundTruthIdx;

  const runSuite = (dsId = datasetId, netId = networkId, cId = convModelId, nVal = noise, occ = occludeBottom, isLive = liveMode) => {
    if (dsId === "mnist") {
      if (isLive) setReport(benchmarkLiveDigitTrainer(trainerRef.current, customSamples, nVal, occ, trainRegime));
      else setReport(runClassifyBenchmark(netId, nVal, occ));
    } else {
      setReport(runRealConvBenchmark(dsId, cId, nVal, occ));
    }
  };

  const switchDataset = (nextDs: ClassifyDatasetId) => {
    setDatasetId(nextDs);
    setSampleIdx(0);
    setIsCustomDrawing(false);
    setTraining(false);
    setLiveMode(false);
    setPicked(null);
    setProbe(null);
    setVisionMode("oneshot");
    if (nextDs === "mnist") {
      const px = Array.from(CLASSIFY_DATASETS.mnist.samples[0].bytes, v => v / 255);
      setPixels(px);
      setLoad(l => ({ key: l.key + 1, pixels: px }));
    }
    runSuite(nextDs, networkId, convModelId, noise, occludeBottom, false);
  };

  const pickSample = (idx: number) => {
    const wrapped = ((idx % dataset.samples.length) + dataset.samples.length) % dataset.samples.length;
    setSampleIdx(wrapped);
    setIsCustomDrawing(false);
    if (datasetId === "mnist") {
      const px = Array.from(dataset.samples[wrapped].bytes, v => v / 255);
      setPixels(px);
      setLoad(l => ({ key: l.key + 1, pixels: px }));
    }
  };

  const clearPad = () => {
    setIsCustomDrawing(true);
    setLoad(l => ({ key: l.key + 1, pixels: null }));
    setPixels(Array(784).fill(0));
  };

  const resetTrainer = (nextRegime = trainRegime) => {
    setTraining(false);
    setTrainRegime(nextRegime);
    trainerRef.current = createLiveDigitTrainer(Math.floor(Math.random() * 999) + 1);
    setTrainEpoch(0);
    setLiveMode(true);
    setDatasetId("mnist");
    setVisionMode("oneshot");
    setReport(benchmarkLiveDigitTrainer(trainerRef.current, customSamples, noise, occludeBottom, nextRegime));
  };

  const teachCurrentDrawing = () => {
    if (pixels.every(v => v === 0)) return;
    const added: TestSample = { id: `custom-${Date.now()}`, label: teachDigit, pixels: pixels.slice() };
    const nextExtra = [...customSamples, added];
    setCustomSamples(nextExtra);
    setLiveMode(true);
    const feat = downsample14(pixels);
    for (let k = 0; k < 6; k++) {
      trainerRef.current.trainEpoch([feat], [teachDigit], { lr: trainLr, rule: "adam", regime: trainRegime, activation: "tanh" });
    }
    setTrainEpoch(trainerRef.current.epoch);
    setReport(benchmarkLiveDigitTrainer(trainerRef.current, nextExtra, noise, occludeBottom, trainRegime));
  };

  const exportLiveNet = (download = true) => {
    const data = trainerRef.current.exportJSON(
      `AetherLab-Digits-${trainRegime}`,
      { lr: trainLr, rule: "adam", regime: trainRegime, activation: "tanh" },
      report.accuracy,
      trainerRef.current.history[trainerRef.current.history.length - 1]?.loss ?? 0,
    );
    saveTrainedModel(data, "classify", "mnist");
    if (download) downloadTrainedNetwork(data, `aether-digits-${trainRegime}-ep${trainEpoch}.json`);
  };

  const mnistNet = CLASSIFY_NETWORKS.find(n => n.id === networkId) ?? CLASSIFY_NETWORKS[0];
  const convMeta = CONV_MODELS_META[datasetId].find(m => m.id === convModelId) ?? CONV_MODELS_META[datasetId][0];
  const activeModelName =
    datasetId === "mnist"
      ? liveMode ? `Live (${trainRegime} · ep ${trainEpoch})` : mnistNet.short
      : convMeta?.short ?? "ConvNet";
  const activeMemory =
    datasetId === "mnist"
      ? liveMode ? (trainRegime === "float32" ? "17 KB" : "1.1 KB") : mnistNet.memoryKB
      : convMeta?.memoryKB ?? "17 KB";

  const pickedLayer = picked ? snapshot.layers[picked.layer] : null;
  const pickedVal = pickedLayer && picked ? pickedLayer.activations[picked.index] : null;
  const incomingWeights = datasetId === "mnist" && !useFoveal && picked && mnistInf?.selectedWeights ? mnistInf.selectedWeights(picked.layer, picked.index) : null;

  // Order MNIST architectures cleanly from Simple -> Advanced in the sidebar
  const orderedMnistNets = [...CLASSIFY_NETWORKS].reverse();

  return {
    passed: report.accuracy >= 0.65,
    tabs: [
      {
        id: "demo",
        label: "Classification",
        groups: [
          {
            id: "dataset",
            label: "Standard Datasets",
            tools: [
              { id: "ds-cifar10", label: "CIFAR-10 RGB", icon: <AetherIcon name="image" />, active: datasetId === "cifar10" },
              { id: "ds-fashion", label: "Fashion-MNIST", icon: <AetherIcon name="grid-2" />, active: datasetId === "fashion" },
              { id: "ds-mnist", label: "MNIST + Draw", icon: <AetherIcon name="sketch" />, active: datasetId === "mnist" },
            ],
          },
          {
            id: "vision-tier",
            label: "Vision Mode (Simple → Advanced)",
            tools: [
              { id: "mode-oneshot", label: "1. One-Shot (Hold)", icon: <AetherIcon name="grid-2" />, active: visionMode === "oneshot" },
              { id: "mode-raster", label: "2. 1-Pass Kernel Scan", icon: <AetherIcon name="play" />, active: visionMode === "raster" },
              { id: "mode-foveal", label: "3. Active Foveal Eye", icon: <AetherIcon name="target" />, active: visionMode === "foveal" },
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
        { id: "mode-foveal", label: "Active Foveal Eye", icon: <AetherIcon name="target" />, pressed: visionMode === "foveal" },
        { id: "zoom-in", label: "Zoom in network", icon: <AetherIcon name="zoom-in" /> },
        { id: "zoom-out", label: "Zoom out network", icon: <AetherIcon name="zoom-out" /> },
        { id: "zoom-fit", label: "Fit network", icon: <AetherIcon name="fit" /> },
      ],
    },
    windows: [
      {
        id: "foveal-curve",
        title: "Active Vision: Confidence vs. Glimpses",
        icon: <AetherIcon name="target" />,
        width: 370,
        open: false,
        content: fovealSess && fovealSess.glimpses.length > 1 ? (
          <MultiCurveChart
            xLabel="Foveal Glimpse #"
            yRange={[0, 1]}
            series={[
              { label: "Top Confidence", values: fovealSess.glimpses.map(g => g.confidence), color: "var(--aether-color-ok)" },
              { label: "% Pixels Observed", values: fovealSess.glimpses.map(g => g.observedFrac), color: "var(--aether-color-accent)" },
            ]}
          />
        ) : (
          <p className="lab-note">Switch to “3. Active Foveal Eye” to see confidence climb as high-res 11×11 glimpses accumulate from blurry peripheral vision.</p>
        ),
      },
      {
        id: "curves",
        title: "Live Training Loss & Accuracy",
        icon: <AetherIcon name="waveform" />,
        width: 370,
        open: false,
        content: trainerRef.current.history.length > 0 ? (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(2.4, ...trainerRef.current.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: trainerRef.current.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Accuracy", values: trainerRef.current.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ) : (
          <p className="lab-note">Switch to MNIST + Live Training to watch real Loss and Accuracy curves update every epoch.</p>
        ),
      },
      {
        id: "confusion",
        title: "10×10 Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 430,
        open: false,
        content: (
          <ConfusionMatrixChart
            title={`${dataset.short} confusion matrix`}
            labels={report.labels}
            matrix={report.confusionMatrix}
            onCellPick={trueCls => {
              const found = dataset.samples.findIndex(s => s.label === trueCls);
              if (found >= 0) pickSample(found);
            }}
          />
        ),
      },
      {
        id: "per-class",
        title: "Per-Class Accuracy",
        icon: <AetherIcon name="chart-bars" />,
        width: 360,
        open: false,
        content: <PerClassBarsChart items={report.perClass} meanLabel={`Mean ${dataset.short} accuracy`} />,
      },
      {
        id: "compare",
        title: "Model Comparison Leaderboard",
        icon: <AetherIcon name="compare" />,
        width: 380,
        open: false,
        content: (
          <ModelComparisonChart
            rows={report.modelComparison}
            activeId={datasetId === "mnist" ? (liveMode ? "live-trained" : networkId) : convModelId}
            metricLabel={`${dataset.short} held-out test accuracy`}
            onPick={id => {
              if (datasetId === "mnist") {
                if (id === "live-trained") setLiveMode(true);
                else { setLiveMode(false); setNetworkId(id as ClassifyNetworkId); runSuite("mnist", id as ClassifyNetworkId, convModelId, noise, occludeBottom, false); }
              } else {
                setConvModelId(id as ConvModelId);
                runSuite(datasetId, networkId, id as ConvModelId, noise, occludeBottom, false);
              }
            }}
          />
        ),
      },
      {
        id: "firing",
        title: "Layer Firing & Sparsity",
        icon: <AetherIcon name="layers" />,
        width: 360,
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
      if (id === "ds-cifar10") { switchDataset("cifar10"); return "Loaded official CIFAR-10 32×32 RGB test photos + trained 2D ConvNets."; }
      if (id === "ds-fashion") { switchDataset("fashion"); return "Loaded official Fashion-MNIST 28×28 test set + trained 2D ConvNets."; }
      if (id === "ds-mnist") { switchDataset("mnist"); return "Loaded official MNIST test digits + drawing pad."; }
      if (id === "mode-oneshot") { setRasterRunning(false); setFovealRunning(false); setVisionMode("oneshot"); return "Mode 1 (One-Shot Hold): full image evaluated once and held steady."; }
      if (id === "mode-raster") { startRasterPass(); return "Mode 2 (1-Pass Kernel Scan): sweeping receptive field once left-to-right, then stopping."; }
      if (id === "mode-foveal") { startFovealVision(true); return "Mode 3 (Active Foveal Eye): starting from blurry peripheral vision and actively gathering glimpses!"; }
      if (id === "next-sample") { pickSample(sampleIdx + 1); return ""; }
      if (id === "clear") { clearPad(); return ""; }
      if (id === "occlude") {
        const next = !occludeBottom;
        setOccludeBottom(next);
        runSuite(datasetId, networkId, convModelId, noise, next, liveMode);
        return next ? "Bottom 50% occluded." : "Occlusion removed.";
      }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") {
        return report.accuracy >= 0.65
          ? `Passed: ${activeModelName} achieved ${(report.accuracy * 100).toFixed(1)}% accuracy on ${dataset.short}.`
          : `${activeModelName} scored ${(report.accuracy * 100).toFixed(1)}% on ${dataset.short}.`;
      }
    },
    center: (workspace, notice) => (
      <div className="demo-stage">
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={report.accuracy >= 0.65} aria-label="Classification challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>From One-Shot ConvNet to Active Foveal Recognition</strong>
                <span className="lab-step">{report.accuracy >= 0.65 ? "Passed" : "Target ≥ 65% suite acc"}</span>
              </div>
              <p>Compare One-Shot full-frame ConvNets vs. 1-Pass Kernel Scan vs. <b>3. Active Foveal Eye</b> across real CIFAR-10, Fashion-MNIST, and MNIST held-out test images.</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={report.accuracy} aria-label="Test suite accuracy" />
              <span>{activeModelName}: {(report.accuracy * 100).toFixed(1)}%</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Mode <b>{VISION_MODES.find(v => v.id === visionMode)?.short}</b></span>
          <span className="demo-chip">Dataset <b>{dataset.short}</b></span>
          <span className="demo-chip">Ground Truth <b>{groundTruthLabel}</b></span>
          <span className="demo-chip" data-tone={isCorrect === false ? "err" : "ok"}>
            Pred <b>{predLabel}</b> ({Math.round(confidence * 100)}%)
          </span>
          {useFoveal && fovealSess ? (
            <span className="demo-chip">Glimpse <b>{fovealSess.glimpses.length - 1}/{fovealSess.maxGlimpses}</b> ({Math.round(fovealSess.observedFraction() * 100)}% px)</span>
          ) : (
            <span className="demo-chip">Suite Acc <b>{(report.accuracy * 100).toFixed(1)}%</b></span>
          )}
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>{dataset.short} ({dataset.size}×{dataset.size})</strong>
              <div className="bio-row">
                <Button primary={visionMode === "oneshot"} onClick={() => { setRasterRunning(false); setFovealRunning(false); setVisionMode("oneshot"); }}>1-Shot</Button>
                <Button primary={visionMode === "raster"} onClick={startRasterPass}>Kernel Scan</Button>
                <Button primary={visionMode === "foveal"} onClick={() => startFovealVision(true)}>Active Eye</Button>
                <Button onClick={() => pickSample(sampleIdx + 1)}>Next →</Button>
              </div>
            </div>

            <div style={{ display: "flex", alignItems: "center", justifyContent: "center", gap: 14, flexWrap: "wrap", padding: "6px 0" }}>
              {datasetId === "mnist" && !useFoveal ? (
                <>
                  <DigitPad
                    brush={brush}
                    load={load}
                    onInput={next => {
                      setIsCustomDrawing(true);
                      setPixels(next);
                    }}
                  />
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
                    <RawDatasetViewport
                      bytes={displayBytes}
                      size={28}
                      channels={1}
                      mode={visionMode}
                      probe={activeCoord}
                      onClick={pt => { setRasterRunning(false); setVisionMode("oneshot"); setProbe(pt); }}
                    />
                    <small className="lab-dim">
                      {occludeBottom && mnistNet.hasL6Healing && !liveMode ? "L6 healed input" : "Network input (click to probe)"}
                    </small>
                  </div>
                </>
              ) : (
                <>
                  <div style={{ display: "flex", flexDirection: "column", alignItems: "center", gap: 6 }}>
                    <RawDatasetViewport
                      bytes={displayBytes}
                      size={dataset.size}
                      channels={dataset.channels}
                      mode={visionMode}
                      probe={activeCoord}
                      fovealGlimpses={useFoveal ? fovealSess?.glimpses : undefined}
                      nextTarget={useFoveal && fovealSess && !fovealSess.halted ? fovealSess.nextTarget : null}
                      observedMask={useFoveal ? fovealSess?.observedMask : null}
                      onClick={pt => {
                        if (visionMode === "foveal") stepOneFoveal(pt);
                        else { setRasterRunning(false); setVisionMode("oneshot"); setProbe(pt); }
                      }}
                    />
                    <small className="lab-dim">
                      {useFoveal && fovealSess
                        ? `Foveal view: ${Math.round(fovealSess.observedFraction() * 100)}% high-res seen (click to aim)`
                        : `Raw ${dataset.size}×${dataset.size} (click to probe Conv channels)`}
                    </small>
                  </div>

                  <div className="sim-card" data-tone={isCorrect ? "ok" : "err"} style={{ cursor: "default", minWidth: 168 }}>
                    <strong>Ground Truth vs. Pred</strong>
                    <small>{activeSample.id}</small>
                    <div style={{ fontSize: 13, marginTop: 4 }}>GT: <b>{groundTruthLabel}</b></div>
                    <div style={{ fontSize: 13 }}>Pred: <b>{predLabel}</b> ({(confidence * 100).toFixed(1)}%)</div>
                    <small style={{ marginTop: 4 }}>
                      {isCorrect ? "✓ Exact match on unseen test image" : "✗ Real misclassification"}
                    </small>
                    {useFoveal && fovealSess && (
                      <div className="bio-row" style={{ marginTop: 6 }}>
                        <Button primary onClick={() => { if (fovealSess.halted) startFovealVision(true); else setFovealRunning(r => !r); }}>
                          {fovealSess.halted ? "Restart" : fovealRunning ? "Pause" : "Play"}
                        </Button>
                        <Button disabled={fovealSess.halted} onClick={() => stepOneFoveal()}>+1</Button>
                      </div>
                    )}
                    {visionMode === "raster" && (
                      <div className="bio-row" style={{ marginTop: 6 }}>
                        <Button primary onClick={startRasterPass}>{rasterDone ? "Replay 1-Pass" : "Restart"}</Button>
                      </div>
                    )}
                  </div>
                </>
              )}
            </div>

            <PerClassBarsChart
              meanLabel="Top-4 predicted class probabilities"
              items={probs
                .map((p, idx) => ({ label: dataset.labels[idx] ?? `${idx}`, value: p }))
                .sort((a, b) => b.value - a.value)
                .slice(0, 4)}
            />
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Real Neural Weights &amp; Firing · {activeModelName}</strong>
              <span>
                {visionMode === "foveal"
                  ? "Real active-vision foveal update"
                  : visionMode === "raster"
                    ? "Single-pass kernel sweep"
                    : "Static 1-shot hold · click image to probe"}
              </span>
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
        <div className="rp-tab-head">Honest Architecture &amp; Neuron Inspector</div>
        <FieldRow label="Vision mode"><span>{VISION_MODES.find(v => v.id === visionMode)?.label}</span></FieldRow>
        <p className="rp-desc">{VISION_MODES.find(v => v.id === visionMode)?.desc}</p>
        {pickedLayer && picked && pickedVal !== null ? (
          <>
            <FieldRow label="Selected neuron"><span>{pickedLayer.name} · #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Activation"><span>{pickedVal.toFixed(3)}</span></FieldRow>
            <FieldRow label="Format"><span>{pickedLayer.weightFormat ?? activeModelName}</span></FieldRow>
            {incomingWeights && (
              <>
                <p className="rp-desc">{picked.layer === 1 ? `Incoming ${liveMode ? "14×14" : "28×28"} receptive field weights:` : `Incoming ${incomingWeights.length} synaptic weights:`}</p>
                <WeightMap weights={incomingWeights} cols={picked.layer === 1 ? (liveMode ? 14 : 28) : incomingWeights.length} />
              </>
            )}
          </>
        ) : (
          <>
            <FieldRow label="Dataset"><span>{dataset.name}</span></FieldRow>
            <FieldRow label="Ground truth"><span>{groundTruthLabel}</span></FieldRow>
            <FieldRow label="Model prediction"><span>{predLabel} ({(confidence * 100).toFixed(1)}%)</span></FieldRow>
            <FieldRow label="Footprint"><span>{activeMemory}</span></FieldRow>
            {convMeta && datasetId !== "mnist" && (
              <FieldRow label="Official 10k test"><span>{(convMeta.officialTestAcc * 100).toFixed(2)}%</span></FieldRow>
            )}
            <FieldRow label="Silent 0 sparsity"><span>{(sparsity * 100).toFixed(1)}%</span></FieldRow>
          </>
        )}
      </div>
    ),
    properties: (
      <div className="rp-panel">
        <div className="rp-tab-head">Progression: Simple → Advanced</div>

        <div className="rp-sec">
          <span className="rp-sec-title">1. Vision Execution Mode (Simple → Advanced)</span>
          {VISION_MODES.map(vm => (
            <Button
              key={vm.id}
              primary={visionMode === vm.id}
              onClick={() => {
                if (vm.id === "oneshot") { setRasterRunning(false); setFovealRunning(false); setVisionMode("oneshot"); }
                else if (vm.id === "raster") startRasterPass();
                else startFovealVision(true);
              }}
            >
              {vm.label}
            </Button>
          ))}
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">2. Official Standard Dataset</span>
          <div className="rp-grid-3">
            <Button primary={datasetId === "mnist"} onClick={() => switchDataset("mnist")}>MNIST</Button>
            <Button primary={datasetId === "fashion"} onClick={() => switchDataset("fashion")}>Fashion</Button>
            <Button primary={datasetId === "cifar10"} onClick={() => switchDataset("cifar10")}>CIFAR-10</Button>
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">3. Architecture Tier (Simple → Advanced)</span>
          {datasetId === "mnist" ? (
            <div className="demo-net-picker">
              {orderedMnistNets.map((n, i) => (
                <button
                  key={n.id}
                  type="button"
                  className="demo-net-opt"
                  data-on={!liveMode && n.id === networkId}
                  onClick={() => { setLiveMode(false); setTraining(false); setNetworkId(n.id); setPicked(null); runSuite("mnist", n.id, convModelId, noise, occludeBottom, false); }}
                >
                  <span>{i + 1}. {n.short}</span>
                  <small>{n.memoryKB}</small>
                </button>
              ))}
              <button
                type="button"
                className="demo-net-opt"
                data-on={liveMode}
                onClick={() => { setLiveMode(true); setVisionMode("oneshot"); setPicked(null); runSuite("mnist", networkId, convModelId, noise, occludeBottom, true); }}
              >
                <span>6. Live-Trained ({trainRegime})</span>
                <small>ep {trainEpoch}</small>
              </button>
            </div>
          ) : (
            <div className="demo-net-picker">
              {CONV_MODELS_META[datasetId].map((m, i) => (
                <button
                  key={m.id}
                  type="button"
                  className="demo-net-opt"
                  data-on={convModelId === m.id}
                  onClick={() => { setConvModelId(m.id); setPicked(null); runSuite(datasetId, networkId, m.id, noise, occludeBottom, false); }}
                >
                  <span>{i + 1}. {m.short}</span>
                  <small>{m.memoryKB} · {(m.officialTestAcc * 100).toFixed(0)}%</small>
                </button>
              ))}
            </div>
          )}
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">4. Pick Test Class ({dataset.samples.length} official samples)</span>
          <div className="demo-sample-strip">
            {dataset.labels.map((lbl, c) => (
              <button
                key={lbl}
                type="button"
                className="demo-sample-btn"
                title={lbl}
                data-on={!isCustomDrawing && activeSample.label === c}
                onClick={() => {
                  const idx = dataset.samples.findIndex(s => s.label === c);
                  if (idx >= 0) pickSample(idx);
                }}
              >
                {datasetId === "mnist" ? lbl : lbl.slice(0, 3)}
              </button>
            ))}
          </div>
          <Checkbox
            label="Occlude bottom 50%"
            checked={occludeBottom}
            onChange={e => { setOccludeBottom(e.target.checked); runSuite(datasetId, networkId, convModelId, noise, e.target.checked, liveMode); }}
          />
          <FieldRow label={`Input noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Input noise" value={noise} onChange={v => { setNoise(v); runSuite(datasetId, networkId, convModelId, v, occludeBottom, liveMode); }} min={0} max={0.5} step={0.05} /></FieldRow>
        </div>

        {datasetId === "mnist" && (
          <div className="rp-sec">
            <span className="rp-sec-title">5. Live In-Browser MNIST Training</span>
            <div className="rp-grid-2">
              <Button primary onClick={() => { setLiveMode(true); setVisionMode("oneshot"); setTraining(t => !t); }}>
                {training ? "Pause train" : trainEpoch > 0 ? "Resume train" : "Train from scratch"}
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
            {liveMode && <TrainingSparkline history={trainerRef.current.history} />}
            <div className="rp-grid-2">
              <Button onClick={teachCurrentDrawing}>Teach pad as {teachDigit}</Button>
              <Button onClick={() => setTeachDigit(d => (d + 1) % 10)}>Label: {teachDigit} ↻</Button>
            </div>
            <FieldRow label={`Learning rate: ${trainLr.toFixed(3)}`}><Slider ariaLabel="Training learning rate" value={trainLr} onChange={setTrainLr} min={0.005} max={0.12} step={0.005} /></FieldRow>
          </div>
        )}
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Pad Settings</div>
        {datasetId === "mnist" && (
          <FieldRow label={`Drawing brush: ${brush} px`}><Slider ariaLabel="Brush size" value={brush} onChange={v => setBrush(Math.round(v))} min={10} max={36} step={1} /></FieldRow>
        )}
        <FieldRow label="Connections"><Checkbox label="Show real learned weight edges" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
        <FieldRow label="Labels"><Checkbox label="Show class labels" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /></FieldRow>
        <FieldRow label={`Edge cutoff: ${weightThreshold.toFixed(2)}`}><Slider ariaLabel="Edge cutoff" value={weightThreshold} onChange={setWeightThreshold} min={0} max={0.8} step={0.05} /></FieldRow>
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
          <FieldRow label="Suite accuracy"><span>{(report.accuracy * 100).toFixed(1)}% ({report.totalSamples} samples)</span></FieldRow>
          <FieldRow label="Mean confidence"><span>{(report.meanConfidence * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="Mean sparsity"><span>{(report.meanSparsity * 100).toFixed(1)}% silent</span></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {[
              { id: "foveal-curve", label: "Active Vision: Confidence vs. Glimpses", icon: "target" as const },
              { id: "curves", label: "Live Training Loss & Accuracy", icon: "waveform" as const },
              { id: "confusion", label: "10×10 Confusion Matrix", icon: "grid-2" as const },
              { id: "per-class", label: "Per-Class Accuracy", icon: "chart-bars" as const },
              { id: "compare", label: "Model Comparison", icon: "compare" as const },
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
    code:
      visionMode === "foveal"
        ? `# Tier 3: Active-Vision Foveal Saccade Classifier (${dataset.short})
working_img = peripheral_gist(raw_img)        # 0% high-res observed
for t in range(max_glimpses):
    probs = real_convnet(working_img)         # real PyTorch ConvNet pass
    if probs.max() >= 0.93: break             # auto-halt when confident
    gx, gy = pick_salient_unobserved(working_img)
    working_img[fovea_11x11(gx, gy)] = raw_img[fovea_11x11(gx, gy)]`
        : `# Tier ${visionMode === "raster" ? "2: Single-Pass Kernel Raster" : "1: One-Shot Full-Frame"} (${dataset.short})
# Model: ${activeModelName} (${activeMemory})
logits = real_model(raw_image)                # GT=${groundTruthLabel}, Pred=${predLabel} (${Math.round(confidence * 100)}%)`,
  };
}
