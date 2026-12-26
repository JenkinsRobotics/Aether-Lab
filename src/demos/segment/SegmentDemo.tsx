import { useEffect, useMemo, useRef, useState, type PointerEvent } from "react";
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
import { useTicker } from "../../kit/useTicker";
import { saveTrainedModel } from "../../train/savedModels";
import { TrainingSparkline } from "../../train/TrainingSparkline";
import { downloadTrainedNetwork, type TrainableMLP, type WeightRegime } from "../../train/trainerEngine";
import {
  ActiveFovealSegSession,
  REAL_PET_SCENES,
  SEGMENT_NETWORKS,
  SEG_H,
  SEG_W,
  buildConvSnapshotAtGaze,
  createLiveSegmentTrainer,
  getSegmentScene,
  inferLiveSegmentTrainer,
  runRealConvSegmentation,
  trainSegmentStep,
  type FovealGlimpseRecord,
  type SegmentNetworkId,
  type SegmentScene,
} from "./segmentEngine";
import "../demos.css";

type VisionMode = "oneshot" | "raster" | "foveal";
type ThirdPanelMode = "pred" | "error" | "entropy" | "blend";

const VISION_MODES: { id: VisionMode; label: string; short: string; desc: string }[] = [
  { id: "oneshot", label: "1. One-Shot (Hold)", short: "1-Shot", desc: "Full 48×48 pass once, then holds steady. Click/hover any pixel to probe real conv channels." },
  { id: "raster", label: "2. 1-Pass Kernel Scan", short: "Kernel Scan", desc: "Sweeps a receptive field left-to-right, top-to-bottom once, painting Pred progressively, then stops." },
  { id: "foveal", label: "3. Active Foveal Vision", short: "Active Eye", desc: "Starts from blurry 6×6 peripheral gist (0% high-res), computes real Shannon entropy, jumps its 11×11 fovea to uncertain contours, and auto-halts." },
];

const THIRD_MODES: { id: ThirdPanelMode; label: string }[] = [
  { id: "pred", label: "Model Pred" },
  { id: "error", label: "Error Map" },
  { id: "entropy", label: "Uncertainty H" },
  { id: "blend", label: "Alpha Blend" },
];

/** Renders a single 48×48 tile with honest mode-specific overlays (manual probe, single-pass raster cursor, or real active foveal saccade path). */
function SegTileCanvas({
  title,
  badge,
  rgb,
  mode,
  probe,
  fovealGlimpses,
  nextTarget,
  observedMask,
  showFoveaMask,
  onHover,
  onClick,
}: {
  title: string;
  badge?: string;
  rgb: Uint8ClampedArray;
  mode: VisionMode;
  probe: { x: number; y: number };
  fovealGlimpses?: readonly FovealGlimpseRecord[];
  nextTarget?: { x: number; y: number } | null;
  observedMask?: Uint8Array | null;
  showFoveaMask?: boolean;
  onHover: (pt: { x: number; y: number }) => void;
  onClick: (pt: { x: number; y: number }) => void;
}) {
  const cvRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const cv = cvRef.current;
    if (!cv) return;
    const S = 192;
    cv.width = S;
    cv.height = S;
    const ctx = cv.getContext("2d")!;

    const off = document.createElement("canvas");
    off.width = SEG_W;
    off.height = SEG_H;
    const octx = off.getContext("2d")!;
    const img = octx.createImageData(SEG_W, SEG_H);
    for (let i = 0; i < SEG_W * SEG_H; i++) {
      // In Active Foveal mode on the Raw tile, subtly dim unobserved peripheral pixels so observed sharp spots pop clearly
      const dim = showFoveaMask && observedMask && !observedMask[i] ? 0.62 : 1.0;
      img.data[i * 4] = Math.round(rgb[i * 3] * dim);
      img.data[i * 4 + 1] = Math.round(rgb[i * 3 + 1] * dim);
      img.data[i * 4 + 2] = Math.round(rgb[i * 3 + 2] * dim);
      img.data[i * 4 + 3] = 255;
    }
    octx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(off, 0, 0, S, S);

    const sx = S / SEG_W;
    const sy = S / SEG_H;

    // Mode 3: Real Active-Vision saccade path (fixations 1..k + dashed jump line to next uncertainty target)
    if (mode === "foveal" && fovealGlimpses && fovealGlimpses.length > 1) {
      ctx.save();
      const fixs = fovealGlimpses.slice(1);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.82)";
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      fixs.forEach((g, idx) => {
        const px = (g.x + 0.5) * sx;
        const py = (g.y + 0.5) * sy;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();

      // Past fixation dots
      fixs.forEach((g, idx) => {
        const px = (g.x + 0.5) * sx;
        const py = (g.y + 0.5) * sy;
        const isLast = idx === fixs.length - 1;
        ctx.beginPath();
        ctx.arc(px, py, isLast ? 4 : 2.3, 0, Math.PI * 2);
        ctx.fillStyle = isLast ? "#38bdf8" : "rgba(255,255,255,0.75)";
        ctx.fill();
        if (isLast) {
          ctx.strokeStyle = "#ffffff";
          ctx.lineWidth = 1.5;
          ctx.stroke();
          // Circular 11x11 foveal aperture around current fixation
          ctx.beginPath();
          ctx.arc(px, py, 5.5 * sx, 0, Math.PI * 2);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.6;
          ctx.stroke();
        }
      });

      // Next planned uncertainty target (subtle amber dashed circle)
      if (nextTarget) {
        const nx = (nextTarget.x + 0.5) * sx;
        const ny = (nextTarget.y + 0.5) * sy;
        ctx.setLineDash([3, 3]);
        ctx.strokeStyle = "rgba(245, 158, 11, 0.85)";
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.arc(nx, ny, 5 * sx, 0, Math.PI * 2);
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.restore();
      return;
    }

    // Mode 1 (Manual Probe) or Mode 2 (1-Pass Kernel Raster Window)
    const cx = (probe.x + 0.5) * sx;
    const cy = (probe.y + 0.5) * sy;
    const rf = (mode === "raster" ? 4.0 : 3.5) * sx;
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
  }, [rgb, mode, probe, fovealGlimpses, nextTarget, observedMask, showFoveaMask]);

  const toCell = (e: PointerEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = Math.floor(((e.clientX - r.left) / r.width) * SEG_W);
    const y = Math.floor(((e.clientY - r.top) / r.height) * SEG_H);
    return { x: Math.max(0, Math.min(SEG_W - 1, x)), y: Math.max(0, Math.min(SEG_H - 1, y)) };
  };

  return (
    <div style={{ display: "flex", flexDirection: "column", gap: 4, minWidth: 0, alignItems: "center" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", width: "100%", fontSize: 11 }}>
        <strong>{title}</strong>
        {badge && <span style={{ fontFamily: "var(--aether-font-mono)", fontSize: 10, color: "var(--aether-color-text-dim)" }}>{badge}</span>}
      </div>
      <canvas
        ref={cvRef}
        style={{
          width: "100%",
          aspectRatio: "1 / 1",
          borderRadius: 7,
          border: "1px solid var(--aether-color-border)",
          cursor: "crosshair",
          display: "block",
        }}
        onPointerMove={e => { if (mode === "oneshot") onHover(toCell(e)); }}
        onPointerDown={e => onClick(toCell(e))}
        role="img"
        aria-label={`${title} viewport`}
      />
    </div>
  );
}

function makeMaskRgb(scene: SegmentScene, mask: Uint8Array, rasterLimit = SEG_W * SEG_H): Uint8ClampedArray {
  const out = new Uint8ClampedArray(SEG_W * SEG_H * 3);
  for (let i = 0; i < SEG_W * SEG_H; i++) {
    if (i >= rasterLimit) {
      out[i * 3] = 15; out[i * 3 + 1] = 23; out[i * 3 + 2] = 42;
      continue;
    }
    const c = scene.classes[mask[i]]?.rgb ?? [100, 100, 100];
    out[i * 3] = c[0]; out[i * 3 + 1] = c[1]; out[i * 3 + 2] = c[2];
  }
  return out;
}

function makeErrorRgb(inputRgb: Uint8ClampedArray, gt: Uint8Array, pred: Uint8Array, rasterLimit = SEG_W * SEG_H): Uint8ClampedArray {
  const out = new Uint8ClampedArray(SEG_W * SEG_H * 3);
  for (let i = 0; i < SEG_W * SEG_H; i++) {
    if (i >= rasterLimit) { out[i * 3] = 15; out[i * 3 + 1] = 23; out[i * 3 + 2] = 42; continue; }
    const ok = pred[i] === gt[i];
    out[i * 3] = ok ? Math.round(inputRgb[i * 3] * 0.45 + 18) : 239;
    out[i * 3 + 1] = ok ? Math.round(inputRgb[i * 3 + 1] * 0.55 + 95) : 68;
    out[i * 3 + 2] = ok ? Math.round(inputRgb[i * 3 + 2] * 0.45 + 45) : 68;
  }
  return out;
}

function makeEntropyRgb(probs: Float32Array, numClasses: number): Uint8ClampedArray {
  const out = new Uint8ClampedArray(SEG_W * SEG_H * 3);
  const invLog = 1 / Math.log(Math.max(2, numClasses));
  for (let i = 0; i < SEG_W * SEG_H; i++) {
    let h = 0;
    const base = i * numClasses;
    for (let c = 0; c < numClasses; c++) {
      const p = Math.max(1e-6, probs[base + c]);
      h -= p * Math.log(p);
    }
    const u = Math.max(0, Math.min(1, h * invLog));
    // Dark navy (certain) -> bright cyan -> hot amber/red (high boundary uncertainty)
    out[i * 3] = Math.round(18 + u * 235);
    out[i * 3 + 1] = Math.round(28 + Math.sin(u * Math.PI) * 185);
    out[i * 3 + 2] = Math.round(52 + (1 - u) * 90);
  }
  return out;
}

function makeBlendRgb(inputRgb: Uint8ClampedArray, scene: SegmentScene, pred: Uint8Array, rasterLimit = SEG_W * SEG_H): Uint8ClampedArray {
  const out = new Uint8ClampedArray(SEG_W * SEG_H * 3);
  for (let i = 0; i < SEG_W * SEG_H; i++) {
    if (i >= rasterLimit) {
      out[i * 3] = Math.round(inputRgb[i * 3] * 0.4);
      out[i * 3 + 1] = Math.round(inputRgb[i * 3 + 1] * 0.4);
      out[i * 3 + 2] = Math.round(inputRgb[i * 3 + 2] * 0.4);
      continue;
    }
    const c = scene.classes[pred[i]]?.rgb ?? [100, 100, 100];
    out[i * 3] = Math.round(inputRgb[i * 3] * 0.48 + c[0] * 0.52);
    out[i * 3 + 1] = Math.round(inputRgb[i * 3 + 1] * 0.48 + c[1] * 0.52);
    out[i * 3 + 2] = Math.round(inputRgb[i * 3 + 2] * 0.48 + c[2] * 0.52);
  }
  return out;
}

/**
 * Interactive Real Image Pixel Segmentation Demo — Simple → Intermediate → Advanced:
 * 1. One-Shot Full-Image CNN (Hold + Manual Pixel Probe)
 * 2. True Single-Pass Kernel Raster Scan (paints Pred left-to-right once and stops!)
 * 3. Real Active-Vision Foveal Saccade Network (starts from 6×6 peripheral vision, picks next 11×11 gaze from Shannon entropy, updates mask live, and auto-halts!)
 */
export function useSegmentDemo(initialNetwork?: string): LessonView {
  const validInit = SEGMENT_NETWORKS.some(n => n.id === initialNetwork)
    ? (initialNetwork as SegmentNetworkId)
    : "float-unet";

  const [networkId, setNetworkId] = useState<SegmentNetworkId>(validInit);
  const [sampleId, setSampleId] = useState<string>(REAL_PET_SCENES[6]?.id ?? REAL_PET_SCENES[0].id); // Shiba Inu default
  const [visionMode, setVisionMode] = useState<VisionMode>("oneshot");
  const [thirdMode, setThirdMode] = useState<ThirdPanelMode>("pred");
  const [noise, setNoise] = useState(0);
  const [blur, setBlur] = useState(0);

  // Mode 1: Manual static probe coordinates (NEVER moves on its own!)
  const [probe, setProbe] = useState<{ x: number; y: number }>({ x: 24, y: 24 });

  // Mode 2: Single-pass Kernel Raster Scan (sweeps 0 -> SEG_W*SEG_H ONCE and stops!)
  const [rasterRow, setRasterRow] = useState(SEG_H);
  const [rasterCol, setRasterCol] = useState(0);
  const [rasterRunning, setRasterRunning] = useState(false);

  // Mode 3: Real Active-Vision Foveal Saccade Session
  const [fovealRunning, setFovealRunning] = useState(false);
  const [fovealVer, setFovealVer] = useState(0);
  const fovealRef = useRef<ActiveFovealSegSession | null>(null);

  // Live network canvas display settings
  const [zoom, setZoom] = useState(1);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [showWires, setShowWires] = useState(true);
  const [showLabels, setShowLabels] = useState(true);
  const [weightThreshold, setWeightThreshold] = useState(0.15);
  const [colorMode, setColorMode] = useState<"trinary" | "heat">("trinary");

  // Live in-browser pixel-decoder trainer
  const [liveMode, setLiveMode] = useState(false);
  const [trainRegime, setTrainRegime] = useState<WeightRegime>("float32");
  const [trainLr, setTrainLr] = useState(0.05);
  const [training, setTraining] = useState(false);
  const [trainEpoch, setTrainEpoch] = useState(0);
  const trainerRef = useRef<TrainableMLP>(null!);
  trainerRef.current ??= createLiveSegmentTrainer(3, 11);

  const scene = useMemo(() => getSegmentScene(sampleId), [sampleId]);
  const trainLive = useRef({ scene, noise, blur, trainLr, trainRegime });
  trainLive.current = { scene, noise, blur, trainLr, trainRegime };

  // Re-initialize Active Foveal Session whenever scene, model, noise, or blur changes
  useEffect(() => {
    fovealRef.current = new ActiveFovealSegSession(scene, networkId, noise, blur);
    setFovealRunning(false);
    setFovealVer(v => v + 1);
    setRasterRunning(false);
    setRasterRow(SEG_H);
    setRasterCol(0);
  }, [scene, networkId, noise, blur]);

  // Mode 2 ticker: single-pass kernel raster scan — advances 4px/tick left-to-right, top-to-bottom and STOPS at bottom-right!
  useTicker(
    visionMode === "raster" && rasterRunning,
    24,
    () => {
      setRasterCol(c => {
        const nextC = c + 6;
        if (nextC < SEG_W) return nextC;
        setRasterRow(r => {
          const nextR = r + 3;
          if (nextR >= SEG_H) {
            setRasterRunning(false);
            return SEG_H;
          }
          return nextR;
        });
        return 0;
      });
    },
    () => {},
  );

  // Mode 3 ticker: real active-vision saccade loop (~2.5 real glimpses/sec, auto-halts when confident!)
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

  useTicker(
    liveMode && training,
    14,
    () => {
      const { scene: sc, noise: n, blur: b, trainLr: lr, trainRegime: reg } = trainLive.current;
      trainSegmentStep(trainerRef.current, sc, n, lr, reg, b);
      setTrainEpoch(trainerRef.current.epoch);
    },
    () => {},
  );

  const startRasterPass = () => {
    setLiveMode(false);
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
    fovealRef.current = new ActiveFovealSegSession(scene, networkId, noise, blur);
    setFovealVer(v => v + 1);
    setFovealRunning(autoPlay);
  };

  const stepOneFovealSaccade = (forcedPt?: { x: number; y: number }) => {
    setLiveMode(false);
    setVisionMode("foveal");
    setFovealRunning(false);
    if (!fovealRef.current) fovealRef.current = new ActiveFovealSegSession(scene, networkId, noise, blur);
    fovealRef.current.stepGlimpse(forcedPt);
    setFovealVer(v => v + 1);
  };

  const resetTrainer = (nextRegime = trainRegime) => {
    setTraining(false);
    setTrainRegime(nextRegime);
    trainerRef.current = createLiveSegmentTrainer(scene.classes.length, Math.floor(Math.random() * 999) + 1);
    setTrainEpoch(0);
    setLiveMode(true);
    setVisionMode("oneshot");
  };

  // Full one-shot 2D Conv forward passes (cached per scene/model/noise/blur — zero recomputation on probe hover!)
  const fullPasses = useMemo(() => {
    const active = runRealConvSegmentation(scene, networkId, noise, blur);
    const comp = SEGMENT_NETWORKS.map(n => {
      const r = n.id === networkId ? active : runRealConvSegmentation(scene, n.id, noise, blur);
      return { id: n.id, name: n.short, score: r.mIoU, badge: n.memoryLabel };
    });
    return { active, comp };
  }, [scene, networkId, noise, blur]);

  const fovealSess = fovealRef.current;
  const activeFovealPass = visionMode === "foveal" && !liveMode && fovealSess ? fovealSess.currentPass : null;
  const activePass = activeFovealPass ?? fullPasses.active;

  // Determine exact active inspection coordinate (x, y) honestly by mode
  const activeCoord = useMemo(() => {
    if (visionMode === "raster") {
      if (rasterRow >= SEG_H) return { x: SEG_W - 1, y: SEG_H - 1 };
      return { x: Math.min(SEG_W - 1, rasterCol), y: Math.min(SEG_H - 1, rasterRow) };
    }
    if (visionMode === "foveal" && fovealSess && fovealSess.glimpses.length > 0) {
      const last = fovealSess.glimpses[fovealSess.glimpses.length - 1];
      return { x: last.x, y: last.y };
    }
    return probe;
  }, [visionMode, rasterRow, rasterCol, fovealSess, fovealVer, probe]);

  const rasterPixelLimit = visionMode === "raster" ? Math.min(SEG_W * SEG_H, rasterRow * SEG_W + rasterCol + 6) : SEG_W * SEG_H;
  const rasterDone = visionMode === "raster" && rasterRow >= SEG_H;

  const liveRes = useMemo(
    () => (liveMode ? inferLiveSegmentTrainer(trainerRef.current, scene, noise, trainRegime, activeCoord.x, activeCoord.y, false, blur) : null),
    [liveMode, scene, noise, blur, trainRegime, trainEpoch, activeCoord.x, activeCoord.y],
  );

  // Honest status label for LiveNetworkCanvas
  const activityLabel = (() => {
    if (liveMode) return `HELD · Live pixel (${activeCoord.x}, ${activeCoord.y})`;
    if (visionMode === "raster") {
      return rasterDone
        ? `HELD · 1-pass scan complete`
        : `KERNEL SCAN row ${rasterRow + 1}/${SEG_H}`;
    }
    if (visionMode === "foveal" && fovealSess) {
      const gCount = fovealSess.glimpses.length - 1;
      const pct = Math.round(fovealSess.observedFraction() * 100);
      return fovealSess.halted
        ? `HALTED · ${gCount} glimpses (${pct}% px)`
        : fovealRunning
          ? `SACCADE #${gCount} → (${activeCoord.x}, ${activeCoord.y})`
          : `FOVEA #${gCount} HELD (${pct}% px)`;
    }
    return `HELD · 1-shot probe (${activeCoord.x}, ${activeCoord.y})`;
  })();

  const isActivelyMoving = (visionMode === "raster" && rasterRunning) || (visionMode === "foveal" && fovealRunning);

  const snapshot = useMemo(
    () => (liveRes ? liveRes.snapshot : buildConvSnapshotAtGaze(activePass, scene, activeCoord.x, activeCoord.y, isActivelyMoving, activityLabel)),
    [liveRes, activePass, scene, activeCoord.x, activeCoord.y, isActivelyMoving, activityLabel, fovealVer],
  );

  const rawDisplayRgb = liveRes
    ? liveRes.inputRgb
    : visionMode === "foveal" && fovealSess
      ? fovealSess.workingRgb
      : activePass.inputRgb;

  const pred = liveRes ? liveRes.pred : activePass.pred;
  const probs = liveRes ? liveRes.probs : activePass.probs;
  const mIoU = liveRes ? liveRes.mIoU : activePass.mIoU;
  const pixelAcc = liveRes ? liveRes.pixelAcc : activePass.pixelAcc;
  const boundaryAcc = liveRes ? liveRes.boundaryAcc : activePass.boundaryAcc;
  const confusionMatrix = liveRes ? liveRes.confusionMatrix : activePass.confusionMatrix;
  const perClassIoU = liveRes ? liveRes.perClassIoU : activePass.perClassIoU;
  const modelComparison = liveRes ? liveRes.modelComparison : fullPasses.comp;

  const gtRgb = useMemo(() => makeMaskRgb(scene, scene.gt), [scene]);
  const predRgb = useMemo(() => {
    if (thirdMode === "entropy") return makeEntropyRgb(probs, scene.classes.length);
    if (thirdMode === "error") return makeErrorRgb(rawDisplayRgb, scene.gt, pred, rasterPixelLimit);
    if (thirdMode === "blend") return makeBlendRgb(rawDisplayRgb, scene, pred, rasterPixelLimit);
    return makeMaskRgb(scene, pred, rasterPixelLimit);
  }, [thirdMode, rawDisplayRgb, scene, pred, probs, rasterPixelLimit, fovealVer]);

  const exportLiveNet = (download = true) => {
    const data = trainerRef.current.exportJSON(
      `AetherLab-Segment-${scene.id}-${trainRegime}`,
      { lr: trainLr, rule: "adam", regime: trainRegime, activation: "tanh" },
      mIoU,
      trainerRef.current.history[trainerRef.current.history.length - 1]?.loss ?? 0,
    );
    saveTrainedModel(data, "segment", scene.id);
    if (download) downloadTrainedNetwork(data, `aether-segment-${scene.id}-${trainRegime}-ep${trainEpoch}.json`);
  };

  const net = SEGMENT_NETWORKS.find(n => n.id === networkId) ?? SEGMENT_NETWORKS[1];
  const coordIdx = activeCoord.y * SEG_W + activeCoord.x;
  const coordProbs = scene.classes.map((c, ci) => ({
    label: c.name,
    value: probs[coordIdx * scene.classes.length + ci] ?? 0,
    color: c.css,
  }));

  const pickedLayer = picked ? snapshot.layers[picked.layer] : null;
  const pickedVal = pickedLayer && picked ? pickedLayer.activations[picked.index] : null;

  const handleTileClick = (pt: { x: number; y: number }) => {
    if (visionMode === "foveal" && !liveMode) {
      stepOneFovealSaccade(pt);
    } else {
      setRasterRunning(false);
      setVisionMode("oneshot");
      setProbe(pt);
    }
  };

  return {
    passed: mIoU >= 0.65,
    tabs: [
      {
        id: "demo",
        label: "Segmentation",
        groups: [
          {
            id: "vision-tier",
            label: "Vision Mode (Simple → Advanced)",
            tools: [
              { id: "mode-oneshot", label: "1. One-Shot (Hold)", icon: <AetherIcon name="grid-2" />, active: visionMode === "oneshot" },
              { id: "mode-raster", label: "2. 1-Pass Kernel Scan", icon: <AetherIcon name="play" />, active: visionMode === "raster" },
              { id: "mode-foveal", label: "3. Active Foveal Eye", icon: <AetherIcon name="target" />, active: visionMode === "foveal" },
            ],
          },
          {
            id: "scene",
            label: "Oxford-IIIT Pets",
            tools: [
              { id: "next-scene", label: "Next real photo", icon: <AetherIcon name="image" /> },
              { id: "ov-entropy", label: "Uncertainty H(x,y)", icon: <AetherIcon name="compare" />, active: thirdMode === "entropy" },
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
        { id: "mode-foveal", label: "Active Foveal Vision", icon: <AetherIcon name="target" />, pressed: visionMode === "foveal" },
        { id: "zoom-in", label: "Zoom in network", icon: <AetherIcon name="zoom-in" /> },
        { id: "zoom-out", label: "Zoom out network", icon: <AetherIcon name="zoom-out" /> },
        { id: "zoom-fit", label: "Fit network", icon: <AetherIcon name="fit" /> },
      ],
    },
    windows: [
      {
        id: "foveal-curve",
        title: "Active Vision: mIoU & Entropy vs. Glimpses",
        icon: <AetherIcon name="target" />,
        width: 380,
        open: false,
        content: fovealSess && fovealSess.glimpses.length > 1 ? (
          <MultiCurveChart
            xLabel="Foveal Glimpse #"
            yRange={[0, 1]}
            series={[
              { label: "Real mIoU", values: fovealSess.glimpses.map(g => g.mIoU), color: "var(--aether-color-ok)" },
              { label: "% Pixels Observed", values: fovealSess.glimpses.map(g => g.observedFrac), color: "var(--aether-color-accent)" },
              { label: "Mean Uncertainty H", values: fovealSess.glimpses.map(g => g.meanEntropy), color: "var(--aether-color-error)" },
            ]}
          />
        ) : (
          <p className="lab-note">Switch to “3. Active Foveal Vision” to watch real mIoU climb as the network chooses its own 11×11 glimpses from boundary uncertainty.</p>
        ),
      },
      {
        id: "curves",
        title: "Live Training Loss & Pixel Acc",
        icon: <AetherIcon name="waveform" />,
        width: 370,
        open: false,
        content: trainerRef.current.history.length > 0 ? (
          <MultiCurveChart
            xLabel="Epoch"
            yRange={[0, Math.max(1.8, ...trainerRef.current.history.map(h => h.loss))]}
            series={[
              { label: "Loss", values: trainerRef.current.history.map(h => h.loss), color: "var(--aether-color-error)" },
              { label: "Pixel Acc", values: trainerRef.current.history.map(h => h.accuracy), color: "var(--aether-color-ok)" },
            ]}
          />
        ) : (
          <p className="lab-note">Click “Train decoder” in the right sidebar to train a fresh pixel network from random weights.</p>
        ),
      },
      {
        id: "confusion",
        title: "Pixel Confusion Matrix",
        icon: <AetherIcon name="grid-2" />,
        width: 390,
        open: false,
        content: (
          <ConfusionMatrixChart
            title="Real per-pixel confusion matrix (48×48)"
            labels={scene.classes.map(c => c.name)}
            matrix={confusionMatrix}
          />
        ),
      },
      {
        id: "iou",
        title: "Per-Class IoU & Dice",
        icon: <AetherIcon name="chart-bars" />,
        width: 360,
        open: false,
        content: <PerClassBarsChart items={perClassIoU} meanLabel="Mean IoU (mIoU)" />,
      },
      {
        id: "compare",
        title: "Real 2D Conv Model Comparison",
        icon: <AetherIcon name="compare" />,
        width: 370,
        open: false,
        content: (
          <ModelComparisonChart
            rows={modelComparison}
            activeId={liveMode ? "live-trained" : networkId}
            metricLabel={`Real full-frame mIoU on ${scene.breed} (zero GT peeking)`}
            onPick={id => {
              if (id === "live-trained") setLiveMode(true);
              else { setLiveMode(false); setNetworkId(id as SegmentNetworkId); }
            }}
          />
        ),
      },
      {
        id: "firing",
        title: "Layer Sparsity at Active Pixel",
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
      if (id === "mode-oneshot") { setRasterRunning(false); setFovealRunning(false); setVisionMode("oneshot"); return "Mode 1 (One-Shot): full image evaluated once and held steady. Hover/click any pixel to probe."; }
      if (id === "mode-raster") { startRasterPass(); return "Mode 2 (1-Pass Kernel Scan): sweeping receptive field left-to-right once, then stopping."; }
      if (id === "mode-foveal") { startFovealVision(true); return "Mode 3 (Active Foveal Vision): starting from 6×6 peripheral vision and jumping to highest-uncertainty contours!"; }
      if (id === "ov-entropy") { setThirdMode(m => (m === "entropy" ? "pred" : "entropy")); return ""; }
      if (id === "train-toggle") { setLiveMode(true); setVisionMode("oneshot"); setTraining(t => !t); return !training ? `Training live ${trainRegime} pixel decoder on ${scene.breed}…` : "Paused pixel training."; }
      if (id === "train-reset") { resetTrainer(); return "Reset live pixel decoder to random weights."; }
      if (id === "export") { exportLiveNet(); return "Exported trained segmentation model (.json)."; }
      if (id === "next-scene") {
        const i = REAL_PET_SCENES.findIndex(s => s.id === sampleId);
        setSampleId(REAL_PET_SCENES[(i + 1) % REAL_PET_SCENES.length].id);
        return "";
      }
      if (id === "zoom-in") { setZoom(z => Math.min(3.5, Math.round(z * 1.25 * 100) / 100)); return ""; }
      if (id === "zoom-out") { setZoom(z => Math.max(0.45, Math.round((z / 1.25) * 100) / 100)); return ""; }
      if (id === "zoom-fit") { setZoom(1); setFocusLayer(null); return ""; }
      if (id === "check") {
        return mIoU >= 0.65
          ? `Passed: ${liveMode ? `Live (${trainRegime})` : net.short} achieved ${(mIoU * 100).toFixed(1)}% real mIoU on unseen ${scene.breed}.`
          : `${liveMode ? `Live (${trainRegime})` : net.short} is at ${(mIoU * 100).toFixed(1)}% mIoU. Try Tier 2/3 U-Net or let Active Foveal Vision complete its glimpses.`;
      }
    },
    center: (workspace, notice) => (
      <div className="demo-stage">
        {workspace === "challenge" && (
          <section className="demo-banner" data-passed={mIoU >= 0.65} aria-label="Segmentation challenge">
            <div className="demo-banner-copy">
              <div className="demo-banner-head">
                <strong>From One-Shot CNN to Active Foveal Vision</strong>
                <span className="lab-step">{mIoU >= 0.65 ? "Passed" : "Target ≥ 65% real mIoU"}</span>
              </div>
              <p>Progress from Tier 1 Plain Enc-Dec → Tier 2/3 Skip &amp; BitNet U-Net, then switch to <b>3. Active Foveal Vision</b> to watch a real entropy-driven gaze controller refine the mask using only ~40% of the pixels.</p>
            </div>
            <div className="demo-banner-meter">
              <meter min={0} max={1} value={mIoU} aria-label="Mean IoU" />
              <span>{(mIoU * 100).toFixed(1)}% mIoU</span>
            </div>
          </section>
        )}

        <div className="demo-kpi-bar">
          <span className="demo-chip" data-tone="accent">Mode <b>{VISION_MODES.find(v => v.id === visionMode)?.short}</b></span>
          <span className="demo-chip">Model <b>{liveMode ? `Live (${trainRegime})` : net.short}</b></span>
          <span className="demo-chip" data-tone={mIoU >= 0.65 ? "ok" : "err"}>mIoU <b>{(mIoU * 100).toFixed(1)}%</b></span>
          <span className="demo-chip">Pixel Acc <b>{(pixelAcc * 100).toFixed(1)}%</b></span>
          {visionMode === "foveal" && fovealSess ? (
            <span className="demo-chip" data-tone="ok">
              Glimpse <b>{fovealSess.glimpses.length - 1}/{fovealSess.maxGlimpses}</b> ({Math.round(fovealSess.observedFraction() * 100)}% px)
            </span>
          ) : (
            <span className="demo-chip">
              {visionMode === "raster" ? (rasterDone ? "Scan Done" : `Row ${rasterRow + 1}/${SEG_H}`) : `Probe (${activeCoord.x}, ${activeCoord.y})`}
            </span>
          )}
          {notice && <span className="demo-notice">{notice}</span>}
        </div>

        <div className="demo-split">
          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>{scene.breed} ({SEG_W}×{SEG_H})</strong>
              <div className="bio-row">
                <Button primary={visionMode === "oneshot"} onClick={() => { setRasterRunning(false); setFovealRunning(false); setVisionMode("oneshot"); }}>1-Shot</Button>
                <Button primary={visionMode === "raster"} onClick={startRasterPass}>Kernel Scan</Button>
                <Button primary={visionMode === "foveal"} onClick={() => startFovealVision(true)}>Active Eye</Button>
              </div>
            </div>

            <div
              style={{
                display: "grid",
                gridTemplateColumns: "repeat(3, minmax(0, 1fr))",
                gap: 8,
                padding: "4px 2px",
                alignItems: "start",
              }}
            >
              <SegTileCanvas
                title={visionMode === "foveal" ? "1. Foveal Input" : "1. Raw"}
                badge={visionMode === "foveal" && fovealSess ? `${Math.round(fovealSess.observedFraction() * 100)}% seen` : "RGB"}
                rgb={rawDisplayRgb}
                mode={visionMode}
                probe={activeCoord}
                fovealGlimpses={visionMode === "foveal" ? fovealSess?.glimpses : undefined}
                nextTarget={visionMode === "foveal" && fovealSess && !fovealSess.halted ? fovealSess.nextTarget : null}
                observedMask={visionMode === "foveal" ? fovealSess?.observedMask : null}
                showFoveaMask={visionMode === "foveal"}
                onHover={setProbe}
                onClick={handleTileClick}
              />
              <SegTileCanvas
                title="2. Ground Truth"
                rgb={gtRgb}
                mode={visionMode}
                probe={activeCoord}
                fovealGlimpses={visionMode === "foveal" ? fovealSess?.glimpses : undefined}
                onHover={setProbe}
                onClick={handleTileClick}
              />
              <SegTileCanvas
                title={thirdMode === "entropy" ? "3. Entropy H" : thirdMode === "error" ? "3. Error" : thirdMode === "blend" ? "3. Blend" : "3. Pred"}
                badge={`${(mIoU * 100).toFixed(0)}%`}
                rgb={predRgb}
                mode={visionMode}
                probe={activeCoord}
                fovealGlimpses={visionMode === "foveal" ? fovealSess?.glimpses : undefined}
                nextTarget={visionMode === "foveal" && fovealSess && !fovealSess.halted ? fovealSess.nextTarget : null}
                onHover={setProbe}
                onClick={handleTileClick}
              />
            </div>

            {visionMode === "foveal" && fovealSess && (
              <div className="bio-row" style={{ flexWrap: "wrap", justifyContent: "space-between", padding: "2px 0" }}>
                <div className="bio-row">
                  <Button primary onClick={() => {
                    if (fovealSess.halted) startFovealVision(true);
                    else setFovealRunning(r => !r);
                  }}>
                    {fovealSess.halted ? "Restart Glimpses" : fovealRunning ? "Pause Eye" : "Play Saccades"}
                  </Button>
                  <Button disabled={fovealSess.halted} onClick={() => stepOneFovealSaccade()}>+1 Saccade</Button>
                  <Button primary={thirdMode === "entropy"} onClick={() => setThirdMode(m => (m === "entropy" ? "pred" : "entropy"))}>
                    {thirdMode === "entropy" ? "Show Pred" : "Show Entropy H"}
                  </Button>
                </div>
                <span style={{ fontFamily: "var(--aether-font-mono)", fontSize: 10, color: "var(--aether-color-text-dim)" }}>
                  {fovealSess.halted ? "Auto-halted (confident)" : `Next jump → (${fovealSess.nextTarget.x},${fovealSess.nextTarget.y})`}
                </span>
              </div>
            )}

            {visionMode === "raster" && (
              <div className="bio-row" style={{ justifyContent: "space-between", padding: "2px 0" }}>
                <Button primary onClick={startRasterPass}>{rasterDone ? "Replay 1-Pass Scan" : "Restart Scan"}</Button>
                <span style={{ fontFamily: "var(--aether-font-mono)", fontSize: 10, color: "var(--aether-color-text-dim)" }}>
                  {rasterDone ? "Single raster pass complete — network held steady." : `Evaluating receptive field row ${rasterRow + 1} of ${SEG_H}…`}
                </span>
              </div>
            )}

            <div className="demo-legend" style={{ justifyContent: "space-between", flexWrap: "wrap" }}>
              <div style={{ display: "flex", gap: 10 }}>
                {scene.classes.map(c => (
                  <span key={c.id}><i className="demo-swatch" style={{ background: c.css }} />{c.name}</span>
                ))}
              </div>
              <span style={{ fontFamily: "var(--aether-font-mono)", fontSize: 10 }}>
                ({activeCoord.x},{activeCoord.y}): GT=<b>{scene.classes[scene.gt[coordIdx]]?.name}</b> · Pred=<b>{scene.classes[pred[coordIdx]]?.name}</b>
              </span>
            </div>

            <PerClassBarsChart items={coordProbs} meanLabel={`Real model probabilities at (${activeCoord.x}, ${activeCoord.y})`} />
          </div>

          <div className="demo-pane">
            <div className="demo-pane-head">
              <strong>Real 2D Conv Weights &amp; Activations · {liveMode ? `Live (${trainRegime})` : net.short}</strong>
              <span>
                {visionMode === "foveal"
                  ? "Real active-vision foveal update"
                  : visionMode === "raster"
                    ? "Single-pass kernel sweep"
                    : "Static 1-shot hold · hover/click photo to probe"}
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
        <div className="rp-tab-head">Honest Architecture &amp; Pixel Inspector</div>
        <FieldRow label="Vision mode"><span>{VISION_MODES.find(v => v.id === visionMode)?.label}</span></FieldRow>
        <p className="rp-desc">{VISION_MODES.find(v => v.id === visionMode)?.desc}</p>
        <FieldRow label="Dataset source"><span>{scene.sourceFile}</span></FieldRow>
        <FieldRow label="Active pixel (x,y)"><span>({activeCoord.x}, {activeCoord.y})</span></FieldRow>
        <FieldRow label="Ground truth"><span>{scene.classes[scene.gt[coordIdx]]?.name}</span></FieldRow>
        <FieldRow label="Model prediction"><span>{scene.classes[pred[coordIdx]]?.name}</span></FieldRow>
        {visionMode === "foveal" && fovealSess && (
          <FieldRow label="Foveal budget"><span>{fovealSess.glimpses.length - 1} glimpses · {Math.round(fovealSess.observedFraction() * 100)}% high-res seen</span></FieldRow>
        )}
        <PerClassBarsChart items={coordProbs} meanLabel="Pixel class probabilities" />
        {pickedLayer && picked && pickedVal !== null && (
          <div className="rp-sec" style={{ marginTop: 8 }}>
            <span className="rp-sec-title">Selected Conv Channel</span>
            <FieldRow label="Layer &amp; channel"><span>{pickedLayer.name} · ch #{picked.index + 1}</span></FieldRow>
            <FieldRow label="Activation"><span>{pickedVal.toFixed(3)}</span></FieldRow>
            <FieldRow label="Weights"><span>{liveMode ? trainRegime : net.weightFormat}</span></FieldRow>
          </div>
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
          <span className="rp-sec-title">2. Architecture Tier (Simple → Trinary)</span>
          <div className="demo-net-picker">
            {SEGMENT_NETWORKS.map(n => (
              <button
                key={n.id}
                type="button"
                className="demo-net-opt"
                data-on={!liveMode && n.id === networkId}
                onClick={() => { setLiveMode(false); setTraining(false); setNetworkId(n.id); }}
              >
                <span>{n.short}</span>
                <small>{n.memoryLabel}</small>
              </button>
            ))}
            <button type="button" className="demo-net-opt" data-on={liveMode} onClick={() => { setLiveMode(true); setVisionMode("oneshot"); }}>
              <span>4. Live-Trained ({trainRegime})</span>
              <small>ep {trainEpoch}</small>
            </button>
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">3. Official Held-Out Test Photos (8 Breeds)</span>
          <div className="rp-grid-2">
            {REAL_PET_SCENES.map(sc => (
              <Button key={sc.id} primary={sampleId === sc.id} onClick={() => setSampleId(sc.id)}>
                {sc.breed.replace(" Cat", "").replace(" Dog", "")}
              </Button>
            ))}
          </div>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">4. Train Fresh Pixel Decoder Live</span>
          <div className="rp-grid-2">
            <Button primary onClick={() => { setLiveMode(true); setVisionMode("oneshot"); setTraining(t => !t); }}>
              {training ? "Pause train" : trainEpoch > 0 ? "Resume train" : "Train decoder"}
            </Button>
            <Button onClick={() => resetTrainer()}>Reset random</Button>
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
          {liveMode && <TrainingSparkline history={trainerRef.current.history} accLabel="PxAcc" />}
          <FieldRow label={`Learning rate: ${trainLr.toFixed(3)}`}><Slider ariaLabel="Training learning rate" value={trainLr} onChange={setTrainLr} min={0.01} max={0.15} step={0.01} /></FieldRow>
        </div>

        <div className="rp-sec">
          <span className="rp-sec-title">5. Raw Camera Perturbations</span>
          <FieldRow label={`Camera noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Camera noise" value={noise} onChange={setNoise} min={0} max={0.4} step={0.02} /></FieldRow>
          <FieldRow label={`Optical blur: ${blur.toFixed(0)} px`}><Slider ariaLabel="Optical blur" value={blur} onChange={v => setBlur(Math.round(v))} min={0} max={3} step={1} /></FieldRow>
        </div>
      </div>
    ),
    appearance: (
      <div className="rp-panel">
        <div className="rp-tab-head">Display &amp; Third Panel Overlay</div>
        <div className="rp-sec">
          <span className="rp-sec-title">Third Panel View</span>
          <div className="rp-grid-2">
            {THIRD_MODES.map(m => <Button key={m.id} primary={thirdMode === m.id} onClick={() => setThirdMode(m.id)}>{m.label}</Button>)}
          </div>
        </div>
        <FieldRow label="Real conv edges"><Checkbox label="Show real kernel-weight edges" checked={showWires} onChange={e => setShowWires(e.target.checked)} /></FieldRow>
        <FieldRow label="Labels"><Checkbox label="Show layer labels" checked={showLabels} onChange={e => setShowLabels(e.target.checked)} /></FieldRow>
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
          <FieldRow label="Current mIoU"><span>{(mIoU * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="Pixel accuracy"><span>{(pixelAcc * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="Boundary accuracy"><span>{(boundaryAcc * 100).toFixed(1)}%</span></FieldRow>
          <FieldRow label="600-pet test mIoU"><span>{(net.heldOutTestMIoU * 100).toFixed(1)}% ({net.short})</span></FieldRow>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Open Floating Windows</span>
          <div className="demo-win-list">
            {[
              { id: "foveal-curve", label: "Active Vision: mIoU vs. Glimpses", icon: "target" as const },
              { id: "curves", label: "Live Training Loss & Pixel Acc", icon: "waveform" as const },
              { id: "confusion", label: "Pixel Confusion Matrix", icon: "grid-2" as const },
              { id: "iou", label: "Per-Class IoU & Dice", icon: "chart-bars" as const },
              { id: "compare", label: "Real Model Comparison", icon: "compare" as const },
              { id: "firing", label: "Layer Sparsity at Pixel", icon: "layers" as const },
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
        ? `# Tier 3: Active-Vision Foveal Saccade Segmentation (Oxford-IIIT Pets)
working_rgb = peripheral_gist(raw_rgb, block=8)  # 0% high-res observed
for t in range(max_glimpses):
    probs   = real_unet(working_rgb)             # real 2D Conv pass
    H       = shannon_entropy(probs)             # boundary uncertainty map
    gx, gy  = argmax_patch(H * unobserved_mask)  # real gaze policy (zero GT!)
    if max_uncertainty < 0.14: break             # auto-halt when confident
    working_rgb[fovea_11x11(gx, gy)] = raw_rgb[fovea_11x11(gx, gy)]`
        : `# Tier ${net.hasSkip ? (net.isTrinary ? "3" : "2") : "1"}: ${visionMode === "raster" ? "Single-Pass Kernel Raster" : "One-Shot Full-Image"} 2D Conv Segmentation
# Model: ${net.name} (${net.weightFormat}, ${net.memoryLabel})
logits = real_2d_unet(raw_rgb_5ch)               # ZERO ground-truth peeking
mask   = logits.argmax(dim=0)                    # mIoU = ${(mIoU * 100).toFixed(1)}%`,
  };
}
