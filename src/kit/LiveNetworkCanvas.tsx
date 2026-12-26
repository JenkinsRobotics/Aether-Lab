import { useEffect, useRef, useState, type PointerEvent, type WheelEvent } from "react";
import { AetherIcon } from "@aether/ui";
import { useBoxSize } from "./useSafeFrame";

export type LiveLayerSnapshot = {
  id: string;
  name: string;
  kind: "input" | "conv" | "dense" | "recurrent" | "spiking" | "column" | "decoder" | "memory" | "gate" | "oscillator" | "output";
  totalNeurons: number;
  activations: number[];
  potentials?: number[];
  thresholds?: number[];
  labels?: string[];
  tritCounts?: { pos: number; zero: number; neg: number };
  weightFormat?: string;
  params?: number;
};

export type LiveEdge = {
  fromLayer: number;
  fromIdx: number;
  toLayer: number;
  toIdx: number;
  weight: number;
  signal: number;
};

export type LiveNetworkSnapshot = {
  name: string;
  tick: number;
  layers: LiveLayerSnapshot[];
  edges?: LiveEdge[];
  /** Firing dynamics: "hold" fires one forward wave on input change then holds steady; "scan" tracks an active eye/receptive-field scan; "live" tracks continuous game/step ticks. */
  mode?: "hold" | "scan" | "live";
  /** Optional short badge shown bottom-left (e.g. "HELD · static forward pass" or "EYE-TRACKER (24, 18)"). */
  activityLabel?: string;
};

export type NeuronPick = { layer: number; index: number } | null;

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

const KIND_TAG: Record<LiveLayerSnapshot["kind"], string> = {
  input: "IN",
  conv: "CONV",
  dense: "FC",
  recurrent: "REC",
  spiking: "SPK",
  column: "COL",
  decoder: "DEC",
  memory: "MEM",
  gate: "GATE",
  oscillator: "OSC",
  output: "OUT",
};

/** Real-time zoomable & pannable neural network visualizer showing firing neurons, layers, and live signals. */
export function LiveNetworkCanvas({
  snapshot,
  selected,
  onSelect,
  focusLayer,
  onFocusLayer,
  zoom: controlledZoom,
  onZoomChange,
  showWires = true,
  weightThreshold = 0.15,
  showLabels = true,
  colorMode = "trinary",
  compact = false,
}: {
  snapshot: LiveNetworkSnapshot;
  selected: NeuronPick;
  onSelect: (pick: NeuronPick) => void;
  focusLayer?: number | null;
  onFocusLayer?: (layer: number | null) => void;
  zoom?: number;
  onZoomChange?: (z: number) => void;
  showWires?: boolean;
  weightThreshold?: number;
  showLabels?: boolean;
  colorMode?: "trinary" | "heat";
  compact?: boolean;
}) {
  const cvRef = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(cvRef);
  const [innerZoom, setInnerZoom] = useState(1);
  const zoom = controlledZoom ?? innerZoom;
  const setZoom = (next: number) => {
    const z = clamp(Math.round(next * 100) / 100, 0.45, 3.5);
    if (onZoomChange) onZoomChange(z);
    else setInnerZoom(z);
  };
  const [pan, setPan] = useState({ x: 0, y: 0 });
  const drag = useRef<{ sx: number; sy: number; px: number; py: number; moved: boolean } | null>(null);
  const spots = useRef<{ layer: number; index: number; x: number; y: number; r: number }[]>([]);
  const colRects = useRef<{ layer: number; x: number; y: number; w: number; h: number }[]>([]);

  // Honest fire-once-and-hold forward wave: animates 0 -> 1 over 300ms ONLY when real activations actually change, then holds steady.
  const actSignature = snapshot.layers
    .map(l => l.activations.map(v => Math.round(v * 20)).join(","))
    .join("|");
  const prevSig = useRef<string>("");
  const [wave, setWave] = useState(1);

  useEffect(() => {
    if (prevSig.current === "") {
      prevSig.current = actSignature;
      setWave(1);
      return;
    }
    if (prevSig.current === actSignature) return;
    prevSig.current = actSignature;
    const duration = snapshot.mode === "scan" ? 140 : 300;
    const start = performance.now();
    let raf = 0;
    setWave(0);
    const step = (now: number) => {
      const p = Math.min(1, (now - start) / duration);
      setWave(p);
      if (p < 1) raf = requestAnimationFrame(step);
    };
    raf = requestAnimationFrame(step);
    return () => cancelAnimationFrame(raf);
  }, [actSignature, snapshot.mode]);

  const fit = () => {
    setZoom(1);
    setPan({ x: 0, y: 0 });
    onFocusLayer?.(null);
  };

  // When focusLayer changes, center and zoom onto that layer smoothly
  useEffect(() => {
    if (focusLayer === undefined || focusLayer === null) return;
    const n = snapshot.layers.length;
    if (n <= 1) return;
    const cv = cvRef.current;
    if (!cv || !cv.parentElement) return;
    const w = cv.parentElement.clientWidth;
    const spacing = Math.max(120, (w - 80) / Math.max(1, n - 1));
    const worldX = 48 + focusLayer * spacing;
    const targetZoom = clamp(1.65, 0.45, 3.5);
    setZoom(targetZoom);
    setPan({ x: w / 2 - worldX * targetZoom, y: 0 });
  }, [focusLayer]);

  useEffect(() => {
    const cv = cvRef.current;
    const box = cv?.parentElement;
    if (!cv || !box) return;
    const w = box.clientWidth;
    const h = box.clientHeight;
    if (w < 24 || h < 24) return;
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
    cv.style.width = `${w}px`;
    cv.style.height = `${h}px`;

    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pos = css(cv, "--aether-color-accent") || "#3b82f6";
    const neg = css(cv, "--aether-color-error") || "#ef4444";
    const ok = css(cv, "--aether-color-ok") || "#22c55e";
    const text = css(cv, "--aether-color-text") || "#e5e7eb";
    const dim = css(cv, "--aether-color-text-dim") || "#9ca3af";
    const border = css(cv, "--aether-color-border") || "#334155";
    const panel = css(cv, "--aether-color-bg-panel") || "#111827";
    const inset = css(cv, "--aether-color-bg-inset") || "#0b1120";
    const font = css(cv, "--aether-font-family") || "system-ui";

    ctx.clearRect(0, 0, w, h);

    // Subtle dot grid background (moves with pan/zoom for spatial orientation)
    const step = 28 * zoom;
    const ox = ((pan.x % step) + step) % step;
    const oy = ((pan.y % step) + step) % step;
    ctx.fillStyle = border;
    ctx.globalAlpha = 0.25;
    for (let gx = ox; gx < w; gx += step) {
      for (let gy = oy; gy < h; gy += step) {
        ctx.fillRect(gx, gy, 1.2, 1.2);
      }
    }
    ctx.globalAlpha = 1;

    ctx.save();
    ctx.translate(pan.x, pan.y);
    ctx.scale(zoom, zoom);

    const layers = snapshot.layers;
    const nCols = layers.length;
    const tight = compact || w < 380;
    const hasLeftLbl = Boolean(showLabels && layers[0]?.labels?.some(Boolean));
    const hasRightLbl = Boolean(showLabels && layers[nCols - 1]?.labels?.some(Boolean));
    const padLeft = hasLeftLbl ? (tight ? 46 : 58) : (tight ? 40 : 48);
    const padRight = hasRightLbl ? (tight ? 58 : 74) : (tight ? 40 : 48);
    const topY = tight ? 34 : 42;
    const botY = tight ? 50 : 54;
    const spanX = Math.max(80, w - padLeft - padRight);
    const colX = (ci: number) => (nCols === 1 ? w / 2 : padLeft + (spanX * ci) / (nCols - 1));
    const colStep = nCols > 1 ? spanX / (nCols - 1) : w;
    const usableH = Math.max(80, h - topY - botY);

    const nodePos: { x: number; y: number }[][] = [];
    const nextSpots: typeof spots.current = [];
    const nextRects: typeof colRects.current = [];

    // Compute node coordinates & draw column backdrops
    layers.forEach((layer, ci) => {
      const x = colX(ci);
      const count = Math.max(1, layer.activations.length);
      const maxR = compact ? 7 : 10;
      const gap = Math.min(usableH / count, maxR * 3.1);
      const r = clamp(gap * 0.36, 3.2, maxR);
      const totalH = (count - 1) * gap;
      const startY = topY + (usableH - totalH) / 2;

      const isFocused = focusLayer === ci;
      const colW = Math.max(46, r * 4.4);
      const colH = usableH + 14;
      nextRects.push({ layer: ci, x: x - colW / 2, y: topY - 12, w: colW, h: colH });

      // Column container
      ctx.fillStyle = isFocused ? inset : panel;
      ctx.globalAlpha = isFocused ? 0.92 : 0.45;
      ctx.beginPath();
      ctx.roundRect(x - colW / 2, topY - 10, colW, usableH + 12, 10);
      ctx.fill();
      ctx.globalAlpha = isFocused ? 0.95 : 0.4;
      ctx.strokeStyle = isFocused ? pos : border;
      ctx.lineWidth = isFocused ? 1.5 : 1;
      ctx.stroke();
      ctx.globalAlpha = 1;

      const pts: { x: number; y: number }[] = [];
      for (let i = 0; i < count; i++) {
        const y = startY + i * gap;
        pts.push({ x, y });
        nextSpots.push({ layer: ci, index: i, x, y, r });
      }
      nodePos.push(pts);
    });
    spots.current = nextSpots;
    colRects.current = nextRects;

    // Draw edges with traveling signal pulses
    if (showWires && nCols > 1) {
      const edges: LiveEdge[] = [];
      if (snapshot.edges && snapshot.edges.length > 0) {
        for (const e of snapshot.edges) edges.push(e);
      } else {
        for (let ci = 0; ci < nCols - 1; ci++) {
          const src = layers[ci].activations;
          const dst = layers[ci + 1].activations;
          // Deterministic sparse visual wiring between adjacent layers
          for (let j = 0; j < dst.length; j++) {
            for (let i = 0; i < src.length; i++) {
              const hval = Math.sin((ci + 1) * 19.3 + i * 7.13 + j * 13.7);
              if (src.length * dst.length > 140 && Math.abs(hval) < 0.48) continue;
              const weight = hval > 0 ? 1 : -1;
              const signal = src[i] * weight * (0.4 + 0.6 * Math.abs(dst[j]));
              edges.push({ fromLayer: ci, fromIdx: i, toLayer: ci + 1, toIdx: j, weight, signal });
            }
          }
        }
      }

      const spanCols = Math.max(1, nCols - 1);
      const waveCol = wave * spanCols;
      for (const e of edges) {
        const a = nodePos[e.fromLayer]?.[e.fromIdx];
        const b = nodePos[e.toLayer]?.[e.toIdx];
        if (!a || !b) continue;
        const pickedEdge =
          selected !== null &&
          ((selected.layer === e.fromLayer && selected.index === e.fromIdx) ||
            (selected.layer === e.toLayer && selected.index === e.toIdx));
        const mag = Math.abs(e.signal);
        if (!pickedEdge && mag < weightThreshold) continue;

        ctx.strokeStyle = e.signal > 0.02 ? pos : e.signal < -0.02 ? neg : border;
        ctx.globalAlpha = pickedEdge ? clamp(0.4 + mag * 0.6, 0.45, 0.95) : clamp(mag * 0.65, 0.12, 0.72);
        ctx.lineWidth = pickedEdge ? 1.8 : clamp(0.6 + mag * 1.4, 0.6, 2.0);
        ctx.setLineDash(e.weight < 0 ? [4, 3] : []);
        ctx.beginPath();
        ctx.moveTo(a.x, a.y);
        ctx.lineTo(b.x, b.y);
        ctx.stroke();

        // Only emit traveling axon spikes while a real forward propagation wave is actively crossing this layer (0 < wave < 1).
        // Once wave reaches 1.0, signals HOLD STEADY on static inputs instead of endlessly drifting.
        if (wave < 0.999 && mag > 0.35) {
          const localT = waveCol - e.fromLayer;
          if (localT >= 0 && localT <= 1) {
            const px = a.x + (b.x - a.x) * localT;
            const py = a.y + (b.y - a.y) * localT;
            ctx.setLineDash([]);
            ctx.fillStyle = e.signal > 0 ? pos : neg;
            ctx.globalAlpha = 0.92;
            ctx.beginPath();
            ctx.arc(px, py, pickedEdge ? 2.8 : 2.1, 0, Math.PI * 2);
            ctx.fill();
          }
        }
      }
      ctx.setLineDash([]);
      ctx.globalAlpha = 1;
    }

    // Draw neurons, firing halos, potentials, and headers
    ctx.textBaseline = "middle";
    layers.forEach((layer, ci) => {
      const pts = nodePos[ci];
      const count = pts.length;
      const x = colX(ci);
      const r = spots.current.find(s => s.layer === ci)?.r ?? 6;
      const activeCount = layer.activations.filter(v => Math.abs(v) > 0.2).length;

      // Layer header (clamped to column spacing and canvas bounds so labels never overlap or clip)
      const edgeMax = ci === 0
        ? Math.max(36, (x - 4) * 2)
        : ci === nCols - 1
          ? Math.max(36, (w - x - 4) * 2)
          : Infinity;
      const hdrMax = Math.min(Math.max(38, colStep - 6), edgeMax);
      ctx.textAlign = "center";
      ctx.fillStyle = focusLayer === ci ? pos : text;
      ctx.font = `600 ${tight ? 9.5 : 11}px ${font}`;
      ctx.fillText(layer.name, x, tight ? 11 : 13, hdrMax);
      ctx.fillStyle = dim;
      ctx.font = `${tight ? 9 : 10}px ${font}`;
      ctx.fillText(`${KIND_TAG[layer.kind]} · ${layer.totalNeurons}`, x, tight ? 22 : 26, hdrMax);

      // Neurons
      pts.forEach((p, i) => {
        const val = layer.activations[i] ?? 0;
        const pot = layer.potentials?.[i];
        const mag = clamp(Math.abs(val), 0, 1);
        const isPicked = selected?.layer === ci && selected?.index === i;

        // Active firing halo
        if (mag > 0.55) {
          ctx.save();
          ctx.globalAlpha = (mag - 0.45) * 0.45;
          ctx.fillStyle = colorMode === "heat" ? ok : val >= 0 ? pos : neg;
          ctx.beginPath();
          ctx.arc(p.x, p.y, r + 4.5, 0, Math.PI * 2);
          ctx.fill();
          ctx.restore();
        }

        // Base neuron circle
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.fillStyle = panel;
        ctx.fill();

        // Activation fill
        if (mag > 0.02) {
          ctx.save();
          ctx.globalAlpha = clamp(0.18 + mag * 0.82, 0.18, 1);
          if (colorMode === "heat") {
            const hue = Math.round(215 - mag * 175);
            ctx.fillStyle = `hsl(${hue}, 82%, 55%)`;
          } else {
            ctx.fillStyle = val >= 0 ? pos : neg;
          }
          ctx.fill();
          ctx.restore();
        }

        // Membrane potential arc if present
        if (pot !== undefined && Math.abs(pot) > 0.05) {
          ctx.beginPath();
          const sweep = clamp(Math.abs(pot), 0, 1) * Math.PI * 2;
          ctx.arc(p.x, p.y, r + 2, -Math.PI / 2, -Math.PI / 2 + sweep);
          ctx.strokeStyle = pot >= 0 ? ok : neg;
          ctx.lineWidth = 1.4;
          ctx.stroke();
        }

        // Border / selection ring
        ctx.beginPath();
        ctx.arc(p.x, p.y, r, 0, Math.PI * 2);
        ctx.strokeStyle = isPicked ? ok : mag > 0.3 ? text : dim;
        ctx.lineWidth = isPicked ? 2.4 : 1;
        ctx.stroke();

        // Optional node label (for output layer or zoomed in)
        const lbl = layer.labels?.[i];
        if (showLabels && (lbl || zoom >= 1.7)) {
          ctx.fillStyle = isPicked || mag > 0.6 ? text : dim;
          ctx.font = `${tight ? 9 : 10}px ${font}`;
          if (ci === nCols - 1 && lbl) {
            ctx.textAlign = "left";
            ctx.fillText(lbl, p.x + r + 5, p.y, Math.max(32, padRight - r - 8));
          } else if (ci === 0 && lbl) {
            ctx.textAlign = "right";
            ctx.fillText(lbl, p.x - r - 5, p.y, Math.max(24, padLeft - r - 8));
          } else if (zoom >= 1.7) {
            ctx.textAlign = "center";
            ctx.fillText(lbl ?? val.toFixed(1), p.x, p.y + r + 8);
          }
        }
      });

      // Layer firing activity bar along bottom of column (clear of HUD pill strip)
      const barW = Math.min(34, Math.max(18, colStep - 8));
      const barY = h - 42;
      const frac = count > 0 ? activeCount / count : 0;
      ctx.fillStyle = border;
      ctx.fillRect(x - barW / 2, barY, barW, 3.5);
      ctx.fillStyle = pos;
      ctx.fillRect(x - barW / 2, barY, barW * frac, 3.5);
      ctx.fillStyle = dim;
      ctx.textAlign = "center";
      ctx.font = `9px ${font}`;
      const pctLabel = colStep < 68 ? `${Math.round(frac * 100)}%` : `${Math.round(frac * 100)}% active`;
      ctx.fillText(pctLabel, x, barY + 10, hdrMax);
    });

    ctx.restore();
  }, [snapshot, selected, focusLayer, zoom, pan, showWires, weightThreshold, showLabels, colorMode, compact, boxSize, wave]);

  const toWorld = (clientX: number, clientY: number) => {
    const r = cvRef.current!.getBoundingClientRect();
    return {
      x: (clientX - r.left - pan.x) / zoom,
      y: (clientY - r.top - pan.y) / zoom,
    };
  };

  const onWheel = (e: WheelEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    const cv = cvRef.current;
    if (!cv) return;
    const rect = cv.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    const my = e.clientY - rect.top;
    const factor = e.deltaY < 0 ? 1.14 : 1 / 1.14;
    const nextZoom = clamp(Math.round(zoom * factor * 100) / 100, 0.45, 3.5);
    const ratio = nextZoom / zoom;
    setPan(p => ({ x: mx - (mx - p.x) * ratio, y: my - (my - p.y) * ratio }));
    setZoom(nextZoom);
  };

  const onDown = (e: PointerEvent<HTMLCanvasElement>) => {
    e.preventDefault();
    e.currentTarget.setPointerCapture(e.pointerId);
    drag.current = { sx: e.clientX, sy: e.clientY, px: pan.x, py: pan.y, moved: false };
  };

  const onMove = (e: PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    if (!d) return;
    const dx = e.clientX - d.sx;
    const dy = e.clientY - d.sy;
    if (Math.hypot(dx, dy) > 4) d.moved = true;
    if (d.moved) setPan({ x: d.px + dx, y: d.py + dy });
  };

  const onUp = (e: PointerEvent<HTMLCanvasElement>) => {
    const d = drag.current;
    drag.current = null;
    if (!d || d.moved) return;
    const pt = toWorld(e.clientX, e.clientY);
    const hit = spots.current.find(s => Math.hypot(s.x - pt.x, s.y - pt.y) <= Math.max(10, s.r + 5));
    if (hit) {
      onSelect(selected?.layer === hit.layer && selected?.index === hit.index ? null : { layer: hit.layer, index: hit.index });
      return;
    }
    const colHit = colRects.current.find(c => pt.x >= c.x && pt.x <= c.x + c.w && pt.y >= c.y - 26 && pt.y <= c.y + 14);
    if (colHit && onFocusLayer) {
      onFocusLayer(focusLayer === colHit.layer ? null : colHit.layer);
      return;
    }
    onSelect(null);
  };

  return (
    <div className="lnc-wrap" data-compact={compact}>
      <canvas
        ref={cvRef}
        className="lnc-canvas"
        onWheel={onWheel}
        onPointerDown={onDown}
        onPointerMove={onMove}
        onPointerUp={onUp}
        onDoubleClick={fit}
        role="img"
        aria-label={`${snapshot.name} live neural network visualization. Scroll to zoom, drag to pan, click any neuron to inspect.`}
      />
      <div className="lnc-state" data-active={wave < 0.999 || snapshot.mode === "scan"}>
        <i />
        <span>
          {snapshot.mode === "scan"
            ? (snapshot.activityLabel ?? "Eye-Tracker Scan")
            : wave < 0.999
              ? "Forward pass…"
              : (snapshot.activityLabel ?? (snapshot.mode === "live" ? "Live step" : "Held · static input"))}
        </span>
      </div>
      <div className="lnc-hud" aria-label="Network viewport controls">
        <button type="button" title="Zoom out" onClick={() => setZoom(zoom / 1.25)}><AetherIcon name="zoom-out" /></button>
        <span className="lnc-zoom-pct">{Math.round(zoom * 100)}%</span>
        <button type="button" title="Zoom in" onClick={() => setZoom(zoom * 1.25)}><AetherIcon name="zoom-in" /></button>
        <button type="button" title="Fit network to view" onClick={fit}><AetherIcon name="fit" /></button>
      </div>
    </div>
  );
}
