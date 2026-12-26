import { useEffect, useRef, type MouseEvent } from "react";
import { useBoxSize } from "../kit/useSafeFrame";
import type { ActivationKind, Point2D, TrainableMLP, WeightRegime } from "./trainerEngine";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

/** Interactive 2D decision-boundary canvas for live neural network training lessons (nn-2, nn-3, nn-4). */
export function DecisionPlane({
  net,
  points,
  activation,
  regime,
  epoch,
  shade = true,
  highlightHidden,
  showGradient = false,
  paintLabel,
  onAddPoint,
}: {
  net: TrainableMLP;
  points: readonly Point2D[];
  activation: ActivationKind;
  regime: WeightRegime;
  epoch: number;
  shade?: boolean;
  /** Optional index of a first-hidden-layer neuron whose individual linear boundary is drawn dashed */
  highlightHidden?: number | null;
  /** For 1-neuron training: draw the current weight normal & negative gradient direction */
  showGradient?: boolean;
  paintLabel?: 0 | 1 | null;
  onAddPoint?: (pt: Point2D) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(ref);

  useEffect(() => {
    const cv = ref.current;
    const box = cv?.parentElement;
    if (!cv || !box) return;
    const w = box.clientWidth;
    const h = box.clientHeight;
    if (w < 40 || h < 40) return;
    const side = Math.min(w, h);
    const dpr = devicePixelRatio || 1;
    cv.width = Math.round(side * dpr);
    cv.height = Math.round(side * dpr);
    cv.style.width = `${side}px`;
    cv.style.height = `${side}px`;

    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const pos = css(cv, "--aether-color-accent") || "#3b82f6";
    const neg = css(cv, "--aether-color-error") || "#ef4444";
    const ok = css(cv, "--aether-color-ok") || "#22c55e";
    const text = css(cv, "--aether-color-text") || "#f8fafc";
    const border = css(cv, "--aether-color-border") || "#334155";
    const inset = css(cv, "--aether-color-bg-inset") || "#0b1120";

    const px = (x: number) => ((x + 1) / 2) * side;
    const py = (y: number) => ((1 - y) / 2) * side;

    ctx.fillStyle = inset;
    ctx.fillRect(0, 0, side, side);

    net.syncEffectiveWeights(regime);

    // Smooth decision field heatmap
    if (shade) {
      const N = 40;
      const cell = side / N;
      const inp = [0, 0];
      for (let gy = 0; gy < N; gy++) {
        inp[1] = 1 - ((gy + 0.5) / N) * 2;
        for (let gx = 0; gx < N; gx++) {
          inp[0] = ((gx + 0.5) / N) * 2 - 1;
          const { as } = net.forward(inp, activation, regime);
          const p = as[as.length - 1][0];
          const conf = Math.abs(p - 0.5) * 2;
          ctx.fillStyle = p >= 0.5 ? pos : neg;
          ctx.globalAlpha = 0.08 + conf * 0.34;
          ctx.fillRect(gx * cell, gy * cell, cell + 0.6, cell + 0.6);
        }
      }
      ctx.globalAlpha = 1;
    }

    // Axes
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(0, side / 2); ctx.lineTo(side, side / 2);
    ctx.moveTo(side / 2, 0); ctx.lineTo(side / 2, side);
    ctx.stroke();

    // Helper: draw linear boundary w1*x + w2*y + b = 0
    const drawLine = (w1: number, w2: number, b: number, color: string, width: number, dashed = false) => {
      if (Math.hypot(w1, w2) < 1e-6) return;
      const pts: [number, number][] =
        Math.abs(w2) >= Math.abs(w1)
          ? [-1.4, 1.4].map(x => [x, -(w1 * x + b) / w2])
          : [-1.4, 1.4].map(y => [-(w2 * y + b) / w1, y]);
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = width;
      ctx.setLineDash(dashed ? [6, 4] : []);
      ctx.beginPath();
      ctx.moveTo(px(pts[0][0]), py(pts[0][1]));
      ctx.lineTo(px(pts[1][0]), py(pts[1][1]));
      ctx.stroke();
      ctx.restore();
    };

    // Single-neuron exact line + gradient arrow
    if (net.sizes.length === 2 && net.sizes[0] === 2 && net.sizes[1] === 1) {
      const w1 = net.Weff[0][0], w2 = net.Weff[0][1], b = net.b[0][0];
      drawLine(w1, w2, b, text, 2.2, false);
      if (showGradient) {
        const gw1 = net.lastdW[0][0], gw2 = net.lastdW[0][1];
        const gMag = Math.hypot(gw1, gw2);
        if (gMag > 1e-4) {
          const cx = side / 2, cy = side / 2;
          const scale = Math.min(side * 0.28, 36 + gMag * 85);
          const dx = (-gw1 / gMag) * scale;
          const dy = (gw2 / gMag) * scale; // y flipped on screen
          ctx.save();
          ctx.strokeStyle = ok;
          ctx.fillStyle = ok;
          ctx.lineWidth = 2.4;
          ctx.beginPath();
          ctx.moveTo(cx, cy);
          ctx.lineTo(cx + dx, cy + dy);
          ctx.stroke();
          const ang = Math.atan2(dy, dx);
          ctx.beginPath();
          ctx.moveTo(cx + dx, cy + dy);
          ctx.lineTo(cx + dx - 8 * Math.cos(ang - 0.45), cy + dy - 8 * Math.sin(ang - 0.45));
          ctx.lineTo(cx + dx - 8 * Math.cos(ang + 0.45), cy + dy - 8 * Math.sin(ang + 0.45));
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }
      }
    }

    // Selected hidden neuron linear boundary overlay
    if (highlightHidden !== undefined && highlightHidden !== null && net.sizes.length >= 3 && net.sizes[0] === 2) {
      const w1 = net.Weff[0][highlightHidden * 2];
      const w2 = net.Weff[0][highlightHidden * 2 + 1];
      const b = net.b[0][highlightHidden];
      if (w1 !== undefined && w2 !== undefined && b !== undefined) {
        drawLine(w1, w2, b, ok, 2.2, true);
      }
    }

    // Data points (misclassified points get crisp highlight ring)
    for (const p of points) {
      const { as } = net.forward([p.x, p.y], activation, regime);
      const pred = as[as.length - 1][0] >= 0.5 ? 1 : 0;
      const wrong = pred !== p.label;
      ctx.beginPath();
      ctx.arc(px(p.x), py(p.y), wrong ? 6.2 : 4.8, 0, Math.PI * 2);
      ctx.fillStyle = p.label === 1 ? pos : neg;
      ctx.fill();
      if (wrong) {
        ctx.strokeStyle = text;
        ctx.lineWidth = 2;
        ctx.stroke();
      } else {
        ctx.strokeStyle = "rgba(0,0,0,0.45)";
        ctx.lineWidth = 1;
        ctx.stroke();
      }
    }
  }, [net, points, activation, regime, epoch, shade, highlightHidden, showGradient, boxSize]);

  const handleClick = (e: MouseEvent<HTMLCanvasElement>) => {
    if (!onAddPoint || paintLabel === undefined || paintLabel === null) return;
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * 2 - 1;
    const y = 1 - ((e.clientY - r.top) / r.height) * 2;
    onAddPoint({
      x: Math.max(-0.95, Math.min(0.95, x)),
      y: Math.max(-0.95, Math.min(0.95, y)),
      label: paintLabel,
    });
  };

  return (
    <canvas
      ref={ref}
      onClick={handleClick}
      style={{
        cursor: paintLabel !== undefined && paintLabel !== null ? "crosshair" : "default",
        borderRadius: "var(--aether-radius-control)",
      }}
      role="img"
      aria-label="2D training decision boundary plot"
    />
  );
}
