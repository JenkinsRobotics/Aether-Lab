import { useEffect, useRef } from "react";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

export type RasterRow = { label: string; spikes: number[]; tone?: "accent" | "text" | "dim" };

/** Spike trains over time: one row per neuron, one mark per spike, newest on the right. `span` = ticks shown. */
export function SpikeRaster({ rows, span, frame, height = 15 }: { rows: RasterRow[]; span: number; frame: number; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!, w = cv.clientWidth, h = rows.length * height, dpr = devicePixelRatio || 1, left = 78;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = { accent: css(cv, "--aether-color-accent"), text: css(cv, "--aether-color-text"), dim: css(cv, "--aether-color-text-dim") };
    ctx.font = `10px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "middle"; ctx.lineWidth = 1.5;
    rows.forEach((row, i) => {
      const top = i * height;
      ctx.fillStyle = ink.dim; ctx.fillText(row.label, 2, top + height / 2);
      ctx.strokeStyle = css(cv, "--aether-color-border"); ctx.beginPath(); ctx.moveTo(left, top + height - 0.5); ctx.lineTo(w, top + height - 0.5); ctx.stroke();
      ctx.strokeStyle = ink[row.tone ?? "accent"]; ctx.beginPath();
      const from = Math.max(0, row.spikes.length - span);
      for (let t = from; t < row.spikes.length; t++) if (row.spikes[t]) {
        const x = left + (w - left - 1) * (t - row.spikes.length + span) / (span - 1);
        ctx.moveTo(x, top + 2); ctx.lineTo(x, top + height - 3);
      }
      ctx.stroke();
    });
  }, [rows, span, frame, height]);
  return <canvas ref={ref} style={{ display: "block", width: "100%", height: rows.length * height, flex: "none" }} role="img" aria-label="Spikes over time" />;
}
