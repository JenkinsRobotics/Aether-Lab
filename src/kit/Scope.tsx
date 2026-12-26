import { useEffect, useRef } from "react";
import { useBoxSize } from "./useSafeFrame";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

export type ScopeRow = { label: string; values: number[]; lo?: number; hi?: number };

/** Telemetry over time: one strip per signal, newest on the right. */
export function Scope({ rows, frame, height = 34 }: { rows: ScopeRow[]; frame: number; height?: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, w = cv.clientWidth, h = rows.length * height, dpr = devicePixelRatio || 1;
    if (w < 4 || h < 4) return;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = css(cv, "--aether-color-accent"), dim = css(cv, "--aether-color-text-dim"), line = css(cv, "--aether-color-border");
    ctx.font = `10px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "top";
    rows.forEach((row, i) => {
      const top = i * height, lo = row.lo ?? Math.min(0, ...row.values), hi = row.hi ?? Math.max(1e-9, ...row.values);
      const y = (v: number) => top + height - 5 - (height - 16) * (v - lo) / (hi - lo || 1);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(0, y(0)); ctx.lineTo(w, y(0)); ctx.stroke();
      ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.beginPath();
      row.values.forEach((v, t) => { const x = w * t / Math.max(1, row.values.length - 1); t ? ctx.lineTo(x, y(v)) : ctx.moveTo(x, y(v)); });
      ctx.stroke();
      ctx.fillStyle = dim; ctx.fillText(row.label, 2, top + 1);
    });
  }, [rows, frame, height, boxSize]);
  return <canvas ref={ref} className="lab-scope" style={{ height: rows.length * height }} role="img" aria-label="Signals over time" />;
}

/** Keep the last `keep` values of each named signal. */
export class History {
  data: Record<string, number[]> = {};
  constructor(public keep = 240) {}
  push(values: Record<string, number>) {
    for (const [k, v] of Object.entries(values)) { const a = (this.data[k] ??= []); a.push(v); if (a.length > this.keep) a.shift(); }
  }
  get(name: string) { return this.data[name] ?? []; }
  clear() { this.data = {}; }
}
