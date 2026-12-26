import { useEffect, useRef } from "react";
import { useBoxSize } from "./useSafeFrame";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

/** The last `size` values of one signal, one per membrane step, in a typed ring (no allocation while running). */
export class Trace {
  buf: Float32Array; head = 0; length = 0;
  constructor(public size = 4000) { this.buf = new Float32Array(size); }
  push(v: number) { this.buf[this.head] = v; this.head = (this.head + 1) % this.size; if (this.length < this.size) this.length++; }
  clear() { this.head = 0; this.length = 0; }
  /** Value `back` steps ago (0 = newest). */
  at(back: number) { return this.buf[(this.head - 1 - back + 2 * this.size) % this.size]; }
}

/** One strip: "line" draws the signal (a membrane voltage, a current), "ticks" draws a mark at every non-zero step
 *  (a spike train). tone picks the colour: blue (pos, the default), red (neg) or grey (dim). */
export type SpikeRow = { label: string; trace: Trace; kind?: "line" | "ticks"; lo?: number; hi?: number; tone?: "pos" | "neg" | "dim"; zero?: number };

/** Membrane voltages and spike trains over time, newest on the right. All traces should be the same size. */
export function SpikeScope({ rows, frame, height = 44, className = "lab-scope" }: { rows: SpikeRow[]; frame: number; height?: number; className?: string }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(ref);
  const tickH = Math.max(24, height / 2); // a spike strip needs room for its label and a visible tick at any height
  const total = rows.reduce((h, r) => h + (r.kind === "ticks" ? tickH : height), 0);
  useEffect(() => {
    const cv = ref.current!, w = cv.clientWidth, dpr = devicePixelRatio || 1;
    if (w < 4 || total < 4) return;
    cv.width = w * dpr; cv.height = total * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const tones = { pos: css(cv, "--aether-color-accent"), neg: css(cv, "--aether-color-error"), dim: css(cv, "--aether-color-text-dim") };
    const line = css(cv, "--aether-color-border");
    ctx.font = `10px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "top";
    let top = 0;
    for (const row of rows) {
      const h = row.kind === "ticks" ? tickH : height, tr = row.trace, size = tr.size, lo = row.lo ?? -90, hi = row.hi ?? 30;
      const y = (v: number) => top + h - 4 - (h - 16) * (Math.min(hi, Math.max(lo, v)) - lo) / (hi - lo);
      ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath();
      const base = row.kind === "ticks" ? top + h - 2 : y(row.zero ?? lo);
      ctx.moveTo(0, base); ctx.lineTo(w, base); ctx.stroke();
      ctx.strokeStyle = tones[row.tone ?? "pos"]; ctx.lineWidth = row.kind === "ticks" ? 1.5 : 1.2; ctx.beginPath();
      // one pixel column covers several steps: draw the column's lowest-to-highest span, so no spike is skipped
      let last = NaN;                                        // the previous column's final value, so columns join up
      for (let px = 0; px < w; px++) {
        const a = Math.floor(px * size / w), b = Math.max(a + 1, Math.floor((px + 1) * size / w));
        let min = Infinity, max = -Infinity;
        if (last === last && row.kind !== "ticks") min = max = last;
        for (let i = a; i < b; i++) {
          const back = size - 1 - i;
          if (back >= tr.length) continue;
          const v = tr.at(back);
          if (v < min) min = v;
          if (v > max) max = v;
          last = v;
        }
        if (min === Infinity) continue;
        if (row.kind === "ticks") { if (max > 0) { ctx.moveTo(px + 0.5, top + 13); ctx.lineTo(px + 0.5, top + h - 2); } }
        else { ctx.moveTo(px + 0.5, y(max) - 0.6); ctx.lineTo(px + 0.5, y(min) + 0.6); }
      }
      ctx.stroke();
      ctx.fillStyle = tones.dim; ctx.fillText(row.label, 2, top + 1);
      top += h;
    }
  }, [rows, frame, height, total, tickH, boxSize]);
  return <canvas ref={ref} className={className} style={{ height: total }} role="img" aria-label="Membrane voltage and spikes over time" />;
}
