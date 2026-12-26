import { useEffect, useRef } from "react";
import { useBoxSize } from "./useSafeFrame";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

export type Wire = { from: string; to: string; weight: number };
export type Column = { title: string; nodes: string[] };

/** Neurons firing, live. `columns` lays the nodes out left to right; `values` is each node's current output;
 *  `wires` are the connections. Blue = sending a positive value, red = negative, empty = quiet. A wire lights
 *  when its sender is sending. `focus` dims every column except the named ones. `full` = the value that draws
 *  a node at full colour (for neurons whose output is a level, not -1 / 0 / +1). */
export function BoardView({ columns, wires, values, labels = {}, focus, full = 1, frame, onPick }: {
  columns: Column[]; wires: Wire[]; values: Record<string, number>; labels?: Record<string, string>;
  focus?: string[]; full?: number; frame: number; onPick?: (name: string) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const spots = useRef<Record<string, { x: number; y: number; col: number }>>({});
  const boxSize = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, box = cv.parentElement!, w = box.clientWidth, h = box.clientHeight, dpr = devicePixelRatio || 1;
    if (w < 8 || h < 8) return;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pos = css(cv, "--aether-color-accent"), neg = css(cv, "--aether-color-error"), dim = css(cv, "--aether-color-text-dim");
    const line = css(cv, "--aether-color-border"), panel = css(cv, "--aether-color-bg-panel");
    const most = Math.max(...columns.map(c => c.nodes.length)), r = Math.max(6, Math.min(14, (h - 60) / (most * 2.6)));
    const at: typeof spots.current = {};
    columns.forEach((c, ci) => c.nodes.forEach((name, i) => {
      const gap = Math.min((h - 70) / c.nodes.length, r * 4.2);
      at[name] = { x: w * (columns.length === 1 ? 0.5 : 0.14 + 0.76 * ci / (columns.length - 1)), y: h / 2 + 12 + (i - (c.nodes.length - 1) / 2) * gap, col: ci };
    }));
    spots.current = at;
    const lit = (ci: number) => !focus || focus.includes(columns[ci].title);
    columns.forEach((c, ci) => {
      if (focus && lit(ci)) { ctx.fillStyle = css(cv, "--aether-color-bg-hover"); ctx.beginPath(); ctx.roundRect(at[c.nodes[0]].x - 34, 22, 68, h - 30, 12); ctx.fill(); }
    });
    for (const wire of wires) {
      const a = at[wire.from], b = at[wire.to];
      if (!a || !b) continue;
      const drive = wire.weight * (values[wire.from] ?? 0);
      ctx.strokeStyle = drive > 0 ? pos : drive < 0 ? neg : line;
      ctx.globalAlpha = drive ? Math.min(0.9, 0.35 + Math.abs(drive) / full) : 0.5; ctx.lineWidth = drive ? 1.8 : 0.8;
      ctx.setLineDash(wire.weight < 0 ? [5, 4] : []);
      ctx.beginPath(); ctx.moveTo(a.x, a.y);
      if (a.col === b.col) ctx.quadraticCurveTo(a.x + (a === b ? 0 : 52), (a.y + b.y) / 2, b.x, b.y); else ctx.lineTo(b.x, b.y);
      ctx.stroke();
    }
    ctx.setLineDash([]); ctx.lineWidth = 1.5; ctx.font = `11px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "middle"; ctx.textAlign = "center";
    columns.forEach((c, ci) => {
      ctx.globalAlpha = lit(ci) ? 1 : 0.3;
      ctx.fillStyle = dim; ctx.fillText(c.title, at[c.nodes[0]].x, 10);
      for (const name of c.nodes) {
        const p = at[name], v = values[name] ?? 0;
        ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
        ctx.fillStyle = panel; ctx.fill();
        if (v) { ctx.save(); ctx.globalAlpha *= Math.min(1, Math.abs(v) / full); ctx.fillStyle = v > 0 ? pos : neg; ctx.fill(); ctx.restore(); }
        ctx.strokeStyle = dim; ctx.stroke();
        ctx.fillStyle = dim; ctx.fillText(labels[name] ?? name, p.x, p.y + r + 9);
      }
    });
    ctx.globalAlpha = 1;
  }, [columns, wires, values, labels, focus, full, frame, boxSize]);
  return <canvas ref={ref} className="lab-network" role="img" aria-label="Neurons firing"
    onClick={ev => {
      const box = ev.currentTarget.getBoundingClientRect(), x = ev.clientX - box.left, y = ev.clientY - box.top;
      const hit = Object.entries(spots.current).find(([, p]) => Math.hypot(p.x - x, p.y - y) < 16);
      if (hit && onPick) onPick(hit[0]);
    }} />;
}

/** The wires of a dumped board: every non-zero weight, from an input line or from another neuron. */
export function wiresOf(d: { inputs: string[]; names: string[]; win: number[][]; wrec: number[][] }): Wire[] {
  const out: Wire[] = [];
  d.names.forEach((to, i) => {
    d.inputs.forEach((from, e) => { if (d.win[i][e]) out.push({ from, to, weight: Math.sign(d.win[i][e]) }); });
    d.names.forEach((from, k) => { if (d.wrec[i][k]) out.push({ from, to, weight: Math.sign(d.wrec[i][k]) }); });
  });
  return out;
}
