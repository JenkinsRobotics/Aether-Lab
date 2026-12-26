import { useEffect, useRef, useState } from "react";
import type { Net } from "./digits";

export type Pick = { layer: number; index: number } | null; // layer 1–3: hidden 1, hidden 2, output

type Layout = { cell: number; gx: number; gy: number; cols: number[]; r: number; ys: (layer: number, i: number) => number };

function layout(w: number, h: number, sizes: number[]): Layout {
  const cell = Math.max(3, Math.floor(Math.min(h * 0.62, w * 0.36) / 28)), gx = 12, gy = (h - cell * 28) / 2;
  const left = gx + cell * 28, span = w - left - 64;
  const r = Math.max(4, Math.min(13, (h - 56) / (16 * 2.8)));
  const cols = [0.32, 0.64, 0.94].map(f => left + span * f);
  const ys = (layer: number, i: number) => {
    const n = sizes[layer], gap = Math.min((h - 56) / n, r * 2.8);
    return h / 2 + 12 + (i - (n - 1) / 2) * gap;
  };
  return { cell, gx, gy, cols, r, ys };
}

/** The whole network on one canvas: the 28×28 input, every neuron's activation, and the connections doing the most work. */
export function NetworkView({ net, acts, threshold, edges, pick, onPick }: {
  net: Net; acts: number[][]; threshold: number; edges: boolean; pick: Pick; onPick: (p: Pick) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const [size, setSize] = useState({ w: 600, h: 420 });

  useEffect(() => {
    const el = ref.current!.parentElement!;
    const ro = new ResizeObserver(([e]) => setSize({ w: Math.floor(e.contentRect.width), h: Math.floor(e.contentRect.height) }));
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useEffect(() => {
    const cv = ref.current!, dpr = devicePixelRatio || 1;
    cv.width = size.w * dpr; cv.height = size.h * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const css = getComputedStyle(cv), v = (n: string) => css.getPropertyValue(n).trim();
    const ink = v("--aether-color-text"), dim = v("--aether-color-text-dim"), line = v("--aether-color-border");
    const pos = v("--aether-color-accent"), neg = v("--aether-color-error"), font = v("--aether-font-family");
    const L = layout(size.w, size.h, net.sizes);
    const node = (layer: number, i: number): [number, number] => layer === 0
      ? [L.gx + (i % 28 + 0.5) * L.cell, L.gy + (Math.floor(i / 28) + 0.5) * L.cell]
      : [L.cols[layer - 1], L.ys(layer, i)];

    // Connections: strength = |weight| × the activation feeding it, scaled per layer so the strongest is opaque.
    if (edges) net.layers.forEach((layer, li) => {
      const src = acts[li], to = li + 1;
      const strength = (j: number, k: number) => Math.abs(layer.weights[j][k]) * src[k];
      const show = (j: number, k: number) => !pick || (pick.layer === to && pick.index === j) || (pick.layer === li && pick.index === k);
      let max = 1e-9;
      layer.weights.forEach((row, j) => row.forEach((_, k) => { if (show(j, k)) max = Math.max(max, strength(j, k)); }));
      ctx.lineWidth = li === 0 ? 0.6 : 1.2;
      layer.weights.forEach((row, j) => row.forEach((w, k) => {
        if (!show(j, k)) return;
        const a = strength(j, k) / max;
        if (a <= threshold) return;
        ctx.globalAlpha = a * 0.85; ctx.strokeStyle = w > 0 ? pos : neg;
        ctx.beginPath(); ctx.moveTo(...node(li, k)); ctx.lineTo(...node(to, j)); ctx.stroke();
      }));
    });
    ctx.globalAlpha = 1;

    // Input: one square per pixel, brightness = the input value.
    ctx.strokeStyle = line; ctx.lineWidth = 1;
    ctx.strokeRect(L.gx - 0.5, L.gy - 0.5, L.cell * 28 + 1, L.cell * 28 + 1);
    ctx.fillStyle = ink;
    acts[0].forEach((a, i) => { if (a > 0.01) { ctx.globalAlpha = a; ctx.fillRect(L.gx + (i % 28) * L.cell, L.gy + Math.floor(i / 28) * L.cell, L.cell, L.cell); } });
    ctx.globalAlpha = 1;

    // Neurons: fill = activation. The output column is labelled with its digit and probability.
    const best = acts[3].indexOf(Math.max(...acts[3]));
    ctx.font = `12px ${font}`; ctx.textBaseline = "middle";
    for (let layer = 1; layer <= 3; layer++) acts[layer].forEach((a, i) => {
      const [x, y] = node(layer, i), chosen = pick?.layer === layer && pick.index === i;
      ctx.beginPath(); ctx.arc(x, y, L.r, 0, Math.PI * 2);
      ctx.globalAlpha = a; ctx.fillStyle = ink; ctx.fill(); ctx.globalAlpha = 1;
      ctx.lineWidth = chosen ? 2.5 : 1; ctx.strokeStyle = chosen ? pos : line; ctx.stroke();
      if (layer === 3) {
        ctx.fillStyle = i === best ? ink : dim;
        ctx.fillText(`${i}  ${Math.round(a * 100)}%`, x + L.r + 8, y);
      }
    });
    ctx.fillStyle = dim; ctx.textAlign = "center"; ctx.textBaseline = "alphabetic";
    ctx.font = `${size.w < 460 ? 10 : 12}px ${font}`;
    ctx.fillText(size.w < 460 ? "28×28 input" : "784 inputs (28×28)", L.gx + L.cell * 14, L.gy - 10);
    const headers = size.w < 480 ? ["H1 · 16", "H2 · 16", "Out · 10"] : ["Hidden 1 · 16", "Hidden 2 · 16", "Output · 10"];
    headers.forEach((t, i) => ctx.fillText(t, L.cols[i], 18));
    ctx.textAlign = "start";
  }, [net, acts, threshold, edges, pick, size]);

  const click = (e: React.MouseEvent<HTMLCanvasElement>) => {
    const r = e.currentTarget.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top;
    const L = layout(size.w, size.h, net.sizes);
    for (let layer = 1; layer <= 3; layer++) for (let i = 0; i < net.sizes[layer]; i++)
      if (Math.hypot(x - L.cols[layer - 1], y - L.ys(layer, i)) <= L.r + 4) return onPick(pick?.layer === layer && pick.index === i ? null : { layer, index: i });
    onPick(null);
  };

  return <canvas ref={ref} className="lab-network" style={{ width: size.w, height: size.h }} onClick={click}
    role="img" aria-label="The network: input pixels, two hidden layers of 16 neurons, and 10 outputs. Click a neuron to inspect it." />;
}

/** A neuron's incoming weights as a grid: blue pushes it up, red pushes it down. */
export function WeightMap({ weights, cols }: { weights: number[]; cols: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const rows = Math.ceil(weights.length / cols);
  useEffect(() => {
    const cv = ref.current!, ctx = cv.getContext("2d")!, css = getComputedStyle(cv);
    const pos = css.getPropertyValue("--aether-color-accent").trim(), neg = css.getPropertyValue("--aether-color-error").trim();
    const max = Math.max(...weights.map(Math.abs)) || 1;
    ctx.clearRect(0, 0, cols, rows);
    weights.forEach((w, i) => { ctx.globalAlpha = Math.abs(w) / max; ctx.fillStyle = w > 0 ? pos : neg; ctx.fillRect(i % cols, Math.floor(i / cols), 1, 1); });
  }, [weights, cols, rows]);
  return <canvas ref={ref} className="lab-weights" width={cols} height={rows} aria-label="Incoming weights" />;
}
