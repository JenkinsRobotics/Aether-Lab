import { useEffect, useRef } from "react";
import { centre } from "./digits";

const S = 280; // pad size: ten pad pixels per network pixel

/** MNIST preprocessing: crop the ink, fit it in a 20×20 box, then centre its mass in 28×28. */
function toInput(pad: HTMLCanvasElement): number[] {
  const { data } = pad.getContext("2d", { willReadFrequently: true })!.getImageData(0, 0, S, S);
  let x0 = S, y0 = S, x1 = -1, y1 = -1;
  for (let i = 3; i < data.length; i += 4) if (data[i]) {
    const p = (i - 3) / 4, x = p % S, y = Math.floor(p / S);
    x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y);
  }
  if (x1 < 0) return Array(784).fill(0);
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const small = document.createElement("canvas"); small.width = small.height = 28;
  const ctx = small.getContext("2d")!;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(pad, x0, y0, bw, bh, (28 - bw * s) / 2, (28 - bh * s) / 2, bw * s, bh * s);
  const px = ctx.getImageData(0, 0, 28, 28).data;
  return centre(Array.from({ length: 784 }, (_, i) => px[i * 4 + 3] / 255));
}

/** A 280×280 drawing pad. Reports the network's 784 inputs while you draw (`done` on pen up); `load` clears it or shows an image. */
export function DigitPad({ brush, load, onInput }: {
  brush: number; load: { key: number; pixels: number[] | null }; onInput: (input: number[], done: boolean) => void;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const last = useRef<[number, number] | null>(null);
  const frame = useRef(0);

  useEffect(() => {
    const pad = ref.current!, ctx = pad.getContext("2d", { willReadFrequently: true })!;
    ctx.clearRect(0, 0, S, S);
    if (!load.pixels) return;
    const small = document.createElement("canvas"); small.width = small.height = 28;
    const img = new ImageData(28, 28);
    load.pixels.forEach((v, i) => img.data[i * 4 + 3] = v * 255);
    small.getContext("2d")!.putImageData(img, 0, 0);
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(small, 0, 0, S, S);
    ctx.globalCompositeOperation = "source-in"; // tint the example with the ink colour
    ctx.fillStyle = getComputedStyle(pad).color; ctx.fillRect(0, 0, S, S);
    ctx.globalCompositeOperation = "source-over";
  }, [load]);

  const at = (e: React.PointerEvent<HTMLCanvasElement>): [number, number] => {
    const r = e.currentTarget.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * S, ((e.clientY - r.top) / r.height) * S];
  };
  const stroke = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const pad = e.currentTarget, ctx = pad.getContext("2d", { willReadFrequently: true })!, p = at(e), from = last.current ?? p;
    ctx.strokeStyle = getComputedStyle(pad).color; ctx.lineWidth = brush; ctx.lineCap = ctx.lineJoin = "round";
    ctx.beginPath(); ctx.moveTo(...from); ctx.lineTo(...p); ctx.stroke();
    last.current = p;
    cancelAnimationFrame(frame.current);
    frame.current = requestAnimationFrame(() => onInput(toInput(pad), false));
  };

  return <canvas ref={ref} className="lab-pad" width={S} height={S} aria-label="Drawing pad: draw a digit"
    onPointerDown={e => { e.currentTarget.setPointerCapture(e.pointerId); last.current = null; stroke(e); }}
    onPointerMove={e => { if (last.current) stroke(e); }}
    onPointerUp={e => { if (!last.current) return; last.current = null; cancelAnimationFrame(frame.current); onInput(toInput(e.currentTarget), true); }} />;
}
