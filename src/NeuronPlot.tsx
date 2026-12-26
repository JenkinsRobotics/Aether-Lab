import { useRef, useState, type PointerEvent } from "react";
import { POINTS, fire, through, type Neuron } from "./neuron";

const S = 360, N = 24; // plot size (px) and shading cells per side
const px = (v: number) => ((v + 1) / 2) * S; // world [-1, 1] → px
const py = (v: number) => ((1 - v) / 2) * S; // y up
const CLASS = ["var(--aether-color-error)", "var(--aether-color-accent)"];

/** The plane the neuron splits: shading where it fires, its line, and the lesson's points.
 *  Draw across it (press, drag, let go) to put the line where you drew. */
export function NeuronPlot({ neuron: n, shade, onDraw }: { neuron: Neuron; shade: boolean; onDraw?: (n: Neuron) => void }) {
  const cell = S / N;
  const start = useRef<{ x: number; y: number } | null>(null);
  const [drag, setDrag] = useState<{ x: number; y: number }[] | null>(null);
  const at = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect();
    return { x: ((e.clientX - box.left) / box.width) * 2 - 1, y: 1 - ((e.clientY - box.top) / box.height) * 2 };
  };
  const down = (e: PointerEvent<SVGSVGElement>) => {
    if (!onDraw) return;
    e.preventDefault();
    window.getSelection?.()?.removeAllRanges();
    e.currentTarget.setPointerCapture(e.pointerId);
    start.current = at(e);
    setDrag([start.current, start.current]);
  };
  const move = (e: PointerEvent<SVGSVGElement>) => {
    if (!start.current || !onDraw) return;
    e.preventDefault();
    const here = at(e), made = through(start.current, here, POINTS);
    setDrag([start.current, here]);
    if (made) onDraw(made); // the line follows the drag
  };
  const up = () => { start.current = null; setDrag(null); };
  // The line w1·x + w2·y + b = 0, solved along whichever axis keeps it finite.
  const line = Math.abs(n.w2) >= Math.abs(n.w1)
    ? n.w2 === 0 ? null : [-1.5, 1.5].map(x => [x, -(n.w1 * x + n.b) / n.w2])
    : [-1.5, 1.5].map(y => [-(n.w2 * y + n.b) / n.w1, y]);
  return <svg className="lab-plot" viewBox={`0 0 ${S} ${S}`} width={S} height={S} role="img" aria-label="Points and the neuron's dividing line. Draw across it to place the line."
    data-draw={onDraw ? "true" : undefined} onPointerDown={down} onPointerMove={move} onPointerUp={up} onPointerCancel={up}>
    {shade && Array.from({ length: N * N }, (_, i) => {
      const cx = i % N, cy = Math.floor(i / N);
      const out = fire(n, ((cx + 0.5) / N) * 2 - 1, 1 - ((cy + 0.5) / N) * 2);
      return <rect key={i} x={cx * cell} y={cy * cell} width={cell} height={cell} fill={CLASS[out]} opacity={0.12} />;
    })}
    <line x1={0} y1={S / 2} x2={S} y2={S / 2} className="lab-axis" />
    <line x1={S / 2} y1={0} x2={S / 2} y2={S} className="lab-axis" />
    {line && <line x1={px(line[0][0])} y1={py(line[0][1])} x2={px(line[1][0])} y2={py(line[1][1])} className="lab-line" />}
    {drag && drag.map((p, i) => <circle key={`d${i}`} cx={px(p.x)} cy={py(p.y)} r={4} className="lab-drawn" />)}
    {POINTS.map((p, i) => {
      const wrong = fire(n, p.x, p.y) !== p.label;
      return <circle key={i} cx={px(p.x)} cy={py(p.y)} r={wrong ? 9 : 7} fill={CLASS[p.label]} className={wrong ? "lab-wrong" : undefined} />;
    })}
  </svg>;
}
