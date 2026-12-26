/** The evolution lab's life view: the parts that show one life of one kept brain. The game itself is the app's
 *  viewport (WorldView); the network firing is drawn in the "Brain" window over it, and the log of the life in
 *  the Inspector and the "This life" window. */
import { useEffect, useRef } from "react";
import { COMMAND, INTER, MOTOR, NEURONS } from "../engine";
import { useBoxSize } from "../kit/useSafeFrame";
import { useTicker } from "../kit/useTicker";
import { type Event, LIFE, PREDATOR, S } from "../worm/life";
import { PAINT } from "../worm/worldArt";
import "../worm/life.css";
import type { LifeSim } from "./labEngine";

const R = LIFE.rules, E = 17;
export const GROUPS = [
  { title: "Eye", names: ["red", "green", "blue", "white"] },
  { title: "Left ear", names: ["low", "mid", "high", "top"] },
  { title: "Right ear", names: ["low", "mid", "high", "top"] },
  { title: "Whiskers", names: ["left", "right"] },
  { title: "Inside", names: ["health", "gained", "lost"] },
];
export const TURN = ["turn left", "straight on", "turn right"];
export type Presentation = "network" | "layers";
const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
const signed = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(Math.abs(v) % 1 ? 2 : 0)}`;
type P = { x: number; y: number };

/** Plays the life while this view is on screen (it is not mounted otherwise, so it costs nothing then). */
export function LifeTicker({ playing, rate, step, after }: { playing: boolean; rate: number; step: () => boolean | void; after: () => void }) {
  useTicker(playing, rate, step, after);
  return null;
}

/** The brain, live: 17 senses in their groups, 12 inter, 6 command and 1 motor neuron, as a wired network or as
 *  rows of cells. Blue is positive, red negative. A wire lights while it carries something; a synapse whose weight
 *  differs from the one the snake was born with is drawn dashed green. */
export function NetworkView({ sim, frame, mode, idle }: { sim: LifeSim; frame: number; mode: Presentation; idle: boolean }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, box = cv.parentElement!, w = box.clientWidth, h = box.clientHeight, dpr = devicePixelRatio || 1;
    if (w < 40 || h < 40) return;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pos = css(cv, "--aether-color-accent"), neg = css(cv, "--aether-color-error"), dim = css(cv, "--aether-color-text-dim"), text = css(cv, "--aether-color-text");
    const line = css(cv, "--aether-color-border"), panel = css(cv, "--aether-color-bg-panel"), inset = css(cv, "--aether-color-bg-inset"), ok = css(cv, "--aether-color-ok");
    const font = css(cv, "--aether-font-family");
    const { data: b, senses: x, outputs: z, charges: v, weights: now, born } = sim;
    ctx.textBaseline = "middle";

    if (mode === "layers") {                                 // each layer as rows of cells: output above, charge below
      // laid out for a narrow panel: the senses take one row per pair of groups, the inter neurons two rows of six
      const left = 8, cell = Math.max(14, Math.min(24, (w - 2 * left - 10) / 8)), size = cell - 5, bar = 16;
      let top = 4;
      const title = (t: string) => { ctx.font = `600 10px ${font}`; ctx.fillStyle = text; ctx.textAlign = "left"; ctx.fillText(t, left, top + 7); top += 16; };
      const draw = (cx: number, value: number, charge: number | null, thr: number, label: string) => {
        ctx.fillStyle = inset; ctx.fillRect(cx, top, size, size);
        if (value) { ctx.globalAlpha = Math.min(1, 0.25 + 0.75 * Math.abs(value)); ctx.fillStyle = value > 0 ? pos : neg; ctx.fillRect(cx, top, size, size); ctx.globalAlpha = 1; }
        ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.strokeRect(cx + 0.5, top + 0.5, size - 1, size - 1);
        if (charge !== null) {                               // charge against the threshold: a bar from the middle, ticks at ±threshold
          const by = top + size + 3, mid = by + bar / 2, part = Math.max(-1.5, Math.min(1.5, charge / (thr || 1)));
          ctx.fillStyle = inset; ctx.fillRect(cx + size / 2 - 3, by, 6, bar);
          ctx.fillStyle = part > 0 ? pos : neg; ctx.fillRect(cx + size / 2 - 3, part > 0 ? mid - part * bar / 3 : mid, 6, Math.abs(part) * bar / 3);
          ctx.fillStyle = text; ctx.fillRect(cx + size / 2 - 5, mid - bar / 3, 10, 1); ctx.fillRect(cx + size / 2 - 5, mid + bar / 3, 10, 1);
        }
        if (label) { ctx.font = `9px ${font}`; ctx.fillStyle = dim; ctx.textAlign = "center"; ctx.fillText(label, cx + size / 2, top + size + (charge === null ? 8 : bar + 10)); }
      };
      title("Senses");
      let e = 0, cx = left;
      GROUPS.forEach((g, gi) => {                            // eye + left ear; right ear + whiskers; inside
        if (gi === 2 || gi === 4) { cx = left; top += size + 26; }
        const start = cx;
        g.names.forEach(() => { draw(cx, x[e], null, 1, ""); e++; cx += cell; });
        ctx.font = `9px ${font}`; ctx.fillStyle = dim; ctx.textAlign = "center"; ctx.fillText(g.title, (start + cx - 5) / 2, top + size + 9);
        cx += 10;
      });
      top += size + 30;
      let n0 = 0;
      for (const row of [{ title: "Inter", n: INTER }, { title: "Command", n: COMMAND }, { title: "Motor", n: 1 }]) {
        title(row.title);
        for (let k = 0; k < row.n; k++) {
          if (k && k % 6 === 0) top += size + bar + 22;
          draw(left + (k % 6) * (cell + 4), z[n0 + k], v[n0 + k], b.thr[n0 + k], row.n > 1 ? String(k + 1) : "");
        }
        n0 += row.n; top += size + bar + 26;
      }
      return;
    }

    const x0 = Math.max(56, w * 0.24), span = w - x0 - 22, col = [x0, x0 + span * 0.38, x0 + span * 0.74, w - 22];
    const rowsN = E + GROUPS.length, gap = (h - 30) / rowsN, r = Math.max(3.5, Math.min(8, gap * 0.4));
    const yOf = (i: number, n: number, pad: number) => n === 1 ? 24 + (h - 30) / 2 : 30 + pad + (h - 42 - 2 * pad) * i / (n - 1);
    const sense: P[] = [];
    let row = 0;
    GROUPS.forEach(g => {                                    // a group's name is a line above its senses
      ctx.font = `600 10px ${font}`; ctx.fillStyle = text; ctx.textAlign = "left"; ctx.fillText(g.title, 2, 24 + (row + 0.5) * gap);
      row++;
      g.names.forEach(() => { sense.push({ x: col[0], y: 24 + (row + 0.5) * gap }); row++; });
    });
    const node: P[] = Array.from({ length: NEURONS }, (_, i) => i < INTER ? { x: col[1], y: yOf(i, INTER, 0) } : i < MOTOR ? { x: col[2], y: yOf(i - INTER, COMMAND, h * 0.12) } : { x: col[3], y: yOf(0, 1, 0) });
    const wire = (a: P, c: P, carried: number, changed: boolean) => {
      if (!idle && !carried && !changed) return;
      ctx.strokeStyle = changed ? ok : carried > 0 ? pos : carried < 0 ? neg : line;
      ctx.globalAlpha = changed ? 0.95 : carried ? Math.min(0.9, 0.3 + Math.abs(carried)) : 0.35; ctx.lineWidth = changed ? 1.8 : carried ? 1.6 : 0.6;
      ctx.setLineDash(changed ? [4, 3] : []);
      ctx.beginPath(); ctx.moveTo(a.x, a.y);
      if (a.x === c.x) ctx.quadraticCurveTo(a.x + Math.min(46, span * 0.2), (a.y + c.y) / 2, c.x, c.y); else ctx.lineTo(c.x, c.y);          // command to command: a loop out to the side
      ctx.stroke();
    };
    for (let pass = 0; pass < 2; pass++) for (let i = 0; i < NEURONS; i++) {                                           // idle wires first, lit ones on top
      for (let e = 0; e < E; e++) {
        const wgt = i < INTER ? now[i * E + e] : b.win[i * E + e], changed = i < INTER && wgt !== born[i * E + e], carried = Math.abs(x[e]) < 0.02 ? 0 : wgt * x[e];
        if ((wgt || changed) && (pass === 1) === (carried !== 0 || changed)) wire(sense[e], node[i], carried, changed);
      }
      for (let k = 0; k < NEURONS; k++) {
        const wgt = b.wrec[i * NEURONS + k], carried = wgt * z[k];
        if (wgt && k !== i && (pass === 1) === (carried !== 0)) wire(node[k], node[i], carried, false);
      }
    }
    ctx.setLineDash([]); ctx.globalAlpha = 1;
    const dot = (p: P, value: number, charge: number | null, thr: number) => {
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = panel; ctx.fill();
      if (value) { ctx.save(); ctx.globalAlpha = Math.min(1, 0.2 + 0.8 * Math.abs(value)); ctx.fillStyle = value > 0 ? pos : neg; ctx.fill(); ctx.restore(); }
      ctx.lineWidth = 1.2; ctx.strokeStyle = value ? (value > 0 ? pos : neg) : dim; ctx.stroke();
      if (charge !== null && charge !== 0) {                 // an arc round the neuron: its charge as a part of its threshold
        const part = Math.max(-1, Math.min(1, charge / (thr || 1)));
        ctx.beginPath(); ctx.arc(p.x, p.y, r + 3, -Math.PI / 2, -Math.PI / 2 + part * 2 * Math.PI, part < 0);
        ctx.lineWidth = 2; ctx.strokeStyle = part > 0 ? pos : neg; ctx.globalAlpha = 0.85; ctx.stroke(); ctx.globalAlpha = 1;
      }
    };
    const names = GROUPS.flatMap(g => g.names);
    ctx.font = `10px ${font}`;
    sense.forEach((p, e) => { dot(p, x[e], null, 1); ctx.fillStyle = dim; ctx.textAlign = "right"; ctx.fillText(names[e], p.x - r - 5, p.y); });
    node.forEach((p, i) => dot(p, z[i], v[i], b.thr[i]));
    ctx.font = `10px ${font}`; ctx.fillStyle = dim; ctx.textAlign = "center";
    ["Senses", "Inter", "Command", "Motor"].forEach((t, i) => ctx.fillText(t, i === 0 ? col[0] - 14 : Math.min(col[i], w - 16), w < 280 && i % 2 ? 19 : 8));   // two lines where the columns are close
  }, [sim, frame, mode, idle, size]);
  return <canvas ref={ref} role="img" aria-label={mode === "layers" ? "The brain as four rows of cells: senses, inter, command and motor, with outputs and charges" : "The brain as a network: 17 senses and 19 neurons firing"} />;
}

/** The plain 64 x 64 grid, shown only where the world renderer cannot start (no WebGPU and no WebGL2). */
export function PlainBoard({ sim, frame }: { sim: LifeSim; frame: number }) {
  const ref = useRef<HTMLCanvasElement>(null);
  useEffect(() => {
    const cv = ref.current!, w = Math.min(cv.clientWidth, cv.clientHeight), dpr = devicePixelRatio || 1, g = sim.game, cell = w / S;
    cv.width = cv.height = w * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.fillStyle = css(cv, "--aether-color-ok");
    for (let i = 0; i < S * S; i++) if (g.isBody(i)) ctx.fillRect((i % S) * cell, Math.floor(i / S) * cell, cell, cell);
    ctx.fillStyle = css(cv, "--aether-color-text");
    ctx.fillRect(g.c * cell - 0.5, g.r * cell - 0.5, cell + 1, cell + 1);
    const [cells, there] = g.items(), rad = Math.max(3, cell * 0.85);
    cells.forEach((at, i) => {
      if (!there[i]) return;
      const x = (at % S + 0.5) * cell, y = (Math.floor(at / S) + 0.5) * cell;
      ctx.fillStyle = PAINT[g.colour[i]]; ctx.globalAlpha = i === PREDATOR && g.rest > 0 ? 0.45 : 1;
      ctx.beginPath();
      if (i === PREDATOR) { const d = rad * 1.6; ctx.moveTo(x, y - d); ctx.lineTo(x + d, y); ctx.lineTo(x, y + d); ctx.lineTo(x - d, y); ctx.closePath(); }
      else ctx.arc(x, y, rad, 0, 2 * Math.PI);
      ctx.fill(); ctx.globalAlpha = 1;
    });
  }, [sim, frame]);
  return <canvas ref={ref} className="life-board" role="img" aria-label="The snake, three coloured things and the predator on a 64 by 64 grid" />;
}

function LogLine({ ev, colour }: { ev: Event; colour: number[] }) {
  const c = ev.thing === undefined ? -1 : colour[ev.thing], name = c < 0 ? "" : LIFE.colours[c];
  const dot = c < 0 ? null : <i className="life-dot" style={{ background: PAINT[c] }} />;
  return <li><span>{ev.move}</span><span className={ev.kind === "ate" ? "lab-pos" : "lab-neg"}>
    {ev.kind === "ate" && <>{dot}ate {name}: {signed(ev.health)} health</>}
    {ev.kind === "poisoned" && <>{dot}ate {name}: {signed(ev.health)} health, cannot move for {R.stuck} moves</>}
    {ev.kind === "bitten" && <>{dot}bitten by {name}: {signed(ev.health)} health</>}
    {ev.kind === "bumped" && <>bumped: {signed(ev.health)} health</>}
  </span></li>;
}

/** What happened to the snake in this life, newest first. */
export function LifeLog({ sim }: { sim: LifeSim }) {
  return <ol className="life-log" aria-label="What happened to the snake, newest first">
    {sim.events.length === 0 && <li><span>—</span><span className="lab-dim">Nothing has happened to it yet.</span></li>}
    {sim.events.slice(-80).reverse().map((ev, i) => <LogLine key={`${ev.move}-${ev.kind}-${i}`} ev={ev} colour={sim.colours} />)}
  </ol>;
}
