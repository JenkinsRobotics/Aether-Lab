import { type ReactNode, useEffect, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Slides, type Slide } from "../kit/Slides";
import { useBoxSize, useSafeFrame, useThemeKey } from "../kit/useSafeFrame";
import { groundBackdrop } from "./backdrop";
import "./life.css";
import { BRAIN, Brain, COMMAND, E, Game, H, INTER, S, randomGame } from "./worm";

const SENSE = ["wall L", "wall A", "wall R", "food A", "food B", "food L", "food R"];
const TURN = ["turn left", "straight on", "turn right"];
const neuronName = (i: number) => i < INTER ? `inter ${i + 1}` : i < INTER + COMMAND ? `command ${i - INTER + 1}` : "motor";
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();

export type Focus = "all" | "senses" | "inter" | "command" | "motor";
const M = BRAIN.measured;
/** The lesson, one idea per slide. `focus` lights the part of the brain the slide is about. */
const SLIDES: (Slide<Focus> & { focus: Focus })[] = [
  { title: "A brain with 19 neurons", focus: "all", body: [
    "The worm C. elegans has 302 neurons. Researchers wired 19 neurons in the layout of its brain and steered a car with them.",
    "Here the same layout plays Snake. Press play and watch it." ] },
  { title: "What it senses", focus: "senses", body: [
    "Seven senses, each 0 or 1, all relative to where the head points.",
    "Three say a wall or its own body is right next to the head: left, ahead, right. Four say where the food is: ahead, behind, left, right." ] },
  { title: "Twelve inter neurons", focus: "inter", body: [
    "Each inter neuron adds up the senses it is wired to. Every wire is −1, 0 or +1: against, not connected, or for.",
    "If the total passes the neuron's threshold it sends +1. If it falls below minus the threshold it sends −1. Otherwise it stays quiet." ] },
  { title: "Six command neurons, in a loop", focus: "command", body: [
    "The command neurons read the inter neurons and each other. That loop is where a decision settles.",
    "Watch them hold a pattern while the snake runs straight, then change when a wall or the food turns up." ] },
  { title: "One motor neuron", focus: "motor", body: [
    "The whole brain ends in a single neuron. It can say three things, so it can steer.",
    "Red is −1: turn left. Blue is +1: turn right. Empty is 0: straight on." ] },
  { title: "Nobody wired it", focus: "all", body: [
    `Evolution did. ${M.population} snakes with random wiring play; the ${M.kept} that eat most are kept and copied with small changes. That was repeated ${M.generations} times.`,
    `Measured over ${M.games} games it had never seen, this brain eats ${M.meanFood.toFixed(1)} food per game. A hand-written rule (go to the food unless it kills you) eats ${M.handRule.toFixed(1)}.` ] },
  { title: "Your turn", focus: "all", body: [
    "The brain is in the Brain window, over the game. Click any neuron there to switch it off and see what the worm can no longer do. You can drag the window by its title, and close or reopen it from the View tab.",
    "The challenge: find the one neuron it cannot play without." ] },
];

export type Sim = { game: Game; brain: Brain; x: number[]; turn: number };
const fresh = (): Sim => ({ game: randomGame(), brain: new Brain(), x: Array(E).fill(0), turn: 0 });

/** Speeds a game can be stepped through from the ribbon, in moves per second. */
export const SPEEDS = [2, 5, 10, 20, 30, 60, 120, 300, 600];
/** the next slower (-1) or faster (+1) of the speeds; the same speed if there is none */
export const nextSpeed = (now: number, way: -1 | 1, speeds = SPEEDS) =>
  (way > 0 ? speeds.find(v => v > now) : [...speeds].reverse().find(v => v < now)) ?? now;

/** The 64 x 64 grid as the app's viewport: the board is fitted in the rectangle the shell's bars and cards leave
 *  clear, and the ground fills the rest of the window. `children` are the chips of the HUD over it. */
export function SnakeView({ sim, frame, card = false, children, status }: { sim: Sim; frame: number; card?: boolean; children?: ReactNode; status?: ReactNode }) {
  const outer = useRef<HTMLDivElement>(null), safe = useRef<HTMLDivElement>(null), ref = useRef<HTMLCanvasElement>(null);
  const box = useSafeFrame(outer, safe), theme = useThemeKey();
  useEffect(() => {
    const cv = ref.current!, dpr = devicePixelRatio || 1, g = sim.game;
    if (box.width < 2 || box.height < 2) return;
    cv.width = Math.round(box.width * dpr); cv.height = Math.round(box.height * dpr);
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const top = box.top + HUD, w = box.width - box.left - box.right, h = box.height - top - box.bottom;
    const cell = Math.max(2, Math.floor(Math.min(w, h) / S * dpr) / dpr), side = cell * S;      // whole device pixels: crisp cells
    const x0 = Math.round(box.left + (w - side) / 2), y0 = Math.round(top + (h - side) / 2);
    ctx.fillStyle = "rgba(0, 0, 0, 0.35)"; ctx.fillRect(x0 - 5, y0 - 3, side + 10, side + 10);  // the board's shadow on the ground
    ctx.fillStyle = css(cv, "--aether-color-border"); ctx.fillRect(x0 - 2, y0 - 2, side + 4, side + 4);
    ctx.fillStyle = css(cv, "--aether-color-bg-inset"); ctx.fillRect(x0, y0, side, side);
    ctx.fillStyle = css(cv, "--aether-color-text");
    for (let i = 0; i < S * S; i++) if (g.isBody(i)) ctx.fillRect(x0 + (i % S) * cell, y0 + Math.floor(i / S) * cell, cell, cell);
    ctx.fillStyle = css(cv, "--aether-color-accent");
    ctx.fillRect(x0 + g.c * cell, y0 + g.r * cell, cell, cell);
    ctx.fillStyle = css(cv, "--aether-color-ok");
    ctx.beginPath();
    ctx.arc(x0 + (g.food % S + 0.5) * cell, y0 + (Math.floor(g.food / S) + 0.5) * cell, Math.max(2.5, cell * 0.7), 0, 2 * Math.PI);
    ctx.fill();
  }, [sim, frame, box, theme]);
  return <div ref={outer} className="lab-viewport" style={{ backgroundImage: groundBackdrop() }}>
    <canvas ref={ref} role="img" aria-label="Snake on a 64 by 64 grid" />
    <div ref={safe} className="lab-safe" data-card={card}>
      <div className="life-hud">{children}</div>
      {status && <div className="life-hud-status">{status}</div>}
    </div>
  </div>;
}
/** the height of the HUD row at the top of the clear rectangle; the board starts below it */
const HUD = 36;

/** Every neuron's output, live: senses, 12 inter, 6 command, 1 motor. Click a neuron to switch it off
 *  (where the lesson gives `onToggle`). Draws the wires of whichever brain `sim` is running. */
export function BrainView({ sim, frame, off, edges, focus, onToggle }: { sim: Sim; frame: number; off: Set<number>; edges: boolean; focus: Focus; onToggle?: (i: number) => void }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const spots = useRef<{ x: number; y: number }[]>([]);
  const size = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, box = cv.parentElement!, w = box.clientWidth, h = box.clientHeight, dpr = devicePixelRatio || 1;
    if (w < 40 || h < 40) return;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pos = css(cv, "--aether-color-accent"), neg = css(cv, "--aether-color-error"), dim = css(cv, "--aether-color-text-dim"), line = css(cv, "--aether-color-border"), panel = css(cv, "--aether-color-bg-panel");
    const x0 = Math.max(52, w * 0.2), col = [x0, x0 + (w - x0 - 22) * 0.36, x0 + (w - x0 - 22) * 0.72, w - 22], r = Math.max(5, Math.min(11, h / 34));
    const lit = (c: number) => focus === "all" || focus === ["senses", "inter", "command", "motor"][c];
    if (focus !== "all") {                                            // the column the slide is about
      const c = ["senses", "inter", "command", "motor"].indexOf(focus);
      ctx.fillStyle = css(cv, "--aether-color-bg-hover"); ctx.beginPath(); ctx.roundRect(col[c] - 22, 18, 44, h - 24, 12); ctx.fill();
    }
    const y = (i: number, n: number) => 28 + (h - 44) * (n === 1 ? 0.5 : i / (n - 1));
    const sense = Array.from({ length: E }, (_, e) => ({ x: col[0], y: y(e, E) }));
    const node = Array.from({ length: H }, (_, i) => i < INTER ? { x: col[1], y: y(i, INTER) } : i < INTER + COMMAND ? { x: col[2], y: y(i - INTER, COMMAND) } : { x: col[3], y: h / 2 });
    spots.current = node;
    const wire = (a: { x: number; y: number }, b: { x: number; y: number }, drive: number) => {
      if (!edges && !drive) return;
      ctx.strokeStyle = drive > 0 ? pos : drive < 0 ? neg : line;
      ctx.globalAlpha = drive ? 0.85 : 0.35; ctx.lineWidth = drive ? 1.6 : 0.7;
      ctx.beginPath(); ctx.moveTo(a.x, a.y);
      if (a.x === b.x) ctx.quadraticCurveTo(a.x + Math.min(46, w * 0.12), (a.y + b.y) / 2, b.x, b.y); else ctx.lineTo(b.x, b.y); // the command loop
      ctx.stroke();
    };
    const { win, wrec } = sim.brain.w;                                // the wires of the brain that is playing
    for (let i = 0; i < H; i++) {
      for (let e = 0; e < E; e++) if (win[i][e]) wire(sense[e], node[i], win[i][e] * sim.x[e]);
      for (let k = 0; k < H; k++) if (wrec[i][k] && k !== i) wire(node[k], node[i], wrec[i][k] * sim.brain.z[k]);
    }
    ctx.globalAlpha = 1; ctx.lineWidth = 1.5; ctx.font = `11px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "middle";
    const dot = (p: { x: number; y: number }, v: number, dead: boolean, c: number) => {
      ctx.globalAlpha = lit(c) ? 1 : 0.3;
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = v > 0 ? pos : v < 0 ? neg : panel; ctx.fill();
      ctx.setLineDash(dead ? [3, 3] : []); ctx.strokeStyle = dim; ctx.stroke(); ctx.setLineDash([]);
    };
    sense.forEach((p, e) => { dot(p, sim.x[e], false, 0); ctx.fillStyle = dim; ctx.textAlign = "right"; ctx.fillText(SENSE[e], p.x - r - 5, p.y); });
    node.forEach((p, i) => dot(p, sim.brain.z[i], off.has(i), i < INTER ? 1 : i < INTER + COMMAND ? 2 : 3));
    ctx.globalAlpha = 1; ctx.fillStyle = dim; ctx.textAlign = "center";
    ["Senses", "Inter", "Command", "Motor"].forEach((t, i) => ctx.fillText(t, Math.min(col[i], w - 18), w < 280 && i % 2 ? 19 : 8));   // two lines where the columns are close
  }, [sim, frame, off, edges, focus, size]);
  return <canvas ref={ref} role="img" aria-label="The worm's 19 neurons firing"
    onClick={ev => {
      if (!onToggle) return;
      const box = ev.currentTarget.getBoundingClientRect(), x = ev.clientX - box.left, y = ev.clientY - box.top;
      const hit = spots.current.findIndex(p => Math.hypot(p.x - x, p.y - y) < 14);
      if (hit >= 0) onToggle(hit);
    }} />;
}

/** Games: Worm, episode 1 - a 19-neuron worm brain plays Snake, live. */
export function useWormLesson(workspace = "learn"): LessonView {
  const sim = useRef<Sim>(null as unknown as Sim);
  if (!sim.current) sim.current = fresh();
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(60);
  const [noise, setNoise] = useState(0);
  const [edges, setEdges] = useState(true);
  const [off, setOff] = useState<Set<number>>(new Set());
  const [log, setLog] = useState<{ food: number; off: number[] }[]>([]);
  const [slide, setSlide] = useState(0);
  const live = useRef({ noise, off });
  live.current = { noise, off };

  const move = () => {
    const s = sim.current;
    if (!s.game.alive) return false;
    s.x = s.game.senses().map(v => v + live.current.noise * gauss());
    s.turn = s.brain.move(s.x, live.current.off);
    s.game.step(s.turn);
    if (!s.game.alive) setLog(l => [...l, { food: s.game.score, off: [...live.current.off] }]);
    return s.game.alive;
  };
  useEffect(() => {
    if (!playing) return;
    let owed = 0, last = performance.now();
    const id = setInterval(() => {
      const now = performance.now();
      owed += (now - last) / 1000 * speed; last = now;
      let alive = true;
      for (; owed >= 1 && alive; owed--) alive = move();
      setFrame(f => f + 1);
      if (!alive) setPlaying(false);
    }, 16);
    return () => clearInterval(id);
  }, [playing, speed]);

  const g = sim.current.game;
  const best = Math.max(0, ...log.map(l => l.food));
  const usual = BRAIN.measured.meanFood;
  const proof = log.find(l => l.off.length === 1 && l.food < usual / 4);
  const passed = !!proof;
  const restart = () => { sim.current = fresh(); setFrame(f => f + 1); };

  const dead = !g.alive, speedTools = [
    { id: "slower", label: `Slower (now ${speed} moves a second)`, icon: <AetherIcon name="skip-back" />, disabled: speed <= SPEEDS[0], disabledReason: "This is the slowest speed." },
    { id: "faster", label: `Faster (now ${speed} moves a second)`, icon: <AetherIcon name="skip-forward" />, disabled: speed >= 600, disabledReason: "This is the fastest speed." },
  ];
  return {
    passed,
    tabs: [
      { id: "game", label: "Game", groups: [
        { id: "run", label: "Run", tools: [
          { id: "play", label: playing ? "Pause" : dead ? "Play a new game" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
          { id: "step", label: "One move", icon: <AetherIcon name="step" />, disabled: dead, disabledReason: "This game is over. Start a new game." },
          { id: "new", label: "New game", icon: <AetherIcon name="refresh" /> },
        ] },
        { id: "speed", label: "Speed", tools: speedTools },
        { id: "brain", label: "Brain", tools: [
          { id: "restore", label: "Switch every neuron back on", icon: <AetherIcon name="bolt" />, disabled: off.size === 0, disabledReason: "Every neuron is on. Click a neuron in the Brain window to switch it off." },
        ] },
      ] },
      { id: "view", label: "View", groups: [
        { id: "brain-view", label: "Brain", tools: [{ id: "edges", label: "Show idle connections", icon: <AetherIcon name="waveform" />, active: edges }] },
      ] },
    ],
    run: id => {
      if (id === "play") { if (!g.alive) restart(); setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); move(); setFrame(f => f + 1); return ""; }
      if (id === "new") { restart(); return ""; }
      if (id === "slower" || id === "faster") { setSpeed(v => nextSpeed(v, id === "faster" ? 1 : -1)); return ""; }
      if (id === "edges") { setEdges(e => !e); return ""; }
      if (id === "restore") { setOff(new Set()); return "Every neuron is on again."; }
      if (id === "check") return passed
        ? `Passed: with only ${neuronName(proof!.off[0])} switched off, the worm ate ${proof!.food}.`
        : `Not yet. Switch off exactly one neuron, then play a whole game. It counts when the worm eats fewer than ${Math.floor(usual / 4)}.`;
    },
    viewport: <SnakeView sim={sim.current} frame={frame} card={workspace !== "sandbox"} status={dead ? `Game over · ${g.score} eaten` : undefined}>
      <div className="life-hud-chip"><span>Food eaten</span><b>{g.score}</b></div>
      <div className="life-hud-chip"><span>{TURN[sim.current.turn + 1]}</span><span>·</span><b>{speed}</b><span>moves a second</span></div>
    </SnakeView>,
    center: (ws, notice, go) => ws === "sandbox" ? notice && <div className="lab-toast">{notice}</div> :
      <section className="lab-card" aria-label="Lesson">
        {ws === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {ws === "challenge" && <>
          <h2>A 19-neuron worm plays Snake</h2>
          <div className="lab-challenge" data-passed={passed}>
            <strong>Challenge</strong>
            <span>{passed ? `Passed: without ${neuronName(proof!.off[0])} it ate ${proof!.food}.` : "Find the neuron the worm cannot play without. Click one neuron in the Brain window to switch it off, then play a whole game."}</span>
          </div>
        </>}
        <div className="lab-switches">
          <Button primary onClick={() => { if (!g.alive) restart(); setPlaying(p => !p); }}>{playing ? "Pause" : dead ? "Play again" : "Play"}</Button>
          <Button onClick={restart}>New game</Button>
        </div>
        {notice}
      </section>,
    windows: [{ id: "brain", title: "Brain", icon: <AetherIcon name="brain" />, width: 290, open: true, content: <>
      <p className="lab-brain-head">Every neuron's output, live. Blue is +1, red is −1, empty is 0. Click a neuron to switch it off or on.</p>
      <div className="lab-brain lab-brain--window lab-brain--short" data-click="true"><BrainView sim={sim.current} frame={frame} off={off} edges={edges} focus={workspace === "learn" ? SLIDES[slide].focus : "all"}
        onToggle={i => setOff(o => { const n = new Set(o); if (n.has(i)) n.delete(i); else n.add(i); return n; })} /></div>
    </> }],
    inspector: <>
      <FieldRow label="Food eaten"><span>{g.score}</span></FieldRow>
      <FieldRow label="Length"><span>{g.length}</span></FieldRow>
      <FieldRow label="Moves"><span>{g.moves}</span></FieldRow>
      <FieldRow label="Moves since food"><span>{g.hunger} of {BRAIN.hunger}</span></FieldRow>
      <FieldRow label="Motor says"><span>{TURN[sim.current.turn + 1]}</span></FieldRow>
      <FieldRow label="Neurons sending"><span>{sim.current.brain.z.filter(v => v !== 0).length} of {H}</span></FieldRow>
      <FieldRow label="Switched off"><span>{off.size ? [...off].sort((a, b) => a - b).map(neuronName).join(", ") : "none"}</span></FieldRow>
      <FieldRow label="Games played"><span>{log.length}</span></FieldRow>
      <FieldRow label="Best game"><span>{log.length ? best : "—"}</span></FieldRow>
      <FieldRow label="Last games"><span>{log.length ? log.slice(-6).map(l => l.food).join(", ") : "—"}</span></FieldRow>
      <p className="lab-note">Measured in Python on the real neuron: {usual.toFixed(1)} food per game over {BRAIN.measured.games} games, best {BRAIN.measured.best}. This page's copy of the neuron is tested to replay one of those games turn for turn.</p>
    </>,
    properties: <>
      <FieldRow label={`Speed: ${speed} moves per second`}><Slider ariaLabel="Speed" value={speed} onChange={setSpeed} min={2} max={600} step={2} /></FieldRow>
      <FieldRow label="Noise on the senses"><Slider ariaLabel="Sense noise" value={noise} onChange={setNoise} min={0} max={0.4} step={0.02} /></FieldRow>
      <p className="lab-note">The senses are 0 or 1. Noise adds a random amount to each one on every move.</p>
    </>,
    appearance: <FieldRow label="Brain"><Checkbox label="Show idle connections" checked={edges} onChange={e => setEdges(e.target.checked)} /></FieldRow>,
    code: `# One game move of the worm brain (${BRAIN.name})
# 7 senses -> 12 inter -> 6 command (a loop) -> 1 motor; every weight is -1, 0 or +1
for tick in range(${BRAIN.ticks}):
    drive  = ${BRAIN.sIn} * (W_in @ senses) + ${BRAIN.sRec} * (W_rec @ output) + bias
    charge = leak * charge + (1 - leak) * drive
    output = +1 where charge > threshold, -1 where charge < -threshold, else 0
turn = output[motor]        # -1 left, 0 straight, +1 right`,
  };
}
