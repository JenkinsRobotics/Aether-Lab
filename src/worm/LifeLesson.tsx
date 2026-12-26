import { useEffect, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useBoxSize } from "../kit/useSafeFrame";
import { useTicker } from "../kit/useTicker";
import { BONUS, Brain, type BrainData, COMMAND, type Deal, E, type Event, Game, H, INTER, LIFE, MOTOR, PREDATOR, S, hurtRates, randomDeal } from "./life";
import { NO_GPU, WorldView } from "./WorldView";
import { PAINT } from "./worldArt";
import { SMOOTH_MAX } from "./worldScene";
import { nextSpeed, SPEEDS } from "./WormLesson";
import "./life.css";

const R = LIFE.rules, TRIAL = LIFE.trial, STARVE = R.health / R.decay;   // moves a snake lives if it never eats
const TONE = ["low", "middle", "high", "top"];
const GROUPS = [
  { title: "Eye", names: ["red", "green", "blue", "white"] },
  { title: "Left ear", names: TONE.map(t => t === "middle" ? "mid" : t) },
  { title: "Right ear", names: TONE.map(t => t === "middle" ? "mid" : t) },
  { title: "Whiskers", names: ["left", "right"] },
  { title: "Inside", names: ["health", "gained", "lost"] },
];
const TURN = ["turn left", "straight on", "turn right"];
const LIMIT = 2000;                                                      // the challenge reads a life at its end, or at this move
const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
const kind = (b: BrainData) => `${b.learning === "plastic" ? "Plastic" : "Fixed"}, ${b.body}`;
const signed = (v: number) => `${v < 0 ? "−" : "+"}${Math.abs(v).toFixed(Math.abs(v) % 1 ? 2 : 0)}`;
const per = (v: number) => Number.isNaN(v) ? "—" : v.toFixed(1);
const plasticCount = (b: BrainData) => b.plastic.flat().reduce((a, v) => a + v, 0);

type Focus = "all" | "grid" | "senses" | "brain";
const measuredSlide = (): Slide<Focus> & { focus: Focus } => TRIAL
  ? { title: "Nothing is measured yet", focus: "all", body: [
      `This page is running a trial brain. It was evolved for only ${LIFE.train.generations} generations, to build the page. It is not the brain the experiment measures.`,
      "The long evolution is still running. Its brains and their measured numbers will replace this one. Until then this page shows no measured result.",
      "You can still watch one life and read its log. The challenge is about that one life only." ] }
  : { title: "What was measured", focus: "all", body: [
      `Each brain lived ${LIFE.test.games} lives it had never seen, of at most ${LIFE.test.moves.toLocaleString()} moves, on the real neuron in Python.`,
      ...LIFE.brains.filter(b => b.measured).map(b => { const m = b.measured!; return `${kind(b)}: lived ${m.life.toFixed(0)} moves on average. Bites per 1,000 moves: ${m.bites.map(v => v.toFixed(1)).join(" / ")} (first 500 moves / 500 to 1,500 / later). Bumps: ${m.bumps.map(v => v.toFixed(1)).join(" / ")}.${b.learning === "plastic" ? ` Synapses changed by the end: ${m.changed.toFixed(1)} of ${m.plastic_synapses}.` : ""}`; }),
      ...(LIFE.handRule ? [`A hand-written rule that is told what each thing is lived ${LIFE.handRule.life.toFixed(0)} moves.`] : []),
      "Fewer bites later in life would be a sign of learning. Read the numbers; do not assume it." ] };

/** The lesson, one idea per slide. */
const SLIDES: (Slide<Focus> & { focus: Focus })[] = [
  { title: "Only hunger kills", focus: "grid", body: [
    `A snake lives on a ${S} × ${S} grid. Its health starts at ${R.health} and drops by ${R.decay} on every move. At 0 it dies.`,
    `So a snake that never eats lives ${STARVE} moves. Nothing else can kill it. That gives it time to make mistakes and, perhaps, to learn from them.` ] },
  { title: "What hurts", focus: "grid", body: [
    `Bumping into a wall or its own body: −${R.bump} health, and it stays where it is.`,
    `Poison: −${R.poison} health, and it cannot move for ${R.stuck} moves.`,
    `The predator steps one cell toward the head on every ${R.huntEvery}rd move. Next to the head it bites: −${R.bite}. Then it rests for ${R.rest} moves.`,
    `No hurt can take health below ${R.floor}. Food fills health up to ${R.foodTo}. A bonus, on the grid for ${R.lasts} of every ${R.every} moves, fills it up to ${R.bonusTo}.` ] },
  { title: "Nothing is labelled", focus: "grid", body: [
    `There are four things: food, bonus, poison and the predator. Each life, they are dealt four colours at random: ${LIFE.colours.join(", ")}. Each colour has its own tone: ${TONE.join(", ")}.`,
    "So red may be food in one life and the predator in the next. The snake cannot be born knowing which is which. In the picture, the three berries are food, bonus and poison, alike but for their colour. The animal with ears and feet is the predator; you can see that, the snake cannot." ] },
  { title: "The senses", focus: "senses", body: [
    "17 numbers, each between 0 and 1.",
    "Eye: looks straight ahead and reports the light of the first thing in that line as red, green, blue and white. Purple is red + blue, yellow is red + green, its own body is green, a wall is white. Far things are dimmer.",
    "Two ears: how loud each of the four tones is. The ear on the thing's side hears it louder. Two whiskers: how near a wall or its body is to the left and right.",
    "Inside: its health, how much health the last move gave, and how much it took." ] },
  { title: "The brain", focus: "brain", body: [
    `19 neurons: ${INTER} inter neurons read the senses, ${COMMAND} command neurons read the inter neurons and each other, and one motor neuron steers. Every weight is −1, 0 or +1.`,
    "A neuron's charge follows what it receives. Above its threshold it sends +1, below minus its threshold −1, otherwise 0. Each move is 4 ticks; the motor's four outputs are added: below 0 turns left, above 0 turns right.",
    "A “capacitor” brain's neurons hold charge over time, each with its own leak. An “instant” brain's charge follows the input at once." ] },
  { title: "What learning in one life would look like", focus: "brain", body: [
    "A “plastic” brain has sense-to-inter synapses that can change while it lives. Each keeps a decimal amount beside its weight. A gain or a loss of health pushes that amount up or down for the synapses that were busy just before. When the amount crosses a half, the weight changes. A “fixed” brain cannot change.",
    "If the snake learns, its life should show it: after meeting a colour that hurts, it should be hurt by it less often. The experiment's measure is bites and bumps per 1,000 moves, in the first 500 moves and later.",
    "It may not learn. A changed synapse is not proof. Watch the log." ] },
  measuredSlide(),
  { title: "Now watch one life", focus: "all", body: [
    "Press play in the Game tab. The brain is in the Brain window, over the game. The log is in the Inspector on the right, and in the This life window (open it from the View tab): what it ate, what bit it, when it bumped. Compare the first 500 moves with the rest in the Inspector.",
    "The challenge asks you to report what happened in one life. Report what you see, not what you hoped for." ] },
];

type Sim = { id: number; recorded: boolean; game: Game; brain: Brain; x: number[]; turn: number; events: Event[]; health: number[]; stride: number;
  tally: { helped: number; hurt: number }[]; bumps: number };
let lives = 0;
const fresh = (b: BrainData, deal: Deal = randomDeal(), recorded = false): Sim => ({
  id: ++lives, recorded, game: new Game(deal), brain: new Brain(b), x: Array(E).fill(0), turn: 0, events: [], health: [R.health], stride: 1,
  tally: PAINT.map(() => ({ helped: 0, hurt: 0 })), bumps: 0 });

/** one move of one life; returns whether the snake is still alive. */
function move(s: Sim) {
  const g = s.game;
  if (!g.alive) return false;
  s.x = g.senses();
  s.turn = s.brain.move(s.x, g.felt);
  for (const ev of g.step(s.turn)) {
    s.events.push(ev);
    if (s.events.length > 400) s.events.shift();
    if (ev.thing === undefined) s.bumps++; else s.tally[g.colour[ev.thing]][ev.kind === "ate" ? "helped" : "hurt"]++;
  }
  if (g.t % s.stride === 0) {
    s.health.push(Math.max(g.health, 0));
    if (s.health.length > 600) { s.health = s.health.filter((_, i) => i % 2 === 0); s.stride *= 2; }   // keep the whole life in the strip
  }
  return g.alive;
}

/** The true answer to the challenge for a life: was it bitten less often per 1,000 moves after move 500 than before? */
type Answer = "less" | "notless" | "short";
function truth(g: Game): Answer {
  const r = hurtRates(g);
  return r.late.moves === 0 ? "short" : r.late.bites < r.early.bites ? "less" : "notless";
}
const ANSWERS: { id: Answer; label: string }[] = [
  { id: "less", label: "Bitten less often after move 500" },
  { id: "notless", label: "Not less often: the same or more" },
  { id: "short", label: "It died before move 500" },
];

/** The plain 64 x 64 grid, shown only where the world renderer cannot start (no WebGPU and no WebGL2): the snake, and the
 *  four things in their dealt colours. The predator is a diamond. */
function Board({ sim, frame }: { sim: Sim; frame: number }) {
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
    ctx.lineWidth = 1.5; ctx.strokeStyle = css(cv, "--aether-color-text");
    cells.forEach((at, i) => {
      if (!there[i]) return;
      const x = (at % S + 0.5) * cell, y = (Math.floor(at / S) + 0.5) * cell;
      ctx.fillStyle = PAINT[g.colour[i]];
      ctx.beginPath();
      if (i === PREDATOR) {
        const d = rad * 1.6;
        ctx.moveTo(x, y - d); ctx.lineTo(x + d, y); ctx.lineTo(x, y + d); ctx.lineTo(x - d, y); ctx.closePath();
        ctx.globalAlpha = g.rest > 0 ? 0.45 : 1; ctx.fill(); ctx.stroke(); ctx.globalAlpha = 1;      // faint while it rests
      } else { ctx.arc(x, y, i === BONUS ? rad * 1.15 : rad, 0, 2 * Math.PI); ctx.fill(); }
    });
  }, [sim, frame]);
  return <canvas ref={ref} className="life-board" role="img" aria-label="The snake, three coloured things and the predator on a 64 by 64 grid" />;
}

/** The 17 senses in their groups and the 19 neurons, live. Laid out for a narrow panel: each group's name is a
 *  line above its senses, so the four columns have the width. */
function BrainView({ sim, frame, edges, focus }: { sim: Sim; frame: number; edges: boolean; focus: Focus }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, box = cv.parentElement!, w = box.clientWidth, h = box.clientHeight, dpr = devicePixelRatio || 1;
    if (w < 40 || h < 40) return;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pos = css(cv, "--aether-color-accent"), neg = css(cv, "--aether-color-error"), dim = css(cv, "--aether-color-text-dim"), text = css(cv, "--aether-color-text");
    const line = css(cv, "--aether-color-border"), panel = css(cv, "--aether-color-bg-panel"), ok = css(cv, "--aether-color-ok");
    const { brain } = sim, b = brain.b, font = css(cv, "--aether-font-family");
    const x0 = Math.max(56, w * 0.24), span = w - x0 - 20, col = [x0, x0 + span * 0.38, x0 + span * 0.74, w - 20];
    const rows = E + GROUPS.length, gap = (h - 30) / rows, r = Math.max(3.5, Math.min(8, gap * 0.4));
    const y = (i: number, n: number, pad = 0) => n === 1 ? 24 + (h - 30) / 2 : 30 + pad + (h - 42 - 2 * pad) * i / (n - 1);
    const sense: { x: number; y: number }[] = [];
    ctx.textBaseline = "middle";
    const shown = (c: number) => focus === "all" || focus === "grid" || (focus === "senses" ? c === 0 : true);
    let row = 0;
    GROUPS.forEach(g => {
      ctx.globalAlpha = shown(0) ? 1 : 0.3; ctx.fillStyle = text; ctx.textAlign = "left"; ctx.font = `600 10px ${font}`;
      ctx.fillText(g.title, 2, 24 + (row + 0.5) * gap);
      row++;
      g.names.forEach(() => { sense.push({ x: col[0], y: 24 + (row + 0.5) * gap }); row++; });
    });
    ctx.font = `10px ${font}`;
    const node = Array.from({ length: H }, (_, i) => i < INTER ? { x: col[1], y: y(i, INTER) } : i < MOTOR ? { x: col[2], y: y(i - INTER, COMMAND, h * 0.12) } : { x: col[3], y: y(0, 1) });
    const wire = (a: { x: number; y: number }, c: { x: number; y: number }, drive: number, changed = false) => {
      if (!edges && Math.abs(drive) < 0.02 && !changed) return;
      ctx.strokeStyle = changed ? ok : drive > 0 ? pos : drive < 0 ? neg : line;
      ctx.globalAlpha = changed ? 0.9 : drive ? Math.min(0.85, 0.25 + Math.abs(drive)) : 0.3; ctx.lineWidth = changed ? 1.6 : drive ? 1.4 : 0.6;
      ctx.setLineDash(changed ? [4, 3] : []);
      ctx.beginPath(); ctx.moveTo(a.x, a.y);
      if (a.x === c.x) ctx.quadraticCurveTo(a.x + Math.min(40, span * 0.2), (a.y + c.y) / 2, c.x, c.y); else ctx.lineTo(c.x, c.y);   // the command loop
      ctx.stroke();
    };
    for (let i = 0; i < H; i++) {
      if (i < INTER) for (let e = 0; e < E; e++) {
        const wgt = brain.weight(i, e), changed = wgt !== b.win[i][e];
        if (wgt || changed) wire(sense[e], node[i], wgt * sim.x[e], changed);
      }
      for (let k = 0; k < H; k++) if (b.wrec[i][k] && k !== i) wire(node[k], node[i], b.wrec[i][k] * brain.z[k]);
    }
    ctx.setLineDash([]); ctx.lineWidth = 1.2;
    const dot = (p: { x: number; y: number }, v: number, c: number) => {
      ctx.globalAlpha = shown(c) ? 1 : 0.3;
      ctx.beginPath(); ctx.arc(p.x, p.y, r, 0, 2 * Math.PI);
      ctx.fillStyle = panel; ctx.fill();
      if (v) { ctx.save(); ctx.globalAlpha *= Math.min(1, Math.abs(v)); ctx.fillStyle = v > 0 ? pos : neg; ctx.fill(); ctx.restore(); }
      ctx.strokeStyle = dim; ctx.stroke();
    };
    const names = GROUPS.flatMap(g => g.names);
    sense.forEach((p, e) => { dot(p, sim.x[e], 0); ctx.fillStyle = dim; ctx.textAlign = "right"; ctx.fillText(names[e], p.x - r - 4, p.y); });
    node.forEach((p, i) => dot(p, brain.z[i], i < INTER ? 1 : i < MOTOR ? 2 : 3));
    ctx.globalAlpha = 1; ctx.fillStyle = dim; ctx.textAlign = "center";
    ["Senses", "Inter", "Command", "Motor"].forEach((t, i) => ctx.fillText(t, i === 0 ? col[0] - 14 : Math.min(col[i], w - 16), w < 280 && i % 2 ? 19 : 8));   // two lines where the columns are close
  }, [sim, frame, edges, focus, size]);
  return <canvas ref={ref} role="img" aria-label="The snake's 17 senses and 19 neurons firing" />;
}

/** One line of the life's log. */
function Line({ ev, colour }: { ev: Event; colour: number[] }) {
  const c = ev.thing === undefined ? -1 : colour[ev.thing], name = c < 0 ? "" : LIFE.colours[c];
  const dot = c < 0 ? null : <i className="life-dot" style={{ background: PAINT[c] }} />;
  return <li><span>{ev.move}</span><span className={ev.kind === "ate" ? "lab-pos" : "lab-neg"}>
    {ev.kind === "ate" && <>{dot}ate {name}: {signed(ev.health)} health</>}
    {ev.kind === "poisoned" && <>{dot}ate {name}: {signed(ev.health)} health, cannot move for {R.stuck} moves</>}
    {ev.kind === "bitten" && <>{dot}bitten by {name}: {signed(ev.health)} health</>}
    {ev.kind === "bumped" && <>bumped: {signed(ev.health)} health</>}
  </span></li>;
}

/** Games: Worm, episode 3 - one worm's life: what one snake meets, and whether its behaviour changes. */
export function useLifeLesson(workspace = "learn"): LessonView {
  const sim = useRef<Sim>(null as unknown as Sim);
  if (!sim.current) sim.current = fresh(LIFE.brains[0]);
  const [pick, setPick] = useState(0);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(30);
  const [edges, setEdges] = useState(false);
  const [follow, setFollow] = useState(true);
  const [backend, setBackend] = useState("starting");
  const [slide, setSlide] = useState(0);
  const [said, setSaid] = useState<{ life: number; choice: Answer; right: boolean }>();
  const [passed, setPassed] = useState(false);

  const s = sim.current, g = s.game, b = LIFE.brains[pick];
  const start = (next: Sim) => { sim.current = next; setPlaying(false); setFrame(f => f + 1); };
  useTicker(playing, speed, () => { if (!move(sim.current)) { setPlaying(false); return false; } }, () => setFrame(f => f + 1));

  const rates = hurtRates(g), plastic = plasticCount(b), changed = s.brain.changed();
  const window3 = (k: number, i: number) => per(g.lived[i] ? 1000 * g.hurt[i][k] / g.lived[i] : NaN);
  const over = !g.alive || g.t >= LIMIT, mine = said?.life === s.id ? said : undefined;
  const answer = (choice: Answer) => { const right = choice === truth(g); setSaid({ life: s.id, choice, right }); if (right) setPassed(true); };
  const trialNote = TRIAL && <span className="life-notice"><b>Trial brain, not the measured one.</b> Evolved for {LIFE.train.generations} generations only, so the page could be built. The experiment's brains and their measured numbers are not on this page yet.</span>;

  const choose = (i: number) => { setPick(i); start(fresh(LIFE.brains[i])); return `A new life with the ${kind(LIFE.brains[i]).toLowerCase()} brain.`; };
  const card = workspace !== "sandbox";
  // the health strip and the log of this life: in the Inspector, and in the "This life" window
  const lifeLog = <>
    <Scope frame={frame} rows={[{ label: `Health over this life (move 0 to ${g.t})`, values: s.health, lo: 0, hi: R.bonusTo }]} />
    <p className="lab-brain-head">What happened to it, newest first</p>
    <ol className="life-log" aria-label="What happened to the snake, newest first">
      {s.events.length === 0 && <li><span>—</span><span className="lab-dim">Nothing has happened to it yet.</span></li>}
      {s.events.slice(-80).reverse().map((ev, i) => <Line key={`${ev.move}-${ev.kind}-${i}`} ev={ev} colour={g.colour} />)}
    </ol>
  </>;
  return {
    passed,
    tabs: [
      { id: "game", label: "Game", groups: [
        { id: "run", label: "Run", tools: [
          { id: "play", label: playing ? "Pause" : g.alive ? "Play" : "Play a new life", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
          { id: "step", label: "One move", icon: <AetherIcon name="step" />, disabled: !g.alive, disabledReason: "This life is over. Start a new life." },
          { id: "new", label: "New life", icon: <AetherIcon name="refresh" /> },
          { id: "recorded", label: "The life recorded in Python", icon: <AetherIcon name="open" />, active: s.recorded },
        ] },
        { id: "speed", label: "Speed", tools: [
          { id: "slower", label: `Slower (now ${speed} moves a second)`, icon: <AetherIcon name="skip-back" />, disabled: speed <= SPEEDS[0], disabledReason: "This is the slowest speed." },
          { id: "faster", label: `Faster (now ${speed} moves a second)`, icon: <AetherIcon name="skip-forward" />, disabled: speed >= 600, disabledReason: "This is the fastest speed." },
        ] },
        { id: "brain", label: "Brain", tools: [
          { id: "brain", label: `Brain: ${kind(b)}`, icon: <AetherIcon name="brain" />, selectedVariantID: `brain-${pick}`,
            variants: LIFE.brains.map((o, i) => ({ id: `brain-${i}`, label: `Brain: ${kind(o)}`, icon: <AetherIcon name="brain" />, active: i === pick })) },
        ] },
      ] },
      { id: "view", label: "View", groups: [
        { id: "camera", label: "Camera", tools: [
          { id: "follow", label: "Follow the snake", icon: <AetherIcon name="target" />, active: follow },
          { id: "whole", label: "Whole field", icon: <AetherIcon name="grid-dots" />, active: !follow },
        ] },
        { id: "brain-view", label: "Brain", tools: [{ id: "edges", label: "Show idle connections", icon: <AetherIcon name="waveform" />, active: edges }] },
      ] },
    ],
    run: id => {
      if (id === "play") { if (!g.alive) start(fresh(b)); else setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); move(s); setFrame(f => f + 1); return ""; }
      if (id === "new") { start(fresh(b)); return "A new life: new places, and the colours dealt again."; }
      if (id === "recorded") { start(fresh(b, b.reference, true)); return `This is the life the real neuron lived in Python. It lasted ${b.reference.life} moves there${b.reference.alive ? " (recording stopped at 1,500)" : ""}; this page is tested to replay it turn for turn.`; }
      if (id === "slower" || id === "faster") { setSpeed(v => nextSpeed(v, id === "faster" ? 1 : -1)); return ""; }
      if (id === "follow" || id === "whole") { setFollow(id === "follow"); return ""; }
      if (id === "edges") { setEdges(e => !e); return ""; }
      if (id === "brain") return choose((pick + 1) % LIFE.brains.length);
      if (id.startsWith("brain-")) return choose(Number(id.slice(6)));
      if (id === "check") {
        if (passed) return "Passed: you reported one life correctly from its own log.";
        if (!over) return `This life is not over. Let it run until the snake dies or reaches move ${LIMIT.toLocaleString()} (it is at move ${g.t}). Then answer on the Challenge page.`;
        if (!mine) return "The life is ready to read. Compare “bites per 1,000 moves” in the first 500 moves and after, in the Inspector, then pick an answer on the Challenge page.";
        return "That answer did not match this life's log. Start a new life, watch it to the end, and read the bites row again. If the snake died before move 500 there is nothing to compare.";
      }
    },
    viewport: <WorldView game={g} events={s.events} speed={speed} follow={follow} onBackend={setBackend} fallback={<Board sim={s} frame={frame} />} card={card}
      caption={<><span>{kind(b)}{s.recorded ? ", recorded life" : ""} · move</span><b>{g.t}</b><span>· {g.stuck > 0 ? "poisoned" : TURN[s.turn + 1]} · {speed} moves a second</span></>} />,
    center: (ws, notice, go) => ws === "sandbox" ? notice && <div className="lab-toast">{notice}</div> :
      <section className="lab-card" aria-label="Lesson">
        {ws === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {ws !== "learn" && <h2>One worm's life</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => { if (!g.alive) start(fresh(b)); else setPlaying(p => !p); }}>{playing ? "Pause" : g.alive ? "Play" : "Play new life"}</Button>
          <Button onClick={() => start(fresh(b))}>New life</Button>
        </div>
        {trialNote}
        {ws === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>Let one life run until the snake dies or reaches move {LIMIT.toLocaleString()}. Then report: was it bitten less often per 1,000 moves after move 500 than in the first 500? The snake may not have learned anything. Report what this life's log shows.</span>
          {ANSWERS.map(a => <Button key={a.id} disabled={!over || !!mine} primary={mine?.choice === a.id} onClick={() => answer(a.id)}>{a.label}</Button>)}
          {!over && <span className="lab-dim">Move {g.t}. The answers open when this life is over.</span>}
          {mine && <span className={mine.right ? "lab-pos" : "lab-neg"}>{mine.right
            ? `Right. In this life: ${per(rates.early.bites)} bites per 1,000 moves in the first ${rates.early.moves} moves${rates.late.moves ? `, ${per(rates.late.bites)} in the ${rates.late.moves} after` : ", and it did not live past move 500"}.`
            : "That is not what this life's log shows. One answer per life: start a new life to try again."}</span>}
          {passed && <span>Passed. One life is one sample: it does not show whether this brain learns. {TRIAL ? "The measurement over many lives is not on this page yet." : "The measured slide has the numbers over many lives."}</span>}
        </div>}
        {notice}
      </section>,
    windows: [
      { id: "brain", title: "Brain", icon: <AetherIcon name="brain" />, width: 420, open: true, content: <>
        <p className="lab-brain-head">17 senses, then 12 inter, 6 command and 1 motor neuron, live. {b.learning === "plastic" ? `${changed} of ${plastic} plastic synapses changed in this life.` : "Fixed synapses: none can change."}</p>
        <div className="lab-brain lab-brain--window"><BrainView sim={s} frame={frame} edges={edges} focus={workspace === "learn" ? SLIDES[slide].focus : "all"} /></div>
      </> },
      { id: "life", title: "This life", icon: <AetherIcon name="pulse" />, width: 340, content: lifeLog },
    ],
    inspector: <>
      <FieldRow label="Brain"><span>{kind(b)}{TRIAL ? " (trial)" : ""}{s.recorded ? ", recorded life" : ""}</span></FieldRow>
      <FieldRow label="Moves lived"><span>{g.life}{g.alive ? "" : " (dead)"}</span></FieldRow>
      <FieldRow label="Health"><span>{Math.max(g.health, 0).toFixed(2)}</span></FieldRow>
      <FieldRow label="Length"><span>{g.length}</span></FieldRow>
      <FieldRow label="Predator"><span>{g.rest > 0 ? `resting, ${g.rest} moves` : "hunting"}</span></FieldRow>
      <FieldRow label="World drawn by"><span>{backend}</span></FieldRow>
      <FieldRow label="Motor says"><span>{TURN[s.turn + 1]}</span></FieldRow>
      <FieldRow label="Synapses changed so far"><span>{b.learning === "plastic" ? `${changed} of ${plastic} plastic` : "none can change (fixed brain)"}</span></FieldRow>
      {b.learning === "plastic" && <FieldRow label="Learned amounts, sizes added up"><span>{s.brain.learned().abs.toFixed(2)}</span></FieldRow>}
      {lifeLog}
      <table className="life-table" aria-label="What each colour did to the snake in this life">
        <thead><tr><th>This life</th><th>Ate it, health up</th><th>Hurt by it</th></tr></thead>
        <tbody>
          {LIFE.colours.map((name, c) => <tr key={name}><td><i className="life-dot" style={{ background: PAINT[c] }} />{name}, {TONE[c]} tone</td><td>{s.tally[c].helped}</td><td>{s.tally[c].hurt}</td></tr>)}
          <tr><td>wall or own body</td><td>—</td><td>{s.bumps}</td></tr>
        </tbody>
      </table>
      <table className="life-table" aria-label="Bites and bumps per 1,000 moves, early and later in this life">
        <thead><tr><th>Per 1,000 moves</th><th>First 500</th><th>500–1,500</th><th>Later</th><th>All after 500</th></tr></thead>
        <tbody>
          <tr><td>Bites</td><td>{window3(0, 0)}</td><td>{window3(0, 1)}</td><td>{window3(0, 2)}</td><td>{per(rates.late.bites)}</td></tr>
          <tr><td>Bumps</td><td>{window3(1, 0)}</td><td>{window3(1, 1)}</td><td>{window3(1, 2)}</td><td>{per(rates.late.bumps)}</td></tr>
          <tr><td>Moves lived</td><td>{g.lived[0]}</td><td>{g.lived[1]}</td><td>{g.lived[2]}</td><td>{rates.late.moves}</td></tr>
        </tbody>
      </table>
      {b.measured && <p className="lab-note">Measured in Python on the real neuron, {LIFE.test.games} lives of at most {LIFE.test.moves.toLocaleString()} moves: this brain lived {b.measured.life.toFixed(0)} moves on average; bites per 1,000 moves {b.measured.bites.map(v => v.toFixed(1)).join(" / ")}, bumps {b.measured.bumps.map(v => v.toFixed(1)).join(" / ")} (first 500 / 500–1,500 / later).</p>}
      <p className="lab-note">{TRIAL ? "Trial brain: nothing on this page is a measured result of the experiment. " : ""}The numbers above are this one life, counted by the page as it runs. The page's copy of the game, the neurons and the learning rule is tested to replay a life lived by the real neuron in Python, turn for turn.</p>
    </>,
    properties: <>
      <FieldRow label={`Speed: ${speed} moves per second`}><Slider ariaLabel="Speed" value={speed} onChange={v => setSpeed(Math.round(v))} min={2} max={600} step={2} /></FieldRow>
      <p className="lab-note">“New life” deals the colours again and puts everything in new places. “The life recorded in Python” replays the one life the test checks.</p>
      <p className="lab-note">This brain: {b.name}, evolution seed {b.seed}. {b.learning === "plastic" ? `${plastic} of its ${INTER * E} sense-to-inter synapses can change; learning rate ${b.rate}, memory of what was busy ${b.fade}.` : "None of its synapses can change."}</p>
    </>,
    appearance: <>
      <p className="lab-note">The camera (follow the snake, or the whole field) and the idle connections of the brain are in the View tab of the tool bar.</p>
      <p className="lab-note">{backend === NO_GPU
        ? "World: this browser gave no WebGPU or WebGL2, so the plain grid is shown. The snake is green with a light head. Circles are food, bonus and poison in their dealt colours; the larger circle is the bonus. The diamond is the predator, faint while it rests."
        : `World: the snake is cream, with eyes on its head. It flashes white when hurt and goes grey with crossed eyes while it cannot move. The three berries are food, bonus and poison in their dealt colours: the same drawing, so only trying one tells which is which. The bonus twinkles and fades as its time runs out. The animal with ears and feet is the predator, in its dealt colour; it sleeps after a bite. A number floats up when health is gained or lost. Moves glide up to ${SMOOTH_MAX} a second; faster ones jump.`} Brain: blue is a positive output, red a negative one. A dashed green wire is a synapse whose weight has changed in this life.</p>
    </>,
    report: <>
      <p className="lab-note" style={{ margin: "0 0 8px" }}>Evolution, generation by generation: the best snake's mean moves lived in its {LIFE.train.games} training games (of at most {LIFE.train.moves.toLocaleString()}), as recorded by the Python run. The dashed line is {STARVE} moves, the most a snake lives without eating.
        {TRIAL ? ` Trial run only: ${LIFE.train.generations} generations, made so this page could be built. The experiment's runs are not here yet.` : ""}</p>
      <table className="life-table life-runs" aria-label="Training history of every run">
        <thead><tr><th>Run</th><th>Generations</th><th>Best at the end</th><th>Best ever</th><th>Best over the generations</th></tr></thead>
        <tbody>{LIFE.history.map(run => {
          const n = run.best.length, top = LIFE.train.moves, y = (v: number) => (19 - 18 * Math.min(1, v / top)).toFixed(1);
          return <tr key={run.name}><td>{run.name}{TRIAL ? " (trial)" : ""}</td><td>{n}</td><td>{run.best[n - 1].toFixed(0)}</td><td>{Math.max(...run.best).toFixed(0)}</td>
            <td><svg viewBox="0 0 220 20" preserveAspectRatio="none" role="img" aria-label={`Best moves lived over ${n} generations`}>
              <line x1="0" x2="220" y1={y(STARVE)} y2={y(STARVE)} />
              <polyline points={run.best.map((v, i) => `${(n === 1 ? 110 : 220 * i / (n - 1)).toFixed(1)},${y(v)}`).join(" ")} />
            </svg></td></tr>;
        })}</tbody>
      </table>
    </>,
    code: `# One move of one life (labs/games-worm/ep03_snake_predator/predator.py)
x = senses()                       # 17 numbers: eye 4, left ear 4, right ear 4, whiskers 2, inside 3
w = round(born_weights + learned).clamp(-1, 1)        # sense-to-inter weights now, each -1 / 0 / +1
motor = 0
for tick in range(4):
    drive  = ${LIFE.sIn} * (w @ x) + ${LIFE.sRec} * (W_rec @ output) + bias
    charge = leak * charge + (1 - leak) * drive
    output = +1 where charge > threshold, -1 where charge < -threshold, else 0
    motor += output[motor_neuron]
turn = sign(motor)                 # -1 left, 0 straight, +1 right

# plastic brains only: what the LAST move gave or took changes the synapses that were busy before it
learned = (learned + rate * felt / 50 * busy * plastic).clamp(-2, 2)
busy    = fade * busy + outer(output[inter], x)

# the body: only hunger kills
if poisoned: stay put                                  # ${R.stuck} moves
elif wall or own body ahead: health -= ${R.bump}; stay put
else: step forward
if on food:   health = max(health, ${R.foodTo})
if on bonus:  health = max(health, ${R.bonusTo})
if on poison: health -= ${R.poison}
if predator next to the head and not resting: health -= ${R.bite}     # then it rests ${R.rest} moves
# no hurt takes health below ${R.floor}
health -= ${R.decay}               # hunger, every move; dead when health reaches 0`,
  };
}
