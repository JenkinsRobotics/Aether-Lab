import { useEffect, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { useBoxSize } from "../kit/useSafeFrame";
import { BrainView, type Sim, SnakeView, nextSpeed } from "./WormLesson";
import { DEFAULTS, SPEC, serve, weights, type Config, type Genome, type Reply, type Request } from "./evolve";
import { BRAIN, Brain, E, H, randomGame } from "./worm";
import measured from "./challenge.json";
import "./evolve.css";

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
const M = BRAIN.measured, TOTAL = SPEC.generations;
/** the Python run that made the brain of lesson 1, and what its best snake scored in training. */
const REF = SPEC.runs.find(r => `${r.name}, evolution seed ${r.seed}` === BRAIN.name)!;
const sameAsPython = (c: Config) => (Object.keys(DEFAULTS) as (keyof Config)[]).every(k => k === "seed" || c[k] === DEFAULTS[k]);
const f1 = (v: number) => v.toFixed(1);

const SLIDES: Slide[] = [
  { title: "Nobody wires this brain", body: [
    "The worm brain has 19 neurons. Every wire is −1, 0 or +1: against, not connected, or for.",
    "Nobody chooses the wires. They start random, and evolution finds a set that plays Snake. Here it runs in your browser. Press Start whenever you like." ] },
  { title: "A generation", body: [
    `A generation is ${SPEC.population} snakes. Each has its own brain, and each plays ${SPEC.games} games.`,
    `A snake's score is the food it eats per game, on average. A game stops when the snake dies, or after ${SPEC.moveCap.toLocaleString("en")} moves.` ] },
  { title: `Keep the best ${SPEC.kept}`, body: [
    `After the games, the ${SPEC.kept} snakes with the highest scores are kept. The other ${SPEC.population - SPEC.kept} are thrown away.`,
    "The kept snakes also play in the next generation, unchanged." ] },
  { title: "Copy with small changes", body: [
    `The empty places are filled with children. A child takes each wire from one of two kept parents. Then about 3 wires in 100 are set again at random to −1, 0 or +1.`,
    "Each neuron's threshold and bias come from a parent too, and about 1 in 5 is nudged a little. Wires only exist where the worm's layout allows one." ] },
  { title: "New games every generation", body: [
    "Every generation gets new games, with the food in new places. All snakes of one generation play the same games, so the scores are fair.",
    "If the games never changed, a snake could score well by fitting those few games. New games keep only the brains that play well in general. That is also why the best score can drop from one generation to the next." ] },
  { title: "What the Python run reached", body: [
    `The brain in the last lesson came from ${M.generations} generations in Python. In its first generation the best snake ate ${f1(REF.history[0])} food per game. In the last it ate ${f1(REF.history[REF.history.length - 1])}.`,
    `Training games stop at ${SPEC.moveCap.toLocaleString("en")} moves. Tested afterwards on ${M.games} new games of up to ${SPEC.testMoves.toLocaleString("en")} moves, that brain ate ${f1(M.meanFood)} per game. A hand-written rule ate ${f1(M.handRule)}.` ] },
  { title: "Your turn", body: [
    "Press Start in the Evolution tab and watch the best snake of each generation play. Its brain is in the Brain window, over the game. The chart in the Inspector shows the best and the average score.",
    "Open Measured results at the bottom to compare your run with the Python runs. Then try the challenge." ] },
];

type Row = { best: number; average: number; moves: number; ms: number };
const ZERO: Genome = { win: Array.from({ length: H }, () => new Int8Array(E)), wrec: Array.from({ length: H }, () => new Int8Array(H)), thr: new Float64Array(H).fill(1), bias: new Float64Array(H) };
const simOf = (g: Genome): Sim => ({ game: randomGame(), brain: new Brain(weights(g)), x: Array(E).fill(0), turn: 0 });

/** Plays the best snake while the lesson is on screen (it is not mounted otherwise, so it costs nothing then). */
function Replay({ rate, step, after }: { rate: number; step: () => void; after: () => void }) {
  useTicker(true, rate, step, after);
  return null;
}

/** Best and average food per game, one point per generation. */
function FoodChart({ rows }: { rows: Row[] }) {
  const ref = useRef<HTMLCanvasElement>(null);
  const size = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, w = cv.clientWidth, h = cv.clientHeight, dpr = devicePixelRatio || 1;
    if (w < 40) return;
    cv.width = w * dpr; cv.height = h * dpr;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const ink = css(cv, "--aether-color-accent"), text = css(cv, "--aether-color-text"), dim = css(cv, "--aether-color-text-dim"), line = css(cv, "--aether-color-border");
    const L = 34, R = 12, T = 22, B = 20;
    const gens = Math.min(TOTAL, Math.max(20, Math.ceil(rows.length / 20) * 20));
    const top = Math.max(10, Math.ceil(Math.max(0, ...rows.map(r => r.best)) / 10) * 10);
    const x = (g: number) => L + (w - L - R) * (g - 1) / (gens - 1), y = (v: number) => h - B - (h - T - B) * v / top;
    ctx.font = `11px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "middle";
    ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.fillStyle = dim; ctx.textAlign = "right";
    for (const v of [0, top / 2, top]) { ctx.beginPath(); ctx.moveTo(L, y(v)); ctx.lineTo(w - R, y(v)); ctx.stroke(); ctx.fillText(String(v), L - 6, y(v)); }
    ctx.textAlign = "center";
    for (const g of [1, gens / 2, gens]) ctx.fillText(String(g), x(g), h - 8);
    ctx.textAlign = "left"; if (w >= 300) ctx.fillText("Food per game, by generation", L, 10);   // a narrow panel has this line above the chart
    ctx.textAlign = "right";
    ctx.fillStyle = ink; ctx.fillText("best", w - R - 62, 10);
    ctx.fillStyle = text; ctx.fillText("average", w - R, 10);
    const draw = (key: "best" | "average", colour: string, width: number) => {
      ctx.strokeStyle = ctx.fillStyle = colour; ctx.lineWidth = width; ctx.lineJoin = "round"; ctx.beginPath();
      rows.forEach((r, i) => i ? ctx.lineTo(x(i + 1), y(r[key])) : ctx.moveTo(x(1), y(r[key])));
      ctx.stroke();
      if (rows.length) { const r = rows[rows.length - 1]; ctx.beginPath(); ctx.arc(x(rows.length), y(r[key]), 2.5, 0, 2 * Math.PI); ctx.fill(); }
    };
    draw("average", text, 1.25);
    draw("best", ink, 2);
  }, [rows, size]);
  return <canvas ref={ref} className="evo-chart" role="img"
    aria-label={rows.length ? `Generation ${rows.length}: best ${f1(rows[rows.length - 1].best)}, average ${f1(rows[rows.length - 1].average)} food per game` : "No generation played yet"} />;
}

/** The best over the generations as a strip of bars; blank while no better than a snake that never eats. */
const COLS = 40, BARS = "▁▂▃▄▅▆▇█";
function strip(best: number[], top: number) {
  const per = TOTAL / COLS;
  return Array.from({ length: COLS }, (_, c) => {
    const part = best.slice(Math.round(c * per), Math.round((c + 1) * per));
    const v = part.length ? Math.max(...part) : 0;
    return v > 0 ? BARS[Math.min(7, Math.max(0, Math.ceil(v / top * 8) - 1))] : " ";
  }).join("");
}

/** Games: Worm - watch evolution build the 19-neuron brain, live in the browser. */
export function useEvolveLesson(workspace = "learn"): LessonView {
  const [cfg, setCfg] = useState<Config>(DEFAULTS);          // the sliders
  const [active, setActive] = useState<Config>(DEFAULTS);    // the settings of the run on screen
  const [rows, setRows] = useState<Row[]>([]);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [speed, setSpeed] = useState(300);
  const [onPage, setOnPage] = useState(false);               // true if the browser could not start the worker
  const sim = useRef<Sim>(null as unknown as Sim);
  if (!sim.current) sim.current = simOf(ZERO);
  const live = useRef({ run: 0, started: false, busy: false, playing: false, done: 0, config: DEFAULTS, games: 0, lastFood: -1 });
  const post = useRef<((m: Request) => void) | null>(null);
  const onReply = useRef<(r: Reply) => void>(() => {});

  const ask = () => {
    const s = live.current;
    if (s.busy || s.done >= TOTAL) return;
    if (!post.current) {
      const here = () => { const handle = serve(r => setTimeout(() => onReply.current(r))); setOnPage(true); return (m: Request) => { setTimeout(() => handle(m)); }; };
      try {
        const worker = new Worker(new URL("./evolve.worker.ts", import.meta.url), { type: "module" });
        worker.onmessage = e => onReply.current(e.data as Reply);
        worker.onerror = () => {                             // no worker here: run on the page itself, from the start
          worker.terminate(); post.current = here();
          const now = live.current;
          if (now.started) { post.current({ type: "reset", run: now.run, config: now.config }); setRows([]); now.done = 0; }
          if (now.busy) post.current({ type: "step", run: now.run });
        };
        post.current = m => worker.postMessage(m);
      } catch { post.current = here(); }
    }
    if (!s.started) { post.current!({ type: "reset", run: s.run, config: s.config }); s.started = true; }
    s.busy = true;
    post.current!({ type: "step", run: s.run });
  };
  onReply.current = r => {
    const s = live.current;
    if (r.run !== s.run) return;                             // an answer from before a Reset
    s.busy = false; s.done = r.generation; s.games = 0; s.lastFood = -1;
    sim.current = simOf(r.brain);
    setRows(h => [...h.slice(0, r.generation - 1), { best: r.best, average: r.average, moves: r.moves, ms: r.ms }]);
    if (s.playing && s.done < TOTAL) ask(); else { s.playing = false; setPlaying(false); }
  };
  const reset = () => {
    const s = live.current;
    live.current = { ...s, run: s.run + 1, started: false, busy: false, playing: false, done: 0, config: cfg, games: 0, lastFood: -1 };
    sim.current = simOf(ZERO);
    setActive(cfg); setRows([]); setPlaying(false); setFrame(f => f + 1);
  };
  const move = () => {                                       // one move of the best snake's game
    const s = sim.current;
    if (!s.game.alive) { live.current.games++; live.current.lastFood = s.game.score; sim.current = { ...s, game: randomGame(), brain: new Brain(s.brain.w) }; return; }
    s.x = s.game.senses(); s.turn = s.brain.move(s.x); s.game.step(s.turn);
  };

  const n = rows.length, last = rows[n - 1], bestYet = Math.max(0, ...rows.map(r => r.best));
  const hit = rows.findIndex(r => r.best >= measured.target) + 1;         // the first generation that reached it
  const passed = hit > 0 && hit <= measured.limit;
  const pending = (Object.keys(cfg) as (keyof Config)[]).some(k => cfg[k] !== active[k]);
  const g = sim.current.game;
  const top = Math.max(bestYet, ...SPEC.runs.map(r => Math.max(...r.history)));
  const set = (k: keyof Config) => (v: number) => setCfg(c => ({ ...c, [k]: v, ...(k === "population" ? { kept: Math.min(c.kept, v) } : {}) }));
  const state = n >= TOTAL ? "finished" : playing ? "running" : n ? "paused" : "not started";

  const over = n >= TOTAL, doneWhy = `This run has played all ${TOTAL} generations. Reset to start another.`;
  return {
    passed,
    tabs: [
      { id: "evolution", label: "Evolution", groups: [
        { id: "run", label: "Run", tools: [
          { id: "play", label: playing ? "Pause" : "Start", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing, disabled: over, disabledReason: doneWhy },
          { id: "step", label: "One generation", icon: <AetherIcon name="step" />, disabled: over, disabledReason: doneWhy },
          { id: "reset", label: pending ? "Reset, with the changed settings" : "Reset", icon: <AetherIcon name="refresh" /> },
        ] },
      ] },
      { id: "game", label: "Replay", groups: [
        { id: "speed", label: "Speed", tools: [
          { id: "slower", label: `Slower (now ${speed} moves a second)`, icon: <AetherIcon name="skip-back" />, disabled: speed <= REPLAY[0], disabledReason: "This is the slowest speed." },
          { id: "faster", label: `Faster (now ${speed} moves a second)`, icon: <AetherIcon name="skip-forward" />, disabled: speed >= REPLAY[REPLAY.length - 1], disabledReason: "This is the fastest speed." },
        ] },
      ] },
      { id: "view", label: "View", groups: [] },
    ],
    run: id => {
      const s = live.current;
      if (id === "play") {
        if (s.done >= TOTAL) return `This run has played all ${TOTAL} generations. Press Reset to start another.`;
        s.playing = !playing; setPlaying(s.playing);
        if (s.playing) ask();
        return "";
      }
      if (id === "step") {
        if (s.done >= TOTAL) return `This run has played all ${TOTAL} generations. Press Reset to start another.`;
        s.playing = false; setPlaying(false); ask(); return "";
      }
      if (id === "reset") { reset(); return "A new run, from random wiring. Press Start."; }
      if (id === "slower" || id === "faster") { setSpeed(v => nextSpeed(v, id === "faster" ? 1 : -1, REPLAY)); return ""; }
      if (id === "check") return passed
        ? `Passed: in generation ${hit} the best snake ate ${f1(rows[hit - 1].best)} food per game.`
        : hit ? `Not yet. This run reached ${measured.target} in generation ${hit}; the challenge is by generation ${measured.limit}. Press Reset and try another seed or other settings.`
        : n >= measured.limit ? `Not yet. ${n} generations played and the best was ${f1(bestYet)}. Press Reset and try another seed or other settings.`
        : `Not yet. Press Start. The best snake must eat ${measured.target} food per game by generation ${measured.limit}; this run is at generation ${n}.`;
    },
    viewport: <SnakeView sim={sim.current} frame={frame} card={workspace !== "sandbox"} status={n ? undefined : "Press Start in the Evolution tab. The best snake of each generation plays here."}>
      <div className="life-hud-chip"><span>Generation</span><b>{n}</b><span>of {TOTAL} · {state}</span></div>
      {n > 0 && <div className="life-hud-chip"><span>Best snake · food eaten</span><b>{g.score}</b>{live.current.lastFood >= 0 && <span>· last game {live.current.lastFood}</span>}</div>}
    </SnakeView>,
    center: (ws, notice, go) => <>
      {n > 0 && <Replay rate={speed} step={move} after={() => setFrame(f => f + 1)} />}
      {ws === "sandbox" ? notice && <div className="lab-toast">{notice}</div> : <section className="lab-card" aria-label="Lesson">
        {ws === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {ws === "challenge" && <>
          <h2>Watch evolution build a brain</h2>
          <div className="lab-challenge" data-passed={passed}>
            <strong>Challenge</strong>
            <span>{passed
              ? `Passed: the best snake ate ${f1(rows[hit - 1].best)} food per game in generation ${hit}.`
              : `Evolve a brain whose best snake eats at least ${measured.target} food per game, by generation ${measured.limit}.`}</span>
            <span className="lab-dim">Measured with this page's evolution at the Python settings: {measured.reachedInLimit} of {measured.seeds.length} seeds ({measured.seeds[0]} to {measured.seeds[measured.seeds.length - 1]}) got there by generation {measured.limit}. The fastest needed {measured.fastest}, the slowest {measured.slowest}.</span>
          </div>
        </>}
        <div className="lab-switches">
          <Button primary disabled={over} onClick={() => { const s = live.current; if (s.done >= TOTAL) return; s.playing = !playing; setPlaying(s.playing); if (s.playing) ask(); }}>{playing ? "Pause" : "Start"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        {notice}
      </section>}
    </>,
    windows: [{ id: "brain", title: "Brain", icon: <AetherIcon name="brain" />, width: 290, open: true, content: <>
      <p className="lab-brain-head">{n ? `The brain of the best snake of generation ${n}, live.` : "No generation has played yet: this brain has no wires. Press Start."} Blue is +1, red is −1, empty is 0.</p>
      <div className="lab-brain lab-brain--window lab-brain--short"><BrainView sim={sim.current} frame={frame} off={NONE} edges focus="all" /></div>
    </> }],
    inspector: <>
      <p className="lab-brain-head">Food per game, by generation</p>
      <FoodChart rows={rows} />
      <FieldRow label="Generation"><span>{n} of {TOTAL} · {state}</span></FieldRow>
      <FieldRow label="Best food per game"><span>{last ? f1(last.best) : "—"}</span></FieldRow>
      <FieldRow label="Average food per game"><span>{last ? last.average.toFixed(2) : "—"}</span></FieldRow>
      <FieldRow label="Best yet"><span>{n ? f1(bestYet) : "—"}</span></FieldRow>
      <FieldRow label="Moves simulated per second"><span>{last ? Math.round(last.moves / last.ms * 1000).toLocaleString("en") : "—"}</span></FieldRow>
      <FieldRow label="Time per generation"><span>{last ? `${(last.ms / 1000).toFixed(2)} s` : "—"}</span></FieldRow>
      <FieldRow label="Moves in that generation"><span>{last ? last.moves.toLocaleString("en") : "—"}</span></FieldRow>
      <Scope frame={n} rows={[
        { label: "best food per game", values: rows.map(r => r.best) },
        { label: "average food per game", values: rows.map(r => r.average) },
        { label: "seconds per generation", values: rows.map(r => r.ms / 1000) },
      ]} />
      <p className="lab-note">Best is the score of the top snake of the generation: its food per game over {active.games} games. Average is over all {active.population} snakes.{onPage ? " This browser could not start a background worker, so the evolution runs on the page itself and the page may stutter." : ""}</p>
    </>,
    properties: <>
      <FieldRow label="Snakes per generation"><Slider ariaLabel="Snakes per generation" value={cfg.population} onChange={set("population")} min={16} max={256} step={16} /></FieldRow>
      <FieldRow label="Kept"><Slider ariaLabel="Snakes kept" value={cfg.kept} onChange={set("kept")} min={2} max={Math.min(64, cfg.population)} step={2} /></FieldRow>
      <FieldRow label={`Wires changed: ${Math.round(cfg.mutation * 100)} in 100`}><Slider ariaLabel="Mutation rate" value={cfg.mutation} onChange={set("mutation")} min={0} max={0.2} step={0.01} /></FieldRow>
      <FieldRow label="Games per snake"><Slider ariaLabel="Games per snake" value={cfg.games} onChange={set("games")} min={1} max={16} step={1} /></FieldRow>
      <FieldRow label="Seed"><Slider ariaLabel="Seed" value={cfg.seed} onChange={set("seed")} min={0} max={99} step={1} /></FieldRow>
      <p className="lab-note">{pending ? "Changed. Press Reset to start a run with these settings." : "Changes take effect on Reset."} The seed fixes the random numbers: the same seed and settings give the same run again.</p>
      <p className="lab-note">{sameAsPython(cfg)
        ? `These are the settings of the Python run: ${SPEC.population} snakes, ${SPEC.kept} kept, 3 wires in 100, ${SPEC.games} games, ${SPEC.moveCap.toLocaleString("en")} moves at most.`
        : `These are not the settings of the Python run (${SPEC.population} snakes, ${SPEC.kept} kept, 3 wires in 100, ${SPEC.games} games).`}</p>
      <FieldRow label="Replay speed (moves per second)"><Slider ariaLabel="Replay speed" value={speed} onChange={setSpeed} min={10} max={1200} step={10} /></FieldRow>
    </>,
    appearance: <p className="lab-note">Blue is +1, red is −1, empty is 0. The wires drawn are the wires of the best snake of the latest generation, so they change as evolution goes on.</p>,
    report: <>
      <table className="evo-table" aria-label="Evolution, live">
        <thead><tr><th>Evolution, live</th><th>Where</th><th>Generation</th><th>Best now</th><th>Best yet</th><th>Average</th><th>Tested</th><th>Best over the generations (1 to {TOTAL})</th></tr></thead>
        <tbody>
          <tr data-live="true">
            <td>{SPEC.variant}, seed {active.seed}{sameAsPython(active) ? "" : " (your settings)"}</td>
            <td>running in your browser now · {state}</td>
            <td>{n} / {TOTAL}</td><td>{last ? f1(last.best) : "—"}</td><td>{n ? f1(bestYet) : "—"}</td><td>{last ? f1(last.average) : "—"}</td><td>—</td>
            <td className="evo-strip">{strip(rows.map(r => r.best), top)}</td>
          </tr>
          {SPEC.runs.map(r => <tr key={`${r.name} ${r.seed}`}>
            <td>{r.name}, seed {r.seed}</td><td>recorded in Python</td>
            <td>{r.history.length} / {TOTAL}</td><td>{f1(r.history[r.history.length - 1])}</td><td>{f1(Math.max(...r.history))}</td><td className="lab-dim">not recorded</td><td>{f1(r.testMean)}</td>
            <td className="evo-strip">{strip(r.history, top)}</td>
          </tr>)}
        </tbody>
      </table>
      <p className="lab-note">Best and average are food per game in training ({SPEC.games} games of at most {SPEC.moveCap.toLocaleString("en")} moves in Python). Tested is the Python champion's food per game on {SPEC.testGames} new games of up to {SPEC.testMoves.toLocaleString("en")} moves, on the real neuron; the browser run is not tested that way. Each bar of a strip is the best of {TOTAL / COLS} generations; it is blank while no snake has eaten.</p>
      <p className="lab-note">The browser run follows the same steps as the Python runs named "{SPEC.variant}", with the page's tested copy of the game and the neuron. It uses its own random numbers, so it is a new run and not a copy of a Python one. "Capacitor" brains also evolve each neuron's leak; "dense" brains may wire any neuron to any other.</p>
    </>,
    code: `# Evolution of the worm brain (labs/games-worm/ep01_snake/snake.py, "${SPEC.variant}")
snakes = [random_wiring(mask) for _ in range(${active.population})]      # wires -1 / 0 / +1, only where the layout allows
for generation in range(${TOTAL}):
    games = new_games(${active.games}, seed=(run_seed, generation))      # new games every generation, the same for every snake
    food  = [mean(play(s, g, max_moves=${active.moveCap}) for g in games) for s in snakes]
    kept  = best(snakes, by=food, count=${active.kept})                  # (ties: the snake that stepped toward the food more)
    children = []
    for _ in range(${active.population} - ${active.kept}):
        a, b  = two random snakes from kept
        child = each wire, threshold and bias from a or from b   # a coin flip for every number
        child.wires      = where(chance(${active.mutation}), random(-1, 0, +1), child.wires) * mask
        child.thresholds = child.thresholds * exp(0.15 * noise * chance(0.2))
        child.biases     = child.biases + 0.15 * noise * chance(0.2)
        children.append(child)
    snakes = kept + children`,
  };
}
const NONE = new Set<number>();
/** replay speeds the ribbon steps through, in moves per second */
const REPLAY = [10, 30, 60, 120, 300, 600, 1200];
