import { useRef, useState, useSyncExternalStore } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { loadEngine } from "../engine";
import { Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { LIFE } from "../worm/life";
import { groundBackdrop } from "../worm/backdrop";
import { NO_GPU, WorldView } from "../worm/WorldView";
import { SPEEDS, nextSpeed } from "../worm/WormLesson";
import { PAINT } from "../worm/worldArt";
import { SMOOTH_MAX } from "../worm/worldScene";
import { DEFAULTS, KINDS, Lab, type FromWorker, type MakeWorker, PYTHON, type Run, type Settings, STATUS_WORD,
  bestYetGen, challenge, concurrencyCap, gensPerSecond, keptFor, kindIndex, kindName, latest, movesPerSecond, totals } from "./labCore";
import { LifeSim } from "./labEngine";
import { KindBadges, RunView, STARVE, TitleView, whole } from "./LabViews";
import { LifeLog, LifeTicker, NetworkView, PlainBoard, type Presentation, TURN } from "./LifeView";
import "./evolutionLab.css";

const R = LIFE.rules;
/** the challenge: every kind must have played this many generations */
const CHALLENGE_GENERATIONS = 150;
const QUICK_GENERATIONS = 30;

/** each run is one engine evolution in its own background worker */
const makeWorker: MakeWorker = onMessage => {
  const worker = new Worker(new URL("./lab.worker.ts", import.meta.url), { type: "module" });
  worker.onmessage = e => onMessage(e.data as FromWorker);
  worker.onerror = e => onMessage({ type: "failed", message: e.message || "The background worker could not start in this browser." });
  return { post: m => worker.postMessage(m), stop: () => worker.terminate() };
};
/** one lab for the page, made when first asked for. It lives in memory only: closing or reloading the page ends it. */
let THE_LAB: Lab | undefined;
const theLab = () => THE_LAB ??= new Lab(makeWorker, concurrencyCap(typeof navigator === "undefined" ? 1 : navigator.hardwareConcurrency));
// while developing: when this file is replaced by a newer copy, the old lab's workers must not be left running
import.meta.hot?.dispose(() => THE_LAB?.dispose());

const SLIDES: Slide[] = [
  { title: "The evolution lab", body: [
    "Nobody wires the snake's brain. Evolution does: it tries many brains, keeps the ones that live longest, and breeds from them.",
    "Here you run several evolutions at once. Each one is a card. They play in the background, on your own computer, while you look around.",
    "Every number on this page is measured as the runs play. Nothing is recorded in advance." ] },
  { title: "A generation", body: [
    `A generation is ${PYTHON.population} snakes. Each has its own 19-neuron brain and plays ${PYTHON.games} games of at most ${whole(PYTHON.moveCap)} moves in the predator world.`,
    `A snake's score is the moves it stayed alive, on average. Only hunger kills: a snake that never eats lives ${whole(STARVE)} moves.`,
    `The best ${PYTHON.kept} are kept. The rest are replaced by their children, copied with small changes. Then the next generation plays new games.` ] },
  { title: "The four kinds", body: [
    "A run has two switches, so there are four kinds of brain.",
    "Synapses: plastic or fixed. A plastic brain has sense-to-inter weights that can change during one life, pushed by gains and losses of health. A fixed brain's weights never change in life.",
    "Neurons: capacitor or no leak. A capacitor neuron holds charge over time, with its own evolved leak. A no-leak neuron holds nothing: its charge follows what it receives at once." ] },
  { title: "How to read a card", body: [
    "The ring fills as the run plays its generations. The chip says if it is queued, evolving, paused or done.",
    "Best now is the best snake of the newest generation: the moves it lived, on average. Best yet is the highest best so far. Average is over all snakes of the newest generation.",
    `The small line is the best over the generations. The dashed line is ${whole(STARVE)} moves, a snake that never eats.`,
    "Best now can drop. Every generation plays new games, and some games are harder." ] },
  { title: "Open a run", body: [
    "Click a card. You get the run's chart: best and average, generation by generation.",
    "Click the chart or the strip under it to pick a generation, or step through them from the Evolution tab. The lab keeps the best brain of every generation, and the games it was scored on." ] },
  { title: "Watch a life", body: [
    "Pick a generation and press Watch this life, on the generation's panel or in the Evolution tab of the tool bar. The best snake of that generation plays one of its games again, move for move.",
    "Its brain is in the Brain window, over the game. Blue is a positive output, red a negative one. A wire lights while it carries something. In a plastic brain, a dashed green wire is a synapse that has changed since birth.",
    "Start with the four-kind comparison. Then go and watch." ] },
];

type View = { name: "lab" } | { name: "run"; id: number } | { name: "life"; id: number; generation: number; game: number };
type Watched = { sim: LifeSim; runID: number; generation: number; game: number; capNoted: boolean };

/** Games: Worm - the evolution lab: several evolutions at once, each one's generations, and any one life. */
export function useEvolutionLabLesson(workspace = "learn"): LessonView {
  const lab = theLab();
  useSyncExternalStore(lab.subscribe, lab.snapshot);
  const [view, setView] = useState<View>({ name: "lab" });
  const [defaults, setDefaults] = useState<Settings>(DEFAULTS);
  const [pick, setPick] = useState<number | null>(null);          // the generation picked in the run view; null = the newest
  const [game, setGame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [frame, setFrame] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [speed, setSpeed] = useState(20);
  const [follow, setFollow] = useState(true);
  const [mode, setMode] = useState<Presentation>("network");
  const [idle, setIdle] = useState(true);
  const [backend, setBackend] = useState("not started");
  const [problem, setProblem] = useState("");
  const [said, setSaid] = useState<{ key: string; choice: number; right: boolean }>();
  const [passed, setPassed] = useState(false);
  const watched = useRef<Watched | null>(null);

  const run: Run | undefined = view.name === "lab" ? undefined : lab.find(view.id);
  const at: View = run ? view : { name: "lab" };                  // a removed run sends you back to the lab
  const picked = run ? Math.min(pick ?? run.history.length, run.history.length) : 0;
  const gen = run?.history[picked - 1];
  const w = at.name === "life" ? watched.current : null, sim = w?.sim;
  const t = totals(lab.runs), anyLive = t.evolving + t.queued > 0, anyPaused = lab.runs.some(r => r.status === "paused");

  const add = (what: "four" | "one" | "quick") => {
    const base = { ...defaults, kept: keptFor(defaults.population) };
    if (what === "one") lab.add(base); else lab.addFour(what === "quick" ? { ...base, generations: QUICK_GENERATIONS } : base);
    setView({ name: "lab" });
  };
  const open = (id: number) => { setPick(null); setGame(0); setPlaying(false); setView({ name: "run", id }); };
  /** start (or start again) one life: the best brain of a generation in one of its own games */
  const watch = (target: Run, generation: number, k: number) => {
    const g = target.history[generation - 1];
    if (!g) return;
    const k2 = Math.min(k, g.seeds.length - 1);
    setPlaying(false); setProblem("");
    loadEngine().then(() => {
      watched.current?.sim.free();
      watched.current = { sim: new LifeSim(g.brain, g.seeds[k2]), runID: target.id, generation, game: k2, capNoted: false };
      setView({ name: "life", id: target.id, generation, game: k2 });
      setFrame(f => f + 1);
    }).catch(error => setProblem(`The engine did not load on the page, so the life cannot be shown: ${error instanceof Error ? error.message : String(error)}`));
  };
  const move = () => {
    const now = watched.current;
    if (!now) return false;
    const alive = now.sim.step(), cap = lab.find(now.runID)?.settings.moveCap ?? 0;
    if (!alive) { setPlaying(false); return false; }
    if (now.sim.moves === cap && !now.capNoted) { now.capNoted = true; setPlaying(false); return false; }   // where its training game stopped
  };
  const drawn = () => { watched.current?.sim.refresh(); setFrame(f => f + 1); };
  const play = () => {
    if (!w || !run) return;
    if (!w.sim.alive) { watch(run, w.generation, w.game); return; }
    setPlaying(p => !p);
  };

  // the challenge: all four kinds, 150 generations each; the answer is read from the runs themselves
  const ch = challenge(lab.runs, CHALLENGE_GENERATIONS);
  const key = lab.runs.filter(r => r.history.length >= CHALLENGE_GENERATIONS).map(r => r.id).join(",");
  const mine = said?.key === key ? said : undefined;
  const answer = (choice: number) => { const right = ch.winners.includes(choice); setSaid({ key, choice, right }); if (right) setPassed(true); };
  const progress = KINDS.map((_, i) => Math.max(0, ...lab.runs.filter(r => kindIndex(r.settings) === i).map(r => Math.min(r.history.length, CHALLENGE_GENERATIONS))));

  const lifeNote = w && run && w.capNoted && w.sim.alive && w.sim.moves === run.settings.moveCap
    ? `Move ${whole(run.settings.moveCap)}: its training game stopped here, still alive. Press Play to see how much longer it lives.` : "";

  const life = at.name === "life" && !!sim, needLife = "Open a run and press Watch this life first.", needRun = "Open a run first: click its card.";
  const finished = lab.runs.filter(r => r.status === "done" || r.status === "stopped" || r.status === "failed");
  const runLive = !!run && (run.status === "evolving" || run.status === "queued"), top = run ? bestYetGen(run) : undefined;
  const back = (to: View) => { setPlaying(false); setView(to); };
  const stepLife = () => { setPlaying(false); move(); drawn(); };
  // the health strip and the log of the life on screen: in the Inspector, and in the "This life" window
  const lifeLog = sim && <>
    <Scope frame={frame} rows={[{ label: `Health over this life (move 0 to ${sim.moves})`, values: sim.health, lo: 0, hi: R.bonusTo }]} />
    <p className="lab-brain-head">What happened to it, newest first</p>
    <LifeLog sim={sim} />
  </>;
  return {
    passed,
    tab: at.name === "life" ? "game" : "evolution",
    tabs: [
      { id: "evolution", label: "Evolution", groups: [
        { id: "runs", label: "Runs", tools: [
          { id: "add", label: `Add one run: ${kindName(defaults).toLowerCase()}`, icon: <AetherIcon name="bolt" /> },
          { id: "four", label: "Add all four kinds", icon: <AetherIcon name="layers" /> },
          { id: "quick", label: `Quick look: four kinds, ${QUICK_GENERATIONS} generations`, icon: <AetherIcon name="pulse" /> },
          { id: "pause-all", label: "Pause all", icon: <AetherIcon name="pause" />, disabled: !anyLive, disabledReason: "No run is evolving or waiting." },
          { id: "resume-all", label: "Resume all", icon: <AetherIcon name="play" />, disabled: !anyPaused, disabledReason: "No run is paused." },
          { id: "clear", label: "Remove finished runs", icon: <AetherIcon name="delete" />, disabled: !finished.length, disabledReason: "No run has finished, stopped or failed." },
        ] },
        { id: "this-run", label: "This run", tools: [
          { id: "run-toggle", label: run?.status === "paused" ? "Resume this run" : "Pause this run", icon: <AetherIcon name={run?.status === "paused" ? "play" : "pause"} />,
            disabled: !run || !(runLive || run.status === "paused"), disabledReason: run ? "This run is no longer evolving." : needRun },
          { id: "run-stop", label: "Stop this run for good", icon: <AetherIcon name="stop" />, disabled: !run || !(runLive || run.status === "paused"), disabledReason: run ? "This run is no longer evolving." : needRun },
        ] },
        { id: "navigate", label: "Navigate", tools: [
          { id: "to-lab", label: "Back to the lab", icon: <AetherIcon name="grid-dots" />, disabled: at.name === "lab", disabledReason: "You are in the lab." },
          { id: "to-run", label: "Back to the run", icon: <AetherIcon name="chart-bars" />, disabled: at.name !== "life", disabledReason: at.name === "run" ? "You are in the run." : needRun },
          { id: "gen-prev", label: "The generation before", icon: <AetherIcon name="chevron-left" />, disabled: at.name !== "run" || !gen || picked <= 1, disabledReason: at.name === "run" ? "This is the first generation." : needRun },
          { id: "gen-next", label: "The generation after", icon: <AetherIcon name="chevron-right" />, disabled: at.name !== "run" || !gen || picked >= (run?.history.length ?? 0), disabledReason: at.name === "run" ? "This is the newest generation." : needRun },
          { id: "gen-best", label: "The best generation yet", icon: <AetherIcon name="target" />, disabled: at.name !== "run" || !top, disabledReason: at.name === "run" ? "No generation has been played yet." : needRun },
          { id: "gen-newest", label: "Follow the newest generation", icon: <AetherIcon name="skip-forward" />, active: at.name === "run" && pick === null, disabled: at.name !== "run" || !gen, disabledReason: at.name === "run" ? "No generation has been played yet." : needRun },
          { id: "watch", label: "Watch this life", icon: <AetherIcon name="open" />, disabled: at.name !== "run" || !gen, disabledReason: at.name === "run" ? "No generation has been played yet." : at.name === "life" ? "You are watching a life. Go back to the run to pick another." : needRun },
        ] },
      ] },
      { id: "game", label: "Game", groups: [
        { id: "run", label: "Run", tools: [
          { id: "play", label: playing ? "Pause" : sim && !sim.alive ? "Play this life again" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing, disabled: !life, disabledReason: needLife },
          { id: "step", label: "One move", icon: <AetherIcon name="step" />, disabled: !life || !sim!.alive, disabledReason: life ? "This life is over." : needLife },
          { id: "restart", label: "From the first move", icon: <AetherIcon name="refresh" />, disabled: !life, disabledReason: needLife },
        ] },
        { id: "speed", label: "Speed", tools: [
          { id: "slower", label: `Slower (now ${speed} moves a second)`, icon: <AetherIcon name="skip-back" />, disabled: !life || speed <= SPEEDS[0], disabledReason: life ? "This is the slowest speed." : needLife },
          { id: "faster", label: `Faster (now ${speed} moves a second)`, icon: <AetherIcon name="skip-forward" />, disabled: !life || speed >= 600, disabledReason: life ? "This is the fastest speed." : needLife },
        ] },
      ] },
      { id: "view", label: "View", groups: [
        { id: "camera", label: "Camera", tools: [
          { id: "follow", label: "Follow the snake", icon: <AetherIcon name="target" />, active: follow },
          { id: "whole", label: "Whole field", icon: <AetherIcon name="grid-dots" />, active: !follow },
        ] },
        { id: "brain-view", label: "Brain", tools: [
          { id: "network", label: "Brain as a network", icon: <AetherIcon name="brain" />, active: mode === "network" },
          { id: "layers", label: "Brain as layers of cells", icon: <AetherIcon name="layers" />, active: mode === "layers" },
          { id: "idle", label: "Show idle wires", icon: <AetherIcon name="waveform" />, active: idle },
        ] },
      ] },
    ],
    run: id => {
      if (id === "four") { add("four"); return "Four runs added: one of each kind, with the same seed."; }
      if (id === "quick") { add("quick"); return `Four runs added: one of each kind, ${QUICK_GENERATIONS} generations each.`; }
      if (id === "add") { add("one"); return `One run added: ${kindName(defaults).toLowerCase()}, seed ${defaults.seed}.`; }
      if (id === "pause-all") { lab.pauseAll(); return "All runs paused. A generation that was being played is finished first."; }
      if (id === "resume-all") { lab.resumeAll(); return anyPaused ? "Runs resumed." : "No run to resume. Add runs first."; }
      if (id === "clear") { const n = finished.length; for (const r of finished) lab.remove(r.id); return n ? `${n} finished run${n === 1 ? "" : "s"} removed.` : "No finished run to remove."; }
      if (id === "run-toggle" && run) { if (run.status === "paused") lab.resume(run.id); else lab.pause(run.id); return ""; }
      if (id === "run-stop" && run) { lab.stop(run.id); return `${run.name} stopped. What it has played is kept.`; }
      if (id === "to-lab") { back({ name: "lab" }); return ""; }
      if (id === "to-run" && at.name === "life") { back({ name: "run", id: at.id }); return ""; }
      if (at.name === "run" && run) {
        if (id === "gen-prev" && picked > 1) { setPick(picked - 1); return ""; }
        if (id === "gen-next" && picked < run.history.length) { setPick(picked + 1); return ""; }
        if (id === "gen-best" && top) { setPick(top.generation); return `Generation ${top.generation}: the best yet.`; }
        if (id === "gen-newest") { setPick(null); return "Following the newest generation."; }
        if (id === "watch" && gen) { watch(run, picked, game); return ""; }
      }
      if (id.startsWith("gen-") || id === "watch" || id === "run-toggle" || id === "run-stop" || id === "to-run") return needRun;
      if (id === "follow" || id === "whole") { setFollow(id === "follow"); return ""; }
      if (id === "network" || id === "layers") { setMode(id); return ""; }
      if (id === "idle") { setIdle(v => !v); return ""; }
      if (id === "play") { if (!life) return needLife; play(); return ""; }
      if (id === "slower" || id === "faster") { setSpeed(v => nextSpeed(v, id === "faster" ? 1 : -1)); return ""; }
      if (id === "step" && life) { stepLife(); return ""; }
      if (id === "restart" && life && w && run) { watch(run, w.generation, w.game); return "The same life, from its first move."; }
      if (id === "step" || id === "restart") return needLife;
      if (id === "check") {
        if (passed) return "Passed: you read the winner from your own runs.";
        if (!ch.ready) return `Not ready yet. Each of the four kinds needs a run that has played ${CHALLENGE_GENERATIONS} generations. So far: ${KINDS.map((k, i) => `${kindName(k).toLowerCase()} ${progress[i]}`).join("; ")}.`;
        if (!mine) return "All four kinds have played enough. Compare “best yet” on the cards, then pick an answer on the Challenge page.";
        return `That is not what your runs show. Compare “best yet” at generation ${CHALLENGE_GENERATIONS} in the bottom table. A new answer opens when another run reaches ${CHALLENGE_GENERATIONS} generations.`;
      }
    },
    // A life is a game, so it is the viewport. The lab and a run play no game: a still picture of the ground lies behind their cards.
    viewport: life && run && w
      ? <WorldView game={sim!.game} events={sim!.events} speed={speed} follow={follow} onBackend={setBackend} fallback={<PlainBoard sim={sim!} frame={frame} />} card={workspace !== "sandbox"} note={lifeNote}
          caption={<><span>{run.name} · generation {w.generation}, game {w.game + 1} · move</span><b>{sim!.game.t}</b><span>· {sim!.game.stuck > 0 ? "poisoned" : TURN[sim!.life.turn + 1]} · {speed} moves a second</span></>} />
      : <div className="lab-viewport" data-idle="true" style={{ backgroundImage: groundBackdrop() }} />,
    center: (ws, notice, go) => <>
      {sim && <LifeTicker playing={playing} rate={speed} step={move} after={drawn} />}
      {ws !== "sandbox" && <section className="lab-card evl-side-card" aria-label="Lesson">
        {ws === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {ws === "challenge" && <>
          <h2>The evolution lab</h2>
          <div className="lab-challenge" data-passed={passed}>
            <strong>Challenge</strong>
            <span>Run all four kinds for {CHALLENGE_GENERATIONS} generations. Then say which kind's best snake lived longest: the highest “best yet” at generation {CHALLENGE_GENERATIONS}.</span>
            {KINDS.map((k, i) => <Button key={i} disabled={!ch.ready || !!mine} primary={mine?.choice === i} onClick={() => answer(i)}>{kindName(k)}{ch.ready ? "" : ` · ${progress[i]} of ${CHALLENGE_GENERATIONS}`}</Button>)}
            {!ch.ready && <span className="lab-dim">The answers open when every kind has a run at generation {CHALLENGE_GENERATIONS}. This takes a few minutes; you can watch lives while you wait.</span>}
            {mine && <span className={mine.right ? "lab-pos" : "lab-neg"}>{mine.right
              ? `Right. Best yet at generation ${CHALLENGE_GENERATIONS}: ${KINDS.map((k, i) => `${kindName(k).toLowerCase()} ${whole(ch.best[i]!)}`).join(", ")} moves.`
              : `That is not what your runs show. Read “best yet” again. A new answer opens when another run reaches ${CHALLENGE_GENERATIONS} generations.`}</span>}
            {passed && <span>Passed. This is one seed per kind. Another seed can change the winner: add runs with a different seed and see if the order holds.</span>}
          </div>
        </>}
        {notice}
      </section>}
      {life ? <>
        {ws === "sandbox" && notice && <div className="lab-toast">{notice}</div>}
        {problem && <div className="lab-toast">{problem}</div>}
      </> : <div className="evl" data-view={at.name}>
        {ws === "sandbox" && notice && <div className="evl-notice">{notice}</div>}
        {problem && <p className="evl-error">{problem}</p>}
        <div className="evl-body">
          {at.name === "lab" && <TitleView lab={lab} defaults={defaults} onOpen={open} onAdd={add} />}
          {at.name === "run" && run && <RunView run={run} picked={picked} following={pick === null} game={game} onPick={setPick} onGame={setGame} onWatch={() => { if (gen) watch(run, picked, game); }} onBack={() => back({ name: "lab" })} />}
        </div>
      </div>}
    </>,
    // the windows belong to a life: with no life on screen their toggles say why they are off
    windows: [
      { id: "brain", title: "Brain", icon: <AetherIcon name="brain" />, width: 420, open: true, unavailable: life ? undefined : needLife, content: life && <>
        <p className="lab-brain-head">The brain, live{sim!.data.rate > 0 ? `: ${sim!.life.changed} synapse${sim!.life.changed === 1 ? "" : "s"} changed in this life.` : ": fixed synapses, none can change."} Network or layers: the View tab.</p>
        <div className={`lab-brain lab-brain--window${mode === "layers" ? " lab-brain--layers" : ""}`}><NetworkView sim={sim!} frame={frame} mode={mode} idle={idle} /></div>
      </> },
      { id: "life", title: "This life", icon: <AetherIcon name="pulse" />, width: 340, unavailable: life ? undefined : needLife, content: life && lifeLog },
    ],
    inspector: at.name === "life" && sim && run && w ? <>
      <FieldRow label="Run"><span>{run.name} · {kindName(run.settings).toLowerCase()}</span></FieldRow>
      <FieldRow label="Snake"><span>best of generation {w.generation}, game {w.game + 1} of {run.settings.games}</span></FieldRow>
      <FieldRow label="Its score in training"><span>{whole(run.history[w.generation - 1]?.best ?? 0)} moves lived, on average</span></FieldRow>
      <FieldRow label="Moves lived in this game"><span>{whole(sim.life.life)}{sim.alive ? "" : " (dead)"}</span></FieldRow>
      <FieldRow label="Health"><span>{Math.max(sim.life.health, 0).toFixed(2)}</span></FieldRow>
      <FieldRow label="Length"><span>{sim.life.length}</span></FieldRow>
      <FieldRow label="Predator"><span>{sim.life.predator_resting ? "resting after a bite" : "hunting"}</span></FieldRow>
      <FieldRow label="Motor says"><span>{TURN[sim.life.turn + 1]}</span></FieldRow>
      <FieldRow label="Synapses changed so far"><span>{sim.data.rate > 0 ? `${sim.life.changed} of ${sim.data.plastic.reduce((a, v) => a + v, 0)} plastic` : "none can change (fixed brain)"}</span></FieldRow>
      <FieldRow label="World drawn by"><span>{backend}</span></FieldRow>
      {lifeLog}
      <table className="life-table" aria-label="What each colour did to the snake in this life">
        <thead><tr><th>This life</th><th>Ate it, health up</th><th>Hurt by it</th></tr></thead>
        <tbody>
          {LIFE.colours.map((name, c) => <tr key={name}><td><i className="life-dot" style={{ background: PAINT[c] }} />{name}</td><td>{sim.tally[c].helped}</td><td>{sim.tally[c].hurt}</td></tr>)}
          <tr><td>wall or own body</td><td>—</td><td>{sim.bumps}</td></tr>
        </tbody>
      </table>
      <p className="lab-note">This is one game, played again by the engine from the kept brain and the game's seed. A test checks that a kept brain, played again in its generation's games, lives exactly as long as evolution scored it.</p>
    </> : run ? <>
      <FieldRow label="Run"><span>{run.name}</span></FieldRow>
      <FieldRow label="Kind"><KindBadges kind={run.settings} /></FieldRow>
      <FieldRow label="Status"><span>{STATUS_WORD[run.status]} · generation {run.history.length} of {run.settings.generations}</span></FieldRow>
      <FieldRow label="Generation picked"><span>{gen ? gen.generation : "—"}</span></FieldRow>
      <FieldRow label="Best snake, moves lived"><span>{gen ? gen.best.toFixed(1) : "—"}</span></FieldRow>
      <FieldRow label="Average, moves lived"><span>{gen ? gen.average.toFixed(1) : "—"}</span></FieldRow>
      <FieldRow label="Best yet"><span>{bestYetGen(run) ? `${bestYetGen(run)!.best.toFixed(1)} in generation ${bestYetGen(run)!.generation}` : "—"}</span></FieldRow>
      <FieldRow label="Generations per second"><span>{run.history.length ? gensPerSecond(run).toFixed(2) : "—"}</span></FieldRow>
      <FieldRow label="Moves simulated per second"><span>{run.history.length ? whole(movesPerSecond(run)) : "—"}</span></FieldRow>
      <Scope frame={run.history.length} rows={[
        { label: "best, moves lived", values: run.history.map(g => g.best), lo: 0, hi: run.settings.moveCap },
        { label: "average, moves lived", values: run.history.map(g => g.average), lo: 0, hi: run.settings.moveCap },
        { label: "seconds per generation", values: run.history.map(g => g.ms / 1000) },
      ]} />
      <p className="lab-note">Speed is measured in the run's worker over its last generations. Best is the top snake's mean over {run.settings.games} games; average is over all {run.settings.population} snakes.</p>
    </> : <>
      <FieldRow label="Runs"><span>{t.runs}</span></FieldRow>
      <FieldRow label="Evolving now"><span>{t.evolving}{t.queued ? ` · ${t.queued} queued` : ""}</span></FieldRow>
      <FieldRow label="At once, at most"><span>{lab.cap}</span></FieldRow>
      <FieldRow label="Generations done"><span>{whole(t.generations)}</span></FieldRow>
      <FieldRow label="Generations per second"><span>{t.evolving ? t.gensPerSecond.toFixed(2) : "—"}</span></FieldRow>
      <FieldRow label="Moves simulated per second"><span>{t.evolving ? whole(t.movesPerSecond) : "—"}</span></FieldRow>
      <p className="lab-note">Click a card to open a run. The lab keeps its runs in memory only: reloading or closing the page ends them. Saving runs to files is not built yet.</p>
    </>,
    properties: <>
      <p className="lab-note">Settings for the next runs you add. Runs already in the lab keep their own.</p>
      <FieldRow label="Synapses"><Checkbox label="Plastic: can change during a life" checked={defaults.plastic} onChange={e => setDefaults(d => ({ ...d, plastic: e.target.checked }))} /></FieldRow>
      <FieldRow label="Neurons"><Checkbox label="Capacitor: hold charge" checked={defaults.capacitor} onChange={e => setDefaults(d => ({ ...d, capacitor: e.target.checked }))} /></FieldRow>
      <FieldRow label={`Seed: ${defaults.seed}`}><Slider ariaLabel="Seed" value={defaults.seed} onChange={v => setDefaults(d => ({ ...d, seed: Math.round(v) }))} min={0} max={99} step={1} /></FieldRow>
      <FieldRow label={`Snakes per generation: ${defaults.population}`}><Slider ariaLabel="Snakes per generation" value={defaults.population} onChange={v => setDefaults(d => ({ ...d, population: Math.round(v) }))} min={32} max={256} step={16} /></FieldRow>
      <FieldRow label={`Generations: ${defaults.generations}`}><Slider ariaLabel="Generations to run" value={defaults.generations} onChange={v => setDefaults(d => ({ ...d, generations: Math.round(v) }))} min={10} max={500} step={10} /></FieldRow>
      <p className="lab-note">“Add all four kinds” ignores the two switches and adds one run of each kind. The seed fixes the random numbers: the same seed and settings give the same run again.</p>
      <p className="lab-note">Not changed here: 1 snake in 8 is kept ({keptFor(defaults.population)} of {defaults.population}), each snake plays {PYTHON.games} games of at most {whole(PYTHON.moveCap)} moves. {defaults.population === PYTHON.population ? "These are the sizes of the Python experiment." : `The Python experiment used ${PYTHON.population} snakes.`}</p>
      {at.name === "life" && <FieldRow label={`Life speed: ${speed} moves per second`}><Slider ariaLabel="Life speed" value={speed} onChange={v => setSpeed(Math.round(v))} min={2} max={600} step={2} /></FieldRow>}
    </>,
    appearance: <>
      <p className="lab-note">The camera (follow the snake, or the whole field) and how the brain is drawn (network or layers, idle wires) are in the View tab of the tool bar.</p>
      <p className="lab-note">Cards: each kind has its own colour for the ring and the line. The dashed line is {whole(STARVE)} moves, a snake that never eats.</p>
      <p className="lab-note">Brain: blue is a positive output or signal, red a negative one. A wire is lit while it carries something. The arc round a neuron is its charge as a part of its threshold. A dashed green wire is a plastic synapse whose weight differs from the one the snake was born with. In Layers, the bar under a cell is the charge, with marks at plus and minus the threshold.</p>
      <p className="lab-note">{backend === NO_GPU ? "World: this browser gave no WebGPU or WebGL2, so the plain grid is shown." : `World: the three berries are food, bonus and poison in the colours dealt for this game; the animal is the predator. Moves glide up to ${SMOOTH_MAX} a second; faster ones jump.`}</p>
    </>,
    report: <>
      <table className="evl-table" aria-label="The lab's runs">
        <thead><tr><th>Run</th><th>Kind</th><th>Status</th><th>Generation</th><th>Best now</th><th>Best yet</th><th>Average</th>
          <th>Best yet at {CHALLENGE_GENERATIONS}</th><th>Seed</th><th>Snakes</th><th>Gen/s</th></tr></thead>
        <tbody>
          {lab.runs.map(r => { const last = latest(r), top = bestYetGen(r); return <tr key={r.id} data-open={run?.id === r.id}>
            <td><button type="button" className="evl-crumb" onClick={() => open(r.id)}>{r.name}</button></td><td>{kindName(r.settings)}</td><td>{STATUS_WORD[r.status]}</td>
            <td>{r.history.length} / {r.settings.generations}</td><td>{last ? last.best.toFixed(1) : "—"}</td><td>{top ? top.best.toFixed(1) : "—"}</td><td>{last ? last.average.toFixed(1) : "—"}</td>
            <td>{r.history[CHALLENGE_GENERATIONS - 1]?.bestYet.toFixed(1) ?? "—"}</td><td>{r.settings.seed}</td><td>{r.settings.population}</td>
            <td>{r.status === "evolving" && last ? gensPerSecond(r).toFixed(2) : "—"}</td></tr>; })}
          {!lab.runs.length && <tr><td colSpan={11} className="lab-dim">No runs yet. Add all four kinds to start.</td></tr>}
        </tbody>
      </table>
      <p className="lab-note">Best, best yet and average are moves lived, as a mean over each snake's training games. These are measured in this browser as the runs play, by the WebAssembly engine; they are not the Python experiment's numbers. One run is one seed: a different seed can change which kind comes out on top.</p>
    </>,
    code: `// One run of the lab (src/lab/labEngine.ts): the Rust engine, compiled to WebAssembly, in a background worker
await loadEngine();
const evo = new Evolution(GAME.predator, ${defaults.population}, ${keptFor(defaults.population)}, ${PYTHON.games}, ${PYTHON.moveCap}, seed, plastic, capacitor);
for (let g = 0; g < ${defaults.generations}; g++) {
  const [best, average, bestYet] = evo.step_generation();   // every snake plays ${PYTHON.games} new games; the best ${keptFor(defaults.population)} are kept and bred from
  history.push({ best, average, bestYet,
    brain: numbersOf(evo.best_brain()),                      // the best snake of this generation, kept
    seeds: games.map(k => evo.game_seed(g, k)) });           // and the games it was scored on
}

// Watch this life: the kept brain in one of its own games, a move at a time
const life = new Life(brainOf(history[g].brain), history[g].seeds[k]);
while (life.step()) {
  draw(life.head, life.body(), life.things(), life.health);  // the world
  light(life.senses(), life.outputs(), life.charges());      // 17 senses, 12 inter + 6 command + 1 motor neuron
  mark(life.weights(), bornWeights);                         // plastic synapses that have changed in this life
}`,
  };
}
