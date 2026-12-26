import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Board, type BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { SpikeRaster } from "./SpikeRaster";
import data from "./sync.json";
import { scaled, tickSync, togetherAB } from "./syncSim";

const BOARDS = { subtract: data.subtract as BoardData, empty: data.empty as BoardData };
const NAMES = data.subtract.names, M = data.measured;
const COLUMNS: Column[] = [
  { title: "Network A", nodes: NAMES.slice(0, 4) }, { title: "Pacemaker", nodes: ["third"] }, { title: "Network B", nodes: NAMES.slice(4, 8) },
];
const LABELS: Record<string, string> = { third: "pacemaker" };
NAMES.slice(0, 8).forEach((n, i) => { LABELS[n] = `${i < 4 ? "A" : "B"}${i % 4 + 1}`; });
const WIRES = wiresOf(BOARDS.subtract);
const UNWIRED: typeof WIRES = [];
const WINDOW = 1600, SHOWN = 480;        // ticks measured (400 ms) and ticks drawn (120 ms)
const LOCK = 0.99, HOLD = 0.95, LOUD = 0.44; // the challenge: fire together 99%; then 95% with noise 0.44 or more
const LOCKED = Object.entries(M.empty).filter(([, r]) => r.together > 0.999).map(([s]) => s);   // the strengths at which Python measured a full lock
const pct = (v: number) => `${Math.round(v * 100)}%`;
const span = (hz: number[]) => { const lo = Math.round(Math.min(...hz)), hi = Math.round(Math.max(...hz)); return lo === hi ? `${lo}` : `${lo} to ${hi}`; };

const SLIDES: Slide[] = [
  { title: "Two networks, two rates", body: [
    `Network A is 4 neurons firing ${span(M.alone.A_hz)} times a second. Network B is 4 neurons firing ${span(M.alone.B_hz)} times a second. They are not connected.`,
    `So their spikes drift past each other. Measured in Python: an A spike has a B spike within 0.5 ms ${pct(M.alone.together)} of the time. Chance alone gives ${pct(M.alone.chance)}.`,
    "Can a third network pull them into step?" ] },
  { title: "A pacemaker", focus: "Pacemaker", body: [
    "The pacemaker is one neuron with a steady input, so it fires at a steady rate. It is wired +1 to all 8 neurons.",
    "Each pacemaker spike adds a little charge to every neuron. The strength sets how much: strength ÷ 40 of a threshold." ] },
  { title: "With the usual reset, nothing locks", focus: "Network A", body: [
    "Normally a spike lowers the charge by one threshold. Whatever charge was above the threshold stays, so the neuron keeps its own timing through the spike.",
    `Measured at strength 16: A fires ${span(M.subtract["16"].A_hz)} times a second, B ${span(M.subtract["16"].B_hz)}, the pacemaker ${span([M.subtract["16"].third_hz])}. Together ${pct(M.subtract["16"].together)}.`,
    "The pushes only make both networks faster. They do not put them in step." ] },
  { title: "Empty the charge instead", focus: "Network B", body: [
    "Turn the reset knob to “empty”: a spike empties the charge. A push that makes the neuron fire now also restarts it from zero, at the pacemaker's moment.",
    `Measured at strength ${LOCKED.join(", ")}: A and B both fire ${span(LOCKED.flatMap(s => [...M.empty[s as "8"].A_hz, ...M.empty[s as "8"].B_hz]))} times a second, together ${pct(Math.min(...LOCKED.map(s => M.empty[s as "8"].together)))}. At lower strengths they did not lock.`,
    "This only worked for a pacemaker faster than both networks." ] },
  { title: "Does the lock survive noise?", body: [
    `Measured at strength ${M.noise_strength} with noise on every neuron: ${Object.entries(M.noise).map(([n, v]) => `noise ${n}: ${pct(v)}`).join(", ")} together.`,
    "Now try it: press Play, connect the pacemaker, and turn the reset knob." ] },
];

/** Perceptron, episode 5 - a pacemaker pulls two networks into step, if a spike empties the charge. */
export function useSyncLesson(): LessonView {
  const sim = useRef({ board: new Board(scaled(BOARDS.subtract, 16)), trains: new History(WINDOW), scope: new History(),
    held: 0, lit: new Float64Array(9), shown: {} as Record<string, number>, together: 0, hz: [0, 0, 0] });
  const [connected, setConnected] = useState(false);
  const [empty, setEmpty] = useState(false);
  const [own, setOwn] = useState(data.pacemaker["pacemaker +1, faster than both"]);
  const [strength, setStrength] = useState(16);
  const [noise, setNoise] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [stage, setStage] = useState(0);  // 0 nothing yet · 1 locked · 2 kept together with noise
  const live = useRef({ connected, own, noise });
  live.current = { connected, own, noise };

  const step = () => {
    const s = sim.current, { connected, own, noise } = live.current;
    const z = tickSync(s.board, data.drive, own, connected, noise);
    const row: Record<string, number> = {};
    NAMES.forEach((n, i) => { row[n] = z[i]; if (z[i]) s.lit[i] = 1; });
    s.trains.push(row);
    s.held++;
  };
  /** Once per frame: the neurons that fired since the last frame, and the measurements over the last 400 ms. */
  const measure = () => {
    const s = sim.current, n = Math.min(s.held, WINDOW);
    const trains = NAMES.map(name => n ? s.trains.get(name).slice(-n) : []);
    const rate = (i: number) => trains[i].reduce((a, v) => a + v, 0) / Math.max(n, 1) / data.tick_ms * 1000;
    s.together = n ? togetherAB(trains) : 0;
    s.hz = [(rate(0) + rate(1) + rate(2) + rate(3)) / 4, (rate(4) + rate(5) + rate(6) + rate(7)) / 4, rate(8)];
    s.shown = Object.fromEntries(NAMES.map((name, i) => [name, s.lit[i]]));
    s.lit.fill(0);
    s.scope.push({ together: s.together, A: s.hz[0], B: s.hz[1], pacemaker: s.hz[2] });
    if (n === WINDOW && live.current.connected) {
      if (s.together >= LOCK) setStage(g => Math.max(g, 1));
      if (s.together >= HOLD && live.current.noise >= LOUD) setStage(2);
    }
    setFrame(f => f + 1);
  };
  useTicker(playing, 400, step, measure);
  const hold = () => { sim.current.held = 0; };
  const wire = (isEmpty: boolean, s: number) => { sim.current.board.d = scaled(isEmpty ? BOARDS.empty : BOARDS.subtract, s); hold(); };

  const s = sim.current, full = s.held >= WINDOW, passed = stage === 2;
  const hz = (v: number) => `${Math.round(v)} Hz`;
  const todo = stage === 0 ? `Connect the pacemaker and get A and B firing together ${pct(LOCK)} of the time.`
    : `Locked. Now turn the noise up to ${LOUD} or more and keep them together at least ${pct(HOLD)} of the time.`;

  return {
    passed,
    group: { id: "sync", label: "Sync", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the neurons", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); measure(); return ""; }
      if (id === "reset") { s.board.reset(); s.trains.clear(); s.scope.clear(); hold(); measure(); return ""; }
      if (id === "check") return passed ? "Passed: both networks stayed in step with the pacemaker, with noise on."
        : !playing ? `Press Play first. ${todo}` : !full ? "Hold the settings still for 4 seconds so the last 400 ms can be measured."
        : `Fire together is ${pct(s.together)} now. ${todo}${!empty ? " With the usual reset the neurons keep their own timing: try the reset knob." : ""}`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Pull two networks into step</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => { s.board.reset(); s.trains.clear(); s.scope.clear(); hold(); measure(); }}>Reset</Button>
        </div>
        <Checkbox label="Pacemaker connected" checked={connected} onChange={() => { setConnected(c => !c); hold(); }} />
        <Checkbox label="A spike empties the charge (reset knob)" checked={empty} onChange={() => { setEmpty(!empty); wire(!empty, strength); }} />
        <span className="lab-guess">A {hz(s.hz[0])} · B {hz(s.hz[1])} · pacemaker {hz(s.hz[2])}<br />fire together <b>{pct(s.together)}</b></span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: both networks stayed in step with the pacemaker, with noise on." : todo}</span>
          <meter min={0} max={2} value={stage} aria-label="Challenge steps done" />
          <span>{stage} of 2 steps · measured over the last 400 ms{full ? "" : " (still filling)"}</span>
        </div>}
        {notice}
      </section>
      <div style={{ flex: 1, minWidth: 0, alignSelf: "stretch", display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={connected ? WIRES : UNWIRED} values={s.shown} labels={LABELS} frame={frame}
          focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined} /></div>
        <SpikeRaster frame={frame} span={SHOWN} rows={NAMES.map((n, i) =>
          ({ label: LABELS[n], spikes: s.trains.get(n), tone: i < 4 ? "accent" as const : i < 8 ? "text" as const : "dim" as const }))} />
      </div>
    </>,
    inspector: <>
      <FieldRow label="Network A fires"><span>{hz(s.hz[0])}</span></FieldRow>
      <FieldRow label="Network B fires"><span>{hz(s.hz[1])}</span></FieldRow>
      <FieldRow label="Pacemaker fires"><span>{connected ? hz(s.hz[2]) : "not connected"}</span></FieldRow>
      <FieldRow label="Fire together"><span>{pct(s.together)}</span></FieldRow>
      <FieldRow label="Reset after a spike"><span>{empty ? "empty the charge" : "subtract the threshold"}</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "fire together", values: s.scope.get("together"), lo: 0, hi: 1 },
        { label: "A, spikes a second", values: s.scope.get("A"), lo: 100, hi: 350 },
        { label: "B, spikes a second", values: s.scope.get("B"), lo: 100, hi: 350 },
        { label: "pacemaker, spikes a second", values: s.scope.get("pacemaker"), lo: 100, hi: 350 },
      ]} />
      <p className="lab-note">“Fire together” is the share of network A's spikes that have a network B spike within 0.5 ms, over the last 400 ms. This page's copy of the neuron is tested against a recording of the real one in both reset settings.</p>
    </>,
    properties: <>
      <FieldRow label="Pacemaker's steady input (its rate)"><Slider ariaLabel="Pacemaker input" value={own} onChange={v => { setOwn(v); hold(); }} min={1.9} max={2.8} step={0.01} /></FieldRow>
      <FieldRow label="Strength of the pacemaker's wires"><Slider ariaLabel="Strength" value={strength} onChange={v => { setStrength(v); wire(empty, v); }} min={0} max={32} step={1} /></FieldRow>
      <FieldRow label="Noise on every neuron"><Slider ariaLabel="Noise" value={noise} onChange={v => { setNoise(v); hold(); }} min={0} max={0.9} step={0.01} /></FieldRow>
      <p className="lab-note">Input {own.toFixed(2)} thresholds · strength {strength} · noise {noise.toFixed(2)}. The Python test used inputs {Object.values(data.pacemaker).join(" and ")}. One tick is {data.tick_ms} ms; the page runs 400 ticks a second, so one second here is 100 ms for the neurons.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it fires. The strip below shows the last 120 ms of spikes: A on top, then B, then the pacemaker.</p>,
    code: `# Two networks and a pacemaker: 9 standard universal-perceptron neurons, "spike" setting (labs/perceptron/ep05_sync/sync.py)
DRIVE = [2.05, 2.07, 2.09, 2.105,  2.30, 2.325, 2.35, 2.37]     # steady inputs: network A (4), network B (4)
n = {f"n{i}": dict(w={f"d{i}": 1, "third": 1}, tau=40) for i in range(8)}    # each neuron: its own input, +1 from the pacemaker
n["third"] = dict(w={"d8": 1}, tau=40)                                       # the pacemaker: its own steady input only
board = Board(inputs, n, out="spike", s_in=1.0, s_rec=strength, reset=reset)  # reset = "subtract" or "empty"
# one tick, inside the neuron:
#   charge = leak * charge + (1 - leak) * (input + strength * pacemaker spike)
#   if charge > threshold: spike, then  charge -= threshold   (subtract)   or   charge = 0   (empty)
together = share of A's spikes with a B spike within 0.5 ms`,
  };
}
