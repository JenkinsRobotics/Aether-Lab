import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Board, type BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./loopmemory.json";

const BOARD = data.board as BoardData;
const COLUMNS: Column[] = [
  { title: "Inputs", nodes: ["SET", "CLEAR", "A", "B"] }, { title: "Memory", nodes: ["M"] }, { title: "Readers", nodes: ["Y", "Z"] },
];
const LABELS = { SET: "write", CLEAR: "erase" };
const WIRES = wiresOf(BOARD);
const THR = BOARD.thr[0];
const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;
const LEVELS = Object.entries(data.noise).map(([n, r]) => ({ n: +n, ...r }));
// the challenge's noise: the highest level at which the Python run got every write right and held both bits in every trial
const NEED = Math.max(...LEVELS.filter(r => r.writes_right_of_20 === data.writes_right && r.one_still_1_after_5s === 1 && r.zero_still_0_after_5s === 1).map(r => r.n));
const GOAL = data.writes_right; // 20 writes in a row, as in the Python test
const WATCH = [60, 100]; // the Python test's rule: M is read 60 to 100 ticks after the write began

const SLIDES: Slide[] = [
  { title: "Can a loop hold one bit?", body: [
    "A neuron's charge leaks away. Left alone, it soon forgets what it was given.",
    "Here the memory is not a stored number. It is activity that keeps itself going round a loop." ] },
  { title: "A neuron wired back to itself", focus: "Memory", body: [
    "M has a +1 wire from its own output back to its input. That wire is the loop. (It is not drawn in the picture.)",
    "When M is off, the loop carries nothing and M stays off. Once M is on, its own output keeps its charge above the threshold. Both states hold with no input." ] },
  { title: "Write and erase", focus: "Inputs", body: [
    "The write line is wired +1 to M: it pushes the charge over the threshold. The erase line is wired −1 (dashed): it pulls the charge back under.",
    `M leaks slowly, so it also charges slowly. Measured in Python on the real neuron: the shortest pulse that works is ${data.shortest_write_ms} ms. A pulse of ${data.longest_failing_ms} ms stores nothing.` ] },
  { title: "Another layer reads the bit", focus: "Readers", body: [
    "Y is wired +1 to A, +1 to B and −1 to M. With M off, Y switches on for A or B. With M on, it needs both A and B.",
    "Z is wired +1 to A and +1 to M, with a high threshold. It passes A only while M is on.",
    "So one stored bit changes what the next layer computes." ] },
  { title: "Does it survive noise?", body: [
    `Measured in Python, ${GOAL} random writes in a row, then a bit left alone for 5 seconds: ${LEVELS.map(r => `noise ${r.n}: ${r.writes_right_of_20} writes right, a 1 lasted in ${pct(r.one_still_1_after_5s)} of trials, a 0 in ${pct(r.zero_still_0_after_5s)}`).join("; ")}.`,
    "Now try it: write the bit, watch the loop stay on, then erase it." ] },
];

/** Perceptron, episode 2 - a loop that remembers: M holds one bit, Y and Z read it. */
export function useLoopMemoryLesson(): LessonView {
  const sim = useRef({ board: new Board(BOARD), history: new History(400), set: 0, clear: 0, age: -1, bit: 0, on: 0, last: -1, counted: false, streak: 0 });
  const [len, setLen] = useState(40);     // write pulse, ticks (1 tick = 1 ms)
  const [noise, setNoise] = useState(0);
  const [ab, setAB] = useState([0, 0]);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [streak, setStreak] = useState(0);
  const [best, setBest] = useState(0);
  const [said, setSaid] = useState("Nothing written yet.");
  const live = useRef({ noise, ab });
  live.current = { noise, ab };
  const s = sim.current;

  const step = () => {
    const { noise, ab } = live.current;
    const z = s.board.tick([s.set > 0 ? 1 : 0, s.clear > 0 ? 1 : 0, ab[0], ab[1]], noise);
    s.set--; s.clear--;
    s.history.push({ write: s.set >= 0 ? 1 : s.clear >= 0 ? -1 : 0, charge: s.board.v[0], M: z[0], Y: z[1], Z: z[2] });
    if (s.age < 0) return;
    if (s.age >= WATCH[0] && s.age < WATCH[1]) s.on += z[0] > 0 ? 1 : 0;
    if (++s.age === WATCH[1]) { // was M at +1 for more than half of the window?
      const got = s.on > (WATCH[1] - WATCH[0]) / 2 ? 1 : 0, right = got === s.bit, noisy = s.counted;
      s.age = -1;
      if (!right) { s.streak = 0; setStreak(0); setSaid(`Wrote ${s.bit}, but M holds ${got}. The count starts again.`); s.last = -1; }
      else if (!noisy) setSaid(`Wrote ${s.bit} and M holds it. Not counted: the noise was under ${NEED}.`);
      else if (s.bit === s.last) setSaid(`M still holds ${got}. Not counted: write the other value to rewrite the bit.`);
      else { const n = ++s.streak; s.last = s.bit; setStreak(n); setBest(b => Math.max(b, n)); setSaid(`Wrote ${s.bit} and M holds it.`); }
    }
  };
  useTicker(playing, 100, step, () => setFrame(f => f + 1));
  const write = (bit: number) => {
    s.set = bit ? len : 0; s.clear = bit ? 0 : len;
    Object.assign(s, { age: 0, bit, on: 0, counted: noise >= NEED });
    setPlaying(true);
  };
  const reset = () => { s.board.reset(); s.history.clear(); Object.assign(s, { set: 0, clear: 0, age: -1, last: -1, streak: 0 }); setStreak(0); setSaid("Nothing written yet."); };

  const m = s.board.z[0] > 0, y = s.board.z[1] > 0, zOn = s.board.z[2] > 0;
  const values: Record<string, number> = { SET: s.set > 0 ? 1 : 0, CLEAR: s.clear > 0 ? 1 : 0, A: ab[0], B: ab[1] };
  BOARD.names.forEach((n, i) => { values[n] = s.board.z[i]; });
  const passed = best >= GOAL;
  const task = `With the noise at ${NEED} or more, write and erase in turn, ${GOAL} times in a row. Wait one tenth of a second after each press: M is checked ${WATCH[0]} to ${WATCH[1]} ms after the pulse begins.`;

  return {
    passed,
    group: { id: "loopmemory", label: "Loop memory", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Empty the neurons", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? `Passed: ${GOAL} writes in a row were right with noise on.` : `${streak} of ${GOAL} in a row. ${task}`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A loop that remembers</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => write(1)}>Write 1</Button>
          <Button onClick={() => write(0)}>Erase (write 0)</Button>
        </div>
        <div className="lab-switches">{["A", "B"].map((n, i) =>
          <Checkbox key={n} label={`Input ${n}`} checked={!!ab[i]} onChange={() => setAB(v => v.map((x, k) => k === i ? 1 - x : x))} />)}</div>
        <span className="lab-guess">M holds <b className={m ? "lab-pos" : undefined}>{m ? 1 : 0}</b> · Y <b>{y ? "on" : "off"}</b> · Z <b>{zOn ? "on" : "off"}</b></span>
        <span className="lab-dim">{said}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: ${GOAL} writes in a row were right with noise on.` : task}</span>
          <meter min={0} max={GOAL} value={passed ? GOAL : streak} aria-label="Writes right in a row" />
          <span>{passed ? GOAL : streak} of {GOAL} in a row</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={WIRES} values={values} labels={LABELS} frame={frame}
        focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined}
        onPick={n => { if (n === "SET") write(1); else if (n === "CLEAR") write(0); else { const i = ["A", "B"].indexOf(n); if (i >= 0) setAB(v => v.map((x, k) => k === i ? 1 - x : x)); } }} /></div>
    </>,
    inspector: <>
      <FieldRow label="M holds"><span>{m ? 1 : 0}</span></FieldRow>
      <FieldRow label="M's charge"><span>{s.board.v[0].toFixed(3)} (on above {THR})</span></FieldRow>
      <FieldRow label="Y reads A, B as"><span>{m ? "A and B" : "A or B"}: {y ? "on" : "off"}</span></FieldRow>
      <FieldRow label="Z passes A"><span>{m ? "yes" : "no"}: {zOn ? "on" : "off"}</span></FieldRow>
      <FieldRow label="Write pulse"><span>{len} ms</span></FieldRow>
      <FieldRow label="Right in a row"><span>{streak} (best {best})</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "write (+) / erase (−)", values: s.history.get("write"), lo: -1, hi: 1 },
        { label: "M's charge", values: s.history.get("charge"), lo: -1.5, hi: 3.5 },
        { label: "M", values: s.history.get("M"), lo: -1, hi: 1 },
        { label: "Y", values: s.history.get("Y"), lo: -1, hi: 1 },
        { label: "Z", values: s.history.get("Z"), lo: -1, hi: 1 },
      ]} />
      <p className="lab-note">3 neurons, every weight −1, 0 or +1. This page's copy of the neurons is tested against recordings of the real ones: a write of 1 and of 0, each read on all four A, B inputs, and pulses of {data.longest_failing_ms} and {data.shortest_write_ms} ms.</p>
    </>,
    properties: <>
      <FieldRow label={`Write pulse: ${len} ms`}><Slider ariaLabel="Length of the write pulse" value={len} onChange={setLen} min={1} max={40} step={1} /></FieldRow>
      <FieldRow label={`Noise on every neuron: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={0.9} step={0.01} /></FieldRow>
      <p className="lab-note">Noise is a random push on every neuron every tick, as a fraction of a threshold. One tick is 1 ms; the page runs 100 ticks a second, so a second on screen is a tenth of a second for the neurons.</p>
    </>,
    appearance: <p className="lab-note">Solid wires are +1, dashed wires are −1. Blue is +1, red is −1. Click write or erase to send a pulse; click A or B to switch it.</p>,
    code: `# Rewritable loop memory: 3 standard universal-perceptron neurons (labs/perceptron/ep02_loop_memory/loop_memory.py)
NEURONS = {"M": dict(w={"SET": 1, "CLEAR": -1, "M": 1}, bias=0.4, tau=16.0),   # +1 from itself: the loop holds the bit
           "Y": dict(w={"A": 1, "B": 1, "M": -1}),                             # M = 0: A or B     M = 1: A and B
           "Z": dict(w={"A": 1, "M": 1}, thr=2.25)}                            # M = 0: silent     M = 1: passes A
b = Board(["SET", "CLEAR", "A", "B"], NEURONS, s_rec=1.35)
for t in range(T):                       # one tick = 1 ms
    z = b.tick({"SET": set[t], "CLEAR": clear[t], "A": a[t], "B": b_[t]}, noise)
# each neuron: charge = leak * charge + (1 - leak) * (inputs + other neurons + bias); +1 above the threshold`,
  };
}
