import { useRef, useState } from "react";
import { AetherIcon, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Board, type BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./selector.json";

const COUNT = data.count as BoardData, READ = data.read as BoardData;
const COLUMNS: Column[] = [
  { title: "Inputs", nodes: ["a", "b", "c"] }, { title: "Count", nodes: ["count"] },
  { title: "At least", nodes: [">=1", ">=2", ">=3"] }, { title: "Destination", nodes: ["=1", "=2", "=3"] },
];
const LABELS = { ">=1": "≥ 1", ">=2": "≥ 2", ">=3": "≥ 3", "=1": "one", "=2": "two", "=3": "three" };
const WIRES = [...wiresOf(COUNT), ...wiresOf(READ).map(w => w.from === "wire" ? { ...w, from: "count" } : w)];
const NEED = 0.44; // the noise level the challenge asks for; the Python run was 100% right there and at 0.89
const pct = (v: number) => `${Math.round(v * 100)}%`;

const SLIDES: Slide[] = [
  { title: "One wire, three destinations", body: [
    "Three inputs can be on or off. We want a different destination to switch on for one, two or three inputs on.",
    "The catch: everything has to travel down a single wire." ] },
  { title: "A neuron that counts", focus: "Count", body: [
    "The count neuron is wired +1 to each input and has no threshold to speak of. Its output is a level, not on or off.",
    "One input on gives one step of level, two give two steps, three give three. The wire now carries a number." ] },
  { title: "Readers with different thresholds", focus: "At least", body: [
    "Three neurons listen to the wire. Each has its threshold set between two levels.",
    "So the first switches on for at least one input, the second for at least two, the third only for three." ] },
  { title: "Exactly one destination", focus: "Destination", body: [
    "Each destination is switched on by its own “at least” neuron and held off by the next one up (the dashed wire is −1).",
    "“At least one” but not “at least two” means exactly one. Only one destination can be on." ] },
  { title: "Does it survive noise?", body: [
    `Measured in Python on the real neuron, 8 patterns × 50 trials: ${Object.entries(data.measured).map(([n, v]) => `noise ${n}: ${pct(v)}`).join(", ")}.`,
    "Now try it: switch the inputs, turn the noise up, and watch the wire." ] },
];

/** Perceptron, episode 4 - the selector: one wire, three destinations. */
export function useSelectorLesson(): LessonView {
  const sim = useRef({ count: new Board(COUNT), read: new Board(READ), history: new History(), held: 0, on: [0, 0, 0] });
  const [bits, setBits] = useState([0, 0, 0]);
  const [noise, setNoise] = useState(0);
  const [playing, setPlaying] = useState(true);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [done, setDone] = useState<number[]>([]); // patterns (as a number 0-7) read right at the challenge's noise
  const live = useRef({ bits, noise });
  live.current = { bits, noise };

  const step = () => {
    const s = sim.current, { bits, noise } = live.current;
    const wire = s.count.tick(bits, noise)[0];
    s.read.tick([wire], noise);
    const dest = [1, 2, 3].map(k => s.read.out(`=${k}`));
    s.history.push({ wire, one: dest[0], two: dest[1], three: dest[2] });
    s.held++;
    if (s.held > 40) dest.forEach((d, i) => { s.on[i] += d > 0 ? 1 : 0; });
    if (s.held === 100) { // the Python test's rule: a destination counts if it is on for most of the last 60 ticks
      const k = bits[0] + bits[1] + bits[2], right = s.on.every((n, i) => (n > 30) === (k === i + 1));
      const id = bits[0] * 4 + bits[1] * 2 + bits[2];
      if (right && noise >= NEED) setDone(d => d.includes(id) ? d : [...d, id]);
    }
  };
  useTicker(playing, 100, step, () => setFrame(f => f + 1));
  const hold = () => { sim.current.held = 0; sim.current.on = [0, 0, 0]; };
  const flip = (i: number) => { setBits(b => b.map((v, k) => k === i ? 1 - v : v)); hold(); };

  const s = sim.current, wire = s.count.z[0], k = bits[0] + bits[1] + bits[2];
  const dest = [1, 2, 3].map(n => s.read.out(`=${n}`) > 0);
  const values: Record<string, number> = { a: bits[0], b: bits[1], c: bits[2], count: wire / data.step * 1.5 };
  READ.names.forEach((n, i) => { values[n] = s.read.z[i]; });
  const passed = done.length === 8;

  return {
    passed,
    group: { id: "selector", label: "Selector", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the neurons", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { s.count.reset(); s.read.reset(); s.history.clear(); hold(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? "Passed: all 8 input patterns picked the right destination with noise on."
        : `${done.length} of 8 patterns done. Set the noise to ${NEED} or more, then hold each pattern for one second.`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>One wire, three destinations</h2>}
        <div className="lab-switches">{["a", "b", "c"].map((n, i) =>
          <Checkbox key={n} label={`Input ${n}`} checked={!!bits[i]} onChange={() => flip(i)} />)}</div>
        <span className="lab-guess">{k} on · wire at <b>{wire.toFixed(2)}</b> · destination <b>{dest.some(Boolean) ? ["one", "two", "three"].filter((_, i) => dest[i]).join(" + ") : "none"}</b></span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: every pattern picked the right destination with noise on." : `With the noise at ${NEED} or more, show all 8 input patterns. Hold each for one second.`}</span>
          <meter min={0} max={8} value={done.length} aria-label="Patterns done" />
          <span>{done.length} of 8 patterns</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={WIRES} values={values} labels={LABELS} frame={frame}
        focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined}
        onPick={n => { const i = ["a", "b", "c"].indexOf(n); if (i >= 0) flip(i); }} /></div>
    </>,
    inspector: <>
      <FieldRow label="Inputs on"><span>{k} of 3</span></FieldRow>
      <FieldRow label="Level on the wire"><span>{wire.toFixed(3)}</span></FieldRow>
      <FieldRow label="One step of level"><span>{(data.step / 1.5).toFixed(2)}</span></FieldRow>
      <FieldRow label="Destination on"><span>{dest.some(Boolean) ? ["one", "two", "three"].filter((_, i) => dest[i]).join(", ") : "none"}</span></FieldRow>
      <FieldRow label="Right destination"><span>{dest.every((d, i) => d === (k === i + 1)) ? "yes" : "not now"}</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "wire", values: s.history.get("wire"), lo: 0, hi: 5 },
        { label: "one", values: s.history.get("one"), lo: -1, hi: 1 },
        { label: "two", values: s.history.get("two"), lo: -1, hi: 1 },
        { label: "three", values: s.history.get("three"), lo: -1, hi: 1 },
      ]} />
      <p className="lab-note">7 neurons, every weight −1, 0 or +1. This page's copy of the neuron is tested against a recording of the real one for all 8 patterns.</p>
    </>,
    properties: <>
      <FieldRow label="Noise on every neuron"><Slider ariaLabel="Noise" value={noise} onChange={v => { setNoise(v); hold(); }} min={0} max={0.9} step={0.01} /></FieldRow>
      <p className="lab-note">Noise is a random push on every neuron every tick, as a fraction of a threshold. One tick is 1 ms; the page runs 100 ticks a second.</p>
    </>,
    appearance: <p className="lab-note">Solid wires are +1, dashed wires are −1. Click an input to switch it.</p>,
    code: `# The selector: 7 standard universal-perceptron neurons (labs/perceptron/ep04_selector/selector.py)
count = Board(["a", "b", "c"], {"count": dict(w={"a": 1, "b": 1, "c": 1}, thr=0.0)}, out="graded")
readers = {f">={k}": dict(w={"wire": 1}, thr=STEP * (k - 0.5)) for k in (1, 2, 3)}       # thresholds between the levels
readers |= {f"={k}": dict(w={f">={k}": 1, f">={k + 1}": -1}, thr=0.675) for k in (1, 2)}   # on for k, held off by k + 1
readers["=3"] = dict(w={">=3": 1}, thr=0.675)
read = Board(["wire"], readers, s_rec=1.35)
wire = count.tick(inputs)["count"]          # one wire carries how many inputs are on
destinations = read.tick({"wire": wire})`,
  };
}
