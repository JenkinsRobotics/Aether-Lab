import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { COLS, DT, KEEP, NoisyNeuron, ROWS, Random, TABLE, XOR, holds, xorScore } from "./bioNoise";
import data from "./bioNoise.json";
import "./bioMeasured.css";

type Mode = "rate" | "xor";
const PER_FRAME = 10;            // membrane steps per animation frame: half a millisecond of neuron time
const TIMINGS = 20;              // input timings one press of "Measure" tries
const LEVELS = COLS.filter(c => c.s !== null), TOP = Math.max(...data.levels);
const SORT = TABLE.filter(r => r.sort), XOR_ROW = TABLE.find(r => r.label === data.xor_row)!;
const num = (v: number | null) => v === null ? "" : `${+v.toPrecision(3)}`;
const head = (c: typeof COLS[number]) => c.s === null ? "irregular input" : `noise ${c.s}`;
const name = (r: { episode: number; text: string }) => `Episode ${r.episode}: ${r.text}`;
/** One measured row's values: at every membrane-noise level, then with irregular input if that was measured. */
const numbers = (r: typeof TABLE[number]) => {
  const odd = r.values[COLS.findIndex(c => c.s === null)];
  return `${LEVELS.map((_, i) => num(r.values[i]) || "no number").join(" → ")}${odd === null ? "" : `; irregular input ${num(odd)}`}`;
};
const story = (r: typeof TABLE[number]) => `${name(r)}: ${numbers(r)}.`;
/** The column of the episode's table that was measured at this live setting, if any. */
const column = (s: number, irregular: boolean) => COLS.findIndex(c => irregular ? c.s === null && s === 0 : c.s === s);

const SLIDES: Slide[] = [
  { title: "Too tidy to be true", body: [
    "Episodes 1 to 9 used perfectly even spike trains and membranes with no noise at all. Real neurons have neither.",
    "This episode ran all nine again, unchanged, with noise added. Which results survive?" ] },
  { title: "Two kinds of noise", focus: "Neuron", body: [
    `Membrane noise: every neuron gets a random extra current at every step. Its level is its size averaged over 1 ms, in the units of the input current. A neuron starts firing at an input of ${data.onset.toFixed(1)}. The levels tried were ${data.levels.join(", ")}.`,
    "Irregular input: the input spikes come at random moments, with the same average frequency, instead of evenly spaced." ] },
  { title: "What holds up", body: [
    "Measured in Python. The numbers run from no noise to the strongest noise.",
    ...SORT.filter(holds).slice(0, 3).map(story),
    "These results count many spikes over time, or are held in place by a clock or a loop." ] },
  { title: "What breaks", body: [
    ...SORT.filter(r => !holds(r)).slice(0, 3).map(story),
    "These depend on the exact moment of single spikes. Noise moves spikes, so they go first." ] },
  { title: "Now try it", body: [
    "Press play. Turn the membrane noise up and switch on irregular input. Watch one neuron's frequency: it hardly moves.",
    "Then open “XOR in one neuron” and measure it. The whole table of results is in the Measured results panel at the bottom." ] },
];

const make = () => ({
  cell: new NoisyNeuron(2, data.q), rng: new Random(10), t: 0, seed: 100,
  ins: [new Trace(2000), new Trace(2000)], current: new Trace(2000), volts: new Trace(2000), out: new Trace(2000),
  rate: new Rate(), lastIn: [-1e9, -1e9], lastOut: -1e9, history: new History(),
});
type Measured = { s: number; irregular: boolean; right: number; rows: number[] };

/** Bio-Perceptron, episode 10 - everything again, with noise: what survives a noisy membrane and irregular input. */
export function useBioNoiseLesson(): LessonView {
  const [s] = useState(make);
  const [mode, setMode] = useState<Mode>("rate");
  const [inHz, setInHz] = useState(150);
  const [on, setOn] = useState([1, 0]);
  const [noise, setNoise] = useState(0);
  const [irregular, setIrregular] = useState(false);
  const [measured, setMeasured] = useState<Measured>();
  const [said, setSaid] = useState<Record<string, boolean>>({});      // the learner's sorting: label -> "holds up"
  const [marked, setMarked] = useState<{ right: number; wrong?: typeof TABLE[number] }>();
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const live = useRef({ mode, inHz, on, noise, irregular });
  live.current = { mode, inHz, on, noise, irregular };
  const q = mode === "rate" ? data.q : data.strong_q;

  const tick = () => {
    const { mode, inHz, on, noise, irregular } = live.current;
    const f = mode === "rate" ? [inHz, 0] : on.map(v => v * data.one_hz);
    s.cell.unit.q = mode === "rate" ? data.q : data.strong_q;
    for (let k = 0; k < PER_FRAME; k++) {
      const now = ++s.t * DT, up = s.cell.step(f, noise, irregular, s.rng);
      for (let i = 0; i < 2; i++) { s.ins[i].push(s.cell.x[i]); if (s.cell.x[i]) s.lastIn[i] = now; }
      s.current.push(s.cell.unit.I + s.cell.extra); s.volts.push(s.cell.unit.V); s.out.push(up ? 1 : 0);
      if (up) { s.rate.mark(now); s.lastOut = now; }
    }
    s.history.push({ out: s.rate.hz(s.t * DT, 200), volts: s.cell.unit.V });
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const reset = () => {
    s.cell.reset(); s.rng.reset(); s.t = 0; s.rate.reset(); s.history.clear(); s.lastIn.fill(-1e9); s.lastOut = -1e9;
    [...s.ins, s.current, s.volts, s.out].forEach(t => t.clear());
    setFrame(f => f + 1);
  };
  const pick = (m: Mode) => { if (m !== mode) { setMode(m); reset(); } };
  /** The episode's XOR test at this noise, on fresh random timings. */
  const measure = () => setMeasured({ s: noise, irregular, ...xorScore(noise, irregular, new Random(s.seed++), TIMINGS) });
  const mark = () => {
    const wrong = SORT.filter(r => !!said[r.label] !== holds(r));
    setMarked({ right: SORT.length - wrong.length, wrong: wrong[0] });
  };

  const now = s.t * DT, outHz = s.rate.hz(now, 200), col = column(noise, irregular);
  const passed = marked?.right === SORT.length;
  const python = measured ? XOR_ROW.values[column(measured.s, measured.irregular)] ?? null : null;
  const setting = `${noise ? `membrane noise ${noise}` : "no membrane noise"}, ${irregular ? "irregular" : "even"} input`;
  const nodes = mode === "rate" ? ["A"] : ["A", "B"];

  return {
    passed,
    group: { id: "bio-noise", label: "Noise", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "Half a millisecond", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (passed) return `Passed: all ${SORT.length} results sorted into the ones that hold up and the ones that break.`;
        if (!marked) return `On the Challenge page, tick every result that holds up, then press “Check my sorting”. The rule: it keeps at least ${KEEP * 100}% of its noiseless score at noise 2, and with irregular input where that was measured.`;
        return `${marked.right} of ${SORT.length} sorted correctly. Look again at “${name(marked.wrong!)}”. Its numbers, from no noise to noise ${TOP}: ${numbers(marked.wrong!)}.`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Everything again, with noise</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">
          <Button primary={mode === "rate"} onClick={() => pick("rate")}>One neuron's frequency</Button>
          <Button primary={mode === "xor"} onClick={() => pick("xor")}>XOR in one neuron</Button>
        </div>
        {mode === "rate" ? <>
          <span className="lab-guess">input <b>{hz(inHz)}</b> · output <b>{outHz > 0 ? hz(outHz) : "silent"}</b></span>
          <span className="lab-dim">Episode 1's neuron: one input, weight +1. {setting}.</span>
        </> : <>
          <div className="lab-switches">{["A", "B"].map((n, i) =>
            <Checkbox key={n} label={`Input ${n}`} checked={!!on[i]} onChange={() => setOn(o => o.map((v, k) => k === i ? 1 - v : v))} />)}</div>
          <span className="lab-guess">{on[0] + on[1]} on · output <b>{outHz > 0 ? hz(outHz) : "silent"}</b> · XOR wants <b>{on[0] + on[1] === 1 ? "firing" : "silent"}</b></span>
          <span className="lab-dim">Episode 2's XOR: weights +1 +1, synapse strength {data.strong_q}. {setting}.</span>
          <div className="bio-row"><Button onClick={measure}>Measure {TIMINGS} timings</Button></div>
          {measured && <table className="bio-table"><thead><tr><th>A B</th><th>XOR</th><th>Right, of {TIMINGS}</th></tr></thead><tbody>
            {ROWS.map((r, i) => <tr key={i}><td>{r.join(" ")}</td><td>{XOR[i] ? "fires" : "silent"}</td><td>{measured.rows[i]}</td></tr>)}
          </tbody></table>}
          {measured && <span>This page, {measured.s ? `noise ${measured.s}` : "no noise"}{measured.irregular ? ", irregular input" : ""}: whole table right in {measured.right} of {TIMINGS} timings.
            {python === null ? " The episode did not measure this mix." : ` Python measured ${num(python)}% of ${data.trials} timings.`}</span>}
        </>}
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: all ${SORT.length} sorted.`
            : `Tick every result that holds up. “Holds up” means: it keeps at least ${KEEP * 100}% of its noiseless score at noise 2, and with irregular input where that was measured. Read the numbers in the table.`}</span>
          <div className="biom-list">{SORT.map(r =>
            <Checkbox key={r.label} label={name(r)} checked={!!said[r.label]} onChange={() => { setSaid(v => ({ ...v, [r.label]: !v[r.label] })); setMarked(undefined); }} />)}</div>
          <div className="bio-row"><Button primary onClick={mark}>Check my sorting</Button></div>
          {marked && !passed && <span>{marked.right} of {SORT.length} sorted correctly.</span>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} focus={workspace === "learn" ? SLIDES[slide].focus : undefined} height={36}
        values={{ A: glow(now - s.lastIn[0]), B: glow(now - s.lastIn[1]), out: glow(now - s.lastOut) }}
        labels={{ out: outHz > 0 ? hz(outHz) : "silent" }}
        columns={[{ title: "Inputs", nodes }, { title: "Neuron", nodes: ["out"] }]} wires={nodes.map(n => ({ from: n, to: "out", weight: 1 }))}
        onPick={n => { const i = ["A", "B"].indexOf(n); if (mode === "xor" && i >= 0) setOn(o => o.map((v, k) => k === i ? 1 - v : v)); }}
        rows={[
          ...nodes.map((n, i) => ({ label: `input ${n}`, trace: s.ins[i], kind: "ticks" as const })),
          { label: "input current, with the noise", trace: s.current, lo: -3 * q, hi: 5 * q, zero: 0, tone: "dim" },
          { label: "membrane voltage (−90 to +30 mV); spike line at −20", trace: s.volts, zero: -20 },
          { label: "output spikes", trace: s.out, kind: "ticks" },
        ]}>
      </Stage>
    </>,
    inspector: <>
      <FieldRow label="Membrane noise"><span>{noise}</span></FieldRow>
      <FieldRow label="Input spikes"><span>{irregular ? "at random moments" : "evenly spaced"}</span></FieldRow>
      <FieldRow label="Output frequency (last 200 ms)"><span>{hz(outHz)}</span></FieldRow>
      <FieldRow label="Input current, without noise"><span>{s.cell.unit.I.toFixed(1)}</span></FieldRow>
      <FieldRow label="Noise current, this step"><span>{s.cell.extra.toFixed(1)}</span></FieldRow>
      <FieldRow label="Membrane voltage"><span>{s.cell.unit.V.toFixed(1)} mV</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "output (Hz)", values: s.history.get("out"), lo: 0, hi: 700 },
        { label: "voltage (mV)", values: s.history.get("volts"), lo: -90, hi: 30 },
      ]} />
      <p className="lab-note">The table is the episode's results.json, every number as saved. An empty cell was not measured; “no number” means the episode's measurement stopped with an error at that level. The noisy neuron on this page is tested against the real one, given the same random numbers.</p>
    </>,
    properties: <>
      <FieldRow label={`Membrane noise: ${noise}`}><Slider ariaLabel="Membrane noise" value={noise} onChange={setNoise} min={0} max={TOP} step={0.5} /></FieldRow>
      <Checkbox label="Irregular input (spikes at random moments)" checked={irregular} onChange={() => setIrregular(v => !v)} />
      {mode === "rate" && <FieldRow label={`Input frequency: ${hz(inHz)}`}><Slider ariaLabel="Input frequency" value={inHz} onChange={v => setInHz(Math.round(v))} min={0} max={400} step={10} /></FieldRow>}
      <p className="lab-note">Noise level = the size of the random current averaged over 1 ms. On one step of {DT} ms it is about {Math.sqrt(1 / DT).toFixed(1)} times larger, which is why the current trace looks so rough. The page uses its own random numbers, so a live run is one more sample, not a copy of Python's.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. In the voltage strip the thin line is −20 mV: a spike is the voltage crossing it upward. The lit table column is the one measured at the page's current noise setting.</p>,
    defaultReport: true,
    report: <div className="biom-scroll"><table className="biom-table" aria-label="What the episode measured at every noise level">
          <thead><tr><th>Measured in Python</th>{COLS.map((c, i) => <th key={c.key} data-on={i === col}>{head(c)}</th>)}</tr></thead>
          <tbody>{TABLE.map(r => <tr key={r.label}><td>{name(r)}</td>
            {r.values.map((v, i) => <td key={i} data-on={i === col}>{v === null && data.crashed.some(c => c.episode === r.episode && c.col === COLS[i].key) ? "no number" : num(v)}</td>)}</tr>)}</tbody>
        </table></div>,
    code: `# Do episodes 1 to 9 survive noise? (labs/bio-perceptron/ep10_noise/noise.py)
LEVELS = (0.0, 0.5, 1.0, 2.0, 4.0)

def noisy_step(self, V, n, I, dt, method="exp"):          # put inside every neuron of every episode
    # level s = the size of the extra current averaged over 1 ms (a neuron starts firing at 4.5)
    return step(self, V, n, I + s * (1 / dt) ** 0.5 * torch.randn_like(V), dt, method)

def irregular_trains(hz, ms):                             # spikes at random moments, same mean frequency
    return torch.rand(hz.shape) < hz * DT / 1000

for s in LEVELS:                                          # each episode's own code, unchanged, measured again
    results[s] = {**d1(), **d2(), **d3(), **d4(), **d5(), **d6(), **d7(), **d8(), **d9()}`,
  };
}
