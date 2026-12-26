import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage } from "./Stage";
import { Random, noiseAmp } from "./bioNoise";
import { Cell, equation, type Kind } from "./neuronEquations";
import data from "./equations.json";
import "./bioMeasured.css";

const EQ = data.equations, READ = data.read, LAST = READ.length - 1, FRACS = data.fracs, LOUD = FRACS.length - 1;
const SAMPLE = 0.5;                                      // ms of neuron time per point of the strips
const PER_FRAME = 2;                                     // points per animation frame: one millisecond of neuron time
const SIZE = 800;                                        // points the strips show (400 ms)
/** A neuron's frequency over the last second (or since the start, if that is shorter). */
const hzNow = (r: Rate, now: number) => r.hz(now, Math.min(1000, Math.max(now, 1)));
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const best = (score: (e: typeof EQ[number]) => number, among = EQ) => among.reduce((a, e) => score(e) > score(a) ? e : a).name;
const labelOf = (name: string) => EQ.find(e => e.name === name)!.label;
const BIO = EQ[0], CORTICAL = EQ.filter(e => e.kind === "cortical");
const longs = EQ.map(e => e.listen[LAST]);

// The challenge's three rankings, worked out from the measured numbers.
const QUESTIONS = [
  { ask: `Highest score after the long listen, no noise`, want: best(e => e.listen[LAST]) },
  { ask: `Fastest first-spike answer that is right at least 90% of the time`, want: best(e => -e.first_spike_ms, EQ.filter(e => e.first_spike >= 0.9)) },
  { ask: `Highest score with the strongest noise (${FRACS[LOUD]} of the neuron's own firing current)`, want: best(e => e.noise[LOUD].listen_100) },
];

const SLIDES: Slide[] = [
  { title: "Is our equation the best one?", body: [
    "Every episode so far used one membrane equation: sodium and potassium channels, with nothing about spikes written in.",
    "It is fast. Here the same digits network is rebuilt on other well-known neuron equations and scored the same way." ] },
  { title: "Three ways to write a neuron", focus: "Equations", body: [
    "Bio membrane: two channel currents. The spike, its shape and the pause after it all come out of the equations.",
    "Cortical (Izhikevich): a simpler voltage curve with a slow brake u. When the voltage reaches the top, the spike is written in: the voltage is put back and the brake grows. “Regular spiking” has a strong brake, “fast spiking” a weak one.",
    "Leaky integrate-and-fire: the charge leaks away; at the threshold the neuron fires once and starts again from rest. No brake, no spike shape." ] },
  { title: "Brain speed", body: [
    `With the same input current of ${data.curve.current}, measured in Python: ${EQ.map(e => `${e.label.toLowerCase()} ${e.hz_at_current_50} Hz`).join(", ")}.`,
    `The slower rows are run at brain speed: a ${EQ[1].tau_s} ms synapse, a white pixel at ${EQ[1].max_hz} Hz, and listening times 10 times longer.` ] },
  { title: "What was measured", body: [
    `After the long listen the scores run from ${pct(Math.min(...longs))} to ${pct(Math.max(...longs))}. No equation is clearly better.`,
    `With random current on every neuron (${FRACS[LOUD]} of its own firing current): ${EQ.map(e => `${e.label.toLowerCase()} ${pct(e.noise[LOUD].listen_100)}`).join(", ")}.`,
    `The first spike's answer: ${labelOf(BIO.name).toLowerCase()} ${pct(BIO.first_spike)}, ${CORTICAL.map(e => `${e.label.toLowerCase()} ${pct(e.first_spike)}`).join(", ")}. The cortical networks' neurons already fire on a blank image, so their first spike says nothing.` ] },
  { title: "Now try it", body: [
    "Press play. All five neurons get the same input current. Move the current and the noise, and click an equation to read its numbers.",
    "Then rank them in the challenge: accuracy, speed of answer, and noise." ] },
];

const make = () => ({
  cells: EQ.map(e => new Cell(equation(e.kind as Kind, e.p as unknown as Record<string, number>), e.dt, e.rest as [number, number])),
  rng: new Random(12), points: 0, clock: EQ.map(() => 0),
  volts: EQ.map(() => new Trace(SIZE)), rate: EQ.map(() => new Rate()), last: EQ.map(() => -1e9), history: new History(),
});

/** Bio-Perceptron, episode 12 - other neuron equations: the same input into five neurons, and how each scored on digits. */
export function useEquationsLesson(): LessonView {
  const [s] = useState(make);
  const [pick, setPick] = useState(0);
  const [current, setCurrent] = useState(data.curve.current);
  const [frac, setFrac] = useState(0);
  const [quiet, setQuiet] = useState(false);
  const [answers, setAnswers] = useState<(string | undefined)[]>([]);
  const [marked, setMarked] = useState<boolean[]>();
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const live = useRef({ current, frac });
  live.current = { current, frac };

  const tick = () => {
    const { current, frac } = live.current;
    for (let k = 0; k < PER_FRAME; k++) {
      const now = ++s.points * SAMPLE;
      EQ.forEach((e, i) => {
        const cell = s.cells[i];
        let top = cell.V;
        while (s.clock[i] + e.dt <= now + 1e-9) {                        // every step of this neuron that falls inside the point
          s.clock[i] += e.dt;
          if (cell.step(current + (frac ? noiseAmp(frac * e.onset, e.dt, e.time) * s.rng.normal() : 0))) { s.rate[i].mark(s.clock[i]); s.last[i] = s.clock[i]; }
          top = Math.max(top, cell.V);
        }
        s.volts[i].push(top);
      });
    }
    s.history.push(Object.fromEntries(EQ.map((e, i) => [e.name, hzNow(s.rate[i], s.points * SAMPLE)])));
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const reset = () => {
    s.cells.forEach(c => c.reset()); s.rng.reset(); s.points = 0; s.clock.fill(0); s.last.fill(-1e9); s.history.clear();
    s.volts.forEach(t => t.clear()); s.rate.forEach(r => r.reset());
    setFrame(f => f + 1);
  };

  const now = s.points * SAMPLE, e = EQ[pick], shown = quiet && e.quiet ? e.quiet : e;
  const liveHz = (i: number) => hzNow(s.rate[i], now);
  const passed = !!marked && marked.every(Boolean);
  const names = EQ.map(e => e.name);
  const row = (r: typeof EQ[number] | NonNullable<typeof EQ[number]["quiet"]>, t: number) => <>
    <td>{(r.as_trained * 100).toFixed(2)}%</td><td>{pct(r.listen[0])}</td><td>{pct(r.listen[LAST])}</td>
    <td>{pct(r.first_spike)}</td><td>{r.first_spike_ms} ms</td><td>{r.output_hz.toFixed(1)}</td>
    {r.noise.map(n => <td key={n.frac}>{pct(n.listen_100)}</td>)}<td>{READ[0] * t} / {READ[LAST] * t} ms</td></>;

  return {
    passed,
    group: { id: "bio-equations", label: "Equations", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One millisecond", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (passed) return "Passed: all three rankings read correctly from the measured table.";
        const open = QUESTIONS.findIndex((_, i) => !answers[i]);
        if (open >= 0) return `Question ${open + 1} has no answer yet. Click an equation in the table, then press “Answer ${open + 1}” on the Challenge page.`;
        if (!marked) return "Press “Check my ranking” on the Challenge page.";
        const wrong = marked.findIndex(m => !m);
        return `${marked.filter(Boolean).length} of ${QUESTIONS.length} right. Look again at question ${wrong + 1}: ${QUESTIONS[wrong].ask.toLowerCase()}. Use the rows without “quiet outputs”.`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Other neuron equations</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <span className="lab-guess">{e.label}{shown !== e ? ", quiet outputs" : ""}<br />long listen <b>{pct(shown.listen[LAST])}</b> · first spike <b>{pct(shown.first_spike)}</b> at {shown.first_spike_ms} ms</span>
        <span className="lab-dim">With noise {shown.noise.map(n => n.frac).join(" / ")} of its firing current: {shown.noise.map(n => pct(n.listen_100)).join(" / ")}; first spike {shown.noise.map(n => pct(n.first_spike)).join(" / ")}. Live now, at input {current}: {liveHz(pick).toFixed(1)} Hz.</span>
        <Checkbox label="Show “quiet outputs” rows" checked={quiet} onChange={() => setQuiet(v => !v)} />
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: ranked on accuracy, speed of answer and noise."
            : "Rank the five equations. For each question, click the equation in the table (or its neuron), then press the question's button. Use the rows without “quiet outputs”."}</span>
          {QUESTIONS.map((q, i) => <div className="biom-list" key={i}>
            <span>{i + 1}. {q.ask}: <b className={marked ? (marked[i] ? "lab-pos" : "lab-neg") : undefined}>{answers[i] ? labelOf(answers[i]!) : "no answer yet"}</b></span>
            <div className="bio-row"><Button onClick={() => { setAnswers(a => { const b = [...a]; b[i] = e.name; return b; }); setMarked(undefined); }}>Answer {i + 1}: {e.label}</Button></div>
          </div>)}
          <div className="bio-row"><Button primary disabled={QUESTIONS.some((_, i) => !answers[i])} onClick={() => setMarked(QUESTIONS.map((q, i) => answers[i] === q.want))}>Check my ranking</Button></div>
        </div>}
        {notice}
      </section>
      <Stage frame={frame} focus={workspace === "learn" ? SLIDES[slide].focus : undefined} height={30}
        values={{ current: current > 0 ? 0.5 : 0, ...Object.fromEntries(EQ.map((e, i) => [e.name, glow(now - s.last[i], 4 * e.time)])) }}
        labels={{ current: `current ${current}`, ...Object.fromEntries(EQ.map((e, i) => [e.name, `${i === pick ? "▶ " : ""}${e.label}`])) }}
        columns={[{ title: "Input", nodes: ["current"] }, { title: "Equations", nodes: names }]} wires={names.map(n => ({ from: "current", to: n, weight: 1 }))}
        onPick={n => { const i = names.indexOf(n); if (i >= 0) setPick(i); }}
        rows={EQ.map((e, i) => ({ label: `${i === pick ? "▶ " : ""}${e.label}: voltage, ${liveHz(i).toFixed(1)} Hz`, trace: s.volts[i], zero: -20, tone: i === pick ? "pos" as const : "dim" as const }))}>
      </Stage>
    </>,
    inspector: <>
      <FieldRow label="Equation"><span>{e.label}</span></FieldRow>
      <FieldRow label="Its firing frequency now"><span>{liveHz(pick).toFixed(1)} Hz</span></FieldRow>
      <FieldRow label={`Measured in Python at input ${data.curve.current}`}><span>{e.hz_at_current_50} Hz</span></FieldRow>
      <FieldRow label="Starts firing at an input of"><span>{e.onset.toFixed(1)}</span></FieldRow>
      <FieldRow label="Voltage"><span>{s.cells[pick].V.toFixed(1)} mV</span></FieldRow>
      <FieldRow label={e.kind === "bio" ? "Open potassium channels" : e.kind === "cortical" ? "Brake u" : "Second state (not used)"}><span>{s.cells[pick].u.toFixed(3)}</span></FieldRow>
      <FieldRow label="Time step"><span>{e.dt} ms</span></FieldRow>
      <Scope frame={frame} rows={[{ label: `${e.label} (Hz)`, values: s.history.get(e.name), lo: 0, hi: Math.max(100, 1.2 * e.hz_at_current_50) }]} />
      <p className="lab-note">The table is the episode's results.json; the networks were not retrained for this page. Noise columns are the score after {READ[2]} ms of listening (10 times longer for the slower rows). “Quiet outputs” keeps every output neuron's bias under its firing current, so it stays silent until input arrives. Each equation on this page is tested against its Python version, and gives the Python frequency at input {data.curve.current}.</p>
    </>,
    properties: <>
      <FieldRow label={`Input current: ${current}`}><Slider ariaLabel="Input current" value={current} onChange={v => setCurrent(Math.round(v))} min={0} max={100} step={1} /></FieldRow>
      <FieldRow label={`Noise: ${frac.toFixed(2)} of each neuron's own firing current`}><Slider ariaLabel="Noise" value={frac} onChange={setFrac} min={0} max={FRACS[LOUD]} step={0.05} /></FieldRow>
      <p className="lab-note">All five neurons get the same steady current. Noise is a random extra current, sized for each neuron as a fraction of the input at which it starts firing ({EQ.map(e => e.onset.toFixed(1)).join(", ")}), as in the episode. The episode measured noise at {FRACS.join(" and ")}. The page runs one millisecond of neuron time per frame; the strips show {SIZE * SAMPLE} ms.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Click a neuron or a table row to choose an equation. In the strips the thin line is −20 mV; a written-in spike is drawn at +{data.peak} mV for one step.</p>,
    defaultReport: true,
    report: <div className="biom-scroll"><table className="biom-table" aria-label="Every equation the episode scored">
          <thead><tr><th>Measured in Python, {data.n_test} digits</th><th>As trained</th><th>Short listen</th><th>Long listen</th><th>First spike</th><th>at</th><th>Output Hz</th>
            {FRACS.map(f => <th key={f}>Noise {f}</th>)}<th>Short / long</th></tr></thead>
          <tbody>{EQ.flatMap((r, i) => [
            <tr key={r.name} data-pick={i === pick} onClick={() => setPick(i)}><td>{r.label}</td>{row(r, r.time)}</tr>,
            ...(quiet && r.quiet ? [<tr key={`${r.name} quiet`} onClick={() => setPick(i)}><td className="lab-dim">… quiet outputs</td>{row(r.quiet, r.time)}</tr>] : []),
          ])}</tbody>
        </table></div>,
    code: `# Other neuron equations (labs/bio-perceptron/ep12_equations/equations.py)
class Cortical:                                 # Izhikevich's simple model. v: voltage, u: the brake
    def step(self, V, u, I, dt):
        fired = V >= 30
        V, u = where(fired, c, V), where(fired, u + d, u)        # the spike reset is written in
        for _ in range(2):
            V = V + dt / 2 * (0.04 * V * V + 5 * V + 140 - u + I)
        return V.clamp(max=30), u + dt * a * (b * V.clamp(max=30) - u)

class LIF:                                      # leaky integrate-and-fire: rest -70, threshold -50, 20 ms
    def step(self, V, n, I, dt):
        V = where(V >= 30, -70.0, V)
        V = V + dt / 20.0 * (-70.0 - V + I)
        return where(V >= -50.0, 30.0, V), n    # one spike, then back to rest

EQUATIONS = {"bio membrane": {}, "cortical, regular spiking": Cortical(a=0.02, d=8.0),
             "cortical, fast spiking": Cortical(a=0.1, d=2.0), "leaky integrate-and-fire": LIF()}
for name, kw in EQUATIONS.items():              # each trained on its own frequency curve, then run on spikes
    R[name] = score(name, kw, data, base_hz)`,
  };
}
