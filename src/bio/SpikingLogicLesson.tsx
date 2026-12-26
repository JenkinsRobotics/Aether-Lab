import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, Train, glow, startOf } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { ROWS, XOR, neuron, truthTable } from "./spikingLogic";
import data from "./spikingLogic.json";

const DT = data.dt, NAMES = ["A", "B", "C"];
const PER_FRAME = 10;            // membrane steps per animation frame: half a millisecond of neuron time
const TIMINGS = 20;              // random input timings the challenge tries
const pct = (v: number) => `${Math.round(v * 100)}%`;
const list = (names: string[]) => names.join(" and ");

const SLIDES: Slide[] = [
  { title: "Gates one neuron cannot make", body: [
    `A plain neuron with −1 / 0 / +1 weights makes ${data.A.static} of the 16 two-input gates. ${list(data.A.static_missing)} are missing: they need a second layer.`,
    "XOR means: answer 1 when exactly one input is on. Can one spiking neuron do it?" ] },
  { title: "Too much input stops a neuron", focus: "Neuron", body: [
    "A spike is the voltage jumping up and falling back. It has to fall back before it can jump again.",
    "If the input current is very strong, the voltage is held high and never falls back. The neuron stops firing." ] },
  { title: "On, then off again", focus: "Inputs", body: [
    `An input that is on fires at ${data.one_hz} Hz. With a strong synapse (${data.strong_q} units of current per spike, not ${data.q}), one input is enough to make the neuron fire.`,
    "Two inputs together are too much: the voltage is held high and the neuron falls silent. Fires for one, silent for none or two: that is XOR." ] },
  { title: "What was measured", body: [
    `In Python on the real membrane: a spiking neuron with the normal synapse makes ${data.A.spiking} of 16 gates. With the strong synapse it makes ${data.A.strong}${data.A.strong_has_xor ? ", and XOR is one of them" : ""}. With either synapse, ${data.A.either} of 16 (${list(data.A.either_missing)} missing).`,
    `XOR by over-drive was right on all four rows in ${pct(data.B.overdrive)} of ${data.B.trials} random input timings. A second way, a neuron tuned to one frequency band, was right in only ${pct(data.B.band)}: not usable as it is.` ] },
  { title: "Now try it", body: [
    "Press play. Switch the inputs on and off, raise the synapse strength, and watch the voltage trace when two inputs are on.",
    `The episode also uses one output frequency to choose between three destinations (right ${(data.D.all * 100).toFixed(1)}% of the time over 8 input patterns × ${data.D.trials} timings). That part is not on this page.` ] },
];

const make = () => ({
  unit: neuron(3, data.q), trains: NAMES.map((_, i) => new Train(startOf(i))), x: new Float64Array(3), t: 0,
  ins: NAMES.map(() => new Trace(2000)), current: new Trace(2000), volts: new Trace(2000), out: new Trace(2000),
  rate: new Rate(), lastIn: [-1e9, -1e9, -1e9], lastOut: -1e9, history: new History(),
});
type Result = { q: number; right: number; rows: number[] };

/** Bio-Perceptron, episode 2 - logic from spikes: too much input silences a neuron, which makes XOR in one neuron. */
export function useSpikingLogicLesson(): LessonView {
  const [s] = useState(make);
  const [on, setOn] = useState([1, 0, 0]);
  const [q, setQ] = useState(data.q);
  const [late, setLate] = useState(startOf(1));        // where in its cycle input B starts, against input A
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [result, setResult] = useState<Result>();
  const live = useRef({ on, q });
  live.current = { on, q };

  const tick = () => {
    const { on, q } = live.current;
    s.unit.q = q;
    for (let k = 0; k < PER_FRAME; k++) {
      const now = ++s.t * DT;
      for (let i = 0; i < 3; i++) { s.x[i] = s.trains[i].tick(on[i] * data.one_hz, DT); s.ins[i].push(s.x[i]); if (s.x[i]) s.lastIn[i] = now; }
      const up = s.unit.step(s.x);
      s.current.push(s.unit.I); s.volts.push(s.unit.V); s.out.push(up ? 1 : 0);
      if (up) { s.rate.mark(now); s.lastOut = now; }
    }
    s.history.push({ out: s.rate.hz(s.t * DT, 100), volts: s.unit.V });
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const reset = (starts?: number[]) => {
    if (starts) s.trains.forEach((t, i) => { t.start = starts[i]; });
    s.unit.reset(); s.trains.forEach(t => t.reset()); s.t = 0; s.rate.reset(); s.history.clear(); s.lastIn.fill(-1e9); s.lastOut = -1e9;
    [...s.ins, s.current, s.volts, s.out].forEach(t => t.clear());
    setFrame(f => f + 1);
  };
  /** The challenge's measurement: the episode's XOR test at this synapse strength, over random input timings. */
  const test = () => {
    const rows = [0, 0, 0, 0];
    let right = 0;
    for (let k = 0; k < TIMINGS; k++) {
      const got = truthTable(q, [Math.random(), Math.random()]);
      got.forEach((g, i) => { rows[i] += g === XOR[i] ? 1 : 0; });
      right += got.every((g, i) => g === XOR[i]) ? 1 : 0;
    }
    setResult({ q, right, rows });
  };

  const now = s.t * DT, outHz = s.rate.hz(now, 100), count = on[0] + on[1] + on[2];
  const passed = result?.right === TIMINGS;
  const values: Record<string, number> = { out: glow(now - s.lastOut) };
  NAMES.forEach((n, i) => { values[n] = glow(now - s.lastIn[i]); });

  return {
    passed,
    group: { id: "spiking-logic", label: "Spiking logic", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "Half a millisecond", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the neuron", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (passed) return `Passed: one neuron made XOR in all ${TIMINGS} random input timings.`;
        if (!result) return `Set the synapse strength, then press “Test ${TIMINGS} random timings” on the Challenge page.`;
        return `At synapse strength ${result.q} the whole XOR table was right in ${result.right} of ${TIMINGS} timings. `
          + (result.rows[3] < TIMINGS ? "With both inputs on the neuron still fires: the synapse is too weak to hold the voltage high."
            : "With one input on the neuron is silent: the synapse is so strong that one input already holds the voltage high.");
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Logic from spikes</h2>}
        <div className="lab-switches">{NAMES.map((n, i) =>
          <Checkbox key={n} label={`Input ${n}`} checked={!!on[i]} onChange={() => setOn(o => o.map((v, k) => k === i ? 1 - v : v))} />)}</div>
        <span className="lab-guess">{count} on · synapse strength {q} · output <b>{outHz > 0 ? hz(outHz) : "silent"}</b></span>
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => { const r = [Math.random(), Math.random(), Math.random()]; setLate((r[1] - r[0] + 1) % 1); reset(r); }}>Random timing</Button>
        </div>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: XOR from one neuron, right in all ${TIMINGS} random input timings.`
            : `Find a synapse strength that makes inputs A and B an XOR gate. The test holds each of the four input patterns for ${data.ms} ms, at ${TIMINGS} random input timings.`}</span>
          <div className="bio-row"><Button primary onClick={test}>Test {TIMINGS} random timings</Button></div>
          {result && <table className="bio-table"><thead><tr><th>A B</th><th>XOR</th><th>Right, of {TIMINGS}</th></tr></thead><tbody>
            {ROWS.map((r, i) => <tr key={i}><td>{r.join(" ")}</td><td>{XOR[i] ? "fires" : "silent"}</td><td>{result.rows[i]}</td></tr>)}
          </tbody></table>}
          {result && <span>Strength {result.q}: whole table right in {result.right} of {TIMINGS} timings.</span>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} labels={{ out: outHz > 0 ? hz(outHz) : "silent" }} focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        columns={[{ title: "Inputs", nodes: NAMES }, { title: "Neuron", nodes: ["out"] }]}
        wires={NAMES.map(n => ({ from: n, to: "out", weight: 1 }))}
        onPick={n => { const i = NAMES.indexOf(n); if (i >= 0) setOn(o => o.map((v, k) => k === i ? 1 - v : v)); }}
        rows={[
          ...NAMES.map((n, i) => ({ label: `input ${n}`, trace: s.ins[i], kind: "ticks" as const })),
          { label: "input current", trace: s.current, lo: 0, hi: 5 * q, zero: 0, tone: "dim" },
          { label: "membrane voltage (−90 to +30 mV); spike line at −20", trace: s.volts, zero: -20 },
          { label: "output spikes", trace: s.out, kind: "ticks" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Inputs on"><span>{count} of 3</span></FieldRow>
      <FieldRow label="Input frequency when on"><span>{hz(data.one_hz)}</span></FieldRow>
      <FieldRow label="Output frequency (last 100 ms)"><span>{hz(outHz)}</span></FieldRow>
      <FieldRow label="Answer"><span>{outHz > 0 ? "1 (fires)" : "0 (silent)"}</span></FieldRow>
      <FieldRow label="Input current"><span>{s.unit.I.toFixed(1)}</span></FieldRow>
      <FieldRow label="Membrane voltage"><span>{s.unit.V.toFixed(1)} mV</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "output (Hz)", values: s.history.get("out"), lo: 0, hi: 700 },
        { label: "voltage (mV)", values: s.history.get("volts"), lo: -90, hi: 30 },
      ]} />
      <p className="lab-note">One neuron, every weight +1. This page's copy is tested against the real membrane: full recordings, and its truth table at five synapse strengths and six input timings.</p>
    </>,
    properties: <>
      <FieldRow label={`Synapse strength: ${q}`}><Slider ariaLabel="Synapse strength" value={q} onChange={setQ} min={5} max={160} step={5} /></FieldRow>
      <FieldRow label={`Input B starts ${late.toFixed(2)} of a cycle after A`}>
        <Slider ariaLabel="Timing of input B" value={late} onChange={v => { setLate(v); reset([s.trains[0].start, (s.trains[0].start + v) % 1, s.trains[2].start]); }} min={0} max={0.99} step={0.01} /></FieldRow>
      <p className="lab-note">Synapse strength is the current one input spike adds: episode 1 used {data.q}, the strong synapse is {data.strong_q}. Changing the timing restarts the run. The page runs half a millisecond of neuron time per frame.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Click an input to switch it. In the voltage strip the thin line is −20 mV: a spike is the voltage crossing it upward.</p>,
    code: `# XOR in one spiking neuron (labs/bio-perceptron/ep02_spiking_logic/spiking_logic.py)
ONE_HZ, STRONG_Q = 200.0, 90.0            # an input that is on; the strong synapse (episode 1 used 5)
AB = [[0, 0], [0, 1], [1, 0], [1, 1]]

def fires(out):                           # the answer is 1 if the neuron spikes after the first 100 ms
    return out[int(SETTLE / DT):].sum(0) >= 1

spikes = trains(AB * ONE_HZ, 400, start)  # start: random timing of each input
out = perceptron(spikes, w=[1, 1], q=STRONG_Q)
fires(out)                                # [0, 1, 1, 0]: one input fires it, two hold the voltage high`,
  };
}
