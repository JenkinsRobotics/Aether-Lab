import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, SpikingNeuron, Train, glow, startOf } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import data from "./spikingPerceptron.json";

const DT = data.dt, NAMES = ["a", "b", "c"];
const PER_FRAME = 20;            // membrane steps per animation frame: 1 ms of neuron time
const HOLD = 300;                // ms of neuron time one challenge measurement takes (the first `settle_ms` are skipped)
const WANT = [1, 1, -1];
/** The challenge's three measurements, by weighted sum of the input frequencies (Hz). */
const BANDS = [
  { id: "low", label: "0 or less", fits: (sum: number) => sum <= 0 },
  { id: "mid", label: "80 to 140", fits: (sum: number) => sum >= 80 && sum <= 140 },
  { id: "high", label: "220 or more", fits: (sum: number) => sum >= 220 },
];
const A = data.A, firstOn = A.out_hz.findIndex(v => v > 0), last = A.in_hz.length - 1;
const first = Object.entries(data.D.first_spike_ms);
const sign = (w: number) => w > 0 ? "+1" : w < 0 ? "−1" : "0";

const SLIDES: Slide[] = [
  { title: "Spikes instead of numbers", body: [
    "So far a neuron's inputs and output were plain numbers. A real neuron sends spikes: short jumps of voltage.",
    "Here a value is how often a line spikes, in spikes per second (Hz). Does one neuron still work that way?" ] },
  { title: "A body that fires by itself", focus: "Neuron", body: [
    "The neuron's body is a membrane: a small store of charge with a leak and two kinds of channels.",
    "Enough input current makes its voltage jump up and fall back. That jump is a spike. No threshold rule is written in; the spike comes out of the membrane's own equations." ] },
  { title: "Each input spike adds a pulse of current", focus: "Inputs", body: [
    `Every input spike adds ${data.q} units of current through its weight (−1, 0 or +1). The pulse fades over ${data.tau_s} ms.`,
    "Fast input spikes pile up into a strong current. A −1 weight takes current away." ] },
  { title: "Frequency in, frequency out", focus: "Neuron", body: [
    `Measured in Python on the real membrane, one input with weight +1: silent up to ${A.in_hz[firstOn - 1]} Hz in, then ${A.out_hz[firstOn]} Hz out at ${A.in_hz[firstOn]} Hz in, rising to ${A.out_hz[last]} Hz out at ${A.in_hz[last]} Hz in.`,
    "Below the onset the current leaks away before the voltage can jump." ] },
  { title: "The output follows the weighted sum", body: [
    `Weights +1 +1 −1, ${data.B.mixes} random mixes of input frequencies: the output frequency follows the weighted sum of the inputs (correlation ${data.B.correlation.toFixed(3)}).`,
    `The onset is soft: between a sum of ${Math.round(data.B.lowest_firing_sum)} and ${Math.round(data.B.highest_silent_sum)} Hz, firing depends on how the input spikes line up.` ] },
  { title: "It answers in time", body: [
    `Input stepped 150 → 300 → 150 Hz: the output went ${data.D.step_out_hz.map(v => Math.round(v)).join(" → ")} Hz. A stronger input also answers sooner: the first output spike came after ${first[0][1].toFixed(1)} ms at ${Number(first[0][0])} Hz in, and after ${first[first.length - 1][1].toFixed(1)} ms at ${Number(first[first.length - 1][0])} Hz in.`,
    "Now try it: press play, then change the input frequencies, the weights and the synapse strength." ] },
];

const make = () => ({
  unit: new SpikingNeuron({ w: [1, 0, 0], q: data.q, tauS: data.tau_s, dt: DT, start: data.rest as [number, number] }),
  trains: NAMES.map((_, i) => new Train(startOf(i))), x: new Float64Array(3), t: 0,
  ins: NAMES.map(() => new Trace()), current: new Trace(), volts: new Trace(), out: new Trace(),
  rate: new Rate(), lastIn: [-1e9, -1e9, -1e9], lastOut: -1e9, history: new History(), heldAt: 0, measured: false,
});

/** Bio-Perceptron, episode 1 - the spiking perceptron: frequencies in, −1 / 0 / +1 weights, a frequency out. */
export function useSpikingPerceptronLesson(): LessonView {
  const [s] = useState(make);
  const [freq, setFreq] = useState([150, 0, 0]);
  const [w, setW] = useState([1, 0, 0]);
  const [q, setQ] = useState(data.q);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [got, setGot] = useState<Record<string, number>>({});       // band id -> output Hz measured there
  const live = useRef({ freq, w, q });
  live.current = { freq, w, q };
  const sum = freq.reduce((a, f, i) => a + f * w[i], 0);

  const tick = () => {
    const { freq, w, q } = live.current;
    s.unit.w = w; s.unit.q = q;
    for (let k = 0; k < PER_FRAME; k++) {
      const now = ++s.t * DT;
      for (let i = 0; i < 3; i++) { s.x[i] = s.trains[i].tick(freq[i], DT); s.ins[i].push(s.x[i]); if (s.x[i]) s.lastIn[i] = now; }
      const up = s.unit.step(s.x);
      s.current.push(s.unit.I); s.volts.push(s.unit.V); s.out.push(up ? 1 : 0);
      if (up) { s.rate.mark(now); s.lastOut = now; }
    }
    const now = s.t * DT, net = freq.reduce((a, f, i) => a + f * w[i], 0);
    s.history.push({ sum: net, out: s.rate.hz(now) });
    if (!s.measured && now - s.heldAt >= HOLD) {      // nothing changed for HOLD ms: one measurement, as the episode takes it
      s.measured = true;
      const out = s.rate.count(s.heldAt + data.settle_ms, now) / (HOLD - data.settle_ms) * 1000;
      const band = BANDS.find(b => b.fits(net));
      if (band && w.every((v, i) => v === WANT[i])) setGot(g => ({ ...g, [band.id]: out }));
    }
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const hold = () => { s.heldAt = s.t * DT; s.measured = false; };
  const reset = () => {
    s.unit.reset(); s.trains.forEach(t => t.reset()); s.t = 0; s.rate.reset(); s.history.clear(); s.lastIn.fill(-1e9); s.lastOut = -1e9;
    [...s.ins, s.current, s.volts, s.out].forEach(t => t.clear()); hold();
  };
  const set = <T,>(list: T[], i: number, v: T) => list.map((x, k) => k === i ? v : x);

  const now = s.t * DT, outHz = s.rate.hz(now);
  const passed = got.low === 0 && got.mid > 0 && got.high > got.mid;
  const values: Record<string, number> = { out: glow(now - s.lastOut) };
  NAMES.forEach((n, i) => { values[n] = glow(now - s.lastIn[i]); });
  const labels = Object.fromEntries([...NAMES.map((n, i) => [n, `${n} · ${freq[i]} Hz`]), ["out", hz(outHz)]]);
  const weightsRight = w.every((v, i) => v === WANT[i]);
  const waiting = playing && !s.measured ? `measuring: ${Math.min(HOLD, Math.round(now - s.heldAt))} of ${HOLD} ms` : s.measured ? "measured; change an input for the next one" : "press play";

  return {
    passed,
    group: { id: "spiking-perceptron", label: "Spiking perceptron", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One millisecond", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the neuron", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? "Passed: silent for a low sum, firing for a middle sum, and faster for a high sum."
        : !weightsRight ? "Set the three weights to +1, +1 and −1 first (Properties)."
        : `${BANDS.filter(b => got[b.id] !== undefined).length} of 3 measurements taken. Press play, set the input frequencies so the weighted sum falls in a missing row, and leave them for ${HOLD} ms.`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>The spiking perceptron</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => { reset(); setFrame(f => f + 1); }}>Reset</Button>
        </div>
        <span className="lab-guess">weighted sum <b className={sum < 0 ? "lab-neg" : "lab-pos"}>{hz(sum)}</b> · output <b>{hz(outHz)}</b></span>
        <span className="lab-readout">{freq.map((f, i) => `${sign(w[i])}·${f}`).join("  ")}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: the output frequency followed the weighted sum."
            : `Set the weights to +1, +1, −1. Then measure the output at three weighted sums. One measurement takes ${HOLD} ms with nothing changed.`}</span>
          <table className="bio-table"><thead><tr><th>Weighted sum (Hz)</th><th>Output</th></tr></thead><tbody>
            {BANDS.map(b => <tr key={b.id}><td>{b.label}</td><td>{got[b.id] === undefined ? "not measured" : hz(got[b.id])}</td></tr>)}
          </tbody></table>
          <span className="lab-dim">{weightsRight ? waiting : "weights are not +1, +1, −1 yet"}</span>
          <span className="lab-dim">To pass: silent in the first row, firing in the second, faster in the third.</span>
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} labels={labels} focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        columns={[{ title: "Inputs", nodes: NAMES }, { title: "Neuron", nodes: ["out"] }]}
        wires={NAMES.flatMap((n, i) => w[i] ? [{ from: n, to: "out", weight: w[i] }] : [])}
        rows={[
          ...NAMES.map((n, i) => ({ label: `input ${n} (weight ${sign(w[i])})`, trace: s.ins[i], kind: "ticks" as const, tone: w[i] > 0 ? "pos" as const : w[i] < 0 ? "neg" as const : "dim" as const })),
          { label: "input current", trace: s.current, lo: -4 * Math.max(q, 1), hi: 8 * Math.max(q, 1), zero: 0, tone: "dim" },
          { label: "membrane voltage (−90 to +30 mV)", trace: s.volts },
          { label: "output spikes", trace: s.out, kind: "ticks" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Weighted sum of inputs"><span>{hz(sum)}</span></FieldRow>
      <FieldRow label="Output frequency (last 200 ms)"><span>{hz(outHz)}</span></FieldRow>
      <FieldRow label="Output, from the last gap"><span>{hz(s.rate.gapHz())}</span></FieldRow>
      <FieldRow label="Input current"><span>{s.unit.I.toFixed(1)}</span></FieldRow>
      <FieldRow label="Membrane voltage"><span>{s.unit.V.toFixed(1)} mV</span></FieldRow>
      <FieldRow label="Neuron time"><span>{now.toFixed(0)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "weighted sum (Hz)", values: s.history.get("sum"), lo: -400, hi: 800 },
        { label: "output (Hz)", values: s.history.get("out"), lo: 0, hi: 250 },
      ]} />
      <p className="lab-note">One neuron, weights −1, 0 or +1. This page's copy of the membrane is tested against recordings of the real one, spike for spike.</p>
    </>,
    properties: <>
      {NAMES.map((n, i) => <FieldRow key={n} label={`Input ${n} frequency (Hz)`}>
        <Slider ariaLabel={`Input ${n} frequency`} value={freq[i]} onChange={v => { setFreq(f => set(f, i, v)); hold(); }} min={0} max={400} step={10} /></FieldRow>)}
      {NAMES.map((n, i) => <FieldRow key={n} label={`Weight ${n}: ${sign(w[i])}`}>
        <Slider ariaLabel={`Weight ${n}`} value={w[i]} onChange={v => { setW(x => set(x, i, Math.round(v))); hold(); }} min={-1} max={1} step={1} /></FieldRow>)}
      <FieldRow label={`Synapse strength: ${q}`}><Slider ariaLabel="Synapse strength" value={q} onChange={v => { setQ(v); hold(); }} min={0} max={20} step={0.5} /></FieldRow>
      <p className="lab-note">Synapse strength is the current one input spike adds; the episode uses {data.q}. The page runs slowly on purpose: 1 ms of neuron time per frame, in steps of {DT} ms.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Solid wires are +1, dashed wires are −1. Blue marks are spikes on a +1 input, red on a −1 input.</p>,
    code: `# The spiking perceptron (labs/bio-perceptron/ep01_spiking_perceptron/spiking_perceptron.py)
DT, TAU_S, Q = 0.05, 10.0, 5.0            # ms per step, ms a pulse of current lasts, current per input spike
CELL = BioNeuron()                        # the active membrane: spikes come out of its equations

def perceptron(spikes, w, bias=0.0):      # spikes: (steps, inputs) of 0 / 1, w: -1 / 0 / +1 per input
    drive = (spikes * w).sum(-1)
    s, fade = 0.0, exp(-DT / TAU_S)
    for t in range(len(drive)):
        s = s * fade + drive[t]           # the synapse: every spike adds a pulse, the pulses fade
        I[t] = Q * s + bias               # the input current
    V, out = CELL.run(I, DT, "exp2")      # the membrane; a spike = the voltage crossing -20 mV upward
    return out                            # its value is how often it fires (Hz)`,
  };
}
