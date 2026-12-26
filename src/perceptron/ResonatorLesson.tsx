import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Board, gauss, type BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./resonator.json";
import { pulseAt } from "./resonatorSim";

const TUNINGS = data.tunings, TICK = data.tick_ms;
const BEATS = [...new Set(TUNINGS.map(t => t.beat_ticks))];                                   // ticks per swing
const SHARP_BEAT = 12, KEEPS = TUNINGS.filter(t => t.beat_ticks === SHARP_BEAT).map(t => t.keep); // sharpness was only measured at this beat
const PLAIN = KEEPS[1];                                                                       // the sharpness every beat was measured at
const COLUMNS: Column[] = [
  { title: "Input", nodes: ["in"] }, { title: "Loop: A", nodes: ["A+", "A-"] },
  { title: "Loop: B", nodes: ["B+", "B-"] }, { title: "Reader", nodes: ["reader"] },
];
const LABELS = { in: "pulses", "A+": "A +", "A-": "A −", "B+": "B +", "B-": "B −" };
const WIRES = [...wiresOf(TUNINGS[0].ring), ...wiresOf(TUNINGS[0].read)];                     // the same wiring at every tuning
const ms = (v: number) => v.toFixed(2);
const span = (a: number[]) => a.length ? a.map(ms).join(", ") : "none";
const pct = (v: number) => `${Math.round(v * 1000) / 10}%`;
const find = (beat: number, keep: number) => TUNINGS.findIndex(t => t.beat_ticks === beat && t.keep === keep);
const HOME = TUNINGS[find(SHARP_BEAT, PLAIN)];

const SLIDES: Slide<string[]>[] = [
  { title: "Can plain neurons ring?", body: [
    "A resonator fires only when pulses arrive at its own beat. Too fast or too slow, and it stays silent.",
    "One leaky neuron cannot do this. Its charge only adds up and leaks away, so pulses close together always score highest." ] },
  { title: "A loop that swings", focus: ["Loop: A", "Loop: B"], body: [
    "A is pushed by the input and held back by B (the dashed wires are −1). B is pushed by A.",
    "So charge passes from A to B and comes back with its sign turned. It swings back and forth and dies away, like a bell.",
    "A and B are each a pair of neurons, one for the positive half and one for the negative. Their output is a level, and a level cannot go below 0." ] },
  { title: "A reader that fires", focus: ["Reader"], body: [
    `The fifth neuron is wired +1 to A. It fires a spike when A's swing passes ${data.level}.`,
    "One pulse alone is too small to do that. The pulses have to add up." ] },
  { title: "Only on the beat", focus: ["Input"], body: [
    "Three pulses go in. If each one arrives just as the swing comes round again, the swings add. Off the beat they work against each other.",
    `Measured in Python on the real neuron, with a ${ms(HOME.beat_ms)} ms beat: among separate pulses, the reader fired only at gaps of ${span(data.part_a.cap)} ms.`,
    `Retuned by formula, with no search: ${TUNINGS.filter(t => t.keep === PLAIN).map(t => `asked for ${ms(t.beat_ms)} ms, fired at ${ms(t.fires_at_ms[0])} to ${ms(t.fires_at_ms[t.fires_at_ms.length - 1])} ms`).join("; ")}.` ] },
  { title: "Its limits", body: [
    `Pulses that run together (a gap of ${span(data.part_a.cap_together)} ms) also fire it. A burst is one bigger pulse, and any ringer answers that.`,
    `With noise on the input, measured in Python: ${Object.entries(data.noise).filter(([n]) => +n > 0).map(([n, r]) => `noise ${n}: fired at the right gap in ${pct(r["right gap"])} of trials, at twice the gap in ${pct(r["2 x gap"])}`).join("; ")}.`,
    "Now try it: set the gap, send the pulses, and watch A's charge swing." ] },
];

/** Perceptron, episode 1 - the capacitor resonator: four graded neurons in a loop, read by one spiking neuron. */
export function useResonatorLesson(): LessonView {
  const sim = useRef({ boards: TUNINGS.map(t => ({ ring: new Board(t.ring as BoardData), read: new Board(t.read as BoardData) })),
    history: new History(400), k: 0, x: 0, firedAt: -1, peak: 0, over: false });
  const [beat, setBeat] = useState(BEATS.indexOf(SHARP_BEAT));
  const [sharp, setSharp] = useState(KEEPS.indexOf(PLAIN));
  const [gap, setGap] = useState(6);          // ticks between pulse starts
  const [noise, setNoise] = useState(0);      // random input current, as a fraction of the pulse (averaged over 1 ms)
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [done, setDone] = useState<number[]>([]); // beats (ms) at which the learner made the reader fire, no noise, separate pulses
  const ti = find(BEATS[beat], BEATS[beat] === SHARP_BEAT ? KEEPS[sharp] : PLAIN), t = TUNINGS[ti];
  const live = useRef({ ti, gap, noise });
  live.current = { ti, gap, noise };
  const s = sim.current, b = s.boards[ti];
  const total = (tt: typeof t, g: number) => data.start_ticks + 2 * g + data.pulse_ticks + 3 * tt.beat_ticks;

  const rewind = () => { s.boards.forEach(x => { x.ring.reset(); x.read.reset(); }); s.history.clear(); Object.assign(s, { k: 0, x: 0, firedAt: -1, peak: 0, over: false }); };
  const step = () => {
    const { ti, gap, noise } = live.current, tt = TUNINGS[ti], bb = s.boards[ti];
    if (s.over) return false;
    // noise as in the Python test: standard deviation = noise x half the pulse when averaged over 1 ms
    s.x = pulseAt(s.k, gap, tt.pulse, data.start_ticks, data.pulse_ticks) + (noise ? noise * tt.pulse / 2 * Math.sqrt(1 / TICK) * gauss() : 0);
    const z = bb.ring.tick([s.x]), out = bb.read.tick([...z])[0];
    s.peak = Math.max(s.peak, z[0]);
    if (out > 0 && s.firedAt < 0) s.firedAt = s.k;
    s.history.push({ input: s.x, A: z[0] - z[1], B: z[2] - z[3], reader: out });
    if (++s.k >= total(tt, gap)) {
      s.over = true; setPlaying(false);
      if (s.firedAt >= 0 && !noise && gap * TICK >= tt.min_gap_ms) setDone(d => d.includes(tt.beat_ms) ? d : [...d, tt.beat_ms]);
      return false;
    }
  };
  useTicker(playing, 80, step, () => setFrame(f => f + 1));
  const send = () => { rewind(); setPlaying(true); setFrame(f => f + 1); };
  const change = <T,>(set: (v: T) => void) => (v: T) => { set(v); send(); };

  const values: Record<string, number> = { in: s.x / t.pulse, reader: b.read.z[0] };
  t.ring.names.forEach((n, i) => { values[n] = b.ring.z[i]; });
  const gapMs = gap * TICK, passed = done.length >= 2;
  const verdict = s.firedAt >= 0 ? "fired" : s.over ? "stayed silent" : s.k ? "silent so far" : "waiting";
  const task = `With the noise at 0, find a gap of separate pulses (${ms(t.min_gap_ms)} ms or more at this beat) that makes the reader fire. Then change the beat and find the new gap.`;

  return {
    passed,
    group: { id: "resonator", label: "Resonator", tools: [
      { id: "play", label: playing ? "Pause" : s.over || !s.k ? "Send the pulses" : "Carry on", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Empty the neurons", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { if (playing) setPlaying(false); else if (s.over || !s.k) send(); else setPlaying(true); return ""; }
      if (id === "step") { setPlaying(false); if (s.over) rewind(); step(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { setPlaying(false); rewind(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? `Passed: you made the reader fire at ${done.length} different beats.`
        : `${done.length} of 2 beats done. ${task}`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Find the beat</h2>}
        <div className="lab-switches">
          <Button primary onClick={send}>Send 3 pulses</Button>
          <Button onClick={() => { setPlaying(false); rewind(); setFrame(f => f + 1); }}>Reset</Button>
        </div>
        <span className="lab-guess">gap <b>{ms(gapMs)}</b> ms · beat {ms(t.beat_ms)} ms · A swung to <b>{s.peak.toFixed(2)}</b> of {data.level} · reader <b className={s.firedAt >= 0 ? "lab-pos" : undefined}>{verdict}</b></span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: you found the firing gap at two different beats." : task}</span>
          <meter min={0} max={2} value={Math.min(2, done.length)} aria-label="Beats done" />
          <span>{Math.min(2, done.length)} of 2 beats{done.length ? ` (${done.map(ms).join(" ms, ")} ms)` : ""}</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={WIRES} values={values} labels={LABELS} frame={frame} full={data.level}
        focus={workspace === "learn" ? SLIDES[slide].focus : undefined} onPick={n => { if (n === "in") send(); }} /></div>
    </>,
    inspector: <>
      <FieldRow label="Gap between pulses"><span>{ms(gapMs)} ms</span></FieldRow>
      <FieldRow label="The loop's beat"><span>{ms(t.beat_ms)} ms</span></FieldRow>
      <FieldRow label="Time in this run"><span>{ms(s.k * TICK)} ms</span></FieldRow>
      <FieldRow label="Biggest swing of A"><span>{s.peak.toFixed(3)} (fires above {data.level})</span></FieldRow>
      <FieldRow label="Reader"><span>{s.firedAt >= 0 ? `fired at ${ms(s.firedAt * TICK)} ms` : verdict}</span></FieldRow>
      <FieldRow label="Python: gaps that fire"><span>{span(t.fires_at_ms)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "input", values: s.history.get("input"), lo: -t.pulse, hi: 2 * t.pulse },
        { label: "A's charge", values: s.history.get("A"), lo: -1.5, hi: 1.5 },
        { label: "B's charge", values: s.history.get("B"), lo: -1.5, hi: 1.5 },
        { label: "reader", values: s.history.get("reader"), lo: 0, hi: 1 },
      ]} />
      <p className="lab-note">5 neurons, every weight −1, 0 or +1. This page's copy of the neurons is tested against recordings of the real ones, at every beat and sharpness offered here, for a gap that fires and one that does not.</p>
    </>,
    properties: <>
      <FieldRow label={`Gap: ${ms(gapMs)} ms`}><Slider ariaLabel="Gap between pulses" value={gap} onChange={change(setGap)} min={1} max={60} step={1} /></FieldRow>
      <FieldRow label={`Input noise: ${noise.toFixed(2)}`}><Slider ariaLabel="Input noise" value={noise} onChange={change(setNoise)} min={0} max={0.4} step={0.05} /></FieldRow>
      <FieldRow label={`Beat: ${ms(t.beat_ms)} ms`}><Slider ariaLabel="Beat of the loop" value={beat} onChange={change(setBeat)} min={0} max={BEATS.length - 1} step={1} /></FieldRow>
      <FieldRow label={`Sharpness: ${t.keep}`}><Slider ariaLabel="Sharpness of the loop" value={sharp} onChange={change(setSharp)} min={0} max={KEEPS.length - 1} step={1} /></FieldRow>
      <p className="lab-note">Sharpness is how much of a swing is left one beat later. It can only be changed at the {ms(SHARP_BEAT * TICK)} ms beat; the Python run measured the other beats at {PLAIN} only.</p>
      <p className="lab-note">This tuning: leak {t.leak.toFixed(3)}, wiring scale {t.wiring_scale.toFixed(2)}, both from the formula. Pulse size {t.pulse.toFixed(3)}, which is {data.margin} × the smallest that fires. Noise is a random input current, sized as a fraction of the pulse.</p>
      <p className="lab-note">One tick is {TICK} ms. Each pulse lasts {data.pulse_ticks} ticks. The page runs 80 ticks a second.</p>
    </>,
    appearance: <p className="lab-note">Solid wires are +1, dashed wires are −1. A neuron fills in as its output rises. Click the input to send the pulses again.</p>,
    code: `# The capacitor resonator: 5 standard universal-perceptron neurons (labs/perceptron/ep01_capacitor_resonator/capacitor_resonator.py)
ang  = 2 * pi / beat_ticks
leak = keep ** (1 / beat_ticks) * cos(ang)      # keep = how much of a swing survives one whole beat
g    = leak * tan(ang) / (1 - leak)             # the scale of the loop's wiring
ring = Universal(1, 4, out="graded", rec=True)  # A+, A-, B+, B-: leaky charge, decimal out
#   A+ <- +input  -B+  +B-        B+ <- +A+  -A-
#   A- <- -input  +B+  -B-        B- <- -A+  +A-
read = Universal(4, 1, out="spike")             # +1 from A+, fires when A's swing passes 1
for x in pulses(gap, n=3, width=0.5):           # one tick = 0.25 ms
    z = ring(x)                                 # charge = leak * charge + (1 - leak) * (inputs + loop)
    fired |= read(z) > 0`,
  };
}
