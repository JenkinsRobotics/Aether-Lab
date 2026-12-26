import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { BoardView, type Column, type Wire } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./resonatorTag.json";
import { pulseOn, pushes, Tags, TICKS } from "./resonatorTagSim";
import "./resonatorTag.css";

const N = data.patterns.length, IDS = data.patterns.map((_, j) => j);
const COLUMNS: Column[] = [
  { title: "Cue", nodes: ["cue"] }, { title: "Swing", nodes: IDS.map(j => `swing${j}`) }, { title: "Tag", nodes: IDS.map(j => `tag${j}`) },
];
const LABELS: Record<string, string> = { cue: "pulses" };
IDS.forEach(j => { LABELS[`swing${j}`] = `ring ${j + 1}`; LABELS[`tag${j}`] = `memory ${j + 1}`; });
type Rows = Record<string, Record<string, { hit: number; false_alarm: number }>>;
const CAP = data.measured.capacitor as Rows, BIO = data.measured.bio as Rows;
const pct = (v: number) => `${Math.round(v * 100)}%`;
const hits = (m: Rows, tol: number, cue: string) => data.noise_levels.slice(1).map(n => pct(m[`tolerance ${tol}, noise ${n}`][cue].hit)).join(", ");
const clean = (tol: number, cue: string) => pct(CAP[`tolerance ${tol}, noise 0.0`][cue].hit);
const alarms = Math.max(...[CAP, BIO].flatMap(m => Object.values(m).flatMap(r => Object.values(r).map(c => c.false_alarm))));

const SLIDES: Slide[] = [
  { title: "A rhythm as the key to a memory", body: [
    `A memory here is a pattern: which of 64 inputs are on. The Python test stores ${data.stored} of them.`,
    "Can a rhythm act as the key that recalls one memory out of many?" ] },
  { title: "One tag per memory, learned in one go", focus: "Swing", body: [
    "Each memory gets its own resonator from episode 1: a ring of 4 neurons that swings, and a reader. That resonator is the memory's tag.",
    "It learns in one showing. Every input that was on gets a +1 wire to the tag. Every input that was off gets a −1 wire.",
    `So the tag's own pattern pushes it hardest. Any other pattern pushes less, or pushes the wrong way. This page shows the first ${N} of the ${data.stored} memories.` ] },
  { title: "The cue arrives as a rhythm", focus: "Cue", body: [
    `To recall a memory, its pattern is played ${data.pulses} times as short pulses. Each pulse gives the ring a push.`,
    `The ring swings back once every ${data.beat_ms} ms. Pulses that arrive on that beat add up. Pulses off the beat work against each other.`,
    "The pulse size is set so that the full pattern, on the beat, just fires the tag." ] },
  { title: "Only the right cue at the right beat", focus: "Tag", body: [
    `Measured in Python on all ${data.stored} memories, without noise: the exact cue fired its own tag ${clean(0, "exact")} of the time. With 1 bit wrong: ${clean(0, "1 bit off")}. The exact cue at the wrong beat (${data.wrong_beat_ms} ms): ${clean(0, "exact, wrong beat")}.`,
    `Another memory's tag fired ${pct(alarms)} of the time, in every test.`,
    `A tag can be made more forgiving. With tolerance 2 it fired for 1 bit wrong ${clean(2, "1 bit off")}, 2 bits wrong ${clean(2, "2 bits off")}, 4 bits wrong ${clean(2, "4 bits off")}.` ] },
  { title: "With noise", body: [
    `Noise on the input, tolerance 0, exact cue. At noise ${data.noise_levels.slice(1).join(", ")} the capacitor tag fired ${hits(CAP, 0, "exact")} of the time.`,
    `The spiking resonator it replaces fired ${hits(BIO, 0, "exact")}.`,
    "Now try it: pick a memory, click inputs to change the cue, change the beat, and press Play." ] },
];

/** Perceptron, episode 7 - each memory's resonator fires only for its own pattern arriving at its own beat. */
export function useResonatorTagLesson(): LessonView {
  const sim = useRef({ tags: new Tags(), scope: new History(TICKS) });
  const [memory, setMemory] = useState(0);
  const [cue, setCue] = useState(data.patterns[0]);
  const [gap, setGap] = useState(data.beat_ms);
  const [tolerance, setTolerance] = useState(0);
  const [noise, setNoise] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [passed, setPassed] = useState(false);
  const push = useMemo(() => pushes(cue, tolerance), [cue, tolerance]);
  const changed = cue.reduce((a, v, i) => a + (v !== data.patterns[memory][i] ? 1 : 0), 0);
  const live = useRef({ push, gap, noise, memory, changed });
  live.current = { push, gap, noise, memory, changed };

  const step = () => {
    const { tags, scope } = sim.current, { push, gap, noise, memory, changed } = live.current;
    if (tags.t >= TICKS) return false;
    scope.push({ pulse: pulseOn(tags.t, gap) ? 1 : 0 });
    tags.tick(push, gap, noise);
    scope.push({ own: tags.swing(memory), other: Math.max(...IDS.filter(j => j !== memory).map(j => Math.abs(tags.swing(j)))) });
    if (tags.t === TICKS) {       // the trial is over: score it
      setPlaying(false);
      if (changed === 1 && tags.fired[memory] && tags.fired.filter(Boolean).length === 1) setPassed(true);
    }
  };
  useTicker(playing, 100, step, () => setFrame(f => f + 1));
  /** A change of cue, beat or tag starts the trial again and plays it. */
  const again = () => { sim.current.tags.reset(); sim.current.scope.clear(); setPlaying(true); };
  const pick = (j: number) => { setMemory(j); setCue(data.patterns[j]); again(); };
  const flip = (i: number) => { setCue(c => c.map((v, k) => k === i ? 1 - v : v)); again(); };

  const { tags, scope } = sim.current, over = tags.t >= TICKS, others = IDS.filter(j => j !== memory && tags.fired[j]);
  const values: Record<string, number> = { cue: !over && tags.t > 0 && pulseOn(tags.t - 1, gap) ? 1 : 0 };
  IDS.forEach(j => { values[`swing${j}`] = tags.swing(j); values[`tag${j}`] = tags.fired[j] ? 1 : 0; });
  const wires = useMemo<Wire[]>(() => [...IDS.map(j => ({ from: "cue", to: `swing${j}`, weight: Math.sign(push[j]) })),
    ...IDS.map(j => ({ from: `swing${j}`, to: `tag${j}`, weight: 1 }))], [push]);
  const said = !over ? (tags.t ? "playing the cue…" : "press Play to send the cue")
    : tags.fired[memory] ? (others.length ? `memory ${memory + 1} answered, and so did ${others.length} other` : `memory ${memory + 1} answered, and no other`)
    : others.length ? `the wrong memory answered: ${others.map(j => j + 1).join(", ")}` : "no memory answered";
  const hint = changed !== 1 ? `The cue has ${changed} bits changed. Change exactly 1: click one input of the cue.`
    : !over ? "Let the cue play to the end."
    : tags.fired[memory] ? "Another memory answered too. Lower the tolerance or the noise."
    : gap !== data.beat_ms ? `The cue is off the beat. The tags swing every ${data.beat_ms} ms.`
    : tolerance === 0 ? "With tolerance 0 the tag needs every bit right. Raise the tolerance in Properties, then play again."
    : "The tag stayed quiet. Lower the noise and play again.";

  return {
    passed,
    group: { id: "tag", label: "Cue", tools: [
      { id: "play", label: playing ? "Pause" : "Play the cue", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { if (over) again(); else setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { tags.reset(); scope.clear(); setPlaying(false); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? "Passed: a cue with one bit wrong recalled its memory, and no other memory answered." : hint;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Resonance as a memory tag</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => { if (over) again(); else setPlaying(p => !p); }}>{playing ? "Pause" : "Play the cue"}</Button>
          <Button onClick={() => { tags.reset(); scope.clear(); setPlaying(false); setFrame(f => f + 1); }}>Reset</Button>
        </div>
        <span className="lab-dim">Memory to recall</span>
        <div className="tag-pick">{IDS.map(j => <button key={j} type="button" data-on={j === memory} aria-pressed={j === memory} onClick={() => pick(j)}>{j + 1}</button>)}</div>
        <span className="lab-dim">The cue: 64 inputs, {changed ? `${changed} changed from memory ${memory + 1}` : `exactly memory ${memory + 1}`}</span>
        <div className="tag-cue">{cue.map((v, i) => <button key={i} type="button" data-on={!!v} data-changed={v !== data.patterns[memory][i]}
          aria-label={`Input ${i + 1}, ${v ? "on" : "off"}`} aria-pressed={!!v} onClick={() => flip(i)} />)}</div>
        <span className="lab-guess"><b>{said}</b></span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: a cue with one bit wrong recalled its memory, and no other memory answered."
            : "Recall a memory from a cue with exactly one bit wrong. Its own tag must fire and no other."}</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={wires} values={values} labels={LABELS} frame={frame}
        focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined}
        onPick={n => { const j = COLUMNS[2].nodes.indexOf(n), k = COLUMNS[1].nodes.indexOf(n); if (j >= 0 || k >= 0) pick(Math.max(j, k)); }} /></div>
    </>,
    inspector: <>
      <FieldRow label="Memory to recall"><span>{memory + 1} of {N} shown ({data.stored} stored in Python)</span></FieldRow>
      <FieldRow label="Bits changed in the cue"><span>{changed} of 64</span></FieldRow>
      <FieldRow label="Push on its own tag"><span>{pct(push[memory] / data.C)} of what just fires it</span></FieldRow>
      <FieldRow label="Strongest push on another tag"><span>{pct(Math.max(...IDS.filter(j => j !== memory).map(j => push[j])) / data.C)}</span></FieldRow>
      <FieldRow label="Beat of the cue"><span>{gap} ms (the tags swing every {data.beat_ms} ms)</span></FieldRow>
      <FieldRow label="Its own tag"><span>{tags.fired[memory] ? "fired" : over ? "stayed quiet" : "not yet"}</span></FieldRow>
      <FieldRow label="Other tags that fired"><span>{others.length ? others.map(j => j + 1).join(", ") : "none"}</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "pulses of the cue", values: scope.get("pulse"), lo: 0, hi: 1 },
        { label: `swing of ring ${memory + 1} (fires at 1)`, values: scope.get("own"), lo: -1.2, hi: 1.2 },
        { label: "largest swing of any other ring", values: scope.get("other"), lo: -1.2, hi: 1.2 },
      ]} />
      <p className="lab-note">One trial is {data.total_ms} ms. The push is the cue through the tag's +1 and −1 wires, times its pulse size. This page's copy of the resonator is tested against the real one: tick for tick, and on 128 cues.</p>
    </>,
    properties: <>
      <FieldRow label="Beat of the cue (ms between pulses)"><Slider ariaLabel="Beat" value={gap} onChange={v => { setGap(v); again(); }} min={1.5} max={6} step={0.25} /></FieldRow>
      <FieldRow label="Tolerance (wrong bits a tag accepts)"><Slider ariaLabel="Tolerance" value={tolerance} onChange={v => { setTolerance(v); again(); }} min={0} max={2} step={1} /></FieldRow>
      <FieldRow label="Noise on the input"><Slider ariaLabel="Noise" value={noise} onChange={v => { setNoise(v); again(); }} min={0} max={0.1} step={0.01} /></FieldRow>
      <p className="lab-note">Beat {gap} ms · tolerance {tolerance} · noise {noise.toFixed(2)}. The tolerance sets each tag's pulse size: a bigger pulse lets a cue with a few wrong bits still fire it. The Python test measured tolerance 0 and 2, the beats {data.beat_ms} and {data.wrong_beat_ms} ms, and noise up to {data.noise_levels[data.noise_levels.length - 1]} (a fraction of the full pattern's pulse). One tick is {data.tick_ms} ms.</p>
    </>,
    appearance: <p className="lab-note">A ring is blue while it swings up and red while it swings down. A tag turns blue when it fires. A dashed wire means the cue pushes that ring the wrong way. Click a tag to pick its memory.</p>,
    code: `# One resonator per memory, learned in one showing (labs/perceptron/ep07_resonator_tag/resonator_tag.py)
patterns = rand(50, 64) < 0.5                  # 50 memories: which of 64 inputs are on
synapses = patterns * 2 - 1                    # +1 from every input that fired, -1 from every input that stayed quiet
pulse    = C / (ones_in_pattern - tolerance - 0.4)   # C: the push that just fires a resonator at its own beat
push     = (cue @ synapses.T) * pulse          # what the cue pushes each memory's resonator with
tag      = CapResonator()                      # episode 1: a ring of 4 neurons that swings every 3 ms, and a reader
for each of 3 pulses, 0.5 ms long, one beat apart:
    swing = tag.ring(push)                     # on the beat the swings add up
    fired |= tag.read(swing)                   # the reader fires when the swing passes 1`,
  };
}
