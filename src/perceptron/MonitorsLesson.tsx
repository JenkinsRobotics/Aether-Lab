import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import type { BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column, type Wire } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./monitors.json";
import { driveAt, inStep, Monitors, rises } from "./monitorsSim";
import { SpikeRaster } from "./SpikeRaster";

const WATCHED = data.pop.names, RING = data.ring.names;
const COLUMNS: Column[] = [
  { title: "Watched", nodes: WATCHED }, { title: "Monitors", nodes: ["amount", "together"] },
  { title: "Beat ring", nodes: RING }, { title: "Beat", nodes: ["beat"] },
];
const LABELS: Record<string, string> = { together: "in step", beat: "on the beat" };
WATCHED.forEach((n, i) => { LABELS[n] = `${i + 1}`; });
// every monitor listens to all 8 watched neurons; the beat ring's one input line is the sum of their spikes
const WIRES: Wire[] = [...wiresOf(data.amount as BoardData), ...wiresOf(data.together as BoardData), ...wiresOf(data.beat as BoardData),
  ...wiresOf(data.ring as BoardData).flatMap(w => w.from === "in" ? WATCHED.map(from => ({ ...w, from })) : [w])];
const WINDOW = 1200, SHOWN = 480;      // ticks measured (300 ms) and ticks drawn (120 ms)
const SAME = 0.1, QUIET = 10, BUSY = 100; // the challenge: amounts within 10% of each other; in step under 10 a second against over 100
const M = data.measured as Record<string, Record<string, number[]>>, CLEAN = M["0.0"];
const one = (v: number) => v.toFixed(1), whole = (v: number) => `${Math.round(v)}`, pct = (v: number) => `${Math.round(v * 100)}%`;
type Snap = { amount: number; together: number; what: string };

const SLIDES: Slide[] = [
  { title: "Neurons that watch other neurons", focus: "Watched", body: [
    "Eight neurons each fire on their own steady input. Nothing connects them.",
    "Can another neuron report on the state of the group? Three monitors listen to all eight, each through a +1 wire." ] },
  { title: "The amount monitor", focus: "Monitors", body: [
    "The amount monitor has a slow leak (10 ms), and its output is a level. Each spike it hears adds a little; the level follows how much the group fires.",
    `Measured in Python: level ${one(CLEAN.amount_level[0])} when quiet, ${one(CLEAN.amount_level[1])} with 3 neurons firing, ${one(CLEAN.amount_level[2])} with all 8.` ] },
  { title: "The in-step monitor", focus: "Monitors", body: [
    "The in-step monitor has a fast leak (0.5 ms) and a high threshold. One spike is not enough. It switches on only when most of the eight fire in the same tick.",
    `Measured with all 8 firing: out of step it switched on ${whole(CLEAN.together_per_s[2])} times a second, in step ${whole(CLEAN.together_per_s[3])} times a second.`,
    `The amount monitor read ${one(CLEAN.amount_level[2])} and ${one(CLEAN.amount_level[3])}: the same firing rate, so it cannot tell these two states apart.` ] },
  { title: "The beat monitor", focus: "Beat ring", body: [
    `The beat monitor is the capacitor resonator from episode 1: a ring of 4 neurons that swings, and a reader. It is tuned to a beat of ${data.beat_ticks} ticks.`,
    `It fires only when volleys arrive on that beat. Measured with 8 in step: ${whole(CLEAN.beat_per_s[3])} times a second at the slower rate, ${whole(CLEAN.beat_per_s[4])} times a second at the faster rate, which is its beat.` ] },
  { title: "With noise, the group falls out of step", body: [
    `These neurons only stay in step because they are identical. Measured in the faster state: without noise, at least 6 of the 8 fired together on ${pct(CLEAN.watched_in_step[4])} of the ticks with any spike. At noise 0.11 that fell to ${pct(M["0.11"].watched_in_step[4])}.`,
    `So the in-step monitor went from ${whole(CLEAN.together_per_s[4])} to ${whole(M["0.11"].together_per_s[4])} times a second. It is right: unconnected neurons do not keep a shared timing under noise.`,
    "Now try it: press Play, click watched neurons to switch them off, and shift their timing." ] },
];

/** Perceptron, episode 6 - monitor neurons report how much a group fires, whether it fires in step, and on which beat. */
export function useMonitorsLesson(): LessonView {
  const sim = useRef({ m: new Monitors(), trains: new History(WINDOW), scope: new History(), t: 0, held: 0, lit: {} as Record<string, number>,
    shown: {} as Record<string, number>, amount: 0, together: 0, beat: 0, inStep: 0, hz: 0 });
  const [on, setOn] = useState(WATCHED.map(() => true));
  const [late, setLate] = useState(0);
  const [level, setLevel] = useState(data.slow);
  const [noise, setNoise] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [saved, setSaved] = useState<(Snap | null)[]>([null, null]);
  const [passed, setPassed] = useState(false);
  const live = useRef({ on, late, level, noise });
  live.current = { on, late, level, noise };

  const step = () => {
    const s = sim.current, { on, late, level, noise } = live.current;
    s.m.tick(WATCHED.map((_, k) => driveAt(k, s.t, on[k], level, late)), noise);
    const row: Record<string, number> = { amount: s.m.amount.z[0], together: s.m.together.z[0] > 0 ? 1 : 0, beat: s.m.beat.z[0], count: s.m.count };
    WATCHED.forEach((n, i) => { row[n] = s.m.pop.z[i]; });
    for (const n of [...WATCHED, "together", "beat"]) if (row[n]) s.lit[n] = 1;
    s.trains.push(row);
    s.t++; s.held++;
  };
  /** Once per frame: what fired since the last frame, and the measurements over the last 300 ms. */
  const measure = () => {
    const s = sim.current, n = Math.min(s.held, WINDOW), last = (name: string) => n ? s.trains.get(name).slice(-n) : [];
    const sec = Math.max(n, 1) * data.tick_ms / 1000, count = last("count");
    s.amount = last("amount").reduce((a, v) => a + v, 0) / Math.max(n, 1);
    s.together = rises(last("together")) / sec; s.beat = rises(last("beat")) / sec;
    s.inStep = inStep(count); s.hz = count.reduce((a, v) => a + v, 0) / 8 / sec;
    s.shown = { ...s.lit, amount: s.m.amount.z[0] * 2 };       // the level, drawn so 0.5 is full colour
    RING.forEach((name, i) => { s.shown[name] = s.m.ring.z[i]; });
    s.lit = {};
    s.scope.push({ amount: s.m.amount.z[0], together: s.together, beat: s.beat });
    setFrame(f => f + 1);
  };
  useTicker(playing, 400, step, measure);
  const hold = () => { sim.current.held = 0; };
  const restart = () => { sim.current.m.restart(); sim.current.t = 0; hold(); };
  const flip = (k: number) => { setOn(v => v.map((b, i) => i === k ? !b : b)); restart(); };

  const s = sim.current, full = s.held >= WINDOW, firing = on.filter(Boolean).length;
  const what = `${firing} of 8 firing, ${late ? `each ${late} ticks after the last` : "in step"}`;
  const save = (i: number) => {
    const next = saved.map((v, k) => k === i ? { amount: s.amount, together: s.together, what } : v);
    setSaved(next);
    const [a, b] = next;
    if (a && b && Math.max(a.amount, b.amount) > 0.05 && Math.abs(a.amount - b.amount) <= SAME * Math.max(a.amount, b.amount)
      && Math.min(a.together, b.together) < QUIET && Math.max(a.together, b.together) > BUSY) setPassed(true);
  };
  const verdict = () => {
    const [a, b] = saved;
    if (!a || !b) return "Save two states. Hold a setting for 3 seconds while it plays, then press a Save button.";
    if (Math.max(a.amount, b.amount) <= 0.05) return "Both saved states are quiet. Switch some watched neurons on.";
    if (Math.abs(a.amount - b.amount) > SAME * Math.max(a.amount, b.amount)) return `The amount monitor can tell these apart (${a.amount.toFixed(2)} against ${b.amount.toFixed(2)}). Keep the same number of neurons firing at the same rate in both states.`;
    return `The amounts match, but the in-step monitor reads ${whole(a.together)} and ${whole(b.together)} times a second. One state needs to be in step (over ${BUSY} a second) and the other out of step (under ${QUIET}).`;
  };

  return {
    passed,
    group: { id: "monitors", label: "Monitors", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the neurons", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); measure(); return ""; }
      if (id === "reset") { s.m.reset(); s.trains.clear(); s.scope.clear(); s.t = 0; hold(); measure(); return ""; }
      if (id === "check") return passed ? "Passed: two states the amount monitor reads the same, and the in-step monitor tells apart." : verdict();
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Neurons that watch other neurons</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => { s.m.reset(); s.trains.clear(); s.scope.clear(); s.t = 0; hold(); measure(); }}>Reset</Button>
        </div>
        <span className="lab-guess">{what}<br />amount <b>{s.amount.toFixed(2)}</b> · in step <b>{whole(s.together)}</b> a second · on the beat <b>{whole(s.beat)}</b> a second</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: the amount monitor reads both states the same, and the in-step monitor tells them apart."
            : "Find two states that the amount monitor cannot tell apart and the in-step monitor can. Hold each for 3 seconds, then save it."}</span>
          {saved.map((v, i) => <span key={i} className="lab-switches" style={{ justifyContent: "space-between", alignItems: "center" }}>
            <span className="lab-dim">{v ? `${v.what}: amount ${v.amount.toFixed(2)}, in step ${whole(v.together)} a second` : `State ${i + 1}: not saved`}</span>
            <Button disabled={!full} onClick={() => save(i)}>Save {i + 1}</Button>
          </span>)}
          {!full && <span className="lab-dim">{playing ? "Measuring the last 300 ms…" : "Press Play to measure."}</span>}
        </div>}
        {notice}
      </section>
      <div style={{ flex: 1, minWidth: 0, alignSelf: "stretch", display: "flex", flexDirection: "column", gap: 12 }}>
        <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={WIRES} values={s.shown} labels={LABELS} frame={frame}
          focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined}
          onPick={n => { const k = WATCHED.indexOf(n); if (k >= 0) flip(k); }} /></div>
        <SpikeRaster frame={frame} span={SHOWN} rows={[
          ...WATCHED.map((n, i) => ({ label: `watched ${i + 1}${on[i] ? "" : " (off)"}`, spikes: s.trains.get(n), tone: "text" as const })),
          { label: "in step", spikes: s.trains.get("together") }, { label: "on the beat", spikes: s.trains.get("beat") }]} />
      </div>
    </>,
    inspector: <>
      <FieldRow label="Watched neurons firing"><span>{firing} of 8, {whole(s.hz)} spikes a second each</span></FieldRow>
      <FieldRow label="Amount monitor (level)"><span>{s.amount.toFixed(3)}</span></FieldRow>
      <FieldRow label="In-step monitor"><span>on {whole(s.together)} times a second</span></FieldRow>
      <FieldRow label="Beat monitor"><span>fires {whole(s.beat)} times a second</span></FieldRow>
      <FieldRow label="6 or more fire in one tick"><span>{pct(s.inStep)} of firing ticks</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "amount (level)", values: s.scope.get("amount"), lo: 0, hi: 0.8 },
        { label: "in step, times a second", values: s.scope.get("together"), lo: 0, hi: 300 },
        { label: "on the beat, times a second", values: s.scope.get("beat"), lo: 0, hi: 300 },
      ]} />
      <p className="lab-note">Measured over the last 300 ms. This page's copy of all 15 neurons is tested against a recording of the real ones through four of the Python test's states.</p>
    </>,
    properties: <>
      <FieldRow label="Timing shift between neighbours (ticks)"><Slider ariaLabel="Timing shift" value={late} onChange={v => { setLate(v); restart(); }} min={0} max={6} step={1} /></FieldRow>
      <FieldRow label="Steady input (how fast they fire)"><Slider ariaLabel="Steady input" value={level} onChange={v => { setLevel(v); restart(); }} min={data.slow} max={data.fast} step={0.01} /></FieldRow>
      <FieldRow label="Noise on every neuron"><Slider ariaLabel="Noise" value={noise} onChange={v => { setNoise(v); hold(); }} min={0} max={0.9} step={0.01} /></FieldRow>
      <p className="lab-note">Shift {late} ticks · input {level.toFixed(2)} thresholds · noise {noise.toFixed(2)}. Shift 0 is in step: every neuron gets the same input from the same tick. With a shift, each neuron starts that many ticks after its neighbour and gets 1% more input, as the Python test makes “out of step” (it used 3 ticks). The Python test used inputs {data.slow} and {data.fast}; the beat monitor is tuned to the rate {data.fast} gives. Every change starts the watched neurons again from empty. One tick is {data.tick_ms} ms; the page runs 400 ticks a second.</p>
    </>,
    appearance: <p className="lab-note">Click a watched neuron to switch it off or on. A neuron lights when it fires. The ring neurons show the swing of the beat monitor. The strip below shows the last 120 ms.</p>,
    code: `# 8 watched neurons and 3 monitors (labs/perceptron/ep06_monitors/monitors.py)
watched  = Board(drives, {f"p{i}": dict(w={f"d{i}": 1}, tau=40) for i in range(8)}, out="spike")
amount   = Board(watched, {"amount":   dict(w={p: 1 for p in watched}, thr=0.0, tau=40)}, out="graded")  # slow leak: a level
together = Board(watched, {"together": dict(w={p: 1 for p in watched}, thr=2.4, tau=2)})                 # fast leak, high threshold
beat     = CapResonator(beat_ticks=14)                    # episode 1's resonator: a ring of 4 neurons and a reader
each tick:
    spikes = watched.tick(steady_inputs)
    amount.tick(spikes); together.tick(spikes)            # both hear every watched neuron through a +1 wire
    beat.read(beat.ring(sum(spikes) * 0.075))             # the ring is pushed by how many fired this tick`,
  };
}
