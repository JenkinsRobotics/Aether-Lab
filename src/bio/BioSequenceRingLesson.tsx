import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { DT, NEED, NEURONS, Ring, STAGES, Stretch, WIRE_NAMES, playedBoth } from "./bioSequenceRing";
import data from "./bioSequenceRing.json";

const DIAL = data.dial, PLAN = Object.fromEntries(data.plan.map(p => [p.label, p]));
const WORKS = DIAL.filter(d => d.in_order), SLOWEST = WORKS[0], FASTEST = WORKS.reduce((a, d) => d.ms_per_step! < a.ms_per_step! ? d : a);
const BREAKS = DIAL.find(d => !d.in_order)!;
const DIR_LABEL: Record<string, string> = { "1": "forward", "0": "hold", "-1": "reverse" };
const ms = (v: number | null | undefined) => v == null ? "none yet" : `${Math.round(v)} ms`;

// The firing view, drawn from the episode's own wiring (data.fast / inh / slow): nothing is wired here.
const next = (i: number, by: number) => STAGES[(i + by + 4) % 4];
const LABELS: Record<string, string> = { START: "start" };
STAGES.forEach((s, i) => { LABELS[`f${s}`] = `${s}→${next(i, 1)}`; LABELS[`r${s}`] = `${s}→${next(i, -1)}`; });
const COLUMNS = [
  { title: "Controller", nodes: ["FWD", "REV", "START"] },
  { title: "Forward gates", nodes: STAGES.map(s => `f${s}`) },
  { title: "Stages", nodes: STAGES },
  { title: "Reverse gates", nodes: STAGES.map(s => `r${s}`) },
];
const WIRES = NEURONS.flatMap((to, i) => WIRE_NAMES.flatMap((from, w) => from === to ? [] : [
  ...(data.fast[i][w] || data.slow[i][w] ? [{ from, to, weight: 1 }] : []), ...(data.inh[i][w] ? [{ from, to, weight: -1 }] : [])]));

const SLIDES: Slide[] = [
  { title: "A sequence on spikes", body: [
    "Can spiking neurons step through a sequence, forwards and backwards, at a speed you choose?",
    `Here four stage neurons, ${STAGES.join(", ")}, pass one burst of firing round a ring. Nothing ticks: there is no clock.` ] },
  { title: "One burst at a time", focus: "Stages", body: [
    "A stage that fires keeps itself firing through a +1 wire to itself.",
    "It also holds the three other stages down with strong −1 wires. So only one stage fires at a time, and the ring remembers where the burst is." ] },
  { title: "Gates hand the burst on", focus: "Forward gates", body: [
    "Each stage has a gate for each direction. A gate fires only when its stage fires and its controller neuron fires too.",
    `The gate feeds the next stage through a slow synapse. Each spike fills it a little (${data.k_slow} of what is left) and it fades over ${data.tau_slow} ms. When it is full enough, the next stage switches on and takes over.` ] },
  { title: "The controller's frequency is the speed", focus: "Controller", body: [
    "Two more neurons, FWD and REV, steer the ring with nothing but their own firing. A faster controller fills the slow synapse sooner.",
    `Measured on the real neurons: FWD at ${Math.round(PLAN.forward.controller_hz)} Hz gave ${Math.round(PLAN.forward.ms_per_step!)} ms per step, and at ${Math.round(PLAN["forward, slow"].controller_hz)} Hz it gave ${Math.round(PLAN["forward, slow"].ms_per_step!)} ms. Across the speed dial: ${Math.round(SLOWEST.ms_per_step!)} ms per step at ${Math.round(SLOWEST.controller_hz)} Hz down to ${Math.round(FASTEST.ms_per_step!)} ms at ${Math.round(FASTEST.controller_hz)} Hz.` ] },
  { title: "Hold, reverse, and too fast", body: [
    `With both controller neurons silent the burst stayed where it was (on ${PLAN.hold.order}). With REV firing at ${Math.round(PLAN.reverse.controller_hz)} Hz the order ran backwards, at ${Math.round(PLAN.reverse.ms_per_step!)} ms per step. After a change of direction, the step in progress finishes first.`,
    `It has a limit. At ${Math.round(BREAKS.controller_hz)} Hz the ring broke: two stages fired at once ${Math.round(100 * BREAKS.two_at_once)}% of the time.` ] },
  { title: "Now try it", body: [
    "Press play. Choose forward, hold or reverse, and turn the speed dial.",
    `In the challenge, play the sequence in order at two speeds forwards and at two speeds backwards (${NEED} steps in a row each).` ] },
];

const SIZE = 4000;                                           // steps the strips show: 400 ms
const make = () => ({
  ring: new Ring(), stretch: new Stretch(1, 0), fwd: new Rate(), rev: new Rate(), history: new History(),
  last: Object.fromEntries(WIRE_NAMES.map(n => [n, -1e9])) as Record<string, number>, holder: -1,
  ticks: [0, 1, 2, 3, 4, 5].map(() => new Trace(SIZE)), slow: new Trace(SIZE),
});
type Played = { ms: number | null; hz: number };

/** Bio-Perceptron, episode 5 - a spiking sequence ring: a burst moves round four neurons, steered by two others. */
export function useBioSequenceRingLesson(): LessonView {
  const sim = useRef<ReturnType<typeof make>>(undefined);
  const [dir, setDir] = useState(1);
  const [dial, setDial] = useState(DIAL.findIndex(d => d.current === PLAN.forward.fwd));
  const [perFrame, setPerFrame] = useState(10);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [played, setPlayed] = useState<Record<string, Played>>({});      // "dir:dial" -> the run that counted
  const live = useRef({ dir, dial, perFrame });
  live.current = { dir, dial, perFrame };
  const s = (sim.current ??= make());

  const tick = () => {
    const { dir, dial, perFrame } = live.current, ring = s.ring, c = DIAL[dial].current;
    if (s.stretch.dir !== dir || s.stretch.dial !== dial) s.stretch = new Stretch(dir, dial);      // the command changed
    const st = s.stretch, was = st.played;
    for (let k = 0; k < perFrame; k++) {
      const start = data.start.includes(ring.t);
      ring.step(dir > 0 ? c : 0, dir < 0 ? c : 0);
      const now = ring.ms;
      if (start) s.last.START = now;
      if (ring.ctrl.up[0]) { s.fwd.mark(now); s.last.FWD = now; }
      if (ring.ctrl.up[1]) { s.rev.mark(now); s.last.REV = now; }
      NEURONS.forEach((n, i) => { if (ring.body.up[i]) { s.last[n] = now; if (i < 4) s.holder = i; } });
      st.push(ring.body.up);
      s.ticks[0].push(ring.ctrl.up[0]); s.ticks[1].push(ring.ctrl.up[1]);
      for (let i = 0; i < 4; i++) s.ticks[2 + i].push(ring.body.up[i]);
      s.slow.push(Math.max(...ring.sl.subarray(7)));
    }
    const now = ring.ms, cHz = (dir > 0 ? s.fwd : s.rev).hz(now);
    s.history.push({ stage: s.holder, hz: dir ? cHz : 0 });
    if (st.played && (!was || frame % 30 === 0)) setPlayed(p => ({ ...p, [`${dir}:${dial}`]: { ms: st.msPerStep, hz: cHz } }));
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));

  const ring = s.ring, now = ring.ms, st = s.stretch, d = DIAL[dial];
  const liveHz = dir > 0 ? s.fwd.hz(now) : dir < 0 ? s.rev.hz(now) : 0;
  const keys = Object.keys(played), passed = playedBoth(keys);
  const count = (way: number) => new Set(keys.filter(k => k.startsWith(`${way}:`))).size;
  const values = Object.fromEntries(WIRE_NAMES.map(n => [n, glow(now - s.last[n], n === "START" ? 2 : 6)]));
  const state = !ring.t ? "press play" : dir === 0 ? `holding on ${STAGES[s.holder] ?? "nothing"}`
    : st.dir !== dir || st.dial !== dial ? "command changed"
    : st.tail.length < 2 ? "the step in progress finishes first" : st.ok ? `in order: ${st.tail.slice(-8)}` : `out of order: ${st.tail.slice(-8)}`;

  return {
    passed,
    group: { id: "bio-sequence-ring", label: "Sequence ring", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { sim.current = make(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? "Passed: the ring played in order at two speeds forwards and two speeds backwards."
        : `${count(1)} of 2 speeds played forwards, ${count(-1)} of 2 backwards. Press play, pick a direction and a speed, and wait for ${NEED} steps in a row in order. Then change the speed dial or the direction.${!DIAL[dial].in_order ? ` The dial is at ${Math.round(d.controller_hz)} Hz, where the ring breaks: turn it down.` : ""}`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A spiking sequence ring</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => { sim.current = make(); setFrame(f => f + 1); }}>Reset</Button>
        </div>
        <div className="bio-row">{[1, 0, -1].map(way => <Button key={way} primary={way === dir} onClick={() => setDir(way)}>{way > 0 ? "Forward" : way < 0 ? "Reverse" : "Hold"}</Button>)}</div>
        <span className="lab-guess">burst on <b>{STAGES[s.holder] ?? "–"}</b> · controller <b>{hz(liveHz)}</b></span>
        <span className="lab-readout">{state}</span>
        <span className="lab-dim">This stretch on this page: {ms(st.msPerStep)} per step.{dir > 0 && ` The episode measured ${d.in_order ? `${Math.round(d.ms_per_step!)} ms per step` : `a broken ring (two stages at once ${Math.round(100 * d.two_at_once)}% of the time)`} at this dial setting, forwards from rest.`}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: forwards and backwards, each at two speeds, in the right order."
            : `Play the sequence in the right order at two speeds forwards and at two speeds backwards. A run counts after ${NEED} steps in a row in order.`}</span>
          {keys.length > 0 && <table className="bio-table"><thead><tr><th>Direction</th><th>Controller</th><th>Per step</th></tr></thead><tbody>
            {keys.map(k => <tr key={k}><td>{DIR_LABEL[k.split(":")[0]]}</td><td>{hz(played[k].hz)}</td><td>{ms(played[k].ms)}</td></tr>)}
          </tbody></table>}
          <span className="lab-dim">Speeds played: {count(1)} of 2 forwards, {count(-1)} of 2 backwards. These times are measured on this page while it runs.</span>
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} labels={LABELS} columns={COLUMNS} wires={WIRES} height={40}
        focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        onPick={n => { if (n === "FWD") setDir(1); if (n === "REV") setDir(-1); }}
        rows={[
          { label: "FWD: spikes", trace: s.ticks[0], kind: "ticks", tone: "dim" }, { label: "REV: spikes", trace: s.ticks[1], kind: "ticks", tone: "dim" },
          ...STAGES.map((n, i) => ({ label: `stage ${n}: spikes`, trace: s.ticks[2 + i], kind: "ticks" as const })),
          { label: "fullest slow synapse into a stage (it fills, then the next stage switches on)", trace: s.slow, lo: 0, hi: 0.5, zero: 0, tone: "dim" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Command"><span>{DIR_LABEL[dir]}{dir ? `, dial ${dial + 1} of ${DIAL.length}` : ""}</span></FieldRow>
      <FieldRow label="Controller frequency (last 200 ms)"><span>{hz(liveHz)}</span></FieldRow>
      <FieldRow label="Burst is on"><span>{STAGES[s.holder] ?? "no stage yet"}</span></FieldRow>
      <FieldRow label="Visits this stretch"><span>{st.v.order.slice(-12) || "none"}</span></FieldRow>
      <FieldRow label="Per step, this stretch"><span>{ms(st.msPerStep)}</span></FieldRow>
      <FieldRow label="Two stages at once"><span>{Math.round(100 * st.v.twoAtOnce)}% of the time</span></FieldRow>
      <FieldRow label="Neuron time"><span>{now.toFixed(0)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: `stage holding the burst (${STAGES.join(" ")} from the bottom)`, values: s.history.get("stage"), lo: -0.5, hi: 3.5 },
        { label: "controller (Hz)", values: s.history.get("hz"), lo: 0, hi: 340 },
      ]} />
      <p className="lab-note">14 neurons, every weight −1 or +1. This page's ring is tested against the real one: every spike on the same step through the episode's whole command plan, and the same result at each of the {DIAL.length} dial settings.</p>
    </>,
    properties: <>
      <FieldRow label={`Speed dial: controller at about ${Math.round(d.controller_hz)} Hz`}><Slider ariaLabel="Speed dial" value={dial} onChange={v => setDial(Math.round(v))} min={0} max={DIAL.length - 1} step={1} /></FieldRow>
      <FieldRow label={`Speed of this page: ${(perFrame * DT).toFixed(1)} ms of neuron time per frame`}><Slider ariaLabel="Speed of this page" value={perFrame} onChange={v => setPerFrame(Math.round(v))} min={2} max={60} step={1} /></FieldRow>
      <p className="lab-note">The dial has the episode's {DIAL.length} settings. Each sets the current into the controller neuron (now {d.current}); the frequency shown is the one the episode measured for it. Forward drives FWD, reverse drives REV, hold drives neither.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Solid wires are +1, dashed wires are −1. A gate is named by the hand-over it makes: A→B fires when A and FWD both fire. Click FWD or REV to pick a direction.</p>,
    code: `# A spiking sequence ring (labs/bio-perceptron/ep05_sequence_ring/sequence_ring.py)
# stage  +1 from itself (fast arm), -1 from the three other stages, +1 from the gate behind it (slow arm)
# gate   +1 from its stage (fast arm), +1 from FWD or REV (slow arm): fires only when both fire
def run(ext):                              # ext: START, FWD and REV spikes at every step; no clock
    for t in range(T):
        x = cat([ext[t], z])               # every wire: the controller's spikes, and the ring's from the step before
        sf, sl = sf * fade_fast, sl * fade_slow
        sf = sf + K_FAST * (1 - sf) * x    # fast arm: one spike nearly fills it
        sl = sl + K_SLOW * (1 - sl) * x    # slow arm: fills a little per spike, so its level follows the frequency
        I = U * (fast @ sf) + U_INH * (inh @ sf) + slow_scale * (slow @ sl) + bias
        V2, n = CELL.step(V, n, I, DT, "exp2")
        z = (V2 >= SPIKE_MV) & (V < SPIKE_MV)
        V = V2`,
  };
}
