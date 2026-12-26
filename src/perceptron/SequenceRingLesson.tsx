import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Board, type BoardData } from "../kit/board";
import { BoardView, wiresOf, type Column } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./sequencering.json";
import { Pulser, StepWatcher } from "./sequenceRingSim";

const BOARD = data.board as BoardData, STAGES = data.stages, N = STAGES.length;
const at = (name: string) => BOARD.names.indexOf(name);
const STAGE = STAGES.map(at), FWD_TIMER = STAGES.map(s => at(`${s}>`)), REV_TIMER = STAGES.map(s => at(`<${s}`));
const COLUMNS: Column[] = [
  { title: "Commands", nodes: BOARD.inputs }, { title: "Forward timers", nodes: STAGES.map(s => `${s}>`) },
  { title: "Stages", nodes: STAGES }, { title: "Reverse timers", nodes: STAGES.map(s => `<${s}`) },
];
const LABELS: Record<string, string> = { START: "start", FWD: "forwards", REV: "backwards" };
STAGES.forEach((s, i) => { LABELS[`${s}>`] = `${s} → ${STAGES[(i + 1) % N]}`; LABELS[`<${s}`] = `${s} → ${STAGES[(i + N - 1) % N]}`; });
const WIRES = wiresOf(BOARD);
const IN_A_ROW = 2 * N, EACH_WAY = 5; // the challenge: two laps in order, at five speeds each way
const share = (v: number) => `${Math.round(v * 100)}%`;
const OK = data.dial.filter(r => r.in_order), BROKEN = data.dial.filter(r => !r.in_order);
const command = (label: string) => data.commands.find(c => c.label === label)!;

const SLIDES: Slide<string[]>[] = [
  { title: "A sequence on command", body: [
    "Four stages, A B C D. Exactly one is on at a time. Call that one the bump.",
    "Can a ring of neurons pass the bump round in order, then backwards, faster or slower, when another network tells it to?" ] },
  { title: "Each stage is a latch", focus: ["Stages"], body: [
    "Every stage neuron is wired +1 to itself, like the memory loop of the last lesson. Once it is on, it stays on.",
    `So with no command the ring keeps its place. Measured in Python on the real neuron: with no pulses the order seen was “${command("hold").order}” and nothing else.` ] },
  { title: "A timer hands the bump on", focus: ["Forward timers"], body: [
    "Each stage has a forward timer: a neuron with a slow leak, wired +1 to its stage and +1 to the forwards line.",
    "Its charge climbs while its stage is on and the forwards line is pulsing. When the charge crosses the threshold, the timer switches the next stage on (+1) and its own stage off (−1, dashed)." ] },
  { title: "The pulse rate is the speed", focus: ["Commands", "Reverse timers"], body: [
    "The more often the command line pulses, the faster the timer's charge climbs, so the shorter each step. A second set of timers listens to the backwards line and hands the bump the other way.",
    `Measured in Python: ${data.commands.filter(c => c.ms_per_step).map(c => `${c.label} (pulses on ${share(c.pulse_rate)} of ticks) ${Math.round(c.ms_per_step!)} ms per step`).join("; ")}.`,
    `The dial runs from ${Math.round(OK[0].ms_per_step)} ms per step at ${share(OK[0].pulse_rate)} down to ${Math.round(OK[OK.length - 1].ms_per_step)} ms at ${share(OK[OK.length - 1].pulse_rate)}.${BROKEN.map(r => ` At ${share(r.pulse_rate)} it breaks: two stages are on ${share(r.two_on)} of the time.`).join("")}` ] },
  { title: "Does it survive noise?", body: [
    `Measured in Python, how many of the ${data.dial_speeds} dial speeds still step in order: ${Object.entries(data.noise).map(([n, k]) => `noise ${+n}: ${k}`).join(", ")}.`,
    "Now try it: press Start, turn the speed dial, and switch the direction." ] },
];

/** Perceptron, episode 3 - a sequence with a speed dial: four latches in a ring, handed on by slow-leak timers. */
export function useSequenceRingLesson(): LessonView {
  const sim = useRef({ board: new Board(BOARD), history: new History(400), fwd: new Pulser(), rev: new Pulser(), watch: new StepWatcher(N),
    t: 0, x: [0, 0, 0], row: 0, gaps: [] as number[], stepAt: 0 });
  const [rate, setRate] = useState(0.6);   // share of ticks on which the command line pulses
  const [back, setBack] = useState(false);
  const [noise, setNoise] = useState(0);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [done, setDone] = useState<string[]>([]); // "f0.6" / "b0.35": direction + speed that ran two laps in order
  const live = useRef({ rate, back, noise });
  live.current = { rate, back, noise };
  const s = sim.current;

  const fresh = () => { s.row = 0; s.gaps = []; };
  const step = () => {
    const { rate, back, noise } = live.current;
    s.x = [s.t < data.start_ticks ? 1 : 0, s.fwd.next(back ? 0 : rate), s.rev.next(back ? rate : 0)];
    const z = s.board.tick(s.x, noise), on = STAGE.map(i => z[i] > 0), timers = back ? REV_TIMER : FWD_TIMER;
    s.history.push({ pulses: s.x[1] - s.x[2], timer: Math.max(...timers.map(i => s.board.v[i])), ...Object.fromEntries(STAGES.map((n, i) => [n, z[STAGE[i]]])) });
    s.t++;
    const before = s.watch.last, now = s.watch.push(on);
    if (now < 0) return;
    if (before >= 0 && rate > 0 && now === (before + (back ? N - 1 : 1)) % N) {
      s.gaps.push(s.t - s.stepAt);
      if (++s.row === IN_A_ROW) { const key = `${back ? "b" : "f"}${rate}`; setDone(d => d.includes(key) ? d : [...d, key]); }
    } else fresh();
    s.stepAt = s.t;
  };
  useTicker(playing, 100, step, () => setFrame(f => f + 1));
  const reset = () => { s.board.reset(); s.history.clear(); s.fwd = new Pulser(); s.rev = new Pulser(); s.watch = new StepWatcher(N); s.t = 0; s.x = [0, 0, 0]; fresh(); };
  const turn = (v: number) => { setRate(Math.round(v * 20) / 20); fresh(); };
  const flip = () => { setBack(b => !b); fresh(); };

  const on = STAGE.map(i => s.board.z[i] > 0);
  const values: Record<string, number> = { START: s.x[0], FWD: s.x[1], REV: s.x[2] };
  BOARD.names.forEach((n, i) => { values[n] = s.board.z[i]; });
  const fDone = done.filter(k => k[0] === "f").length, bDone = done.filter(k => k[0] === "b").length;
  const score = Math.min(EACH_WAY, fDone) + Math.min(EACH_WAY, bDone), passed = score === 2 * EACH_WAY;
  const pace = s.gaps.length > 1 ? `${Math.round(s.gaps.slice(1).reduce((a, v) => a + v, 0) / (s.gaps.length - 1))} ms` : "wait for two steps";
  const python = data.dial.find(r => Math.abs(r.pulse_rate - rate) < 1e-9);
  const task = `Run the ring for ${IN_A_ROW} steps in a row in the right order, at ${EACH_WAY} different speeds forwards and ${EACH_WAY} backwards. A wrong or skipped step starts the count again.`;

  return {
    passed,
    group: { id: "sequencering", label: "Sequence ring", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from A", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); step(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? `Passed: ${EACH_WAY} speeds forwards and ${EACH_WAY} backwards, every step in order.`
        : `${fDone} of ${EACH_WAY} speeds forwards and ${bDone} of ${EACH_WAY} backwards done. ${task}`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A sequence with a speed dial</h2>}
        <div className="lab-switches">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Start"}</Button>
          <Checkbox label="Backwards" checked={back} onChange={flip} />
        </div>
        <span className="lab-guess">{STAGES.map((n, i) => <b key={n} className={on[i] ? "lab-pos" : "lab-dim"}> {n} </b>)}</span>
        <span className="lab-readout">{back ? "backwards" : "forwards"} · pulses on {share(rate)} of ticks · {s.row} steps in order</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: the ring kept its order at five speeds each way." : task}</span>
          <meter min={0} max={2 * EACH_WAY} value={score} aria-label="Runs done" />
          <span>forwards {Math.min(EACH_WAY, fDone)} of {EACH_WAY} · backwards {Math.min(EACH_WAY, bDone)} of {EACH_WAY}</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={COLUMNS} wires={WIRES} values={values} labels={LABELS} frame={frame}
        focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        onPick={n => { if (n === "FWD" && back || n === "REV" && !back) flip(); else if (n === "START") reset(); }} /></div>
    </>,
    inspector: <>
      <FieldRow label="Bump at"><span>{STAGES.filter((_, i) => on[i]).join(" + ") || "nowhere"}</span></FieldRow>
      <FieldRow label="Command"><span>{rate ? `${back ? "backwards" : "forwards"}, ${share(rate)} of ticks` : "hold"}</span></FieldRow>
      <FieldRow label="Steps in order, in a row"><span>{s.row}</span></FieldRow>
      <FieldRow label="Time per step here"><span>{pace}</span></FieldRow>
      <FieldRow label="Python, forwards, this speed"><span>{python ? python.in_order ? `${Math.round(python.ms_per_step)} ms per step` : "breaks" : "not measured"}</span></FieldRow>
      <FieldRow label="Time since the start"><span>{s.t} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "pulses: forwards (+) / backwards (−)", values: s.history.get("pulses"), lo: -1, hi: 1 },
        { label: "fullest timer's charge", values: s.history.get("timer"), lo: -1, hi: 1.5 },
        ...STAGES.map(n => ({ label: n, values: s.history.get(n), lo: -1, hi: 1 })),
      ]} />
      <p className="lab-note">12 neurons, every weight −1, 0 or +1. This page's copy of the neurons is tested against a recording of the real ones running forwards, holding, running backwards and running slowly.</p>
    </>,
    properties: <>
      <FieldRow label={`Speed dial: pulses on ${share(rate)} of ticks`}><Slider ariaLabel="Speed dial" value={rate} onChange={turn} min={0} max={0.8} step={0.05} /></FieldRow>
      <FieldRow label={`Noise on every neuron: ${noise.toFixed(2)}`}><Slider ariaLabel="Noise" value={noise} onChange={setNoise} min={0} max={0.9} step={0.01} /></FieldRow>
      <p className="lab-note">At 0% the ring holds its place. Noise is a random push on every neuron every tick, as a fraction of a threshold. One tick is 1 ms; the page runs 100 ticks a second, so a second on screen is a tenth of a second for the neurons.</p>
    </>,
    appearance: <p className="lab-note">Solid wires are +1, dashed wires are −1. Blue is +1, red is −1. Click “forwards” or “backwards” to change direction, or “start” to begin again from A.</p>,
    code: `# A sequence steered by another network: 12 standard universal-perceptron neurons
# (labs/perceptron/ep03_sequence_ring/sequence_ring.py)
for i, s in enumerate("ABCD"):
    nxt, prv = "ABCD"[(i + 1) % 4], "ABCD"[(i - 1) % 4]
    n[s]      = dict(w={s: 1, f"{prv}>": 1, f"<{nxt}": 1, f"{s}>": -1, f"<{s}": -1}, bias=0.55, tau=8.0)   # the latch
    n[f"{s}>"] = dict(w={s: 1, "FWD": 1}, bias=-0.75, tau=30.0)     # forward timer: a slow leak
    n[f"<{s}"] = dict(w={s: 1, "REV": 1}, bias=-0.75, tau=30.0)     # reverse timer
ring = Board(["START", "FWD", "REV"], n, s_rec=1.35)
for t in range(T):                                   # one tick = 1 ms
    acc += rate                                      # the speed dial: a pulse each time the rate adds up to 1
    pulse = acc >= 1; acc -= pulse
    z = ring.tick({"START": t < 20, "FWD": pulse}, noise)`,
  };
}
