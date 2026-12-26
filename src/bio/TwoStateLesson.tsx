import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { DT, TAU_N, TEST, TOGGLE, TwoState, cellOf, edges, memory, type Kind, type Memory } from "./twoState";
import data from "./twoState.json";

const A = data.A, B = data.B, C = data.C;
const HOLDS = { min: A.hold[0], max: A.hold[A.hold.length - 1], step: A.hold[1] - A.hold[0] };
/** The potassium time constants the knob offers (ms): the episode's, and slower ones up to the default neuron's 1 ms. */
const TAUS = [0.1, 0.125, TAU_N, 0.2, 0.3, 0.5, 0.75, 1];
const SETTLE_MS = 30;            // how long after a pulse the page waits before it says what the pulse did
const SIZE = 8000;               // steps the strips show: 40 ms
const MARK: Record<Kind, string> = { memory: "both states hold", "always silent": "always silent", "always firing": "always firing" };

const SLIDES: Slide[] = [
  { title: "Can one neuron hold a bit?", body: [
    "A plain neuron has no memory: its output depends only on its input right now. Earlier, remembering took a neuron wired to itself.",
    "A spiking membrane has something a plain neuron does not: a past. Can a single one, with no wire to itself, stay on after a pulse is gone?" ] },
  { title: "Fast potassium, two resting states", focus: "Neuron", body: [
    `Potassium channels pull the voltage back down after a spike. Here they are made fast: their time constant is ${TAU_N} ms.`,
    "Then, for a band of holding currents, the membrane can do two things and stay there: sit silent, or fire without stopping. Which one depends on its past, not on its input." ] },
  { title: "A pulse flips it, and it stays", focus: "Pulses", body: [
    `Measured on the real membrane, with the input held at ${B.hold}: ${B.spikes_before} spikes in ${TEST.set_ms} ms. After one ${TEST.pulse_ms} ms pulse of +${TEST.amp}: ${B.spikes_after_set_500ms} spikes in ${TEST.reset_ms - TEST.set_ms} ms (${Math.round(B.hz_after_set)} Hz), with no further input.`,
    `After one ${TEST.pulse_ms} ms pulse of −${TEST.amp}: ${B.spikes_after_reset} spikes. One neuron held a bit.` ] },
  { title: "The same pulse can switch it off", focus: "Pulses", body: [
    `A short + pulse of ${TOGGLE.amp} (${TOGGLE.pulse_ms} ms) ${C.starts_from_rest ? "starts" : "does not start"} the resting neuron.`,
    `The same pulse stopped the firing neuron at ${Math.round(100 * C.share)}% of the ${C.stops.length} arrival times tried, ${TOGGLE.apart_ms} ms apart. What a pulse does depends on the moment in the firing cycle it lands.` ] },
  { title: "The band has edges", focus: "Neuron", body: [
    "Hold the input too low and the neuron is always silent: after a set pulse it stops again. Hold it too high and it fires before any pulse arrives.",
    `The episode also found that the lower edge moves when the simulation takes bigger steps, so this page runs at the episode's step of ${DT} ms.` ] },
  { title: "Now try it", body: [
    "Press play. Send a set pulse and a reset pulse, and try the toggle pulse a few times.",
    "In the challenge, flip the neuron on and off, then find both edges of the band with the memory test." ] },
];

const rests = new Map<number, [number, number] | null>([[TAU_N, data.start as [number, number]]]);
/** Where a neuron with this potassium time constant rests at the episode's lowest holding current (null if nowhere). */
function restOf(tau: number) {
  if (!rests.has(tau)) { try { rests.set(tau, cellOf(tau).rest(data.start_at)); } catch { rests.set(tau, null); } }
  return rests.get(tau)!;
}
const make = (tau: number) => ({
  cell: new TwoState(tau, restOf(tau) ?? (data.start as [number, number])), rate: new Rate(), history: new History(),
  I: new Trace(SIZE), V: new Trace(SIZE), n: new Trace(SIZE), up: new Trace(SIZE), lastUp: -1e9,
  pending: undefined as { kind: "set" | "reset" | "toggle"; at: number; was: boolean } | undefined,
});
type Tests = Record<string, Record<string, Memory>>;         // potassium time constant -> holding current -> the test's result

/** Bio-Perceptron, episode 7 - a neuron with two resting states: one membrane, no wire to itself, holds a bit. */
export function useTwoStateLesson(): LessonView {
  const sim = useRef<ReturnType<typeof make>>(undefined);
  const [hold, setHold] = useState(B.hold);
  const [tauAt, setTauAt] = useState(TAUS.indexOf(TAU_N));
  const [perFrame, setPerFrame] = useState(40);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [said, setSaid] = useState("");
  const [flips, setFlips] = useState({ set: false, reset: false });
  const [tests, setTests] = useState<Tests>({});
  const tau = TAUS[tauAt];
  const live = useRef({ hold, perFrame, tau });
  live.current = { hold, perFrame, tau };
  const s = (sim.current ??= make(tau));
  const firing = (now: number) => s.rate.count(now - 5, now) > 0;

  const tick = () => {
    const { hold, perFrame, tau } = live.current, cell = s.cell;
    for (let k = 0; k < perFrame; k++) {
      const up = cell.step(hold);
      s.I.push(cell.I); s.V.push(cell.V); s.n.push(cell.n); s.up.push(up ? 1 : 0);
      if (up) { s.rate.mark(cell.ms); s.lastUp = cell.ms; }
    }
    const now = cell.ms, on = firing(now), p = s.pending;
    s.history.push({ hz: on ? s.rate.gapHz() : 0, hold });
    if (p && now - p.at >= SETTLE_MS) {                    // the pulse is long over: what did it do?
      s.pending = undefined;
      const word = p.kind === "set" ? "set pulse" : p.kind === "reset" ? "reset pulse" : "toggle pulse";
      setSaid(p.was === on ? `The ${word} changed nothing: the neuron is ${on ? "still firing" : "silent again"}.` : `The ${word} switched it ${on ? "on" : "off"}, and it stays ${on ? "on" : "off"}.`);
      if (tau === TAU_N && p.was !== on && p.kind !== "toggle") setFlips(f => ({ ...f, [p.kind]: true }));
    }
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const pulse = (kind: "set" | "reset" | "toggle") => {
    const now = s.cell.ms;
    if (kind === "toggle") s.cell.pulse(TOGGLE.amp, TOGGLE.pulse_ms); else s.cell.pulse(kind === "set" ? TEST.amp : -TEST.amp, TEST.pulse_ms);
    s.pending = { kind, at: now, was: firing(now) };
    setSaid(""); setPlaying(true);
  };
  const reset = (t = tau) => { sim.current = make(t); setSaid(""); setFrame(f => f + 1); };
  const changeTau = (i: number) => { setTauAt(i); s.cell.setTau(TAUS[i]); s.pending = undefined; setFrame(f => f + 1); };
  const runTest = () => {
    const start = restOf(tau);
    if (!start) { setSaid(`With a potassium time constant of ${tau} ms this neuron has no resting state at ${data.start_at}, so the test cannot start.`); return; }
    const m = memory(hold, cellOf(tau), start);
    setTests(t => ({ ...t, [tau]: { ...t[tau], [hold]: m } }));
  };

  const cell = s.cell, now = cell.ms, on = firing(now);
  const mine = tests[tau] ?? {}, rows = Object.keys(mine).map(Number).sort((a, b) => a - b);
  const found = edges(Object.fromEntries(Object.entries(tests[TAU_N] ?? {}).map(([h, m]) => [h, m.kind])), HOLDS.step);
  const flipped = flips.set && flips.reset, passed = flipped && !!found.low && !!found.high;
  const sameAsEpisode = passed && found.low![1] === A.band[0] && found.high![0] === A.band[1];

  return {
    passed,
    group: { id: "two-state", label: "Two-state neuron", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Put the neuron back at rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") return passed ? `Passed: you flipped the neuron on and off, and both states hold from ${found.low![1]} to ${found.high![0]}.`
        : tau !== TAU_N ? `The challenge is at the episode's potassium time constant. Set it back to ${TAU_N} ms (Properties).`
        : !flipped ? `Hold the input near ${B.hold} and press play. ${!flips.set ? "Send a set pulse: the neuron should start firing and keep firing." : "Now send a reset pulse: it should stop and stay silent."}`
        : !found.low ? `Find the lower edge: run the memory test at two holding currents ${HOLDS.step} apart, where the lower one is always silent and the higher one remembers. Try lower currents.`
        : `Find the upper edge: run the memory test at two holding currents ${HOLDS.step} apart, where the lower one remembers and the higher one always fires. Try higher currents.`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A neuron with two resting states</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => reset()}>Reset</Button>
        </div>
        <div className="bio-row">
          <Button primary onClick={() => pulse("set")}>Set: + pulse</Button>
          <Button onClick={() => pulse("reset")}>Reset: − pulse</Button>
          <Button onClick={() => pulse("toggle")}>Toggle: short + pulse</Button>
        </div>
        <span className="lab-guess">held at <b>{hold.toFixed(2)}</b> · <b className={on ? "lab-pos" : undefined}>{on ? `firing, ${hz(s.rate.gapHz())}` : "silent"}</b></span>
        <span className="lab-dim">{said || (cell.pulsing ? `pulse of ${cell.pulsing > 0 ? "+" : "−"}${Math.abs(cell.pulsing)} going in` : "Set and reset are 2 ms pulses of ±" + TEST.amp + ". Toggle is " + TOGGLE.pulse_ms + " ms of +" + TOGGLE.amp + ".")}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: both states hold from ${found.low![1]} to ${found.high![0]}.${sameAsEpisode ? " The episode measured the same band on the real membrane." : ""}`
            : `1. Flip the neuron on with a set pulse and off with a reset pulse. 2. Find where the two states stop being stable: for each edge of the band, test two holding currents ${HOLDS.step} apart that give different answers.`}</span>
          <span className="lab-dim">Flipped on: {flips.set ? "yes" : "not yet"} · flipped off: {flips.reset ? "yes" : "not yet"} · lower edge: {found.low ? `between ${found.low[0]} and ${found.low[1]}` : "not found"} · upper edge: {found.high ? `between ${found.high[0]} and ${found.high[1]}` : "not found"}</span>
          <div className="bio-row"><Button primary onClick={runTest}>Run the memory test at {hold.toFixed(2)}</Button></div>
          {rows.length > 0 && <table className="bio-table"><thead><tr><th>Held at</th><th>Before</th><th>After +</th><th>After −</th><th>Result</th></tr></thead><tbody>
            {rows.map(h => <tr key={h}><td>{h.toFixed(2)}</td><td>{mine[h].before}</td><td>{mine[h].on}</td><td>{mine[h].off}</td><td>{MARK[mine[h].kind]}</td></tr>)}
          </tbody></table>}
          <span className="lab-dim">The test is the episode's: from rest, a + pulse at {TEST.set_ms} ms, a − pulse at {TEST.reset_ms} ms, {TEST.total_ms} ms in all. The columns count spikes before the + pulse, between the pulses, and after the − pulse.{tau !== TAU_N && ` These rows are for a time constant of ${tau} ms; the challenge counts ${TAU_N} ms.`}</span>
        </div>}
        {notice}
      </section>
      <Stage frame={frame} labels={{ set: "set +", reset: "reset −", cell: on ? "firing" : "silent" }} focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        values={{ set: cell.pulsing > 0 ? 1 : 0, reset: cell.pulsing < 0 ? 1 : 0, cell: Math.exp(-(now - s.lastUp) / 1.5) }}
        columns={[{ title: "Pulses", nodes: ["set", "reset"] }, { title: "Neuron", nodes: ["cell"] }]}
        wires={[{ from: "set", to: "cell", weight: 1 }, { from: "reset", to: "cell", weight: -1 }]}
        onPick={n => { if (n === "set" || n === "reset") pulse(n); }}
        rows={[
          { label: "input current (holding current + pulses)", trace: s.I, lo: -25, hi: 50, zero: 0, tone: "dim" },
          { label: "membrane voltage (line = −20 mV, a spike)", trace: s.V, zero: -20 },
          { label: "share of potassium channels open", trace: s.n, lo: 0, hi: 1, zero: 0, tone: "neg" },
          { label: "spikes", trace: s.up, kind: "ticks" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Holding current"><span>{hold.toFixed(2)}</span></FieldRow>
      <FieldRow label="Input right now"><span>{cell.I.toFixed(2)}</span></FieldRow>
      <FieldRow label="State"><span>{on ? "firing" : "silent"}</span></FieldRow>
      <FieldRow label="Frequency, from the last gap"><span>{on ? hz(s.rate.gapHz()) : "0 Hz"}</span></FieldRow>
      <FieldRow label="Membrane voltage"><span>{cell.V.toFixed(1)} mV</span></FieldRow>
      <FieldRow label="Potassium channels open"><span>{Math.round(100 * cell.n)}%</span></FieldRow>
      <FieldRow label="Neuron time"><span>{now.toFixed(1)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "firing frequency (Hz)", values: s.history.get("hz"), lo: 0, hi: 1200 },
        { label: "holding current", values: s.history.get("hold"), lo: HOLDS.min, hi: HOLDS.max },
      ]} />
      <p className="lab-note">One neuron, no wires. This page's membrane is tested against recordings of the real one, spike for spike, and its memory test gives the episode's answer at every one of the episode's {A.hold.length} holding currents.</p>
    </>,
    properties: <>
      <FieldRow label={`Holding current: ${hold.toFixed(2)}`}><Slider ariaLabel="Holding current" value={hold} onChange={setHold} min={HOLDS.min} max={HOLDS.max} step={HOLDS.step} /></FieldRow>
      <FieldRow label={`Potassium time constant: ${tau} ms${tau === TAU_N ? " (the episode's)" : ""}`}><Slider ariaLabel="Potassium time constant" value={tauAt} onChange={v => changeTau(Math.round(v))} min={0} max={TAUS.length - 1} step={1} /></FieldRow>
      <FieldRow label={`Speed of this page: ${(perFrame * DT).toFixed(2)} ms of neuron time per frame`}><Slider ariaLabel="Speed of this page" value={perFrame} onChange={v => setPerFrame(Math.round(v))} min={10} max={400} step={10} /></FieldRow>
      <p className="lab-note">The episode measured only {TAU_N} ms. The other time constants are yours to try; 1 ms is the earlier episodes' neuron. Nothing was measured for them in Python. The membrane runs in steps of {DT} ms.</p>
    </>,
    appearance: <p className="lab-note">The neuron lights while it fires. A pulse node lights while its pulse is going in. Click “set” or “reset” to send a pulse.</p>,
    code: `# A neuron with two resting states (labs/bio-perceptron/ep07_two_state_neuron/two_state.py)
DT = 0.005                                 # ms per step: the band's lower edge moves with bigger steps
CELL = BioNeuron(tau_n=0.152)              # fast potassium: resting and firing are both stable

def memory(hold, amp=20.0):                # rest, a + pulse, a - pulse, at each holding current
    I = hold.expand(int(1200 / DT), -1).clone()
    I[int(200 / DT):int(202 / DT)] += amp  # set: 2 ms
    I[int(700 / DT):int(702 / DT)] -= amp  # reset: 2 ms
    up = CELL.run(I, DT, "exp2", *CELL.rest(float(hold.min())))[1]
    return spikes(up, 0, 200), spikes(up, 200, 700), spikes(up, 710, 1200)

before, on, off = memory(hold)
remembers = (before == 0) & (on > 50) & (off == 0)     # silent, then firing, then silent again`,
  };
}
