import { useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { CELLS, DT, HOLD, MONITORS, PULSE_STEPS, STATES, WATCHED, Watch, pulseCell, pulseCurrent, separated, type Reading, type State } from "./resonanceMonitors";
import data from "./resonanceMonitors.json";

type Mode = "pulses" | "monitors";
const [RES, PLAIN] = CELLS, M = data.measured;
const CELL_LABEL = { [RES]: "resonator", [PLAIN]: "episode 1 neuron" } as Record<string, string>;
const WATCHED_NAMES = Array.from({ length: WATCHED }, (_, k) => `w${k}`);
const band = (name: typeof CELLS[number]) => { const g = data.gaps.filter((_, i) => data.cells[name].fires[i]); return [Math.min(...g), Math.max(...g)]; };
const marks = (name: typeof CELLS[number]) => data.cells[name].fires.map(f => f ? "#" : "·").join("");
const DETUNE = STATES.find(s => s.detune)!.detune, LATE = Math.max(...STATES.map(s => s.late));
const row = (i: number) => `${STATES[i].name}: each watched neuron ${M.population_hz[i].toFixed(0)} Hz, amount ${M.amount[i]}, together ${M.together[i]}, rhythm ${M.rhythm[i]}`;

const SLIDES: (Slide & { mode: Mode })[] = [
  { mode: "pulses", title: "What a plain neuron cannot see", body: [
    "A plain neuron adds up how much input it gets. It has no idea when the input arrived.",
    "A spiking neuron also feels the timing. This lesson shows two things that only timing can tell." ] },
  { mode: "pulses", title: "A membrane that rings", focus: "Neurons", body: [
    "With two knobs changed, the membrane becomes a resonator: after a small push its voltage swings up and down a few times before it settles.",
    "A second push that lands on an upswing adds to it. A push that lands on a downswing is cancelled. So the gap between pushes matters." ] },
  { mode: "pulses", title: "Only one gap makes it fire", focus: "Neurons", body: [
    `Measured on the real membrane: three pulses of the same size, ${data.pulses.width} ms each, only the gap changed. The resonator fired only for gaps of ${band(RES).map(v => v.toFixed(2)).join(" to ")} ms.`,
    `The episode 1 neuron fired only for gaps up to ${band(PLAIN)[1].toFixed(2)} ms: it just needs the pulses close together. A plain neuron gets the same sum at every gap.` ] },
  { mode: "monitors", title: "Three neurons that watch eight", focus: "Monitors", body: [
    "Eight neurons are watched. Three single neurons listen to all eight with weight +1, and each reports one thing.",
    `“Amount” has a slow synapse (${data.monitors.amount.tau_s} ms), so spikes pile up whenever they come. “Together” has a short one (${data.monitors.together.tau_s} ms): spikes only add up if they arrive at the same moment. “Rhythm” is a resonator.` ] },
  { mode: "monitors", title: "Same rates, different timing", focus: "Monitors", body: [
    `Measured on the real neurons, mean Hz over ${data.seg_ms} ms. ${row(2)}.`,
    `${row(3)}. The firing rates are the same, so a plain neuron reading rates cannot tell these two apart. “Together” can.` ] },
  { mode: "monitors", title: "Now try it", body: [
    `${row(4)}. Only the faster beat is inside the rhythm neuron's band.`,
    "Press play. In “Pulse gap”, move the gap. In “Monitors”, change how many neurons fire and the offset between neighbours." ] },
];

const make = () => ({
  // Part A: one run of three pulses, repeated
  cells: CELLS.map(pulseCell), pt: 0, fired: [false, false], lastPulse: -1e9, lastCell: [-1e9, -1e9],
  pulse: new Trace(PULSE_STEPS), pv: CELLS.map(() => new Trace(PULSE_STEPS)), pup: CELLS.map(() => new Trace(PULSE_STEPS)),
  // Part B: the watched group and its monitors
  watch: new Watch(STATES[2]), wup: WATCHED_NAMES.map(() => new Trace()), mv: MONITORS.map(() => new Trace()),
  lastW: WATCHED_NAMES.map(() => -1e9), lastM: MONITORS.map(() => -1e9), measured: false, history: new History(),
});
type Taken = Reading & { label: string };

/** Bio-Perceptron, episode 4 - resonance and monitors: what only the timing of spikes can tell. */
export function useResonanceMonitorsLesson(): LessonView {
  const [s] = useState(make);
  const [mode, setMode] = useState<Mode>("pulses");
  const [gap, setGap] = useState(2);
  const [state, setState] = useState<State>(STATES[2]);
  const [lastRun, setLastRun] = useState<{ gap: number; fired: boolean[] }>();
  const [taken, setTaken] = useState<Taken[]>([]);
  const [pair, setPair] = useState<[Taken, Taken]>();
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const live = useRef({ mode, gap, state, taken });
  live.current = { mode, gap, state, taken };
  const label = (st: State) => !st.count ? "quiet" : `${st.count} fire, ${st.late ? `${st.late} ms apart` : "in step"}, current ${st.current}`;

  const restartPulses = () => { s.cells.forEach(c => c.reset()); s.pt = 0; s.fired = [false, false]; [s.pulse, ...s.pv, ...s.pup].forEach(t => t.clear()); };
  const tick = () => {
    const { mode, gap, state } = live.current;
    if (mode === "pulses") for (let k = 0; k < 5; k++) {                 // a quarter of a millisecond per frame
      if (s.pt >= PULSE_STEPS) { setLastRun({ gap, fired: s.fired }); restartPulses(); }
      const now = s.pt * DT;
      CELLS.forEach((name, i) => {
        const c = data.cells[name], I = pulseCurrent(gap, c.pulse, c.rest_at, s.pt), up = s.cells[i].step(I);
        if (!i) { s.pulse.push(I - c.rest_at); if (I > c.rest_at) s.lastPulse = now; }
        s.pv[i].push(s.cells[i].V[0]); s.pup[i].push(up);
        if (up) { s.fired[i] = true; s.lastCell[i] = now; }
      });
      s.pt++;
    }
    else {
      const w = s.watch;
      for (let k = 0; k < 20; k++) {                                     // one millisecond per frame
        w.step();
        for (let i = 0; i < WATCHED; i++) { s.wup[i].push(w.pop.up[i]); if (w.pop.up[i]) s.lastW[i] = w.ms; }
        MONITORS.forEach((m, i) => { s.mv[i].push(w.mon[m].V); if (w.up[m]) s.lastM[i] = w.ms; });
      }
      const r = w.reading(w.ms - 50, w.ms);
      s.history.push({ watched: r.watched, amount: r.amount, together: r.together, rhythm: r.rhythm });
      if (!s.measured && w.ms >= HOLD) {                                 // the episode's measurement: the state's first 200 ms
        s.measured = true;
        const mine = { ...w.reading(0, HOLD), label: label(state) };
        const hit = live.current.taken.find(t => separated(t, mine));
        if (hit) setPair(p => p ?? [hit, mine]);
        setTaken(list => [...list.filter(t => t.label !== mine.label), mine].slice(-5));
      }
    }
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const restartWatch = (st: State) => {
    s.watch.restart(st); s.measured = false; s.history.clear(); s.lastW.fill(-1e9); s.lastM.fill(-1e9);
    [...s.wup, ...s.mv].forEach(t => t.clear());
  };
  const change = (patch: Partial<State>) => {
    const next = { ...state, ...patch };
    next.detune = next.late ? DETUNE : 0;                 // out of step also means slightly different currents, as in the episode
    setState(next); restartWatch(next); setFrame(f => f + 1);
  };
  const reset = () => { restartPulses(); restartWatch(state); s.lastPulse = -1e9; s.lastCell = [-1e9, -1e9]; setFrame(f => f + 1); };

  const passed = !!pair, w = s.watch, gi = Math.round((gap - data.gaps[0]) / (data.gaps[1] - data.gaps[0]));
  const now = mode === "pulses" ? s.pt * DT : w.ms;
  const recent = w.reading(Math.max(0, w.ms - 100), Math.max(w.ms, 1e-9));
  const pulsesView = {
    columns: [{ title: "Pulses", nodes: ["pulses"] }, { title: "Neurons", nodes: [RES, PLAIN] }],
    wires: CELLS.map(c => ({ from: "pulses", to: c, weight: 1 })), labels: { ...CELL_LABEL, pulses: `gap ${gap.toFixed(2)} ms` },
    values: { pulses: glow(now - s.lastPulse, 1), [RES]: glow(now - s.lastCell[0]), [PLAIN]: glow(now - s.lastCell[1]) } as Record<string, number>,
    rows: [
      { label: "pulses (the same for both)", trace: s.pulse, lo: 0, hi: 25, zero: 0, tone: "dim" as const },
      ...CELLS.flatMap((c, i) => [{ label: `${CELL_LABEL[c]}: voltage (line = −20 mV, a spike)`, trace: s.pv[i], zero: -20 }, { label: `${CELL_LABEL[c]}: spikes`, trace: s.pup[i], kind: "ticks" as const }]),
    ],
  };
  const monitorsView = {
    columns: [{ title: "Watched", nodes: WATCHED_NAMES }, { title: "Monitors", nodes: [...MONITORS] }],
    wires: WATCHED_NAMES.flatMap(from => MONITORS.map(to => ({ from, to, weight: 1 }))), labels: Object.fromEntries(WATCHED_NAMES.map((n, k) => [n, `${k + 1}`])),
    values: Object.fromEntries([...WATCHED_NAMES.map((n, i) => [n, glow(now - s.lastW[i], 2)]), ...MONITORS.map((m, i) => [m, glow(now - s.lastM[i])])]) as Record<string, number>,
    rows: [
      ...WATCHED_NAMES.map((_, i) => ({ label: i ? "" : "watched neurons 1 to 8: spikes", trace: s.wup[i], kind: "ticks" as const, tone: "dim" as const })),
      ...MONITORS.map((m, i) => ({ label: `${m}: voltage`, trace: s.mv[i], zero: -20 })),
    ],
  };
  const view = mode === "pulses" ? pulsesView : monitorsView;
  const focus = SLIDES[slide].mode === mode ? SLIDES[slide].focus : undefined;

  return {
    passed,
    group: { id: "resonance", label: "Resonance", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") return passed ? `Passed: “${pair[0].label}” and “${pair[1].label}” fire at the same rate, and only the together monitor separates them.`
        : taken.length < 2 ? `${taken.length} of 2 states measured. Open “Monitors”, press play, and leave a state running for ${HOLD} ms. Then change it and measure another.`
        : "No pair yet. You need two states where each watched neuron fires at the same rate (within 5%), and “together” fires in only one. Try all 8 firing, once in step and once out of step.";
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={i => { setSlide(i); setMode(SLIDES[i].mode); }} onDone={() => { setMode("monitors"); go("challenge"); }} />}
        {workspace !== "learn" && <h2>Resonance and monitors</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">
          <Button primary={mode === "pulses"} onClick={() => setMode("pulses")}>Pulse gap</Button>
          <Button primary={mode === "monitors"} onClick={() => setMode("monitors")}>Monitors</Button>
        </div>
        {mode === "pulses" ? <>
          <span className="lab-guess">gap <b>{gap.toFixed(2)} ms</b> · resonator <b>{data.cells[RES].fires[gi] ? "fires" : "silent"}</b> · episode 1 neuron <b>{data.cells[PLAIN].fires[gi] ? "fires" : "silent"}</b></span>
          <span className="lab-dim">Last run on this page{lastRun ? ` (gap ${lastRun.gap.toFixed(2)} ms): resonator ${lastRun.fired[0] ? "fired" : "silent"}, episode 1 neuron ${lastRun.fired[1] ? "fired" : "silent"}.` : ": press play."}</span>
          <span className="lab-readout" aria-label="Which gaps make each neuron fire, 1 to 9 ms">{marks(RES)}<br />{marks(PLAIN)}</span>
          <span className="lab-dim">Measured in Python, gap {data.gaps[0]} ms (left) to {data.gaps[data.gaps.length - 1]} ms (right): top resonator, bottom episode 1 neuron. # = it fired.</span>
        </> : <>
          <div className="bio-row">{[1, 2, 3, 4].map(i => <Button key={i} onClick={() => change(STATES[i])}>{STATES[i].name}</Button>)}</div>
          <span className="lab-guess">watched <b>{hz(recent.watched)}</b> · amount <b>{hz(recent.amount)}</b> · together <b>{hz(recent.together)}</b> · rhythm <b>{hz(recent.rhythm)}</b></span>
          <span className="lab-dim">{label(state)} · {s.measured ? "measured" : `measuring: ${Math.min(HOLD, Math.round(w.ms))} of ${HOLD} ms`}</span>
        </>}
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: same firing rates, and only the together monitor tells the two states apart."
            : `In “Monitors”, find two states where the watched neurons fire at the same rate, but “together” fires in only one. A state is measured over its first ${HOLD} ms.`}</span>
          {taken.length > 0 && <table className="bio-table"><thead><tr><th>State</th><th>Watched</th><th>Amount</th><th>Together</th></tr></thead><tbody>
            {taken.map(t => <tr key={t.label}><td>{t.label}</td><td>{hz(t.watched)}</td><td>{hz(t.amount)}</td><td>{hz(t.together)}</td></tr>)}
          </tbody></table>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={view.values} labels={view.labels} columns={view.columns} wires={view.wires} rows={view.rows}
        height={mode === "pulses" ? 40 : 30} focus={workspace === "learn" ? focus : undefined} />
    </>,
    inspector: mode === "pulses" ? <>
      <FieldRow label="Gap between pulses"><span>{gap.toFixed(2)} ms</span></FieldRow>
      <FieldRow label="Pulse size, resonator"><span>{data.cells[RES].pulse}</span></FieldRow>
      <FieldRow label="Pulse size, episode 1 neuron"><span>{data.cells[PLAIN].pulse}</span></FieldRow>
      <FieldRow label="Resonator voltage"><span>{s.cells[0].V[0].toFixed(1)} mV</span></FieldRow>
      <FieldRow label="Episode 1 neuron voltage"><span>{s.cells[1].V[0].toFixed(1)} mV</span></FieldRow>
      <FieldRow label="Time in this run"><span>{now.toFixed(1)} of {data.pulses.ms} ms</span></FieldRow>
      <p className="lab-note">Each neuron gets the smallest pulse size that made it fire at any gap in the episode. This page's copy gives the episode's answer at every one of its {data.gaps.length} gaps (tested).</p>
    </> : <>
      <FieldRow label="Each watched neuron (last 100 ms)"><span>{hz(recent.watched)}</span></FieldRow>
      {MONITORS.map(m => <FieldRow key={m} label={`${m} (last 100 ms)`}><span>{hz(recent[m])}</span></FieldRow>)}
      <FieldRow label="Time in this state"><span>{w.ms.toFixed(0)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "each watched neuron (Hz)", values: s.history.get("watched"), lo: 0, hi: 320 },
        ...MONITORS.map(m => ({ label: `${m} (Hz)`, values: s.history.get(m), lo: 0, hi: 320 })),
      ]} />
      <p className="lab-note">11 neurons. This page's copy is tested against the real ones through all five of the episode's states, spike for spike. Left running, out-of-step neurons with slightly different currents can drift into step for a moment.</p>
    </>,
    properties: mode === "pulses" ? <>
      <FieldRow label={`Gap between pulses: ${gap.toFixed(2)} ms`}><Slider ariaLabel="Gap between pulses" value={gap} onChange={v => { setGap(v); restartPulses(); }} min={data.gaps[0]} max={data.gaps[data.gaps.length - 1]} step={data.gaps[1] - data.gaps[0]} /></FieldRow>
      <p className="lab-note">Three pulses, {data.pulses.width} ms each, the first at {data.pulses.first} ms. One run is {data.pulses.ms} ms and repeats. The page runs a quarter of a millisecond of neuron time per frame.</p>
    </> : <>
      <FieldRow label={`Neurons firing: ${state.count} of ${WATCHED}`}><Slider ariaLabel="Neurons firing" value={state.count} onChange={v => change({ count: Math.round(v) })} min={0} max={WATCHED} step={1} /></FieldRow>
      <FieldRow label={`Offset between neighbours: ${state.late.toFixed(1)} ms`}><Slider ariaLabel="Offset between neighbours" value={state.late} onChange={v => change({ late: Math.round(v * 10) / 10 })} min={0} max={LATE} step={0.1} /></FieldRow>
      <FieldRow label={`Drive current: ${state.current}`}><Slider ariaLabel="Drive current" value={state.current} onChange={v => change({ current: Math.round(v) })} min={10} max={60} step={1} /></FieldRow>
      <p className="lab-note">Offset 0 switches all neurons on at the same moment with the same current: in step. With an offset, each neuron starts that much after the one before and gets {DETUNE * 100}% more current, as in the episode. Changing a control starts again from rest.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. In the voltage strips the thin line is −20 mV: a spike is the voltage crossing it upward.</p>,
    code: `# Resonance and monitors (labs/bio-perceptron/ep04_resonance_monitors/resonance_monitor.py)
RES = BioNeuron(V_n=-45.0, E_L=-78.0)     # the resonator setting: a quiet rest that rings
RES_REST = 10.0                           # its resting input

# Part A: 3 pulses of the same size; only the gap changes
for k in range(3):
    I[5 ms + k * gap : + 0.5 ms] += amp
fires = RES.run(I, DT, "exp2")[1].any()

# Part B: three single neurons listen to all 8 watched neurons with weight +1
MONITORS = {"amount":   dict(q=1.0, tau_s=10.0),                 # slow synapse: how MUCH the group fires
            "together": dict(q=4.0, tau_s=0.5),                  # short synapse: fires only when they fire IN STEP
            "rhythm":   dict(q=4.0, tau_s=0.5, bias=RES_REST, cell=RES)}   # resonator: only its own beat
out = perceptron(population, [1] * 8, **MONITORS[name])`,
  };
}
