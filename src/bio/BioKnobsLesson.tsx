import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, Train, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { BASE, SETTINGS, confirmed, matchesStatic, neuron, pulse, timeOf, viewOf, type View } from "./bioKnobs";
import data from "./bioKnobs.json";
import "./bioMeasured.css";

const PER_FRAME = 20;                                    // membrane steps per animation frame
const SIZE = 4000;                                       // steps the strips show
const pct = (v: number) => `${(v * 100).toFixed(1)}%`;
const points = (v: number) => `${v >= 0 ? "+" : "−"}${Math.abs(v * 100).toFixed(1)}`;
const count = (v: number) => Math.round(v).toLocaleString("en-US");
const READ = data.read, LAST = READ.length - 1, SHORT = 0;
const named = (name: string) => SETTINGS.find(s => s.name === name)!;
const SLOW = SETTINGS.find(s => s.time > 1)!, LONG = named("synapse 40 ms"), SLOW_K = named("potassium tau_n 4 ms"), FAST_K = named("potassium tau_n 0.5 ms");
const BEST = named(data.confirm.name), C = confirmed();
const VERDICTS = ["ahead", "level", "behind"] as const;

const SLIDES: Slide[] = [
  { title: "Would a slower neuron do better?", body: [
    `The neurons of episodes 1 to 9 fire at 100 to 300 Hz. Most brain neurons fire below 20 Hz. Does slowing down help? And which knobs do?`,
    `The test is episode 6's: a network that reads handwritten digits, trained as frequencies, then run on real spikes. Each setting is trained from scratch and scored on the same ${data.n_test} test digits.` ] },
  { title: "The knobs", focus: "Neuron", body: [
    "Synapse time: how long the current of one input spike lasts. Longer means a smoother current that reacts more slowly.",
    "Potassium time: how fast the potassium channels open. They end each spike, so this sets how fast the neuron can fire again.",
    "Input range: the frequency of a white pixel." ] },
  { title: "Slower changes nothing", body: [
    `“${SLOW.label}” stretches every time by 10 and divides every frequency by 10. As trained: ${pct(SLOW.as_trained)}, against ${pct(BASE.as_trained)}. Spikes delivered to synapses per digit: ${count(SLOW.events_at_100)}, against ${count(BASE.events_at_100)}.`,
    `The first spike's answer is right ${pct(SLOW.first_spike)} of the time, against ${pct(BASE.first_spike)}. It just comes at ${SLOW.first_spike_ms} ms instead of ${BASE.first_spike_ms} ms. The same network, stretched in time.` ] },
  { title: "A longer synapse helps", body: [
    `Synapse ${LONG.tau_s} ms instead of ${BASE.tau_s}: after ${READ[2]} ms of listening the score is ${pct(LONG.listen[2])}, against ${pct(BASE.listen[2])}. The current is smoother, so real spikes behave more like the frequencies the network was trained on.`,
    `It costs the very short read: ${pct(LONG.listen[SHORT])} after ${READ[SHORT]} ms, against ${pct(BASE.listen[SHORT])}.`,
    `Potassium: slower (${SLOW_K.tau_n} ms) gives ${pct(SLOW_K.listen[2])} after ${READ[2]} ms; faster (${FAST_K.tau_n} ms) gives ${pct(FAST_K.listen[2])}.` ] },
  { title: "Now try it", body: [
    "Press play. Move the synapse time and the potassium time and watch one neuron's current and voltage change. Click a row of the table to load a measured setting.",
    `On ${data.n_test} digits one setting beats the static network (the same network without spikes, ${pct(data.static.same_500)}). ${data.n_test} digits is not many. The challenge is to check it on all 10,000.` ] },
];

const START: View = viewOf(BASE);
const make = () => ({
  ...neuron(START), train: new Train(0), t: 0, first: -1,
  ins: new Trace(SIZE), current: new Trace(SIZE), volts: new Trace(SIZE), out: new Trace(SIZE),
  rate: new Rate(), lastIn: -1e9, lastOut: -1e9, history: new History(),
});

/** Bio-Perceptron, episode 11 - slowing the neuron to brain speed: which knobs of the neuron help on the digits test. */
export function useBioKnobsLesson(): LessonView {
  const [s] = useState(make);
  const [view, setView] = useState(START);
  const [pick, setPick] = useState(0);
  const [shown, setShown] = useState<string>();           // the setting "Confirm" was last pressed for
  const [answer, setAnswer] = useState<typeof VERDICTS[number]>();
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const live = useRef(view);
  live.current = view;
  const time = timeOf(view), setting = SETTINGS[pick];

  const restart = (v: View) => {
    Object.assign(s, neuron(v));
    s.train.reset(); s.t = 0; s.first = -1; s.rate.reset(); s.history.clear(); s.lastIn = s.lastOut = -1e9;
    [s.ins, s.current, s.volts, s.out].forEach(t => t.clear());
    setFrame(f => f + 1);
  };
  const change = (patch: Partial<View>) => { const v = { ...view, ...patch }; setView(v); restart(v); };
  const load = (i: number) => { setPick(i); const v = viewOf(SETTINGS[i]); setView(v); restart(v); };
  const tick = () => {
    for (let k = 0; k < PER_FRAME; k++) {
      const x = s.train.tick(s.hz, s.dt), up = s.unit.step([x]), now = ++s.t * s.dt;
      s.ins.push(x); s.current.push(s.unit.I); s.volts.push(s.unit.V); s.out.push(up ? 1 : 0);
      if (x) s.lastIn = now;
      if (up) { s.rate.mark(now); s.lastOut = now; if (s.first < 0) s.first = now; }
    }
    s.history.push({ out: s.rate.hz(s.t * s.dt, 200 * timeOf(live.current)) * timeOf(live.current), current: s.unit.I });
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));

  const now = s.t * s.dt, outHz = s.rate.hz(now, 200 * time);
  let lo = Infinity, hi = -Infinity;                       // how much the current still wobbles: its range over the last 100 ms (1 s when slow)
  for (let k = 0; k < Math.min(s.current.length, 100 * time / s.dt); k++) { const v = s.current.at(k); lo = Math.min(lo, v); hi = Math.max(hi, v); }
  const ripple = hi >= lo ? hi - lo : 0;
  const match = matchesStatic(setting), isBest = setting.name === BEST.name, confirmedNow = shown === BEST.name;
  const passed = confirmedNow && answer === C.verdict;

  return {
    passed,
    group: { id: "bio-knobs", label: "Knobs", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: `${time} ms`, icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { restart(view); return ""; }
      if (id === "check") {
        if (passed) return `Passed: on all 10,000 digits the spiking network is ${C.verdict} with the static one (${pct(C.spiking)} against ${pct(C.statics)}).`;
        if (!confirmedNow) return !match ? `“${setting.label}” scores ${pct(setting.listen[LAST])} after ${READ[LAST]} ms. The static network scores ${pct(data.static.same_500)} on the same ${data.n_test} digits. Click a row of the table that matches or beats it.`
          : !isBest ? `“${setting.label}” matches the static network on ${data.n_test} digits, but the episode re-ran only “${BEST.label}” on all 10,000. Pick that row.`
          : "This setting matches the static network. Now press “Confirm on all 10,000 digits” on the Challenge page.";
        return !answer ? "Read the three trainings in the confirmation, then choose: ahead, level or behind."
          : `Not “${answer}”. Compare the two averages, and compare their difference with how much the static network's own three trainings differ (${(C.spread * 100).toFixed(2)} points).`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Slowing the neuron to brain speed</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={() => restart(view)}>Reset</Button>
        </div>
        <span className="lab-guess">{setting.label}<br />after {READ[LAST] * setting.time} ms <b>{pct(setting.listen[LAST])}</b> · first spike <b>{pct(setting.first_spike)}</b> at {setting.first_spike_ms} ms</span>
        <span className="lab-dim">Against episode 6 as it is: {points(setting.listen[LAST] - BASE.listen[LAST])} points after the long listen, {points(setting.listen[SHORT] - BASE.listen[SHORT])} after the short one. Static network, same {data.n_test} digits: {pct(data.static.same_500)}.</span>
        <span className="lab-dim">{setting.noise ? `With random current on every neuron (${setting.noise.map(n => n.frac).join(" / ")} of the current at which a neuron starts firing): ${setting.noise.map(n => pct(n.listen_100)).join(" / ")} after ${READ[2] * setting.time} ms; first spike ${setting.noise.map(n => pct(n.first_spike)).join(" / ")}.` : "Noise was not measured for this setting."}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: ${C.verdict}. The lead on ${data.n_test} digits did not hold on 10,000.`
            : `1. Click a setting in the table that matches or beats the static network's ${pct(data.static.same_500)} after ${READ[LAST]} ms. 2. Confirm it on the full test set. 3. Say what the confirmation shows.`}</span>
          <span className={match ? "lab-pos" : "lab-dim"}>{match ? `“${setting.label}” matches it: ${pct(setting.listen[LAST])}.` : `“${setting.label}”: ${pct(setting.listen[LAST])}, not enough.`}</span>
          <div className="bio-row"><Button primary disabled={!match} onClick={() => setShown(setting.name)}>Confirm on all 10,000 digits</Button></div>
          {shown && shown !== BEST.name && <span>The episode re-ran only “{BEST.label}” on all 10,000 digits. There is no number for “{named(shown).label}”.</span>}
          {confirmedNow && <>
            <table className="bio-table"><thead><tr><th>Training</th><th>Static</th><th>Spiking, {READ[LAST]} ms</th></tr></thead><tbody>
              {data.confirm.runs.map((r, i) => <tr key={i}><td>{i + 1}</td><td>{(data.confirm.static[i] * 100).toFixed(2)}%</td><td>{(r.listen[LAST] * 100).toFixed(2)}%</td></tr>)}
              <tr><td>average</td><td>{(C.statics * 100).toFixed(2)}%</td><td>{(C.spiking * 100).toFixed(2)}%</td></tr>
            </tbody></table>
            <span>On all 10,000 digits, the spiking network is…</span>
            <div className="bio-row">{VERDICTS.map(v => <Button key={v} primary={answer === v} onClick={() => setAnswer(v)}>{v}</Button>)}</div>
            <span className="lab-dim">“Level” means the two averages differ by less than the static network's own three trainings differ from each other.</span>
          </>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} focus={workspace === "learn" ? SLIDES[slide].focus : undefined} height={36}
        values={{ input: glow(now - s.lastIn, 4 * time), out: glow(now - s.lastOut, 4 * time) }}
        labels={{ input: hz(s.hz), out: outHz > 0 ? `${outHz.toFixed(outHz < 30 ? 1 : 0)} Hz` : "silent" }}
        columns={[{ title: "Input", nodes: ["input"] }, { title: "Neuron", nodes: ["out"] }]} wires={[{ from: "input", to: "out", weight: 1 }]}
        rows={[
          { label: `input spikes (the strips show ${SIZE * s.dt} ms)`, trace: s.ins, kind: "ticks" },
          { label: `input current after the synapse (${view.tau_s * time} ms)`, trace: s.current, lo: 0, hi: 30, zero: data.onset, tone: "dim" },
          { label: "membrane voltage (−90 to +30 mV); spike line at −20", trace: s.volts, zero: -20 },
          { label: "output spikes", trace: s.out, kind: "ticks" },
        ]}>
      </Stage>
    </>,
    inspector: <>
      <FieldRow label="Input frequency"><span>{s.hz} Hz</span></FieldRow>
      <FieldRow label="Output frequency"><span>{outHz.toFixed(1)} Hz</span></FieldRow>
      <FieldRow label="First output spike"><span>{s.first < 0 ? "none yet" : `${s.first.toFixed(1)} ms`}</span></FieldRow>
      <FieldRow label="Input current"><span>{s.unit.I.toFixed(2)}</span></FieldRow>
      <FieldRow label="Current wobble (highest − lowest)"><span>{ripple.toFixed(2)}</span></FieldRow>
      <FieldRow label="Membrane voltage"><span>{s.unit.V.toFixed(1)} mV</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: `output (Hz${time > 1 ? " × 10" : ""})`, values: s.history.get("out"), lo: 0, hi: 500 },
        { label: "input current", values: s.history.get("current"), lo: 0, hi: 30 },
      ]} />
      <p className="lab-note">The table is the episode's results.json. Blue = at least as good as episode 6 as it is, red = worse. For “{SLOW.label}” every listening time is 10 times longer. “Spikes sent” counts the spikes delivered to synapses per digit in the first {READ[2]} ms. The networks were not retrained for this page.</p>
    </>,
    properties: <>
      <FieldRow label={`Synapse time: ${view.tau_s * time} ms`}><Slider ariaLabel="Synapse time" value={view.tau_s} onChange={v => change({ tau_s: Math.round(v) })} min={5} max={80} step={1} /></FieldRow>
      <FieldRow label={`Potassium time: ${+(view.tau_n * time).toFixed(1)} ms`}><Slider ariaLabel="Potassium time" value={view.tau_n} onChange={v => change({ tau_n: Math.round(v * 10) / 10 })} min={0.5} max={4} step={0.1} /></FieldRow>
      <FieldRow label={`Input frequency: ${view.hz / time} Hz`}><Slider ariaLabel="Input frequency" value={view.hz} onChange={v => change({ hz: Math.round(v) })} min={10} max={400} step={10} /></FieldRow>
      <Checkbox label="Everything 10 times slower" checked={view.slow} onChange={() => change({ slow: !view.slow })} />
      <p className="lab-note">One neuron: one input, weight +1. One input spike adds a pulse of {pulse(view.tau_s).toFixed(2)}: the pulse is made smaller as the synapse gets longer, so the average current stays the same and only its smoothness changes. In the episode, training sets the weights and does that job. The thin line in the current strip is {data.onset.toFixed(1)}, where the neuron starts firing. Changing a knob starts again from rest.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Click a row of the table to load that setting into the live neuron, at its white-pixel frequency.</p>,
    defaultReport: true,
    report: <div className="biom-scroll"><table className="biom-table" aria-label="Every setting the episode scored">
          <thead><tr><th>Measured in Python, {data.n_test} digits</th><th>As trained</th>{READ.map(ms => <th key={ms}>{ms} ms</th>)}<th>First spike</th><th>at</th><th>Spikes sent</th></tr></thead>
          <tbody>{SETTINGS.map((r, i) => <tr key={r.name} data-pick={i === pick} onClick={() => load(i)}>
            <td>{r.label}</td><td>{(r.as_trained * 100).toFixed(2)}%</td>{READ.map((ms, k) => <td key={ms} className={r.listen[k] >= BASE.listen[k] ? "lab-pos" : "lab-neg"}>{pct(r.listen[k])}</td>)}
            <td>{pct(r.first_spike)}</td><td>{r.first_spike_ms} ms</td><td>{count(r.events_at_100)}</td></tr>)}</tbody>
        </table></div>,
    code: `# Tuning the neuron on the digits test (labs/bio-perceptron/ep11_knobs/knobs.py)
BASE = dict(cell={}, tau_s=10.0, max_hz=200.0, dt=0.1, time=1.0)        # episode 6 as it is
SETTINGS = {
    "slower x 10":     dict(cell=dict(C=10.0, tau_n=10.0), tau_s=100.0, max_hz=20.0, dt=1.0, time=10.0),
    "synapse 40 ms":   dict(tau_s=40.0),                # how long one spike's current lasts
    "potassium 0.5":   dict(cell=dict(tau_n=0.5)),      # how fast the potassium channels open
    "input 400 Hz":    dict(max_hz=400.0),              # the frequency of a white pixel
}

for name, kw in SETTINGS.items():
    curve = measure_curve()                             # this membrane's frequency for every input current
    net = train(Net(True, curve), X, y)                 # trained from scratch, as frequencies
    counts, first_ms, who, events = run_spikes(net, Xt[:500])     # then run on real spikes
    # scored after listening 20 / 50 / 100 / 200 ms, and by the first output spike`,
  };
}
