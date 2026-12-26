import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace, type SpikeRow } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage } from "./Stage";
import { CIRCUITS, DT, HELD, STEPS, SpikeBoard, check, truth, type Row } from "./spikeBoard";
import data from "./spikingCircuits.json";

const TITLES: Record<string, string> = { xor: "XOR", adder: "Full adder" };
const M = data.measured, LEVELS = Object.entries(M.levels).filter(([k]) => k !== "0");
const TICK = 2 * data.tick_ms;

/** Short on-screen names: "fa.h1.sum.or" -> "h1 or", and the circuit's outputs by what they mean. */
function labelsOf(id: string) {
  const d = CIRCUITS[id], out: Record<string, string> = {};
  for (const n of d.names) {
    const p = n.split(".").slice(1);
    out[n] = p.filter((x, i) => !(x === "sum" && i < p.length - 1)).join(" ") || "out";
  }
  d.outputs.forEach((n, i) => { out[n] = id === "xor" ? "XOR" : i ? "carry" : "sum"; });
  return out;
}
/** Lay the board out left to right: a neuron sits one column after the latest wire it listens to. */
function columnsOf(id: string) {
  const d = CIRCUITS[id], depth: Record<string, number> = Object.fromEntries(d.inputs.map(n => [n, 0]));
  const of = (n: string): number => depth[n] ??= 1 + Math.max(...d.wires.filter((_, w) => d.W[d.names.indexOf(n)][w]).map(of));
  d.names.forEach(of);
  const cols = [{ title: "Inputs", nodes: d.inputs }];
  for (let k = 1; k <= Math.max(...Object.values(depth)); k++) cols.push({ title: `Gate ${k}`, nodes: d.names.filter(n => depth[n] === k) });
  const wires = d.names.flatMap((to, i) => d.wires.flatMap((from, w) => d.W[i][w] ? [{ from, to, weight: d.W[i][w] }] : []));
  return { cols, wires, labels: labelsOf(id) };
}
const VIEW = Object.fromEntries(Object.keys(CIRCUITS).map(id => [id, columnsOf(id)]));

const SLIDES: Slide[] = [
  { title: "The same circuits, on spikes", body: [
    "Earlier, gates and adders were built from plain neurons with fixed −1 / 0 / +1 weights. Here the same wiring runs on spiking neurons.",
    `A wire is 1 when it carries spikes and 0 when it is silent. An input held at 1 fires at ${data.one_hz} Hz.` ] },
  { title: "A 1 has one size", focus: "Inputs", body: [
    `Senders fire at different rates. Measured on the real membrane, a neuron with three +1 inputs fires at ${LEVELS.map(([k, v]) => `${Math.round(v.hz)} Hz with ${k} on`).join(", ")}.`,
    `So each spike fills ${data.k} of what is left of the synapse, and the synapse fades over ${data.tau_s} ms. A fast train and a slower train both fill it: both read as 1.` ] },
  { title: "Spikes arrive at different moments", focus: "Gate 2", body: [
    "XOR's last neuron is switched on by “or” and held off by “and” (the dashed −1 wire).",
    "If the “or” spikes reach it a few milliseconds before the “and” spikes, it fires a spike it should not. In electronics this is called a race." ] },
  { title: "A clock with a settle half", body: [
    `One tick is two halves of ${data.tick_ms} ms. Settle: the synapses fill from the incoming spikes while every neuron is held at rest. Listen: the neurons are released and fire.`,
    "Every gate reads its inputs only after all of them have arrived. A signal moves one gate per tick." ] },
  { title: "What was measured", body: [
    `The circuit library's own checks ran on the real spiking board: ${M.passed.length} circuits passed (${M.passed.map(p => p.split(" (")[0]).join(", ")}), over ${M.ticks.toLocaleString("en")} ticks.`,
    `The cost: ${TICK} ms for every gate a signal passes, against one step for a plain neuron.` ] },
  { title: "Now try it", body: [
    "Press play and switch the inputs. Watch the signal move one column per tick.",
    "Then pick the full adder, switch the settle half off, and run its check in the challenge." ] },
];

const make = (id: string) => {
  const d = CIRCUITS[id];
  return { id, board: new SpikeBoard(d), volts: d.names.map(() => new Trace(4 * STEPS)), spikes: d.names.map(() => new Trace(4 * STEPS)),
    current: new Trace(4 * STEPS), t: 0, lastUp: d.names.map(() => -1e9), lastIn: d.inputs.map(() => -1e9), ticks: 0, held: 0,
    x: d.inputs.map(() => 0), history: new History(120) };
};
type Results = Record<string, { on?: Row[]; off?: Row[] }>;
const right = (rows?: Row[]) => rows ? rows.filter(r => r.got.join() === r.want.join()).length : 0;

/** Bio-Perceptron, episode 3 - circuits on spikes: gates need a clock with a settle half, or they race. */
export function useSpikingCircuitsLesson(): LessonView {
  const [id, setID] = useState("xor");
  const sim = useRef<ReturnType<typeof make>>(undefined);
  const [bits, setBits] = useState([1, 0, 0]);
  const [settle, setSettle] = useState(true);
  const [perFrame, setPerFrame] = useState(10);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [results, setResults] = useState<Results>({});
  const live = useRef({ bits, settle, perFrame });
  live.current = { bits, settle, perFrame };
  if (!sim.current || sim.current.id !== id) sim.current = make(id);
  const s = sim.current, d = CIRCUITS[id], view = VIEW[id], board = s.board;

  const tick = () => {
    const { bits, settle, perFrame } = live.current;
    for (let k = 0; k < perFrame; k++) {
      if (board.done) {                                    // start the next tick with the inputs as they are now
        const x = d.inputs.map((_, i) => bits[i]);
        if (x.join() !== s.x.join()) { s.x = x; s.held = 0; }
        board.begin(Object.fromEntries(d.inputs.map((n, i) => [n, x[i]])), settle);
      }
      const at = board.step % STEPS, listen = board.listening, now = ++s.t * DT;
      const ended = board.advance(1);
      d.inputs.forEach((_, i) => { if (s.x[i] && HELD[at]) s.lastIn[i] = now; });
      d.names.forEach((_, i) => {
        const up = listen ? board.body.up[i] : 0;
        s.volts[i].push(board.body.V[i]); s.spikes[i].push(up);
        if (up) s.lastUp[i] = now;
      });
      s.current.push(board.current[d.names.indexOf(d.outputs[0])]);
      if (ended) { s.ticks++; s.held++; s.history.push(Object.fromEntries(d.outputs.map(o => [o, board.out(o)]))); }
    }
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const reset = () => { sim.current = make(id); setFrame(f => f + 1); };
  const flip = (i: number) => setBits(b => b.map((v, k) => k === i ? 1 - v : v));
  const runCheck = () => setResults(r => ({ ...r, [id]: { ...r[id], [settle ? "on" : "off"]: check(id, settle) } }));

  const now = s.t * DT, x = d.inputs.map((_, i) => bits[i]), want = truth(id, x), got = d.outputs.map(o => board.out(o));
  const ready = s.held >= d.ticks && x.join() === s.x.join();
  const values: Record<string, number> = {};
  d.inputs.forEach((n, i) => { values[n] = glow(now - s.lastIn[i]); });
  d.names.forEach((n, i) => { values[n] = glow(now - s.lastUp[i]); });
  const res = results.adder ?? {}, passed = !!res.on && !!res.off && right(res.on) === res.on.length;
  const phase = board.done ? "waiting" : board.listening ? "listen: neurons released" : "settle: neurons held at rest";
  const few = d.names.length <= 4;
  const rows: SpikeRow[] = [
    ...d.names.flatMap((n, i) => few || d.outputs.includes(n) ? [{ label: `${view.labels[n]}: voltage`, trace: s.volts[i] }] : []),
    ...d.names.map((n, i) => ({ label: `${view.labels[n]}: spikes`, trace: s.spikes[i], kind: "ticks" as const })),
    { label: `current into ${view.labels[d.outputs[0]]} (line = where firing starts)`, trace: s.current, lo: -40, hi: 40, zero: data.onset, tone: "dim" },
  ];
  const here = results[id] ?? {};

  return {
    passed,
    group: { id: "spiking-circuits", label: "Spiking circuits", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One tick", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Reset the board", icon: <AetherIcon name="refresh" /> },
    ] },
    run: tool => {
      if (tool === "play") { setPlaying(p => !p); return ""; }
      if (tool === "step") {                               // finish the tick that is running, or run one whole tick
        setPlaying(false);
        const keep = live.current.perFrame;
        live.current.perFrame = 1;
        do tick(); while (!board.done);
        live.current.perFrame = keep;
        setFrame(f => f + 1); return "";
      }
      if (tool === "reset") { reset(); return ""; }
      if (tool === "check") return passed ? `Passed: with the settle half the full adder got all ${res.on!.length} sums right; without it, ${right(res.off)} of ${res.off!.length}.`
        : !res.on ? "Pick the full adder, keep the settle half on, and press “Run the check” on the Challenge page."
        : right(res.on) < res.on.length ? "The full adder should be right with the settle half on. Reset the board and run the check again."
        : "Now switch the settle half off and run the full adder's check again.";
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Circuits on spikes</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">{Object.keys(CIRCUITS).map(c => <Button key={c} primary={c === id} onClick={() => setID(c)}>{TITLES[c]}</Button>)}</div>
        <div className="lab-switches">{d.inputs.map((n, i) => <Checkbox key={n} label={`Input ${n}`} checked={!!bits[i]} onChange={() => flip(i)} />)}</div>
        <div className="lab-switches"><Checkbox label="Settle half" checked={settle} onChange={() => setSettle(v => !v)} /></div>
        <span className="lab-guess">{d.outputs.map((o, i) => <span key={o}>{view.labels[o]} <b>{got[i]}</b> </span>)}
          · {!s.ticks ? "press play" : !ready ? `signal still travelling (tick ${Math.min(s.held + 1, d.ticks)} of ${d.ticks})` : got.join() === want.join() ? "right" : <span className="lab-neg">wrong, should be {want.join(" ")}</span>}</span>
        <span className="lab-readout">tick {s.ticks + (board.done ? 0 : 1)} · {phase}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: the full adder needs the settle half." : `Run the full adder's check twice: with the settle half on, then with it off. The check holds every input row for ${CIRCUITS.adder.ticks} ticks, as the circuit library does.`}</span>
          <div className="bio-row"><Button primary onClick={runCheck}>Run the check ({TITLES[id]}, settle {settle ? "on" : "off"})</Button></div>
          {(here.on || here.off) && <table className="bio-table"><thead><tr><th>{d.inputs.join(" ")}</th><th>should be</th><th>settle on</th><th>settle off</th></tr></thead><tbody>
            {(here.on ?? here.off)!.map((r, i) => <tr key={i}><td>{r.x.join(" ")}</td><td>{r.want.join(" ")}</td>
              {[here.on, here.off].map((run, k) => <td key={k} className={run && run[i].got.join() !== r.want.join() ? "lab-neg" : undefined}>{run ? run[i].got.join(" ") : "not run"}</td>)}</tr>)}
          </tbody></table>}
          {(here.on || here.off) && <span>{TITLES[id]}: {here.on ? `${right(here.on)} of ${here.on.length} right with settle` : "not run with settle"}; {here.off ? `${right(here.off)} of ${here.off.length} right without` : "not run without"}.</span>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} labels={view.labels} columns={view.cols} wires={view.wires} rows={rows} height={few ? 44 : 30}
        focus={workspace === "learn" && view.cols.some(c => c.title === SLIDES[slide].focus) ? SLIDES[slide].focus : undefined}
        onPick={n => { const i = d.inputs.indexOf(n); if (i >= 0) flip(i); }} />
    </>,
    inspector: <>
      <FieldRow label="Circuit"><span>{TITLES[id]}, {d.names.length} neurons</span></FieldRow>
      <FieldRow label="Ticks run"><span>{s.ticks}</span></FieldRow>
      <FieldRow label="Phase"><span>{phase}</span></FieldRow>
      <FieldRow label="Neuron time"><span>{now.toFixed(0)} ms</span></FieldRow>
      <FieldRow label="Input frequency when 1"><span>{data.one_hz} Hz</span></FieldRow>
      {d.names.map((n, i) => <FieldRow key={n} label={`${view.labels[n]}: last tick`}><span>{board.state[i] ? `1 · ${Math.round(board.trains[i].reduce((a, v) => a + v, 0) / data.tick_ms * 1000)} Hz` : "0 · silent"}</span></FieldRow>)}
      <Scope frame={frame} rows={d.outputs.map(o => ({ label: `${view.labels[o]} per tick`, values: s.history.get(o), lo: 0, hi: 1 }))} />
      <p className="lab-note">Every weight is −1 or +1. This page's board is tested against the real spiking board: the same spikes on the same steps in every tick, with the settle half and without.</p>
    </>,
    properties: <>
      <FieldRow label={`Speed: ${(perFrame * DT).toFixed(1)} ms of neuron time per frame`}><Slider ariaLabel="Speed" value={perFrame} onChange={v => setPerFrame(Math.round(v))} min={2} max={40} step={1} /></FieldRow>
      <p className="lab-note">One tick is {TICK} ms with the settle half, {data.tick_ms} ms without. The membrane runs in steps of {DT} ms. New inputs take effect when the next tick starts.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Solid wires are +1, dashed wires are −1. Click an input to switch it.</p>,
    code: `# circuits.py's gates on spiking neurons (labs/bio-perceptron/ep03_spiking_circuits/spiking_circuits.py)
def tick(self, inputs):                   # x: the spike trains on every wire during the previous tick
    V, n = REST                           # every neuron starts the tick at rest
    s = zeros(len(self.wires))
    for t in range(STEPS):                # settle: the synapses fill while the neurons are held at rest
        s = s * FADE
        s = s + K * (1 - s) * x[t]        # each spike fills a fraction K of what is left
    for t in range(STEPS):                # listen: the same trains again, the neurons released
        s = s * FADE
        s = s + K * (1 - s) * x[t]
        V2, n = CELL.step(V, n, U * (self.W @ s) + self.bias, DT, "exp2")
        out[t] = (V2 >= SPIKE_MV) & (V < SPIKE_MV)
        V = V2
    self.state = {name: int(train.any()) for name, train in zip(self.neurons, out.T)}   # 1 = it fired`,
  };
}
