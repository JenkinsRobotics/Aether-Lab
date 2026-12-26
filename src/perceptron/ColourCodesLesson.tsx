import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { BoardView, type Column, type Wire } from "../kit/BoardView";
import { History, Scope } from "../kit/Scope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import data from "./colourCodes.json";
import { forward, nearest, NETS, onWires, pairIndex, sense, type Net } from "./colourCodesSim";
import "./colourCodes.css";

const COLOURS = data.colours, CODES = ["one per colour", "shared, 3", "shared, 12"] as const;
type Code = typeof CODES[number];
type Cfg = { five: boolean; code: Code; a: number; b: number; noise: number };   // b = -1: one colour only
const TITLE: Record<Code, string> = { "one per colour": "One per colour", "shared, 3": "Shared, 3", "shared, 12": "Shared, 12" };
const netOf = (c: Cfg): Net => NETS[`${c.five ? 5 : 8} ${c.code}`];
const SENSORS = data.mix.map((_, i) => `s${i}`), HIDDEN = NETS["8 shared, 3"].hid.w.map((_, i) => `h${i}`);
const M = data.measured, EIGHT = NETS["8 shared, 3"];
const pct = (v: number) => `${Math.round(v * 100)}%`, pct1 = (v: number) => `${(v * 100).toFixed(1)}%`;
const mark = (v: number) => v > 0 ? "+" : v < 0 ? "−" : "0";
const css = (i: number) => `rgb(${data.rgb[i].map(v => v * 255).join(",")})`;
const row = (m: Record<string, number>) => data.noise_levels.map(n => pct1(m[n === 0 ? "0.0" : `${n}`])).join(", ");
const both = (j: number) => `${COLOURS[data.pairs[j][0]]} and ${COLOURS[data.pairs[j][1]]}`;
// an example for the slides, found in the pair table Python made: the first two pairs that put the same pattern on 3 wires
const CLASH = EIGHT.pairs!.map((p, j) => [j, EIGHT.pairs!.findIndex((q, k) => k > j && q.every((v, i) => v === p[i]))]).find(([, k]) => k >= 0)!;
const RUNS = M.one_runs["one per colour"], WORST = Math.min(...RUNS);

const SLIDES: Slide[] = [
  { title: "One neuron per colour, or a shared code?", focus: "Sensors", body: [
    "A colour reaches the network through 12 light sensors. Each sensor is a fixed mix of red, green and blue light, plus noise.",
    "The network has two layers: 12 sensors, 16 hidden neurons, then the code neurons, whose outputs are the answer. Every weight is −1, 0 or +1.",
    "Is it better to give every colour its own neuron, or to spread colours across a few neurons?" ] },
  { title: "Three ways to code a colour", focus: "Code", body: [
    "One per colour: one neuron for each colour. The right one is on (1), the rest are off (0).",
    `Shared, 3: three neurons, each −1, 0 or +1, for little or much red, green and blue. Red is ${EIGHT.table[0].map(mark).join(" ")}; white is ${EIGHT.table[4].map(mark).join(" ")}.`,
    "Shared, 12: twelve neurons. Every colour is a random pattern with 4 neurons not zero." ] },
  { title: "One colour at a time", focus: "Code", body: [
    `Measured in Python on 8 colours, the mean of ${data.trainings} trainings, at sensor noise ${data.noise_levels.join(", ")}:`,
    `One per colour (8 neurons): ${row(M.one["one per colour"])}. Shared, 3: ${row(M.one["shared, 3"])}. Shared, 12: ${row(M.one["shared, 12"])}.`,
    `The 3-neuron code is the best here with the fewest neurons. One per colour trained unreliably: ${RUNS.filter(v => v === WORST).length} of its ${RUNS.length} trainings reached only ${pct(WORST)}. This page runs the first training of each code, and for one per colour that is the one.` ] },
  { title: "Two colours at once", focus: "Code", body: [
    "Now two colours are seen, each on its own, and their two patterns are added on one set of wires. A reader must name both.",
    `With 3 neurons only ${M.own["shared, 3"]} of 28 pairs have a pattern of their own. ${both(CLASH[0])} put the same pattern on the wires as ${both(CLASH[1])}.`,
    `Measured without noise, both colours named right: one per colour ${pct1(M.two["one per colour"]["0.0"])}, shared, 3 ${pct1(M.two["shared, 3"]["0.0"])}, shared, 12 ${pct1(M.two["shared, 12"]["0.0"])}. With 12 neurons all ${M.own["shared, 12"]} pairs have a pattern of their own.` ] },
  { title: "A colour it never saw", body: [
    "Train on red, green, blue, black and white only, then show yellow. The 3-neuron code has a natural pattern for yellow: much red, much green, little blue.",
    `Measured: the ${M.unseen.yellow.natural.length} trainings gave that pattern ${M.unseen.yellow.natural.map(pct).join(", ")} of the time. A shared code does not hand you unseen colours for free.`,
    "Now try it: pick one or two colours, choose a code, and add sensor noise." ] },
];

type Look = { x: number[]; hidden: number[]; a: number[]; b?: number[]; wires: number[]; said: string; right: boolean | null; want?: number[] };

function look(c: Cfg): Look {
  const net = netOf(c), x = sense(data.rgb[c.a], c.noise), first = forward(net, x);
  if (c.b < 0) {
    const read = nearest(first.code, net.table), target = net.colours.indexOf(COLOURS[c.a]);
    return { x, hidden: first.hidden, a: first.code, wires: first.code, want: target >= 0 ? net.table[target] : undefined,
      said: net.colours[read.index] + (read.alone ? "" : " (a tie: the reader takes the first)"), right: target < 0 ? null : read.index === target };
  }
  const second = forward(net, sense(data.rgb[c.b], c.noise)).code, wires = onWires(first.code, second);
  const read = nearest(wires, net.pairs!), j = pairIndex(c.a, c.b);
  return { x, hidden: first.hidden, a: first.code, b: second, wires, want: net.pairs![j],
    said: both(read.index) + (read.alone ? "" : " (a tie: other pairs fit as well)"), right: read.index === j && read.alone };
}

const START: Cfg = { five: false, code: "shared, 3", a: 0, b: -1, noise: 0 };

/** Perceptron, episode 8 - one neuron per colour against a code shared across neurons, on trained networks. */
export function useColourCodesLesson(): LessonView {
  const sim = useRef<{ look: Look; looks: number; right: number; history: History; stuck: Set<number> }>(null!);
  sim.current ??= { look: look(START), looks: 1, right: 1, history: new History(120), stuck: new Set() };   // the first look: red, no noise, read right
  const [cfg, setCfg] = useState(START);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [stage, setStage] = useState(0);   // 0 nothing yet · 1 found a pair the 3-neuron code cannot tell apart · 2 read it with 12 neurons
  const live = useRef(cfg);
  live.current = cfg;

  /** One look at the colours: fresh sensor noise, through the network, to the reader. */
  const take = (c: Cfg) => {
    const s = sim.current, l = s.look = look(c);
    s.looks++; s.right += l.right ? 1 : 0;
    s.history.push({ right: l.right ? 1 : 0, share: s.right / s.looks });
    if (!c.five && c.b >= 0) {
      const j = pairIndex(c.a, c.b);
      if (c.code === "shared, 3" && !netOf(c).pairs_own![j] && !l.right) { s.stuck.add(j); setStage(g => Math.max(g, 1)); }
      if (c.code === "shared, 12" && s.stuck.has(j) && l.right) setStage(2);
    }
    setFrame(f => f + 1);
  };
  useTicker(playing, 4, () => take(live.current), () => {});
  const change = (patch: Partial<Cfg>) => {
    const next = { ...cfg, ...patch };
    if (next.five) { next.b = -1; if (next.code === "shared, 12") next.code = "shared, 3"; }
    if (next.b === next.a) next.b = -1;
    const s = sim.current;
    s.looks = 0; s.right = 0; s.history.clear();
    setCfg(next); take(next);
  };

  const s = sim.current, l = s.look, net = netOf(cfg), passed = stage === 2, pair = cfg.b >= 0 ? pairIndex(cfg.a, cfg.b) : -1;
  const CODE = useMemo(() => net.out.w.map((_, i) => `c${i}`), [net]);
  const columns = useMemo<Column[]>(() => [{ title: "Sensors", nodes: SENSORS }, { title: "Hidden", nodes: HIDDEN }, { title: "Code", nodes: CODE }], [CODE]);
  const wires = useMemo<Wire[]>(() => [
    ...net.hid.w.flatMap((r, i) => r.flatMap((w, j) => w ? [{ from: SENSORS[j], to: HIDDEN[i], weight: Math.sign(w) }] : [])),
    ...net.out.w.flatMap((r, i) => r.flatMap((w, j) => w ? [{ from: HIDDEN[j], to: CODE[i], weight: Math.sign(w) }] : []))], [net, CODE]);
  const labels = useMemo(() => Object.fromEntries([...SENSORS, ...HIDDEN].map(n => [n, ""]).concat(
    CODE.map((n, i) => [n, net.code === "one per colour" ? net.colours[i] : net.code === "shared, 3" ? ["red", "green", "blue"][i] : `${i + 1}`]))), [net, CODE]);
  const top = Math.max(1, ...l.hidden);
  const values: Record<string, number> = {};
  SENSORS.forEach((n, i) => { values[n] = l.x[i]; });
  HIDDEN.forEach((n, i) => { values[n] = l.hidden[i] / top; });
  CODE.forEach((n, i) => { values[n] = l.a[i]; });
  const cells = (v: number[]) => v.map((q, i) => <i key={i} data-v={q}>{mark(q)}</i>);
  const unseen = l.right === null;
  const todo = stage === 0 ? "Pick two colours and the Shared, 3 code. Find a pair it cannot tell apart from another pair."
    : `Found one. Now read ${[...s.stuck].slice(0, 2).map(both).join(", or ")} with the Shared, 12 code.`;

  return {
    passed,
    group: { id: "codes", label: "Colour codes", tools: [
      { id: "play", label: playing ? "Pause" : "Keep looking", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "Look once", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Clear the count", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); take(cfg); return ""; }
      if (id === "reset") { s.looks = 0; s.right = 0; s.history.clear(); setFrame(f => f + 1); return ""; }
      if (id === "check") return passed ? "Passed: a pair the 3-neuron code could not tell apart, read with the 12-neuron code."
        : cfg.five ? "Two colours at once need the networks trained on all 8 colours. Clear the 5-colour switch."
        : stage === 0 && pair >= 0 && cfg.code === "shared, 3" && net.pairs_own![pair] ? `${both(pair)} has a pattern of its own on 3 wires, so the reader can name it. Try another pair.`
        : stage === 1 && pair >= 0 && cfg.code === "shared, 12" && s.stuck.has(pair) && !l.right ? "The 12-neuron network read this look wrong. Lower the noise and look again, or try another pair you found."
        : todo;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>One neuron per colour, or a shared code?</h2>}
        <div className="codes-swatches" role="group" aria-label="First colour">{COLOURS.map((n, i) =>
          <button key={n} type="button" title={n} aria-label={n} aria-pressed={cfg.a === i} data-on={cfg.a === i} style={{ background: css(i) }} onClick={() => change({ a: i })} />)}</div>
        <div className="codes-swatches" role="group" aria-label="Second colour">
          <button type="button" title="no second colour" aria-pressed={cfg.b < 0} data-on={cfg.b < 0} onClick={() => change({ b: -1 })}>–</button>
          {COLOURS.map((n, i) => <button key={n} type="button" title={n} aria-label={`and ${n}`} aria-pressed={cfg.b === i} data-on={cfg.b === i}
            disabled={cfg.five || i === cfg.a} style={{ background: css(i) }} onClick={() => change({ b: i })} />)}</div>
        <div className="codes-pick">{CODES.filter(c => !cfg.five || c !== "shared, 12").map(c =>
          <Button key={c} primary={cfg.code === c} onClick={() => change({ code: c })}>{TITLE[c]}</Button>)}</div>
        <div className="codes-row"><span>{COLOURS[cfg.a]}</span>{cells(l.a)}</div>
        {l.b && <div className="codes-row"><span>{COLOURS[cfg.b]}</span>{cells(l.b)}</div>}
        {l.b && <div className="codes-row"><span>on the wires</span>{cells(l.wires)}</div>}
        {l.want && <div className="codes-row"><span>trained for</span>{cells(l.want)}</div>}
        <span className="lab-guess">The reader says <b>{l.said}</b>{unseen ? "" : l.right ? " · right" : " · wrong"}</span>
        {unseen && <span className="lab-dim">This network never saw {COLOURS[cfg.a]} in training.{cfg.code === "shared, 3" ? ` Its natural pattern would be ${EIGHT.table[cfg.a].map(mark).join(" ")}.` : " It has no neuron for it."}</span>}
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: a pair the 3-neuron code could not tell apart, read with the 12-neuron code." : todo}</span>
          <meter min={0} max={2} value={stage} aria-label="Challenge steps done" />
          <span>{stage} of 2 steps</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><BoardView columns={columns} wires={wires} values={values} labels={labels} frame={frame}
        focus={workspace === "learn" && SLIDES[slide].focus ? [SLIDES[slide].focus!] : undefined} /></div>
    </>,
    inspector: <>
      <FieldRow label="Network"><span>trained on {net.colours.length} colours · {net.out.w.length} code neurons</span></FieldRow>
      <FieldRow label="Its score in the Python test"><span>{pct1(net.scored.one)} of single colours{net.scored.two === null ? "" : `, ${pct1(net.scored.two)} of pairs`} (no noise)</span></FieldRow>
      {!cfg.five && <FieldRow label="Pairs with a pattern of their own"><span>{M.own[cfg.code]} of 28</span></FieldRow>}
      {pair >= 0 && <FieldRow label="This pair's pattern"><span>{net.pairs_own![pair] ? "its own" : `shared with ${net.pairs!.filter(p => p.every((v, i) => v === net.pairs![pair][i])).length - 1} other pairs`}</span></FieldRow>}
      <FieldRow label="The reader says"><span>{l.said}</span></FieldRow>
      <FieldRow label="Read right"><span>{unseen ? "no right answer: not a trained colour" : `${s.right} of ${s.looks} looks`}</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "this look read right (1) or wrong (0)", values: s.history.get("right"), lo: 0, hi: 1 },
        { label: "share of looks read right", values: s.history.get("share"), lo: 0, hi: 1 },
      ]} />
      <p className="lab-note">The reader names the known pattern nearest to the wires. A pair counts as right only if no other pair is equally near. This page's forward pass is tested against the five real networks: 128 looks each, and 448 looks at two colours for each 8-colour network.</p>
    </>,
    properties: <>
      <FieldRow label="Sensor noise"><Slider ariaLabel="Sensor noise" value={cfg.noise} onChange={v => change({ noise: v })} min={0} max={0.4} step={0.01} /></FieldRow>
      <Checkbox label="Networks that saw only 5 colours in training" checked={cfg.five} onChange={() => change({ five: !cfg.five })} />
      <p className="lab-note">Noise {cfg.noise.toFixed(2)}. The networks were trained with sensor noise {data.trained_noise}; the Python test measured {data.noise_levels.join(", ")}. With the 5-colour networks, pick yellow, cyan or magenta to see a colour they never saw. Press “Keep looking” for 4 new looks a second, each with fresh noise.</p>
    </>,
    appearance: <p className="lab-note">The network shows the first colour passing through: 12 sensors, 16 hidden neurons, the code neurons. Blue is a positive value, red a negative one. Solid wires are +1, dashed wires are −1.</p>,
    code: `# 12 light sensors -> 16 hidden neurons (relu) -> the code neurons (labs/perceptron/ep08_colour_codes/colour_codes.py)
sensors = rgb @ MIX.T + noise * randn(12)              # each sensor: a fixed mix of red, green and blue light
hidden  = Universal(12, 16, out="relu")                # static layers of the universal neuron: weights -1 / 0 / +1
code    = Universal(16, n, out="step" or "band")       # "step": 0 / 1 (one per colour) · "band": -1 / 0 / +1 (shared)
out     = code(hidden(sensors))
# three codes, trained the same way:
#   one per colour   table = eye(colours)              the right neuron is on
#   shared, 3        table = rgb * 2 - 1               red = + - -, white = + + +
#   shared, 12       4 of 12 neurons not zero, at random
answer  = nearest(out, table)                          # the reader: the known pattern closest to the outputs
# two colours at once: each seen on its own, the two patterns added on one set of wires
wires   = (out_a + out_b).clamp(-1, 1)
answer  = nearest(wires, pair_table)                   # right only if no other pair is equally near`,
  };
}
