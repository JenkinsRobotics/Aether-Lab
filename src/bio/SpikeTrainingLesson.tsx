import { useEffect, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { SpikeScope, Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useBoxSize } from "../kit/useSafeFrame";
import { useTicker } from "../kit/useTicker";
import "./bio.css";
import { DIGITS, DT, HIDDEN, LISTEN, LISTEN_STEPS, OUT, PIXELS, Reader, SCALE, STEPS, read, score, shortestBest, winner, type Read } from "./spikeTraining";
import data from "./spikeTraining.json";

const M = data.measured, LAST = LISTEN.length - 1;
const heard = M.listen as Record<string, { right: number; tie_or_silent: number; synapse_events_per_digit: number }>;
const pct = (v: number, digits = 1) => `${(100 * v).toFixed(digits)}%`;
const big = (v: number) => Math.round(v).toLocaleString("en");
const ADDS = M.cost["BitNet-style additions per digit (non-zero weights)"];
/** Button names: the first digit of every label, then the extra ones the episode's run found hard. */
const NAMES = DIGITS.map((d, i) => DIGITS.findIndex(x => x.label === d.label) === i ? `${d.label}` : `${d.label}b`);
const AS_TRAINED = DIGITS.filter(d => d.as_trained === d.label).length;
type Part = "Pixels" | "Hidden" | "Outputs";

const SLIDES: Slide<Part>[] = [
  { title: "Can a spiking network be trained?", body: [
    "So far every weight of a spiking neuron was set by hand. Here the weights are learned.",
    `A first try, with one neuron and the simple perceptron rule: it learned ${M.gates_learned} of the ${M.gates} two-input gates, in at most ${M.most_corrections} corrections. It did not learn XOR or XNOR.` ] },
  { title: "Measure the membrane first", focus: "Hidden", body: [
    "For a whole network, the trick is to measure the membrane once: how fast does it fire for each steady input current?",
    `Below a current of ${data.onset.toFixed(1)} it is silent. Above that, more current means faster firing. That curve is in the Inspector.` ] },
  { title: "Train on the curve", focus: "Hidden", body: [
    `Then an ordinary network is trained, 784 pixels to ${HIDDEN} hidden neurons to 10 outputs, with weights of −1, 0 or +1. Every activity in it is a frequency, and a neuron's output frequency is read off the measured curve.`,
    `Trained this way it reads ${pct(M.as_trained, 2)} of 10,000 test digits. Its plain twin, with no membrane at all, reads ${pct(M.static, 2)}.` ] },
  { title: "Then run it on real spikes", focus: "Pixels", body: [
    `Now the trained weights go onto real spiking membranes. Each pixel becomes a spike train: white is ${data.max_hz} Hz, black is silent. The answer is the output neuron that fires most.`,
    `It gets better the longer you listen. On the first ${big(M.n_test)} test digits: ${pct(heard[LISTEN[0]].right)} right after ${LISTEN[0]} ms, ${pct(heard["50"].right)} after 50 ms, ${pct(heard[LISTEN[LAST]].right)} after ${LISTEN[LAST]} ms.` ] },
  { title: "The first spike is already an answer", focus: "Outputs", body: [
    `Or do not count at all: take the first output neuron to spike. That was right for ${pct(M.first_spike.right_of_all)} of the digits, after a median of ${M.first_spike.median_ms} ms.`,
    `The cost: the plain network needs ${big(ADDS)} additions per digit. The spiking one runs ${big(M.cost.membrane_steps_per_digit)} membrane steps to listen for ${LISTEN[LAST]} ms.` ] },
  { title: "Now try it", body: [
    "Pick a digit and press play. Watch the pixels spike, the hidden neurons answer, and the output neurons race.",
    "Choose how long to listen, and whether the answer is the first spike or the most spikes. Then take the challenge." ] },
];

const css = (el: Element, name: string) => getComputedStyle(el).getPropertyValue(name).trim();
/** The network reading: the digit's pixels flashing as they spike, the 64 hidden neurons, the 10 output neurons. */
function ReadingView({ px, pixels, hidden, out, count, answer, focus, frame }: {
  px: number[]; pixels: Float32Array; hidden: Float32Array; out: Float32Array; count: ArrayLike<number>; answer: number; focus?: Part; frame: number;
}) {
  const ref = useRef<HTMLCanvasElement>(null);
  const boxSize = useBoxSize(ref);
  useEffect(() => {
    const cv = ref.current!, box = cv.parentElement!, w = box.clientWidth, h = box.clientHeight, dpr = devicePixelRatio || 1;
    if (!w || !h) return;
    cv.width = w * dpr; cv.height = h * dpr; cv.style.width = `${w}px`; cv.style.height = `${h}px`;
    const ctx = cv.getContext("2d")!;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const pos = css(cv, "--aether-color-accent"), dim = css(cv, "--aether-color-text-dim"), line = css(cv, "--aether-color-border"), ok = css(cv, "--aether-color-ok");
    ctx.font = `11px ${css(cv, "--aether-font-family")}`; ctx.textBaseline = "middle"; ctx.textAlign = "center";
    const lit = (part: Part) => { ctx.globalAlpha = !focus || focus === part ? 1 : 0.3; return ctx.globalAlpha; };
    const top = 24, size = Math.max(40, Math.min(h - top - 8, w * 0.36)), cell = size / 28, x0 = w * 0.03, y0 = top + (h - top - size) / 2;
    let a = lit("Pixels");
    ctx.fillStyle = dim; ctx.fillText("Pixels", x0 + size / 2, 10);
    ctx.strokeStyle = line; ctx.strokeRect(x0 - 0.5, y0 - 0.5, size + 1, size + 1);
    for (let i = 0; i < PIXELS; i++) {
      if (!px[i]) continue;
      const x = x0 + (i % 28) * cell, y = y0 + Math.floor(i / 28) * cell;
      ctx.globalAlpha = a * 0.5 * px[i] / 255; ctx.fillStyle = dim; ctx.fillRect(x, y, cell, cell);
      if (pixels[i] > 0.02) { ctx.globalAlpha = a * pixels[i]; ctx.fillStyle = pos; ctx.fillRect(x, y, cell, cell); }
    }
    a = lit("Hidden");
    const side = Math.sqrt(HIDDEN), g = Math.min(size, w * 0.24), hx = w * 0.56 - g / 2, hy = top + (h - top - g) / 2, step = g / side, r = Math.max(2, step * 0.36);
    ctx.fillStyle = dim; ctx.fillText(`${HIDDEN} hidden`, hx + g / 2, 10);
    for (let j = 0; j < HIDDEN; j++) {
      const x = hx + (j % side + 0.5) * step, y = hy + (Math.floor(j / side) + 0.5) * step;
      ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI);
      ctx.globalAlpha = a; ctx.strokeStyle = dim; ctx.lineWidth = 1; ctx.stroke();
      if (hidden[j] > 0.02) { ctx.globalAlpha = a * hidden[j]; ctx.fillStyle = pos; ctx.fill(); }
    }
    a = lit("Outputs");
    const ox = w * 0.78, rowH = (h - top - 8) / OUT, ro = Math.max(4, Math.min(9, rowH * 0.36)), most = Math.max(1, ...Array.from(count)), barW = Math.max(4, w * 0.97 - ox - 58);
    ctx.fillStyle = dim; ctx.fillText("Outputs", ox + (w * 0.97 - ox) / 2, 10);
    for (let o = 0; o < OUT; o++) {
      const y = top + (o + 0.5) * rowH;
      ctx.globalAlpha = a; ctx.fillStyle = o === answer ? ok : dim; ctx.fillText(`${o}`, ox, y);
      ctx.beginPath(); ctx.arc(ox + 18, y, ro, 0, 2 * Math.PI); ctx.strokeStyle = o === answer ? ok : dim; ctx.lineWidth = o === answer ? 2 : 1; ctx.stroke();
      if (out[o] > 0.02) { ctx.globalAlpha = a * out[o]; ctx.fillStyle = pos; ctx.fill(); }
      ctx.globalAlpha = a * 0.8; ctx.fillStyle = o === answer ? ok : pos; ctx.fillRect(ox + 34, y - 3, barW * count[o] / most, 6);
      if (count[o]) { ctx.globalAlpha = a; ctx.fillStyle = dim; ctx.textAlign = "left"; ctx.fillText(`${count[o]}`, ox + 38 + barW * count[o] / most, y); ctx.textAlign = "center"; }
    }
    ctx.globalAlpha = 1;
  }, [px, pixels, hidden, out, count, answer, focus, frame, boxSize]);
  return <canvas ref={ref} className="lab-network" style={{ cursor: "default" }} role="img" aria-label="Pixels spiking, hidden neurons and output neurons firing" />;
}

const make = (at: number) => ({
  at, reader: new Reader(DIGITS[at]), history: new History(),
  lastPx: new Float64Array(PIXELS).fill(-1e9), lastHidden: new Float64Array(HIDDEN).fill(-1e9), lastOut: new Float64Array(OUT).fill(-1e9),
  ticks: Array.from({ length: OUT }, () => new Trace(STEPS)), volts: new Trace(STEPS), hiddenSpikes: 0,
  glowPx: new Float32Array(PIXELS), glowHidden: new Float32Array(HIDDEN), glowOut: new Float32Array(OUT),
});
type Mode = "first" | "count";

/** Bio-Perceptron, episode 6 - training a spiking network: digits read from spike trains by a trained network. */
export function useSpikeTrainingLesson(): LessonView {
  const sim = useRef<ReturnType<typeof make>>(undefined);
  const [at, setAt] = useState(0);
  const [li, setLi] = useState(LISTEN.indexOf(50));
  const [mode, setMode] = useState<Mode>("count");
  const [perFrame, setPerFrame] = useState(5);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [reads, setReads] = useState<Read[]>();
  const [tried, setTried] = useState<number[]>([]);
  const live = useRef({ li, perFrame });
  live.current = { li, perFrame };
  if (!sim.current || sim.current.at !== at) sim.current = make(at);
  const s = sim.current, r = s.reader, digit = DIGITS[at];

  const tick = () => {
    const { li, perFrame } = live.current, stop = LISTEN_STEPS[li];
    for (let k = 0; k < perFrame && r.t < stop; k++) {
      r.step();
      const now = r.ms;
      for (let a = 0; a < r.pixels.length; a++) if (r.x[a]) s.lastPx[r.pixels[a]] = now;
      for (let j = 0; j < HIDDEN; j++) if (r.hidden.up[j]) { s.lastHidden[j] = now; s.hiddenSpikes++; }
      for (let o = 0; o < OUT; o++) { s.ticks[o].push(r.out.up[o]); if (r.out.up[o]) s.lastOut[o] = now; }
      s.volts.push(r.out.V[digit.label]);
    }
    s.history.push({ lead: Math.max(...r.count), events: r.events });
    if (r.t >= stop) setPlaying(false);                    // listened long enough: read the answer
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const reset = () => { sim.current = make(at); setFrame(f => f + 1); };
  const listen = (i: number) => { setLi(i); if (reads) setTried(t => t.includes(i) ? t : [...t, i]); };
  const readAll = () => { setReads(DIGITS.map(read)); setTried([li]); };

  const now = r.ms, stop = LISTEN_STEPS[li], reached = r.t >= stop;
  for (let i = 0; i < PIXELS; i++) s.glowPx[i] = glow(now - s.lastPx[i], 1.5);
  for (let j = 0; j < HIDDEN; j++) s.glowHidden[j] = glow(now - s.lastHidden[j], 3);
  for (let o = 0; o < OUT; o++) s.glowOut[o] = glow(now - s.lastOut[o], 3);
  const counted = reached ? winner(r.counts[li]) : -2;      // −2: still listening, −1: no clear winner
  const answer = mode === "first" ? r.firstWho : Math.max(counted, -1);
  const say = (who: number) => who < 0 ? "no answer" : `${who}`;
  const verdict = (who: number) => who === digit.label ? <span className="lab-pos">right</span> : <span className="lab-neg">wrong</span>;
  const target = reads ? shortestBest(reads) : -1, all = reads ? tried.length === LISTEN.length : false;
  const passed = !!reads && all && li === target;
  const firstRight = reads ? reads.filter((x, i) => x.firstWho === DIGITS[i].label).length : 0;

  return {
    passed,
    group: { id: "spike-training", label: "Spiking digits", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Show the digit again from the start", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { if (reached && !playing) reset(); setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (!reads) return `Open the Challenge page and press “Read all ${DIGITS.length} digits”.`;
        if (passed) return `Passed: listening for ${LISTEN[li]} ms reads ${score(reads, li)} of ${DIGITS.length} digits, as many as any longer time, and no shorter time does.`;
        if (!all) return `${tried.length} of ${LISTEN.length} listening times tried. Move “Listen for” (Properties) through every setting and watch the table.`;
        const here = score(reads, li), best = score(reads, target);
        return here < best ? `Listening for ${LISTEN[li]} ms reads ${here} of ${DIGITS.length}. A longer time reads more.` : `Listening for ${LISTEN[li]} ms reads ${here} of ${DIGITS.length}, but a shorter time reads just as many. Find the shortest.`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Training a spiking network</h2>}
        <div className="bio-row">
          <Button primary onClick={() => { if (reached && !playing) reset(); setPlaying(p => !p); }}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">{DIGITS.map((d, i) => <Button key={d.index} primary={i === at} onClick={() => setAt(i)}>{NAMES[i]}</Button>)}</div>
        <div className="bio-row">
          <Button primary={mode === "count"} onClick={() => setMode("count")}>Most spikes</Button>
          <Button primary={mode === "first"} onClick={() => setMode("first")}>First spike</Button>
        </div>
        <span className="lab-guess">this is a <b>{digit.label}</b> · the network says <b>{mode === "count" && !reached ? "…" : say(answer)}</b> {(mode === "first" ? r.firstWho >= 0 : reached) && verdict(answer)}</span>
        <span className="lab-readout">{now.toFixed(1)} of {LISTEN[li]} ms</span>
        <span className="lab-dim">First spike: {r.firstWho < 0 ? "none yet" : `neuron ${r.firstWho} at ${r.firstMs.toFixed(1)} ms`}. Most spikes after {LISTEN[li]} ms: {!reached ? "still listening" : counted < 0 ? "no clear winner" : `neuron ${counted}`}.</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? `Passed: ${LISTEN[li]} ms is the shortest listening time that reads as many of these digits as the best one.`
            : `Read all ${DIGITS.length} digits from spikes. Then find the shortest listening time at which counting spikes reads as many digits as it ever does. Try every listening time.`}</span>
          <div className="bio-row"><Button primary onClick={readAll}>Read all {DIGITS.length} digits</Button></div>
          {reads && <table className="bio-table"><thead><tr><th>Listen for</th><th>Most spikes: right</th></tr></thead><tbody>
            {LISTEN.map((t, i) => tried.includes(i) && <tr key={t}><td>{t} ms</td><td>{score(reads, i)} of {DIGITS.length}</td></tr>)}
          </tbody></table>}
          {reads && <span className="lab-dim">First spike: {firstRight} of {DIGITS.length} right. As trained, on frequencies only (worked out in Python): {AS_TRAINED} of {DIGITS.length}. On all 10,000 test digits the plain network with no membrane reads {pct(M.static, 2)}; that network was not saved, so it cannot read these digits here.</span>}
        </div>}
        {notice}
      </section>
      <div className="bio-stage">
        <div className="lab-network-wrap"><ReadingView frame={frame} px={digit.px} pixels={s.glowPx} hidden={s.glowHidden} out={s.glowOut} count={r.count} answer={answer}
          focus={workspace === "learn" ? SLIDES[slide].focus : undefined} /></div>
        <SpikeScope className="bio-scope" frame={frame} height={40} rows={[
          ...s.ticks.map((trace, o) => ({ label: `output ${o}`, trace, kind: "ticks" as const, tone: o === digit.label ? "pos" as const : "dim" as const })),
          { label: `output ${digit.label} (the right one): voltage`, trace: s.volts, zero: -20 },
        ]} />
      </div>
    </>,
    inspector: <>
      <FieldRow label="Digit"><span>a {digit.label} (test digit {digit.index})</span></FieldRow>
      <FieldRow label="Listened"><span>{now.toFixed(1)} ms</span></FieldRow>
      <FieldRow label="First output spike"><span>{r.firstWho < 0 ? "none yet" : `${r.firstWho} at ${r.firstMs.toFixed(1)} ms`}</span></FieldRow>
      <FieldRow label="Output spikes so far"><span>{Array.from(r.count).join(" ")}</span></FieldRow>
      <FieldRow label="Hidden spikes so far"><span>{big(s.hiddenSpikes)}</span></FieldRow>
      <FieldRow label="Lit pixels"><span>{r.pixels.length} of {PIXELS}</span></FieldRow>
      <FieldRow label="Synapse events so far"><span>{big(r.events)}</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "the membrane's curve: frequency (Hz) against input current, −20 to 200", values: data.curve.hz },
        { label: "spikes of the leading output", values: s.history.get("lead"), lo: 0 },
        { label: "synapse events", values: s.history.get("events"), lo: 0 },
      ]} />
      <p className="lab-note">{HIDDEN + OUT} membranes and {PIXELS} spike trains. This is the episode's trained network, saved from Python; every weight is −1, 0 or +1 times one scale per layer ({SCALE.map(v => v.toFixed(3)).join(" and ")}). The page's copy is tested against the real run on each of these {DIGITS.length} digits: every hidden and output spike on the same step. A synapse event is one spike arriving at one synapse; the episode counted {big(heard[LISTEN[LAST]].synapse_events_per_digit)} per digit in {LISTEN[LAST]} ms.</p>
    </>,
    properties: <>
      <FieldRow label={`Listen for: ${LISTEN[li]} ms`}><Slider ariaLabel="Listen for" value={li} onChange={v => listen(Math.round(v))} min={0} max={LAST} step={1} /></FieldRow>
      <FieldRow label={`Speed of this page: ${(perFrame * DT).toFixed(1)} ms of neuron time per frame`}><Slider ariaLabel="Speed of this page" value={perFrame} onChange={v => setPerFrame(Math.round(v))} min={1} max={40} step={1} /></FieldRow>
      <p className="lab-note">The listening times are the episode's: {LISTEN.join(", ")} ms. Play runs to the chosen time and stops. On the first {big(M.n_test)} test digits the episode measured {pct(heard[LISTEN[li]].right)} right after {LISTEN[li]} ms, with no clear winner for {pct(heard[LISTEN[li]].tie_or_silent)}.</p>
    </>,
    appearance: <p className="lab-note">A pixel flashes when its spike train fires; brighter pixels fire more often. A neuron lights when it spikes. The bars count each output neuron's spikes, and the green one is the answer.</p>,
    code: `# Training a spiking network (labs/bio-perceptron/ep06_training/train_spiking.py)
# 1. train on frequencies: a neuron's output frequency = F(its mean input current), F = the membrane's measured curve
I1 = linear(x * MAX_HZ * k, trinary(W1), b1)            # k = TAU_S / 1000: a train at f Hz holds its synapse at f * k
I2 = linear(freq(I1) * k, trinary(W2), b2)              # weights -1 / 0 / +1 with one scale per layer
loss = cross_entropy(freq(I2) / 20, y)

# 2. run the trained weights on the real membrane, on spike trains
for t in range(int(ms / DT)):
    x = pixel_train_spikes(t)                           # brightness = frequency; white = 200 Hz
    s0 = s0 * fade + x                                  # synapses: a spike adds, the level fades
    V1, n1 = CELL.step(V1, n1, s0 @ W1.T + b1, DT, "exp2")      # 64 hidden membranes -> spikes z1
    s1 = s1 * fade + z1
    V2, n2 = CELL.step(V2, n2, s1 @ W2.T + b2, DT, "exp2")      # 10 output membranes -> spikes z2
    count += z2                                         # the answer: the output that fired most ...
    # ... or the first output neuron to spike`,
  };
}
