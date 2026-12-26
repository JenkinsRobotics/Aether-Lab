import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { DT, LINES, LoopMemory, NAMES, PERIOD } from "./bioLoopMemory";
import { Random } from "./bioNoise";
import data from "./bioLoopMemory.json";

const PER_FRAME = 10;                                    // membrane steps per animation frame: one millisecond of neuron time
const P = data.part_a, CHECK_MS = P.stored[1];            // a write is judged 100 ms after it starts, as in the episode
const FULL = Math.round(P.write / (PERIOD * DT));         // spikes in the episode's 40 ms write
const WIRES = NAMES.flatMap((to, i) => data.wires.flatMap((from, w) => {
  const weight = data.W[i][w] || data.W_clear[i][w];
  return weight ? [{ from, to, weight }] : [];
}));
const SHORTEST = Math.min(...data.C.filter(c => c.set && c.cleared).map(c => c.spikes));
const NOISE = data.noise, LOUD = NOISE[NOISE.length - 1];
const ms = (v: number) => `${+v.toFixed(1)} ms`;

const SLIDES: Slide[] = [
  { title: "A bit that lives in a loop", focus: "Memory", body: [
    "Neuron M is wired to itself with weight +1. Once it fires, its own spikes come back as input and make it fire again.",
    "So M has two lasting states: silent, or firing round and round. That is one stored bit: 0 or 1." ] },
  { title: "One line writes, one line erases", focus: "Lines", body: [
    "A spike on the SET line (weight +1) pushes M over its threshold. The loop starts: the bit is 1.",
    `A spike on the CLEAR line (weight −1) pushes the other way. Its arm is stronger (${data.u_clear} units of current against ${data.u}), so it stops the loop: the bit is 0.` ] },
  { title: "Another layer reads the bit", focus: "Readers", body: [
    "Y and Z are two neurons of another layer. They listen to inputs A and B, and to M, all the time. Their weights never change.",
    "Y = A + B − M. While M is silent, Y fires for A OR B. While M fires, Y needs both: A AND B. Z needs A and M together, so it passes A only when the bit is 1." ] },
  { title: "What was measured", body: [
    `In Python on the real neurons: ${data.A.of} random writes in a row, rewrites included. ${data.A.right} of ${data.A.of} were fully right: M stored the bit, held it for ${P.episode} ms, and Y and Z answered all four inputs correctly.`,
    `Written once, the 1 was held for ${data.part_b.hold / 1000} s at ${hz(data.B.hz_while_1)} (longest gap ${ms(data.B.longest_gap_ms)}). After the erase: ${data.B.spikes_in_5s_after_clear} spikes in ${data.part_b.hold / 1000} s.`,
    `The shortest write that worked was ${SHORTEST} spike${SHORTEST > 1 ? "s" : ""}. That also means one stray spike on SET flips the bit.` ] },
  { title: "Now try it", body: [
    "Press play. Write a 1, switch A and B, and watch Y change from OR to AND. Then erase.",
    `Episode 10 added random current to every neuron. Up to noise level ${LOUD.s}, at least ${Math.min(...NOISE.map(n => n.right))} of ${data.A.of} writes were still right; the longest gap while holding a 1 grew from ${ms(NOISE[0].gap)} to ${ms(LOUD.gap)}. Turn the noise up and see.` ] },
];

type Written = { bit: number; spikes: number; stored: boolean };
const make = () => ({
  net: new LoopMemory(), rng: new Random(9), t: 0, x: new Uint8Array(4),
  burst: [{ left: 0, next: 0 }, { left: 0, next: 0 }],     // SET, CLEAR: spikes still to send, and the step of the next one
  held: [0, 0],                                            // A, B: the step of the next spike while the line is on
  pending: null as null | { bit: number; spikes: number; at: number },
  lines: LINES.map(() => new Trace()), volts: new Trace(), outs: NAMES.map(() => new Trace()),
  rate: NAMES.map(() => new Rate()), lastLine: [-1e9, -1e9, -1e9, -1e9], lastOut: [-1e9, -1e9, -1e9], history: new History(),
});

/** Bio-Perceptron, episode 9 - a spiking loop memory: one neuron wired to itself holds a bit that another layer reads. */
export function useBioLoopMemoryLesson(): LessonView {
  const [s] = useState(make);
  const [on, setOn] = useState([0, 0]);                    // inputs A, B
  const [spikes, setSpikes] = useState(FULL);
  const [noise, setNoise] = useState(0);
  const [log, setLog] = useState<Written[]>([]);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const live = useRef({ on, noise });
  live.current = { on, noise };

  const recent = (i: number, back = P.stored[1] - P.stored[0]) => s.rate[i].count(s.t * DT - back, s.t * DT);
  const tick = () => {
    const { on, noise } = live.current;
    for (let k = 0; k < PER_FRAME; k++) {
      const t = s.t, now = (t + 1) * DT;
      for (let i = 0; i < 2; i++) {
        const b = s.burst[i];
        s.x[i] = b.left > 0 && t >= b.next ? 1 : 0;
        if (s.x[i]) { b.left--; b.next = t + PERIOD; }
        s.x[2 + i] = on[i] && t >= s.held[i] ? 1 : 0;
        if (s.x[2 + i]) s.held[i] = t + PERIOD;
      }
      s.net.step(s.x, noise, s.rng);
      for (let i = 0; i < 4; i++) { s.lines[i].push(s.x[i]); if (s.x[i]) s.lastLine[i] = now; }
      s.volts.push(s.net.body.V[0]);
      for (let i = 0; i < 3; i++) { const up = s.net.body.up[i]; s.outs[i].push(up); if (up) { s.rate[i].mark(now); s.lastOut[i] = now; } }
      s.t++;
      const p = s.pending;
      if (p && (s.t - p.at) * DT >= CHECK_MS) {            // the episode's test: did M spike at least twice, 60 to 100 ms after the write began?
        const stored = (recent(0) >= 2 ? 1 : 0) === p.bit;
        s.pending = null;
        setLog(l => [...l, { bit: p.bit, spikes: p.spikes, stored }].slice(-6));
      }
    }
    s.history.push({ M: s.rate[0].hz(s.t * DT, 100), Y: s.rate[1].hz(s.t * DT, 100), Z: s.rate[2].hz(s.t * DT, 100) });
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const write = (bit: number) => {
    s.burst[bit ? 0 : 1] = { left: spikes, next: s.t };
    s.pending = { bit, spikes, at: s.t };
    setPlaying(true);
  };
  const toggle = (i: number) => { s.held[i] = s.t; setOn(o => o.map((v, k) => k === i ? 1 - v : v)); };
  const reset = () => {
    s.net.reset(); s.rng.reset(); s.t = 0; s.pending = null; s.burst.forEach(b => { b.left = 0; }); s.held = [0, 0];
    [...s.lines, s.volts, ...s.outs].forEach(t => t.clear()); s.rate.forEach(r => r.reset()); s.history.clear();
    s.lastLine.fill(-1e9); s.lastOut.fill(-1e9);
    setLog([]); setFrame(f => f + 1);
  };

  const now = s.t * DT, bit = recent(0) >= 2 ? 1 : 0, [a, b] = on;
  const yFires = recent(1) >= 2, zFires = recent(2) >= 2;
  // the challenge: three writes in a row of one spike each - write 1, erase, write 1 again - every one stored
  const single = log.filter(w => w.spikes === 1);
  const passed = log.some((_, i) => i >= 2 && [1, 0, 1].every((want, k) => { const w = log[i - 2 + k]; return w.bit === want && w.spikes === 1 && w.stored; }));
  const values: Record<string, number> = {};
  LINES.forEach((n, i) => { values[n] = glow(now - s.lastLine[i]); });
  NAMES.forEach((n, i) => { values[n] = glow(now - s.lastOut[i]); });

  return {
    passed,
    group: { id: "bio-loop-memory", label: "Loop memory", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One millisecond", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (passed) return "Passed: a single spike wrote the bit, a single spike erased it, and a single spike wrote it again.";
        if (spikes !== 1 && !single.length) return `Set “Spikes in one write” to 1 (it is ${spikes}). Then press Write 1, Write 0, Write 1, waiting ${CHECK_MS} ms after each.`;
        const last = log[log.length - 1];
        if (last && !last.stored) return `The last write of ${last.bit} did not hold: ${CHECK_MS} ms later M was ${last.bit ? "silent" : "still firing"}. Lower the noise, or try again.`;
        return `${single.length} single-spike write${single.length === 1 ? "" : "s"} judged so far. You need three in a row: write 1, write 0, write 1. Each is judged ${CHECK_MS} ms after it starts.`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A spiking loop memory</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">
          <Button primary onClick={() => write(1)}>Write 1</Button>
          <Button onClick={() => write(0)}>Write 0</Button>
        </div>
        <div className="lab-switches">{["A", "B"].map((n, i) => <Checkbox key={n} label={`Input ${n}`} checked={!!on[i]} onChange={() => toggle(i)} />)}</div>
        <span className="lab-guess">stored bit <b>{bit}</b> · Y <b>{yFires ? "fires" : "silent"}</b> · Z <b>{zFires ? "fires" : "silent"}</b></span>
        <span className="lab-dim">With the bit at {bit}, Y is “A {bit ? "AND" : "OR"} B” and should {(bit ? a & b : a | b) ? "fire" : "be silent"}. Z {bit ? "passes A" : "is switched off"} and should {bit && a ? "fire" : "be silent"}.</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: written, erased and written again, with a single spike each time."
            : `Set “Spikes in one write” to 1. Then write 1, write 0 and write 1 again. Each write is judged ${CHECK_MS} ms after it starts: is M firing, or silent?`}</span>
          {log.length > 0 && <table className="bio-table"><thead><tr><th>Write</th><th>Spikes</th><th>{CHECK_MS} ms later</th></tr></thead><tbody>
            {log.map((w, i) => <tr key={i}><td>{w.bit}</td><td>{w.spikes}</td><td className={w.stored ? "lab-pos" : "lab-neg"}>{w.stored ? "stored" : "not stored"}</td></tr>)}
          </tbody></table>}
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} focus={workspace === "learn" ? SLIDES[slide].focus : undefined} height={36}
        columns={[{ title: "Lines", nodes: [...LINES] }, { title: "Memory", nodes: ["M"] }, { title: "Readers", nodes: ["Y", "Z"] }]}
        wires={WIRES} labels={{ M: "M (wired to itself)", Y: `Y: A ${bit ? "AND" : "OR"} B`, Z: bit ? "Z: A" : "Z: off" }}
        onPick={n => { if (n === "SET") write(1); else if (n === "CLEAR") write(0); else if (n === "A") toggle(0); else if (n === "B") toggle(1); }}
        rows={[
          ...LINES.map((n, i) => ({ label: n, trace: s.lines[i], kind: "ticks" as const, tone: i === 1 ? "neg" as const : "dim" as const })),
          { label: "M: membrane voltage (line = −20 mV, a spike)", trace: s.volts, zero: -20 },
          { label: "Y: spikes", trace: s.outs[1], kind: "ticks" },
          { label: "Z: spikes", trace: s.outs[2], kind: "ticks" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Stored bit"><span>{bit}</span></FieldRow>
      {NAMES.map((n, i) => <FieldRow key={n} label={`${n} frequency (last 100 ms)`}><span>{hz(s.rate[i].hz(now, 100))}</span></FieldRow>)}
      <FieldRow label="Current into M"><span>{s.net.I[0].toFixed(1)}</span></FieldRow>
      <FieldRow label="M membrane voltage"><span>{s.net.body.V[0].toFixed(1)} mV</span></FieldRow>
      <FieldRow label="Time"><span>{now.toFixed(0)} ms</span></FieldRow>
      <Scope frame={frame} rows={NAMES.map(n => ({ label: `${n} (Hz)`, values: s.history.get(n), lo: 0, hi: 300 }))} />
      <p className="lab-note">Three neurons, wired by the episode's own script. This page's copy gives the episode's answer on all {data.A.of} writes, the {data.part_b.hold / 1000} s hold and the 1 to {data.C.length} spike writes (tested). Step for step it is tested against the real neurons over runs that hold a 1 for up to 400 ms. In a longer hold the loop's own feedback grows the last rounding digit, and after about a second its spikes land one step (0.1 ms) away from Python's.</p>
    </>,
    properties: <>
      <FieldRow label={`Spikes in one write: ${spikes}`}><Slider ariaLabel="Spikes in one write" value={spikes} onChange={v => setSpikes(Math.round(v))} min={1} max={FULL} step={1} /></FieldRow>
      <FieldRow label={`Membrane noise: ${noise.toFixed(1)}`}><Slider ariaLabel="Membrane noise" value={noise} onChange={setNoise} min={0} max={LOUD.s} step={0.5} /></FieldRow>
      <p className="lab-note">A write is a burst on SET or CLEAR, one spike every {PERIOD * DT} ms. The episode used {FULL} spikes ({P.write} ms). Noise is a random extra current on all three neurons; its level is its size averaged over 1 ms (a neuron starts firing at an input of {data.onset.toFixed(1)}). The page runs one millisecond of neuron time per frame.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Dashed wires have weight −1. Click SET or CLEAR to write, A or B to switch an input. M's wire to itself is not drawn.</p>,
    code: `# A looping neuron as rewritable memory (labs/bio-perceptron/ep09_loop_memory/loop_memory.py)
# wires: 0 SET, 1 CLEAR, 2 A, 3 B, 4 M, 5 Y, 6 Z.   rows: M, Y, Z
W = [[1, 0, 0, 0,  1, 0, 0],      # M listens to SET and to itself: the loop
     [0, 0, 1, 1, -1, 0, 0],      # Y = A + B - M:  OR while M is silent, AND while M fires
     [0, 0, 1, 0,  1, 0, 0]]      # Z = A + M, needs both: passes A only when the bit is 1
W_CLEAR = [[0, -1, 0, 0, 0, 0, 0], [0] * 7, [0] * 7]      # CLEAR pushes M down, through a stronger arm

for t in range(T):
    s = s * fade                                          # every synapse fades ...
    s = s + K * (1 - s) * cat([ext[t], z])                # ... and each spike fills a fraction of what is left
    V2, n = CELL.step(V, n, U * (W @ s) + U_CLEAR * (W_CLEAR @ s) + BIAS, DT, "exp2")
    z = (V2 >= SPIKE_MV) & (V < SPIKE_MV)                 # the spikes of M, Y, Z go back in on the next step
    V = V2`,
  };
}
