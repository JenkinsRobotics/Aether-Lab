import { useRef, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Rate, glow } from "../kit/bio";
import { History, Scope } from "../kit/Scope";
import { Trace } from "../kit/SpikeScope";
import { Slides, type Slide } from "../kit/Slides";
import { useTicker } from "../kit/useTicker";
import { Stage, hz } from "./Stage";
import { DT, KINDS, MEASURE_MS, SETTLE_MS, STRENGTHS, Sync, inStep, measure, sameBeat, type Reading, type Third } from "./bioSync";
import data from "./bioSync.json";

const A = ["a1", "a2", "a3", "a4"], B = ["b1", "b2", "b3", "b4"], NODES = [...A, ...B, "third"];
const range = (v: number[]) => { const lo = Math.round(Math.min(...v)), hi = Math.round(Math.max(...v)); return lo === hi ? `${lo}` : `${lo} to ${hi}`; };
const pct = (v: number) => `${Math.round(100 * v)}%`;
// The episode's four third networks, and what it measured for each (results.json).
const [BETWEEN, FASTER, SLOWER, HUB] = KINDS;
const FREE = BETWEEN.runs[0], strongest = (k: typeof KINDS[number]) => k.runs[k.runs.length - 1];
const LOCKS = FASTER.runs.find(r => r.together > 0.99)!;
const SHORT: Record<string, string> = { [BETWEEN.name]: "Pacemaker between", [FASTER.name]: "Pacemaker faster", [SLOWER.name]: "Pacemaker −1, slower", [HUB.name]: "Hub" };

const SLIDES: Slide[] = [
  { title: "Two networks that drift", focus: "Network A", body: [
    `Network A is four spiking neurons firing at ${range(FREE.A_hz)} Hz. Network B is four more at ${range(FREE.B_hz)} Hz. They are not connected, so their spikes drift past each other.`,
    `“Together” is the share of A's spikes that have a spike from B within ${data.together_ms} ms. Unconnected, it was ${pct(FREE.together)}: no better than chance (${pct(FREE.chance)}).` ] },
  { title: "A spike restarts the membrane", focus: "Third network", body: [
    "After every spike a membrane starts again from the bottom and climbs towards its next spike.",
    "A pulse that arrives just before it would fire makes it fire now. So a third neuron with its own beat, a pacemaker, can pull a network's timing along. Can it pull two networks into step?" ] },
  { title: "A faster pacemaker pulls both", focus: "Third network", body: [
    `Measured on the real neurons: a +1 pacemaker at ${Math.round(LOCKS.third_hz)} Hz, faster than both networks. From synapse strength ${LOCKS.strength}, all eight neurons fired at ${range([...LOCKS.A_hz, ...LOCKS.B_hz])} Hz and together was ${pct(LOCKS.together)}.`,
    "Every neuron is made to fire a little sooner on every beat, so every neuron fires on the pacemaker's beat." ] },
  { title: "A +1 synapse can only pull up", focus: "Third network", body: [
    `A +1 pacemaker at ${Math.round(strongest(BETWEEN).third_hz)} Hz, between the two: at its strongest, A locked to ${range(strongest(BETWEEN).A_hz)} Hz, but B ran at ${range(strongest(BETWEEN).B_hz)} Hz. Together: ${pct(strongest(BETWEEN).together)}.`,
    "A +1 synapse can only make a neuron fire sooner. It cannot slow B down to a beat that is slower than B's own." ] },
  { title: "One frequency is not one moment", focus: "Third network", body: [
    `A −1 pacemaker at ${Math.round(strongest(SLOWER).third_hz)} Hz, slower than both: at its strongest both networks fired at ${range([...strongest(SLOWER).A_hz, ...strongest(SLOWER).B_hz])} Hz, but together was ${pct(strongest(SLOWER).together)}. The same frequency, at different moments.`,
    `A hub, one neuron that listens to both networks and sends back to both, did not lock them: A ${range(strongest(HUB).A_hz)} Hz, B ${range(strongest(HUB).B_hz)} Hz, together ${pct(strongest(HUB).together)}.` ] },
  { title: "Now try it", body: [
    "Press play, then connect the third network. Change its sign, its own current (that sets its beat) and the synapse strength.",
    `Each setting is measured as in the episode: ${SETTLE_MS} ms to settle, then ${MEASURE_MS} ms. In the challenge, get both networks firing together.` ] },
];

const SIZE = 1600;                                           // steps the strips show: 80 ms
const make = () => ({
  net: new Sync(), up: NODES.map(() => [] as number[]), from: 0, measured: false, connected: false,
  ticks: NODES.map(() => new Trace(SIZE)), volts: [new Trace(SIZE), new Trace(SIZE)], last: NODES.map(() => -1e9),
  third: new Rate(), history: new History(),
});
type Taken = Reading & { label: string };
const label = (t: Third) => `${t.hub ? "hub" : "pacemaker"} ${t.w > 0 ? "+1" : "−1"}, own current ${t.own}, strength ${t.q}`;

/** Bio-Perceptron, episode 8 - spiking sync: can a third network pull two others into step? */
export function useBioSyncLesson(): LessonView {
  const sim = useRef<ReturnType<typeof make>>(undefined);
  const [third, setThird] = useState<Third>({ own: BETWEEN.own, w: BETWEEN.w, hub: BETWEEN.hub, q: 16 });
  const [on, setOn] = useState(false);
  const [perFrame, setPerFrame] = useState(40);
  const [playing, setPlaying] = useState(false);
  const [frame, setFrame] = useState(0);
  const [slide, setSlide] = useState(0);
  const [taken, setTaken] = useState<Taken[]>([]);
  const live = useRef({ third, on, perFrame });
  live.current = { third, on, perFrame };
  const s = (sim.current ??= make());

  /** Something changed: the measurement starts again from this moment. */
  const restart = () => { s.up = NODES.map(() => []); s.from = s.net.t; s.measured = false; };
  const tick = () => {
    const { third, on, perFrame } = live.current, net = s.net;
    if (s.connected !== on) { s.connected = on; restart(); }
    for (let k = 0; k < perFrame; k++) {
      const t = net.t, fired = net.step(third, on), now = net.ms;
      for (let i = 0; i < 9; i++) {
        const up = fired ? net.body.up[i] : 0;
        s.ticks[i].push(up);
        if (up) { s.up[i].push(t); s.last[i] = now; if (i === 8) s.third.mark(now); }
      }
      s.volts[0].push(net.body.V[0]); s.volts[1].push(net.body.V[4]);
    }
    const settle = Math.trunc(SETTLE_MS / DT), span = Math.trunc(MEASURE_MS / DT);
    const recent = measure(s.up, Math.max(s.from, net.t - 4000), net.t);
    s.history.push({ a: recent.hz[0], b: recent.hz[4], together: recent.together });
    if (on && !s.measured && net.t >= s.from + settle + span) {         // the episode's measurement, from the last change
      s.measured = true;
      const mine = { ...measure(s.up, s.from + settle, s.from + settle + span), label: label(third) };
      setTaken(list => [...list.filter(x => x.label !== mine.label), mine].slice(-5));
    }
    if (net.t - s.from > 8000) { const cut = net.t - 6000; s.up = s.up.map(u => u.filter(t => t >= cut || t < s.from + settle + span)); }
  };
  useTicker(playing, 60, tick, () => setFrame(f => f + 1));
  const change = (patch: Partial<Third>) => { setThird(t => ({ ...t, ...patch })); restart(); setFrame(f => f + 1); };
  const reset = () => { sim.current = make(); setFrame(f => f + 1); };

  const net = s.net, now = net.ms, recent = measure(s.up, Math.max(s.from, net.t - 4000), Math.max(net.t, s.from + 1));
  const win = taken.find(inStep), passed = !!win;
  const since = (net.t - s.from) * DT, total = SETTLE_MS + MEASURE_MS;
  const values = Object.fromEntries(NODES.map((n, i) => [n, glow(now - s.last[i], 2)]));
  const wires = !on ? [] : [...[...A, ...B].map(to => ({ from: "third", to, weight: third.w })), ...(third.hub ? [...A, ...B].map(from => ({ from, to: "third", weight: 1 })) : [])];
  const status = !on ? "the third network is not connected" : s.measured ? "measured; change something for the next one" : `measuring: ${Math.min(total, Math.round(since))} of ${total} ms`;

  return {
    passed,
    group: { id: "bio-sync", label: "Spiking sync", tools: [
      { id: "play", label: playing ? "Pause" : "Play", icon: <AetherIcon name={playing ? "pause" : "play"} /> },
      { id: "step", label: "One frame", icon: <AetherIcon name="step" /> },
      { id: "reset", label: "Start again from rest", icon: <AetherIcon name="refresh" /> },
    ] },
    run: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "step") { setPlaying(false); tick(); setFrame(f => f + 1); return ""; }
      if (id === "reset") { reset(); return ""; }
      if (id === "check") {
        if (win) return `Passed: with “${win.label}” all eight neurons fired at ${range(win.hz.slice(0, 8))} Hz and ${pct(win.together)} of A's spikes came together with B's.`;
        const last = taken[taken.length - 1];
        return !last ? `Nothing measured yet. Press play, tick “Third network connected”, and leave the settings alone for ${total} ms.`
          : !sameBeat(last) ? `Not locked: A fired at ${range(last.hz.slice(0, 4))} Hz and B at ${range(last.hz.slice(4, 8))} Hz. A +1 pacemaker can only make neurons fire sooner, so give it a beat faster than both networks, and enough strength.`
          : `One frequency (${range(last.hz.slice(0, 8))} Hz), but only ${pct(last.together)} together: the networks fire at different moments. Try +1 synapses and a pacemaker faster than both.`;
      }
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>Spiking sync</h2>}
        <div className="bio-row">
          <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Play"}</Button>
          <Button onClick={reset}>Reset</Button>
        </div>
        <div className="bio-row">{KINDS.map(k => <Button key={k.name} onClick={() => change({ own: k.own, w: k.w, hub: k.hub })}>{SHORT[k.name]}</Button>)}</div>
        <div className="lab-switches"><Checkbox label="Third network connected" checked={on} onChange={() => setOn(v => !v)} /></div>
        <span className="lab-guess">A <b>{range(recent.hz.slice(0, 4))} Hz</b> · B <b>{range(recent.hz.slice(4, 8))} Hz</b> · together <b>{pct(recent.together)}</b></span>
        <span className="lab-dim">{label(third)} · {status}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed: one frequency, and the two networks fire at the same moments."
            : `Lock both networks: all eight neurons at one frequency, and at least 90% of A's spikes within ${data.together_ms} ms of a spike from B. A setting is measured for ${MEASURE_MS} ms after ${SETTLE_MS} ms to settle.`}</span>
          {taken.length > 0 && <table className="bio-table"><thead><tr><th>Third network</th><th>A (Hz)</th><th>B (Hz)</th><th>Together</th><th>Chance</th></tr></thead><tbody>
            {taken.map(t => <tr key={t.label}><td>{t.label}</td><td>{range(t.hz.slice(0, 4))}</td><td>{range(t.hz.slice(4, 8))}</td><td>{pct(t.together)}</td><td>{pct(t.chance)}</td></tr>)}
          </tbody></table>}
          <span className="lab-dim">These rows are measured on this page while it runs. “Chance” is how often a spike would land near one of B's by luck.</span>
        </div>}
        {notice}
      </section>
      <Stage frame={frame} values={values} wires={wires} height={40} focus={workspace === "learn" ? SLIDES[slide].focus : undefined}
        labels={{ third: third.hub ? "hub" : `pacemaker ${hz(s.third.gapHz())}` }}
        columns={[{ title: "Network A", nodes: A }, { title: "Third network", nodes: ["third"] }, { title: "Network B", nodes: B }]}
        onPick={n => { if (n === "third") setOn(v => !v); }}
        rows={[
          ...A.map((_, i) => ({ label: i ? "" : "network A: spikes", trace: s.ticks[i], kind: "ticks" as const })),
          { label: "third network: spikes", trace: s.ticks[8], kind: "ticks", tone: "dim" },
          ...B.map((_, i) => ({ label: i ? "" : "network B: spikes", trace: s.ticks[4 + i], kind: "ticks" as const, tone: "neg" as const })),
          { label: "a1: voltage", trace: s.volts[0] }, { label: "b1: voltage", trace: s.volts[1], tone: "neg" },
        ]} />
    </>,
    inspector: <>
      <FieldRow label="Network A (last 200 ms)"><span>{range(recent.hz.slice(0, 4))} Hz</span></FieldRow>
      <FieldRow label="Network B (last 200 ms)"><span>{range(recent.hz.slice(4, 8))} Hz</span></FieldRow>
      <FieldRow label="Third network, from its last gap"><span>{hz(s.third.gapHz())}</span></FieldRow>
      <FieldRow label="Together"><span>{pct(recent.together)} (chance {pct(recent.chance)})</span></FieldRow>
      <FieldRow label="Since the last change"><span>{since.toFixed(0)} ms</span></FieldRow>
      <FieldRow label="Neuron time"><span>{now.toFixed(0)} ms</span></FieldRow>
      <Scope frame={frame} rows={[
        { label: "a1 (Hz)", values: s.history.get("a"), lo: 100, hi: 240 },
        { label: "b1 (Hz)", values: s.history.get("b"), lo: 100, hi: 240 },
        { label: "together (0 to 1)", values: s.history.get("together"), lo: 0, hi: 1 },
      ]} />
      <p className="lab-note">9 neurons. This page's copy is tested against the real networks: every spike on the same step for 1,400 ms with each of the episode's four third networks, and the episode's frequencies and “together” at every strength. One limit: the hub at strength 48 and above magnifies the last digit of the arithmetic, so there the page agrees with the episode's frequencies to within 2 spikes, not spike for spike.</p>
    </>,
    properties: <>
      <FieldRow label={`Third network's own current: ${third.own}`}><Slider ariaLabel="Third network's own current" value={third.own} onChange={v => change({ own: v })} min={0} max={40} step={0.5} /></FieldRow>
      <FieldRow label={`Synapse strength: ${third.q}`}><Slider ariaLabel="Synapse strength" value={third.q} onChange={v => change({ q: v })} min={0} max={STRENGTHS[STRENGTHS.length - 1]} step={4} /></FieldRow>
      <div className="lab-switches">
        <Checkbox label="−1 synapses" checked={third.w < 0} onChange={() => change({ w: -third.w })} />
        <Checkbox label="It also listens (hub)" checked={third.hub} onChange={() => change({ hub: !third.hub })} />
      </div>
      <FieldRow label={`Speed of this page: ${(perFrame * DT).toFixed(1)} ms of neuron time per frame`}><Slider ariaLabel="Speed of this page" value={perFrame} onChange={v => setPerFrame(Math.round(v))} min={5} max={120} step={5} /></FieldRow>
      <p className="lab-note">The third network's own current sets its beat: a pacemaker's frequency is shown under it once it fires. The episode's were {KINDS.filter(k => !k.hub).map(k => `${k.own} (${Math.round(k.runs[0].third_hz)} Hz)`).join(", ")}; its hub has no current of its own. The synapses fade over {data.tau_s} ms, so the moment of a spike is kept.</p>
    </>,
    appearance: <p className="lab-note">A neuron lights when it spikes. Solid wires are +1, dashed wires are −1; the wires appear when the third network is connected. Click the third network to connect or disconnect it.</p>,
    code: `# A third network pulls two others into step (labs/bio-perceptron/ep08_sync/sync.py)
DRIVE = [11.4, 11.7, 12.0, 12.3,  16.5, 17.0, 17.5, 18.0]     # network A (4 neurons), network B (4 neurons)
for t in range(T):
    I = cat([DRIVE, [own]])                # every neuron's own steady current; \`own\` sets the third network's beat
    I[:8] += on * w * q * s[8]             # the third network sends to A and B (w = +1 or -1, q = strength)
    if hub:
        I[8] += on * q * s[:8].sum() / 4   # ... and the hub listens to them (+1 each)
    V2, n = CELL.step(V, n, I, DT, "exp2")
    z = (V2 >= SPIKE_MV) & (V < SPIKE_MV)
    s = s * fade + z                       # a short synapse (1 ms), so the timing of a spike is kept
    V = V2

# together: the share of A's spikes that have a spike from B within 0.5 ms`,
  };
}
