/** The evolution lab's title view (the run cards) and run view (one run's generations). No game is played here:
 *  these views only read the numbers the workers send, so several runs can evolve fast behind them.
 *  Their commands (add runs, pause, move between generations, watch a life) are in the tool bar's Evolution tab;
 *  what is here as well is what belongs to a card: open it, its own pause / stop / remove, picking in a chart,
 *  and the two actions nobody should have to look for: add a run, and watch the picked generation's life. */
import type { ReactNode } from "react";
import { AetherIcon, Button } from "@aether/ui";
import { LIFE } from "../worm/life";
import { type Kind, type Lab, type Run, type Settings, STATUS_WORD, bestYetGen, gensPerSecond, kindIndex, kindName, latest, neuronWord, synapseWord, totals } from "./labCore";

/** moves a snake lives if it never eats: the rules' starting health over the health lost per move */
export const STARVE = LIFE.rules.health / LIFE.rules.decay;
export const whole = (v: number) => Math.round(v).toLocaleString("en");
/** the top of a chart of moves lived: a round number above the best yet, never above the longest game allowed */
export const chartTop = (best: number, moveCap: number) => Math.min(moveCap, Math.max(Math.min(moveCap, 600), Math.ceil(best * 1.15 / 100) * 100));
const labTop = (lab: Lab, moveCap: number) => chartTop(Math.max(0, ...lab.runs.map(r => bestYetGen(r)?.best ?? 0)), moveCap);
const rate = (v: number) => v <= 0 ? "—" : v >= 10 ? v.toFixed(0) : v.toFixed(1);

/** the two badges of a kind: can synapses learn, do neurons hold charge */
export function KindBadges({ kind }: { kind: Kind }) {
  return <span className="evl-badges">
    <span className="evl-badge" title={kind.plastic ? "Plastic synapses: some sense-to-inter weights can change during a life" : "Fixed synapses: no weight changes during a life"}>
      <AetherIcon name={kind.plastic ? "pulse" : "stop"} />{synapseWord(kind)}</span>
    <span className="evl-badge" title={kind.capacitor ? "Capacitor neurons: each neuron holds charge, with its own evolved leak" : "No-leak neurons: charge follows the input at once, nothing is held"}>
      <AetherIcon name={kind.capacitor ? "waveform" : "bolt"} />{neuronWord(kind)}</span>
  </span>;
}

/** best moves lived over the generations, as a small line. The dashed line is a snake that never eats. */
function Sparkline({ run, top }: { run: Run; top: number }) {
  const h = run.history, n = run.settings.generations;
  const x = (i: number) => n === 1 ? 50 : 100 * i / (n - 1), y = (v: number) => 27 - 26 * Math.min(1, v / top);
  const line = h.map((g, i) => `${x(i).toFixed(2)},${y(g.best).toFixed(2)}`).join(" ");
  return <svg className="evl-spark" viewBox="0 0 100 28" preserveAspectRatio="none" role="img"
    aria-label={h.length ? `Best moves lived over ${h.length} generations, now ${whole(h[h.length - 1].best)}` : "No generation played yet"}>
    {STARVE < top && <line className="evl-spark-floor" x1="0" x2="100" y1={y(STARVE)} y2={y(STARVE)} />}
    {h.length > 1 && <polygon className="evl-spark-fill" points={`0,28 ${line} ${x(h.length - 1).toFixed(2)},28`} />}
    {h.length > 1 && <polyline className="evl-spark-line" points={line} />}
    {h.length === 1 && <line className="evl-spark-line" x1="0" x2="1.5" y1={y(h[0].best)} y2={y(h[0].best)} />}
  </svg>;
}

function Ring({ done, total }: { done: number; total: number }) {
  const r = 17, around = 2 * Math.PI * r, part = total ? Math.min(1, done / total) : 0;
  return <svg className="evl-ring" viewBox="0 0 44 44" role="img" aria-label={`Generation ${done} of ${total}`}>
    <circle className="evl-ring-track" cx="22" cy="22" r={r} />
    <circle className="evl-ring-fill" cx="22" cy="22" r={r} strokeDasharray={`${(around * part).toFixed(2)} ${around.toFixed(2)}`} transform="rotate(-90 22 22)" />
    <text x="22" y="22">{Math.floor(100 * part)}%</text>
  </svg>;
}

const Stat = ({ label, value, strong }: { label: string; value: ReactNode; strong?: boolean }) =>
  <span className="evl-stat" data-strong={strong}><b>{value}</b><small>{label}</small></span>;

function RunCard({ run, lab, onOpen }: { run: Run; lab: Lab; onOpen: () => void }) {
  const last = latest(run), top = bestYetGen(run), s = run.settings, live = run.status === "evolving" || run.status === "queued";
  return <article className="evl-card" data-status={run.status} data-kind={kindIndex(s)}>
    <button type="button" className="evl-card-main" onClick={onOpen} aria-label={`Open run ${run.name}: ${kindName(s)}, generation ${run.history.length} of ${s.generations}, ${STATUS_WORD[run.status]}`}>
      <span className="evl-card-head">
        <Ring done={run.history.length} total={s.generations} />
        <span className="evl-card-title"><strong>{run.name}</strong><span className="evl-chip" data-status={run.status}>{STATUS_WORD[run.status]}</span></span>
      </span>
      <KindBadges kind={s} />
      <span className="evl-stats">
        <Stat strong label="best now" value={last ? whole(last.best) : "—"} />
        <Stat label="best yet" value={top ? whole(top.best) : "—"} />
        <Stat label="average" value={last ? whole(last.average) : "—"} />
      </span>
      <span className="evl-unit">moves lived</span>
      <Sparkline run={run} top={labTop(lab, s.moveCap)} />
      <span className="evl-card-foot">
        <span>Generation <b>{run.history.length}</b> of {s.generations}</span>
        <span title="Generations per second, measured over the last generations played">{run.status === "evolving" && last ? `${rate(gensPerSecond(run))} gen/s` : run.error ? "see the run" : `seed ${s.seed}`}</span>
      </span>
    </button>
    <span className="evl-card-actions">
      {live && <Button appearance="flat" onClick={() => lab.pause(run.id)} title="Pause this run"><AetherIcon name="pause" /></Button>}
      {run.status === "paused" && <Button appearance="flat" onClick={() => lab.resume(run.id)} title="Resume this run"><AetherIcon name="play" /></Button>}
      {(live || run.status === "paused") && <Button appearance="flat" onClick={() => lab.stop(run.id)} title="Stop this run for good and keep what it has played"><AetherIcon name="stop" /></Button>}
      <Button appearance="flat" onClick={() => lab.remove(run.id)} title="Remove this run and its history"><AetherIcon name="close-circle" /></Button>
    </span>
  </article>;
}

/** The title view: the lab's totals, one card per run, and the card that adds runs. */
export function TitleView({ lab, defaults, onOpen, onAdd }: { lab: Lab; defaults: Settings; onOpen: (id: number) => void;
  onAdd: (what: "four" | "one" | "quick") => void }) {
  const t = totals(lab.runs), paused = lab.runs.filter(r => r.status === "paused").length;
  if (!lab.runs.length) return <div className="evl-empty">
    <span className="evl-empty-art" aria-hidden="true">{[0, 1, 2, 3].map(k => <i key={k} data-kind={k} />)}</span>
    <h2>Four kinds of brain. Which lives longest?</h2>
    <p>Start one evolution of each kind. They run side by side, in the background, while you look around. Nothing is decided in advance: the numbers on the cards are measured here, as the runs play.</p>
    <span className="evl-empty-actions">
      <Button primary onClick={() => onAdd("four")}>Start the four-kind comparison</Button>
      <Button onClick={() => onAdd("quick")}>Quick look: 30 generations each</Button>
    </span>
    <small>{whole(defaults.population)} snakes per generation, {defaults.games} games each, {defaults.generations} generations. Change these under Properties. The same commands, and one run of a single kind ({kindName(defaults).toLowerCase()}), are in the Evolution tab of the tool bar.</small>
  </div>;
  return <>
    <div className="evl-totals" role="group" aria-label="The lab in total">
      <Stat strong label={`of ${t.runs} runs evolving`} value={t.evolving} />
      <Stat label="generations done" value={whole(t.generations)} />
      <Stat label="moves simulated per second" value={t.movesPerSecond ? whole(t.movesPerSecond) : "—"} />
      <Stat label="generations per second, all runs" value={rate(t.gensPerSecond)} />
      <span className="evl-totals-note">{t.queued ? `${t.queued} waiting for a free place. ` : ""}{paused ? `${paused} paused. ` : ""}Up to {lab.cap} run{lab.cap === 1 ? "" : "s"} at once on this computer.</span>
    </div>
    <div className="evl-grid">
      {lab.runs.map(run => <RunCard key={run.id} run={run} lab={lab} onOpen={() => onOpen(run.id)} />)}
      <section className="evl-add" aria-label="Add a run">
        <strong>Add run</strong>
        <Button primary onClick={() => onAdd("one")}><AetherIcon name="bolt" /> One run: {kindName(defaults).toLowerCase()}</Button>
        <Button onClick={() => onAdd("four")}><AetherIcon name="layers" /> All four kinds</Button>
        <small>Seed {defaults.seed}, {whole(defaults.population)} snakes, {defaults.generations} generations. Change these under Properties.</small>
      </section>
    </div>
  </>;
}

/** best and average moves lived, one point per generation; click to pick a generation */
function GenChart({ run, picked, onPick }: { run: Run; picked: number; onPick: (generation: number) => void }) {
  const h = run.history, n = Math.max(2, run.settings.generations), top = chartTop(bestYetGen(run)?.best ?? 0, run.settings.moveCap);
  const W = 640, H = 220, L = 46, R = 14, T = 16, B = 26;
  const x = (g: number) => L + (W - L - R) * (g - 1) / (n - 1), y = (v: number) => H - B - (H - T - B) * Math.min(1, v / top);
  const pts = (key: "best" | "average") => h.map(g => `${x(g.generation).toFixed(1)},${y(g[key]).toFixed(1)}`).join(" ");
  const at = h[picked - 1];
  return <svg className="evl-chart" viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Best and average moves lived over ${h.length} generations`}
    onClick={e => {
      const box = e.currentTarget.getBoundingClientRect(), g = Math.round(1 + ((e.clientX - box.left) / box.width * W - L) / (W - L - R) * (n - 1));
      if (h.length) onPick(Math.min(h.length, Math.max(1, g)));
    }}>
    {[0, top / 2, top].map(v => <g key={v}><line className="evl-chart-grid" x1={L} x2={W - R} y1={y(v)} y2={y(v)} /><text className="evl-chart-tick" x={L - 8} y={y(v)} textAnchor="end">{whole(v)}</text></g>)}
    {STARVE < top && <><line className="evl-chart-floor" x1={L} x2={W - R} y1={y(STARVE)} y2={y(STARVE)} /><text className="evl-chart-tick" x={W - R} y={y(STARVE) - 7} textAnchor="end">never eats: {whole(STARVE)}</text></>}
    {[1, Math.round(n / 2), n].map(g => <text key={g} className="evl-chart-tick" x={x(g)} y={H - 8} textAnchor="middle">{g}</text>)}
    <polyline className="evl-chart-average" points={pts("average")} />
    <polyline className="evl-chart-best" points={pts("best")} />
    {at && <><line className="evl-chart-pick" x1={x(picked)} x2={x(picked)} y1={T} y2={H - B} /><circle className="evl-chart-dot" cx={x(picked)} cy={y(at.best)} r="4.5" /></>}
  </svg>;
}

/** The run view: one run, generation by generation. */
export function RunView({ run, picked, following, game, onPick, onGame, onWatch, onBack }: { run: Run; picked: number; following: boolean; game: number;
  onPick: (generation: number | null) => void; onGame: (k: number) => void; onWatch: () => void; onBack?: () => void }) {
  const s = run.settings, h = run.history, gen = h[picked - 1], top = bestYetGen(run);
  return <div className="evl-run" data-kind={kindIndex(s)}>
    <div className="evl-run-head">
      {onBack && <Button onClick={onBack}><AetherIcon name="chevron-left" /> All runs</Button>}
      <span className="evl-card-title"><strong>{run.name}</strong><KindBadges kind={s} /></span>
      <span className="evl-chip" data-status={run.status}>{STATUS_WORD[run.status]}</span>
      <span className="evl-run-progress">Generation <b>{h.length}</b> of {s.generations}{run.status === "evolving" && h.length ? ` · ${rate(gensPerSecond(run))} gen/s` : ""}</span>
      {gen && <Button primary onClick={onWatch}><AetherIcon name="play" /> Watch this life</Button>}
    </div>
    {run.error && <p className="evl-error">This run failed: {run.error}</p>}
    <div className="evl-run-body">
      <div className="evl-run-main">
        <div className="evl-legend"><span data-line="best">best snake</span><span data-line="average">average of all {whole(s.population)} snakes</span><span className="lab-dim">moves lived, by generation</span></div>
        <GenChart run={run} picked={gen ? picked : 0} onPick={onPick} />
        <div className="evl-strip" role="listbox" aria-label="Generations: pick one">
          {h.map(g => <button type="button" key={g.generation} role="option" aria-selected={g.generation === picked} data-top={top?.generation === g.generation}
            title={`Generation ${g.generation}: best ${whole(g.best)}, average ${whole(g.average)}`} onClick={() => onPick(g.generation)}>
            <i style={{ height: `${Math.max(4, 100 * Math.min(1, g.best / chartTop(top?.best ?? 0, s.moveCap)))}%` }} /></button>)}
          {!h.length && <span className="lab-dim">{run.status === "queued" ? "Waiting for a free place. Its first generation has not been played yet." : "The first generation is being played."}</span>}
        </div>
        <small>{following ? "Following the newest generation." : `Generation ${picked} is picked.`} Click the chart or a bar to pick one. Previous, next, best yet and follow the newest are in the Evolution tab.</small>
      </div>
      <aside className="evl-run-side">
        <section className="evl-panel evl-gen">
          {gen ? <>
            <span className="evl-panel-label">Generation {gen.generation}{top?.generation === gen.generation ? " · best yet" : ""}</span>
            <span className="evl-stats">
              <Stat strong label="best snake" value={whole(gen.best)} />
              <Stat label="average" value={whole(gen.average)} />
              <Stat label="best yet then" value={whole(gen.bestYet)} />
            </span>
            <span className="evl-unit">moves lived, on average over its {gen.seeds.length} games of at most {whole(s.moveCap)} moves</span>
            <span className="evl-games" role="group" aria-label="Which of its games to watch">
              <span className="lab-dim">Game</span>
              {gen.seeds.map((seed, k) => <Button key={seed} active={k === game} onClick={() => onGame(k)}>{k + 1}</Button>)}
            </span>
            <Button primary onClick={onWatch}><AetherIcon name="open" /> Watch this life</Button>
            <small className="lab-dim">You will see this generation's best snake play game {Math.min(game, gen.seeds.length - 1) + 1} of the games it was scored on. One game can be longer or shorter than its average. The same command is in the Evolution tab.</small>
          </> : <span className="lab-dim">No generation to show yet.</span>}
        </section>
        <section className="evl-panel">
          <span className="evl-panel-label">Settings of this run</span>
          <dl className="evl-settings">
            <dt>Synapses</dt><dd>{s.plastic ? "plastic: can change in life" : "fixed"}</dd>
            <dt>Neurons</dt><dd>{s.capacitor ? "capacitor: hold charge" : "no leak: hold nothing"}</dd>
            <dt>Seed</dt><dd>{s.seed}</dd>
            <dt>Snakes per generation</dt><dd>{whole(s.population)}</dd>
            <dt>Kept and bred from</dt><dd>{s.kept}</dd>
            <dt>Games per snake</dt><dd>{s.games}</dd>
            <dt>Longest game</dt><dd>{whole(s.moveCap)} moves</dd>
            <dt>Generations</dt><dd>{s.generations}</dd>
            {gen && <><dt>Moves played in generation {gen.generation}</dt><dd>{whole(gen.moves)}</dd><dt>Time it took</dt><dd>{(gen.ms / 1000).toFixed(2)} s</dd></>}
          </dl>
        </section>
      </aside>
    </div>
  </div>;
}
