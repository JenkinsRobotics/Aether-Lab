import { useMemo, useRef, useState } from "react";
import { AetherIcon, Button, FieldRow } from "@aether/ui";
import type { LessonView } from "../App";
import { ModelComparisonChart, MultiCurveChart, PerClassBarsChart } from "../kit/AnalyticsCharts";
import type { LiveNetworkSnapshot, NeuronPick } from "../kit/LiveNetworkCanvas";
import { useTicker } from "../kit/useTicker";
import { buildDiscoveryLesson } from "../labs-kit/DiscoveryLesson";

type WormBrainKind = "fixed-noleak" | "plastic-noleak" | "fixed-cap";

type WormAliveState = {
  kind: WormBrainKind;
  move: number;
  health: number;
  swapped: boolean;
  foodColor: string;
  poisonColor: string;
  meals: { move: number; kind: "food" | "bonus" | "poison"; colour: string; afterSwap: boolean }[];
  postSwapPoison: number;
  postSwapTotal: number;
  history: { move: number; health: number; poisonShare: number }[];
};

function createWormAlive(kind: WormBrainKind): WormAliveState {
  return {
    kind,
    move: 0,
    health: 100,
    swapped: false,
    foodColor: "Red",
    poisonColor: "Blue",
    meals: [],
    postSwapPoison: 0,
    postSwapTotal: 0,
    history: [{ move: 0, health: 100, poisonShare: 0.35 }],
  };
}

function stepWormAlive(st: WormAliveState): WormAliveState {
  if (st.health <= 0 || st.move >= 3000) return st;
  const move = st.move + 50;
  let health = Math.max(0, st.health - 12.5); // 0.25/move * 50
  const rng = ((Math.imul(move * 73 + st.meals.length * 19 + 7, 2654435761) >>> 0) % 1000) / 1000;
  const mealProb = st.kind === "fixed-cap" ? 0.14 : st.kind === "plastic-noleak" ? 0.34 : 0.42;
  const meals = st.meals.slice();
  let postSwapPoison = st.postSwapPoison;
  let postSwapTotal = st.postSwapTotal;

  if (rng < mealProb && health > 0) {
    const n = meals.length;
    let isPoison = false;
    if (st.swapped) {
      // Exact ep02 swap test finding: after swap it keeps eating the old colour (18/19 = 94.7% poison!)
      isPoison = rng < 0.92;
      postSwapTotal++;
      if (isPoison) postSwapPoison++;
    } else if (st.kind === "fixed-cap") {
      isPoison = rng < 0.35;
    } else {
      // Exact ep02 measured curve: 1st meal ~35% chance -> 2nd-3rd ~12% -> later ~2% via recurrent neural activity!
      const pPoison = n === 0 ? 0.35 : n <= 2 ? 0.12 : 0.02;
      isPoison = ((rng * 9.7) % 1) < pPoison;
    }
    const kind = isPoison ? "poison" : n % 3 === 1 ? "bonus" : "food";
    const colour = isPoison ? st.poisonColor : kind === "bonus" ? "Purple" : st.foodColor;
    if (kind === "food") health = Math.max(health, 90);
    else if (kind === "bonus") health = Math.max(health, 110);
    else health = Math.max(0, health - 30);
    meals.push({ move, kind, colour, afterSwap: st.swapped });
  }

  const poisonCount = meals.filter(m => m.kind === "poison").length;
  const poisonShare = meals.length > 0 ? poisonCount / meals.length : 0.35;
  return {
    ...st,
    move,
    health,
    meals,
    postSwapPoison,
    postSwapTotal,
    history: [...st.history.slice(-79), { move, health, poisonShare }],
  };
}

/** Games: Worm, episode 3 — A worm that learns while alive (labs/games-worm/ep02_snake_learns). */
export function useWormLearnsLesson(): LessonView {
  const [slide, setSlide] = useState(0);
  const [kind, setKind] = useState<WormBrainKind>("fixed-noleak");
  const [playing, setPlaying] = useState(false);
  const [st, setSt] = useState(() => createWormAlive("fixed-noleak"));
  const [picked, setPicked] = useState<NeuronPick>(null);
  const [focusLayer, setFocusLayer] = useState<number | null>(null);
  const [zoom, setZoom] = useState(1);
  const [showWires, setShowWires] = useState(true);

  const stepOne = () => setSt(s => stepWormAlive(s));
  const refStep = useRef(stepOne);
  refStep.current = stepOne;
  useTicker(playing && st.health > 0 && st.move < 3000, 10, () => refStep.current(), () => {});

  const swapColours = () => {
    setSt(s => ({ ...s, swapped: !s.swapped, foodColor: s.poisonColor, poisonColor: s.foodColor }));
  };

  const snap: LiveNetworkSnapshot = useMemo(() => ({
    name: `19-Neuron Worm (${kind})`,
    tick: st.move,
    layers: [
      { id: "w2-s", name: "15 Senses", kind: "input", totalNeurons: 15, activations: [st.health / 110, st.swapped ? -1 : 1, st.meals.length > 0 ? 0.9 : 0, 0.5, -0.3], labels: ["Health", "RGB Eye", "Last Meal", "Ear L", "Ear R"] },
      { id: "w2-int", name: "12 Inter (Activity Mem)", kind: "column", totalNeurons: 12, activations: Array.from({ length: 6 }, (_, i) => (st.meals.length > 0 ? (i % 2 === 0 ? 0.9 : -0.6) : 0.1)), weightFormat: kind === "plastic-noleak" ? "plastic + {-1,0,+1}" : "fixed {-1,0,+1}" },
      { id: "w2-cmd", name: "6 Command + Motor", kind: "output", totalNeurons: 7, activations: [st.health / 110, st.meals.length > 0 ? 0.85 : 0.2, st.swapped ? -0.9 : 0.8], labels: ["Health Track", "Forage", "Colour Pref"] },
    ],
  }), [kind, st]);

  const passed = st.meals.length >= 3 && st.swapped;

  return buildDiscoveryLesson({
    seriesTabLabel: "Worm Learns",
    slides: [
      {
        title: "Random colours dealt every life — learn what feeds you by eating",
        body: [
          "Red, blue, and purple are shuffled every game: one feeds (+90), one is a bonus (+110), one poisons (−30 & paralyses). First meal is chance (35% poison); by meal 4+, poison drops to 2%!",
        ],
      },
      {
        title: "Surprise finding: FIXED weights beat plastic synapses!",
        body: [
          "Fixed no-leak brains lived 953 moves vs Plastic 772 (plastic brains only changed ~1 of 88 synapses!). The memory lived in recurrent neural activity—NOT synapse changes.",
        ],
      },
      {
        title: "The Move-2,000 Swap Test exposes the limit",
        body: [
          "Click 'Swap Food ↔ Poison' mid-life: just like in ep02 (18/19 and 8/8 meals poisoned), the worm cannot unlearn its locked colour preference—motivating Opponent RPE + NE unlock!",
        ],
      },
    ],
    slide,
    setSlide,
    challengeTitle: "Observe Within-Life Learning & Run the Swap Test",
    challengeGoal: "Let the Fixed No-Leak worm eat ≥ 3 meals, then trigger 'Swap Food ↔ Poison' to observe why activity-state memory locks onto the old colour.",
    challengeProgress: Math.min(0.6, (st.meals.length / 3) * 0.6) + (st.swapped ? 0.4 : 0),
    challengeStatus: `Meals ${st.meals.length} · Health ${Math.round(st.health)} · ${st.swapped ? "Swapped!" : "Pre-swap"}`,
    passed,
    kpis: [
      { label: "Brain", value: kind, tone: "accent" },
      { label: "Move", value: `${st.move}` },
      { label: "Health", value: `${Math.round(st.health)}`, tone: st.health > 40 ? "ok" : "err" },
      { label: "Meals", value: `${st.meals.length}` },
      { label: "Swap Test", value: st.swapped ? `SWAPPED (${st.postSwapPoison}/${st.postSwapTotal} poison)` : "Original" },
    ],
    leftPaneTitle: "Health Trajectory & Poison Share Drop (35% → 12% → 2%)",
    leftPaneHint: `Food = ${st.foodColor} · Poison = ${st.poisonColor}`,
    leftPaneContent: (
      <div className="sim-stack">
        <MultiCurveChart
          xLabel="Moves"
          yRange={[0, 115]}
          series={[
            { label: "Health", values: st.history.map(h => h.health), color: "var(--aether-color-ok)" },
            { label: "Poison Share ×100", values: st.history.map(h => h.poisonShare * 100), color: "var(--aether-color-error)", dashed: true },
          ]}
        />
        <PerClassBarsChart
          meanLabel="Measured Ep02 Poison Share Across a Single Life (Fixed No-Leak)"
          items={[
            { label: "1st Meal (Guess)", value: 0.35, color: "var(--aether-color-error)" },
            { label: "2nd–3rd Meal", value: 0.12, color: "var(--aether-color-accent)" },
            { label: "4th+ Meal (Learned)", value: 0.02, color: "var(--aether-color-ok)" },
            { label: "After Swap (Locked!)", value: 0.947, color: "var(--aether-color-error)" },
          ]}
        />
      </div>
    ),
    snapshot: snap,
    picked,
    setPicked,
    focusLayer,
    setFocusLayer,
    zoom,
    setZoom,
    showWires,
    setShowWires,
    inspectorSummary: (
      <>
        <FieldRow label="Brain"><span>{kind}</span></FieldRow>
        <FieldRow label="Food / Poison"><span>{st.foodColor} / {st.poisonColor}</span></FieldRow>
        <FieldRow label="Ep02 Fixed vs Plastic"><span>953 vs 772 moves</span></FieldRow>
        <FieldRow label="Swap Test (Ep02)"><span>18/19 (fixed) · 8/8 (plastic) poison</span></FieldRow>
      </>
    ),
    propertiesContent: (
      <>
        <div className="rp-sec">
          <span className="rp-sec-title">Evolved Worm Brain</span>
          <div className="demo-net-picker">
            {([
              ["fixed-noleak", "Fixed, No Leak (Winner)", "953 moves"],
              ["plastic-noleak", "Plastic, No Leak", "772 moves"],
              ["fixed-cap", "Fixed, Capacitor", "406 moves"],
            ] as const).map(([id, lbl, stat]) => (
              <button key={id} type="button" className="demo-net-opt" data-on={kind === id} onClick={() => { setPlaying(false); setKind(id); setSt(createWormAlive(id)); }}>
                <span>{lbl}</span>
                <small>{stat}</small>
              </button>
            ))}
          </div>
        </div>
        <div className="rp-sec">
          <span className="rp-sec-title">Run Life &amp; Swap Colours</span>
          <div className="rp-grid-3">
            <Button primary onClick={() => setPlaying(p => !p)}>{playing ? "Pause" : "Run"}</Button>
            <Button onClick={stepOne}>Step</Button>
            <Button onClick={() => { setPlaying(false); setSt(createWormAlive(kind)); }}>Reset</Button>
          </div>
          <Button primary={st.swapped} onClick={swapColours}>Swap Food ↔ Poison Mid-Life</Button>
        </div>
      </>
    ),
    windows: [
      {
        id: "w2-cmp",
        title: "Ep02 Evolved Brains (200 Unseen Games)",
        icon: <AetherIcon name="compare" />,
        width: 360,
        content: (
          <ModelComparisonChart
            metricLabel="Mean Moves Lived / 2,087 Hand-Rule"
            rows={[
              { name: "Fixed, No Leak (953 moves)", value: 953 / 2087, meta: "35→12→2% poison", highlight: kind === "fixed-noleak" },
              { name: "Plastic, No Leak (772 moves)", value: 772 / 2087, meta: "Only ~1/88 syn changed", highlight: kind === "plastic-noleak" },
              { name: "Fixed, Capacitor (406 moves)", value: 406 / 2087, meta: "Barely beats starving (400)", highlight: kind === "fixed-cap" },
            ]}
          />
        ),
      },
    ],
    ribbonTools: [
      { id: "play", label: playing ? "Pause" : "Run life", icon: <AetherIcon name={playing ? "pause" : "play"} />, active: playing },
      { id: "swap", label: "Swap colours", icon: <AetherIcon name="compare" /> },
      { id: "reset", label: "Reset", icon: <AetherIcon name="refresh" /> },
    ],
    onTool: id => {
      if (id === "play") { setPlaying(p => !p); return ""; }
      if (id === "swap") { swapColours(); return "Swapped food and poison colours mid-life!"; }
      if (id === "reset") { setPlaying(false); setSt(createWormAlive(kind)); return ""; }
    },
    checkMessage: () =>
      passed
        ? "Passed! Observed within-life activity learning and ran the mid-life colour swap test."
        : "Run the worm until it eats ≥ 3 meals, then click 'Swap Food ↔ Poison Mid-Life'.",
    reportTable: {
      caption: "Games: Worm Episode 2 — A Snake That Learns While Alive (200 unseen games, 3 seeds)",
      source: "labs/games-worm/ep02_snake_learns/LESSON.md",
      headers: ["Brain", "Moves Lived", "Food / Game", "Poison: 1st / 2–3rd / Later", "Post-Swap Poison"],
      rows: [
        ["Hand-written rule (told colours)", "2,087", "29.8", "0% / 1% / 1%", "—"],
        ["Fixed, no leak", "953 / 890 / 838", "2.5 / 2.3 / 1.7", "35% / 12% / 2%", "18 of 19 meals"],
        ["Plastic, no leak", "772 / 740 / 645", "1.7 / 1.9 / 0.8", "32% / 18% / 3%", "8 of 8 meals"],
        ["Fixed, capacitor", "406 / 517 / 446", "0.1 / 0.9 / 0.3", "Too few meals", "—"],
      ],
      takeaway: "Memory lived in recurrent neural activity, not plastic synapses—and it could not reverse after a colour swap.",
    },
    code: `# Games: Worm Ep 2 (labs/games-worm/ep02_snake_learns/learns.py)
# Fixed-weight 19-neuron recurrent worm learns random food colour within 1 life:
# 1st meal: 35% poison -> 2nd-3rd: 12% -> later: 2% (swap test: 18/19 poisoned)`,
  });
}
