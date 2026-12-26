import { useMemo, useState } from "react";
import { AetherIcon, Button, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "../App";
import { Slides, type Slide } from "../kit/Slides";
import { DigitPad } from "./DigitPad";
import { NET, argmax, forward, sample } from "./digits";
import { NetworkView, WeightMap, type Pick } from "./NetworkView";

const LAYER = ["Input", "Hidden 1", "Hidden 2", "Output"];
const PARAMS = NET.layers.reduce((n, l) => n + l.weights.length * (l.weights[0].length + 1), 0);
const EMPTY = Array(784).fill(0);
const SLIDES: Slide[] = [
  { title: "A network reads your handwriting", body: [
    "Draw a digit in the box. The grid on the right is what the network sees: 784 numbers, one per pixel, from blank to ink." ] },
  { title: "Layers of neurons", body: [
    `Each circle is a neuron: brighter means more active. The pixels feed 16 neurons, those feed 16 more, and those feed 10, one per digit (${NET.sizes.join(" → ")}).`,
    "The brightest of the last ten is the network's answer." ] },
  { title: "Connections do the work", body: [
    <>The lines are the connections doing the most work right now. <b className="lab-pos">Blue</b> pushes the next neuron up, <b className="lab-neg">red</b> pushes it down.</>,
    `Nobody chose them: training set all ${PARAMS.toLocaleString()} numbers. On 10,000 digits it had never seen it reads ${(NET.testAccuracy * 100).toFixed(1)}% right.` ] },
  { title: "What one neuron looks for", body: [
    <>Click any neuron to see its weights in the <b>Inspector</b>.</>,
    "A first-layer neuron's weights are laid out as an image: it lights up when ink lands on blue and stays dark when ink lands on red." ] },
  { title: "Your turn", body: [
    "The challenge: get the network to read all ten digits, 0 to 9, from your own handwriting." ] },
];

const CODE = `# The network in this lesson, in PyTorch (tools/train-digits.py trains it on MNIST)
model = nn.Sequential(
    nn.Linear(784, 16), nn.Sigmoid(),   # hidden 1: 16 neurons, each looks at all 784 pixels
    nn.Linear(16, 16),  nn.Sigmoid(),   # hidden 2: 16 neurons, each looks at hidden 1
    nn.Linear(16, 10),                  # output: one score per digit, softmax turns them into odds
)
probabilities = model(pixels).softmax(-1)   # pixels: 784 numbers from 0 (blank) to 1 (ink)`;

/** Lesson 2: draw a digit and watch a trained 784 → 16 → 16 → 10 network read it. */
export function useDigitLesson(): LessonView {
  const [input, setInput] = useState<number[]>(EMPTY);
  const [load, setLoad] = useState<{ key: number; pixels: number[] | null }>({ key: 0, pixels: null });
  const [pick, setPick] = useState<Pick>(null);
  const [brush, setBrush] = useState(22);
  const [threshold, setThreshold] = useState(0.2);
  const [edges, setEdges] = useState(true);
  const [done, setDone] = useState<number[]>([]);
  const [slide, setSlide] = useState(0);
  const acts = useMemo(() => forward(NET, input), [input]);
  const blank = input.every(v => v === 0);
  const guess = argmax(acts[3]);
  const target = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9].find(d => !done.includes(d));
  const passed = target === undefined;

  const onInput = (next: number[], penUp: boolean) => {
    setInput(next);
    if (!penUp || target === undefined) return;
    const out = forward(NET, next)[3];
    if (argmax(out) === target && out[target] > 0.5) setDone(d => [...d, target]);
  };
  const clear = () => { setLoad(l => ({ key: l.key + 1, pixels: null })); setInput(EMPTY); };
  const example = () => {
    const pixels = sample(NET.samples[(load.key + 1) % 10]);
    setLoad(l => ({ key: l.key + 1, pixels })); setInput(pixels);
  };

  const incoming = pick ? NET.layers[pick.layer - 1].weights[pick.index] : null;
  return {
    passed,
    group: { id: "digit", label: "Digit", tools: [
      { id: "clear", label: "Clear drawing", icon: <AetherIcon name="close-circle" /> },
      { id: "example", label: "Show an example", icon: <AetherIcon name="image" /> },
    ] },
    run: id => {
      if (id === "clear") { clear(); return ""; }
      if (id === "example") { example(); return "An MNIST test digit the network has never trained on."; }
      if (id === "check") return passed ? "Passed — the network read all ten of your digits." : `Draw a ${target} next: ${done.length} of 10 read so far.`;
    },
    center: (workspace, notice, go) => <>
      <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" && <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} />}
        {workspace !== "learn" && <h2>A network reads your handwriting</h2>}
        <DigitPad brush={brush} load={load} onInput={onInput} />
        <div className="lab-switches">
          <Button onClick={clear}>Clear</Button>
          <Button onClick={example}>Show example</Button>
        </div>
        <span className="lab-guess">{blank ? "Draw a digit above" : <>Network reads <b>{guess}</b> · {Math.round(acts[3][guess] * 100)}% sure</>}</span>
        {workspace === "challenge" && <div className="lab-challenge" data-passed={passed}>
          <strong>Challenge</strong>
          <span>{passed ? "Passed — all ten digits read." : <>Draw a <b>{target}</b> so the network reads it.</>}</span>
          <span className="lab-digits">{[0, 1, 2, 3, 4, 5, 6, 7, 8, 9].map(d => <span key={d} data-done={done.includes(d)}>{d}</span>)}</span>
        </div>}
        {notice}
      </section>
      <div className="lab-network-wrap"><NetworkView net={NET} acts={acts} threshold={threshold} edges={edges} pick={pick} onPick={setPick} /></div>
    </>,
    inspector: pick && incoming ? <>
      <FieldRow label="Selection"><span>{LAYER[pick.layer]} · {pick.layer === 3 ? `digit ${pick.index}` : `neuron ${pick.index + 1}`}</span></FieldRow>
      <FieldRow label="Activation"><span>{acts[pick.layer][pick.index].toFixed(2)}</span></FieldRow>
      <FieldRow label="Bias"><span>{NET.layers[pick.layer - 1].bias[pick.index].toFixed(2)}</span></FieldRow>
      <p className="lab-note">{pick.layer === 1
        ? "Its 784 weights, laid out as the image: it lights up when ink lands on blue and stays dark when ink lands on red. Expect a blur, not a tidy stroke: training finds weights that work, not ones that look neat."
        : `Its ${incoming.length} weights, one per neuron in ${LAYER[pick.layer - 1]}: blue ones turn it on, red ones turn it off.`}</p>
      <WeightMap weights={incoming} cols={pick.layer === 1 ? 28 : incoming.length} />
    </> : <>
      <FieldRow label="Network"><span>{NET.sizes.join(" → ")}</span></FieldRow>
      <FieldRow label="Parameters"><span>{PARAMS.toLocaleString()}</span></FieldRow>
      <FieldRow label="Test accuracy"><span>{(NET.testAccuracy * 100).toFixed(1)}% of 10,000 MNIST digits</span></FieldRow>
      <FieldRow label="Reading"><span>{blank ? "—" : `${guess} (${Math.round(acts[3][guess] * 100)}%)`}</span></FieldRow>
      <p className="lab-note">Click a neuron in the network to inspect it.</p>
    </>,
    properties: <>
      <FieldRow label="Brush width"><Slider ariaLabel="Brush width" value={brush} onChange={setBrush} min={10} max={36} step={1} /></FieldRow>
      <FieldRow label="Hide connections weaker than"><Slider ariaLabel="Connection threshold" value={threshold} onChange={setThreshold} min={0} max={0.9} step={0.05} /></FieldRow>
    </>,
    appearance: <FieldRow label="Network"><Checkbox label="Show connections" checked={edges} onChange={e => setEdges(e.target.checked)} /></FieldRow>,
    code: CODE,
  };
}
