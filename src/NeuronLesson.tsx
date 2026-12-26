import { useState } from "react";
import { AetherIcon, Checkbox, FieldRow, Slider } from "@aether/ui";
import type { LessonView } from "./App";
import { Slides, type Slide } from "./kit/Slides";
import { NeuronPlot } from "./NeuronPlot";
import { POINTS, START, accuracy, type Neuron } from "./neuron";

const fmt = (v: number) => v.toFixed(2);
const SLIDES: Slide[] = [
  { title: "One neuron", body: [
    <>A neuron multiplies each input by a <b>weight</b>, adds a <b>bias</b>, and fires if the total is above zero.</>,
    <span className="lab-formula">out = step(w₁·x + w₂·y + b)</span> ] },
  { title: "It draws a line", body: [
    "The places where the total is exactly zero form a straight line.",
    "Everything on one side fires and everything on the other side does not. One neuron can only split the plane with a line." ] },
  { title: "Weights turn it, the bias slides it", body: [
    <>The two weights set which way the line leans. The bias moves it away from the middle.</>,
    <><b>Draw a line across the plot</b> (press, drag, let go) and the weights and bias jump to match it. Or move them in <b>Properties</b> on the right.</> ] },
  { title: "Your turn", body: [
    "There are blue points and red points on the plot.",
    "Draw a line on the plot, or set the weights and bias, so that every blue point is on the blue side and every red point is on the red side." ] },
];

/** Lesson 1: one neuron draws a line. */
export function useNeuronLesson(): LessonView {
  const [neuron, setNeuron] = useState<Neuron>(START);
  const [shade, setShade] = useState(true);
  const [slide, setSlide] = useState(0);
  const score = accuracy(neuron, POINTS);
  const correct = Math.round(score * POINTS.length);
  const set = (key: keyof Neuron) => (value: number) => setNeuron(n => ({ ...n, [key]: value }));

  return {
    passed: score === 1,
    group: { id: "neuron", label: "Neuron", tools: [{ id: "reset", label: "Reset neuron", icon: <AetherIcon name="refresh" /> }] },
    run: id => {
      if (id === "reset") { setNeuron(START); return ""; }
      if (id === "check") return score === 1 ? "Passed — every point is on its own side." : `${POINTS.length - correct} points are still on the wrong side.`;
    },
    center: (workspace, notice, go) => <>
      {workspace !== "sandbox" && <section className="lab-card" aria-label="Lesson">
        {workspace === "learn" ? <Slides slides={SLIDES} index={slide} onIndex={setSlide} onDone={() => go("challenge")} /> : <h2>One neuron draws a line</h2>}
        {workspace === "challenge" && <div className="lab-challenge" data-passed={score === 1}>
          <strong>Challenge</strong>
          <span>Draw a line across the plot that puts every blue point on the blue side and every red point on the red side.</span>
          <meter min={0} max={1} value={score} aria-label="Accuracy" />
          <span>{score === 1 ? "Passed" : `${correct} of ${POINTS.length} correct`}</span>
        </div>}
        {notice}
      </section>}
      <NeuronPlot neuron={neuron} shade={shade} onDraw={setNeuron} />
    </>,
    inspector: <>
      <FieldRow label="Selection"><span>Neuron</span></FieldRow>
      <FieldRow label="Correct"><span>{correct} of {POINTS.length}</span></FieldRow>
      <FieldRow label="Accuracy"><span>{Math.round(score * 100)}%</span></FieldRow>
    </>,
    properties: <>
      <FieldRow label="Weight x (w₁)"><Slider ariaLabel="Weight x" value={neuron.w1} onChange={set("w1")} min={-2} max={2} step={0.05} /></FieldRow>
      <FieldRow label="Weight y (w₂)"><Slider ariaLabel="Weight y" value={neuron.w2} onChange={set("w2")} min={-2} max={2} step={0.05} /></FieldRow>
      <FieldRow label="Bias (b)"><Slider ariaLabel="Bias" value={neuron.b} onChange={set("b")} min={-2} max={2} step={0.05} /></FieldRow>
    </>,
    appearance: <FieldRow label="Plot"><Checkbox label="Show where the neuron fires" checked={shade} onChange={e => setShade(e.target.checked)} /></FieldRow>,
    // ponytail: read-only mirror of the sliders; an editable code editor lands with phase 2.
    code: `# The whole neuron, as code\nw1, w2, b = ${fmt(neuron.w1)}, ${fmt(neuron.w2)}, ${fmt(neuron.b)}\n\ndef neuron(x, y):\n    total = w1 * x + w2 * y + b\n    return 1 if total > 0 else 0   # 1 = blue, 0 = red`,
  };
}
