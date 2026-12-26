import { usePlcLogicLesson } from "../../src/classic-ai/ClassicAiLessons";
import { useDigitLesson } from "../../src/digits/DigitLesson";
import { useNeuronLesson } from "../../src/NeuronLesson";
import { useTrainLineLesson } from "../../src/nn/TrainLineLesson";
import { useTwoLayersLesson } from "../../src/nn/TwoLayersLesson";
import { useWatchLearnLesson } from "../../src/nn/WatchLearnLesson";
import type { CourseModule } from "../types";

export const FOUNDATIONS_COURSE: CourseModule = {
  id: "nn",
  number: 1,
  folder: "courses/01-foundations-and-plc",
  label: "1 · Foundations & PLC Logic",
  icon: "brain",
  summary: "From one threshold neuron and industrial PLC safety gates to handwriting recognition, hidden-layer space folding, and live browser training.",
  lessons: [
    { id: "nn-1", label: "1 · One neuron draws a line", videoHook: "Split red vs. blue points with a single hyperplane.", interactiveType: "Interactive 2D Line Canvas" },
    { id: "nn-plc", label: "2 · Industrial PLC ladder logic vs. neural gates", videoHook: "Wire AND/OR/NOT/SR-Latch & Kleene safety interlocks on a live factory tank.", interactiveType: "Virtual Tank & Conveyor PLC Simulator" },
    { id: "nn-digits", label: "3 · A network reads your handwriting", videoHook: "Draw digits live and inspect hidden-layer activations.", interactiveType: "Live 28×28 Drawing Pad" },
    { id: "nn-2", label: "4 · Let training move the line", videoHook: "Watch gradient steps steer a boundary automatically.", interactiveType: "Live Learning Boundary" },
    { id: "nn-3", label: "5 · Two layers bend the line", videoHook: "Fold 2D space with hidden neurons to solve XOR and curves.", interactiveType: "2-Layer Space-Folding Sandbox" },
    { id: "nn-4", label: "6 · Build & save your own network", videoHook: "Train Float32, BitNet b1.58, or 0-BP Local PC networks and save to your Student Workspace.", interactiveType: "Live Network Trainer Studio" },
  ],
  resolveLesson(id, ctx) {
    switch (id) {
      case "nn-1": return useNeuronLesson();
      case "nn-plc": return usePlcLogicLesson();
      case "nn-digits": return useDigitLesson();
      case "nn-2": return useTrainLineLesson();
      case "nn-3": return useTwoLayersLesson();
      case "nn-4": return useWatchLearnLesson(ctx.preset);
      default: return null;
    }
  },
};
