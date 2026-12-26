import {
  useBalancedExpertsLesson,
  useCorticalColumnLesson,
  useGroupedArraysLesson,
  useLoopedScalingLesson,
  useMultiSenseFusionLesson,
  useTrainingRulesLesson,
} from "../../src/stacks/StacksLessons";
import type { CourseModule } from "../types";

export const COLUMNS_AND_STACKS_COURSE: CourseModule = {
  id: "stacks",
  number: 6,
  folder: "courses/06-columns-stacks-and-scaling",
  label: "6 · Columns, Stacks & 100B Scale",
  icon: "layers",
  summary: "Standardized 6-layer cortical columns (L1–L6 self-healing), L1 surprise fusion, Grouped UP vs. Bio drag race, Aux-Free Balanced MoE, and Looped CoT up to 100B scale.",
  lessons: [
    { id: "stacks-1", label: "1 · Inside a 6-layer cortical column (L1–L6)", videoHook: "Separate recoverable 50% occlusion damage from true OOD via L6 Heal-Then-Verify.", interactiveType: "L1–L6 Occlusion & Lesion Lab" },
    { id: "stacks-2", label: "2 · Multi-sense L1 surprise fusion", videoHook: "Automatically mute broken/hallucinating sensors without an oracle.", interactiveType: "Multi-Sense Fault Router" },
    { id: "stacks-3", label: "3 · Grouped UP micro-columns vs. active SNNs", videoHook: "See why static G=4 Grouped UP beat active spiking by +33–48 pts at 39–870× speed.", interactiveType: "Grouped UP vs. Spiking Drag Race" },
    { id: "stacks-4", label: "4 · Balanced content-expert columns (Aux-Free MoE)", videoHook: "Keep 6/6 experts alive (entropy = 1.000) while Softmax MoE collapses to 2/6.", interactiveType: "Live Expert Token Dispatcher" },
    { id: "stacks-5", label: "5 · 8-bit counter trit & zero-backprop rules", videoHook: "Train discrete trinary weights live with counter accumulators.", interactiveType: "Counter-Trit Live Trainer" },
    { id: "stacks-6", label: "6 · Pure-UP language, Looped CoT & 100B MLX scale", videoHook: "Spend more test-time loops on 8-hop DAGs and scale to 1.48B (538 MB) → 142B.", interactiveType: "Multi-Hop Looped CoT & Scale Simulator" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "stacks-1": return useCorticalColumnLesson();
      case "stacks-2": return useMultiSenseFusionLesson();
      case "stacks-3": return useGroupedArraysLesson();
      case "stacks-4": return useBalancedExpertsLesson();
      case "stacks-5": return useTrainingRulesLesson();
      case "stacks-6": return useLoopedScalingLesson();
      default: return null;
    }
  },
};
