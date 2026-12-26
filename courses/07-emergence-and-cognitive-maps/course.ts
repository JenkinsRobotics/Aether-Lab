import {
  useActiveVisionLesson,
  useCognitiveMapLesson,
  useCriticalityBindingLesson,
  useDynamicCascadeLesson,
  useLanguageGroundingLesson,
  useOpponentRpeLesson,
} from "../../src/emergence/EmergenceLessons";
import type { CourseModule } from "../types";

export const EMERGENCE_COURSE: CourseModule = {
  id: "emergence",
  number: 7,
  folder: "courses/07-emergence-and-cognitive-maps",
  label: "7 · Emergence & Cognitive Maps",
  icon: "bolt",
  summary: "Zero-backprop basal-ganglia Go/No-Go plasticity, 8-layer E/I criticality, dynamic fast→deep compute cascades, Tolman cognitive maps, -1 negation, and active foveal vision.",
  lessons: [
    { id: "em-1", label: "1 · Opponent RPE plasticity & ACh/NE gating", videoHook: "Adapt instantaneously when berries turn toxic mid-life.", interactiveType: "Opponent Go/No-Go Forager" },
    { id: "em-2", label: "2 · 8-layer E/I criticality & gamma-theta binding", videoHook: "Hold branching ratio σ ≈ 1.0 across deep stacks without epileptic blowup.", interactiveType: "8-Layer Avalanche Simulator" },
    { id: "em-3", label: "3 · Pattern-triggered dynamic compute cascade", videoHook: "Clear 80%+ of easy inputs on a fast reflex column; wake deep stacks on conflict.", interactiveType: "Fast→Deep Conflict Gate" },
    { id: "em-4", label: "4 · Zero-GPS cognitive maps & Tolman insight", videoHook: "Take instant detours when Path 1 blocks using OrthoRing dead-reckoning.", interactiveType: "Tolman 3-Path Insight Maze" },
    { id: "em-5", label: "5 · Emergent language grounding & -1 negation", videoHook: "Obey zero-shot 'NOT RED APPLE' and 4-word double negation.", interactiveType: "Grounded Command Steering Lab" },
    { id: "em-6", label: "6 · Active vision: 1-shot → kernel → foveal eye", videoHook: "Move a compact foveal sensor across a scene instead of processing every background pixel.", interactiveType: "Active Foveal Eye Scanner" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "em-1": return useOpponentRpeLesson();
      case "em-2": return useCriticalityBindingLesson();
      case "em-3": return useDynamicCascadeLesson();
      case "em-4": return useCognitiveMapLesson();
      case "em-5": return useLanguageGroundingLesson();
      case "em-6": return useActiveVisionLesson();
      default: return null;
    }
  },
};
