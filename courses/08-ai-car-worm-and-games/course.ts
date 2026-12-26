import { useAiCarSimulatorLesson } from "../../src/embodied-omni/EmbodiedOmniLessons";
import { useEvolutionLabLesson } from "../../src/lab/EvolutionLab";
import { useEvolveLesson } from "../../src/worm/EvolveLesson";
import { useWormLearnsLesson } from "../../src/worm/LearnsLesson";
import { useLifeLesson } from "../../src/worm/LifeLesson";
import { useWormLesson } from "../../src/worm/WormLesson";
import type { CourseModule } from "../types";

export const AI_CAR_WORM_GAMES_COURSE: CourseModule = {
  id: "worm",
  number: 8,
  folder: "courses/08-ai-car-worm-and-games",
  label: "8 · AI Car, Worm & Embodied Games",
  icon: "waveform",
  summary: "Put compact neural circuits into live vehicles and organisms: a 5-ray Lidar AI self-driving car on wet S-curves and a 19-neuron C. elegans worm playing Snake & surviving predators.",
  lessons: [
    { id: "car-1", label: "1 · AI self-driving car & 5-ray Lidar racetrack", videoHook: "Race Hand-PID, Float32 MLP, 19-Neuron Trinary Worm, and Pure-UP Foveal drivers around cones & wet S-curves.", interactiveType: "2D Lidar Racetrack Simulator" },
    { id: "worm-1", label: "2 · A 19-neuron worm plays Snake", videoHook: "Snip individual synapses live while a 19-neuron trinary brain hunts apples.", interactiveType: "Playable 64×64 Snake + Synapse Ablation" },
    { id: "worm-evolve", label: "3 · Watch evolution build a brain", videoHook: "Evolve trinary connectomes across generations from scratch.", interactiveType: "Live Neuro-Evolution Arena" },
    { id: "worm-2", label: "4 · A worm that learns while alive", videoHook: "Combine inherited instincts with single-lifetime reward plasticity.", interactiveType: "Lifetime Learning Arena" },
    { id: "worm-life", label: "5 · One worm's life, with a predator", videoHook: "Balance hunger vs. fear as a predator stalks the field.", interactiveType: "Multi-Drive Predator Arena" },
    { id: "worm-lab", label: "6 · The open evolution lab", videoHook: "Design custom genomes, mutation rates, and environments.", interactiveType: "Full Evolution Sandbox" },
  ],
  resolveLesson(id, ctx) {
    switch (id) {
      case "car-1": return useAiCarSimulatorLesson();
      case "worm-1": return useWormLesson(ctx.workspace);
      case "worm-evolve": return useEvolveLesson(ctx.workspace);
      case "worm-2": return useWormLearnsLesson();
      case "worm-life": return useLifeLesson(ctx.workspace);
      case "worm-lab": return useEvolutionLabLesson(ctx.workspace);
      default: return null;
    }
  },
};
