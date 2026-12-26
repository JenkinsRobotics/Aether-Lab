import { usePidVsNeuralLesson } from "../../src/embodied-omni/EmbodiedOmniLessons";
import { useColourCodesLesson } from "../../src/perceptron/ColourCodesLesson";
import { useLearningLoopLesson } from "../../src/perceptron/LearningLoopLesson";
import { useLiquidVsUniversalLesson } from "../../src/perceptron/LiquidVsUniversalLesson";
import { useLoopMemoryLesson } from "../../src/perceptron/LoopMemoryLesson";
import { useMonitorsLesson } from "../../src/perceptron/MonitorsLesson";
import { useResonatorLesson } from "../../src/perceptron/ResonatorLesson";
import { useResonatorTagLesson } from "../../src/perceptron/ResonatorTagLesson";
import { useSelectorLesson } from "../../src/perceptron/SelectorLesson";
import { useSequenceRingLesson } from "../../src/perceptron/SequenceRingLesson";
import { useSyncLesson } from "../../src/perceptron/SyncLesson";
import type { CourseModule } from "../types";

export const UNIVERSAL_PERCEPTRON_COURSE: CourseModule = {
  id: "perceptron",
  number: 3,
  folder: "courses/03-universal-perceptron-and-pid",
  label: "3 · Universal Perceptron & PID",
  icon: "target",
  summary: "One trinary {-1, 0, +1} universal neuron equation tested across resonators, sequence rings, lateral peer monitors, goal-flip learning, and virtual PID control.",
  lessons: [
    { id: "perceptron-1", label: "1 · The capacitor resonator", videoHook: "Can passive capacitor arms detect input rhythm?", interactiveType: "Live Capacitor Scope" },
    { id: "perceptron-2", label: "2 · A loop that remembers", videoHook: "Hold a bit indefinitely with recurrent trinary wires.", interactiveType: "Interactive Latch Circuit" },
    { id: "perceptron-3", label: "3 · A sequence with a speed dial", videoHook: "Step through patterns with adjustable tempo.", interactiveType: "Sequence Ring Board" },
    { id: "perceptron-4", label: "4 · One wire, three destinations", videoHook: "Route signals cleanly with trinary thresholds.", interactiveType: "3-Level Selector Circuit" },
    { id: "perceptron-5", label: "5 · Pulling two networks into step", videoHook: "Synchronize independent rings via a shared pacemaker.", interactiveType: "Dual-Ring Sync Lab" },
    { id: "perceptron-6", label: "6 · Neurons that watch other neurons", videoHook: "Catch broken/rogue units using lateral peer monitors.", interactiveType: "Fault-Detection Board" },
    { id: "perceptron-7", label: "7 · Resonance as a memory tag", videoHook: "Bind items using frequency tags.", interactiveType: "Resonator Tagging Lab" },
    { id: "perceptron-8", label: "8 · One neuron per colour, or a shared code?", videoHook: "Compare one-hot vs. distributed trinary population codes.", interactiveType: "Population Coding Sandbox" },
    { id: "perceptron-9", label: "9 · Liquid vs. capacitor (elapsed time)", videoHook: "Compare learned liquid decays against fixed multi-tau capacitors.", interactiveType: "Elapsed-Time Benchmark" },
    { id: "perceptron-10", label: "10 · Surprise-driven self-learner (goal flip)", videoHook: "Flip the reward rule mid-life with zero backprop.", interactiveType: "Live Goal-Flip Learner" },
    { id: "perceptron-pid", label: "11 · Virtual PID vs. JR-Tri-PID controller", videoHook: "Stabilize a drone, cart-pole, or oven under wind gusts & 2.2× mass drops.", interactiveType: "Drone / Cart-Pole / Oven PID Lab" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "perceptron-1": return useResonatorLesson();
      case "perceptron-2": return useLoopMemoryLesson();
      case "perceptron-3": return useSequenceRingLesson();
      case "perceptron-4": return useSelectorLesson();
      case "perceptron-5": return useSyncLesson();
      case "perceptron-6": return useMonitorsLesson();
      case "perceptron-7": return useResonatorTagLesson();
      case "perceptron-8": return useColourCodesLesson();
      case "perceptron-9": return useLiquidVsUniversalLesson();
      case "perceptron-10": return useLearningLoopLesson();
      case "perceptron-pid": return usePidVsNeuralLesson();
      default: return null;
    }
  },
};
