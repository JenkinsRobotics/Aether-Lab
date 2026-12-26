import {
  useFiveRegionBrainLesson,
  useGrowingBrainLesson,
  useOmniBrainLesson,
  useStandardBrainV4Lesson,
} from "../../src/brain/BrainLessons";
import {
  useCerebellumHemispheresLesson,
  useNineSenseReflexLesson,
  useVocalDuplexArcadeLesson,
} from "../../src/embodied-omni/EmbodiedOmniLessons";
import type { CourseModule } from "../types";

export const UNIFIED_OMNI_BRAIN_COURSE: CourseModule = {
  id: "brain",
  number: 9,
  folder: "courses/09-unified-omni-brain",
  label: "9 · The Unified Omni Brain & Robotics",
  icon: "cpu",
  summary: "Capstone progression uniting 34+ SHA-256 cortical regions, all 9 human + internal senses, 0.13ms spinal reflex, 0 dB full-duplex vocal speech, zero-BP Cerebellum, and 659 Hz Left/Right hemispheres.",
  lessons: [
    { id: "brain-1", label: "1 · 5-Region Specialist CTM Brain", videoHook: "Solve unseen 13×13 mazes at 73.2% even when 2 senses break simultaneously.", interactiveType: "Multi-Region Fault & Maze Lab" },
    { id: "brain-2", label: "2 · Persistent GrowingBrain & Shared Pool", videoHook: "Grow 34+ SHA-256-sealed cortical regions across a life with 0.00% forgetting.", interactiveType: "Lifespan Cortex Builder" },
    { id: "brain-3", label: "3 · StandardBrain v4 (5-role living organism)", videoHook: "Survive 5 simultaneous mid-life environmental shocks in 6.5 KB with 0 backprop.", interactiveType: "5-Shock Organism Arena" },
    { id: "brain-4", label: "4 · Single-Stack Omni Foundation (6 areas)", videoHook: "Unify language, vision L6 heal, spatial CTM, and identity into one trinary trunk.", interactiveType: "6-Area Omni Explorer" },
    { id: "brain-5", label: "5 · All 9 human + internal senses & 0.13ms reflex", videoHook: "Trigger 62°C hot pipes, gas leaks, slips, and IMU shoves across all 9 senses + Thalamus + Spinal Reflex.", interactiveType: "9-Sensor Robot Hazard Workbench" },
    { id: "brain-6", label: "6 · Vocal TTS → 0 dB full-duplex & stranger arcade", videoHook: "Speak out loud, cancel 0 dB self-echo (96.7%), block stranger spoofs, and arrest speech on barge-in.", interactiveType: "Playable 12×12 Full-Duplex Orb Arcade" },
    { id: "brain-7", label: "7 · Cerebellum (2.4× load) & Left/Right hemispheres", videoHook: "Adapt a 2-link arm to a 2.4× payload drop (0%→75% dock, 0 BP) & decouple 659 Hz Right servo from 1.48B Left LM.", interactiveType: "2-Link Arm Payload & Split-Brain Lab" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "brain-1": return useFiveRegionBrainLesson();
      case "brain-2": return useGrowingBrainLesson();
      case "brain-3": return useStandardBrainV4Lesson();
      case "brain-4": return useOmniBrainLesson();
      case "brain-5": return useNineSenseReflexLesson();
      case "brain-6": return useVocalDuplexArcadeLesson();
      case "brain-7": return useCerebellumHemispheresLesson();
      default: return null;
    }
  },
};
