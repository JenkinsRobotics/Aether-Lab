import {
  useConceptBellsLesson,
  useConceptColumnsLesson,
  useEpisodicEngramLesson,
  useKleeneMemoryLesson,
  useWakeSleepLesson,
} from "../../src/memory/MemoryLessons";
import type { CourseModule } from "../types";

export const MEMORY_SYSTEMS_COURSE: CourseModule = {
  id: "memory",
  number: 5,
  folder: "courses/05-memory-and-identity-bells",
  label: "5 · Memory & Identity Bells",
  icon: "document",
  summary: "Kleene 3-valued safety abstention, star-wired concept columns, 2-stage hippocampal engrams, <0.2s Wake-Sleep consolidation, and stranger-proof Concept-Bell VAEs.",
  lessons: [
    { id: "mem-1", label: "1 · Kleene 3-valued logic & 180-vial poison lab", videoHook: "Survive unknown chemical vials using 0 = Unknown abstention.", interactiveType: "180-Vial Safety Lab Game" },
    { id: "mem-2", label: "2 · Concept columns, star-wiring & phase binding", videoHook: "Prevent clique hub flooding and handle -1 Penguin exceptions.", interactiveType: "Interactive Concept Graph & Kuramoto Phase" },
    { id: "mem-3", label: "3 · Two-stage episodic, engrams & Cap-Arms", videoHook: "1-bit prefilter + sparse trinary rerank across lifelong episodes.", interactiveType: "Episodic Retrieval Simulator" },
    { id: "mem-4", label: "4 · Dual episodic→principle & Wake-Sleep", videoHook: "Learn live with 0 backprop by day, consolidate into {-1,0,+1} during Sleep.", interactiveType: "Day/Night Wake-Sleep Continual Lab" },
    { id: "mem-5", label: "5 · Concept-Bell VAEs & stranger rejection", videoHook: "Enroll operators with per-person (μ_k, σ_k) bells and reject spoofing strangers.", interactiveType: "Operator vs. Stranger Bell Gate" },
  ],
  resolveLesson(id) {
    switch (id) {
      case "mem-1": return useKleeneMemoryLesson();
      case "mem-2": return useConceptColumnsLesson();
      case "mem-3": return useEpisodicEngramLesson();
      case "mem-4": return useWakeSleepLesson();
      case "mem-5": return useConceptBellsLesson();
      default: return null;
    }
  },
};
