import { FOUNDATIONS_COURSE } from "./01-foundations-and-plc/course";
import { CLASSIC_MODERN_AI_COURSE } from "./02-classic-and-modern-ai/course";
import { UNIVERSAL_PERCEPTRON_COURSE } from "./03-universal-perceptron-and-pid/course";
import { BIO_SPIKING_COURSE } from "./04-bio-spiking-and-snn/course";
import { MEMORY_SYSTEMS_COURSE } from "./05-memory-and-identity-bells/course";
import { COLUMNS_AND_STACKS_COURSE } from "./06-columns-stacks-and-scaling/course";
import { EMERGENCE_COURSE } from "./07-emergence-and-cognitive-maps/course";
import { AI_CAR_WORM_GAMES_COURSE } from "./08-ai-car-worm-and-games/course";
import { UNIFIED_OMNI_BRAIN_COURSE } from "./09-unified-omni-brain/course";
import type { CourseModule, LessonContext } from "./types";

export const ALL_COURSES: readonly CourseModule[] = [
  FOUNDATIONS_COURSE,
  CLASSIC_MODERN_AI_COURSE,
  UNIVERSAL_PERCEPTRON_COURSE,
  BIO_SPIKING_COURSE,
  MEMORY_SYSTEMS_COURSE,
  COLUMNS_AND_STACKS_COURSE,
  EMERGENCE_COURSE,
  AI_CAR_WORM_GAMES_COURSE,
  UNIFIED_OMNI_BRAIN_COURSE,
];

export const ALL_COURSE_LESSON_IDS: readonly string[] = ALL_COURSES.flatMap(c => c.lessons.map(l => l.id));

export function resolveCourseLesson(lessonId: string, ctx: LessonContext) {
  for (const c of ALL_COURSES) {
    const view = c.resolveLesson(lessonId, ctx);
    if (view) return view;
  }
  return null;
}

export * from "./types";
