import type { LessonView } from "../src/App";
import type { DemoTargetId } from "../src/networks/catalog";

export type CourseLessonMeta = {
  id: string;
  label: string;
  videoHook: string;
  interactiveType: string;
};

export type LessonContext = {
  workspace: string;
  preset: string | null;
  onLaunchDemo: (demoId: DemoTargetId, presetKey?: string) => void;
  onOpenFileViewer: () => void;
  onOpenLesson: (targetId: string) => void;
};

export type CourseModule = {
  id: string;
  number: number;
  folder: string;
  label: string;
  icon: string;
  summary: string;
  lessons: readonly CourseLessonMeta[];
  resolveLesson: (lessonId: string, ctx: LessonContext) => LessonView | null;
};
