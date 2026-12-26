import { describe, expect, test, vi } from "vitest";

vi.mock("@aether/ui", () => ({
  AetherIcon: () => null,
  Slider: () => null,
  Button: () => null,
  Checkbox: () => null,
  FieldRow: () => null,
}));

import { ALL_COURSES, ALL_COURSE_LESSON_IDS } from "./index";

describe("Self-Contained 9-Course Curriculum Registry", () => {
  test("all 9 courses are registered in ascending order with 66 unique interactive episodes", () => {
    expect(ALL_COURSES.length).toBe(9);
    expect(ALL_COURSES.map(c => c.number)).toEqual([1, 2, 3, 4, 5, 6, 7, 8, 9]);

    const seen = new Set<string>();
    for (const course of ALL_COURSES) {
      expect(course.lessons.length).toBeGreaterThanOrEqual(5);
      for (const lesson of course.lessons) {
        expect(seen.has(lesson.id)).toBe(false);
        seen.add(lesson.id);
        expect(lesson.interactiveType.length).toBeGreaterThan(3);
      }
    }
    expect(ALL_COURSE_LESSON_IDS.length).toBe(66);
  });
});
