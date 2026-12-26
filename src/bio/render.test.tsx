import type { ReactNode } from "react";
import { expect, test, vi } from "vitest";
import { renderToString } from "react-dom/server";
import type { LessonView } from "../App";
import { useResonanceMonitorsLesson } from "./ResonanceMonitorsLesson";
import { useSpikingCircuitsLesson } from "./SpikingCircuitsLesson";
import { useSpikingLogicLesson } from "./SpikingLogicLesson";
import { useSpikingPerceptronLesson } from "./SpikingPerceptronLesson";

// Plain stand-ins for the design-system widgets (the real ones need a browser's CSS loader).
vi.mock("@aether/ui", () => ({
  AetherIcon: () => null, Slider: ({ ariaLabel }: { ariaLabel: string }) => <input aria-label={ariaLabel} />,
  Button: ({ children }: { children: ReactNode }) => <button>{children}</button>,
  Checkbox: ({ label }: { label: string }) => <label>{label}</label>,
  FieldRow: ({ label, children }: { label: string; children: ReactNode }) => <div>{label}{children}</div>,
}));

// Every lesson renders all three workspaces and its panels, and its tools run without an error (no browser needed).
const LESSONS = { "bio-1": useSpikingPerceptronLesson, "bio-2": useSpikingLogicLesson, "bio-3": useSpikingCircuitsLesson, "bio-4": useResonanceMonitorsLesson };
for (const [id, useLesson] of Object.entries(LESSONS)) {
  test(`${id} renders and its tools run`, () => {
    let view!: LessonView;
    const Probe = () => {
      view = useLesson();
      return <>{["learn", "sandbox", "challenge"].map(w => <div key={w}>{view.center(w, null, () => {})}</div>)}{view.inspector}{view.properties}{view.appearance}</>;
    };
    const html = renderToString(<Probe />);
    expect(html).toContain("Challenge");
    expect(view.passed).toBe(false);
    expect(view.code.length).toBeGreaterThan(100);
    for (let k = 0; k < 400; k++) view.run("step");
    view.run("reset");
    expect(typeof view.run("check")).toBe("string");
  });
}
