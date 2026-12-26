import { type RefObject, useEffect, useState } from "react";

/** A viewport's size, and how much of it the shell's floating bars and cards cover on each side, in CSS pixels. */
export type SafeFrame = { width: number; height: number; left: number; right: number; top: number; bottom: number };
const NONE: SafeFrame = { width: 0, height: 0, left: 0, right: 0, top: 0, bottom: 0 };

/** Measure a full-bleed viewport (`outer`) and the clear rectangle inside it (`safe`, an element placed by the
 *  `.lab-safe` rule, which takes its edges from the measurements the Aether shell publishes). A lesson frames its
 *  game in that rectangle and lets the picture carry on behind the shell's cards. */
export function useSafeFrame(outer: RefObject<HTMLElement | null>, safe: RefObject<HTMLElement | null>): SafeFrame {
  const [frame, setFrame] = useState(NONE);
  useEffect(() => {
    const o = outer.current, s = safe.current;
    if (!o || !s) return;
    const measure = () => {
      const a = o.getBoundingClientRect(), b = s.getBoundingClientRect();
      const next = { width: a.width, height: a.height, left: b.left - a.left, right: a.right - b.right, top: b.top - a.top, bottom: a.bottom - b.bottom };
      setFrame(was => (Object.keys(next) as (keyof SafeFrame)[]).every(k => Math.abs(was[k] - next[k]) < 0.5) ? was : next);
    };
    measure();
    if (typeof ResizeObserver === "undefined") return;
    const seen = new ResizeObserver(measure);
    seen.observe(o); seen.observe(s);
    return () => seen.disconnect();
  }, [outer, safe]);
  return frame;
}

/** The app's theme (light or dark) as a value that changes with it: a canvas that reads its colours from the theme's
 *  tokens lists it in its drawing effect, so it is drawn again when the theme changes. */
export function useThemeKey(): string {
  const read = () => typeof document === "undefined" ? "" : document.documentElement.getAttribute("data-aether-theme") ?? "";
  const [theme, setTheme] = useState(read);
  useEffect(() => {
    if (typeof MutationObserver === "undefined") return;
    const seen = new MutationObserver(() => setTheme(read()));
    seen.observe(document.documentElement, { attributes: true, attributeFilter: ["data-aether-theme", "class"] });
    return () => seen.disconnect();
  }, []);
  return theme;
}

/** The size of the box a canvas is drawn into, as a value that changes when the box does (or the theme): a drawing
 *  effect lists it so the canvas is drawn again when its panel is resized or shown, or the colours change. */
export function useBoxSize(ref: RefObject<HTMLElement | null>): string {
  const [size, setSize] = useState(""), theme = useThemeKey();
  useEffect(() => {
    const box = ref.current?.parentElement;
    if (!box || typeof ResizeObserver === "undefined") return;
    const seen = new ResizeObserver(() => setSize(`${box.clientWidth}x${box.clientHeight}`));
    seen.observe(box);
    return () => seen.disconnect();
  }, [ref]);
  return `${size} ${theme}`;
}
