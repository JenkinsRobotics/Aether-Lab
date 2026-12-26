import { useEffect, useRef } from "react";

/** Call `step` `rate` times a second while `playing`; `step` returns false to stop. `after` runs once per frame. */
export function useTicker(playing: boolean, rate: number, step: () => boolean | void, after: () => void) {
  const fn = useRef({ step, after });
  fn.current = { step, after };
  useEffect(() => {
    if (!playing) return;
    let owed = 0, last = performance.now();
    const id = setInterval(() => {
      const now = performance.now();
      owed = Math.min(owed + (now - last) / 1000 * rate, 2000); last = now;
      for (; owed >= 1; owed--) if (fn.current.step() === false) { owed = 0; break; }
      fn.current.after();
    }, 16);
    return () => clearInterval(id);
  }, [playing, rate]);
}
