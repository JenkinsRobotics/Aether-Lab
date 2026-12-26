/** The input current at tick `k` of a trial: `n` pulses of size `pulse`, each `width` ticks wide, `gap` ticks apart,
 *  the first at tick `start`. Pulses that overlap add up, as in capacitor_resonator.py's pulses(). */
export function pulseAt(k: number, gap: number, pulse: number, start: number, width: number, n = 3): number {
  let x = 0;
  for (let i = 0; i < n; i++) if (k >= start + i * gap && k < start + i * gap + width) x += pulse;
  return x;
}
