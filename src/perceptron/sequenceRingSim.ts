/** A command line's pulse train, as sequence_ring.py's run() makes it: add the rate every tick, and send a pulse
 *  (and take 1 off) each time the sum reaches 1. So a rate of 0.6 pulses on 60% of ticks. */
export class Pulser {
  acc = 0;
  next(rate: number): number { this.acc += rate; const p = this.acc >= 1 ? 1 : 0; this.acc -= p; return p; }
}

/** Which stage holds the bump, as sequence_ring.py's visits() reads it: every `every` ticks, the stage that was on
 *  most in those ticks. push() returns that stage's index when it is a new one (a step), otherwise -1. */
export class StepWatcher {
  last = -1; private n = 0; private count: number[];
  constructor(private stages = 4, private every = 5) { this.count = new Array(stages).fill(0); }
  push(on: boolean[]): number {
    on.forEach((v, i) => { if (v) this.count[i]++; });
    if (++this.n < this.every) return -1;
    const c = this.count, best = c.indexOf(Math.max(...c)), any = c.some(v => v > 0);
    this.n = 0; this.count = new Array(this.stages).fill(0);
    if (!any || best === this.last) return -1;
    return (this.last = best);
  }
}
