/** "One worm's life": what is drawn each frame. This file turns a Game into a list of textured quads (a sprite
 *  batch) and keeps the small amount of animation state: where things were a move ago, the floating numbers, the
 *  camera. It knows nothing of the GPU, so the maths is unit-tested. The frame path allocates nothing. */
import { type Event, type Game, LIFE, PREDATOR, S } from "./life";
import { type Atlas, GLYPHS, linear } from "./worldArt";
import { BORDER } from "./worldGround";

const R = LIFE.rules;
export const SMOOTH_MAX = 20;      // up to this many moves a second a move is drawn as a glide; faster ones snap
export const FOLLOW_HALF = 11;     // cells from the centre to the nearer edge when the camera follows the snake
export const WHOLE_HALF = S / 2 + BORDER + 0.5;

/** how much of the canvas is covered on each side, as fractions of its width (left, right) and height (top, bottom) */
export type Inset = { left: number; right: number; top: number; bottom: number };
export const NO_INSET: Inset = { left: 0, right: 0, top: 0, bottom: 0 };

export const clamp01 = (t: number) => t <= 0 ? 0 : t >= 1 ? 1 : t;
export const lerp = (a: number, b: number, t: number) => a + (b - a) * t;
export const ease = (t: number) => { const c = clamp01(t); return c * c * (3 - 2 * c); };
/** how far through an animation that began at `start` and lasts `dur` seconds: 0 to 1. */
export const progress = (now: number, start: number, dur: number) => dur <= 0 ? 1 : clamp01((now - start) / dur);
/** world coordinates of the middle of a grid cell: x to the right, y up, one unit per cell. */
export const cellX = (cell: number) => cell % S + 0.5;
export const cellY = (cell: number) => S - (Math.floor(cell / S) + 0.5);
/** where a camera that sees `half` to each side should sit to keep `at` in view without showing past lo..hi. */
export const followTarget = (at: number, half: number, lo: number, hi: number) =>
  2 * half >= hi - lo ? (lo + hi) / 2 : Math.min(hi - half, Math.max(lo + half, at));

const COS = [1, 0, -1, 0], SIN = [0, 1, 0, -1];         // quarter turns, clockwise: up, right, down, left
const DX = [0, 1, 0, -1], DY = [1, 0, -1, 0];           // the same headings as steps in the world

/** Textured quads for one draw call: 4 corners each of position (x, y, z), uv and colour (r, g, b, a). */
export class SpriteBatch {
  readonly position: Float32Array; readonly uv: Float32Array; readonly color: Float32Array; readonly index: Uint16Array;
  count = 0;
  constructor(readonly atlas: Atlas, readonly capacity: number) {
    if (capacity * 4 > 65535) throw new Error("too many sprites for a 16-bit index");
    this.position = new Float32Array(capacity * 12); this.uv = new Float32Array(capacity * 8); this.color = new Float32Array(capacity * 16);
    this.index = new Uint16Array(capacity * 6);
    for (let q = 0; q < capacity; q++) this.index.set([q * 4, q * 4 + 2, q * 4 + 1, q * 4 + 1, q * 4 + 2, q * 4 + 3], q * 6);
  }
  clear() { this.count = 0; }
  /** sprite `f` centred on (x, y), `w` by `h` cells, turned `turn` quarter turns clockwise, tinted r g b a.
   *  Corners go top left, top right, bottom left, bottom right of the sprite as drawn. */
  add(f: number, x: number, y: number, w: number, h: number, turn: number, r: number, g: number, b: number, a: number) {
    if (this.count >= this.capacity) return;
    const q = this.count++, p = this.position, t = this.uv, c = this.color, u = this.atlas.uv;
    const cs = COS[turn & 3], sn = SIN[turn & 3], hw = w / 2, hh = h / 2;
    const u0 = u[f * 4], v0 = u[f * 4 + 1], u1 = u[f * 4 + 2], v1 = u[f * 4 + 3];
    for (let k = 0; k < 4; k++) {
      const lx = k & 1 ? hw : -hw, ly = k & 2 ? -hh : hh;
      p[q * 12 + k * 3] = x + lx * cs + ly * sn; p[q * 12 + k * 3 + 1] = y - lx * sn + ly * cs; p[q * 12 + k * 3 + 2] = 0;
      t[q * 8 + k * 2] = k & 1 ? u1 : u0; t[q * 8 + k * 2 + 1] = k & 2 ? v1 : v0;
      c[q * 16 + k * 4] = r; c[q * 16 + k * 4 + 1] = g; c[q * 16 + k * 4 + 2] = b; c[q * 16 + k * 4 + 3] = a;
    }
  }
}

const FLOATERS = 12, FLOAT_FOR = 1.1;                   // floating numbers at once, and seconds each one lasts
const GAIN = [linear(190), linear(255), linear(160)], LOSS = [linear(255), linear(176), linear(160)];

/** The animation state of one world view. `sync` reads the game once a frame; `draw` fills the batch. */
export class WorldAnim {
  game: Game | null = null;
  n = 0;                                                // body cells, head first
  readonly segX = new Float32Array(S * S); readonly segY = new Float32Array(S * S);
  readonly prevX = new Float32Array(S * S); readonly prevY = new Float32Array(S * S);
  headX = S / 2; headY = S / 2;                         // where the head is drawn now
  predX = 0; predY = 0; predPrevX = 0; predPrevY = 0;
  moveAt = -9; moveDur = 0; predAt = -9; predDur = 0;
  flashUntil = -9; biteAt = -9; bumpAt = -9; moving = false;
  camX = S / 2; camY = S / 2; half = WHOLE_HALF; halfW = WHOLE_HALF; halfH = WHOLE_HALF; private camSet = false;
  private lastT = -1; private lastEvent: Event | null = null;
  private readonly fx = new Float32Array(FLOATERS); private readonly fy = new Float32Array(FLOATERS);
  private readonly fv = new Int32Array(FLOATERS); private readonly fsign = new Int8Array(FLOATERS);
  private readonly fborn = new Float64Array(FLOATERS).fill(-9); private fnext = 0;
  private readonly f: { head: number; headBlink: number; headStun: number; headFlash: number; body: number; body2: number; tail: number;
    bodyFlash: number; tailFlash: number; shadow: number; spark: number; sparkSmall: number; zz: number };
  private readonly glyph = new Int16Array(GLYPHS.length);
  private readonly berry = new Int16Array(4); private readonly predA = new Int16Array(4);
  private readonly predB = new Int16Array(4); private readonly predRest = new Int16Array(4);

  constructor(readonly atlas: Atlas) {
    const id = (name: string) => { if (!(name in atlas.id)) throw new Error(`the atlas has no sprite ${name}`); return atlas.id[name]; };
    this.f = { head: id("head"), headBlink: id("headBlink"), headStun: id("headStun"), headFlash: id("headFlash"), body: id("body"), body2: id("body2"),
      tail: id("tail"), bodyFlash: id("bodyFlash"), tailFlash: id("tailFlash"), shadow: id("shadow"), spark: id("spark"), sparkSmall: id("sparkSmall"), zz: id("zz") };
    [...GLYPHS].forEach((ch, i) => { this.glyph[i] = id(`glyph${ch}`); });
    for (let c = 0; c < 4; c++) { this.berry[c] = id(`berry${c}`); this.predA[c] = id(`predA${c}`); this.predB[c] = id(`predB${c}`); this.predRest[c] = id(`predRest${c}`); }
  }

  /** read the body out of the game: cell k of the snake, head first. */
  private body(g: Game) {
    const n = Math.min(g.length, g.own + 1), x = this.segX, y = this.segY;
    for (let k = 0; k < n; k++) x[k] = NaN;
    for (let idx = 0; idx < S * S; idx++) {
      const k = g.own - g.stamp[idx];
      if (k >= 0 && k < n) { x[k] = cellX(idx); y[k] = cellY(idx); }
    }
    if (Number.isNaN(x[0])) { x[0] = g.c + 0.5; y[0] = S - (g.r + 0.5); }
    for (let k = 1; k < n; k++) if (Number.isNaN(x[k])) { x[k] = x[k - 1]; y[k] = y[k - 1]; }     // a cell the head has re-entered
    this.n = n;
  }

  /** Notice what the game did since the last frame. `speed` is moves per second; returns true for a new life. */
  sync(g: Game, events: readonly Event[], now: number, speed: number): boolean {
    const fresh = g !== this.game;
    if (fresh || g.t < this.lastT) {
      this.game = g; this.body(g);
      this.prevX.set(this.segX); this.prevY.set(this.segY);
      this.headX = this.segX[0]; this.headY = this.segY[0];
      this.predX = this.predPrevX = cellX(g.hunter); this.predY = this.predPrevY = cellY(g.hunter);
      this.moveAt = this.predAt = this.flashUntil = this.biteAt = this.bumpAt = -9; this.fborn.fill(-9);
      this.lastT = g.t; this.lastEvent = events.length ? events[events.length - 1] : null;
      return fresh;
    }
    if (g.t === this.lastT) return false;
    const glide = g.t - this.lastT === 1 && speed <= SMOOTH_MAX, was = this.n;
    this.lastT = g.t;
    for (let k = 0; k < was; k++) { this.prevX[k] = this.segX[k]; this.prevY[k] = this.segY[k]; }
    this.body(g);
    for (let k = glide ? was : 0; k < this.n; k++) { this.prevX[k] = this.segX[k]; this.prevY[k] = this.segY[k]; }
    this.moveAt = now; this.moveDur = glide ? Math.min(0.5, 1 / speed) : 0;
    const px = cellX(g.hunter), py = cellY(g.hunter);
    if (px !== this.predX || py !== this.predY) {
      this.predPrevX = glide ? this.predX : px; this.predPrevY = glide ? this.predY : py;
      this.predX = px; this.predY = py; this.predAt = now; this.predDur = glide ? Math.min(0.6, 2 / speed) : 0;
    }
    let from = events.length;                                        // what happened to the snake since the last frame
    while (from > 0 && events.length - from < 6 && events[from - 1] !== this.lastEvent) from--;
    for (let i = from; i < events.length; i++) {
      const ev = events[i], j = this.fnext;
      this.fnext = (j + 1) % FLOATERS;
      this.fx[j] = this.segX[0]; this.fy[j] = this.segY[0] + 1.5 + 1.1 * (i - from);
      this.fsign[j] = ev.kind === "ate" ? 1 : -1; this.fv[j] = Math.min(999, Math.round(Math.abs(ev.health))); this.fborn[j] = now;
      if (ev.kind !== "ate") this.flashUntil = now + 0.32;
      if (ev.kind === "bitten") this.biteAt = now;
      if (ev.kind === "bumped") this.bumpAt = now;
    }
    if (events.length) this.lastEvent = events[events.length - 1];
    return false;
  }

  /** Move the camera: the whole field, or following the head. `aspect` is canvas width over height. `inset` is the
   *  part of the canvas covered on each side (the app's floating bars and cards), as fractions of its width and
   *  height: the field or the snake is framed in the rectangle that is left, and the picture carries on under them.
   *  `reach` is how many cells are seen from the snake to the nearer edge of that rectangle when following: fewer
   *  where the rectangle is small, so the snake is never drawn too small to see. */
  camera(dt: number, follow: boolean, aspect: number, inset: Inset = NO_INSET, reach = FOLLOW_HALF) {
    const safe = aspect > 0 && Number.isFinite(aspect) ? aspect : 1;
    const fw = Math.max(0.1, 1 - inset.left - inset.right), fh = Math.max(0.1, 1 - inset.top - inset.bottom);
    const k = this.camSet ? 1 - Math.exp(-Math.max(dt, 0) * 6) : 1;
    this.half = lerp(this.half, follow ? reach : WHOLE_HALF, k);
    const inner = safe * fw / fh, sw = this.half * Math.max(1, inner), sh = this.half * Math.max(1, 1 / inner);   // the clear rectangle, in cells
    this.halfW = sw / fw; this.halfH = sh / fh;
    const lo = -BORDER - 0.5, hi = S + BORDER + 0.5;
    this.camX = lerp(this.camX, followTarget(this.headX, sw, lo, hi) - (inset.left - inset.right) * this.halfW, k);
    this.camY = lerp(this.camY, followTarget(this.headY, sh, lo, hi) - (inset.bottom - inset.top) * this.halfH, k);
    this.camSet = true;
  }
  /** The next `camera` call jumps to its target instead of gliding there. For a new life, and for a change of the
   *  clear rectangle: gliding from the old place would draw the snake outside that rectangle, under the app's cards,
   *  for the half second the glide takes. */
  snap() { this.camSet = false; }
  /** 0 when zoomed in on the snake, 1 with the whole field in view: things are drawn larger when seen from afar. */
  get far() { return clamp01((this.half - FOLLOW_HALF) / (WHOLE_HALF - FOLLOW_HALF)); }

  private sprite(b: SpriteBatch, f: number, x: number, y: number, scaleX: number, scaleY: number, turn: number, r: number, g: number, bl: number, a: number) {
    b.add(f, x, y, this.atlas.size[f * 2] * scaleX, this.atlas.size[f * 2 + 1] * scaleY, turn, r, g, bl, a);
  }

  /** Fill the batch with this frame, back to front. */
  draw(b: SpriteBatch, now: number) {
    b.clear();
    const g = this.game;
    if (!g) return;
    const f = this.f, far = this.far, big = 1 + 1.1 * far, fat = 1 + 0.45 * far, n = this.n;
    const a = progress(now, this.moveAt, this.moveDur);
    this.moving = a < 1;
    const stunned = g.stuck > 0 && g.alive, dead = !g.alive;
    const flash = now < this.flashUntil && (Math.floor(now * 16) & 1) === 0;
    let hx = lerp(this.prevX[0], this.segX[0], a), hy = lerp(this.prevY[0], this.segY[0], a);
    const bump = progress(now, this.bumpAt, 0.2);
    if (bump < 1) { const d = Math.sin(Math.PI * bump) * 0.28; hx += DX[g.dir] * d; hy += DY[g.dir] * d; }
    this.headX = hx; this.headY = hy;

    // the predator's place first: its shadow goes under everything
    const pa = ease(progress(now, this.predAt, this.predDur)), resting = g.rest > 0;
    let px = lerp(this.predPrevX, this.predX, pa), py = lerp(this.predPrevY, this.predY, pa);
    const bite = progress(now, this.biteAt, 0.28);
    if (bite < 1) {
      const dx = hx - px, dy = hy - py, far2 = Math.hypot(dx, dy) || 1, d = Math.sin(Math.PI * bite) * 0.5;
      px += dx / far2 * d; py += dy / far2 * d;
    }
    const hop = pa < 1 ? Math.sin(Math.PI * pa) * 0.2 : 0, pbig = 1 + 0.8 * far;

    // shadows
    const bonus = g.bonusThere, bonusLeft = R.lasts - g.t % R.every;
    let bonusA = 0;
    if (bonus) { bonusA = 0.45 + 0.55 * clamp01(bonusLeft / R.lasts); if (bonusLeft <= 15 && Math.sin(now * 14) < 0) bonusA *= 0.35; }
    this.sprite(b, f.shadow, cellX(g.food), cellY(g.food) - 0.5 * big, 0.8 * big, 0.8 * big, 0, 1, 1, 1, 1);
    this.sprite(b, f.shadow, cellX(g.poison), cellY(g.poison) - 0.5 * big, 0.8 * big, 0.8 * big, 0, 1, 1, 1, 1);
    if (bonus) this.sprite(b, f.shadow, cellX(g.bonusCell), cellY(g.bonusCell) - 0.5 * big, 0.8 * big, 0.8 * big, 0, 1, 1, 1, bonusA);
    this.sprite(b, f.shadow, px, py - 0.85 * pbig, 1.25 * pbig, 1.25 * pbig, 0, 1, 1, 1, 1);

    // the three berries: the same drawing, in their dealt colours
    this.sprite(b, this.berry[g.colour[0]], cellX(g.food), cellY(g.food) + Math.sin(now * 2.2) * 0.05, big, big, 0, 1, 1, 1, 1);
    this.sprite(b, this.berry[g.colour[2]], cellX(g.poison), cellY(g.poison) + Math.sin(now * 2.2 + 2) * 0.05, big, big, 0, 1, 1, 1, 1);
    if (bonus) {
      const x = cellX(g.bonusCell), y = cellY(g.bonusCell);
      this.sprite(b, this.berry[g.colour[1]], x, y + Math.sin(now * 2.2 + 4) * 0.05, big, big, 0, 1, 1, 1, bonusA);
      for (let j = 0; j < 3; j++) {                                  // it twinkles while it lasts
        const turn = now * 1.3 + j * 2.094, tw = Math.abs(Math.sin(now * 4 + j * 1.7));
        this.sprite(b, j ? f.sparkSmall : f.spark, x + Math.cos(turn) * 0.95 * big, y + Math.sin(turn) * 0.95 * big, big * (0.6 + 0.4 * tw), big * (0.6 + 0.4 * tw), 0, 1, 1, 1, bonusA * tw);
      }
    }

    // the snake, tail first so the head is on top
    const tone = dead ? 0.42 : stunned ? 0.6 : 1, wave = this.moving ? 0.085 : 0.025;
    for (let k = n - 1; k >= 1; k--) {
      const x = lerp(this.prevX[k], this.segX[k], a), y = lerp(this.prevY[k], this.segY[k], a);
      const ax = lerp(this.prevX[k - 1], this.segX[k - 1], a) - x, ay = lerp(this.prevY[k - 1], this.segY[k - 1], a) - y;
      const still = stunned || dead, wig = still ? 0 : Math.sin(now * 9 - k * 1.1) * wave, pulse = fat * (still ? 1.06 : 1.06 + 0.07 * Math.sin(now * 7 - k * 0.9));
      const last = k === n - 1;
      this.sprite(b, flash ? (last ? f.tailFlash : f.bodyFlash) : last ? f.tail : k & 1 ? f.body2 : f.body, x - ay * wig, y + ax * wig, pulse, pulse, 0, tone, tone, tone, 1);
    }
    const hb = 1 + 0.5 * far, stretch = this.moving ? Math.sin(Math.PI * a) * 0.1 : 0;
    this.sprite(b, f.shadow, hx, hy - 0.2, hb, hb, g.dir, 1, 1, 1, 0.7);
    this.sprite(b, flash ? f.headFlash : stunned || dead ? f.headStun : now % 3.4 < 0.13 ? f.headBlink : f.head, hx, hy, hb * (1 - stretch * 0.6), hb * (1 + stretch), g.dir, tone, tone, tone, 1);
    if (stunned) for (let j = 0; j < 2; j++) {                       // it cannot move: stars go round its head
      const turn = now * 5 + j * Math.PI;
      this.sprite(b, f.sparkSmall, hx + Math.cos(turn) * 0.9 * hb, hy + 0.55 * hb + Math.sin(turn) * 0.3, 1, 1, 0, 1, 1, 1, 0.95);
    }

    // the predator: walking, or asleep after a bite
    const pc = g.colour[PREDATOR];
    if (resting) {
      const breath = 0.94 + 0.035 * Math.sin(now * 2.2);
      this.sprite(b, this.predRest[pc], px, py - (1 - breath) * pbig, pbig * (2 - breath), pbig * breath, 0, 0.8, 0.8, 0.8, 1);
      for (let j = 0; j < 2; j++) {
        const t = (now * 0.55 + j * 0.5) % 1;
        this.sprite(b, f.zz, px + (0.9 + t * 0.6) * pbig, py + (0.7 + t * 1.1) * pbig, 0.7 + t * 0.6, 0.7 + t * 0.6, 0, 1, 1, 1, 1 - t);
      }
    } else {
      this.sprite(b, (Math.floor(now * 5) & 1) && g.alive ? this.predB[pc] : this.predA[pc], px, py + hop + Math.sin(now * 3) * 0.03, pbig, pbig, 0, 1, 1, 1, 1);
    }

    // numbers that float up from a meal, a bite or a bump
    for (let j = 0; j < FLOATERS; j++) {
      const t = (now - this.fborn[j]) / FLOAT_FOR;
      if (t < 0 || t >= 1) continue;
      const v = this.fv[j], digits = v >= 100 ? 3 : v >= 10 ? 2 : 1, size = 1.2 + 1.1 * far, step = 0.5 * size;
      const c = this.fsign[j] > 0 ? GAIN : LOSS, alpha = 1 - t * t * t, y = this.fy[j] + ease(t) * 1.8 * (1 + far);
      let x = this.fx[j] - digits * step / 2;
      this.sprite(b, this.glyph[this.fsign[j] > 0 ? 10 : 11], x, y, size, size, 0, c[0], c[1], c[2], alpha);
      for (let d = digits - 1, div = 10 ** (digits - 1); d >= 0; d--, div /= 10) {
        x += step;
        this.sprite(b, this.glyph[Math.floor(v / div) % 10], x, y, size, size, 0, c[0], c[1], c[2], alpha);
      }
    }
  }
}
