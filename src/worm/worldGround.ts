/** "One worm's life": the field the snake lives on, painted from a seed so that each life looks a little different.
 *  Grass with darker and lighter patches, tufts, small flowers and stones, and a hedge where the walls are.
 *  No DOM and no GPU here: the picture is a plain RGBA array, so it is unit-tested. */
import { type Deal, S } from "./life";
import { TILE } from "./worldArt";

export const BORDER = 2;                              // cells of hedge outside the 64 x 64 field
export const GROUND = (S + 2 * BORDER) * TILE;        // the picture is this many texels on each side
const FIELD = S * TILE, EDGE = BORDER * TILE;

/** a small repeatable random number generator (mulberry32): the same seed gives the same field. */
export function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** a repeatable 0-1 number for a texel. */
const hash = (x: number, y: number, seed: number) => {
  let h = (Math.imul(x, 374761393) + Math.imul(y, 668265263) + Math.imul(seed, 1274126177)) | 0;
  h = Math.imul(h ^ (h >>> 13), 1274126177);
  return ((h ^ (h >>> 16)) >>> 0) / 4294967296;
};
/** One number for a deal (FNV-1a over what makes the life what it is), used as the field's seed. */
export function dealSeed(deal: Deal): number {
  let h = 0x811c9dc5;
  const eat = (v: number) => { h = Math.imul(h ^ (v & 0xffff), 0x01000193); };
  eat(deal.startDir); eat(deal.hunter); deal.colour.forEach(eat);
  for (let i = 0; i < 24 && i < deal.seq.length; i++) eat(deal.seq[i]);
  for (let i = 0; i < 8 && i < deal.bseq.length; i++) eat(deal.bseq[i]);
  return h >>> 0;
}

export const TUFT = 0, FLOWER = 1, STONE = 2, PEBBLE = 3;
/** a decoration: its kind, the texel of its top left corner inside the field, and which of its drawings to use. */
export type Decor = { kind: number; x: number; y: number; variant: number };
/** a round patch of darker (tone -1) or lighter (tone +1) grass: centre and radius in texels. */
export type Patch = { x: number; y: number; r: number; tone: number };

const STAMPS: string[][][] = [
  [["d.d.d", ".ddd."], ["..d..", "d.d.d", ".ddd."], ["l.l", "ldl"]],              // tufts
  [[".w.", "wcw", ".w."], ["ww", "ww"], [".w.", "wcw", ".w.", ".d."]],            // flowers: white, cream centre
  [[".hh.", "hssm", "mssm", ".mm."], [".hhh..", "hssssm", "msssmm", ".mmmm."]],   // stones
  [["hs", "sm"], ["h"]],                                                          // pebbles
];
const INKS: Record<string, [number, number, number]> = {
  d: [63, 138, 53], l: [140, 214, 100], w: [250, 250, 244], c: [240, 214, 160],
  h: [200, 198, 190], s: [158, 156, 150], m: [104, 110, 100],
};
const COUNTS = [260, 48, 22, 30];

/** where the patches and decorations of a field go. */
export function decorate(seed: number): { patches: Patch[]; decor: Decor[] } {
  const next = rng(seed), patches: Patch[] = [], decor: Decor[] = [];
  const many = 12 + Math.floor(next() * 6);
  for (let i = 0; i < many; i++) patches.push({ x: next() * FIELD, y: next() * FIELD, r: (2.5 + next() * 5) * TILE, tone: next() < 0.65 ? -1 : 1 });
  COUNTS.forEach((n, kind) => {
    for (let i = 0; i < n; i++) {
      const variant = Math.floor(next() * STAMPS[kind].length), map = STAMPS[kind][variant];
      decor.push({ kind, variant, x: 1 + Math.floor(next() * (FIELD - map[0].length - 2)), y: 1 + Math.floor(next() * (FIELD - map.length - 2)) });
    }
  });
  return { patches, decor };
}

const GRASS = [[84, 170, 64], [102, 188, 74], [120, 202, 86]];     // darker patch, plain, lighter patch
const HEDGE = [[40, 92, 46], [47, 108, 52], [58, 124, 58]], HEDGE_LINE = [26, 60, 36];

/** Paint the field into `out` (GROUND x GROUND, RGBA, row 0 at the top). The corners outside the hedge stay clear. */
export function paintGround(seed: number, out = new Uint8Array(GROUND * GROUND * 4)): Uint8Array {
  const { patches, decor } = decorate(seed);
  out.fill(0);
  const put = (x: number, y: number, c: number[], k = 1) => { const i = (y * GROUND + x) * 4; out[i] = c[0] * k; out[i + 1] = c[1] * k; out[i + 2] = c[2] * k; out[i + 3] = 255; };
  for (let y = 0; y < GROUND; y++) for (let x = 0; x < GROUND; x++) {
    const fx = x - EDGE, fy = y - EDGE;
    if (fx >= 0 && fy >= 0 && fx < FIELD && fy < FIELD) {                       // grass
      let tone = 0;
      const ragged = (hash(fx >> 1, fy >> 1, seed) - 0.5) * 0.3;
      for (const p of patches) { const dx = fx - p.x, dy = fy - p.y; if (Math.sqrt(dx * dx + dy * dy) / p.r + ragged < 1) tone = p.tone; }
      const cell = ((fx / TILE | 0) + (fy / TILE | 0)) & 1, speck = hash(fx, fy, seed + 7);
      const near = Math.min(fx, fy, FIELD - 1 - fx, FIELD - 1 - fy);            // the hedge's shadow on the grass
      put(x, y, GRASS[tone + 1], (cell ? 1 : 0.975) * (speck < 0.05 ? 0.9 : speck > 0.95 ? 1.08 : 1) * (near < 1 ? 0.72 : near < 3 ? 0.86 : 1));
      continue;
    }
    const ox = Math.max(EDGE - x, 0, x - (EDGE + FIELD - 1)), oy = Math.max(EDGE - y, 0, y - (EDGE + FIELD - 1));
    const out2 = Math.sqrt(ox * ox + oy * oy);                                  // texels outside the field: a rounded hedge
    if (out2 > EDGE - 1) continue;
    const leaf = hash((x + ((y >> 2) & 1) * 2) >> 2, y >> 2, seed + 3), bit = hash(x, y, seed + 5);   // clumps of leaves, staggered row by row
    put(x, y, out2 > EDGE - 2 || out2 <= 1 ? HEDGE_LINE : HEDGE[leaf < 0.3 ? (bit < 0.7 ? 0 : 1) : leaf < 0.7 || bit < 0.45 ? 1 : 2]);
  }
  for (const d of decor) STAMPS[d.kind][d.variant].forEach((row, dy) => {
    for (let dx = 0; dx < row.length; dx++) if (row[dx] !== ".") put(EDGE + d.x + dx, EDGE + d.y + dy, INKS[row[dx]]);
  });
  return out;
}

/** The land outside the hedge: darker ground with bushes, more tufts and more stones. The picture repeats (its
 *  edges match), so one WILD x WILD tile covers any size of window around the field. Opaque everywhere. */
export const WILD = 32 * TILE;
const WILD_GROUND = [[46, 104, 48], [54, 118, 52], [64, 132, 58]];
const WILD_COUNTS = [200, 14, 44, 40];
export function paintWild(seed: number, out = new Uint8Array(WILD * WILD * 4)): Uint8Array {
  const next = rng(seed ^ 0x51ed270b), wrap = (v: number) => ((v % WILD) + WILD) % WILD;
  const put = (x: number, y: number, c: number[], k = 1) => { const i = (wrap(y) * WILD + wrap(x)) * 4; out[i] = c[0] * k; out[i + 1] = c[1] * k; out[i + 2] = c[2] * k; out[i + 3] = 255; };
  /** distance between two texels on the repeating tile */
  const apart = (a: number, b: number) => { const d = Math.abs(a - b) % WILD; return Math.min(d, WILD - d); };
  const patches: Patch[] = [];
  for (let i = 0; i < 9; i++) patches.push({ x: next() * WILD, y: next() * WILD, r: (2 + next() * 4) * TILE, tone: next() < 0.6 ? -1 : 1 });
  for (let y = 0; y < WILD; y++) for (let x = 0; x < WILD; x++) {
    let tone = 0;
    for (const p of patches) { const dx = apart(x, p.x), dy = apart(y, p.y); if (dx * dx + dy * dy < p.r * p.r) tone = p.tone; }
    const speck = hash(x, y, seed + 11);
    put(x, y, WILD_GROUND[tone + 1], speck < 0.08 ? 0.86 : speck > 0.94 ? 1.1 : 1);
  }
  WILD_COUNTS.forEach((n, kind) => {
    for (let i = 0; i < n; i++) {
      const map = STAMPS[kind][Math.floor(next() * STAMPS[kind].length)], x0 = Math.floor(next() * WILD), y0 = Math.floor(next() * WILD);
      map.forEach((row, dy) => { for (let dx = 0; dx < row.length; dx++) if (row[dx] !== ".") put(x0 + dx, y0 + dy, INKS[row[dx]], kind === TUFT ? 0.8 : 0.92); });
    }
  });
  for (let i = 0; i < 26; i++) {                                               // bushes: round clumps of hedge leaves
    const cx = Math.floor(next() * WILD), cy = Math.floor(next() * WILD), r = 4 + Math.floor(next() * 6);
    for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const d = Math.sqrt(dx * dx + dy * dy) + (hash(cx + dx, cy + dy, seed + 13) - 0.5) * 1.6;
      if (d > r) continue;
      const leaf = hash((cx + dx) >> 1, (cy + dy) >> 1, seed + 17);
      put(cx + dx, cy + dy, d > r - 1.2 ? HEDGE_LINE : HEDGE[dy < -r / 3 && leaf > 0.4 ? 2 : leaf < 0.35 ? 0 : 1]);
    }
  }
  return out;
}
