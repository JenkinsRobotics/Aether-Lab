/** "One worm's life": the pixel art, drawn here as character maps and packed into one atlas at startup.
 *  Every sprite is original to Aether Lab. Nothing in this file touches the DOM or the GPU, so it is unit-tested. */

export const TILE = 8;                                             // texels across one cell of the world
export const PAINT = ["#e5484d", "#3b82f6", "#a855f7", "#eab308"]; // red, blue, purple, yellow: the four dealt colours

type RGBA = readonly [number, number, number, number];
const hex = (h: string, a = 255): RGBA => [parseInt(h.slice(1, 3), 16), parseInt(h.slice(3, 5), 16), parseInt(h.slice(5, 7), 16), a];
const mix = (a: RGBA, b: RGBA, t: number): RGBA => [0, 1, 2, 3].map(i => Math.round(a[i] + (b[i] - a[i]) * t)) as unknown as RGBA;
const WHITE = hex("#ffffff"), INK = hex("#2a1a2e");

/** one letter, one colour. `1 2 3` are the light, middle and dark tones of a dealt colour and are filled in per colour. */
const BASE: Record<string, RGBA> = {
  o: INK, k: hex("#1d1420"), w: WHITE,
  a: hex("#f6ecd2"), b: hex("#d9c49a"), c: hex("#b3946a"),   // the snake: cream, tan, brown
  g: hex("#7ccf52"), G: hex("#3f8a35"),                       // a leaf
};
/** the three tones of one dealt colour. */
export function ramp(colour: string): Record<string, RGBA> {
  const c = hex(colour);
  return { 1: mix(c, WHITE, 0.5), 2: c, 3: mix(c, hex("#1a1030"), 0.38) };
}

// The snake. The head is drawn facing up and turned to its heading; body beads look the same from every side.
const HEAD = [
  "....oooo....",
  "..ooaaaaoo..",
  ".oaaaaaaaao.",
  ".oawwaawwao.",
  "oaawkaakwaao",
  "oaawkaakwaao",
  "oaaaaaaaaaao",
  "oabaaaaaabao",
  "oabbaaaabbao",
  ".obbbbbbbbo.",
  ".oobbbbbboo.",
  "..oooooooo..",
];
const withRows = (map: string[], from: number, rows: string[]) => map.map((row, i) => rows[i - from] ?? row);
const HEAD_BLINK = withRows(HEAD, 3, [".oaaaaaaaao.", "oakkkaakkkao", "oaaaaaaaaaao"]);
const HEAD_STUN = withRows(HEAD, 3, [".okakaakako.", "oaakaaaakaao", "oakakaakakao"]);   // crossed eyes: poisoned, or dead
const BODY = [
  ".oooooo.",
  "oaaaaaao",
  "oaaaaaao",
  "oaaaaaao",
  "oaaaaaao",
  "obaaaabo",
  "obbbbbbo",
  ".oooooo.",
];
const BODY2 = [
  ".oooooo.",
  "oaaaaaao",
  "obbbbbbo",
  "occcccco",
  "obbbbbbo",
  "obaaaabo",
  "obbbbbbo",
  ".oooooo.",
];
const TAIL = [
  "........",
  "..oooo..",
  ".oaaaao.",
  ".oaaaao.",
  ".obaabo.",
  ".obbbbo.",
  "..oooo..",
  "........",
];

// Food, bonus and poison are the same berry. Only the dealt colour differs.
const BERRY = [
  ".....oo...",
  "....oggo..",
  "..ooogoo..",
  ".o122o22o.",
  "o11222222o",
  "o12222222o",
  "o22222223o",
  "o22222233o",
  ".o222233o.",
  "..oooooo..",
];

// The predator: a round animal with two ears, teeth and four feet. Two walking frames and a sleeping one.
const PRED_A = [
  "................",
  "...o........o...",
  "..o2o......o2o..",
  "..o22oooooo22o..",
  ".o122222222223o.",
  ".o122222222223o.",
  "o12ww222222ww23o",
  "o12wk222222kw23o",
  "o12wk222222kw23o",
  "o122222oo222223o",
  "o1222kwkkwk2223o",
  ".o222222222233o.",
  ".o322222222333o.",
  "..oo33333333oo..",
  "..o3o.oooo.o3o..",
  "..oo........oo..",
];
const PRED_B = withRows(PRED_A, 14, [".o3o..oooo..o3o.", ".oo..........oo."]);
const PRED_REST = withRows(withRows(PRED_A, 1, ["................", "..oo........oo..", ".o22oooooooo22o."]),
  6, ["o12222222222223o", "o12kkk2222kkk23o", "o12222222222223o", "o12222222222223o", "o12222222222223o"]);

const SPARK = ["..w..", "..w..", "wwwww", "..w..", "..w.."];
const SPARK_SMALL = [".w.", "www", ".w."];
const FONT: Record<string, string[]> = {
  0: ["###", "#.#", "#.#", "#.#", "###"], 1: [".#.", "##.", ".#.", ".#.", "###"], 2: ["###", "..#", "###", "#..", "###"],
  3: ["###", "..#", "###", "..#", "###"], 4: ["#.#", "#.#", "###", "..#", "..#"], 5: ["###", "#..", "###", "..#", "###"],
  6: ["###", "#..", "###", "#.#", "###"], 7: ["###", "..#", "..#", "..#", "..#"], 8: ["###", "#.#", "###", "#.#", "###"],
  9: ["###", "#.#", "###", "..#", "###"], "+": ["...", ".#.", "###", ".#.", "..."], "-": ["...", "...", "###", "...", "..."],
  z: ["###", "..#", ".#.", "#..", "###"],
};
/** the glyphs of the floating numbers, in atlas order: digits, then plus, then minus. */
export const GLYPHS = "0123456789+-";

/** a white shape with a dark line around it, one texel bigger on every side. */
function outlined(rows: string[]): string[] {
  const h = rows.length, w = rows[0].length, on = (x: number, y: number) => rows[y]?.[x] === "#";
  return Array.from({ length: h + 2 }, (_, y) => Array.from({ length: w + 2 }, (_, x) => {
    if (on(x - 1, y - 1)) return "w";
    for (let dy = -1; dy <= 1; dy++) for (let dx = -1; dx <= 1; dx++) if (on(x - 1 + dx, y - 1 + dy)) return "o";
    return ".";
  }).join(""));
}
/** the same sprite, every tone turned white: shown for a moment when the snake is hurt. */
const flash = (rows: string[]) => rows.map(row => row.replace(/[^.o]/g, "w"));

export type Sprite = { name: string; w: number; h: number; px: Uint8Array };
export function raster(name: string, rows: string[], palette: Record<string, RGBA> = BASE): Sprite {
  const h = rows.length, w = rows[0].length, px = new Uint8Array(w * h * 4);
  rows.forEach((row, y) => {
    if (row.length !== w) throw new Error(`sprite ${name}: row ${y} is ${row.length} wide, not ${w}`);
    for (let x = 0; x < w; x++) {
      if (row[x] === ".") continue;
      const colour = palette[row[x]] ?? BASE[row[x]];
      if (!colour) throw new Error(`sprite ${name}: no colour for "${row[x]}"`);
      px.set(colour, (y * w + x) * 4);
    }
  });
  return { name, w, h, px };
}
/** a soft dark oval that sits under a creature or a berry. */
function shadow(): Sprite {
  const w = 12, h = 5, px = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const dx = (x + 0.5 - w / 2) / (w / 2), dy = (y + 0.5 - h / 2) / (h / 2);
    if (dx * dx + dy * dy <= 1) px.set([12, 30, 16, 80], (y * w + x) * 4);
  }
  return { name: "shadow", w, h, px };
}

/** every sprite of the lesson, before packing. */
export function sprites(): Sprite[] {
  const list = [
    raster("head", HEAD), raster("headBlink", HEAD_BLINK), raster("headStun", HEAD_STUN), raster("headFlash", flash(HEAD)),
    raster("body", BODY), raster("body2", BODY2), raster("tail", TAIL),
    raster("bodyFlash", flash(BODY)), raster("tailFlash", flash(TAIL)),
    shadow(), raster("spark", SPARK), raster("sparkSmall", SPARK_SMALL), raster("zz", outlined(FONT.z)),
    ...[...GLYPHS].map(ch => raster(`glyph${ch}`, outlined(FONT[ch]))),
  ];
  PAINT.forEach((colour, i) => {
    const tones = { ...BASE, ...ramp(colour) };
    list.push(raster(`berry${i}`, BERRY, tones), raster(`predA${i}`, PRED_A, tones), raster(`predB${i}`, PRED_B, tones), raster(`predRest${i}`, PRED_REST, tones));
  });
  return list;
}

/** All the sprites in one RGBA image. Row 0 of `data` is the top of the image; `uv` holds u0, v0, u1, v1 per sprite
 *  with v measured down from that row; `size` holds each sprite's width and height in world cells. */
export type Atlas = { width: number; height: number; data: Uint8Array; count: number; uv: Float32Array; size: Float32Array; id: Record<string, number> };

export function buildAtlas(list: Sprite[] = sprites(), width = 128): Atlas {
  const at: { x: number; y: number }[] = [];
  let x = 1, y = 1, shelf = 0;
  for (const s of list) {                                          // shelves, with a clear texel between neighbours
    if (x + s.w + 1 > width) { x = 1; y += shelf + 1; shelf = 0; }
    at.push({ x, y });
    x += s.w + 1; shelf = Math.max(shelf, s.h);
  }
  let height = 16;
  while (height < y + shelf + 1) height *= 2;
  const data = new Uint8Array(width * height * 4), uv = new Float32Array(list.length * 4), size = new Float32Array(list.length * 2);
  const id: Record<string, number> = {};
  list.forEach((s, i) => {
    for (let row = 0; row < s.h; row++) data.set(s.px.subarray(row * s.w * 4, (row + 1) * s.w * 4), ((at[i].y + row) * width + at[i].x) * 4);
    uv.set([at[i].x / width, at[i].y / height, (at[i].x + s.w) / width, (at[i].y + s.h) / height], i * 4);
    size.set([s.w / TILE, s.h / TILE], i * 2);
    if (s.name in id) throw new Error(`two sprites are called ${s.name}`);
    id[s.name] = i;
  });
  return { width, height, data, count: list.length, uv, size, id };
}

/** a colour channel 0-255 as the renderer's working (linear) value 0-1: vertex tints are given this way. */
export const linear = (c: number) => { const v = c / 255; return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4; };
