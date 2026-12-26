import { expect, test } from "vitest";
import { type Event, Game, LIFE, S } from "./life";
import { GLYPHS, PAINT, TILE, buildAtlas, linear, sprites } from "./worldArt";
import { BORDER, GROUND, WILD, dealSeed, decorate, paintGround, paintWild, rng } from "./worldGround";
import { FOLLOW_HALF, SpriteBatch, WHOLE_HALF, WorldAnim, cellX, cellY, ease, followTarget, lerp, progress } from "./worldScene";

// What can be checked of the world view without a GPU: the art, the field, and the maths of a frame.
const deal = LIFE.brains[0].reference;

test("every sprite is drawn, named once, and fits the atlas without touching a neighbour", () => {
  const list = sprites(), atlas = buildAtlas(list);
  expect(new Set(list.map(s => s.name)).size).toBe(list.length);
  for (const name of ["head", "headBlink", "headStun", "headFlash", "body", "body2", "tail", "shadow", "spark", "zz", ...[...GLYPHS].map(c => `glyph${c}`),
    ...PAINT.flatMap((_, i) => [`berry${i}`, `predA${i}`, `predB${i}`, `predRest${i}`])]) expect(atlas.id[name], name).toBeGreaterThanOrEqual(0);
  const owner = new Int16Array(atlas.width * atlas.height).fill(-1);
  list.forEach((s, i) => {
    const x0 = Math.round(atlas.uv[i * 4] * atlas.width), y0 = Math.round(atlas.uv[i * 4 + 1] * atlas.height);
    expect(Math.round(atlas.uv[i * 4 + 2] * atlas.width) - x0).toBe(s.w);
    expect(atlas.size[i * 2]).toBe(s.w / TILE);
    for (let y = -1; y <= s.h; y++) for (let x = -1; x <= s.w; x++) {           // the sprite and a clear texel around it
      const at = (y0 + y) * atlas.width + x0 + x, inside = x >= 0 && y >= 0 && x < s.w && y < s.h;
      expect(x0 + x >= 0 && x0 + x < atlas.width && y0 + y >= 0 && y0 + y < atlas.height).toBe(true);
      if (inside) { expect(owner[at]).toBe(-1); owner[at] = i; expect([...atlas.data.subarray(at * 4, at * 4 + 4)]).toEqual([...s.px.subarray((y * s.w + x) * 4, (y * s.w + x) * 4 + 4)]); }
      else expect(atlas.data[at * 4 + 3], `${s.name} gutter`).toBe(0);
    }
  });
  expect(buildAtlas().data).toEqual(atlas.data);                               // built the same every time
});

test("food, bonus and poison are one drawing: the berries differ only in their dealt colour", () => {
  const list = sprites(), berry = PAINT.map((_, i) => list.find(s => s.name === `berry${i}`)!);
  const shape = (px: Uint8Array) => [...px].filter((_, i) => i % 4 === 3).join("");
  for (const b of berry) expect(shape(b.px)).toBe(shape(berry[0].px));
  expect(new Set(berry.map(b => b.px.join(","))).size).toBe(4);
  const pred = list.find(s => s.name === "predA0")!;
  expect(pred.w * pred.h).toBeGreaterThan(berry[0].w * berry[0].h);            // the predator is not a berry
});

test("the field is the same for the same seed and different for another", () => {
  const a = dealSeed(deal), other = dealSeed({ ...deal, hunter: (deal.hunter + 1) % (S * S) });
  expect(dealSeed({ ...deal })).toBe(a);
  expect(other).not.toBe(a);
  expect(decorate(a)).toEqual(decorate(a));
  expect(decorate(a)).not.toEqual(decorate(other));
  const first = paintGround(a);
  expect(paintGround(a)).toEqual(first);
  expect(paintGround(other)).not.toEqual(first);
  const r = rng(5), r2 = rng(5);
  expect([r(), r(), r()]).toEqual([r2(), r2(), r2()]);
});

test("the field is opaque grass with decorations inside it, a hedge around it and clear corners", () => {
  const seed = dealSeed(deal), px = paintGround(seed), { decor, patches } = decorate(seed);
  const alpha = (x: number, y: number) => px[(y * GROUND + x) * 4 + 3];
  const edge = BORDER * TILE;
  for (let y = edge; y < GROUND - edge; y += 7) for (let x = edge; x < GROUND - edge; x += 7) {
    expect(alpha(x, y)).toBe(255);
    expect(px[(y * GROUND + x) * 4 + 1]).toBeGreaterThan(px[(y * GROUND + x) * 4 + 2]);       // green, or a white flower, never blue
  }
  expect(alpha(0, 0)).toBe(0); expect(alpha(GROUND - 1, GROUND - 1)).toBe(0);  // rounded corners show the page
  expect(alpha(GROUND / 2, 3)).toBe(255); expect(alpha(3, GROUND / 2)).toBe(255);   // the hedge
  expect(patches.length).toBeGreaterThan(8);
  expect(new Set(decor.map(d => d.kind)).size).toBe(4);
  for (const d of decor) expect(d.x >= 1 && d.y >= 1 && d.x < S * TILE - 2 && d.y < S * TILE - 2).toBe(true);
});

test("the maths of a frame: easing, progress, cells and the camera's follow", () => {
  expect([ease(-1), ease(0), ease(0.5), ease(1), ease(2)]).toEqual([0, 0, 0.5, 1, 1]);
  expect(lerp(2, 6, 0.25)).toBe(3);
  expect([progress(1, 1, 0.5), progress(1.25, 1, 0.5), progress(9, 1, 0.5), progress(1, 1, 0)]).toEqual([0, 0.5, 1, 1]);
  expect([cellX(0), cellY(0), cellX(S * S - 1), cellY(S * S - 1)]).toEqual([0.5, S - 0.5, S - 0.5, 0.5]);   // row 0 is the top
  expect(followTarget(30, 10, 0, 64)).toBe(30);
  expect(followTarget(2, 10, 0, 64)).toBe(10); expect(followTarget(63, 10, 0, 64)).toBe(54);                // never past the walls
  expect(followTarget(2, 40, 0, 64)).toBe(32);                                                               // wider than the world: centred
  expect(linear(0)).toBe(0); expect(linear(255)).toBeCloseTo(1, 9); expect(linear(128)).toBeCloseTo(0.2158, 3);
});

test("a sprite is a quad of four corners, turned to its heading", () => {
  const atlas = buildAtlas(), b = new SpriteBatch(atlas, 2), head = atlas.id.head;
  b.add(head, 10, 20, 2, 4, 0, 1, 0.5, 0.25, 1);
  expect([...b.position.subarray(0, 12)]).toEqual([9, 22, 0, 11, 22, 0, 9, 18, 0, 11, 18, 0]);              // top left, top right, bottom left, bottom right
  expect([...b.uv.subarray(0, 8)]).toEqual([0, 1, 2, 1, 0, 3, 2, 3].map(i => atlas.uv[head * 4 + i]));      // the image's top row at the top
  expect([...b.color.subarray(12, 16)]).toEqual([1, 0.5, 0.25, 1]);
  b.add(head, 10, 20, 2, 4, 1, 1, 1, 1, 1);                                                                 // heading right: the top of the drawing points to +x
  const p = b.position.subarray(12, 24), topMidX = (p[0] + p[3]) / 2, topMidY = (p[1] + p[4]) / 2;
  expect([topMidX, topMidY]).toEqual([12, 20]);
  b.add(head, 0, 0, 1, 1, 0, 1, 1, 1, 1);
  expect(b.count).toBe(2);                                                                                   // full: the third is dropped, not written
  expect([...b.index.subarray(0, 12)]).toEqual([0, 2, 1, 1, 2, 3, 4, 6, 5, 5, 6, 7]);
});

test("a slow move glides from where the snake was to where it is; a fast one snaps", () => {
  const atlas = buildAtlas(), batch = new SpriteBatch(atlas, S * S + 192), anim = new WorldAnim(atlas);
  const game = new Game(deal), events: Event[] = [];
  expect(anim.sync(game, events, 0, 10)).toBe(true);
  expect(anim.n).toBe(1);
  const x0 = anim.segX[0], y0 = anim.segY[0];
  expect([x0, y0]).toEqual([game.c + 0.5, S - (game.r + 0.5)]);
  events.push(...game.step(0));
  expect(anim.sync(game, events, 1, 10)).toBe(false);                          // one move at 10 a second: 0.1 s of glide
  expect(anim.n).toBe(2);
  expect([anim.prevX[0], anim.prevY[0]]).toEqual([x0, y0]);
  expect([anim.segX[1], anim.segY[1]]).toEqual([x0, y0]);                      // the body follows where the head was
  const moved = Math.hypot(anim.segX[0] - x0, anim.segY[0] - y0);
  expect(moved).toBe(1);
  anim.draw(batch, 1.05);
  expect(Math.hypot(anim.headX - x0, anim.headY - y0)).toBeCloseTo(0.5, 6);    // half way through
  expect(anim.moving).toBe(true);
  anim.draw(batch, 1.2);
  expect([anim.headX, anim.headY]).toEqual([anim.segX[0], anim.segY[0]]);
  expect(anim.moving).toBe(false);
  events.push(...game.step(0));
  anim.sync(game, events, 2, 600);                                             // 600 moves a second: no glide
  anim.draw(batch, 2);
  expect([anim.headX, anim.headY]).toEqual([anim.segX[0], anim.segY[0]]);
  for (let i = 0; i < 5; i++) events.push(...game.step(0));
  anim.sync(game, events, 3, 10);                                              // several moves in one frame: no glide either
  expect([...anim.prevX.subarray(0, anim.n)]).toEqual([...anim.segX.subarray(0, anim.n)]);
});

test("a whole life draws without a bad number, and what happens to the snake floats up as a number", () => {
  const atlas = buildAtlas(), batch = new SpriteBatch(atlas, S * S + 192), anim = new WorldAnim(atlas);
  const ref = LIFE.rulesGame, game = new Game(ref), events: Event[] = [];
  anim.sync(game, events, 0, 10);
  anim.draw(batch, 0);
  const quiet = batch.count;
  let happened = 0, most = 0, now = 0;
  ref.turns.forEach((turn, move) => {
    const evs = game.step(turn);
    events.push(...evs); happened += evs.length;
    if (events.length > 400) events.splice(0, events.length - 400);
    now += 0.016;
    const before = batch.count;
    anim.sync(game, events, now, move % 2 ? 10 : 600);
    anim.camera(0.016, move % 300 < 150, 1.3);
    anim.draw(batch, now);
    if (evs.length && !game.bonusThere) most = Math.max(most, batch.count - before);
    expect(anim.n).toBe(Math.min(game.length, game.own + 1));
    for (let i = 0; i < batch.count * 12; i++) if (!Number.isFinite(batch.position[i])) throw new Error(`bad position at move ${move}`);
    for (let i = 0; i < batch.count * 16; i++) if (!(batch.color[i] >= 0 && batch.color[i] <= 1)) throw new Error(`bad colour at move ${move}`);
    expect(Math.abs(anim.headX - anim.segX[0]) + Math.abs(anim.headY - anim.segY[0])).toBeLessThanOrEqual(1.3);
    expect(anim.half).toBeGreaterThanOrEqual(FOLLOW_HALF - 1e-9); expect(anim.half).toBeLessThanOrEqual(WHOLE_HALF + 1e-9);
    expect(anim.camX - anim.halfW).toBeGreaterThanOrEqual(-BORDER - 0.5 - anim.halfW);   // finite and near the world
    expect(Number.isFinite(anim.camX + anim.camY)).toBe(true);
  });
  expect(happened).toBeGreaterThan(3);
  expect(most).toBeGreaterThanOrEqual(2);                                      // a sign and at least one digit joined the frame
  expect(batch.count).toBeGreaterThan(quiet);
  expect(batch.count).toBeLessThanOrEqual(batch.capacity);
  expect(anim.sync(new Game(ref), [], now, 10)).toBe(true);                    // a new life starts clean
});

test("the land outside the hedge is opaque, darker than the field, and the same for the same seed", () => {
  const seed = dealSeed(deal), wild = paintWild(seed), field = paintGround(seed);
  expect(wild.length).toBe(WILD * WILD * 4);
  expect(paintWild(seed)).toEqual(wild);
  expect(paintWild(seed + 1)).not.toEqual(wild);
  let green = 0;
  for (let i = 0; i < WILD * WILD; i++) { expect(wild[i * 4 + 3]).toBe(255); green += wild[i * 4 + 1]; }
  let grass = 0, n = 0;
  for (let y = BORDER * TILE; y < GROUND - BORDER * TILE; y += 5) for (let x = BORDER * TILE; x < GROUND - BORDER * TILE; x += 5) { grass += field[(y * GROUND + x) * 4 + 1]; n++; }
  expect(green / (WILD * WILD)).toBeLessThan(grass / n - 20);                  // no mistaking it for the field
});

test("the camera frames the field, or the snake, in the part of the window the app's bars and cards leave clear", () => {
  const atlas = buildAtlas(), anim = new WorldAnim(atlas), game = new Game(deal);
  anim.sync(game, [], 0, 10);
  const inset = { left: 0.3, right: 0.1, top: 0.2, bottom: 0.1 }, aspect = 1500 / 900;
  /** the clear rectangle, in cells: left, right, bottom, top */
  const clear = () => [anim.camX - anim.halfW + 2 * anim.halfW * inset.left, anim.camX + anim.halfW - 2 * anim.halfW * inset.right,
    anim.camY - anim.halfH + 2 * anim.halfH * inset.bottom, anim.camY + anim.halfH - 2 * anim.halfH * inset.top];
  anim.camera(0, false, aspect, inset);                                        // the whole field
  let [l, r, b, t] = clear();
  expect(anim.halfW / anim.halfH).toBeCloseTo(aspect, 9);
  expect(l).toBeLessThanOrEqual(-BORDER); expect(r).toBeGreaterThanOrEqual(S + BORDER);
  expect(b).toBeLessThanOrEqual(-BORDER); expect(t).toBeGreaterThanOrEqual(S + BORDER);
  expect(Math.min(r - l, t - b)).toBeCloseTo(2 * WHOLE_HALF, 6);               // and no smaller than it has to be
  expect((l + r) / 2).toBeCloseTo(S / 2, 6); expect((b + t) / 2).toBeCloseTo(S / 2, 6);
  for (let i = 0; i < 400; i++) anim.camera(0.05, true, aspect, inset);        // following the snake
  [l, r, b, t] = clear();
  expect(Math.min(r - l, t - b)).toBeCloseTo(2 * FOLLOW_HALF, 3);
  expect(anim.headX).toBeGreaterThan(l); expect(anim.headX).toBeLessThan(r);
  expect(anim.headY).toBeGreaterThan(b); expect(anim.headY).toBeLessThan(t);
  const plain = new WorldAnim(atlas); plain.sync(game, [], 0, 10); plain.camera(0, false, 1.3);
  expect([plain.halfW, plain.halfH]).toEqual([WHOLE_HALF * 1.3, WHOLE_HALF]); // no inset: as before
  // the clear rectangle changes (a window opens at the right): one frame of gliding leaves the snake outside it ...
  inset.right = 0.55;
  anim.camera(0.016, true, aspect, inset);
  [l, r, b, t] = clear();
  expect(anim.headX).toBeGreaterThan(r);
  // ... so the view asks for a jump, and the snake is inside it on the very next frame
  anim.snap(); anim.camera(0.016, true, aspect, inset);
  [l, r, b, t] = clear();
  expect(anim.headX).toBeGreaterThan(l); expect(anim.headX).toBeLessThan(r);
  expect(anim.headY).toBeGreaterThan(b); expect(anim.headY).toBeLessThan(t);
});
