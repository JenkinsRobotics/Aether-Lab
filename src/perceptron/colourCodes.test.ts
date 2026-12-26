import { expect, test } from "vitest";
import data from "./colourCodes.json";
import rec from "./colourCodes.replay.json";
import { forward, nearest, NETS, onWires, sense } from "./colourCodesSim";

const close = (a: number[], b: number[], tol: number) => a.every((v, i) => Math.abs(v - b[i]) < tol);

// The five saved networks (labs/perceptron/ep08_colour_codes/models/), 128 looks each at every noise level: the
// app's forward pass must give the real network's hidden values and exactly its code outputs, and the app's reader
// must name the same colour (labs/perceptron/ep08_colour_codes/export_lesson.py).
test("the app's forward pass and reader match the real networks", () => {
  expect(Object.keys(rec.nets).sort()).toEqual(Object.keys(NETS).sort());
  for (const [key, r] of Object.entries(rec.nets)) {
    const net = NETS[key];
    expect(r.looks.length).toBe(128);
    for (const look of r.looks) {
      const { hidden, code } = forward(net, look.x);
      expect(close(hidden, look.hidden, 1e-9)).toBe(true);
      expect(code).toEqual(look.code);                                 // 0 / 1 and -1 / 0 / +1 outputs: exact
      expect(nearest(code, net.table)).toEqual({ index: look.nearest, alone: look.alone });
    }
  }
});

// Two colours at once, as colour_codes.py's Part C reads them: 28 pairs x 16 looks for each 8-colour network.
test("two colours on the same wires are read as in Python", () => {
  for (const [key, r] of Object.entries(rec.nets)) {
    if (!("two" in r) || !r.two) continue;
    const net = NETS[key];
    expect(r.two.length).toBe(28 * 16);
    for (const q of r.two) expect(nearest(onWires(q.a, q.b), net.pairs!)).toEqual({ index: q.nearest, alone: q.alone });
    expect(net.pairs_own!.filter(Boolean).length).toBe(data.measured.own[net.code as "shared, 3"]); // pairs with a pattern of their own = results.json
  }
});

test("the sensors mix red, green and blue light as in Python", () => {
  for (const s of rec.sensed) expect(close(sense(data.rgb[data.colours.indexOf(s.colour)]), s.x, 1e-6)).toBe(true);
});

// Every weight the app runs is -1, 0 or +1 times its layer's one scale.
test("every weight is -1, 0 or +1 times one scale per layer", () => {
  for (const net of Object.values(NETS)) for (const L of [net.hid, net.out])
    for (const w of L.w.flat()) expect([-1, 0, 1]).toContain(Math.round(w / L.scale * 1e9) / 1e9);
});
