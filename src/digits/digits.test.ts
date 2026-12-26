import { expect, test } from "vitest";
import { NET, argmax, centre, forward, sample } from "./digits";

test("the browser forward pass reads every stored example as its digit", () => {
  expect(NET.sizes).toEqual([784, 16, 16, 10]);
  NET.samples.forEach((hex, digit) => {
    const acts = forward(NET, sample(hex));
    expect(acts.map(a => a.length)).toEqual(NET.sizes);
    expect(argmax(acts[3])).toBe(digit);
    expect(acts[3].reduce((a, b) => a + b)).toBeCloseTo(1);
  });
});

test("centring moves a single lit pixel to the middle", () => {
  const img = Array(784).fill(0); img[2 * 28 + 3] = 1;
  const out = centre(img);
  expect(out[14 * 28 + 14] + out[13 * 28 + 13] + out[13 * 28 + 14] + out[14 * 28 + 13]).toBe(1);
  expect(centre(Array(784).fill(0)).every(v => v === 0)).toBe(true);
});
