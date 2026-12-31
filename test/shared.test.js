import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { boundaryMap, insideDistance, moved } from "../src/geometry.js";
import { toLogits, toProbabilities, toLogitGradient } from "../src/soften.js";
import { combine } from "../src/combine.js";
import { bce } from "../src/losses/bce.js";
import { scaleLimit, sci } from "../src/heatmap.js";

const cases = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url)));

test("boundary map matches a brute-force distance", () => {
  for (const c of cases) {
    const phi = boundaryMap(Uint8Array.from(c.t), c.w, c.h);
    c.phi.forEach((v, i) => assert.ok(Math.abs(v - phi[i]) < 1e-9, `${c.name}, pixel ${i}: ${phi[i]} and ${v}`));
  }
});

test("softening keeps the mask: p > 0.5 exactly where the mask is 1", () => {
  const mask = Uint8Array.from(cases[0].t);
  for (const confidence of [0.1, 1, 5]) {
    const p = toProbabilities(toLogits(mask, cases[0].w, cases[0].h, confidence));
    assert.deepEqual(Uint8Array.from(p, (v) => (v > 0.5 ? 1 : 0)), mask);
  }
  assert.ok(insideDistance(mask, cases[0].w, cases[0].h).every(Number.isFinite));
});

test("chain rule: BCE's logit gradient is (p − t) / N", () => {
  const p = Float64Array.from(cases[0].p), t = Uint8Array.from(cases[0].t);
  toLogitGradient(bce(p, t).grad, p).forEach((g, i) => assert.ok(Math.abs(g - (p[i] - t[i]) / p.length) < 1e-12));
});

test("combine adds weighted values and gradients", () => {
  const out = combine([
    { weight: 2, value: 1, grad: Float64Array.of(1, 0) },
    { weight: 0.5, value: 4, grad: Float64Array.of(0, -2) },
  ]);
  assert.equal(out.value, 4);
  assert.deepEqual(out.grad, Float64Array.of(2, -1));
});

test("moved shifts pixels and drops those that leave the frame", () => {
  assert.deepEqual(moved(Uint8Array.of(1, 0, 0, 1), 1, 0, 2, 2), Uint8Array.of(0, 1, 0, 0));
});

test("heatmap scale ignores a few extreme pixels, and copes with all zeros", () => {
  const grad = new Float64Array(1000).fill(1);
  grad[0] = 1e6;
  assert.equal(scaleLimit(grad), 1);
  assert.equal(scaleLimit(new Float64Array(10)), 0);
  assert.equal(sci(0.0000213), "2.1e−5");
  assert.equal(sci(-0.25), "−0.25");
});
