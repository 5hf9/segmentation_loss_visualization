// Three questions for every loss:
//   1. Is the value right?      compared with PyTorch
//   2. Is the gradient right?   compared with a numerical estimate, then with PyTorch autograd
//   3. Does it survive empty and full masks?
// A loss that is still a stub shows up as "todo". Its real tests start once the NotBuilt line is gone.
import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { losses, defaults } from "../src/registry.js";
import { toLogits, toProbabilities } from "../src/soften.js";

const cases = JSON.parse(readFileSync(new URL("./fixtures.json", import.meta.url)))
  .map((c) => ({ ...c, p: Float64Array.from(c.p), t: Uint8Array.from(c.t), phi: Float64Array.from(c.phi) }));

const close = (a, b, tolerance) => Math.abs(a - b) <= tolerance * Math.max(1e-3, Math.abs(a), Math.abs(b));

function checkGradient(grad, expected, tolerance, c, source) {
  assert.ok(grad instanceof Float64Array, "grad must be a Float64Array");
  assert.equal(grad.length, expected.length, "grad needs one number per pixel");
  const wrong = [...expected.keys()].filter((i) => !close(grad[i], expected[i], tolerance));
  if (!wrong.length) return;
  const i = wrong[0], ratio = grad[i] / expected[i];
  const constant = wrong.length === grad.length && Number.isFinite(ratio) && ratio !== 0 && expected.every((e, j) => close(grad[j], e * ratio, 1e-4));
  const kinds = new Set(wrong.map((j) => c.t[j]));
  const clue = constant ? `Every pixel is off by the same factor: ${+ratio.toFixed(4)}.`
    : kinds.size === 1 && new Set(c.t).size === 2 ? `Only pixels with t = ${[...kinds][0]} are wrong.`
    : `${wrong.length} of ${grad.length} pixels are wrong.`;
  assert.fail(`${clue} First one, on ${c.name}: pixel ${i} (t = ${c.t[i]}, p = ${c.p[i]}) gives ${grad[i]}, ${source} gives ${expected[i]}.`);
}

function numericalGradient(run, c, ctx, h = 1e-5) {
  return Float64Array.from(c.p, (_, i) => {
    const up = c.p.slice(), down = c.p.slice();
    up[i] += h; down[i] -= h;
    return (run(up, c.t, ctx).value - run(down, c.t, ctx).value) / (2 * h);
  });
}

for (const loss of losses) {
  const { id, run } = loss;
  if (loss.status === "todo") {
    test(`${id}: waiting for you in src/losses/${id}.js`, (t) => t.todo("not built yet"));
    continue;
  }
  if (!run) {
    test(`${id}: loads`, () => { throw loss.error; });
    continue;
  }
  const each = (check) => () => {
    for (const c of cases) for (const r of c.runs.filter((x) => x.loss === id)) check(c, r, { params: r.params, phi: c.phi });
  };

  test(`${id}: value matches PyTorch`, each((c, r, ctx) => {
    const { value } = run(c.p, c.t, ctx);
    assert.ok(close(value, r.value, 1e-9), `on ${c.name}: got ${value}, PyTorch gives ${r.value}`);
  }));
  test(`${id}: gradient matches a numerical estimate`, each((c, r, ctx) => {
    checkGradient(run(c.p, c.t, ctx).grad, numericalGradient(run, c, ctx), 1e-5, c, "the numerical estimate");
  }));
  test(`${id}: gradient matches PyTorch`, each((c, r, ctx) => {
    checkGradient(run(c.p, c.t, ctx).grad, r.grad, 1e-9, c, "PyTorch");
  }));
  test(`${id}: leaves its inputs unchanged`, each((c, r, ctx) => {
    const p = c.p.slice(), t = c.t.slice();
    run(p, t, ctx);
    assert.deepEqual(p, c.p); assert.deepEqual(t, c.t);
  }));
  test(`${id}: stays finite on empty and full masks`, () => {
    const n = 20, empty = new Uint8Array(n), full = new Uint8Array(n).fill(1);
    for (const truth of [empty, full]) for (const pred of [empty, full]) {
      const p = toProbabilities(toLogits(pred, 5, 4, 5));
      const { value, grad } = run(p, truth, { params: defaults(loss), phi: new Float64Array(n) });
      assert.ok(Number.isFinite(value), `the value is ${value}`);
      assert.ok(grad.every(Number.isFinite), "the gradient has NaN or Infinity in it");
    }
  });
}

const f1 = losses.find((l) => l.id === "f1"), dice = losses.find((l) => l.id === "dice");
test("f1: gives the same result as Dice", (t) => {
  if (f1.status !== "ready" || dice.status !== "ready") return t.todo("needs both losses");
  for (const c of cases) {
    const a = f1.run(c.p, c.t, { params: {} }), b = dice.run(c.p, c.t, { params: defaults(dice) });
    assert.ok(close(a.value, b.value, 1e-12));
    checkGradient(a.grad, b.grad, 1e-9, c, "Dice");
  }
});
