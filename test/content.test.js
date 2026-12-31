import { test } from "node:test";
import assert from "node:assert/strict";
import { CONTENT, PAPERS } from "../src/content.js";
import { losses } from "../src/registry.js";

test("every loss has notes, and every point cites a known paper", () => {
  assert.deepEqual(Object.keys(CONTENT), losses.map((l) => l.id));
  for (const [id, c] of Object.entries(CONTENT)) {
    assert.ok(c.use.length && c.limits.length && c.symbols.length, id);
    for (const [text, paper, place] of [...c.use, ...c.limits]) {
      assert.ok(PAPERS[paper], `${id}: unknown paper "${paper}"`);
      assert.ok(place, `${id}: "${text}" has no place in the paper`);
    }
    assert.match(c.torch, new RegExp(`def ${id}_loss\\(logits, target`));
  }
});

test("maths in the text has matching $ signs", () => {
  for (const [id, c] of Object.entries(CONTENT)) {
    for (const text of [c.what, ...c.symbols.map((s) => s[1]), ...c.use.map((u) => u[0]), ...c.limits.map((l) => l[0])]) {
      assert.equal((text.match(/\$/g) ?? []).length % 2, 0, `${id}: ${text}`);
    }
  }
});
