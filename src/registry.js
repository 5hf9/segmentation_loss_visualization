// The list of losses the page offers, with their parameters.
// To add one: an entry here, src/losses/<id>.js, an entry in src/content.js, and its formula in
// tools/make_fixtures.py. The menu, sliders and tests pick it up from there.
// A parameter with min/max gets a slider; one without is a fixed constant.
import { NotBuilt } from "./losses/not-built.js";

const eps = (value) => ({ value, symbol: "ε" });

/** Loss families, in menu order (Ma, 2020, https://arxiv.org/abs/2005.13449). Empty ones are not shown. */
export const GROUPS = ["Distribution", "Region", "Boundary", "Compound"];

const LIST = [
  { id: "bce", group: "Distribution", name: "Cross entropy", params: {} },
  { id: "dice", group: "Region", name: "Dice", params: { eps: eps(1) } },
  { id: "tversky", group: "Region", name: "Tversky", params: {
    alpha: { value: 0.3, symbol: "α", label: "FP weight", min: 0, max: 1, step: 0.05 },
    beta: { value: 0.7, symbol: "β", label: "FN weight", min: 0, max: 1, step: 0.05 },
    eps: eps(0.5) } },
  { id: "f1", group: "Region", name: "F1", params: {} },
  { id: "iou", group: "Region", name: "IoU", params: { eps: eps(1) } },
  { id: "focal", group: "Distribution", name: "Focal", params: {
    alpha: { value: 0.25, symbol: "α", label: "object weight", min: 0, max: 1, step: 0.05 },
    gamma: { value: 2, symbol: "γ", label: "focusing", min: 0, max: 5, step: 0.25 } } },
  { id: "boundary", group: "Boundary", name: "Boundary", params: {} },
];

export const defaults = (loss) => Object.fromEntries(Object.entries(loss.params).map(([k, v]) => [k, v.value]));

// Each file is loaded on its own, so a typo in one loss cannot take down the others.
async function load(entry) {
  try {
    const run = (await import(`./losses/${entry.id}.js`))[entry.id];
    if (typeof run !== "function") throw new Error(`${entry.id}.js must export a function called ${entry.id}`);
    const loss = { ...entry, run, status: "ready" };
    try {
      run(Float64Array.of(0.6, 0.3), Uint8Array.of(1, 0), { params: defaults(entry), phi: Float64Array.of(0, 1) });
    } catch (error) {
      if (error instanceof NotBuilt) loss.status = "todo";
      else Object.assign(loss, { status: "broken", error });
    }
    return loss;
  } catch (error) {
    return { ...entry, status: "broken", error };
  }
}

/** Every loss, with status "ready", "todo" (still a stub) or "broken" (see .error). */
export const losses = await Promise.all(LIST.map(load));
