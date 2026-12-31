// The list of losses the page offers, with their parameters.
// A parameter with min/max gets a slider; one without is a fixed constant.
import { NotBuilt } from "./losses/not-built.js";

const eps = (value) => ({ value, symbol: "ε" });

const LIST = [
  { id: "bce", name: "Cross entropy", params: {} },
  { id: "dice", name: "Dice", params: { eps: eps(1) } },
  { id: "tversky", name: "Tversky", params: {
    alpha: { value: 0.3, symbol: "α", label: "price of extras", min: 0, max: 1, step: 0.05 },
    beta: { value: 0.7, symbol: "β", label: "price of misses", min: 0, max: 1, step: 0.05 },
    eps: eps(0.5) } },
  { id: "f1", name: "F1", params: {} },
  { id: "iou", name: "IoU", params: { eps: eps(1) } },
  { id: "focal", name: "Focal", params: {
    alpha: { value: 0.25, symbol: "α", label: "weight of the object", min: 0, max: 1, step: 0.05 },
    gamma: { value: 2, symbol: "γ", label: "focus on hard pixels", min: 0, max: 5, step: 0.25 } } },
  { id: "boundary", name: "Boundary", params: {} },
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
