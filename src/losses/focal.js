import { NotBuilt } from "./not-built.js";

/**
 * Focal loss: cross entropy that turns itself down on pixels that are already right.
 *
 *   L = (1/N) · Σ [ −α·t·(1−p)^γ·log(p) − (1−α)·(1−t)·p^γ·log(1−p) ]
 *
 * It is a per-pixel loss like bce.js, so one loop is enough. Powers are written p ** gamma.
 *
 * On paper, before you code:
 *   1. Take t = 1 only. (1−p)^γ·log(p) is a product, so use the product rule.
 *   2. Do the same for t = 0.
 *   3. Check: with γ = 0 and α = 0.5 you should get exactly half of BCE.
 */
export function focal(p, t, { params }) {
  const { alpha, gamma } = params;

  // TODO

  throw new NotBuilt("focal"); // delete this line when you start
}
