import { NotBuilt } from "./not-built.js";

/**
 * Tversky loss: Dice with separate prices for false alarms (α) and misses (β).
 *
 *   L = 1 − (TP + ε) / (TP + α·FP + β·FN + ε)
 *
 *   TP = Σ p·t        FP = Σ p·(1−t)        FN = Σ (1−p)·t
 *
 * On paper, before you code:
 *   1. The bottom now contains TP, FP and FN. Differentiate each one with respect to p[i].
 *   2. Work out the case t = 1 and the case t = 0 separately. It keeps the algebra short.
 */
export function tversky(p, t, { params }) {
  const { alpha, beta, eps } = params;

  // TODO

  throw new NotBuilt("tversky"); // delete this line when you start
}
