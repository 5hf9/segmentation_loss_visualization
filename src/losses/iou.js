import { NotBuilt } from "./not-built.js";

/**
 * Soft IoU loss, also called Jaccard loss.
 *
 *   L = 1 − (TP + ε) / (Σp + Σt − TP + ε)        TP = Σ p·t
 *
 * The bottom is the union. Same plan as Dice, but the bottom now contains TP as well,
 * so its derivative depends on t[i].
 */
export function iou(p, t, { params }) {
  const { eps } = params;

  // TODO

  throw new NotBuilt("iou"); // delete this line when you start
}
