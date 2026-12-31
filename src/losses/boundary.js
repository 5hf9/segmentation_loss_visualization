import { NotBuilt } from "./not-built.js";

/**
 * Boundary loss (Kervadec et al., 2019).
 *
 *   L = (1/N) · Σ φ·p
 *
 * phi (φ) is ready-made: a Float64Array with each pixel's distance to the truth outline,
 * NEGATIVE inside the object and positive outside. See boundaryMap() in ../geometry.js.
 *
 * Two things to notice once it works: the loss can be below zero, and the heatmap for dL/dp
 * does not change when you repaint the prediction. Can you say why from the formula?
 */
export function boundary(p, t, { phi }) {
  // TODO

  throw new NotBuilt("boundary"); // delete this line when you start
}
