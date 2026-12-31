// A drawn mask is 0 or 1, but a network outputs probabilities. These functions bridge the two.
import { insideDistance } from "./geometry.js";

const Z_LIMIT = 10;
const P_MIN = 1e-6;

/** mask -> logits: zero on the outline, growing with distance from it. `sharpness` is logits per pixel. */
export function toLogits(mask, w, h, sharpness) {
  const z = insideDistance(mask, w, h);
  for (let i = 0; i < z.length; i++) z[i] = Math.max(-Z_LIMIT, Math.min(Z_LIMIT, sharpness * z[i]));
  return z;
}

/** logits -> probabilities, kept a hair away from 0 and 1 so that log(p) is finite. */
export const toProbabilities = (z) => z.map((v) => keepInside(1 / (1 + Math.exp(-v))));

export const keepInside = (p) => Math.max(P_MIN, Math.min(1 - P_MIN, p));

/** Chain rule: dL/dz = dL/dp · dp/dz, and for a sigmoid dp/dz = p(1 − p). */
export const toLogitGradient = (grad, p) => grad.map((g, i) => g * p[i] * (1 - p[i]));
