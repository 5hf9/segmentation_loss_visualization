import { NotBuilt } from "./not-built.js";

/**
 * Soft Dice loss.
 *
 *   L = 1 − (2·TP + ε) / (Σp + Σt + ε)        TP = Σ p·t
 *
 * Read bce.js first: the inputs and the output are the same.
 *
 * What is new here: p[i] appears in the top AND the bottom of the fraction, and both are sums
 * over the whole image. So you need two loops: one for the sums, one for the gradient.
 *
 * On paper, before you code:
 *   1. Call the top A and the bottom B. What is dA/dp[i]? What is dB/dp[i]?
 *   2. Put them into the quotient rule.
 *   3. Check the sign: where t = 1, should raising p[i] raise the loss or lower it?
 */
export function dice(p, t, { params }) {
  const { eps } = params;

  // TODO: 1. loop once to get TP, Σp and Σt
  //       2. compute the value       (its test can pass before the gradient is done)
  //       3. loop again to fill grad

  throw new NotBuilt("dice"); // delete this line when you start
}
