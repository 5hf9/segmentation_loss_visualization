import { NotBuilt } from "./not-built.js";
import { tversky } from "./tversky.js";

/**
 * Soft F1 loss: Tversky with α = β = 0.5 and ε = 0.5.
 *
 * No new maths: call tversky() with the right params. A test then checks that the result equals
 * your Dice loss exactly.
 *
 * On paper: put α = β = 0.5 into the Tversky formula and simplify until you reach Dice.
 * Why must ε be 0.5 here when Dice uses 1?
 */
export function f1(p, t) {
  // TODO

  throw new NotBuilt("f1"); // delete this line when you start
}
