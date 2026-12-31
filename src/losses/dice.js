/**
 * Soft Dice loss.
 *
 *   L = 1 − A / B        A = 2·Σ p·t + ε        B = Σp + Σt + ε
 *
 * Inputs and output are the same as in bce.js.
 *
 * The derivative, from the quotient rule:
 *   dA/dp[i] = 2·t[i]        dB/dp[i] = 1        (ε is a constant, so it drops out)
 *   dL/dp[i] = −(2·t[i]·B − A) / B²
 * A and B are sums over the whole image, so they must be complete before the gradient loop starts.
 */
export function dice(p, t, { params }) {
  const n = p.length;
  const grad = new Float64Array(n);
  let a = params.eps;
  let b = params.eps;

  for (let i = 0; i < n; i++) {
    a += 2 * p[i] * t[i];
    b += p[i] + t[i];
  }

  for (let i = 0; i < n; i++) {
    grad[i] = -(2 * t[i] * b - a) / (b * b);
  }

  return { value: 1 - a / b, grad };
}
