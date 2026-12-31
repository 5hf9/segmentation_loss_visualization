/**
 * Binary cross entropy. This is the worked example: the other losses follow the same shape.
 *
 *   L = (1/N) · Σ [ −t·log(p) − (1−t)·log(1−p) ]
 *
 * Inputs
 *   p    Float64Array, the predicted probability of each pixel, always strictly between 0 and 1
 *   t    Uint8Array, the truth of each pixel, 0 or 1
 * Both are flat: pixel (x, y) is at index y * width + x. In NumPy terms, they are already .ravel()ed.
 *
 * Output
 *   value  one number, the loss
 *   grad   Float64Array, where grad[i] is dL/dp[i]
 *
 * The derivative, for one pixel:
 *   d/dp [ −t·log(p) ]          = −t / p
 *   d/dp [ −(1−t)·log(1−p) ]    = (1−t) / (1−p)      the inner −1 cancels the outer minus
 * Each pixel appears in only one term of the sum, so no other pixel affects its gradient.
 * The 1/N from the mean stays in front.
 */
export function bce(p, t) {
  const n = p.length;
  const grad = new Float64Array(n); // like np.zeros(n)
  let sum = 0;

  for (let i = 0; i < n; i++) {
    sum += -t[i] * Math.log(p[i]) - (1 - t[i]) * Math.log(1 - p[i]);
    grad[i] = (-t[i] / p[i] + (1 - t[i]) / (1 - p[i])) / n;
  }

  return { value: sum / n, grad };
}
