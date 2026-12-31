/** Weighted sum of losses. Gradients add the same way values do. parts: [{ weight, value, grad }] */
export function combine(parts) {
  const grad = new Float64Array(parts[0]?.grad.length ?? 0);
  let value = 0;
  for (const part of parts) {
    value += part.weight * part.value;
    for (let i = 0; i < grad.length; i++) grad[i] += part.weight * part.grad[i];
  }
  return { value, grad };
}
