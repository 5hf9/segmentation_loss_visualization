// Turns a gradient into colours. Zero is grey; the further from zero, the stronger the colour.
//   negative gradient -> training RAISES p here -> teal
//   positive gradient -> training LOWERS p here -> orange
const UP = [0, 138, 126], ZERO = [239, 239, 239], DOWN = [217, 84, 11];

/**
 * The gradient size that gets the full colour: the 99.5th percentile of |grad|.
 * The plain maximum would let one extreme pixel wash out all the others.
 */
export function scaleLimit(grad) {
  const size = Float64Array.from(grad, Math.abs).sort();
  const cut = size[Math.floor((size.length - 1) * 0.995)];
  return cut > 0 ? cut : size[size.length - 1] || 0;
}

/** Colours for a w × h gradient, as ImageData ready for putImageData(). */
export function heatmapImage(grad, w, h, limit) {
  const image = new ImageData(w, h), d = image.data; // four bytes per pixel: red, green, blue, opacity
  for (let i = 0; i < grad.length; i++) {
    const s = limit ? Math.max(-1, Math.min(1, grad[i] / limit)) : 0;
    const pole = s < 0 ? UP : DOWN, k = Math.abs(s);
    for (let c = 0; c < 3; c++) d[i * 4 + c] = ZERO[c] + (pole[c] - ZERO[c]) * k;
    d[i * 4 + 3] = 255;
  }
  return image;
}

/** A short number: 0.25, 12.3, or 2.1e-5 when it is tiny or huge. */
export function sci(v) {
  if (!Number.isFinite(v)) return String(v);
  const size = Math.abs(v), sign = v < 0 ? "−" : "";
  if (size === 0) return "0";
  return sign + (size >= 0.01 && size < 1e4 ? +size.toPrecision(3) : size.toExponential(1).replace("-", "−"));
}
