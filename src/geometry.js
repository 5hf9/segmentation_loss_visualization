// Distances on a pixel grid. A mask is a Uint8Array of 0s and 1s, stored row by row.

const FAR = 1e20;

// One line of the exact distance transform (Felzenszwalb & Huttenlocher, 2012):
// every point q lifts a parabola to height f[q]; the lowest parabola at p gives the answer.
function transformLine(f, n, out, v, z) {
  let k = 0;
  v[0] = 0;
  z[0] = -Infinity;
  z[1] = Infinity;
  for (let q = 1; q < n; q++) {
    let s;
    do {
      const r = v[k];
      s = (f[q] + q * q - f[r] - r * r) / (2 * (q - r));
    } while (s <= z[k] && --k > -1);
    k++;
    v[k] = q;
    z[k] = s;
    z[k + 1] = Infinity;
  }
  for (let q = 0, j = 0; q < n; q++) {
    while (z[j + 1] < q) j++;
    const d = q - v[j];
    out[q] = d * d + f[v[j]];
  }
}

/** Squared distance from every pixel to the nearest marked pixel (about 1e20 if none is marked). */
export function squaredDistance(marked, w, h) {
  const n = Math.max(w, h);
  const f = new Float64Array(n), d = new Float64Array(n), z = new Float64Array(n + 1);
  const v = new Int32Array(n);
  const g = new Float64Array(w * h);
  for (let i = 0; i < g.length; i++) g[i] = marked[i] ? 0 : FAR;
  for (let x = 0; x < w; x++) {
    for (let y = 0; y < h; y++) f[y] = g[y * w + x];
    transformLine(f, h, d, v, z);
    for (let y = 0; y < h; y++) g[y * w + x] = d[y];
  }
  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) f[x] = g[y * w + x];
    transformLine(f, w, d, v, z);
    for (let x = 0; x < w; x++) g[y * w + x] = d[x];
  }
  return g;
}

const invert = (mask) => mask.map((v) => 1 - v);

/** Distance to the outline, POSITIVE inside the mask. Used to soften a prediction. */
export function insideDistance(mask, w, h) {
  const toOutside = squaredDistance(invert(mask), w, h), toInside = squaredDistance(mask, w, h);
  return Float64Array.from(mask, (v, i) => (v ? Math.sqrt(toOutside[i]) - 0.5 : 0.5 - Math.sqrt(toInside[i])));
}

/**
 * The boundary loss's distance map φ, NEGATIVE inside the truth (Kervadec et al., 2019).
 * Outside: distance to the nearest object pixel. Inside: −(distance to the nearest background pixel − 1).
 * An empty or full truth has no outline, so φ is 0 everywhere.
 */
export function boundaryMap(truth, w, h) {
  const phi = new Float64Array(truth.length);
  const count = truth.reduce((n, v) => n + v, 0);
  if (count === 0 || count === truth.length) return phi;
  const toOutside = squaredDistance(invert(truth), w, h), toInside = squaredDistance(truth, w, h);
  for (let i = 0; i < phi.length; i++) phi[i] = truth[i] ? 1 - Math.sqrt(toOutside[i]) : Math.sqrt(toInside[i]);
  return phi;
}

/** The mask moved by whole pixels. Pixels that leave the frame are lost. */
export function moved(m, dx, dy, w, h) {
  const o = new Uint8Array(w * h);
  for (let y = 0; y < h; y++) for (let x = 0; x < w; x++) {
    const a = x - dx, b = y - dy;
    if (a >= 0 && b >= 0 && a < w && b < h) o[y * w + x] = m[b * w + a];
  }
  return o;
}
