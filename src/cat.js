// The example picture. The cartoon and its mask are drawn from the same paths, so they always line up.
import { insideDistance, moved } from "./geometry.js";

export const CAT_W = 256, CAT_H = 192;

function body(g) {
  g.beginPath();
  g.moveTo(88, 70); g.bezierCurveTo(60, 88, 46, 132, 54, 160); g.bezierCurveTo(56, 178, 66, 184, 80, 184);
  g.lineTo(136, 184); g.bezierCurveTo(150, 184, 160, 178, 162, 160); g.bezierCurveTo(170, 132, 156, 88, 128, 70);
  g.closePath();
}
function head(g) { g.beginPath(); g.ellipse(108, 56, 30, 25, 0, 0, 7); }
function ears(g) {
  g.beginPath();
  g.moveTo(79, 52); g.lineTo(77, 13); g.lineTo(104, 32); g.closePath();
  g.moveTo(137, 52); g.lineTo(139, 13); g.lineTo(112, 32); g.closePath();
}
function tailLine(g) {
  g.beginPath(); g.moveTo(140, 178); g.bezierCurveTo(196, 190, 232, 164, 218, 130); g.bezierCurveTo(209, 108, 184, 112, 188, 132);
}
function silhouette(g, tail = true) {
  if (tail) { g.lineWidth = 9; g.lineCap = "round"; tailLine(g); g.stroke(); }
  body(g); g.fill(); ears(g); g.fill(); head(g); g.fill();
}

function rasterize(draw) {
  const g = new OffscreenCanvas(CAT_W, CAT_H).getContext("2d");
  draw(g);
  const d = g.getImageData(0, 0, CAT_W, CAT_H).data;
  return Uint8Array.from({ length: CAT_W * CAT_H }, (_, i) => (d[i * 4 + 3] > 127 ? 1 : 0));
}

/** The cartoon, drawn at `scale` times the mask's size so it stays sharp. */
export function drawCat(scale = 4) {
  const canvas = new OffscreenCanvas(CAT_W * scale, CAT_H * scale), g = canvas.getContext("2d");
  g.scale(scale, scale);
  const FUR = "#f6a945", DARK = "#c96f1d", CREAM = "#ffe7c2", LINE = "#4a2a1a";

  g.fillStyle = "#cfe9e4"; g.fillRect(0, 0, CAT_W, CAT_H);
  g.fillStyle = "#fff6dc"; g.beginPath(); g.roundRect(176, 16, 58, 62, 4); g.fill();
  g.fillStyle = "#9fd3ec"; g.fillRect(181, 21, 22.5, 52); g.fillRect(206.5, 21, 22.5, 52);
  g.fillStyle = "#e7c9a0"; g.fillRect(0, 158, CAT_W, 34);
  g.fillStyle = "#d9b586"; g.fillRect(0, 158, CAT_W, 2.5);

  g.fillStyle = g.strokeStyle = FUR; silhouette(g);

  // Stripes and belly are clipped to the body and head, so the picture never leaves the mask.
  g.save(); body(g); g.clip();
  g.fillStyle = CREAM; g.beginPath(); g.ellipse(108, 142, 27, 40, 0, 0, 7); g.fill();
  g.strokeStyle = DARK; g.lineWidth = 5; g.lineCap = "round";
  for (const y of [108, 126, 144]) {
    g.beginPath(); g.moveTo(44, y); g.lineTo(67, y + 5); g.moveTo(174, y); g.lineTo(149, y + 5); g.stroke();
  }
  g.restore();
  g.save(); head(g); g.clip();
  g.strokeStyle = DARK; g.lineWidth = 4; g.lineCap = "round";
  g.beginPath(); for (const x of [98, 108, 118]) { g.moveTo(x, 28); g.lineTo(x, x === 108 ? 42 : 38); } g.stroke();
  g.restore();
  g.fillStyle = "#f7b7b2"; g.beginPath();
  g.moveTo(83, 38); g.lineTo(81.5, 22); g.lineTo(94, 32); g.closePath();
  g.moveTo(133, 38); g.lineTo(134.5, 22); g.lineTo(122, 32); g.closePath(); g.fill();

  g.fillStyle = CREAM; g.beginPath(); g.ellipse(101.5, 67, 8.5, 6.5, 0, 0, 7); g.ellipse(114.5, 67, 8.5, 6.5, 0, 0, 7); g.fill();
  g.fillStyle = "#fff"; g.beginPath(); g.ellipse(95, 54, 7, 8, 0, 0, 7); g.fill(); g.beginPath(); g.ellipse(121, 54, 7, 8, 0, 0, 7); g.fill();
  g.fillStyle = LINE; g.beginPath(); g.ellipse(96, 55, 4, 5.6, 0, 0, 7); g.fill(); g.beginPath(); g.ellipse(120, 55, 4, 5.6, 0, 0, 7); g.fill();
  g.fillStyle = "#fff"; g.beginPath(); g.arc(97.4, 52.6, 1.5, 0, 7); g.fill(); g.beginPath(); g.arc(121.4, 52.6, 1.5, 0, 7); g.fill();
  g.fillStyle = "#e5697d"; g.beginPath(); g.moveTo(104.5, 61.5); g.lineTo(111.5, 61.5); g.lineTo(108, 65.5); g.closePath(); g.fill();
  g.strokeStyle = LINE; g.lineWidth = 1.3;
  g.beginPath(); g.moveTo(108, 65.5); g.quadraticCurveTo(107, 70.5, 102, 69.5); g.moveTo(108, 65.5); g.quadraticCurveTo(109, 70.5, 114, 69.5); g.stroke();
  g.lineWidth = 0.9; g.beginPath();
  for (const s of [-1, 1]) for (const dy of [-2, 3]) { g.moveTo(108 + s * 14, 65 + dy / 2); g.lineTo(108 + s * 27, 63 + dy * 1.6); }
  g.stroke();
  g.lineWidth = 1.6; g.beginPath();
  for (const x of [88, 95, 121, 128]) { g.moveTo(x, 177); g.lineTo(x, 183); }
  g.stroke();
  return canvas;
}

// A smooth, repeatable wobble, so a prediction looks like a model's and not like a copy.
const wobble = (i) => {
  const x = i % CAT_W, y = (i / CAT_W) | 0;
  return 1.1 * Math.sin(x / 8 + 1) * Math.cos(y / 10) + 0.7 * Math.sin((x + y) / 6);
};
const grown = (m, by) => Uint8Array.from(insideDistance(m, CAT_W, CAT_H), (d, i) => (d + by + wobble(i) > 0 ? 1 : 0));

export const CAT = rasterize((g) => silhouette(g));
const NO_TAIL = rasterize((g) => silhouette(g, false));
const DOT = rasterize((g) => { g.beginPath(); g.arc(228, 100, 5, 0, 7); g.fill(); });

/** Example predictions for the cat: id -> [label, function that makes the mask]. */
export const EXAMPLES = {
  tail: ["Missing tail", () => grown(NO_TAIL, 0)],
  close: ["Close match", () => grown(CAT, 0)],
  dot: ["Stray dot", () => grown(CAT, 0).map((v, i) => v | DOT[i])],
  shift: ["Shifted", () => moved(CAT, 8, 5, CAT_W, CAT_H)],
  fat: ["Too fat", () => grown(CAT, 5)],
  empty: ["Empty", () => new Uint8Array(CAT_W * CAT_H)],
};
