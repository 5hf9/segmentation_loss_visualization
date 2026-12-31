import { CAT, CAT_W, CAT_H, EXAMPLES, drawCat } from "./cat.js";
import { CONTENT } from "./content.js";
import { boundaryMap, moved } from "./geometry.js";
import { heatmapImage, scaleLimit, sci } from "./heatmap.js";
import { defaults, losses } from "./registry.js";
import { toLogitGradient, toLogits, toProbabilities } from "./soften.js";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const picture = $("picture"), heat = $("heat");

// ---------- state ----------
let W = CAT_W, H = CAT_H, photo = drawCat();
let T = CAT.slice(), P = EXAMPLES.tail[1]();
let example = "tail", undo = [];
let loss = losses.find((l) => l.status === "ready");
const params = Object.fromEntries(losses.map((l) => [l.id, defaults(l)]));
const ui = { view: "masks", grad: "z", who: "P", brush: "1" };
let p, phi, result = null; // result: { value, grad } with grad already in the chosen view
let limit = 0, probe = null;

// ---------- calculation ----------
function soften() { p = toProbabilities(toLogits(P, W, H, +$("confidence").value)); }

function evaluate() {
  result = null;
  $("msg").textContent = "";
  try {
    const out = loss.run(p, T, { params: params[loss.id], phi });
    if (!Number.isFinite(out?.value)) throw new Error(`the value is ${out?.value}`);
    if (out.grad?.length !== p.length) throw new Error(`grad has ${out.grad?.length ?? "no"} entries, but there are ${p.length} pixels`);
    if (!out.grad.every(Number.isFinite)) throw new Error("grad contains NaN or Infinity");
    result = { value: out.value, grad: ui.grad === "z" ? toLogitGradient(out.grad, p) : out.grad };
  } catch (error) {
    $("msg").textContent = `${loss.name} stopped: ${error.message}. The code is in src/losses/${loss.id}.js.`;
  }
  limit = result ? scaleLimit(result.grad) : 0;
}

// ---------- drawing ----------
function fit(canvas) {
  const dpr = devicePixelRatio || 1, width = canvas.parentElement.clientWidth;
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round((width * H * dpr) / W);
  return [canvas.getContext("2d"), canvas.width / W, dpr];
}

function pixels(image) {
  const layer = new OffscreenCanvas(W, H);
  layer.getContext("2d").putImageData(image, 0, 0);
  return layer;
}

// Draws a line along every pixel border where the mask changes.
function outline(g, mask, k) {
  g.beginPath();
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    if (x + 1 < W && mask[i] !== mask[i + 1]) { g.moveTo((x + 1) * k, y * k); g.lineTo((x + 1) * k, (y + 1) * k); }
    if (y + 1 < H && mask[i] !== mask[i + W]) { g.moveTo(x * k, (y + 1) * k); g.lineTo((x + 1) * k, (y + 1) * k); }
  }
  g.stroke();
}

function drawPicture() {
  const [g, k, dpr] = fit(picture), image = new ImageData(W, H), d = image.data;
  const showP = ui.view === "p";
  for (let i = 0; i < p.length; i++) {
    const missed = T[i] && !P[i], extra = P[i] && !T[i];
    if (showP || extra) { d[i * 4] = 255; d[i * 4 + 1] = 72; d[i * 4 + 2] = 176; d[i * 4 + 3] = showP ? 255 * p[i] : 150; }
    else if (missed) { d[i * 4] = 47; d[i * 4 + 1] = 107; d[i * 4 + 2] = 255; d[i * 4 + 3] = 150; }
  }
  g.fillStyle = "#fff"; g.fillRect(0, 0, picture.width, picture.height);
  if (!showP) g.drawImage(photo, 0, 0, picture.width, picture.height);
  g.imageSmoothingEnabled = false;
  g.drawImage(pixels(image), 0, 0, picture.width, picture.height);
  g.lineCap = "square";
  for (const [mask, colour] of showP ? [[T, "#2f6bff"]] : [[T, "#2f6bff"], [P, "#ff48b0"]]) {
    g.strokeStyle = colour; g.lineWidth = 2 * dpr; outline(g, mask, k);
  }
  drawProbe(g, k, dpr);
}

function drawHeat() {
  const [g, k, dpr] = fit(heat);
  g.fillStyle = "#efefef"; g.fillRect(0, 0, heat.width, heat.height);
  if (result) {
    g.imageSmoothingEnabled = false;
    g.drawImage(pixels(heatmapImage(result.grad, W, H, limit)), 0, 0, heat.width, heat.height);
  }
  g.strokeStyle = "#1d114766"; g.lineWidth = dpr; outline(g, T, k);
  drawProbe(g, k, dpr);
}

function drawProbe(g, k, dpr) {
  if (!probe) return;
  const x = (probe[0] + 0.5) * k, y = (probe[1] + 0.5) * k, r = Math.max(6 * dpr, k);
  for (const [colour, width] of [["#fff", 5], ["#1d1147", 2]]) {
    g.strokeStyle = colour; g.lineWidth = width * dpr; g.strokeRect(x - r, y - r, 2 * r, 2 * r);
  }
}

// ---------- words and numbers ----------
const gradName = () => (ui.grad === "z" ? "dL/dz" : "dL/dp");

function showNumbers() {
  $("lossName").textContent = loss.name;
  $("value").textContent = result ? sci(result.value) : "–";
  let largest = 0;
  const sums = [0, 0, 0];
  result?.grad.forEach((v, i) => {
    const size = Math.abs(v);
    largest = Math.max(largest, size);
    sums[T[i] === P[i] ? 2 : T[i] ? 0 : 1] += size;
  });
  const more = largest > limit * 1.001 ? " or more" : "";
  $("lo").textContent = `${sci(-limit)}${limit ? more : ""}`;
  $("hi").textContent = `${limit ? "+" : ""}${sci(limit)}${limit ? more : ""}`;
  const total = sums[0] + sums[1] + sums[2];
  all("#share .s").forEach((row, i) => {
    const share = total ? (100 * sums[i]) / total : 0;
    row.querySelector("i").style.width = `${share}%`;
    row.querySelector("b").textContent = `${share.toFixed(0)}%`;
  });
  heat.setAttribute("aria-label", `Gradient heatmap for ${loss.name}. ${total ? `${((100 * sums[0]) / total).toFixed(0)}% of the push is on missed pixels, ${((100 * sums[1]) / total).toFixed(0)}% on extra pixels.` : ""} Arrow keys move the pixel reader.`);
  showProbe();
}

function showProbe() {
  if (!probe) { $("pixel").textContent = "Point at the heatmap to read one pixel."; return; }
  const [x, y] = probe, i = y * W + x;
  $("pixel").textContent = `Pixel (${x}, ${y}): t = ${T[i]}, p = ${p[i].toFixed(4)}, ${gradName()} = ${result ? sci(result.grad[i]) : "–"}`;
}

function showEquation(box, latex, plain) {
  if (window.katex) window.katex.render(latex, box, { displayMode: true, throwOnError: false });
  else box.textContent = plain;
}

function showNotes() {
  const c = CONTENT[loss.id];
  $("noteName").textContent = loss.name;
  $("what").textContent = c.what;
  $("look").textContent = c.look;
  showEquation($("formula"), c.formula, c.plain);
  $("gradientBox").hidden = !c.gradient;
  if (c.gradient) showEquation($("gradient"), c.gradient, c.gradient);
  for (const key of ["use", "watch"]) {
    $(key).replaceChildren(...c[key].map((text) => Object.assign(document.createElement("li"), { textContent: text })));
  }
}

function showControls() {
  for (const key of ["view", "grad", "who", "brush"]) {
    all(`[data-${key}]`).forEach((b) => b.setAttribute("aria-pressed", b.dataset[key] === ui[key]));
  }
  all("[data-loss]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.loss === loss.id));
  all("[data-example]").forEach((b) => b.setAttribute("aria-pressed", b.dataset.example === example));
  $("maskKeys").hidden = ui.view === "p";
  $("pKeys").hidden = ui.view !== "p";
  $("undo").disabled = !undo.length;
}

function showParams() {
  const sliders = Object.entries(loss.params).filter(([, s]) => s.min !== undefined);
  $("params").replaceChildren(...sliders.map(([key, s]) => {
    const label = document.createElement("label"), input = document.createElement("input"), out = document.createElement("output");
    Object.assign(input, { type: "range", min: s.min, max: s.max, step: s.step });
    input.value = params[loss.id][key];
    out.textContent = input.value;
    input.oninput = () => { params[loss.id][key] = +input.value; out.textContent = input.value; soon(REFRESH); };
    label.append(`${s.symbol}, ${s.label}`, input, out);
    return label;
  }));
}

// ---------- updates ----------
function refresh() {
  evaluate();
  showNumbers();
  showControls();
  drawPicture();
  drawHeat();
}
function maskChanged() { soften(); phi = boundaryMap(T, W, H); refresh(); }

// Three sizes of update, from small to large. Each one includes the ones before it.
const REDRAW = 0, REFRESH = 1, MASK_CHANGED = 2;
const RUN = [() => { drawPicture(); drawHeat(); }, refresh, maskChanged];
let queued = -1;
/** Update once before the next frame. If several events arrive, the largest update wins. */
function soon(level) {
  if (queued < 0) requestAnimationFrame(() => { const run = RUN[queued]; queued = -1; run(); });
  queued = Math.max(queued, level);
}

// ---------- controls ----------
function remember() {
  undo.push({ T: T.slice(), P: P.slice(), example });
  if (undo.length > 40) undo.shift();
}

$("losses").append(...losses.map((l) => {
  const b = document.createElement("button");
  b.dataset.loss = l.id;
  b.append(l.name);
  if (l.status !== "ready") {
    b.className = l.status;
    b.append(Object.assign(document.createElement("small"), { textContent: l.status === "todo" ? "not built yet" : "has an error" }));
  }
  b.onclick = () => {
    if (l.status === "ready") { loss = l; showParams(); showNotes(); refresh(); }
    else $("msg").textContent = l.status === "todo"
      ? `${l.name} is not built yet. Its place is src/losses/${l.id}.js.`
      : `${l.name} has an error in src/losses/${l.id}.js: ${l.error.message}`;
  };
  return b;
}));

$("examples").append(...Object.entries(EXAMPLES).map(([id, [name, make]]) => {
  const b = document.createElement("button");
  b.dataset.example = id;
  b.textContent = name;
  b.onclick = () => { remember(); T = CAT.slice(); P = make(); example = id; maskChanged(); };
  return b;
}));

$("share").innerHTML = ["Missed pixels", "Extra pixels", "Correct pixels"].map((name) => `<div class="s"><span>${name}</span><div><i></i></div><b></b></div>`).join("");

for (const key of ["view", "grad", "who", "brush"]) {
  all(`[data-${key}]`).forEach((b) => { b.onclick = () => { ui[key] = b.dataset[key]; refresh(); }; });
}
$("confidence").oninput = () => soon(MASK_CHANGED);
$("undo").onclick = () => {
  const last = undo.pop();
  if (last) { ({ T, P, example } = last); maskChanged(); }
};
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key === "z") { e.preventDefault(); $("undo").click(); }
});

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
picture.onkeydown = (e) => {
  const step = ARROWS[e.key];
  if (!step) return;
  e.preventDefault();
  remember(); example = null;
  if (ui.who === "P") P = moved(P, ...step, W, H); else T = moved(T, ...step, W, H);
  maskChanged();
};

// ---------- painting ----------
const position = (canvas, e) => {
  const r = canvas.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
};
function stamp([ax, ay], [bx, by]) {
  const m = ui.who === "P" ? P : T, r = +$("size").value * Math.max(1, W / 256), v = +ui.brush;
  const dx = bx - ax, dy = by - ay, l = dx * dx + dy * dy || 1;
  for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= Math.min(H - 1, Math.max(ay, by) + r); y++)
    for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= Math.min(W - 1, Math.max(ax, bx) + r); x++) {
      const px = x + 0.5, py = y + 0.5, t = Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / l));
      if (Math.hypot(px - ax - t * dx, py - ay - t * dy) <= r) m[y * W + x] = v;
    }
}
let from = null;
picture.onpointerdown = (e) => {
  if (e.button) return;
  picture.setPointerCapture(e.pointerId);
  remember(); example = null;
  from = position(picture, e);
  stamp(from, from); soon(MASK_CHANGED);
};
picture.onpointermove = (e) => {
  const at = position(picture, e);
  if (from) { stamp(from, at); from = at; soon(MASK_CHANGED); } else setProbe(at);
};
picture.onpointerup = picture.onpointercancel = () => { from = null; };

// ---------- reading one pixel ----------
function setProbe([x, y]) {
  probe = [Math.max(0, Math.min(W - 1, Math.floor(x))), Math.max(0, Math.min(H - 1, Math.floor(y)))];
  showProbe();
  soon(REDRAW);
}
heat.onpointermove = heat.onpointerdown = (e) => setProbe(position(heat, e));
heat.onkeydown = (e) => {
  const step = ARROWS[e.key], [x, y] = probe ?? [W / 2, H / 2], far = e.shiftKey ? 10 : 1;
  if (step) { e.preventDefault(); setProbe([x + step[0] * far, y + step[1] * far]); }
};

// ---------- start ----------
showParams();
showNotes();
maskChanged();
$("katex").addEventListener("load", showNotes);
new ResizeObserver(() => soon(REDRAW)).observe(picture.parentElement);
