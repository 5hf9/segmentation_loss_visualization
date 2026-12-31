import { CAT, CAT_W, CAT_H, CLASSES, EXAMPLES, drawCat } from "./cat.js";
import { CONTENT, PAPERS } from "./content.js";
import { boundaryMap, moved } from "./geometry.js";
import { heatmapImage, scaleLimit, sci } from "./heatmap.js";
import { GROUPS, defaults, losses } from "./registry.js";
import { toLogitGradient, toLogits, toProbabilities } from "./soften.js";

const $ = (id) => document.getElementById(id);
const all = (selector) => [...document.querySelectorAll(selector)];
const picture = $("picture"), heat = $("heat");
const pictureCtx = picture.getContext("2d"), heatCtx = heat.getContext("2d");

const GRADIENT_NOTE = {
  z: "Gradient at the network output $z$, before the sigmoid. This is what backpropagation passes into the network.",
  p: "Gradient at the predicted probability $p$, after the sigmoid.",
};

// A drawn mask has hard edges, but a network outputs probabilities. This is how fast the logit
// grows with distance from the mask edge, per pixel.
const SHARPNESS = 0.5;

// ---------- state ----------
const W = CAT_W, H = CAT_H, photo = drawCat();
let T = CAT.slice(), P = EXAMPLES.tail[1](); // what is drawn: 0 for background, or a class number
let truth, pred; // the selected class only, as 0 and 1. Losses always get one class against the rest.
let example = "tail", undo = [];
const ready = losses.filter((l) => l.status === "ready");
let loss = ready.find((l) => `#${l.id}` === location.hash) ?? ready[0];
const params = Object.fromEntries(losses.map((l) => [l.id, defaults(l)]));
const ui = { view: "overlay", grad: "z", who: "P", class: "1", brush: "1" };
let p, phi, result = null; // result: { value, grad } with grad already in the chosen view
let limit = 0, probe = null, stroke = null;

// ---------- updates ----------
// Handlers only mark what is out of date. One pass per frame does the work, and drawing comes first,
// so the brush stays smooth even when a loss is slow.
const stale = { picture: true, prediction: true, truth: true, loss: true };
let frame = 0, waitUntil = 0;

function update(...parts) {
  for (const part of parts) stale[part] = true;
  frame ||= requestAnimationFrame(tick);
}

const selectedClass = (mask) => { const c = +ui.class; return mask.map((v) => (v === c ? 1 : 0)); };

function tick() {
  frame = 0;
  if (stale.prediction) pred = selectedClass(P);
  if (stale.truth) truth = selectedClass(T);
  if (stale.picture && ui.view !== "p") { drawPicture(); stale.picture = false; }
  if (!(stale.prediction || stale.truth || stale.loss)) {
    if (stale.picture) { drawPicture(); stale.picture = false; }
    return;
  }
  const start = performance.now();
  if (stroke && start < waitUntil) { frame = requestAnimationFrame(tick); return; }
  if (stale.prediction) p = toProbabilities(toLogits(pred, W, H, SHARPNESS));
  if (stale.truth) phi = boundaryMap(truth, W, H);
  evaluate();
  drawHeat();
  showNumbers();
  if (stale.picture) drawPicture();
  stale.picture = stale.prediction = stale.truth = stale.loss = false;
  // While drawing, a calculation over 8 ms may use at most a third of the time.
  const cost = performance.now() - start;
  waitUntil = cost > 8 ? start + 3 * cost : 0;
}

function evaluate() {
  result = null;
  let problem = "";
  try {
    const out = loss.run(p, truth, { params: params[loss.id], phi });
    if (!Number.isFinite(out?.value)) throw new Error(`the value is ${out?.value}`);
    if (out.grad?.length !== p.length) throw new Error(`grad has ${out.grad?.length ?? "no"} entries, but there are ${p.length} pixels`);
    if (!out.grad.every(Number.isFinite)) throw new Error("grad contains NaN or Infinity");
    result = { value: out.value, grad: ui.grad === "z" ? toLogitGradient(out.grad, p) : out.grad };
  } catch (error) {
    problem = `src/losses/${loss.id}.js: ${error.message}`;
  }
  $("msg").textContent = problem;
  limit = result ? scaleLimit(result.grad) : 0;
}

// ---------- drawing ----------
// Class colours as 0xAABBGGRR, background first.
const MASK_COLOURS = ["#000000", ...CLASSES.map((c) => c.colour)].map((hex) => {
  const [r, g, b] = hex.match(/\w\w/g).map((v) => parseInt(v, 16));
  return ((255 << 24) | (b << 16) | (g << 8) | r) >>> 0;
});
const layer = new OffscreenCanvas(W, H), layerCtx = layer.getContext("2d");
const overlay = new ImageData(W, H);

function fit() {
  for (const canvas of [picture, heat]) {
    canvas.width = Math.round(canvas.clientWidth * (devicePixelRatio || 1)) || W;
    canvas.height = Math.round((canvas.width * H) / W);
  }
}

function putPixels(ctx, image) {
  layerCtx.putImageData(image, 0, 0);
  ctx.imageSmoothingEnabled = false;
  ctx.drawImage(layer, 0, 0, ctx.canvas.width, ctx.canvas.height);
}

// Draws a line along every pixel border where the mask changes.
function outline(ctx, mask, colour, width) {
  const k = ctx.canvas.width / W;
  ctx.beginPath();
  for (let y = 0, i = 0; y < H; y++) for (let x = 0; x < W; x++, i++) {
    if (x + 1 < W && mask[i] !== mask[i + 1]) { ctx.moveTo((x + 1) * k, y * k); ctx.lineTo((x + 1) * k, (y + 1) * k); }
    if (y + 1 < H && mask[i] !== mask[i + W]) { ctx.moveTo(x * k, (y + 1) * k); ctx.lineTo((x + 1) * k, (y + 1) * k); }
  }
  ctx.strokeStyle = colour;
  ctx.lineWidth = width * (devicePixelRatio || 1);
  ctx.lineCap = "square";
  ctx.stroke();
}

function drawPicture() {
  const ctx = pictureCtx, d = new Uint32Array(overlay.data.buffer); // one number per pixel: 0xAABBGGRR
  const { width, height } = picture;
  if (ui.view === "mask") {
    const mask = ui.who === "P" ? P : T;
    for (let i = 0; i < d.length; i++) d[i] = MASK_COLOURS[mask[i]];
    putPixels(ctx, overlay);
  } else if (ui.view === "p") {
    for (let i = 0; i < d.length; i++) d[i] = ((255 * p[i]) << 24) | 0xb048ff;
    ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, width, height);
    putPixels(ctx, overlay);
    outline(ctx, truth, "#2f6bff", 1.5);
  } else {
    const alpha = +$("opacity").value;
    for (let i = 0; i < d.length; i++) d[i] = truth[i] === pred[i] ? 0 : truth[i] ? 0xffff6b2f : 0xffb048ff;
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(photo, 0, 0, width, height);
    ctx.globalAlpha = alpha;
    putPixels(ctx, overlay);
    ctx.globalAlpha = 1;
    if (alpha) { outline(ctx, truth, "#2f6bff", 2); outline(ctx, pred, "#ff48b0", 2); }
  }
}

function drawHeat() {
  heatCtx.fillStyle = "#efefef"; heatCtx.fillRect(0, 0, heat.width, heat.height);
  if (result) putPixels(heatCtx, heatmapImage(result.grad, W, H, limit));
  outline(heatCtx, truth, "#1d114766", 1);
}

// ---------- text ----------
function showNumbers() {
  $("value").textContent = result ? sci(result.value) : "–";
  let largest = 0, missed = 0, extra = 0, correct = 0;
  if (result) for (let i = 0; i < p.length; i++) {
    const size = Math.abs(result.grad[i]);
    if (size > largest) largest = size;
    if (truth[i] === pred[i]) correct += size; else if (truth[i]) missed += size; else extra += size;
  }
  const beyond = largest > limit * 1.001, total = missed + extra + correct;
  $("lo").textContent = (beyond ? "≤ " : "") + sci(-limit);
  $("hi").textContent = (beyond ? "≥ " : "") + sci(limit);
  all("#share td").forEach((cell, i) => { cell.textContent = total ? `${((100 * [missed, extra, correct][i]) / total).toFixed(0)}%` : "–"; });
  showProbe();
}

function showProbe() {
  all(".marker").forEach((m) => { m.hidden = !probe; });
  if (!probe) { $("pixel").textContent = "Hover over the heatmap to read values."; return; }
  const [x, y] = probe, i = y * W + x;
  all(".marker").forEach((m) => { m.style.left = `${(100 * (x + 0.5)) / W}%`; m.style.top = `${(100 * (y + 0.5)) / H}%`; });
  $("pixel").textContent = `(${x}, ${y})  t = ${truth[i]}  p = ${p[i].toFixed(4)}  ∂L/∂${ui.grad} = ${result ? sci(result.grad[i]) : "–"}`;
}

const el = (tag, props, ...children) => { const e = Object.assign(document.createElement(tag), props); e.append(...children); return e; };
const GREEK = { alpha: "α", beta: "β", gamma: "γ", varepsilon: "ε", phi: "φ", sigma: "σ", sum: "Σ", ge: "≥", in: "∈" };

/** LaTeX as an element. Without KaTeX, a readable plain version. */
function math(latex, displayMode = false, plain) {
  const box = document.createElement("span");
  if (window.katex) window.katex.render(latex, box, { displayMode, throwOnError: false });
  else box.textContent = plain ?? latex.replace(/\\([a-z]+)/g, (_, name) => GREEK[name] ?? "").replace(/\\,|(?<!\\)[{}]|[\\_]/g, "");
  return box;
}
/** Text in which $...$ is maths. */
const rich = (text) => text.split("$").map((part, i) => (i % 2 ? math(part) : part));

function showNotes() {
  const c = CONTENT[loss.id];
  $("name").textContent = loss.name;
  $("what").replaceChildren(...rich(c.what));
  $("formula").replaceChildren(math(c.formula, true, c.plain));
  $("symbols").replaceChildren(...c.symbols.flatMap(([symbol, meaning]) => [el("dt", {}, math(symbol)), el("dd", {}, ...rich(meaning))]));
  $("gradientBox").hidden = !c.gradient || !window.katex;
  $("gradient").replaceChildren(math(c.gradient, true));
  for (const key of ["use", "limits"]) {
    $(key).replaceChildren(...c[key].map(([text, id, place]) => el("li", {}, ...rich(text), " ",
      el("span", { className: "cite" }, "(", el("a", { href: PAPERS[id].url }, PAPERS[id].cite), `, ${place})`))));
  }
  const cited = Object.keys(PAPERS).filter((id) => [...c.use, ...c.limits].some((point) => point[1] === id));
  $("papers").replaceChildren(...cited.map((id) => el("li", {}, `${PAPERS[id].cite}. `, el("a", { href: PAPERS[id].url }, PAPERS[id].title))));
  $("torch").textContent = c.torch;
  $("copy").textContent = "Copy";
}

function showMath() {
  all("[data-tex]").forEach((e) => e.replaceChildren(math(e.dataset.tex)));
  $("gradNote").replaceChildren(...rich(GRADIENT_NOTE[ui.grad]));
  showNotes();
}

function showControls() {
  for (const key of Object.keys(ui)) all(`[data-${key}]`).forEach((b) => b.setAttribute("aria-pressed", b.dataset[key] === ui[key]));
  $("menu").elements.loss.value = $("menuSmall").value = loss.id;
  all("[data-for]").forEach((k) => { k.hidden = k.dataset.for !== ui.view; });
  $("drawTitle").textContent = `Draw ${ui.who === "P" ? "prediction" : "ground truth"}`;
  $("gradNote").replaceChildren(...rich(GRADIENT_NOTE[ui.grad]));
  $("example").value = example;
  $("undo").disabled = !undo.length;
}

function showParams() {
  const sliders = Object.entries(loss.params).filter(([, s]) => s.min !== undefined);
  $("params").replaceChildren(...sliders.map(([key, s]) => {
    const label = document.createElement("label"), input = document.createElement("input"), out = document.createElement("output");
    Object.assign(input, { type: "range", min: s.min, max: s.max, step: s.step });
    input.value = params[loss.id][key];
    out.textContent = input.value;
    input.oninput = () => { params[loss.id][key] = +input.value; out.textContent = input.value; update("loss"); };
    label.append(`${s.symbol} (${s.label})`, input, out);
    return label;
  }));
}

// ---------- controls ----------
const NOT_READY = { todo: "Not implemented yet", broken: "Has an error" };
for (const group of GROUPS) {
  const members = losses.filter((l) => l.group === group);
  if (!members.length) continue;
  $("menu").append(el("fieldset", {}, el("legend", {}, group), ...members.map((l) =>
    el("label", { className: l.status, title: NOT_READY[l.status] ?? "" },
      el("input", { type: "radio", name: "loss", value: l.id, disabled: l.status === "todo" }), l.name))));
  $("menuSmall").append(el("optgroup", { label: group }, ...members.map((l) =>
    el("option", { value: l.id, disabled: l.status === "todo" }, l.name))));
}
function choose(id) {
  const next = losses.find((l) => l.id === id);
  if (!next || next.status === "todo") return;
  if (next.status === "broken") { showControls(); $("msg").textContent = `src/losses/${next.id}.js: ${next.error.message}`; return; }
  loss = next;
  history.replaceState(null, "", `#${loss.id}`);
  showParams(); showNotes(); showControls(); update("loss");
}
$("menu").onchange = $("menuSmall").onchange = (e) => choose(e.target.value);
$("menu").onsubmit = (e) => e.preventDefault();
addEventListener("hashchange", () => choose(location.hash.slice(1)));

const swatch = (name, colour) => el("span", {}, Object.assign(el("i"), { style: `background:${colour}` }), name);
$("classKeys").append(...CLASSES.map((c) => swatch(c.name, c.colour)), swatch("Background", "#000"));
$("classes").hidden = CLASSES.length < 2;
$("class").append(...CLASSES.map((c, i) => el("option", { value: i + 1 }, c.name)));
$("class").onchange = (e) => { ui.class = e.target.value; update("picture", "prediction", "truth", "loss"); };

$("example").append(...Object.entries(EXAMPLES).map(([id, [name]]) => new Option(name, id)), new Option("Custom", "custom"));
$("example").lastChild.hidden = true;
$("example").onchange = () => {
  remember();
  example = $("example").value;
  T = CAT.slice(); P = EXAMPLES[example][1]();
  masksChanged();
};

$("share").innerHTML = ["False negatives", "False positives", "Correct pixels"].map((name) => `<tr><th scope="row">${name}</th><td></td></tr>`).join("");

for (const key of Object.keys(ui)) {
  all(`[data-${key}]`).forEach((b) => {
    b.onclick = () => { ui[key] = b.dataset[key]; showControls(); update("picture", ...(key === "grad" ? ["loss"] : [])); };
  });
}

function masksChanged() { showControls(); update("picture", "prediction", "truth"); }
function remember() {
  undo.push({ T: T.slice(), P: P.slice(), example });
  if (undo.length > 40) undo.shift();
}
/** Replace the selected mask with fn(mask). */
function edit(fn) {
  remember();
  example = "custom";
  if (ui.who === "P") P = fn(P); else T = fn(T);
  masksChanged();
}

$("copy").onclick = async () => {
  try { await navigator.clipboard.writeText($("torch").textContent); $("copy").textContent = "Copied"; }
  catch { getSelection().selectAllChildren($("torch")); }
};
$("opacity").oninput = () => update("picture");
$("clear").onclick = () => edit((mask) => mask.map((v) => (v === +ui.class ? 0 : v)));
$("undo").onclick = () => {
  const last = undo.pop();
  if (last) { ({ T, P, example } = last); masksChanged(); }
};
addEventListener("keydown", (e) => {
  if ((e.ctrlKey || e.metaKey) && !e.shiftKey && e.key === "z") { e.preventDefault(); $("undo").click(); }
});

const ARROWS = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
picture.onkeydown = (e) => {
  const step = ARROWS[e.key];
  if (step) { e.preventDefault(); edit((mask) => moved(mask, ...step, W, H)); }
};

// ---------- brush ----------
const position = (canvas, e) => {
  const r = canvas.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * W, ((e.clientY - r.top) / r.height) * H];
};
function stamp([ax, ay], [bx, by]) {
  const m = ui.who === "P" ? P : T, r = +$("size").value, v = ui.brush === "1" ? +ui.class : 0;
  const dx = bx - ax, dy = by - ay, l = dx * dx + dy * dy || 1;
  for (let y = Math.max(0, Math.floor(Math.min(ay, by) - r)); y <= Math.min(H - 1, Math.max(ay, by) + r); y++)
    for (let x = Math.max(0, Math.floor(Math.min(ax, bx) - r)); x <= Math.min(W - 1, Math.max(ax, bx) + r); x++) {
      const px = x + 0.5, py = y + 0.5, t = Math.min(1, Math.max(0, ((px - ax) * dx + (py - ay) * dy) / l));
      if (Math.hypot(px - ax - t * dx, py - ay - t * dy) <= r) m[y * W + x] = v;
    }
}
function draw(to) {
  stamp(stroke, to);
  stroke = to;
  update("picture", ui.who === "P" ? "prediction" : "truth", "loss");
}
function moveCursor([x, y]) {
  const size = 2 * +$("size").value * (picture.clientWidth / W), c = $("cursor");
  c.hidden = false;
  c.style.width = c.style.height = `${size}px`;
  c.style.transform = `translate(${(x / W) * picture.clientWidth - size / 2}px, ${(y / H) * picture.clientHeight - size / 2}px)`;
}
picture.onpointerdown = (e) => {
  if (e.button) return;
  picture.setPointerCapture(e.pointerId);
  $("hint").hidden = true;
  remember();
  example = "custom";
  showControls();
  stroke = position(picture, e);
  moveCursor(stroke);
  draw(stroke);
};
picture.onpointermove = (e) => {
  const at = position(picture, e);
  moveCursor(at);
  if (stroke) draw(at);
};
picture.onpointerup = picture.onpointercancel = () => { stroke = null; update(); };
picture.onpointerleave = () => { if (!stroke) $("cursor").hidden = true; };

// ---------- pixel values ----------
function setProbe([x, y]) {
  probe = [Math.max(0, Math.min(W - 1, Math.floor(x))), Math.max(0, Math.min(H - 1, Math.floor(y)))];
  showProbe();
}
heat.onpointermove = heat.onpointerdown = (e) => setProbe(position(heat, e));
heat.onpointerleave = () => { probe = null; showProbe(); };
heat.onkeydown = (e) => {
  const step = ARROWS[e.key], [x, y] = probe ?? [W / 2, H / 2], far = e.shiftKey ? 10 : 1;
  if (step) { e.preventDefault(); setProbe([x + step[0] * far, y + step[1] * far]); }
};

// ---------- theme ----------
const root = document.documentElement;
function setTheme(name) {
  root.dataset.theme = name;
  $("theme").title = `Switch to ${name === "dark" ? "light" : "dark"} mode`;
  $("theme").setAttribute("aria-label", $("theme").title);
}
$("theme").onclick = () => {
  setTheme(root.dataset.theme === "light" ? "dark" : "light");
  try { localStorage.theme = root.dataset.theme; } catch { /* storage is blocked: the choice lasts until reload */ }
};
setTheme(root.dataset.theme === "light" ? "light" : "dark");

// ---------- start ----------
showParams();
showNotes();
showControls();
$("menu").scrollTop = $("menu").querySelector(":checked").closest("label").offsetTop - $("menu").clientHeight / 2;
fit();
tick();
if (window.katex) showMath(); else $("katex").addEventListener("load", showMath);
new ResizeObserver(() => { fit(); drawPicture(); drawHeat(); }).observe(picture);
