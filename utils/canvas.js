const BLUE = "#4cc9f0", GOLD = "#ffc857", RED = "#ff6b6b", GREEN = "#8ce99a", VIOLET = "#b79cff", GREY = "#7f889e", WHITE = "#e8ecf5";

const canvas = document.getElementById("view");
const ctx = canvas.getContext("2d");
let W = 900, H = 520;

function setSize(w, h) {
  W = w; H = h;
  const scale = Math.max(1, (canvas.clientWidth || w) / w) * (window.devicePixelRatio || 1);
  canvas.width = Math.round(w * scale);
  canvas.height = Math.round(h * scale);
  canvas.style.aspectRatio = w + " / " + h;
  ctx.setTransform(scale, 0, 0, scale, 0, 0);
}

function control(label, cls) {
  const box = document.createElement("div");
  box.className = "control " + (cls || "");
  const text = document.createElement("label");
  text.append(label);
  box.append(text);
  document.getElementById("controls").append(box);
  return [box, text];
}

function slider(label, min, max, step, value, unit, onChange) {
  const [box, text] = control(label);
  const out = document.createElement("output");
  const input = document.createElement("input");
  Object.assign(input, { type: "range", min, max, step, value });
  input.setAttribute("aria-label", label);
  text.append(out);
  box.append(input);
  const digits = (String(step).split(".")[1] || "").length;
  const self = {
    value,
    set(v) {
      self.value = Math.min(max, Math.max(min, v));
      input.value = self.value;
      out.textContent = self.value.toFixed(digits) + (unit ? " " + unit : "");
    },
    show(visible) { box.style.display = visible ? "" : "none"; }
  };
  input.addEventListener("input", () => { self.set(+input.value); if (onChange) onChange(self.value); });
  self.set(value);
  return self;
}

function select(label, options, onChange) {
  const [box] = control(label);
  const input = document.createElement("select");
  input.setAttribute("aria-label", label);
  options.forEach(o => input.add(new Option(o, o)));
  box.append(input);
  const self = {
    value: options[0],
    set(v) { self.value = input.value = v; },
    show(visible) { box.style.display = visible ? "" : "none"; }
  };
  input.addEventListener("change", () => { self.value = input.value; if (onChange) onChange(self.value); });
  return self;
}

function checkbox(label, value, onChange) {
  const [, text] = control(label, "check");
  const input = document.createElement("input");
  input.type = "checkbox";
  input.checked = value;
  text.prepend(input);
  const self = { value, set(v) { self.value = input.checked = v; } };
  input.addEventListener("change", () => { self.value = input.checked; if (onChange) onChange(self.value); });
  return self;
}

function button(label, onClick) {
  const b = document.createElement("button");
  b.textContent = label;
  b.addEventListener("click", () => onClick(b));
  document.getElementById("buttons").append(b);
  return b;
}

const readouts = {};
function readout(label, value) {
  if (!readouts[label]) {
    const box = document.createElement("div");
    box.className = "readout";
    const name = document.createElement("span");
    name.textContent = label;
    const number = document.createElement("b");
    box.append(name, number);
    document.getElementById("readouts").append(box);
    readouts[label] = number;
  }
  if (readouts[label].textContent !== value) readouts[label].textContent = value;
}

const challenges = [];
function challenge(text, test) {
  const area = document.getElementById("challenges");
  if (!challenges.length) area.innerHTML = "<h4>Challenges</h4>";
  const row = document.createElement("div");
  row.className = "challenge";
  row.append(document.createElement("i"), text);
  area.append(row);
  const c = { row, text, test, done: false };
  challenges.push(c);
  if ((loadProgress()[SIM]?.challenges || []).includes(text)) markDone(c);
}

function markDone(c) {
  c.done = true;
  c.row.classList.add("done");
  c.row.firstChild.textContent = "✓";
}

function checkChallenges() {
  for (const c of challenges) {
    if (!c.done && c.test()) {
      markDone(c);
      saveProgress(SIM, { challenges: challenges.filter(q => q.done).map(q => q.text), total: challenges.length });
    }
  }
}

const handles = [];
let held = null;
function handle(position, move, radius, release, instant) {
  handles.push({ position, move, radius: radius || 22, release, instant });
}

function pointer(e) {
  const r = canvas.getBoundingClientRect();
  return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * H / r.height];
}

function nearest(x, y) {
  let best = null, bestDist = Infinity;
  for (const h of handles) {
    const p = h.position();
    if (!p) continue;
    const d = Math.hypot(p[0] - x, p[1] - y);
    if (d < h.radius && d < bestDist) { best = h; bestDist = d; }
  }
  return best;
}

canvas.addEventListener("pointerdown", e => {
  held = nearest(...pointer(e));
  if (held) {
    canvas.setPointerCapture(e.pointerId);
    e.preventDefault();
    if (held.instant) held.move(...pointer(e));
  }
});
canvas.addEventListener("pointermove", e => {
  const [x, y] = pointer(e);
  if (held) held.move(Math.min(W, Math.max(0, x)), Math.min(H, Math.max(0, y)));
  else canvas.style.cursor = nearest(x, y) ? "grab" : "default";
});
function letGo() {
  if (held && held.release) held.release();
  held = null;
}
canvas.addEventListener("pointerup", letGo);
canvas.addEventListener("pointercancel", letGo);
canvas.addEventListener("touchstart", e => {
  const t = e.touches[0];
  if (nearest(...pointer(t))) e.preventDefault();
}, { passive: false });

function line(x1, y1, x2, y2, colour, width, dash) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = width || 1.5;
  ctx.setLineDash(dash || []);
  ctx.beginPath();
  ctx.moveTo(x1, y1);
  ctx.lineTo(x2, y2);
  ctx.stroke();
  ctx.setLineDash([]);
}

function dot(x, y, r, colour) {
  ctx.fillStyle = colour;
  ctx.beginPath();
  ctx.arc(x, y, r, 0, 2 * Math.PI);
  ctx.fill();
}

function grip(x, y, colour) {
  dot(x, y, 8, colour);
  ctx.strokeStyle = "#ffffff";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.arc(x, y, 11, 0, 2 * Math.PI);
  ctx.stroke();
}

function label(text, x, y, colour, align, size) {
  ctx.fillStyle = colour || WHITE;
  ctx.font = (size || 14) + "px system-ui, sans-serif";
  ctx.textAlign = align || "left";
  ctx.fillText(text, x, y);
}

function curve(points, colour, width, dash) {
  ctx.strokeStyle = colour;
  ctx.lineWidth = width || 2;
  ctx.setLineDash(dash || []);
  ctx.beginPath();
  points.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1]));
  ctx.stroke();
  ctx.setLineDash([]);
}

function arrowLine(x1, y1, x2, y2, colour, width) {
  const d = Math.hypot(x2 - x1, y2 - y1), a = Math.atan2(y2 - y1, x2 - x1), s = Math.min(11, d / 2);
  if (d < 2) return;
  line(x1, y1, x2, y2, colour, width || 2.5);
  line(x2, y2, x2 - s * Math.cos(a - 0.45), y2 - s * Math.sin(a - 0.45), colour, width || 2.5);
  line(x2, y2, x2 - s * Math.cos(a + 0.45), y2 - s * Math.sin(a + 0.45), colour, width || 2.5);
}

function plot(x, y, w, h, title, xRange, yRange, xUnit, yUnit) {
  const X = v => x + (v - xRange[0]) / (xRange[1] - xRange[0]) * w;
  const Y = v => y + h - (v - yRange[0]) / (yRange[1] - yRange[0]) * h;
  const short = v => Number(v.toPrecision(3)).toString();
  ctx.strokeStyle = "#38405c";
  ctx.lineWidth = 1;
  ctx.strokeRect(x, y, w, h);
  if (yRange[0] < 0 && yRange[1] > 0) line(x, Y(0), x + w, Y(0), "#262b3d", 1);
  label(title, x, y - 9, WHITE, "left", 13);
  label(short(xRange[0]), x, y + h + 16, GREY, "left", 12);
  label(short(xRange[1]) + " " + (xUnit || ""), x + w, y + h + 16, GREY, "right", 12);
  if (yUnit !== undefined) label(short(yRange[1]) + " " + yUnit, x + w, y - 9, GREY, "right", 12);
  const draw = (points, colour, width, dash) => {
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, y, w, h);
    ctx.clip();
    curve(points.map(p => [X(p[0]), Y(p[1])]), colour, width, dash);
    ctx.restore();
  };
  return { X, Y, draw };
}

function wavelengthColour(nm) {
  if (nm < 380) return VIOLET;
  if (nm > 750) return "#a33a3a";
  const hue = nm < 440 ? 270 : nm < 490 ? 270 - (nm - 440) * 1.6 : nm < 580 ? 190 - (nm - 490) * 1.45 : nm < 645 ? 60 - (nm - 580) * 0.92 : 0;
  return "hsl(" + hue + ",95%,60%)";
}

function clear() {
  ctx.fillStyle = "#05060b";
  ctx.fillRect(0, 0, W, H);
}

let playing = true, playButton = null;
function play(on) {
  playing = on;
  if (playButton) playButton.textContent = on ? "Pause" : "Play";
}
function addPlayButton() {
  playButton = button("Pause", () => play(!playing));
}

function start(frame) {
  let last = performance.now(), frameHeight = 0;
  function loop(now) {
    const dt = Math.max(0, Math.min(0.05, (now - last) / 1000));
    last = now;
    frame(playing ? dt : 0);
    checkChallenges();
    const need = Math.ceil(document.getElementById("lab").getBoundingClientRect().height);
    if (need !== frameHeight) {
      frameHeight = need;
      try {
        window.frameElement.style.height = need + "px";
        window.frameElement.parentElement.style.height = "auto";
        window.frameElement.parentElement.style.flex = "0 0 auto";
      } catch (err) { console.log("frame height could not be set"); }
    }
    requestAnimationFrame(loop);
  }
  window.addEventListener("resize", () => setSize(W, H));
  setSize(W, H);
  requestAnimationFrame(loop);
}
