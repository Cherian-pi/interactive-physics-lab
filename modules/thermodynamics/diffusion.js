function lnFactorial(n) {
  let s = 0; for (let i = 2; i <= n; i++) s += Math.log(i); return s;
}
const lnChoose = (n, k) => lnFactorial(n) - lnFactorial(k) - lnFactorial(n - k);

function moveGas(p, box, h, bump) {
  const n = p.x.length, r = box.r;
  for (let i = 0; i < n; i++) {
    const old = p.x[i]; p.x[i] += h * p.vx[i]; p.y[i] += h * p.vy[i];
    if (p.x[i] < r) { p.x[i] = 2 * r - p.x[i]; p.vx[i] *= -1; } else if (p.x[i] > box.w - r) { p.x[i] = 2 * (box.w - r) - p.x[i]; p.vx[i] *= -1; }
    if (p.y[i] < r) { p.y[i] = 2 * r - p.y[i]; p.vy[i] *= -1; } else if (p.y[i] > box.h - r) { p.y[i] = 2 * (box.h - r) - p.y[i]; p.vy[i] *= -1; }
    if (box.gap < box.h) {
      const mid = box.w / 2, inGap = Math.abs(p.y[i] - box.h / 2) < box.gap / 2 - r, a = mid - r, b = mid + r;
      if (!inGap) { if (old <= a && p.x[i] > a) { p.x[i] = 2 * a - p.x[i]; p.vx[i] *= -1; } else if (old >= b && p.x[i] < b) { p.x[i] = 2 * b - p.x[i]; p.vx[i] *= -1; } else if (old > a && old < b) p.x[i] += old < mid ? -1 : 1; }
    }
  }
  if (!bump) return;
  const s = Math.max(2 * r, 12), nx = Math.ceil(box.w / s), cells = new Map();
  for (let i = 0; i < n; i++) { const k = Math.floor(p.y[i] / s) * nx + Math.floor(p.x[i] / s); if (!cells.has(k)) cells.set(k, []); cells.get(k).push(i); }
  cells.forEach((list, k) => [0, 1, nx - 1, nx, nx + 1].forEach(o => {
    const other = o ? cells.get(k + o) : list; if (!other) return;
    list.forEach((i, a) => other.forEach((j, b) => {
      if (!o && b <= a) return;
      const dx = p.x[i] - p.x[j], dy = p.y[i] - p.y[j], d2 = dx * dx + dy * dy; if (d2 > 4 * r * r || !d2) return;
      const v = (p.vx[i] - p.vx[j]) * dx + (p.vy[i] - p.vy[j]) * dy; if (v >= 0) return;
      const q = v / d2; p.vx[i] -= q * dx; p.vy[i] -= q * dy; p.vx[j] += q * dx; p.vy[j] += q * dy;
    }));
  }));
}

function main() {
  setSize(900, 560);
  const box = { w: 540, h: 300, r: 4, gap: 0 }, X0 = 24, Y0 = 60;
  let p, half, t, trail, open = false, mixed = false, turnedBack = false, undone = false, lucky = false, odds = [];
  const count = slider("Molecules of each gas", 2, 200, 1, 100, "", reset);
  const hole = slider("Size of the hole when open", 20, 300, 5, 300, "", () => { if (open) box.gap = hole.value; });
  const speed = slider("Playback speed", 0.2, 5, 0.1, 1, "×");
  const bump = checkbox("Let molecules bump into each other", true, reset);
  const gate = button("Open the wall", () => { open = !open; box.gap = open ? hole.value : 0; name(); play(true); });
  addPlayButton();
  button("Reverse every molecule", () => { for (let i = 0; i < 2 * half; i++) { p.vx[i] *= -1; p.vy[i] *= -1; } if (mixed) turnedBack = true; play(true); });
  button("Unmixed gases", reset);
  function name() { gate.textContent = open ? "Close the wall" : "Open the wall"; }
  function reset() {
    half = count.value; const n = 2 * half; p = { x: new Float64Array(n), y: new Float64Array(n), vx: new Float64Array(n), vy: new Float64Array(n) }; box.r = n > 160 ? 4 : n > 40 ? 6 : 9;
    for (let i = 0; i < n; i++) {
      const left = i < half; let ok = false;
      for (let k = 0; k < 400 && !ok; k++) { p.x[i] = (left ? 0 : box.w / 2) + box.r + 2 + Math.random() * (box.w / 2 - 2 * box.r - 4); p.y[i] = box.r + 2 + Math.random() * (box.h - 2 * box.r - 4); ok = true; for (let j = 0; j < i; j++) if (Math.hypot(p.x[i] - p.x[j], p.y[i] - p.y[j]) < 2.1 * box.r) { ok = false; break; } }
      const a = Math.random() * 2 * Math.PI, v = 85 * Math.sqrt(-Math.log(1 - 0.98 * Math.random())); p.vx[i] = v * Math.cos(a); p.vy[i] = v * Math.sin(a);
    }
    t = 0; trail = []; open = false; box.gap = 0; mixed = turnedBack = undone = lucky = false; name();
    odds = [...Array(half + 1)].map((_, k) => Math.exp(lnChoose(half, k) - half * Math.LN2));
  }
  reset();
  const left = blue => { let c = 0; for (let i = blue ? 0 : half; i < (blue ? half : 2 * half); i++) if (p.x[i] < box.w / 2) c++; return c; };
  const entropy = () => lnChoose(half, left(true)) + lnChoose(half, left(false)), most = () => 2 * lnChoose(half, Math.floor(half / 2));
  challenge("Mix the gases until the entropy is within 3% of its highest value (50 or more of each)", () => half >= 50 && entropy() > 0.97 * most());
  challenge("Use very few molecules and catch them unmixing by themselves", () => lucky);
  challenge("Mix 50 or more of each, then unmix them by running time backwards", () => undone);

  start(dt => {
    const T = dt * speed.value, n = T ? Math.max(1, Math.ceil(T / 0.012)) : 0;
    for (let i = 0; i < n; i++) moveGas(p, box, 0.012 * speed.value / Math.max(1, speed.value), bump.value);
    t += n * 0.012 * speed.value / Math.max(1, speed.value);
    const S = entropy(), top = most(), share = top ? S / top : 0;
    if (share > 0.8) mixed = true;
    if (open && mixed && S === 0 && !turnedBack && half <= 6) lucky = true;
    if (turnedBack && mixed && half >= 50 && share < 0.12) undone = true;
    if (n) { trail.push([t, S]); if (trail.length > 1500) trail = trail.filter((_, i) => i % 2); }
    clear(); label(open ? "The wall is open. Nothing pushes the gases to mix." : "Two gases with a wall between them. Open the wall.", 16, 28, WHITE);
    ctx.fillStyle = "#0a0f1b"; ctx.fillRect(X0, Y0, box.w, box.h); ctx.strokeStyle = "#8894b5"; ctx.lineWidth = 3; ctx.strokeRect(X0 - 2, Y0 - 2, box.w + 4, box.h + 4);
    if (box.gap < box.h) { const m = X0 + box.w / 2, g = (box.h - box.gap) / 2; line(m, Y0, m, Y0 + g, "#8894b5", 5); line(m, Y0 + box.h - g, m, Y0 + box.h, "#8894b5", 5); } else line(X0 + box.w / 2, Y0, X0 + box.w / 2, Y0 + box.h, "rgba(255,255,255,0.18)", 1, [5, 6]);
    for (let i = 0; i < 2 * half; i++) dot(X0 + p.x[i], Y0 + p.y[i], box.r, i < half ? BLUE : GOLD);
    const g = plot(620, 60, 255, 170, "Entropy", [0, Math.max(10, t)], [0, Math.max(1, top * 1.12)], "s", "k"); line(620, g.Y(top), 875, g.Y(top), GREY, 1, [5, 5]); g.draw(trail, GREEN, 2.5); label("fully mixed", 868, g.Y(top) - 5, GREY, "right", 11);
    const b = left(true), hi = Math.max(...odds), lo = half > 40 ? Math.max(0, Math.floor(half / 2 - 3.5 * Math.sqrt(half) - 1)) : 0, span = half - 2 * lo;
    label("How often each split happens by chance", 24, 398, WHITE, "left", 13);
    for (let k = lo; k <= half - lo; k++) { const w = 540 / (span + 1), h = 100 * odds[k] / hi; ctx.fillStyle = k === b ? GREEN : "#33507a"; ctx.fillRect(24 + (k - lo) * w, 512 - h, Math.max(1, w - 1.5), h + 1); }
    if (b < lo || b > half - lo) label("the split now is far off this chart " + (b < lo ? "←" : "→"), b < lo ? 24 : 564, 420, GREEN, b < lo ? "left" : "right", 13);
    label("blue molecules on the left: " + lo, 24, 532, GREY, "left", 12); label(String(half - lo), 564, 532, GREY, "right", 12);
    const all = 2 * half * Math.log10(2);
    ["Every single arrangement is equally likely.", "But far more of them look mixed than", "unmixed, so mixed is what you see."].forEach((q, i) => label(q, 620, 290 + 21 * i, GREY, "left", 13));
    label("Chance of finding them all unmixed:", 620, 384, WHITE, "left", 13); label(all < 6 ? "1 in " + Math.round(10 ** all).toLocaleString("en-GB") : "1 in 10^" + all.toFixed(0), 620, 412, GOLD, "left", 21);
    if (turnedBack) (undone ? ["The molecules retraced their steps.", "Nothing in the laws of motion forbids it."] : bump.value ? ["With collisions, tiny rounding errors grow", "and spoil the reversal. Try without them."] : ["Every molecule is retracing its path."]).forEach((q, i) => label(q, 620, 460 + 20 * i, undone ? GREEN : VIOLET, "left", 13));
    readout("Blue on the left", b + " of " + half); readout("Gold on the left", left(false) + " of " + half); readout("Entropy", S.toFixed(1) + " k"); readout("Mixed", (100 * share).toFixed(0) + "%");
  });
}

if (typeof document !== "undefined") main();
