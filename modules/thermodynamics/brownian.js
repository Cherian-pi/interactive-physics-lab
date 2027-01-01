const KB = 1.380649e-23;
const LIQUIDS = { "Water": T => 2.414e-5 * 10 ** (247.8 / (T - 140)), "Olive oil": T => 0.081 * Math.exp(3500 * (1 / T - 1 / 293.15)), "Air": T => 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4) };
const spreadRate = (T, eta, r) => KB * T / (6 * Math.PI * eta * r);
function bell() { return Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random()); }

function meanSquare(tracks, steps) {
  const out = []; for (let lag = 1; lag <= steps; lag++) { let s = 0, n = 0; tracks.forEach(p => { for (let i = 0; i + lag < p.length; i++) { s += (p[i + lag][0] - p[i][0]) ** 2 + (p[i + lag][1] - p[i][1]) ** 2; n++; } }); if (n) out.push([lag, s / n]); } return out;
}

function bumpGrain(g, m, box, h) {
  g.x += g.vx * h; g.y += g.vy * h; if (g.x < g.r || g.x > box.w - g.r) { g.vx *= -1; g.x = Math.max(g.r, Math.min(box.w - g.r, g.x)); } if (g.y < g.r || g.y > box.h - g.r) { g.vy *= -1; g.y = Math.max(g.r, Math.min(box.h - g.r, g.y)); }
  m.forEach(p => {
    p.x += p.vx * h; p.y += p.vy * h; if ((p.x < 3 && p.vx < 0) || (p.x > box.w - 3 && p.vx > 0)) p.vx *= -1; if ((p.y < 3 && p.vy < 0) || (p.y > box.h - 3 && p.vy > 0)) p.vy *= -1;
    const dx = p.x - g.x, dy = p.y - g.y, d2 = dx * dx + dy * dy, R = g.r + 3; if (d2 > R * R) return; const v = (p.vx - g.vx) * dx + (p.vy - g.vy) * dy; if (v < 0) { const j = 2 * v / d2 / (1 + g.m), k = j * g.m; p.vx -= k * dx; p.vy -= k * dy; g.vx += j * dx; g.vy += j * dy; }
  });
}

function main() {
  setSize(900, 560);
  let grains, tracks, wait = 0, t = 0, kbig, small, path, fit = null, measured = false, wander = false;
  const view = select("Look at", ["Grains under a microscope", "One grain, close up"], () => { show(); reset(); }), what = select("Floating in", Object.keys(LIQUIDS), reset), temp = slider("Temperature", 0, 95, 1, 20, "°C", reset), radius = slider("Radius of each grain", 0.05, 3, 0.05, 0.5, "µm", reset), count = slider("Number of grains", 1, 60, 1, 25, "", reset), heavy = slider("Mass of the grain", 5, 200, 5, 40, "molecules", reset), heat = slider("Heat of the molecules", 0.2, 4, 0.1, 1, "×", reset), speed = slider("Playback speed", 0.5, 10, 0.5, 3, "×");
  addPlayButton(); button("Start again", reset); const scope = () => view.value[0] === "G", T = () => temp.value + 273.15, D = () => spreadRate(T(), LIQUIDS[what.value](T()), radius.value * 1e-6) * 1e12, box = { w: 540, h: 460 }, WIDE = 100, S = 5.4;
  function show() { [what, temp, radius, count].forEach(c => c.show(scope())); heavy.show(!scope()); heat.show(!scope()); }
  function reset() { grains = [...Array(count.value)].map(() => [15 + 70 * Math.random(), 12 + 60 * Math.random()]); tracks = grains.map(g => [g.slice()]); t = wait = 0; fit = null; kbig = { x: 270, y: 230, vx: 0, vy: 0, r: 44, m: heavy.value }; small = []; while (small.length < 420) { const x = 4 + Math.random() * 532, y = 4 + Math.random() * 452; if (Math.hypot(x - 270, y - 230) < 50) continue; const v = 150 * Math.sqrt(heat.value); small.push({ x, y, vx: v * bell(), vy: v * bell() }); } path = []; }
  show(); reset();
  challenge("Measure Boltzmann's constant to within 10% (20 or more grains, 60 s or more)", () => measured);
  challenge("Make grains in water wander faster than 5 µm²/s", () => wander);
  challenge("Close up: heat the molecules to twice normal or more and watch the grain for 10 s", () => !scope() && heat.value >= 2 && t > 10);

  function microscope(dt) {
    const d = D(), h = dt * speed.value; if (h) { const s = Math.sqrt(2 * d * h); grains.forEach(g => { g[0] += s * bell(); g[1] += s * bell(); }); t += h; wait += h; while (wait > 0.5) { wait -= 0.5; tracks.forEach((p, i) => { p.push(grains[i].slice()); if (p.length > 700) p.shift(); }); if (tracks[0].length > 12) { const m = meanSquare(tracks, 10).map(q => [q[0] / 2, q[1]]), slope = m.reduce((a, q) => a + q[0] * q[1], 0) / m.reduce((a, q) => a + q[0] ** 2, 0); fit = { m, slope, k: slope / 4 * 1e-12 * 6 * Math.PI * LIQUIDS[what.value](T()) * radius.value * 1e-6 / T() }; } } }
    if (fit && count.value >= 20 && t >= 60 && Math.abs(fit.k / KB - 1) < 0.1) measured = true; if (what.value === "Water" && d > 5 && t > 3) wander = true;
    label("Every grain jitters by itself, with nothing seen touching it", 16, 28, WHITE); ctx.fillStyle = what.value === "Air" ? "#0c1119" : what.value === "Water" ? "#081624" : "#1c1a0c"; ctx.fillRect(16, 44, box.w, box.h); ctx.save(); ctx.beginPath(); ctx.rect(16, 44, box.w, box.h); ctx.clip(); const X = q => 16 + q[0] * S, Y = q => 44 + q[1] * S;
    tracks.forEach((p, i) => { curve(p.concat([grains[i]]).map(q => [X(q), Y(q)]), "hsla(" + (i * 47) % 360 + ",70%,65%,0.55)", 1.3); }); grains.forEach(g => { const r = Math.max(2.5, radius.value * S); dot(X(g), Y(g), r, "#e8ecf5"); }); ctx.restore(); line(30, 488, 30 + 20 * S, 488, WHITE, 3); label("20 µm", 30, 480, WHITE, "left", 12);
    const top = Math.max(0.1, 4 * d * 5 * 1.5), g = plot(610, 70, 265, 180, "Average distance² moved", [0, 5], [0, top], "s", "µm²"); g.draw([[0, 0], [5, 20 * d]], GREY, 2, [5, 5]); if (fit) { fit.m.forEach(q => dot(g.X(q[0]), g.Y(Math.min(top, q[1])), 4, GOLD)); g.draw([[0, 0], [5, 5 * fit.slope]], GOLD, 2); } label("dashed: Einstein's formula", 610, 287, GREY, "left", 12);
    label("Boltzmann's constant from these grains", 610, 336, WHITE, "left", 13); label(fit ? (fit.k * 1e23).toFixed(2) + " × 10⁻²³ J/K" : "watching…", 610, 366, GOLD, "left", 22); label("accepted value: 1.38 × 10⁻²³ J/K", 610, 390, GREY, "left", 12); ["Molecules too small to see hit each grain", "from all sides. Jean Perrin used this in", "1908 to show that atoms are real."].forEach((q, i) => label(q, 610, 430 + 20 * i, GREY, "left", 13));
    readout("Watched for", t.toFixed(0) + " s"); readout("Spread rate D", d < 0.01 ? d.toExponential(1) + " µm²/s" : d.toFixed(2) + " µm²/s"); readout("Usual distance in 1 minute", Math.sqrt(240 * d).toFixed(1) + " µm"); readout("Measured k", fit ? (fit.k * 1e23).toFixed(2) + " × 10⁻²³" : "—");
  }
  function close(dt) {
    const h = dt * Math.min(3, speed.value); if (h) { const n = Math.ceil(h / 0.006); for (let i = 0; i < n; i++) bumpGrain(kbig, small, box, h / n); t += h; path.push([kbig.x, kbig.y]); if (path.length > 2500) path.shift(); }
    label("Molecules strike the grain from all sides, never quite evenly", 16, 28, WHITE); ctx.fillStyle = "#081624"; ctx.fillRect(16, 44, box.w, box.h); small.forEach(p => dot(16 + p.x, 44 + p.y, 3, BLUE)); if (path.length > 1) curve(path.map(p => [16 + p[0], 44 + p[1]]), GOLD, 2); dot(16 + kbig.x, 44 + kbig.y, kbig.r, "rgba(232,236,245,0.85)"); const s = Math.hypot(kbig.vx, kbig.vy); arrowLine(16 + kbig.x, 44 + kbig.y, 16 + kbig.x + kbig.vx * 1.6, 44 + kbig.y + kbig.vy * 1.6, RED, 3);
    const e = small.reduce((a, p) => a + p.vx ** 2 + p.vy ** 2, 0) / small.length; ["The gold line is the path of the grain.", "", "No single hit moves it much. Its zigzags", "come from thousands of hits that do not", "quite cancel.", "", "Hotter molecules hit harder, so the", "grain moves about more. A heavier grain", "is harder to push around."].forEach((q, i) => label(q, 610, 90 + 22 * i, GREY, "left", 14)); label("Made-up sizes, so that you can see the molecules.", 16, 530, GREY, "left", 12);
    readout("Watched for", t.toFixed(0) + " s"); readout("Speed of the grain", s.toFixed(0)); readout("Usual speed of a molecule", Math.sqrt(e).toFixed(0)); readout("Grain has moved", Math.hypot(kbig.x - 270, kbig.y - 230).toFixed(0));
  }
  start(dt => { clear(); (scope() ? microscope : close)(dt); const names = scope() ? ["Watched for", "Spread rate D", "Usual distance in 1 minute", "Measured k"] : ["Watched for", "Speed of the grain", "Usual speed of a molecule", "Grain has moved"]; Object.keys(readouts).forEach(n => { readouts[n].parentElement.style.display = names.includes(n) ? "" : "none"; }); });
}

if (typeof document !== "undefined") main();
