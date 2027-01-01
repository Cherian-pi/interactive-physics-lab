const G = 9.81;

function modeShape(n, k) {
  const v = [...Array(n)].map((_, j) => Math.cos(Math.PI * k * (j + 0.5) / n)), size = Math.hypot(...v); return v.map(x => x / size);
}
const modeRate = (n, k, L, spring) => Math.sqrt(G / L + 4 * spring * Math.sin(Math.PI * k / (2 * n)) ** 2);

function pendulumPush(q, L, spring) {
  return q.map((a, i) => { let f = -G / L * Math.sin(a); if (i) f += spring * (Math.sin(q[i - 1]) - Math.sin(a)) * Math.cos(a); if (i < q.length - 1) f += spring * (Math.sin(q[i + 1]) - Math.sin(a)) * Math.cos(a); return f; });
}

function stepPendulums(s, L, spring, h) {
  const f = pendulumPush(s.q, L, spring); s.w = s.w.map((v, i) => v + h / 2 * f[i]); s.q = s.q.map((v, i) => v + h * s.w[i]); const g = pendulumPush(s.q, L, spring); s.w = s.w.map((v, i) => v + h / 2 * g[i]);
}

function pendulumEnergy(s, L, spring) {
  const e = s.q.map((a, i) => 0.5 * L * L * s.w[i] ** 2 + G * L * (1 - Math.cos(a)));
  for (let i = 0; i + 1 < e.length; i++) { const u = 0.5 * spring * L * L * (Math.sin(s.q[i + 1]) - Math.sin(s.q[i])) ** 2; e[i] += u / 2; e[i + 1] += u / 2; } return e;
}

function main() {
  setSize(900, 560);
  let s, t = 0, log = [], passed = false, released = 0, pure = 0;
  const count = slider("Number of pendulums", 2, 6, 1, 2, "", () => { setModes(); first(); }), length = slider("Length", 0.3, 2, 0.05, 1, "m", clean), spring = slider("Strength of the springs", 0, 6, 0.05, 0.6, "", clean), speed = slider("Playback speed", 0.2, 4, 0.1, 1, "×");
  addPlayButton(); button("Pull the first one", first); const modes = [...Array(6)].map((_, k) => button("Pattern " + (k + 1), () => { s = { q: modeShape(count.value, k).map(x => 0.3 * x * Math.sqrt(count.value)), w: Array(count.value).fill(0) }; clean(); play(true); }));
  function clean() { t = 0; log = []; released = 0; pure = 0; } function first() { s = { q: Array(count.value).fill(0), w: Array(count.value).fill(0) }; s.q[0] = 0.4; clean(); }
  function setModes() { modes.forEach((b, i) => { b.style.display = i < count.value ? "" : "none"; }); } setModes(); first();
  const X = i => 310 + (i - (count.value - 1) / 2) * Math.min(150, 500 / count.value), LP = () => 90 + 95 * length.value, bob = i => [X(i) + LP() * Math.sin(s.q[i]), 70 + LP() * Math.cos(s.q[i])];
  for (let i = 0; i < 6; i++) handle(() => i < count.value ? bob(i) : null, (x, y) => { s.q[i] = Math.max(-0.9, Math.min(0.9, Math.atan2(x - X(i), y - 70))); s.w = s.w.map(() => 0); clean(); }, 26);
  const share = () => { const n = count.value, a = [...Array(n)].map((_, k) => { const m = modeShape(n, k), w = modeRate(n, k, length.value, spring.value), x = m.reduce((q, v, j) => q + v * s.q[j], 0), y = m.reduce((q, v, j) => q + v * s.w[j], 0); return w * w * x * x + y * y; }), sum = a.reduce((x, y) => x + y, 0) || 1; return a.map(x => x / sum); };
  const trade = () => Math.PI / (modeRate(2, 1, length.value, spring.value) - modeRate(2, 0, length.value, spring.value));
  challenge("With two pendulums, let the first hand all its swing to the second", () => passed);
  challenge("Make that hand-over take 10 seconds (±0.5 s)", () => passed && count.value === 2 && spring.value > 0 && Math.abs(released - 10) <= 0.5);
  challenge("By dragging, start three or more so they swing in one pure pattern that is not pattern 1", () => pure > 3);

  start(dt => {
    if (dt && !held) { const T = dt * speed.value, n = Math.ceil(T / 0.002); for (let i = 0; i < n; i++) stepPendulums(s, length.value, spring.value, T / n); t += T; }
    const e = pendulumEnergy(s, length.value, spring.value), sum = e.reduce((a, b) => a + b, 0), m = share();
    if (dt && !held && sum > 1e-4) { log.push([t, ...e.map(x => x / sum)]); if (log.length > 1500) log = log.filter((_, i) => i % 2); if (count.value === 2 && spring.value > 0 && log[0][1] > 0.9 && !released && t > 0.5 && e[0] / sum < 0.045) { let best = log.reduce((a, b) => b[1] < a[1] ? b : a); released = trade(); passed = best[1] < 0.045; } }
    const main = m.indexOf(Math.max(...m)); pure = count.value > 2 && main > 0 && m[main] > 0.97 && Math.max(...s.q.map(Math.abs), ...s.w.map(Math.abs)) > 0.05 && !held ? pure + dt : 0;
    clear(); label("Drag any bob to one side and let go", 16, 26, WHITE); line(40, 70, 580, 70, "#8894b5", 6);
    const colours = [BLUE, GOLD, RED, GREEN, VIOLET, "#ff9fd0"], pts = s.q.map((_, i) => bob(i));
    pts.forEach((p, i) => { if (i + 1 < pts.length && spring.value) { const q = pts[i + 1], z = []; for (let k = 0; k <= 36; k++) { const u = k / 36; z.push([p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u + (k > 3 && k < 33 ? (k % 2 ? 7 : -7) : 0)]); } curve(z, "#6f7a99", 1 + spring.value / 4); } });
    pts.forEach((p, i) => { line(X(i), 70, p[0], p[1], "#aab4cf", 2); dot(p[0], p[1], 17, colours[i]); });
    const g = plot(60, 420, 520, 100, "Who has the energy", [Math.max(0, t - 40), Math.max(20, t)], [0, 1.05], "s"); s.q.forEach((_, i) => g.draw(log.map(q => [q[0], q[1 + i]]), colours[i], 2));
    label("Patterns mixed together now", 640, 70, WHITE, "left", 14);
    m.forEach((v, k) => { const y = 92 + k * 52, shape = modeShape(count.value, k); ctx.fillStyle = "#101626"; ctx.fillRect(640, y, 150, 16); ctx.fillStyle = GREEN; ctx.fillRect(640, y, 150 * v, 16); label((100 * v).toFixed(0) + "%", 798, y + 13, GREY, "left", 12); label((k + 1) + ".  " + (2 * Math.PI / modeRate(count.value, k, length.value, spring.value)).toFixed(2) + " s per swing", 640, y + 33, GREY, "left", 12); shape.forEach((x, j) => { const a = 845 + (j - (shape.length - 1) / 2) * 9; line(a, y + 14, a, y + 14 - 16 * x / Math.max(...shape.map(Math.abs)), colours[j], 4); }); });
    ["In a pure pattern every bob keeps time", "and nobody passes energy on. Any other", "start is a mixture of these patterns."].forEach((q, i) => label(q, 640, 440 + 21 * i, GREY, "left", 13));
    readout("Time", t.toFixed(1) + " s"); readout("Hand-over time", count.value === 2 && spring.value ? trade().toFixed(1) + " s" : "—"); readout("One alone swings in", (2 * Math.PI * Math.sqrt(length.value / G)).toFixed(2) + " s"); readout("Strongest pattern", main + 1 + "  (" + (100 * m[main]).toFixed(0) + "%)");
  });
}

if (typeof document !== "undefined") main();
