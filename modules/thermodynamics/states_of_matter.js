function forces(p, box, out) {
  const n = p.x.length;
  out.ax.fill(0); out.ay.fill(0); out.near.fill(0);
  let U = 0;
  for (let i = 0; i < n; i++) for (let j = i + 1; j < n; j++) {
    const dx = p.x[i] - p.x[j], dy = p.y[i] - p.y[j];
    if (dx > 2.5 || dx < -2.5 || dy > 2.5 || dy < -2.5) continue;
    const r2 = dx * dx + dy * dy;
    if (r2 > 6.25) continue;
    if (r2 < 2.25) { out.near[i]++; out.near[j]++; }
    const s = 1 / Math.max(0.55, r2), s3 = s * s * s, f = 24 * s * s3 * (2 * s3 - 1);
    U += 4 * s3 * (s3 - 1) + 0.016316891;
    out.ax[i] += f * dx; out.ay[i] += f * dy; out.ax[j] -= f * dx; out.ay[j] -= f * dy;
  }
  for (let i = 0; i < n; i++) {
    out.ay[i] -= box.g; U += box.g * p.y[i];
    const lx = 0.6 - p.x[i], hx = p.x[i] - box.w + 0.6, ly = 0.6 - p.y[i], hy = p.y[i] - box.h + 0.6;
    if (lx > 0) { out.ax[i] += 200 * lx; U += 100 * lx * lx; }
    if (hx > 0) { out.ax[i] -= 200 * hx; U += 100 * hx * hx; }
    if (ly > 0) { out.ay[i] += 200 * ly; U += 100 * ly * ly; }
    if (hy > 0) { out.ay[i] -= 200 * hy; U += 100 * hy * hy; }
  }
  return U;
}

function kinetic(p) {
  let K = 0;
  for (let i = 0; i < p.x.length; i++) K += 0.5 * (p.vx[i] ** 2 + p.vy[i] ** 2);
  return K;
}

function crystal(n, box) {
  const p = { x: new Float64Array(n), y: new Float64Array(n), vx: new Float64Array(n), vy: new Float64Array(n) };
  const a = 1.115, row = 15;
  for (let i = 0; i < n; i++) {
    const r = Math.floor(i / row), c = i % row;
    p.x[i] = box.w / 2 + (c - (row - 1) / 2 + (r % 2 ? 0.25 : -0.25)) * a;
    p.y[i] = 0.75 + r * a * 0.866;
  }
  return p;
}

function stepMolecules(p, box, o, dt) {
  const n = p.x.length;
  for (let i = 0; i < n; i++) { p.vx[i] += 0.5 * dt * o.ax[i]; p.vy[i] += 0.5 * dt * o.ay[i]; p.x[i] += dt * p.vx[i]; p.y[i] += dt * p.vy[i]; }
  o.U = forces(p, box, o);
  for (let i = 0; i < n; i++) { p.vx[i] += 0.5 * dt * o.ax[i]; p.vy[i] += 0.5 * dt * o.ay[i]; }
}

function main() {
  setSize(900, 540);
  const N = 135, DT = 0.005, SC = 21, X0 = 24, Y0 = 500;
  const KINDS = { "Argon": [119.8, "#4cc9f0"], "Neon": [35.7, "#ff8f6b"], "Krypton": [164, "#b79cff"] };
  const box = { w: 26, h: 21, g: 0.02 };
  let p, o, T, neighbours, order, trail, given, drift, home, homeTime, seen = { solid: false, liquid: false, gas: false }, refrozen = false;
  const kind = select("Substance", Object.keys(KINDS), reset);
  const power = slider("Heater (+) or cooler (−)", -10, 10, 0.5, 0, "");
  const height = slider("Height of the lid", 9, 21, 0.5, 21, "");
  const speed = slider("Playback speed", 1, 20, 1, 10, "steps");
  addPlayButton();
  button("Hold this temperature", () => power.set(0));
  button("Cold solid", reset);
  handle(() => [X0 + box.w * SC / 2, Y0 - box.h * SC], (x, y) => { height.set(Math.round((Y0 - y) / SC * 2) / 2); }, 30);
  function reset() {
    box.h = height.value; p = crystal(N, box);
    o = { ax: new Float64Array(N), ay: new Float64Array(N), near: new Float64Array(N) };
    for (let i = 0; i < N; i++) { p.vx[i] = 0.55 * (Math.random() + Math.random() + Math.random() - 1.5); p.vy[i] = 0.55 * (Math.random() + Math.random() + Math.random() - 1.5); }
    o.U = forces(p, box, o); T = kinetic(p) / N; neighbours = 5; drift = 0; trail = []; given = 0; power.set(0); mark();
    seen = { solid: true, liquid: false, gas: false }; refrozen = false;
  }
  function mark() { home = [Float64Array.from(p.x), Float64Array.from(p.y)]; homeTime = 0; }
  const state = () => neighbours < 2.2 ? "gas" : neighbours < 3.4 ? "liquid and gas" : drift > 0.04 ? "liquid" : "solid";
  reset();
  challenge("Melt the solid", () => seen.liquid);
  challenge("Boil it until it is all gas", () => seen.gas);
  challenge("Turn the gas back into a solid", () => refrozen);

  start(dt => {
    const steps = dt ? speed.value : 0;
    for (let s = 0; s < steps; s++) {
      if (box.h > height.value) box.h = Math.max(height.value, box.h - 0.004); else box.h = height.value;
      stepMolecules(p, box, o, DT);
      let K = kinetic(p), add = power.value * 0.35 * DT * N / 135 * 4;
      if (add < 0 && K / N < 0.03) add = 0;
      if (K / N > 1.6 && add > 0) add = 0;
      const f = Math.sqrt(Math.max(0.2, (K + add) / K));
      for (let i = 0; i < N; i++) { p.vx[i] *= f; p.vy[i] *= f; }
      given += add; homeTime += DT;
      T += 0.004 * (K / N - T);
      let sum = 0; for (let i = 0; i < N; i++) sum += o.near[i];
      neighbours += 0.002 * (sum / N - neighbours);
    }
    if (homeTime > 6) {
      const d = []; let cx = 0, cy = 0;
      for (let i = 0; i < N; i++) { cx += (p.x[i] - home[0][i]) / N; cy += (p.y[i] - home[1][i]) / N; }
      for (let i = 0; i < N; i++) d.push((p.x[i] - home[0][i] - cx) ** 2 + (p.y[i] - home[1][i] - cy) ** 2);
      d.sort((a, b) => a - b);
      drift = 0.5 * drift + 0.5 * d[Math.floor(N / 2)] / homeTime; mark();
      const now = state();
      if (now === "liquid") seen.liquid = true;
      if (now === "gas") { seen.gas = true; seen.liquid = true; }
      if (now === "solid" && seen.gas) refrozen = true;
    }
    const [eps, colour] = KINDS[kind.value], E = (kinetic(p) + o.U) / N;
    if (steps) { trail.push([E, T * eps]); if (trail.length > 4000) trail.shift(); }
    clear();
    const x1 = X0 + box.w * SC, lid = Y0 - box.h * SC;
    ctx.fillStyle = "#0a1220"; ctx.fillRect(X0, lid, box.w * SC, box.h * SC);
    line(X0, 40, X0, Y0, "#56607c", 4); line(x1, 40, x1, Y0, "#56607c", 4);
    const h = power.value / 10;
    line(X0, Y0 + 5, x1, Y0 + 5, h > 0 ? "rgb(255," + (170 - 110 * h) + ",70)" : h < 0 ? "rgb(110," + (190 + 30 * h) + ",255)" : "#56607c", 10);
    if (h) for (let i = 0; i < 9; i++) { const fx = X0 + 40 + i * 58, a = 6 + 14 * Math.abs(h); if (h > 0) arrowLine(fx, Y0 + 32, fx, Y0 + 32 - a, GOLD, 2); else arrowLine(fx, Y0 + 32 - a, fx, Y0 + 32, BLUE, 2); }
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) {
      const dx = p.x[i] - p.x[j], dy = p.y[i] - p.y[j], r2 = dx * dx + dy * dy;
      if (r2 < 1.7) line(X0 + p.x[i] * SC, Y0 - p.y[i] * SC, X0 + p.x[j] * SC, Y0 - p.y[j] * SC, "rgba(255,255,255,0.18)", 2);
    }
    for (let i = 0; i < N; i++) dot(X0 + p.x[i] * SC, Y0 - p.y[i] * SC, 9, colour);
    line(X0, lid, x1, lid, WHITE, 6); grip(X0 + box.w * SC / 2, lid, GREEN);
    label("Drag the lid, and heat or cool the box", 28, 26, WHITE);
    const now = state();
    label(now, 604, 70, now === "solid" ? BLUE : now === "gas" ? RED : GREEN, "left", 26);
    label("Lines join molecules that are holding", 604, 96, GREY, "left", 12); label("on to each other.", 604, 112, GREY, "left", 12);
    const lo = Math.min(-3, ...trail.slice(-1).map(q => q[0])), g = plot(620, 160, 256, 220, "Temperature", [Math.min(-3, lo), 1.6], [0, 1.6 * eps], "", "K");
    label("energy per molecule →", 748, 396, GREY, "center", 12);
    g.draw(trail, colour, 2);
    if (trail.length) dot(g.X(Math.min(1.6, E)), g.Y(Math.min(1.6 * eps, T * eps)), 6, WHITE);
    label("Where the line flattens, the energy is", 604, 430, GREY, "left", 12); label("breaking bonds instead of heating it up.", 604, 446, GREY, "left", 12);
    label("Flat, two-dimensional model: it melts and", 604, 476, GREY, "left", 12); label("boils at lower temperatures than the real thing.", 604, 492, GREY, "left", 12);
    readout("Temperature", (T * eps).toFixed(0) + " K");
    readout("State", now);
    readout("Neighbours each", neighbours.toFixed(1));
    readout("Energy added", (given / N * eps * 0.0083145).toFixed(2) + " kJ/mol");
  });
}

if (typeof document !== "undefined") main();
