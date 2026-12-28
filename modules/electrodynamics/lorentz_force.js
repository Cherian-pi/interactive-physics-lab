function borisStep(p, h, qm, E, B) {
  let vx = p.vx + qm * E[0] * h / 2, vy = p.vy + qm * E[1] * h / 2;
  const t = Math.tan(qm * B * h / 2), s = 2 * t / (1 + t * t);
  const ux = vx + vy * t, uy = vy - vx * t;
  vx += uy * s; vy -= ux * s;
  p.vx = vx + qm * E[0] * h / 2; p.vy = vy + qm * E[1] * h / 2;
  p.x += h * p.vx; p.y += h * p.vy;
}

function main() {
  setSize(900, 540);
  const kinds = { Proton: [1, 1.0073], "Alpha particle": [2, 4.0015], Deuteron: [1, 2.0136], Antiproton: [-1, 1.0073] };
  const QM = 9.6485e7, S = 1500;
  let p, trail, t, v0 = [2e5, 0], x0 = [-0.15, 0], E = [0, 0], shots = [];
  const kind = select("Particle", Object.keys(kinds), launch);
  const B = slider("Magnetic field B, out of the page", -200, 200, 1, 50, "mT", launch);
  const rate = slider("Playback", 0.1, 3, 0.1, 0.6, "µs per s");
  const arrows = checkbox("Show the forces", true);
  const qm = () => QM * kinds[kind.value][0] / kinds[kind.value][1];

  function launch() { p = { x: x0[0], y: x0[1], vx: v0[0], vy: v0[1] }; t = 0; trail = []; }
  launch();
  addPlayButton();
  button("⟲ Launch again", () => { launch(); play(true); });
  button("Keep this path", () => { shots.push(trail.slice()); if (shots.length > 5) shots.shift(); });
  button("Clear paths", () => { shots = []; });
  button("No electric field", () => { E = [0, 0]; launch(); play(true); });

  const X = x => 450 + S * x, Y = y => 270 - S * y, VS = 3.5e-4, ES = 4e-3, dial = [800, 90];
  handle(() => [X(p.x) + VS * p.vx, Y(p.y) - VS * p.vy], (x, y) => {
    play(false); v0 = [(x - X(p.x)) / VS, (Y(p.y) - y) / VS]; x0 = [p.x, p.y]; launch();
  }, 20, () => play(true));
  handle(() => [X(p.x), Y(p.y)], (x, y) => { play(false); x0 = [(x - 450) / S, (270 - y) / S]; v0 = [p.vx, p.vy]; launch(); }, 24, () => play(true));
  handle(() => [dial[0] + ES * E[0], dial[1] - ES * E[1]], (x, y) => {
    let a = (x - dial[0]) / ES, b = (dial[1] - y) / ES; const m = Math.hypot(a, b);
    if (m > 2e4) { a *= 2e4 / m; b *= 2e4 / m; }
    E = m < 800 ? [0, 0] : [a, b]; launch();
  }, 24, () => play(true));

  const speed = () => Math.hypot(p.vx, p.vy), radius = () => B.value ? speed() / Math.abs(qm() * B.value * 1e-3) : Infinity;
  const net = () => [E[0] + p.vy * B.value * 1e-3, E[1] - p.vx * B.value * 1e-3];
  const strength = () => Math.hypot(...E);
  challenge("Bend a particle into a circle of radius 8 cm (within 3%)", () => strength() === 0 && Math.abs(radius() / 0.08 - 1) < 0.03);
  challenge("Velocity selector: balance E and B so the particle goes nearly straight",
    () => B.value !== 0 && strength() > 1000 && speed() > 5e4 && Math.hypot(...net()) < 0.08 * strength());
  challenge("Bend an antiproton and a proton opposite ways, keeping the first path", () => {
    if (!shots.length || strength() || !B.value) { return false; }
    const turn = q => { const n = q.length - 1, k = n >> 1; return n < 20 ? 0 : (q[k][0] - q[0][0]) * (q[n][1] - q[k][1]) - (q[k][1] - q[0][1]) * (q[n][0] - q[k][0]); };
    return shots.some(s => turn(s.slice(0, 40)) * turn(trail.slice(0, 40)) < 0);
  });

  start(dt => {
    if (dt) {
      const total = dt * rate.value * 1e-6, n = Math.ceil(total / 2e-10);
      for (let k = 0; k < n; k++) borisStep(p, total / n, qm(), E, B.value * 1e-3);
      t += total;
      trail.push([p.x, p.y]);
      if (trail.length > 2500) trail.shift();
      if (Math.abs(p.x) > 0.36 || Math.abs(p.y) > 0.24) { shots.push(trail.slice()); if (shots.length > 3) shots.shift(); launch(); }
    }
    clear();
    const n = Math.round(Math.abs(B.value) / 40) + 1, gap = 110 / n;
    if (B.value) for (let x = gap / 2; x < 900; x += gap) for (let y = gap / 2; y < 540; y += gap) {
      if (B.value > 0) dot(x, y, 1.8, "#31507a"); else { line(x - 3, y - 3, x + 3, y + 3, "#31507a", 1.2); line(x - 3, y + 3, x + 3, y - 3, "#31507a", 1.2); }
    }
    shots.forEach(q => { if (q.length > 1) curve(q.map(a => [X(a[0]), Y(a[1])]), "rgba(183,156,255,0.6)", 1.5); });
    if (trail.length > 1) curve(trail.map(a => [X(a[0]), Y(a[1])]), GOLD, 2.5);
    const sx = X(p.x), sy = Y(p.y), sign = Math.sign(kinds[kind.value][0]), F = net();
    if (arrows.value) arrowLine(sx, sy, sx + sign * ES * F[0], sy - sign * ES * F[1], RED, 3);
    arrowLine(sx, sy, sx + VS * p.vx, sy - VS * p.vy, GREEN, 3);
    grip(sx + VS * p.vx, sy - VS * p.vy, GREEN);
    dot(sx, sy, 11, sign > 0 ? RED : BLUE);
    label(sign > 0 ? "+" : "−", sx, sy + 6, WHITE, "center", 17);
    ctx.fillStyle = "rgba(18,22,36,0.9)"; ctx.beginPath(); ctx.arc(dial[0], dial[1], 82, 0, 2 * Math.PI); ctx.fill();
    ctx.strokeStyle = "#38405c"; ctx.stroke();
    arrowLine(dial[0], dial[1], dial[0] + ES * E[0], dial[1] - ES * E[1], BLUE, 3);
    grip(dial[0] + ES * E[0], dial[1] - ES * E[1], BLUE);
    label("drag to set E", dial[0], 190, BLUE, "center", 13);
    line(40, 510, 40 + S * 0.05, 510, WHITE, 2); label("5 cm", 40, 502, WHITE, "left", 13);
    label("Drag the particle, its green velocity arrow, or the E dial", 20, 28, WHITE);
    readout("Speed", (speed() / 1000).toFixed(0) + " km/s");
    readout("Electric field", (strength() / 1000).toFixed(1) + " kV/m");
    readout("Radius from B alone", B.value ? (radius() * 100).toFixed(1) + " cm" : "straight");
    readout("Orbit period", B.value ? (2 * Math.PI / Math.abs(qm() * B.value * 1e-3) * 1e6).toFixed(2) + " µs" : "none");
    readout("Kinetic energy", (0.5 * speed() ** 2 / Math.abs(qm()) * Math.abs(kinds[kind.value][0]) / 1000).toFixed(2) + " keV");
  });
}

if (typeof document !== "undefined") main();
