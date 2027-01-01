const TOP = { M: 0.3, R: 0.05, g: 9.81 };

function wheel(arm, rpm) {
  const I3 = TOP.M * TOP.R * TOP.R, I1 = I3 / 2 + TOP.M * arm * arm;
  return { I3, I1, twist: TOP.M * TOP.g * arm, L: I3 * rpm * 2 * Math.PI / 60 };
}

function steadyRate(w, theta) {
  const a = w.I1 * Math.cos(theta), d = w.L * w.L - 4 * a * w.twist;
  if (d < 0 || !w.L) return null;
  return Math.abs(a) < 1e-12 ? w.twist / w.L : 2 * w.twist / (w.L + Math.sqrt(d));
}

function rate(w, Lz, s) {
  const sn = Math.sin(s[0]), c = Math.cos(s[0]), p = (Lz - w.L * c) / (w.I1 * Math.max(1e-9, sn * sn));
  return [s[1], (w.I1 * p * p * sn * c - w.L * p * sn + w.twist * sn) / w.I1, p];
}

function stepTop(w, Lz, s, h) {
  const add = (k, f) => s.map((v, i) => v + f * k[i]), a = rate(w, Lz, s), b = rate(w, Lz, add(a, h / 2)), c = rate(w, Lz, add(b, h / 2)), d = rate(w, Lz, add(c, h));
  return s.map((v, i) => v + h / 6 * (a[i] + 2 * b[i] + 2 * c[i] + d[i]));
}

const energyOf = (w, Lz, s) => { const p = rate(w, Lz, s)[2]; return 0.5 * w.I1 * (s[1] ** 2 + (p * Math.sin(s[0])) ** 2) + w.twist * Math.cos(s[0]); };

function main() {
  setSize(900, 560);
  let s, w, Lz, roll = 0, t = 0, trail, low, high, look = [-0.6, 0.32], grabbed = null, lap = null, laps = 0, log = [];
  const rpm = slider("Spin of the wheel", 0, 6000, 50, 2500, "turns a minute", reset);
  const arm = slider("Distance from stand to wheel", 2, 12, 0.5, 6, "cm", reset);
  const tilt = slider("Starting angle from upright", 20, 150, 1, 90, "°", reset);
  const speed = slider("Playback speed", 0.1, 2, 0.1, 1, "×");
  const smooth = checkbox("Give it a gentle push to start it turning", false, reset);
  const arrows = checkbox("Show the arrows", true);
  addPlayButton();
  button("Let go again", () => { reset(); play(true); });
  button("No spin", () => { rpm.set(0); reset(); play(true); });
  function reset() {
    w = wheel(arm.value / 100, rpm.value); const th = tilt.value * Math.PI / 180, p = smooth.value ? steadyRate(w, th) || 0 : 0;
    Lz = w.L * Math.cos(th) + w.I1 * p * Math.sin(th) ** 2; s = [th, 0, 0]; t = 0; trail = []; low = high = th; lap = null; laps = 0; log = [];
  }
  reset();
  const CX = 330, CY = 285, SC = 1650;
  const view = v => { const c = Math.cos(look[0]), q = Math.sin(look[0]), x = c * v[0] - q * v[1], y = q * v[0] + c * v[1], e = Math.sin(look[1]), f = Math.cos(look[1]); return [CX + SC * x, CY - SC * (f * v[2] - e * y), e * v[2] + f * y]; };
  canvas.style.touchAction = "pan-y";
  canvas.addEventListener("pointerdown", e => { const q = pointer(e); if (q[0] < 650) { grabbed = [q, look.slice()]; canvas.setPointerCapture(e.pointerId); } });
  canvas.addEventListener("pointermove", e => { if (!grabbed) return; const q = pointer(e); look = [grabbed[1][0] + (q[0] - grabbed[0][0]) * 0.008, Math.max(-0.2, Math.min(1.45, grabbed[1][1] + (q[1] - grabbed[0][1]) * 0.006))]; });
  ["pointerup", "pointercancel"].forEach(n => canvas.addEventListener(n, () => { grabbed = null; }));
  const deg = 180 / Math.PI, nod = () => (high - low) * deg;
  challenge("Keep it up: go all the way round without dropping more than 5°", () => laps >= 1 && (high - tilt.value / deg) * deg < 5);
  challenge("Make one trip round take 5 seconds (±0.2 s)", () => laps >= 1 && Math.abs(lap - 5) <= 0.2);
  challenge("Make it nod by more than 15° and still go all the way round", () => laps >= 1 && nod() > 15 && rpm.value > 0);

  start(dt => {
    const T = dt * speed.value, n = Math.ceil(T / 0.0004);
    for (let i = 0; i < n; i++) { s = stepTop(w, Lz, s, T / n); if (s[0] < low) low = s[0]; if (s[0] > high) high = s[0]; }
    t += T; roll += T * Math.min(9, rpm.value * 2 * Math.PI / 60 * 0.04);
    if (Math.abs(s[2]) >= 2 * Math.PI * (laps + 1)) { laps++; lap = t / laps; }
    const a = arm.value / 100, sn = Math.sin(s[0]), axis = [sn * Math.cos(s[2]), sn * Math.sin(s[2]), Math.cos(s[0])], tip = axis.map(v => v * (a + 0.02));
    if (T) { trail.push(tip); if (trail.length > 900) trail.shift(); }
    clear();
    label("Drag to look from another side", 16, 26, WHITE);
    const ring = [], base = []; for (let i = 0; i <= 60; i++) { const q = i / 60 * 2 * Math.PI; ring.push(view([0.13 * Math.cos(q), 0.13 * Math.sin(q), -0.15])); base.push(view([0.035 * Math.cos(q), 0.035 * Math.sin(q), -0.15])); }
    ctx.fillStyle = "#0a0e18"; ctx.beginPath(); ring.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.fill(); curve(ring, "#262b3d", 1);
    ctx.fillStyle = "#3a4259"; ctx.beginPath(); base.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.fill();
    const o = view([0, 0, 0]), b = view([0, 0, -0.15]), hub = view(axis.map(v => v * a)), end = view(tip);
    line(b[0], b[1], o[0], o[1], "#6f7a99", 7);
    if (trail.length > 1) curve(trail.map(view), GOLD, 2);
    const e1 = [-Math.sin(s[2]), Math.cos(s[2]), 0], e2 = [axis[1] * e1[2] - axis[2] * e1[1], axis[2] * e1[0] - axis[0] * e1[2], axis[0] * e1[1] - axis[1] * e1[0]];
    const rim = (q, r) => view([0, 1, 2].map(i => axis[i] * a + r * (Math.cos(q) * e1[i] + Math.sin(q) * e2[i])));
    const drawWheel = () => {
      const pts = []; for (let i = 0; i <= 60; i++) pts.push(rim(i / 60 * 2 * Math.PI, TOP.R));
      ctx.fillStyle = "rgba(76,201,240,0.10)"; ctx.beginPath(); pts.forEach((p, i) => i ? ctx.lineTo(p[0], p[1]) : ctx.moveTo(p[0], p[1])); ctx.fill();
      for (let i = 0; i < 6; i++) { const p = rim(roll + i * Math.PI / 3, TOP.R); line(hub[0], hub[1], p[0], p[1], i ? "#8fa3c8" : RED, i ? 2 : 3); }
      curve(pts, BLUE, 8);
    };
    const front = hub[2] < o[2]; if (!front) drawWheel();
    line(o[0], o[1], end[0], end[1], WHITE, 4); dot(o[0], o[1], 6, "#aab4cf"); if (front) drawWheel(); dot(end[0], end[1], 4, GOLD);
    if (arrows.value) {
      const far = v => view([0, 1, 2].map(i => axis[i] * a + v[i])), f = far([0, 0, -0.07]); arrowLine(hub[0], hub[1], f[0], f[1], VIOLET, 3.5); label("weight", f[0] + 8, f[1] + 4, VIOLET, "left", 12);
      if (w.L) { const k = 0.03 + 0.07 * Math.min(1, rpm.value / 6000), l = far(axis.map(v => v * (k + 0.03))); arrowLine(end[0], end[1], l[0], l[1], GREEN, 3.5); label("spin", l[0] + 8, l[1] - 4, GREEN, "left", 12); const q = far(e1.map(v => v * 0.065)); arrowLine(hub[0], hub[1], q[0], q[1], RED, 3.5); label("twist from the weight", q[0] + 8, q[1] + 4, RED, "left", 12); }
    }
    const x = 660; label("Why doesn't it fall?", x, 60, WHITE, "left", 16);
    ["The weight tries to tip the wheel over.", "That twist points sideways (red), and", "the spin (green) turns towards it.", "So the wheel moves round, not down."].forEach((q, i) => label(q, x, 88 + 21 * i, GREY, "left", 13));
    const g = plot(x, 220, 215, 170, "Angle from upright", [Math.max(0, t - 8), Math.max(8, t)], [0, 180], "s", "°");
    if (T) log.push([t, Math.acos(Math.cos(s[0])) * deg]); if (log.length > 900) log.shift();
    g.draw(log, GOLD, 2); line(x, g.Y(90), x + 215, g.Y(90), "#262b3d", 1); label("level", x + 210, g.Y(90) - 5, GREY, "right", 11);
    const steady = steadyRate(w, tilt.value / deg);
    label(!rpm.value ? "No spin: it just swings." : !steady ? "Too slow to hold itself up." : nod() > 15 ? "Slow spin: it nods as it goes round." : "Fast spin: it glides round almost level.", x, 440, GOLD, "left", 13);
    label("The spin is drawn slower than it really is.", x, 466, GREY, "left", 12);
    readout("Trips round", Math.floor(Math.abs(s[2]) / 2 / Math.PI) + (lap ? ", " + lap.toFixed(1) + " s each" : ""));
    readout("Expected for smooth turning", steady ? (2 * Math.PI / steady).toFixed(1) + " s" : "—");
    readout("Nodding", nod().toFixed(1) + "°");
    readout("Angle now", (Math.acos(Math.cos(s[0])) * deg).toFixed(0) + "°");
  });
}

if (typeof document !== "undefined") main();
