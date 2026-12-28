const OMEGA_R = 9.2e-5, GYR = 977.8;

function darkEnergy(a, w0, wa) {
  return a ** (-3 * (1 + w0 + wa)) * Math.exp(-3 * wa * (1 - a));
}

function acceleration(a, c) {
  const w = c.w0 + c.wa * (1 - a);
  return -0.5 * a * (c.Om / a ** 3 + 2 * OMEGA_R / a ** 4 + c.Ode * darkEnergy(a, c.w0, c.wa) * (1 + 3 * w));
}

function integrate(c, direction, tMax) {
  let a = 1, v = 1, t = 0;
  const path = [[0, 1, 1]];
  for (let n = 0; n < 60000; n++) {
    const h = direction * Math.min(0.002, 0.004 * a / Math.max(Math.abs(v), 1e-6));
    const a1 = v, b1 = acceleration(a, c);
    const a2 = v + h * b1 / 2, b2 = acceleration(a + h * a1 / 2, c);
    const a3 = v + h * b2 / 2, b3 = acceleration(a + h * a2 / 2, c);
    const a4 = v + h * b3, b4 = acceleration(a + h * a3, c);
    a += h * (a1 + 2 * a2 + 2 * a3 + a4) / 6;
    v += h * (b1 + 2 * b2 + 2 * b3 + b4) / 6;
    t += h;
    if (!(a > 1e-4)) return { path, end: "zero" };
    path.push([t, a, v]);
    if (a > 8 || Math.abs(t) > tMax) return { path, end: "open" };
  }
  return { path, end: "open" };
}

function history(c) {
  const unit = GYR / c.H0;
  const back = integrate(c, -1, 3), ahead = integrate(c, 1, 4);
  const age = back.end === "zero" ? -back.path[back.path.length - 1][0] * unit : null;
  const path = back.path.slice(1).reverse().concat(ahead.path).map(([t, a, v]) => ({ t: t * unit, a, H: v / a * c.H0, acc: acceleration(a, c) }));
  return { path, age, crunch: ahead.end === "zero" ? ahead.path[ahead.path.length - 1][0] * unit : null };
}

function main() {
  setSize(900, 560);
  let model, t = -13.5;
  const reference = history({ H0: 67.4, Om: 0.315, Ode: 1 - 0.315 - OMEGA_R, w0: -1, wa: 0 });

  const H0 = slider("H₀", 50, 90, 0.1, 67.4, "km/s/Mpc", solve);
  const Om = slider("Matter Ωm", 0, 3, 0.005, 0.315, "", solve);
  const flat = checkbox("Keep space flat", true, solve);
  const Ode = slider("Dark energy ΩDE", -0.5, 1.5, 0.005, 0.685, "", solve);
  const w0 = slider("w₀", -1.5, 0, 0.01, -1, "", solve);
  const wa = slider("wₐ", -2, 0.5, 0.01, 0, "", solve);
  const speed = slider("Playback", 0.5, 10, 0.5, 3, "Gyr per s");

  const params = () => ({ H0: H0.value, Om: Om.value, Ode: flat.value ? 1 - Om.value - OMEGA_R : Ode.value, w0: w0.value, wa: wa.value });
  function solve() { model = history(params()); Ode.show(!flat.value); }
  function preset(om, ode, isFlat) {
    H0.set(67.4); Om.set(om); Ode.set(ode); flat.set(isFlat); w0.set(-1); wa.set(0);
    solve(); t = model.path[0].t; play(true);
  }

  addPlayButton();
  button("From the start", () => { t = model.path[0].t; play(true); });
  button("Today", () => { t = 0; play(false); });
  button("ΛCDM", () => preset(0.315, 0.685, true));
  button("Matter only", () => preset(1, 0, true));
  button("Nearly empty", () => preset(0, 0, false));
  button("Big Crunch", () => preset(2.5, 0, false));
  solve();
  t = model.path[0].t;

  const at = time => {
    const p = model.path;
    let lo = 0, hi = p.length - 1;
    if (time <= p[0].t) return p[0];
    if (time >= p[hi].t) return p[hi];
    while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (p[mid].t > time) hi = mid; else lo = mid; }
    const f = (time - p[lo].t) / (p[hi].t - p[lo].t), mix = key => p[lo][key] + f * (p[hi][key] - p[lo][key]);
    return { t: time, a: mix("a"), H: mix("H"), acc: mix("acc") };
  };

  const G = { x: 500, y: 60, w: 375, h: 400, t0: -20, t1: 30, top: 3 };
  const gx = v => G.x + (v - G.t0) / (G.t1 - G.t0) * G.w, gy = a => G.y + G.h - a / G.top * G.h;
  handle(() => [gx(t), gy(Math.min(G.top, at(t).a))], x => { play(false); t = G.t0 + (x - G.x) / G.w * (G.t1 - G.t0); clampTime(); }, 30);
  function clampTime() { t = Math.max(model.path[0].t, G.t0, Math.min(t, G.t1, model.path[model.path.length - 1].t)); }

  const q0 = () => -acceleration(1, params());
  challenge("Build a universe that recollapses", () => model.crunch !== null);
  challenge("Build a flat universe that is slowing down today", () => flat.value && q0() > 0);
  challenge("Keep H₀ at 70 or more and still get an age of at least 14 Gyr", () => H0.value >= 70 && model.age !== null && model.age >= 14);

  const galaxies = [];
  let seed = 7;
  const random = () => (seed = seed * 16807 % 2147483647) / 2147483647;
  for (let k = 0; k < 900; k++) galaxies.push({ x: (random() - 0.5) * 1400, y: (random() - 0.5) * 1400, r: 1.5 + 2.2 * random(), tilt: Math.PI * random(), hue: random() });

  function drawGalaxies(a) {
    ctx.save();
    ctx.beginPath(); ctx.rect(20, 60, 420, 400); ctx.clip();
    ctx.fillStyle = "#020308"; ctx.fillRect(20, 60, 420, 400);
    for (const g of galaxies) {
      const x = 230 + g.x * a, y = 260 + g.y * a;
      ctx.fillStyle = g.hue > 0.6 ? "#ffd9a0" : g.hue > 0.3 ? "#a9c8ff" : "#f2f2f2";
      ctx.beginPath(); ctx.ellipse(x, y, g.r * 1.7, g.r * 0.8, g.tilt, 0, 2 * Math.PI); ctx.fill();
    }
    const box = 150 * a;
    ctx.strokeStyle = GOLD; ctx.lineWidth = 1.5; ctx.strokeRect(230 - box / 2, 260 - box / 2, box, box);
    ctx.restore();
    label("Galaxies keep their size while the space between them stretches", 20, 46, WHITE, "left", 13);
  }

  start(dt => {
    if (dt) {
      const before = t;
      t += dt * speed.value;
      clampTime();
      if (t === before) play(false);
    }
    clampTime();
    const now = at(t);
    clear();
    drawGalaxies(now.a);

    label("Scale factor a(t)", G.x, 46, WHITE, "left", 13);
    label("dashed: Planck 2018 flat ΛCDM", G.x + G.w, 46, GREY, "right", 13);
    ctx.strokeStyle = "#262b3d"; ctx.lineWidth = 1; ctx.strokeRect(G.x, G.y, G.w, G.h);
    for (let k = 1; k < 3; k++) { line(G.x, gy(k), G.x + G.w, gy(k), "#262b3d", 1); label(String(k), G.x - 6, gy(k) + 5, GREY, "right", 13); }
    for (let k = -20; k <= 30; k += 10) label(k === 0 ? "today" : k + "", gx(k), G.y + G.h + 18, GREY, "center", 13);
    label("Gyr from today", G.x + G.w, G.y + G.h + 38, GREY, "right", 13);
    ctx.save();
    ctx.beginPath(); ctx.rect(G.x, G.y, G.w, G.h); ctx.clip();
    line(gx(0), G.y, gx(0), G.y + G.h, "#38405c", 1, [3, 4]);
    curve(reference.path.map(p => [gx(p.t), gy(p.a)]), GREY, 1.5, [6, 5]);
    curve(model.path.map(p => [gx(p.t), gy(p.a)]), BLUE, 2.5);
    ctx.restore();
    grip(gx(t), gy(Math.min(G.top, now.a)), BLUE);

    const w = 420 * now.a / 8, red = Math.max(0, Math.min(1, now.a));
    const wavePoints = [];
    for (let x = 0; x <= 420; x += 1) wavePoints.push([20 + x, 505 + 16 * Math.sin(2 * Math.PI * x / Math.max(3, w))]);
    curve(wavePoints, "hsl(" + (260 - 260 * red) + ",90%,65%)", 2);
    label("Light travelling freely is stretched by the same factor a", 20, 548, GREY, "left", 13);

    readout("Age of this universe", model.age === null ? "no Big Bang" : model.age.toFixed(2) + " Gyr");
    readout("Time from today", t.toFixed(1) + " Gyr");
    readout("Redshift z", now.a <= 1 ? (1 / now.a - 1).toFixed(2) : "future");
    readout("H at this time", now.H.toFixed(1) + " km/s/Mpc");
    readout("Expansion is", now.H < 0 ? "reversed" : now.acc > 0 ? "speeding up" : "slowing down");
    readout("Deceleration q₀", q0().toFixed(3));
  });
}

if (typeof document !== "undefined") main();
