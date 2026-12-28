function pendulumDerivs([a, b, wa, wb], p) {
  const d = a - b, s = Math.sin(d), c = Math.cos(d);
  const M = p.m1 + p.m2, den = p.m1 + p.m2 * s * s;
  return [
    wa, wb,
    (p.m2 * p.g * Math.sin(b) * c - p.m2 * s * (p.l1 * wa * wa * c + p.l2 * wb * wb) - M * p.g * Math.sin(a)) / (p.l1 * den),
    (M * (p.l1 * wa * wa * s - p.g * Math.sin(b) + p.g * Math.sin(a) * c) + p.m2 * p.l2 * wb * wb * s * c) / (p.l2 * den)
  ];
}

function pendulumStep(y, h, p) {
  const add = (k, f) => y.map((v, i) => v + f * k[i]);
  const k1 = pendulumDerivs(y, p), k2 = pendulumDerivs(add(k1, h / 2), p);
  const k3 = pendulumDerivs(add(k2, h / 2), p), k4 = pendulumDerivs(add(k3, h), p);
  return y.map((v, i) => v + h * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]) / 6);
}

function pendulumEnergy([a, b, wa, wb], p) {
  const kinetic = 0.5 * (p.m1 + p.m2) * (p.l1 * wa) ** 2 + 0.5 * p.m2 * (p.l2 * wb) ** 2
    + p.m2 * p.l1 * p.l2 * wa * wb * Math.cos(a - b);
  return kinetic - (p.m1 + p.m2) * p.g * p.l1 * Math.cos(a) - p.m2 * p.g * p.l2 * Math.cos(b);
}

function main() {
  setSize(900, 560);
  let y, ghost, t, E0, trail, gap, turned;
  let first = [1.2, 1.2];

  const l1 = slider("Upper length", 0.4, 1.2, 0.05, 1, "m", reset);
  const l2 = slider("Lower length", 0.4, 1.2, 0.05, 1, "m", reset);
  const m1 = slider("Upper mass", 0.2, 5, 0.1, 1, "kg", reset);
  const m2 = slider("Lower mass", 0.2, 5, 0.1, 1, "kg", reset);
  const g = slider("Gravity", 1, 25, 0.1, 9.8, "m/s²", reset);
  const power = slider("Twin offset, 10ⁿ rad, n =", -9, -1, 1, -3, "", reset);
  const twin = checkbox("Show the twin pendulum", true);
  const p = () => ({ l1: l1.value, l2: l2.value, m1: m1.value, m2: m2.value, g: g.value });

  function reset() {
    y = [first[0], first[1], 0, 0];
    ghost = [first[0] + 10 ** power.value, first[1], 0, 0];
    t = 0; trail = []; gap = []; turned = false;
    E0 = pendulumEnergy(y, p());
  }

  addPlayButton();
  button("⟲ Reset", reset);
  button("Small swing", () => { first = [0.15, 0.2]; reset(); play(true); });
  button("Big swing", () => { first = [2.0, 2.4]; reset(); play(true); });

  const X = 270, Y = 250, S = 105;
  const bobs = s => {
    const x1 = X + S * l1.value * Math.sin(s[0]), y1 = Y + S * l1.value * Math.cos(s[0]);
    return [x1, y1, x1 + S * l2.value * Math.sin(s[1]), y1 + S * l2.value * Math.cos(s[1])];
  };
  reset();
  handle(() => bobs(y).slice(0, 2), (x, yy) => { play(false); first = [Math.atan2(x - X, yy - Y), y[1]]; reset(); }, 28, () => play(true));
  handle(() => bobs(y).slice(2), (x, yy) => {
    play(false);
    const [x1, y1] = bobs(y);
    first = [y[0], Math.atan2(x - x1, yy - y1)];
    reset();
  }, 28, () => play(true));

  const separation = () => {
    const a = bobs(y), b = bobs(ghost);
    return Math.hypot(a[2] - b[2], a[3] - b[3]) / S;
  };
  challenge("Flip the lower bob right over the top", () => turned);
  challenge("Make the twins end up 1 m apart from an offset of 10⁻⁶ rad or less", () => power.value <= -6 && separation() > 1);
  challenge("Find a swing where the twins stay within 1 cm for 20 s, starting 10⁻³ rad apart",
    () => power.value === -3 && t > 20 && Math.max(...gap.map(v => v[1])) < 0.01);

  function drawGap() {
    const x = 610, yy = 60, w = 260, h = 420;
    label("Distance between the twins", x, yy - 14, WHITE);
    ctx.strokeStyle = "#262b3d"; ctx.lineWidth = 1; ctx.strokeRect(x, yy, w, h);
    const level = v => yy + h - (Math.log10(Math.max(1e-10, v)) + 10) / 11 * h;
    for (let k = -9; k <= 0; k += 3) {
      line(x, level(10 ** k), x + w, level(10 ** k), "#262b3d", 1);
      label(k === 0 ? "1 m" : k === -3 ? "1 mm" : k === -6 ? "1 µm" : "1 nm", x - 6, level(10 ** k) + 5, GREY, "right", 13);
    }
    const span = Math.max(20, t);
    curve(gap.map(v => [x + v[0] / span * w, level(v[1])]), GOLD, 2);
    label("0", x, yy + h + 18, GREY, "left", 13);
    label(span.toFixed(0) + " s", x + w, yy + h + 18, GREY, "right", 13);
  }

  function drawArms(s, colour, alpha) {
    const [x1, y1, x2, y2] = bobs(s);
    ctx.globalAlpha = alpha;
    line(X, Y, x1, y1, WHITE, 3); line(x1, y1, x2, y2, WHITE, 3);
    dot(x1, y1, 9 + 3 * Math.sqrt(m1.value), colour);
    dot(x2, y2, 9 + 3 * Math.sqrt(m2.value), colour);
    ctx.globalAlpha = 1;
  }

  start(dt => {
    const h = 0.0005, steps = Math.round(dt / h);
    for (let k = 0; k < steps; k++) {
      y = pendulumStep(y, h, p());
      ghost = pendulumStep(ghost, h, p());
      t += h;
    }
    if (Math.abs(y[1] - first[1]) > 2 * Math.PI || Math.abs(y[1]) > Math.PI && Math.abs(first[1]) < Math.PI) turned = true;
    if (steps) {
      const b = bobs(y);
      trail.push([b[2], b[3]]);
      if (trail.length > 400) trail.shift();
      gap.push([t, separation()]);
      if (gap.length > 4000) gap = gap.filter((v, i) => i % 2);
    }
    clear();
    for (let k = 1; k < trail.length; k++) {
      ctx.globalAlpha = k / trail.length;
      line(...trail[k - 1], ...trail[k], BLUE, 2);
    }
    ctx.globalAlpha = 1;
    if (twin.value) drawArms(ghost, RED, 0.45);
    drawArms(y, BLUE, 1);
    dot(X, Y, 5, GREY);
    label("Drag either bob, then let go", 20, 30, GREY);
    drawGap();
    const E = pendulumEnergy(y, p());
    readout("Time", t.toFixed(1) + " s");
    readout("Total energy", E.toFixed(3) + " J");
    readout("Energy drift", (E - E0).toExponential(1) + " J");
    readout("Twin distance", separation() < 0.001 ? separation().toExponential(1) + " m" : separation().toFixed(3) + " m");
  });
}

if (typeof document !== "undefined") main();
