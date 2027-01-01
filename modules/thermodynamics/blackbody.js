const HCK = 0.014387769, SIGMA = 5.670374e-8, SUN = 5772;

function planck(m, T) {
  return 1.1910429e-16 / Math.pow(m, 5) / Math.expm1(HCK / (m * T));
}
const wienPeak = T => 2.897771955e-3 / T;

function starColour(T) {
  const g = (l, c, a, b) => Math.exp(-0.5 * ((l - c) / (l < c ? a : b)) ** 2);
  let X = 0, Y = 0, Z = 0;
  for (let l = 380; l <= 780; l += 5) {
    const x = HCK / (l * 1e-9 * T), B = Math.exp(HCK / (560e-9 * T) - x) / Math.pow(l / 560, 5) / (1 - Math.exp(-x));
    X += B * (1.056 * g(l, 599.8, 37.9, 31) + 0.362 * g(l, 442, 16, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2));
    Y += B * (0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1));
    Z += B * (1.217 * g(l, 437, 11.8, 36) + 0.681 * g(l, 459, 26, 13.8));
  }
  const raw = [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.204 * Y + 1.057 * Z].map(v => Math.max(0, v));
  const top = Math.max(...raw);
  return raw.map(v => { const c = v / top; return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * Math.pow(c, 1 / 2.4) - 0.055)); });
}

function visibleShare(T) {
  let s = 0;
  for (let l = 380.5; l < 750; l++) s += planck(l * 1e-9, T) * 1e-9;
  return Math.PI * s / (SIGMA * Math.pow(T, 4));
}

function main() {
  setSize(900, 560);
  let secret = 0, noise = [], solved = false, heldFor = 0;
  const heat = slider("Temperature, 10ˣ K, x =", 0.4, 4.7, 0.005, Math.log10(SUN));
  const radius = slider("Radius of the star", 0.1, 10, 0.1, 1, "× Sun");
  const wide = checkbox("Show every wavelength", false);
  const sun = checkbox("Compare with the Sun", true);
  const T = () => Math.pow(10, heat.value);
  const set = (t, w) => { heat.set(Math.log10(t)); wide.set(w); };
  button("The Sun", () => { set(SUN, false); radius.set(1); });
  button("Red dwarf", () => { set(3000, false); radius.set(0.2); });
  button("Blue star", () => { set(20000, false); radius.set(5); });
  button("You", () => set(306, true));
  button("Big Bang afterglow", () => set(2.725, true));
  button("Mystery star", () => {
    secret = 3500 + Math.random() * 7500; solved = false; noise = []; wide.set(false); set(SUN, false);
    for (let i = 0; i < 38; i++) noise.push([0.15 + i * 0.075, 1 + 0.05 * (Math.random() + Math.random() - 1)]);
  });
  const PX = 330, PW = 540, PY = 60, PH = 330;
  const lx = m => PX + (Math.log10(m) + 8) / 6.3 * PW;
  const nx = um => PX + um / 3 * PW;
  const reach = () => { const w = wienPeak(T()); return wide.value ? lx(w) : nx(w * 1e6); };
  handle(() => { const x = reach(); return x > PX && x < PX + PW ? [x, PY + 14] : null; }, x => {
    const m = wide.value ? Math.pow(10, (x - PX) / PW * 6.3 - 8) : (x - PX) / PW * 3e-6;
    heat.set(Math.log10(2.897771955e-3 / Math.max(5.8e-8, m)));
  }, 30);
  const glow = () => radius.value ** 2 * Math.pow(T() / SUN, 4);
  challenge("Match the temperature of the mystery star (within 3%)", () => solved);
  challenge("Make a star cooler than 4000 K that shines as brightly as the Sun (±5%)", () => T() < 4000 && Math.abs(glow() - 1) < 0.05);
  challenge("Put the peak in the microwaves, like the afterglow of the Big Bang", () => wienPeak(T()) > 9e-4 && wienPeak(T()) < 1.3e-3);

  start(dt => {
    const t = T(), rgb = starColour(Math.max(900, t)), seen = Math.min(1, Math.max(0, (t - 700) / 500)), css = a => "rgba(" + rgb.join(",") + "," + a + ")";
    if (secret && Math.abs(t / secret - 1) < 0.03) heldFor += dt; else heldFor = 0;
    if (heldFor > 1) solved = true;
    clear();
    const cx = 155, cy = 225, r = Math.min(135, 26 + 38 * Math.pow(radius.value, 0.45));
    if (seen > 0) {
      const g = ctx.createRadialGradient(cx, cy, r * 0.8, cx, cy, r * 1.9);
      g.addColorStop(0, css(0.55 * seen)); g.addColorStop(1, css(0)); dot(cx, cy, r * 1.9, g);
    }
    dot(cx, cy, r, "#15171f"); if (seen > 0) dot(cx, cy, r, css(seen));
    ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(cx, cy, r, 0, 2 * Math.PI); ctx.stroke();
    if (!seen) { label("too cool to glow", cx, cy, GREY, "center", 13); label("in visible light", cx, cy + 17, GREY, "center", 13); }
    label(t < 100 ? t.toFixed(2) + " K" : t.toFixed(0) + " K", cx, 40, WHITE, "center", 24);
    label("Drag the peak of the curve", PX, 26, WHITE);
    ctx.save(); ctx.beginPath(); ctx.rect(PX, PY, PW, PH); ctx.clip();
    if (wide.value) for (let l = 380; l < 750; l += 5) { ctx.fillStyle = wavelengthColour(l); ctx.globalAlpha = 0.5; ctx.fillRect(lx(l * 1e-9), PY, lx((l + 5) * 1e-9) - lx(l * 1e-9) + 0.5, PH); }
    else for (let l = 380; l < 750; l += 5) { ctx.fillStyle = wavelengthColour(l); ctx.globalAlpha = 0.35; ctx.fillRect(nx(l / 1000), PY, PW * 0.005 / 3 + 0.6, PH); }
    ctx.globalAlpha = 1; ctx.restore();
    const top = planck(wienPeak(t), t);
    if (wide.value) {
      const shape = k => [...Array(261)].map((_, i) => [i / 260, planck(Math.pow(10, -8 + 6.3 * i / 260), k) / planck(wienPeak(k), k)]);
      const g = plot(PX, PY, PW, PH, "", [0, 1], [0, 1.15]);
      ctx.fillStyle = "#05060b"; ctx.fillRect(PX - 4, PY + PH + 3, PW + 8, 20);
      if (sun.value) g.draw(shape(SUN), GREY, 1.5, [5, 5]);
      g.draw(shape(t), GOLD, 3);
      [["X-ray, UV", 6e-8], ["infrared", 8e-6], ["microwave", 4e-3]].forEach(q => label(q[0], lx(q[1]), PY + PH - 10, GREY, "center", 12));
      [["10 nm", 1e-8], ["1 µm", 1e-6], ["0.1 mm", 1e-4], ["1 cm", 1e-2]].forEach(q => label(q[0], Math.max(PX + 16, lx(q[1])), PY + PH + 18, GREY, "center", 12));
      label("curves scaled to the same height", PX + PW, PY - 9, GREY, "right", 12);
    } else {
      const mystery = secret && noise.length, sunTop = planck(wienPeak(SUN), SUN);
      const g = plot(PX, PY, PW, PH, "", [0, 3], [0, 1.15], "µm"), curveOf = (k, s) => [...Array(301)].map((_, i) => [i / 100 + 0.001, planck((i / 100 + 0.001) * 1e-6, k) / s]);
      if (sun.value && !mystery) g.draw(curveOf(SUN, Math.max(top, sunTop)), GREY, 1.5, [5, 5]);
      g.draw(curveOf(t, sun.value && !mystery ? Math.max(top, sunTop) : top), GOLD, 3);
      if (mystery) noise.forEach(q => { const m = q[0] * 1e-6; dot(g.X(q[0]), g.Y(planck(m, secret) / planck(wienPeak(secret), secret) * q[1]), 4, solved ? GREEN : BLUE); });
      label(mystery ? "blue dots: the mystery star" : "light from each square metre", PX + PW, PY - 9, mystery ? BLUE : GREY, "right", 12);
      if (solved) label("Matched: " + secret.toFixed(0) + " K", PX + PW - 14, PY + 60, GREEN, "right", 18);
    }
    const x = reach();
    if (x > PX && x < PX + PW) { line(x, PY, x, PY + PH, "rgba(255,255,255,0.35)", 1, [4, 4]); grip(x, PY + 14, GREEN); }
    else label("peak is off the graph " + (x > PX ? "→" : "←"), x > PX ? PX + PW - 12 : PX + 12, PY + 26, GREEN, x > PX ? "right" : "left", 13);
    label("Your star next to the Sun", 40, 450, WHITE, "left", 13);
    const by = 480, L = glow();
    dot(56, by, 9, "rgb(" + starColour(SUN).join(",") + ")"); label("Sun  1", 76, by + 5, GREY, "left", 13);
    dot(56, by + 34, 9, seen ? css(seen) : "#333a50"); label("Yours  " + (L >= 1e4 || L < 0.01 ? L.toExponential(1) : L.toPrecision(3)), 76, by + 39, WHITE, "left", 13);
    const LX = v => 330 + Math.min(1, Math.max(0, (Math.log10(v) + 4) / 10)) * 540;
    label("Total light given out, Sun = 1", 330, 450, WHITE, "left", 13);
    line(330, by + 16, 870, by + 16, "#38405c", 8);
    [[1e-4, "1/10 000"], [1e-2, "1/100"], [1, "1"], [100, "100"], [1e4, "10 000"], [1e6, "1 million"]].forEach(q => { line(LX(q[0]), by + 6, LX(q[0]), by + 26, GREY, 1); label(q[1], LX(q[0]), by + 44, GREY, "center", 11); });
    dot(LX(L), by + 16, 8, GOLD);
    const w = wienPeak(t);
    readout("Peak wavelength", w < 1e-6 ? (w * 1e9).toFixed(0) + " nm" : w < 1e-4 ? (w * 1e6).toFixed(1) + " µm" : (w * 1e3).toFixed(2) + " mm");
    readout("Power per m²", (SIGMA * t ** 4).toExponential(2) + " W");
    readout("Visible light", (100 * visibleShare(t)).toFixed(t > 1500 ? 0 : 2) + "%");
    readout("Brightness, Sun = 1", L >= 1e4 || L < 0.01 ? L.toExponential(1) : L.toPrecision(3));
  });
}

if (typeof document !== "undefined") main();
