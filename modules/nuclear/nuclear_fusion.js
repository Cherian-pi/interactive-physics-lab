const KEV = 1.602e-16;

function reactivity(T, fuel) {
  const fit = (BG, mc2, c) => {
    const bottom = 1 + T * (c[2] + T * (c[4] + T * c[6])), theta = T / (1 - T * (c[1] + T * (c[3] + T * c[5])) / bottom);
    const xi = Math.cbrt(BG * BG / (4 * theta));
    return c[0] * theta * Math.sqrt(xi / (mc2 * T ** 3)) * Math.exp(-3 * xi) * 1e-6;
  };
  if (T < 0.2) return 0;
  if (fuel === "DT") return fit(34.3827, 1124656, [1.17302e-9, 1.51361e-2, 7.51886e-2, 4.60643e-3, 1.35e-2, -1.0675e-4, 1.366e-5]);
  return fit(31.397, 937814, [5.65718e-12, 3.41267e-3, 1.99167e-3, 0, 1.0506e-5, 0, 0]) + fit(31.397, 937814, [5.4336e-12, 5.85778e-3, 7.68222e-3, 0, -2.964e-6, 0, 0]);
}

function plasmaPower(n, T, tau) {
  const burn = n * n / 4 * reactivity(T, "DT") * 17600 * KEV;
  return { fusion: burn, alpha: burn * 3.5 / 17.6, glow: 5.35e-37 * n * n * Math.sqrt(T), leak: 3 * n * T * KEV / tau };
}

function ignitionTau(n, T) {
  const p = plasmaPower(n, T, 1), spare = p.alpha - p.glow;
  return spare > 0 ? p.leak / spare : Infinity;
}

function main() {
  setSize(900, 560);
  let T = 1, t = 0, trace = [], alone = 0, flashes = [], owed = 0, q = 0;
  const ions = Array.from({ length: 90 }, (_, k) => ({ x: Math.random(), y: Math.random(), a: 2 * Math.PI * Math.random(), s: 0.5 + Math.random(), d: k % 2 }));
  const heat = slider("Heating power", 0, 3, 0.05, 0.1, "MW/m³");
  const density = slider("Density", 0.2, 5, 0.05, 1, "×10²⁰ /m³");
  const tau = slider("Confinement time", 0.1, 10, 0.1, 1, "s");
  const rate = slider("Playback", 0.5, 5, 0.5, 2, "s per s");
  addPlayButton();
  button("Cold start", () => { T = 1; t = 0; trace = []; alone = 0; });
  button("Heater off", () => heat.set(0));
  const n = () => density.value * 1e20, now = () => plasmaPower(n(), T, tau.value);

  const G = { x: 480, y: 50, w: 385, h: 235 }, lx = v => G.x + (Math.log10(v) + 0) / 2 * G.w, ly = v => G.y + G.h - (Math.log10(v) + 1) / 3 * G.h;
  handle(() => [lx(Math.max(1, Math.min(100, T))), ly(Math.max(0.1, Math.min(100, density.value * tau.value)))], (x, y) => tau.set(10 ** ((G.y + G.h - y) / G.h * 3 - 1) / density.value), 28);
  challenge("Heat the plasma to ten times the temperature of the Sun's core", () => T > 13);
  challenge("Break even: get more fusion power out than heating put in", () => heat.value > 0 && q > 1 && T > 3);
  challenge("Ignition: turn the heater off and keep it burning for 10 s", () => alone > 10);

  start(dt => {
    if (dt) {
      const steps = 200, h = dt * rate.value / steps;
      for (let k = 0; k < steps; k++) {
        const p = now();
        T += h * (p.alpha + heat.value * 1e6 - p.glow - p.leak) / (3 * n() * KEV);
        T = Math.max(0.1, Math.min(100, T));
      }
      t += dt * rate.value;
      trace.push([t, T]); while (trace[0][0] < t - 60) trace.shift();
      alone = heat.value === 0 && T > 5 ? alone + dt * rate.value : 0;
    }
    const p = now(); q = heat.value ? p.fusion / (heat.value * 1e6) : 0;
    clear();
    const glow = Math.min(1, Math.log10(1 + T) / 1.8), shine = ctx.createRadialGradient(225, 190, 20, 225, 190, 200);
    shine.addColorStop(0, "hsla(" + (15 + 270 * glow * glow) + ",90%,65%," + (0.15 + 0.5 * glow) + ")"); shine.addColorStop(1, "rgba(0,0,0,0)");
    ctx.fillStyle = shine; ctx.fillRect(15, 0, 420, 385);
    ctx.strokeStyle = VIOLET; ctx.lineWidth = 3;
    const wall = 4 + 5 * Math.log10(tau.value * 10);
    for (let k = 0; k < 3; k++) { ctx.globalAlpha = 0.25 + 0.05 * wall; ctx.beginPath(); ctx.ellipse(225, 190, 185 + 5 * k, 155 + 5 * k, 0, 0, 2 * Math.PI); ctx.stroke(); }
    ctx.globalAlpha = 1;
    ions.slice(0, Math.round(20 + 14 * density.value)).forEach(i => {
      const s = i.s * Math.sqrt(T) * 0.12 * dt;
      i.x += s * Math.cos(i.a); i.y += s * Math.sin(i.a);
      const X = 2 * i.x - 1, Y = 2 * i.y - 1;
      if (X * X + Y * Y > 0.9) { i.a = Math.atan2(-Y, -X) + (Math.random() - 0.5) * 1.6; i.x -= X * 0.02; i.y -= Y * 0.02; if (X * X + Y * Y > 1.1) { i.x = 0.5; i.y = 0.5; } }
      dot(225 + 178 * X, 190 + 148 * Y, 5, i.d ? BLUE : GREEN);
    });
    if (dt) { owed += dt * Math.min(25, 6 * (p.fusion / 1e6) ** 0.6); while (owed > 1) { owed--; const r = 0.75 * Math.sqrt(Math.random()), a = 2 * Math.PI * Math.random(); flashes.push({ x: 225 + 178 * r * Math.cos(a), y: 190 + 148 * r * Math.sin(a), a: 2 * Math.PI * Math.random(), d: 0 }); } }
    flashes = flashes.filter(f => (f.d += 5) < 260);
    flashes.forEach(f => {
      if (f.d < 45) { ctx.globalAlpha = 1 - f.d / 45; dot(f.x, f.y, 6 + f.d / 3, GOLD); dot(f.x - f.d / 3 * Math.cos(f.a), f.y - f.d / 3 * Math.sin(f.a), 6, RED); }
      ctx.globalAlpha = Math.max(0, 1 - f.d / 260); dot(f.x + f.d * Math.cos(f.a), f.y + f.d * Math.sin(f.a), 3.5, WHITE);
    });
    ctx.globalAlpha = 1;
    [["deuterium", BLUE], ["tritium", GREEN], ["helium", RED], ["neutron", WHITE]].forEach(([s, c], k) => label(s, 30 + 98 * k, 382, c, "left", 13));
    label((T * 11.605).toFixed(0) + " million °C", 225, 24, WHITE, "center", 18);

    ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.strokeRect(G.x, G.y, G.w, G.h);
    label("Will it burn? Density × confinement time against temperature", G.x, G.y - 10, WHITE, "left", 13);
    [1, 10, 100].forEach(v => label(v + (v === 100 ? " keV" : ""), lx(v), G.y + G.h + 17, GREY, v === 1 ? "left" : v === 100 ? "right" : "center", 12));
    [0.1, 1, 10, 100].forEach(v => { line(G.x, ly(v), G.x + G.w, ly(v), "#1b2030", 1); label(String(v), G.x - 6, ly(v) + 4, GREY, "right", 12); });
    ctx.save(); ctx.beginPath(); ctx.rect(G.x, G.y, G.w, G.h); ctx.clip();
    const edge = [];
    for (let v = 4.4; v <= 100; v *= 1.03) edge.push([lx(v), ly(Math.min(1e4, density.value * ignitionTau(n(), v)))]);
    ctx.fillStyle = "rgba(255,200,87,0.16)"; ctx.beginPath(); edge.forEach((e, k) => k ? ctx.lineTo(...e) : ctx.moveTo(...e)); ctx.lineTo(G.x + G.w, G.y); ctx.lineTo(G.x, G.y - 900); ctx.fill();
    curve(edge, GOLD, 2.5); ctx.restore();
    label("burns by itself", lx(17), ly(45), GOLD, "center", 14); label("needs heating", lx(3), ly(0.35), GREY, "center", 14);
    line(lx(1.3), G.y, lx(1.3), G.y + G.h, "#56607e", 1, [4, 5]); label("Sun's core", lx(1.3) + 5, G.y + 16, GREY, "left", 12);
    grip(lx(Math.max(1, Math.min(100, T))), ly(Math.max(0.1, Math.min(100, density.value * tau.value))), RED);

    const top = Math.max(20, ...trace.map(v => v[1])) * 1.1;
    plot(480, 355, 385, 90, "Temperature", [Math.max(0, t - 60), Math.max(60, t)], [0, top], "s", "keV").draw(trace, RED, 2.5);
    label("Power per cubic metre", 30, 425, WHITE);
    const all = Math.max(p.alpha + heat.value * 1e6, p.glow + p.leak, 1e5);
    [["in", [[p.alpha, RED, "helium"], [heat.value * 1e6, GOLD, "heater"]]], ["out", [[p.leak, BLUE, "leaks away"], [p.glow, VIOLET, "X-rays"]]]].forEach(([name, parts, ], row) => {
      let x = 65; label(name, 30, 456 + 42 * row, GREY, "left", 13);
      parts.forEach(([v, c]) => { const w = 340 * v / all; ctx.fillStyle = c; ctx.fillRect(x, 442 + 42 * row, w, 20); x += w; });
      label(parts[0][2], 65, 476 + 42 * row, parts[0][1], "left", 11); label(parts[1][2], 150, 476 + 42 * row, parts[1][1], "left", 11);
    });
    label(alone > 0 ? "Burning by itself for " + alone.toFixed(0) + " s" : "Drag the red point up or down to change the confinement time", 480, 500, alone > 0 ? GREEN : GREY, "left", 13);
    readout("Temperature", T.toFixed(1) + " keV");
    readout("Fusion power", (p.fusion / 1e6).toFixed(p.fusion < 1e5 ? 3 : 2) + " MW/m³");
    readout("Power gain Q", heat.value ? q.toFixed(2) : p.fusion > 1e5 ? "no heater needed" : "heater is off");
    readout("n T τ", (density.value * T * tau.value).toFixed(1) + " ×10²⁰");
    readout("Temperature is", T >= 100 ? "at this model's limit" : Math.abs(p.alpha + heat.value * 1e6 - p.glow - p.leak) < 0.02 * all ? "steady" : p.alpha + heat.value * 1e6 > p.glow + p.leak ? "rising" : "falling");
  });
}

if (typeof document !== "undefined") main();
