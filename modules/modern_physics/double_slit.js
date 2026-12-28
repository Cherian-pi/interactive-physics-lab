function slitPattern(x, p) {
  const s = x / Math.hypot(x, p.L), b = Math.PI * p.a * s / p.lambda, env = Math.abs(b) < 1e-9 ? 1 : (Math.sin(b) / b) ** 2;
  if (p.mode === "one") return env;
  return env * (p.mode === "which" ? 0.5 : Math.cos(Math.PI * p.d * s / p.lambda) ** 2);
}

function main() {
  setSize(900, 540);
  let hits = [], bins, cdf, stale = true, count = 0;
  const mode = select("Experiment", ["Two slits", "One slit", "Two slits, path watched"], clearHits);
  const lambda = slider("Wavelength λ", 380, 750, 1, 550, "nm", clearHits);
  const d = slider("Slit separation d", 20, 300, 1, 100, "µm", clearHits);
  const a = slider("Slit width a", 5, 80, 1, 25, "µm", clearHits);
  const L = slider("Screen distance L", 0.5, 4, 0.05, 2, "m", clearHits);
  const rate = slider("Photons per second", 1, 3000, 1, 400, "");
  const theory = checkbox("Show the wave prediction", true);
  const HALF = 40, B = 160;
  function clearHits() { hits = []; count = 0; bins = new Float32Array(B); stale = true; }
  clearHits();
  addPlayButton();
  button("Clear screen", clearHits);
  button("Fire one photon", () => fire(1));

  const p = () => ({ lambda: lambda.value * 1e-9, d: d.value * 1e-6, a: a.value * 1e-6, L: L.value, mode: mode.value === "One slit" ? "one" : mode.value === "Two slits" ? "two" : "which" });
  function build() {
    cdf = [0];
    for (let n = 0; n < 1600; n++) cdf.push(cdf[n] + slitPattern((-HALF + (n + 0.5) * HALF / 800) * 1e-3, p()));
    stale = false;
  }
  function fire(n) {
    if (stale) build();
    for (let k = 0; k < n; k++) {
      const r = Math.random() * cdf[1600];
      let lo = 0, hi = 1600;
      while (hi - lo > 1) { const m = (lo + hi) >> 1; if (cdf[m] > r) hi = m; else lo = m; }
      const x = -HALF + (lo + Math.random()) * HALF / 800;
      hits.push([x, Math.random()]); bins[Math.min(B - 1, Math.floor((x + HALF) / (2 * HALF) * B))]++; count++;
    }
    if (hits.length > 6000) hits.splice(0, hits.length - 6000);
  }

  const CY = 270, gap = () => 14 + d.value * 0.32, SX = () => 230 + 85 * L.value, PY = x => CY + x * 5.6;
  handle(() => mode.value === "One slit" ? null : [170, CY - gap()], (x, y) => { d.set(Math.round((CY - y - 14) / 0.32)); clearHits(); }, 24);
  handle(() => [SX(), 500], x => { L.set(Math.round((x - 230) / 85 * 20) / 20); clearHits(); }, 26);
  const fringe = () => lambda.value * L.value / d.value;
  challenge("Set the bright fringes 15 mm apart (within 3%)", () => mode.value === "Two slits" && Math.abs(fringe() / 15 - 1) < 0.03);
  challenge("Make the third bright fringe vanish (d = 3a)", () => mode.value === "Two slits" && Math.abs(d.value / a.value - 3) < 0.05);
  challenge("Destroy the interference with both slits open, using 2,000 photons", () => mode.value === "Two slits, path watched" && count >= 2000);

  let carry = 0;
  start(dt => {
    if (dt) { carry += dt * rate.value; const n = Math.floor(carry); carry -= n; fire(n); }
    if (stale) build();
    clear();
    const colour = wavelengthColour(lambda.value), q = p(), sx = SX();
    for (let x = 30; x < 162; x += 11) line(x, 170, x, 370, colour, 1);
    const one = q.mode === "one", slits = one ? [0] : [-gap(), gap()], w = 3 + a.value * 0.16;
    ctx.save(); ctx.beginPath(); ctx.rect(176, 40, sx - 176, 460); ctx.clip();
    slits.forEach(s => { for (let r = 11; r < 700; r += 11) { ctx.globalAlpha = Math.max(0.05, 0.6 - r / 700); ctx.strokeStyle = colour; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(170, CY + s, r, -Math.PI / 2, Math.PI / 2); ctx.stroke(); } });
    ctx.restore(); ctx.globalAlpha = 1;
    ctx.fillStyle = "#6d758c";
    const edges = [40, ...slits.flatMap(s => [CY + s - w, CY + s + w]), 500];
    for (let n = 0; n < edges.length; n += 2) ctx.fillRect(166, edges[n], 9, edges[n + 1] - edges[n]);
    if (!one) grip(170, CY - gap(), GOLD);
    if (q.mode === "which") { label("detector", 185, CY - gap() + 4, RED, "left", 12); label("detector", 185, CY + gap() + 4, RED, "left", 12); }
    line(sx, 40, sx, 500, WHITE, 4); grip(sx, 500, WHITE);

    ctx.fillStyle = "#0b0e18"; ctx.fillRect(620, 45, 90, 450);
    ctx.fillStyle = colour;
    for (const h of hits) ctx.fillRect(622 + 86 * h[1], PY(h[0]) - 0.8, 1.7, 1.7);
    label("screen", 665, 35, WHITE, "center", 13);
    const big = Math.max(4, ...bins), bh = 2 * HALF * 5.6 / B;
    ctx.globalAlpha = 0.55;
    for (let n = 0; n < B; n++) ctx.fillRect(725, PY(-HALF) + n * bh, 150 * bins[n] / big, bh - 0.5);
    ctx.globalAlpha = 1;
    if (theory.value && count) {
      const pts = [], expected = count / cdf[1600] * 1600 / B;
      for (let x = -HALF; x <= HALF; x += 0.1) pts.push([725 + Math.min(165, 150 * expected * slitPattern(x * 1e-3, q) / big), PY(x)]);
      curve(pts, WHITE, 1.5);
    }
    label("photon count", 800, 35, WHITE, "center", 13);
    line(606, PY(0), 606, PY(10), GREY, 2); label("10 mm", 600, PY(5) + 4, GREY, "right", 12);
    label("Drag the top slit or the screen. Not to scale.", 20, 26, GREY);
    readout("Fringe spacing λL/d", one ? "one slit only" : fringe().toFixed(2) + " mm");
    readout("Central peak half-width λL/a", (lambda.value * L.value / a.value).toFixed(1) + " mm");
    readout("d / a", one ? "one slit only" : (d.value / a.value).toFixed(2));
    readout("Photons detected", String(count));
  });
}

if (typeof document !== "undefined") main();
