const G = 4.30091e-6, A0 = 3703;
const DATA = [[2, 79, 7], [3, 97.8, 5], [4, 118, 5.6], [5.5, 139.4, 4.3], [6, 144.2, 4.3], [7, 143.3, 4.5], [8, 150.3, 4.3], [9, 149.9, 4.3], [10.1, 152.1, 4.3], [11, 151.1, 4.5], [12.1, 156.2, 4.3], [14.1, 161, 4.3], [16.1, 155.3, 4.3], [18.1, 148.7, 4.3], [20.1, 149.1, 4.3], [22.1, 148.4, 4.3], [24.1, 146.2, 4.3], [26.1, 145.5, 4.3], [28.1, 147.3, 4.3], [30.2, 146.5, 4.3], [32.2, 148.4, 4.3], [34.2, 149.3, 5], [36.2, 149.9, 4.3], [38.2, 149.3, 4.3], [40.2, 150, 4.6], [42.1, 147.6, 7], [44.2, 149.8, 4.3], [46.2, 151.5, 4.3], [48.2, 151.9, 7.7]];

function besselProducts(x) {
  const n = 60, h = 1 / n; let I0 = 0, I1 = 0, K0 = 0, K1 = 0;
  for (let i = 0; i < n; i++) { const t = Math.PI * (i + 0.5) * h, e = Math.exp(x * (Math.cos(t) - 1)); I0 += e * h; I1 += e * Math.cos(t) * h; }
  const top = Math.acosh(1 + 30 / x), d = top / 200;
  for (let i = 0; i < 200; i++) { const t = (i + 0.5) * d, e = Math.exp(-x * (Math.cosh(t) - 1)); K0 += e * d; K1 += e * Math.cosh(t) * d; }
  return I0 * K0 - I1 * K1;
}

function discV2(mass, scale, r) { const y = r / (2 * scale); return 2 * G * mass / scale * y * y * besselProducts(y); }
function haloShape(x) { return Math.log(1 + x) - x / (1 + x); }
function haloV2(mass, core, r) { return G * mass * haloShape(r / core) / haloShape(50 / core) / r; }

function speeds(p, r, unit) {
  const s = (p.stars * (unit ? unit.stars : discV2(1e10, 3.7, r))), g = p.gas * (unit ? unit.gas : discV2(1e10, 11, r)), n = s + g;
  const h = p.mond ? 0 : p.halo * haloV2(1e11, p.core, r);
  if (p.mond) { const a = n / r; return { stars: s, gas: g, halo: 0, total: a * (0.5 + Math.sqrt(0.25 + A0 / a)) * r }; }
  return { stars: s, gas: g, halo: h, total: n + h };
}

function main() {
  setSize(900, 560);
  let run, chi = 0, stale = true, t = 0;
  const change = () => { stale = true; };
  const law = select("Explanation", ["Dark matter halo", "Changed gravity (MOND)"], v => { halo.show(v[0] === "D"); core.show(v[0] === "D"); change(); });
  const stars = slider("Mass of the stars", 0, 8, 0.05, 2.5, "×10¹⁰ Suns", change);
  const gas = slider("Mass of the gas", 0, 4, 0.05, 1.4, "×10¹⁰ Suns", change);
  const halo = slider("Dark matter within 50 kpc", 0, 5, 0.02, 0, "×10¹¹ Suns", change);
  const core = slider("Size of the halo's core", 2, 60, 0.5, 20, "kpc", change);
  const parts = checkbox("Show each part", true);
  addPlayButton();
  button("Only what we can see", () => { law.set("Dark matter halo"); halo.show(true); core.show(true); halo.set(0); change(); });
  const R = [...Array(100)].map((_, i) => 0.5 * (i + 1)), units = r => ({ stars: discV2(1e10, 3.7, r), gas: discV2(1e10, 11, r) }), UR = R.map(units), UD = DATA.map(d => units(d[0]));
  const params = () => ({ stars: stars.value, gas: gas.value, halo: halo.value, core: core.value, mond: law.value[0] === "C" });
  function update() { const p = params(); run = R.map((r, i) => ({ r, ...speeds(p, r, UR[i]) })); chi = DATA.reduce((s, d, i) => s + ((Math.sqrt(speeds(p, d[0], UD[i]).total) - d[1]) / d[2]) ** 2, 0) / DATA.length; stale = false; }
  update();
  const dots = [...Array(620)].map((_, i) => { const r = Math.min(49, i < 470 ? -3.7 * Math.log(1 - Math.random() * 0.985) * 1.35 + 0.5 : 14 + 35 * Math.random()); return { r, a: Math.random() * 6.283 + (i < 470 ? -0.18 * r + (i % 2) * Math.PI + 0.9 * (Math.random() - 0.5) : 0), gas: i >= 470 }; });
  const at = r => { const i = Math.max(0, Math.min(98, r / 0.5 - 1)), k = Math.floor(i); return Math.sqrt(run[k].total + (i - k) * (run[k + 1].total - run[k].total)); };
  const CX = 215, CY = 290, SC = 4, PX = 480, PW = 390, PY = 70, PH = 320, vy = v => PY + PH - v / 220 * PH;
  handle(() => [PX + PW - 8, vy(Math.min(215, Math.sqrt(run[99].total)))], (x, y) => {
    const want = Math.max(20, Math.min(215, (PY + PH - y) / PH * 220)) ** 2, q = run[99];
    if (params().mond) stars.set(stars.value * Math.max(0.5, Math.min(2, want * want / (q.total * q.total)))); else halo.set(Math.max(0, (want - q.stars - q.gas) / haloV2(1e11, core.value, 50)));
    change();
  }, 28);
  challenge("Fit the galaxy with dark matter (average miss below 1.2 error bars)", () => !params().mond && halo.value > 0 && chi < 1.44);
  challenge("Try to fit it with changed gravity instead (average miss below 2 error bars)", () => params().mond && chi < 4);
  challenge("Match the edge of the galaxy (150 ± 5 km/s) with dark matter outweighing everything else 4 to 1", () => { const q = run[95]; return !params().mond && Math.abs(Math.sqrt(q.total) - 150) < 5 && q.halo > 4 * (q.stars + q.gas); });

  start(dt => {
    if (stale) update();
    t += dt; clear();
    ctx.save(); ctx.beginPath(); ctx.rect(16, 44, 420, 460); ctx.clip();
    if (!params().mond && halo.value > 0) { const g = ctx.createRadialGradient(CX, CY, 5, CX, CY, 225), a = Math.min(0.5, halo.value * 0.16); g.addColorStop(0, "rgba(183,156,255," + a + ")"); g.addColorStop(Math.min(0.9, core.value / 60 + 0.1), "rgba(150,120,240," + a * 0.45 + ")"); g.addColorStop(1, "rgba(120,90,220,0)"); dot(CX, CY, 225, g); }
    const g = ctx.createRadialGradient(CX, CY, 0, CX, CY, 34); g.addColorStop(0, "rgba(255,235,190," + Math.min(1, 0.3 + stars.value / 5) + ")"); g.addColorStop(1, "rgba(255,200,120,0)"); dot(CX, CY, 34, g);
    dots.forEach(d => { d.a += dt * at(d.r) / d.r * 0.045; const x = CX + d.r * SC * Math.cos(d.a), y = CY + d.r * SC * Math.sin(d.a); dot(x, y, d.gas ? 1.6 : 1.9, d.gas ? "#5d8fd6" : d.r < 5 ? "#ffe2b0" : "#cfe0ff"); });
    ctx.restore();
    label("Drag the right-hand end of the curve", PX, 28, WHITE); label("Galaxy NGC 3198", 16, 28, WHITE, "left", 14);
    line(24, 516, 24 + 20 * SC, 516, WHITE, 3); label("20 kpc (65 000 light years)", 114, 520, GREY, "left", 12);
    const p = plot(PX, PY, PW, PH, "Speed of the stars and gas", [0, 50], [0, 220], "kpc from the centre", "km/s");
    if (parts.value) { p.draw(run.map(q => [q.r, Math.sqrt(q.stars)]), "#ffb27a", 2, [6, 4]); p.draw(run.map(q => [q.r, Math.sqrt(q.gas)]), BLUE, 2, [6, 4]); if (!params().mond) p.draw(run.map(q => [q.r, Math.sqrt(q.halo)]), VIOLET, 2, [6, 4]); }
    DATA.forEach(d => { const x = p.X(d[0]); line(x, p.Y(d[1] - d[2]), x, p.Y(d[1] + d[2]), "#9aa5c4", 1.5); dot(x, p.Y(d[1]), 3, WHITE); });
    p.draw(run.map(q => [q.r, Math.sqrt(q.total)]), GOLD, 3.5); grip(PX + PW - 8, vy(Math.min(215, Math.sqrt(run[99].total))), GREEN);
    [["total", GOLD], ["stars", "#ffb27a"], ["gas", BLUE], ["dark matter", VIOLET]].forEach((q, i) => { if (i === 3 && params().mond) return; label(q[0], PX + 12 + [0, 52, 102, 142][i], PY + 20, q[1], "left", 13); });
    const e = run[95], seen = e.stars + e.gas;
    label(chi < 1.44 ? "A good fit." : Math.sqrt(run[95].total) < 130 ? "Too slow at the edge: something is missing." : "Not a good fit yet.", PX, 446, chi < 1.44 ? GREEN : GOLD, "left", 17);
    label("Points: measured speeds from Karukes, Salucci and Gentile (2015).", PX, 480, GREY, "left", 12); label("1 kpc is 3260 light years.", PX, 498, GREY, "left", 12);
    readout("Average miss", Math.sqrt(chi).toFixed(1) + " error bars");
    readout("Speed at the edge", Math.sqrt(e.total).toFixed(0) + " km/s");
    readout("From stars and gas alone", Math.sqrt(seen).toFixed(0) + " km/s");
    readout("Dark matter share of the pull", params().mond ? "none" : (100 * e.halo / Math.max(1, e.total)).toFixed(0) + "%");
  });
}

if (typeof document !== "undefined") main();
