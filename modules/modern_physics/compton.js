const MC2 = 510.99895, COMPTON = 2.42631, HC = 1239.84198;

const afterHit = (E, angle) => E / (1 + E / MC2 * (1 - Math.cos(angle)));
function kleinNishina(E, angle) { const r = afterHit(E, angle) / E; return r * r * (r + 1 / r - Math.sin(angle) ** 2) / 2; }
function electronAngle(E, angle) { return Math.atan2(1, (1 + E / MC2) * Math.tan(angle / 2)); }
function pickAngle(E, random) { for (;;) { const c = 1 - 2 * random(), a = Math.acos(c); if (random() < kleinNishina(E, a)) return a; } }

function main() {
  setSize(900, 560);
  let waves = [], counts = new Float64Array(120), total = 0, wait = 0, t = 0, seen = [], proved = false; const HX = 290, HY = 280, R = 205;
  const energy = slider("Energy of the X-rays", 10, 1500, 1, 60, "keV", fresh), angle = slider("Angle of the detector", 0, 180, 1, 60, "°", fresh), rate = slider("Photons per second", 5, 200, 5, 60, ""), tight = checkbox("Some electrons are held tightly", true, fresh), old = checkbox("Show what waves alone would do", false);
  addPlayButton(); button("Clear the counts", fresh); button("Hospital X-ray, 60 keV", () => { energy.set(60); fresh(); }); button("Caesium-137 gamma, 662 keV", () => { energy.set(662); fresh(); });
  function fresh() { counts.fill(0); total = 0; } const lam = () => HC / energy.value, th = () => angle.value * Math.PI / 180, shift = () => COMPTON * (1 - Math.cos(th())), low = () => lam() - 1.5, bin = 0.07;
  handle(() => [HX + R * Math.cos(th()), HY - R * Math.sin(th())], (x, y) => { angle.set(Math.round(Math.atan2(Math.max(0, HY - y), x - HX) * 180 / Math.PI)); fresh(); }, 30);
  const mean = () => { let s = 0, n = 0; for (let i = 0; i < 120; i++) { const d = low() + (i + 0.5) * bin - lam(); if (Math.abs(d - shift()) < 0.6) { s += d * counts[i]; n += counts[i]; } } return n ? s / n : 0; };
  challenge("Find the angle where the wavelength grows by 2.43 pm (300 or more photons counted)", () => total >= 300 && Math.abs(shift() - 2.426) < 0.09);
  challenge("Make the electron take more than half of the photon's energy", () => energy.value - afterHit(energy.value, th()) > 0.5 * energy.value);
  challenge("Show that the change does not depend on energy: count 300 photons at the same angle (30° or more) with two very different energies", () => proved);
  function add(d) { const i = Math.floor((d + 1.5) / bin); if (i >= 0 && i < 120) counts[i]++; total++; }

  start(dt => {
    const E = energy.value, a = th(), E2 = afterHit(E, a), Ke = E - E2, phi = electronAngle(E, a), loose = tight.value ? 1 - 0.35 * Math.exp(-E / 200) : 1; t += dt; wait += dt * rate.value; const noise = () => 0.16 * (Math.random() + Math.random() + Math.random() - 1.5);
    while (wait > 1) { wait--; if (Math.random() < 0.25 + 0.75 * kleinNishina(E, a)) add((Math.random() < loose ? shift() : 0) + noise()); if (waves.length < 14 && Math.random() < 0.13) { const mine = Math.random() < 0.35 ? a : pickAngle(E, Math.random) * (Math.random() < 0.5 ? -1 : 1); waves.push({ x: -270, b: mine, e: electronAngle(E, Math.abs(mine)) * -Math.sign(mine || 1) }); } }
    if (total >= 300 && angle.value >= 30) { if (!seen.some(q => q[0] === E && q[1] === angle.value)) seen.push([E, angle.value]); if (seen.some(q => q[1] === angle.value && (q[0] > 2 * E || q[0] < E / 2))) proved = true; }
    clear(); label("Drag the detector round the target", 16, 26, WHITE); ctx.strokeStyle = "#1d2436"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(HX, HY, R, 0, 2 * Math.PI); ctx.stroke();
    const lobe = []; for (let i = 0; i <= 120; i++) { const q = i / 120 * 2 * Math.PI, r = 120 * kleinNishina(E, Math.min(q, 2 * Math.PI - q)); lobe.push([HX + r * Math.cos(q), HY - r * Math.sin(q)]); } ctx.fillStyle = "rgba(76,201,240,0.10)"; ctx.beginPath(); lobe.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); ctx.fill(); curve(lobe, "#2a5a73", 1.3); label("shaded: where photons are most likely to go", 16, 540, GREY, "left", 12);
    ctx.fillStyle = "#3a4259"; ctx.fillRect(10, HY - 22, 36, 44); label("X-rays", 28, HY + 40, GREY, "center", 12); line(46, HY, HX, HY, "#1d2436", 2); dot(HX, HY, 15, "#2b3247"); label("target", HX, HY + 34, GREY, "center", 12);
    const wave = (x, y, q, l, colour) => { const p = []; for (let i = -24; i <= 24; i += 1.5) { const s = 7 * Math.exp(-((i / 13) ** 2)) * Math.sin(2 * Math.PI * i / l); p.push([x + i * Math.cos(q) + s * Math.sin(q), y - i * Math.sin(q) + s * Math.cos(q)]); } curve(p, colour, 2); }, look = l => Math.max(4, Math.min(22, 4.5 * Math.sqrt(l)));
    waves.forEach(w => { w.x += 230 * dt; if (w.x < 0) wave(HX + w.x, HY, 0, look(lam()), BLUE); else { const E3 = afterHit(E, Math.abs(w.b)); wave(HX + w.x * Math.cos(w.b), HY - w.x * Math.sin(w.b), w.b, look(HC / E3), GOLD); const k = Math.sqrt(1 - 1 / (1 + (E - E3) / MC2) ** 2); dot(HX + w.x * k * Math.cos(w.e), HY - w.x * k * Math.sin(w.e), 5, RED); } }); waves = waves.filter(w => w.x < R + 10);
    const dx = HX + R * Math.cos(a), dy = HY - R * Math.sin(a); ctx.save(); ctx.translate(dx, dy); ctx.rotate(-a); ctx.fillStyle = "#56607c"; ctx.fillRect(2, -20, 34, 40); ctx.restore(); grip(dx, dy, GREEN); if (a > 0.05) { const l = 40 + 70 * Math.min(1, Ke / E); line(HX, HY, HX + l * Math.cos(phi), HY + l * Math.sin(phi), "rgba(255,107,107,0.5)", 2, [5, 5]); }
    label("blue: photon in   gold: photon out   red: electron", 16, 520, GREY, "left", 12);
    const g = plot(560, 70, 315, 210, "What the detector counts", [low(), low() + 120 * bin], [0, 1], "pm"), hi = Math.max(8, ...counts); for (let i = 0; i < 120; i++) { const x = g.X(low() + i * bin); ctx.fillStyle = GOLD; ctx.fillRect(x, 280 - 200 * counts[i] / hi, 315 / 120 + 0.3, 200 * counts[i] / hi); }
    line(g.X(lam()), 70, g.X(lam()), 280, BLUE, 1.5, [4, 4]); label("before", g.X(lam()) + 4, 84, BLUE, "left", 11); if (shift() > 0.7) { line(g.X(lam() + shift()), 70, g.X(lam() + shift()), 280, WHITE, 1.5, [4, 4]); label("Compton's formula", Math.min(870, g.X(lam() + shift()) + 5), 100, WHITE, g.X(lam() + shift()) > 750 ? "right" : "left", 11); }
    if (old.value) label("Waves alone would only give the blue line.", 560, 318, VIOLET, "left", 13);
    label("How the photon's energy is shared", 560, 356, WHITE, "left", 13); ctx.fillStyle = GOLD; ctx.fillRect(560, 368, 315 * E2 / E, 26); ctx.fillStyle = RED; ctx.fillRect(560 + 315 * E2 / E, 368, 315 * Ke / E, 26); label("photon " + E2.toFixed(1) + " keV", 560, 414, GOLD, "left", 13); label("electron " + Ke.toFixed(1) + " keV", 875, 414, RED, "right", 13);
    ["The photon bounces off an electron like a ball,", "so light must come in packets with momentum."].concat(tight.value ? ["The unmoved peak comes from electrons bound so", "tightly that the whole atom takes the hit."] : []).forEach((q, i) => label(q, 560, 452 + 20 * i, GREY, "left", 13));
    readout("Wavelength before", lam().toFixed(2) + " pm"); readout("Change expected", shift().toFixed(2) + " pm"); readout("Change measured", total > 40 && shift() > 0.7 ? mean().toFixed(2) + " pm" : "—"); readout("Photons counted", String(total)); readout("Electron flies off at", a > 0.01 && a < 3.13 ? (phi * 180 / Math.PI).toFixed(0) + "°" : "—");
  });
}

if (typeof document !== "undefined") main();
