const Q = 1.602177e-19, KEV = 8.617333e-5, EPS = 11.7 * 8.8541878e-14;
const CRYSTAL = { "Silicon": 1.12, "Gallium arsenide": 1.42, "Red LED crystal": 1.9, "Green LED crystal": 2.3, "Blue LED crystal": 2.7 };

const carriers = (Eg, T) => 2.5e19 * (T / 300) ** 1.5 * Math.exp(-Eg / (2 * KEV * T));
function photonsAbove(Eg) { let s = 0; const Ts = KEV * 5778; for (let i = 0; i < 400; i++) { const E = Eg + (i + 0.5) * 0.02; s += E * E / Math.expm1(E / Ts) * 0.02; } return s; }
const SUNLIGHT = photonsAbove(1.12);

function junction(Eg, T, Na, Nd, sun) {
  const ni = carriers(Eg, T), Vt = KEV * T; return { ni, Vt, Vbi: Math.min(Eg, Vt * Math.log(Na * Nd / (ni * ni))), Js: Q * ni * ni * 1e4 * (1 / Na + 1 / Nd), Jl: 0.04 * sun * photonsAbove(Eg) / SUNLIGHT, width: V => Math.sqrt(Math.max(0, 2 * EPS * (Math.max(0.02, Math.min(Eg, Vt * Math.log(Na * Nd / (ni * ni))) - V)) / Q * (1 / Na + 1 / Nd))) };
}

function currentAt(j, V) {
  const f = J => j.Js * Math.expm1(Math.min(700, (V - J) / j.Vt)) - j.Jl - J; let lo = -j.Jl - j.Js - 1e-6, hi = Math.max(1, V + 1); for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (f(m) > 0) lo = m; else hi = m; } return (lo + hi) / 2;
}

function bestPower(j) { let P = 0, V = 0; for (let v = 0; v < j.Vbi; v += 0.005) { const p = -v * currentAt(j, v); if (p > P) { P = p; V = v; } } return { P, V }; }

function main() {
  setSize(900, 560);
  let j, best, bits, sparks = [], rays = [], blue = 0; const MID = 290, X0 = 30, X1 = 550, Y0 = 66, Y1 = 206;
  const kind = select("Crystal", Object.keys(CRYSTAL), update), volts = slider("Voltage across it", -5, 3.5, 0.01, 0, "V"), sun = slider("Sunlight", 0, 1, 0.05, 0, "× full sun", update), na = slider("Extra holes on the left, 10ˣ per cm³, x =", 14, 18, 0.1, 16.5, "", update), nd = slider("Extra electrons on the right, 10ˣ per cm³, x =", 14, 18, 0.1, 16.5, "", update), temp = slider("Temperature", 200, 400, 5, 300, "K", update);
  addPlayButton(); button("Diode", () => { kind.set("Silicon"); volts.set(0.72); sun.set(0); update(); }); button("LED", () => { kind.set("Red LED crystal"); volts.set(1.6); sun.set(0); update(); }); button("Solar cell", () => { kind.set("Silicon"); sun.set(1); volts.set(0.4); update(); }); button("Backwards", () => { volts.set(-4); });
  const Eg = () => CRYSTAL[kind.value]; function update() { j = junction(Eg(), temp.value, 10 ** na.value, 10 ** nd.value, sun.value); best = bestPower(j); }
  update(); bits = [...Array(110)].map((_, i) => ({ e: i % 2 === 0, x: i % 2 === 0 ? MID + 40 + Math.random() * 215 : X0 + 5 + Math.random() * 215, y: Y0 + 8 + Math.random() * 124, a: Math.random() * 7 }));
  const J = () => currentAt(j, volts.value), W = () => j.width(volts.value), half = () => Math.min(95, 12 + 55 * Math.sqrt(W() * 1e4)), GX = 610, GY = 70, GW = 265, GH = 200, span = () => Math.max(1, Eg() * 1.15);
  handle(() => volts.value >= -span() * 0.5 && volts.value <= span() ? [GX + (volts.value + span() * 0.5) / (1.5 * span()) * GW, GY + GH] : null, x => volts.set(Math.round(((x - GX) / GW * 1.5 * span() - span() * 0.5) * 100) / 100), 28);
  challenge("Switch the diode on: get 100 mA/cm² or more through silicon in the dark", () => kind.value === "Silicon" && !sun.value && J() >= 0.1);
  challenge("Light up a blue LED (10 mA/cm² or more)", () => blue > 0.5);
  challenge("Stretch the empty zone in the middle beyond 2 µm", () => W() * 1e4 > 2);
  challenge("Run a solar cell in full sun within 2% of its best power", () => sun.value === 1 && best.P > 0 && -volts.value * J() > 0.98 * best.P);

  start(dt => {
    const V = volts.value, I = J(), h = half(), on = I > 1e-4, strength = Math.max(0, Math.min(1, (Math.log10(Math.max(1e-6, I)) + 4) / 4)), glows = Eg() > 1.3, colour = Eg() < 1.7 ? "#a33a3a" : wavelengthColour(1239.8 / Eg()); blue = kind.value.startsWith("Blue") && I >= 0.01 ? blue + dt : 0;
    clear(); label("Drag the green dot under the graph to change the voltage", 16, 26, WHITE); ctx.fillStyle = "#231d0c"; ctx.fillRect(X0, Y0, MID - X0, Y1 - Y0); ctx.fillStyle = "#0b1b2b"; ctx.fillRect(MID, Y0, X1 - MID, Y1 - Y0); ctx.fillStyle = "#0a0c12"; ctx.fillRect(MID - h, Y0, 2 * h, Y1 - Y0);
    for (let x = X0 + 14; x < X1; x += 26) for (let y = Y0 + 14; y < Y1; y += 28) { const edge = x > MID - h && x < MID + h; label(x < MID ? "−" : "+", x, y + 4, edge ? "#d7deef" : "#3a4259", "center", 12); }
    bits.forEach(b => { b.a += (Math.random() - 0.5) * 8 * dt; let vx = 38 * Math.cos(b.a), vy = 38 * Math.sin(b.a), home = b.e ? 1 : -1; if (on) vx -= home * 130 * strength; b.x += vx * dt; b.y += vy * dt; if (b.y < Y0 + 5 || b.y > Y1 - 5) { b.y = Math.max(Y0 + 5, Math.min(Y1 - 5, b.y)); b.a = -b.a; } const depth = (b.x - MID) * home; if (depth < h + 4 && !on) { b.x = MID + home * (h + 4); b.a = home > 0 ? 0 : Math.PI; } if (on && depth < -h * 0.4 - 30 * Math.random()) { sparks.push({ x: b.x, y: b.y, t: 0 }); b.x = home > 0 ? X1 - 4 : X0 + 4; } if (depth > 255) { b.x = MID + home * 254; b.a = Math.PI - b.a; } dot(b.x, b.y, 4, b.e ? BLUE : "#05060b"); if (!b.e) { ctx.strokeStyle = GOLD; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(b.x, b.y, 4, 0, 2 * Math.PI); ctx.stroke(); } });
    sparks.forEach(s => { s.t += dt; if (glows) { ctx.globalAlpha = Math.max(0, 1 - s.t * 1.4); const p = []; for (let i = 0; i < 18; i++) p.push([s.x + 3 * Math.sin(i * 1.1 + 9 * s.t), s.y - 130 * s.t - i * 1.6]); curve(p, colour, 2.2); ctx.globalAlpha = 1; } else dot(s.x, s.y, 7 * Math.max(0, 1 - 3 * s.t), "rgba(255,255,255,0.3)"); }); sparks = sparks.filter(s => s.t < 0.7);
    if (sun.value && Math.random() < dt * 14 * sun.value) rays.push({ x: MID + (Math.random() - 0.5) * 2 * h, y: Y0 + 20 + Math.random() * 95, t: 0 }); rays.forEach(s => { s.t += dt; if (s.t < 0.3) { const u = s.t / 0.3; line(s.x - 40 * (1 - u) - 14, s.y - 90 * (1 - u) - 30, s.x - 40 * (1 - u), s.y - 90 * (1 - u), GOLD, 2.5); } else { const u = (s.t - 0.3) * 190; dot(Math.min(X1 - 4, s.x + u), s.y, 4, BLUE); ctx.strokeStyle = GOLD; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(Math.max(X0 + 4, s.x - u), s.y, 4, 0, 2 * Math.PI); ctx.stroke(); } }); rays = rays.filter(s => s.t < 1.6);
    if (glows && I > 1e-3) { const g = ctx.createRadialGradient(MID, 136, 5, MID, 136, 170); ctx.globalAlpha = 0.45 * strength; g.addColorStop(0, colour); g.addColorStop(1, "rgba(0,0,0,0)"); ctx.fillStyle = g; ctx.fillRect(X0, Y0 - 25, X1 - X0, 190); ctx.globalAlpha = 1; }
    label("p side: spare holes", X0, 226, GOLD, "left", 13); label("empty zone " + (W() * 1e4).toFixed(2) + " µm", MID, 226, WHITE, "center", 13); label("n side: spare electrons", X1, 226, BLUE, "right", 13);
    const k = Math.min(38, 150 / (Eg() + 0.7 * Math.max(0.1, j.Vbi - V))), drop = Math.max(0, j.Vbi - V) * k, base = 300, bandAt = x => { const u = Math.max(-1, Math.min(1, (x - MID) / h)); return drop * (0.5 + 0.75 * u - 0.25 * u ** 3); }, up = [], down = []; for (let x = X0; x <= X1; x += 4) { up.push([x, base + bandAt(x)]); down.push([x, base + bandAt(x) + Eg() * k]); }
    label("Energy of the electrons", X0, 270, WHITE, "left", 13); curve(up, BLUE, 3); curve(down, GOLD, 3); for (let i = 0; i < 9; i++) { dot(MID + h + 14 + i * 14, base + drop - 7, 3.5, BLUE); ctx.strokeStyle = GOLD; ctx.lineWidth = 1.8; ctx.beginPath(); ctx.arc(MID - h - 14 - i * 14, base + Eg() * k + 7, 3.5, 0, 2 * Math.PI); ctx.stroke(); }
    if (drop > 4) { line(MID - h - 5, base, MID - h - 5, base + drop, WHITE, 1, [3, 3]); label("step " + (j.Vbi - V).toFixed(2) + " eV", MID - h - 12, base + drop / 2 + 24, WHITE, "right", 12); } line(X1 - 12, base + drop, X1 - 12, base + drop + Eg() * k, GREY, 1); label("gap " + Eg() + " eV", X1 - 18, base + drop + Eg() * k / 2 + 5, GREY, "right", 12);
    const top = sun.value ? 60 * Math.max(1, j.Jl / 0.04) : 200, bottom = sun.value ? -60 * Math.max(1, j.Jl / 0.04) : -40, g = plot(GX, GY, GW, GH, "Current at each voltage", [-span() * 0.5, span()], [bottom, top], "V", "mA/cm²"), pts = []; for (let i = 0; i <= 160; i++) { const v = -span() * 0.5 + 1.5 * span() * i / 160; pts.push([v, 1000 * currentAt(j, v)]); } line(g.X(0), GY, g.X(0), GY + GH, "#262b3d", 1); if (sun.value && best.P) { ctx.fillStyle = "rgba(140,233,154,0.2)"; ctx.fillRect(g.X(0), g.Y(0), g.X(best.V) - g.X(0), g.Y(1000 * currentAt(j, best.V)) - g.Y(0)); } g.draw(pts, GOLD, 2.5); const gx = g.X(V); if (gx >= GX && gx <= GX + GW) { dot(gx, Math.max(GY, Math.min(GY + GH, g.Y(1000 * I))), 6, WHITE); line(gx, GY, gx, GY + GH, "rgba(140,233,154,0.35)", 1); grip(gx, GY + GH, GREEN); } else label("voltage is off the graph ←", GX + 8, GY + GH - 8, GREEN, "left", 12);
    const say = sun.value && I < 0 && V > 0 ? ["Light knocks electrons free in the middle,", "and the step sweeps them apart. That pushes", "current out, so the crystal makes power."] : V < -0.05 ? ["The battery pulls electrons and holes away", "from the middle. The empty zone widens and", "almost nothing flows. It only works one way."] : I > 1e-3 ? glows ? ["Electrons meet holes in the middle and drop", "across the gap. Each one gives out a photon,", "and the size of the gap sets its colour."] : ["The step is low enough to climb, so current", "flows. In silicon the energy mostly turns", "into heat, not light."] : ["Electrons and holes meet and cancel in the", "middle, leaving an empty zone. The step it", "makes stops any more from crossing."]; say.forEach((q, i) => label(q, GX, 336 + 21 * i, GREY, "left", 13));
    if (sun.value) label("green box: the most power it can give", GX, 420, GREEN, "left", 12); if (glows) { label("light it gives: " + (1239.8 / Eg()).toFixed(0) + " nm" + (Eg() < 1.7 ? " (infrared)" : ""), GX, 442, colour, "left", 13); }
    readout("Current", Math.abs(I) < 1e-13 ? "almost none" : Math.abs(I) < 1e-6 ? (I * 1e9).toPrecision(2) + " nA/cm²" : Math.abs(I) < 1e-3 ? (I * 1e6).toPrecision(3) + " µA/cm²" : (1000 * I).toFixed(1) + " mA/cm²"); readout("Empty zone", (W() * 1e4).toFixed(2) + " µm"); readout("Built-in voltage", j.Vbi.toFixed(2) + " V"); readout("Power given out", I < 0 && V > 0 ? (-1000 * V * I).toFixed(1) + " of " + (1000 * best.P).toFixed(1) + " mW/cm²" : "—");
  });
}

if (typeof document !== "undefined") main();
