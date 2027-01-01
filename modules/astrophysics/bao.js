const DESI = [[0.295, "V", 7.94167639], [0.51, "M", 13.58758434], [0.51, "H", 21.86294686], [0.706, "M", 17.35069094], [0.706, "H", 19.45534918], [0.934, "M", 21.57563956], [0.934, "H", 17.64149464], [1.321, "M", 27.60085612], [1.321, "H", 14.17602155], [1.484, "M", 30.51190063], [1.484, "H", 12.81699964], [2.33, "H", 8.631545674846294], [2.33, "M", 38.988973961958784]];
const COV = [[5.78998687e-3], [2.83473742e-2, 1.83928040e-1, -3.26062007e-2], [3.23752442e-2, 1.11469198e-1, -2.37445646e-2], [2.61732816e-2, 4.04183878e-2, -1.12938006e-2], [1.05336516e-1, 5.04233092e-2, -2.90308418e-2], [5.83020277e-1, 2.68336193e-1, -1.95215562e-1], [1.02136194e-2, 2.82685779e-1, -2.31395216e-2]];
const C = 299792.458, YEAR = 977.7922e9;

const hubble = (z, c) => { const r = 4.18e-5 / (c.H0 / 100) ** 2; return c.H0 * Math.sqrt(r * (1 + z) ** 4 + c.Om * (1 + z) ** 3 + (1 - c.Om - r)); };

function comoving(z, c) {
  let s = 0; const n = 200, h = z / n;
  for (let i = 0; i <= n; i++) s += (i === 0 || i === n ? 1 : i % 2 ? 4 : 2) / hubble(i * h, c);
  return C * s * h / 3;
}

function soundHistory(c) {
  const out = [], n = 1400, l0 = Math.log(1e-7), l1 = Math.log(1 / 1061), d = (l1 - l0) / n;
  const wb = c.wb; let r = 0, t = 0, light = 0;
  for (let i = 0; i < n; i++) {
    const a = Math.exp(l0 + (i + 0.5) * d), H = hubble(1 / a - 1, c), R = 31500 * wb * Math.pow(2.7255 / 2.7, -4) * a;
    if (!i) { t = YEAR / H / 2; light = C / (a * H); r = light / Math.sqrt(3); }
    r += C / Math.sqrt(3 * (1 + R)) / (a * H) * d; light += C / (a * H) * d; t += YEAR / H * d;
    out.push({ a: Math.exp(l0 + (i + 1) * d), r, t, light });
  }
  return out;
}

const ruler = c => { const h2 = (c.H0 / 100) ** 2; return 147.05 * Math.pow(c.wb / 0.02236, -0.13) * Math.pow(c.Om * h2 / 0.1432, -0.23); };

function predict(kind, z, c, rd) {
  const DM = comoving(z, c), DH = C / hubble(z, c);
  return (kind === "M" ? DM : kind === "H" ? DH : Math.cbrt(z * DM * DM * DH)) / rd;
}

function misfit(c) {
  const rd = ruler(c), d = DESI.map(q => q[2] - predict(q[1], q[0], c, rd));
  let s = d[0] * d[0] / COV[0][0];
  for (let k = 1; k < 7; k++) { const x = d[2 * k - 1], y = d[2 * k], v = COV[k], det = v[0] * v[1] - v[2] * v[2]; s += (x * x * v[1] - 2 * x * y * v[2] + y * y * v[0]) / det; }
  return s;
}

function galaxyMap(rd, w, h, centres, share) {
  const g = [], bell = () => (Math.random() + Math.random() + Math.random() + Math.random() - 2) * 1.7;
  for (let i = 0; i < centres; i++) {
    const x = Math.random() * w, y = Math.random() * h;
    for (let k = 0; k < 4; k++) g.push([x + 5 * bell(), y + 5 * bell(), 0]);
    for (let k = 0; k < share; k++) { const a = Math.random() * 2 * Math.PI, r = rd + 5 * bell(); g.push([x + r * Math.cos(a), y + r * Math.sin(a), 1]); }
  }
  return g.filter(p => p[0] >= 0 && p[0] < w && p[1] >= 0 && p[1] < h);
}

function pairExcess(g, w, h, bin, bins) {
  const n = new Float64Array(bins);
  for (let i = 0; i < g.length; i++) for (let j = i + 1; j < g.length; j++) {
    let dx = Math.abs(g[i][0] - g[j][0]), dy = Math.abs(g[i][1] - g[j][1]);
    const k = Math.floor(Math.hypot(dx, dy) / bin); if (k < bins) n[k]++;
  }
  const total = g.length * (g.length - 1) / 2, spread = r => 2 * r / (w * w * h * h) * (Math.PI * w * h - 2 * r * (w + h) + r * r);
  return [...n].map((v, k) => { const r = (k + 0.5) * bin; return [r, v / (total * spread(r) * bin) - 1]; });
}

function main() {
  setSize(900, 560);
  const MW = 1000, MH = 720, SC = 0.56;
  let clock = 0, history, galaxies = [], excess = [], truth = 147, chi = 0, fitted = [], stale = true, heldR = 100, found = false, frozen = 0;
  const view = select("Step", ["1. The sound wave", "2. The galaxy map", "3. Fit the DESI data"], v => { show(); clock = 0; });
  const wb = slider("Ordinary matter, Ω_b h²", 0.012, 0.034, 0.0002, 0.0224, "", change);
  const Om = slider("All matter, Ω_m", 0.15, 0.55, 0.0025, 0.4, "", change);
  const H0 = slider("Expansion rate H₀", 55, 85, 0.25, 72, "km/s/Mpc", change);
  const speed = slider("Playback speed", 0.2, 3, 0.1, 1, "×");
  addPlayButton();
  const again = button("Big Bang again", () => { clock = 0; play(true); });
  const fresh = button("New galaxy map", newMap);
  const cos = () => ({ wb: wb.value, Om: Om.value, H0: H0.value });
  const fid = { wb: 0.02237, Om: 0.3153, H0: 67.36 };
  const step = () => +view.value[0];
  function show() { wb.show(step() !== 2); Om.show(step() !== 2); H0.show(step() !== 2); speed.show(step() === 1); again.style.display = step() === 1 ? "" : "none"; fresh.style.display = step() === 2 ? "" : "none"; }
  function change() { stale = true; }
  function update() { history = soundHistory(cos()); chi = misfit(cos()); const rd = ruler(cos()); fitted = ["M", "H", "V"].map(k => [...Array(41)].map((_, i) => { const z = 0.1 + i * 0.06; return [z, predict(k, z, cos(), rd)]; })); stale = false; }
  function newMap() {
    truth = 115 + Math.random() * 65; galaxies = galaxyMap(truth, MW, MH, 85, 26); excess = pairExcess(galaxies, MW, MH, 7, 32); found = false; heldR = 80;
  }
  const base = ruler(fid), refs = {};
  ["M", "H", "V"].forEach(k => { refs[k] = [...Array(41)].map((_, i) => predict(k, 0.1 + i * 0.06, fid, base)); });
  update(); newMap(); show();
  const GX = 610, GW = 270, EX = r => GX + r / 224 * GW;
  handle(() => step() === 2 ? [EX(heldR), 330] : null, x => { heldR = Math.max(20, Math.min(215, (x - GX) / GW * 224)); }, 30, () => { found = Math.abs(heldR - truth) < 6; });
  challenge("Watch the sound wave until it freezes", () => step() === 1 && clock >= 1.02);
  challenge("Put the ruler on the bump in the galaxy map", () => step() === 2 && found);
  challenge("Fit DESI: bring χ² below 15 for the 13 measurements", () => step() === 3 && chi < 15);

  const scatter = [...Array(420)].map(() => [Math.random() * 2 * Math.PI, Math.random()]);
  function wave() {
    const last = history[history.length - 1], f = Math.min(1, clock), i0 = history.findIndex(q => q.t > 500), i = Math.min(history.length - 1, Math.floor(i0 + (history.length - 1 - i0) * f)), q = history[i], done = clock >= 1;
    const cx = 250, cy = 270, S = 1.42, R = q.r * S;
    ctx.save(); ctx.beginPath(); ctx.rect(16, 44, 480, 460); ctx.clip();
    ctx.fillStyle = done ? "#07090f" : "rgb(" + Math.round(70 - 45 * f) + "," + Math.round(38 - 22 * f) + "," + Math.round(20 - 5 * f) + ")"; ctx.fillRect(16, 44, 480, 460);
    if (!done) for (let k = 0; k < 420; k++) { const a = scatter[k][0], r = R * (1 - 0.18 * scatter[k][1] ** 2); dot(cx + r * Math.cos(a), cy + r * Math.sin(a), 2, k % 2 ? GOLD : BLUE); }
    else {
      const late = Math.min(1, (clock - 1) * 3), lr = R + (clock - 1) * 900;
      ctx.strokeStyle = "rgba(255,200,87," + Math.max(0, 0.7 - (clock - 1) * 1.6) + ")"; ctx.lineWidth = 6; ctx.beginPath(); ctx.arc(cx, cy, lr, 0, 2 * Math.PI); ctx.stroke();
      for (let k = 0; k < 260; k++) { const a = scatter[k][0], r = R * (1 - 0.14 * scatter[k][1] ** 2), big = k % 9 === 0; dot(cx + r * Math.cos(a), cy + r * Math.sin(a), big ? 2 + 2.5 * late : 2, big && late > 0.5 ? WHITE : BLUE); }
    }
    for (let k = 0; k < 90; k++) { const a = k * 2.39996, r = 3 * Math.sqrt(k) * 0.8; dot(cx + r * Math.cos(a), cy + r * Math.sin(a), 2, VIOLET); }
    line(cx, cy, cx + R, cy, WHITE, 1.5, [5, 4]); label(q.r.toFixed(0) + " Mpc", cx + Math.max(56, R / 2), cy - 8, WHITE, "center", 14);
    ctx.restore();
    label(done ? "Frozen: light escapes and leaves the ordinary matter behind" : "Light and ordinary matter rush outwards together as sound", 16, 28, done ? GREEN : WHITE);
    label("violet: dark matter    blue: ordinary matter    gold: light", 16, 526, GREY, "left", 13);
    label("Sizes are stretched to match the universe today", 16, 546, GREY, "left", 12);
    const g = plot(560, 70, 310, 180, "How far the sound has travelled", [Math.log10(500), Math.log10(last.t)], [0, 200], "", "Mpc");
    ctx.fillStyle = "#05060b"; ctx.fillRect(556, 252, 320, 20); label("500 years", 560, 267, GREY, "left", 12); label((last.t / 1000).toFixed(0) + " 000 years", 870, 267, GREY, "right", 12);
    g.draw(history.slice(i0).filter((_, k) => k % 6 === 0).map(p => [Math.log10(p.t), p.r]), "#5a4a20", 2); g.draw(history.slice(i0, i + 1).map(p => [Math.log10(p.t), p.r]), GOLD, 3); dot(g.X(Math.log10(q.t)), g.Y(q.r), 6, WHITE);
    ["Every ripple in the early universe sent out", "a ring like this one. The rings froze when", "atoms formed and light broke free.", "Galaxies are still slightly more likely", "to be this far apart, so the ring is a", "ruler we can see across the universe."].forEach((s, k) => label(s, 560, 320 + 22 * k, GREY, "left", 14));
    readout("Age of the universe", q.t < 1e4 ? Math.round(q.t / 10) * 10 + " years" : Math.round(q.t / 1000) + " 000 years");
    readout("Redshift", (1 / q.a - 1).toFixed(0)); readout("Sound horizon", q.r.toFixed(1) + " Mpc"); readout("Ruler length today", ruler(cos()).toFixed(1) + " Mpc");
  }
  function sky() {
    label("Drag the ruler on the graph until it sits on the bump", 16, 28, WHITE);
    ctx.fillStyle = "#070a12"; ctx.fillRect(16, 44, MW * SC, MH * SC);
    galaxies.forEach(p => dot(16 + p[0] * SC, 44 + p[1] * SC, 1.7, "#c9d4f2"));
    ctx.strokeStyle = GREEN; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(296, 245, heldR * SC, 0, 2 * Math.PI); ctx.stroke(); line(296, 245, 296 + heldR * SC, 245, GREEN, 2);
    label("1000 Mpc across, " + galaxies.length + " galaxies", 20, 466, GREY, "left", 12);
    const top = Math.max(0.3, ...excess.slice(4).map(q => q[1])) * 1.25, g = plot(GX, 80, GW, 250, "Extra pairs at each separation", [0, 224], [-0.3 * top, top], "Mpc", "");
    ctx.save(); ctx.beginPath(); ctx.rect(GX, 80, GW, 250); ctx.clip(); excess.forEach(q => { const y0 = g.Y(0), y = g.Y(q[1]); ctx.fillStyle = Math.abs(q[0] - heldR) < 3.6 ? GREEN : BLUE; ctx.fillRect(g.X(q[0] - 3), Math.min(y, y0), 6 / 224 * GW, Math.abs(y - y0)); }); ctx.restore();
    line(EX(heldR), 80, EX(heldR), 330, GREEN, 2); grip(EX(heldR), 330, GREEN);
    if (found) label("Found it: the rings are " + truth.toFixed(0) + " Mpc in radius", GX, 392, GREEN, "left", 14);
    ["The rings overlap, so you cannot see them", "by eye. Counting pairs brings them out."].forEach((s, k) => label(s, GX, 424 + 20 * k, GREY, "left", 13));
    label("Made-up galaxies, with the pattern far stronger than in the real universe. DESI needs millions of galaxies to see it.", 16, 520, GREY, "left", 13);
    readout("Your ruler", heldR.toFixed(0) + " Mpc"); readout("Galaxies", String(galaxies.length));
  }
  function desi() {
    label("Change the matter and the expansion rate until the curves pass through the points", 16, 28, WHITE);
    const g = plot(70, 70, 800, 340, "Distance measured with the ruler, compared with Planck's best universe", [0, 2.5], [-8, 8], "redshift", "%"), col = { M: BLUE, H: RED, V: GREEN }, name = { M: "distance across the sky", H: "distance along the line of sight", V: "average of the two" };
    label("−8%", 62, 410, GREY, "right", 12); label("0", 62, g.Y(0) + 4, GREY, "right", 12);
    ["M", "H", "V"].forEach((k, j) => { g.draw(fitted[j].map((q, i) => [q[0], 100 * (q[1] / refs[k][i] - 1)]), col[k], k === "V" ? 1.5 : 3); label(name[k], 860, 92 + 19 * j, col[k], "right", 13); });
    DESI.forEach((q, i) => { const k = i === 0 ? 0 : Math.ceil(i / 2), v = COV[k], sg = Math.sqrt(i === 0 ? v[0] : i % 2 ? v[0] : v[1]), r = predict(q[1], q[0], fid, base), y = 100 * (q[2] / r - 1), e = 100 * sg / r, x = g.X(q[0]) + (q[1] === "H" ? 4 : -4); line(x, g.Y(Math.min(8, y + e)), x, g.Y(Math.max(-8, y - e)), col[q[1]], 2); dot(x, g.Y(y), 5, col[q[1]]); });
    label("Points: DESI DR2 (2025). Error bars show 68%.", 70, 452, GREY, "left", 13);
    label(chi < 15 ? "Your universe fits." : "Not a good fit yet.", 70, 492, chi < 15 ? GREEN : GOLD, "left", 20);
    label("DESI mostly fixes Ω_m and H₀ × ruler length, so different H₀ and Ω_b h² can fit equally well.", 70, 520, GREY, "left", 13);
    readout("χ², 13 points", chi < 1e4 ? chi.toFixed(1) : "over 10 000"); readout("Ruler length", ruler(cos()).toFixed(1) + " Mpc"); readout("H₀ × ruler", Math.round(H0.value * ruler(cos())) + " km/s");
  }
  start(dt => {
    if (stale) update();
    if (step() === 1) clock = Math.min(1.7, clock + dt * speed.value / (clock < 1 ? 7 : 4));
    document.getElementById("readouts").childNodes.forEach(b => { b.style.display = "none"; });
    clear(); [wave, sky, desi][step() - 1]();
    const live = [["Age of the universe", "Redshift", "Sound horizon", "Ruler length today"], ["Your ruler", "Galaxies"], ["χ², 13 points", "Ruler length", "H₀ × ruler"]][step() - 1];
    live.forEach(n => { readouts[n].parentElement.style.display = ""; });
  });
}

if (typeof document !== "undefined") main();
