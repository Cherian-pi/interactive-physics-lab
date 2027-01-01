const POTENTIALS = {
  "Slope": { V: (p, k) => Math.exp(-k * p), dV: (p, k) => -k * Math.exp(-k * p), range: [-0.6, 3.2] },
  "Hill": { V: (p, k) => (1 + Math.cos(k * p)) / 2, dV: (p, k) => -k * Math.sin(k * p) / 2, range: [-0.6, 3.2] },
  "Cup": { V: (p, k) => 1 + k * k * (p - 1.6) ** 2 / 2, dV: (p, k) => k * k * (p - 1.6), range: [-0.6, 3.8] }
};
const RAD = 9e-5;

function rollField(name, k, p0, Om, V0, end) {
  const P = POTENTIALS[name], dN = 0.01, out = [];
  let N = Math.log(0.01), p = p0, q = 0, t = 0;
  const rate = (N, p, q) => {
    const m = Om * Math.exp(-3 * N), r = RAD * Math.exp(-4 * N), V = V0 * P.V(p, k), h2 = (m + r + V) / (1 - q * q / 6);
    return { h2, V, m, f: -(3 - (3 * m + 4 * r) / (2 * h2) - q * q / 2) * q - 3 * V0 * P.dV(p, k) / h2 };
  };
  while (N < end + 1e-9) {
    const a = rate(N, p, q), K = q * q * a.h2 / 6, O = (K + a.V) / a.h2, w = (K - a.V) / (K + a.V);
    out.push({ N, a: Math.exp(N), p, w, O, h: Math.sqrt(a.h2), t, all: w * O + RAD * Math.exp(-4 * N) / a.h2 / 3 });
    const b = rate(N + dN / 2, p + q * dN / 2, q + a.f * dN / 2), qb = q + a.f * dN / 2, c = rate(N + dN / 2, p + qb * dN / 2, q + b.f * dN / 2), qc = q + b.f * dN / 2, qd = q + c.f * dN, d = rate(N + dN, p + qc * dN, qd);
    p += dN * (q + 2 * qb + 2 * qc + qd) / 6; q += dN * (a.f + 2 * b.f + 2 * c.f + d.f) / 6;
    t += dN / Math.sqrt(b.h2); N += dN;
  }
  return out;
}

function solveField(name, k, p0, Om) {
  const goal = V0 => { const r = rollField(name, k, p0, Om, V0, 0); return r[r.length - 1].h; };
  let lo = 0.01, hi = 0.02;
  while (goal(hi) < 1 && hi < 1e7) hi *= 2;
  if (hi >= 1e7) return null;
  for (let i = 0; i < 40; i++) { const m = (lo + hi) / 2; if (goal(m) < 1) lo = m; else hi = m; }
  const run = rollField(name, k, p0, Om, hi, 1.8), now = run.reduce((b, r) => Math.abs(r.N) < Math.abs(b.N) ? r : b, run[0]);
  return Math.abs(now.h - 1) < 0.01 && run.every(r => isFinite(r.w)) ? run : null;
}

function straightLine(run) {
  let n = 0, sx = 0, sy = 0, xx = 0, xy = 0;
  run.forEach(r => { if (r.a >= 0.5 && r.a <= 1.0001) { const x = 1 - r.a; n++; sx += x; sy += r.w; xx += x * x; xy += x * r.w; } });
  const wa = (n * xy - sx * sy) / (n * xx - sx * sx);
  return { w0: (sy - wa * sx) / n, wa };
}

function main() {
  setSize(900, 580);
  const DESI = [["Pantheon+", -0.838, 0.055, 0.055, -0.62, 0.22, 0.19], ["Union3", -0.667, 0.088, 0.088, -1.09, 0.31, 0.27], ["DESY5", -0.752, 0.057, 0.057, -0.86, 0.23, 0.2]];
  let run, fit, lcdm, clock = 0, stale = true;
  const change = () => { stale = true; clock = 0; };
  const kind = select("Shape of the energy landscape", Object.keys(POTENTIALS), change);
  const steep = slider("Steepness", 0, 3, 0.02, 0.5, "", change);
  const p0 = slider("Where the field starts", 0, 1.5, 0.02, 0.4, "", change);
  const Om = slider("Matter today, Ω_m", 0.1, 0.5, 0.005, 0.31, "", change);
  addPlayButton();
  button("Roll again", () => { clock = 0; play(true); });
  button("Cosmological constant", () => { kind.set("Slope"); steep.set(0); change(); });
  button("Unstable hill", () => { kind.set("Hill"); steep.set(1.6); p0.set(0.6); change(); });
  const LX = 50, LY = 70, LW = 380, LH = 185;
  let bad = false;
  function update() {
    const next = solveField(kind.value, steep.value, p0.value, Om.value);
    bad = !next;
    if (!bad) { run = next; fit = straightLine(run); }
    lcdm = solveField("Slope", 0, 0, Om.value); stale = false;
  }
  update();
  const today = () => run.reduce((b, r) => Math.abs(r.N) < Math.abs(b.N) ? r : b, run[0]);
  const land = p => { const P = POTENTIALS[kind.value], r = P.range, top = Math.max(...[...Array(60)].map((_, i) => P.V(r[0] + i / 59 * (r[1] - r[0]), steep.value)).filter(isFinite)); return [LX + (p - r[0]) / (r[1] - r[0]) * LW, LY + LH - 14 - Math.min(1.05, P.V(p, steep.value) / (kind.value === "Cup" ? top : Math.min(top, 3))) * (LH - 34)]; };
  handle(() => land(p0.value), x => { const r = POTENTIALS[kind.value].range; p0.set(Math.round(50 * (r[0] + (x - LX) / LW * (r[1] - r[0]))) / 50); change(); }, 28);
  const ends = () => { let was = false; for (const r of run) { if (r.N <= 0 && r.all < -1 / 3) was = true; if (was && r.N > 0 && r.all > -1 / 3) return r; } return null; };
  challenge("Make dark energy with w = −0.90 today (±0.01)", () => !bad && Math.abs(today().w + 0.9) <= 0.01);
  challenge("Build a universe that speeds up now but stops speeding up later", () => !bad && steep.value > 0 && today().all < -1 / 3 && !!ends());
  challenge("Reach w₀ above −0.8 with w_a below −0.3", () => !bad && fit.w0 > -0.8 && fit.w0 < -0.3 && fit.wa < -0.3);

  start(dt => {
    if (stale) update();
    clock += dt / 7;
    if (clock > 1.25) clock = 0;
    const r = run[Math.min(run.length - 1, Math.floor(Math.min(1, clock) * (run.length - 1)))], now = today(), P = POTENTIALS[kind.value];
    clear();
    label("Drag the ball to choose where the field starts", 16, 26, WHITE);
    label("Energy stored in the field", LX, LY - 10, GREY, "left", 13);
    ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.strokeRect(LX, LY, LW, LH);
    ctx.save(); ctx.beginPath(); ctx.rect(LX, LY, LW, LH); ctx.clip();
    const pts = [...Array(121)].map((_, i) => land(P.range[0] + i / 120 * (P.range[1] - P.range[0])));
    ctx.fillStyle = "rgba(183,156,255,0.13)"; ctx.beginPath(); ctx.moveTo(LX, LY + LH); pts.forEach(q => ctx.lineTo(...q)); ctx.lineTo(LX + LW, LY + LH); ctx.fill();
    curve(pts, VIOLET, 3);
    const trail = run.filter(q => q.N <= r.N).map(q => land(q.p)); if (trail.length > 1) curve(trail, GOLD, 4);
    const b = land(r.p); dot(b[0], b[1] - 9, 10, GOLD);
    const n0 = land(now.p); if (r.N > 0) { dot(n0[0], n0[1], 4, WHITE); label("today", n0[0], n0[1] + 18, WHITE, "center", 11); }
    ctx.restore();
    const s = land(p0.value); grip(s[0], s[1], GREEN);
    label("value of the field →", LX + LW, LY + LH + 17, GREY, "right", 12);
    label(r.a < 0.999 ? "universe at " + (100 * r.a).toFixed(0) + "% of its size today" : r.a.toFixed(1) + " times its size today", LX, LY + LH + 17, GOLD, "left", 13);

    const W = plot(500, 70, 370, 185, "Dark energy pressure ÷ density, w", [0, 6], [-1.1, 1.05], "× size today");
    line(500, W.Y(-1), 870, W.Y(-1), GREY, 1, [5, 5]); label("cosmological constant, w = −1", 864, W.Y(-1) - 7, GREY, "right", 11);
    line(W.X(1), 70, W.X(1), 255, "#56607c", 1, [3, 4]); label("today", W.X(1) + 5, 86, GREY, "left", 11);
    W.draw(run.map(q => [q.a, q.w]), "#5a4a20", 2); W.draw(run.filter(q => q.N <= r.N).map(q => [q.a, q.w]), GOLD, 3);
    const tl = Math.min(run[run.length - 1].t, lcdm[lcdm.length - 1].t), tn = lcdm.reduce((c, q) => Math.abs(q.N) < Math.abs(c.N) ? q : c, lcdm[0]).t, G = 9.778 / 0.7;
    const S = plot(50, 330, 380, 185, "Size of the universe, H₀ = 70", [0, tl * G], [0, 6], "billion years", "×");
    S.draw(lcdm.map(q => [q.t * G, q.a]), GREY, 2, [5, 5]); S.draw(run.map(q => [q.t * G, q.a]), "#5a4a20", 2); S.draw(run.filter(q => q.N <= r.N).map(q => [q.t * G, q.a]), GOLD, 3);
    label("dashed: cosmological constant", 62, 350, GREY, "left", 12);
    const stop = ends(); if (stop && stop.t < tl) { dot(S.X(stop.t * G), S.Y(stop.a), 5, RED); label("stops speeding up", S.X(stop.t * G) - 10, S.Y(stop.a) - 6, RED, "right", 12); }

    const Q = plot(500, 330, 370, 185, "Straight-line fit, w = w₀ + w_a(1 − a)", [-1.1, -0.4], [-1.6, 0.6], "", "");
    ctx.fillStyle = "#05060b"; ctx.fillRect(496, 517, 380, 20); label("w₀ = −1.1", 500, 531, GREY, "left", 12); label("−0.4", 870, 531, GREY, "right", 12); label("w_a = 0.6", 508, 346, GREY, "left", 11); label("−1.6", 508, 510, GREY, "left", 11);
    DESI.forEach((d, i) => { const c = [BLUE, VIOLET, RED][i], x = Q.X(d[1]), y = Q.Y(d[4]); line(Q.X(d[1] - d[3]), y, Q.X(d[1] + d[2]), y, c, 2); line(x, Q.Y(d[4] + d[5]), x, Q.Y(d[4] - d[6]), c, 2); dot(x, y, 4, c); label(d[0], x + 7, y - 6, c, "left", 11); });
    dot(Q.X(-1), Q.Y(0), 5, GREY); label("Λ", Q.X(-1) - 14, Q.Y(0) + 5, GREY, "center", 14);
    if (fit.w0 < -0.4 && fit.wa > -1.6 && fit.wa < 0.6) { dot(Q.X(fit.w0), Q.Y(fit.wa), 8, GOLD); label("yours", Q.X(fit.w0), Q.Y(fit.wa) - 13, GOLD, "center", 12); }
    label("Crosses: DESI DR2 + CMB, with three different supernova samples (68%)", 870, 552, GREY, "right", 12);
    if (bad) label("This field cannot make up enough of the universe today. Try a gentler landscape.", 450, 300, RED, "center", 14);
    readout("w today", now.w.toFixed(3));
    readout("Straight-line fit", "w₀ " + fit.w0.toFixed(2) + ", w_a " + fit.wa.toFixed(2));
    readout("Dark energy today", (100 * now.O).toFixed(0) + "%");
    readout("Speeding up", now.all > -1 / 3 ? "not today" : stop ? "until " + stop.a.toFixed(1) + "× today's size" : "for as long as shown");
  });
}

if (typeof document !== "undefined") main();
