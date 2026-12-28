const HBAR = 0.6582, KIN = 0.0381;

function transmission(E, V, a) {
  if (Math.abs(V) < 1e-9) return 1;
  if (E <= 0) return 0;
  if (Math.abs(E - V) < 1e-6) return 1 / (1 + V * a * a / (4 * KIN));
  const s = E < V ? Math.sinh(Math.sqrt((V - E) / KIN) * a) : Math.sin(Math.sqrt((E - V) / KIN) * a);
  return 1 / (1 + V * V * s * s / (4 * E * Math.abs(V - E)));
}

function packetTransmission(E, V, a, sigma) {
  const k0 = Math.sqrt(E / KIN), sk = 1 / (2 * sigma);
  let sum = 0, norm = 0;
  for (let n = -200; n <= 200; n++) {
    const k = k0 + n * sk / 40;
    if (k <= 0) continue;
    const weight = Math.exp(-((k - k0) ** 2) / (2 * sk * sk));
    sum += weight * transmission(KIN * k * k, V, a);
    norm += weight;
  }
  return sum / norm;
}

function makePacket(n, dx, x0, sigma, E) {
  const re = new Float64Array(n), im = new Float64Array(n), k = Math.sqrt(E / KIN);
  let norm = 0;
  for (let i = 1; i < n - 1; i++) {
    const x = i * dx, g = Math.exp(-((x - x0) ** 2) / (4 * sigma * sigma));
    re[i] = g * Math.cos(k * x); im[i] = g * Math.sin(k * x);
    norm += g * g * dx;
  }
  for (let i = 0; i < n; i++) { re[i] /= Math.sqrt(norm); im[i] /= Math.sqrt(norm); }
  return { re, im, cr: new Float64Array(n), ci: new Float64Array(n), dr: new Float64Array(n), di: new Float64Array(n) };
}

// Crank-Nicolson step, solved with the Thomas algorithm
function schrodingerStep(p, V, dx, dt) {
  const n = p.re.length, h = KIN / (dx * dx), s = dt / (2 * HBAR), off = -s * h;
  let cr = 0, ci = 0, dr = 0, di = 0;
  for (let i = 1; i < n - 1; i++) {
    const diag = s * (2 * h + V[i]);
    const lr = off * (p.re[i - 1] + p.re[i + 1]) + diag * p.re[i];
    const li = off * (p.im[i - 1] + p.im[i + 1]) + diag * p.im[i];
    const rr = p.re[i] + li + off * di, ri = p.im[i] - lr - off * dr;
    const br = 1 + off * ci, bi = diag - off * cr, b2 = br * br + bi * bi;
    cr = off * bi / b2; ci = off * br / b2;
    dr = (rr * br + ri * bi) / b2; di = (ri * br - rr * bi) / b2;
    p.cr[i] = cr; p.ci[i] = ci; p.dr[i] = dr; p.di[i] = di;
  }
  for (let i = n - 2; i > 0; i--) {
    const xr = p.re[i + 1], xi = p.im[i + 1];
    p.re[i] = p.dr[i] - (p.cr[i] * xr - p.ci[i] * xi);
    p.im[i] = p.di[i] - (p.cr[i] * xi + p.ci[i] * xr);
  }
}

function main() {
  setSize(900, 520);
  const n = 1201, dx = 0.05, length = 60, centre = 30, x0 = 19;
  let packet, V, t, found, hits;

  const E = slider("Electron energy E", 0.1, 1.5, 0.01, 0.5, "eV", fire);
  const V0 = slider("Barrier height V₀", -1, 2, 0.01, 0.7, "eV", fire);
  const width = slider("Barrier width", 0.2, 5, 0.05, 0.6, "nm", fire);
  const sigma = slider("Packet width σ", 1, 3, 0.1, 2, "nm", fire);
  const speed = slider("Playback", 2, 30, 1, 12, "fs per s");
  const wave = checkbox("Show the real part of ψ", true);

  function fire() {
    packet = makePacket(n, dx, x0, sigma.value, E.value);
    V = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      const inside = (width.value / 2 - Math.abs(i * dx - centre)) / dx + 0.5;
      V[i] = V0.value * Math.max(0, Math.min(1, inside));
    }
    t = 0; found = null;
    play(true);
  }
  function clearHits() { hits = { left: 0, right: 0 }; }
  clearHits();

  addPlayButton();
  button("⟲ Fire again", fire);
  button("Measure position", () => {
    let pick = Math.random(), i = 0;
    while (i < n - 1 && pick > 0) { pick -= (packet.re[i] ** 2 + packet.im[i] ** 2) * dx; i++; }
    found = i * dx;
    if (found > centre) hits.right++; else hits.left++;
  });
  button("Clear counts", clearHits);
  fire();

  const X = x => (x - 8) / 44 * 900, base = 330, ev = v => base - v * 110;
  handle(() => [X(centre), ev(V0.value)], (x, y) => { V0.set(Math.round((base - y) / 1.1) / 100); fire(); }, 24);
  handle(() => [X(centre + width.value / 2), ev(V0.value / 2)], x => { width.set(Math.round(2 * (x / 900 * 44 + 8 - centre) * 20) / 20); fire(); }, 18);

  const side = right => {
    let sum = 0;
    for (let i = 0; i < n; i++) if ((i * dx > centre + width.value / 2) === right) sum += (packet.re[i] ** 2 + packet.im[i] ** 2) * dx;
    return sum;
  };
  const tEnd = () => 24 / (2 * Math.sqrt(KIN * E.value) / HBAR);
  const finished = () => t >= tEnd();

  challenge("Get more than 20% through a barrier taller than the electron's energy", () => finished() && V0.value > E.value && side(true) > 0.2);
  challenge("Reflect more than 10% off a barrier the electron has enough energy to clear", () => finished() && V0.value > 0 && E.value > V0.value && side(true) < 0.9);
  challenge("Reflect more than 5% off a well (V₀ below zero)", () => finished() && V0.value < 0 && side(true) < 0.95);

  start(dt => {
    const h = 0.02;
    if (!finished()) {
      const steps = Math.round(dt * speed.value / h);
      for (let k = 0; k < steps; k++) { schrodingerStep(packet, V, dx, h); t += h; }
      if (finished()) play(false);
    }
    clear();
    line(0, base, 900, base, "#3a4056", 1);
    const xl = X(centre - width.value / 2), xr = X(centre + width.value / 2);
    ctx.fillStyle = "rgba(255,107,107,0.3)";
    ctx.fillRect(xl, Math.min(base, ev(V0.value)), xr - xl, Math.abs(ev(V0.value) - base));
    line(0, ev(E.value), 900, ev(E.value), GOLD, 1.5, [7, 6]);
    label("E = " + E.value.toFixed(2) + " eV", 12, ev(E.value) - 8, GOLD);

    const density = [], real = [];
    for (let i = 160; i <= 1040; i += 1) {
      const rho = packet.re[i] ** 2 + packet.im[i] ** 2;
      density.push([X(i * dx), base - rho * 600]);
      real.push([X(i * dx), base + 90 + packet.re[i] * 90]);
    }
    ctx.fillStyle = "rgba(76,201,240,0.25)";
    ctx.beginPath(); ctx.moveTo(0, base);
    density.forEach(q => ctx.lineTo(q[0], q[1]));
    ctx.lineTo(900, base); ctx.fill();
    curve(density, BLUE, 2.5);
    if (wave.value) { curve(real, VIOLET, 1.2); label("Re ψ", 12, base + 60, VIOLET); }
    label("|ψ|²", 12, base - 12, BLUE);

    grip(X(centre), ev(V0.value), RED);
    grip(xr, ev(V0.value / 2), RED);
    label("V₀ = " + V0.value.toFixed(2) + " eV, " + width.value.toFixed(2) + " nm wide", X(centre), 30, RED, "center");
    if (found !== null) {
      line(X(found), 50, X(found), base, GREEN, 2);
      dot(X(found), base, 8, GREEN);
      label("found here", X(found) + 8, 62, GREEN);
    }
    label("44 nm across", 888, 508, GREY, "right", 13);
    label("Counts   left " + hits.left + "   right " + hits.right, 12, 508, GREEN);

    readout("Time", t.toFixed(1) + " fs" + (finished() ? " (end)" : ""));
    readout("Probability on the far side", (100 * side(true)).toFixed(1) + "%");
    readout("Theory for this packet", (100 * packetTransmission(E.value, V0.value, width.value, sigma.value)).toFixed(1) + "%");
    readout("Theory for one exact energy", (100 * transmission(E.value, V0.value, width.value)).toFixed(1) + "%");
  });
}

if (typeof document !== "undefined") main();
