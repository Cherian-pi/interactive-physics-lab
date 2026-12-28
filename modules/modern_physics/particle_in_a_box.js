const H_BAR = 0.65821, UNIT = 0.0381 * Math.PI ** 2;

function boxEnergy(n, L) { return UNIT * n * n / (L * L); }

function meanPosition(c, L, t) {
  let x = L / 2;
  for (let n = 1; n <= c.length; n++) for (let m = n + 1; m <= c.length; m++) if ((n + m) % 2) {
    const overlap = -8 * L * n * m / (Math.PI ** 2 * (n * n - m * m) ** 2);
    x += 2 * c[n - 1] * c[m - 1] * overlap * Math.cos((boxEnergy(m, L) - boxEnergy(n, L)) * t / H_BAR);
  }
  return x;
}

function main() {
  setSize(900, 560);
  let c = [1, 0.4, 0, 0, 0], t = 0, message = "", swing = [];
  const L = slider("Box length L", 0.4, 3, 0.01, 1, "nm", () => { swing = []; });
  const rate = slider("Playback", 0.05, 5, 0.05, 0.6, "fs per s");
  const wave = checkbox("Show the real and imaginary parts of ψ", false);
  const colours = [BLUE, GREEN, GOLD, RED, VIOLET];
  const norm = () => { const s = Math.sqrt(c.reduce((q, v) => q + v * v, 0)) || 1; return c.map(v => v / s); };
  const set = list => () => { c = list.slice(); t = 0; message = ""; swing = []; };
  addPlayButton();
  button("Ground state", set([1, 0, 0, 0, 0]));
  button("States 1 + 2", set([1, 1, 0, 0, 0]));
  button("All five", set([1, 1, 1, 1, 1]));
  button("Measure the energy", () => {
    let r = Math.random(), n = 0; const p = norm().map(v => v * v);
    while (n < 4 && r > p[n]) r -= p[n++];
    c = [0, 0, 0, 0, 0]; c[n] = 1; swing = [];
    message = "Found E" + (n + 1) + ". The wave is now pure n = " + (n + 1);
  });

  const X0 = 60, W0 = () => 180 * L.value, base = 330;
  handle(() => [X0 + W0(), 190], x => { L.set((x - X0) / 180); swing = []; }, 30);
  const bx = n => 90 + 105 * n, by = v => 530 - 120 * v;
  for (let n = 0; n < 5; n++) handle(() => [bx(n), by(c[n])], (x, y) => {
    const v = Math.max(0, Math.min(1, (530 - y) / 120));
    c[n] = v < 0.04 ? 0 : v; message = ""; swing = [];
    if (c.every(q => q === 0)) c[n] = 0.05;
  }, 26);
  const HC2 = 1239.842, share = n => norm()[n] ** 2, photon = () => HC2 / (boxEnergy(2, L.value) - boxEnergy(1, L.value));
  challenge("Prepare a pure n = 3 state", () => share(2) > 0.995);
  challenge("Make the average position slosh across more than 30% of the box", () => swing.length > 60 && Math.max(...swing) - Math.min(...swing) > 0.3 * L.value);
  challenge("Size the box so the 2 → 1 photon is green (500 to 565 nm)", () => photon() > 500 && photon() < 565);

  start(dt => {
    t += dt * rate.value;
    const a = norm(), pts = [], re = [], im = [], len = L.value;
    for (let k = 0; k <= 240; k++) {
      const x = k / 240 * len; let r = 0, i = 0;
      for (let n = 1; n <= 5; n++) {
        const f = a[n - 1] * Math.sqrt(2 / len) * Math.sin(n * Math.PI * x / len), q = boxEnergy(n, len) * t / H_BAR;
        r += f * Math.cos(q); i -= f * Math.sin(q);
      }
      const px = X0 + k / 240 * W0();
      pts.push([px, base - 62 * (r * r + i * i) * len]); re.push([px, 190 - 40 * r * Math.sqrt(len)]); im.push([px, 190 - 40 * i * Math.sqrt(len)]);
    }
    const mean = meanPosition(a, len, t);
    if (dt) { swing.push(mean); if (swing.length > 600) swing.shift(); }
    clear();
    ctx.fillStyle = "rgba(76,201,240,0.25)"; ctx.beginPath(); ctx.moveTo(X0, base); pts.forEach(p => ctx.lineTo(...p)); ctx.lineTo(X0 + W0(), base); ctx.fill();
    curve(pts, BLUE, 2.5);
    if (wave.value) { curve(re, VIOLET, 1.5); curve(im, GREEN, 1.5); label("Re ψ", X0 + 8, 60, VIOLET, "left", 13); label("Im ψ", X0 + 55, 60, GREEN, "left", 13); }
    line(X0, 45, X0, base, WHITE, 6); line(X0 + W0(), 45, X0 + W0(), base, WHITE, 6); line(X0, base, X0 + W0(), base, GREY, 2);
    grip(X0 + W0(), 190, GOLD);
    const mx = X0 + mean / len * W0();
    line(mx, base, mx, base + 10, GOLD, 4); label("⟨x⟩", mx, base + 26, GOLD, "center", 13);
    label("Drag the right wall, and the five bars below", 20, 28, WHITE);
    if (message) label(message, 450, 28, GREEN);
    label("Mixture of states", 60, 395, WHITE, "left", 13);
    for (let n = 0; n < 5; n++) {
      line(bx(n), 530, bx(n), 410, "#38405c", 6); line(bx(n), 530, bx(n), by(c[n]), colours[n], 6);
      grip(bx(n), by(c[n]), colours[n]);
      label("n = " + (n + 1) + ": " + (100 * share(n)).toFixed(0) + "%", bx(n), 552, colours[n], "center", 12);
    }
    const ex = 690, top = boxEnergy(5, len), ey = E => 520 - 440 * E / top;
    label("Energy levels", ex, 55, WHITE, "left", 13);
    for (let n = 1; n <= 5; n++) {
      const E = boxEnergy(n, len);
      ctx.globalAlpha = 0.25 + 0.75 * share(n - 1); line(ex, ey(E), ex + 90, ey(E), colours[n - 1], 4); ctx.globalAlpha = 1;
      label(E.toFixed(2) + " eV", ex + 98, ey(E) + 4, colours[n - 1], "left", 13);
    }
    const average = a.reduce((s, v, n) => s + v * v * boxEnergy(n + 1, len), 0);
    line(ex - 12, ey(average), ex + 90, ey(average), WHITE, 1, [4, 4]); label("⟨E⟩", ex - 16, ey(average) + 4, WHITE, "right", 13);
    readout("Average energy", average.toFixed(3) + " eV");
    readout("Average position", mean.toFixed(3) + " nm");
    readout("2 → 1 photon", photon().toFixed(0) + " nm");
    readout("1 + 2 beat period", (2 * Math.PI * H_BAR / (boxEnergy(2, len) - boxEnergy(1, len))).toFixed(2) + " fs");
    readout("Time", t.toFixed(2) + " fs");
  });
}

if (typeof document !== "undefined") main();
