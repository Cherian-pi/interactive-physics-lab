const TC = 2 / Math.log(1 + Math.SQRT2);
const onsager = T => T >= TC ? 0 : Math.pow(1 - Math.pow(Math.sinh(2 / T), -4), 0.125);

function sweep(s, n, T, h, random) {
  const e = [-4, -2, 0, 2, 4].map(k => [-1, 1].map(v => Math.min(1, Math.exp(-2 * v * (k + h) / T))));
  for (let c = 0; c < 2; c++) for (let y = 0; y < n; y++) {
    const up = (y + n - 1) % n * n, down = (y + 1) % n * n, row = y * n;
    for (let x = (y + c) % 2; x < n; x += 2) {
      const i = row + x, k = s[up + x] + s[down + x] + s[row + (x + 1) % n] + s[row + (x + n - 1) % n], p = e[(k + 4) / 2][(s[i] + 1) / 2];
      if (p >= 1 || random() < p) s[i] = -s[i];
    }
  }
}

function measureSpins(s, n) {
  let M = 0, E = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) { const v = s[y * n + x]; M += v; E -= v * (s[y * n + (x + 1) % n] + s[(y + 1) % n * n + x]); }
  return { m: M / (n * n), e: E / (n * n) };
}

function main() {
  setSize(900, 560);
  const N = 128, SIZE = 480, X0 = 16, Y0 = 44, s = new Int8Array(N * N);
  let now, smooth = 1, seen = [], loop = [], low = false, high = false, flipped = false, hot = false, painting = 0;
  const temp = slider("Temperature, critical = 1", 0.2, 2.2, 0.005, 0.7, "");
  const field = slider("Magnet held nearby", -1, 1, 0.01, 0, "");
  const speed = slider("Playback speed", 1, 20, 1, 4, "sweeps");
  addPlayButton();
  button("All one way", () => { s.fill(1); loop = []; }); button("Random", () => { for (let i = 0; i < N * N; i++) s[i] = Math.random() < 0.5 ? 1 : -1; loop = []; });
  button("Critical point", () => { temp.set(1); field.set(0); });
  s.fill(1);
  const picture = document.createElement("canvas"); picture.width = picture.height = N; const im = picture.getContext("2d").createImageData(N, N);
  const PX = 560, PW = 310, gx = T => PX + (T - 0.2) / 2 * PW;
  handle(() => [gx(temp.value), 255], x => temp.set(Math.round((0.2 + (x - PX) / PW * 2) * 200) / 200), 26);
  canvas.style.touchAction = "pan-y";
  const paint = q => { const x = Math.floor((q[0] - X0) / SIZE * N), y = Math.floor((q[1] - Y0) / SIZE * N); for (let j = -7; j <= 7; j++) for (let i = -7; i <= 7; i++) if (i * i + j * j < 50) { const a = x + i, b = y + j; if (a >= 0 && b >= 0 && a < N && b < N) s[b * N + a] = painting; } };
  canvas.addEventListener("pointerdown", e => { const q = pointer(e); if (held || q[0] < X0 || q[0] > X0 + SIZE || q[1] < Y0 || q[1] > Y0 + SIZE) return; painting = now.m > 0 ? -1 : 1; paint(q); });
  canvas.addEventListener("pointermove", e => { if (painting) paint(pointer(e)); });
  ["pointerup", "pointercancel", "pointerleave"].forEach(n => canvas.addEventListener(n, () => { painting = 0; }));
  now = measureSpins(s, N);
  challenge("Heat the magnet until its magnetism disappears", () => hot);
  challenge("Cool it from there until it is at least 90% magnetised again", () => hot && temp.value < 1 && Math.abs(smooth) > 0.9);
  challenge("Below the critical temperature, use the nearby magnet to flip every tiny magnet over", () => flipped);

  start(dt => {
    const T = temp.value * TC;
    if (dt) for (let i = 0; i < speed.value; i++) sweep(s, N, T, field.value, Math.random);
    now = measureSpins(s, N); smooth += 0.08 * (now.m - smooth);
    if (dt) { seen.push([temp.value, Math.abs(now.m)]); if (seen.length > 260) seen.shift(); loop.push([field.value, now.m]); if (loop.length > 1200) loop.shift(); }
    if (!field.value && temp.value > 1.05 && Math.abs(smooth) < 0.12) hot = true;
    if (temp.value < 0.99) { if (now.m > 0.85) { if (low) flipped = true; high = true; } if (now.m < -0.85) { if (high) flipped = true; low = true; } } else low = high = false;
    for (let i = 0; i < N * N; i++) { const u = s[i] > 0; im.data[4 * i] = u ? 255 : 22; im.data[4 * i + 1] = u ? 200 : 42; im.data[4 * i + 2] = u ? 87 : 92; im.data[4 * i + 3] = 255; }
    picture.getContext("2d").putImageData(im, 0, 0); clear(); ctx.imageSmoothingEnabled = false; ctx.drawImage(picture, X0, Y0, SIZE, SIZE);
    label("Each square is a tiny magnet. Draw on them to flip a patch.", 16, 28, WHITE); label("gold: pointing up   blue: pointing down", 16, 545, GREY, "left", 13);
    const g = plot(PX, 65, PW, 190, "How magnetised it is", [0.2, 2.2], [0, 1.08]); ctx.fillStyle = "#05060b"; ctx.fillRect(PX - 4, 258, PW + 8, 18); label("cold", PX, 284, GREY, "left", 12); label("hot", PX + PW, 284, GREY, "right", 12);
    const exact = []; for (let i = 0; i <= 200; i++) exact.push([0.2 + i * 0.01, onsager((0.2 + i * 0.01) * TC)]); g.draw(exact, GREY, 2, [5, 5]);
    line(g.X(1), 65, g.X(1), 255, "#56607c", 1, [3, 4]); label("critical temperature", g.X(1) + 6, 80, GREY, "left", 11);
    seen.forEach((q, i) => dot(g.X(q[0]), g.Y(q[1]), 2.5, "rgba(255,200,87," + (0.1 + 0.6 * i / seen.length) + ")")); dot(g.X(temp.value), g.Y(Math.abs(now.m)), 6, WHITE); line(gx(temp.value), 65, gx(temp.value), 255, "rgba(140,233,154,0.4)", 1); grip(gx(temp.value), 255, GREEN);
    label("dashed: Onsager's exact answer (1944), no nearby magnet", PX, 306, GREY, "left", 12);
    const h = plot(PX, 345, PW, 130, "Up or down, as the nearby magnet changes", [-1, 1], [-1.1, 1.1]); line(h.X(0), 345, h.X(0), 475, "#262b3d", 1); h.draw(loop, VIOLET, 2); dot(h.X(field.value), h.Y(now.m), 6, WHITE);
    label(temp.value < 0.97 ? "Neighbours win: they line up and stay that way." : temp.value > 1.04 ? "Heat wins: they point every way at once." : "On the edge: patches of every size come and go.", PX, 520, GOLD, "left", 14);
    readout("Magnetised", (100 * now.m).toFixed(0) + "%"); readout("Energy per magnet", now.e.toFixed(2) + " × J"); readout("Temperature", T.toFixed(2) + " × J/k"); readout("If this were iron", (temp.value * 1043).toFixed(0) + " K");
  });
}

if (typeof document !== "undefined") main();
