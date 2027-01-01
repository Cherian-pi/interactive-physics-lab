function fft(re, im, offset, stride, n, sign) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const a = offset + i * stride, b = offset + j * stride; let t = re[a]; re[a] = re[b]; re[b] = t; t = im[a]; im[a] = im[b]; im[b] = t; }
  }
  for (let size = 2; size <= n; size *= 2) {
    const step = sign * 2 * Math.PI / size;
    for (let k = 0; k < size / 2; k++) {
      const c = Math.cos(step * k), s = Math.sin(step * k);
      for (let i = k; i < n; i += size) {
        const a = offset + i * stride, b = a + size / 2 * stride, x = re[b] * c - im[b] * s, y = re[b] * s + im[b] * c;
        re[b] = re[a] - x; im[b] = im[a] - y; re[a] += x; im[a] += y;
      }
    }
  }
}

function fft2(re, im, n, sign) {
  for (let i = 0; i < n; i++) fft(re, im, i * n, 1, n, sign);
  for (let i = 0; i < n; i++) fft(re, im, i, n, n, sign);
}

const rate = (a, c) => Math.sqrt(c.Om / (a * a * a) + (1 - c.Om - c.OL) / (a * a) + c.OL);

function growth(a, c) {
  let s = 0; const n = 300, h = a / n;
  for (let i = 0; i < n; i++) { const x = (i + 0.5) * h; s += h / (x * rate(x, c)) ** 3; }
  return 2.5 * c.Om * rate(a, c) * s;
}

const growthRate = (a, c) => Math.log(growth(a * 1.01, c) / growth(a / 1.01, c)) / (2 * Math.log(1.01));

function shapeOfRipples(k, cut) {
  const q = k / 0.2, T = Math.log(1 + 2.34 * q) / (2.34 * q) * Math.pow(1 + 3.89 * q + (16.1 * q) ** 2 + (5.46 * q) ** 3 + (6.71 * q) ** 4, -0.25);
  return k * T * T * k * Math.exp(-((k * cut) ** 2));
}

function makeUniverse(n, m, box, cut, size, c, a0, noise) {
  const re = Float64Array.from(noise.re), im = Float64Array.from(noise.im), unit = 2 * Math.PI / box, d = {};
  const px = new Float64Array(n * n), ix = new Float64Array(n * n), py = new Float64Array(n * n), iy = new Float64Array(n * n);
  let total = 0, plain = 0;
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const kx = (x < n / 2 ? x : x - n) * unit, ky = (y < n / 2 ? y : y - n) * unit, k = Math.hypot(kx, ky), i = y * n + x;
    if (!k || x === n / 2 || y === n / 2) continue;
    const g = Math.sqrt(shapeOfRipples(k, cut)), h = Math.sqrt(shapeOfRipples(k, 0)), w = Math.exp(-((k * 4) ** 2));
    plain += h * h * w * (re[i] ** 2 + im[i] ** 2); total++;
    const a = re[i] * g, b = im[i] * g;
    px[i] = -b * kx / (k * k); ix[i] = a * kx / (k * k); py[i] = -b * ky / (k * k); iy[i] = a * ky / (k * k);
  }
  fft2(px, ix, n, 1); fft2(py, iy, n, 1);
  const D = size * growth(a0, c) / Math.sqrt(plain), P = { x: new Float64Array(m * m), y: new Float64Array(m * m), px: new Float64Array(m * m), py: new Float64Array(m * m) }, f = growthRate(a0, c), v = a0 * a0 * rate(a0, c) * f * D;
  for (let j = 0; j < m; j++) for (let i = 0; i < m; i++) {
    const gx = Math.floor((i + 0.5) / m * n), gy = Math.floor((j + 0.5) / m * n), q = gy * n + gx, p = j * m + i;
    P.x[p] = (i + 0.5) / m + D * px[q] / box; P.y[p] = (j + 0.5) / m + D * py[q] / box; P.px[p] = v * px[q] / box; P.py[p] = v * py[q] / box;
  }
  return P;
}

function density(P, n, rho) {
  rho.fill(0);
  const N = P.x.length, w = n * n / N;
  for (let p = 0; p < N; p++) {
    P.x[p] -= Math.floor(P.x[p]); P.y[p] -= Math.floor(P.y[p]);
    const x = P.x[p] * n, y = P.y[p] * n, i = Math.floor(x) % n, j = Math.floor(y) % n, u = x - Math.floor(x), t = y - Math.floor(y), i1 = (i + 1) % n, j1 = (j + 1) % n;
    rho[j * n + i] += w * (1 - u) * (1 - t); rho[j * n + i1] += w * u * (1 - t); rho[j1 * n + i] += w * (1 - u) * t; rho[j1 * n + i1] += w * u * t;
  }
}

function pull(P, n, rho, work, c, a, da) {
  density(P, n, rho);
  const { re, im } = work;
  for (let i = 0; i < n * n; i++) { re[i] = rho[i] - 1; im[i] = 0; }
  fft2(re, im, n, -1);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const i = y * n + x, s = 4 * n * n * (Math.sin(Math.PI * x / n) ** 2 + Math.sin(Math.PI * y / n) ** 2), g = i ? -1.5 * c.Om / a / s / (n * n) : 0;
    re[i] *= g; im[i] *= g;
  }
  fft2(re, im, n, 1);
  const kick = da / (a * rate(a, c));
  for (let p = 0; p < P.x.length; p++) {
    const x = P.x[p] * n, y = P.y[p] * n, i = Math.floor(x) % n, j = Math.floor(y) % n, u = x - Math.floor(x), t = y - Math.floor(y);
    let fx = 0, fy = 0;
    for (let k = 0; k < 4; k++) {
      const gx = (i + (k & 1)) % n, gy = (j + (k >> 1)) % n, w = (k & 1 ? u : 1 - u) * (k >> 1 ? t : 1 - t);
      fx -= w * (re[gy * n + (gx + 1) % n] - re[gy * n + (gx + n - 1) % n]) * n / 2; fy -= w * (re[((gy + 1) % n) * n + gx] - re[((gy + n - 1) % n) * n + gx]) * n / 2;
    }
    P.px[p] += fx * kick; P.py[p] += fy * kick;
  }
}

function drift(P, c, a, da) {
  const g = da / (a ** 3 * rate(a, c));
  for (let p = 0; p < P.x.length; p++) { P.x[p] += P.px[p] * g; P.y[p] += P.py[p] * g; }
}

function noiseField(n) {
  const re = new Float64Array(n * n), im = new Float64Array(n * n);
  for (let i = 0; i < n * n; i++) re[i] = Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
  fft2(re, im, n, -1);
  return { re, im };
}

function contrast(rho, n) {
  let s = 0; const m = n / 4;
  for (let y = 0; y < m; y++) for (let x = 0; x < m; x++) { let v = 0; for (let j = 0; j < 4; j++) for (let i = 0; i < 4; i++) v += rho[(4 * y + j) * n + 4 * x + i] / 16; s += (v - 1) ** 2; }
  return Math.sqrt(s) / m;
}

function main() {
  setSize(900, 560);
  const N = 128, M = 160, BOX = 100, A0 = 0.03;
  const CUT = { "Cold (heavy and slow)": 0, "Warm": 1.6, "Hot (light and fast)": 7 };
  let noise = noiseField(N), P, a, trail, rho = new Float64Array(N * N), work = { re: new Float64Array(N * N), im: new Float64Array(N * N) }, c, now = 0, clumps = 0, finished = false;
  const kind = select("Kind of dark matter", Object.keys(CUT), restart);
  const Om = slider("Matter Ω_m", 0.05, 1, 0.01, 0.3, "", restart);
  const OL = slider("Dark energy Ω_Λ", 0, 0.95, 0.01, 0.7, "", restart);
  const size = slider("Size of the first ripples", 0.3, 2, 0.05, 1, "×", restart);
  const speed = slider("Playback speed", 0.3, 3, 0.1, 1, "×");
  addPlayButton();
  button("Start again", () => { restart(); play(true); });
  button("New universe", () => { noise = noiseField(N); restart(); play(true); });
  button("Our universe", () => { kind.set("Cold (heavy and slow)"); Om.set(0.31); OL.set(0.69); size.set(1); restart(); play(true); });
  const picture = document.createElement("canvas"); picture.width = picture.height = 256; const paint = new Float32Array(256 * 256), image = picture.getContext("2d").createImageData(256, 256);
  function restart() { c = { Om: Om.value, OL: OL.value }; a = A0; P = makeUniverse(N, M, BOX, CUT[kind.value], 1.15 * size.value, c, A0, noise); density(P, N, rho); trail = []; finished = false; measure(); }
  function measure() { now = contrast(rho, N); clumps = 0; let s = 0; for (let i = 0; i < N * N; i++) if (rho[i] > 8) s += rho[i]; clumps = s / (N * N); if (!trail.length || a - trail[trail.length - 1][0] > 0.008) trail.push([a, now]); }
  restart();
  let lens = [200, 200];
  handle(() => lens, (x, y) => { lens = [Math.max(66, Math.min(446, x)), Math.max(94, Math.min(474, y))]; }, 40);
  challenge("Gather half of all matter into dense clumps", () => finished && clumps > 0.5);
  challenge("Run hot dark matter to today and watch the small clumps go missing", () => finished && CUT[kind.value] === 7);
  challenge("Build a universe where growth has nearly stopped by today (growth rate under 0.3)", () => finished && growthRate(1, c) < 0.3);

  start(dt => {
    if (dt && a < 1) {
      const da = Math.min(1 - a, 0.5 * Math.min(0.012, 0.0035 + 0.006 * a) * speed.value);
      drift(P, c, a + da / 4, da / 2); pull(P, N, rho, work, c, a + da / 2, da); drift(P, c, a + 0.75 * da, da / 2); a += da; density(P, N, rho); measure();
      if (a >= 0.9999) { a = 1; finished = true; trail.push([1, now]); }
    }
    paint.fill(0);
    for (let p = 0; p < M * M; p++) {
      const x = P.x[p] * 256, y = P.y[p] * 256, i = Math.floor(x) & 255, j = Math.floor(y) & 255, u = x - Math.floor(x), t = y - Math.floor(y), i1 = (i + 1) & 255, j1 = (j + 1) & 255;
      paint[j * 256 + i] += (1 - u) * (1 - t); paint[j * 256 + i1] += u * (1 - t); paint[j1 * 256 + i] += (1 - u) * t; paint[j1 * 256 + i1] += u * t;
    }
    for (let i = 0; i < 65536; i++) { const v = Math.min(1, Math.log1p(paint[i] * 2.56 * 1.2) / 4.2), k = 4 * i; image.data[k] = 255 * Math.min(1, 1.5 * v * v + 0.25 * v); image.data[k + 1] = 255 * Math.min(1, 1.25 * v ** 1.9); image.data[k + 2] = 255 * Math.min(1, 0.09 + 1.25 * v ** 0.9 * (1 - 0.35 * v)); image.data[k + 3] = 255; }
    picture.getContext("2d").putImageData(image, 0, 0);
    clear(); ctx.imageSmoothingEnabled = true; ctx.drawImage(picture, 16, 44, 480, 480);
    ctx.save(); ctx.beginPath(); ctx.arc(lens[0], lens[1], 50, 0, 2 * Math.PI); ctx.clip(); const sx = (lens[0] - 16) / 480 * 256, sy = (lens[1] - 44) / 480 * 256; ctx.drawImage(picture, sx - 10.7, sy - 10.7, 21.4, 21.4, lens[0] - 50, lens[1] - 50, 100, 100); ctx.restore();
    ctx.strokeStyle = GREEN; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(lens[0], lens[1], 50, 0, 2 * Math.PI); ctx.stroke();
    label("Drag the magnifier", 16, 30, WHITE); label("redshift " + (1 / a - 1).toFixed(1), 496, 30, GOLD, "right", 15);
    line(24, 512, 24 + 96, 512, WHITE, 3); label("20 Mpc/h", 24, 504, WHITE, "left", 12);
    const grown = growth(1, c), g0 = growth(A0, c), s0 = trail[0][1], top = Math.max(1.2, now * 1.15, s0 * grown / g0 * 1.1), g = plot(560, 70, 310, 190, "How clumpy it is", [0, 1], [0, top], "size, today = 1");
    const slow = []; for (let i = 0; i <= 40; i++) { const x = A0 + (1 - A0) * i / 40; slow.push([x, s0 * growth(x, c) / g0]); }
    g.draw(slow, GREY, 1.5, [5, 5]); g.draw(trail, GOLD, 3); dot(g.X(a), g.Y(now), 6, WHITE);
    label("dashed: if ripples only grew gently", 560, 296, GREY, "left", 12);
    ["Gravity pulls matter from the empty", "places into sheets, threads and knots.", "Galaxies form in the knots.", "", "Fast dark matter flies out of small", "clumps before they can form. We do see", "small galaxies, so most of it must be slow."].forEach((s, i) => label(s, 560, 340 + 21 * i, GREY, "left", 14));
    readout("Clumpiness", now.toFixed(2)); readout("Matter in dense clumps", (100 * clumps).toFixed(0) + "%"); readout("Growth rate now", growthRate(a, c).toFixed(2)); readout("Size of universe", (100 * a).toFixed(0) + "% of today");
  });
}

if (typeof document !== "undefined") main();
