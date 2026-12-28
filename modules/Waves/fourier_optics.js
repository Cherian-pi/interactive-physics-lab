function fft(re, im, offset, stride, n) {
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { const a = offset + i * stride, b = offset + j * stride; [re[a], re[b]] = [re[b], re[a]]; [im[a], im[b]] = [im[b], im[a]]; }
  }
  for (let size = 2; size <= n; size *= 2) {
    const half = size / 2, step = -2 * Math.PI / size;
    for (let k = 0; k < half; k++) {
      const c = Math.cos(step * k), s = Math.sin(step * k);
      for (let i = k; i < n; i += size) {
        const a = offset + i * stride, b = a + half * stride, r = re[b] * c - im[b] * s, q = re[b] * s + im[b] * c;
        re[b] = re[a] - r; im[b] = im[a] - q; re[a] += r; im[a] += q;
      }
    }
  }
}

function diffraction(aperture, n) {
  const re = Float64Array.from(aperture), im = new Float64Array(n * n), out = new Float64Array(n * n);
  for (let y = 0; y < n; y++) fft(re, im, y * n, 1, n);
  for (let x = 0; x < n; x++) fft(re, im, x, n, n);
  for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const k = y * n + x;
    out[((y + n / 2) % n) * n + (x + n / 2) % n] = re[k] * re[k] + im[k] * im[k];
  }
  return out;
}

function main() {
  setSize(900, 530);
  const N = 128, S = 3.1, AX = 20, BX = 480, TOP = 60, side = N * S;
  let mask = new Float64Array(N * N), out, stale = true, painted = false, shape = "Double slit";
  const width = slider("Opening width", 2, 40, 1, 5, "px", make);
  const gap = slider("Spacing", 6, 50, 1, 20, "px", make);
  const slits = slider("Slits in the grating", 3, 9, 1, 5, "", make);
  const spin = slider("Rotate the opening", 0, 180, 5, 0, "°", make);
  const lambda = slider("Wavelength", 400, 700, 5, 550, "nm");
  const bright = slider("Exposure", 1, 10, 0.5, 5, "");
  const brush = slider("Brush size", 1, 12, 1, 4, "px");
  const rub = checkbox("Rub out instead of paint", false);

  function make() {
    if (painted) return;
    const c = Math.cos(spin.value * Math.PI / 180), s = Math.sin(spin.value * Math.PI / 180), w = width.value / 2;
    for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) {
      const p = x - N / 2 + 0.5, q = y - N / 2 + 0.5, u = p * c + q * s, v = -p * s + q * c;
      const slit = at => Math.abs(u - at) < w && Math.abs(v) < 24;
      let on = false;
      if (shape === "Slit") on = slit(0);
      if (shape === "Double slit") on = slit(-gap.value / 2) || slit(gap.value / 2);
      if (shape === "Grating") for (let k = 0; k < slits.value; k++) on = on || slit((k - (slits.value - 1) / 2) * gap.value);
      if (shape === "Circle") on = Math.hypot(u, v) < width.value;
      if (shape === "Cross") on = (Math.abs(u) < w && Math.abs(v) < 28) || (Math.abs(v) < w && Math.abs(u) < 28);
      mask[y * N + x] = on ? 1 : 0;
    }
    stale = true;
  }
  ["Slit", "Double slit", "Grating", "Circle", "Cross"].forEach(q => button(q, () => { shape = q; painted = false; make(); }));
  button("Blank, to paint", () => { mask.fill(0); painted = true; shape = "your drawing"; stale = true; });
  make();

  handle(() => [AX + side / 2, TOP + side / 2], (x, y) => {
    if (x > AX + side || x < AX || y < TOP || y > TOP + side) return;
    const px = (x - AX) / S, py = (y - TOP) / S, r = brush.value;
    for (let j = Math.floor(py - r); j <= py + r; j++) for (let i = Math.floor(px - r); i <= px + r; i++)
      if (i >= 0 && j >= 0 && i < N && j < N && Math.hypot(i + 0.5 - px, j + 0.5 - py) <= r) mask[j * N + i] = rub.value ? 0 : 1;
    painted = true; shape = "your drawing"; stale = true;
  }, side / 2 * 1.2, null, true);

  const open = () => mask.reduce((s, v) => s + v, 0) / (N * N);
  let centre = 0;
  challenge("Turn the pattern on its side by rotating the opening 90°", () => !painted && spin.value === 90 && shape !== "Circle");
  challenge("Paint your own opening", () => painted && open() > 0.01);
  challenge("Squeeze 80% of the light into the small central circle", () => open() > 0 && centre > 0.8);

  const make2 = () => { const c = document.createElement("canvas"); c.width = c.height = N; return c; };
  const left = make2(), right = make2(), li = left.getContext("2d"), ri = right.getContext("2d"), limg = li.createImageData(N, N), rimg = ri.createImageData(N, N);
  let peak = 1;
  start(() => {
    if (stale) {
      out = diffraction(mask, N); peak = Math.max(1e-9, ...out);
      let all = 0, mid = 0;
      for (let y = 0; y < N; y++) for (let x = 0; x < N; x++) { const v = out[y * N + x]; all += v; if (Math.hypot(x - N / 2, y - N / 2) <= 5) mid += v; }
      centre = all ? mid / all : 0;
      stale = false;
    }
    const probe = document.createElement("canvas").getContext("2d");
    probe.fillStyle = wavelengthColour(lambda.value); probe.fillRect(0, 0, 1, 1);
    const [r, g, b] = probe.getImageData(0, 0, 1, 1).data;
    for (let k = 0; k < N * N; k++) {
      const m = mask[k] ? 235 : 16; limg.data.set([m, m, mask[k] ? 235 : 28, 255], 4 * k);
      const v = Math.min(1, Math.log1p(out[k] / peak * 10 ** (bright.value / 2)) / Math.log1p(10 ** (bright.value / 2)));
      rimg.data.set([r * v, g * v, b * v, 255], 4 * k);
    }
    li.putImageData(limg, 0, 0); ri.putImageData(rimg, 0, 0);
    clear();
    ctx.imageSmoothingEnabled = false; ctx.drawImage(left, AX, TOP, side, side);
    const zoom = lambda.value / 550;
    ctx.imageSmoothingEnabled = true;
    ctx.save(); ctx.beginPath(); ctx.rect(BX, TOP, side, side); ctx.clip();
    ctx.drawImage(right, BX + side / 2 - side * zoom * (0.5 + 0.5 / N), TOP + side / 2 - side * zoom * (0.5 + 0.5 / N), side * zoom, side * zoom);
    ctx.restore();
    ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.strokeRect(AX, TOP, side, side); ctx.strokeRect(BX, TOP, side, side);
    ctx.strokeStyle = "rgba(255,255,255,0.5)"; ctx.beginPath(); ctx.arc(BX + side / 2, TOP + side / 2, 5.5 * S * zoom, 0, 2 * Math.PI); ctx.stroke();
    label("Opening: paint on it with the pointer", AX, 44, WHITE); label("Light on a distant screen", BX, 44, WHITE);
    label("Fourier transform", (AX + side + BX) / 2, 240, GREY, "center", 11);
    arrowLine(AX + side + 12, 258, BX - 12, 258, GREY, 2);
    const row = [];
    for (let x = 0; x < N; x++) row.push([BX + side / 2 + (x - N / 2) * S * zoom, 522 - 58 * out[N / 2 * N + x] / peak]);
    curve(row.filter(q => q[0] >= BX && q[0] <= BX + side), wavelengthColour(lambda.value), 2);
    label("brightness across the middle", BX, 474, GREY, "left", 12);
    readout("Opening", shape);
    readout("Area open", (100 * open()).toFixed(1) + "%");
    readout("Light in central circle", (100 * centre).toFixed(0) + "%");
    readout("Wavelength", lambda.value + " nm");
  });
}

if (typeof document !== "undefined") main();
