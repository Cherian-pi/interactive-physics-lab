function waveAt(sources, x, y, k, wt, fade) {
  let re = 0, im = 0;
  for (const s of sources) {
    const r = Math.hypot(x - s.x, y - s.y);
    const a = fade ? 1 / Math.sqrt(Math.max(1, r / 20)) : 1;
    re += a * Math.cos(k * r + s.phase);
    im += a * Math.sin(k * r + s.phase);
  }
  return { now: re * Math.cos(wt) + im * Math.sin(wt), amplitude: Math.hypot(re, im) };
}

function main() {
  setSize(900, 560);
  const cell = 4, cm = 20, tankH = 440;
  let wt = 0, sources = [], history = [], stale = true;
  const probe = { x: 640, y: 200 };

  const count = slider("Number of sources", 1, 6, 1, 2, "", v => { place(v); });
  const wavelength = slider("Wavelength λ", 1, 6, 0.1, 2.5, "cm", () => { stale = true; });
  const shift = slider("Phase step between sources", 0, 360, 5, 0, "°", () => { setPhases(); });
  const speed = slider("Playback speed", 0.1, 2, 0.1, 0.8, "×");
  const view = select("Show", ["Water surface", "Average intensity"], () => { stale = true; });
  const fade = checkbox("Waves weaken with distance", true, () => { stale = true; });

  function place(n) {
    sources = [];
    for (let k = 0; k < n; k++) sources.push({ x: 220, y: tankH / 2 + (k - (n - 1) / 2) * 100 * 2 / Math.max(2, n), phase: 0 });
    setPhases();
  }
  function setPhases() {
    sources.forEach((s, k) => { s.phase = -k * shift.value * Math.PI / 180; });
    stale = true;
  }
  place(2);

  addPlayButton();
  button("⟲ Reset sources", () => { place(count.value); });
  for (let k = 0; k < 6; k++) {
    handle(() => sources[k] ? [sources[k].x, sources[k].y] : null,
      (x, y) => { sources[k].x = x; sources[k].y = Math.min(tankH, y); stale = true; });
  }
  handle(() => [probe.x, probe.y], (x, y) => { probe.x = x; probe.y = Math.min(tankH, y); });

  const k = () => 2 * Math.PI / (wavelength.value * cm);
  const path = () => sources.length < 2 ? 0 :
    (Math.hypot(probe.x - sources[1].x, probe.y - sources[1].y) - Math.hypot(probe.x - sources[0].x, probe.y - sources[0].y)) / (wavelength.value * cm);
  const biggest = () => sources.reduce((sum, s) => sum + waveAt([s], probe.x, probe.y, k(), 0, fade.value).amplitude, 0);
  const strength = () => waveAt(sources, probe.x, probe.y, k(), 0, fade.value).amplitude / biggest();

  challenge("With two sources, park the probe on a quiet spot (under 5% of maximum)", () => sources.length === 2 && strength() < 0.05);
  challenge("Find a loud spot where the path difference is at least 2 wavelengths",
    () => sources.length === 2 && Math.abs(path()) > 1.95 && strength() > 0.97);
  challenge("Steer a beam: use 5 or more sources with a phase step that is not zero", () => sources.length >= 5 && shift.value > 0 && shift.value < 360);

  const nx = 900 / cell, ny = tankH / cell;
  const small = document.createElement("canvas");
  small.width = nx; small.height = ny;
  const sctx = small.getContext("2d");
  const image = sctx.createImageData(nx, ny);
  const re = new Float32Array(nx * ny), im = new Float32Array(nx * ny);

  function buildField() {
    re.fill(0); im.fill(0);
    for (const s of sources) {
      for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
        const r = Math.hypot((i + 0.5) * cell - s.x, (j + 0.5) * cell - s.y);
        const a = fade.value ? 1 / Math.sqrt(Math.max(1, r / 20)) : 1;
        re[j * nx + i] += a * Math.cos(k() * r + s.phase);
        im[j * nx + i] += a * Math.sin(k() * r + s.phase);
      }
    }
    stale = false;
  }

  function drawField() {
    if (stale) buildField();
    const c = Math.cos(wt), s = Math.sin(wt), average = view.value === "Average intensity";
    const gain = (fade.value ? 2.6 : 1) / sources.length;
    for (let n = 0; n < re.length; n++) {
      let r, g, b;
      if (average) {
        const v = Math.min(1, (re[n] * re[n] + im[n] * im[n]) * gain * gain);
        r = 255 * v; g = 200 * v; b = 25 + 80 * v;
      } else {
        const v = Math.max(-1, Math.min(1, (re[n] * c + im[n] * s) * gain));
        r = 16 + (v > 0 ? 190 * v : 8 * v); g = 62 + (v > 0 ? 180 * v : 50 * v); b = 110 + (v > 0 ? 145 * v : 75 * v);
      }
      image.data[4 * n] = r; image.data[4 * n + 1] = g; image.data[4 * n + 2] = b; image.data[4 * n + 3] = 255;
    }
    sctx.putImageData(image, 0, 0);
    ctx.drawImage(small, 0, 0, 900, tankH);
  }

  start(dt => {
    wt += 2 * Math.PI * dt * speed.value;
    clear();
    drawField();
    sources.forEach((s, n) => {
      if (n < 2 && sources.length === 2) line(s.x, s.y, probe.x, probe.y, "rgba(255,255,255,0.6)", 1.5, [6, 5]);
    });
    sources.forEach((s, n) => { grip(s.x, s.y, GOLD); label("S" + (n + 1), s.x - 18, s.y + 5, WHITE, "right"); });
    grip(probe.x, probe.y, RED);
    label("probe", probe.x + 17, probe.y + 5, WHITE);

    const now = waveAt(sources, probe.x, probe.y, k(), wt, fade.value).now / biggest();
    if (dt) { history.push(now); if (history.length > 300) history.shift(); }
    line(0, 500, 900, 500, "#262b3d", 1);
    curve(history.map((v, n) => [120 + n * 2.6, 500 - v * 48]), RED, 2);
    label("Probe signal", 12, 505, WHITE);

    readout("Path difference S2 − S1", sources.length === 2 ? path().toFixed(2) + " λ" : "two sources only");
    readout("Amplitude at probe", (100 * strength()).toFixed(0) + "% of maximum");
    if (sources.length > 1) readout("Spacing S1 to S2", (Math.hypot(sources[0].x - sources[1].x, sources[0].y - sources[1].y) / cm).toFixed(1) + " cm");
  });
}

if (typeof document !== "undefined") main();
