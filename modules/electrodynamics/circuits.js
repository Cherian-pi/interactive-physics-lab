function impedance(R, L, C, f) {
  const w = 2 * Math.PI * f;
  const X = w * L - 1 / (w * C);
  return { Z: Math.hypot(R, X), phase: Math.atan2(X, R) };
}

function circuitStep(s, dt, R, L, C, source) {
  const f = (t, q, i) => [i, (source(t) - R * i - q / C) / L];
  const a = f(s.t, s.q, s.i);
  const b = f(s.t + dt / 2, s.q + dt * a[0] / 2, s.i + dt * a[1] / 2);
  const c = f(s.t + dt / 2, s.q + dt * b[0] / 2, s.i + dt * b[1] / 2);
  const d = f(s.t + dt, s.q + dt * c[0], s.i + dt * c[1]);
  s.q += dt * (a[0] + 2 * b[0] + 2 * c[0] + d[0]) / 6;
  s.i += dt * (a[1] + 2 * b[1] + 2 * c[1] + d[1]) / 6;
  s.t += dt;
}

function main() {
  setSize(900, 600);
  const state = { t: 0, q: 0, i: 0 };
  let trace = [], closed = true, untilSample = 0;

  const kind = select("Source", ["AC supply", "Battery and switch"], reset);
  const V0 = slider("Source voltage V₀", 1, 20, 0.5, 10, "V");
  const freq = slider("Frequency f", 5, 200, 0.5, 90, "Hz");
  const R = slider("Resistance R", 1, 200, 1, 20, "Ω");
  const L = slider("Inductance L", 10, 500, 5, 200, "mH");
  const C = slider("Capacitance C", 5, 200, 1, 50, "µF");
  const slow = slider("Playback", 5, 100, 5, 25, "ms per s");

  addPlayButton();
  button("⟲ Reset", reset);
  const switchButton = button("Move switch to discharge", () => {
    closed = !closed;
    switchButton.textContent = closed ? "Move switch to discharge" : "Move switch to battery";
  });

  function reset() {
    Object.assign(state, { t: 0, q: 0, i: 0 });
    trace = [];
    untilSample = 0;
    closed = true;
    switchButton.textContent = "Move switch to discharge";
  }

  const ac = () => kind.value === "AC supply";
  const source = t => ac() ? V0.value * Math.sin(2 * Math.PI * freq.value * t) : (closed ? V0.value : 0);
  const f0 = () => 1 / (2 * Math.PI * Math.sqrt(L.value * 1e-3 * C.value * 1e-6));
  const quality = () => Math.sqrt(L.value * 1e-3 / (C.value * 1e-6)) / R.value;
  const phase = () => impedance(R.value, L.value * 1e-3, C.value * 1e-6, freq.value).phase * 180 / Math.PI;

  const G = { x: 520, y: 360, w: 350, h: 195 };
  const fx = f => G.x + (f - 5) / 195 * G.w;
  const amplitude = f => V0.value / impedance(R.value, L.value * 1e-3, C.value * 1e-6, f).Z;
  const gy = I => G.y + G.h - I / (V0.value / R.value) * G.h * 0.92;
  handle(() => ac() ? [fx(freq.value), gy(amplitude(freq.value))] : null,
    x => freq.set(5 + (x - G.x) / G.w * 195), 30);

  challenge("Tune the supply to within 1 Hz of resonance", () => ac() && Math.abs(freq.value - f0()) < 1);
  challenge("Build a sharp circuit with Q above 5", () => quality() > 5);
  challenge("Make the current lead the voltage by more than 45°", () => ac() && phase() < -45);
  challenge("On battery, ring the capacitor above 1.5 V₀", () => !ac() && state.q / (C.value * 1e-6) > 1.5 * V0.value);

  function drawCircuit() {
    const x1 = 90, x2 = 810, y1 = 60, y2 = 250;
    const Rv = R.value * state.i, Cv = state.q / (C.value * 1e-6);
    const Lv = source(state.t) - Rv - Cv;
    line(x1, y1, 270, y1, GREY, 2); line(370, y1, 540, y1, GREY, 2); line(660, y1, x2, y1, GREY, 2);
    line(x2, y1, x2, 145, GREY, 2); line(x2, 165, x2, y2, GREY, 2); line(x2, y2, x1, y2, GREY, 2);
    line(x1, y2, x1, 180, GREY, 2); line(x1, 130, x1, y1, GREY, 2);

    const zig = [[270, y1]];
    for (let k = 0; k < 8; k++) zig.push([276 + k * 12.5, y1 + (k % 2 ? 12 : -12)]);
    zig.push([370, y1]);
    curve(zig, GOLD, 3);
    ctx.strokeStyle = VIOLET; ctx.lineWidth = 3; ctx.beginPath();
    for (let k = 0; k < 6; k++) ctx.arc(550 + k * 20, y1, 10, Math.PI, 0);
    ctx.stroke();
    line(x2 - 28, 145, x2 + 28, 145, BLUE, 4); line(x2 - 28, 165, x2 + 28, 165, BLUE, 4);

    const charge = Math.min(6, Math.round(Math.abs(Cv) / V0.value * 4));
    for (let k = 0; k < charge; k++) {
      const x = x2 + (k - (charge - 1) / 2) * 9;
      label(Cv > 0 ? "+" : "−", x, 140, Cv > 0 ? RED : BLUE, "center", 13);
      label(Cv > 0 ? "−" : "+", x, 181, Cv > 0 ? BLUE : RED, "center", 13);
    }

    ctx.strokeStyle = GREEN; ctx.lineWidth = 2.5;
    ctx.beginPath(); ctx.arc(x1, 155, 25, 0, 2 * Math.PI); ctx.stroke();
    label(ac() ? "~" : (closed ? "+ −" : "0 V"), x1, 160, GREEN, "center", 16);

    const top = x2 - x1, side = y2 - y1, around = 2 * (top + side), n = 44;
    const shift = state.q / (C.value * 1e-6 * V0.value) * 45;
    for (let k = 0; k < n; k++) {
      let d = (((k * around / n + shift) % around) + around) % around;
      let p;
      if (d < top) p = [x1 + d, y1];
      else if (d < top + side) p = [x2, y1 + d - top];
      else if (d < 2 * top + side) p = [x2 - (d - top - side), y2];
      else p = [x1, y2 - (d - 2 * top - side)];
      const inCapacitor = p[0] === x2 && p[1] > 143 && p[1] < 167;
      if (!inCapacitor) dot(p[0], p[1], 3.5, WHITE);
    }
    label("V_R = " + Rv.toFixed(1) + " V", 320, 100, GOLD, "center");
    label("V_L = " + Lv.toFixed(1) + " V", 600, 100, VIOLET, "center");
    label("V_C = " + Cv.toFixed(1) + " V", 770, 160, BLUE, "right");
    label("V = " + source(state.t).toFixed(1) + " V", 128, 160, GREEN);
  }

  function drawScope() {
    const x = 50, y = 360, w = 410, h = 195, span = 100e-3;
    const top = Math.max(V0.value * 1.2, ...trace.map(p => Math.max(Math.abs(p[1]), Math.abs(p[2]), Math.abs(p[3]))));
    ctx.strokeStyle = "#262b3d"; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
    line(x, y + h / 2, x + w, y + h / 2, "#262b3d", 1);
    const t0 = Math.max(0, state.t - span);
    [[1, GREEN], [2, GOLD], [3, BLUE]].forEach(([k, colour]) =>
      curve(trace.map(p => [x + (p[0] - t0) / span * w, y + h / 2 - p[k] / top * h / 2]), colour, 2));
    label("Oscilloscope, last 100 ms", x, y - 28, WHITE);
    label("source", x, y - 9, GREEN, "left", 13);
    label("resistor", x + 55, y - 9, GOLD, "left", 13);
    label("capacitor", x + 115, y - 9, BLUE, "left", 13);
    label("±" + top.toFixed(0) + " V", x + w, y - 9, GREY, "right", 13);
  }

  function drawResonance() {
    label("Current amplitude against frequency", G.x, G.y - 28, WHITE);
    label(ac() ? "drag the marker along the curve" : "AC supply only", G.x, G.y - 9, GREY, "left", 13);
    ctx.strokeStyle = "#262b3d"; ctx.lineWidth = 1; ctx.strokeRect(G.x, G.y, G.w, G.h);
    const pts = [];
    for (let f = 5; f <= 200; f += 0.5) pts.push([fx(f), gy(amplitude(f))]);
    curve(pts, ac() ? GOLD : "#3a4056", 2);
    if (f0() < 200) {
      line(fx(f0()), G.y, fx(f0()), G.y + G.h, GREY, 1, [4, 4]);
      label("f₀", fx(f0()) + 5, G.y + G.h - 6, GREY, "left", 13);
    }
    label("5 Hz", G.x, G.y + G.h + 18, GREY, "left", 13);
    label("200 Hz", G.x + G.w, G.y + G.h + 18, GREY, "right", 13);
    if (ac()) grip(fx(freq.value), gy(amplitude(freq.value)), GOLD);
  }

  start(dt => {
    const h = 1e-5, steps = Math.round(dt * slow.value * 1e-3 / h);
    for (let k = 0; k < steps; k++) {
      circuitStep(state, h, R.value, L.value * 1e-3, C.value * 1e-6, source);
      if (--untilSample <= 0) {
        trace.push([state.t, source(state.t), R.value * state.i, state.q / (C.value * 1e-6)]);
        untilSample = 20;
      }
    }
    while (trace.length && trace[0][0] < state.t - 100e-3) trace.shift();
    switchButton.style.display = ac() ? "none" : "";
    freq.show(ac());
    clear();
    drawCircuit();
    drawScope();
    drawResonance();
    readout("Resonance f₀", f0().toFixed(1) + " Hz");
    readout("Quality factor Q", quality().toFixed(2));
    readout("Current now", (state.i * 1000).toFixed(0) + " mA");
    readout("Phase of V ahead of I", ac() ? phase().toFixed(0) + "°" : "not AC");
  });
}

if (typeof document !== "undefined") main();
