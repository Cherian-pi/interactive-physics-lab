const cSin = (a, b) => [Math.sin(a) * Math.cosh(b), Math.cos(a) * Math.sinh(b)];
const cCos = (a, b) => [Math.cos(a) * Math.cosh(b), -Math.sin(a) * Math.sinh(b)];
const cDiv = (p, q) => { const m = q[0] * q[0] + q[1] * q[1]; return [(p[0] * q[0] + p[1] * q[1]) / m, (p[1] * q[0] - p[0] * q[1]) / m]; };
const LOSS = 0.012;

function drivenWave(kind, f, v, L, x) {
  const k = 2 * Math.PI * f / v, d = kind === "closed" ? cCos(k * L, k * L * LOSS) : cSin(k * L, k * L * LOSS);
  const at = L - x, top = kind === "closed" ? cCos(k * at, k * at * LOSS) : cSin(k * at, k * at * LOSS);
  const side = kind === "closed" ? cSin(k * at, k * at * LOSS) : cCos(k * at, k * at * LOSS).map(q => -q);
  return { p: cDiv(top, d), s: cDiv(side, d) };
}

function loudness(kind, f, v, L) {
  const k = 2 * Math.PI * f / v, d = kind === "closed" ? cCos(k * L, k * L * LOSS) : cSin(k * L, k * L * LOSS);
  return 1 / Math.hypot(d[0], d[1]);
}

function harmonic(kind, n, v, L) { return kind === "closed" ? (2 * n - 1) * v / (4 * L) : n * v / (2 * L); }

function noteName(f) {
  const n = Math.round(12 * Math.log2(f / 440)), names = ["A", "A♯", "B", "C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯"];
  return names[((n % 12) + 12) % 12] + (4 + Math.floor((n + 9) / 12));
}

function main() {
  setSize(900, 560);
  let phase = 0, sound = null, tuned = false, amp = 0;
  const KIND = { "String": "string", "Pipe, open at both ends": "open", "Pipe, closed at one end": "closed" };
  const what = select("Instrument", Object.keys(KIND), () => { f.set(Math.min(1500, Math.round(harmonic(kind(), 1, v(), L.value)))); show(); });
  const f = slider("Frequency of the driver", 40, 1500, 1, 150, "Hz");
  const L = slider("Length", 0.3, 1, 0.01, 0.65, "m");
  const pull = slider("String tension", 10, 200, 1, 60, "N");
  const warm = slider("Air temperature", -20, 40, 1, 20, "°C");
  const nodes = checkbox("Mark the still points", true);
  const kind = () => KIND[what.value];
  const v = () => kind() === "string" ? Math.sqrt(pull.value / 0.001) : 331.3 * Math.sqrt(1 + warm.value / 273.15);
  const show = () => { pull.show(kind() === "string"); warm.show(kind() !== "string"); };
  show();
  [1, 2, 3, 4].forEach(n => button("Resonance " + n, () => f.set(Math.min(1500, Math.round(harmonic(kind(), n, v(), L.value))))));
  addPlayButton();
  button("Turn sound on", b => {
    if (sound) { sound.context.close(); sound = null; b.textContent = "Turn sound on"; return; }
    const context = new (window.AudioContext || window.webkitAudioContext)(), tone = context.createOscillator(), gain = context.createGain();
    gain.gain.value = 0; tone.connect(gain); gain.connect(context.destination); tone.start();
    sound = { context, tone, gain }; b.textContent = "Turn sound off";
  });
  const X0 = 80, SPAN = 720, Y = 165;
  handle(() => [X0 + L.value * SPAN, Y], x => L.set(Math.round((x - X0) / SPAN * 100) / 100), 34);
  const PX = 60, PW = 800, fx = q => PX + (q - 40) / 1460 * PW;
  handle(() => [fx(f.value), 372], x => f.set(Math.round(40 + (x - PX) / PW * 1460)), 28);
  const order = () => { const n = kind() === "closed" ? (f.value * 4 * L.value / v() + 1) / 2 : f.value * 2 * L.value / v(), r = Math.max(1, Math.round(n)); return { r, near: Math.abs(f.value / harmonic(kind(), r, v(), L.value) - 1) < 0.012 }; };
  challenge("Make the string vibrate in four loops", () => kind() === "string" && order().near && order().r === 4);
  challenge("Tune the string's lowest note to concert A, 440 Hz (±3 Hz)", () => tuned);
  challenge("In a closed pipe, find the resonance at five times the lowest note", () => kind() === "closed" && order().near && order().r === 3);

  start(dt => {
    const k = kind(), c = v(), o = order(), f1 = harmonic(k, 1, c, L.value), loud = loudness(k, f.value, c, L.value);
    phase += dt * 5; amp += (Math.min(1, loud / 16) - amp) * Math.min(1, dt * 6 + (dt ? 0 : 1));
    tuned = tuned || (k === "string" && o.near && o.r === 1 && Math.abs(f1 - 440) <= 3);
    clear();
    label("Drag the end to change the length, and the marker on the graph to change the note", 16, 26, WHITE);
    const x1 = X0 + L.value * SPAN, M = 160, wave = [], norm = loud / Math.max(0.001, Math.min(1, loud / 16));
    for (let i = 0; i <= M; i++) wave.push(drivenWave(k, f.value, c, L.value, L.value * i / M));
    const now = q => (q[0] * Math.cos(phase) + q[1] * Math.sin(phase)) / norm;
    const size = q => Math.hypot(q[0], q[1]) / norm;
    if (k === "string") {
      const X = i => X0 + i / M * (x1 - X0);
      curve(wave.map((w, i) => [X(i), Y - 72 * size(w.p)]), "#2a4a63", 1.5); curve(wave.map((w, i) => [X(i), Y + 72 * size(w.p)]), "#2a4a63", 1.5);
      curve(wave.map((w, i) => [X(i), Y - 72 * now(w.p)]), BLUE, 4);
      ctx.fillStyle = "#56607c"; ctx.fillRect(X0 - 28, Y - 34, 22, 68); label("driver", X0 - 17, Y + 54, GREY, "center", 12);
      line(x1, Y - 40, x1, Y + 40, "#56607c", 8);
    } else {
      for (let i = 0; i < M; i++) { const q = now(wave[i].p); ctx.fillStyle = q > 0 ? "rgba(255,107,107," + Math.min(0.75, 0.75 * q) + ")" : "rgba(76,201,240," + Math.min(0.75, -0.75 * q) + ")"; ctx.fillRect(X0 + i / M * (x1 - X0), Y - 55, (x1 - X0) / M + 1, 110); }
      for (let i = 0; i < 46; i++) for (let j = 0; j < 5; j++) {
        const u = (i + 0.5 + 0.3 * Math.sin(7 * i + 3 * j)) / 46, w = wave[Math.round(u * M)];
        dot(X0 + u * (x1 - X0) + 15 * now(w.s), Y - 42 + 21 * j, 2.4, WHITE);
      }
      line(X0, Y - 57, x1, Y - 57, "#7d89a8", 5); line(X0, Y + 57, x1, Y + 57, "#7d89a8", 5);
      if (k === "closed") line(x1, Y - 59, x1, Y + 59, "#7d89a8", 8);
      ctx.fillStyle = "#56607c"; ctx.beginPath(); ctx.moveTo(X0 - 40, Y - 16); ctx.lineTo(X0 - 26, Y - 16); ctx.lineTo(X0 - 10, Y - 38); ctx.lineTo(X0 - 10, Y + 38); ctx.lineTo(X0 - 26, Y + 16); ctx.lineTo(X0 - 40, Y + 16); ctx.fill();
      label("red: squeezed air    blue: stretched air    dots: how the air moves", X0, Y + 84, GREY, "left", 12);
    }
    if (nodes.value && o.near) for (let i = 1; i < M; i++) {
      const a = k === "string" ? size(wave[i].p) : size(wave[i].s), b = k === "string" ? size(wave[i - 1].p) : size(wave[i - 1].s), e = k === "string" ? size(wave[i + 1].p) : size(wave[i + 1].s);
      if (a < b && a <= e && a < 0.25) dot(X0 + i / M * (x1 - X0), k === "string" ? Y : Y + 57, 6, GOLD);
    }
    grip(x1, Y, GREEN);
    label((L.value * 100).toFixed(0) + " cm", (X0 + x1) / 2, Y - 88, GREY, "center", 13);
    const g = plot(PX, 300, PW, 145, "How strongly it responds to each frequency", [40, 1500], [0, 1.1], "Hz"), pts = [];
    for (let q = 40; q <= 1500; q += 2) pts.push([q, Math.min(1, loudness(k, q, c, L.value) / 28)]);
    g.draw(pts, GOLD, 2);
    for (let n = 1; n < 40; n++) { const q = harmonic(k, n, c, L.value); if (q > 1500) break; label(n === 1 ? "f₁" : (k === "closed" ? 2 * n - 1 : n) + "f₁", fx(q), 478, GREY, "center", 12); }
    line(fx(f.value), 300, fx(f.value), 445, GREEN, 2); grip(fx(f.value), 372, GREEN);
    label(o.near ? "Resonance: " + (k === "string" ? o.r + (o.r > 1 ? " loops" : " loop") : (k === "closed" ? 2 * o.r - 1 : o.r) + (o.r > 1 ? " times" : " time") + " the lowest note") : "Not in tune with the " + (k === "string" ? "string" : "pipe") + ", so the wave stays small", 60, 520, o.near ? GREEN : GREY, "left", 17);
    if (sound) { sound.tone.frequency.setTargetAtTime(f.value, sound.context.currentTime, 0.02); sound.gain.gain.setTargetAtTime(playing ? 0.01 + 0.14 * amp : 0, sound.context.currentTime, 0.05); }
    readout("Wave speed", c.toFixed(0) + " m/s");
    readout("Wavelength", (100 * c / f.value).toFixed(0) + " cm");
    readout("Lowest note f₁", f1.toFixed(0) + " Hz (" + noteName(f1) + ")");
    readout("Driver", f.value + " Hz (" + noteName(f.value) + ")");
  });
}

if (typeof document !== "undefined") main();
