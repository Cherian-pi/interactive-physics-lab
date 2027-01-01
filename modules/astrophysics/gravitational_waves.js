const SUN_S = 4.925491e-6, LIGHT = 299792458, MPC = 3.085678e22;

function binary(m1, m2) {
  const M = m1 + m2, eta = m1 * m2 / (M * M), chirp = M * Math.pow(eta, 0.6), black = M > 3.2;
  const spin = 2 * Math.sqrt(3) * eta - 3.871 * eta * eta + 4.028 * eta ** 3, Mf = M * (1 - 0.2 * eta);
  const fRing = (1.5251 - 1.1568 * Math.pow(1 - spin, 0.1292)) / (2 * Math.PI * Mf * SUN_S), Q = 0.7 + 1.4187 * Math.pow(1 - spin, -0.499);
  const fJoin = black ? 0.55 * fRing : 1500, k = Math.pow(5 / 256, 0.375) / Math.PI * Math.pow(chirp * SUN_S, -0.625), tauJoin = Math.pow(fJoin / k, -8 / 3);
  return { M, eta, chirp, black, spin, fRing, fJoin, k, tauJoin, decay: black ? Q / (Math.PI * fRing) : 0.0006 };
}

function waveAt(b, t) {
  if (t < 0) { const tau = b.tauJoin - t; return { f: b.k * Math.pow(tau, -0.375), phase: -2 * Math.PI * 1.6 * b.k * (Math.pow(tau, 0.625) - Math.pow(b.tauJoin, 0.625)), amp: Math.pow(tau / b.tauJoin, -0.25) }; }
  const f1 = b.black ? b.fRing : b.fJoin, rise = b.decay * 0.6;
  return { f: f1 - (f1 - b.fJoin) * Math.exp(-t / rise), phase: 2 * Math.PI * (f1 * t - (f1 - b.fJoin) * rise * (1 - Math.exp(-t / rise))), amp: 1 / Math.cosh(t / b.decay) };
}

const strainAt = (b, f, mpc) => 4 * Math.pow(b.chirp * SUN_S * LIGHT, 5 / 3) * Math.pow(Math.PI * f / LIGHT, 2 / 3) / (mpc * MPC);
const timeFrom = (b, f) => Math.pow(f / b.k, -8 / 3) - b.tauJoin;
const cyclesFrom = (b, f) => 1.6 * b.k * (Math.pow(Math.pow(f / b.k, -8 / 3), 0.625) - Math.pow(b.tauJoin, 0.625));
const gapAt = (b, f) => Math.cbrt(b.M * SUN_S / (Math.PI * f) ** 2) * LIGHT / 1000;

function matchOf(a, b, from) {
  let xy = 0, xz = 0, xx = 0, yy = 0; const d = 0.0004;
  for (let t = -from; t < 0.03; t += d) { const p = waveAt(a, t), q = waveAt(b, t), x = p.amp * Math.cos(p.phase), y = q.amp * Math.cos(q.phase), z = q.amp * Math.sin(q.phase); xy += x * y; xz += x * z; xx += x * x; yy += q.amp * q.amp / 2; }
  return Math.hypot(xy, xz) / Math.sqrt(xx * yy);
}

function main() {
  setSize(900, 580);
  let t = -0.6, secret = null, noise = [], match = 0, solved = false, sound = null, b, wait = 0;
  const m1 = slider("First mass", 1, 80, 0.1, 36, "Suns", change), m2 = slider("Second mass", 1, 80, 0.1, 29, "Suns", change);
  const far = slider("Distance", 20, 3000, 10, 410, "Mpc");
  const speed = slider("Playback, 10ˣ of real time, x =", -2.5, 0, 0.1, -1.3, "");
  const window0 = slider("Seconds shown before the merger", 0.1, 1, 0.05, 0.4, "s", restart);
  addPlayButton();
  button("Again", () => { restart(); play(true); });
  button("GW150914: black holes", () => { m1.set(36); m2.set(29); far.set(410); change(); });
  button("GW170817: neutron stars", () => { m1.set(1.5); m2.set(1.3); far.set(40); change(); });
  button("Hear it", hear);
  button("Mystery signal", () => { const q = 0.6 + 0.4 * Math.random(), M = 14 + 26 * Math.random(); secret = binary(M, M * q); solved = false; noise = [...Array(1400)].map(() => 0.32 * (Math.random() + Math.random() + Math.random() - 1.5)); window0.set(0.3); change(); });
  function change() { b = binary(m1.value, m2.value); restart(); match = secret ? matchOf(secret, b, 0.3) : 0; if (match > 0.95) solved = true; }
  function restart() { t = -window0.value; wait = 0; }
  change();
  function hear() {
    if (sound) { sound.close(); sound = null; }
    sound = new (window.AudioContext || window.webkitAudioContext)();
    const long = Math.min(6, Math.max(1, timeFrom(b, 25))), n = Math.floor((long + 0.15) * sound.sampleRate), buffer = sound.createBuffer(1, n, sound.sampleRate), d = buffer.getChannelData(0), node = sound.createBufferSource();
    for (let i = 0; i < n; i++) { const s = i / sound.sampleRate - long, w = waveAt(b, s); d[i] = 0.6 * w.amp * Math.sin(w.phase) * Math.min(1, i / 3000); }
    node.buffer = buffer; node.connect(sound.destination); node.start();
  }
  const NP = 150, picture = document.createElement("canvas"); picture.width = picture.height = NP; const image = picture.getContext("2d").createImageData(NP, NP);
  const peak = () => strainAt(b, b.fJoin, far.value);
  challenge("Match the mystery signal (95% or better)", () => solved);
  challenge("Make a wave with a strain of 10⁻²¹ from at least 1500 Mpc away", () => far.value >= 1500 && peak() >= 1e-21);
  challenge("Find a pair that stays in LIGO's hearing for over 1000 waves (above 30 Hz)", () => cyclesFrom(b, 30) > 1000);

  start(dt => {
    const end = b.black ? Math.max(0.03, 6 * b.decay) : 0.02;
    t += dt * Math.pow(10, speed.value); if (t > end) { t = end; wait += dt; if (wait > 1.2) restart(); }
    const w = waveAt(b, t), gap = t < 0 ? gapAt(b, w.f) : 0, g0 = gapAt(b, b.fJoin);
    clear();
    label("The orbit, and the ripples it makes in space", 16, 26, WHITE);
    for (let j = 0; j < NP; j++) for (let i = 0; i < NP; i++) {
      const x = i - NP / 2 + 0.5, y = j - NP / 2 + 0.5, r = Math.hypot(x, y), q = 4 * (j * NP + i), back = waveAt(b, t - Math.max(0, r - 10) * 0.00035 * Math.max(1, b.M / 65) * (b.black ? 1 : 0.4));
      const v = r < 13 ? 0 : back.amp * Math.cos(2 * Math.atan2(y, x) - back.phase) * Math.min(1, (r - 13) / 6) * Math.pow(20 / Math.max(20, r), 0.6), s = Math.max(-1, Math.min(1, 1.3 * v));
      image.data[q] = 8 + (s > 0 ? 200 * s : 30 * -s); image.data[q + 1] = 11 + (s > 0 ? 140 * s : 130 * -s); image.data[q + 2] = 22 + (s > 0 ? 50 * s : 200 * -s); image.data[q + 3] = 255;
    }
    picture.getContext("2d").putImageData(image, 0, 0); ctx.imageSmoothingEnabled = true; ctx.drawImage(picture, 16, 42, 290, 290);
    const cx = 161, cy = 187, a = w.phase / 2, sep = t < 0 ? 12 + 22 * Math.min(1.35, (gap - g0) / g0 / 3) : 0, r1 = 4 + 7 * Math.cbrt(m1.value / Math.max(m1.value, m2.value)), r2 = 4 + 7 * Math.cbrt(m2.value / Math.max(m1.value, m2.value)), skin = b.black ? "#000000" : "#bcd4ff";
    const put = (x, y, r) => { dot(x, y, r, skin); ctx.strokeStyle = WHITE; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); };
    if (t < 0) { const u = m2.value / b.M, v = m1.value / b.M; put(cx + 2 * sep * u * Math.cos(a), cy + 2 * sep * u * Math.sin(a), r1); put(cx - 2 * sep * v * Math.cos(a), cy - 2 * sep * v * Math.sin(a), r2); } else put(cx, cy, 15);

    label("What it does to a ring of floating beads", 340, 26, WHITE);
    const s = w.amp * Math.cos(w.phase) * 0.28; for (let i = 0; i < 28; i++) { const q = i / 28 * 2 * Math.PI; dot(460 + 85 * (1 + s) * Math.cos(q), 187 + 85 * (1 - s) * Math.sin(q), 4, GOLD); }
    line(460, 187, 460 + 85 * (1 + s), 187, BLUE, 3); line(460, 187, 460, 187 - 85 * (1 - s), RED, 3); dot(460, 187, 5, WHITE);
    label("hugely exaggerated", 460, 326, GREY, "center", 12);
    const F = plot(620, 78, 255, 215, "Pitch of the wave", [-window0.value, end], [0, b.black ? b.fRing * 1.15 : 1700], "s", "Hz"), line1 = [];
    for (let i = 0; i <= 160; i++) { const q = -window0.value + (end + window0.value) * i / 160; line1.push([q, waveAt(b, q).f]); }
    F.draw(line1, "#5a4a20", 2); F.draw(line1.filter(q => q[0] <= t), GOLD, 3); dot(F.X(t), F.Y(w.f), 5, WHITE);

    const top = secret ? 1.5 : 1.15, H = plot(60, 385, 815, 140, secret ? "Detector signal, and your guess on top" : "Signal in the detector (strain)", [-window0.value, end], [-top, top], "s"), wave = [], hidden = [], n = 1400;
    for (let i = 0; i < n; i++) { const q = -window0.value + (end + window0.value) * i / (n - 1), p = waveAt(b, q); wave.push([q, p.amp * Math.cos(p.phase)]); if (secret) { const z = waveAt(secret, q); hidden.push([q, z.amp * Math.cos(z.phase) + noise[i]]); } }
    if (secret) { H.draw(hidden, "#6f7a99", 1.3); H.draw(wave, GOLD, 2); label((solved ? "Found it! The chirp mass is " + secret.chirp.toFixed(1) + " Suns. " : "") + "Match " + (100 * match).toFixed(0) + "%", 868, 405, solved ? GREEN : GOLD, "right", 15); }
    else { H.draw(wave, "#5a4a20", 1.5); H.draw(wave.filter(q => q[0] <= t), GOLD, 2); }
    line(H.X(t), 385, H.X(t), 525, "rgba(255,255,255,0.5)", 1);
    label("0 is the moment they " + (b.black ? "merge" : "touch") + ".  Orbits shown " + (1 / Math.pow(10, speed.value)).toFixed(0) + " times slower than real life.", 60, 563, GREY, "left", 12);
    readout("Chirp mass", b.chirp.toFixed(1) + " Suns");
    readout("Strongest strain", peak().toExponential(1));
    readout("LIGO's 4 km arms change by", (peak() * 4e3 / 1.7e-15).toPrecision(2) + " × a proton");
    readout("Wave now", w.f.toFixed(0) + " Hz");
    readout("Distance apart", t < 0 ? gap.toFixed(0) + " km" : "merged");
    readout("Heard above 30 Hz for", timeFrom(b, 30) > 0 ? (timeFrom(b, 30) < 1 ? timeFrom(b, 30).toFixed(2) : timeFrom(b, 30).toFixed(0)) + " s" : "ringing only");
  });
}

if (typeof document !== "undefined") main();
