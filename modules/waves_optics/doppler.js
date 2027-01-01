function heardFrequency(f, M, along, across) {
  const D = M * M * across * across, root = along * along + (1 - M * M) * across * across;
  if (M < 1) {
    const delay = (M * along + Math.sqrt(root)) / (1 - M * M), cos = (along + M * delay) / delay;
    return f / (1 - M * cos);
  }
  if (along > 0 || root < 0) return 0;
  if (M === 1) { const delay = -(along * along + across * across) / (2 * along); return f / (1 - (along + delay) / delay); }
  const delay = (M * along + Math.sqrt(root)) / (1 - M * M), cos = (along + M * delay) / delay;
  return f / Math.abs(1 - M * cos);
}

function main() {
  setSize(900, 560);
  const C = 170, H0 = 430;
  let x = -40, y = 200, fronts = [], since = 0, t = 0, trace = [], boom = 0, sound = null, heardBoom = false;
  const observer = { x: 520, y: 330 };
  const speed = slider("Speed of the source", 0, 680, 5, 120, "m/s", restart);
  const f = slider("Emitted frequency", 100, 1000, 10, 440, "Hz");
  const rate = slider("Playback speed", 0.2, 2, 0.1, 1, "×");
  const loop = checkbox("Repeat the fly-past", true);
  const M = () => speed.value / 340;
  function restart() { x = speed.value ? -40 : 450; fronts = []; since = 1; trace = []; t = 0; boom = 0; heardBoom = false; }
  restart();
  addPlayButton();
  button("Fly past again", () => { restart(); play(true); });
  button("Ambulance", () => { speed.set(30); f.set(700); restart(); play(true); });
  button("Jet at Mach 1.5", () => { speed.set(510); f.set(300); restart(); play(true); });
  button("Turn sound on", b => {
    if (sound) { sound.context.close(); sound = null; b.textContent = "Turn sound on"; return; }
    const context = new (window.AudioContext || window.webkitAudioContext)(), tone = context.createOscillator(), gain = context.createGain();
    gain.gain.value = 0; tone.connect(gain); gain.connect(context.destination); tone.start();
    sound = { context, tone, gain }; b.textContent = "Turn sound off";
  });

  handle(() => [observer.x, observer.y], (a, b) => { observer.x = a; observer.y = Math.max(20, Math.min(H0 - 25, b)); trace = []; }, 30);
  handle(() => [x, y], (a, b) => { x = a; y = Math.max(20, Math.min(H0 - 20, b)); fronts = []; trace = []; heardBoom = false; }, 26);
  const heard = () => heardFrequency(f.value, M(), observer.x - x, observer.y - y);
  const audible = () => speed.value === 0 || (M() < 1 ? true : heard() > 0);
  challenge("Hear the pitch at least doubled", () => playing && M() < 1 && heard() >= 2 * f.value);
  challenge("Break the sound barrier and let the boom reach the listener", () => heardBoom);
  challenge("Pause while the moving source sounds exactly as emitted (within 1%)", () => !playing && M() > 0.2 && M() < 1 && Math.abs(heard() / f.value - 1) < 0.01);

  start(dt0 => {
    const dt = dt0 * rate.value, before = audible();
    x += M() * C * dt; t += dt; since += dt;
    if (dt && since > 0.16) { fronts.push([x, y, 0]); since = 0; }
    fronts.forEach(w => { w[2] += C * dt; });
    fronts = fronts.filter(w => w[2] < 1000);
    const h = heard();
    if (dt && M() > 1 && !before && audible()) { boom = 1; heardBoom = true; }
    boom = Math.max(0, boom - dt0 * 1.2);
    if (dt) trace.push([t, h]);
    while (trace.length > 900) trace.shift();
    if (x > 1000 && M() < 1 && loop.value && x > 1100) restart();
    if (x > 1700 && loop.value) restart();
    if (x > 1700 && !loop.value) play(false);

    clear();
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, 900, H0); ctx.clip();
    ctx.fillStyle = "#07101c"; ctx.fillRect(0, 0, 900, H0);
    fronts.forEach(w => { ctx.strokeStyle = "rgba(76,201,240," + Math.max(0.08, 0.75 - w[2] / 900) + ")"; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(w[0], w[1], w[2], 0, 2 * Math.PI); ctx.stroke(); });
    if (M() > 1) { const a = Math.asin(1 / M()); [1, -1].forEach(s => line(x, y, x - 1500 * Math.cos(a), y + s * 1500 * Math.sin(a), GOLD, 2.5)); }
    line(0, y, 900, y, "#1b2436", 1, [4, 6]);
    if (boom) { dot(observer.x, observer.y, 90 * (1.2 - boom), "rgba(255,200,87," + 0.5 * boom + ")"); label("BOOM", observer.x, observer.y - 40, GOLD, "center", 26); }
    ctx.restore();
    ctx.fillStyle = RED; ctx.beginPath(); ctx.moveTo(x + 18, y); ctx.lineTo(x - 14, y - 11); ctx.lineTo(x - 14, y + 11); ctx.fill();
    grip(observer.x, observer.y, GREEN); label("listener", observer.x, observer.y + 28, GREEN, "center", 13);
    label("Drag the listener and the source", 16, 24, WHITE);
    if (M() > 1) label("shock wave, half-angle " + (Math.asin(1 / M()) * 180 / Math.PI).toFixed(0) + "°", 884, 24, GOLD, "right", 13);
    const ratio = h / f.value, high = Math.max(1.6, ...trace.map(p => Math.min(4, p[1] / f.value))) * 1.1, t0 = trace.length ? trace[0][0] : 0;
    const g = plot(60, 455, 780, 80, "Pitch the listener hears", [t0, Math.max(t0 + 5, t)], [0, high * f.value], "s", "Hz");
    line(60, g.Y(f.value), 840, g.Y(f.value), GREY, 1, [5, 5]);
    g.draw(trace.map(p => [p[0], p[1]]), GOLD, 2.5);
    if (sound) {
      sound.tone.frequency.setTargetAtTime(Math.min(4000, h || 50), sound.context.currentTime, 0.02);
      const far = Math.hypot(observer.x - x, observer.y - y);
      sound.gain.gain.setTargetAtTime(playing && h > 0 ? 0.12 / (1 + far / 250) : 0, sound.context.currentTime, 0.03);
    }
    readout("Speed", "Mach " + M().toFixed(2));
    readout("Emitted", f.value + " Hz");
    readout("Heard", h > 0 ? h.toFixed(0) + " Hz" : "silence, for now");
    readout("Change", h > 0 ? (ratio >= 1 ? "+" : "−") + Math.abs(100 * (ratio - 1)).toFixed(0) + "%" : "none yet");
    readout("Source is", speed.value === 0 ? "still" : observer.x > x ? "approaching" : "moving away");
  });
}

if (typeof document !== "undefined") main();
