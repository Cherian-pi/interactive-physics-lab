const SHIELDS = {
  Paper: { rho: 0.8, alpha: 0.06, mu: 0.068, colour: "#e8e0c8" }, Aluminium: { rho: 2.7, alpha: 0.024, mu: 0.202, colour: "#aeb6c4" },
  Lead: { rho: 11.34, alpha: 0.015, mu: 1.25, colour: "#5d6476" }, Water: { rho: 1, alpha: 0.042, mu: 0.0857, colour: "#2f78c4" }, Concrete: { rho: 2.3, alpha: 0.023, mu: 0.178, colour: "#8f887c" }
};
const AIR = 0.0012, BETA_RANGE = 1.095, BETA_MU = 17 / 2.28 ** 1.14;

function passes(kind, shield, mm, airCm) {
  const s = SHIELDS[shield];
  if (kind === "alpha") return Math.max(0, Math.min(1, (1 - airCm / 4.1 - mm / s.alpha) / 0.08));
  if (kind === "beta") { const layer = s.rho * mm / 10 + AIR * airCm; return layer >= BETA_RANGE ? 0 : Math.exp(-BETA_MU * layer); }
  return Math.exp(-s.mu * mm / 10 - 0.0773 * AIR * airCm);
}

function solidAngle(cm) { return 0.5 * (1 - cm / Math.hypot(cm, 1.5)); }

function poisson(mean) {
  if (mean > 50) return Math.max(0, Math.round(mean + Math.sqrt(mean) * Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random())));
  let k = 0, p = Math.random();
  const L = Math.exp(-mean);
  while (p > L) { p *= Math.random(); k++; }
  return k;
}

function main() {
  setSize(900, 560);
  const kinds = ["alpha", "beta", "gamma"], colours = { alpha: RED, beta: BLUE, gamma: VIOLET };
  let secret = kinds[Math.floor(3 * Math.random())], rays = [], recent = [], total = 0, timer = null, result = "", owed = 0, sound = null;
  const source = select("Source", ["Alpha: americium-241", "Beta: strontium-90", "Gamma: caesium-137", "Mystery source"], () => { if (source.value === "Mystery source") secret = kinds[Math.floor(3 * Math.random())]; answer.set("Not sure yet"); reset(); });
  const shield = select("Shield", Object.keys(SHIELDS), reset);
  const size = slider("Shield thickness, 10ˣ mm, x =", -2, 2.3, 0.01, -2, "", reset);
  const away = slider("Distance to the counter", 2, 50, 0.5, 3, "cm", reset);
  const strength = slider("Source strength", 1, 100, 1, 10, "kBq", reset);
  const answer = select("What is the mystery source?", ["Not sure yet", "Alpha", "Beta", "Gamma"]);
  const kind = () => source.value === "Mystery source" ? secret : source.value.split(":")[0].toLowerCase();
  const mm = () => size.value <= -1.99 ? 0 : 10 ** size.value;
  const through = () => passes(kind(), shield.value, mm(), away.value);
  const mean = () => strength.value * 1000 * solidAngle(away.value) * through() + 0.5;
  function reset() { recent = []; timer = null; result = ""; }
  addPlayButton();
  button("Count for 10 s", () => { timer = { left: 10, n: 0 }; result = ""; play(true); });
  button("No shield", () => { size.set(-2); reset(); });
  button("Turn clicks on", b => {
    if (sound) { sound.close(); sound = null; b.textContent = "Turn clicks on"; return; }
    sound = new (window.AudioContext || window.webkitAudioContext)(); b.textContent = "Turn clicks off";
  });
  function click(delay) {
    const tone = sound.createOscillator(), gain = sound.createGain(), at = sound.currentTime + delay;
    tone.type = "square"; tone.frequency.value = 1200; gain.gain.setValueAtTime(0.08, at); gain.gain.exponentialRampToValueAtTime(0.0005, at + 0.015);
    tone.connect(gain); gain.connect(sound.destination); tone.start(at); tone.stop(at + 0.02);
  }

  const G = { x: 60, y: 385, w: 540, h: 135 }, gx = v => G.x + (Math.log10(v) + 2) / 4.3 * G.w;
  handle(() => [gx(Math.max(0.01, mm())), G.y + G.h], x => { size.set((x - G.x) / G.w * 4.3 - 2); reset(); }, 30);
  const DX = () => 300 + 500 * away.value / 50;
  handle(() => [DX() + 25, 180], x => { away.set((x - 325) / 10); reset(); }, 45);
  const bare = () => passes(kind(), shield.value, 0, away.value);
  challenge("Stop beta radiation completely using aluminium", () => source.value.startsWith("Beta") && shield.value === "Aluminium" && through() === 0);
  challenge("Find how much lead halves the gamma rays (between 48% and 52% get through)", () => source.value.startsWith("Gamma") && shield.value === "Lead" && Math.abs(through() / bare() - 0.5) < 0.02);
  challenge("Stop alpha radiation using nothing but air", () => source.value.startsWith("Alpha") && mm() === 0 && through() === 0);
  challenge("Identify the mystery source", () => source.value === "Mystery source" && answer.value.toLowerCase() === secret);

  start(dt => {
    answer.show(source.value === "Mystery source");
    if (dt) {
      const n = poisson(mean() * dt); total += n; recent.push([dt, n]);
      if (recent.length > 180) recent.shift();
      if (sound) for (let k = 0; k < Math.min(4, n); k++) click(Math.random() * dt);
      if (timer) { timer.n += n; timer.left -= dt; if (timer.left <= 0) { result = timer.n + " counts in 10 s"; timer = null; } }
      owed += dt * 26;
      while (owed > 1) {
        owed--;
        const u = Math.random(), at = mm();
        let stop = null;
        for (let k = 0; k <= 20 && stop === null; k++) if (passes(kind(), shield.value, at * k / 20, 0) < u) stop = k / 20;
        rays.push({ x: 95, y: 180, a: (Math.random() - 0.5) * 0.5, stop: at ? stop : null, air: kind() === "alpha" ? 95 + 41 * 5 : 1e4 });
      }
    }
    const wide = mm() ? 6 + 26 * (size.value + 2) / 1.3 : 0, sx = 200, dx = DX();
    rays = rays.filter(r => {
      r.x += dt * 330; r.y = 180 + (r.x - 95) * Math.tan(r.a);
      if (r.stop !== null && r.x > sx + wide * r.stop) return false;
      return r.x < 900 && r.y > 30 && r.y < 330 && !(r.x > dx && r.x < dx + 14 && Math.abs(r.y - 180) < 26) && r.x < 95 + (kind() === "alpha" ? 41 * (dx - 95) / (away.value * 10) * 1.0 : 1e4);
    });
    clear();
    ctx.fillStyle = "#56607e"; ctx.fillRect(45, 150, 45, 60); dot(90, 180, 9, source.value === "Mystery source" ? GOLD : colours[kind()]);
    label(source.value === "Mystery source" ? "?" : { alpha: "α", beta: "β", gamma: "γ" }[kind()], 67, 187, WHITE, "center", 20);
    rays.forEach(r => {
      const c = source.value === "Mystery source" ? GOLD : colours[kind()];
      if (source.value !== "Mystery source" && kind() === "gamma") { const w = []; for (let q = 0; q < 24; q += 2) w.push([r.x - q, r.y + 4 * Math.sin(q)]); curve(w, c, 2); }
      else dot(r.x, r.y, source.value !== "Mystery source" && kind() === "alpha" ? 6 : 4, c);
    });
    if (wide) { ctx.globalAlpha = 0.85; ctx.fillStyle = SHIELDS[shield.value].colour; ctx.fillRect(sx, 60, wide, 240); ctx.globalAlpha = 1; label(shield.value, sx + wide / 2, 50, WHITE, "center", 13); label(mm() < 1 ? (mm() * 1000).toFixed(0) + " µm" : mm() < 10 ? mm().toFixed(1) + " mm" : (mm() / 10).toFixed(1) + " cm", sx + wide / 2, 320, GOLD, "center", 13); }
    ctx.fillStyle = "#2a3148"; ctx.strokeStyle = WHITE; ctx.lineWidth = 2; ctx.beginPath(); ctx.roundRect(dx, 154, 70, 52, 10); ctx.fill(); ctx.stroke();
    label("counter", dx + 38, 186, WHITE, "center", 13); grip(dx + 25, 220, GOLD);
    line(95, 345, dx, 345, GREY, 1); label(away.value.toFixed(1) + " cm (shield not to scale)", (95 + dx) / 2, 340, GREY, "center", 12);
    label("Drag the counter, or the marker on the graph", 20, 26, WHITE);

    ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.strokeRect(G.x, G.y, G.w, G.h);
    label("Share that gets through " + shield.value.toLowerCase(), G.x, G.y - 9, WHITE, "left", 13);
    [[0.01, "0.01 mm"], [0.1, "0.1"], [1, "1"], [10, "1 cm"], [100, "10 cm"]].forEach(([v, s]) => { line(gx(v), G.y, gx(v), G.y + G.h, "#1b2030", 1); label(s, gx(v), G.y + G.h + 28, GREY, "center", 12); });
    kinds.forEach((k, i) => {
      const pts = [];
      for (let x = -2; x <= 2.3; x += 0.01) pts.push([gx(10 ** x), G.y + G.h - passes(k, shield.value, 10 ** x, 0) * G.h * 0.96]);
      curve(pts, colours[k], 2.5); label(k, G.x + G.w - 150 + 52 * i, G.y - 9, colours[k], "left", 13);
    });
    line(gx(Math.max(0.01, mm())), G.y, gx(Math.max(0.01, mm())), G.y + G.h, GOLD, 1.5, [5, 4]); grip(gx(Math.max(0.01, mm())), G.y + G.h, GOLD);
    const seconds = recent.reduce((s, r) => s + r[0], 0) || 1, live = recent.reduce((s, r) => s + r[1], 0) / seconds;
    ctx.fillStyle = "#0b1a10"; ctx.fillRect(650, 385, 215, 66); label(live.toFixed(live < 10 ? 1 : 0), 850, 432, GREEN, "right", 34); label("counts per second", 850, 472, GREY, "right", 13);
    label(timer ? "Counting: " + timer.left.toFixed(0) + " s left" : result, 850, 505, GOLD, "right");
    label("background alone is about 0.5", 850, 530, GREY, "right", 12);
    readout("Count rate", live.toFixed(live < 10 ? 1 : 0) + " per s");
    readout("Shield", mm() === 0 ? "none" : mm() < 1 ? (mm() * 1000).toFixed(0) + " µm" : mm().toFixed(1) + " mm");
    readout("Gets through the shield", source.value === "Mystery source" ? "work it out" : bare() ? (100 * through() / bare()).toFixed(through() / bare() < 0.1 ? 1 : 0) + "%" : "stopped by air");
    readout("Total clicks", String(total));
  });
}

if (typeof document !== "undefined") main();
