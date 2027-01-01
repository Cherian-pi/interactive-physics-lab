const G = 9.81;

function bendLimits(radius, degrees, mu) {
  const t = Math.tan(degrees * Math.PI / 180), top = 1 - mu * t;
  return { slow: t > mu ? Math.sqrt(radius * G * (t - mu) / (1 + mu * t)) : 0, fast: top <= 0 ? Infinity : Math.sqrt(radius * G * (t + mu) / top), ideal: Math.sqrt(radius * G * t) };
}

function loopState(height, radius, angle) {
  const v2 = 2 * G * (height - radius * (1 - Math.cos(angle)));
  return { v2, load: v2 / (radius * G) + Math.cos(angle) };
}

function leavingAngle(height, radius) {
  if (height >= 2.5 * radius) return null;
  if (height <= radius) return Math.acos(1 - height / radius);
  return Math.acos(-2 * (height - radius) / (3 * radius));
}

function main() {
  setSize(900, 560);
  let run = 0, off = 0, slide = 0, phase = 0, car = null, best = false, roundBend = false, icy = false, crash = "";
  const view = select("Ride", ["Banked bend", "Roller coaster loop"], () => { show(); again(); });
  const speed = slider("Speed of the car", 2, 60, 0.5, 18, "m/s", again), radius = slider("Radius of the bend", 20, 150, 1, 60, "m", again), bank = slider("Banking of the road", 0, 50, 1, 0, "°", again), mu = slider("Grip of the road", 0, 1, 0.01, 0.6, "", again);
  const height = slider("Starting height", 5, 60, 0.5, 20, "m", again), loop = slider("Radius of the loop", 4, 14, 0.5, 10, "m", again);
  addPlayButton(); button("Go again", () => { again(); play(true); });
  const bend = () => view.value === "Banked bend";
  function show() { [speed, radius, bank, mu].forEach(c => c.show(bend())); [height, loop].forEach(c => c.show(!bend())); }
  function again() { run = off = slide = phase = 0; crash = ""; car = { stage: "ramp", d: 0, v: 0 }; }
  show(); again();
  challenge("Take a bend of 80 m or less at 30 m/s or more without sliding", () => roundBend);
  challenge("Now do it on ice (grip 0.05 or less) at 20 m/s or more", () => icy);
  challenge("Get right round the loop from no more than 5% higher than you need", () => best);
  const LS = () => Math.min(7.2, 400 / Math.max(height.value, 2 * loop.value + 2)), GY = 480;
  handle(() => bend() ? null : [70, GY - height.value * LS()], (x, y) => { height.set(Math.round(2 * (GY - y) / LS()) / 2); again(); }, 28);

  function drawBend(dt) {
    const L = bendLimits(radius.value, bank.value, mu.value), v = speed.value, out = v > L.fast, down = v < L.slow - 1e-9, r = Math.min(200, 60 + radius.value * 0.95), cx = 60, cy = 400;
    if (dt) { if (!crash) { phase += v / radius.value * dt * 0.9; run += v / radius.value * dt * 0.9; if (out) off += dt * 26 * Math.min(3, v / L.fast); if (down) off -= dt * 22; if (Math.abs(off) > 38) crash = out ? "Slid off the outside" : "Slid down to the inside"; } else { slide += dt; if (slide > 1.4) again(); } }
    if (phase > Math.PI / 2 + 0.05) { phase = 0.02; if (!out && !down) { if (radius.value <= 80 && v >= 30) roundBend = true; if (mu.value <= 0.05 && v >= 20) icy = true; } }
    label("From above", 16, 52, GREY, "left", 13); ctx.save(); ctx.beginPath(); ctx.rect(16, 62, 400, 430); ctx.clip();
    ctx.strokeStyle = "#2a3145"; ctx.lineWidth = 64; ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2 - 0.4, 0.3); ctx.stroke(); ctx.strokeStyle = "#8894b5"; ctx.lineWidth = 1.5; ctx.setLineDash([12, 12]); ctx.beginPath(); ctx.arc(cx, cy, r, -Math.PI / 2 - 0.4, 0.3); ctx.stroke(); ctx.setLineDash([]);
    const a = -phase, R = r + off, x = cx + R * Math.cos(a), y = cy + R * Math.sin(a); ctx.save(); ctx.translate(x, y); ctx.rotate(a + (crash || out ? 0.35 : 0)); ctx.fillStyle = crash ? RED : GOLD; ctx.fillRect(-8, -15, 16, 30); ctx.fillStyle = "#1a2030"; ctx.fillRect(-6, -8, 12, 7); ctx.restore();
    arrowLine(x, y, x + 55 * Math.sin(a), y - 55 * Math.cos(a), GREEN, 3); arrowLine(x, y, x - 50 * Math.cos(a), y - 50 * Math.sin(a), VIOLET, 3); ctx.restore();
    label("green: the way it is going    violet: the pull it needs", 20, 512, GREY, "left", 12);
    label("From behind", 470, 52, GREY, "left", 13); const b = bank.value * Math.PI / 180, bx = 650, by = 300, cb = Math.cos(b), sb = Math.sin(b);
    line(bx - 150 * cb, by + 150 * sb, bx + 150 * cb, by - 150 * sb, "#8894b5", 6); label("inside", bx - 158 * cb, by + 150 * sb + 24, GREY, "center", 12); label("outside", bx + 158 * cb, by - 150 * sb - 12, GREY, "center", 12);
    const px = bx - 24 * sb, py = by - 24 * cb; ctx.save(); ctx.translate(px, py); ctx.rotate(-b); ctx.fillStyle = GOLD; ctx.fillRect(-26, -14, 52, 26); ctx.fillStyle = "#1a2030"; ctx.fillRect(-18, -24, 36, 12); ctx.fillRect(-26, 12, 10, 11); ctx.fillRect(16, 12, 10, 11); ctx.restore();
    const need = v * v / radius.value, N = G * cb + need * sb, F = need * cb - G * sb, most = mu.value * N, f = Math.max(-most, Math.min(most, F)), k = 8;
    arrowLine(px, py, px, py + G * k, VIOLET, 4); label("weight", px + 8, py + G * k, VIOLET, "left", 13); const n = Math.min(24, N) * k; arrowLine(px, py, px - n * sb, py - n * cb, GREEN, 4); label("road pushes back", px - n * sb - 8, py - n * cb + 2, GREEN, "right", 13); if (Math.abs(f) > 0.3) { arrowLine(px, py, px - f * k * cb, py + f * k * sb, RED, 4); label("friction", px - f * k * cb, py + f * k * sb + 22, RED, "center", 13); }
    const X = q => 470 + Math.min(60, q) / 60 * 400; ctx.fillStyle = "#1a2030"; ctx.fillRect(470, 442, 400, 18); ctx.fillStyle = "#2f7a4a"; ctx.fillRect(X(L.slow), 442, X(L.fast) - X(L.slow), 18); line(X(v), 434, X(v), 468, WHITE, 3); if (bank.value) line(X(L.ideal), 442, X(L.ideal), 460, GOLD, 2); label("Safe speeds are green. Gold: no friction needed.", 470, 488, GREY, "left", 12);
    label(crash || (out ? "Too fast: not enough grip" : down ? "Too slow for this banking" : "Holding the road"), 470, 524, crash || out || down ? RED : GREEN, "left", 18);
    readout("Fastest safe speed", isFinite(L.fast) ? L.fast.toFixed(1) + " m/s" : "no limit"); readout("Slowest safe speed", L.slow.toFixed(1) + " m/s"); readout("Pull towards the middle", (need / G).toFixed(2) + " g"); readout("Weight you feel", (Math.hypot(N, f) / G).toFixed(2) + " g");
  }
  function drawLoop(dt) {
    const S = LS(), R = loop.value, h = height.value, foot = 70 + h * S * 0.75, cx = Math.max(foot + 60 + R * S, 460), cy = GY - R * S, leave = leavingAngle(h, R);
    const place = () => { if (car.stage === "ramp") { const u = car.d; return [70 + (foot - 70) * u, GY - h * S * (1 - u) ** 2]; } if (car.stage === "flat") return [foot + car.d * S, GY]; if (car.stage === "loop") return [cx + R * S * Math.sin(car.d), cy + R * S * Math.cos(car.d)]; if (car.stage === "exit") return [cx + car.d * S, GY]; return [cx + car.x * S, GY - car.y * S]; };
    if (dt) for (let i = 0; i < 8; i++) {
      const q = dt / 8 * 0.9;
      if (car.stage === "ramp") { const y = h * (1 - car.d) ** 2, sp = Math.sqrt(2 * G * Math.max(0.15, h - y)), dl = Math.hypot((foot - 70) / S, 2 * h * (1 - car.d)); car.d += sp * q / dl; if (car.d >= 1) car = { stage: "flat", d: 0 }; }
      else if (car.stage === "flat") { car.d += Math.sqrt(2 * G * h) * q; if (car.d * S >= cx - foot) car = { stage: "loop", d: 0, back: false }; }
      else if (car.stage === "loop") {
        const w = Math.sqrt(Math.max(0.02, loopState(h, R, car.d).v2)) / R; car.d += (car.back ? -w : w) * q;
        if (car.back && car.d <= 0) { car = { stage: "done", x: 0, y: 0, wait: 0 }; crash = "Rolled back down"; }
        else if (leave !== null && !car.back && car.d >= leave) { if (h <= R) car.back = true; else { const sp = Math.sqrt(loopState(h, R, leave).v2); car = { stage: "fly", x: R * Math.sin(leave), y: R * (1 - Math.cos(leave)), vx: sp * Math.cos(leave), vy: sp * Math.sin(leave) }; crash = "It left the track"; } }
        else if (car.d >= 2 * Math.PI) { car = { stage: "exit", d: 0 }; crash = ""; if (h <= 2.5 * R * 1.05) best = true; }
      } else if (car.stage === "fly") { car.vy -= G * q; car.x += car.vx * q; car.y += car.vy * q; const hit = car.y < 0 || (Math.hypot(car.x, car.y - R) > R && car.y < R); if (hit) car = { stage: "done", x: car.x, y: Math.max(0, car.y), wait: 0 }; }
      else if (car.stage === "exit") { car.d += Math.sqrt(2 * G * h) * q; if (cx + car.d * S > 940) again(); }
      else if (car.stage === "done") { car.wait += q; if (car.wait > 1.5) again(); }
    }
    label("Drag the start higher or lower", 16, 26, WHITE);
    const ramp = [...Array(41)].map((_, i) => [70 + (foot - 70) * i / 40, GY - h * S * (1 - i / 40) ** 2]); curve(ramp, "#8894b5", 4); line(foot, GY, 900, GY, "#8894b5", 4); ctx.strokeStyle = "#8894b5"; ctx.lineWidth = 4; ctx.beginPath(); ctx.arc(cx, cy, R * S, 0, 2 * Math.PI); ctx.stroke();
    line(40, GY - 2.5 * R * S, cx, GY - 2.5 * R * S, GOLD, 1.2, [6, 6]); label("lowest start that works", 90, GY - 2.5 * R * S - 7, GOLD, "left", 12); grip(70, GY - h * S, GREEN);
    if (leave !== null) { const a = leave; dot(cx + R * S * Math.sin(a), cy + R * S * Math.cos(a), 5, RED); }
    const p = place(), inLoop = car.stage === "loop"; dot(p[0] - (inLoop ? 11 * Math.sin(car.d) : 0), p[1] - (inLoop ? 11 * Math.cos(car.d) : 11), 11, GOLD);
    let load = 1, sp = 0; if (inLoop) { const s = loopState(h, R, car.d); load = s.load; sp = Math.sqrt(Math.max(0, s.v2)); const l = Math.max(0, load) * 17; arrowLine(p[0], p[1], p[0] - l * Math.sin(car.d), p[1] - l * Math.cos(car.d), GREEN, 4); arrowLine(p[0], p[1], p[0], p[1] + 17, VIOLET, 4); } else if (car.stage === "ramp") sp = Math.sqrt(2 * G * (h - h * (1 - car.d) ** 2)); else if (car.stage === "fly") { sp = Math.hypot(car.vx, car.vy); load = 0; } else if (car.stage !== "done") sp = Math.sqrt(2 * G * h);
    label("green: push from the track   violet: weight", 300, 512, GREY, "left", 12); label(crash || (leave === null ? "High enough to stay on all the way" : h > R ? "Too low: it will come off the track" : "Too low: it will roll back"), 300, 540, leave === null && !crash ? GREEN : RED, "left", 16);
    readout("Speed now", sp.toFixed(1) + " m/s"); readout("Weight you feel now", car.stage === "done" ? "—" : Math.max(0, load).toFixed(1) + " g"); readout("At the bottom of the loop", loopState(h, R, 0).load.toFixed(1) + " g"); readout("Lowest start that works", (2.5 * R).toFixed(1) + " m");
  }
  start(dt => { const names = bend() ? ["Fastest safe speed", "Slowest safe speed", "Pull towards the middle", "Weight you feel"] : ["Speed now", "Weight you feel now", "At the bottom of the loop", "Lowest start that works"]; clear(); if (bend()) label("Change the speed, the bend and the banking", 16, 26, WHITE); (bend() ? drawBend : drawLoop)(dt); Object.keys(readouts).forEach(n => { readouts[n].parentElement.style.display = names.includes(n) ? "" : "none"; }); });
}

if (typeof document !== "undefined") main();
