const NR = 0.8314;

function buildCycle(kind, hot, cold, ratio, gamma) {
  const V1 = 0.5, V2 = V1 * ratio, stretch = (hot / cold) ** (1 / (gamma - 1)), legs = [], N = 60;
  const isothermal = (T, a, b, name) => legs.push({ name, pts: Array.from({ length: N + 1 }, (_, k) => { const V = a * (b / a) ** (k / N); return [V, NR * T / V]; }) });
  const adiabatic = (T, a, b, name) => legs.push({ name, pts: Array.from({ length: N + 1 }, (_, k) => { const V = a * (b / a) ** (k / N); return [V, NR * T * (a / V) ** (gamma - 1) / V]; }) });
  const heating = (V, a, b, name) => legs.push({ name, pts: Array.from({ length: N + 1 }, (_, k) => [V, NR * (a + (b - a) * k / N) / V]) });
  if (kind === "Carnot") {
    isothermal(hot, V1, V2, "expand while heated"); adiabatic(hot, V2, V2 * stretch, "expand, no heat flow");
    isothermal(cold, V2 * stretch, V1 * stretch, "compress while cooled"); adiabatic(cold, V1 * stretch, V1, "compress, no heat flow");
  } else if (kind === "Stirling") {
    isothermal(hot, V1, V2, "expand while heated"); heating(V2, hot, cold, "cool at fixed volume");
    isothermal(cold, V2, V1, "compress while cooled"); heating(V1, cold, hot, "heat at fixed volume");
  } else {
    const squeezed = cold * ratio ** (gamma - 1);
    adiabatic(cold, V2, V1, "compress, no heat flow"); heating(V1, squeezed, Math.max(squeezed, hot), "fuel burns at fixed volume");
    adiabatic(Math.max(squeezed, hot), V1, V2, "power stroke"); heating(V2, Math.max(squeezed, hot) / ratio ** (gamma - 1), cold, "exhaust: cool at fixed volume");
  }
  return legs;
}

function heatStep(a, b, gamma) {
  const work = (a[1] + b[1]) / 2 * (b[0] - a[0]);
  return { work, heat: work + (b[0] * b[1] - a[0] * a[1]) / (gamma - 1) };
}

function addUp(points, gamma) {
  let work = 0, taken = 0, given = 0;
  for (let k = 1; k < points.length; k++) {
    const s = heatStep(points[k - 1], points[k], gamma);
    work += s.work;
    if (s.heat > 0) taken += s.heat; else given -= s.heat;
  }
  return { work, taken, given };
}

function main() {
  setSize(900, 540);
  let at = 0, laps = 0, path = [[2.4, 100]], closed = null, drops = [];
  const kind = select("Engine", ["Carnot", "Stirling", "Otto (petrol engine)", "Draw my own cycle"], reset);
  const hot = slider("Hot temperature", 350, 1500, 10, 700, "K", reset);
  const cold = slider("Cold temperature", 200, 600, 10, 300, "K", reset);
  const ratio = slider("Volume ratio", 1.5, 12, 0.1, 2.5, "", reset);
  const gas = select("Gas", ["Air (γ = 1.4)", "Helium (γ = 5/3)"], reset);
  const rate = slider("Playback", 0.1, 2, 0.1, 0.4, "cycles per s");
  const gamma = () => gas.value.startsWith("Air") ? 1.4 : 5 / 3;
  const free = () => kind.value.startsWith("Draw");
  let legs, all, sums;
  function reset() {
    if (cold.value > hot.value - 50) cold.set(hot.value - 50);
    legs = buildCycle(kind.value, hot.value, cold.value, ratio.value, gamma());
    all = legs.flatMap(l => l.pts); sums = addUp(all, gamma());
    at = 0; laps = 0; path = [[2.4, 100]]; closed = null;
  }
  reset();
  addPlayButton();
  button("Start a new drawing", () => { kind.set("Draw my own cycle"); reset(); });

  const G = { x: 400, y: 50, w: 470, h: 420 };
  const range = () => free() ? [6, 500] : [Math.max(...all.map(p => p[0])) * 1.08, Math.max(...all.map(p => p[1])) * 1.08];
  const gx = V => G.x + V / range()[0] * G.w, gy = P => G.y + G.h - P / range()[1] * G.h;
  const spot = () => free() ? path[path.length - 1] : all[Math.min(all.length - 1, Math.floor(at * all.length))];
  handle(() => free() ? [gx(spot()[0]), gy(spot()[1])] : null, (x, y) => {
    if (closed) { path = [path[path.length - 1]]; closed = null; }
    const V = Math.max(0.3, Math.min(5.9, (x - G.x) / G.w * 6)), P = Math.max(20, Math.min(490, (G.y + G.h - y) / G.h * 500));
    const last = path[path.length - 1], n = Math.max(1, Math.ceil(Math.hypot((V - last[0]) * 78, (P - last[1]) * 0.84) / 3));
    for (let k = 1; k <= n; k++) path.push([last[0] + (V - last[0]) * k / n, last[1] + (P - last[1]) * k / n]);
    const far = path.some(p => Math.hypot(gx(p[0]) - gx(path[0][0]), gy(p[1]) - gy(path[0][1])) > 70);
    if (far && Math.hypot(gx(V) - gx(path[0][0]), gy(P) - gy(path[0][1])) < 13) { path.push(path[0].slice()); closed = addUp(path, gamma()); }
  }, 30);
  handle(() => free() ? null : [gx(0.5 * ratio.value), gy(legs[kind.value === "Carnot" || kind.value === "Stirling" ? 0 : 3].pts[kind.value === "Carnot" || kind.value === "Stirling" ? 60 : 0][1])],
    x => { ratio.set((x - G.x) / G.w * range()[0] / 0.5); reset(); }, 24);

  const works = s => s.taken > 0 ? s.work / s.taken : 0;
  challenge("Build a Carnot engine that is over 60% efficient", () => kind.value === "Carnot" && works(sums) > 0.6 && laps >= 1);
  challenge("Make a petrol engine over 50% efficient", () => kind.value.startsWith("Otto") && sums.work > 5 && works(sums) > 0.5 && laps >= 1);
  challenge("Draw your own closed loop that delivers at least 100 J", () => closed && closed.work > 100);
  challenge("Draw a loop that runs as a refrigerator, using work instead of making it", () => closed && closed.work < -20);

  start(dt => {
    if (!free() && dt) { at += dt * rate.value; if (at >= 1) { at -= 1; laps++; } }
    clear();
    const [V, P] = spot(), T = P * V / NR, most = free() ? 6 : range()[0], level = 400 - 270 * V / most;
    const flow = free() ? (path.length > 1 ? heatStep(path[path.length - 2], spot(), gamma()).heat : 0) : heatStep(all[Math.max(0, Math.floor(at * all.length) - 1)], [V, P], gamma()).heat;
    ctx.fillStyle = "hsla(" + (220 - 210 * Math.min(1, Math.max(0, (T - 250) / 900))) + ",85%,50%,0.55)";
    ctx.fillRect(110, level, 170, 400 - level);
    line(108, 100, 108, 402, WHITE, 4); line(282, 100, 282, 402, WHITE, 4); line(108, 402, 282, 402, WHITE, 4);
    ctx.fillStyle = "#56607e"; ctx.fillRect(111, level - 20, 168, 20); ctx.fillRect(187, 60, 16, Math.max(0, level - 80));
    if (dt || !drops.length) drops = Array.from({ length: 40 }, (_, k) => drops[k] || [Math.random(), Math.random(), Math.random() - 0.5, Math.random() - 0.5]);
    drops.forEach(d => {
      const s = Math.sqrt(T / 300) * dt * 1.6;
      d[0] += d[2] * s; d[1] += d[3] * s;
      if (d[0] < 0 || d[0] > 1) { d[2] = -d[2]; d[0] = Math.max(0, Math.min(1, d[0])); }
      if (d[1] < 0 || d[1] > 1) { d[3] = -d[3]; d[1] = Math.max(0, Math.min(1, d[1])); }
      dot(116 + 158 * d[0], level + 5 + (390 - level) * d[1], 3, WHITE);
    });
    const heating = flow > 0.02, cooling = flow < -0.02;
    ctx.fillStyle = heating ? RED : cooling ? BLUE : "#262b3d"; ctx.fillRect(110, 410, 170, 22);
    label(heating ? "heat flowing in" : cooling ? "heat flowing out" : "no heat flow", 195, 426, heating || cooling ? "#0a0c14" : GREY, "center", 13);
    label(T.toFixed(0) + " K", 195, 455, GOLD, "center", 20);

    const g = plot(G.x, G.y, G.w, G.h, "Pressure against volume", [0, range()[0]], [0, range()[1]], "litres", "kPa");
    const loop = free() ? path : all;
    if (!free() || closed) {
      ctx.fillStyle = (free() ? closed.work : sums.work) >= 0 ? "rgba(140,233,154,0.18)" : "rgba(255,107,107,0.18)";
      ctx.beginPath(); loop.forEach((p, k) => k ? ctx.lineTo(gx(p[0]), gy(p[1])) : ctx.moveTo(gx(p[0]), gy(p[1]))); ctx.closePath(); ctx.fill();
    }
    [free() ? 300 : hot.value, free() ? 900 : cold.value].forEach(q => g.draw(Array.from({ length: 80 }, (_, k) => { const x = 0.05 + k / 79 * range()[0]; return [x, NR * q / x]; }), "#38405c", 1, [4, 5]));
    if (free()) { g.draw(path, GOLD, 2.5); dot(gx(path[0][0]), gy(path[0][1]), 6, GREEN); label("start", gx(path[0][0]) + 10, gy(path[0][1]) + 18, GREEN, "left", 13); }
    else {
      legs.forEach((l, k) => g.draw(l.pts, [RED, GOLD, BLUE, VIOLET][k], 3));
      const leg = legs[Math.min(3, Math.floor(at * 4))];
      label(leg.name, G.x + G.w - 10, G.y + 24, WHITE, "right");
      const i = kind.value === "Carnot" || kind.value === "Stirling" ? [0, 60] : [3, 0];
      grip(gx(legs[i[0]].pts[i[1]][0]), gy(legs[i[0]].pts[i[1]][1]), WHITE);
    }
    if (free()) grip(gx(V), gy(P), GOLD); else dot(gx(V), gy(P), 8, GOLD);
    label(free() ? (closed ? (closed.work > 0 ? "Closed: a heat engine" : "Closed: a refrigerator") : "Drag the gold point around and back to the start") : "Drag the white handle to change the volume ratio", G.x, 515, free() && closed ? GREEN : GREY, "left", 13);

    [hot, cold, ratio, rate].forEach(s => s.show(!free()));
    const s = free() ? closed || addUp(path, gamma()) : sums;
    readout("Work done by gas", (Math.round(s.work) + 0) + " J");
    readout("Heat taken in", s.taken.toFixed(0) + " J");
    readout("Heat given out", s.given.toFixed(0) + " J");
    readout("Efficiency", free() && !closed ? "close the loop" : s.work > 0 ? (100 * works(s)).toFixed(1) + "%" : "not an engine");
    const temps = loop.map(p => p[0] * p[1] / NR);
    readout("Carnot limit", (100 * (1 - Math.min(...temps) / Math.max(...temps))).toFixed(1) + "%");
  });
}

if (typeof document !== "undefined") main();
