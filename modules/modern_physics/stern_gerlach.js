function measureSpin(spin, angle, random) {
  const c = Math.cos(angle / 2), s = Math.sin(angle / 2), up = spin[0] * c + spin[1] * s;
  return random() < up * up ? { up: true, spin: [c, s] } : { up: false, spin: [-s, c] };
}

const randomSpin = random => { const a = Math.acos(1 - 2 * random()); return random() < 0.5 ? [Math.cos(a / 2), Math.sin(a / 2)] : [Math.cos(a / 2), -Math.sin(a / 2)]; };

function sendAtom(angles, rules, random) {
  let spin = randomSpin(random); const way = [];
  for (let i = 0; i < angles.length; i++) {
    const last = i === angles.length - 1;
    if (!last && rules[i] === "both") { way.push("both"); continue; }
    const m = measureSpin(spin, angles[i] * Math.PI / 180, random); spin = m.spin; way.push(m.up ? "up" : "down");
    if (!last && way[i] !== rules[i]) return { way, end: null };
  }
  return { way, end: way[way.length - 1] };
}

function expected(angles, rules) {
  let prev = null;
  for (let i = 0; i < angles.length - 1; i++) if (rules[i] !== "both") prev = angles[i] + (rules[i] === "down" ? 180 : 0);
  return prev === null ? 0.5 : Math.cos((angles[angles.length - 1] - prev) * Math.PI / 360) ** 2;
}

function main() {
  setSize(900, 560);
  const RULES = { "Block the lower beam": "up", "Block the upper beam": "down", "Join both beams again, without looking": "both" };
  let angles = [0, 0, 0], atoms = [], up = 0, down = 0, wait = 0, hits = [];
  const clearCounts = () => { atoms = []; up = down = 0; hits = []; };
  const count = slider("Magnets", 1, 3, 1, 1, "", () => { show(); clearCounts(); });
  const after = [1, 2].map(i => select("After magnet " + i, Object.keys(RULES), clearCounts));
  const rate = slider("Atoms per second", 1, 60, 1, 12, "");
  const classic = checkbox("Show what ordinary tiny magnets would do", false);
  addPlayButton(); button("Fire 200 at once", () => { for (let i = 0; i < 200; i++) land(sendAtom(live(), rules(), Math.random).end); }); button("Clear the counts", clearCounts);
  button("Start again", () => { count.set(1); angles = [0, 0, 0]; after.forEach(a => a.set(Object.keys(RULES)[0])); show(); clearCounts(); });
  const show = () => after.forEach((a, i) => a.show(count.value > i + 1)); show();
  const live = () => angles.slice(0, count.value), rules = () => after.map(a => RULES[a.value]);
  const land = end => { if (!end) return; if (end === "up") up++; else down++; hits.push([end, Math.random() + Math.random() - 1, Math.random() + Math.random() - 1]); if (hits.length > 500) hits.shift(); };
  const X = i => [150, 350, 550][i], Y = 190, SP = 46, SCREEN = 780, A0 = 70;
  const dial = i => [X(i) + 40, 78];
  [0, 1, 2].forEach(i => handle(() => { if (i >= count.value) return null; const d = dial(i), a = angles[i] * Math.PI / 180; return [d[0] + 27 * Math.sin(a), d[1] - 27 * Math.cos(a)]; }, (x, y) => { const d = dial(i); let a = Math.round(Math.atan2(x - d[0], d[1] - y) * 180 / Math.PI / 5) * 5; if (a < 0) a += 360; if (a % 360 !== angles[i]) { angles[i] = a % 360; clearCounts(); } }, 22));
  const n = () => up + down, twist = (i, j) => { const d = Math.abs(angles[i] - angles[j]) % 360; return Math.min(d, 360 - d); };
  challenge("Send an 'up' beam into a second magnet and find every atom up (50 or more)", () => count.value === 2 && rules()[0] === "up" && n() >= 50 && down === 0);
  challenge("Take atoms that are all 'up' and make them split evenly (100 or more)", () => count.value === 2 && rules()[0] !== "both" && n() >= 100 && Math.abs(twist(0, 1) - 90) < 1);
  challenge("Bring back 'down': with three magnets, first and last the same way, get at least 25% down (100 or more)", () => count.value === 3 && twist(0, 2) === 0 && rules()[0] === "up" && rules()[1] !== "both" && n() >= 100 && down / n() >= 0.25);
  challenge("Keep that middle magnet sideways, but make every atom come out up again (50 or more)", () => count.value === 3 && twist(0, 2) === 0 && Math.abs(twist(0, 1) - 90) < 1 && rules()[0] === "up" && n() >= 50 && down === 0);

  const height = (x, way) => { for (let i = 0; i < count.value; i++) { const a = X(i), last = i === count.value - 1, u = (x - a) / 80; if (u < 0) return 0; const s = way[i] === "up" ? -1 : 1; if (last) return s * SP * Math.min(1.35, u); if (u < 1) return s * SP * u; if (x < a + 125) return s * SP; if (x < a + 180) return s * SP * (a + 180 - x) / 55; } return 0; };
  start(dt => {
    const c = count.value, R = rules(), P = expected(live(), R);
    wait += dt * rate.value; while (wait > 1) { wait--; atoms.push({ x: A0, ...sendAtom(live(), R, Math.random) }); }
    atoms.forEach(a => { a.x += 260 * dt; for (let i = 0; i < c - 1; i++) if (R[i] !== "both" && a.way[i] && a.way[i] !== R[i] && a.x > X(i) + 108) a.dead = true; if (a.x >= SCREEN) { a.dead = true; land(a.end); } }); atoms = atoms.filter(a => !a.dead);
    clear(); label("Drag the green dots to turn the magnets", 16, 24, WHITE);
    ctx.fillStyle = "#3a4259"; ctx.fillRect(16, Y - 24, 50, 48); label("oven", 41, Y + 44, GREY, "center", 12);
    line(66, Y, X(0), Y, "#1d2436", 2);
    for (let i = 0; i < c; i++) {
      const x = X(i), last = i === c - 1, d = dial(i), a = angles[i] * Math.PI / 180;
      ctx.fillStyle = "rgba(255,107,107,0.30)"; ctx.fillRect(x, Y - 66, 80, 30); ctx.fillStyle = "rgba(76,201,240,0.30)"; ctx.fillRect(x, Y + 36, 80, 30); label("N", x + 40, Y - 46, WHITE, "center", 14); label("S", x + 40, Y + 56, WHITE, "center", 14);
      ["up", "down"].forEach(w => { const pts = [], way = [...Array(i)].map(() => "up").concat(w); for (let q = x; q <= (last ? SCREEN : x + 180); q += 4) { const s = w === "up" ? -1 : 1, u = (q - x) / 80; pts.push([q, Y + (last ? s * SP * Math.min(1.35, u) : u < 1 ? s * SP * u : q < x + 125 ? s * SP : s * SP * (x + 180 - q) / 55)]); } const shut = !last && R[i] !== "both" && R[i] !== w; curve(shut ? pts.filter(q => q[0] < x + 108) : pts, "#262f47", 2); if (shut) { ctx.fillStyle = "#8894b5"; ctx.fillRect(x + 106, Y + (w === "up" ? -SP : SP) - 15, 7, 30); } });
      ctx.strokeStyle = "#56607c"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(d[0], d[1], 27, 0, 2 * Math.PI); ctx.stroke(); arrowLine(d[0] - 17 * Math.sin(a), d[1] + 17 * Math.cos(a), d[0] + 17 * Math.sin(a), d[1] - 17 * Math.cos(a), WHITE, 2.5); grip(d[0] + 27 * Math.sin(a), d[1] - 27 * Math.cos(a), GREEN); label(angles[i] + "°", d[0] + 48, d[1] + 5, GREEN, "left", 14);
      if (!last && R[i] === "both") label("not looked at", x + 100, Y + 88, VIOLET, "center", 12);
    }
    atoms.forEach(a => {
      const which = a.way.findIndex((w, i) => w === "both" && a.x > X(i) && a.x < X(i) + 180);
      if (which >= 0) [-1, 1].forEach(s => { const u = (a.x - X(which)) / 80, q = a.x - X(which); dot(a.x, Y + s * SP * (u < 1 ? u : q < 125 ? 1 : (180 - q) / 55), 3.5, "rgba(183,156,255,0.75)"); });
      else dot(a.x, Y + height(a.x, a.way), 4, GOLD);
    });
    ctx.fillStyle = "#101626"; ctx.fillRect(SCREEN, Y - 105, 70, 210); ctx.strokeStyle = "#56607c"; ctx.lineWidth = 1; ctx.strokeRect(SCREEN, Y - 105, 70, 210);
    if (classic.value && c === 1) { ctx.fillStyle = "rgba(183,156,255,0.35)"; ctx.fillRect(SCREEN, Y - 1.35 * SP - 7, 70, 2.7 * SP + 14); label("ordinary magnets", 850, Y + 122, VIOLET, "right", 12); label("would land all over here", 850, Y + 137, VIOLET, "right", 12); }
    hits.forEach(h => dot(SCREEN + 35 + 26 * h[1], Y + (h[0] === "up" ? -1.35 * SP : 1.35 * SP) + 9 * h[2], 2, "rgba(255,200,87,0.6)")); label("up", 858, Y - 58, WHITE, "left", 14); label("down", 856, Y + 67, WHITE, "left", 14);
    const total = n(), f = total ? up / total : 0; label("Where they landed", 30, 352, WHITE, "left", 14);
    [["up", up, f, P, RED], ["down", down, total ? 1 - f : 0, 1 - P, BLUE]].forEach((q, i) => { const y = 368 + 58 * i; ctx.fillStyle = "#101626"; ctx.fillRect(80, y, 260, 34); ctx.fillStyle = q[4]; ctx.fillRect(80, y, 260 * q[2], 34); line(80 + 260 * q[3], y - 5, 80 + 260 * q[3], y + 39, WHITE, 2.5); label(q[0], 70, y + 22, WHITE, "right", 14); label(q[1] + (total ? "  (" + (100 * q[2]).toFixed(0) + "%)" : ""), 350, y + 22, WHITE, "left", 13); });
    label("white marks: quantum theory", 80, 500, GREY, "left", 12);
    let from = null; for (let i = 0; i < c - 1; i++) if (R[i] !== "both") from = i;
    const g = plot(500, 368, 370, 110, "Chance of 'up' after turning the last magnet", [0, 180], [0, 1], "° from the last direction measured", ""); g.draw([...Array(91)].map((_, i) => [2 * i, Math.cos(i * Math.PI / 180) ** 2]), GREY, 2, [5, 5]);
    if (from !== null) { let d = Math.abs(angles[c - 1] - angles[from] - (R[from] === "down" ? 180 : 0)) % 360; d = Math.min(d, 360 - d); if (total) dot(g.X(d), g.Y(f), 6, GOLD); } else label("needs an earlier measurement", g.X(90), 428, GREY, "center", 13);
    const say = c === 1 ? "Only two answers ever come out, whichever way you turn the magnet." : R.slice(0, c - 1).includes("both") ? "Nobody looked at which path the atom took, so that magnet changes nothing." : c === 3 && from !== null && twist(0, 2) === 0 && twist(0, 1) ? "Measuring sideways wiped out what the first magnet had found." : "Measuring sets the atom's direction, ready for the next magnet."; label(say, 30, 540, GOLD, "left", 14);
    readout("Atoms counted", String(total)); readout("Up", total ? (100 * f).toFixed(1) + "%" : "—"); readout("Theory", (100 * P).toFixed(1) + "%"); readout("Angle of the last magnet", angles[c - 1] + "°");
  });
}

if (typeof document !== "undefined") main();
