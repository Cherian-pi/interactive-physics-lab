function makeGas(n, width, height, meanSquare, r) {
  const gas = [];
  const cols = Math.ceil(Math.sqrt(n * width / height)), rows = Math.ceil(n / cols);
  for (let k = 0; k < n; k++) {
    const angle = 2 * Math.PI * Math.random();
    const v = Math.sqrt(-meanSquare * Math.log(1 - Math.random()));
    gas.push({
      x: r + (k % cols + 0.5) * (width - 2 * r) / cols, y: r + (Math.floor(k / cols) + 0.5) * (height - 2 * r) / rows,
      vx: v * Math.cos(angle), vy: v * Math.sin(angle)
    });
  }
  return gas;
}

function meanSquareSpeed(gas) {
  return gas.reduce((sum, p) => sum + p.vx * p.vx + p.vy * p.vy, 0) / gas.length;
}

function gasStep(gas, dt, width, height, r, wallSpeed) {
  let push = 0;
  for (const p of gas) {
    p.x += p.vx * dt; p.y += p.vy * dt;
    if (p.x < r) { p.x = r; push += 2 * Math.abs(p.vx); p.vx = Math.abs(p.vx); }
    if (p.y < r) { p.y = r; push += 2 * Math.abs(p.vy); p.vy = Math.abs(p.vy); }
    if (p.y > height - r) { p.y = height - r; push += 2 * Math.abs(p.vy); p.vy = -Math.abs(p.vy); }
    if (p.x > width - r) {
      p.x = width - r;
      if (p.vx > wallSpeed) { push += 2 * (p.vx - wallSpeed); p.vx = 2 * wallSpeed - p.vx; }
    }
  }
  const order = gas.slice().sort((a, b) => a.x - b.x);
  for (let i = 0; i < order.length; i++) {
    const a = order[i];
    for (let j = i + 1; j < order.length && order[j].x - a.x < 2 * r; j++) {
      const b = order[j], dx = b.x - a.x, dy = b.y - a.y, d2 = dx * dx + dy * dy;
      if (d2 >= 4 * r * r || d2 === 0) continue;
      const along = (b.vx - a.vx) * dx + (b.vy - a.vy) * dy;
      if (along >= 0) continue;
      const s = along / d2;
      a.vx += s * dx; a.vy += s * dy; b.vx -= s * dx; b.vy -= s * dy;
    }
  }
  return push;
}

function main() {
  setSize(900, 560);
  const X = 30, Y = 60, boxH = 280, r = 2, full = 540;
  const heat0 = 300, msAt300 = 160 * 160;
  let gas, wall = 540, target = 540, pushes = [], bins = new Array(30).fill(0), t = 0, ratio = 1;

  const number = slider("Number of particles", 50, 400, 10, 250, "", reset);
  const temp = slider("Set temperature", 100, 900, 10, 300, "K", v => rescale(v));
  const mode = select("Walls", ["Kept at set temperature", "Insulated"]);
  const speed = slider("Playback speed", 0.2, 2, 0.1, 1, "×");

  const T = () => heat0 * meanSquareSpeed(gas) / msAt300;
  function rescale(v) {
    const s = Math.sqrt(v / T());
    gas.forEach(p => { p.vx *= s; p.vy *= s; });
    settle();
  }
  function settle() { pushes = []; bins.fill(0); }
  function reset() {
    wall = target = full; t = 0;
    gas = makeGas(number.value, wall, boxH, msAt300 * temp.value / heat0, r);
    settle();
  }

  addPlayButton();
  button("⟲ Reset", reset);
  button("Heat +100 K", () => { const v = Math.min(900, T() + 100); temp.set(v); rescale(v); });
  button("Cool −100 K", () => { const v = Math.max(100, T() - 100); temp.set(v); rescale(v); });
  reset();
  handle(() => [X + wall + 12, Y + boxH / 2], x => { target = Math.max(180, Math.min(full, x - X - 12)); }, 40);

  let startT = 0, startWall = 0;
  challenge("Halve the volume at constant temperature", () => mode.value !== "Insulated" && wall < full / 2 + 3);
  challenge("Heat the gas above 500 K using only the piston (insulated walls)", () => {
    if (mode.value !== "Insulated" || wall > full - 5) { startT = T(); startWall = wall; }
    return mode.value === "Insulated" && startT < 350 && wall < startWall - 100 && T() > 500;
  });
  challenge("Squeeze the gas until it is 10% away from ideal (P A / N k T above 1.10)", () => pushes.length > 250 && ratio > 1.1);

  function drawSpeeds() {
    const x = 60, y = 400, w = 510, h = 115, top = 620;
    label("Speeds of the particles, with the Maxwell-Boltzmann curve for this temperature", x, y - 12, WHITE);
    ctx.strokeStyle = "#262b3d"; ctx.lineWidth = 1; ctx.strokeRect(x, y, w, h);
    const total = bins.reduce((a, b) => a + b, 0) || 1, bw = top / bins.length;
    const ms = meanSquareSpeed(gas), scale = h / 0.0062;
    ctx.fillStyle = "rgba(76,201,240,0.55)";
    bins.forEach((b, k) => { const hh = Math.min(h, b / total / bw * scale); ctx.fillRect(x + k * w / bins.length, y + h - hh, w / bins.length - 1, hh); });
    const pts = [];
    for (let v = 0; v <= top; v += 5) pts.push([x + v / top * w, y + h - Math.min(h, 2 * v / ms * Math.exp(-v * v / ms) * scale)]);
    curve(pts, GOLD, 2);
    label("slow", x, y + h + 18, GREY, "left", 13); label("fast", x + w, y + h + 18, GREY, "right", 13);
  }

  start(frameDt => {
    const dt = frameDt * speed.value;
    let push = 0;
    if (dt) {
      const n = 8, h = dt / n;
      for (let k = 0; k < n; k++) {
        const move = Math.max(-22 * h, Math.min(22 * h, target - wall));
        wall += move;
        push += gasStep(gas, h, wall, boxH, r, move / h);
      }
      if (Math.abs(target - wall) > 0.5) settle();
      if (mode.value !== "Insulated") {
        const s = Math.sqrt(temp.value / T());
        gas.forEach(p => { p.vx *= s; p.vy *= s; });
      }
      t += dt;
      pushes.push([push, dt]);
      if (pushes.length > 600) pushes.shift();
      if (bins.reduce((a, b) => a + b, 0) > 60000) bins = bins.map(b => b / 2);
      gas.forEach(p => { const b = Math.floor(Math.hypot(p.vx, p.vy) / 620 * bins.length); if (b < bins.length) bins[b]++; });
    }
    const time = pushes.reduce((a, b) => a + b[1], 0) || 1;
    const pressure = pushes.reduce((a, b) => a + b[0], 0) / time / (2 * (wall + boxH));
    const ideal = gas.length * meanSquareSpeed(gas) / 2 / (wall * boxH);
    ratio = pressure / ideal;

    clear();
    label("Drag the piston", 30, 34, GREY);
    ctx.strokeStyle = WHITE; ctx.lineWidth = 3;
    ctx.beginPath(); ctx.moveTo(X + full + 40, Y); ctx.lineTo(X, Y); ctx.lineTo(X, Y + boxH); ctx.lineTo(X + full + 40, Y + boxH); ctx.stroke();
    ctx.fillStyle = "#56607e"; ctx.fillRect(X + wall, Y + 2, 24, boxH - 4);
    line(X + wall + 24, Y + boxH / 2, X + full + 90, Y + boxH / 2, "#56607e", 8);
    grip(X + wall + 12, Y + boxH / 2, GOLD);
    for (const p of gas) {
      const v = Math.min(1, Math.hypot(p.vx, p.vy) / 400);
      dot(X + p.x, Y + p.y, 3, "hsl(" + (210 - 200 * v) + ",90%,62%)");
    }

    const gx = 740, unit = 250 * msAt300 / 2 / (full * boxH);
    [["P", pressure / unit / 4, RED], ["A", wall / full, BLUE], ["T", T() / 1200, GOLD]].forEach(([name, v, colour], k) => {
      ctx.strokeStyle = "#38405c"; ctx.lineWidth = 1; ctx.strokeRect(gx + k * 48, 90, 26, 250);
      const hh = 250 * Math.max(0, Math.min(1, v));
      ctx.fillStyle = colour; ctx.fillRect(gx + k * 48, 340 - hh, 26, hh);
      label(name, gx + 13 + k * 48, 362, colour, "center", 16);
    });
    drawSpeeds();
    readout("Temperature", T().toFixed(0) + " K");
    readout("Area (2D volume)", (100 * wall / full).toFixed(0) + "%");
    readout("Pressure, relative", (pressure / unit).toFixed(2));
    readout("P A / N k T", ratio.toFixed(2));
  });
}

if (typeof document !== "undefined") main();
