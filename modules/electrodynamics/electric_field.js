function fieldAt(x, y, charges) {
  let ex = 0, ey = 0, V = 0;
  for (const c of charges) {
    const dx = x - c.x, dy = y - c.y, d = Math.max(0.02, Math.hypot(dx, dy)), k = 8.988 * c.q;
    ex += k * dx / d ** 3; ey += k * dy / d ** 3; V += k / d;
  }
  return { ex, ey, V, E: Math.hypot(ex, ey) };
}

function traceLine(x, y, charges, sign) {
  const path = [[x, y]];
  for (let n = 0; n < 900; n++) {
    const a = fieldAt(x, y, charges);
    if (a.E < 1e-4) break;
    const h = 0.03 * sign, b = fieldAt(x + h * a.ex / a.E / 2, y + h * a.ey / a.E / 2, charges);
    x += h * b.ex / b.E; y += h * b.ey / b.E;
    path.push([x, y]);
    if (Math.abs(x) > 7 || Math.abs(y) > 5) break;
    if (charges.some(c => c.q * sign < 0 && Math.hypot(x - c.x, y - c.y) < 0.06)) break;
  }
  return path;
}

function main() {
  setSize(900, 540);
  const S = 100, X = x => 450 + S * x, Y = y => 270 - S * y;
  let charges = [], chosen = 0, stale = true, lines = [], free = null, path = [];
  const probe = { x: 0.3, y: 1.4 };
  const strength = slider("Selected charge", -5, 5, 0.5, 2, "nC", v => { if (charges[chosen]) charges[chosen].q = v; stale = true; });
  const colourMap = checkbox("Colour by potential", true, () => { stale = true; });
  const contours = checkbox("Show equipotentials", true, () => { stale = true; });
  const showLines = checkbox("Show field lines", true);
  const arrows = checkbox("Show field arrows", false);

  function load(list) { charges = list.map(([x, y, q]) => ({ x, y, q })); pick(0); free = null; path = []; stale = true; }
  function pick(n) { chosen = n; if (charges[n]) strength.set(charges[n].q); }
  const add = q => () => { if (charges.length < 8) { charges.push({ x: 4 * Math.random() - 2, y: 3 * Math.random() - 1.5, q }); pick(charges.length - 1); stale = true; } };
  button("Add +", add(2));
  button("Add −", add(-2));
  button("Remove selected", () => { charges.splice(chosen, 1); pick(0); stale = true; });
  button("Dipole", () => load([[-1.2, 0, 2], [1.2, 0, -2]]));
  button("Two like charges", () => load([[-1.2, 0, 2], [1.2, 0, 2]]));
  button("Quadrupole", () => load([[-1, 1, 2], [1, 1, -2], [1, -1, 2], [-1, -1, -2]]));
  button("Release a test charge", () => { free = { x: probe.x, y: probe.y, vx: 0, vy: 0 }; path = []; });
  load([[-1.2, 0, 2], [1.2, 0, -2]]);

  for (let n = 0; n < 8; n++) handle(() => charges[n] ? [X(charges[n].x), Y(charges[n].y)] : null, (x, y) => {
    charges[n].x = (x - 450) / S; charges[n].y = (270 - y) / S; pick(n); stale = true;
  }, 26, null, true);
  handle(() => [X(probe.x), Y(probe.y)], (x, y) => { probe.x = (x - 450) / S; probe.y = (270 - y) / S; });

  const here = () => fieldAt(probe.x, probe.y, charges);
  const crowd = () => charges.reduce((s, c) => s + 8.988 * Math.abs(c.q) / Math.hypot(probe.x - c.x, probe.y - c.y) ** 2, 0);
  challenge("With two or more charges, find a point where the field cancels", () => charges.length > 1 && here().E < 0.04 * crowd() && crowd() > 4);
  challenge("Find a point with zero potential but a strong field", () => Math.abs(here().V) < 0.4 && here().E > 10);
  challenge("Build an arrangement of 5 or more charges with zero total charge", () => charges.length >= 5 && Math.abs(charges.reduce((s, c) => s + c.q, 0)) < 0.01);

  const cell = 3, nx = 300, ny = 180, small = document.createElement("canvas");
  small.width = nx; small.height = ny;
  const sctx = small.getContext("2d"), image = sctx.createImageData(nx, ny), level = new Float32Array(nx * ny);

  function rebuild() {
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) level[j * nx + i] = Math.asinh(fieldAt(((i + 0.5) * cell - 450) / S, (270 - (j + 0.5) * cell) / S, charges).V / 6);
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const n = j * nx + i, v = level[n], a = colourMap.value ? Math.min(1, Math.abs(v) / 3) : 0;
      let rgb = v > 0 ? [8 + 190 * a, 10 + 45 * a, 18 + 45 * a] : [8 + 20 * a, 10 + 90 * a, 18 + 190 * a];
      if (contours.value && i < nx - 1 && j < ny - 1 && Math.abs(v) < 4) {
        const b = Math.floor(v * 3);
        if (b !== Math.floor(level[n + 1] * 3) || b !== Math.floor(level[n + nx] * 3)) rgb = rgb.map(q => q + 65);
      }
      image.data.set([...rgb, 255], 4 * n);
    }
    sctx.putImageData(image, 0, 0);
    lines = [];
    const total = charges.reduce((s, c) => s + c.q, 0), sign = total >= 0 ? 1 : -1;
    for (const c of charges) if (c.q * sign > 0) {
      const many = Math.round(8 * Math.abs(c.q));
      for (let n = 0; n < many; n++) {
        const a = 2 * Math.PI * (n + 0.5) / many;
        lines.push(traceLine(c.x + 0.08 * Math.cos(a), c.y + 0.08 * Math.sin(a), charges, sign));
      }
    }
    lines.sign = sign;
    stale = false;
  }

  start(dt => {
    if (stale) rebuild();
    if (free) {
      for (let n = 0; n < 40; n++) {
        const f = fieldAt(free.x, free.y, charges), h = 1 / 2400;
        free.vx += h * f.ex * 0.2; free.vy += h * f.ey * 0.2;
        free.x += h * free.vx; free.y += h * free.vy;
        if (charges.some(c => Math.hypot(free.x - c.x, free.y - c.y) < 0.1)) { free = null; break; }
      }
      if (free) { path.push([X(free.x), Y(free.y)]); if (Math.abs(free.x) > 6 || Math.abs(free.y) > 4) free = null; }
    }
    clear();
    ctx.drawImage(small, 0, 0, 900, 540);
    if (showLines.value) for (const l of lines) {
      curve(l.map(p => [X(p[0]), Y(p[1])]), "rgba(255,255,255,0.55)", 1.2);
      const n = Math.min(l.length - 2, 32);
      if (n > 4) { const p = l[n], q = l[n + lines.sign]; arrowLine(X(p[0]), Y(p[1]), X(p[0]) + 260 * (q[0] - p[0]), Y(p[1]) - 260 * (q[1] - p[1]), "rgba(255,255,255,0.75)", 1.5); }
    }
    if (arrows.value) for (let x = 25; x < 900; x += 50) for (let y = 20; y < 540; y += 50) {
      const f = fieldAt((x - 450) / S, (270 - y) / S, charges), len = 26 * f.E / (f.E + 8);
      if (f.E > 0.01) arrowLine(x, y, x + len * f.ex / f.E, y - len * f.ey / f.E, GREEN, 1.5);
    }
    charges.forEach((c, n) => {
      dot(X(c.x), Y(c.y), 13 + Math.abs(c.q), c.q > 0 ? RED : c.q < 0 ? BLUE : GREY);
      label(c.q > 0 ? "+" : c.q < 0 ? "−" : "0", X(c.x), Y(c.y) + 6, WHITE, "center", 18);
      if (n === chosen) { ctx.strokeStyle = GOLD; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(X(c.x), Y(c.y), 18 + Math.abs(c.q), 0, 2 * Math.PI); ctx.stroke(); }
    });
    if (path.length > 1) curve(path, GOLD, 2);
    if (free) dot(X(free.x), Y(free.y), 6, GOLD);
    const f = here(), len = 60 * f.E / (f.E + 10);
    if (f.E > 0.01) arrowLine(X(probe.x), Y(probe.y), X(probe.x) + len * f.ex / f.E, Y(probe.y) - len * f.ey / f.E, GREEN, 3);
    grip(X(probe.x), Y(probe.y), GREEN);
    label("Drag the charges and the green probe", 20, 28, WHITE);
    readout("Field at probe", f.E.toFixed(1) + " V/m");
    readout("Potential at probe", f.V.toFixed(1) + " V");
    readout("Direction", f.E < 0.05 ? "none" : (Math.atan2(f.ey, f.ex) * 180 / Math.PI).toFixed(0) + "°");
    readout("Total charge", charges.reduce((s, c) => s + c.q, 0).toFixed(1) + " nC");
  });
}

if (typeof document !== "undefined") main();
