const KM_C = 299792.458;

function comovingMpc(z) {
  let s = 0; const n = 100, h = z / n;
  for (let i = 0; i < n; i++) s += h / Math.sqrt(0.31 * (1 + (i + 0.5) * h) ** 3 + 0.69);
  return KM_C / 67.7 * s;
}

function einsteinRadius(mass, zl, zs) {
  if (zs <= zl) return 0;
  const l = comovingMpc(zl), s = comovingMpc(zs), Dl = l / (1 + zl), Ds = s / (1 + zs), Dls = (s - l) / (1 + zs);
  return Math.sqrt(4 * 4.30091e-9 * mass / (KM_C * KM_C) * Dls / (Dl * Ds)) * 206264.806;
}

function bendAt(x, y, E, kind, shear) {
  const r2 = x * x + y * y, k = kind === "point" ? E * E / Math.max(1e-9, r2) : E / Math.sqrt(Math.max(1e-9, r2));
  return [k * x + shear * x, k * y - shear * y];
}

function main() {
  setSize(900, 560);
  const KINDS = {
    "A galaxy": { kind: "sis", mass: 4e11, half: 3.2 }, "A black hole": { kind: "point", mass: 4e11, half: 3.2 }, "A cluster of galaxies": { kind: "sis", mass: 1.2e14, half: 60 }
  };
  const N = 270, X0 = 16, Y0 = 40, S = 500, T = 512;
  const lens = [0, 0], source = [0.45, 0.3];
  let info = { count: 1, bright: 1 }, stale = true, texture, moved = false;
  const what = select("The lens", Object.keys(KINDS), () => { stale = true; paintSource(); });
  const mass = slider("Mass of the lens", 0.1, 4, 0.05, 1, "×", () => { stale = true; });
  const shear = slider("Pull from neighbours (shear)", 0, 0.3, 0.01, 0, "", () => { stale = true; });
  const zl = slider("Redshift of the lens", 0.1, 2, 0.05, 0.5, "", () => { stale = true; });
  const zs = slider("Redshift of the source", 0.1, 5, 0.05, 2, "", () => { stale = true; });
  const ghost = checkbox("Show where the source really is", true);
  button("One galaxy", () => { what.set("A galaxy"); mass.set(1); shear.set(0); zl.set(0.5); zs.set(2); lens[0] = lens[1] = 0; source[0] = 0.5; source[1] = 0; paintSource(); stale = true; });
  button("Cluster and arcs", () => { what.set("A cluster of galaxies"); mass.set(1); shear.set(0.08); zl.set(0.4); zs.set(2); lens[0] = lens[1] = 0; paintSource(); stale = true; });
  button("No lens", () => { mass.set(0.1); zs.set(0.1); zl.set(0.1); stale = true; });
  const k = () => KINDS[what.value], unit = () => S / 2 / k().half, E = () => einsteinRadius(k().mass * mass.value, zl.value, zs.value);
  const single = () => k().half < 10;
  const board = document.createElement("canvas"); board.width = board.height = T;
  const picture = document.createElement("canvas"); picture.width = picture.height = N;
  const field = [...Array(300)].map(() => [Math.random(), Math.random(), 4 + 9 * Math.random() ** 2, Math.random() * Math.PI, 0.35 + 0.6 * Math.random(), Math.random()]);
  function paintSource() {
    const g = board.getContext("2d"); g.fillStyle = "#04050a"; g.fillRect(0, 0, T, T); g.globalCompositeOperation = "lighter";
    const blob = (x, y, r, turn, flat, inner, outer) => { g.save(); g.translate(x, y); g.rotate(turn); g.scale(1, flat); const c = g.createRadialGradient(0, 0, 0, 0, 0, r); c.addColorStop(0, inner); c.addColorStop(0.35, outer); c.addColorStop(1, "rgba(0,0,0,0)"); g.fillStyle = c; g.beginPath(); g.arc(0, 0, r, 0, 2 * Math.PI); g.fill(); g.restore(); };
    if (single()) {
      blob(T / 2, T / 2, 200, 0.5, 0.7, "rgba(255,225,170,0.9)", "rgba(70,120,255,0.42)");
      g.save(); g.translate(T / 2, T / 2); g.rotate(0.5); g.scale(1, 0.7);
      for (let arm = 0; arm < 2; arm++) for (let i = 0; i < 70; i++) { const a = arm * Math.PI + i * 0.075, r = 22 + i * 2.1; g.fillStyle = i % 9 === 0 ? "rgba(255,120,170,0.5)" : "rgba(130,180,255,0.3)"; g.beginPath(); g.arc(r * Math.cos(a), r * Math.sin(a), 13 - i * 0.09, 0, 2 * Math.PI); g.fill(); }
      g.restore();
    } else field.forEach(f => blob(f[0] * T, f[1] * T, f[2] * 1.5, f[3], f[4], f[5] < 0.5 ? "rgba(190,215,255,1)" : "rgba(255,225,190,1)", f[5] < 0.5 ? "rgba(70,130,255,0.7)" : "rgba(255,140,70,0.6)"));
    g.globalCompositeOperation = "source-over"; texture = g.getImageData(0, 0, T, T).data;
  }
  paintSource();
  handle(() => [X0 + S / 2 + lens[0] * unit(), Y0 + S / 2 + lens[1] * unit()], (x, y) => { const h = k().half * 0.95; lens[0] = Math.max(-h, Math.min(h, (x - X0 - S / 2) / unit())); lens[1] = Math.max(-h, Math.min(h, (y - Y0 - S / 2) / unit())); stale = true; }, 20);
  handle(() => single() && ghost.value ? [X0 + S / 2 + source[0] * unit(), Y0 + S / 2 + source[1] * unit()] : null, (x, y) => { source[0] = Math.max(-3, Math.min(3, (x - X0 - S / 2) / unit())); source[1] = Math.max(-3, Math.min(3, (y - Y0 - S / 2) / unit())); stale = true; }, 24);

  function render() {
    const g = picture.getContext("2d"), im = g.createImageData(N, N), h = k().half, e = E(), one = single(), mask = new Uint8Array(N * N), R = 0.62, core = 0.05, gam = e ? shear.value : 0;
    let hit = 0;
    for (let j = 0; j < N; j++) for (let i = 0; i < N; i++) {
      const x = (2 * (i + 0.5) / N - 1) * h, y = (2 * (j + 0.5) / N - 1) * h, b = bendAt(x - lens[0], y - lens[1], e, k().kind, gam), bx = x - b[0], by = y - b[1], q = 4 * (j * N + i);
      let u, v;
      if (one) { u = (bx - source[0]) / R / 2 + 0.5; v = (by - source[1]) / R / 2 + 0.5; if (Math.hypot(bx - source[0], by - source[1]) < core) { mask[j * N + i] = 1; hit++; } }
      else { u = bx / h / 2.4 + 0.5; v = by / h / 2.4 + 0.5; u -= Math.floor(u); v -= Math.floor(v); }
      im.data[q + 3] = 255;
      if (u < 0 || v < 0 || u >= 1 || v >= 1) { im.data[q] = 4; im.data[q + 1] = 5; im.data[q + 2] = 10; continue; }
      const fx = Math.max(0, Math.min(T - 1.01, u * T - 0.5)), fy = Math.max(0, Math.min(T - 1.01, v * T - 0.5)), i0 = Math.floor(fx), j0 = Math.floor(fy), a = fx - i0, c = fy - j0, p = 4 * (j0 * T + i0);
      for (let n = 0; n < 3; n++) im.data[q + n] = (texture[p + n] * (1 - a) + texture[p + 4 + n] * a) * (1 - c) + (texture[p + 4 * T + n] * (1 - a) + texture[p + 4 * T + 4 + n] * a) * c;
    }
    g.putImageData(im, 0, 0);
    let count = 0; const todo = [];
    for (let s = 0; s < N * N; s++) if (mask[s] === 1) {
      let size = 0; todo.push(s); mask[s] = 2;
      while (todo.length) { const q = todo.pop(), i = q % N, j = (q - i) / N; size++; for (let dj = -1; dj < 2; dj++) for (let di = -1; di < 2; di++) { const a = i + di, b = j + dj; if (a >= 0 && b >= 0 && a < N && b < N && mask[b * N + a] === 1) { mask[b * N + a] = 2; todo.push(b * N + a); } } }
      if (size > 3) count++;
    }
    info = { count, bright: hit / (Math.PI * core * core / (2 * h / N) ** 2) }; stale = false;
  }
  const offset = () => Math.hypot(source[0] - lens[0], source[1] - lens[1]);
  challenge("Line everything up to make a perfect Einstein ring", () => single() && E() > 0.6 && offset() < 0.08 && shear.value < 0.015);
  challenge("Split one galaxy into four separate images", () => single() && info.count === 4);
  challenge("Bring the source closer than the lens and watch the bending vanish", () => zs.value <= zl.value && zl.value > 0.3);

  start(() => {
    if (stale) render();
    clear(); ctx.imageSmoothingEnabled = true; ctx.drawImage(picture, X0, Y0, S, S);
    const lx = X0 + S / 2 + lens[0] * unit(), ly = Y0 + S / 2 + lens[1] * unit(), e = E();
    ctx.save(); ctx.beginPath(); ctx.rect(X0, Y0, S, S); ctx.clip();
    if (k().kind === "sis") {
      const glow = (x, y, r) => { const g = ctx.createRadialGradient(x, y, 0, x, y, r); g.addColorStop(0, "rgba(255,226,170,0.95)"); g.addColorStop(0.25, "rgba(255,190,110,0.5)"); g.addColorStop(1, "rgba(255,170,90,0)"); dot(x, y, r, g); };
      glow(lx, ly, single() ? 42 : 34); if (!single()) for (let i = 1; i < 22; i++) { const a = i * 2.4, r = 21 * Math.sqrt(i); glow(lx + r * Math.cos(a), ly + 0.8 * r * Math.sin(a), 8 + (i * 7) % 9); }
    } else dot(lx, ly, 9, "#000000");
    if (e) { ctx.strokeStyle = "rgba(140,233,154,0.45)"; ctx.setLineDash([4, 6]); ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(lx, ly, e * unit(), 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]); }
    ctx.restore();
    grip(lx, ly, GREEN); label("lens", lx + 16, ly + 24, GREEN, "left", 12);
    if (single() && ghost.value) { const x = X0 + S / 2 + source[0] * unit(), y = Y0 + S / 2 + source[1] * unit(); ctx.strokeStyle = GOLD; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, 14, 0, 2 * Math.PI); ctx.stroke(); dot(x, y, 4, GOLD); label("real position", x + 19, y - 9, GOLD, "left", 12); }
    label(single() ? "Drag the lens, or the hidden galaxy behind it" : "Drag the cluster across the background galaxies", 16, 26, WHITE);
    const step = single() ? 1 : 20; line(X0 + 14, Y0 + S - 16, X0 + 14 + step * unit(), Y0 + S - 16, WHITE, 3); label(step + "″", X0 + 14, Y0 + S - 24, WHITE, "left", 12);

    const gx = 556, gy = 120, w = 314, dl = comovingMpc(zl.value), ds = comovingMpc(zs.value), far = Math.max(dl, ds) * 1.08, Lx = gx + dl / far * w, Sx = gx + ds / far * w, tilt = e ? 44 : 0;
    label("Side view", gx, 66, WHITE, "left", 14);
    line(gx, gy, gx + w, gy, "#262b3d", 1);
    ctx.save(); ctx.beginPath(); ctx.rect(gx - 8, 72, w + 16, 96); ctx.clip();
    if (e) { [1, -1].forEach(s => { line(Sx, gy, Lx, gy + s * tilt, BLUE, 2); line(Lx, gy + s * tilt, gx, gy, BLUE, 2); line(Lx, gy + s * tilt, Sx, gy + s * tilt * (Sx - gx) / Math.max(1, Lx - gx) * 0.999, "#33506b", 1, [4, 4]); }); }
    ctx.restore();
    dot(gx, gy, 6, GREEN); dot(Lx, gy, 11, k().kind === "point" ? "#2a2f42" : GOLD); dot(Sx, gy, 7, BLUE);
    label("you", gx, gy + 26, GREEN, "center", 12); label("lens", Lx, gy + 72, GOLD, "center", 12); label("source", Sx, gy + 26, BLUE, "center", 12);
    label("light bends towards the mass, so you see it", gx - 6, 232, GREY, "left", 13); label("coming from the wrong place", gx - 6, 250, GREY, "left", 13);
    const m = k().mass * mass.value, p = Math.floor(Math.log10(m)), sup = String(p).split("").map(d => "⁰¹²³⁴⁵⁶⁷⁸⁹"[d]).join("");
    label("Weighing with a ruler", gx, 306, WHITE, "left", 14);
    label("The ring radius tells you the mass inside", gx, 330, GREY, "left", 13); label("it, dark matter included.", gx, 348, GREY, "left", 13);
    label((m / 10 ** p).toFixed(1) + " × 10" + sup + " Suns", gx, 386, GOLD, "left", 22);
    if (!e) label("The source is not behind the lens, so nothing bends.", gx, 424, RED, "left", 12);
    label("The dashed circle marks the Einstein ring.", gx, 524, GREY, "left", 12);
    readout("Einstein radius", e.toFixed(2) + "″");
    readout("Images", !single() ? "many" : e && offset() < 0.08 && shear.value < 0.015 ? "a ring" : String(info.count));
    readout("Brighter by", single() ? info.bright.toFixed(1) + "×" : "—");
    readout("Distance to the source", (ds / 1000 * 3.2616).toFixed(1) + " billion ly");
  });
}

if (typeof document !== "undefined") main();
