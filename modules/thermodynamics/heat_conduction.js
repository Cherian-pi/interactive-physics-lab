const STUFF = { "Copper": [401, 3.45e6, "#d98a5b"], "Aluminium": [237, 2.42e6, "#b9c4d6"], "Iron": [80, 3.5e6, "#8792a8"], "Glass": [1, 2.1e6, "#7fb6c9"], "Wood": [0.15, 1.1e6, "#a9824f"] };
const NX = 56, NY = 40, CELL = 0.005;

function heatStep(p, h) {
  const { T, k, c, fixed, next } = p;
  for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) {
    const i = y * NX + x; if (fixed[i]) { next[i] = T[i]; continue; }
    let flow = 0; const add = j => { flow += 2 * k[i] * k[j] / (k[i] + k[j]) * (T[j] - T[i]); };
    if (x) add(i - 1); if (x < NX - 1) add(i + 1); if (y) add(i - NX); if (y < NY - 1) add(i + NX);
    next[i] = T[i] + h / (CELL * CELL * c[i]) * flow;
  }
  p.T = next; p.next = T;
}

function safeStep(p) { let top = 0; for (let i = 0; i < NX * NY; i++) top = Math.max(top, p.k[i] / p.c[i]); return 0.2 * CELL * CELL / top; }

function newPlate(kind) {
  const n = NX * NY, [k, c] = STUFF[kind]; return { T: new Float64Array(n).fill(20), next: new Float64Array(n), k: new Float64Array(n).fill(k), c: new Float64Array(n).fill(c), fixed: new Uint8Array(n), wood: new Uint8Array(n) };
}

function main() {
  setSize(900, 560);
  const X0 = 16, Y0 = 44, S = 10; let p, t = 0, probe = [27, 20], painting = false, log = [], straight = false, shielded = 0, untouched = true;
  const plate = select("Plate made of", Object.keys(STUFF), clear0), brush = select("Paint with", ["Heat to 100 °C", "Cool to 0 °C", "Always 100 °C", "Always 0 °C", "Wooden block", "Rub out"]), size = slider("Size of the brush", 1, 8, 1, 3, "cells"), rate = slider("One second here is really, 10ˣ s, x =", -1, 4, 0.1, 0.3, "");
  addPlayButton(); button("Fresh plate", clear0); button("Hot side, cold side", () => { clear0(); for (let y = 0; y < NY; y++) for (let x = 0; x < 2; x++) { hold(y * NX + x, 100); hold(y * NX + NX - 1 - x, 0); } });
  const hold = (i, v) => { p.T[i] = v; p.fixed[i] = 1; }; function clear0() { p = newPlate(plate.value); t = 0; log = []; untouched = true; shielded = 0; } clear0();
  const spot = q => [Math.floor((q[0] - X0) / S), Math.floor((q[1] - Y0) / S)], px = () => X0 + (probe[0] + 0.5) * S, py = () => Y0 + (probe[1] + 0.5) * S;
  handle(() => [px(), py()], (x, y) => { const c = spot([x, y]); probe = [Math.max(0, Math.min(NX - 1, c[0])), Math.max(0, Math.min(NY - 1, c[1]))]; log = []; untouched = false; }, 20);
  function paint(q) { const [cx, cy] = spot(q), r = size.value, base = STUFF[plate.value]; for (let y = cy - r; y <= cy + r; y++) for (let x = cx - r; x <= cx + r; x++) { if (x < 0 || y < 0 || x >= NX || y >= NY || (x - cx) ** 2 + (y - cy) ** 2 > r * r) continue; const i = y * NX + x, b = brush.value; if (Math.hypot(x - probe[0], y - probe[1]) < 5) untouched = false; if (b === "Heat to 100 °C") { p.T[i] = 100; } else if (b === "Cool to 0 °C") p.T[i] = 0; else if (b === "Always 100 °C") hold(i, 100); else if (b === "Always 0 °C") hold(i, 0); else { const w = b === "Wooden block" ? STUFF.Wood : base; p.k[i] = w[0]; p.c[i] = w[1]; p.wood[i] = b === "Wooden block" ? 1 : 0; p.fixed[i] = 0; } } }
  canvas.style.touchAction = "none";
  canvas.addEventListener("pointerdown", e => { const q = pointer(e), c = spot(q); if (held || c[0] < 0 || c[1] < 0 || c[0] >= NX || c[1] >= NY) return; painting = true; paint(q); }); canvas.addEventListener("pointermove", e => { if (painting) paint(pointer(e)); }); ["pointerup", "pointercancel", "pointerleave"].forEach(n => canvas.addEventListener(n, () => { painting = false; }));
  const here = () => p.T[probe[1] * NX + probe[0]], row = () => [...Array(NX)].map((_, x) => p.T[probe[1] * NX + x]);
  challenge("Warm the thermometer above 50 °C without painting within 5 cells of it", () => untouched && here() > 50);
  challenge("Keep one side hot and the other cold until the temperature falls in a straight line", () => straight);
  challenge("Keep the thermometer below 30 °C for 5 seconds with something always hot within 10 cells of it", () => shielded > 5);
  const colour = T => { const u = Math.max(0, Math.min(1, T / 100)); return u < 0.2 ? [20 + 30 * u / 0.2, 60 + 20 * u / 0.2, 190 - 80 * u / 0.2] : [50 + 205 * Math.min(1, (u - 0.2) / 0.4), 80 - 35 * Math.min(1, (u - 0.2) / 0.25) + 190 * Math.max(0, (u - 0.55) / 0.45), 110 - 90 * Math.min(1, (u - 0.2) / 0.4) + 90 * Math.max(0, (u - 0.8) / 0.2)]; };
  const picture = document.createElement("canvas"); picture.width = NX; picture.height = NY; const im = picture.getContext("2d").createImageData(NX, NY);

  start(dt => {
    let T = dt * 10 ** rate.value, slow = false; if (T) { const h = safeStep(p), n = Math.ceil(T / h), m = Math.min(400, n); slow = n > m; const q = slow ? h : T / n; for (let i = 0; i < m; i++) heatStep(p, q); T = m * q; t += T; log.push([t, here()]); if (log.length > 900) log.shift(); }
    const r = row(), cold = r[NX - 3], hot = r[2]; let bad = 0; for (let x = 2; x < NX - 2; x++) bad = Math.max(bad, Math.abs(r[x] - (hot + (cold - hot) * (x - 2) / (NX - 5)))); straight = straight || (Math.abs(hot - cold) > 60 && bad < 2.5 && !p.wood.some(Boolean));
    let near = false; for (let y = 0; y < NY; y++) for (let x = 0; x < NX; x++) { const i = y * NX + x; if (p.fixed[i] && p.T[i] > 99 && Math.hypot(x - probe[0], y - probe[1]) <= 10) near = true; const c = colour(p.T[i]), w = p.wood[i] ? 0.55 : 1; im.data[4 * i] = c[0] * w; im.data[4 * i + 1] = c[1] * w; im.data[4 * i + 2] = c[2] * w; im.data[4 * i + 3] = 255; }
    shielded = near && here() < 30 && t > 1 ? shielded + dt : 0;
    picture.getContext("2d").putImageData(im, 0, 0); clear(); label("Paint on the plate. Drag the green thermometer.", 16, 28, WHITE); ctx.imageSmoothingEnabled = true; ctx.drawImage(picture, X0, Y0, NX * S, NY * S);
    ctx.fillStyle = "rgba(210,165,100,0.65)"; for (let i = 0; i < NX * NY; i++) { const x = X0 + (i % NX) * S, y = Y0 + Math.floor(i / NX) * S; if (p.wood[i]) ctx.fillRect(x + 1, y + 4, S - 2, 2); if (p.fixed[i] && (i + Math.floor(i / NX)) % 2) dot(x + 5, y + 5, 1.6, WHITE); }
    line(X0, py(), X0 + NX * S, py(), "rgba(255,255,255,0.35)", 1, [5, 5]); grip(px(), py(), GREEN); ctx.fillStyle = "rgba(5,6,11,0.8)"; const lx = px() > 480 ? px() - 78 : px() + 16; ctx.fillRect(lx, py() - 26, 62, 22); label(here().toFixed(1) + " °C", lx + 4, py() - 10, WHITE, "left", 13);
    for (let i = 0; i < 200; i++) { ctx.fillStyle = "rgb(" + colour(i / 2).map(Math.round).join(",") + ")"; ctx.fillRect(16 + i, 462, 1.5, 12); } label("0 °C", 16, 490, GREY, "left", 12); label("100 °C", 216, 490, GREY, "right", 12); label("white dots: always kept at that temperature", 240, 473, GREY, "left", 12);
    const g = plot(615, 70, 260, 150, "Along the dotted line", [0, 28], [0, 100], "cm", "°C"); g.draw(r.map((v, x) => [x / 2, v]), GOLD, 2.5); dot(g.X(probe[0] / 2), g.Y(here()), 5, GREEN); const a = log.length ? log[0][0] : 0, h = plot(615, 285, 260, 130, "At the thermometer", [a, Math.max(a + 1, t)], [0, 100], "s", "°C"); h.draw(log, GREEN, 2);
    ["Heat always spreads from hot to cold, fastest", "where the temperature changes most sharply.", "Metals pass it on hundreds of times faster", "than glass or wood."].forEach((q, i) => label(q, 615, 460 + 20 * i, GREY, "left", 12)); if (slow) label("Running as fast as this device allows", 16, 520, GOLD, "left", 12);
    const D = STUFF[plate.value][0] / STUFF[plate.value][1]; readout("Thermometer", here().toFixed(1) + " °C"); readout("Real time passed", t < 120 ? t.toFixed(1) + " s" : t < 7200 ? (t / 60).toFixed(1) + " min" : (t / 3600).toFixed(1) + " hours"); readout("Conductivity", STUFF[plate.value][0] + " W/m K"); const cross = 0.05 ** 2 / (2 * D); readout("Time to spread about 5 cm", cross < 120 ? cross.toFixed(0) + " s" : cross < 7200 ? (cross / 60).toFixed(0) + " min" : (cross / 3600).toFixed(1) + " hours");
  });
}

if (typeof document !== "undefined") main();
