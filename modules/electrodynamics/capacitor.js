const EPS0 = 8.8541878e-12;
const FILL = { "Air": [1, 3e6, "#0f1526"], "Paper": [3.5, 1.5e7, "#5a4d33"], "Glass": [7, 1e7, "#2d5566"], "Plastic film": [2.3, 2e7, "#3d5a45"] };

const capacitance = (area, gap, k) => EPS0 * k * area / gap;
function chargeStep(q, C, R, V, h) { const full = C * V; return full + (q - full) * Math.exp(-h / (R * C)); }

function main() {
  setSize(900, 560);
  let q = 0, t = 0, log = [], spark = 0, sparked = false, joined = "off", lastV = 0, stopped = 0, pulled = false, flow = 0;
  const volts = slider("Battery", 10, 500, 5, 100, "V"), area = slider("Area of each plate", 20, 400, 5, 200, "cm²"), gap = slider("Gap between the plates", 0.1, 5, 0.05, 1, "mm"), fill = select("Between the plates", Object.keys(FILL)), R = slider("Resistor", 10, 1000, 10, 100, "kΩ"), rate = slider("One second here is really", 1, 200, 1, 15, "µs");
  addPlayButton();
  const wires = { charge: button("Join to the battery", () => link("charge")), off: button("Disconnect", () => link("off")), empty: button("Join through the bulb", () => link("empty")) };
  button("Empty it", () => { q = 0; t = 0; log = []; link("off"); });
  function link(w) { if (joined === "charge" && w === "off") { lastV = q / C(); stopped = q / (C() * volts.value); } joined = w; Object.keys(wires).forEach(k => { wires[k].style.outline = k === w ? "2px solid " + GOLD : "none"; }); play(true); }
  const C = () => capacitance(area.value * 1e-4, gap.value * 1e-3, FILL[fill.value][0]), V = () => q / C(), field = () => V() / (gap.value * 1e-3); link("off");
  const PX = 330, PY = 250, GP = () => 14 + gap.value * 34, H = () => 60 + area.value * 0.4;
  handle(() => [PX + GP() / 2 + 7, PY - H() / 2 - 14], x => gap.set(Math.round(((x - PX - 7) * 2 - 14) / 34 * 20) / 20), 28);
  challenge("Charge it and stop at 63% full (±3%), which is one time constant", () => joined === "off" && Math.abs(stopped - 0.632) < 0.03);
  challenge("Disconnect it, then triple its voltage without touching the battery", () => pulled);
  challenge("Make a spark jump across the gap", () => sparked);
  challenge("Store more than 100 µJ without a spark", () => spark <= 0 && 0.5 * q * V() > 1e-4);

  start(dt => {
    const h = dt * rate.value * 1e-6, before = q; let i = 0;
    if (h && joined !== "off") { q = chargeStep(q, C(), R.value * 1e3, joined === "charge" ? volts.value : 0, h); i = (q - before) / h; }
    if (field() > FILL[fill.value][1]) { spark = 0.5; sparked = true; q *= 0.05; }
    spark = Math.max(0, spark - dt); if (joined === "off" && lastV > 5 && V() >= 3 * lastV) pulled = true;
    t += h; flow += dt * Math.sign(i) * Math.min(1, Math.abs(i) * R.value * 1e3 / volts.value + 0.02) * 90; if (h) { log.push([t * 1e6, V()]); if (log.length > 1200) log.shift(); }
    clear(); label("Drag the green dot to move the plates apart", 16, 26, WHITE);
    const g = GP(), H2 = H() / 2, L = PX - g / 2, Rr = PX + g / 2, f = Math.min(1, field() / 3e6), s = Math.min(1, Math.abs(q) / 1e-6 + V() / 600);
    ctx.fillStyle = FILL[fill.value][2]; ctx.fillRect(L, PY - H2, g, 2 * H2); const n = Math.min(14, Math.round(14 * Math.sqrt(f)));
    for (let k = 0; k < n; k++) { const y = PY - H2 + (k + 0.5) / n * 2 * H2; arrowLine(L + 2, y, Rr - 2, y, "rgba(255,200,87,0.6)", 1.5); }
    ctx.fillStyle = RED; ctx.fillRect(L - 12, PY - H2, 12, 2 * H2); ctx.fillStyle = BLUE; ctx.fillRect(Rr, PY - H2, 12, 2 * H2); const m = Math.round(12 * s); for (let k = 0; k < m; k++) { const y = PY - H2 + (k + 0.5) / m * 2 * H2 + 5; label("+", L - 6, y, WHITE, "center", 14); label("−", Rr + 6, y, WHITE, "center", 14); }
    grip(Rr + 7, PY - H2 - 14, GREEN);
    if (spark > 0) for (let k = 0; k < 2; k++) { const p = [[L, PY + 20]]; for (let j = 1; j < 9; j++) p.push([L + g * j / 9, PY + 20 + 34 * (Math.random() - 0.5)]); p.push([Rr, PY + 20]); curve(p, WHITE, 3); }
    const on = joined === "charge", bulb = joined === "empty", lower = 455, lw = "#8894b5"; line(L - 12, PY, 120, PY, lw, 3); line(Rr + 12, PY, 540, PY, lw, 3); line(120, PY, 120, lower, lw, 3); line(540, PY, 540, lower, lw, 3);
    ctx.fillStyle = "#1a2030"; ctx.fillRect(104, 320, 32, 60); ctx.strokeStyle = VIOLET; ctx.lineWidth = 2.5; ctx.strokeRect(104, 320, 32, 60); label(R.value + " kΩ", 96, 355, VIOLET, "right", 13);
    line(120, lower, 250, lower, lw, 3); line(540, lower, 410, lower, lw, 3);
    if (on) { line(250, lower, 322, lower, lw, 3); line(338, lower, 410, lower, lw, 3); line(322, lower - 24, 322, lower + 24, RED, 4); line(338, lower - 13, 338, lower + 13, WHITE, 7); label(volts.value + " V", 330, lower + 44, WHITE, "center", 14); }
    else if (bulb) { line(250, lower, 410, lower, lw, 3); const b = Math.min(1, V() / 100), z = ctx.createRadialGradient(330, lower, 4, 330, lower, 25 + 45 * b); z.addColorStop(0, "rgba(255,225,140," + b + ")"); z.addColorStop(1, "rgba(255,200,87,0)"); dot(330, lower, 25 + 45 * b, z); dot(330, lower, 17, "rgba(255,232,170," + (0.12 + 0.88 * b) + ")"); ctx.strokeStyle = GOLD; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(330, lower, 17, 0, 2 * Math.PI); ctx.stroke(); }
    else { line(250, lower, 300, lower - 34, GREEN, 4); label("switch open", 330, lower + 24, GREY, "center", 13); }
    if (Math.abs(i) > 1e-9) { const path = [[322, lower], [120, lower], [120, PY], [L - 12, PY]], path2 = [[Rr + 12, PY], [540, PY], [540, lower], [338, lower]]; [path, path2].forEach(p => { const len = p.slice(1).map((a, k) => Math.hypot(a[0] - p[k][0], a[1] - p[k][1])), all = len.reduce((a, b) => a + b, 0); for (let d = ((flow % 40) + 40) % 40; d < all; d += 40) { let r = d, k = 0; while (r > len[k]) r -= len[k++]; dot(p[k][0] + (p[k + 1][0] - p[k][0]) * r / len[k], p[k][1] + (p[k + 1][1] - p[k][1]) * r / len[k], 3.5, GOLD); } }); }
    const tau = R.value * 1e3 * C() * 1e6, span = Math.max(60, rate.value * 6), a = plot(610, 60, 265, 170, "Voltage across the plates", [Math.max(0, t * 1e6 - span), Math.max(span, t * 1e6)], [0, Math.max(volts.value * 1.1, ...log.map(p => p[1] * 1.05))], "µs", "V"); line(610, a.Y(volts.value), 875, a.Y(volts.value), GREY, 1, [5, 5]); a.draw(log, GREEN, 2.5);
    const say = joined === "off" ? ["Nothing is joined, so the charge is trapped.", "Pull the plates apart and the voltage rises,", "because you do work against their pull."] : on ? ["The battery pushes charge on, quickly at", "first and then slower as it fills.", "One time constant fills it to 63%."] : ["The trapped energy drains through the", "bulb. One time constant leaves 37%."]; say.forEach((p, k) => label(p, 610, 290 + 21 * k, GREY, "left", 13)); label(fill.value + " breaks down at " + FILL[fill.value][1] / 1e6 + " million V/m", 610, 380, GREY, "left", 13); ctx.fillStyle = "#1a2030"; ctx.fillRect(610, 394, 265, 14); const used = Math.min(1, field() / FILL[fill.value][1]); ctx.fillStyle = used > 0.8 ? RED : GOLD; ctx.fillRect(610, 394, 265 * used, 14);
    readout("Capacitance", C() * 1e12 < 1000 ? (C() * 1e12).toFixed(0) + " pF" : (C() * 1e9).toFixed(2) + " nF"); readout("Voltage", V().toFixed(0) + " V"); readout("Charge", (q * 1e9).toFixed(1) + " nC"); readout("Energy stored", (0.5 * q * V() * 1e6).toFixed(2) + " µJ"); readout("Time constant", tau.toFixed(1) + " µs");
  });
}

if (typeof document !== "undefined") main();
