function solveCircuit(count, parts) {
  const group = [...Array(count).keys()];
  const root = n => { while (group[n] !== n) n = group[n]; return n; };
  parts.forEach(p => { group[root(p.a)] = root(p.b); });
  const index = Array(count).fill(-1);
  let size = 0;
  for (let n = 0; n < count; n++) if (root(n) !== n) index[n] = size++;
  const A = Array.from({ length: size }, () => new Float64Array(size + 1));
  for (const p of parts) {
    const g = 1 / p.R, i = index[p.a], j = index[p.b], push = p.emf * g;
    if (i >= 0) { A[i][i] += g; A[i][size] -= push; if (j >= 0) A[i][j] -= g; }
    if (j >= 0) { A[j][j] += g; A[j][size] += push; if (i >= 0) A[j][i] -= g; }
  }
  for (let c = 0; c < size; c++) {
    let best = c;
    for (let r = c + 1; r < size; r++) if (Math.abs(A[r][c]) > Math.abs(A[best][c])) best = r;
    [A[c], A[best]] = [A[best], A[c]];
    for (let r = c + 1; r < size; r++) {
      const f = A[r][c] / A[c][c];
      if (f) for (let k = c; k <= size; k++) A[r][k] -= f * A[c][k];
    }
  }
  const x = new Float64Array(size);
  for (let r = size - 1; r >= 0; r--) {
    let s = A[r][size];
    for (let k = r + 1; k < size; k++) s -= A[r][k] * x[k];
    x[r] = s / A[r][r];
  }
  const V = index.map(i => i < 0 ? 0 : x[i]);
  return { V, I: parts.map(p => (V[p.a] - V[p.b] + p.emf) / p.R), group: group.map((_, n) => root(n)) };
}

function main() {
  setSize(900, 540);
  const COLS = 8, ROWS = 5, D = 88, X0 = 50, Y0 = 84, BULB = 10;
  const at = n => [X0 + (n % COLS) * D, Y0 + Math.floor(n / COLS) * D];
  const edges = [];
  for (let r = 0; r < ROWS; r++) for (let c = 0; c < COLS; c++) {
    const n = r * COLS + c;
    if (c < COLS - 1) edges.push([n, n + 1]);
    if (r < ROWS - 1) edges.push([n, n + COLS]);
  }
  const board = new Map();
  let tool = "Wire", chosen = null, phase = 0, result = null, painting = false, lastEdge = -1;
  let switched = false, beforeSwitch = 0;
  const probes = [9, 13];
  const find = (a, b) => edges.findIndex(e => e[0] === Math.min(a, b) && e[1] === Math.max(a, b));
  const volts = slider("Battery voltage", 1.5, 12, 0.5, 9, "V", solve);
  const ohms = slider("Selected resistor", 1, 100, 1, 10, "Ω", v => { if (chosen && chosen.type === "Resistor") chosen.R = v; solve(); });
  const showVolts = checkbox("Colour the wires by voltage", false);
  const probe = checkbox("Voltmeter", true);
  const tools = ["Wire", "Battery", "Bulb", "Resistor", "Switch", "Eraser"], buttons = {};
  const pick = name => { tool = name; tools.forEach(n => { buttons[n].style.outline = n === name ? "2px solid " + GOLD : "none"; }); };
  tools.forEach(n => { buttons[n] = button(n, () => pick(n)); });
  button("Series", () => load("series"));
  button("Parallel", () => load("parallel"));
  button("Clear all", () => { board.clear(); chosen = null; solve(); });

  function put(a, b, type) { board.set(find(a, b), { type, flip: a > b, closed: true, R: ohms.value }); }
  function path(nodes, types) { nodes.slice(1).forEach((n, i) => put(nodes[i], n, types[i] || "Wire")); }
  function load(name) {
    board.clear(); chosen = null; switched = false;
    if (name === "gap") { path([25, 17, 9, 10, 11, 12, 13, 21, 29, 28, 27], ["Battery", 0, 0, "Bulb"]); put(25, 26, "Wire"); }
    if (name === "series") path([25, 17, 9, 10, 11, 12, 13, 21, 29, 28, 27, 26, 25], ["Battery", 0, 0, "Bulb", 0, "Bulb"]);
    if (name === "parallel") { path([25, 17, 9, 10, 11, 12, 13, 21, 29, 28, 27, 26, 25], ["Battery", 0, 0, 0, 0, 0, "Bulb"]); path([11, 19, 27], ["Bulb"]); }
    solve();
  }
  function solve() {
    const parts = [];
    board.forEach((p, e) => {
      if (p.type === "Switch" && !p.closed) return;
      let [a, b] = edges[e];
      if (p.flip) [a, b] = [b, a];
      parts.push({ a, b, p, R: p.type === "Bulb" ? BULB : p.type === "Resistor" ? p.R : p.type === "Battery" ? 0.1 : 0.001, emf: p.type === "Battery" ? volts.value : 0 });
    });
    board.forEach(p => { p.I = 0; });
    result = solveCircuit(COLS * ROWS, parts);
    parts.forEach((q, i) => { q.p.I = Math.abs(result.I[i]) < 1e-9 ? 0 : result.I[i]; });
  }
  const all = type => [...board.values()].filter(p => p.type === type);
  const power = p => p.I * p.I * (p.type === "Bulb" ? BULB : p.R);
  const lit = () => all("Bulb").filter(p => power(p) > 0.3).length;
  function edgeAt(x, y) {
    let best = -1, near = 26;
    edges.forEach((e, i) => {
      const [x1, y1] = at(e[0]), [x2, y2] = at(e[1]), u = Math.min(0.85, Math.max(0.15, ((x - x1) * (x2 - x1) + (y - y1) * (y2 - y1)) / (D * D)));
      const d = Math.hypot(x - x1 - u * (x2 - x1), y - y1 - u * (y2 - y1));
      if (d < near) { near = d; best = i; }
    });
    return best;
  }
  function tap(i, dragging) {
    const old = board.get(i);
    switched = false;
    if (tool === "Eraser") { board.delete(i); chosen = null; }
    else if (dragging) { if (!old) board.set(i, { type: "Wire", flip: false, closed: true, R: 10 }); }
    else if (old && old.type === "Switch" && (tool === "Switch" || tool === "Wire")) { beforeSwitch = lit(); old.closed = !old.closed; switched = true; }
    else if (old && old.type === tool) { if (tool === "Battery") old.flip = !old.flip; chosen = old; if (tool === "Resistor") ohms.set(old.R); }
    else if (old && tool === "Wire") { chosen = old; if (old.type === "Resistor") ohms.set(old.R); }
    else { const p = { type: tool, flip: edges[i][1] - edges[i][0] > 1, closed: true, R: ohms.value }; board.set(i, p); chosen = p; }
    solve();
  }
  probes.forEach((_, i) => handle(() => probe.value ? [at(probes[i])[0] + (i ? 9 : -9), at(probes[i])[1] - 22] : null, (x, y) => {
    let best = 0, near = Infinity;
    for (let n = 0; n < COLS * ROWS; n++) { const d = Math.hypot(at(n)[0] - x, at(n)[1] - y - 18); if (d < near) { near = d; best = n; } }
    probes[i] = best;
  }, 17));
  canvas.addEventListener("pointerdown", e => {
    if (held) return;
    lastEdge = edgeAt(...pointer(e));
    if (lastEdge >= 0) { painting = true; tap(lastEdge, false); }
  });
  canvas.addEventListener("pointermove", e => {
    if (!painting || (tool !== "Wire" && tool !== "Eraser")) return;
    const i = edgeAt(...pointer(e));
    if (i >= 0 && i !== lastEdge) { lastEdge = i; tap(i, true); }
  });
  ["pointerup", "pointercancel", "pointerleave"].forEach(n => canvas.addEventListener(n, () => { painting = false; }));
  pick("Wire"); load("gap");

  const reading = () => result.group[probes[0]] === result.group[probes[1]] ? result.V[probes[1]] - result.V[probes[0]] : null;
  const strongest = () => Math.max(0, ...all("Battery").map(p => Math.abs(p.I)));
  const full = () => volts.value * volts.value / BULB;
  challenge("Close the gap and light the bulb", () => lit() > 0);
  challenge("Light two bulbs from one battery, both at full brightness", () => all("Battery").length === 1 && all("Bulb").filter(p => power(p) > 0.9 * full()).length >= 2);
  challenge("Use a switch to turn off one bulb while another stays lit", () => switched && beforeSwitch >= 2 && lit() >= 1 && lit() < beforeSwitch);
  challenge("Use resistors to measure exactly one third of the battery voltage", () => { const r = reading(); return probe.value && all("Resistor").length > 1 && all("Battery").length === 1 && r !== null && Math.abs(Math.abs(r) / volts.value - 1 / 3) < 0.012; });

  start(dt => {
    phase += dt;
    clear();
    const short = strongest() > 25;
    label("Choose a part, then tap between two dots. Drag to lay wire. Tap a switch to flip it.", 16, 26, WHITE);
    edges.forEach(e => line(...at(e[0]), ...at(e[1]), "#141927", 1));
    const top = Math.max(0.1, ...result.V.map((v, n) => v - Math.min(...result.V))), low = Math.min(...result.V);
    const shade = n => "hsl(" + (220 - 220 * (result.V[n] - low) / top) + ",85%,60%)";
    board.forEach((p, i) => {
      let [a, b] = edges[i];
      if (p.flip) [a, b] = [b, a];
      const [x1, y1] = at(a), [x2, y2] = at(b), ux = (x2 - x1) / D, uy = (y2 - y1) / D, mx = (x1 + x2) / 2, my = (y1 + y2) / 2;
      const c1 = showVolts.value ? shade(a) : "#93a0bf", c2 = showVolts.value ? shade(b) : "#93a0bf", gap = { Wire: 0, Battery: 7, Bulb: 17, Resistor: 24, Switch: 20 }[p.type];
      line(x1, y1, mx - gap * ux, my - gap * uy, c1, 4); line(mx + gap * ux, my + gap * uy, x2, y2, c2, 4);
      ctx.save(); ctx.translate(mx, my); ctx.rotate(Math.atan2(uy, ux));
      if (p.type === "Battery") { line(-7, -11, -7, 11, WHITE, 6); line(7, -20, 7, 20, RED, 3); }
      if (p.type === "Bulb") {
        const glow = Math.min(1.3, Math.sqrt(power(p) / 8.1));
        if (glow > 0.02) { const g = ctx.createRadialGradient(0, 0, 4, 0, 0, 20 + 46 * glow); g.addColorStop(0, "rgba(255,220,130," + Math.min(0.95, glow) + ")"); g.addColorStop(1, "rgba(255,200,87,0)"); dot(0, 0, 20 + 46 * glow, g); }
        dot(0, 0, 17, glow > 0.02 ? "rgba(255,232,170," + Math.min(1, 0.2 + glow) + ")" : "#1a2030");
        ctx.strokeStyle = GOLD; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(0, 0, 17, 0, 2 * Math.PI); ctx.stroke();
        line(-12, -12, 12, 12, "#8a6a20", 2); line(-12, 12, 12, -12, "#8a6a20", 2);
      }
      if (p.type === "Resistor") { ctx.fillStyle = "#1a2030"; ctx.fillRect(-24, -10, 48, 20); ctx.strokeStyle = p === chosen ? GOLD : VIOLET; ctx.lineWidth = 2.5; ctx.strokeRect(-24, -10, 48, 20); }
      if (p.type === "Switch") { dot(-20, 0, 4, GREEN); dot(20, 0, 4, GREEN); if (p.closed) line(-20, 0, 20, 0, GREEN, 4); else line(-20, 0, 14, -24, GREEN, 4); }
      ctx.restore();
      if (p.type === "Resistor") label(p.R + " Ω", mx + (uy ? 34 : 0), my + (uy ? 5 : 28), VIOLET, uy ? "left" : "center", 13);
      if (p.type === "Battery") label("+", mx + 14 * ux + (uy ? -22 : 0), my + 14 * uy + (uy ? 0 : -16), RED, "center", 17);
    });
    board.forEach((p, i) => {
      if (!p.I) return;
      let [a, b] = edges[i];
      if (p.flip) [a, b] = [b, a];
      const [x1, y1] = at(a), [x2, y2] = at(b), s = Math.sign(p.I);
      p.shift = ((p.shift || 0) + dt * s * Math.min(140, 14 + 55 * Math.abs(p.I)) / D) % 1;
      for (let k = 0; k < 4; k++) { const u = (((k / 4 + p.shift) % 1) + 1) % 1; dot(x1 + u * (x2 - x1), y1 + u * (y2 - y1), 3.2, GOLD); }
    });
    for (let n = 0; n < COLS * ROWS; n++) dot(...at(n), 3, "#46506e");
    if (probe.value) probes.forEach((n, i) => {
      const [x, y] = at(n), px = x + (i ? 9 : -9), c = i ? RED : BLUE;
      line(px, y - 18, x, y, c, 4); dot(px, y - 22, 9, c); label(i ? "+" : "−", px, y - 17, "#05060b", "center", 15);
    });
    ctx.fillStyle = "#0c101b"; ctx.fillRect(700, 60, 186, 392);
    label("Voltmeter", 714, 86, GREY, "left", 13);
    const r = reading();
    label(!probe.value ? "off" : r === null ? "not connected" : (Math.abs(r) < 0.005 ? 0 : r).toFixed(2) + " V", 714, 118, WHITE, "left", r === null ? 18 : 27);
    label("Drag the two probes", 714, 140, GREY, "left", 12);
    label("Battery current", 714, 186, GREY, "left", 13);
    label(strongest().toFixed(2) + " A", 714, 218, short ? RED : GOLD, "left", 27);
    if (short) { label("Short circuit!", 714, 246, RED, "left", 17); label("Nothing limits the current.", 714, 266, GREY, "left", 12); label("A real battery would overheat.", 714, 283, GREY, "left", 12); }
    label("Gold dots show the direction", 714, 412, GREY, "left", 12);
    label("of current, from + to −.", 714, 429, GREY, "left", 12);
    const used = all("Bulb").concat(all("Resistor")).reduce((s, p) => s + power(p), 0);
    readout("Bulbs lit", lit() + " of " + all("Bulb").length);
    readout("Battery current", strongest().toFixed(2) + " A");
    readout("Power used", used.toFixed(1) + " W");
    readout("Seen by the battery", all("Battery").length === 1 && strongest() > 1e-6 ? (volts.value / strongest() - 0.1).toFixed(1) + " Ω" : "—");
  });
}

if (typeof document !== "undefined") main();
