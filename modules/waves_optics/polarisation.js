function throughFilter(S, a) {
  const c = Math.cos(2 * a), s = Math.sin(2 * a), I = (S[0] + c * S[1] + s * S[2]) / 2;
  return [I, I * c, I * s, 0];
}

function turned(S, a) {
  const c = Math.cos(2 * a), s = Math.sin(2 * a);
  return [S[0], c * S[1] - s * S[2], s * S[1] + c * S[2], S[3]];
}

function delayed(S, a, d) {
  const T = turned(S, -a), c = Math.cos(d), s = Math.sin(d);
  return turned([T[0], T[1], c * T[2] + s * T[3], -s * T[2] + c * T[3]], a);
}

const sugarTurn = (grams, nm) => 66.5 * 2 * grams * (589 / nm) ** 2.1 * Math.PI / 180;
const tapeDelay = (layers, nm) => 2 * Math.PI * 140 * layers / nm;

function sendLight(filters, extra, amount, nm) {
  let S = [1, 0, 0, 0]; const steps = [S];
  filters.forEach((a, i) => {
    if (i === filters.length - 1 && i) { if (extra === "sugar") S = turned(S, sugarTurn(amount, nm)); if (extra === "tape") S = delayed(S, Math.PI / 4, tapeDelay(amount, nm)); steps.push(S); }
    S = throughFilter(S, a); steps.push(S);
  });
  return steps;
}

function eyeColour(weight) {
  const g = (l, c, a, b) => Math.exp(-0.5 * ((l - c) / (l < c ? a : b)) ** 2); let X = 0, Y = 0, Z = 0, n = 0;
  for (let l = 400; l <= 700; l += 10) { const w = weight(l), y = 0.821 * g(l, 568.8, 46.9, 40.5) + 0.286 * g(l, 530.9, 16.3, 31.1); X += w * (1.056 * g(l, 599.8, 37.9, 31) + 0.362 * g(l, 442, 16, 26.7) - 0.065 * g(l, 501.1, 20.4, 26.2)); Y += w * y; Z += w * (1.217 * g(l, 437, 11.8, 36) + 0.681 * g(l, 459, 26, 13.8)); n += y; }
  X /= n * 1.0; Y /= n; Z /= n;
  const raw = [3.2406 * X - 1.5372 * Y - 0.4986 * Z, -0.9689 * X + 1.8758 * Y + 0.0415 * Z, 0.0557 * X - 0.204 * Y + 1.057 * Z], white = [1.2048, 0.9483, 0.9087];
  return raw.map((v, i) => { const c = Math.min(1, Math.max(0, v / white[i])); return Math.round(255 * (c <= 0.0031308 ? 12.92 * c : 1.055 * c ** (1 / 2.4) - 0.055)); });
}

function main() {
  setSize(900, 560);
  const RAD = Math.PI / 180, EXTRA = { "Nothing": "", "Sugar water, 20 cm": "sugar", "Layers of clear tape": "tape" };
  let angles = [0, 30], t = 0;
  const count = slider("Filters between the first and last", 0, 8, 1, 0, "", v => { const a = angles[0], b = angles[angles.length - 1]; angles = [a, ...[...Array(v)].map((_, i) => angles.length > 2 && i < angles.length - 2 ? angles[i + 1] : a), b]; });
  const extra = select("In front of the last filter", Object.keys(EXTRA), () => { sugar.show(kind() === "sugar"); tape.show(kind() === "tape"); });
  const sugar = slider("Sugar in the water", 0, 0.7, 0.01, 0.3, "g/ml"), tape = slider("Layers of tape", 0, 10, 0.5, 4, ""); sugar.show(false); tape.show(false);
  const last = slider("Angle of the last filter", 0, 180, 1, 30, "°", v => { angles[angles.length - 1] = v; });
  addPlayButton();
  button("Spread the angles evenly", () => { const a = angles[0], n = angles.length - 1; let b = angles[n]; if (b - a > 90) b -= 180; angles = angles.map((q, i) => i === n ? q : Math.round(10 * (((a + (b - a) * i / n) % 180) + 180) % 1800) / 10); });
  button("Cross the ends", () => { angles[0] = 0; angles[angles.length - 1] = 90; last.set(90); });
  button("Start again", () => { angles = [0, 30]; count.set(0); extra.set("Nothing"); sugar.show(false); tape.show(false); last.set(30); });
  const kind = () => EXTRA[extra.value], amount = () => kind() === "sugar" ? sugar.value : tape.value;
  const X = i => 150 + (angles.length === 1 ? 0 : i / (angles.length - 1)) * 470, Y = 190, RX = 17, RY = 74;
  const rimAt = (i, a) => [X(i) + RX * Math.sin(a * RAD), Y - RY * Math.cos(a * RAD)];
  for (let i = 0; i < 10; i++) handle(() => i < angles.length ? rimAt(i, angles[i]) : null, (x, y) => { let a = Math.atan2((x - X(i)) / RX, (Y - y) / RY) / RAD; if (Math.abs(x - X(i)) < 60) a = Math.atan2((x - X(i)) * 1.6, Y - y) / RAD; a = Math.round(((a % 180) + 180) % 180); angles[i] = a; if (i === angles.length - 1) last.set(a); }, 20);
  const crossed = () => { const d = Math.abs(angles[0] - angles[angles.length - 1]) % 180; return Math.abs(d - 90) < 0.6; };
  const out = nm => { const s = sendLight(angles.map(a => a * RAD), kind(), amount(), nm); return s[s.length - 1][0]; };
  challenge("Stop the light completely with two filters", () => angles.length === 2 && !kind() && out(550) < 0.0005);
  challenge("Keep the ends crossed, add one filter, and let as much light back through as you can", () => angles.length === 3 && !kind() && crossed() && out(550) > 0.1245);
  challenge("Keep the ends crossed and still get 35% of the lamp's light through", () => !kind() && crossed() && out(550) >= 0.35);
  challenge("Measure the sugar: turn the last filter until the screen is darkest (0.2 g/ml or more, two filters)", () => kind() === "sugar" && sugar.value >= 0.2 && angles.length === 2 && out(550) < 0.0006);

  start(dt => {
    t += dt; clear();
    const steps = sendLight(angles.map(a => a * RAD), kind(), amount(), 550), n = angles.length;
    label("Drag the green dots to turn the filters", 16, 26, WHITE);
    const beam = (x1, x2, S) => {
      ctx.fillStyle = "rgba(255,244,214," + 0.33 * Math.sqrt(S[0]) + ")"; ctx.fillRect(x1, Y - 13, x2 - x1, 26);
      const c = (x1 + x2) / 2, pol = Math.hypot(S[1], S[2], S[3]) / Math.max(1e-9, S[0]), size = 34 * Math.sqrt(S[0] * 2); if (S[0] < 0.0008 || x2 - x1 < 30) return;
      if (pol < 0.5) { for (let k = 0; k < 6; k++) { const a = k * Math.PI / 6; line(c - 9 * Math.sin(a), Y - 24 * Math.cos(a), c + 9 * Math.sin(a), Y + 24 * Math.cos(a), WHITE, 1.8); } return; }
      const psi = Math.atan2(S[2], S[1]) / 2, chi = Math.asin(Math.max(-1, Math.min(1, S[3] / S[0] / pol))) / 2, pts = [];
      for (let k = 0; k <= 40; k++) { const q = k / 40 * 2 * Math.PI, u = Math.cos(chi) * Math.cos(q), v = Math.sin(chi) * Math.sin(q); pts.push([c + 0.45 * size * (u * Math.sin(psi) + v * Math.cos(psi)), Y - size * (u * Math.cos(psi) - v * Math.sin(psi))]); }
      curve(pts, GOLD, 2.5); const p = pts[Math.floor(t * 30) % 40]; dot(p[0], p[1], 4, GOLD);
    };
    ctx.fillStyle = "#3a4259"; ctx.fillRect(20, Y - 26, 40, 52); dot(60, Y, 13, "#fff2cc"); label("lamp", 40, Y + 46, GREY, "center", 12);
    const E = 790, gap = kind() && n > 1;
    let k = 0; beam(66, X(0), steps[k++]);
    for (let i = 0; i < n; i++) {
      if (i === n - 1 && i) { k++; if (gap) { const c = (X(i - 1) + X(i)) / 2, h = Math.min(26, (X(i) - X(i - 1)) / 5); beam(X(i - 1), c - h, steps[k - 2]); beam(c + h, X(i), steps[k - 1]); ctx.fillStyle = kind() === "sugar" ? "rgba(120,180,255,0.28)" : "rgba(200,220,160,0.25)"; ctx.fillRect(c - h, Y - 42, 2 * h, 84); ctx.strokeStyle = "#8894b5"; ctx.lineWidth = 1.5; ctx.strokeRect(c - h, Y - 42, 2 * h, 84); label(kind() === "sugar" ? "sugar water" : "tape", c, Y + 62, GREY, "center", 12); } else beam(X(i - 1), X(i), steps[k - 1]); }
      else if (i) beam(X(i - 1), X(i), steps[k - 1]);
      k++;
    }
    beam(X(n - 1), E, steps[steps.length - 1]);
    angles.forEach((a, i) => {
      ctx.fillStyle = "rgba(120,140,180,0.20)"; ctx.beginPath(); ctx.ellipse(X(i), Y, RX, RY, 0, 0, 2 * Math.PI); ctx.fill(); ctx.strokeStyle = "#8894b5"; ctx.lineWidth = 2; ctx.stroke();
      const p = rimAt(i, a); line(p[0], p[1], 2 * X(i) - p[0], 2 * Y - p[1], GREEN, 2.5); grip(p[0], p[1], GREEN); label(a.toFixed(a % 1 ? 1 : 0) + "°", X(i), Y + 98 + (n > 6 && i % 2 ? 16 : 0), GREEN, "center", 13);
    });
    const colour = eyeColour(l => out(l) * 2); ctx.fillStyle = "rgb(" + colour.join(",") + ")"; ctx.fillRect(E, Y - 74, 80, 148); ctx.strokeStyle = "#8894b5"; ctx.strokeRect(E, Y - 74, 80, 148); label("screen", E + 40, Y + 98, GREY, "center", 12);
    const share = steps[steps.length - 1][0], g = plot(60, 360, 500, 140, "Light on the screen as you turn the last filter", [0, 180], [0, 50], "°", "% of the lamp"), pts = [];
    for (let a = 0; a <= 180; a += 2) { const f = angles.slice(); f[n - 1] = a; const s = sendLight(f.map(q => q * RAD), kind(), amount(), 550); pts.push([a, 100 * s[s.length - 1][0]]); }
    g.draw(pts, GOLD, 2.5); dot(g.X(angles[n - 1]), g.Y(100 * share), 6, GREEN);
    (kind() === "tape" ? ["Tape splits light into two parts that", "travel at different speeds. Each colour", "comes out differently, so the last", "filter picks out colours."] : kind() === "sugar" ? ["Sugar molecules are all twisted the same", "way, so they turn the light. More sugar", "turns it further. Food makers measure", "sugar this way."] : ["A filter does not just block light.", "What gets through is lined up with it,", "so an extra filter in the middle can", "let light pass crossed filters."]).forEach((q, i) => label(q, 600, 376 + 22 * i, GREY, "left", 14));
    label("White star: light vibrating in every direction.  Gold: the direction left after a filter.", 60, 542, GREY, "left", 12);
    readout("Light on the screen", (100 * share).toFixed(1) + "% of the lamp");
    readout("After the first filter", (100 * steps[1][0]).toFixed(0) + "%");
    readout("Filters", String(n));
    readout("Sugar turns green light by", kind() === "sugar" ? (sugarTurn(sugar.value, 550) / RAD).toFixed(1) + "°" : "—");
  });
}

if (typeof document !== "undefined") main();
