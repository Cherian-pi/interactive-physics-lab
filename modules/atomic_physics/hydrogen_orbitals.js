function factorial(n) { let f = 1; for (let k = 2; k <= n; k++) f *= k; return f; }

function radial(n, l, r) {
  const x = 2 * r / n, a = 2 * l + 1, top = n - l - 1;
  let before = 0, L = 1;
  for (let k = 0; k < top; k++) { const next = ((2 * k + 1 + a - x) * L - (k + a) * before) / (k + 1); before = L; L = next; }
  return Math.sqrt((2 / n) ** 3 * factorial(top) / (2 * n * factorial(n + l))) * Math.exp(-x / 2) * x ** l * L;
}

function legendre(l, m, x) {
  let p = 1;
  for (let k = 1; k <= m; k++) p *= -(2 * k - 1) * Math.sqrt(1 - x * x);
  if (l === m) return p;
  let q = x * (2 * m + 1) * p;
  for (let k = m + 2; k <= l; k++) [p, q] = [q, ((2 * k - 1) * x * q - (k + m - 1) * p) / (k - m)];
  return q;
}

function angular(l, m, cos, phi) {
  const a = Math.abs(m), N = Math.sqrt((2 * l + 1) / (4 * Math.PI) * factorial(l - a) / factorial(l + a));
  const P = N * legendre(l, a, cos) * (a % 2 ? -1 : 1);
  return m === 0 ? P : Math.SQRT2 * P * (m > 0 ? Math.cos(a * phi) : Math.sin(a * phi));
}

function radialTable(n, l) {
  const far = 2.5 * n * n + 15, steps = 1500, inside = [0];
  for (let k = 0; k < steps; k++) { const r = (k + 0.5) * far / steps; inside.push(inside[k] + r * r * radial(n, l, r) ** 2 * far / steps); }
  return { far, steps, inside };
}

function main() {
  setSize(900, 560);
  const letters = ["s", "p", "d", "f", "g"];
  const names = { "1,0": "z", "1,1": "x", "1,-1": "y", "2,0": "z²", "2,1": "xz", "2,-1": "yz", "2,2": "x²−y²", "2,-2": "xy" };
  let points = [], table, yaw = 0.6, pitch = 0.35, grab = null, mark = 6, highest = 1;
  const n = slider("Energy level n", 1, 5, 1, 2, "", build);
  const l = slider("Shape l", 0, 4, 1, 1, "", build);
  const m = slider("Direction m", -4, 4, 1, 0, "", build);
  const many = slider("Number of dots", 2000, 20000, 1000, 10000, "", build);
  const cut = checkbox("Cut it open", false);
  const spin = checkbox("Turn slowly", true);
  const set = (a, b, c) => () => { n.set(a); l.set(b); m.set(c); build(); };
  function build() {
    if (l.value > n.value - 1) l.set(n.value - 1);
    if (Math.abs(m.value) > l.value) m.set(Math.sign(m.value) * l.value);
    table = radialTable(n.value, l.value); points = [];
    highest = 0;
    for (let a = 0; a <= 60; a++) for (let b = 0; b < 60; b++) highest = Math.max(highest, angular(l.value, m.value, Math.cos(a * Math.PI / 60), b * Math.PI / 30) ** 2);
  }
  build();
  [["1s", 1, 0, 0], ["2p", 2, 1, 0], ["3s", 3, 0, 0], ["3d", 3, 2, 2], ["4f", 4, 3, 2]].forEach(q => button(q[0], set(...q.slice(1))));
  button("Look again", () => { points = []; });
  const G = { x: 620, y: 70, w: 255, h: 190 };
  handle(() => [300, 280], (x, y) => {
    if (grab) { yaw += (x - grab[0]) * 0.008; pitch = Math.max(-1.55, Math.min(1.55, pitch + (y - grab[1]) * 0.008)); }
    grab = [x, y];
  }, 290, () => { grab = null; });
  handle(() => [G.x + mark / table.far * G.w, G.y + G.h], x => { mark = Math.max(0, Math.min(1, (x - G.x) / G.w)) * table.far; }, 36);
  const within = r => table.inside[Math.min(table.steps, Math.round(r / table.far * table.steps))];

  challenge("Find an orbital with 2 radial nodes and no angular nodes", () => n.value - l.value - 1 === 2 && l.value === 0);
  challenge("Make a four-leaf clover", () => l.value === 2 && m.value !== 0);
  challenge("Place the marker so the electron is inside it 90% of the time (±1%)", () => Math.abs(within(mark) - 0.9) < 0.01 && !held);

  start(dt => {
    for (let tries = 0; tries < 6000 && points.length < many.value; tries++) {
      const cos = 2 * Math.random() - 1, phi = 2 * Math.PI * Math.random(), Y = angular(l.value, m.value, cos, phi);
      if (Math.random() * highest > Y * Y) continue;
      const u = Math.random() * table.inside[table.steps];
      let lo = 0, hi = table.steps;
      while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (table.inside[mid] > u) hi = mid; else lo = mid; }
      const r = (lo + Math.random()) * table.far / table.steps, sin = Math.sqrt(1 - cos * cos);
      points.push([r * sin * Math.cos(phi), r * sin * Math.sin(phi), r * cos, radial(n.value, l.value, r) * Y > 0]);
      if (points.length % 400 === 0) break;
    }
    if (spin.value && !grab) yaw += dt * 0.35;
    clear();
    const size = 250 / (table.far * (l.value === 0 && n.value === 1 ? 0.55 : 0.72)), cy = Math.cos(yaw), sy = Math.sin(yaw), cp = Math.cos(pitch), sp = Math.sin(pitch);
    const project = (x, y, z) => { const a = x * cy - y * sy, b = x * sy + y * cy; return [300 + size * a, 285 - size * (z * cp - b * sp), b * cp + z * sp]; };
    [["x", 1, 0, 0], ["y", 0, 1, 0], ["z", 0, 0, 1]].forEach(([name, ...v]) => {
      const L = 215 / size, a = project(...v.map(q => q * L)), b = project(...v.map(q => -q * L));
      line(b[0], b[1], a[0], a[1], "#262b3d", 1.2); label(name, a[0] + 5, a[1] - 4, GREY, "left", 13);
    });
    const slab = 0.035 * table.far;
    for (const colour of ["rgba(255,140,90,0.75)", "rgba(90,180,255,0.75)"]) {
      ctx.fillStyle = colour;
      const plus = colour.startsWith("rgba(255");
      for (const p of points) {
        if (p[3] !== plus) continue;
        const [a, b, d] = project(p[0], p[1], p[2]);
        if (cut.value && Math.abs(d) > slab) continue;
        ctx.fillRect(a - 0.9, b - 0.9, 1.8, 1.8);
      }
    }
    dot(300, 285, 2.5, WHITE);
    const direction = names[l.value + "," + m.value], title = n.value + letters[l.value] + (direction ? " " + direction : "");
    label(title, 20, 40, WHITE, "left", 26);
    label("Drag to turn it. Each dot is one place the electron might be found.", 20, 545, GREY, "left", 13);
    label("orange: ψ positive", 470, 32, "#ff8c5a", "left", 13); label("blue: ψ negative", 470, 50, BLUE, "left", 13);

    const curveP = [], rs = [];
    let top = 0, peak = 0;
    for (let k = 0; k <= 300; k++) { const r = k / 300 * table.far, P = (r * radial(n.value, l.value, r)) ** 2; curveP.push([r, P]); if (P > top) { top = P; peak = r; } }
    const g = plot(G.x, G.y, G.w, G.h, "Chance of each distance", [0, table.far], [0, top * 1.1], "a₀", "");
    ctx.fillStyle = "rgba(140,233,154,0.22)"; ctx.beginPath(); ctx.moveTo(g.X(0), g.Y(0));
    curveP.filter(p => p[0] <= mark).forEach(p => ctx.lineTo(g.X(p[0]), g.Y(p[1]))); ctx.lineTo(g.X(Math.min(mark, table.far)), g.Y(0)); ctx.fill();
    g.draw(curveP, GOLD, 2.5);
    const mx = Math.min(mark, table.far);
    line(g.X(mx), G.y, g.X(mx), G.y + G.h, GREEN, 1.5, [5, 4]); grip(g.X(mx), G.y + G.h, GREEN);
    label("inside " + mx.toFixed(1) + " a₀: " + (100 * within(mx)).toFixed(1) + "%", G.x, 300, GREEN);
    label("a₀ is the Bohr radius, 0.0529 nm", G.x, 325, GREY, "left", 13);
    label("Energy levels", G.x, 365, WHITE, "left", 13);
    for (let k = 1; k <= 5; k++) { const y = 535 - 150 * (1 - 1 / k ** 2); line(G.x, y, G.x + 130, y, k === n.value ? GOLD : "#38405c", k === n.value ? 3 : 1.5); if (k < 3 || k === n.value) label("n = " + k, G.x + 140, y + 4, k === n.value ? GOLD : GREY, "left", 12); }
    readout("Orbital", title);
    readout("Energy", (-13.5983 / n.value ** 2).toFixed(2) + " eV");
    readout("Radial nodes", String(n.value - l.value - 1));
    readout("Angular nodes", String(l.value));
    readout("Most likely distance", peak.toFixed(1) + " a₀");
  });
}

if (typeof document !== "undefined") main();
