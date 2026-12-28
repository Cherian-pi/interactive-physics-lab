function oscillatorStep(s, h, acc) {
  const [x, v, t] = s;
  const a1 = acc(x, v, t), v2 = v + h * a1 / 2, a2 = acc(x + h * v / 2, v2, t + h / 2);
  const v3 = v + h * a2 / 2, a3 = acc(x + h * v2 / 2, v3, t + h / 2), v4 = v + h * a3, a4 = acc(x + h * v3, v4, t + h);
  return [x + h * (v + 2 * v2 + 2 * v3 + v4) / 6, v + h * (a1 + 2 * a2 + 2 * a3 + a4) / 6, t + h];
}

function main() {
  setSize(900, 540);
  let s = [1, 0, 0], trace = [], crossings = [], first = 1;
  const kind = select("System", ["Spring and mass", "Pendulum"], () => { first = kind.value === "Pendulum" ? 0.35 : 1; reset(); });
  const m = slider("Mass m", 0.2, 5, 0.1, 1, "kg", restart);
  const k = slider("Spring constant k", 1, 50, 0.5, 10, "N/m", restart);
  const L = slider("Pendulum length L", 0.3, 3, 0.05, 1.5, "m", restart);
  const g = slider("Gravity g", 1, 25, 0.1, 9.8, "m/s²", restart);
  const c = slider("Damping c", 0, 20, 0.05, 0, "kg/s", restart);
  const F = slider("Driving force F", 0, 10, 0.1, 0, "N", restart);
  const w = slider("Driving frequency ω", 0.2, 10, 0.02, 2, "rad/s", restart);
  const rate = slider("Playback speed", 0.1, 3, 0.1, 1, "×");
  const pendulum = () => kind.value === "Pendulum";
  const w0 = () => pendulum() ? Math.sqrt(g.value / L.value) : Math.sqrt(k.value / m.value);

  function restart() { crossings = []; }
  function reset() { s = [first, 0, 0]; trace = []; crossings = []; }
  addPlayButton();
  button("⟲ Reset", reset);
  button("No damping", () => { c.set(0); F.set(0); restart(); });
  button("Critical damping", () => { c.set(2 * m.value * w0()); F.set(0); reset(); play(true); });
  button("Drive at resonance", () => { c.set(0.5); F.set(2); w.set(w0()); reset(); play(true); });

  const acc = (x, v, t) => pendulum()
    ? -g.value / L.value * Math.sin(x) - c.value / m.value * v + F.value / (m.value * L.value) * Math.cos(w.value * t)
    : (-k.value * x - c.value * v + F.value * Math.cos(w.value * t)) / m.value;

  const px = 215, py = 60, arm = () => 70 + 45 * L.value;
  const bob = () => pendulum() ? [px + arm() * Math.sin(s[0]), py + arm() * Math.cos(s[0])] : [215 + 75 * s[0], 170];
  handle(bob, (x, y) => {
    play(false);
    first = pendulum() ? Math.max(-3, Math.min(3, Math.atan2(x - px, y - py))) : Math.max(-1.8, Math.min(1.8, (x - 215) / 75));
    reset();
  }, 34, () => play(true));

  const period = () => crossings.length > 1 ? (crossings[crossings.length - 1] - crossings[0]) / (crossings.length - 1) : null;
  const amplitude = () => trace.length ? Math.max(...trace.map(p => Math.abs(p[1]))) : 0;
  challenge("Reach critical damping (within 3%) by hand or by button", () => c.value > 0 && Math.abs(c.value / (2 * m.value * w0()) - 1) < 0.03);
  challenge("Drive the spring until it swings more than 1.5 m", () => !pendulum() && F.value > 0 && Math.abs(s[0]) > 1.5);
  challenge("Swing the pendulum so widely that its period is 10% longer than for small swings",
    () => pendulum() && c.value === 0 && F.value === 0 && crossings.length > 2 && period() > 1.1 * 2 * Math.PI / w0());

  start(dt => {
    const steps = Math.round(dt * rate.value / 0.001);
    for (let n = 0; n < steps; n++) {
      const before = s[0], at = s[2];
      s = oscillatorStep(s, 0.001, acc);
      if (before < 0 && s[0] >= 0) { crossings.push(at + 0.001 * before / (before - s[0])); if (crossings.length > 8) crossings.shift(); }
    }
    if (steps) trace.push([s[2], s[0], s[1]]);
    while (trace.length && trace[0][0] < s[2] - 12) trace.shift();
    k.show(!pendulum()); L.show(pendulum()); g.show(pendulum());

    clear();
    const [x, y] = bob();
    if (pendulum()) {
      line(px - 60, py, px + 60, py, GREY, 4);
      line(px, py, px, py + arm() + 30, "#38405c", 1, [4, 5]);
      line(px, py, x, y, WHITE, 3);
      dot(x, y, 14 + 3 * Math.sqrt(m.value), BLUE);
      grip(x, y, BLUE);
    } else {
      line(20, 120, 20, 205, GREY, 5);
      line(20, 205, 420, 205, "#38405c", 2);
      line(215, 112, 215, 215, "#38405c", 1, [4, 5]);
      const half = 22 + 4 * Math.sqrt(m.value), coil = [];
      for (let n = 0; n <= 160; n++) coil.push([20 + (x - half - 20) * n / 160, 170 + (n > 8 && n < 152 ? 13 * Math.sin((n - 8) / 144 * 24 * Math.PI) : 0)]);
      curve(coil, GOLD, 2.5);
      ctx.fillStyle = BLUE; ctx.fillRect(x - half, 170 - half, 2 * half, half + 35);
      grip(x, 170, BLUE);
      if (F.value) arrowLine(x, 118, x + 8 * F.value * Math.cos(w.value * s[2]), 118, RED, 3);
    }
    label(pendulum() ? "Drag the bob, then let go" : "Drag the mass, then let go", 20, 28, GREY);

    const kinetic = 0.5 * m.value * (pendulum() ? L.value * s[1] : s[1]) ** 2;
    const potential = pendulum() ? m.value * g.value * L.value * (1 - Math.cos(s[0])) : 0.5 * k.value * s[0] ** 2;
    const total = kinetic + potential, full = Math.max(1e-6, total);
    label("Energy", 40, 385, WHITE);
    [["kinetic", kinetic, RED], ["potential", potential, GREEN]].forEach(([title, e, colour], n) => {
      label(title, 40, 415 + 32 * n, colour, "left", 13);
      ctx.strokeStyle = "#38405c"; ctx.strokeRect(115, 402 + 32 * n, 270, 16);
      ctx.fillStyle = colour; ctx.fillRect(115, 402 + 32 * n, 270 * e / full, 16);
    });
    const size = Math.max(0.1, amplitude() * 1.15), fast = Math.max(0.1, ...trace.map(p => Math.abs(p[2]))) * 1.15, unit = pendulum() ? "rad" : "m";
    const a = plot(490, 40, 385, 190, pendulum() ? "Angle against time" : "Displacement against time", [Math.max(0, s[2] - 12), Math.max(12, s[2])], [-size, size], "s", unit);
    a.draw(trace.map(p => [p[0], p[1]]), BLUE);
    const b = plot(490, 290, 385, 200, "Phase space: velocity against position", [-size, size], [-fast, fast], unit, unit + "/s");
    b.draw(trace.map(p => [p[1], p[2]]), VIOLET);
    dot(b.X(s[0]), b.Y(s[1]), 6, GOLD);

    const gamma = c.value / (2 * m.value), T = period();
    readout("Natural frequency ω₀", w0().toFixed(2) + " rad/s");
    readout("Small-swing period", (2 * Math.PI / w0()).toFixed(3) + " s");
    readout("Measured period", T ? T.toFixed(3) + " s" : "measuring");
    readout("Damping", c.value === 0 ? "none" : Math.abs(gamma / w0() - 1) < 0.03 ? "critical" : gamma < w0() ? "underdamped" : "overdamped");
    readout("Total energy", total.toFixed(3) + " J");
  });
}

if (typeof document !== "undefined") main();
