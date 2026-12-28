function flowAt(x, y, f) {
  let u = f.U + f.shear * y, v = 0;
  const e2 = 0.02;
  let dx = x - f.source[0], dy = y - f.source[1], d2 = dx * dx + dy * dy + e2;
  u += f.Q * dx / d2; v += f.Q * dy / d2;
  dx = x - f.vortex[0]; dy = y - f.vortex[1]; d2 = dx * dx + dy * dy + e2;
  u -= f.G * dy / d2; v += f.G * dx / d2;
  return [u, v];
}

function main() {
  setSize(900, 540);
  const S = 90, X = x => 450 + S * x, Y = y => 270 - S * y;
  const f = { U: 1, shear: 0, Q: 0.8, G: 0, source: [-1.5, 0], vortex: [1.5, 0.5] };
  const probe = [2.5, -1.2];
  const U = slider("Uniform flow", -3, 3, 0.05, 1, "m/s");
  const shear = slider("Shear", -2, 2, 0.05, 0, "per s");
  const Q = slider("Source (+) or sink (−)", -3, 3, 0.05, 0.8, "m²/s");
  const G = slider("Vortex strength", -3, 3, 0.05, 0, "m²/s");
  const mix = slider("Diffusion", 0, 0.5, 0.01, 0, "m²/s");
  const count = slider("Tracer particles", 200, 3000, 100, 1500, "", seed);
  const arrows = checkbox("Show velocity arrows", true);
  let ps = [], caught = 0;

  const fresh = () => ({ x: -5 + 10 * Math.random(), y: -3 + 6 * Math.random(), age: 6 * Math.random() });
  function seed() { ps = Array.from({ length: count.value }, fresh); }
  seed();
  const set = (a, b, c, d) => () => { U.set(a); shear.set(b); Q.set(c); G.set(d); caught = 0; };
  addPlayButton();
  button("Uniform", set(1, 0, 0, 0));
  button("Shear", set(0, 1, 0, 0));
  button("Vortex", set(0, 0, 0, 1.5));
  button("Source", set(0, 0, 1.5, 0));
  button("Sink", set(0, 0, -1.5, 0));
  button("Whirlpool", () => { set(0, 0, -0.6, 2)(); f.vortex = f.source.slice(); });

  const world = (x, y) => [(x - 450) / S, (270 - y) / S];
  handle(() => [X(probe[0]), Y(probe[1])], (x, y) => { [probe[0], probe[1]] = world(x, y); });
  handle(() => Q.value ? [X(f.source[0]), Y(f.source[1])] : null, (x, y) => { f.source = world(x, y); });
  handle(() => G.value ? [X(f.vortex[0]), Y(f.vortex[1])] : null, (x, y) => { f.vortex = world(x, y); });

  const speed = () => Math.hypot(...flowAt(probe[0], probe[1], f));
  challenge("Uniform flow meets a source: put the probe where the flow stops", () => Math.abs(U.value) >= 0.5 && Q.value > 0.3 && G.value === 0 && shear.value === 0 && speed() < 0.12);
  challenge("Use a vortex to make water at the probe run against the uniform flow", () => Math.abs(U.value) >= 0.5 && G.value !== 0 && Q.value === 0 && flowAt(probe[0], probe[1], f)[0] * U.value < -0.05);
  challenge("Catch 500 particles in a sink", () => caught >= 500);

  start(dt => {
    f.U = U.value; f.shear = shear.value; f.Q = Q.value; f.G = G.value;
    clear();
    if (arrows.value) for (let i = -4.75; i <= 4.75; i += 0.5) for (let j = -2.75; j <= 2.75; j += 0.5) {
      const [u, v] = flowAt(i, j, f), s = Math.hypot(u, v), len = 20 * s / (s + 0.8);
      if (s > 0.02) arrowLine(X(i), Y(j), X(i) + len * u / s, Y(j) - len * v / s, "#2c3756", 1.5);
    }
    for (const p of ps) {
      const [u, v] = flowAt(p.x, p.y, f), s = Math.hypot(u, v);
      if (dt) {
        const [u2, v2] = flowAt(p.x + dt * u / 2, p.y + dt * v / 2, f), jump = Math.sqrt(2 * mix.value * dt);
        p.x += dt * u2 + jump * 1.732 * (2 * Math.random() - 1);
        p.y += dt * v2 + jump * 1.732 * (2 * Math.random() - 1);
        p.age += dt;
        const inSink = f.Q < 0 && Math.hypot(p.x - f.source[0], p.y - f.source[1]) < 0.12;
        if (inSink) caught++;
        if (inSink || p.age > 8 || Math.abs(p.x) > 5.2 || Math.abs(p.y) > 3.2) Object.assign(p, fresh(), { age: 0 });
      }
      ctx.fillStyle = "hsl(" + (215 - 190 * Math.min(1, s / 3)) + ",90%,62%)";
      ctx.fillRect(X(p.x) - 1.3, Y(p.y) - 1.3, 2.6, 2.6);
    }
    if (Q.value) { grip(X(f.source[0]), Y(f.source[1]), Q.value > 0 ? GREEN : VIOLET); label(Q.value > 0 ? "source" : "sink", X(f.source[0]) + 16, Y(f.source[1]) + 5, WHITE); }
    if (G.value) { grip(X(f.vortex[0]), Y(f.vortex[1]), GOLD); label("vortex", X(f.vortex[0]) + 16, Y(f.vortex[1]) - 9, WHITE); }
    const [u, v] = flowAt(probe[0], probe[1], f);
    arrowLine(X(probe[0]), Y(probe[1]), X(probe[0]) + 28 * u, Y(probe[1]) - 28 * v, RED, 3);
    grip(X(probe[0]), Y(probe[1]), RED);
    label("Drag the probe, source, sink or vortex", 20, 28, WHITE);
    const s = speed();
    readout("Speed at probe", s.toFixed(2) + " m/s");
    readout("Direction", s < 0.05 ? "stopped" : (Math.atan2(v, u) * 180 / Math.PI).toFixed(0) + "°");
    readout("Pressure at probe", shear.value ? "Bernoulli needs no shear" : (500 * (U.value ** 2 - s * s)).toFixed(0) + " Pa");
    readout("Particles caught by sink", String(caught));
  });
}

if (typeof document !== "undefined") main();
