function emFields(x, phase, n, ay, az, delta, k) {
  const r = (1 - n) / (1 + n), tr = 2 / (1 + n);
  const pair = d => x < 0
    ? [Math.cos(k * x - phase + d) + r * Math.cos(-k * x - phase + d), Math.cos(k * x - phase + d) - r * Math.cos(-k * x - phase + d)]
    : [tr * Math.cos(n * k * x - phase + d), n * tr * Math.cos(n * k * x - phase + d)];
  const y = pair(0), z = pair(delta);
  return { Ey: ay * y[0], Ez: az * z[0], By: -az * z[1], Bz: ay * y[1] };
}

function main() {
  setSize(900, 520);
  let phase = 0, yaw = -0.55, pitch = 0.38, grab = null;
  const media = { Vacuum: 1, Glass: 2.25, Diamond: 5.84, "High-index dielectric": 9 };
  const medium = select("Medium on the right", ["Vacuum", "Glass", "Diamond", "High-index dielectric"], v => eps.set(media[v]));
  const eps = slider("Relative permittivity εr", 1, 16, 0.01, 1, "");
  const freq = slider("Frequency", 80, 1000, 10, 300, "MHz");
  const ay = slider("Ey amplitude", 0, 1, 0.05, 1, "");
  const az = slider("Ez amplitude", 0, 1, 0.05, 0, "");
  const delta = slider("Phase between Ey and Ez", -180, 180, 5, 0, "°");
  const rate = slider("Playback", 0.1, 2, 0.1, 0.5, "cycles per s");
  const showE = checkbox("Electric field", true), showB = checkbox("Magnetic field", true);
  addPlayButton();
  const polarise = (a, b, d) => () => { ay.set(a); az.set(b); delta.set(d); };
  button("Linear", polarise(1, 0, 0));
  button("Diagonal", polarise(0.7, 0.7, 0));
  button("Circular", polarise(0.7, 0.7, 90));
  button("Reset view", () => { yaw = -0.55; pitch = 0.38; });

  handle(() => [450, 260], (x, y) => {
    if (grab) { yaw += (x - grab[0]) * 0.006; pitch = Math.max(-1.4, Math.min(1.4, pitch + (y - grab[1]) * 0.006)); }
    grab = [x, y];
  }, 2000, () => { grab = null; });

  const project = (x, y, z) => {
    const a = x * Math.cos(yaw) - z * Math.sin(yaw), b = x * Math.sin(yaw) + z * Math.cos(yaw);
    const depth = 12 / (12 + b * Math.cos(pitch) - y * Math.sin(pitch));
    return [450 + 95 * a * depth, 265 - 95 * (y * Math.cos(pitch) + b * Math.sin(pitch)) * depth];
  };
  const n = () => Math.sqrt(eps.value), R = () => ((n() - 1) / (n() + 1)) ** 2;
  challenge("Make circularly polarised light", () => ay.value > 0.3 && Math.abs(ay.value - az.value) < 0.03 && Math.abs(Math.abs(delta.value) - 90) < 1);
  challenge("Halve the wavelength inside the medium", () => Math.abs(n() - 2) < 0.02);
  challenge("Reflect at least a quarter of the energy", () => R() >= 0.25);

  start(dt => {
    phase += 2 * Math.PI * rate.value * dt;
    clear();
    const lambda = 299.79 / freq.value, k = Math.PI / lambda;
    if (n() > 1) {
      const c = [[0, -1.7, -1.7], [0, 1.7, -1.7], [0, 1.7, 1.7], [0, -1.7, 1.7]].map(q => project(...q));
      ctx.fillStyle = "rgba(76,201,240,0.13)"; ctx.strokeStyle = "rgba(76,201,240,0.6)"; ctx.lineWidth = 1.5;
      ctx.beginPath(); c.forEach((q, i) => i ? ctx.lineTo(...q) : ctx.moveTo(...q)); ctx.closePath(); ctx.fill(); ctx.stroke();
      label("boundary", c[1][0], c[1][1] - 8, BLUE, "center", 13);
    }
    arrowLine(...project(-4.6, 0, 0), ...project(4.6, 0, 0), GREY, 1.5);
    label("direction of travel", ...project(3.3, -0.25, 0), GREY, "center", 13);
    const e = [], b = [];
    for (let x = -4.5; x <= 4.5; x += 0.025) {
      const f = emFields(x, phase, n(), ay.value, az.value, delta.value * Math.PI / 180, k), i = Math.round((x + 4.5) / 0.025);
      const base = project(x, 0, 0), pe = project(x, f.Ey, f.Ez), pb = project(x, f.By, f.Bz);
      e.push(pe); b.push(pb);
      if (i % 5 === 0) {
        if (showE.value) line(...base, ...pe, "rgba(255,107,107,0.4)", 1.5);
        if (showB.value) line(...base, ...pb, "rgba(76,201,240,0.4)", 1.5);
      }
    }
    if (showE.value) curve(e, RED, 2.5);
    if (showB.value) curve(b, BLUE, 2.5);
    label("E", 20, 60, RED, "left", 18); label("cB", 44, 60, BLUE, "left", 18);
    label("Drag anywhere to turn the view", 20, 28, GREY);
    readout("Wavelength in vacuum", lambda.toFixed(2) + " m");
    readout("Wavelength in medium", (lambda / n()).toFixed(2) + " m");
    readout("Speed in medium", (1 / n()).toFixed(2) + " c");
    readout("Energy reflected", (100 * R()).toFixed(1) + "%");
    readout("Energy transmitted", (100 * (1 - R())).toFixed(1) + "%");
  });
}

if (typeof document !== "undefined") main();
