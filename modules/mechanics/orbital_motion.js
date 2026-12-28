function orbitElements(r, v, mu) {
  const d = Math.hypot(...r), energy = (v[0] ** 2 + v[1] ** 2) / 2 - mu / d, L = r[0] * v[1] - r[1] * v[0];
  const ex = v[1] * L / mu - r[0] / d, ey = -v[0] * L / mu - r[1] / d, e = Math.hypot(ex, ey), a = -mu / (2 * energy);
  return { energy, L, e, a, ex, ey, period: energy < 0 ? 2 * Math.PI * Math.sqrt(a ** 3 / mu) : Infinity, near: L * L / mu / (1 + e) };
}

function orbitStep(r, v, h, mu) {
  const pull = p => { const d3 = Math.hypot(p[0], p[1]) ** 3; return [-mu * p[0] / d3, -mu * p[1] / d3]; };
  const a = pull(r);
  v[0] += h * a[0] / 2; v[1] += h * a[1] / 2;
  r[0] += h * v[0]; r[1] += h * v[1];
  const b = pull(r);
  v[0] += h * b[0] / 2; v[1] += h * b[1] / 2;
}

function main() {
  setSize(900, 560);
  const GM = 4 * Math.PI ** 2, KMS = 4.7405, X0 = 450, Y0 = 280, S = 110, VS = 9;
  let r0 = [1, 0], v0 = [0, 6.8], r, v, t, trail, state, bodyR = 0.06;
  const mass = slider("Star mass", 0.2, 3, 0.05, 1, "Suns", reset);
  const rate = slider("Playback", 0.05, 2, 0.05, 0.3, "years per s");
  const areas = checkbox("Show area swept in equal times", true);
  const forces = checkbox("Show the gravitational pull", true);
  const mu = () => GM * mass.value;

  function reset() { r = r0.slice(); v = v0.slice(); t = 0; trail = []; state = "moving"; }
  reset();
  function kick(f) {
    if (state !== "moving") return;
    v = v.map(q => q * f); r0 = r.slice(); v0 = v.slice(); trail = [];
  }
  function circular(f) {
    const d = Math.hypot(...r0), s = f * Math.sqrt(mu() / d);
    v0 = [-r0[1] / d * s, r0[0] / d * s]; reset(); play(true);
  }
  addPlayButton();
  button("⟲ Reset", reset);
  button("Circular orbit", () => circular(1));
  button("Escape speed", () => circular(Math.SQRT2 * 1.001));
  button("Speed up 5%", () => kick(1.05));
  button("Slow down 5%", () => kick(0.95));

  const at = p => [X0 + S * p[0], Y0 - S * p[1]];
  handle(() => { const p = at(r); return [p[0] + VS * v[0], p[1] - VS * v[1]]; }, (x, y) => {
    play(false);
    const p = at(r); v0 = [(x - p[0]) / VS, (p[1] - y) / VS]; r0 = r.slice(); reset();
  }, 20, () => play(true));
  handle(() => at(r), (x, y) => {
    play(false);
    const p = [(x - X0) / S, (Y0 - y) / S];
    if (Math.hypot(...p) > 0.2) { r0 = p; v0 = v.slice(); reset(); }
  }, 26, () => play(true));

  const el = () => orbitElements(r, v, mu());
  challenge("Make a nearly circular orbit (e below 0.03)", () => playing && state === "moving" && el().energy < 0 && el().e < 0.03);
  challenge("Escape from the star", () => state === "escaped");
  challenge("Complete a comet-like orbit with e above 0.6 without crashing", () => state === "moving" && el().energy < 0 && el().e > 0.6 && t > el().period);

  function sweep(colour, from, span) {
    const part = trail.filter(p => p[2] >= from && p[2] <= from + span);
    if (part.length < 2) return;
    ctx.fillStyle = colour; ctx.beginPath(); ctx.moveTo(X0, Y0);
    part.forEach(p => ctx.lineTo(...at(p))); ctx.closePath(); ctx.fill();
  }

  start(dt => {
    if (dt && state === "moving") {
      let left = dt * rate.value;
      while (left > 0) {
        const h = Math.min(left, 0.002 * Math.sqrt(Math.hypot(...r) ** 3 / mu()) * 2 * Math.PI);
        orbitStep(r, v, h, mu()); t += h; left -= h;
        const d = Math.hypot(...r);
        if (d < bodyR) { state = "crashed"; break; }
        if (d > 7 && el().energy >= 0) { state = "escaped"; break; }
      }
      trail.push([r[0], r[1], t]);
      if (trail.length > 1500) trail.shift();
    }
    const q = el();
    clear();
    for (let n = 1; n <= 4; n++) { ctx.strokeStyle = "#151a2a"; ctx.lineWidth = 1; ctx.beginPath(); ctx.arc(X0, Y0, n * S, 0, 2 * Math.PI); ctx.stroke(); }
    label("1 AU", X0 + S + 4, Y0 - 4, "#56607e", "left", 12);
    if (areas.value && q.energy < 0) {
      const span = q.period / 12;
      sweep("rgba(255,200,87,0.30)", t - span, span);
      sweep("rgba(183,156,255,0.30)", t - q.period / 2 - span, span);
    }
    const turn = Math.atan2(q.ey, q.ex), path = [], p = q.L * q.L / mu();
    for (let n = 0; n <= 360; n++) {
      const f = n * Math.PI / 180, d = p / (1 + q.e * Math.cos(f));
      if (d > 0 && d < 9) path.push(at([d * Math.cos(f + turn), d * Math.sin(f + turn)]));
      else if (path.length > 1) { curve(path, "#56607e", 1, [4, 5]); path.length = 0; }
    }
    if (path.length > 1) curve(path, "#56607e", 1, [4, 5]);
    if (trail.length > 1) curve(trail.map(at), BLUE, 2);
    dot(X0, Y0, S * bodyR * 1.6, "rgba(255,200,87,0.3)"); dot(X0, Y0, S * bodyR, GOLD);
    const o = at(r);
    if (forces.value) { const d = Math.hypot(...r), f = Math.min(80, 40 * mass.value / d ** 2); arrowLine(o[0], o[1], o[0] - f * r[0] / d, o[1] + f * r[1] / d, RED); }
    arrowLine(o[0], o[1], o[0] + VS * v[0], o[1] - VS * v[1], GREEN);
    grip(o[0] + VS * v[0], o[1] - VS * v[1], GREEN);
    dot(o[0], o[1], 10, BLUE);
    label("Drag the planet, or the green arrow to change its velocity", 20, 28, GREY);
    if (state !== "moving") label(state === "crashed" ? "Crashed into the star" : "Escaped", X0, 60, RED, "center", 22);

    readout("Orbit", q.energy >= 0 ? "unbound" : q.e < 0.03 ? "circular" : "elliptical");
    readout("Eccentricity e", q.e.toFixed(3));
    readout("Period", q.energy < 0 ? q.period.toFixed(2) + " years" : "never returns");
    readout("Semi-major axis", q.energy < 0 ? q.a.toFixed(2) + " AU" : "none");
    readout("Speed", (Math.hypot(...v) * KMS).toFixed(1) + " km/s");
    readout("Escape speed here", (Math.sqrt(2 * mu() / Math.hypot(...r)) * KMS).toFixed(1) + " km/s");
  });
}

if (typeof document !== "undefined") main();
