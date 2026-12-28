function bateman(t, n0, T1, T2) {
  const a = Math.LN2 / T1, parent = n0 * Math.exp(-a * t);
  if (!T2) return { parent, daughter: n0 - parent, last: 0 };
  const b = Math.LN2 / T2;
  const daughter = Math.abs(a - b) < 1e-9 * a ? n0 * a * t * Math.exp(-a * t) : n0 * a / (b - a) * (Math.exp(-a * t) - Math.exp(-b * t));
  return { parent, daughter, last: n0 - parent - daughter };
}

function main() {
  setSize(900, 540);
  const isotopes = {
    "Carbon-14": [5730, "years", "β"], "Uranium-238": [4.47, "billion years", "α"], "Cobalt-60": [5.27, "years", "β+γ"],
    "Radon-222": [3.82, "days", "α"], "Iodine-131": [8.02, "days", "β+γ"], "Polonium-210": [138.4, "days", "α"],
    "Technetium-99m": [6.01, "hours", "γ"], "Mystery isotope": [0, "s", "?"]
  };
  const cols = 30, N = 900;
  let state, t, trace, flashes, T, guess = 0, clicks = 0;
  const kind = select("Isotope", Object.keys(isotopes), reset);
  const second = slider("Daughter half-life, as a multiple of the parent's (0 = stable)", 0, 2, 0.05, 0, "", reset);
  const rate = slider("Playback", 0.05, 1, 0.05, 0.25, "half-lives per s");
  const theory = checkbox("Show the theory curve", true);
  const mystery = () => kind.value === "Mystery isotope";
  const span = () => mystery() ? 120 : 5 * T;

  function reset() {
    T = mystery() ? 9 + 25 * Math.random() : isotopes[kind.value][0];
    state = new Uint8Array(N); t = 0; trace = [[0, N, 0]]; flashes = []; guess = span() * 0.5; clicks = 0;
  }
  reset();
  addPlayButton();
  button("⟲ New sample", () => { reset(); play(true); });

  const P = { x: 500, y: 60, w: 370, h: 330 };
  handle(() => [P.x + guess / span() * P.w, P.y + P.h], x => { guess = Math.max(0, Math.min(1, (x - P.x) / P.w)) * span(); }, 30);
  const left = () => state.reduce((s, v) => s + (v === 0), 0);
  challenge("Mystery isotope: run it to the end, then drag the marker to its half-life (within 7%)", () => mystery() && t > 60 && !held && Math.abs(guess / T - 1) < 0.07);
  challenge("Carbon dating: pause when 25% (±1%) of the carbon-14 is left", () => !playing && kind.value === "Carbon-14" && Math.abs(left() / N - 0.25) <= 0.01);
  challenge("Give the daughter its own decay so it rises and then falls away", () => second.value > 0 && t > 3 * T && trace[trace.length - 1][2] < 0.6 * Math.max(...trace.map(p => p[2])));

  start(dt => {
    if (dt && t < span()) {
      const h = mystery() ? dt * 5 : dt * rate.value * T;
      const p1 = 1 - Math.pow(2, -h / T), p2 = second.value ? 1 - Math.pow(2, -h / (T * second.value)) : 0;
      for (let n = 0; n < N; n++) {
        if (state[n] === 0 ? Math.random() < p1 : state[n] === 1 && Math.random() < p2) {
          state[n]++; clicks++;
          flashes.push({ x: 30 + (n % cols) * 14, y: 75 + Math.floor(n / cols) * 14, a: 2 * Math.PI * Math.random(), d: 0 });
        }
      }
      t += h;
      trace.push([t, left(), state.reduce((s, v) => s + (v === 1), 0)]);
    }
    clear();
    const colours = [BLUE, second.value ? GOLD : "#3a4056", "#3a4056"];
    for (let n = 0; n < N; n++) dot(30 + (n % cols) * 14, 75 + Math.floor(n / cols) * 14, 5, colours[state[n]]);
    flashes = flashes.filter(f => (f.d += 4) < 60);
    flashes.forEach(f => {
      ctx.globalAlpha = 1 - f.d / 60;
      const c = Math.cos(f.a), s = Math.sin(f.a);
      line(f.x + f.d * c, f.y + f.d * s, f.x + (f.d + 12) * c, f.y + (f.d + 12) * s, RED, 2.5);
    });
    ctx.globalAlpha = 1;
    label("Each dot is one nucleus. Nobody can say which decays next.", 22, 42, WHITE, "left", 13);
    label("parent", 30, 520, BLUE); label("daughter", 100, 520, second.value ? GOLD : GREY); if (second.value) label("stable product", 180, 520, GREY);

    const unit = isotopes[kind.value][1], g = plot(P.x, P.y, P.w, P.h, "Nuclei against time", [0, span()], [0, N], unit, "nuclei");
    line(P.x, g.Y(N / 2), P.x + P.w, g.Y(N / 2), "#38405c", 1, [4, 5]);
    label("half", P.x + P.w - 4, g.Y(N / 2) - 5, GREY, "right", 12);
    if (theory.value && !mystery()) {
      const a = [], b = [];
      for (let n = 0; n <= 200; n++) { const q = bateman(n / 200 * span(), N, T, T * second.value); a.push([n / 200 * span(), q.parent]); b.push([n / 200 * span(), q.daughter]); }
      g.draw(a, GREY, 1.5, [5, 5]); if (second.value) g.draw(b, GREY, 1.5, [5, 5]);
    }
    g.draw(trace.map(p => [p[0], p[1]]), BLUE, 2.5);
    if (second.value) g.draw(trace.map(p => [p[0], p[2]]), GOLD, 2.5);
    const x = g.X(guess);
    line(x, P.y, x, P.y + P.h, GREEN, 1.5, [6, 4]);
    grip(x, P.y + P.h, GREEN);
    label("Marker: " + Number(guess.toPrecision(3)) + " " + unit, P.x, 440, GREEN);
    if (mystery() && t < 60) label("Watch the curve, then place the marker at the half-life", P.x, 465, GREY, "left", 13);
    readout("Time passed", Number(t.toPrecision(3)) + " " + unit);
    readout("Parent nuclei left", left() + " (" + (100 * left() / N).toFixed(1) + "%)");
    readout("Half-life", mystery() ? "yours to find" : T + " " + unit);
    readout("Radiation", isotopes[kind.value][2]);
    readout("Decays counted", String(clicks));
  });
}

if (typeof document !== "undefined") main();
