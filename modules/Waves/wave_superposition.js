function pluckHarmonics(at, height, count) {
  const b = [];
  for (let n = 1; n <= count; n++) b.push(2 * height * Math.sin(n * Math.PI * at) / (n * n * Math.PI ** 2 * at * (1 - at)));
  return b;
}

function main() {
  setSize(900, 560);
  let t = 0, trace = [], pluck = { at: 0.3, h: 1 }, pulling = false, probe = 1.5;
  const mode = select("Experiment", ["Two waves", "Plucked string"], () => { t = 0; trace = []; });
  const A1 = slider("Wave 1 amplitude", 0, 1, 0.05, 0.8, ""), l1 = slider("Wave 1 wavelength", 0.5, 6, 0.05, 2, "m"), f1 = slider("Wave 1 frequency", 0.1, 3, 0.05, 0.5, "Hz");
  const A2 = slider("Wave 2 amplitude", 0, 1, 0.05, 0.8, ""), l2 = slider("Wave 2 wavelength", 0.5, 6, 0.05, 2, "m"), f2 = slider("Wave 2 frequency", 0.1, 3, 0.05, 0.5, "Hz");
  const phi = slider("Wave 2 phase", 0, 360, 5, 0, "°");
  const back = checkbox("Wave 2 travels to the left", false);
  const pitch = slider("String fundamental", 0.1, 1.5, 0.05, 0.4, "Hz"), damp = slider("String damping", 0, 1, 0.02, 0.1, "per s");
  const rate = slider("Playback speed", 0.1, 2, 0.1, 1, "×");
  const two = () => mode.value === "Two waves";
  addPlayButton();
  const set = (a, b, c, d, e, f, p, left) => () => { mode.set("Two waves"); A1.set(a); l1.set(b); f1.set(c); A2.set(d); l2.set(e); f2.set(f); phi.set(p); back.set(left); t = 0; trace = []; };
  button("In phase", set(0.8, 2, 0.5, 0.8, 2, 0.5, 0, false));
  button("Cancel", set(0.8, 2, 0.5, 0.8, 2, 0.5, 180, false));
  button("Standing wave", set(0.8, 2, 0.5, 0.8, 2, 0.5, 0, true));
  button("Beats", set(0.8, 1, 2, 0.8, 1.15, 1.75, 0, false));
  button("Pluck again", () => { mode.set("Plucked string"); t = 0; trace = []; play(true); });

  const X = x => 40 + 82 * x, LEN = 10;
  const w1 = x => A1.value * Math.sin(2 * Math.PI * (x / l1.value - f1.value * t));
  const w2 = x => A2.value * Math.sin(2 * Math.PI * (x / l2.value + (back.value ? 1 : -1) * f2.value * t) + phi.value * Math.PI / 180);
  const coeff = () => pluckHarmonics(pluck.at, pluck.h, 30);
  const string = (x, b) => {
    if (pulling) return x / LEN < pluck.at ? pluck.h * x / LEN / pluck.at : pluck.h * (1 - x / LEN) / (1 - pluck.at);
    let s = 0;
    for (let n = 1; n <= b.length; n++) s += b[n - 1] * Math.sin(n * Math.PI * x / LEN) * Math.cos(2 * Math.PI * n * pitch.value * t) * Math.exp(-damp.value * n * t);
    return s;
  };
  handle(() => [X(probe), 460], x => { probe = Math.max(0, Math.min(LEN, (x - 40) / 82)); trace = []; }, 26);
  handle(() => two() ? null : [450, 200], (x, y) => {
    pulling = true; play(false); t = 0;
    pluck.at = Math.max(0.05, Math.min(0.95, (x - 40) / 820)); pluck.h = Math.max(-1.2, Math.min(1.2, (200 - y) / 110)) || 0.01;
  }, 420, () => { pulling = false; trace = []; play(true); }, true);

  const same = (a, b) => Math.abs(a.value - b.value) < 0.01;
  challenge("Build a standing wave", () => two() && back.value && same(A1, A2) && same(l1, l2) && same(f1, f2) && A1.value > 0.1);
  challenge("Make two waves beat exactly once every 2 seconds", () => two() && Math.abs(Math.abs(f1.value - f2.value) - 0.5) < 0.001 && A1.value > 0.1 && A2.value > 0.1);
  challenge("Pluck the string where every even harmonic disappears", () => !two() && !pulling && Math.abs(pluck.at - 0.5) < 0.008 && Math.abs(pluck.h) > 0.2);

  start(dt => {
    t += dt * rate.value;
    [A1, l1, f1, A2, l2, f2, phi].forEach(s => s.show(two())); [pitch, damp].forEach(s => s.show(!two()));
    clear();
    const b = coeff(), sum = [], a1 = [], a2 = [];
    for (let k = 0; k <= 500; k++) {
      const x = k / 500 * LEN;
      if (two()) { a1.push([X(x), 90 - 42 * w1(x)]); a2.push([X(x), 185 - 42 * w2(x)]); sum.push([X(x), 320 - 42 * (w1(x) + w2(x))]); }
      else sum.push([X(x), 200 - 110 * string(x, b)]);
    }
    if (two()) {
      line(40, 90, 860, 90, "#262b3d", 1); line(40, 185, 860, 185, "#262b3d", 1); line(40, 320, 860, 320, "#262b3d", 1);
      curve(a1, BLUE, 2); curve(a2, GREEN, 2); curve(sum, GOLD, 3);
      label("wave 1", 40, 34, BLUE, "left", 13); label("wave 2", 40, 134, GREEN, "left", 13); label("sum of the two", 40, 232, GOLD, "left", 13);
      line(X(probe), 50, X(probe), 460, "rgba(255,107,107,0.5)", 1, [4, 5]);
      dot(X(probe), 320 - 42 * (w1(probe) + w2(probe)), 6, RED);
      if (back.value && same(l1, l2) && same(f1, f2) && same(A1, A2)) for (let n = 0; n < 60; n++) {
        const x = (n - phi.value / 360 - 20) * l1.value / 2;
        if (x >= 0 && x <= LEN) dot(X(x), 320, 5, WHITE);
      }
    } else {
      line(40, 200, 860, 200, "#262b3d", 1); dot(40, 200, 7, GREY); dot(860, 200, 7, GREY);
      curve(sum, GOLD, 3);
      label("Pull the string anywhere and let go", 40, 34, WHITE);
      const hx = X(pluck.at * LEN), hy = 200 - 110 * (pulling || t === 0 ? pluck.h : string(pluck.at * LEN, b));
      grip(hx, hy, GOLD);
      label("Harmonics in the sound", 40, 352, WHITE, "left", 13);
      const big = Math.max(...b.map(Math.abs));
      for (let n = 0; n < 12; n++) { const h = 62 * Math.abs(b[n]) / big; ctx.fillStyle = n % 2 ? VIOLET : BLUE; ctx.fillRect(210 + n * 50, 425 - h, 28, h); label(String(n + 1), 224 + n * 50, 441, GREY, "center", 12); }
      dot(X(probe), 200 - 110 * string(probe, b), 6, RED);
    }
    line(40, 460, 860, 460, "#38405c", 3); grip(X(probe), 460, RED); label("probe", X(probe), 446, RED, "center", 13);
    const now = two() ? w1(probe) + w2(probe) : string(probe, b);
    if (dt) trace.push([t, now]);
    while (trace.length && trace[0][0] < t - 8) trace.shift();
    line(40, 520, 860, 520, "#262b3d", 1);
    curve(trace.map(p => [40 + (p[0] - Math.max(0, t - 8)) / 8 * 820, 520 - 17 * p[1]]), RED, 2);
    label("probe over the last 8 s", 40, 554, GREY, "left", 12);
    if (two()) {
      readout("Beat frequency", Math.abs(f1.value - f2.value).toFixed(2) + " Hz");
      readout("Speed of wave 1", (f1.value * l1.value).toFixed(2) + " m/s");
      readout("Speed of wave 2", (f2.value * l2.value).toFixed(2) + " m/s");
    } else {
      readout("Beat frequency", "no beats");
      readout("Speed of wave 1", (2 * LEN * pitch.value).toFixed(2) + " m/s on string");
      readout("Speed of wave 2", "one string only");
    }
    readout("Probe now", now.toFixed(2));
  });
}

if (typeof document !== "undefined") main();
