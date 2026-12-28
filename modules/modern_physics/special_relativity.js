function boost(x, t, b) {
  const g = 1 / Math.sqrt(1 - b * b);
  return [g * (x - b * t), g * (t - b * x)];
}

function main() {
  setSize(900, 560);
  const A = [-2, 1], B = [2, 1];
  let clock = 0;
  const beta = slider("Velocity of the moving frame", -0.95, 0.95, 0.01, 0.5, "c");
  const cone = checkbox("Show the light cone of event A", true);
  const grid = checkbox("Show the moving frame's grid", true);
  const lines = checkbox("Show the moving frame's 'same time' lines", true);
  addPlayButton();
  const preset = (a, b, v) => () => { [A[0], A[1]] = a; [B[0], B[1]] = b; beta.set(v); };
  button("Simultaneous events", preset([-2, 1], [2, 1], 0.5));
  button("Cause and effect", preset([-1, -1], [0, 2], 0.6));
  button("Along a light ray", preset([-2, -2], [2, 2], 0.5));
  button("At rest", () => beta.set(0));

  const S = 58, X = x => 270 + S * x, Y = t => 290 - S * t;
  const gamma = () => 1 / Math.sqrt(1 - beta.value ** 2);
  const move = q => (x, y) => { q[0] = Math.max(-4.3, Math.min(4.3, Math.round((x - 270) / S * 20) / 20)); q[1] = Math.max(-4.3, Math.min(4.3, Math.round((290 - y) / S * 20) / 20)); };
  handle(() => [X(A[0]), Y(A[1])], move(A));
  handle(() => [X(B[0]), Y(B[1])], move(B));
  handle(() => [X(4 * beta.value), Y(4)], x => beta.set(Math.round((x - 270) / S / 4 * 100) / 100), 26);

  const gap = () => { const a = boost(A[0], A[1], beta.value), b = boost(B[0], B[1], beta.value); return { dx: B[0] - A[0], dt: B[1] - A[1], dxm: b[0] - a[0], dtm: b[1] - a[1] }; };
  challenge("Two events at different times in our frame: make them simultaneous in the moving frame", () => Math.abs(gap().dt) > 0.4 && Math.abs(gap().dtm) < 0.03);
  challenge("Reverse the order of two events", () => Math.abs(gap().dt) > 0.3 && gap().dt * gap().dtm < -0.03);
  challenge("Reach a Lorentz factor above 3", () => gamma() > 3);

  start(dt => {
    clock += dt * 0.6;
    const b = beta.value, g = gamma(), q = gap();
    clear();
    ctx.save(); ctx.beginPath(); ctx.rect(15, 40, 510, 500); ctx.clip();
    for (let k = -4; k <= 4; k++) { line(X(k), 40, X(k), 540, "#151a2a", 1); line(15, Y(k), 525, Y(k), "#151a2a", 1); }
    const moving = (x, t) => { const p = boost(x, t, -b); return [X(p[0]), Y(p[1])]; };
    if (grid.value) for (let k = -12; k <= 12; k++) { line(...moving(k, -14), ...moving(k, 14), "rgba(255,200,87,0.13)", 1); line(...moving(-14, k), ...moving(14, k), "rgba(255,200,87,0.13)", 1); }
    if (cone.value) {
      ctx.fillStyle = "rgba(183,156,255,0.10)";
      [1, -1].forEach(s => { ctx.beginPath(); ctx.moveTo(X(A[0]), Y(A[1])); ctx.lineTo(X(A[0] - 10), Y(A[1] + 10 * s)); ctx.lineTo(X(A[0] + 10), Y(A[1] + 10 * s)); ctx.fill(); });
      [1, -1].forEach(s => line(X(A[0] - 10), Y(A[1] - 10 * s), X(A[0] + 10), Y(A[1] + 10 * s), VIOLET, 1.2));
    }
    line(X(-5), Y(0), X(5), Y(0), GREY, 1.5); line(X(0), Y(-5), X(0), Y(5), GREY, 1.5);
    line(...moving(0, -14), ...moving(0, 14), GOLD, 2.5); line(...moving(-14, 0), ...moving(14, 0), GOLD, 2.5);
    if (lines.value) [[A, RED], [B, BLUE]].forEach(([e, colour]) => line(X(e[0] - 10), Y(e[1] - 10 * b), X(e[0] + 10), Y(e[1] + 10 * b), colour, 1.3, [6, 5]));
    ctx.restore();
    label("x", 512, Y(0) - 8, GREY); label("ct", X(0) + 8, 56, GREY);
    grip(X(A[0]), Y(A[1]), RED); label("A", X(A[0]) + 15, Y(A[1]) - 8, RED, "left", 18);
    grip(X(B[0]), Y(B[1]), BLUE); label("B", X(B[0]) + 15, Y(B[1]) - 8, BLUE, "left", 18);
    grip(X(4 * b), Y(4), GOLD);
    label("Drag events A and B, or the gold handle to change speed", 20, 26, WHITE);

    label("Light clocks", 560, 60, WHITE);
    const zig = u => 1 - Math.abs(((u % 2) + 2) % 2 - 1);
    const tall = 110, y0 = 215;
    const draw = (x, h, colour, title) => { line(x - 22, y0, x + 22, y0, colour, 4); line(x - 22, y0 - tall, x + 22, y0 - tall, colour, 4); dot(x, y0 - tall * h, 6, WHITE); label(title, x, y0 + 22, colour, "center", 13); };
    draw(590, zig(clock), GREY, "at rest");
    const track = 200, cx = b === 0 ? 755 : 655 + ((b * clock * tall) % track + track) % track, path = [];
    for (let k = 0; k <= 60; k++) {
      const u = clock - k * 0.04, x = cx - b * tall * k * 0.04;
      if (x > 645 && x < 865) path.push([x, y0 - tall * zig(u / g)]);
    }
    if (path.length > 1) curve(path, "rgba(255,200,87,0.6)", 1.5);
    draw(cx, zig(clock / g), GOLD, "moving");
    label("ticks: " + Math.floor(clock / 2), 560, 265, GREY); label("ticks: " + Math.floor(clock / 2 / g), 700, 265, GOLD);

    label("A 1 m ruler, seen from our frame", 560, 315, WHITE, "left", 13);
    ctx.fillStyle = GREY; ctx.fillRect(560, 328, 200, 12); ctx.fillStyle = GOLD; ctx.fillRect(560, 348, 200 / g, 12);
    label("at rest", 770, 339, GREY, "left", 12); label((1 / g).toFixed(2) + " m moving", 770, 359, GOLD, "left", 12);

    const s2 = q.dt ** 2 - q.dx ** 2, kind = Math.abs(s2) < 0.02 ? "light-like" : s2 > 0 ? "time-like" : "space-like";
    const order = d => Math.abs(d) < 0.03 ? "A and B together" : d > 0 ? "A first, then B" : "B first, then A";
    label("In our frame:  " + order(q.dt), 560, 415, WHITE); label("In the moving frame:  " + order(q.dtm), 560, 442, GOLD);
    label(kind === "space-like" ? "Neither can cause the other, so the order can change." : "Everyone agrees which came first.", 560, 474, GREY, "left", 13);
    readout("Lorentz factor γ", g.toFixed(3));
    readout("Time gap, our frame", q.dt.toFixed(2));
    readout("Time gap, moving frame", q.dtm.toFixed(2));
    readout("Interval s² (same for all)", s2.toFixed(2));
    readout("Separation", kind);
  });
}

if (typeof document !== "undefined") main();
