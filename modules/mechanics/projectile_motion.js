function flight(v, angle, g, k, height) {
  let x = 0, y = height, vx = v * Math.cos(angle), vy = v * Math.sin(angle), t = 0;
  const path = [[0, x, y]], h = Math.max(0.002, v / g / 400);
  const f = (a, b) => { const s = Math.hypot(a, b); return [-k * s * a, -g - k * s * b]; };
  while (t < 400) {
    const a = f(vx, vy), b = f(vx + h * a[0] / 2, vy + h * a[1] / 2);
    const nx = x + h * (vx + h * a[0] / 2), ny = y + h * (vy + h * a[1] / 2);
    if (ny < 0) {
      const part = y / (y - ny);
      path.push([t + part * h, x + part * (nx - x), 0]);
      break;
    }
    x = nx; y = ny; vx += h * b[0]; vy += h * b[1]; t += h;
    path.push([t, x, y]);
  }
  return { path, range: path[path.length - 1][1], time: path[path.length - 1][0], top: Math.max(...path.map(p => p[2])) };
}

function main() {
  setSize(900, 520);
  const worlds = { Earth: 9.81, Moon: 1.62, Mars: 3.71, Jupiter: 24.79 };
  const world = select("World", Object.keys(worlds), changed);
  const speed = slider("Launch speed", 2, 35, 0.1, 24, "m/s", changed);
  const angle = slider("Launch angle", 0, 90, 0.5, 40, "°", changed);
  const height = slider("Launch height", 0, 30, 0.5, 0, "m", changed);
  const air = slider("Air resistance", 0, 0.05, 0.001, 0, "per m", changed);
  const guide = checkbox("Show the predicted path", false);
  const rate = slider("Playback speed", 0.25, 4, 0.25, 1, "×");
  let shot, t = null, old = [], target = 45, hits = {}, view = 130;

  function changed() { t = null; shot = flight(speed.value, angle.value * Math.PI / 180, worlds[world.value], air.value, height.value); }
  changed();
  const S = () => 820 / view, X = x => 50 + x * S(), Y = y => 470 - y * S();

  button("🚀 Launch", () => { changed(); t = 0; play(true); });
  addPlayButton();
  button("Clear old paths", () => { old = []; });
  button("Move target", () => { target = view * (0.25 + 0.65 * Math.random()); });

  handle(() => [X(0) + 5 * speed.value * Math.cos(angle.value * Math.PI / 180), Y(height.value) - 5 * speed.value * Math.sin(angle.value * Math.PI / 180)], (x, y) => {
    const dx = Math.max(0, x - X(0)), dy = Math.max(0, Y(height.value) - y);
    speed.set(Math.hypot(dx, dy) / 5);
    angle.set(Math.round(2 * Math.atan2(dy, dx) * 180 / Math.PI) / 2);
    changed();
  }, 26);
  handle(() => [X(target), Y(0)], x => { target = Math.max(5, (x - 50) / S()); }, 22);

  challenge("Hit the target", () => hits.any);
  challenge("Hit it with a launch angle above 60°", () => hits.steep);
  challenge("Hit it on the Moon", () => hits.moon);
  challenge("Hit it with air resistance of 0.02 or more", () => hits.air);

  start(dt => {
    const wanted = Math.max(130, shot.range * 1.1, shot.top * 2.1);
    view += (wanted - view) * 0.15;
    if (t !== null && dt) {
      t += dt * rate.value;
      if (t >= shot.time) {
        t = null;
        old.push(shot.path);
        if (old.length > 6) old.shift();
        if (Math.abs(shot.range - target) < view * 0.015) {
          hits.any = true;
          if (angle.value > 60) hits.steep = true;
          if (world.value === "Moon") hits.moon = true;
          if (air.value >= 0.02) hits.air = true;
        }
      }
    }
    clear();
    ctx.fillStyle = "#15231a"; ctx.fillRect(0, Y(0), 900, 50);
    const step = view > 1000 ? 500 : view > 400 ? 100 : 20;
    for (let d = 0; d < view; d += step) { line(X(d), Y(0), X(d), Y(0) + 7, GREY, 1); label(d + " m", X(d), Y(0) + 23, GREY, "center", 12); }
    old.forEach((p, n) => { ctx.globalAlpha = 0.2 + 0.5 * n / old.length; curve(p.map(q => [X(q[1]), Y(q[2])]), VIOLET, 2); });
    ctx.globalAlpha = 1;
    if (guide.value) curve(shot.path.map(q => [X(q[1]), Y(q[2])]), GREY, 1.5, [5, 6]);
    if (height.value) { ctx.fillStyle = "#2a3148"; ctx.fillRect(X(0) - 20, Y(height.value), 22, height.value * S()); }
    line(X(target) - view * 0.015 * S(), Y(0), X(target) + view * 0.015 * S(), Y(0), RED, 8);
    grip(X(target), Y(0), RED);
    label("target", X(target), Y(0) - 18, RED, "center", 13);
    if (t === null) {
      const a = angle.value * Math.PI / 180, ex = X(0) + 5 * speed.value * Math.cos(a), ey = Y(height.value) - 5 * speed.value * Math.sin(a);
      arrowLine(X(0), Y(height.value), ex, ey, GOLD, 3);
      dot(X(0), Y(height.value), 9, BLUE);
      grip(ex, ey, GOLD);
    } else {
      const now = shot.path.filter(p => p[0] <= t), p = now[now.length - 1];
      curve(now.map(q => [X(q[1]), Y(q[2])]), BLUE, 2.5);
      dot(X(p[1]), Y(p[2]), 9, BLUE);
    }
    label("Drag the arrow to aim, drag the target, then launch", 20, 28, GREY);
    readout("Range", shot.range.toFixed(1) + " m");
    readout("Maximum height", shot.top.toFixed(1) + " m");
    readout("Flight time", shot.time.toFixed(2) + " s");
    readout("Distance to target", (shot.range - target).toFixed(1) + " m");
  });
}

if (typeof document !== "undefined") main();
