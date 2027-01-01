function collide(a, b, e, stick) {
  const dx = b.x - a.x, dy = b.y - a.y, d = Math.hypot(dx, dy), nx = dx / d, ny = dy / d;
  const vn = (b.vx - a.vx) * nx + (b.vy - a.vy) * ny;
  if (vn >= 0) return null;
  if (stick) {
    const M = a.m + b.m, mu = a.m * b.m / M;
    const L = mu * (dx * (b.vy - a.vy) - dy * (b.vx - a.vx));
    const I = mu * d * d + 0.5 * a.m * a.r ** 2 + 0.5 * b.m * b.r ** 2;
    return { vx: (a.m * a.vx + b.m * b.vx) / M, vy: (a.m * a.vy + b.m * b.vy) / M, spin: L / I, I };
  }
  const j = -(1 + e) * vn / (1 / a.m + 1 / b.m);
  a.vx -= j * nx / a.m; a.vy -= j * ny / a.m;
  b.vx += j * nx / b.m; b.vy += j * ny / b.m;
  return null;
}

function main() {
  setSize(900, 560);
  const S = 90, X = x => 450 + S * x, Y = y => 165 - S * y, V = 38;
  const setup = { a: [-2.5, 0, 2.5, 0], b: [0.5, 0, 0, 0] };
  let a, b, pair = null, hit = false, before, trails = [];
  const ma = slider("Mass of red", 0.5, 8, 0.1, 2, "kg", reset);
  const mb = slider("Mass of blue", 0.5, 8, 0.1, 2, "kg", reset);
  const e = slider("Bounciness e", 0, 1, 0.01, 1, "", reset);
  const stick = checkbox("Stick together on impact", false, reset);
  const rate = slider("Playback speed", 0.1, 2, 0.1, 0.8, "×");

  const puck = ([x, y, vx, vy], m) => ({ x, y, vx, vy, m, r: 0.2 * Math.sqrt(m) });
  const energy = () => pair ? 0.5 * (a.m + b.m) * (pair.vx ** 2 + pair.vy ** 2) + 0.5 * pair.I * pair.spin ** 2
    : 0.5 * a.m * (a.vx ** 2 + a.vy ** 2) + 0.5 * b.m * (b.vx ** 2 + b.vy ** 2);
  const momentum = p => pair ? [p.m * pair.vx, p.m * pair.vy] : [p.m * p.vx, p.m * p.vy];
  function reset() {
    a = puck(setup.a, ma.value); b = puck(setup.b, mb.value);
    pair = null; hit = false; trails = [];
    before = { a: momentum(a), b: momentum(b), E: energy() };
    play(false);
  }
  const preset = (A, B, m1, m2, bounce, glue) => () => { setup.a = A; setup.b = B; ma.set(m1); mb.set(m2); e.set(bounce); stick.set(glue); reset(); };
  addPlayButton();
  button("Back to start", reset);
  button("Equal masses", preset([-2.5, 0, 2.5, 0], [0.5, 0, 0, 0], 2, 2, 1, false));
  button("Glancing hit", preset([-2.5, 0.32, 2.5, 0], [0.5, 0, 0, 0], 2, 2, 1, false));
  button("Head-on crash", preset([-3, 0, 2, 0], [3, 0, -2, 0], 3, 3, 0, true));
  button("Heavy hits light", preset([-3, 0, 2, 0], [0, 0, 0, 0], 8, 0.5, 1, false));
  reset();

  [["a", () => a], ["b", () => b]].forEach(([key, p]) => {
    handle(() => [X(p().x) + V * (pair ? pair.vx : p().vx), Y(p().y) - V * (pair ? pair.vy : p().vy)], (x, y) => {
      const s = setup[key];
      const vx = (x - X(s[0])) / V, vy = (Y(s[1]) - y) / V, slow = Math.hypot(vx, vy) < 0.25;
      s[2] = slow ? 0 : Math.max(-5, Math.min(5, vx)); s[3] = slow ? 0 : Math.max(-5, Math.min(5, vy));
      reset();
    }, 18);
    handle(() => [X(p().x), Y(p().y)], (x, y) => {
      const s = setup[key];
      s[0] = Math.max(-4.6, Math.min(4.6, (x - 450) / S)); s[1] = Math.max(-1.5, Math.min(1.5, (165 - y) / S));
      reset();
    }, 30);
  });

  const speed = p => Math.hypot(p.vx, p.vy);
  const lost = () => before.E ? 1 - energy() / before.E : 0;
  challenge("Make red stop dead and hand all its motion to blue", () => hit && !pair && speed(a) < 0.05 && speed(b) > 0.5 && lost() < 0.01);
  challenge("Make red bounce backwards off blue", () => hit && !pair && setup.a[2] > 0.5 && a.vx < -0.2);
  challenge("Destroy more than 90% of the kinetic energy in one crash", () => hit && before.E > 1 && lost() > 0.9);
  challenge("Send two equal pucks off at right angles to each other", () => {
    if (!hit || pair || speed(a) < 0.3 || speed(b) < 0.3) return false;
    return ma.value === mb.value && Math.abs((a.vx * b.vx + a.vy * b.vy) / speed(a) / speed(b)) < 0.03;
  });

  start(dt => {
    const steps = 20, h = dt * rate.value / steps;
    if (h) for (let k = 0; k < steps; k++) {
      if (pair) {
        const M = a.m + b.m, cx = (a.m * a.x + b.m * b.x) / M + h * pair.vx, cy = (a.m * a.y + b.m * b.y) / M + h * pair.vy;
        const dx = b.x - a.x, dy = b.y - a.y, c = Math.cos(pair.spin * h), s = Math.sin(pair.spin * h);
        const rx = dx * c - dy * s, ry = dx * s + dy * c;
        a.x = cx - rx * b.m / M; a.y = cy - ry * b.m / M; b.x = cx + rx * a.m / M; b.y = cy + ry * a.m / M;
      } else {
        [a, b].forEach(p => { p.x += h * p.vx; p.y += h * p.vy; });
        if (Math.hypot(b.x - a.x, b.y - a.y) < a.r + b.r) {
          const approaching = (b.vx - a.vx) * (b.x - a.x) + (b.vy - a.vy) * (b.y - a.y) < 0;
          if (approaching) { pair = collide(a, b, e.value, stick.value); hit = true; }
        }
      }
    }
    if (dt) trails.push([a.x, a.y, b.x, b.y]);
    if ([a, b].every(p => Math.abs(p.x) > 5.4 || Math.abs(p.y) > 2.2)) play(false);

    clear();
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, 900, 330); ctx.clip();
    ctx.fillStyle = "#0b101c"; ctx.fillRect(0, 0, 900, 330);
    for (let x = 0; x <= 900; x += S) line(x, 0, x, 330, "#141b2c", 1);
    if (trails.length > 1) { curve(trails.map(t => [X(t[0]), Y(t[1])]), "rgba(255,107,107,0.5)", 2); curve(trails.map(t => [X(t[2]), Y(t[3])]), "rgba(76,201,240,0.5)", 2); }
    const cm = [(a.m * a.x + b.m * b.x) / (a.m + b.m), (a.m * a.y + b.m * b.y) / (a.m + b.m)];
    [[a, RED], [b, BLUE]].forEach(([p, colour]) => {
      dot(X(p.x), Y(p.y), p.r * S, colour);
      label(p.m.toFixed(1) + " kg", X(p.x), Y(p.y) + 5, "#0a0c14", "center", 13);
      const vx = pair ? pair.vx : p.vx, vy = pair ? pair.vy : p.vy;
      arrowLine(X(p.x), Y(p.y), X(p.x) + V * vx, Y(p.y) - V * vy, WHITE, 3);
      if (!hit) grip(X(p.x) + V * vx, Y(p.y) - V * vy, GOLD);
    });
    line(X(cm[0]) - 6, Y(cm[1]), X(cm[0]) + 6, Y(cm[1]), GREEN, 2); line(X(cm[0]), Y(cm[1]) - 6, X(cm[0]), Y(cm[1]) + 6, GREEN, 2);
    ctx.restore();
    label("Drag a puck to move it, or its gold handle to set its velocity. Then press Play.", 16, 24, GREY);
    label("+ centre of mass", 884, 24, GREEN, "right", 13);

    const vectors = (x, title, pa, pb) => {
      const k = 100 / Math.max(0.5, Math.hypot(...before.a) + Math.hypot(...before.b)), y = 450;
      label(title, x, 365, WHITE);
      const tip = [x + 40 + k * pa[0], y - k * pa[1]], end = [tip[0] + k * pb[0], tip[1] - k * pb[1]], from = [x + 40, y];
      ctx.save(); ctx.translate(50, 0);
      arrowLine(...from, ...end, GREEN, 6); arrowLine(...from, ...tip, RED, 2.5); arrowLine(...tip, ...end, BLUE, 2.5);
      ctx.restore();
    };
    vectors(20, "Momentum before", before.a, before.b);
    vectors(300, hit ? "Momentum after" : "Momentum now", momentum(a), momentum(b));
    label("red + blue = green total", 20, 540, GREY, "left", 13);
    label("Kinetic energy", 600, 365, WHITE);
    [["before", before.E, GREY], ["now", energy(), GOLD]].forEach(([title, E, colour], n) => {
      label(title, 600, 402 + 40 * n, colour, "left", 13);
      ctx.fillStyle = colour; ctx.fillRect(655, 389 + 40 * n, 160 * E / Math.max(0.01, before.E), 18);
      label(E.toFixed(2) + " J", 885, 403 + 40 * n, WHITE, "right", 13);
    });
    const pt = [momentum(a)[0] + momentum(b)[0], momentum(a)[1] + momentum(b)[1]];
    readout("Total momentum", Math.hypot(...pt).toFixed(2) + " kg m/s");
    readout("Kinetic energy", energy().toFixed(2) + " J");
    readout("Energy lost", (100 * Math.max(0, lost())).toFixed(0) + "%");
    readout("Red speed", (pair ? Math.hypot(pair.vx, pair.vy) : speed(a)).toFixed(2) + " m/s");
    readout("Blue speed", (pair ? Math.hypot(pair.vx, pair.vy) : speed(b)).toFixed(2) + " m/s");
  });
}

if (typeof document !== "undefined") main();
