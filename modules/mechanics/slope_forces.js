const G = 9.81;

function blockForces(degrees, mass, still, sliding, push, v) {
  const a = degrees * Math.PI / 180, pull = mass * G * Math.sin(a), normal = mass * G * Math.cos(a), drive = pull - push;
  if (Math.abs(v) < 1e-9 && Math.abs(drive) <= still * normal) return { pull, normal, friction: -drive, a: 0, stuck: true };
  const way = Math.abs(v) < 1e-9 ? Math.sign(drive) : Math.sign(v), friction = -way * sliding * normal;
  return { pull, normal, friction, a: (drive + friction) / mass, stuck: false };
}

function main() {
  setSize(900, 560);
  const LONG = 6, P = 82, BX = 70, BY = 470;
  let s = 2, v = 0, calm = 0, slipped = null, steady = 0, trail = [], t = 0;
  const angle = slider("Slope", 0, 60, 0.5, 15, "°"), mass = slider("Mass of the block", 1, 20, 0.5, 5, "kg");
  const still = slider("Grip when still", 0, 1.2, 0.01, 0.5, "", w => { if (sliding.value > w) sliding.set(w); });
  const sliding = slider("Grip when sliding", 0, 1.2, 0.01, 0.35, "", w => { if (w > still.value) still.set(w); });
  const push = slider("Push up the slope", -100, 200, 1, 0, "N");
  const split = checkbox("Split the weight into two parts", true);
  addPlayButton();
  button("Nudge it", () => { v = 0.6; play(true); });
  button("Back to the middle", () => { s = 2; v = 0; t = 0; trail = []; steady = 0; });
  const at = d => { const a = angle.value * Math.PI / 180; return [BX + (LONG - d) * P * Math.cos(a), BY - (LONG - d) * P * Math.sin(a)]; };
  handle(() => at(0), (x, y) => angle.set(Math.round(2 * Math.max(0, Math.atan2(BY - y, x - BX)) * 180 / Math.PI) / 2), 30);
  challenge("Tilt slowly until the block only just slips (within 1.5° of the slipping angle)", () => slipped !== null && still.value >= 0.2 && Math.abs(slipped) <= 1.5);
  challenge("Hold the block still on a slope that is at least 10° too steep for it", () => calm > 2 && push.value > 0 && still.value >= 0.1 && angle.value > Math.atan(still.value) * 180 / Math.PI + 10);
  challenge("Make it slide down at a steady speed for 2 seconds, with no push", () => steady > 2);

  start(dt => {
    const before = v, was = blockForces(angle.value, mass.value, still.value, sliding.value, push.value, v);
    if (dt) for (let i = 0; i < 10; i++) {
      const f = blockForces(angle.value, mass.value, still.value, sliding.value, push.value, v), h = dt / 10; let n = v + f.a * h;
      if (v && n * v < 0) n = 0;
      v = n; s += v * h;
      if (s > LONG - 0.35) { s = LONG - 0.35; v = 0; } if (s < 0.35) { s = 0.35; v = 0; }
    }
    if (!before && v && !push.value) slipped = angle.value - Math.atan(still.value) * 180 / Math.PI;
    t += dt; calm = was.stuck ? calm + dt : 0; steady = !push.value && v > 0.05 && Math.abs(was.a) < 0.12 && s < LONG - 0.4 ? steady + dt : 0;
    if (dt) { trail.push([t, v]); if (trail.length > 900) trail.shift(); }
    clear(); label("Drag the top of the slope to tilt it", 16, 26, WHITE);
    const a = angle.value * Math.PI / 180, c = Math.cos(a), q = Math.sin(a), top = at(0), foot = at(LONG);
    ctx.fillStyle = "#141a29"; ctx.beginPath(); ctx.moveTo(...foot); ctx.lineTo(...top); ctx.lineTo(top[0], BY); ctx.fill(); line(...foot, ...top, "#8894b5", 4); line(20, BY, 600, BY, "#38405c", 2);
    ctx.strokeStyle = GREY; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.arc(BX, BY, 62, -a, 0); ctx.stroke(); label(angle.value.toFixed(1) + "°", BX + 72, BY - 10, WHITE, "left", 14); grip(...top, GREEN);
    const p = at(s), size = 30 + 14 * Math.cbrt(mass.value / 5), x = p[0] - q * size / 2, y = p[1] - c * size / 2;
    ctx.save(); ctx.translate(x, y); ctx.rotate(-a); ctx.fillStyle = "#3b6ea5"; ctx.fillRect(-size / 2, -size / 2, size, size); ctx.strokeStyle = BLUE; ctx.lineWidth = 2; ctx.strokeRect(-size / 2, -size / 2, size, size); ctx.restore();
    const f = blockForces(angle.value, mass.value, still.value, sliding.value, push.value, v), k = 105 / (mass.value * G), show = (F, dx, dy, colour, name, side) => { const l = F * k; if (Math.abs(l) < 3) return; arrowLine(x, y, x + l * dx, y + l * dy, colour, 4); label(name, x + l * dx + side * 9, y + l * dy + (dy > 0.5 ? 16 : -4), colour, side > 0 ? "left" : "right", 13); };
    show(f.normal, -q, -c, GREEN, "ground pushes back", -1); show(mass.value * G, 0, 1, VIOLET, "weight", 1);
    if (split.value) { const e = [x - f.pull * k * c, y + f.pull * k * q], w = [x, y + mass.value * G * k]; line(...e, ...w, "#6a5a9a", 1.5, [4, 4]); show(f.pull, -c, q, "#d7c8ff", "part pulling it down", -1); }
    show(f.friction, -c, q, RED, "friction", f.friction < 0 ? 1 : -1); if (push.value) show(push.value, c, -q, GOLD, "push", push.value > 0 ? 1 : -1);
    const g = plot(640, 70, 235, 170, "Friction at each slope", [0, 60], [0, Math.max(10, mass.value * G * 0.9)], "°", "N"), slip = Math.atan(still.value) * 180 / Math.PI, pts = [];
    for (let i = 0; i <= 60; i += 0.5) { const r = i * Math.PI / 180; pts.push([i, i <= slip ? mass.value * G * Math.sin(r) : sliding.value * mass.value * G * Math.cos(r)]); }
    g.draw(pts, RED, 2.5); line(g.X(Math.min(60, slip)), 70, g.X(Math.min(60, slip)), 240, GREY, 1, [4, 4]); if (!push.value) dot(g.X(angle.value), g.Y(Math.abs(f.friction)), 6, WHITE); label("with no push", 645, 258 + 16, GREY, "left", 12);
    const h = plot(640, 330, 235, 120, "Speed down the slope", [Math.max(0, t - 8), Math.max(8, t)], [-2, 6], "s", "m/s"); h.draw(trail, GOLD, 2);
    label(f.stuck ? "Still: friction matches whatever is needed." : Math.abs(f.a) < 0.12 ? "Moving at a steady speed: the forces balance." : f.a > 0 ? "Speeding up down the slope." : "The push or friction is winning.", 640, 500, f.stuck ? GREEN : GOLD, "left", 12);
    readout("Slips above", slip.toFixed(1) + "°"); readout("Friction", Math.abs(f.friction).toFixed(1) + " N"); readout("Most friction when still", (still.value * f.normal).toFixed(1) + " N"); readout("Acceleration", f.a.toFixed(2) + " m/s²");
  });
}

if (typeof document !== "undefined") main();
