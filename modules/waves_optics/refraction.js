const GLASSES = { "Water": [1.324, 3100], "Glass": [1.5046, 4200], "Dense flint glass": [1.728, 13420], "Diamond": [2.378, 13000] };
const refractive = (name, nm) => GLASSES[name][0] + GLASSES[name][1] / (nm * nm);

function outline(shape, size, turn) {
  if (shape === "Raindrop") return { circle: size };
  const s = size, raw = shape === "Prism" ? [[0, -1.155 * s], [s, 0.577 * s], [-s, 0.577 * s]]
    : shape === "Block" ? [[-1.25 * s, -0.6 * s], [1.25 * s, -0.6 * s], [1.25 * s, 0.6 * s], [-1.25 * s, 0.6 * s]]
      : null;
  const c = Math.cos(turn), q = Math.sin(turn);
  if (raw) return { points: raw.map(p => [c * p[0] - q * p[1], q * p[0] + c * p[1]]) };
  return { half: s, axis: [c, q] };
}

function nextHit(o, x, y, dx, dy) {
  let best = null;
  const keep = (t, nx, ny) => { if (t > 1e-6 && (!best || t < best.t)) best = { t, nx, ny }; };
  const circle = (r, ok) => {
    const b = x * dx + y * dy, d = b * b - (x * x + y * y - r * r);
    if (d <= 0) return;
    [-b - Math.sqrt(d), -b + Math.sqrt(d)].forEach(t => { const hx = x + t * dx, hy = y + t * dy; if (!ok || ok(hx, hy)) keep(t, hx / r, hy / r); });
  };
  if (o.circle) circle(o.circle);
  if (o.half) {
    const [ax, ay] = o.axis;
    circle(o.half, (hx, hy) => hx * ax + hy * ay > 0);
    const den = dx * ax + dy * ay;
    if (Math.abs(den) > 1e-9) { const t = -(x * ax + y * ay) / den, hx = x + t * dx, hy = y + t * dy; if (Math.hypot(hx, hy) < o.half) keep(t, -ax, -ay); }
  }
  if (o.points) o.points.forEach((p, i) => {
    const q = o.points[(i + 1) % o.points.length], ex = q[0] - p[0], ey = q[1] - p[1], den = dx * ey - dy * ex;
    if (Math.abs(den) < 1e-9) return;
    const t = ((p[0] - x) * ey - (p[1] - y) * ex) / den, u = ((p[0] - x) * dy - (p[1] - y) * dx) / den;
    const l = Math.hypot(ex, ey);
    if (u >= 0 && u <= 1) keep(t, ey / l, -ex / l);
  });
  return best;
}

function bend(dx, dy, nx, ny, from, to) {
  let c = -(dx * nx + dy * ny);
  if (c < 0) { nx = -nx; ny = -ny; c = -c; }
  const k = from / to, s2 = k * k * (1 - c * c), back = [dx + 2 * c * nx, dy + 2 * c * ny];
  if (s2 >= 1) return { back, R: 1, inAngle: Math.acos(Math.min(1, c)) };
  const c2 = Math.sqrt(1 - s2), rs = (from * c - to * c2) / (from * c + to * c2), rp = (from * c2 - to * c) / (from * c2 + to * c);
  return { back, on: [k * dx + (k * c - c2) * nx, k * dy + (k * c - c2) * ny], R: (rs * rs + rp * rp) / 2, inAngle: Math.acos(Math.min(1, c)), outAngle: Math.acos(c2) };
}

function traceRay(o, n, x, y, dx, dy) {
  const out = { lines: [], exits: [], hits: [] }, todo = [{ x, y, dx, dy, I: 1, inside: false, depth: 0 }];
  while (todo.length) {
    const r = todo.pop(), h = nextHit(o, r.x, r.y, r.dx, r.dy);
    if (!h) { out.lines.push([r.x, r.y, r.x + 3000 * r.dx, r.y + 3000 * r.dy, r.I]); if (r.depth) out.exits.push(r); continue; }
    const hx = r.x + h.t * r.dx, hy = r.y + h.t * r.dy;
    out.lines.push([r.x, r.y, hx, hy, r.I]);
    const b = bend(r.dx, r.dy, h.nx, h.ny, r.inside ? n : 1, r.inside ? 1 : n);
    out.hits.push({ x: hx, y: hy, inside: r.inside, depth: r.depth, I: r.I, ...b, nx: h.nx, ny: h.ny });
    if (r.depth > 11) continue;
    const e = 1e-4;
    if (b.on && r.I * (1 - b.R) > 0.004) todo.push({ x: hx + e * b.on[0], y: hy + e * b.on[1], dx: b.on[0], dy: b.on[1], I: r.I * (1 - b.R), inside: !r.inside, depth: r.depth + 1, bounced: r.bounced || 0 });
    if (r.I * b.R > 0.004) todo.push({ x: hx + e * b.back[0], y: hy + e * b.back[1], dx: b.back[0], dy: b.back[1], I: r.I * b.R, inside: r.inside, depth: r.depth + 1, bounced: (r.bounced || 0) + (r.inside ? 1 : 10) });
  }
  return out;
}

function main() {
  setSize(900, 560);
  const CX = 480, CY = 285, SIZE = 125, COLOURS = [660, 620, 590, 570, 540, 510, 480, 455, 430];
  const lamp = { x: 90, y: 400 }, aim = { x: 405, y: 262 };
  const shape = select("Shape", ["Prism", "Block", "Half circle", "Raindrop"], v => place(v));
  const stuff = select("Made of", ["Glass", "Dense flint glass", "Diamond", "Water"]);
  const light = select("Light", ["White", "One colour"], v => nm.show(v !== "White"));
  const nm = slider("Wavelength", 400, 700, 5, 590, "nm"); nm.show(false);
  const turn = slider("Turn the shape", -180, 180, 1, 0, "°");
  const weak = checkbox("Show weak reflections", false);
  const put = (a, b, c, d) => { lamp.x = a; lamp.y = b; aim.x = c; aim.y = d; };
  function place(v) {
    turn.set(0);
    if (v === "Prism") { stuff.set("Glass"); put(90, 400, 405, 262); }
    if (v === "Block") { stuff.set("Glass"); put(180, 60, 430, 210); }
    if (v === "Half circle") { stuff.set("Glass"); put(700, 190, 480, 285); }
    if (v === "Raindrop") { stuff.set("Water"); put(120, 230, 410, 230); }
  }
  button("Start again", () => place(shape.value));
  handle(() => [lamp.x, lamp.y], (x, y) => { const dx = x - lamp.x, dy = y - lamp.y; lamp.x = x; lamp.y = y; if (shape.value === "Raindrop") { aim.x += dx; aim.y += dy; } }, 30);
  handle(() => [aim.x, aim.y], (x, y) => { aim.x = x; aim.y = y; }, 26);
  let info = {}, rainbow = false;
  const strongest = r => r.exits.filter(e => e.bounced < 10).sort((a, b) => b.I - a.I)[0];
  const angleOf = e => Math.atan2(e.dy, e.dx) * 180 / Math.PI;
  const apart = (a, b) => Math.abs(((a - b + 540) % 360) - 180);
  challenge("Trap the light: find total internal reflection", () => info.trapped);
  challenge("Spread white light by more than 5°", () => info.spread > 5);
  challenge("Rainbow: send light back out of a water drop, turned by 138° (±0.5°)", () => rainbow);

  start(() => {
    const o = outline(shape.value, SIZE, turn.value * Math.PI / 180), white = light.value === "White";
    const d = Math.hypot(aim.x - lamp.x, aim.y - lamp.y) || 1, dx = (aim.x - lamp.x) / d, dy = (aim.y - lamp.y) / d, start = Math.atan2(dy, dx) * 180 / Math.PI;
    clear();
    ctx.save(); ctx.translate(CX, CY); ctx.beginPath();
    if (o.circle) ctx.arc(0, 0, o.circle, 0, 2 * Math.PI);
    if (o.half) { const a = Math.atan2(o.axis[1], o.axis[0]); ctx.arc(0, 0, o.half, a - Math.PI / 2, a + Math.PI / 2); ctx.closePath(); }
    if (o.points) { o.points.forEach((p, i) => i ? ctx.lineTo(...p) : ctx.moveTo(...p)); ctx.closePath(); }
    ctx.fillStyle = "rgba(76,201,240,0.13)"; ctx.fill(); ctx.strokeStyle = "#5f86a8"; ctx.lineWidth = 2; ctx.stroke(); ctx.restore();
    const list = white ? COLOURS : [nm.value], rays = list.map(l => traceRay(o, refractive(stuff.value, l), lamp.x - CX, lamp.y - CY, dx, dy));
    ctx.save(); ctx.globalCompositeOperation = "lighter"; ctx.lineCap = "round";
    rays.forEach((r, i) => r.lines.forEach((s, j) => {
      if (s[4] < (weak.value ? 0.004 : shape.value === "Raindrop" ? 0.02 : 0.12)) return;
      const first = j === 0;
      ctx.globalAlpha = first && white ? 0.3 : Math.min(1, 0.25 + 0.9 * Math.sqrt(s[4])) * (white ? 0.8 : 1);
      line(CX + s[0], CY + s[1], CX + s[2], CY + s[3], first && white ? "#ffffff" : wavelengthColour(list[i]), first ? 3 : 2);
    }));
    ctx.restore();
    const mid = rays[Math.floor(rays.length / 2)], hit = mid.hits[0], n = refractive(stuff.value, list[Math.floor(list.length / 2)]);
    if (hit) {
      const x = CX + hit.x, y = CY + hit.y; line(x - 55 * hit.nx, y - 55 * hit.ny, x + 55 * hit.nx, y + 55 * hit.ny, "#aeb6cc", 1.2, [4, 4]);
    }
    const trapped = mid.hits.find(h => h.inside && h.R === 1 && h.I > 0.3);
    if (trapped) label("total internal reflection", Math.min(780, Math.max(120, CX + trapped.x)), CY + trapped.y + (trapped.y > 0 ? 28 : -18), GOLD, "center", 13);
    const exits = rays.map(strongest), ends = exits.filter(Boolean).map(angleOf), sameWay = exits.every(e => e && e.bounced === exits[0].bounced);
    let bowTurn = null;
    if (shape.value === "Raindrop") {
      const back = rays.map(r => r.exits.filter(e => e.bounced === 1).sort((a, b) => b.I - a.I)[0]);
      if (back[0]) bowTurn = apart(angleOf(back[0]), start);
    }
    info = { trapped: !!trapped, spread: white && sameWay && ends.length > 1 ? apart(ends[0], ends[ends.length - 1]) : 0 };
    rainbow = shape.value === "Raindrop" && stuff.value === "Water" && bowTurn !== null && Math.abs(bowTurn - 137.9) < 0.6;
    ctx.save(); ctx.translate(lamp.x, lamp.y); ctx.rotate(Math.atan2(dy, dx)); ctx.fillStyle = "#56607c"; ctx.fillRect(-36, -11, 36, 22); ctx.restore();
    grip(lamp.x, lamp.y, GREEN); dot(aim.x, aim.y, 6, GREEN);
    label("Drag the lamp, and the green dot it points at", 16, 26, WHITE);
    if (shape.value === "Raindrop") label("Slide the lamp up and down. Red light bunches up at one angle, and that is where you see a rainbow.", 16, 546, GREY, "left", 13);
    else label("The dotted line is at right angles to the surface.", 16, 546, GREY, "left", 13);
    const deg = a => (a * 180 / Math.PI).toFixed(1) + "°";
    readout("Refractive index", n.toFixed(3));
    readout("Angle in", hit ? deg(hit.inAngle) : "misses");
    readout("Angle inside", hit && hit.outAngle !== undefined ? deg(hit.outAngle) : "—");
    readout("Critical angle", deg(Math.asin(1 / n)));
    readout("Colour spread", info.spread ? info.spread.toFixed(1) + "°" : "—");
    readout("Turned by", bowTurn !== null ? bowTurn.toFixed(1) + "°" : exits[0] ? apart(ends[Math.floor(ends.length / 2)], start).toFixed(1) + "°" : "—");
  });
}

if (typeof document !== "undefined") main();
