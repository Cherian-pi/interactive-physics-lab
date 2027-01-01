const SHAPES = [
  { name: "Solid ball", k: 0.4, colour: "#4cc9f0" },
  { name: "Disc", k: 0.5, colour: "#ffc857" },
  { name: "Hollow ball", k: 2 / 3, colour: "#b79cff" },
  { name: "Hoop", k: 1, colour: "#ff6b6b" }
];

function motion(k, degrees, mu, g) {
  const a = degrees * Math.PI / 180, pull = g * Math.sin(a), grip = mu * g * Math.cos(a);
  const needed = pull * k / (1 + k);
  if (needed <= grip) return { a: pull / (1 + k), spin: pull / (1 + k), slips: false };
  return { a: pull - grip, spin: grip / k, slips: true };
}

function main() {
  setSize(900, 560);
  const L = 4, G = 9.81, P = 130;
  let t = 0, running = false, finished = false;
  const angle = slider("Slope", 5, 40, 1, 20, "°", reset);
  const mu = slider("Grip (friction coefficient)", 0, 0.8, 0.01, 0.4, "", reset);
  const ahead = slider("Head start for the hoop", 0, 3, 0.05, 0, "m", reset);
  const size = slider("Size of the hoop", 0.5, 1.3, 0.05, 1, "×", reset);
  const slow = slider("Playback speed", 0.1, 1, 0.1, 0.5, "×");
  function reset() { t = 0; running = finished = false; }
  const start0 = i => i === 3 ? ahead.value : 0;
  const all = () => SHAPES.map(s => motion(s.k, angle.value, mu.value, G));
  const endTime = (m, i) => Math.sqrt(2 * (L - start0(i)) / m.a);
  button("Start the race", () => { reset(); running = true; play(true); });
  button("Back to the top", reset);
  addPlayButton();
  const top = i => [70, 62 + i * 52];
  handle(() => { const a = angle.value * Math.PI / 180, q = top(3); return [q[0] + L * P * Math.cos(a), q[1] + L * P * Math.sin(a)]; },
    (x, y) => { const q = top(3); angle.set(Math.round(Math.atan2(y - q[1], x - q[0]) * 180 / Math.PI)); reset(); }, 30);

  challenge("Give the hoop just enough head start to tie with the solid ball", () => finished && ahead.value > 0 && mu.value > 0 && Math.abs(endTime(all()[3], 3) / endTime(all()[0], 0) - 1) < 0.015);
  challenge("Make all four finish together, with no head start", () => finished && ahead.value === 0 && mu.value === 0);
  challenge("Race on a slope where the hoop slips but the solid ball still grips", () => finished && all()[3].slips && !all()[0].slips);

  start(dt => {
    const m = all(), a = angle.value * Math.PI / 180, ends = m.map(endTime);
    if (running) t += dt * slow.value;
    if (running && t >= Math.max(...ends)) { running = false; finished = true; }
    clear();
    label("Drag the end of the slope to tilt it", 16, 26, WHITE);
    const order = ends.map((e, i) => [e, i]).sort((p, q) => p[0] - q[0]);
    SHAPES.forEach((s, i) => {
      const [x0, y0] = top(i), cx = Math.cos(a), sy = Math.sin(a), now = Math.min(t, ends[i]);
      line(x0 - 30 * cx, y0 - 30 * sy, x0 + L * P * cx, y0 + L * P * sy, "#46506e", 3);
      line(x0 + L * P * cx, y0 + L * P * sy, x0 + L * P * cx + 26 * sy, y0 + L * P * sy - 26 * cx, GREEN, 3);
      const r = 20 * (i === 3 ? size.value : 1), d = (start0(i) + 0.5 * m[i].a * now * now) * P;
      const px = x0 + d * cx + r * sy, py = y0 + d * sy - r * cx, turn = 0.5 * m[i].spin * now * now * P / r + a;
      if (i === 3 || i === 1) {
        ctx.strokeStyle = s.colour; ctx.lineWidth = 5; ctx.beginPath(); ctx.arc(px, py, r - 2.5, 0, 2 * Math.PI); ctx.stroke();
        if (i === 1) { ctx.fillStyle = "rgba(255,200,87,0.45)"; ctx.fill(); }
      } else {
        const shine = ctx.createRadialGradient(px - r / 3, py - r / 3, 2, px, py, r);
        shine.addColorStop(0, WHITE); shine.addColorStop(0.35, s.colour); shine.addColorStop(1, i ? "#2b2350" : "#0b3550");
        dot(px, py, r, shine);
      }
      line(px - r * Math.cos(turn), py - r * Math.sin(turn), px + r * Math.cos(turn), py + r * Math.sin(turn), i === 3 ? s.colour : "#05060b", 2);
      if (m[i].slips && mu.value > 0 && running) label("slipping", px + 26, py - 12, RED, "left", 12);
    });
    const e = top(3); grip(e[0] + L * P * Math.cos(a), e[1] + L * P * Math.sin(a), GREEN);

    ctx.fillStyle = "rgba(10,13,22,0.92)"; ctx.fillRect(628, 40, 262, 356);
    label("Where the energy goes", 640, 62, WHITE, "left", 14);
    SHAPES.forEach((s, i) => {
      const y = 92 + i * 74, w = 236, moving = m[i].a, turning = s.k * m[i].spin * m[i].spin / m[i].a, total = G * Math.sin(a);
      label(s.name, 640, y, s.colour, "left", 14);
      const place = order.findIndex(o => o[1] === i) + 1, tie = order.filter(o => Math.abs(o[0] - ends[i]) < 0.002).length > 1;
      if (t >= ends[i]) label(ends[i].toFixed(2) + " s" + (tie ? "  tie" : "  " + ["1st", "2nd", "3rd", "4th"][place - 1]), 876, y, WHITE, "right", 13);
      ctx.fillStyle = BLUE; ctx.fillRect(640, y + 8, w * moving / total, 16);
      ctx.fillStyle = GOLD; ctx.fillRect(640 + w * moving / total, y + 8, w * turning / total, 16);
      const heat = Math.max(0, 1 - (moving + turning) / total);
      ctx.fillStyle = RED; ctx.fillRect(640 + w * (1 - heat), y + 8, w * heat, 16);
      label((100 * moving / total).toFixed(0) + "% moving, " + (100 * turning / total).toFixed(0) + "% spinning" + (heat > 0.005 ? ", " + (100 * heat).toFixed(0) + "% heat" : ""), 640, y + 40, GREY, "left", 12);
    });
    label("Mass and size make no difference,", 640, 520, GREY, "left", 13);
    label("only how the mass is spread out.", 640, 538, GREY, "left", 13);
    readout("Time", t.toFixed(2) + " s");
    readout("Ball acceleration", m[0].a.toFixed(2) + " m/s²");
    readout("Hoop acceleration", m[3].a.toFixed(2) + " m/s²");
    readout("Hoop slips above", (Math.atan(2 * mu.value) * 180 / Math.PI).toFixed(0) + "°");
    readout("Ball slips above", (Math.atan(3.5 * mu.value) * 180 / Math.PI).toFixed(0) + "°");
  });
}

if (typeof document !== "undefined") main();
