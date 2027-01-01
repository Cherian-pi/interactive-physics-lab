const MU = 4e-7 * Math.PI;

function ellipticKE(m) {
  let a = 1, b = Math.sqrt(1 - m), c = Math.sqrt(m), s = c * c / 2, p = 0.5;
  for (let i = 0; i < 12 && Math.abs(c) > 1e-12; i++) { const n = (a + b) / 2; c = (a - b) / 2; b = Math.sqrt(a * b); a = n; p *= 2; s += p * c * c; }
  const K = Math.PI / (2 * a);
  return [K, K * (1 - s)];
}

function loopFlux(I, R, r, z) {
  r = Math.abs(r);
  if (r < 1e-7) return 0;
  const m = Math.min(1 - 1e-9, 4 * R * r / ((R + r) ** 2 + z * z)), [K, E] = ellipticKE(m), k = Math.sqrt(m);
  return MU * I / (Math.PI * k) * Math.sqrt(R * r) * ((1 - m / 2) * K - E);
}

function loopField(I, R, r, z) {
  const side = Math.sign(r) || 1, q = Math.abs(r), up = (R + q) ** 2 + z * z, low = (R - q) ** 2 + z * z + 1e-12;
  const [K, E] = ellipticKE(Math.min(1 - 1e-9, 4 * R * q / up)), c = MU * I / (2 * Math.PI * Math.sqrt(up));
  const Bz = c * (K + (R * R - q * q - z * z) / low * E);
  return [Bz, q < 1e-7 ? 0 : side * c * z / q * (-K + (R * R + q * q + z * z) / low * E)];
}

function wireField(wires, x, y) {
  let bx = 0, by = 0;
  wires.forEach(w => { const dx = x - w.x, dy = y - w.y, r2 = Math.max(1e-7, dx * dx + dy * dy), k = MU * w.I / (2 * Math.PI * r2); bx -= k * dy; by += k * dx; });
  return [bx, by];
}

function main() {
  setSize(900, 560);
  const S = 2000, CX = 450, CY = 290, m = (x, y) => [(x - CX) / S, (CY - y) / S];
  let wires = [], stale = true, lines = null, shade = null, probe = [600, 200], cancelled = false;
  const what = select("What carries the current", ["Straight wires", "A coil"], () => { show(); stale = true; });
  const amps = slider("Current", 0, 20, 0.1, 10, "A", () => { stale = true; });
  const turns = slider("Turns in the coil", 1, 40, 1, 12, "", () => { stale = true; });
  const long = slider("Length of the coil", 2, 30, 0.5, 14, "cm", () => { stale = true; });
  const wide = slider("Radius of the coil", 1, 8, 0.25, 4, "cm", () => { stale = true; });
  const compasses = checkbox("Show compasses", true), push = checkbox("Show the force on each wire", true);
  const coil = () => what.value === "A coil";
  const add = (x, y, s) => { if (wires.length < 8) wires.push({ px: x, py: y, s }); stale = true; };
  const load = list => { what.set("Straight wires"); wires = []; list.forEach(w => add(...w)); show(); };
  const buttons = [button("Add wire ⊙ towards you", () => add(300 + 300 * Math.random(), 180 + 200 * Math.random(), 1)), button("Add wire ⊗ away from you", () => add(300 + 300 * Math.random(), 180 + 200 * Math.random(), -1)), button("Remove one", () => { wires.pop(); stale = true; })];
  button("Same direction", () => load([[360, 290, 1], [540, 290, 1]]));
  button("Opposite directions", () => load([[360, 290, 1], [540, 290, -1]]));
  button("Four poles", () => load([[340, 180, 1], [560, 180, -1], [340, 400, -1], [560, 400, 1]]));
  function show() { const c = coil(); turns.show(c); long.show(c); wide.show(c); buttons.forEach(b => { b.style.display = c ? "none" : ""; }); stale = true; }
  load([[450, 290, 1]]);
  handle(() => probe, (x, y) => { probe = [x, y]; }, 24);
  for (let i = 0; i < 8; i++) handle(() => !coil() && wires[i] ? [wires[i].px, wires[i].py] : null, (x, y) => { wires[i].px = x; wires[i].py = y; stale = true; }, 24);
  let set = [], loops = [];
  function prepare() {
    set = wires.map(w => { const [x, y] = m(w.px, w.py); return { x, y, I: w.s * amps.value }; });
    loops = [...Array(turns.value)].map((_, i) => turns.value === 1 ? 0 : (i / (turns.value - 1) - 0.5) * long.value / 100);
  }
  const field = (x, y) => {
    if (!coil()) return wireField(set, x, y);
    let a = 0, b = 0; loops.forEach(z => { const f = loopField(amps.value, wide.value / 100, y, x - z); a += f[0]; b += f[1]; }); return [a, b];
  };
  const flux = (x, y) => {
    if (coil()) { let s = 0; loops.forEach(z => { s += loopFlux(amps.value, wide.value / 100, y, x - z); }); return s; }
    let s = 0; set.forEach(w => { s -= MU * w.I / (4 * Math.PI) * Math.log(Math.max(1e-7, (x - w.x) ** 2 + (y - w.y) ** 2)); }); return s;
  };
  function build() {
    prepare(); lines = new Path2D(); shade = [];
    const d = 9, nx = 101, ny = 64, A = [];
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) A.push(flux(...m(i * d, j * d)));
    if (!amps.value || (!coil() && !wires.length)) { stale = false; return; }
    const top = Math.max(...A), low = Math.min(...A), step = coil() ? top / 13 : MU * amps.value / (2 * Math.PI) * 0.34;
    for (let j = 0; j < ny - 1; j++) for (let i = 0; i < nx - 1; i++) {
      const c = [A[j * nx + i], A[j * nx + i + 1], A[(j + 1) * nx + i + 1], A[(j + 1) * nx + i]], lo = Math.min(...c), hi = Math.max(...c), x = i * d, y = j * d;
      if ((hi - lo) / step > 9) continue;
      for (let n = Math.ceil(lo / step - 0.5); (n + 0.5) * step < hi; n++) {
        const L = (n + 0.5) * step, p = [];
        [[0, 1, 0, 0, 1, 0], [1, 2, 1, 0, 0, 1], [3, 2, 0, 1, 1, 0], [0, 3, 0, 0, 0, 1]].forEach(e => { const u = c[e[0]], v = c[e[1]]; if ((u < L) !== (v < L)) { const t = (L - u) / (v - u); p.push([x + d * (e[2] + t * e[4]), y + d * (e[3] + t * e[5])]); } });
        for (let q = 0; q + 1 < p.length; q += 2) { lines.moveTo(...p[q]); lines.lineTo(...p[q + 1]); }
      }
    }
    for (let y = 25; y < 560; y += 50) for (let x = 25; x < 900; x += 50) shade.push([x, y, ...field(...m(x, y))]);
    stale = false;
  }
  const here = () => { const b = field(...m(...probe)); return Math.hypot(...b); };
  const middle = () => Math.hypot(...field(0, 0));
  const single = () => MU * amps.value / (2 * Math.PI);
  const pushOn = i => { const o = set.filter((_, k) => k !== i), b = wireField(o, set[i].x, set[i].y); return [-set[i].I * b[1], set[i].I * b[0]]; };
  challenge("Put the compass where the fields of two or more wires cancel", () => { if (coil() || amps.value < 1 || set.length < 2) return false; const [x, y] = m(...probe), near = Math.min(...set.map(w => Math.hypot(x - w.x, y - w.y))); return near < 0.12 && here() < 0.06 * single() / near; });
  challenge("Make two wires push each other apart", () => { if (coil() || set.length !== 2 || amps.value < 1) return false; const f = pushOn(0); return f[0] * (set[0].x - set[1].x) + f[1] * (set[0].y - set[1].y) > 0; });
  challenge("Make 2 mT in the middle of a coil (±2%)", () => coil() && Math.abs(middle() / 2e-3 - 1) < 0.02);
  challenge("On the axis of a long coil (20 cm or more), find where the field is half as strong as in the middle", () => coil() && long.value >= 20 && amps.value > 1 && Math.abs(probe[1] - CY) < 14 && Math.abs(here() / middle() - 0.5) < 0.04);

  start(() => {
    if (stale) build();
    clear();
    ctx.strokeStyle = "rgba(76,201,240,0.42)"; ctx.lineWidth = 1.3; ctx.stroke(lines);
    if (compasses.value && amps.value) shade.forEach(q => {
      const b = Math.hypot(q[2], q[3]); if (b < 1e-9) return;
      const ux = 11 * q[2] / b, uy = -11 * q[3] / b, x = q[0], y = q[1];
      ctx.globalAlpha = Math.min(1, 0.3 + 0.25 * Math.max(0, Math.log10(b / 1e-6))); line(x, y, x + ux, y + uy, RED, 3); line(x, y, x - ux, y - uy, "#dfe5f5", 3); ctx.globalAlpha = 1;
    });
    const mark = (x, y, out, r) => { dot(x, y, r, "#1a2030"); ctx.strokeStyle = GOLD; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.stroke(); if (out) dot(x, y, r / 3.2, GOLD); else { const k = r * 0.6; line(x - k, y - k, x + k, y + k, GOLD, 2.5); line(x - k, y + k, x + k, y - k, GOLD, 2.5); } };
    if (coil()) {
      const R = wide.value / 100 * S, size = Math.min(8, Math.max(3.5, long.value / 100 * S / turns.value * 0.42));
      loops.forEach(z => { const x = CX + z * S; ctx.strokeStyle = "rgba(255,200,87,0.35)"; ctx.lineWidth = 2; ctx.beginPath(); ctx.ellipse(x, CY, 6, R, 0, 0, 2 * Math.PI); ctx.stroke(); mark(x, CY - R, true, size); mark(x, CY + R, false, size); });
      line(CX - 440, CY, CX + 440, CY, "rgba(255,255,255,0.25)", 1, [6, 6]);
    } else wires.forEach((w, i) => {
      if (push.value && set.length > 1 && amps.value) { const f = pushOn(i), F = Math.hypot(...f), k = Math.min(75, 22 + 28 * Math.log10(1 + F / 2e-5)) / F; if (F > 1e-9) arrowLine(w.px, w.py, w.px + f[0] * k, w.py - f[1] * k, VIOLET, 4); }
      mark(w.px, w.py, w.s > 0, 14);
    });
    const b = field(...m(...probe)), B = Math.hypot(...b);
    dot(probe[0], probe[1], 21, "rgba(5,6,11,0.85)"); ctx.strokeStyle = GREEN; ctx.lineWidth = 2.5; ctx.beginPath(); ctx.arc(probe[0], probe[1], 21, 0, 2 * Math.PI); ctx.stroke();
    if (B > 1e-10) { const ux = 16 * b[0] / B, uy = -16 * b[1] / B; line(probe[0], probe[1], probe[0] + ux, probe[1] + uy, RED, 4); line(probe[0], probe[1], probe[0] - ux, probe[1] - uy, WHITE, 4); }
    ctx.fillStyle = "rgba(5,6,11,0.85)"; ctx.fillRect(8, 8, 480, 28); ctx.fillRect(8, 526, 400, 26);
    label(coil() ? "A coil cut in half. Drag the green compass." : "Wires seen end-on. Drag them, and the green compass.", 16, 27, WHITE);
    line(20, 540, 20 + 0.05 * S, 540, WHITE, 3); label("5 cm", 130, 544, WHITE, "left", 13); label("⊙ current towards you   ⊗ away", 180, 544, GREY, "left", 13);
    const say = v => v >= 1e-3 ? (v * 1e3).toFixed(2) + " mT" : (v * 1e6).toFixed(1) + " µT";
    readout("Field at the compass", say(B));
    readout("Compared with Earth's field", (B / 5e-5).toPrecision(2) + "×");
    readout("Middle of the coil", coil() ? say(middle()) : "—");
    readout("Force between the wires", !coil() && set.length === 2 ? (Math.hypot(...pushOn(0)) * 1e6).toFixed(0) + " µN per metre" : "—");
  });
}

if (typeof document !== "undefined") main();
