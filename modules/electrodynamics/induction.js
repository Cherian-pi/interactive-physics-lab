const MU0 = 4e-7 * Math.PI;

function coilFlux(z, moment, R, turns) {
  return turns * MU0 * moment * R * R / (2 * (R * R + z * z) ** 1.5);
}

function fluxSlope(z, moment, R, turns) {
  return -3 * z / (R * R + z * z) * coilFlux(z, moment, R, turns);
}

function main() {
  setSize(900, 560);
  const S = 2200, CX = 450, CY = 175, LOAD = 10;
  let z = -0.13, target = -0.13, v = 0, t = 0, trace = [], pole = 1, still = 0, best = 0;
  const turns = slider("Turns on the coil", 50, 1000, 10, 400, "");
  const strength = slider("Magnet strength", 1, 10, 0.5, 5, "A m²");
  const radius = slider("Coil radius", 2, 4.5, 0.1, 3, "cm");
  const motor = checkbox("Let a motor move the magnet", false, on => { if (!on) target = z; best = 0; });
  const freq = slider("Motor frequency", 0.2, 5, 0.1, 1, "Hz", () => { best = 0; });
  const lines = checkbox("Show the magnet's field lines", true);
  addPlayButton();
  button("Flip the magnet", () => { pole = -pole; });
  button("Push it through", () => { motor.set(false); target = z < 0 ? 0.13 : -0.13; });
  button("Reset", () => { motor.set(false); z = target = -0.13; v = 0; trace = []; best = 0; });

  const R = () => radius.value / 100, m = () => pole * strength.value;
  handle(() => [CX + S * z, CY], x => { motor.set(false); target = Math.max(-0.18, Math.min(0.18, (x - CX) / S)); }, 60);
  const flux = () => coilFlux(z, m(), R(), turns.value), emf = () => -fluxSlope(z, m(), R(), turns.value) * v;
  challenge("Light the bulb: reach 1 V", () => Math.abs(emf()) > 1);
  challenge("Rest the magnet inside the coil: large flux, but no voltage for 2 s", () => still > 2);
  challenge("Build a generator: use the motor to reach a peak of 3 V", () => motor.value && best > 3);

  start(dt => {
    const n = 20, h = dt / n;
    for (let k = 0; k < n && dt; k++) {
      const old = z;
      if (motor.value) z = 0.09 * Math.sin(2 * Math.PI * freq.value * t);
      else z += (target - z) * (1 - Math.exp(-h / 0.06));
      const raw = (z - old) / h;
      v = motor.value && Math.abs(raw) > 6 ? 0 : raw;
      t += h;
    }
    if (!dt) v = 0;
    const V = emf();
    if (dt) { trace.push([t, flux() * 1000, V]); if (motor.value) best = Math.max(best, Math.abs(V)); }
    while (trace.length && trace[0][0] < t - 6) trace.shift();
    still = dt && Math.abs(z) < 0.008 && Math.abs(V) < 0.01 && !motor.value ? still + dt : still * (dt ? 0 : 1);

    clear();
    const mx = CX + S * z, r = R() * S;
    if (lines.value) {
      ctx.save(); ctx.beginPath(); ctx.rect(0, 0, 900, 340); ctx.clip();
      for (const size of [60, 105, 170, 270, 430]) for (const s of [1, -1]) {
        const pts = [];
        for (let a = 0.12; a <= Math.PI - 0.1; a += 0.04) { const q = size * Math.sin(a) ** 2; pts.push([mx + q * Math.cos(a), CY + s * q * Math.sin(a)]); }
        curve(pts, "rgba(183,156,255,0.3)", 1.2);
      }
      ctx.restore();
    }
    const current = V / LOAD, glow = Math.min(1, V * V / 4);
    ctx.lineWidth = 4; ctx.strokeStyle = "#c98a3a";
    for (let k = -4; k <= 4; k++) { ctx.beginPath(); ctx.ellipse(CX + k * 7, CY, 9, r, 0, Math.PI / 2, 3 * Math.PI / 2); ctx.stroke(); }
    ctx.fillStyle = pole > 0 ? BLUE : RED; ctx.fillRect(mx - 60, CY - 17, 60, 34);
    ctx.fillStyle = pole > 0 ? RED : BLUE; ctx.fillRect(mx, CY - 17, 60, 34);
    label(pole > 0 ? "S" : "N", mx - 32, CY + 7, "#0a0c14", "center", 20); label(pole > 0 ? "N" : "S", mx + 32, CY + 7, "#0a0c14", "center", 20);
    grip(mx, CY, GOLD);
    ctx.lineWidth = 4; ctx.strokeStyle = "#f0b060";
    for (let k = -4; k <= 4; k++) { ctx.beginPath(); ctx.ellipse(CX + k * 7, CY, 9, r, 0, -Math.PI / 2, Math.PI / 2); ctx.stroke(); }
    if (Math.abs(current) > 0.004) arrowLine(CX + 9 + 28, CY + Math.sign(current) * 24, CX + 9 + 28, CY - Math.sign(current) * 24, GREEN, 4);

    line(CX - 28, CY + r, CX - 28, 325, "#c98a3a", 2.5); line(CX + 28, CY + r, CX + 28, 325, "#c98a3a", 2.5);
    line(CX - 28, 325, CX - 150, 325, "#c98a3a", 2.5); line(CX + 28, 325, CX + 150, 325, "#c98a3a", 2.5);
    const halo = ctx.createRadialGradient(CX - 170, 318, 5, CX - 170, 318, 80);
    halo.addColorStop(0, "rgba(255,220,120," + 0.9 * glow + ")"); halo.addColorStop(1, "rgba(255,220,120,0)");
    ctx.fillStyle = halo; ctx.fillRect(CX - 250, 238, 160, 105);
    dot(CX - 170, 318, 19, "rgb(" + (60 + 195 * glow) + "," + (60 + 165 * glow) + "," + (70 + 60 * glow) + ")");
    ctx.fillStyle = "#121624"; ctx.beginPath(); ctx.arc(CX + 190, 335, 44, Math.PI, 0); ctx.fill(); ctx.strokeStyle = GREY; ctx.lineWidth = 2; ctx.stroke();
    const swing = Math.max(-1.2, Math.min(1.2, V / 2));
    line(CX + 190, 333, CX + 190 + 38 * Math.sin(swing), 333 - 38 * Math.cos(swing), RED, 3);
    label("Drag the magnet through the coil", 20, 28, GREY);
    if (Math.abs(V) > 0.05) label("The coil pushes back: it " + (z * v < 0 ? "repels the magnet coming in" : "pulls on the magnet leaving"), 880, 28, GREEN, "right", 13);

    const range = [Math.max(0, t - 6), Math.max(6, t)];
    const top1 = Math.max(5, ...trace.map(p => Math.abs(p[1]))) * 1.1, top2 = Math.max(0.5, ...trace.map(p => Math.abs(p[2]))) * 1.1;
    plot(40, 390, 390, 135, "Flux through the coil", range, [-top1, top1], "s", "mWb").draw(trace.map(p => [p[0], p[1]]), VIOLET);
    plot(480, 390, 390, 135, "Voltage", range, [-top2, top2], "s", "V").draw(trace.map(p => [p[0], p[2]]), GOLD);
    readout("Flux linkage", (flux() * 1000).toFixed(1) + " mWb");
    readout("Voltage", V.toFixed(2) + " V");
    readout("Current in 10 Ω", (current * 1000).toFixed(0) + " mA");
    readout("Magnet speed", (Math.abs(v) * 100).toFixed(0) + " cm/s");
    if (motor.value) readout("Peak voltage", best.toFixed(2) + " V");
  });
}

if (typeof document !== "undefined") main();
