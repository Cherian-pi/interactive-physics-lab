const COULOMB = 1.43996;

function closest(z, energy) { return 2 * z * COULOMB / energy; }
function deflection(b, z, energy) { return 2 * Math.atan2(closest(z, energy) / 2, Math.abs(b)); }

function alphaStep(p, h, z, on) {
  const pull = () => { const r2 = p.x * p.x + p.y * p.y, k = on ? 2 * z * COULOMB / (r2 * Math.sqrt(r2)) : 0; return [k * p.x, k * p.y]; };
  let a = pull();
  p.vx += h * a[0] / 2; p.vy += h * a[1] / 2;
  p.x += h * p.vx; p.y += h * p.vy;
  a = pull();
  p.vx += h * a[0] / 2; p.vy += h * a[1] / 2;
}

function approach(b, z, energy, on, from) {
  const p = { x: -20000, y: b, vx: Math.sqrt(2 * energy), vy: 0 };
  while (p.x < from) alphaStep(p, Math.min(Math.hypot(p.x, p.y) / 300, from - p.x + 0.5) / p.vx, z, on);
  return p;
}

function main() {
  setSize(900, 560);
  const targets = { "Gold (Z = 79)": [79, 197], "Silver (Z = 47)": [47, 108], "Copper (Z = 29)": [29, 64], "Aluminium (Z = 13)": [13, 27] };
  const S = 1.45, CX = 330, CY = 215, BMAX = 120, bins = new Array(18).fill(0);
  let alphas = [], old = [], owed = 0, count = 0, last = null, straight = 0, struck = false;
  const model = select("Model of the atom", ["Nuclear atom (Rutherford)", "Plum pudding (Thomson)"], reset);
  const foil = select("Metal foil", Object.keys(targets), reset);
  const energy = slider("Alpha energy", 2, 12, 0.1, 5, "MeV", reset);
  const aim = slider("Aim, distance off centre", -120, 120, 1, 15, "fm");
  const beam = checkbox("Fire a steady beam", true);
  const z = () => targets[foil.value][0], nucleus = () => 1.2 * Math.cbrt(targets[foil.value][1]), real = () => model.value.startsWith("Nuclear");
  function reset() { alphas = []; old = []; bins.fill(0); count = 0; straight = 0; last = null; }
  function fire(b, mine) { alphas.push({ ...approach(b, z(), energy.value, real(), -CX / S - 5), b, mine, path: [] }); }
  addPlayButton();
  button("Fire one", () => { beam.set(false); fire(aim.value, true); play(true); });
  button("Clear", reset);
  handle(() => [22, CY - S * aim.value], (x, y) => aim.set((CY - y) / S), 26);

  challenge("Aim one alpha so it comes almost straight back (over 150°)", () => last && last.mine && last.angle > 150);
  challenge("Send 150 alphas at the plum pudding atom. Does any bounce back?", () => !real() && straight >= 150);
  challenge("Get an alpha close enough to touch a nucleus", () => struck);

  start(dt => {
    if (dt) {
      if (beam.value) { owed += dt * 14; while (owed > 1) { owed--; fire(BMAX * Math.sqrt(Math.random()) * (Math.random() < 0.5 ? -1 : 1), false); } }
      const pace = 200 / Math.sqrt(2 * energy.value);
      alphas = alphas.filter(p => {
        for (let k = 0; k < 40; k++) {
          alphaStep(p, dt * pace / 40, z(), real());
          if (real() && Math.hypot(p.x, p.y) < nucleus() + 1.7) { struck = true; last = { mine: p.mine, angle: null }; return false; }
        }
        p.path.push([CX + S * p.x, CY - S * p.y]);
        if (Math.abs(p.x) < 260 && Math.abs(p.y) < 175) return true;
        const angle = real() ? deflection(p.b, z(), energy.value) * 180 / Math.PI : 0;
        if (!p.mine) { bins[Math.min(17, Math.floor(angle / 10))]++; count++; if (!real()) straight++; }
        last = { mine: p.mine, angle, b: p.b };
        old.push({ path: p.path, mine: p.mine, angle }); if (old.length > 26) old.shift();
        return false;
      });
    }
    clear();
    ctx.save(); ctx.beginPath(); ctx.rect(0, 0, 640, 425); ctx.clip();
    if (real()) { dot(CX, CY, S * nucleus() * 2.2, "rgba(255,200,87,0.15)"); dot(CX, CY, S * nucleus(), GOLD); }
    else {
      ctx.fillStyle = "rgba(255,150,120,0.10)"; ctx.fillRect(0, 0, 640, 425);
      dot(500, 330, 3, BLUE); label("electron", 508, 334, BLUE, "left", 12);
    }
    old.forEach((q, n) => { ctx.globalAlpha = 0.15 + 0.4 * n / old.length; curve(q.path, q.angle > 90 ? RED : q.mine ? GREEN : BLUE, q.mine ? 2.5 : 1.3); });
    ctx.globalAlpha = 1;
    alphas.forEach(p => { if (p.path.length > 1) curve(p.path, p.mine ? GREEN : "rgba(76,201,240,0.7)", 1.6); dot(CX + S * p.x, CY - S * p.y, 4.5, p.mine ? GREEN : WHITE); });
    line(0, CY, 640, CY, "#1b2436", 1, [4, 6]);
    ctx.restore();
    line(22, CY - S * BMAX, 22, CY + S * BMAX, "#38405c", 3); grip(22, CY - S * aim.value, GREEN);
    ctx.fillStyle = "rgba(5,6,11,0.8)"; ctx.fillRect(40, 8, 330, 23); ctx.fillRect(40, 400, 420, 22);
    label("Drag the green gun to aim, then press Fire one", 45, 24, WHITE);
    label(real() ? "Magnified: the whole atom would be about 100 m wide on this screen" : "The positive charge fills the whole atom, so its push is tiny here", 45, 415, GREY, "left", 13);
    line(560, 390, 560 + 50 * S, 390, GREY, 2); label("50 fm", 560, 383, GREY, "left", 12);

    const most = Math.max(5, ...bins) * 1.15, g = plot(60, 455, 560, 75, "How far the beam is deflected", [0, 180], [0, most], "degrees", "alphas");
    ctx.fillStyle = "rgba(76,201,240,0.6)";
    bins.forEach((n, k) => ctx.fillRect(g.X(10 * k) + 1, g.Y(n), 560 / 18 - 2, 530 - g.Y(n)));
    if (real() && count) {
      const pts = [], d = closest(z(), energy.value) / 2, b = a => a <= 0 ? BMAX : Math.min(BMAX, d / Math.tan(a * Math.PI / 360));
      for (let a = 0; a < 180; a += 1) { const lo = b(a), hi = b(a + 1); pts.push([a + 0.5, count * (lo * lo - hi * hi) / BMAX ** 2 * 10]); }
      g.draw(pts, GOLD, 2);
    }
    const back = bins.slice(9).reduce((s, n) => s + n, 0), x = 670;
    label("What this shows", x, 40, WHITE);
    (real() ? ["Most alphas are bent only slightly.", "A few that pass very close to the", "centre come right back. Only a tiny,", "heavy, charged nucleus can do that.", "", "Gold curve: Rutherford's formula."]
      : ["With charge spread over the whole", "atom, nothing is strong enough to", "turn an alpha around. They all go", "almost straight through, which is not", "what Geiger and Marsden saw."]).forEach((s, k) => label(s, x, 68 + 21 * k, GREY, "left", 13));
    label("The beam shown is only the part that", x, 235, GREY, "left", 12); label("passes within 120 fm of a nucleus.", x, 252, GREY, "left", 12); label("In a real foil, most miss by far more.", x, 269, GREY, "left", 12);
    if (last) label(last.angle === null ? "That one reached the nucleus!" : "Last alpha: " + last.angle.toFixed(0) + "°", x, 320, last.angle > 90 || last.angle === null ? RED : GREEN, "left", 18);
    readout("Closest head-on approach", real() ? closest(z(), energy.value).toFixed(1) + " fm" : "goes through");
    readout("Nucleus radius", real() ? nucleus().toFixed(1) + " fm" : "no nucleus");
    readout("Angle for your aim", real() ? (deflection(aim.value, z(), energy.value) * 180 / Math.PI).toFixed(0) + "°" : "0°");
    readout("Alphas counted", String(count));
    readout("Bounced back (over 90°)", count ? (100 * back / count).toFixed(1) + "%" : "none yet");
  });
}

if (typeof document !== "undefined") main();
