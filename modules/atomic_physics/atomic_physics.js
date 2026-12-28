const RYDBERG = 13.5983, HC = 1239.842;

function photonBetween(high, low, z) {
  const energy = RYDBERG * z * z * (1 / low ** 2 - 1 / high ** 2);
  return { energy, nm: HC / energy };
}

function main() {
  setSize(900, 560);
  const series = ["", "Lyman", "Balmer", "Paschen", "Brackett", "Pfund", "Humphreys"], TOP = 7;
  let n = 3, held_n = null, photons = [], seen = [], spin = 0, last = null, wait = 0;
  const kind = select("Atom or ion", ["Hydrogen (Z = 1)", "Helium ion He⁺ (Z = 2)", "Lithium ion Li²⁺ (Z = 3)"], () => { seen = []; last = null; });
  const lamp = slider("Lamp wavelength", 20, 2000, 0.1, 486.1, "nm");
  const auto = checkbox("Let the atom decay by itself", false);
  const z = () => kind.value.startsWith("Hydrogen") ? 1 : kind.value.startsWith("Helium") ? 2 : 3;
  const Y = level => 485 - 400 * (1 - 1 / level ** 2) ** 1.6;

  function jump(to) {
    if (to === n) return;
    const high = Math.max(n, to), low = Math.min(n, to), p = photonBetween(high, low, z());
    last = { high, low, emitted: to < n, ...p };
    photons.push({ d: 0, nm: p.nm, out: to < n });
    if (to < n) seen.push({ nm: p.nm, high, low });
    n = to;
  }
  button("Drop one level", () => jump(Math.max(1, n - 1)));
  button("Drop to ground", () => jump(1));
  button("💡 Flash the lamp", () => {
    for (let up = n + 1; up <= TOP; up++) if (Math.abs(photonBetween(up, n, z()).nm / lamp.value - 1) < 0.005) { jump(up); return; }
    photons.push({ d: 0, nm: lamp.value, out: false, miss: true });
    last = { miss: true };
  });
  button("Tune lamp to next level", () => { if (n < TOP) lamp.set(photonBetween(n + 1, n, z()).nm); });
  button("Clear spectrum", () => { seen = []; });

  let dragY = null;
  handle(() => [370, dragY === null ? Y(n) : dragY], (x, y) => {
    dragY = y; held_n = 1;
    for (let k = 1; k <= TOP; k++) if (Math.abs(Y(k) - y) < Math.abs(Y(held_n) - y)) held_n = k;
  }, 26, () => { if (held_n) jump(held_n); held_n = null; dragY = null; });

  const made = (a, b) => z() === 1 && seen.some(s => s.high === a && s.low === b);
  challenge("Emit hydrogen's red line at 656 nm", () => made(3, 2));
  challenge("Collect all four visible hydrogen lines", () => made(3, 2) && made(4, 2) && made(5, 2) && made(6, 2));
  challenge("Use the lamp to lift the electron out of the ground state", () => last && last.emitted === false && last.low === 1 && photons.some(p => !p.out && !p.miss) && Math.abs(last.nm / lamp.value - 1) < 0.005);

  start(dt => {
    spin += dt;
    if (auto.value && n > 1 && dragY === null) { wait += dt; if (wait > 1.2) { wait = 0; jump(1 + Math.floor(Math.random() * (n - 1))); } }
    clear();
    label("Drag the electron to another level", 30, 28, WHITE);
    for (let k = 1; k <= TOP; k++) {
      const active = k === (held_n || n);
      line(60, Y(k), 400, Y(k), active ? GOLD : "#56607e", active ? 3 : 1.5);
      if (k <= 5 || k === TOP) label("n = " + k, 52, Y(k) + 4, active ? GOLD : GREY, "right", 12);
      if (k <= 5) label((-RYDBERG * z() ** 2 / k ** 2).toFixed(2) + " eV", 408, Y(k) + 4, GREY, "left", 12);
    }
    if (last && !last.miss) {
      const c = wavelengthColour(last.nm);
      arrowLine(230, Y(last.emitted ? last.high : last.low), 230, Y(last.emitted ? last.low : last.high), c, 3);
      label(last.nm.toFixed(1) + " nm", 242, (Y(last.high) + Y(last.low)) / 2 + 4, c);
    }
    grip(370, dragY === null ? Y(n) : dragY, BLUE);

    const cx = 690, cy = 215;
    for (let k = 1; k <= TOP; k++) { ctx.strokeStyle = k === n ? GOLD : "#2a3148"; ctx.lineWidth = k === n ? 2 : 1; ctx.beginPath(); ctx.arc(cx, cy, 14 + 160 * (k / TOP) ** 1.4, 0, 2 * Math.PI); ctx.stroke(); }
    dot(cx, cy, 9, RED); label("+" + z(), cx, cy + 4, WHITE, "center", 11);
    const orbit = 14 + 160 * (n / TOP) ** 1.4, a = spin * 9 / n ** 1.5;
    const ex = cx + orbit * Math.cos(a), ey = cy + orbit * Math.sin(a);
    dot(ex, ey, 8, BLUE);
    photons = photons.filter(p => (p.d += 260 * Math.max(dt, 0.001)) < 330);
    photons.forEach(p => {
      const far = p.out ? p.d : 330 - p.d, wave = [], size = Math.max(7, Math.min(26, p.nm / 28));
      if (p.miss || far > 5) for (let q = 0; q < 70; q += 2) wave.push([p.miss ? 480 + p.d * 1.4 + q : cx - 20 + (p.out ? 1 : -1) * (far * 0.6 + q * 0.6), cy + (p.out ? -1 : 1) * far * 0.35 + 9 * Math.sin(2 * Math.PI * q / size)]);
      if (wave.length) curve(wave, wavelengthColour(p.nm), 3);
    });
    label("Bohr picture (not to scale)", cx, 30, GREY, "center", 13);

    const L = 500, W0 = 370, log = nm => L + W0 * Math.log(nm / 10) / Math.log(300);
    label("Light collected so far", L, 435, WHITE, "left", 13);
    ctx.fillStyle = "#0b0e18"; ctx.fillRect(L, 445, W0, 60);
    for (let nm = 380; nm <= 750; nm += 4) { ctx.globalAlpha = 0.16; ctx.fillStyle = wavelengthColour(nm); ctx.fillRect(log(nm), 445, 3, 60); }
    ctx.globalAlpha = 1;
    seen.forEach(s => line(log(s.nm), 445, log(s.nm), 505, wavelengthColour(s.nm), 2.5));
    line(log(lamp.value), 438, log(lamp.value), 512, WHITE, 1, [3, 3]);
    label("ultraviolet", log(60), 525, VIOLET, "center", 12); label("visible", log(530), 525, GREEN, "center", 12); label("infrared", log(1500), 525, RED, "center", 12);
    label("dashed: lamp", L + W0, 435, GREY, "right", 12);

    const shown = last && !last.miss;
    readout("Level n", String(n));
    readout("Energy", (-RYDBERG * z() ** 2 / n ** 2).toFixed(2) + " eV");
    readout("Last photon", last && last.miss ? "passed straight through" : shown ? last.energy.toFixed(2) + " eV " + (last.emitted ? "emitted" : "absorbed") : "none yet");
    readout("Wavelength", shown ? last.nm.toFixed(1) + " nm" : "none yet");
    readout("Series", shown ? series[last.low] : "none yet");
  });
}

if (typeof document !== "undefined") main();
