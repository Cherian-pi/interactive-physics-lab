const HC = 1239.842;

function photocurrent(photon, phi, volts, rate) {
  const most = photon - phi;
  if (most <= 0) return 0;
  return rate * (volts >= 0 ? 1 : Math.max(0, 1 + volts / most));
}

function main() {
  setSize(900, 560);
  const metals = { Caesium: 2.1, Sodium: 2.3, Calcium: 2.9, Zinc: 4.3, Copper: 4.7, "Mystery metal": 0 };
  let secret = 2 + 2.2 * Math.random(), photons = [], electrons = [], owed = 0;
  const metal = select("Metal plate", Object.keys(metals), v => { electrons = []; if (v === "Mystery metal") secret = 2 + 2.2 * Math.random(); });
  const nm = slider("Wavelength of light", 150, 750, 1, 450, "nm");
  const bright = slider("Brightness (photons per second)", 0, 100, 1, 40, "%");
  const volts = slider("Collector voltage", -6, 6, 0.05, 0, "V");
  const guess = slider("Your work function", 1.5, 5, 0.01, 3.5, "eV");
  const phi = () => metal.value === "Mystery metal" ? secret : metals[metal.value];
  const photon = () => HC / nm.value, spare = () => photon() - phi();
  const now = () => photocurrent(photon(), phi(), volts.value, bright.value);
  addPlayButton();
  button("Red light", () => nm.set(690));
  button("Blue light", () => nm.set(450));
  button("Ultraviolet", () => nm.set(200));
  button("Reset voltage", () => volts.set(0));

  const plateX = 90, wall = 520, G1 = { x: 610, y: 45, w: 265, h: 185 }, G2 = { x: 610, y: 310, w: 265, h: 185 };
  handle(() => [G1.x + (photon() - 1.6) / 6.8 * G1.w, G1.y + G1.h - Math.max(0, spare()) / 6 * G1.h], x => nm.set(Math.round(HC / (1.6 + Math.max(0.05, (x - G1.x) / G1.w) * 6.8))), 26);
  handle(() => [G2.x + (volts.value + 6) / 12 * G2.w, G2.y + G2.h - now() / 105 * G2.h], x => volts.set(Math.round((-6 + (x - G2.x) / G2.w * 12) * 20) / 20), 26);

  challenge("Eject electrons from zinc", () => metal.value === "Zinc" && now() > 0);
  challenge("Show that brightness is not enough: full brightness, but no electrons from sodium", () => metal.value === "Sodium" && bright.value === 100 && spare() < 0);
  challenge("Find the stopping voltage (within 0.1 V) for electrons with over 1 eV", () => spare() > 1 && bright.value > 0 && now() === 0 && volts.value > -spare() - 0.1);
  challenge("Measure the mystery metal's work function to within 0.1 eV", () => metal.value === "Mystery metal" && Math.abs(guess.value - secret) < 0.1 && electrons.length > 0 && !held);

  start(dt => {
    guess.show(metal.value === "Mystery metal");
    if (dt) {
      owed += dt * bright.value * 0.35;
      while (owed > 1) { owed--; photons.push({ y: 130 + 240 * Math.random(), s: 0 }); }
      photons.forEach(p => { p.s += dt * 1.4; });
      photons = photons.filter(p => {
        if (p.s < 1) return true;
        if (spare() > 0) electrons.push({ x: plateX + 14, y: p.y, k: spare() * Math.random(), dir: 1 });
        return false;
      });
      const span = wall - plateX - 14;
      electrons = electrons.filter(q => {
        const energy = q.k + volts.value * (q.x - plateX - 14) / span;
        const speed = Math.sqrt(Math.max(0, energy) + 0.004) * 170;
        if (energy <= 0 && q.dir > 0) q.dir = -1;
        q.x += q.dir * speed * dt;
        return q.x < wall && q.x > plateX + 8;
      }).slice(-500);
    }
    clear();
    const colour = nm.value < 380 ? "#b79cff" : nm.value > 750 ? "#a33a3a" : wavelengthColour(nm.value);
    ctx.fillStyle = "rgba(120,140,190,0.07)"; ctx.strokeStyle = "#38405c"; ctx.lineWidth = 2;
    ctx.beginPath(); ctx.roundRect(50, 80, 510, 335, 40); ctx.fill(); ctx.stroke();
    const beam = [plateX + 14, 130, plateX + 14, 370, 400, 40, 330, 20];
    ctx.globalAlpha = 0.05 + bright.value / 100 * 0.2; ctx.fillStyle = colour;
    ctx.beginPath(); ctx.moveTo(beam[0], beam[1]); ctx.lineTo(beam[2], beam[3]); ctx.lineTo(beam[4], beam[5]); ctx.lineTo(beam[6], beam[7]); ctx.fill(); ctx.globalAlpha = 1;
    photons.forEach(p => {
      const x0 = 365, y0 = 32, x = x0 + (plateX + 14 - x0) * p.s, y = y0 + (p.y - y0) * p.s, a = Math.atan2(p.y - y0, plateX + 14 - x0), w = [];
      for (let q = 0; q < 26; q += 2) { const o = 4 * Math.sin(q / Math.max(1.2, nm.value / 220)); w.push([x - q * Math.cos(a) - o * Math.sin(a), y - q * Math.sin(a) + o * Math.cos(a)]); }
      curve(w, colour, 2);
    });
    ctx.fillStyle = "#8d97a8"; ctx.fillRect(plateX, 120, 14, 260); ctx.fillStyle = "#6d758c"; ctx.fillRect(wall, 120, 12, 260);
    electrons.forEach(q => dot(q.x, q.y, 4, BLUE));
    label("lamp", 385, 30, colour, "left", 13); label(metal.value.toLowerCase(), plateX + 7, 400, WHITE, "center", 13); label("collector", wall + 6, 400, WHITE, "center", 13);
    line(plateX + 7, 415, plateX + 7, 470, GREY, 2); line(wall + 6, 415, wall + 6, 470, GREY, 2); line(plateX + 7, 470, wall + 6, 470, GREY, 2);
    ctx.fillStyle = "#05060b"; ctx.fillRect(180, 452, 100, 36); ctx.fillRect(345, 452, 110, 36);
    label((volts.value > 0 ? "+" : "") + volts.value.toFixed(2) + " V", 230, 476, GOLD, "center", 18); label("current " + now().toFixed(0) + "%", 400, 476, GREEN, "center", 16);
    label(spare() <= 0 ? "Each photon has too little energy, however many you send" : volts.value < -spare() ? "The voltage turns every electron back" : "Each photon that hits frees one electron", 305, 525, spare() <= 0 ? RED : GREY, "center");

    const a = plot(G1.x, G1.y, G1.w, G1.h, "Fastest electron energy", [1.6, 8.4], [0, 6], "eV photon", "eV");
    if (metal.value !== "Mystery metal") a.draw([[1.6, 0], [phi(), 0], [8.4, 8.4 - phi()]], GREY, 2);
    if (metal.value === "Mystery metal") a.draw([[guess.value, 0], [8.4, 8.4 - guess.value]], VIOLET, 1.5, [5, 5]);
    grip(a.X(photon()), a.Y(Math.max(0, spare())), colour);
    const b = plot(G2.x, G2.y, G2.w, G2.h, "Current against voltage", [-6, 6], [0, 105], "V", "%"), pts = [];
    for (let v = -6; v <= 6; v += 0.05) pts.push([v, photocurrent(photon(), phi(), v, bright.value)]);
    b.draw(pts, GREEN, 2.5); line(b.X(0), G2.y, b.X(0), G2.y + G2.h, "#262b3d", 1);
    grip(b.X(volts.value), b.Y(now()), GOLD);
    readout("Photon energy", photon().toFixed(2) + " eV");
    readout("Work function φ", metal.value === "Mystery metal" ? "yours to find" : phi().toFixed(1) + " eV");
    readout("Fastest electron", spare() > 0 ? spare().toFixed(2) + " eV" : "none escape");
    readout("Threshold wavelength", metal.value === "Mystery metal" ? "yours to find" : (HC / phi()).toFixed(0) + " nm");
    readout("Current", now().toFixed(0) + "% of maximum");
  });
}

if (typeof document !== "undefined") main();
