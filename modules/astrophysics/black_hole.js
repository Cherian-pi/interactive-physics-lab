const EDGE = 3 * Math.sqrt(3);

function lightPath(b, far, step) {
  const h = step || 0.01, out = [];
  let u = 1 / far, p = Math.asin(Math.min(1, b / far)), v = Math.sqrt(Math.max(0, 1 / (b * b) - u * u + 2 * u ** 3));
  const f = u => 3 * u * u - u;
  while (p < 30) {
    out.push([p, u]);
    if (u > 0.5) return { out, caught: true };
    const a1 = f(u), u2 = u + h / 2 * v, v2 = v + h / 2 * a1, a2 = f(u2), u3 = u + h / 2 * v2, v3 = v + h / 2 * a2, a3 = f(u3), u4 = u + h * v3, v4 = v + h * a3, a4 = f(u4);
    const un = u + h / 6 * (v + 2 * v2 + 2 * v3 + v4); v += h / 6 * (a1 + 2 * a2 + 2 * a3 + a4); p += h;
    if (un <= 1 / far && v < 0) { const s = (u - 1 / far) / (u - un); out.push([p - h + s * h, 1 / far]); return { out, caught: false, closest: 1 / Math.max(...out.map(q => q[1])) }; }
    u = un;
  }
  return { out, caught: true };
}

function deflection(b) {
  if (b <= EDGE) return Infinity;
  let lo = 0, hi = 1 / 3; const g = u => 1 / (b * b) - u * u + 2 * u ** 3;
  for (let i = 0; i < 80; i++) { const m = (lo + hi) / 2; if (g(m) > 0) lo = m; else hi = m; }
  const um = lo, n = 4000; let s = 0;
  for (let i = 0; i < n; i++) { const q = (i + 0.5) / n, x = q * Math.sqrt(um), u = um - x * x; s += 2 / Math.sqrt(Math.max(1e-15, um + u - 2 * (um * um + um * u + u * u))) * Math.sqrt(um) / n; }
  return 2 * s - Math.PI;
}

function pathTable(bMax, nb, dp, np) {
  const T = [];
  for (let i = 0; i < nb; i++) {
    const b = (i + 0.5) / nb * bMax, row = new Float32Array(np), h = dp / 4; let u = 1e-9, v = 1 / b, end = -1, exit = -1;
    for (let k = 0; k < np; k++) {
      row[k] = end >= 0 ? (end === 1 ? 9 : 0) : u;
      for (let s = 0; s < 4 && end < 0; s++) {
        const f = x => 3 * x * x - x, u2 = u + h / 2 * v, v2 = v + h / 2 * f(u), u3 = u + h / 2 * v2, v3 = v + h / 2 * f(u2), u4 = u + h * v3, v4 = v + h * f(u3);
        const un = u + h / 6 * (v + 2 * v2 + 2 * v3 + v4), vn = v + h / 6 * (f(u) + 2 * f(u2) + 2 * f(u3) + f(u4));
        if (un > 0.5) end = 1; else if (un <= 0) { end = 0; exit = k * dp + s * h + h * u / (u - un); }
        u = un; v = vn;
      }
    }
    T.push({ row, exit, caught: end === 1 });
  }
  return T;
}

function main() {
  setSize(900, 560);
  let ray, bent = 0, t = 0, stale = true, reveal = 1;
  const HOLES = { "Sagittarius A* (our galaxy)": [4.3e6, 8.2e3], "M87*": [6.5e9, 1.68e7], "Ten Suns, 1000 light years away": [10, 307] };
  const view = select("Look at", ["What you would see", "Paths of light"], v => show());
  const which = select("Black hole", Object.keys(HOLES));
  const tilt = slider("Tilt of the disc", 0, 88, 1, 72, "°");
  const disc = checkbox("Glowing disc of gas", true);
  const aim = slider("Aim: distance off centre", 0, 12, 0.005, 7, "GM/c²", () => { stale = true; });
  const fan = checkbox("Show a whole beam", true);
  addPlayButton();
  button("Fire", () => { reveal = 0; play(true); });
  const seeing = () => view.value[0] === "W";
  function show() { const s = seeing(); tilt.show(s); aim.show(!s); boxes[0].style.display = s ? "" : "none"; boxes[1].style.display = s ? "none" : ""; fireButton.style.display = s ? "none" : ""; }
  const boxes = [...document.querySelectorAll("#controls .check")], fireButton = [...document.querySelectorAll("#buttons button")].pop();
  const BM = 34, NB = 1500, DP = 0.02, NP = 480, table = pathTable(BM, NB, DP, NP);
  const IW = 300, IH = 187, picture = document.createElement("canvas"); picture.width = IW; picture.height = IH; const image = picture.getContext("2d").createImageData(IW, IH);
  const SW = 1024, SH = 512, sky = document.createElement("canvas"); sky.width = SW; sky.height = SH;
  const sg = sky.getContext("2d"); sg.fillStyle = "#04050a"; sg.fillRect(0, 0, SW, SH);
  for (let i = 0; i < 90; i++) { const x = Math.random() * SW, y = SH / 2 + 60 * Math.sin(x / SW * 6.283) + 50 * (Math.random() - 0.5), r = 25 + 45 * Math.random(), g = sg.createRadialGradient(x, y, 0, x, y, r); g.addColorStop(0, "rgba(90,100,160,0.13)"); g.addColorStop(1, "rgba(0,0,0,0)"); sg.fillStyle = g; sg.fillRect(x - r, y - r, 2 * r, 2 * r); }
  for (let i = 0; i < 2600; i++) { sg.fillStyle = "hsla(" + (Math.random() < 0.5 ? 215 : 35) + ",70%,85%," + (0.25 + 0.75 * Math.random() ** 2) + ")"; const s = 1 + 1.6 * Math.random() ** 4; sg.fillRect(Math.random() * SW, Math.random() * SH, s, s); }
  const stars = sg.getImageData(0, 0, SW, SH).data;
  const CX = 470, CY = 290, S = 19;
  handle(() => seeing() ? null : [860, CY - aim.value * S], (x, y) => { aim.set(Math.max(0, Math.round((CY - y) / S * 200) / 200)); stale = true; reveal = 1; }, 28);
  handle(() => seeing() ? [872, 60 + 440 * tilt.value / 88] : null, (x, y) => tilt.set(Math.round((y - 60) / 5)), 28);
  show();
  challenge("Bend a ray right back on itself (more than 180°) without losing it", () => !seeing() && ray && !ray.caught && bent > Math.PI);
  challenge("Drop a ray into the black hole", () => !seeing() && ray && ray.caught && reveal >= 1 && aim.value > 0);
  challenge("Tilt until the back of the disc stands up over the top of the shadow (80° or more)", () => seeing() && disc.value && tilt.value >= 80);

  function look() {
    const inc = tilt.value * Math.PI / 180, si = Math.sin(inc), ci = Math.cos(inc), px = 46 / IW, D = image.data, IN = 6, OUT = 20;
    for (let j = 0; j < IH; j++) for (let i = 0; i < IW; i++) {
      const x = (i + 0.5 - IW / 2) * px, y = (IH / 2 - j - 0.5) * px, b = Math.hypot(x, y), sn = y / b, cs = x / b, q = 4 * (j * IW + i), fb = b / BM * NB - 0.5, ib = Math.max(0, Math.min(NB - 2, Math.floor(fb))), wb = Math.min(1, Math.max(0, fb - ib)), A = table[ib], B = table[ib + 1];
      let r = 0, g = 0, bl = 0;
      const row = wb < 0.5 ? A : B;
      if (!row.caught) {
        const e = A.caught ? B.exit : A.exit + wb * (B.exit - A.exit), c = Math.cos(e), s = Math.sin(e), nx = c * si - s * sn * ci, ny = s * cs, nz = c * ci + s * sn * si;
        const u = Math.floor((Math.atan2(ny, -nx) / 6.28319 + 0.5) * (SW - 1)), v = Math.floor(Math.acos(Math.max(-1, Math.min(1, nz))) / Math.PI * (SH - 1)), k = 4 * (v * SW + u);
        r = stars[k]; g = stars[k + 1]; bl = stars[k + 2];
      }
      if (disc.value) {
        let p0 = Math.atan2(-ci, sn * si); if (p0 < 0) p0 += Math.PI; if (p0 < 1e-3) p0 += Math.PI;
        let clear0 = 1;
        for (let n = 0; n < 3; n++) {
          const p = p0 + n * Math.PI, k = p / DP, a = Math.floor(k); if (a >= NP - 1) break;
          const f = k - a, un = (A.row[a] * (1 - f) + A.row[a + 1] * f) * (1 - wb) + (B.row[a] * (1 - f) + B.row[a + 1] * f) * wb;
          if (un > 0.5 || un <= 0) break;
          const R = 1 / un; if (R < IN || R > OUT) continue;
          const shift = Math.sqrt(1 - 3 / R) / (1 + Math.pow(R, -1.5) * x * si), glow = Math.pow(R, -3) * (1 - Math.sqrt(IN / R)) / 5.7e-4;
          const az = Math.atan2(Math.sin(p) * cs, Math.cos(p) * si - Math.sin(p) * sn * ci), swirl = 1 + 0.22 * Math.sin(3 * (az + t * 14 * Math.pow(R, -1.5)) + 1.4 * R) + 0.12 * Math.sin(7 * (az + t * 14 * Math.pow(R, -1.5)) - 2.3 * R);
          const I = Math.min(4, 0.9 * glow * shift ** 4 * swirl * Math.min(1, (OUT - R) / 5)), T = Math.pow(Math.max(0, glow), 0.25) * shift, L = 1 - Math.exp(-2.1 * I);
          r += clear0 * 255 * Math.min(1, 1.15 * L); g += clear0 * 255 * L * Math.min(1, 0.3 + 0.55 * T * L); bl += clear0 * 255 * L * Math.min(1, Math.max(0.05, 0.75 * T * T * L - 0.1)); clear0 *= Math.max(0, 1 - 1.6 * L);
          if (clear0 <= 0) break;
        }
      }
      D[q] = Math.min(255, r); D[q + 1] = Math.min(255, g); D[q + 2] = Math.min(255, bl); D[q + 3] = 255;
    }
    picture.getContext("2d").putImageData(image, 0, 0);
  }
  const trace = b => { const s = Math.sign(b) || 1, q = lightPath(Math.max(1e-3, Math.abs(b)), 60, Math.abs(b) < 1 ? 0.004 : 0.01); return { ...q, points: q.out.map(p => [CX + S / p[1] * Math.cos(p[0]), CY - s * S / p[1] * Math.sin(p[0])]) }; };
  const beam = [...Array(23)].map((_, i) => trace((i - 11) * 1.02 || 0.001));

  start(dt => {
    t += dt; clear();
    if (seeing()) {
      look(); ctx.imageSmoothingEnabled = true; ctx.drawImage(picture, 0, 0, 900, 560);
      line(872, 60, 872, 500, "rgba(255,255,255,0.3)", 3); grip(872, 60 + 5 * tilt.value, GREEN);
      label("face-on", 872, 44, WHITE, "center", 12); label("edge-on", 868, 526, WHITE, "center", 12);
      label("Drag the slider on the right to tilt the disc", 16, 26, WHITE);
      if (disc.value && tilt.value > 60) { label("The far side of the disc, bent up over the top", 450, 60, GOLD, "center", 13); label("The side moving towards you looks brighter", 24, 536, GOLD, "left", 13); }
    } else {
      if (stale) { ray = trace(aim.value); bent = ray.caught ? 0 : deflection(aim.value); stale = false; }
      reveal = Math.min(1, reveal + dt / 2.5);
      if (fan.value) beam.forEach(q => curve(q.points, q.caught ? "rgba(255,107,107,0.35)" : "rgba(76,201,240,0.4)", 1.3));
      ctx.strokeStyle = GOLD; ctx.lineWidth = 1; ctx.setLineDash([4, 5]); ctx.beginPath(); ctx.arc(CX, CY, 3 * S, 0, 2 * Math.PI); ctx.stroke(); ctx.setLineDash([]);
      dot(CX, CY, 2 * S, "#000000"); ctx.strokeStyle = WHITE; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(CX, CY, 2 * S, 0, 2 * Math.PI); ctx.stroke();
      const on = ray.points, first = on.findIndex(p => p[0] < 900), n = Math.max(2, Math.floor(first + (on.length - first) * reveal)), part = on.slice(0, n);
      curve(part, ray.caught ? RED : GREEN, 3.5); if (reveal < 1) dot(...part[part.length - 1], 6, WHITE);
      grip(860, CY - aim.value * S, GREEN);
      label("Drag the lamp up and down. Light travels from right to left.", 16, 26, WHITE);
      label("horizon", CX, CY + 5, GREY, "center", 12); label("light can circle here", CX, CY + 3 * S + 16, GOLD, "center", 12);
      ctx.fillStyle = "rgba(5,6,11,0.85)"; ctx.fillRect(8, 506, 290, 36);
      label(ray.caught ? "Swallowed" : "Escapes, turned by " + (bent * 180 / Math.PI).toFixed(bent < 0.2 ? 2 : 0) + "°", 16, 530, ray.caught ? RED : GREEN, "left", 20);
      label("Any ray aimed closer than " + EDGE.toFixed(3) + " GM/c² falls in.", 884, 530, GREY, "right", 13);
    }
    const [M, pc] = HOLES[which.value], km = 1.476625 * M, shadow = 2 * EDGE * km / (pc * 3.085678e13) * 206264.806e6, size = 2 * km;
    readout("Mass", M > 1e6 ? (M / 1e6).toLocaleString("en-GB") + " million Suns" : M + " Suns");
    readout("Horizon radius", size > 1.5e8 ? (size / 1.495979e8).toFixed(0) + " × Earth to Sun" : size > 1e6 ? (size / 1e6).toFixed(1) + " million km" : size.toFixed(0) + " km");
    readout("Size of the shadow", shadow > 0.01 ? shadow.toFixed(0) + " millionths of an arcsecond" : shadow.toExponential(1) + " millionths of an arcsecond");
    readout("Closest approach", seeing() ? "—" : ray.caught ? "falls in" : ray.closest.toFixed(2) + " GM/c²");
  });
}

if (typeof document !== "undefined") main();
