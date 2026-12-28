const ELEMENTS = "n H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf Es Fm".split(" ");

function semf(z, n) {
  const a = z + n;
  if (a < 1) return { total: 0, parts: [0, 0, 0, 0, 0] };
  const pair = a % 2 ? 0 : (z % 2 ? -1 : 1) * 34 / a ** 0.75;
  const parts = [15.75 * a, -17.8 * a ** (2 / 3), -0.711 * z * (z - 1) / a ** (1 / 3), -23.7 * (n - z) ** 2 / a, pair];
  return { total: Math.max(0, parts.reduce((s, v) => s + v, 0)), parts };
}

function bestZ(a) {
  let best = 1;
  for (let z = 1; z < a; z++) if (semf(z, a - z).total > semf(best, a - best).total) best = z;
  return best;
}

function main() {
  setSize(900, 560);
  const zs = slider("Protons Z", 1, 100, 1, 6, "");
  const ns = slider("Neutrons N", 0, 160, 1, 6, "");
  button("Jump to the most stable Z for this mass", () => { const a = zs.value + ns.value, z = bestZ(a); zs.set(z); ns.set(a - z); });
  const go = (z, n) => () => { zs.set(z); ns.set(n); };
  button("He-4", go(2, 2)); button("Fe-56", go(26, 30)); button("Pb-208", go(82, 126)); button("U-235", go(92, 143));

  const S = 2.9, X = n => 40 + S * n, Y = z => 520 - S * 1.55 * z;
  const chart = document.createElement("canvas");
  chart.width = 161; chart.height = 101;
  const cctx = chart.getContext("2d");
  const line1 = [];
  for (let z = 1; z <= 100; z++) for (let n = 0; n <= 160; n++) {
    const a = z + n, b = semf(z, n).total / a;
    if (a > 3 && b > 5) { cctx.fillStyle = "hsl(" + (260 - 230 * Math.max(0, (b - 5) / 3.9)) + ",80%," + (22 + 30 * (b - 5) / 3.9) + "%)"; cctx.fillRect(n, 100 - z, 1, 1); }
  }
  let peak = 0;
  for (let a = 4; a <= 250; a++) { const z = bestZ(a), b = semf(z, a - z).total / a; line1.push([a, b]); peak = Math.max(peak, b); }

  handle(() => [X(ns.value), Y(zs.value)], (x, y) => { ns.set(Math.round((x - 40) / S)); zs.set(Math.round((520 - y) / S / 1.55)); }, 600, null, true);
  const per = () => semf(zs.value, ns.value).total / (zs.value + ns.value);
  const split = () => {
    const z = zs.value, n = ns.value, z1 = Math.floor(z / 2), n1 = Math.floor(n / 2);
    return semf(z1, n1).total + semf(z - z1, n - n1).total - semf(z, n).total;
  };
  challenge("Find a nucleus within 0.02 MeV of the highest binding energy per nucleon", () => per() > peak - 0.02);
  challenge("Find a real element whose nucleus would release over 150 MeV by splitting in two", () => per() > 7 && split() > 150);
  challenge("Reach a nucleus with A = 200 that sits on the valley of stability", () => zs.value + ns.value === 200 && zs.value === bestZ(200));

  start(() => {
    const z = zs.value, n = ns.value, a = z + n, b = semf(z, n);
    clear();
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(chart, X(0) - S / 2, Y(100) - S * 0.775, 161 * S, 101 * S * 1.55);
    line(X(0), Y(0), X(100), Y(100), "#56607e", 1, [5, 5]);
    label("N = Z", X(92), Y(98), GREY, "left", 12);
    label("Drag across the chart of nuclei", 40, 28, WHITE);
    label("neutrons N →", X(160), 548, GREY, "right", 13); label("Z ↑", 8, Y(94), GREY, "left", 13);
    line(X(n), Y(0), X(n), Y(z), "rgba(255,255,255,0.35)", 1); line(X(0), Y(z), X(n), Y(z), "rgba(255,255,255,0.35)", 1);
    grip(X(n), Y(z), GOLD);
    label((ELEMENTS[z] || z) + "-" + a, X(n) + (n > 120 ? -18 : 18), Y(z) - 12, WHITE, n > 120 ? "right" : "left", 20);

    const g = plot(560, 45, 315, 165, "Binding energy per nucleon", [0, 260], [0, 9.5], "nucleons A", "MeV");
    g.draw(line1, GREY, 2);
    dot(g.X(a), g.Y(b.total / a), 7, GOLD);
    label("fusion →", g.X(18), g.Y(1.2), GREEN, "left", 13); label("← fission", g.X(245), g.Y(1.2), RED, "right", 13);

    label("What each effect adds, per nucleon", 560, 262, WHITE, "left", 13);
    ["volume", "surface", "Coulomb", "asymmetry", "pairing"].forEach((name, k) => {
      const v = b.parts[k] / a, w = Math.max(-130, Math.min(130, v * 8));
      label(name, 560, 290 + 25 * k, GREY, "left", 13);
      ctx.fillStyle = v > 0 ? GREEN : RED; ctx.fillRect(Math.min(735, 735 + w), 278 + 25 * k, Math.abs(w), 15);
      label(v.toFixed(2), v > 0 ? 730 : 740, 290 + 25 * k, WHITE, v > 0 ? "right" : "left", 12);
    });
    const R = Math.min(62, 9 * a ** (1 / 3)), r = Math.max(2.5, R / Math.max(1, a ** (1 / 3)) * 0.95);
    for (let k = 0; k < a; k++) {
      const u = R * Math.sqrt((k + 0.5) / a), q = k * 2.39996;
      dot(718 + u * Math.cos(q), 480 + u * Math.sin(q), r, (k * 0.7549) % 1 < z / a ? RED : BLUE);
    }
    label("protons", 575, 470, RED, "left", 13); label("neutrons", 575, 490, BLUE, "left", 13);
    readout("Binding energy", b.total.toFixed(1) + " MeV");
    readout("Per nucleon", per().toFixed(3) + " MeV");
    readout("Most stable Z at this A", String(bestZ(a)) + " (" + (ELEMENTS[bestZ(a)] || "") + ")");
    readout("Energy from splitting in two", split().toFixed(0) + " MeV");
  });
}

if (typeof document !== "undefined") main();
