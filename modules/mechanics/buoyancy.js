const LIQUIDS = { "Fresh water": [1000, "#1d5f9e", 2], "Sea water": [1025, "#1b6f8f", 2], "Cooking oil": [920, "#b08a1e", 6], Honey: [1420, "#b5651d", 60], Mercury: [13534, "#8d97a8", 2] };
const MATERIALS = { Wood: [600, "#b07a45"], Ice: [917, "#cfeaf7"], Plastic: [950, "#c77dff"], Aluminium: [2700, "#aeb6c4"], Iron: [7870, "#747c8c"], Gold: [19300, "#ffc93c"] };

function layers(bottom, side, lower, upper, interfaceY, surfaceY) {
  const overlap = (lo, hi) => Math.max(0, Math.min(bottom + side, hi) - Math.max(bottom, lo));
  const inLower = overlap(-10, interfaceY), inUpper = overlap(interfaceY, surfaceY);
  return { inLower, inUpper, force: 9.81 * side * side * (lower * inLower + upper * inUpper) };
}

function main() {
  setSize(900, 540);
  const S = 560, FLOOR = 500, X0 = 60, WIDE = 480, AREA = 0.5, X = 300;
  const Y = h => FLOOR - S * h;
  let h = 0.72, v = 0, carry = null, low = 0, up = 0, hover = 0;
  const liquid = select("Liquid", Object.keys(LIQUIDS));
  const oil = checkbox("Pour cooking oil on top", false);
  const material = select("Block made of", [...Object.keys(MATERIALS), "Choose my own density"], drop);
  const own = slider("My density", 100, 3000, 5, 950, "kg/m³", drop);
  const size = slider("Block side", 6, 22, 0.5, 14, "cm", drop);
  const hollow = slider("Hollow inside", 0, 95, 1, 0, "%", drop);
  const custom = () => material.value === "Choose my own density";
  const layered = () => oil.value && liquid.value !== "Cooking oil";

  function drop() { h = 0.72; v = 0; hover = 0; play(true); }
  addPlayButton();
  button("Drop again", drop);
  button("Iron ship", () => { material.set("Iron"); hollow.set(90); liquid.set("Fresh water"); oil.set(false); drop(); });
  button("Between two liquids", () => { material.set("Plastic"); hollow.set(0); liquid.set("Fresh water"); oil.set(true); drop(); });

  const side = () => size.value / 100;
  const solid = () => custom() ? own.value : MATERIALS[material.value][0];
  const density = () => solid() * (1 - hollow.value / 100) + 1.2 * hollow.value / 100;
  const mass = () => density() * side() ** 3;
  const inter = () => (layered() ? 0.3 : 0.48) + low / AREA;
  const top = () => (layered() ? inter() + 0.18 + up / AREA : inter());
  const rhoLow = () => LIQUIDS[liquid.value][0], rhoUp = () => layered() ? 920 : rhoLow();
  handle(() => [X, Y(h + side() / 2)], (x, y) => { play(false); v = 0; h = Math.max(0, Math.min(0.85 - side(), (FLOOR - y) / S - side() / 2)); }, 60, () => play(true));

  const now = () => layers(h, side(), rhoLow(), rhoUp(), inter(), top());
  const sunk = () => (now().inLower + now().inUpper) / side();
  const settled = () => playing && Math.abs(v) < 0.004;
  challenge("Make solid iron float", () => settled() && material.value === "Iron" && hollow.value === 0 && sunk() < 0.98 && sunk() > 0.05 && h > 0.01);
  challenge("Make iron float on fresh water, like a ship", () => settled() && material.value === "Iron" && liquid.value === "Fresh water" && sunk() < 0.98 && sunk() > 0.05 && h > 0.01);
  challenge("Make a block hover, fully under the surface and off the bottom, for 5 s", () => hover > 5);
  challenge("Make a block sit half in one liquid and half in another", () => settled() && layered() && now().inLower > 0.15 * side() && now().inUpper > 0.15 * side());

  start(dt => {
    const L = side(), n = 60, k = dt / n;
    for (let i = 0; i < n && dt; i++) {
      const f = now(), wet = (f.inLower + f.inUpper) / L, rho = wet ? (rhoLow() * f.inLower + rhoUp() * f.inUpper) / (f.inLower + f.inUpper) : 0;
      const thick = LIQUIDS[liquid.value][2];
      const push = f.force - 9.81 * mass(), inertia = mass() + 0.5 * rho * L ** 3 * wet;
      const damp = 0.5 * rho * L * L * 1.05 * Math.abs(v) + wet * thick * rho * L ** 3 * 1.2;
      v = (v + k * push / inertia) / (1 + k * damp / inertia);
      h += k * v;
      if (h < 0) { h = 0; v = 0; }
      const g = now();
      low += (g.inLower * L * L - low) * Math.min(1, k * 40); up += (g.inUpper * L * L - up) * Math.min(1, k * 40);
    }
    hover = settled() && sunk() > 0.999 && h > 0.02 && top() - h - L > 0.005 && !layered() ? hover + dt : 0;
    const f = now(), W = 9.81 * mass();
    clear();
    ctx.fillStyle = LIQUIDS[liquid.value][1]; ctx.globalAlpha = 0.75; ctx.fillRect(X0, Y(inter()), WIDE, FLOOR - Y(inter()));
    if (layered()) { ctx.fillStyle = LIQUIDS["Cooking oil"][1]; ctx.fillRect(X0, Y(top()), WIDE, Y(inter()) - Y(top())); }
    ctx.globalAlpha = 1;
    line(X0, 60, X0, FLOOR, WHITE, 4); line(X0 + WIDE, 60, X0 + WIDE, FLOOR, WHITE, 4); line(X0, FLOOR, X0 + WIDE, FLOOR, WHITE, 4);
    label(liquid.value + ", " + rhoLow() + " kg/m³", X0 + 12, FLOOR - 12, WHITE, "left", 13);
    if (layered()) label("Cooking oil, 920 kg/m³", X0 + 12, Y(top()) + 18, WHITE, "left", 13);
    line(X0 - 14, Y(0.48), X0, Y(0.48), GOLD, 2); label("start", X0 - 8, Y(0.48) - 6, GOLD, "center", 11);

    const px = L * S, bx = X - px / 2, by = Y(h + L), tint = custom() ? "#c77dff" : MATERIALS[material.value][1];
    ctx.fillStyle = tint; ctx.fillRect(bx, by, px, px);
    if (hollow.value) { const hole = px * Math.cbrt(hollow.value / 100); ctx.fillStyle = "#05060b"; ctx.fillRect(X - hole / 2, by + (px - hole) / 2, hole, hole); }
    ctx.strokeStyle = WHITE; ctx.lineWidth = 1.5; ctx.strokeRect(bx, by, px, px);
    const cy = Y(h + L / 2), scale = 90 / Math.max(W, f.force, 1);
    arrowLine(X - 8, cy, X - 8, cy + W * scale, RED, 4); arrowLine(X + 8, cy, X + 8, cy - f.force * scale, GREEN, 4);
    grip(X, cy, GOLD);
    label("Drag the block and let go", 20, 30, GREY);

    label("Forces on the block", 600, 80, WHITE);
    [["weight", W, RED], ["upthrust", f.force, GREEN]].forEach(([name, F, colour], i) => {
      label(name, 600, 112 + 42 * i, colour, "left", 13);
      ctx.fillStyle = colour; ctx.fillRect(600, 119 + 42 * i, 190 * F / Math.max(W, f.force, 0.1), 14);
      label(F.toFixed(1) + " N", 885, 131 + 42 * i, WHITE, "right", 13);
    });
    label("Densities", 600, 235, WHITE);
    const most = Math.max(density(), rhoLow()) * 1.1;
    const rows = [["block", density(), tint], [liquid.value.toLowerCase(), rhoLow(), LIQUIDS[liquid.value][1]]];
    if (layered()) rows.push(["cooking oil", 920, LIQUIDS["Cooking oil"][1]]);
    rows.forEach(([name, r, colour], i) => {
      label(name, 600, 267 + 42 * i, WHITE, "left", 13);
      ctx.fillStyle = colour; ctx.fillRect(600, 274 + 42 * i, 190 * r / most, 14);
      label(r.toFixed(0) + " kg/m³", 885, 286 + 42 * i, WHITE, "right", 13);
    });
    const word = h < 0.005 ? (density() > rhoLow() * 1.001 ? "It sinks: denser than the liquid" : "Resting on the bottom: lift the block and let go") : sunk() < 0.98 ? "It floats: upthrust equals weight" : "Fully under the surface";
    label(settled() ? word.split(": ")[0] : "Moving", 600, 430, GOLD);
    label(settled() && word.includes(": ") ? word.split(": ")[1] : "", 600, 452, GREY, "left", 12);
    own.show(custom());
    readout("Block mass", mass().toFixed(2) + " kg");
    readout("Average density", density().toFixed(0) + " kg/m³");
    readout("Under the surface", (100 * sunk()).toFixed(0) + "%");
    readout("Liquid displaced", ((f.inLower + f.inUpper) * L * L * 1000).toFixed(2) + " litres");
    readout("Weight displaced", f.force.toFixed(1) + " N");
  });
}

if (typeof document !== "undefined") main();
