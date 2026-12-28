function imageOf(u, f) {
  if (Math.abs(u - f) < 1e-9) return { v: Infinity, m: Infinity };
  const v = u * f / (u - f);
  return { v, m: -v / u };
}

function spotOnScreen(aperture, v, screen) {
  return Number.isFinite(v) ? aperture * Math.abs(1 - screen / v) : aperture;
}

function main() {
  setSize(900, 500);
  const X = 420, Y = 250, S = 6;
  const kind = select("Lens", ["Converging", "Diverging"]);
  const focal = slider("Focal length |f|", 5, 30, 0.5, 15, "cm");
  const distance = slider("Object distance u", 3, 65, 0.5, 40, "cm");
  const height = slider("Object height", 2, 14, 0.5, 8, "cm");
  const screen = slider("Screen distance", 5, 75, 0.1, 50, "cm");
  const aperture = slider("Lens aperture", 4, 30, 1, 22, "cm");
  const bundle = checkbox("Show the full bundle of rays", false);

  const f = () => kind.value === "Converging" ? focal.value : -focal.value;
  const image = () => imageOf(distance.value, f());
  const round = v => Math.round(v * 2) / 2;

  button("Camera", () => { kind.set("Converging"); focal.set(10); distance.set(60); height.set(12); screen.set(12); });
  button("Projector", () => { kind.set("Converging"); focal.set(12); distance.set(15); height.set(3); screen.set(60); });
  button("Magnifying glass", () => { kind.set("Converging"); focal.set(20); distance.set(12); height.set(5); });
  button("Short-sight lens", () => { kind.set("Diverging"); focal.set(20); distance.set(40); height.set(10); });

  handle(() => [X - S * distance.value, Y - S * height.value], (x, y) => { distance.set(round((X - x) / S)); height.set(round((Y - y) / S)); }, 26);
  handle(() => [X + S * focal.value, Y], x => focal.set(round(Math.abs(x - X) / S)), 20);
  handle(() => [X + S * screen.value, Y + 130], x => screen.set((x - X) / S), 26);

  const real = () => Number.isFinite(image().v) && image().v > 0;
  challenge("Form a real image the same size as the object", () => real() && Math.abs(image().m + 1) < 0.03);
  challenge("Bring the image into sharp focus on the screen", () => real() && spotOnScreen(aperture.value, image().v, screen.value) < 0.15);
  challenge("Make an upright image at least 2.5 times taller", () => !real() && image().m > 2.5 && Number.isFinite(image().m));

  function ray(h, colour, width) {
    const u = distance.value, y0 = height.value;
    const slope = (h - y0) / u - h / f();
    const far = (900 - X) / S;
    line(X - S * u, Y - S * y0, X, Y - S * h, colour, width);
    line(X, Y - S * h, X + S * far, Y - S * (h + slope * far), colour, width);
    const { v } = image();
    if (v < 0) {
      const back = Math.max(v, -X / S);
      line(X, Y - S * h, X + S * back, Y - S * (h + slope * back), colour, 1, [5, 5]);
    }
  }

  function arrow(x, h, colour, dash) {
    const tip = Y - S * h, d = Math.sign(h) * 10;
    line(x, Y, x, tip, colour, 4, dash);
    line(x - 7, tip + d, x, tip, colour, 4); line(x + 7, tip + d, x, tip, colour, 4);
  }

  start(() => {
    clear();
    line(0, Y, 900, Y, "#3a4056", 1);
    const a = Math.max(aperture.value, 4) * S / 2, bulge = kind.value === "Converging" ? 16 : -10, edge = kind.value === "Converging" ? 0 : 14;
    ctx.fillStyle = "rgba(76,201,240,0.18)"; ctx.strokeStyle = BLUE; ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(X - edge, Y - a);
    ctx.quadraticCurveTo(X - edge - bulge * 2, Y, X - edge, Y + a);
    ctx.lineTo(X + edge, Y + a);
    ctx.quadraticCurveTo(X + edge + bulge * 2, Y, X + edge, Y - a);
    ctx.closePath(); ctx.fill(); ctx.stroke();
    line(X, Y - 200, X, Y + 200, "#3a4056", 1, [3, 5]);

    if (bundle.value) for (let k = -4; k <= 4; k++) ray(k * aperture.value / 8, "rgba(255,200,87,0.35)", 1);
    ray(height.value, RED, 2);
    ray(0, GREEN, 2);
    const u = distance.value;
    if (Math.abs(u - f()) > 0.3) {
      const h = -height.value * f() / (u - f());
      if (Math.abs(h) * S < 230) ray(h, VIOLET, 2);
    }

    const { v, m } = image();
    arrow(X - S * u, height.value, WHITE);
    label("object", X - S * u, Y + 20, WHITE, "center", 13);
    if (Number.isFinite(v)) {
      arrow(X + S * v, height.value * m, GOLD, v < 0 ? [6, 5] : []);
      label(v > 0 ? "real image" : "virtual image", X + S * v, m > 0 ? Y + 36 : Y - 10, GOLD, "center", 13);
    }

    const sx = X + S * screen.value, blur = spotOnScreen(aperture.value, v, screen.value);
    line(sx, Y - 130, sx, Y + 130, GREY, 4);
    grip(sx, Y + 130, GREY);
    label("screen", sx, Y + 160, GREY, "center", 13);
    const hit = height.value - (height.value / u) * (u + screen.value);
    ctx.globalAlpha = Math.max(0.2, Math.min(1, 2 / (blur + 1)));
    line(sx, Y - S * (hit - blur / 2) + 2, sx, Y - S * (hit + blur / 2) - 2, GOLD, 8);
    ctx.globalAlpha = 1;

    [-1, 1].forEach(side => dot(X + side * S * focal.value, Y, 5, BLUE));
    grip(X + S * focal.value, Y, BLUE);
    label("F", X + S * focal.value, Y + 30, BLUE, "center");
    label("F", X - S * focal.value, Y + 22, BLUE, "center");
    grip(X - S * u, Y - S * height.value, WHITE);
    label("Drag the object, the focal point F or the screen", 20, 28, GREY);

    readout("Image distance v", Number.isFinite(v) ? v.toFixed(1) + " cm" : "at infinity");
    readout("Magnification m", Number.isFinite(m) ? m.toFixed(2) : "infinite");
    readout("Image type", !Number.isFinite(v) ? "none" : v > 0 ? "real, inverted" : "virtual, upright");
    readout("Blur spot on screen", blur.toFixed(1) + " cm");
  });
}

if (typeof document !== "undefined") main();
