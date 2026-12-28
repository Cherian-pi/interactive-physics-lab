function trainEvents(b, L0, where) {
  const g = 1 / Math.sqrt(1 - b * b), half = L0 / g / 2, xo = where * half;
  return {
    g, half, xo,
    backP: (xo + half) / (1 - b), frontP: (half - xo) / (1 + b),
    backStrikeT: g * b * half, frontStrikeT: -g * b * half,
    backT: g * b * half + (where + 1) * L0 / 2, frontT: -g * b * half + (1 - where) * L0 / 2
  };
}

function main() {
  setSize(900, 560);
  let t = -Infinity;
  const beta = slider("Train speed", 0, 0.9, 0.01, 0.5, "c", restart);
  const L0 = slider("Train length (its own frame)", 2, 8, 0.1, 5, "light-s", restart);
  const seat = slider("Observer's seat (−1 back, +1 front)", -1, 1, 0.01, 0, "", restart);
  const rate = slider("Playback speed", 0.2, 3, 0.1, 1, "×");
  function restart() { t = -Infinity; play(true); }
  addPlayButton();
  button("⟲ Strike again", restart);
  button("Sit in the middle", () => { seat.set(0); restart(); });

  const e = () => trainEvents(beta.value, L0.value, seat.value), S = 62;
  const start0 = () => Math.min(-1, e().frontStrikeT - 0.8), end = () => Math.max(e().backP, e().frontP, e().backT, e().frontT) + 1.2;
  const P = { y: 175, x: x => 330 + S * x }, T = { y: 420, x: x => 450 + S * x };
  handle(() => [T.x(seat.value * L0.value / 2), T.y - 25], x => { seat.set(Math.round((x - 450) / S / (L0.value / 2) * 100) / 100); t = start0(); }, 30);
  const bar = () => 40 + 820 * (t - start0()) / (end() - start0());
  handle(() => [bar(), 535], x => { play(false); t = start0() + Math.max(0, Math.min(1, (x - 40) / 820)) * (end() - start0()); }, 26);

  challenge("Moving at 0.3c or more, find the seat where both flashes arrive together", () => beta.value >= 0.3 && Math.abs(e().backP - e().frontP) < 0.04);
  challenge("Pause at a moment when the front has been struck in the train frame but the back has not", () => !playing && beta.value > 0 && t > e().frontStrikeT && t < e().backStrikeT);
  challenge("Make the strikes more than 4 s apart in the train frame", () => e().backStrikeT - e().frontStrikeT > 4);

  function carriage(cx, y, half, tint) {
    ctx.fillStyle = tint; ctx.fillRect(cx - half * S, y - 50, 2 * half * S, 50);
    ctx.strokeStyle = WHITE; ctx.lineWidth = 2; ctx.strokeRect(cx - half * S, y - 50, 2 * half * S, 50);
    const n = Math.max(2, Math.floor(half * S / 22));
    for (let k = 0; k < n; k++) { ctx.fillStyle = "rgba(255,255,255,0.12)"; ctx.fillRect(cx - half * S + (k + 0.25) * 2 * half * S / n, y - 42, half * S / n, 14); }
    dot(cx - half * S * 0.7, y + 7, 7, GREY); dot(cx + half * S * 0.7, y + 7, 7, GREY);
  }
  function person(x, y, colour) { dot(x, y - 36, 8, colour); line(x, y - 28, x, y - 10, colour, 4); line(x, y - 10, x - 7, y, colour, 3); line(x, y - 10, x + 7, y, colour, 3); }
  function flash(x, y, since, colour) {
    if (since < 0) return;
    if (since < 0.5) curve([[x, y - 120], [x - 10, y - 92], [x + 8, y - 80], [x, y - 52]], GOLD, 5);
    dot(x, y - 50, 4, colour);
    ctx.save(); ctx.beginPath(); ctx.rect(20, y - 125, 860, 155); ctx.clip();
    ctx.strokeStyle = colour; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y - 25, since * S, 0, 2 * Math.PI); ctx.stroke();
    ctx.restore();
    [1, -1].forEach(d => dot(x + d * since * S, y - 25, 5, colour));
  }

  start(dt => {
    if (dt) { t += dt * rate.value; if (t > end()) { t = end(); play(false); } }
    if (t < start0()) t = start0();
    const q = e(), b = beta.value;
    clear();
    label("PLATFORM VIEW: both ends are struck at the same moment", 20, 30, WHITE);
    line(20, P.y + 14, 880, P.y + 14, GREY, 2);
    carriage(P.x(b * t), P.y, q.half, "rgba(76,201,240,0.18)");
    person(P.x(q.xo + b * t), P.y, BLUE);
    flash(P.x(-q.half), P.y, t, RED); flash(P.x(q.half), P.y, t, GREEN);
    label("clock " + t.toFixed(2) + " s", 880, 30, WHITE, "right");

    line(0, 250, 900, 250, "#262b3d", 1);
    label("TRAIN VIEW: " + (b === 0 ? "the same, because the train is at rest" : "the front is struck first"), 20, 278, WHITE);
    for (let k = -12; k < 30; k++) { const x = T.x(k) - b * t * S; if (x > 10 && x < 890) line(x, T.y + 14, x - 8, T.y + 24, GREY, 2); }
    line(20, T.y + 14, 880, T.y + 14, GREY, 2);
    carriage(T.x(0), T.y, L0.value / 2, "rgba(255,200,87,0.15)");
    const ox = T.x(seat.value * L0.value / 2);
    person(ox, T.y, GOLD);
    flash(T.x(-L0.value / 2), T.y, t - q.backStrikeT, RED); flash(T.x(L0.value / 2), T.y, t - q.frontStrikeT, GREEN);
    label("clock " + t.toFixed(2) + " s", 880, 278, GOLD, "right");
    const note = (when, what, colour, x, y) => { if (t >= when) label("✓ " + what + " flash seen", x, y, colour, "left", 13); };
    note(q.backP, "back", RED, 20, 55); note(q.frontP, "front", GREEN, 20, 75);
    note(q.backT, "back", RED, 20, 303); note(q.frontT, "front", GREEN, 20, 323);
    label("drag the passenger to another seat", ox, T.y + 48, GREY, "center", 13);
    line(40, 535, 860, 535, "#38405c", 4); grip(bar(), 535, WHITE); label("time", 40, 520, GREY, "left", 13);
    const first = d => Math.abs(d) < 0.02 ? "both together" : d > 0 ? "front flash" : "back flash";
    readout("Seen first by the passenger", first(q.backP - q.frontP));
    readout("Strikes, platform frame", "same time");
    readout("Strikes, train frame", b ? "front " + (q.backStrikeT - q.frontStrikeT).toFixed(2) + " s earlier" : "same time");
    readout("Train length from platform", (2 * q.half).toFixed(2) + " light-s");
    readout("Lorentz factor γ", q.g.toFixed(3));
  });
}

if (typeof document !== "undefined") main();
