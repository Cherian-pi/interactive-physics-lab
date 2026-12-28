const CORE = { w: 560, h: 440 };

function reactorStep(neutrons, h, p, events) {
  const next = [], count = { made: 0, lost: 0, fissions: 0 };
  for (const n of neutrons) {
    const speed = n.thermal ? 190 : 420;
    n.x += n.vx * speed * h; n.y += n.vy * speed * h;
    if (n.x < 0 || n.x > CORE.w || n.y < 0 || n.y > CORE.h) { count.lost++; continue; }
    if (p.rods.some(x => Math.abs(n.x - x) < 11) && n.y < p.depth * CORE.h) { count.lost++; continue; }
    if (!n.thermal && Math.random() < p.moderator * h) { n.thermal = true; const a = 2 * Math.PI * Math.random(); n.vx = Math.cos(a); n.vy = Math.sin(a); }
    const roll = Math.random(), fission = p.enrichment * (n.thermal ? 0.9 : 0.06) * h, capture = (n.thermal ? 1.3 : 0.15) * h;
    if (roll < fission) {
      count.lost++; count.fissions++;
      const born = 2 + (Math.random() < 0.43 ? 1 : 0);
      count.made += born;
      for (let k = 0; k < born; k++) { const a = 2 * Math.PI * Math.random(); next.push({ x: n.x, y: n.y, vx: Math.cos(a), vy: Math.sin(a), thermal: false }); }
      if (events) events.push({ x: n.x, y: n.y, d: 0, a: Math.PI * Math.random() });
    } else if (roll < fission + capture) count.lost++;
    else next.push(n);
  }
  return { next, count };
}

function main() {
  setSize(900, 540);
  let neutrons = [], events = [], tally = [], power = [], t = 0, total = 0, steady = 0, scram = false;
  const rods = [63, 171, 280, 389, 497], X0 = 25, Y0 = 70;
  const depth = slider("Control rods inserted", 0, 100, 1, 80, "%");
  const moderator = slider("Moderator (slows neutrons)", 0, 10, 0.1, 6, "");
  const enrichment = slider("Fuel enrichment", 0.5, 6, 0.1, 3, "× base");
  const source = checkbox("Steady neutron source", true);
  const rate = slider("Playback speed", 0.1, 2, 0.1, 0.6, "×");
  addPlayButton();
  const fire = (x, y, n) => { for (let k = 0; k < n; k++) { const a = 2 * Math.PI * Math.random(); neutrons.push({ x, y, vx: Math.cos(a), vy: Math.sin(a), thermal: false }); } };
  button("Fire 10 neutrons", () => fire(CORE.w / 2, CORE.h / 2, 10));
  button("SCRAM (rods in)", () => { depth.set(100); source.set(false); if (neutrons.length > 200) scram = true; });
  button("⟲ Reset", () => { neutrons = []; events = []; tally = []; power = []; total = 0; steady = 0; scram = false; source.set(true); depth.set(80); });

  rods.forEach(x => handle(() => [X0 + x, Y0 + depth.value / 100 * CORE.h], (a, y) => depth.set(Math.round((y - Y0) / CORE.h * 100)), 26));
  const k = () => { const made = tally.reduce((s, c) => s + c.made, 0), lost = tally.reduce((s, c) => s + c.lost, 0); return lost > 30 ? made / lost : 0; };
  const params = () => ({ depth: depth.value / 100, rods, moderator: moderator.value, enrichment: enrichment.value });
  challenge("Start a runaway reaction: more than 500 neutrons", () => neutrons.length > 500);
  challenge("Hold the reactor critical (k from 0.95 to 1.05) for 10 s with over 40 neutrons", () => steady > 10);
  challenge("Shut it down: SCRAM from over 200 neutrons to none", () => scram && neutrons.length === 0);

  start(dt => {
    if (dt) {
      const h = dt * rate.value / 2;
      for (let n = 0; n < 2; n++) {
        const r = reactorStep(neutrons, h, params(), events);
        neutrons = r.next; tally.push(r.count); total += r.count.fissions;
      }
      while (tally.length > 240) tally.shift();
      if (source.value && Math.random() < 6 * dt) fire(CORE.w * Math.random(), CORE.h * Math.random(), 1);
      if (neutrons.length > 1500) neutrons = neutrons.filter(() => Math.random() < 1500 / neutrons.length);
      t += dt;
      const recent = tally.slice(-60).reduce((s, c) => s + c.fissions, 0) / (30 * h * 2);
      power.push([t, recent]);
      while (power[0][0] < t - 20) power.shift();
      steady = Math.abs(k() - 1) <= 0.05 && neutrons.length > 40 ? steady + dt : 0;
    }
    clear();
    ctx.fillStyle = "rgba(76,201,240," + (0.05 + 0.02 * moderator.value) + ")"; ctx.fillRect(X0, Y0, CORE.w, CORE.h);
    for (let i = 0; i < 9; i++) for (let j = 0; j < 8; j++) {
      const x = X0 + 32 + i * 62, y = Y0 + 32 + j * 54;
      if (rods.some(q => Math.abs(X0 + q - x) < 23)) continue;
      ctx.fillStyle = "rgba(140,233,154," + (0.08 + 0.05 * enrichment.value) + ")"; ctx.fillRect(x - 11, y - 17, 22, 34);
    }
    rods.forEach(x => {
      line(X0 + x, Y0 - 30, X0 + x, Y0, GREY, 3);
      ctx.fillStyle = "#6d758c"; ctx.fillRect(X0 + x - 11, Y0, 22, depth.value / 100 * CORE.h);
      grip(X0 + x, Y0 + depth.value / 100 * CORE.h, GREY);
    });
    ctx.strokeStyle = WHITE; ctx.lineWidth = 2; ctx.strokeRect(X0, Y0, CORE.w, CORE.h);
    events = events.filter(e => (e.d += 3) < 45).slice(-250);
    events.forEach(e => {
      ctx.globalAlpha = 1 - e.d / 45;
      dot(X0 + e.x, Y0 + e.y, 4 + e.d / 4, "rgba(255,200,87,0.5)");
      dot(X0 + e.x + e.d / 3 * Math.cos(e.a), Y0 + e.y + e.d / 3 * Math.sin(e.a), 4, GREEN);
      dot(X0 + e.x - e.d / 3 * Math.cos(e.a), Y0 + e.y - e.d / 3 * Math.sin(e.a), 5, VIOLET);
    });
    ctx.globalAlpha = 1;
    for (const n of neutrons) { ctx.fillStyle = n.thermal ? BLUE : RED; ctx.fillRect(X0 + n.x - 2, Y0 + n.y - 2, 4, 4); }
    label("Drag a control rod up or down", X0, 26, WHITE);
    label("fast neutron", 340, 26, RED, "left", 13); label("slow (thermal) neutron", 435, 26, BLUE, "left", 13);

    const top = Math.max(20, ...power.map(p => p[1])) * 1.15;
    const g = plot(620, 90, 255, 160, "Fissions per second", [Math.max(0, t - 20), Math.max(20, t)], [0, top], "s", "");
    g.draw(power, GOLD, 2);
    const v = k(), kx = 620 + 255 * Math.min(1, v / 2);
    label("Multiplication factor k", 620, 315, WHITE, "left", 13);
    ctx.fillStyle = "#26406a"; ctx.fillRect(620, 328, 127.5, 18); ctx.fillStyle = "#6a2f35"; ctx.fillRect(747.5, 328, 127.5, 18);
    line(747.5, 322, 747.5, 352, WHITE, 2); line(kx, 320, kx, 354, GOLD, 4);
    label("dies out", 620, 370, BLUE, "left", 13); label("critical", 747, 370, WHITE, "center", 13); label("runs away", 875, 370, RED, "right", 13);
    label("Held critical: " + steady.toFixed(1) + " s", 620, 410, steady > 0 ? GREEN : GREY);
    label("A simplified model: rates are tuned to teach,", 620, 480, GREY, "left", 12);
    label("not taken from a real reactor.", 620, 497, GREY, "left", 12);
    readout("Neutrons", String(neutrons.length));
    readout("k", v ? v.toFixed(2) : "measuring");
    readout("State", !v ? "starting" : v < 0.95 ? "subcritical" : v > 1.05 ? "supercritical" : "critical");
    readout("Energy released", (total * 200 / 1000).toFixed(1) + " GeV");
    readout("Fissions", String(total));
  });
}

if (typeof document !== "undefined") main();
