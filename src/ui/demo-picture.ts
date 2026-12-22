/** Still pictures for the demo page, painted by code: a bright sea with the sun in it, a dark road under oaks, dry hills. */
export type Picture = 'sea' | 'oaks' | 'hills';

const LOOKS = {
  sea: { sky: ['#8fb4cb', '#dcd9c4', '#fff0c9', '#ffe3a0'], sun: [.66, .3, 1], ridge: ['#c9b9a0', '#a89474', '#7f6a45'], ground: '#8d7440', road: ['#8d7f70', '#5d5650'], edge: '#9b8046', far: .4 },
  oaks: { sky: ['#1c2430', '#5a4634', '#c98a45', '#f0b765'], sun: [.45, .4, .5], ridge: ['#5b4630', '#33291c', '#1a160f'], ground: '#1d170f', road: ['#4a3c30', '#17140f'], edge: '#2b2214', far: .47 },
  hills: { sky: ['#5f86a8', '#a9b7ba', '#ecd3a6', '#ffd48b'], sun: [.2, .37, .8], ridge: ['#b99a74', '#a47d45', '#8a6632'], ground: '#a97f3f', road: ['#80705f', '#3e3831'], edge: '#b48a48', far: .43 },
} as const;

export function paint(canvas: HTMLCanvasElement, kind: Picture): void {
  const w = canvas.width = innerWidth, h = canvas.height = innerHeight, g = canvas.getContext('2d')!, look = LOOKS[kind];
  let seed = 7;
  const rnd = () => (seed = seed * 16807 % 2147483647) / 2147483647, span = (a: number, b: number) => a + (b - a) * rnd();
  const horizon = h * look.far, vx = w * .5, sx = w * look.sun[0], sy = h * look.sun[1];
  const fade = (x0: number, y0: number, x1: number, y1: number, stops: readonly string[]) => { const f = g.createLinearGradient(x0, y0, x1, y1); stops.forEach((c, i) => f.addColorStop(i / (stops.length - 1), c)); return f; };
  const glow = (x: number, y: number, r: number, c: string) => { const f = g.createRadialGradient(x, y, 0, x, y, r); f.addColorStop(0, c); f.addColorStop(1, c.replace(/[\d.]+\)$/, '0)')); g.fillStyle = f; g.fillRect(0, 0, w, h); };

  g.fillStyle = fade(0, 0, 0, horizon, look.sky); g.fillRect(0, 0, w, h);
  for (let i = 0; i < 26; i++) { g.fillStyle = `rgba(255,236,206,${span(.03, .12)})`; g.beginPath(); g.ellipse(span(0, w), span(0, horizon * .8), span(w * .08, w * .3), span(2, h * .014), span(-.06, .02), 0, 7); g.fill(); }
  glow(sx, sy, Math.max(w, h) * .55, `rgba(255,226,150,${look.sun[2] * .8})`); glow(sx, sy, h * .16, `rgba(255,252,236,${look.sun[2]})`);

  if (kind === 'sea') {
    g.fillStyle = fade(0, horizon, 0, h, ['#e8d3a0', '#a9a48c', '#566a70']); g.fillRect(0, horizon, w, h);
    for (let i = 0; i < 2600; i++) { const y = horizon + (h - horizon) * rnd() ** 2.2, d = (y - horizon) / (h - horizon); g.fillStyle = `rgba(255,247,214,${span(.1, .75) * (1 - d * .6)})`; g.fillRect(sx + (rnd() + rnd() - 1) * w * (.07 + d * .3), y, span(2, 5 + d * 46), 1 + d * 3); }
  }
  const ridge = (base: number, amp: number, color: string, from = 0, to = 1) => {
    g.fillStyle = color; g.beginPath(); g.moveTo(from * w, h);
    const a = span(0, 9), b = span(0, 9);
    for (let x = from; x <= to + .001; x += .005) g.lineTo(x * w, base - amp * (.55 + .45 * Math.sin(x * 7 + a) + .2 * Math.sin(x * 19 + b) + .05 * Math.sin(x * 61)) * (from > 0 ? (x - from) / (1 - from) * 1.6 : to < 1 ? (to - x) / to * 1.6 : 1));
    g.lineTo(to * w, h); g.fill();
  };
  if (kind !== 'sea') for (let i = 0; i < 3; i++) ridge(horizon + h * .02 * i, h * (.16 - .03 * i), look.ridge[i]);
  else { ridge(horizon + 2, h * .07, look.ridge[0], 0, .42); ridge(horizon + h * .05, h * .2, look.ridge[1], 0, .33); }
  g.fillStyle = look.ground; g.beginPath(); g.moveTo(0, horizon + h * .04); g.lineTo(vx, horizon); if (kind !== 'sea') g.lineTo(w, horizon + h * .04); g.lineTo(kind === 'sea' ? w * .9 : w, h); g.lineTo(0, h); g.fill();
  for (let i = 0; i < 5200; i++) { const y = horizon + (h - horizon) * rnd() ** 1.4, d = (y - horizon) / (h - horizon), x = rnd() * w; if (kind === 'sea' && x > vx + d * w * .4) continue; g.strokeStyle = `rgba(${kind === 'oaks' ? '120,92,50' : '226,190,120'},${span(.05, .3)})`; g.lineWidth = .6 + d * 1.6; g.beginPath(); g.moveTo(x, y); g.lineTo(x + span(-6, 6) * d, y - span(2, 26) * d - 1); g.stroke(); }

  // the road: a bend out of the vanishing point, drawn as slices so that it can curve
  const at = (t: number) => ({ y: horizon + (h * 1.02 - horizon) * t * t, x: vx + w * .1 * (1 - t) ** 3 * (kind === 'hills' ? -1 : 1) + Math.sin((1 - t) * 3) * w * .03, half: w * .012 + Math.max(w, h) * .4 * t * t });
  const strip = (a: number, b: number, style: string | CanvasGradient, from = 0, on = 1, per = 0) => {
    g.fillStyle = style;
    for (let t = from; t < 1; t += .004) { if (per && (1 / (t + .03) * 6 % 1) > on) continue; const p = at(t), q = at(t + .0046); g.beginPath(); g.moveTo(p.x + p.half * a, p.y); g.lineTo(p.x + p.half * b, p.y); g.lineTo(q.x + q.half * b, q.y); g.lineTo(q.x + q.half * a, q.y); g.fill(); }
  };
  strip(-1.16, 1.16, look.edge); strip(-1, 1, fade(0, horizon, 0, h, look.road)); strip(-.94, -.9, 'rgba(245,238,222,.8)'); strip(.9, .94, 'rgba(245,238,222,.8)'); strip(-.034, -.012, 'rgba(228,170,50,.95)'); strip(.012, .034, 'rgba(228,170,50,.95)');
  if (kind === 'oaks') {
    for (const side of [-1, 1]) for (let i = 0; i < 6; i++) { const x = vx + side * w * (.17 + i * .085), r = h * (.1 + i * .06); g.strokeStyle = '#100c07'; g.lineWidth = r * .16; g.beginPath(); g.moveTo(x, horizon + r * .8); g.quadraticCurveTo(x - side * r * .2, horizon - r * .3, x - side * r * .7, horizon - r * 1.2); g.stroke(); for (let k = 0; k < 90; k++) { const lit = span(.4, 1.5); g.fillStyle = `rgba(${24 * lit},${19 * lit},${9 * lit},.9)`; g.beginPath(); g.arc(x - side * r * .3 + span(-1, 1) * r * 1.1, horizon - r * 1.2 + span(-1, 1) * r * .6, span(.05, .2) * r, 0, 7); g.fill(); } }
    for (let i = 0; i < 60; i++) { const t = span(.2, 1), p = at(t); g.fillStyle = `rgba(255,186,96,${span(.05, .22)})`; g.beginPath(); g.ellipse(p.x + p.half * span(-1, 1), p.y, p.half * span(.05, .22), p.half * .03, 0, 0, 7); g.fill(); }
  }

  // a rider, only big enough to judge what the numbers do around it
  const p = at(.8), s = h * .3, x = p.x + p.half * .22, y = p.y;
  const limb = (color: string, width: number, ...pts: number[]) => { g.strokeStyle = color; g.lineWidth = s * width; g.lineCap = g.lineJoin = 'round'; g.beginPath(); for (let i = 0; i < pts.length; i += 2) g.lineTo(x + pts[i] * s, y - pts[i + 1] * s); g.stroke(); };
  g.fillStyle = 'rgba(20,12,6,.4)'; g.beginPath(); g.ellipse(x - s * .1, y + s * .03, s * .42, s * .05, 0, 0, 7); g.fill();
  limb('#6b4326', .035, -.24, .035, .24, .02); limb('#4c6084', .1, -.13, .06, -.1, .28, .02, .46); limb('#43567a', .1, .15, .06, .13, .26, .03, .46);
  limb('#d9ccb2', .15, .02, .5, -.03, .74); limb('#cdbfa4', .06, -.03, .77, -.25, .66, -.36, .52); limb('#cdbfa4', .06, 0, .77, .2, .7, .3, .8); limb('#2a2320', .13, -.05, .91, -.045, .93);

  const px = g.getImageData(0, 0, w, h), a = px.data;
  for (let i = 0; i < a.length; i += 4) { const n = (rnd() + rnd() - 1) * 13; a[i] += n; a[i + 1] += n; a[i + 2] += n; }
  g.putImageData(px, 0, 0);
}
