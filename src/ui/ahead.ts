/** The thin line at the top right: the next 220 m of road, white where the speed is fine, yellow and red where it is not.
 *  Strokes on a canvas are the most expensive thing of the whole display, so it is drawn anew only when its line has moved by more than an eye can see, and never more than fifteen times a second. */
import { h } from './dom.ts';

const STEPS = 24, REACH = 220;
const mix = (a: number[], b: number[], t: number) => a.map((v, i) => Math.round(v + (b[i] - v) * t));
const WHITE = [255, 255, 255], YELLOW = [255, 210, 63], RED = [255, 70, 40];
const COLORS = Array.from({ length: STEPS + 1 }, (_, i) => {
  const t = i / STEPS;
  return `rgb(${mix(t < .5 ? WHITE : YELLOW, t < .5 ? YELLOW : RED, t < .5 ? t * 2 : t * 2 - 1).join()})`;
});

/** Canvas units per pixel. Whole numbers go into the canvas calls as they are, fractions would leave 7 KB of garbage a frame. */
const FINE = 32;
/** Shortest time between two drawings, ms, and how far a point of the line has to be from where it was drawn, in pixels. */
export const OFTEN = 80, MOVED = 0.7;
/** The dark bed under the line: half its width in units, and how dark it is in the middle. */
const BED = .32, DARK = .41;

export function createAhead() {
  const el = h('canvas', { class: 'ahead' }), g = el.getContext('2d')!;
  let w = 0, hgt = 0, dpr = 1, unit = 16, x0 = 0, y0 = 0, scale = 0, last = 0, xs = new Int32Array(64), ys = new Int32Array(64), drawn = -1e9, count = 0, wasX = new Int32Array(64), wasY = new Int32Array(64), wasTone = new Uint8Array(64);
  /** One soft dark spot. Laid down at every point of the road they make the bed, for a fifth of what strokes in five widths cost. */
  const soft = document.createElement('canvas'), dab = (): void => {
    const r = Math.max(2, Math.ceil(unit * BED * dpr)), b = soft.getContext('2d')!; soft.width = soft.height = 2 * r; const f = b.createRadialGradient(r, r, 0, r, r, r); for (let i = 0; i <= 8; i++) f.addColorStop(i / 8, `rgba(24,14,6,${Math.sqrt(1 - (i / 8) ** 2).toFixed(3)})`); b.fillStyle = f; b.fillRect(0, 0, 2 * r, 2 * r);
  };
  const size = new ResizeObserver(() => {
    dpr = Math.min(3, devicePixelRatio || 1); w = el.clientWidth; hgt = el.clientHeight; unit = hgt / 11; scale = 0; count = 0;
    el.width = Math.round(w * dpr); el.height = Math.round(hgt * dpr); if (w) dab();
  });
  size.observe(el);
  const wide = (v: number) => { g.lineWidth = Math.round(unit * v * FINE); };
  const spot = (r: number, color: string) => { g.fillStyle = color; g.beginPath(); g.arc(xs[0], ys[0], Math.round(unit * r * FINE), 0, 7); g.fill(); };

  return {
    el,
    /** Returns whether it has drawn. */
    draw(road: Float32Array, heat: Float32Array, now: number): boolean {
      const n = road.length >> 1;
      if (!w || n < 2 || now - drawn < OFTEN && now >= drawn) return false;
      // the picture of the road slides and shrinks gently so that hairpins stay inside, the rider's dot goes with it
      let minX = 0, maxX = 0, minY = 0, maxY = 0;
      for (let i = 0; i < n; i++) { const x = road[2 * i], y = road[2 * i + 1]; if (x < minX) minX = x; if (x > maxX) maxX = x; if (y < minY) minY = y; if (y > maxY) maxY = y; }
      const pad = unit * .6, fit = Math.min((hgt - 2 * pad) / Math.max(REACH, maxY - minY), (w - 2 * pad) / Math.max(1, maxX - minX));
      const wantX = Math.min(w - pad - maxX * fit, Math.max(pad - minX * fit, w * .62)), wantY = hgt - pad + minY * fit;
      const k = scale ? 1 - Math.exp(-Math.min(.1, (now - last) / 1000) * 3.5) : 1;
      last = now; scale += (fit - scale) * k; x0 += (wantX - x0) * k; y0 += (wantY - y0) * k;
      if (xs.length < n) { xs = new Int32Array(n); ys = new Int32Array(n); wasX = new Int32Array(n); wasY = new Int32Array(n); wasTone = new Uint8Array(n); count = 0; }
      for (let i = 0; i < n; i++) { xs[i] = Math.round((x0 + road[2 * i] * scale) * FINE); ys[i] = Math.round((y0 - road[2 * i + 1] * scale) * FINE); }
      let same = count === n; const far = MOVED * FINE; for (let i = 0; i < n && same; i++) same = Math.abs(xs[i] - wasX[i]) < far && Math.abs(ys[i] - wasY[i]) < far && wasTone[i] === tone(heat[i]);
      if (same) return false;
      drawn = now; count = n; for (let i = 0; i < n; i++) { wasX[i] = xs[i]; wasY[i] = ys[i]; wasTone[i] = tone(heat[i]); }

      g.setTransform(dpr / FINE, 0, 0, dpr / FINE, 0, 0);
      g.clearRect(0, 0, (w + 1) * FINE, (hgt + 1) * FINE);
      // a soft dark bed first, so that white holds on a white sky. It ends before the line does, like the line it fades
      const half = soft.width / dpr / 2, step = Math.hypot(xs[1] - xs[0], ys[1] - ys[0]) / FINE, dark = 1 - (1 - DARK) ** (2 * step / (Math.PI * half)), r = Math.round(half * FINE);
      for (let i = 0; i < n * .97; i++) { const left = (.97 - i / n) / .22; g.globalAlpha = left < 1 ? dark * left : dark; g.drawImage(soft, xs[i] - r, ys[i] - r, 2 * r, 2 * r); }
      g.lineCap = 'round'; g.lineJoin = 'bevel';                  // the points lie so close together that nobody sees a corner
      // then runs of one colour, thinner and fainter with distance like a real road
      for (let i = 0; i < n - 1;) {
        const c = tone(heat[i]), part = i * 6 / n | 0, from = i;
        g.beginPath(); g.moveTo(xs[i], ys[i]);
        do { i++; g.lineTo(xs[i], ys[i]); } while (i < n - 1 && tone(heat[i]) === c && (i * 6 / n | 0) === part);
        const far = (from + i) / 2 / n;
        wide(.21 - .09 * far); g.globalAlpha = far < .7 ? 1 : 1 - (far - .7) * 2; g.strokeStyle = COLORS[c];
        g.stroke();
      }
      g.globalAlpha = 1;
      spot(.4, 'rgba(24,14,6,.35)'); spot(.28, '#fff'); return true;
    },
    dispose: () => size.disconnect(),
  };
}
const tone = (heat: number) => heat > 0 ? Math.min(STEPS, Math.round(heat * STEPS)) : 0;
