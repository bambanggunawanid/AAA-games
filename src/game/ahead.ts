/** The road ahead as a flat line for the display, with a warning where the rider would arrive too fast (HudModel.road and roadHeat). */
import type { Track } from './types.ts';
import { clamp, smooth } from './math.ts';
import { ridingLine } from './line.ts';
import { asRoad, newSample } from './track.ts';

export interface RoadView {
  readonly road: Float32Array;                 // x0, y0, x1, y1, ... metres, x right, y ahead
  readonly heat: Float32Array;                 // 0..1
  /** Highest warning on the line: above about 0.5 it is time to slide. */
  readonly worst: number;
  update(rider: { s: number; speed: number }): void;
}

/** Slowing down that a held slide gives with a little in hand, m/s2. */
const SLIDE = 4.4;

export function createRoadView(given: Track, metres = 220, points = 56): RoadView {
  const track = asRoad(given), line = ridingLine(track), road = new Float32Array(points * 2), heat = new Float32Array(points), a = newSample(), b = newSample(), step = metres / (points - 1);
  let worst = 0;
  return {
    road, heat, get worst() { return worst; },
    update({ s, speed }) {
      track.at(s, a); track.at(s + 14, b);                     // points up the screen along the next few metres, whichever way the rider looks
      let fx = a.tx + b.tx, fz = a.tz + b.tz; const l = Math.hypot(fx, fz) || 1; fx /= l; fz /= l;
      worst = 0;
      for (let i = 0; i < points; i++) {
        const q = s + i * step; track.at(q, b);
        const dx = b.x - a.x, dz = b.z - a.z;
        road[i * 2] = dz * fx - dx * fz; road[i * 2 + 1] = dx * fx + dz * fz;
        let own = 40; for (let k = 0; k < step; k++) own = Math.min(own, line.v[clamp(Math.round(q + k), 0, line.v.length - 1)]);
        heat[i] = smooth(0.88, 1.08, speed / Math.sqrt(own * own + 2 * SLIDE * i * step));
        if (heat[i] > worst) worst = heat[i];
      }
    },
  };
}
