/** The tracks the tests run on: always the made-up one, and the real one as soon as it has been generated. */
import { existsSync, readFileSync } from 'node:fs';
import type { Ground, TrackData } from '../../src/game/types.ts';
import { collectObstacles, type InstanceData, type Solid } from '../../src/game/obstacles.ts';
import { createTrack, type Road } from '../../src/game/track.ts';
import { syntheticGround, syntheticTrack } from './synthetic.ts';

function read<T>(name: string): T | null {
  const file = new URL(`../../public/assets/world/${name}`, import.meta.url);
  try { return existsSync(file) ? JSON.parse(readFileSync(file, 'utf8')) as T : null; } catch { return null; }                          // being written right now
}
function load(): Road | null {
  const d = read<TrackData>('track.json'); return d && d.count > 1000 && d.cols.x.length === d.count ? createTrack(d) : null;
}
function stand(track: Road | null): Solid[] {
  const d = track && read<InstanceData>('instances.json'); return d ? collectObstacles(d, d.types, track) : [];
}
export const made = createTrack(syntheticTrack()), madeGround = syntheticGround(made);
export const real = load(), realGround: Ground | null = real && syntheticGround(real);
/** Points on the edge of a solid thing, as seen from above. */
export function outlineOf(o: Solid): [number, number][] {
  const b = o.box, out: [number, number][] = [];
  for (let i = -4; i <= 4; i++) for (const s of [-1, 1]) {
    if (!b) { const a = (i / 4 + s / 9) * Math.PI; out.push([o.x + Math.cos(a) * o.r, o.z + Math.sin(a) * o.r]); continue; }
    for (const [u, v] of [[i / 4, s], [s, i / 4]]) out.push([o.x + u * b.hx * b.ux - v * b.hz * b.uz, o.z + u * b.hx * b.uz + v * b.hz * b.ux]);
  }
  return out;
}
/** Everything solid beside the real road, empty until it has been placed. */
export const realThings = stand(real);
export const worlds: [string, Road, Ground][] = [['made-up track', made, madeGround], ...(real ? [['real track', real, realGround!] as [string, Road, Ground]] : [])];
