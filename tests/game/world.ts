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
/** Everything solid beside the real road, empty until it has been placed. */
export const realThings = stand(real);
export const worlds: [string, Road, Ground][] = [['made-up track', made, madeGround], ...(real ? [['real track', real, realGround!] as [string, Road, Ground]] : [])];
