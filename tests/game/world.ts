/** The tracks the tests run on: always the made-up one, and the real one as soon as it has been generated. */
import { existsSync, readFileSync } from 'node:fs';
import type { Ground, TrackData } from '../../src/game/types.ts';
import { createTrack, type Road } from '../../src/game/track.ts';
import { syntheticGround, syntheticTrack } from './synthetic.ts';

const file = new URL('../../public/assets/world/track.json', import.meta.url);
function load(): Road | null {
  if (!existsSync(file)) return null;
  try { const d = JSON.parse(readFileSync(file, 'utf8')) as TrackData; return d.count > 1000 && d.cols.x.length === d.count ? createTrack(d) : null; } catch { return null; }      // being written right now
}
export const made = createTrack(syntheticTrack()), madeGround = syntheticGround(made);
export const real = load(), realGround: Ground | null = real && syntheticGround(real);
export const worlds: [string, Road, Ground][] = [['made-up track', made, madeGround], ...(real ? [['real track', real, realGround!] as [string, Road, Ground]] : [])];
