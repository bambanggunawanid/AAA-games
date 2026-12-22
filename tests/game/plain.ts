/** Plain roads for single experiments: a straight or a steady bend on an even slope. */
import type { Controls, GameEvent, Ground, Obstacle, TrackData } from '../../src/game/types.ts';
import { createHazards } from '../../src/game/obstacles.ts';
import { createRider } from '../../src/game/rider.ts';
import { createTrack } from '../../src/game/track.ts';
import { DT } from '../../src/game/tuning.ts';
import { syntheticGround } from './synthetic.ts';

export interface Plain { grade?: number; kappa?: (s: number) => number; flags?: (s: number) => number; climb?: (s: number) => number; count?: number }
export function plainData({ grade = 0.09, kappa = () => 0, flags = () => 0, climb = () => 0, count = 1600 }: Plain = {}): TrackData {
  const cols: TrackData['cols'] = { x: [], y: [], z: [], hwl: [], hwr: [], bank: [], line: [], vmax: [], flags: [] }, c = Math.sqrt(1 - grade * grade);
  let x = 0, z = -600, yaw = 0;
  for (let i = 0; i < count; i++) {
    cols.x.push(+x.toFixed(4)); cols.z.push(+z.toFixed(4)); cols.y.push(+(200 - grade * i + climb(i)).toFixed(4));
    const k = kappa(i + 0.5), mid = yaw - k * c / 2; x += Math.sin(mid) * c; z += Math.cos(mid) * c; yaw -= k * c;
    cols.hwl.push(3.9); cols.hwr.push(3.9); cols.bank.push(0); cols.line.push(1.7); cols.vmax.push(30); cols.flags.push(flags(i));
  }
  return { version: 1, step: 1, count, start: 30, finish: count - 170, sections: [{ name: 'Plain', s0: 0, s1: count }], cols, bridge: { s0: 0, s1: 0, x: 0, y: 0, z: 0, yaw: 0, pitch: 0 } };
}

export const still: Controls = { steer: 0, tuck: false, brake: false, slide: false };
export const act = (c: Partial<Controls>): Controls => ({ ...still, ...c });

/** One rider on a plain road, driven step by step. */
export function lab(p: Plain = {}, o: { s?: number; d?: number; v?: number; assist?: number; obstacles?: Obstacle[]; ground?: Ground } = {}) {
  const track = createTrack(plainData(p)), events: GameEvent[] = [], slides: { metres: number; angle: number; clean: boolean }[] = [], airs: number[] = [];
  const rider = createRider(track, o.ground ?? syntheticGround(track), createHazards(o.obstacles ?? []), o.assist ?? 0, {
    emit: e => events.push(e), slideEnd: (metres, angle, clean) => slides.push({ metres, angle: angle * 180 / Math.PI, clean }), air: s => airs.push(s),
  });
  rider.place(o.s ?? 100, o.d ?? 1.7, o.v ?? 20);
  /** Rides for `seconds`; `until` may end it early. Returns the time that passed. */
  const run = (seconds: number, c: Partial<Controls> | ((t: number) => Partial<Controls>) = {}, until?: () => boolean, shelter = 0) => {
    const n = Math.round(seconds / DT);
    for (let i = 0; i < n; i++) { rider.step(act(typeof c === 'function' ? c(i * DT) : c), shelter); if (until?.()) return (i + 1) * DT; }
    return n * DT;
  };
  run(2 * DT);
  return { track, rider, st: rider.st, q: rider.q, events, slides, airs, run };
}
