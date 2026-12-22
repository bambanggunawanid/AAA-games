/** Places where riders stand: the grid before the start and the parking lot after the finish. */
import type { Road } from './track.ts';

/** Slot 0 is the front row on the right. Rows of two, four metres apart. */
export function gridSpot(track: Road, slot: number): { s: number; d: number } {
  const right = slot % 2 === 0;
  return { s: Math.max(1, track.start - 1 - 4 * (slot >> 1) - (right ? 0 : 0.8)), d: right ? 1.9 : -1.5 };
}

/** Who comes down first rolls farthest, so nobody has to pass those who already stand. Rivals do not know where the people are,
 *  so they keep to the left half of the lane, and the people, a few metres farther on, to the right. */
export const parkSpot = (track: Road, arrival: number, bot: boolean) => ({
  s: Math.min(track.length - 14, track.finish + 104) - (bot ? 10 : 0) - 2.4 * (arrival % 14), d: (bot ? 0.5 : 2.75) + (arrival % 2 ? 1.05 : 0),
});
