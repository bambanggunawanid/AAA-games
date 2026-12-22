/** Teaches the four controls while riding: each line appears where it helps and goes for good once it has been done a few times. */
import type { Controls } from '../game/types.ts';
import type { Device } from '../game/input.ts';

type Lesson = 'steer' | 'tuck' | 'slide' | 'tap';
const TEXT: Record<Lesson, Record<Device, string>> = {
  steer: { keys: 'Steer with \u2190 and \u2192', pad: 'Steer with the left stick', touch: 'Drag your left thumb to steer' },
  tuck: { keys: 'Hold \u2191 to tuck and go faster', pad: 'Hold the right trigger to tuck and go faster', touch: 'Hold tuck to go faster' },
  slide: { keys: 'Too fast for this bend. Hold space to slide', pad: 'Too fast for this bend. Hold A to slide', touch: 'Too fast for this bend. Hold slide' },
  tap: { keys: 'Tap space in a bend to tighten your line', pad: 'Tap A in a bend to tighten your line', touch: 'Tap slide in a bend to tighten your line' },
};
const ENOUGH = 3;

export interface CoachView { clock: number; speed: number; controls: Controls; worst: number; bend: number; lying: boolean; done: boolean; device: Device }
export function createCoach(learned: Record<string, number>, save: () => void) {
  let now: Lesson | null = null, shown = 0, rest = 0, straight = 0, steering = 0, tucking = 0, sliding = 0;
  const knows = (l: Lesson) => (learned[l] ?? 0) >= ENOUGH, did = (l: Lesson) => { if (knows(l)) return; learned[l] = (learned[l] ?? 0) + 1; save(); if (now === l) { now = null; rest = 1.2; } };
  return {
    reset() { now = null; shown = rest = straight = 0; },
    update(dt: number, v: CoachView): string {
      // what the rider already does counts, whether a line asked for it or not
      const c = v.controls; steering = Math.abs(c.steer) > 0.3 ? steering + dt : steering; if (steering > 1.5) { steering = 0; did('steer'); }
      tucking = c.tuck && v.speed > 7 ? tucking + dt : 0; if (tucking > 1.2) { tucking = -6; did('tuck'); }
      if (c.slide && v.speed > 6) sliding += dt; else { if (sliding > 0.35) did('slide'); else if (sliding > 0.02 && v.bend > 0.012) did('tap'); sliding = 0; }
      if (v.lying || v.done) { now = null; return ''; }
      straight = v.worst < 0.12 && v.bend < 0.006 ? straight + dt : 0; rest -= dt;
      const wants = (l: Lesson) => !knows(l) && (l === 'steer' ? v.clock > 1500 : l === 'slide' ? v.worst > 0.5 && v.speed > 9 : l === 'tuck' ? straight > 0.8 && v.speed > 7.5 && !c.tuck : knows('slide') && v.bend > 0.014 && v.worst < 0.4 && v.speed > 10);
      if (now && ((shown += dt) > 5 || (now === 'slide' && v.worst < 0.2 && shown > 1.4))) { now = null; rest = 2.5; }
      if ((!now || (now !== 'slide' && wants('slide'))) && (rest <= 0 || wants('slide'))) { const next = (['slide', 'steer', 'tuck', 'tap'] as const).find(wants); if (next && next !== now) { now = next; shown = 0; } }
      return now ? TEXT[now][v.device] : '';
    },
  };
}
