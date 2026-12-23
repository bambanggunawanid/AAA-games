/** Teaches the controls while riding, and what a fight asks for: each line appears where it helps and goes for good once it has been done a few times. */
import type { Controls } from '../game/types.ts';
import type { Device } from '../game/input.ts';

type Lesson = 'steer' | 'tuck' | 'slide' | 'tap' | Fighting;
type Fighting = 'skill' | 'crate' | 'rocket' | 'shove' | 'bolt' | 'jets';
const TEXT: Record<Lesson, Record<Device, string>> = {
  steer: { keys: 'Steer with \u2190 and \u2192', pad: 'Steer with the left stick', touch: 'Drag your left thumb to steer' },
  tuck: { keys: 'Hold \u2191 to tuck and go faster', pad: 'Hold the right trigger to tuck and go faster', touch: 'Hold tuck to go faster' },
  slide: { keys: 'Too fast for this bend. Hold space to slide', pad: 'Too fast for this bend. Hold A to slide', touch: 'Too fast for this bend. Hold slide' },
  tap: { keys: 'Tap space in a bend to tighten your line', pad: 'Tap A in a bend to tighten your line', touch: 'Tap slide in a bend to tighten your line' },
  bolt: { keys: 'Plasma. Swerve and it misses', pad: 'Plasma. Swerve and it misses', touch: 'Plasma. Swerve and it misses' },
  rocket: { keys: 'Locked. Press X to fire', pad: 'Locked. Press LB to fire', touch: 'Locked. Tap rocket' },
  skill: { keys: 'The ring is full. Press E for your skill', pad: 'The ring is full. Press B for your skill', touch: 'The ring is full. Tap it for your skill' },
  crate: { keys: 'Ride through the orange crate for rockets', pad: 'Ride through the orange crate for rockets', touch: 'Ride through the orange crate for rockets' },
  shove: { keys: 'Press Q to shove whoever rides beside you', pad: 'Press X to shove whoever rides beside you', touch: 'Tap shove when somebody rides beside you' },
  jets: { keys: 'The jets burn while you hold \u2191 and refill when you stand up', pad: 'The jets burn while you hold the right trigger and refill when you stand up', touch: 'The jets burn while you hold tuck and refill when you stand up' },
};
const ENOUGH = 3, FIGHT: readonly Fighting[] = ['bolt', 'rocket', 'skill', 'crate', 'jets', 'shove'];
/** What of a fight is going on around the rider. */
export interface Scuffle { energy: number; ammo: number; locked: boolean; crate: boolean; beside: boolean; bolt: boolean; fuel: number }

export interface CoachView { clock: number; speed: number; controls: Controls; worst: number; bend: number; lying: boolean; done: boolean; device: Device; fight?: Scuffle | null }
export function createCoach(learned: Record<string, number>, save: () => void) {
  let now: Lesson | null = null, shown = 0, rest = 0, straight = 0, steering = 0, tucking = 0, sliding = 0, burning = 0, was: Scuffle | null = null;
  /** Seconds for which a line of the fight stays away after it has stood there for a while. A bolt and a locked target cannot wait. */
  const quiet = new Map<Lesson, number>();
  const knows = (l: Lesson) => (learned[l] ?? 0) >= ENOUGH, did = (l: Lesson) => { if (knows(l)) return; learned[l] = (learned[l] ?? 0) + 1; save(); if (now === l) { now = null; rest = 1.2; } };
  return {
    reset() { now = null; shown = rest = straight = burning = 0; was = null; quiet.clear(); },
    update(dt: number, v: CoachView): string {
      // what the rider already does counts, whether a line asked for it or not
      const c = v.controls; steering = Math.abs(c.steer) > 0.3 ? steering + dt : steering; if (steering > 1.5) { steering = 0; did('steer'); }
      tucking = c.tuck && v.speed > 7 ? tucking + dt : 0; if (tucking > 1.2) { tucking = -6; did('tuck'); }
      if (c.slide && v.speed > 6) sliding += dt; else { if (sliding > 0.35) did('slide'); else if (sliding > 0.02 && v.bend > 0.012) did('tap'); sliding = 0; }
      const f = v.fight ?? null; if (f && was) { if (was.energy >= 1 && f.energy < 0.5) did('skill'); if (f.ammo < was.ammo) did('rocket'); if (f.ammo > was.ammo) did('crate'); if (was.bolt && !f.bolt) did('bolt'); if (c.shove && f.beside) did('shove'); burning = f.fuel >= 0 && f.fuel < was.fuel ? burning + dt : burning; if (burning > 1.5) { burning = -1; did('jets'); } }
      was = f && { ...f }; for (const [l, t] of quiet) if (t > dt) quiet.set(l, t - dt); else quiet.delete(l);
      const calls = (l: Fighting) => !!f && !knows(l) && !quiet.has(l) && (l === 'bolt' ? f.bolt : l === 'rocket' ? f.locked : l === 'skill' ? f.energy >= 1 : l === 'crate' ? f.crate && f.ammo === 0 : l === 'jets' ? f.fuel > 0.9 && v.speed > 7 && v.clock > 6000 : f.beside);
      if (v.lying || v.done) { now = null; return ''; }
      straight = v.worst < 0.12 && v.bend < 0.006 ? straight + dt : 0; rest -= dt;
      const wants = (l: Lesson) => !knows(l) && (l === 'steer' ? v.clock > 1500 : l === 'slide' ? v.worst > 0.5 && v.speed > 9 : l === 'tuck' ? straight > 0.8 && v.speed > 7.5 && !c.tuck : knows('slide') && v.bend > 0.014 && v.worst < 0.4 && v.speed > 10);
      if (now && ((shown += dt) > 5 || (now === 'slide' && v.worst < 0.2 && shown > 1.4))) { if (FIGHT.includes(now as Fighting) && now !== 'bolt' && now !== 'rocket') quiet.set(now, 15); now = null; rest = 2.5; }
      if ((!now || (now !== 'slide' && wants('slide'))) && (rest <= 0 || wants('slide'))) { const next = (['slide', 'steer', 'tuck', 'tap'] as const).find(wants); if (next && next !== now) { now = next; shown = 0; } }
      // what the fight asks for cannot wait, but it never talks over a bend that comes too fast
      const call = now === 'slide' ? undefined : FIGHT.find(calls); if (call && call !== now && !(now && FIGHT.indexOf(now as Fighting) >= 0 && shown < 1.2)) { now = call; shown = 0; } else if (now && FIGHT.includes(now as Fighting) && !calls(now as Fighting) && shown > 1.2) { now = null; rest = 0.6; }
      return now ? TEXT[now][v.device] : '';
    },
  };
}
