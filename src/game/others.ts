/** Other players on this screen: never inside a car, and with a body of their own as soon as they say that they are down. session.ts does this for somebody who rides,
 *  createWatch() for somebody who only looks on. */
import { RiderFlags, type RiderNetState } from '../net/types.ts';
import type { CarView, GameEvent, Ground, OtherRider, SessionOptions, Track } from './types.ts';
import { MIDDLE } from './fall.ts';
import { createFalls, tell, toldBlow, type Down, type Falls } from './fallen.ts';
import { createManners, type Manners, type Passing } from './manners.ts';
import type { Things } from './place.ts';
import { gearFor, type GearId } from './roster.ts';
import { asRoad } from './track.ts';
import { createTraffic } from './traffic.ts';
import { G, STEP_MS } from './tuning.ts';

/** Farther than this from whoever looks nobody gets a body of his own, m, and farther than the second one it is reckoned with half the care. */
const SEEN = 250, NEAR = 60;
export const careFor = (metres: number): number => (metres > NEAR ? 2 : 4);
/** So long after the last news of somebody who is down his body still goes where they say he is, ms. Then nobody knows any more, and it falls by itself. If he turns out to be farther away than this
 *  when they come again, m, he falls anew over there: a body is never dragged down the road. */
const HUSH = 250, APART = 4;

/** What is said about somebody who is down: he is where his body is. */
export function laid(o: RiderNetState, d: Down): RiderNetState {
  const [x, y, z] = d.fall.mid, high = d.fall.high; o.x = x; o.y = y - high + Math.max(0, high - MIDDLE); o.z = z; [o.vx, o.vy, o.vz] = d.fall.vel; o.lean = o.crouch = o.board = o.slide = 0; o.flags = o.flags & ~(RiderFlags.Gone | RiderFlags.Struck) | RiderFlags.Crashed; return o;
}

export function createOthers(falls: Falls, manners: Pick<Manners, 'beside'>, o: Pick<SessionOptions, 'whoOf' | 'gearOf'>) {
  /** Race clock of the latest news of each, and when they came. */
  const news = new Map<string, { t: number; at: number }>(), whoOf = (id: string) => o.whoOf?.(id) ?? 0;
  return {
    /** One step for another player, to the race clock `now`; the picture is made for `ago` seconds earlier. Whoever says that he is down falls here, too: out of the pose in which he was drawn, among the
     *  same cars, and led to where he says he is. What he said last counts, not what is drawn between two of his messages: that melts a wrong guess away, and a body does so by itself. */
    step(p: OtherRider, now: number, ago: number, eye: { x: number; z: number }, emit: (e: GameEvent) => void): void {
      const st = p.state, d = falls.of(p.id); if (!(st.flags & RiderFlags.Crashed)) { if (d) falls.end(p.id); return; }
      const far = Math.hypot(st.x - eye.x, st.z - eye.z), who = whoOf(p.id), gear = o.gearOf?.(p.id) ?? gearFor(who, 0), said = p.news && p.news.flags & RiderFlags.Crashed && Math.abs(now - p.news.t) < 600 ? p.news : st, { x, y, z, vx, vy, vz } = said;
      let last = news.get(p.id); if (!last) news.set(p.id, last = { t: NaN, at: -1e9 }); const fresh = !p.news || p.news.t !== last.t, hush = fresh && now - last.at > HUSH; if (fresh) { last.at = now; last.t = p.news?.t ?? NaN; }
      const begin = (at: RiderNetState) => falls.begin(p.id, { who, gear, ...manners.beside(p.id, at, gear, now, who) }, now, toldBlow([vx, vy, vz], Math.round(st.t)));
      if (!d) { if (far < SEEN) begin(st); return; } if (hush && Math.hypot(x - d.fall.mid[0], z - d.fall.mid[2]) > APART) { begin(said); return; }
      const t = said === st ? ago : Math.min(0.25, (now - said.t) / 1000), flies = vy !== 0 && t > 0 && y > d.fall.body.floor(x, z) + 0.05, drop = flies ? G * t : 0;
      d.fall.least = careFor(far); if (now - last.at < HUSH) d.fall.lead(x + vx * t, y + (vy - drop / 2) * t, z + vz * t, vx, vy - drop, vz); d.fall.step(now); tell(d, now, emit);
    },
    /** How he is drawn at race clock `ms`: never inside a car, whatever the network says, and where his body is while he is down. */
    drawn(p: OtherRider, gear: GearId, ms: number): RiderNetState { const d = falls.of(p.id); return d ? laid({ ...p.state }, d) : manners.beside(p.id, p.state, gear, ms, whoOf(p.id)); },
    /** Whoever has left does not lie there any more. `rivals` are looked after elsewhere. */
    only(people: readonly OtherRider[], rivals: readonly { id: string }[] = []): void { for (const d of falls.all()) if (d.id !== 'me' && !rivals.some(b => b.id === d.id) && !people.some(p => p.id === d.id)) falls.end(d.id); },
    clear(): void { news.clear(); },
  };
}

/** A race as somebody sees it who does not ride in it: its cars, and the riders beside them, thrown by them, lying on the road. */
export interface Watch {
  readonly cars: readonly CarView[]; readonly traffic: Passing;
  /** Goes on to this race clock. Returns what is to be heard and seen of falls; the list is used again. */
  update(clock: number, people: readonly OtherRider[]): readonly GameEvent[];
  drawn(p: OtherRider, gear: GearId): RiderNetState;
  fallen(id: string): Down | null;
}
export function createWatch(given: Track, ground: Ground, hazards: Things, o: Pick<SessionOptions, 'seed' | 'traffic' | 'shapes' | 'figure' | 'whoOf' | 'gearOf'>): Watch {
  const track = asRoad(given), traffic = createTraffic(track, o.seed, o.traffic), manners = createManners(track, traffic), falls = createFalls(track, ground, hazards, { cars: traffic, shapes: o.shapes, figure: o.figure }), others = createOthers(falls, manners, o), events: GameEvent[] = [];
  let n = NaN, at = 0; const emit = (e: GameEvent) => { events.push(e); };
  return {
    cars: traffic.cars, traffic, fallen: falls.of, drawn: (p, gear) => others.drawn(p, gear, at),
    update(clock, people) {
      events.length = 0; at = clock; const goal = Math.ceil(clock / STEP_MS - 1e-6); if (!(goal >= n && goal - n < 120)) { n = goal - 1; falls.clear(); others.clear(); }          // just sat down, or looked away for a while
      // the camera is with whoever leads
      const eye = people.reduce((a, p) => (p.state.s > a.s ? p.state : a), people[0]?.state ?? { x: 0, z: 0, s: 0 });
      while (n < goal) { n++; for (const p of people) others.step(p, n * STEP_MS, (n * STEP_MS - clock) / 1000, eye, emit); }
      falls.show(1 - (n * STEP_MS - clock) / STEP_MS); others.only(people); traffic.sample(clock); return events;
    },
  };
}
