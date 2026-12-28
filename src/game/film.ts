/** The title film: a small pack of riders and some traffic, cut from the title shots, running for as long as the title is open. */
import type { BotView, CameraPose, CarView, Ground, Track } from './types.ts';
import { RiderFlags } from '../net/types.ts';
import { createBots, newNetState } from './bots.ts';
import { PACK, titleShots, type TitleShot, type WorldShot } from './camera.ts';
import { createLens, createManners } from './manners.ts';
import { smooth } from './math.ts';
import { asRoad } from './track.ts';
import { createTraffic } from './traffic.ts';

export interface Film {
  readonly pose: CameraPose;
  readonly riders: readonly BotView[];
  readonly cars: readonly CarView[];
  readonly shot: TitleShot;
  /** Index in `riders` of the one the camera is with. */
  readonly star: number;
  /** The last update began a new shot: drop motion blur and temporal history for this frame. */
  readonly cut: boolean;
  /** 0 black .. 1 clear: a short dip around every cut. */
  readonly light: number;
  update(dt: number): CameraPose;
  /** Straight to another shot. */
  skip(): void;
}

/** Seconds of a dip, and in how many seconds it is looked where the lens is going. */
const DIP = 0.4, H = 0.05;

export function createFilm(given: Track, ground: Ground, seed = 5, shots?: readonly WorldShot[] | null): Film {
  const track = asRoad(given), list = titleShots(track, shots, ground), bots = createBots(track, seed, PACK.length), traffic = createTraffic(track, seed, 1), manners = createManners(track, traffic), lens = createLens(track, traffic), states = bots.views.map(b => b.state);
  const order = bots.views.map((_, i) => i).sort((a, b) => bots.views[b].skill - bots.views[a].skill), from = order.map(() => 0);
  const q = { index: -1, t: 0, clock: 26_000, fresh: true, cut: true, light: 0, star: order[2] };
  const pose: CameraPose = { x: 0, y: 0, z: 0, tx: 0, ty: 0, tz: 1, roll: 0, fov: 1, focus: 5, aperture: 0 }, next = { ...pose }, later = newNetState(), at = { s: 0, d: 0 };

  function begin(): void {
    q.index = (q.index + 1) % list.length; q.t = 0; q.fresh = true;
    order.forEach((bot, place) => { from[bot] = bots.clockAt(bot, Math.max(1, list[q.index].s + PACK[place])); });
  }
  begin();
  return {
    pose, riders: bots.views, cars: traffic.cars,
    get shot() { return list[q.index]; }, get star() { return q.star; }, get cut() { return q.cut; }, get light() { return q.light; },
    update(dt) {
      q.t += Math.min(dt, 0.25); q.clock += Math.min(dt, 0.25) * 1000;
      if (q.t >= list[q.index].seconds) begin();
      q.cut = q.fresh; q.fresh = false;
      bots.more(4); for (let i = 0; i < from.length; i++) bots.at(i, from[i] + q.t * 1000, bots.views[i].state);
      traffic.sample(q.clock); manners.give(states, q.clock);
      q.light = smooth(0, DIP, q.t) * (1 - smooth(list[q.index].seconds - DIP, list[q.index].seconds, q.t));
      const star = states[q.star], shot = list[q.index]; shot.pose(q.t, star, pose);
      // Only what comes near the lens itself counts, and it goes aside on its own side of a car: most of these cameras stand far from the riders, some of them across the road
      shot.pose(q.t + H, Object.assign(later, star, { x: star.x + star.vx * H, y: star.y + star.vy * H, z: star.z + star.vz * H, s: star.s + Math.hypot(star.vx, star.vz) * H }), next); track.projectTo(pose.x, pose.z, star.s, at);
      const by = lens.aside(q.clock, q.cut ? 9 : dt, { x: pose.x, y: pose.y, z: pose.z, vx: (next.x - pose.x) / H, vz: (next.z - pose.z) / H, s: at.s, flags: RiderFlags.Crashed }, pose.x, pose.y, pose.z); pose.x += by.x; pose.z += by.z; return pose;
    },
    skip: begin,
  };
}
