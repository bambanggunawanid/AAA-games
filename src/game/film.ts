/** The title film: a small pack of riders and some traffic, cut from the title shots, running for as long as the title is open. */
import type { BotView, CameraPose, CarView, Ground, Track } from './types.ts';
import { createBots } from './bots.ts';
import { titleShots, type TitleShot, type WorldShot } from './camera.ts';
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

/** Metres between the riders of the pack, from the front to the back; the quicker ones ride in front, so they never bunch up. */
const PACK = [21, 9.5, 0, -8, -19];
const DIP = 0.4;

export function createFilm(given: Track, ground: Ground, seed = 5, shots?: readonly WorldShot[] | null): Film {
  const track = asRoad(given), list = titleShots(track, shots, ground), bots = createBots(track, seed, PACK.length), traffic = createTraffic(track, seed, 1);
  const order = bots.views.map((_, i) => i).sort((a, b) => bots.views[b].skill - bots.views[a].skill), from = order.map(() => 0);
  const q = { index: -1, t: 0, clock: 26_000, fresh: true, cut: true, light: 0, star: order[2] };
  const pose: CameraPose = { x: 0, y: 0, z: 0, tx: 0, ty: 0, tz: 1, roll: 0, fov: 1, focus: 5, aperture: 0 };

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
      for (let i = 0; i < from.length; i++) bots.at(i, from[i] + q.t * 1000, bots.views[i].state);
      traffic.sample(q.clock);
      q.light = smooth(0, DIP, q.t) * (1 - smooth(list[q.index].seconds - DIP, list[q.index].seconds, q.t));
      return list[q.index].pose(q.t, bots.views[q.star].state, pose);
    },
    skip: begin,
  };
}
