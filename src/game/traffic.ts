/** Cars that drive up the road in the other lane. Where every car is follows from seed and race clock alone, so all clients agree. */
import type { CarView } from './types.ts';
import { clamp, noise, random } from './math.ts';
import { newSample, type Road } from './track.ts';

export const CAR = { halfLength: 2.45, halfWidth: 0.925, lane: -2, wheel: 0.34, wheelbase: 2.75 };

const TINTS: Record<CarView['kind'], number[]> = {
  wagon: [0xc7a878, 0xb99a6c, 0xcdb48c], van: [0xe6dfcc, 0x9fb4ae, 0xd3a24a, 0xc9c4b6], pickup: [0x8c3b2c, 0x55708a, 0x6f7a55, 0xd6d0c0, 0x3f4a50],
};
/** Seconds between cars, shortest and longest, by density. */
const GAPS = [[0, 0], [27, 52], [12, 23]] as const;
const TICK = 0.25;

interface Car { id: number; kind: CarView['kind']; tint: number; t0: number; pace: number; seed: number; stay: number }

/** Conventions of CarView: rotate by Ry(yaw) * Rx(-pitch) * Rz(roll) in a model whose front is +Z. Pitch is nose up, roll is right side down,
 *  `steer` turns the front wheels about +Y (positive = to the left), `wheel` spins them about +X. */
export interface Traffic {
  readonly cars: readonly CarView[];
  /** Moves every car to race clock `ms`; those for which `hide` says so are left out of the list. */
  sample(ms: number, hide?: (i: number) => boolean): void;
  /** Cheap: distance along the road of car i at `ms`, or -1 while it is not on the road. */
  where(i: number, ms: number): number;
  readonly count: number;
  pose(i: number, ms: number, out: CarView): boolean;
}

export const newCar = (): CarView => ({ id: 0, kind: 'wagon', tint: 0, x: 0, y: 0, z: 0, yaw: 0, pitch: 0, roll: 0, s: 0, d: 0, speed: 0, steer: 0, wheel: 0 });

export function createTraffic(track: Road, seed: number, density: 0 | 1 | 2): Traffic {
  const L = track.length, n = Math.floor(L) + 1;
  // common speed profile, driven from the bottom (s = L) to the top: slow in hairpins, soft on the pedals
  const v = new Float64Array(n);
  for (let s = 0; s < n; s++) v[s] = Math.min(13.2, Math.sqrt(2.5 / Math.max(1e-4, Math.abs(track.kappaAt(s)))));
  v[n - 1] = 6;
  for (let s = n - 2; s >= 0; s--) v[s] = Math.min(v[s], Math.sqrt(v[s + 1] ** 2 + 2 * 1.1));          // speeding up, driving toward smaller s
  for (let s = 1; s < n; s++) v[s] = Math.min(v[s], Math.sqrt(v[s - 1] ** 2 + 2 * 1.5));                // braking before a bend
  // place on the road by driving time of the common profile
  const at: number[] = [L]; let left = L;
  while (left > 0) {
    for (let k = 0; k < 5; k++) { const s = clamp(left, 0, n - 1), i = Math.min(s | 0, n - 2); left -= (v[i] + (v[i + 1] - v[i]) * (s - i)) * TICK / 5; }
    at.push(Math.max(0, left));
  }
  const S = Float64Array.from(at), total = (S.length - 1) * TICK;
  const rolled = new Float64Array(n);                                                                   // metres of lane, for the wheels
  for (let s = n - 2; s >= 0; s--) rolled[s] = rolled[s + 1] + 1 - track.kappaAt(s + 0.5) * CAR.lane;
  const speedAt = (s: number) => { const i = clamp(s | 0, 0, n - 2); return v[i] + (v[i + 1] - v[i]) * clamp(s - i, 0, 1); };
  const place = (u: number) => {
    const p = u / TICK, i = Math.min(p | 0, S.length - 2), f = p - i, a = S[i], b = S[i + 1], ma = -speedAt(a) * TICK, mb = -speedAt(b) * TICK, r = b - a;
    return a + f * (ma + f * (3 * r - 2 * ma - mb + f * (ma + mb - 2 * r)));
  };

  // a repeating procession, longer than any car needs for the road
  const list: Car[] = [], [short, long] = GAPS[density];
  let period = 0;
  if (density) {
    const rnd = random(seed ^ 0x51f15e), gaps: number[] = [], need = total / 0.86 + 8;
    for (let sum = 0; sum < need;) { const g = short + (long - short) * rnd(); gaps.push(g); sum += g; }
    period = gaps.reduce((a, b) => a + b);
    const paces: number[] = gaps.map(() => 0.87 + 0.26 * rnd()); paces[0] = 1;
    // a car may only gain on the one ahead as much as leaves five seconds of gap at the top
    const safe = (gap: number) => 1 + (gap * 0.9 - 5) / total;
    for (let turn = 0; turn < 3; turn++) for (let i = 0; i < gaps.length; i++) {
      const ahead = (i + gaps.length - 1) % gaps.length; paces[i] = Math.min(paces[i], paces[ahead] * safe(gaps[ahead]));
    }
    // the first one is a wagon, and meets the leaders about eleven seconds into the race
    let t0 = -(S.findIndex(s => s < track.start + 285) * TICK) / paces[0];
    gaps.forEach((g, i) => {
      const r = rnd(), kind: CarView['kind'] = i === 0 || r < 0.42 ? 'wagon' : r < 0.68 ? 'van' : 'pickup', tints = TINTS[kind];
      list.push({ id: i + 1, kind, tint: i === 0 ? tints[0] : tints[Math.floor(rnd() * tints.length)], t0, pace: paces[i], seed: (seed + i * 131) | 0, stay: NaN });
      t0 += g;
    });
  }

  const road = newSample(), pool = list.map(newCar), cars: CarView[] = [];
  /** Driving time of car c at `ms`, or more than the road takes when it is not out. */
  const age = (c: Car, ms: number) => { const t = ms / 1000 - c.t0, turn = Math.floor(t / period); return turn === c.stay ? Infinity : (t - period * turn) * c.pace; };
  // a car that would come through the starting grid around the signal stays at home for that turn
  for (const c of list) for (let ms = -9000; ms <= 12_000; ms += 500) { const u = age(c, ms); if (u < total && place(u) < track.start + 60) { c.stay = Math.floor((ms / 1000 - c.t0) / period); break; } }
  const where = (i: number, ms: number) => { const u = age(list[i], ms); return u < total ? place(u) : -1; };

  function pose(i: number, ms: number, o: CarView): boolean {
    const c = list[i], u = age(c, ms);
    if (u >= total) return false;
    const s = place(u);
    track.at(s, road);
    const l = 1 / Math.hypot(road.tx, road.tz), d = CAR.lane - (road.hwl - 3.9) * 0.4 + 0.12 * noise(s / 38, c.seed), bend = road.kappa / (1 - road.kappa * d);
    const speed = speedAt(s) * c.pace * (1 - road.kappa * d), at = Math.min(s | 0, n - 2);              // the lane is shorter or longer than the centre line
    o.id = c.id; o.kind = c.kind; o.tint = c.tint; o.s = s; o.d = d; o.speed = speed;
    o.x = road.x - road.tz * l * d; o.z = road.z + road.tx * l * d; o.y = track.surfaceY(s, d);
    o.yaw = Math.atan2(-road.tx, -road.tz) - 0.06 * (noise((s + 1) / 38, c.seed) - noise((s - 1) / 38, c.seed));       // it steers what it wanders
    const pull = (speedAt(s - 3) - speedAt(s + 3)) / 6 * speed;                                        // acceleration, m/s2
    o.pitch = Math.asin(-road.grade) + 0.009 * pull + 0.003 * noise(s * 0.45, c.seed + 7);
    o.roll = -road.bank + 0.012 * speed * speed * bend + 0.004 * noise(s * 0.6, c.seed + 9);
    o.steer = Math.atan(CAR.wheelbase * bend); o.wheel = ((rolled[at] + (rolled[at + 1] - rolled[at]) * (s - at)) / CAR.wheel) % (Math.PI * 2);
    return true;
  }

  return {
    cars, count: list.length, where, pose,
    sample(ms, hide) {
      let k = 0;
      for (let i = 0; i < list.length; i++) if (!hide?.(i) && pose(i, ms, pool[i])) cars[k++] = pool[i];
      cars.length = k;
    },
  };
}
