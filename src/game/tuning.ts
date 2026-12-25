/** Every number that shapes the ride, in one place. SI units; accelerations written as shares of g where that reads better. */
import { Gear, type GearId, type Stats } from './roster.ts';

export const G = 9.81;
/** Simulation step. All clients use the same grid of steps on the race clock. */
export const HZ = 120, DT = 1 / HZ, STEP_MS = 1000 / HZ;

export const T = {
  // rolling along
  mass: 80, roll: 0.011, halfRho: 0.6, slope: 1.7,
  inertia: 0.8,                      // below 1 the board gains and loses speed quicker, terminal speeds stay the same
  cdaStand: 0.55, cdaTuck: 0.25, cdaWide: 0.95,
  draftCut: 0.35,                    // drag saved right behind another rider
  pushBelow: 6, pushTime: 0.9, pushGain: 1.1, startPushes: 3,
  // steering
  minRadius: 4, overAsk: 1.12,       // full steer asks for this much of the standing grip, so it always reaches the limit
  leanQuick: 18, leanHeavy: 11,      // rad/s of the lean response at 10 and 28 m/s
  gripRoad: 0.95, gripTuck: 0.8, gripGravel: 0.35, gripGrass: 0.25,
  scrub: 2.2, driftAngle: 0.26,      // speed lost and board angle when asking for more than the wheels hold
  assistLean: 0.16,
  // slide
  slideFrom: 4.5, kickAngle: 35, kickGain: 0.4, kickBite: 0.58, kickMin: 0.16, holdAt: 0.18,
  holdIn: 56, holdOut: 78,           // board angle while steering in and with steer neutral
  brakeLow: 0.5, brakeHigh: 0.65,    // g at 55 and 80 degrees
  slideTurn: 0.84, slideCounter: 0.4, regrip: 0.25,
  // trouble
  wobbleFrom: 27, offroadFrom: 9, offroadTime: 1,
  glance: Math.sin(20 * Math.PI / 180), glanceSpeed: 5.5, softSpeed: 9.5,       // straw catches him and thin posts give way up to this speed square to them
  scrape: 8,                         // m/s2 lost while scraping along steel, stone or wood
  respawnMin: 1.2, respawnMax: 4.2, lieStill: 0.3, respawnSpeed: 4,                    // s: back on the road at the earliest, at the latest, and after lying still for so long
  // wheels in the air over crests: how hard the road must fall away (m/s2), and gravity up there
  airFrom: 1.15, airGravity: 7,
  // what differs between riders and between the things they ride
  shaky: 1,                          // how much wobble, shoves and hits do to him
  glide: 0,                          // m/s2 of quiet thrust instead of strides, 0 = pushes with the foot
  jet: 0,                            // m/s2 while the thrusters burn, 0 = none
  rough: 1,                          // what gravel, grass and cracks do to the wheels
  glove: 1,                          // 1 = a glove goes down in a held slide
  bite: 1,                           // how hard the wheels grab when a slide is let go far across
  wobbleGrow: 1,                     // how quickly a wobble builds up above wobbleFrom
  tuckShake: 0,                      // share of the speed wobble that a tuck does not calm
  deckL: 0.52, deckW: 0.145,         // half sizes of what is under the feet, with a finger's breadth to spare
} as const;
/** The numbers of one rider on one kind of gear. */
export type Tune = { readonly [K in keyof typeof T]: number };

/** Burning a full tank and filling it again, s. */
export const JET = { burn: 2.5, refill: 7, from: 6 } as const;

/** Rider 3/3/3/3 on a longboard is T itself, to the last digit. */
export function tuneOf(stats: Stats, gear: GearId): Tune {
  const t: { -readonly [K in keyof Tune]: number } = { ...T };
  if (gear === Gear.Shoes) Object.assign(t, {
    pushBelow: 11, pushTime: 0.62, pushGain: 1.05, leanQuick: 22, leanHeavy: 14, cdaTuck: 0.31, wobbleFrom: 23, wobbleGrow: 0.5, tuckShake: 0.6,
    brakeLow: 0.62, brakeHigh: 0.8, slideTurn: 0.6, slideCounter: 0.3, holdIn: 70, holdOut: 80, glove: 0, bite: 0, deckL: 0.22, deckW: 0.2,
  });
  if (gear === Gear.Jet) Object.assign(t, { jet: 2.6, leanQuick: 15.5, leanHeavy: 9.5, cdaStand: 0.64, cdaTuck: 0.32 });
  if (gear === Gear.Hover) Object.assign(t, {
    roll: 0, rough: 0, glide: 1.25, glove: 0, bite: 0, offroadFrom: Infinity, brakeLow: 0.45, brakeHigh: 0.5, kickBite: 0.35, holdIn: 42, holdOut: 54, slideTurn: 0.8,
  });
  const by = (keys: readonly (keyof Tune)[], k: number) => { for (const n of keys) t[n] *= k; };
  if (gear === Gear.Shoes) by(['gripRoad', 'gripTuck', 'gripGravel', 'gripGrass'], 1.04);
  if (gear === Gear.Jet) by(['gripRoad', 'gripTuck', 'gripGravel', 'gripGrass'], 0.96);
  if (gear === Gear.Hover) { by(['gripRoad', 'gripTuck'], 0.86); t.gripGravel = t.gripGrass = t.gripRoad; }
  by(['cdaStand', 'cdaTuck', 'cdaWide'], 1 - 0.025 * (stats.speed - 3));
  by(['gripRoad', 'gripTuck', 'gripGravel', 'gripGrass'], 1 + 0.025 * (stats.grip - 3));
  by(['pushGain', 'glide'], 1 + 0.1 * (stats.push - 3));
  by(['shaky'], 1 - 0.14 * (stats.balance - 3));
  return t;
}
