/** Every number that shapes the ride, in one place. SI units; accelerations written as shares of g where that reads better. */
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
  respawnMin: 1.2, respawnMax: 2.5, respawnSpeed: 4,
  // wheels in the air over crests: how hard the road must fall away (m/s2), and gravity up there
  airFrom: 1.15, airGravity: 7,
} as const;
