/** Contracts of the simulation.  Everything in src/game is pure TypeScript without DOM or GPU, so it also runs in Node tests.
 *  World frame: see docs/CONTRACTS.md (Y up, metres, right = tangent x up, d > 0 is the rider's right). */
import type { RiderNetState } from '../net/types.ts';
import type { Surface } from '../audio/types.ts';

/* ---------- track ---------- */

export const TrackFlag = {
  RailLeft: 1, RailRight: 2, Bridge: 4, CutLeft: 8, CutRight: 16, Canopy: 32, SeaLeft: 64, SeaRight: 128, Hairpin: 256,
} as const;

/** public/assets/world/track.json as it is on disk. */
export interface TrackData {
  version: number; step: number; count: number; start: number; finish: number;
  sections: { name: string; s0: number; s1: number }[];
  cols: Record<'x' | 'y' | 'z' | 'hwl' | 'hwr' | 'bank' | 'line' | 'vmax' | 'flags', number[]>;
  bridge: { s0: number; s1: number; x: number; y: number; z: number; yaw: number; pitch: number };
}

export interface TrackSample {
  x: number; y: number; z: number;
  tx: number; ty: number; tz: number;          // unit tangent, downhill
  rx: number; ry: number; rz: number;          // unit right vector lying in the road surface (includes bank)
  nx: number; ny: number; nz: number;          // unit road normal
  hwl: number; hwr: number; bank: number; line: number; vmax: number; flags: number;
  kappa: number;                               // signed curvature in plan, 1/m, positive = the road turns right
  grade: number;                               // dy/ds, negative downhill
}

export interface Track {
  readonly data: TrackData;
  readonly length: number; readonly start: number; readonly finish: number;
  /** Smooth (C1) interpolation, s is clamped to the road. */
  at(s: number, out?: TrackSample): TrackSample;
  /** Nearest road position to a world point, searched around `hint` (metres along the road). */
  project(x: number, z: number, hint: number): { s: number; d: number };
  /** Height of road, shoulder and blend zone at (s, d). */
  surfaceY(s: number, d: number): number;
  sectionAt(s: number): { index: number; name: string };
}

/** What the simulation needs to know about the land beside the road. Provided by the app from the height map. */
export interface Ground { height(x: number, z: number): number }
export interface Obstacle { x: number; y: number; z: number; r: number; h: number; kind: 'rock' | 'tree' | 'pole' | 'sign' | 'cliff' | 'prop' }

/* ---------- riders ---------- */

export interface Controls {
  steer: number;                               // -1 left .. 1 right, analogue
  tuck: boolean;                               // up: tuck, or push off when slow
  brake: boolean;                              // down: stand up, arms wide
  slide: boolean;                              // space
}

export type CrashCause = 'bend' | 'offroad' | 'rock' | 'tree' | 'pole' | 'rail' | 'car' | 'rider' | 'highside' | 'cliff';

export interface RiderState extends RiderNetState {
  speed: number;                               // m/s along the travel direction
  d: number;                                   // lateral offset on the road
  nx: number; ny: number; nz: number;          // surface normal under the board, smoothed
  grounded: boolean;
  surface: Surface;
  hand: -1 | 0 | 1;                            // glove on the road: -1 left hand, 1 right hand
  handX: number; handY: number; handZ: number; // where it touches, world
  push: number;                                // push stride phase 0..1, -1 when not pushing
  brake: number;                               // 0..1 arms spread
  bump: number;                                // -1..1 how much the legs are absorbing right now, smoothed
  draft: number;                               // 0..1 shelter from a rider ahead
  wobble: number;                              // 0..1 speed wobble
  crash: { cause: CrashCause; time: number; speed: number; x: number; y: number; z: number; spin: number } | null;  // time = seconds since it happened
}

/** Any rider that is not the local player: a remote person or a bot, already sampled for "now". */
export interface OtherRider { id: string; name: string; state: RiderNetState; bot: boolean }

export interface BotView extends OtherRider { skill: number; look: number; finishMs: number | null }

export interface CarView {
  id: number; kind: 'wagon' | 'pickup' | 'van'; tint: number;
  x: number; y: number; z: number; yaw: number; pitch: number; roll: number;
  s: number; d: number; speed: number;         // speed is positive, it drives UP the road (towards smaller s)
  steer: number;                               // front wheel angle, rad
  wheel: number;                               // wheel rotation, rad
}

/* ---------- events, for sound, messages and effects ---------- */

export type GameEvent =
  | { type: 'push' }
  | { type: 'glove'; x: number; y: number; z: number }
  | { type: 'slide_end'; metres: number; points: number; clean: boolean }
  | { type: 'close_pass'; gap: number; points: number; carId: number }
  | { type: 'overtake'; id: string; name: string; points: number }
  | { type: 'overtaken'; id: string; name: string }
  | { type: 'draft'; points: number }
  | { type: 'air'; seconds: number; points: number }
  | { type: 'section'; name: string; index: number }
  | { type: 'bump'; strength: number }
  | { type: 'rail'; strength: number }
  | { type: 'horn'; carId: number }
  | { type: 'crash'; cause: CrashCause; title: string; hint: string }
  | { type: 'reset' }
  | { type: 'finish'; timeMs: number; points: number };

export interface SessionOptions {
  seed: number; bots: number; traffic: 0 | 1 | 2;
  gridIndex: number;                           // 0 = front row
  assist: number;                              // 0..1 steering help
  solo: boolean;                               // solo play may adapt rivals a little, online must not
  lateMs?: number;                             // joined this long after the start
}

/** One run down the road for the local player, plus everything that is a pure function of seed and race clock (bots, traffic). */
export interface Session {
  readonly rider: RiderState;
  readonly bots: readonly BotView[];
  readonly cars: readonly CarView[];
  /** Race clock in ms, negative during the countdown. */
  readonly clock: number;
  readonly finished: number | null;
  readonly topSpeed: number;
  /** Advance to race clock `clock` (ms). `others` are remote players. Returns what happened. */
  update(clock: number, controls: Controls, others: readonly OtherRider[]): GameEvent[];
  /** Back on the board: `restart` from the start line, otherwise near where the crash happened. */
  respawn(restart?: boolean): void;
  /** Position in the field (1 = first) and size of the field. */
  place(others: readonly OtherRider[]): { place: number; of: number };
}

/* ---------- camera ---------- */

export interface CameraPose {
  x: number; y: number; z: number;
  tx: number; ty: number; tz: number;          // looks at
  roll: number;                                // rad
  fov: number;                                 // vertical, rad
  focus: number;                               // metres, for depth of field on title and finish shots
  aperture: number;                            // 0 = everything sharp
}
