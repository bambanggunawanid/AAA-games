/** Contracts of the simulation.  Everything in src/game is pure TypeScript without DOM or GPU, so it also runs in Node tests.
 *  World frame: see docs/CONTRACTS.md (Y up, metres, right = tangent x up, d > 0 is the rider's right). */
import type { Knock, RiderAction, RiderNetState } from '../net/types.ts';
import type { Against, Drawn } from './fallen.ts';
import type { GearId, SkillId } from './roster.ts';
import type { Shapes } from './shapes.ts';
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
export interface Obstacle { x: number; y: number; z: number; r: number; h: number; kind: 'rock' | 'tree' | 'pole' | 'sign' | 'cliff' | 'prop' | 'wall' }

/* ---------- riders ---------- */

export interface Controls {
  steer: number;                               // -1 left .. 1 right, analogue
  tuck: boolean;                               // up: tuck, or push off when slow
  brake: boolean;                              // down: stand up, arms wide
  slide: boolean;                              // space
  skill?: boolean;                             // the character's own skill
  shove?: boolean;                             // elbow whoever rides beside
  fire?: boolean;                              // launch a rocket
}

export type CrashCause = 'bend' | 'offroad' | 'rock' | 'tree' | 'pole' | 'rail' | 'car' | 'rider' | 'highside' | 'cliff' | 'shove' | 'rocket' | 'plasma' | 'beam' | 'barrier';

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
  crash: { cause: CrashCause; time: number; speed: number; x: number; y: number; z: number; /** Metres of the middle of his body above the ground. */ high?: number } | null;  // time = seconds since it happened, and where; x, y, z of the state itself go with the body
}

/** Any rider that is not the local player: a remote person or a bot, already sampled for "now". */
export interface OtherRider { id: string; name: string; state: RiderNetState; bot: boolean; /** The newest state that really came from this player; `state` may be a guess that goes on from it. */ news?: RiderNetState | null }

export interface BotView extends OtherRider {
  skill: number; look: number; finishMs: number | null;
  who: number; gear: GearId;                   // character and what it rides
  hp: number; maxHp: number;                   // hits left before the board blows up; maxHp 0 = cannot be put out
}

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
  | { type: 'rail'; strength: number; x?: number; y?: number; z?: number; what?: 'steel' | 'stone' | 'wood' | 'rock' }     // scraping along something hard, and where the sparks fly
  | { type: 'knock'; what: 'cone' | 'post' | 'bush' | 'bale' | 'sign'; x: number; y: number; z: number; vx: number; vz: number; id: number }       // something light was run over; id = index among the instances of the world
  | { type: 'horn'; carId: number }
  | { type: 'crash'; cause: CrashCause; title: string; hint: string }
  // a body that falls, or the board that has left it; id: 'me', a player or 'bot<i>'
  | { type: 'thud'; id: string; board: boolean; on: Against; hard: number; x: number; y: number; z: number }                      // hits something with `hard` m/s
  | { type: 'rasp'; id: string; board: boolean; on: Against; slip: number; x: number; y: number; z: number }                      // slides along something, told again and again while it does
  | { type: 'thrown'; id: string; carId: number; hard: number; x: number; y: number; z: number }                                  // hit by a car
  | { type: 'reset' }
  | { type: 'finish'; timeMs: number; points: number }
  // skills, crates and fighting; ids: 'me' for this player, otherwise a player or 'bot<i>'
  | { type: 'skill'; id: string; skill: SkillId; x: number; y: number; z: number }
  | { type: 'ready' }                                                                 // the skill has charged
  | { type: 'denied'; why: 'energy' | 'ammo' | 'busy' }                                // pressed, but not now
  | { type: 'pickup'; kind: CrateKind; x: number; y: number; z: number }
  | { type: 'locked'; id: string; name: string }                                       // the launcher has found somebody
  | { type: 'fire'; id: string; target: string }
  | { type: 'shove'; id: string; target: string; side: -1 | 1; hit: boolean }
  | { type: 'blast'; x: number; y: number; z: number; size: number; kind: 'rocket' | 'plasma' | 'zap' | 'board' | 'quake' }     // something bursts: picture and sound
  | { type: 'struck'; id: string; name: string; by: string; how: 'rocket' | 'zap' | 'shove' | 'quake'; points: number; out: boolean }   // somebody else was hit; out = blown off the road for good
  | { type: 'hurt'; how: 'rocket' | 'plasma' | 'shove' | 'quake' | 'beam' | 'well'; by: string }      // this player was hit
  | { type: 'blocked'; how: 'rocket' | 'plasma' | 'zap'; by: string }                  // the drone took it, or it went through thin air
  | { type: 'ufo'; on: boolean }                                                       // the mothership shows up or leaves
  | { type: 'won'; team: 'humans' | 'aliens'; why: 'beach' | 'wiped' };                // the fight is decided

/* ---------- skills and fighting: what there is to draw ---------- */

export type CrateKind = 'rocket' | 'drone' | 'energy';
export interface CrateView { id: number; kind: CrateKind; x: number; y: number; z: number; s: number }          // y = middle of the floating crate; taken ones are not listed
export interface ShotView { id: string; kind: 'rocket' | 'plasma' | 'zap'; x: number; y: number; z: number; vx: number; vy: number; vz: number; from: string; to: string }
/** A round spot on the road that the mothership is about to burn (warn runs 0..1, then fire 0..1). */
export interface StrikeView { x: number; y: number; z: number; r: number; warn: number; fire: number }
export interface ArenaView {
  /** 0..1, the skill can be used at 1. */
  readonly energy: number;
  /** The running skill and the share of its time that is left, or null. */
  readonly skill: { id: SkillId; left: number } | null;
  readonly ammo: number;                       // rockets on the shoulder, 0..6
  readonly drone: number;                      // 0..1 share of the drone's time left, 0 = none
  readonly fuel: number;                       // jet board 0..1, -1 without jets
  readonly hurt: number;                       // 0..1 right after a hit, fades
  readonly lock: { id: string; hold: number } | null;            // hold runs 0..1, 1 = locked
  readonly crates: readonly CrateView[];       // those within 220 m
  readonly shots: readonly ShotView[];
  readonly strikes: readonly StrikeView[];
  readonly ufo: { x: number; y: number; z: number; yaw: number } | null;
  readonly won: 'humans' | 'aliens' | null;
}

export interface SessionOptions {
  seed: number; bots: number; traffic: 0 | 1 | 2;
  gridIndex: number;                           // 0 = front row
  assist: number;                              // 0..1 steering help
  solo: boolean;                               // solo play may adapt rivals a little, online must not
  lateMs?: number;                             // joined this long after the start
  mode?: 0 | 1;                                // 1 = against the aliens
  who?: number; gear?: GearId;                 // the local rider, default 0 on a longboard
  skills?: boolean; rockets?: boolean;
  self?: string;                               // id of the local rider among `order`, default 'me'
  order?: readonly string[];                   // everybody on the grid, so that all clients agree on who an alien aims at
  whoOf?(id: string): number;                  // character of another player
  gearOf?(id: string): GearId;                 // and what he rides
  shapes?: Shapes;                             // what cars are like for whoever falls (shapes.ts); boxes until they are there
  figure?: Drawn;                              // how somebody is drawn at this moment, so that his fall begins in that very pose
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
  /** Skills, crates and fighting. Always there, empty when nothing of it is on. */
  readonly arena: ArenaView;
  /** Something another player did, as it came in. */
  receive(from: string, a: RiderAction): void;
  /** What this rider did since the last call, for the others. */
  takeActions(): Omit<RiderAction, 'n'>[];
  /** Rivals this client saw struck since the last call, for the others. */
  takeKnocks(): Knock[];
  /** What the room knows about struck rivals; merged with what this client saw itself. */
  setKnocks(list: readonly Knock[]): void;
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
