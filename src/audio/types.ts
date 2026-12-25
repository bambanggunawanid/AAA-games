/** Contract between the game and the sound engine.  Everything is synthesised or rendered by our own scripts. */

export type Surface = 'asphalt' | 'gravel' | 'grass' | 'concrete';
export interface Mover { id: string; x: number; y: number; z: number; vx: number; vy: number; vz: number }

export interface AudioFrame {
  dt: number;                 // s, real time
  speed: number;              // m/s
  surface: Surface;
  roughness: number;          // 0 smooth .. 1 broken road
  slide: number;              // 0..1 how hard the wheels slide
  slideAngle: number;         // rad
  lean: number;               // -1..1
  crouch: number;             // 0..1 (a tuck quietens the wind and lowers its pitch)
  grounded: boolean;
  crashed: boolean;
  draft: number;              // 0..1 shelter behind another rider
  sea: number;                // 0..1 how close and open the ocean is
  trees: number;              // 0..1 canopy around the listener
  cars: (Mover & { kind: 'wagon' | 'pickup' | 'van' })[];
  riders: (Mover & { slide: number; speed: number; gear?: 0 | 1 | 2 | 3 })[];      // others; gear: 0 board, 1 wheel shoes, 2 jet board, 3 hoverboard
  gear?: 0 | 1 | 2 | 3;       // what this player rides, default 0
  jet?: number;               // 0..1 thrust of the own jets
  crowds?: { x: number; y: number; z: number; n: number }[];      // groups of cheering people within 150 m, n = how many
  drones?: Mover[];           // drones nearby, the own one included
  planes?: Mover[];           // propeller planes within 900 m
  burners?: { id: string; x: number; y: number; z: number; on: number }[];          // hot air balloons, on: 0..1 flame
  ufo?: { x: number; y: number; z: number } | null;
  night?: number;             // 0..1: crickets, frogs and an owl instead of gulls and finches
  listener: { x: number; y: number; z: number; vx: number; vy: number; vz: number; fx: number; fy: number; fz: number };
  slowmo: number;             // 1 normal .. 0.2 slow motion
  inRide: boolean;            // false on the title and in menus: quieter, music forward
}

export type Cue =
  | 'count' | 'go' | 'push' | 'glove' | 'crash' | 'bump' | 'rail' | 'crack' | 'close_pass' | 'overtake' | 'overtaken'
  | 'finish' | 'win' | 'firework' | 'lamp' | 'cone' | 'bush' | 'ui_move' | 'ui_ok' | 'ui_back' | 'join' | 'leave' | 'horn' | 'gull' | 'cheer'
  | 'rocket' | 'explosion' | 'board_blast' | 'plasma' | 'plasma_hit' | 'zap' | 'lock' | 'pickup' | 'shove' | 'hurt' | 'blocked' | 'denied' | 'ready' | 'unlock'
  | 'skill_wind' | 'skill_glue' | 'skill_quake' | 'skill_dash' | 'skill_bullet' | 'skill_leap' | 'skill_blink' | 'skill_well'
  | 'ufo_arrive' | 'beam_warn' | 'beam_fire' | 'alien' | 'defeat';

export interface GameAudio {
  /** Call from a click or key press. Safe to call twice. */
  unlock(): Promise<void>;
  update(f: AudioFrame): void;
  cue(c: Cue, o?: { gain?: number; x?: number; y?: number; z?: number }): void;
  music(state: 'off' | 'title' | 'ride' | 'results'): void;
  volumes(v: { master?: number; effects?: number; music?: number }): void;
  readonly muted: boolean;
  mute(on: boolean): void;
  /** How much of the speaker the game may use, 0..1, where a phone shares it out: 0 is a call, a little is somebody who says the way. */
  allow(share: number): void;
  dispose(): void;
}
