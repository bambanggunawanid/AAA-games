/** Contract between the game and the multiplayer layer.  The game only ever talks to `Multiplayer`. */

export interface Appearance {
  body: 0 | 1;          // rider_a, rider_b
  shirt: number; pants: number; helmet: number; shoes: number; skin: number; hair: number;   // 0xRRGGBB tints
  board: number;        // deck graphic index
  wheels: number;       // 0xRRGGBB
}

export interface Profile { name: string; look: Appearance }

/** One rider at one moment, in world space.  Everything another client needs to draw it. */
export interface RiderNetState {
  t: number;            // race clock, ms since the start signal (free ride: ms since the page joined)
  x: number; y: number; z: number;
  vx: number; vy: number; vz: number;
  yaw: number;          // direction of travel
  board: number;        // board yaw relative to travel (slide angle), rad
  lean: number;         // -1..1, positive leans right
  crouch: number;       // 0 standing .. 1 full tuck
  slide: number;        // 0..1 how hard the wheels are sliding
  steer: number;        // -1..1
  s: number;            // distance along the track, m
  flags: number;        // RiderFlags
  score: number;
}
export const enum RiderFlags { None = 0, Pushing = 1, Crashed = 2, Airborne = 4, HandDown = 8, Finished = 16, Braking = 32, Drafting = 64 }

export type PlayerStatus = 'lobby' | 'ready' | 'riding' | 'finished' | 'watching';

export interface PlayerView {
  id: string; name: string; look: Appearance; status: PlayerStatus; isSelf: boolean; isHost: boolean;
  finishMs: number | null;                     // official time for the current race
  ping: number;                                // ms, estimate, -1 unknown
  lastSeen: number;                            // performance.now()
}

export type RacePhase = 'lobby' | 'countdown' | 'racing' | 'results';
export interface RaceSettings { bots: number; traffic: 0 | 1 | 2 }
export interface RaceView {
  phase: RacePhase; id: string; seed: number;
  startAt: number;                             // performance.now() on THIS machine when the race clock reads 0
  settings: RaceSettings;
  entrants: string[];                          // player ids that were in when the countdown began, grid order
}

export interface MultiplayerEvents {
  status: (s: Multiplayer['status']) => void;
  players: (p: ReadonlyMap<string, PlayerView>) => void;   // joined, left or changed (not per state sample)
  joined: (p: PlayerView) => void;
  left: (p: PlayerView) => void;
  race: (r: RaceView) => void;                 // phase, settings or entrants changed
  finish: (p: PlayerView) => void;
  emote: (p: PlayerView, emote: number) => void;
  notice: (text: string) => void;              // plain sentence for the player, e.g. a lost connection
}

export interface Multiplayer {
  readonly status: 'offline' | 'connecting' | 'online' | 'reconnecting';
  readonly kind: 'artifact' | 'server' | 'local';
  readonly room: string;
  readonly selfId: string;
  readonly isHost: boolean;
  readonly players: ReadonlyMap<string, PlayerView>;        // includes self
  readonly race: RaceView;
  join(room: string, profile: Profile): Promise<void>;      // room code: 1-16 of a-z 0-9 -, case-insensitive
  leave(): Promise<void>;
  setProfile(p: Profile): void;
  setReady(ready: boolean): void;
  setSettings(s: Partial<RaceSettings>): void;              // host only, ignored otherwise
  startRace(): void;                                        // host only: starts the countdown for everyone who is here
  sendState(s: RiderNetState): void;                        // call every frame, throttled inside
  finish(timeMs: number): void;
  backToLobby(): void;                                      // host only
  emote(id: number): void;
  /** Smooth remote rider at local time `now` (performance.now()); null until there is data. */
  sample(id: string, now: number, out: RiderNetState): RiderNetState | null;
  on<K extends keyof MultiplayerEvents>(ev: K, fn: MultiplayerEvents[K]): () => void;
}

/** The dumb pipe under it: everyone in a room sees everyone's latest small JSON object ("presence").
 *  This is exactly what the Claude artifact `room` capability offers, so the server and local versions copy its shape. */
export interface Transport {
  readonly kind: 'artifact' | 'server' | 'local';
  open(room: string): Promise<Link>;
}
export interface Link {
  readonly selfId: string;
  /** Replaces this client's presence. The link coalesces to about 30 sends a second. At most 3500 bytes of JSON. */
  set(presence: Record<string, unknown>): void;
  peers(): ReadonlyMap<string, Record<string, unknown>>;    // others only
  onPeers(fn: (change: { joined: string[]; left: string[]; updated: string[] }) => void): () => void;
  connected(): boolean;
  onConnection(fn: (connected: boolean) => void): () => void;
  close(): Promise<void>;
}
