/** Contract between the game and the multiplayer layer.  The game only ever talks to `Multiplayer`. */

import type { GearId } from '../game/roster.ts';

export interface Appearance {
  who: number;          // index into CHARACTERS (src/game/roster.ts)
  gear: GearId;         // what is ridden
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
export const enum RiderFlags {
  None = 0, Pushing = 1, Crashed = 2, Airborne = 4, HandDown = 8, Finished = 16, Braking = 32, Drafting = 64,
  Skill = 128,          // the own skill is running
  Jet = 256,            // thrusters burn
  Drone = 512,          // a drone flies along
  Armed = 1024,         // the rocket launcher is on the shoulder
  Struck = 2048,        // spinning after a hit
  Ghost = 4096,         // nothing can touch this rider right now (dash, blink, just respawned)
  Gone = 8192,          // out of the race: an alien whose board blew up
  Lamp = 16384,         // the head lamp is on
}

export const enum ActionKind { Shove = 1, Rocket = 2, Skill = 3, Zap = 4, Block = 5 }
/** Something a rider did that others have to see or suffer. `t` is the race clock in ms when it happened.
 *    Shove   target: who is pushed ('' = thin air), a: -1 to the left, 1 to the right, b: strength 0..1
 *    Rocket  target: who it flies at ('' = straight down the road), a: flight time in ms, b: hits this one hit takes (1)
 *    Skill   a: index into SKILL_IDS, b: how long it lasts in ms, 0 = at once
 *    Zap     a shot from the drone: target, a: flight time in ms, b: hits it takes (0 = only shakes)
 *    Block   target: whose attack came to nothing here, a: number `n` of that attack */
export interface RiderAction { n: number; kind: ActionKind; t: number; target: string; a: number; b: number }
/** Rival `bot` (index) was struck at race clock `t` and lost `hits` of its hit points. Everybody works out its ride from the same list. */
export interface Knock { bot: number; t: number; hits: number }

export type PlayerStatus = 'lobby' | 'ready' | 'riding' | 'finished' | 'watching';

export interface PlayerView {
  id: string; name: string; look: Appearance; status: PlayerStatus; isSelf: boolean; isHost: boolean;
  finishMs: number | null;                     // official time for the current race
  ping: number;                                // ms, estimate, -1 unknown
  lastSeen: number;                            // performance.now()
}

export type RacePhase = 'lobby' | 'countdown' | 'racing' | 'results';
export interface RaceSettings {
  mode: 0 | 1;          // 0 race, 1 against the aliens
  bots: number;         // rivals, or aliens in mode 1
  traffic: 0 | 1 | 2;
  time: 0 | 1;          // 0 golden hour, 1 night
  skills: boolean;      // every character may use the own skill
  rockets: boolean;     // rocket crates on the road also in a normal race
  open: boolean;        // listed for everybody, not only for those with the link
}
export interface RaceView {
  phase: RacePhase; id: string; seed: number;
  startAt: number;                             // performance.now() on THIS machine when the race clock reads 0
  settings: RaceSettings;
  entrants: string[];                          // player ids that were in when the countdown began, grid order
  knocks: readonly Knock[];                    // everything that struck the rivals so far, oldest first
}
/** A room that lets everybody in. */
export interface OpenRoom { code: string; host: string; riders: number; mode: 0 | 1; time: 0 | 1; phase: RacePhase }

export interface MultiplayerEvents {
  status: (s: Multiplayer['status']) => void;
  players: (p: ReadonlyMap<string, PlayerView>) => void;   // joined, left or changed (not per state sample)
  joined: (p: PlayerView) => void;
  left: (p: PlayerView) => void;
  race: (r: RaceView) => void;                 // phase, settings or entrants changed
  finish: (p: PlayerView) => void;
  emote: (p: PlayerView, emote: number) => void;
  action: (p: PlayerView, a: RiderAction) => void;         // from others, once each, in order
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
  /** Tells everybody what this rider did. Numbers are given out inside. */
  act(a: Omit<RiderAction, 'n'>): void;
  /** Reports that this client saw a rival struck. The host collects the reports in `race.knocks`. */
  knock(k: Knock): void;
  /** Rooms that let everybody in, fullest first. Works before any room is joined; empty where nobody can know. */
  openRooms(): Promise<OpenRoom[]>;
  /** Smooth remote rider at local time `now` (performance.now()); null until there is data. */
  sample(id: string, now: number, out: RiderNetState): RiderNetState | null;
  /** The newest state that a player really sent; what `sample` gives goes on from there by guessing. */
  heard(id: string): RiderNetState | null;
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
