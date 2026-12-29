/** Contract between the app and the interface layer (DOM and CSS on top of the canvas).
 *  The app calls `render(model)` every frame; the interface updates only what changed and reports clicks through `actions`. */
import type { Appearance, OpenRoom, PlayerView, RacePhase, RaceSettings } from '../net/types.ts';

export type Screen = 'loading' | 'unsupported' | 'title' | 'rider' | 'settings' | 'friends' | 'lobby' | 'ride' | 'results' | 'speed';
export type QualityName = 'auto' | 'least' | 'low' | 'medium' | 'high' | 'ultra';

/** How many of the pixels are drawn; the others are rebuilt from earlier frames. auto: as many as the frame time allows; native 100 %, quality 67 %, balanced 58 %, performance 50 % of each side. */
export type Upscaling = 'auto' | 'native' | 'quality' | 'balanced' | 'performance';

export interface Settings {
  upscaling: Upscaling; sharpness: number;      // sharpness 0..1
  smooth: 30 | 60 | 120;                        // frames a second to aim for
  quality: QualityName; motionBlur: number; fov: number; units: 'mph' | 'kmh';
  master: number; effects: number; music: number; assist: number; shake: number; showStats: boolean;
  buzz: boolean;                                // crashes and bumps can be felt; only in the app for phones
}

export interface HudModel {
  visible: boolean;
  speed: number;                 // m/s
  clockMs: number;               // race clock, negative during the countdown
  score: number;
  place: number; of: number;     // 0 of 0 hides it
  /** The next ~220 m of road for the thin line at the top right: points in metres, x right, y ahead, already smoothed. */
  road: Float32Array;            // x0, y0, x1, y1, ...
  roadHeat: Float32Array;        // 0..1 per point, how much too fast you are for that spot
  progress: number;              // 0..1 of the course
  others: { id: string; name: string; progress: number; color: number; self: boolean }[];   // riders on the progress line
  section: string;
  slide: number; tuck: number; draft: number;
  hint: string;                  // one short teaching line at the bottom, '' = none
  recording: boolean;
  tags: { id: string; name: string; x: number; y: number; dist: number; color: number; alien?: boolean }[];  // name tags, screen px
  fight: FightHud | null;
  lamp: LampHud | null;
}

/** Skill, weapons and foes; `HudModel.fight` is null in a plain race without skills. */
export interface FightHud {
  canSkill: boolean; canShove: boolean;        // false where the ride has skills switched off: no ring, no button
  energy: number;                // 0..1, ready at 1
  skill: string; active: number; // name of the character's skill; share of its time left while it runs, else 0
  ammo: number;                  // rockets on the shoulder, 0 hides the launcher
  drone: number;                 // 0..1 share of the drone's time left, 0 = none
  fuel: number;                  // jet board 0..1, -1 = no jets
  hurt: number;                  // 0..1, fades: red edge of the picture
  lock: { x: number; y: number; hold: number; name: string } | null;       // screen px of the target; hold runs to 1 = locked
  foes: { id: string; name: string; hp: number; max: number; color: number; ahead: boolean }[];   // the aliens; hp 0 = out
  warn: boolean;                 // the mothership takes aim at this stretch of road
}
/** Head lamp: shown at night only. */
export interface LampHud { on: boolean }

export interface ResultRow { id: string; name: string; timeMs: number | null; place: number; score: number; self: boolean; bot: boolean; color: number; note: string; alien?: boolean }

export interface LobbyModel {
  code: string; link: string;    // what to send to a friend
  status: 'offline' | 'connecting' | 'online' | 'reconnecting';
  kind: 'artifact' | 'server' | 'local';
  /** In the app, for a room on this phone: what friends without the app type into their browser, '' while the phone is on no Wi-Fi. */
  phone?: { address: string } | null;
  players: PlayerView[]; isHost: boolean; selfReady: boolean; settings: RaceSettings; phase: RacePhase; canStart: boolean;
  notice: string;                // e.g. why playing together is not available here
}

/** A room on a phone nearby; `at` is the address of that phone. */
export interface NearbyRoom extends OpenRoom { at: string }
/** Riding together inside the Android app, where a phone can be the server. */
export interface NearbyModel {
  wifi: boolean;                 // this phone is on a Wi-Fi, or is a hotspot itself
  rooms: readonly NearbyRoom[];  // on phones nearby, fullest first
  looking: boolean;              // it has only just begun to look around
  note: string;                  // one sentence about what is in the way, '' = nothing
  server: string;                // address of a server on the internet, '' = none
  answers: boolean | null;       // whether that server is there, null = not known yet
}

/** The speed test. While it runs the screen is 'ride', and 'speed' once there is something to tell. */
export interface SpeedModel {
  at: number; says: string;      // 0..1, and what is missing from the picture just now
  bare: boolean;                 // the interface has to hide, because it is its turn to be left out
  done: { title: string; lines: readonly string[]; /** What can be sent, word for word. */ text: string } | null;
}

export interface UiModel {
  screen: Screen;
  app: boolean; version?: string;                    // the page runs inside the Android app, and which one that is
  loading: { progress: number; label: string };      // 0..1
  unsupported: { title: string; text: string; /** What can be done about it, as one thing to press. */ press?: [word: string, go: () => void] };
  canPlayOnline: boolean; onlineNote: string;
  nearby?: NearbyModel | null;   // only in the app; there the friends screen looks different
  name: string; look: Appearance; settings: Settings;
  best: { timeMs: number | null; score: number };
  hud: HudModel;
  lobby: LobbyModel | null;
  results: {
    rows: ResultRow[]; timeMs: number | null; best: boolean; topSpeed: number; score: number; online: boolean; isHost: boolean;
    mode: 0 | 1; won: 'humans' | 'aliens' | null;    // who won the fight, null in a plain race
    team: 'humans' | 'aliens';                       // the side this player rode for
    unlocked: string[];                              // what this ride has unlocked, one line each, shown once
  } | null;
  /** Fastest rides of everybody on this copy of the game, fastest first; empty where nobody keeps them. */
  fastest: readonly { id: string; name: string; ms: number; color: number; self: boolean }[];
  crash: { title: string; hint: string } | null;     // shown in the middle while lying on the road
  paused: boolean;
  mode: 0 | 1; time: 0 | 1;      // what 'Again' and the last ride were
  unlocks: { rockets: boolean; aliens: boolean };    // rocket crates in normal races; the two aliens as riders
  rooms: { list: OpenRoom[]; busy: boolean; matching?: boolean };       // open rooms for the friends screen; matching: a quick match waits for the list
  touch: boolean;                // draw touch controls
  lite: boolean;                 // the picture is drawn the light way, made for tablets: no upscaling, no sharpening
  plain: boolean;                // it is drawn with WebGL: the light way is the only one
  drawn: boolean;                // the dark edges behind the numbers and the red one after a hit are in the picture itself (edges.ts)
  stats: string;                 // small text when settings.showStats
  speed?: SpeedModel | null;
}

export interface UiActions {
  ride(mode?: 0 | 1, time?: 0 | 1): void;             // solo: mode 0 a race (default), 1 against the aliens; time 0 golden hour (default), 1 night
  open(s: 'title' | 'rider' | 'settings' | 'friends'): void;
  createRoom(mode?: 0 | 1, open?: boolean, time?: 0 | 1): void; joinRoom(code: string): void; leaveRoom(): void;
  findRooms(): void;                                  // refresh `rooms`
  openHere(mode?: 0 | 1, time?: 0 | 1): void; joinNearby(at: string, code: string): void; lookAround(): void;       // in the app: a room on this phone, one on another phone, and looking for those again
  server(address: string): void;                      // in the app: the server on the internet, '' for none; a whole link with a room in it also joins
  share(text: string): void;                          // in the app: Android's share sheet
  quickMatch(): void;                                 // into the fullest open room, or a new open one
  ready(on: boolean): void; start(): void; raceSettings(s: Partial<RaceSettings>): void;
  again(): void; room(): void; quit(): void; resume(): void; restart(): void;
  profile(name: string, look: Appearance): void;
  settings(s: Partial<Settings>): void;
  emote(id: number): void;
  clip(): void; mute(): void; fullscreen(): void; lamp(): void;
  speedTest(on: boolean): void;                       // measures what this device can draw; false: stops it, or closes what it has told
  send(text: string): Promise<boolean>;               // hands a text on, false where nothing can do that
  move(): void; confirm(): void; back(): void;        // for the interface sounds
  /** Touch controls: the current values whenever they change. */
  touch(c: { steer: number; tuck: boolean; brake: boolean; slide: boolean; skill?: boolean; shove?: boolean; fire?: boolean }): void;
}

export interface GameUi {
  render(m: UiModel): void;
  /** A line in the middle of the picture: big text, small text below, fades by itself. */
  flash(big: string, small?: string, o?: { tone?: 'plain' | 'good' | 'bad'; ms?: number }): void;
  /** Small line of news, e.g. "Mira joined". */
  toast(text: string): void;
  /** Countdown numerals: 3, 2, 1, 0 = go. */
  count(n: number): void;
  dispose(): void;
}
export type CreateUi = (root: HTMLElement, actions: UiActions) => GameUi;
