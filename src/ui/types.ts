/** Contract between the app and the interface layer (DOM and CSS on top of the canvas).
 *  The app calls `render(model)` every frame; the interface updates only what changed and reports clicks through `actions`. */
import type { Appearance, PlayerView, RaceSettings } from '../net/types.ts';

export type Screen = 'loading' | 'unsupported' | 'title' | 'rider' | 'settings' | 'friends' | 'lobby' | 'ride' | 'results';
export type QualityName = 'auto' | 'low' | 'medium' | 'high' | 'ultra';

export interface Settings {
  quality: QualityName; motionBlur: number; fov: number; units: 'mph' | 'kmh';
  master: number; effects: number; music: number; assist: number; shake: number; showStats: boolean;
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
  tags: { id: string; name: string; x: number; y: number; dist: number; color: number }[];  // name tags, screen px
}

export interface ResultRow { id: string; name: string; timeMs: number | null; place: number; score: number; self: boolean; bot: boolean; color: number; note: string }

export interface LobbyModel {
  code: string; link: string;    // what to send to a friend
  status: 'offline' | 'connecting' | 'online' | 'reconnecting';
  kind: 'artifact' | 'server' | 'local';
  players: PlayerView[]; isHost: boolean; selfReady: boolean; settings: RaceSettings; canStart: boolean;
  notice: string;                // e.g. why playing together is not available here
}

export interface UiModel {
  screen: Screen;
  loading: { progress: number; label: string };      // 0..1
  unsupported: { title: string; text: string };
  canPlayOnline: boolean; onlineNote: string;
  name: string; look: Appearance; settings: Settings;
  best: { timeMs: number | null; score: number };
  hud: HudModel;
  lobby: LobbyModel | null;
  results: { rows: ResultRow[]; timeMs: number | null; best: boolean; topSpeed: number; score: number; online: boolean; isHost: boolean } | null;
  /** Fastest rides of everybody on this copy of the game, fastest first; empty where nobody keeps them. */
  fastest: readonly { id: string; name: string; ms: number; color: number; self: boolean }[];
  crash: { title: string; hint: string } | null;     // shown in the middle while lying on the road
  paused: boolean;
  touch: boolean;                // draw touch controls
  stats: string;                 // small text when settings.showStats
}

export interface UiActions {
  ride(): void;                                       // solo
  open(s: 'title' | 'rider' | 'settings' | 'friends'): void;
  createRoom(): void; joinRoom(code: string): void; leaveRoom(): void;
  ready(on: boolean): void; start(): void; raceSettings(s: Partial<RaceSettings>): void;
  again(): void; room(): void; quit(): void; resume(): void; restart(): void;
  profile(name: string, look: Appearance): void;
  settings(s: Partial<Settings>): void;
  emote(id: number): void;
  clip(): void; mute(): void; fullscreen(): void;
  move(): void; confirm(): void; back(): void;        // for the interface sounds
  /** Touch controls: the current values whenever they change. */
  touch(c: { steer: number; tuck: boolean; brake: boolean; slide: boolean }): void;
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
