/** What travels: one flat JSON object per client.  Everything that comes from others passes through here and leaves
 *  as plain, bounded values, so the rest of the game never sees a broken or hostile number, name or list.
 *
 *    v  protocol version           t  sender's clock when this was published, ms
 *    j  join number                n  name            l  look, 9 numbers        s  status
 *    h  host term, only while this client is the host
 *    r  the race, only from the host: p phase, i id, s seed, a start on the host's clock, b bots, c traffic, e entrants
 *    f  [race id, finish ms]       m  [emote counter, latest ids, newest first]
 *    e  [peer id, transit ms, ...] how long that peer's messages travel at best, see clock.ts
 *    p  rider: 16 whole numbers for the newest state, then 16 differences to the one sent before it */
import type { Appearance, PlayerStatus, RacePhase, RaceSettings, RiderNetState } from './types.ts';

export const PROTOCOL = 2;
export const MAX_PLAYERS = 16;
export const MAX_PRESENCE = 3500;                      // bytes of JSON, fits the tightest transport
export const MAX_BOTS = 15, MAX_TERM = 1e6, EMOTE_RING = 4;
export const NAMELESS = 'Rider';

const STATUSES: readonly PlayerStatus[] = ['lobby', 'ready', 'riding', 'finished', 'watching'];
const PHASES: readonly RacePhase[] = ['lobby', 'countdown', 'racing', 'results'];
const TAU = Math.PI * 2;

export interface RaceWire { phase: RacePhase; id: string; seed: number; at: number; settings: RaceSettings; entrants: string[] }
export interface PeerPresence {
  t: number; join: number; name: string; look: Appearance; status: PlayerStatus;
  term: number;                                        // above 0 while this client acts as the host
  race: RaceWire | null;
  finish: { race: string; ms: number } | null;
  emotes: { count: number; ids: number[] };
  echo: number;                                        // the transit this peer measured for my messages, NaN if absent
  states: RiderNetState[];                             // newest first, 0 to 2
}

/* ---------- single values ---------- */

/** A number inside [lo, hi] whatever came in. JSON has no NaN, but 1e999 parses to Infinity and types can be wrong. */
export const num = (v: unknown, lo: number, hi: number, otherwise = lo): number =>
  typeof v === 'number' && !Number.isNaN(v) ? Math.min(hi, Math.max(lo, v)) : otherwise;
export const int = (v: unknown, lo: number, hi: number, otherwise = lo): number => Math.round(num(v, lo, hi, otherwise));
export const wrapAngle = (a: number): number => a - TAU * Math.round(a / TAU);
export const isId = (v: unknown): v is string => typeof v === 'string' && /^[\w.:-]{1,64}$/.test(v);
const isRaceId = (v: unknown): v is string => typeof v === 'string' && /^[a-z0-9]{1,12}$/.test(v);
export const round1 = (v: number): number => Math.round(v * 10) / 10;

/** 1 to 16 visible characters: no controls, no direction overrides, no invisible letters, nothing that reads as markup. */
export function cleanName(raw: unknown): string {
  if (typeof raw !== 'string') return NAMELESS;
  const s = raw.slice(0, 96)
    .replace(/[\t\n\r\u2028\u2029]/g, ' ')
    .replace(/[\p{C}\p{Default_Ignorable_Code_Point}<>"`\\]/gu, '')
    .replace(/['\u2018]/g, '\u2019').replace(/&/g, '+')
    .normalize('NFC')
    .replace(/[\s\p{Z}\u2800]+/gu, ' ')
    .replace(/(\p{M}{2})\p{M}+/gu, '$1');               // towers of accents that would climb over the interface
  const cut = [...s.trim()].slice(0, 16).join('').trim();
  return /[\p{L}\p{N}\p{P}\p{S}]/u.test(cut) ? cut : NAMELESS;
}

/* ---------- look ---------- */

const LOOK: readonly [keyof Appearance, number, number][] = [
  ['who', 63, 0], ['gear', 3, 0], ['shirt', 0xffffff, 0xe8dcc4], ['pants', 0xffffff, 0x3c4a63], ['helmet', 0xffffff, 0xd9552b],
  ['shoes', 0xffffff, 0x8a6a4c], ['skin', 0xffffff, 0xc98f6b], ['hair', 0xffffff, 0x3a2a1e], ['board', 63, 0], ['wheels', 0xffffff, 0xe0602a],
];
export const encodeLook = (look: Appearance): number[] => LOOK.map(([k, hi, usual]) => int(look?.[k], 0, hi, usual));
export function decodeLook(raw: unknown): Appearance {
  const list = Array.isArray(raw) ? raw : [];
  return Object.fromEntries(LOOK.map(([k, hi, usual], i) => [k, int(list[i], 0, hi, usual)])) as unknown as Appearance;
}

/* ---------- rider ---------- */

// Field, steps per unit, smallest and largest value. A tenth of a millisecond matters: at 25 m/s one ms is 2.5 cm.
// Millimetres matter too: a rider three metres away trembles when it is rounded to centimetres.
const FIELDS: readonly [keyof RiderNetState, number, number, number][] = [
  ['t', 10, -864e5, 864e5], ['x', 1000, -2e4, 2e4], ['y', 1000, -2e3, 5e3], ['z', 1000, -2e4, 2e4],
  ['vx', 100, -90, 90], ['vy', 100, -90, 90], ['vz', 100, -90, 90],
  ['yaw', 1000, -4, 4], ['board', 1000, -4, 4],
  ['lean', 1000, -1, 1], ['crouch', 1000, 0, 1], ['slide', 100, 0, 1], ['steer', 100, -1, 1],
  ['s', 100, -1e3, 1e5], ['flags', 1, 0, 32767], ['score', 1, 0, 1e7],
];
export const RIDER_NUMBERS = FIELDS.length;

export const encodeRider = (s: RiderNetState): number[] => FIELDS.map(([k, steps, lo, hi]) =>
  Math.round(num(k === 'yaw' || k === 'board' ? wrapAngle(s[k]) : s[k], lo, hi, Math.max(lo, 0)) * steps));

export const packRider = (newest: number[], before: number[] | null): number[] =>
  before ? [...newest, ...newest.map((v, i) => v - before[i])] : newest;

function decodeRider(q: number[]): RiderNetState {
  const out = {} as RiderNetState;
  FIELDS.forEach(([k, steps, lo, hi], i) => { out[k] = num(q[i] / steps, lo, hi); });
  out.yaw = wrapAngle(out.yaw); out.board = wrapAngle(out.board); out.flags = Math.round(out.flags);
  return out;
}

export function unpackRider(raw: unknown): RiderNetState[] {
  const n = RIDER_NUMBERS;
  if (!Array.isArray(raw) || (raw.length !== n && raw.length !== 2 * n) || !raw.every(Number.isFinite)) return [];
  const newest = raw.slice(0, n) as number[], out = [decodeRider(newest)];
  if (raw.length > n) out.push(decodeRider(newest.map((v, i) => v - raw[n + i])));
  return out;
}

/* ---------- race ---------- */

export const cleanSettings = (s: Partial<RaceSettings> | undefined, base: RaceSettings): RaceSettings => ({
  mode: int(s?.mode, 0, 1, base.mode) as RaceSettings['mode'], bots: int(s?.bots, 0, MAX_BOTS, base.bots), traffic: int(s?.traffic, 0, 2, base.traffic) as RaceSettings['traffic'],
  time: int(s?.time, 0, 1, base.time) as RaceSettings['time'], skills: typeof s?.skills === 'boolean' ? s.skills : base.skills, rockets: typeof s?.rockets === 'boolean' ? s.rockets : base.rockets, open: typeof s?.open === 'boolean' ? s.open : base.open,
});
export const USUAL: RaceSettings = { mode: 0, bots: 3, traffic: 1, time: 0, skills: true, rockets: false, open: false };

export const encodeRace = (r: RaceWire): Record<string, unknown> =>
  ({ p: r.phase, i: r.id, s: r.seed, a: round1(r.at), b: r.settings.bots, c: r.settings.traffic, m: r.settings.mode, n: r.settings.time, k: r.settings.skills, w: r.settings.rockets, o: r.settings.open, e: r.entrants });

function decodeRace(raw: unknown): RaceWire | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const r = raw as Record<string, unknown>, phase = r.p as RacePhase;
  if (!PHASES.includes(phase)) return null;
  const idle = phase === 'lobby';
  if (!idle && (!isRaceId(r.i) || !Number.isFinite(r.a))) return null;
  return {
    phase, id: idle ? '' : r.i as string, seed: int(r.s, 0, 0xffffffff), at: idle ? 0 : r.a as number,
    settings: cleanSettings({ bots: r.b as number, traffic: r.c as RaceSettings['traffic'], mode: r.m as RaceSettings['mode'], time: r.n as RaceSettings['time'], skills: r.k as boolean, rockets: r.w as boolean, open: r.o as boolean }, { ...USUAL, bots: 0 }),
    entrants: idle || !Array.isArray(r.e) ? [] : [...new Set(r.e.slice(0, MAX_PLAYERS).filter(isId))],
  };
}

/* ---------- presence ---------- */

/** Null for anything that is not a presence of this protocol version. `selfId` picks my own entry out of the echoes. */
export function decodePresence(raw: unknown, selfId: string): PeerPresence | null {
  if (typeof raw !== 'object' || raw === null) return null;
  const r = raw as Record<string, unknown>;
  if (r.v !== PROTOCOL || typeof r.t !== 'number' || !(Math.abs(r.t) < 1e13)) return null;
  const f = r.f, m = Array.isArray(r.m) ? r.m : [], e = Array.isArray(r.e) ? r.e : [];
  let echo = NaN;
  for (let i = 0; i + 1 < Math.min(e.length, 4 * MAX_PLAYERS); i += 2)
    if (e[i] === selfId && typeof e[i + 1] === 'number' && Math.abs(e[i + 1]) < 1e13) echo = e[i + 1];
  return {
    t: r.t, join: int(r.j, 1, 1e9), name: cleanName(r.n), look: decodeLook(r.l),
    status: STATUSES.includes(r.s as PlayerStatus) ? r.s as PlayerStatus : 'lobby',
    term: int(r.h, 0, MAX_TERM), race: decodeRace(r.r),
    finish: Array.isArray(f) && isRaceId(f[0]) && Number.isFinite(f[1]) && f[1] > 0 && f[1] < 864e5 ? { race: f[0], ms: Math.round(f[1]) } : null,
    emotes: { count: int(m[0], 0, 1e9), ids: m.slice(1, 1 + EMOTE_RING).map((v) => int(v, 0, 63)) },
    echo, states: unpackRider(r.p),
  };
}

/** The version number of a presence written by another version of the game, or 0. */
export const foreignVersion = (raw: unknown): number => {
  const v = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>).v : 0;
  return typeof v === 'number' && v !== PROTOCOL ? v : 0;
};
