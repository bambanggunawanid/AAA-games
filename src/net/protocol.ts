/** What travels: one flat JSON object per client.  Everything that comes from others passes through here and leaves
 *  as plain, bounded values, so the rest of the game never sees a broken or hostile number, name or list.
 *
 *    v  protocol version           t  sender's clock when this was published, ms
 *    j  join number                n  name            l  look, 9 numbers        s  status
 *    h  host term, only while this client is the host
 *    r  the race, only from the host: p phase, i id, s seed, a start on the host's clock, b bots, c traffic, e entrants
 *    f  [race id, finish ms]       m  [emote counter, latest ids, newest first]
 *    e  [peer id, transit ms, ...] how long that peer's messages travel at best, see clock.ts
 *    a  [race id, number of the newest action, then the newest actions, newest first: [kind, race clock, target, a, b]]
 *    k  [race id, hits on rivals, six letters each]: from the host the list that counts, from others what it still lacks
 *    p  rider: 16 whole numbers for the newest state, then 16 differences to the one sent before it */
import { SKILL_IDS } from '../game/roster.ts';
import { cleanRoomCode } from './codes.ts';
import type { Appearance, Knock, OpenRoom, PlayerStatus, RacePhase, RaceSettings, RiderAction, RiderNetState } from './types.ts';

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
  actions: { race: string; count: number; ring: readonly unknown[] } | null;       // still raw, see unpackAction
  knocks: { race: string; list: string } | null;       // still packed, see unpackKnocks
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

/* ---------- actions ---------- */

export const ACTION_RING = 16, ACTION_BYTES = 640;     // the latest ones stay in the presence, fewer where the ids are very long
const LONG = 30000;                                    // ms, no flight and no skill lasts longer
/** Smallest and largest a and b of every kind, by ActionKind, and whether they are whole numbers. */
const ACTIONS: readonly (readonly [number, number, boolean, number, number, boolean] | null)[] = [
  null, [-1, 1, true, 0, 1, false], [0, LONG, true, 0, 9, true], [0, SKILL_IDS.length - 1, true, 0, LONG, true], [0, LONG, true, 0, 9, true], [0, 1e9, true, 0, 9, true],
];

/** One action with everything in range, or null when it makes no sense: an unknown kind or skill, a target that is no id. */
export function cleanAction(n: number, kind: unknown, t: unknown, target: unknown, a: unknown, b: unknown): RiderAction | null {
  const rule = Number.isInteger(kind) ? ACTIONS[kind as number] : null;
  if (!rule || typeof t !== 'number' || Number.isNaN(t) || (target !== '' && !isId(target))) return null;
  if (typeof a !== 'number' || (kind === 3 && !(Number.isInteger(a) && a >= 0 && a < SKILL_IDS.length))) return null;
  const fit = (v: unknown, lo: number, hi: number, whole: boolean) => (whole ? int(v, lo, hi) : Math.round(num(v, lo, hi) * 100) / 100);
  const side = kind === 1 ? (a < 0 ? -1 : 1) : fit(a, rule[0], rule[1], rule[2]);
  return { n, kind: kind as RiderAction['kind'], t: int(t, -LONG, 864e5), target, a: side, b: fit(b, rule[3], rule[4], rule[5]) };
}
export const packAction = (a: RiderAction): unknown[] => [a.kind, a.t, a.target, a.a, a.b];
export const unpackAction = (raw: unknown, n: number): RiderAction | null => (Array.isArray(raw) ? cleanAction(n, raw[0], raw[1], raw[2], raw[3], raw[4]) : null);

function decodeActions(raw: unknown): PeerPresence['actions'] {
  if (!Array.isArray(raw) || raw.length < 3 || !(raw[0] === '' || isRaceId(raw[0])) || !Number.isInteger(raw[1]) || raw[1] < 1 || raw[1] > 1e9) return null;
  return { race: raw[0], count: raw[1], ring: raw.slice(2, 2 + ACTION_RING) };
}

/* ---------- hits on rivals ---------- */

const KNOCK = 6, LAST = 36 ** 4 - 1;                   // letters for one: rival, hits, four for the race clock in ms (28 minutes)
export const KNOCKS_EACH = 10, SHOVES_EACH = 5, MAX_KNOCKS = 110;                    // per rival, of those without a lost hit, and in all
const SAME = 5;                                        // ms: two who saw the same hit may differ in the rounding

export const cleanKnock = (k: Knock, bots: number): Knock | null =>
  Number.isInteger(k?.bot) && k.bot >= 0 && k.bot < bots && k.t >= 0 && k.t <= LAST && k.hits >= 0 ? { bot: k.bot, t: Math.round(k.t), hits: int(k.hits, 0, 9) } : null;
export const hasKnock = (list: readonly Knock[], k: Knock): boolean => list.some((o) => o.bot === k.bot && Math.abs(o.t - k.t) <= SAME);
/** `list` with those of `more` that are new and still have room, oldest first. The very same list if there are none.
 *  Room for hits that count is kept free from shoves, or a few of those would make a rival invincible. */
export function mergeKnocks(list: readonly Knock[], more: readonly Knock[]): readonly Knock[] {
  let out: Knock[] | null = null;
  for (const k of more) {
    const now = out ?? list, same = now.filter((o) => o.bot === k.bot);
    if (now.length >= MAX_KNOCKS || same.length >= KNOCKS_EACH || hasKnock(same, k) || (!k.hits && same.filter((o) => !o.hits).length >= SHOVES_EACH)) continue;
    (out ??= [...list]).push(k);
  }
  return out ? out.sort((a, b) => a.t - b.t || a.bot - b.bot) : list;
}
export const packKnocks = (list: readonly Knock[]): string => list.map((k) => k.bot.toString(36) + k.hits + k.t.toString(36).padStart(4, '0')).join('');
export function unpackKnocks(raw: string, bots: number): Knock[] {
  const out: Knock[] = [];
  for (let i = 0; i + KNOCK <= raw.length && out.length < MAX_KNOCKS; i += KNOCK) {
    const k = cleanKnock({ bot: parseInt(raw[i], 36), hits: parseInt(raw[i + 1], 10), t: parseInt(raw.slice(i + 2, i + KNOCK), 36) }, bots);
    if (k) out.push(k);
  }
  return out;
}
const decodeKnocks = (raw: unknown): PeerPresence['knocks'] =>
  Array.isArray(raw) && isRaceId(raw[0]) && typeof raw[1] === 'string' && raw[1].length <= KNOCK * MAX_KNOCKS && /^[a-z0-9]*$/.test(raw[1]) ? { race: raw[0], list: raw[1] } : null;

/* ---------- open rooms ---------- */

export const MAX_ROOMS = 50;
/** What a list of open rooms says, wherever it comes from: known fields only, one entry per room, fullest first, then those that still wait. */
export function cleanOpenRooms(raw: unknown): OpenRoom[] {
  const rooms = new Map<string, OpenRoom>();
  for (const e of Array.isArray(raw) ? raw.slice(0, 500) : []) {
    const r = Object(e) as Record<string, unknown>, code = r.code, phase = r.phase as RacePhase;
    if (r.v !== PROTOCOL || typeof code !== 'string' || !code || cleanRoomCode(code) !== code || !PHASES.includes(phase)) continue;
    const room: OpenRoom = { code, host: cleanName(r.host), riders: int(r.riders, 1, MAX_PLAYERS), mode: r.mode === 1 ? 1 : 0, time: r.time === 1 ? 1 : 0, phase };
    if (room.riders > (rooms.get(code)?.riders ?? 0)) rooms.set(code, room);
  }
  const late = (r: OpenRoom) => Number(r.phase !== 'lobby');
  return [...rooms.values()].sort((a, b) => b.riders - a.riders || late(a) - late(b) || (a.code < b.code ? -1 : 1)).slice(0, MAX_ROOMS);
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
    actions: decodeActions(r.a), knocks: decodeKnocks(r.k), echo, states: unpackRider(r.p),
  };
}

/** The version number of a presence written by another version of the game, or 0. */
export const foreignVersion = (raw: unknown): number => {
  const v = typeof raw === 'object' && raw !== null ? (raw as Record<string, unknown>).v : 0;
  return typeof v === 'number' && v !== PROTOCOL ? v : 0;
};
