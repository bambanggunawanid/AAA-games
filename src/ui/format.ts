/** Pure text helpers of the interface. No DOM in here. */
import { characterOf, GEAR, gearFor } from '../game/roster.ts';
import type { OpenRoom, RacePhase, RaceSettings } from '../net/types.ts';
import type { Settings } from './types.ts';

export type Input = 'keys' | 'mouse' | 'touch' | 'pad';

const pad2 = (n: number) => (n < 10 ? '0' : '') + n;
/** Whole hundredths (or tenths). Cut, never rounded: a result must not differ from the clock that ran. */
const ticks = (ms: number, decimals: number) => Math.floor(Math.max(0, ms) / 10 ** (3 - decimals) + 1e-6);

/** 161380 becomes "2:41.38". */
export function raceTime(ms: number | null, decimals = 2): string {
  if (ms == null || !Number.isFinite(ms)) return '';
  const per = 10 ** decimals, t = ticks(ms, decimals), s = Math.floor(t / per);
  return `${Math.floor(s / 60)}:${pad2(s % 60)}${decimals ? '.' + String(t % per).padStart(decimals, '0') : ''}`;
}

/** Distance to the winner, taken from the times as they are printed: "+3.42", "+1:03.42". */
export function gap(ms: number | null, first: number | null): string {
  if (ms == null || first == null) return '';
  const t = ticks(ms, 2) - ticks(first, 2);
  if (t <= 0) return '';
  const s = Math.floor(t / 100);
  return `+${s >= 60 ? `${Math.floor(s / 60)}:${pad2(s % 60)}` : s}.${pad2(t % 100)}`;
}

const PER_MS = { mph: 2.2369363, kmh: 3.6 };
export const speedIn = (ms: number, units: Settings['units']): number => Math.round(Math.max(0, ms || 0) * PER_MS[units]);
export const unitName = (units: Settings['units']): string => units === 'mph' ? 'mph' : 'km/h';

/** 12480 becomes "12,480". */
export const points = (n: number): string => String(Math.round(n || 0)).replace(/\B(?=(\d{3})+$)/g, ',');

export const ordinal = (n: number): string => n + (n % 100 > 10 && n % 100 < 14 ? 'th' : ['th', 'st', 'nd', 'rd'][n % 10] ?? 'th');
const WORDS = ['', 'First', 'Second', 'Third', 'Fourth', 'Fifth', 'Sixth', 'Seventh', 'Eighth', 'Ninth', 'Tenth', 'Eleventh', 'Twelfth'];
export const placeWords = (n: number): string => `${WORDS[n] || ordinal(n)} place`;

export const pingText = (ms: number): string => ms >= 0 ? `${Math.round(ms)} ms` : '';

/** Names are at most 16 characters, single spaces, nothing invisible. Trailing space stays while typing. */
export const cleanName = (text: string): string =>
  [...text.replace(/[\u0000-\u001f\u007f-\u009f\u200b-\u200f\u2028-\u202e\u2060-\u206f\ufeff]/g, '').replace(/\s+/g, ' ').trimStart()].slice(0, 16).join('');

export const codeChars = (text: string): string => text.toLowerCase().replace(/[\s_]+/g, '-').replace(/[^a-z0-9-]/g, '').slice(0, 16);

/** What a friend typed or pasted, a bare code or the whole link, becomes a room code (1 to 16 of a-z 0-9 -). */
export function roomCode(text: string): string {
  let t = text.trim();
  const named = /[?#&](?:room|join|code|r)=([^&#\s]+)/i.exec(t);
  if (named) t = named[1];
  else if (/^[a-z]+:\/\//i.test(t)) t = /#\/?([^#/?]+)$/.exec(t)?.[1] ?? /\/([^/?#]+)\/?(?:[?#].*)?$/.exec(t.replace(/^[a-z]+:\/\/[^/]*/i, ''))?.[1] ?? '';
  try { t = decodeURIComponent(t); } catch { /* a stray percent sign, take it as typed */ }
  return codeChars(t).replace(/^-+|-+$/g, '');
}

/** What each fighting key is on a gamepad and on the glass. */
const PAD: Record<string, string> = { E: 'B', K: 'B', Q: 'X', J: 'X', X: 'LB', L: 'LB' }, GLASS: Record<string, string> = { E: 'skill', K: 'skill', Q: 'shove', J: 'shove', X: 'rocket', L: 'rocket' };
/** Advice is written for the keyboard. On a phone or a gamepad the same line names the control that is there. */
export function forInput(text: string, by: Input): string {
  if (by !== 'touch' && by !== 'pad') return text;
  const glass = by === 'touch';
  return text
    // one pass: Q becomes X on a gamepad, which must not be taken for the rocket key afterwards
    .replace(/\b([Pp]ress|[Tt]ap|[Hh]it) ([EKQJXL])\b|(^|[.!?]\s+)?\b([EKQJXL]) to\b/g, (_, verb: string | undefined, key: string, start: string | undefined, alone: string) =>
      verb ? glass ? `${match(verb, 'tap')} ${GLASS[key]}` : `${verb} ${PAD[key]}` : `${start ?? ''}${glass ? `${start === undefined ? 'tap' : 'Tap'} ${GLASS[alone]}` : PAD[alone]} to`)
    .replace(/\bspace to\b/gi, m => match(m, glass ? 'tap to' : 'A to')).replace(/\bspace\b/gi, m => match(m, glass ? 'slide' : 'A'));
}
const match = (was: string, now: string) => /^[A-Z]/.test(was) ? now[0].toUpperCase() + now.slice(1) : now;

/** Under a crash stands what to do better and how to go on: "Hold space sooner. Space to ride on". */
export const crashLine = (hint: string, by: Input): string =>
  forInput(/\bto ride (on|again)\b/i.test(hint) ? hint : `${hint.replace(/[.\s]+$/, '')}${hint ? '. ' : ''}Space to ride on`, by);

export const hex = (c: number): string => '#' + (c & 0xffffff).toString(16).padStart(6, '0');

/* ---------- characters, rooms, the fight ---------- */

export const rideWords = (who: number, gear: number): string => `${characterOf(who).name}, ${GEAR[gearFor(who, gear)].name.toLowerCase()}`;
/** 1 to 5 points as the share of a bar that is filled. */
export const share = (stat: number): number => Math.min(1, Math.max(0, stat / 5));
const count = (n: number, one: string, many: string) => `${n || 'no'} ${n === 1 ? one : many}`;
/** What the host has set, for those who cannot change it. */
export const planWords = (s: RaceSettings): string =>
  `${s.mode ? 'Against the aliens' : 'Race'} ${s.time ? 'at night' : 'at sunset'}, with ${count(s.bots, ...(s.mode ? ['alien', 'aliens'] : ['rival', 'rivals']) as [string, string])} and ${['no', 'some', 'busy'][s.traffic]} traffic. Skills ${s.skills ? 'on' : 'off'}${!s.mode && s.rockets ? ', rockets on the road' : ''}. The host decides.`;
export const roomWords = (r: Pick<OpenRoom, 'riders' | 'mode' | 'time'>): string => `${count(r.riders, 'rider', 'riders')}, ${r.mode ? 'against the aliens' : 'race'} ${r.time ? 'at night' : 'at sunset'}`;
/** What is sent to a friend: the link, and for a room on this phone also what it takes to get there. */
export const inviteWords = (l: { code: string; link: string; phone?: { address: string } | null }): string => l.phone ? `Ride with me in Duskline, room ${l.code}. Join the Wi-Fi I am on, then open ${l.link}` : `Ride with me in Duskline: ${l.link}`;
/** Over the rooms of a server. Its address may be longer than the list is wide, and then the end of a line belongs behind a slash. */
export const serverTitle = (at: string): string => `On ${at.replaceAll('/', '/\u200b')}`;
/** Instead of its rooms, when a server shows none. At home it is often the Wi-Fi that lets nobody through. */
export const serverWords = (answers: boolean | null, at: string): string => answers === null ? 'Looking for rooms.' : answers ? 'No open room right now.'
  : `It does not answer.${/^[\d.]+(:\d+)?$/.test(at) ? ' Some Wi-Fis keep phones apart: then join the hotspot of the phone with the room.' : ''}`;
export const phaseWords = (p: RacePhase): string => ({ lobby: 'At the start', countdown: 'Starting', racing: 'On the road', results: 'At the beach' })[p];
export const wonWords = (won: 'humans' | 'aliens'): string => won === 'humans' ? 'Earth keeps the beach' : 'The aliens take the beach';
