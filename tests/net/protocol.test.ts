import { describe, expect, it } from 'vitest';
import { cleanName, cleanRoomCode, makeRoomCode } from '../../src/net/index.ts';
import {
  MAX_PRESENCE, PROTOCOL, RIDER_NUMBERS, cleanSettings, decodeLook, decodePresence, encodeLook, encodeRace, encodeRider, packRider, unpackRider, wrapAngle, USUAL } from '../../src/net/protocol.ts';
import type { RiderNetState } from '../../src/net/types.ts';
import { LOOK, blank, prng } from './sim.ts';

const QUICK = 5000;

/** Anything JSON can hold, with a taste for trouble. */
function junk(random: () => number, depth = 0): unknown {
  const pick = <T,>(list: T[]) => list[Math.floor(random() * list.length)];
  const kind = Math.floor(random() * (depth > 3 ? 5 : 8));
  if (kind === 0) return pick([null, true, false]);
  if (kind === 1) return pick([0, -1, 1e999, -1e999, NaN, 1e308, -5e-324, 2 ** 53, 0.1, 255, random() * 1e6 - 5e5]);
  if (kind === 2) return pick(['', 'lobby', 'racing', '__proto__', '\u202eevil', '<img src=x onerror=alert(1)>', '\u0000', 'x'.repeat(5000), '\ud800', '1e9']);
  if (kind <= 4) return Math.round(random() * 1000);
  if (kind <= 6) return Array.from({ length: Math.floor(random() * (depth > 1 ? 5 : 40)) }, () => junk(random, depth + 1));
  const keys = ['v', 't', 'j', 'n', 'l', 's', 'h', 'r', 'f', 'm', 'e', 'p', 'i', 'a', 'b', 'c', '__proto__', 'constructor', 'length'];
  return Object.fromEntries(Array.from({ length: Math.floor(random() * 14) }, () => [pick(keys), junk(random, depth + 1)]));
}

const randomRider = (random: () => number): RiderNetState => ({
  t: random() * 3e5 - 5000, x: random() * 4000 - 2000, y: random() * 300, z: random() * 4000 - 2000,
  vx: random() * 60 - 30, vy: random() * 10 - 5, vz: random() * 60 - 30, yaw: random() * 6.28 - 3.14, board: random() * 3 - 1.5,
  lean: random() * 2 - 1, crouch: random(), slide: random(), steer: random() * 2 - 1, s: random() * 4300, flags: Math.floor(random() * 128), score: Math.floor(random() * 5000),
});

describe('rider states', () => {
  it('survive the trip within half a step', { timeout: QUICK }, () => {
    const random = prng(1);
    for (let i = 0; i < 500; i++) {
      const newest = randomRider(random), older = { ...randomRider(random), t: newest.t - 50 };
      const wire = JSON.parse(JSON.stringify(packRider(encodeRider(newest), encodeRider(older))));
      const back = unpackRider(wire);
      expect(back).toHaveLength(2);
      for (const [a, b] of [[newest, back[0]], [older, back[1]]]) {
        expect(Math.abs(a.t - b.t)).toBeLessThanOrEqual(0.0501);
        for (const k of ['x', 'y', 'z', 'vx', 'vy', 'vz', 's', 'lean', 'crouch', 'slide', 'steer'] as const) expect(Math.abs(a[k] - b[k])).toBeLessThanOrEqual(0.00501);
        for (const k of ['yaw', 'board'] as const) expect(Math.abs(wrapAngle(a[k] - b[k]))).toBeLessThanOrEqual(0.000501);
        expect([b.flags, b.score]).toEqual([a.flags, a.score]);
      }
    }
  });

  it('stay small', { timeout: QUICK }, () => {
    const random = prng(2);
    const a = randomRider(random), b = { ...a, t: a.t - 50, x: a.x - 1.1, z: a.z + 0.6, s: a.s - 1.25, vx: a.vx - 0.3, yaw: a.yaw - 0.02 };
    expect(encodeRider(a)).toHaveLength(RIDER_NUMBERS);
    expect(JSON.stringify(packRider(encodeRider(a), encodeRider(b))).length).toBeLessThan(170);
  });

  it('turn broken numbers into harmless ones', { timeout: QUICK }, () => {
    const bad = { ...blank(), x: NaN, y: Infinity, vx: -Infinity, yaw: 1e9, lean: 77, flags: -3, score: undefined as never };
    const [out] = unpackRider(encodeRider(bad));
    expect(out).toMatchObject({ x: 0, y: 5000, vx: -90, lean: 1, flags: 0, score: 0 });
    expect(Math.abs(out.yaw)).toBeLessThanOrEqual(Math.PI);
    expect(unpackRider([1, 2, 3])).toEqual([]);
    expect(unpackRider(Array(RIDER_NUMBERS).fill('1'))).toEqual([]);
    expect(unpackRider({ length: RIDER_NUMBERS })).toEqual([]);
  });
});

describe('presence', () => {
  it('decodes 20000 pieces of junk without a complaint and into bounded values', { timeout: 15000 }, () => {
    const random = prng(3), whole = (v: number, lo: number, hi: number) => Number.isInteger(v) && v >= lo && v <= hi;
    let accepted = 0;
    for (let i = 0; i < 20000; i++) {
      let raw = junk(random);
      if (typeof raw === 'object' && raw && !Array.isArray(raw)) raw = { ...raw, v: PROTOCOL, t: random() * 1e6 };     // past the front door
      const p = decodePresence(raw, 'me');
      if (!p) continue;
      accepted++;
      const fine = whole([...p.name].length, 1, 16) && !/[<>"&\p{C}]/u.test(p.name)
        && Object.values(p.look).every((v) => whole(v, 0, 0xffffff)) && whole(p.term, 0, 1e6) && whole(p.join, 1, 1e9)
        && p.states.length <= 2 && p.states.every((s) => Object.values(s).every(Number.isFinite))
        && (!p.race || (Number.isFinite(p.race.at) && whole(p.race.seed, 0, 0xffffffff) && p.race.entrants.length <= 16
          && whole(p.race.settings.bots, 0, 15) && whole(p.race.settings.traffic, 0, 2)))
        && (!p.finish || p.finish.ms > 0) && p.emotes.ids.length <= 4 && p.emotes.ids.every((v) => whole(v, 0, 63));
      if (!fine) expect.fail(`let through: ${JSON.stringify(raw)}`);
    }
    expect(accepted).toBeGreaterThan(1000);
    expect(({} as Record<string, unknown>).v).toBeUndefined();
  });

  it('fits the limit with the longest names, a full field and everything set', { timeout: QUICK }, () => {
    const id = (i: number) => `k3v6q2rt7wacd4f${i.toString(36)}`, ids = Array.from({ length: 16 }, (_, i) => id(i));
    const rider = encodeRider({ ...blank(), t: 1.7e6, x: -2047.99, y: 412.22, z: -2047.99, vx: -33.33, vy: -11.11, vz: -33.33, yaw: -3.14, board: -1.57, s: 4289.99, score: 1e7, flags: 127, lean: -1, crouch: 1, slide: 1, steer: -1 });
    const p = {
      v: PROTOCOL, t: 259200000.1, j: 99, n: '\u{1F6F9}'.repeat(16), l: encodeLook(LOOK), s: 'finished', h: 12,
      r: encodeRace({ phase: 'racing', id: 'abcdef', seed: 0xffffffff, at: 259199999.9, settings: { mode: 1, bots: 15, traffic: 2, time: 1, skills: true, rockets: true, open: true }, entrants: ids }),
      f: ['abcdef', 183456], m: [100, 1, 2, 3, 4], e: ids.slice(0, 5).flatMap((i) => [i, -259200000.1]), p: packRider(rider, rider.map((v) => v - 9999)),
    };
    const bytes = new TextEncoder().encode(JSON.stringify(p)).length;
    expect(bytes).toBeLessThan(1200);
    expect(bytes).toBeLessThan(MAX_PRESENCE);
    const back = decodePresence(JSON.parse(JSON.stringify(p)), ids[3])!;
    expect(back.race!.entrants).toEqual(ids);
    expect(back.echo).toBe(-259200000.1);
    expect(back.states).toHaveLength(2);
    // Some hosts only accept plain identifiers as keys and at most 64 entries in a list.
    const check = (v: unknown): void => {
      if (Array.isArray(v)) { expect(v.length).toBeLessThanOrEqual(64); v.forEach(check); }
      else if (v && typeof v === 'object') for (const [k, w] of Object.entries(v)) { expect(k).toMatch(/^[A-Za-z_][\w-]*$/); check(w); }
    };
    check(p);
  });

  it('ignores other versions and keeps settings in range', { timeout: QUICK }, () => {
    expect(decodePresence({ v: PROTOCOL + 1, t: 1 }, 'me')).toBeNull();
    expect(decodePresence({ v: PROTOCOL }, 'me')).toBeNull();
    expect(cleanSettings({ bots: 999, traffic: 7 as never, mode: 9 as never }, { ...USUAL, bots: 1 })).toEqual({ ...USUAL, mode: 1, bots: 15, traffic: 2 });
    expect(cleanSettings({ bots: '4' as never, open: 1 as never }, { ...USUAL, bots: 1, traffic: 0 })).toEqual({ ...USUAL, bots: 1, traffic: 0 });
    expect(decodeLook(encodeLook(LOOK))).toEqual(LOOK);
  });
});

describe('names', () => {
  it('are readable, short and carry no tricks', { timeout: QUICK }, () => {
    for (const [raw, out] of [
      ['Mira', 'Mira'], ['  Jo\u00e3o   Silva ', 'Jo\u00e3o Silva'], ['Joa\u0303o', 'Jo\u00e3o'], ['O\'Brien', 'O\u2019Brien'], ['Tom & Jo', 'Tom + Jo'],
      ['<b>Max</b>', 'bMax/b'], ['a\u202egnp.exe', 'agnp.exe'], ['a\u200b \u200b b', 'a b'], ['line\nbreak\ttab', 'line break tab'], ['\u0000\u0007', 'Rider'],
      ['\u3164\u115f\u2800', 'Rider'], ['', 'Rider'], ['\u0301\u0301', 'Rider'], ['\u{1F6F9}\u{1F6F9}', '\u{1F6F9}\u{1F6F9}'], ['abcdefghijklmnopqrstuvwxyz', 'abcdefghijklmnop'],
      ['Z\u0300\u0301\u0302\u0303\u0304\u0305\u0306algo', 'Z\u0300\u0301algo'], ['\ud83d', 'Rider'], ['\u5c71\u7530', '\u5c71\u7530'], ['\u0645\u0631\u064a\u0645', '\u0645\u0631\u064a\u0645'],
    ]) expect(cleanName(raw)).toBe(out);
    for (const raw of [null, undefined, 7, {}, [], true]) expect(cleanName(raw)).toBe('Rider');
  });

  it('come out the same when cleaned twice, whatever goes in', { timeout: 15000 }, () => {
    const random = prng(4), spice = [0x20, 0x26, 0x27, 0x3c, 0x300, 0x301, 0x1100, 0x1161, 0x11a8, 0x200d, 0x202e, 0x2066, 0xfe0f, 0xd800, 0x3164, 0x1f1e9, 0x1f1ea, 0x65];
    for (let i = 0; i < 5000; i++) {
      const raw = Array.from({ length: Math.floor(random() * 30) }, () => String.fromCodePoint(random() < 0.5 ? spice[Math.floor(random() * spice.length)] : Math.floor(random() * 0x10ffff))).join('');
      const once = cleanName(raw);
      expect(cleanName(once)).toBe(once);
      expect([...once].length >= 1 && [...once].length <= 16).toBe(true);
    }
  });
});

describe('room codes', () => {
  it('are friendly and always valid', { timeout: QUICK }, () => {
    const random = prng(5), seen = new Set<string>();
    for (let i = 0; i < 20000; i++) {
      const code = makeRoomCode(random);
      expect(code).toMatch(/^[a-z]{3,6}-[a-z]{3,6}-\d\d$/);
      expect(code.length).toBeLessThanOrEqual(16);
      expect(cleanRoomCode(code)).toBe(code);
      seen.add(code);
    }
    expect(seen.size).toBeGreaterThan(19000);
  });

  it('are found in whatever people type and paste', { timeout: QUICK }, () => {
    for (const [raw, out] of [
      ['Amber Gull 42', 'amber-gull-42'], [' AMBER_GULL_42 ', 'amber-gull-42'], ['amber\u2013gull\u201442', 'amber-gull-42'], ['amber--gull---42-', 'amber-gull-42'],
      ['https://ride.example.com/?room=amber-gull-42', 'amber-gull-42'], ['Join me: https://x.io/a?lang=de&room=Amber%20Gull%2042#top', 'amber-gull-42'],
      ['https://ride.example.com/#amber-gull-42', 'amber-gull-42'], ['https://ride.example.com/a#Amber%20Gull%2042', 'amber-gull-42'],
      ['https://ride.example.com/', ''], ['https://ride.example.com/?test&bar=256#', ''], ['\u00c1mber', 'amber'], ['../../etc/passwd', 'etc-passwd'],
      ['<script>', 'script'], ['', ''], ['---', ''], ['a-very-long-code-indeed', 'a-very-long-code'], ['?room=%E0%A4%A', 'e0a4a'],
    ]) expect(cleanRoomCode(raw)).toBe(out);
    for (const raw of [null, undefined, 42, {}]) expect(cleanRoomCode(raw)).toBe('');
  });
});
