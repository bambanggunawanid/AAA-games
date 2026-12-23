import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import type { Cue } from '../../src/audio/types.ts';
import type { Sheet } from '../../src/audio/engine.ts';
import { createWalls } from '../../src/audio/walls.ts';

const assets = new URL('../../public/assets/', import.meta.url).pathname, dir = join(assets, 'audio'), index = join(dir, 'audio.json'), road = join(assets, 'world/track.json');
// A record and not a list, so that a cue that is added to the type and forgotten here does not compile.
const EVERY: Record<Cue, 1> = {
  count: 1, go: 1, push: 1, glove: 1, crash: 1, bump: 1, rail: 1, crack: 1, close_pass: 1, overtake: 1, overtaken: 1, finish: 1, win: 1, firework: 1, lamp: 1, cone: 1, bush: 1, ui_move: 1, ui_ok: 1, ui_back: 1, join: 1, leave: 1, horn: 1, gull: 1, cheer: 1,
  rocket: 1, explosion: 1, board_blast: 1, plasma: 1, plasma_hit: 1, zap: 1, lock: 1, pickup: 1, shove: 1, hurt: 1, blocked: 1, denied: 1, ready: 1, unlock: 1,
  skill_wind: 1, skill_glue: 1, skill_quake: 1, skill_dash: 1, skill_bullet: 1, skill_leap: 1, skill_blink: 1, skill_well: 1, ufo_arrive: 1, beam_warn: 1, beam_fire: 1, alien: 1, defeat: 1,
}, CUES = Object.keys(EVERY) as Cue[];
const OLD: Cue[] = ['count', 'go', 'push', 'glove', 'crash', 'bump', 'rail', 'crack', 'close_pass', 'overtake', 'overtaken', 'finish', 'win', 'ui_move', 'ui_ok', 'ui_back', 'join', 'leave', 'horn', 'gull', 'cheer'];

describe.runIf(existsSync(index))('sound files', () => {
  const s: Sheet = existsSync(index) && JSON.parse(readFileSync(index, 'utf8'));
  it('hold a take for every cue and for the life beside the road', () => { for (const c of [...CUES, 'pass', 'dove', 'quail', 'finch', 'hawk', 'stride', 'frog', 'owl', 'results']) expect((s.cues.takes[c] ?? s.short.takes[c] ?? s.fight!.takes[c])?.length, c).toBeGreaterThan(0); });
  it('keep takes apart and behind the click', () => {
    for (const sheet of [s.cues, s.short, s.fight!, s.hums!]) {
      const all = Object.values(sheet.takes).flat().sort((a, b) => a[0] - b[0]);
      expect(all[0][0]).toBeGreaterThan(0.3); for (let i = 1; i < all.length; i++) expect(all[i][0]).toBeGreaterThan(all[i - 1][0] + all[i - 1][1] + 0.1);
    }
  });
  it('have loops of whole bars with room for the upbeat', () => { for (const l of [s.title, s.ride]) { const bars = l.length * l.bpm / 60 / 4; expect(bars).toBeCloseTo(Math.round(bars), 6); expect(l.start).toBeGreaterThan(0.17 + 0.28); } expect(s.ride.files).toHaveLength(3); });
  it('exist in both formats and stay under 6.3 MB together', () => {
    for (const f of [s.cues.file, s.short.file, s.fight!.file, s.hums!.file, ...s.title.files, ...s.ride.files]) for (const e of ['.ogg', '.mp3']) expect(statSync(join(dir, f + e)).size).toBeGreaterThan(1e4);
    expect(readdirSync(dir).reduce((n, f) => n + statSync(join(dir, f)).size, 0)).toBeLessThan(6.3e6);
    for (const c of OLD) expect(s.fight!.takes[c], c).toBeUndefined();                 // the first chapter's sounds stay what they were
  });
});

describe.runIf(existsSync(road))('the real road', () => {
  const { cols } = (existsSync(road) ? JSON.parse(readFileSync(road, 'utf8')) : {}) as { cols: Record<'x' | 'z' | 'flags' | 'hwl' | 'hwr', number[]> };
  it('closes in where the map says rock on both sides, and nowhere else', () => {
    const both = cols.flags.findIndex((f, i) => (f & 24) === 24 && (cols.flags[i + 20] & 24) === 24) + 10, open = cols.flags.findIndex((f, i) => !(f & 24) && !(cols.flags[Math.min(i + 40, cols.flags.length - 1)] & 24)) + 20;
    const at = (i: number) => { const w = createWalls({ cols }), fx = cols.x[i + 1] - cols.x[i], fz = cols.z[i + 1] - cols.z[i]; let r = w(cols.x[i], cols.z[i], fx, fz, 0.016); for (let k = 0; k < 200; k++) r = w(cols.x[i], cols.z[i], fx, fz, 0.016); return r; };
    expect(both).toBeGreaterThan(10); expect(at(both).left).toBeCloseTo(1); expect(at(both).right).toBeCloseTo(1); expect(at(open)).toMatchObject({ left: 0, right: 0 });
  });
});
