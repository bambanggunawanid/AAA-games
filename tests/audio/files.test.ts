import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync, readdirSync, statSync } from 'node:fs';
import { join } from 'node:path';
import type { Cue } from '../../src/audio/types.ts';
import type { Sheet } from '../../src/audio/engine.ts';
import { createWalls } from '../../src/audio/walls.ts';

const assets = new URL('../../public/assets/', import.meta.url).pathname, dir = join(assets, 'audio'), index = join(dir, 'audio.json'), road = join(assets, 'world/track.json');
const CUES: Cue[] = ['count', 'go', 'push', 'glove', 'crash', 'bump', 'rail', 'crack', 'close_pass', 'overtake', 'overtaken', 'finish', 'win', 'ui_move', 'ui_ok', 'ui_back', 'join', 'leave', 'horn', 'gull', 'cheer'];

describe.runIf(existsSync(index))('sound files', () => {
  const s: Sheet = existsSync(index) && JSON.parse(readFileSync(index, 'utf8'));
  it('hold a take for every cue and for the life beside the road', () => { for (const c of [...CUES, 'pass', 'dove', 'quail', 'finch', 'hawk', 'results']) expect((s.cues.takes[c] ?? s.short.takes[c])?.length, c).toBeGreaterThan(0); });
  it('keep takes apart and behind the click', () => {
    for (const sheet of [s.cues, s.short]) {
      const all = Object.values(sheet.takes).flat().sort((a, b) => a[0] - b[0]);
      expect(all[0][0]).toBeGreaterThan(0.3); for (let i = 1; i < all.length; i++) expect(all[i][0]).toBeGreaterThan(all[i - 1][0] + all[i - 1][1] + 0.1);
    }
  });
  it('have loops of whole bars with room for the upbeat', () => { for (const l of [s.title, s.ride]) { const bars = l.length * l.bpm / 60 / 4; expect(bars).toBeCloseTo(Math.round(bars), 6); expect(l.start).toBeGreaterThan(0.17 + 0.28); } expect(s.ride.files).toHaveLength(3); });
  it('exist in both formats and stay under 5 MB together', () => {
    for (const f of [s.cues.file, s.short.file, ...s.title.files, ...s.ride.files]) for (const e of ['.ogg', '.mp3']) expect(statSync(join(dir, f + e)).size).toBeGreaterThan(1e4);
    expect(readdirSync(dir).reduce((n, f) => n + statSync(join(dir, f)).size, 0)).toBeLessThan(5e6);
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
