import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { createRattle } from '../../src/app/rattle.ts';
import type { GameEvent } from '../../src/game/types.ts';
import type { Against } from '../../src/game/fallen.ts';

const at = { x: 1, y: 2, z: 3 }, thud = (on: Against, hard: number, board = false, id = 'me'): GameEvent => ({ type: 'thud', id, board, on, hard, ...at }), rasp = (on: Against, slip: number, board = false): GameEvent => ({ type: 'rasp', id: 'me', board, on, slip, ...at });
const loud = (l: { gain: number }[]) => l.reduce((a, n) => a + n.gain, 0), ALL: Against[] = ['ground', 'soft', 'steel', 'stone', 'wood', 'rock', 'car'];

describe('what a fall sounds like', () => {
  it('harder is louder, on everything, for bodies and boards, and it comes from where it happens', () => {
    for (const on of ALL) for (const board of [false, true]) {
      const gain = (hard: number) => { const r = createRattle(); r.of(thud('ground', 9), 0); return r.of(thud(on, hard, board), 300); }, soft = gain(1.6), mid = gain(5), hard = gain(11);
      expect(soft.length).toBeGreaterThan(0); expect(loud(mid)).toBeGreaterThan(loud(soft) * 1.2); expect(loud(hard)).toBeGreaterThan(loud(mid) * 1.2); for (const n of [...soft, ...hard]) { expect(n).toMatchObject(at); expect(n.gain).toBeGreaterThan(0); expect(n.gain).toBeLessThan(2); }
    }
    const slow = createRattle().of(rasp('ground', 3), 0), fast = createRattle().of(rasp('ground', 12), 0); expect(loud(fast)).toBeGreaterThan(loud(slow) * 1.5); expect(createRattle().of(rasp('ground', 1.5), 0)).toEqual([]);
  });
  it('steel sounds only where there is steel', () => {
    const names = (e: GameEvent) => createRattle().of(e, 0).map(n => n.cue); for (const on of ALL) for (const board of [false, true]) expect(names(thud(on, 9, board)).includes('rail'), on).toBe(on === 'steel' || on === 'car');
    expect(names(rasp('steel', 9))).toEqual(['rail']); expect(names(rasp('soft', 9))).toEqual(['bush']); expect(names(thud('soft', 9))).toContain('bush');
  });
  it('the long landing is played once in a fall, not when he hits the car, and again in the next fall', () => {
    const r = createRattle(), cues = (e: GameEvent, ms: number) => r.of(e, ms).map(n => n.cue); expect(cues(thud('car', 25), 0)).not.toContain('crash'); expect(cues(thud('ground', 1.8), 900)).toEqual(['shove']); expect(cues(thud('ground', 8), 1500)).toContain('crash');
    for (let ms = 1600; ms < 2600; ms += 150) expect(cues(thud('ground', 6), ms)).toEqual(['shove']); expect(cues(thud('ground', 6), 9000)).toContain('crash');
    expect(cues(thud('ground', 6, false, 'zed'), 9050)).toContain('crash'); expect(cues(thud('ground', 6), 200)).toContain('crash');                              // somebody else; and the clock was set back for a new start
  });
  it('says ouch when a car hits hard, aliens in their own way, and leaves everything else alone', () => {
    const e = (hard: number): GameEvent => ({ type: 'thrown', id: 'me', carId: 3, hard, ...at }), r = createRattle(); expect(r.of(e(20), 0)[0].cue).toBe('hurt'); expect(r.of(e(20), 0, true)[0].cue).toBe('alien'); expect(r.of(e(3), 0)).toEqual([]); expect(r.of({ type: 'push' }, 0)).toEqual([]);
  });
  it('uses only sounds that are there', () => {
    const file = new URL('../../public/assets/audio/audio.json', import.meta.url); if (!existsSync(file)) return; const j = JSON.parse(readFileSync(file, 'utf8')), have = new Set(Object.values(j).flatMap(o => Object.keys((o as { takes?: object }).takes ?? {}))), r = createRattle();
    for (const on of ALL) for (const b of [false, true]) for (const hard of [2, 12]) for (const n of [...r.of(thud(on, hard, b), 0), ...r.of(rasp(on, hard, b), 0)]) expect(have.has(n.cue), n.cue).toBe(true);
  });
});
