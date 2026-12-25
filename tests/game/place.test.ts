import { describe, expect, it } from 'vitest';
import { createHazards } from '../../src/game/obstacles.ts';
import { besideFence, roadPlace } from '../../src/game/place.ts';
import { RAIL, SHOULDER, fenceAt, heightAt, type Road } from '../../src/game/track.ts';
import { TrackFlag, type Ground } from '../../src/game/types.ts';
import { realThings, worlds } from './world.ts';

/** What the falling body is told about the road has to be what the rider rides on. */
const spot = (track: Road, s: number, d: number) => {
  const t = track.at(s), l = 1 / Math.hypot(t.tx, t.tz); return { x: t.x - t.tz * l * d, z: t.z + t.tx * l * d, tx: t.tx * l, tz: t.tz * l, rx: -t.tz * l, rz: t.tx * l };
}, guarded = (track: Road, s: number, right: boolean) => (track.flagsAt(s) & (TrackFlag.Bridge | (right ? TrackFlag.RailRight : TrackFlag.RailLeft))) !== 0;
for (const [name, track, ground] of worlds as [string, Road, Ground][]) describe(`the place of a fall on the ${name}`, () => {
  const L = track.length, hazards = createHazards(name === 'real track' ? realThings : []), stops = Array.from({ length: 120 }, (_, i) => 40 + (L - 100) * i / 120);
  it('has the ground, the distances and the surface of the rider', () => {
    for (const s of stops) for (const d of [-9, -4.4, -2, 0, 3, 4.6, 8]) {
      const p = roadPlace(track, ground, hazards, null, s), q = spot(track, s, d); p.look(q.x, q.z); expect(p.s).toBeCloseTo(s, 0); expect(p.d).toBeCloseTo(d, 1); expect(p.tx * q.tx + p.tz * q.tz).toBeGreaterThan(0.999);
      expect(p.height(q.x, q.z)).toBeCloseTo(heightAt(track, ground, q.x, q.z, p.s, p.d, (track.flagsAt(p.s) & TrackFlag.Bridge) !== 0), 2);
      const over = Math.abs(p.d) - track.halfWidth(p.s, p.d), bridge = (track.flagsAt(p.s) & TrackFlag.Bridge) !== 0;
      if (Math.abs(over) > 0.05 && Math.abs(over - SHOULDER) > 0.05 && Math.abs(over - 1.36) > 0.05) expect(p.surface).toBe(bridge && over < 1.36 ? 'concrete' : over < 0 ? 'asphalt' : over < SHOULDER && !bridge ? 'gravel' : 'grass');
      expect(p.left + p.right).toBeGreaterThan(8);
    }
  });
  it('has a fence where a rail or the parapet stands, on the right side of it and nowhere else', () => {
    let n = 0; for (const s of stops) for (const right of [false, true]) {
      const near = [-4, -2, 0, 2, 4].map(o => guarded(track, s + o, right)); if (near.some(g => g !== near[0])) continue;
      const k = right ? 1 : -1, bridge = (track.flagsAt(s) & TrackFlag.Bridge) !== 0, hw = track.halfWidth(s, k), p = roadPlace(track, ground, hazards, null, s), q = spot(track, s, k * (hw + 0.2)); p.look(q.x, q.z);
      const f = p.fences.find(f => (f.nx * q.rx + f.nz * q.rz) * k < -0.9);
      if (!near[0]) { expect(f, `s ${s}`).toBeUndefined(); continue; } n++; expect(f, `s ${s} ${right ? 'right' : 'left'}`).toBeDefined(); const line = fenceAt(track, s, bridge), end = bridge ? 5 : 0;
      if (Math.abs(line - RAIL) < 0.01 || bridge && s - track.data.bridge.s0 > end && track.data.bridge.s1 - s > end) expect(besideFence(f!, q.x, q.z)).toBeCloseTo(line - 0.2, 1);
      expect(f!.from).toBe(-99); expect(f!.to).toBe(99); expect(f!.stuff).toBe(bridge ? 'stone' : 'steel');
      for (const a of [-1.5, 1.5]) {
        const h = track.halfWidth(s + a, k), e = spot(track, s + a, k * (h + fenceAt(track, s + a, bridge))); if (!bridge && Math.abs(line - RAIL) < 0.01) expect(Math.abs(besideFence(f!, e.x, e.z)), `bends with the road at ${s}`).toBeLessThan(0.12);
      }
    } expect(n).toBeGreaterThan(name === 'real track' ? 20 : 2);
  });
  it('knows where a rail begins and ends, always at the same spot', () => {
    let n = 0; for (let s = 30; s < L - 30; s++) for (const right of [false, true]) {
      if (!(guarded(track, s, right) !== guarded(track, s + 1, right))) continue; const begins = guarded(track, s + 1, right), k = right ? 1 : -1, seen: number[] = []; let clear = true;
      for (let o = 2; o < 9; o++) if (guarded(track, s - o, right) === begins || guarded(track, s + 1 + o, right) !== begins) clear = false; if (!clear) continue;
      for (const back of [2.6, 1.7, 0.9, 0.3, -0.4, -1.8]) {
        const at = s + 0.5 + (begins ? -back : back), p = roadPlace(track, ground, hazards, null, at), q = spot(track, at, k * (track.halfWidth(at, k) + 0.5)); p.look(q.x, q.z);
        const f = p.fences.find(f => (f.nx * q.rx + f.nz * q.rz) * k < -0.9); if (f) seen.push(p.s + (begins ? f.from : f.to));
      }
      expect(seen.length, `s ${s}`).toBe(6); expect(Math.max(...seen) - Math.min(...seen), `s ${s}`).toBeLessThan(0.05); expect(Math.abs(seen[0] - s - 0.5)).toBeLessThan(0.6); n++;
    } if (name === 'real track') expect(n).toBeGreaterThan(5);
  });
});
