/** JavaScript chooses the same things as the compute shader CULL in wgsl/objects.ts: here that shader once more, line by line, over all things of the real land. */
import { describe, expect, it } from 'vitest';
import { LISTS, createCull } from '../../src/engine/gl/cull.ts';
import { m4, quat, rng, v3 } from '../../src/engine/math.ts';
import { type Shot, onRoad, shot, things } from './shots.ts';

/** The shader. `near`: how close the closest decision was, so that a rounding error can be told from a mistake. */
function shader(t: ReturnType<typeof things>, o: Shot, active: boolean[], density: number, clear?: Uint32Array): { lists: Map<number, Set<number>>; near: Map<number, number> } {
  const lists = new Map<number, Set<number>>(), close = new Map<number, number>(), push = (slot: number, v: number) => { let s = lists.get(slot); if (!s) lists.set(slot, s = new Set()); s.add(v); };
  for (let i = 0; i < t.n; i++) {
    let near = 1; const less = (a: number, b: number) => { near = Math.min(near, Math.abs(a - b) / Math.max(1, Math.abs(a), Math.abs(b))); return a < b; }, f = t.sizes.subarray(i * 12, i * 12 + 12), k = t.kinds[t.kindOf[i]], slot = t.kindOf[i] * LISTS;
    if (k.small && f[10] > density) continue; const c = v3.add([f[0], f[1], f[2]], quat.rot([f[4], f[5], f[6], f[7]], v3.mul([k.center[0], k.center[1], k.center[2]], f[3]))), r = k.radius * f[3], d = Math.max(v3.len(v3.sub(c, o.eye)) - r * 0.5, 0) / (o.scale * f[3]); if (!less(d, k.lod[3])) { close.set(i, near); continue; }
    let l = 0; if (!less(d, k.lod[0])) l = 1; if (!less(d, k.lod[1])) l = 2; if (!less(d, k.lod[2])) l = 3; l = Math.min(l, k.levels - 1);
    let seen = !clear || (clear[i >> 5] >>> (i & 31) & 1) === 1; for (let p = 0; p < 6; p++) if (less(v3.dot([o.planes[p * 4], o.planes[p * 4 + 1], o.planes[p * 4 + 2]], c) + o.planes[p * 4 + 3], -r)) seen = false;
    if (seen) { const end = l + 1 < k.levels ? k.lod[l] : k.lod[3], x = Math.min(1, Math.max(0, (d / end - 0.9) * 10)); less(d / end, 0.9); const q = Math.floor(x * 255) << 20; if (x < 1) push(slot + l, i | q); if (x > 0 && l + 1 < k.levels) push(slot + l + 1, i | q | 1 << 28); }
    if (k.casts) for (let s = 0; s < 2; s++) {
      if (!active[s]) continue; const m = o.boxes[s], q = m4.clip(m, c), rows = [0, 1, 2].map(a => Math.hypot(m[a], m[a + 4], m[a + 8])); if (less(1 + r * k.stretch * rows[0], Math.abs(q[0])) || less(1 + r * k.stretch * rows[1], Math.abs(q[1])) || less(1.05, q[2])) continue;
      if (less(0.5 + (1 / rows[0] + r + 2) * rows[2], q[2])) continue; push(slot + 4 + s * 4 + Math.min(l + (s + 1 > 1 ? 1 : 0), k.levels - 1), i);
    }
    close.set(i, near);
  }
  return { lists, near: close };
}

describe.skipIf(!onRoad)('choosing what is drawn', () => {
  const t = things(), cull = createCull(t.kinds, t.sizes, t.n), check = (o: Shot, active: boolean[], density: number, clear?: Uint32Array) => {
    cull.see(clear ?? null); cull.run(o.planes, o.boxes, active, o.eye, o.scale, density); const want = shader(t, o, active, density, clear); let wrong = 0, all = 0;
    for (let slot = 0; slot < cull.count.length; slot++) {
      const got = cull.ids.subarray(cull.start[slot], cull.start[slot] + cull.count[slot]), w = want.lists.get(slot) ?? new Set<number>(), have = new Set(got); expect(have.size, 'nothing twice').toBe(got.length); all += got.length;
      // the numbers were rounded once more on the way, so a thing right on a border may fall on either side; and fades may differ by their last step
      const same = (v: number, s: Set<number>) => s.has(v) || s.has(v + (1 << 20)) || s.has(v - (1 << 20)) || (want.near.get(v & 0xfffff) ?? 1) < 2e-5; for (const v of got) if (!same(v, w)) wrong++; for (const v of w) if (!same(v, have)) wrong++;
    }
    expect(wrong).toBe(0); return all;
  };
  it('finds the same things at the same levels as the shader, along the whole road and in all directions', () => {
    let sum = 0; const rnd = rng(9); for (let s = 40; s < 4300; s += 330) sum += check(shot(s, rnd() < 0.5 ? 0 : rnd() * 6.28, 0.5 + rnd()), [true, rnd() < 0.5], rnd() < 0.5 ? 1 : 0.35 + rnd() * 0.6); expect(sum).toBeGreaterThan(20000);
  }, 60000);
  it('leaves out for the camera what a hill hides, and changes its mind wherever the lens goes on; shadows stay', () => {
    const rnd = rng(3), bits = new Uint32Array(t.n + 31 >> 5), turn = (share: number) => { for (let i = 0; i < t.n; i++) if (rnd() < share) bits[i >> 5] ^= 1 << (i & 31); }, slots = (from: number, to: number) => { let n = 0; for (let k = 0; k < t.kinds.length; k++) for (let l = from; l < to; l++) n += cull.count[k * LISTS + l]; return n; };
    const all = check(shot(900), [true, true], 1), shade = slots(4, 12); bits.fill(0); expect(check(shot(900), [true, true], 1, bits)).toBe(shade); expect(shade).toBeGreaterThan(20); turn(0.15); check(shot(900), [true, true], 1, bits); expect(slots(4, 12)).toBe(shade); expect(slots(0, 4)).toBeLessThan((all - shade) * 0.3);
    // piece after piece a few things turn, now and then all of them; the share of small things changes in between
    for (let k = 0; k < 9; k++) { turn(k === 5 ? 0.5 : 0.02); check(shot(900 + k * 16, k * 0.7), [true, k % 2 === 0], k % 3 ? 1 : 0.6, bits); } expect(check(shot(900), [true, true], 1)).toBe(all);
  }, 60000);
  it('leaves out what has been taken away, and brings it back', () => {
    const o = shot(700); cull.run(o.planes, o.boxes, [true, true], o.eye, o.scale, 1); const before = [...cull.ids.subarray(0, cull.used)].map(v => v & 0xfffff), some = before.filter((_, i) => i % 97 === 0), near = some.filter(i => v3.len(v3.sub([t.sizes[i * 12], t.sizes[i * 12 + 1], t.sizes[i * 12 + 2]], o.eye)) < 60);
    for (const i of some) cull.hide(i, 0); cull.run(o.planes, o.boxes, [true, true], o.eye, o.scale, 1); const after = new Set([...cull.ids.subarray(0, cull.used)].map(v => v & 0xfffff)); for (const i of near) expect(after.has(i)).toBe(false);                  // far ones have no size on the card, so there it does not matter
    for (const i of some) cull.hide(i, t.sizes[i * 12 + 3]); cull.run(o.planes, o.boxes, [true, true], o.eye, o.scale, 1); expect(cull.used).toBe(before.length);
  });
});
