import { existsSync, readFileSync } from 'node:fs';
import { join } from 'node:path';
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest';
import type { Shared } from '../../src/engine/engine.ts';
import { parseGltf, type Files, type Gltf } from '../../src/engine/files.ts';
import { m4, quat, rng, v3, type Mat4, type V3 } from '../../src/engine/math.ts';
import type { SkinDraw } from '../../src/engine/scene.ts';
import { browOf, createRiders, type RiderView } from '../../src/engine/riders.ts';
import { makeBody, makeRig, type Body, type Rig } from '../../src/engine/skeleton.ts';
import { CHARACTERS, usualLook, type GearId } from '../../src/game/roster.ts';
import { RiderFlags as F } from '../../src/net/types.ts';

/** Every character on every gear, drawn as the game draws them and read back from what goes to the scene. */
const models = join(import.meta.dirname, '../../public/assets/models'), ALL = ['rider_a', 'rider_b', 'rider_c', 'rider_d', 'rider_e', 'rider_f', 'alien_a', 'alien_b', 'rider_anim', 'board', 'gear', 'hover'], NEEDED = ['rider_a', 'rider_b', 'rider_anim', 'board', 'gear'];
const files = { bytes: async (p: string) => { const b = readFileSync(join(models, p)); return b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength); } } as unknown as Files;
type State = Record<string, unknown>;
interface Drawn { model: string; m: Mat4; prev: Mat4 }
const OLD = ['idle', 'cruise', 'tuck', 'push', 'cheer', 'airbrake', 'carve_heel', 'carve_toe', 'slide_heel', 'slide_toe', 'bail'], flat = (g: Gltf) => g.nodes.filter(n => n.mesh >= 0).map(n => /^(.+?)_LOD\d$/.exec(n.name)?.[1] ?? n.name);
const degrees = (a: V3, b: V3) => Math.acos(Math.min(1, v3.dot(v3.norm(a), v3.norm(b)))) * 180 / Math.PI, away = (a: V3, b: V3) => v3.len(v3.sub(a, b));

describe.skipIf(!NEEDED.every(n => existsSync(join(models, `${n}.glb`))))('riders and their gear', () => {
  const store = new Map<string, Gltf>(), random = Math.random; let loaded: string[];
  beforeAll(async () => { for (const n of ALL) if (existsSync(join(models, `${n}.glb`))) store.set(n, await parseGltf(files, `${n}.glb`)); loaded = [...store.keys()]; }, 30000);
  beforeEach(() => { Math.random = rng(3); }); afterEach(() => { Math.random = random; });

  const boxOf = (g: Gltf, mesh: number) => { const min: V3 = [9, 9, 9], max: V3 = [-9, -9, -9]; for (const p of g.meshes[mesh].prims) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i++) { min[i % 3] = Math.min(min[i % 3], P[i]); max[i % 3] = Math.max(max[i % 3], P[i]); } } return { min, max }; };
  const stage = (list: Iterable<string> = loaded, swap: Record<string, Gltf> = {}, atOnce = true) => {
    const gltf = new Map<string, Gltf>(), known = new Map<string, unknown>(), asked = new Set<string>(); let skins: SkinDraw[] = [], parts: Drawn[] = [], time = 1;
    const bring = (n: string) => { const g = swap[n] ?? store.get(n); if (!g) return; gltf.set(n, g); for (const o of g.nodes) if (o.mesh >= 0) { const name = /^(.+?)_LOD\d$/.exec(o.name)?.[1] ?? `${n}/${o.name}`; known.set(name, { pivot: o.t, ...boxOf(g, o.mesh) }); } }; for (const n of list) bring(n);
    const riders = createRiders({ lib: { gltf, models: known }, scene: { addSkinned: (o: SkinDraw) => { skins.push({ ...o, joints: o.joints.slice(), prev: o.prev.slice() }); }, add: (o: Drawn) => { parts.push({ ...o, m: o.m.slice(), prev: o.prev.slice() }); } }, need: (f: string) => { asked.add(f); return gltf.has(f); } } as unknown as Shared, atOnce)!;
    const views = new Map<string, RiderView>();
    /** Sets or changes a rider and draws everybody for some frames; everybody rolls along +Z. */
    const ride = (id: string, who: number, gear: number, s: State = {}, frames = 1, dt = 1 / 60, eye?: V3) => {
      const was = views.get(id)?.state, v = { id, look: { ...usualLook(who), gear: gear as GearId }, up: [0, 1, 0], state: { x: was?.x ?? 0, y: 0, z: was?.z ?? 0, vx: 0, vy: 0, yaw: 0, s: 0, crouch: 0, lean: 0, slide: 0, board: 0, flags: 0, steer: 0, speed: 14, vz: s.speed ?? 14, ...s } } as unknown as RiderView; views.set(id, v);
      for (let i = 0; i < frames; i++) { time += dt; skins = []; parts = []; for (const o of views.values()) o.state.z += o.state.vz * dt; riders.draw([...views.values()], dt, time, eye ?? [v.state.x, 1, v.state.z + 3], () => 0); } return { skin: skins[[...views.keys()].indexOf(id)], parts, at: [v.state.x, 0, v.state.z] as V3, names: parts.map(p => p.model) };
    };
    return { riders, ride, bring, asked, views, all: () => ({ skins, parts }) };
  };
  const rigs = new Map<string, Rig>(), bodies = new Map<string, Body>(), rigOf = (m: string) => { let r = rigs.get(m); if (!r) { rigs.set(m, r = makeRig(store.get(m)!)); bodies.set(m, makeBody(store.get(m)!, r)); } return r; };
  const point = (m: Float32Array, j: number, p: V3): V3 => [0, 4, 8].map(r => m[j * 12 + r] * p[0] + m[j * 12 + r + 1] * p[1] + m[j * 12 + r + 2] * p[2] + m[j * 12 + r + 3]) as V3;
  const bone = (s: SkinDraw, n: string): V3 => { const r = rigOf(s.model), j = r.at.get(n)!; return point(s.joints, j, [r.restP[j * 3], r.restP[j * 3 + 1], r.restP[j * 3 + 2]]); };
  const lowest = (d: Drawn): number => { const g = store.get('gear')!, n = g.nodes.find(o => o.name === `${d.model}_LOD1`)!; let y = 9; for (const p of g.meshes[n.mesh].prims) { const P = p.attrs.POSITION.data; for (let i = 0; i < P.length; i += 3) y = Math.min(y, m4.point(d.m, [P[i], P[i + 1], P[i + 2]])[1]); } return y; };
  const part = (parts: Drawn[], n: string) => parts.find(p => p.model === n)!, ahead = (m: Mat4): V3 => [m[8], m[9], m[10]], finite = (o: { skins: SkinDraw[]; parts: Drawn[] }) => o.skins.every(k => k.joints.every(Number.isFinite)) && o.parts.every(p => p.m.every(Number.isFinite));
  /** How deep wrists and hands are inside trunk, helmet or legs. */
  const inside = (s: SkinDraw): number => {
    const r = rigOf(s.model), b = bodies.get(s.model)!; let worst = 0; const end: V3[] = []; for (let k = 0; k < 18; k++) { const j = b.bone[k], v = quat.rot(r.restQ.subarray(j * 4, j * 4 + 4), [b.at[k * 3], b.at[k * 3 + 1], b.at[k * 3 + 2]]); end.push(point(s.joints, j, [r.restP[j * 3] + v[0], r.restP[j * 3 + 1] + v[1], r.restP[j * 3 + 2] + v[2]])); }
    for (const k of ['l', 'r']) { const E = bone(s, `lowerarm_${k}`), W = bone(s, `hand_${k}`); for (const [p, thick] of [[W, b.hand], [v3.mix(E, W, 0.6), b.fore[1]]] as [V3, number][]) for (let c = 0; c < 9; c++) { const a = end[c * 2], d = v3.sub(end[c * 2 + 1], a), t = Math.min(1, Math.max(0, v3.dot(v3.sub(p, a), d) / (v3.dot(d, d) + 1e-9))); worst = Math.max(worst, thick + b.r[c * 2] + (b.r[c * 2 + 1] - b.r[c * 2]) * t - away(p, v3.mad(a, d, t))); } } return worst;
  };
  const any = (r: () => number): State => { const s: State = { speed: r() < 0.15 ? 0 : 2 + r() * 24, crouch: r() < 0.5 ? 0 : 1, lean: r() * 2 - 1, flags: 0 }, m = r() * 9 | 0; if (m === 0) s.flags = F.Pushing; if (m === 1) s.flags = F.Airborne | F.Skill; if (m === 2) s.flags = F.Struck; if (m === 3) s.brake = 1; if (m === 4) s.flags = F.Finished; if (m > 6) Object.assign(s, { slide: 1, board: (r() < 0.5 ? -1 : 1) * (0.4 + r()) }); for (const f of [F.Armed, F.Drone, F.Lamp, F.Jet]) if (r() < 0.5) (s.flags as number) |= f; return s; };

  it('gives every character the own body, and a stand-in until it is there', () => {
    const st = stage(['rider_a', 'rider_b', 'rider_anim', 'board']); for (const c of CHARACTERS) { const o = st.ride('p', c.id, c.gears[0]); expect(o.skin.model).toBe(c.id === 0 ? 'rider_a' : c.id === 1 ? 'rider_b' : c.id & 1 ? 'rider_b' : 'rider_a'); expect(st.asked.has(c.model)).toBe(true); }
    expect(st.asked.has('gear') && st.asked.has('hover')).toBe(true); expect(finite(st.all())).toBe(true);
    const last = CHARACTERS.find(c => c.id > 1 && loaded.includes(c.model)); if (!last) return; st.ride('q', last.id, last.gears[0], {}, 5); st.bring(last.model); const o = st.ride('q', last.id, last.gears[0]); expect(o.skin.model).toBe(last.model); expect(o.skin.prev).toEqual(o.skin.joints);
  });
  it('measures a character that arrives in the middle of a ride in small pieces, with a stand-in until then', () => {
    const last = CHARACTERS.find(c => c.id > 1 && loaded.includes(c.model)); if (!last) return; const st = stage(['rider_a', 'rider_b', 'rider_anim', 'board', 'gear', 'hover'], {}, false); st.ride('q', last.id, last.gears[0], {}, 3); st.bring(last.model);
    const stood = st.ride('q', last.id, last.gears[0]).skin.model; expect(stood).toMatch(/^rider_[ab]$/); let steps = 0, worst = 0; for (;;) { const t = performance.now(), more = st.riders.prepare(0, false); worst = Math.max(worst, performance.now() - t); if (!more) break; steps++; expect(st.ride('q', last.id, last.gears[0]).skin.model).toMatch(steps < 5 ? /^rider_[ab]$/ : /./); }
    const t = performance.now(), o = st.ride('q', last.id, last.gears[0]), first = performance.now() - t; expect(o.skin.model).toBe(last.model); expect(steps).toBeGreaterThan(8); if (process.env.TELL) process.stderr.write(`  ${last.model} in ${steps} pieces, the longest ${worst.toFixed(1)} ms, first picture ${first.toFixed(1)} ms\n`);
    expect(st.riders.prepare(0, false)).toBe(false); for (const c of loaded) st.bring(c); while (st.riders.prepare(50)); for (const c of CHARACTERS) if (loaded.includes(c.model)) expect(st.ride('q', c.id, c.gears[0]).skin.model).toBe(c.model);
  });
  it('works out a new pose of the own rider in every picture, of others as often as one can see it, and lets them go over into it without a jump', () => {
    /** A second of leaning to and fro with a hand on the road: how often the height under that hand was asked for, which is once a pose, and how far the other hand went at most from one picture to the next. */
    const run = (hero: boolean, far: number, seen?: () => boolean) => {
      Math.random = rng(3); const st = stage(); st.ride('p', 0, 0, { flags: F.HandDown }, 30); const v = st.views.get('p')!; v.hero = hero; let asked = 0, last: V3 | null = null, most = 0, poses = 0;
      for (let i = 0; i < 60; i++) { const s = v.state as unknown as State, t = i / 60; s.lean = Math.sin(t * 5); s.z = (s.z as number) + 14 / 60; asked = 0; const { skins } = st.all(), n = skins.length; st.riders.draw([v], 1 / 60, 2 + t, [s.x as number, 1, (s.z as number) - far], () => { asked++; return 0; }, [], seen); const k = bone(skins[n], 'hand_l'), rel = v3.sub(k, [s.x as number, 0, s.z as number]); if (last && i > 12) most = Math.max(most, away(rel, last)); last = rel; poses += asked; }
      return { poses, most };
    };
    const all = run(false, 8), own = run(true, 8, () => true), near = run(false, 8, () => true), mid = run(false, 30, () => true), gone = run(false, 8, () => false); expect(own.poses).toBe(all.poses);
    for (const [r, least, most] of [[near, 28, 32], [mid, 14, 18], [gone, 7, 10]] as const) { const poses = 60 - (all.poses - r.poses); expect(poses).toBeGreaterThanOrEqual(least); expect(poses).toBeLessThanOrEqual(most); expect(r.most).toBeLessThan(1.5 * all.most); }
  });
  it('changes gear without smearing and picks what a character can ride', () => {
    const st = stage(); st.ride('p', 0, 0, {}, 5); const o = st.ride('p', 0, 1); expect(o.names.sort()).toEqual(['skate_l', 'skate_r']); for (const p of o.parts) expect(p.prev).toEqual(p.m); expect(o.skin.prev).toEqual(o.skin.joints); const again = st.ride('p', 0, 1); expect(again.parts[0].prev).not.toEqual(again.parts[0].m);
    expect(st.ride('p', 0, 3).names).toContain('deck');                                  // a hoverboard is for aliens: back to the longboard
    const off = st.ride('p', 0, 0, { flags: F.Lamp }); expect(part(off.parts, 'headlamp').prev).toEqual(part(off.parts, 'headlamp').m);       // a part that comes later does not start at the origin
  });
  it('a board without its rider never sinks into the road and comes to lie flat on it', () => {
    for (const [who, gear, model, file] of [[0, 0, 'deck', 'board'], [6, 3, 'hover_a', 'hover'], [7, 3, 'hover_b', 'hover'], [2, 2, 'jetboard', 'gear']] as const) {
      const g = store.get(file), mesh = g?.nodes.find(n => n.name === `${model}_LOD0`)?.mesh; if (g === undefined || mesh === undefined || !CHARACTERS[who].gears.includes(gear)) continue; const { min, max } = boxOf(g, mesh);
      let deepest = 9, tilt = 0; for (let n = 0; n < 12; n++) for (const dt of [1 / 60, 1 / 25]) {
        const st = stage(); st.ride('p', who, gear, { speed: 18 }, 4, dt); let last: Mat4 | null = null;
        for (let t = 0; t < 4; t += dt) { const o = st.ride('p', who, gear, { speed: 18 * Math.max(0, 1 - t / 2), flags: F.Crashed }, 1, dt), m = part(o.parts, model).m; last = m; for (let c = 0; c < 8; c++) deepest = Math.min(deepest, m4.point(m, [c & 1 ? min[0] : max[0], c & 2 ? min[1] : max[1], c & 4 ? min[2] : max[2]])[1]); }
        tilt = Math.max(tilt, degrees([0, 1, 0], [last![4], Math.abs(last![5]), last![6]])); if (last![5] < 0) tilt = Math.max(tilt, degrees([0, -1, 0], [last![4], last![5], last![6]]));
      }
      expect([model, deepest > -0.005, tilt < 4], `${model}: ${(deepest * 100).toFixed(1)} cm, ${tilt.toFixed(1)} degrees`).toEqual([model, true, true]);
    }
  });
  it('keeps the launcher until the last rocket has left it', () => {
    const st = stage(); st.riders.aim('p', true); st.ride('p', 0, 0, { flags: F.Armed }, 60); st.riders.play('p', 'fire'); st.riders.aim('p', false); const o = st.ride('p', 0, 0, { flags: 0 }, 3); expect(o.names).toContain('launcher'); expect(st.riders.muzzle('p')).not.toBeNull();
    expect(st.ride('p', 0, 0, { flags: 0 }, 150).names).not.toContain('launcher'); st.ride('p', 0, 0, { flags: F.Armed }, 10); expect(st.ride('p', 0, 0, { flags: F.Armed | F.Crashed }, 1).names).toContain('launcher'); expect(st.ride('p', 0, 0, { flags: F.Crashed }, 1).names).not.toContain('launcher');
  });
  it('does not smear anybody who is put somewhere else', () => {
    const st = stage(); st.ride('p', 0, 0, { speed: 20 }, 10); const z = st.views.get('p')!.state.z, on = st.ride('p', 0, 0, { speed: 20 }); expect(on.skin.prev).not.toEqual(on.skin.joints);
    const o = st.ride('p', 0, 0, { speed: 20, z: z + 20 }); expect(o.skin.prev).toEqual(o.skin.joints); for (const p of o.parts) expect(p.prev).toEqual(p.m);
  });
  it('rolls on wheel shoes: frames stay below the soles and touch the road', () => {
    const st = stage(), low = (s: State, n = 40) => { const o = st.ride('p', 3, 1, s, n); return ['skate_l', 'skate_r'].map(k => lowest(part(o.parts, k)));  };
    for (const s of [{}, { crouch: 1 }, { lean: -1 }, { lean: 1 }, { slide: 1, board: 1.3, lean: -0.7 }, { slide: 1, board: -1.3, lean: 0.7 }, { speed: 0 }] as State[]) for (const y of low(s)) {  expect(y).toBeGreaterThan(-0.02); expect(y).toBeLessThan(0.025); }
    const o = st.ride('p', 3, 1, { slide: 1, board: 1.3 }, 60), toe = (k: string) => ahead(part(o.parts, `skate_${k}`).m); expect(degrees(toe('l'), [Math.sin(1.3), 0, Math.cos(1.3)])).toBeLessThan(12); expect(degrees(toe('r'), [Math.sin(1.3), 0, Math.cos(1.3)])).toBeLessThan(12); expect(st.riders.wheels('p')).toHaveLength(2);
  });
  it('strides with both legs in turn', () => {
    const st = stage(), up = [0, 0]; let push = 0; st.ride('p', 3, 1, {}, 30); for (let i = 0; i < 160; i++) { push = (push + 1 / 60 / 0.62) % 1; const o = st.ride('p', 3, 1, { flags: F.Pushing, push, speed: 6 }); if (i > 30) ['skate_l', 'skate_r'].forEach((k, f) => { up[f] = Math.max(up[f], lowest(part(o.parts, k))); }); } expect(up[0]).toBeGreaterThan(0.05); expect(up[1]).toBeGreaterThan(0.05);
  });
  it('puts jets behind the deck of the jet board', () => {
    const st = stage(), o = st.ride('p', 5, 2, { flags: F.Jet }, 10), jets = st.riders.jets('p')!; expect(o.names).toContain('jetboard'); expect(o.names).not.toContain('deck'); expect(o.names).toContain('board/wheel_fl'); expect(jets).toHaveLength(2); for (const j of jets) { expect(j.p[2] - o.at[2]).toBeCloseTo(-0.55, 1); expect(j.p[1]).toBeGreaterThan(0.08); expect(degrees(j.d, [0, 0, -1])).toBeLessThan(1); } st.ride('p', 5, 0); expect(st.riders.jets('p')).toBeNull();
  });
  it.skipIf(!existsSync(join(models, 'hover.glb')))('floats on the own hoverboard, feet on its deck', () => {
    const st = stage(); for (const [who, name] of [[6, 'hover_a'], [7, 'hover_b']] as const) { const o = st.ride('p', who, 3, {}, 30); expect(o.names).toEqual([name]); expect(st.riders.wheels('p')).toBeNull(); for (const k of ['l', 'r']) { const f = bone(o.skin, `foot_${k}`), rest = rigOf(o.skin.model); expect(f[1] - rest.restP[rest.at.get(`foot_${k}`)! * 3 + 1]).toBeGreaterThan(0.31); expect(f[1]).toBeLessThan(0.5); expect(Math.abs(f[0])).toBeLessThan(0.17); } for (const p of st.riders.hover('p')!) { expect(p[1]).toBeGreaterThan(0.15); expect(p[1]).toBeLessThan(0.28); } }
    st.ride('p', 0, 0); expect(st.riders.hover('p')).toBeNull();
  });
  it('carries the launcher on the back and aims it down the road from both hands', { timeout: 40000 }, () => {
    for (const who of [0, 1, 2, 3]) for (const gear of [0, 1, 2]) for (const s of [{}, { crouch: 1 }, { lean: -0.8 }, { slide: 1, board: 0.6, lean: -0.5 }] as State[]) {
      const st = stage(), carried = st.ride('p', who, gear, { ...s, flags: F.Armed }, 40), back = part(carried.parts, 'launcher').m, chest = bone(carried.skin, 'spine_03'); expect(away(m4.point(back, [0, 0.085, 0]), chest)).toBeLessThan(0.42); expect(degrees(ahead(back), [0, 0, 1])).toBeGreaterThan(20);
      st.riders.aim('p', true); const o = st.ride('p', who, gear, { ...s, flags: F.Armed }, 60), m = part(o.parts, 'launcher').m; expect(degrees(ahead(m), [0, 0, 1])).toBeLessThan(s.lean && !s.board ? 5 : 3);
      expect(away(st.riders.muzzle('p')!, m4.point(m, [0, 0.085, 0.45]))).toBeLessThan(1e-3); expect(away(m4.point(m, [0, 0, 0]), bone(o.skin, 'hand_r'))).toBeLessThan(0.12); expect(away(m4.point(m, [0, -0.03, 0.3]), bone(o.skin, 'hand_l'))).toBeLessThan(0.14); expect(inside(o.skin)).toBeLessThan(0.05);
      st.riders.aim('p', false); st.ride('p', who, gear, s, 30); expect(st.riders.muzzle('p')).toBeNull();           // lowered first, then gone
    }
  });
  it('plays gestures once, over whatever the legs do', { timeout: 40000 }, () => {
    for (const gear of [0, 1]) for (const [clip, seconds] of [['shove_l', 0.45], ['shove_r', 0.45], ['cast', 0.7], ['signal', 0.6], ['stomp', 0.7]] as const) {
      const st = stage(), still = stage(); for (const x of [st, still]) { Math.random = rng(3); x.ride('p', 0, gear, {}, 30); } st.riders.play('p', clip); let most = 0, feet = 0; const n = Math.round(seconds * 60) + 40;
      for (let i = 0; i < n; i++) { const o = st.ride('p', 0, gear), q = still.ride('p', 0, gear); for (const k of ['l', 'r']) most = Math.max(most, away(bone(o.skin, `hand_${k}`), bone(q.skin, `hand_${k}`))); if (clip !== 'stomp') feet = Math.max(feet, away(bone(o.skin, 'foot_l'), bone(q.skin, 'foot_l'))); }
      expect(most).toBeGreaterThan(0.2); expect(feet).toBeLessThan(0.03); const end = bone(st.ride('p', 0, gear).skin, 'hand_l'), was = bone(still.ride('p', 0, gear).skin, 'hand_l'); expect(away(end, was)).toBeLessThan(0.05);
    }
    const st = stage(); st.riders.play('nobody', 'cast'); st.ride('p', 0, 0); for (const n of ['', 'cruise', 'bail', 'dance', 'zap']) st.riders.play('p', n); expect(finite((st.ride('p', 0, 0, {}, 3), st.all()))).toBe(true);
  });
  it('kicks the muzzle when it fires, even from the back', () => { const st = stage(), S = { flags: F.Armed }; st.ride('p', 0, 0, S, 20); st.riders.play('p', 'fire'); const o = st.ride('p', 0, 0, S, 14); expect(degrees(ahead(part(o.parts, 'launcher').m), [0, 0, 1])).toBeLessThan(25); expect(degrees(ahead(part(st.ride('p', 0, 0, S, 60).parts, 'launcher').m), [0, 0, 1])).toBeGreaterThan(20); });
  it('is followed by a drone that lags, spins and is kicked by its own shots', () => {
    const st = stage(), S = { flags: F.Drone }; expect(st.riders.drone('p')).toBeNull(); const o = st.ride('p', 0, 0, S, 90), d = st.riders.drone('p')!; expect(d[2] - o.at[2]).toBeCloseTo(0.5, 1); expect(d[0]).toBeCloseTo(0.85, 1); expect(Math.abs(d[1] - 2.2)).toBeLessThan(0.1); expect(o.names.filter(n => n === 'drone_rotor')).toHaveLength(4);
    st.riders.play('p', 'zap'); let far = 9; for (let i = 0; i < 12; i++) { const q = st.ride('p', 0, 0, S); far = Math.min(far, st.riders.drone('p')![2] - q.at[2]); } expect(far).toBeLessThan(0.35); const q = st.ride('p', 0, 0, S, 90); expect(st.riders.drone('p')![2] - q.at[2]).toBeCloseTo(0.5, 1);
    const hold = stage(); for (let i = 0; i < 60; i++) { hold.ride('p', 0, 0, S); hold.views.get('p')!.state.z = 0; } const h = hold.riders.drone('p')!; expect(Math.hypot(h[0] - 0.85, h[2] - 0.5)).toBeLessThan(0.45);      // a picture that stands still keeps it there, too
    st.views.get('p')!.state.x = 1; const r = st.ride('p', 0, 0, S, 2); expect(st.riders.drone('p')![0]).toBeLessThan(1.35); expect(r.at[0]).toBe(1); st.ride('p', 0, 0); expect(st.riders.drone('p')).toBeNull();
  });
  it('wears the lamp on the brow, shining ahead', () => {
    for (const m of loaded.filter(n => /^(rider_[a-f]|alien)/.test(n))) { const r = rigOf(m), p = browOf(store.get(m)!, r), head = r.restP[r.at.get('head')! * 3 + 1]; expect(p[0]).toBe(0); expect(p[1]).toBeGreaterThan(head + 0.05); expect(p[2]).toBeGreaterThan(r.restP[r.at.get('head')! * 3 + 2] + (m === 'rider_f' ? 0.02 : 0.04)); }          // Nova wears it above the goggles, a little farther back
    const st = stage(), o = st.ride('p', 0, 0, { flags: F.Lamp }, 40), l = st.riders.lamp('p')!; expect(degrees(l.d, [0, 0, 1])).toBeLessThan(25); expect(away(l.p, st.riders.head('p')!)).toBeLessThan(0.3); expect(o.names).toContain('headlamp'); st.ride('p', 0, 0); expect(st.riders.lamp('p')).toBeNull();
  });
  it('leaps with the jump jet only when that is the skill', () => { const hip = (who: number, flags: number) => { const st = stage(), o = st.ride('p', who, 0, { flags }, 60); return bone(o.skin, 'pelvis')[1]; }; expect(hip(5, F.Airborne) - hip(5, F.Airborne | F.Skill)).toBeGreaterThan(0.2); expect(Math.abs(hip(0, F.Airborne) - hip(0, F.Airborne | F.Skill))).toBeLessThan(0.02); });
  it('stands beside board and hoverboard on the ground', () => { for (const [who, gear] of [[0, 0], [2, 2], [6, 3], [3, 1]]) { const st = stage(), o = st.ride('p', who, gear, { speed: 0 }, 90), r = rigOf(o.skin.model), sole = bone(o.skin, 'foot_l')[1] - r.restP[r.at.get('foot_l')! * 3 + 1]; expect(Math.abs(sole - (gear === 1 ? 0.095 : 0.01))).toBeLessThan(0.07); } });

  it('never breaks when files or clips are missing', { timeout: 40000 }, () => {
    const old = { ...store.get('rider_anim')!, animations: store.get('rider_anim')!.animations.filter(a => OLD.includes(a.name)) }, r = rng(8), sets: [string[], Record<string, Gltf>][] = [[['rider_a'], {}], [['rider_a', 'rider_b', 'rider_anim', 'board'], {}], [loaded, { rider_anim: old }]];
    for (const [list, swap] of sets) { if (list.length === 1) { expect(stage(list, swap).riders).toBeNull(); store.get('rider_a')!.animations = old.animations; } const st = stage(list, swap); for (let i = 0; i < 160; i++) { const who = r() * 8 | 0; if (i % 5 === 0) st.riders.play('p', ['fire', 'stomp', 'cast', 'shove_l'][r() * 4 | 0]); st.riders.aim('p', r() < 0.5); const s = any(r); if (r() < 0.1) s.flags = F.Crashed | F.Armed; st.ride('p', who, r() * 4 | 0, s, 3); expect(finite(st.all())).toBe(true); for (const f of ['jets', 'muzzle', 'drone', 'lamp', 'hover', 'wheels', 'glove'] as const) st.riders[f]('p'); } }
    // old clips only: nothing in the hands, the launcher stays on the back
    const st = stage(loaded, { rider_anim: old }); st.riders.aim('p', true); expect(degrees(ahead(part(st.ride('p', 0, 0, { flags: F.Armed }, 40).parts, 'launcher').m), [0, 0, 1])).toBeGreaterThan(20);
  });
  it('rides with fewer fingers and refuses a body without a skeleton to ride with', () => {
    const a = store.get('rider_a')!, cut = (name: string, lose: RegExp): Gltf => { const keep = a.skins[0].joints.map((k, i) => [k, i]).filter(([k]) => !lose.test(a.nodes[k].name)), slot = new Map(keep.map(([, i], n) => [i, n])); return { ...a, nodes: a.nodes.map(n => ({ ...n, name: n.name.replace('rider_a', name) })), skins: [{ ...a.skins[0], joints: keep.map(([k]) => k), inverseBind: Float32Array.from(keep.flatMap(([, i]) => [...a.skins[0].inverseBind.slice(i * 16, i * 16 + 16)])) }], meshes: a.meshes.map(m => ({ ...m, prims: m.prims.map(p => (p.attrs.JOINTS_0 ? { ...p, attrs: { ...p.attrs, JOINTS_0: { ...p.attrs.JOINTS_0, data: p.attrs.JOINTS_0.data.map((j: number) => slot.get(j) ?? 0) as Uint8Array<ArrayBuffer> } } } : p)) })) }; };
    const st = stage([...NEEDED, 'alien_a'], { alien_a: cut('alien_a', /^(pinky|ring|thumb)/) }), o = st.ride('p', 6, 3, { crouch: 1 }, 20); expect(o.skin.model).toBe('alien_a'); expect(o.skin.joints.length).toBeLessThan(53 * 12); expect(finite(st.all())).toBe(true);
    const warn = vi.spyOn(console, 'warn').mockImplementation(() => {}), bad = stage([...NEEDED, 'alien_b'], { alien_b: cut('alien_b', /^calf_l/) }); expect(bad.ride('p', 7, 3, {}, 3).skin.model).toBe('rider_b'); expect(warn).toHaveBeenCalledTimes(1); warn.mockRestore();
  });
  it('keeps hands out of the body on all gear, with all gestures', () => {
    const r = rng(12); let over = 0, n = 0, worst = 0; for (const who of CHARACTERS.filter(c => loaded.includes(c.model)).map(c => c.id)) { const st = stage(); for (let i = 0; i < 120; i++) { const s = any(r); st.riders.aim('p', r() < 0.4); if (i % 3 === 0) st.riders.play('p', ['fire', 'stomp', 'cast', 'shove_l', 'shove_r', 'signal'][r() * 6 | 0]); for (let k = 0; k < 8; k++) { const d = inside(st.ride('p', who, i / 40 | 0, s, 3, 1 / 60).skin); n++; if (d > 0.03) over++;  worst = Math.max(worst, d); } } } expect(over / n).toBeLessThan(0.01); expect(worst).toBeLessThan(0.14);
  }, 40000);
  it('moves without jumps while everything changes', () => {
    for (const gear of [0, 1, 2]) { const st = stage(), r = rng(31); let s = any(r), board = 0, fast = 0, was: V3[] = []; for (let i = 0; i < 1800; i++) { if (i % 45 === 0) { s = any(r); st.riders.aim('p', r() < 0.5); if (r() < 0.6) st.riders.play('p', ['fire', 'stomp', 'cast', 'shove_l', 'shove_r', 'signal'][r() * 6 | 0]); } board += ((s.board as number ?? 0) - board) * 0.15; const o = st.ride('p', gear, gear, { ...s, board }), hip = bone(o.skin, 'pelvis'), now = ['hand_l', 'hand_r', 'head', 'foot_l'].map(b => v3.sub(bone(o.skin, b), hip)); if (i) now.forEach((p, k) => { fast = Math.max(fast, away(p, was[k]) * 60); }); was = now; } expect(fast).toBeLessThan(40); }
  }, 40000);
  it('draws sixteen of any kind in one picture and in little time', () => {
    const st = stage(), r = rng(4), eye: V3 = [0, 2, -4]; for (let i = 0; i < 16; i++) { const who = i % 8; st.ride(`p${i}`, who, i % 3, { ...any(r), flags: F.Armed | F.Drone | F.Lamp, speed: 0.4, x: i % 4, z: i * 3 }, 1, 0, eye); st.riders.aim(`p${i}`, i % 3 === 0); }
    let best = 1e9; for (let i = 0; i < 40; i++) { const t = performance.now(); st.ride('p0', 0, 0, { flags: F.Armed | F.Drone | F.Lamp, speed: 0.4 }, 4, 1 / 60, eye); best = Math.min(best, (performance.now() - t) / 4); }
    const { skins, parts } = st.all(); expect(skins).toHaveLength(16); expect(finite(st.all())).toBe(true); const prims = (model: string) => { for (const g of store.values()) { const n = g.nodes.find(o => o.mesh >= 0 && (/^(.+?)_LOD0$/.exec(o.name)?.[1] === model || model.endsWith(`/${o.name}`))); if (n) return g.meshes[n.mesh].prims.length; } return 1; }, draws = [...skins, ...parts].reduce((n, o) => n + prims(o.model), 0);
    expect(draws).toBeLessThan(440); expect(skins.reduce((n, o) => n + o.joints.length / 4 * 2, 0)).toBeLessThan(24 * 64 * 2 * 3); expect(best).toBeLessThan(14);
  });
  it('knows where nozzles, muzzle, rotors and glow sit even when the engine does not keep the nodes of a file', () => {
    const bare = Object.fromEntries(['gear', 'hover'].filter(n => store.has(n)).map(n => [n, { ...store.get(n)!, nodes: store.get(n)!.nodes.filter(o => o.mesh >= 0) }])), S = { flags: F.Armed | F.Drone | F.Jet }, read = (swap: Record<string, Gltf>) => { Math.random = rng(3); const st = stage(loaded, swap), o = st.ride('p', 0, 2, S, 5), out = [st.riders.muzzle('p')!, ...st.riders.jets('p')!.map(j => j.p), ...o.parts.filter(p => p.model === 'drone_rotor').map(p => [p.m[12], p.m[13], p.m[14]] as V3)]; st.ride('p', 6, 3); return [...out, ...st.riders.hover('p')!]; };
    const a = read({}), b = read(bare); expect(a).toHaveLength(9); a.forEach((p, i) => expect(away(p, b[i])).toBeLessThan(0.012));
  });
  it('knows the models it draws', () => { expect(flat(store.get('gear')!)).toEqual(expect.arrayContaining(['skate_l', 'skate_r', 'jetboard', 'launcher', 'drone', 'drone_rotor', 'headlamp'])); });
});
