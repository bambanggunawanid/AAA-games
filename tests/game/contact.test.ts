/** Everything solid is solid: nothing that is drawn of rider or board gets behind the face of a rail, a wall or a rock. */
import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { collectObstacles, createHazards, gap, unruled, type InstanceData, type Solid } from '../../src/game/obstacles.ts';
import { TrackFlag, type Controls, type GameEvent, type RiderState } from '../../src/game/types.ts';
import { createTrack } from '../../src/game/track.ts';
import { DT } from '../../src/game/tuning.ts';
import { lab, plainData } from './plain.ts';

vi.setConfig({ testTimeout: 90_000 });                         // thousands of short rides, on a machine that may be busy

const track = createTrack(plainData()), HW = 3.9;
interface Put { name: string; s: number; d: number; yaw?: number; scale?: number }
function list(things: Put[], on = track): InstanceData {
  const types = [...new Set(things.map(t => t.name))];
  return {
    types, type: things.map(t => types.indexOf(t.name)), scale: things.map(t => (t.scale ?? 1) * 1000),
    pos: things.flatMap(t => { const p = on.at(t.s); return [p.x - p.tz * t.d, on.surfaceY(t.s, t.d), p.z + p.tx * t.d].map(v => Math.round(v * 100)); }),
    quat: things.flatMap(t => { const p = on.at(t.s), a = (Math.atan2(p.tx, p.tz) + (t.yaw ?? 0)) / 2; return [0, Math.round(Math.sin(a) * 32767), 0, Math.round(Math.cos(a) * 32767)]; }),
  };
}
/** What is drawn, seen from above: rim of the board (1.0 x 0.25 m), body, spread arms, glove. Measured from the published state alone. */
function drawn(r: RiderState): { x: number; z: number; part: string; h: number }[] {
  const out: { x: number; z: number; part: string; h: number }[] = [], a = r.yaw + r.board, bx = Math.sin(a), bz = Math.cos(a), rx = -Math.cos(r.yaw), rz = Math.sin(r.yaw);
  for (let i = -5; i <= 5; i++) for (const w of [-0.125, 0.125]) out.push({ x: r.x + bx * i / 10 - bz * w, z: r.z + bz * i / 10 + bx * w, part: 'board', h: 0.1 });
  for (let i = 0; i < 16; i++) out.push({ x: r.x + Math.cos(i * Math.PI / 8) * 0.3, z: r.z + Math.sin(i * Math.PI / 8) * 0.3, part: 'body', h: 0.5 });
  for (const s of [-0.62, 0.62]) out.push({ x: r.x + rx * s * r.brake, z: r.z + rz * s * r.brake, part: 'arm', h: 1.1 });
  if (r.hand) out.push({ x: r.handX, z: r.handZ, part: 'glove', h: 0.05 });
  return out;
}
const WAYS: [string, Partial<Controls>][] = [['upright', {}], ['tucked', { tuck: true }], ['arms spread', { brake: true }], ['across, turning in', { slide: true, steer: 1 }], ['across, turning away', { slide: true, steer: -1 }], ['held against it', { steer: 1 }]];

describe('rails and parapets', () => {
  const kinds = [['guard rail', TrackFlag.RailLeft | TrackFlag.RailRight, 1.1, 'steel'], ['bridge', TrackFlag.Bridge, 0.9, 'stone']] as const;
  it.each(kinds)('nothing passes the face of the %s, at any angle, speed and posture', (_, flags, line) => {
    let worst = -9, what = '';
    for (const side of [-1, 1]) for (const v of [2, 5, 10, 16, 23, 29]) for (const angle of [0, 0.04, 0.1, 0.18, 0.3, 0.7, 1.3]) for (const [name, c] of WAYS) {
      const L = lab({ flags: () => flags }, { v, d: side * 3.2 }); L.q.yaw = -side * angle;
      L.run(2.5, { ...c, steer: (c.steer ?? 0) * side }, () => { for (const p of drawn(L.st)) { const over = Math.abs(p.x) - HW - line; if (over > worst) { worst = over; what = `${p.part}, ${name}, ${v} m/s, ${angle} rad`; } } return L.st.crash !== null; });
    }
    console.log(`  farthest: ${(worst * 100).toFixed(1)} cm past the face (${what})`); expect(worst).toBeLessThan(0.01);
  });
  it.each(kinds)('a brush of the %s is felt, throws him off, sparks at the face, and never ends the ride', (_, flags, line, what) => {
    let least = 99, most = 0;
    for (const side of [-1, 1]) for (const v of [8, 14, 20, 26, 30]) for (const angle of [0.03, 0.06, 0.1]) for (const c of [{}, { tuck: true }, { brake: true }]) {
      const L = lab({ grade: 0.06, flags: () => flags }, { v, d: side * 4.3 }), free = lab({ grade: 0.06 }, { v, d: side * 1 }); L.q.yaw = -side * angle; let first = 0, off = 0, shake = 0, t = 0;
      const rails = () => L.events.filter((e): e is Extract<GameEvent, { type: 'rail' }> => e.type === 'rail');
      L.run(3, c, () => { t += DT; if (!first && rails().length) first = t; if (first && t < first + 1) off = Math.max(off, HW + line - Math.abs(L.st.d) - 0.3); shake = Math.max(shake, L.st.wobble); return L.st.surface === 'asphalt' && first > 0 && t > first + 1; });
      free.run(t, c); expect(L.st.crash).toBeNull(); expect(rails().length).toBeGreaterThan(0); expect(rails().length).toBeLessThanOrEqual(12 * t + 1);
      for (const e of rails()) { expect(e.what).toBe(what); expect(Math.abs(Math.abs(e.x!) - HW - line)).toBeLessThan(0.1); expect(e.strength).toBeGreaterThan(0); }
      const cost = free.st.speed - L.st.speed; least = Math.min(least, cost); most = Math.max(most, cost); expect(shake).toBeGreaterThan(0.12); expect(off).toBeGreaterThan(0.08);
    }
    console.log(`  a brush costs ${least.toFixed(1)} to ${most.toFixed(1)} m/s`); expect(least).toBeGreaterThan(1.2); expect(most).toBeLessThan(9);
  });
  it('leaning on it for two seconds goes on scraping and costs a lot', () => {
    const L = lab({ flags: () => TrackFlag.RailRight }, { v: 20, d: 4.3 }); L.run(2, { steer: 0.5 }); const n = L.events.filter(e => e.type === 'rail').length;
    expect(L.st.crash).toBeNull(); expect(n).toBeGreaterThan(5); expect(n).toBeLessThan(26); expect(L.st.speed).toBeLessThan(15);
  });
  it('steep and fast is a crash that names it', () => {
    for (const [, flags,, what] of kinds) for (const side of [-1, 1]) for (const v of [9, 16, 27]) for (const angle of [0.45, 1, 1.5]) {
      const L = lab({ flags: () => flags }, { v, d: side * 1.5 }); L.q.yaw = -side * angle; L.run(2, {}, () => L.st.crash !== null); expect(L.st.crash?.cause).toBe('rail');
      expect(L.events.find(e => e.type === 'crash')).toMatchObject({ title: what === 'steel' ? 'Into the guard rail' : 'Into the parapet' }); L.run(1); expect(Math.abs(L.st.d)).toBeLessThan(HW + 1.1 - 0.1);           // the middle of his body
    }
  });
});

const FILES = ['instances', 'dress', 'crowd'].map(n => new URL(`../../public/assets/world/${n}.json`, import.meta.url)).filter(f => existsSync(f)).map(f => (JSON.parse(readFileSync(f, 'utf8')) as InstanceData).types);
const PLANNED = `balloon_a plane propeller banner barrier flag_a flag_b bleachers podium tent speakers bunting fan_a fan_h farmhouse ranch_a ranch_b barn cabin gas_station diner lighthouse water_tower greenhouse lamp_post lantern string_lights
  billboard_a billboard_b bus_stop fruit_stand stone_wall stone_wall_end wood_gate picket_fence mail_row road_work telescope windpump windpump_rotor radio_mast turbine turbine_rotor campfire sail_a sail_b fishing_boat buoy pine_a pine_b euca_a euca_b palm_a
  pampas iceplant_a iceplant_b ceanothus manzanita fern reeds weed_a weed_b log_a stump driftwood branch_litter leaf_litter rock_mossy cow_a cow_b horse deer seal pelican dog`.split(/\s+/);
const NAMES = [...new Set([...FILES.flat(), ...PLANNED])].filter(n => !n.includes('/') && n !== 'bridge' && !/^arch/.test(n));
const firm = NAMES.filter(name => { const o = collectObstacles(list([{ name, s: 200, d: 12 }]), track); return o.length > 0 && !(o[0].light && !o[0].soft); });

/** One of each shape is enough. */
const kinds = [...new Map(firm.map(name => [JSON.stringify(collectObstacles(list([{ name, s: 200, d: 12 }]), track).map(({ r, h, box, soft, kind }) => [r, h > 1 ? 1 : h, box, soft, kind])), name])).values()];

describe('things beside the road', () => {
  it('every model has a rule or is known to be harmless', () => {
    expect(unruled([...FILES.flat(), ...PLANNED])).toEqual([]); expect(unruled(['oak_a', 'spaceship'])).toEqual(['spaceship']); console.log(`  ${firm.length} firm kinds of ${NAMES.length}`); expect(firm.length).toBeGreaterThan(60);
  });
  it.each([0, 0.35, 1.57])('nothing drawn gets into any of them, turned by %f', turned => {
    let worst = 0, what = '', met = 0, rides = 0;
    let turn = 0;
    for (const name of kinds) {
      const wide = Math.max(...collectObstacles(list([{ name, s: 200, d: 18 }]), track).map(o => o.r), 0.5), d = HW + 0.4 + Math.min(wide, 9), things = collectObstacles(list([{ name, s: 160, d, yaw: turned }]), track);
      const middle = track.at(160), tx = middle.x - d, tz = middle.z;
      for (const v of [4, 11, 24]) for (const from of [0, 0.12, 0.5, 1.2]) for (const aside of [0, 0.45]) for (const [way, c] of WAYS) {
        const L = lab({ count: 400 }, { v, d: 0, obstacles: things }), away = wide + 2.5; if (++turn % 5) continue; rides++;
        // set down in front of it, looking past its middle or its edge
        L.q.x = tx + Math.sin(from) * away; L.q.z = tz - Math.cos(from) * away; L.q.yaw = -from; const side = (wide * 0.9 + 0.3) * aside * 2; L.q.x += Math.cos(from) * side; L.q.z += Math.sin(from) * side;
        const p = track.project(L.q.x, L.q.z, 160); L.q.s = p.s; L.q.d = p.d; if (things.some(o => gap(o, L.q.x, L.q.z) < 1)) continue;
        L.run(1, c, () => {
          const close = things.filter(o => gap(o, L.st.x, L.st.z) < 0.95); if (close.length) for (const q of drawn(L.st)) for (const o of close) if (L.st.y + q.h < o.y + o.h) { const deep = -gap(o, q.x, q.z); if (deep > worst) { worst = deep; what = `${q.part} in ${name}, ${way}, ${v} m/s, ${from} rad, ${aside}`; } }
          return L.st.crash !== null;
        });
        if (L.events.some(e => e.type === 'rail' || e.type === 'crash' || e.type === 'bump')) met++;
      }
    }
    console.log(`  ${rides} rides, ${met} touched something, deepest ${(worst * 100).toFixed(1)} cm (${what})`); expect(met).toBeGreaterThan(rides * 0.3); expect(worst).toBeLessThan(0.02);
  });
  it('a row of walls, fences or barriers is one wall: a brush scrapes along it, a steep meeting is a crash that names it', () => {
    for (const [name, step, title, what] of [['stone_wall', 3, 'Into the wall', 'stone'], ['fence', 3, 'Into the fence', 'wood'], ['picket_fence', 3, 'Into the fence', 'wood'], ['barrier', 2.2, 'Into the barrier', 'steel'], ['cliff_a', 7, 'Into the rock face', 'rock'], ['cliff_d', 7, 'Into the rock face', 'rock']] as const) for (const side of [-1, 1]) {
      const cliff = name.startsWith('cliff'), row = collectObstacles(list(Array.from({ length: Math.ceil(120 / step) }, (_, i) => ({ name, s: 100 + i * step, d: side * (cliff ? 7.4 : 5.6), yaw: side * Math.PI / 2 + 0.03 * Math.sin(i * 7) }))), track);
      for (const v of [8, 15, 24]) for (const angle of [0.02, 0.05, 0.09]) {
        const L = lab({}, { v, d: side * 4.6, obstacles: row }); L.q.yaw = -side * angle; L.run(3, {}, () => L.events.some(e => e.type === 'rail') && Math.abs(L.st.d) < 3.5);
        expect(L.st.crash, `${name} ${v} ${angle}`).toBeNull(); const e = L.events.find(e => e.type === 'rail'); if (e?.type === 'rail') expect(e.what).toBe(what); else expect(angle).toBeLessThan(0.05);
      }
      const M = lab({}, { v: 18, d: side * 2, obstacles: row }); M.q.yaw = -side * 0.7; M.run(2, {}, () => M.st.crash !== null); expect(M.events.find(e => e.type === 'crash')).toMatchObject({ title });
    }
  });
  it('whoever has finished only stops at what he rolls into: no fall, no way through, at any speed and angle', () => {
    for (const name of ['barrier', 'stone_wall', 'bleachers', 'haybale']) for (const side of [-1, 1]) {
      const step = name === 'bleachers' ? 7.6 : name === 'haybale' ? 1.1 : 2.1, row = collectObstacles(list(Array.from({ length: Math.ceil(110 / step) }, (_, i) => ({ name, s: 100 + i * step, d: side * (name === 'bleachers' ? 8 : 5.6), yaw: side * Math.PI / 2 }))), track);
      for (const v of [4, 9, 16, 26]) for (const angle of [0.1, 0.4, 0.9, 1.5]) {
        const L = lab({}, { v, d: side * 2, obstacles: row }); L.rider.parkAt(230, side); L.q.yaw = -side * angle; let near = 9; L.run(3, {}, () => { for (const o of row) near = Math.min(near, gap(o, L.st.x, L.st.z)); return false; });
        expect(L.st.crash).toBeNull(); expect(L.events.filter(e => e.type === 'crash')).toEqual([]); expect(near, `${name} ${v} ${angle}`).toBeGreaterThan(0.2); expect(Number.isFinite(L.st.speed)).toBe(true);
      }
    }
  });
  it('an arm or the tip of the board that catches a post turns him aside, the body in its way is a crash', () => {
    const post = collectObstacles(list([{ name: 'pole', s: 150, d: 6 }]), track), pass = (d: number, c: Partial<Controls>) => { const L = lab({}, { v: 18, d, obstacles: post }); L.run(4, c, () => L.st.crash !== null || L.st.s > 156); return L; };
    const arm = pass(5.35, { brake: true }); expect(arm.st.crash).toBeNull(); expect(arm.events.some(e => e.type === 'rail')).toBe(true); expect(pass(5.35, {}).events.some(e => e.type === 'rail')).toBe(false); expect(pass(5.95, {}).st.crash?.cause).toBe('pole');
  });
  it('the ends of the bridge have posts of stone', () => {
    const o = collectObstacles({ types: ['bridge'], type: [0], scale: [1000], pos: [track.at(200).x * 100, track.at(200).y * 100, track.at(200).z * 100], quat: [0, 0, 0, 32767] }, track); expect(o.length).toBe(4);
    expect(o.map(p => Math.round(track.project(p.x, p.z, 280).d * 10) / 10).sort()).toEqual([-5.1, -5.1, 5.1, 5.1]);
    const L = lab({}, { s: 180, v: 14, d: -5, obstacles: o }); L.run(3, {}, () => L.st.crash !== null); expect(L.st.crash?.cause).toBe('barrier');
  });
  it('a glove beside a rail or a rock stays on this side of it', () => {
    const L = lab({ flags: () => TrackFlag.RailRight }, { v: 16, d: 4.2 }); let seen = 0, far = 0; L.run(0.8, { slide: true, steer: 1 }, () => { if (L.st.hand) { seen++; far = Math.max(far, -L.st.handX); } return L.st.crash !== null; });
    expect(seen).toBeGreaterThan(5); expect(far).toBeLessThan(HW + 1.05); const open = lab({}, { v: 16, d: 0 }); open.run(0.4, { slide: true, steer: 1 }); expect(Math.hypot(open.st.handX - open.st.x, open.st.handZ - open.st.z)).toBeGreaterThan(0.75);
  });
});

describe('light things', () => {
  const over = (name: string, v: number, c: Partial<Controls> = {}, scale = 1) => {
    const L = lab({}, { v, d: 4.7, obstacles: collectObstacles(list([{ name, s: 115, d: 4.8, scale }]), track) }), free = lab({}, { v, d: 4.7 }), t = L.run(5, c, () => L.st.crash !== null || L.st.s > 122); free.run(t, c);
    return { L, cost: free.st.speed - L.st.speed, knocks: L.events.filter((e): e is Extract<GameEvent, { type: 'knock' }> => e.type === 'knock') };
  };
  it('cones fly, posts bend, once, and hardly slow him', () => {
    for (const [name, what] of [['cone', 'cone'], ['delineator', 'post']] as const) for (const v of [5, 14, 28]) { const r = over(name, v); expect(r.knocks.length).toBe(1); expect(r.knocks[0]).toMatchObject({ what, id: 0 }); expect(r.knocks[0].vz).toBeGreaterThan(v * 0.2); expect(r.L.st.crash).toBeNull(); expect(r.cost).toBeGreaterThan(0.2); expect(r.cost).toBeLessThan(1.5); }
  });
  it('bushes cost 2 to 5 m/s by size and never throw him below 12 m/s; a big one does when he is fast', () => {
    const small = over('shrub_sage', 11.5), big = over('shrub_toyon', 11.5); expect(small.L.st.crash).toBeNull(); expect(big.L.st.crash).toBeNull(); expect(small.cost).toBeGreaterThan(1.8); expect(big.cost).toBeGreaterThan(small.cost + 1); expect(big.cost).toBeLessThan(6);
    expect(small.knocks).toMatchObject([{ what: 'bush' }]); const fast = over('shrub_toyon', 20); expect(fast.L.st.crash?.cause).toBe('pole'); expect(fast.L.events.find(e => e.type === 'crash')).toMatchObject({ title: 'Into the bushes' });
    expect(over('shrub_sage', 20, {}, 0.5).knocks.length).toBe(0);
  });
  it('bales and signs are knocked and hold a slow rider, a fast one goes down', () => {
    for (const [name, what] of [['haybale', 'bale'], ['sign_winding', 'sign'], ['chevron', 'sign']] as const) { const slow = over(name, 7), fast = over(name, 17); expect(slow.L.st.crash, name).toBeNull(); expect(slow.knocks).toMatchObject([{ what }]); expect(fast.L.st.crash).not.toBeNull(); expect(fast.knocks.length).toBe(1); }
  });
  it('each thing is knocked once by a rider until a new race, and ids go on from list to list', () => {
    const a = list([{ name: 'pebbles_a', s: 90, d: 5 }, { name: 'cone', s: 115, d: 4.7 }]), b = list([{ name: 'delineator', s: 118, d: 4.7 }]), all = collectObstacles([a, b], track); expect(all.map(o => o.id)).toEqual([1, 2]);
    const L = lab({}, { v: 9, d: 4.7, obstacles: all }), ids = () => L.events.filter(e => e.type === 'knock').map(e => (e as { id: number }).id); L.run(3); expect(ids()).toEqual([1, 2]); L.rider.place(100, 4.7, 9); L.run(3); expect(ids()).toEqual([1, 2]);
    L.rider.forget(); L.rider.place(100, 4.7, 9); L.run(3); expect(ids()).toEqual([1, 2, 1, 2]);
  });
  it('do not count as firm for the camera and the rivals', () => { const h = createHazards(collectObstacles(list([{ name: 'cone', s: 115, d: 5 }, { name: 'fence', s: 130, d: 6 }]), track)), p = track.at(115), q = track.at(130); expect(h.hit(p.x - 5, p.y, p.z, 0.3)).toBeNull(); expect(h.near(p.x - 5, p.z).length).toBeGreaterThan(0); expect((h.hit(q.x - 6, q.y, q.z, 0.3) as Solid).what).toBe('the fence'); });
});
