import { describe, expect, it } from 'vitest';
import { RiderFlags } from '../../src/net/types.ts';
import type { Solid } from '../../src/game/obstacles.ts';
import type { Obstacle } from '../../src/game/types.ts';
import { TrackFlag } from '../../src/game/types.ts';
import { random, wrap } from '../../src/game/math.ts';
import { DT, G, T } from '../../src/game/tuning.ts';
import { lab } from './plain.ts';

const D = 180 / Math.PI;

describe('rolling', () => {
  const terminal = (c: object) => { const L = lab({ count: 9000 }, { v: 18 }); L.run(120, c, () => L.st.s > 8700); return L.st.speed; };
  it('settles at the speeds the course is built for', () => {
    const tuck = terminal({ tuck: true }), stand = terminal({}), wide = terminal({ brake: true });
    console.log(`  terminal speed on 9 %: tuck ${tuck.toFixed(1)}, standing ${stand.toFixed(1)}, arms wide ${wide.toFixed(1)} m/s`);
    expect(tuck).toBeGreaterThan(24); expect(tuck).toBeLessThan(28.5);
    expect(stand).toBeGreaterThan(16); expect(stand).toBeLessThan(19); expect(wide).toBeLessThan(15);
  });
  it('starts with three pushes of about 1.1 m/s and keeps pushing while up is held below 6 m/s', () => {
    const L = lab({ grade: 0 }, { v: 0 }); L.rider.start(); L.run(3.2);
    expect(L.events.filter(e => e.type === 'push').length).toBe(3);
    expect(L.st.speed).toBeGreaterThan(2.4); expect(L.st.speed).toBeLessThan(3.4);
    const M = lab({ grade: 0.03 }, { v: 0 }); M.run(12, { tuck: true }); expect(M.st.speed).toBeGreaterThan(6);
    expect(M.st.push).toBe(-1);
  });
  it('saves about a third of the drag behind another rider', () => {
    const run = (shelter: number) => { const L = lab({}, { v: 24 }); L.run(1); const v = L.st.speed; L.run(0.05, {}, undefined, shelter); return v; };
    const free = lab({ grade: 0 }, { v: 24 }), shy = lab({ grade: 0 }, { v: 24 }); free.run(3, { tuck: true }); shy.run(3, { tuck: true }, undefined, 1);
    expect(run(1)).toBeGreaterThan(0); expect((24 - shy.st.speed) / (24 - free.st.speed)).toBeLessThan(0.85); expect(shy.st.draft).toBeGreaterThan(0.95);
  });
});

describe('steering and grip', () => {
  /** Sideways pull in g while the wheel is held over. */
  const pull = (v: number, c: object, o = {}) => { const L = lab({ grade: 0.05 }, { v, d: 0, ...o }); L.run(0.5, { ...c, steer: 0 }); L.run(0.42, c); const a = L.q.yaw, w = L.st.speed; L.run(0.1, c); return (a - L.q.yaw) / 0.1 * w / G; };
  it('turns right for positive steer, with yaw going down and d going up', () => {
    const L = lab({}, { v: 12, d: 0 }); L.run(0.4, { steer: 0.5 });
    expect(L.st.yaw).toBeLessThan(0); expect(L.st.d).toBeGreaterThan(0.1); expect(L.st.lean).toBeGreaterThan(0.3); expect(L.st.x).toBeLessThan(0);
  });
  it('holds about 0.95 g standing and 0.8 g in a tuck', () => {
    expect(pull(18, { steer: 1 })).toBeCloseTo(0.95, 1); const t = pull(18, { steer: 1, tuck: true });
    expect(t).toBeGreaterThan(0.72); expect(t).toBeLessThan(0.86);
  });
  it('needs four metres to turn when slow', () => { const L = lab({ grade: 0.02 }, { v: 4, d: 0 }); L.run(0.5, { steer: 1 }); const a = L.q.yaw; L.run(0.1, { steer: 1 }); expect(L.st.speed * 0.1 / (a - L.q.yaw)).toBeGreaterThan(3.6); expect(L.st.speed * 0.1 / (a - L.q.yaw)).toBeLessThan(5.5); });
  it('answers quicker at 10 m/s than at 28', () => {
    const lag = (v: number) => { const L = lab({}, { v }); return L.run(2, { steer: 0.5 }, () => L.st.lean > 0.45); };
    expect(lag(10)).toBeLessThan(0.3); expect(lag(28)).toBeGreaterThan(lag(10) * 1.3); expect(lag(28)).toBeLessThan(0.6);
  });
  it('drifts wide smoothly beyond the grip: no jump in yaw rate anywhere', () => {
    for (const c of [{ steer: 1 }, { steer: 1, tuck: true }, { steer: 1, slide: true }]) {
      const L = lab({}, { v: 24 }); let last = L.q.yaw, rate = 0, jump = 0;
      L.run(1.2, c, () => { const r = (L.q.yaw - last) / DT; jump = Math.max(jump, Math.abs(r - rate)); rate = r; last = L.q.yaw; return L.st.crash !== null; });
      expect(jump).toBeLessThan(0.06);
    }
  });
  it('helps toward the road direction but never rides a bend alone', () => {
    const L = lab({}, { v: 15, d: 1.7, assist: 1 }); L.q.yaw = 0.08; L.run(2.5); expect(Math.abs(L.st.yaw)).toBeLessThan(0.02); expect(L.st.d).toBeGreaterThan(-1);
    const B = lab({ kappa: s => (s > 150 ? 1 / 60 : 0) }, { v: 16, assist: 1 }); B.run(8, {}, () => B.st.surface !== 'asphalt'); expect(B.st.surface).not.toBe('asphalt');
  });
  it('is slowed and shaken by gravel, and has less grip there', () => {
    const L = lab({}, { v: 18, d: 4.8 }); L.run(1); expect(L.st.surface).toBe('gravel'); expect(L.st.speed).toBeLessThan(17); expect(L.st.wobble).toBeGreaterThan(0.2);
    expect(pull(14, { steer: -1 }, { d: 5.4 })).toBeGreaterThan(-0.45);
  });
});

describe('sliding', () => {
  it('a tap throws the board about 35 degrees out for 0.3 to 0.45 s, bends the path more and costs 1.5 to 2.5 m/s', () => {
    for (const v of [10, 16, 25]) {
      const free = lab({}, { v }), L = lab({}, { v }); let wide = 0, time = 0;
      L.run(1, t => ({ slide: t < 0.09 }), () => { wide = Math.max(wide, Math.abs(L.st.board) * D); time += DT; return L.slides.length > 0; }); free.run(time);
      expect(wide).toBeGreaterThan(30); expect(wide).toBeLessThan(40); expect(time).toBeGreaterThan(0.28); expect(time).toBeLessThan(0.46);
      expect(free.st.speed - L.st.speed).toBeGreaterThan(1.4); expect(free.st.speed - L.st.speed).toBeLessThan(2.6);
      const a = lab({}, { v }), b = lab({}, { v }); a.run(0.6, { steer: 1 }); b.run(0.6, t => ({ steer: 1, slide: t < 0.09 }));
      const gain = b.st.yaw / a.st.yaw; expect(gain).toBeGreaterThan(1.1); expect(gain).toBeLessThan(1.45);
    }
  });
  it('holding puts the glove down on the inside after 0.18 s and slows at 0.5 to 0.65 g', () => {
    for (const steer of [-1, 1]) {
      const L = lab({ grade: 0 }, { v: 22 }); let glove = 0; const t0 = L.run(0.5, { steer, slide: true }, () => L.events.some(e => e.type === 'glove')); glove = t0;
      expect(glove).toBeGreaterThan(0.17); expect(glove).toBeLessThan(0.2); expect(L.st.hand).toBe(steer); expect(L.st.flags & RiderFlags.HandDown).toBeTruthy();
      L.run(0.4, { steer, slide: true }); const v = L.st.speed; L.run(0.3, { steer, slide: true });
      const g = (v - L.st.speed) / 0.3 / G * 0.8, board = Math.abs(L.st.board) * D; expect(g).toBeGreaterThan(0.45); expect(g).toBeLessThan(0.72);
      expect(board).toBeGreaterThan(52); expect(board).toBeLessThan(80); expect(Math.sign(L.st.board)).toBe(-steer);
      const right = Math.cos(L.st.yaw) * -(L.st.handX - L.st.x) + Math.sin(L.st.yaw) * (L.st.handZ - L.st.z); expect(Math.sign(right)).toBe(steer);
    }
  });
  it('follows the coming bend when steer is neutral, and the path can still be bent', () => {
    for (const side of [-1, 1]) { const L = lab({ kappa: s => (s > 130 ? side / 45 : 0) }, { v: 20 }); L.run(0.4, { slide: true }); expect(L.st.hand).toBe(side); }
    const L = lab({}, { v: 20 }); L.run(1, { slide: true, steer: 1 }); expect(-L.st.yaw * D).toBeGreaterThan(14);
  });
  it('lets go within a quarter second, and shakes when the board was far across at speed', () => {
    const L = lab({}, { v: 26 }); L.run(0.5, { slide: true, steer: 1 }); const t = L.run(1, {}, () => L.slides.length > 0); expect(t).toBeLessThan(0.36); expect(L.slides[0].clean).toBe(true); expect(L.st.wobble).toBeLessThan(0.35);
    const M = lab({}, { v: 29 }); M.run(0.75, { slide: true }); M.run(0.1); expect(M.st.wobble).toBeGreaterThan(0.4);
  });
  it('does not start again while space stays down', () => { const L = lab({ grade: 0 }, { v: 12 }); L.run(6, { slide: true }, () => L.st.speed < 1); L.run(2, { slide: true }); expect(L.slides.length).toBe(1); });
});

describe('trouble', () => {
  it('wobbles above 27 m/s when standing straight and settles in a tuck', () => {
    const L = lab({ grade: 0.2 }, { v: 29 }); L.run(1.5); expect(L.st.wobble).toBeGreaterThan(0.5); L.run(1.5, { tuck: true }); expect(L.st.wobble).toBeLessThan(0.2);
  });
  it('gives a second beyond the shoulder, then the crash, with words that help', () => {
    const L = lab({ kappa: s => (s > 160 ? 1 / 40 : 0) }, { v: 24, d: 1 }); let out = 0;
    L.run(8, {}, () => { if (Math.abs(L.st.d) > 6.1) out += DT; return L.st.crash !== null; });
    expect(L.st.crash?.cause).toBe('bend'); expect(out).toBeGreaterThan(0.9); expect(out).toBeLessThan(1.2);
    expect(L.events.find(e => e.type === 'crash')).toMatchObject({ title: 'Too fast for the bend', hint: 'Hold space sooner' });
  });
  it('comes back from the grass when quick about it', () => {
    const L = lab({}, { v: 15, d: 5.9 }); L.q.yaw = -0.09; L.run(6, () => ({ steer: L.st.d > 3 ? -1 : 0.3 * Math.sign(L.st.yaw) }), () => L.st.d < 3); expect(L.st.crash).toBeNull(); expect(L.st.d).toBeLessThan(3);
  });
  it('turns round and rolls on when it stopped facing up the hill', () => {
    for (const yaw of [2.6, -2.6]) { const L = lab({}, { v: 3, d: 0 }); L.q.yaw = yaw; L.run(8); expect(Math.abs(L.st.yaw)).toBeLessThan(0.6); expect(L.st.speed).toBeGreaterThan(2); expect(L.st.crash).toBeNull(); }
  });
  it('puts a rider back who is stuck in the grass or rolls onto another pass of the road', () => {
    const L = lab({}, { v: 1, d: 9 }); L.q.yaw = -1.5; const has = (type: string) => () => L.events.some(e => e.type === type), off = L.run(8, {}, has('crash')), t = L.run(8, {}, has('reset')); expect(off).toBeLessThan(3.2); expect(t).toBeLessThan(T.respawnMax + 0.1); expect(Math.abs(L.st.d)).toBeLessThan(3);        // how long he rolls and until his head has lolled over is another every time
    const M = lab({ kappa: s => (s > 160 && s < 160 + Math.PI * 17 ? 1 / 17 : 0) }, { s: 150, v: 8, d: 3 }), last = M.st.s; M.q.yaw = -1.2; M.run(6, {}, () => M.events.length > 0); expect(M.st.s - last).toBeLessThan(40);
  });
  it('says what was hit', () => {
    const wall = (what: string, kind: Obstacle['kind']) => Array.from({ length: 30 }, (_, i) => ({ x: -6.6, y: 170, z: -496 + i * 0.9, r: 0.5, h: 40, kind, what }));
    const words = (what: string, kind: Obstacle['kind']) => { const L = lab({}, { v: 20, d: -3, obstacles: wall(what, kind) }); L.q.yaw = -0.6; L.run(1.5, {}, () => L.st.crash !== null); const e = L.events.find(e => e.type === 'crash'); return e?.type === 'crash' ? e : null; };
    expect(words('the hay bales', 'prop')?.title).toBe('Into the hay bales'); expect(words('', 'rock')?.title).toBe('Into the rock');
  });
  it('is caught by straw where rock would throw him, and never turns in one jump', () => {
    const wall = (soft: boolean): Solid[] => Array.from({ length: 40 }, (_, i) => ({ x: -7.2, y: 170, z: -499 + i * 0.8, r: 0.5, h: 40, kind: soft ? 'prop' : 'rock', soft }));
    const into = (soft: boolean) => { const L = lab({}, { v: 13, d: 0, obstacles: wall(soft) }); let snap = 0, was = L.st.yaw + L.st.board; L.q.yaw = was = -0.55; for (let i = 0; i < 180 && !L.st.crash; i++) { L.run(DT); const w = L.st.yaw + L.st.board; if (i) snap = Math.max(snap, Math.abs(w - was)); was = w; } return { crash: L.st.crash !== null, snap, v: L.st.speed }; };
    const straw = into(true); expect(straw.crash).toBe(false); expect(straw.snap).toBeLessThan(0.1); expect(straw.v).toBeLessThan(11); expect(into(false).crash).toBe(true);
  });
  it('scrapes along a cliff built of circles, and crashes when it meets it at an angle or from the end', () => {
    const cliff: Solid[] = Array.from({ length: 20 }, (_, i) => ({ x: -10.4, y: 170, z: -496 + i * 1.93, r: 1.25, h: 40, kind: 'cliff' }));
    const into = (yaw: number, d: number, s = 100) => { const L = lab({}, { v: 8.5, d, s, obstacles: cliff }); L.q.yaw = yaw; let snap = 0; for (let i = 0; i < 240 && !L.st.crash; i++) { const x = L.st.x; L.run(DT); snap = Math.max(snap, Math.abs(L.st.x - x)); } return { cause: L.st.crash?.cause ?? 'none', snap, v: L.st.speed, hit: L.events.some(e => e.type === 'rail') }; };
    const graze = into(-0.2, 7.9); expect(graze.cause).toBe('none'); expect(graze.hit).toBe(true); expect(graze.snap).toBeLessThan(0.2); expect(graze.v).toBeGreaterThan(2.5); expect(into(-0.6, 5).cause).toBe('cliff'); expect(into(0, 10.2).cause).toBe('cliff');
  });
  it('stops in front of a rock at walking pace, turns round on one foot and rolls back to the road', () => {
    const rocks: Solid[] = Array.from({ length: 60 }, (_, i) => ({ x: -7.2, y: 170, z: -500 + i * 0.8, r: 0.5, h: 40, kind: 'rock' })), L = lab({}, { v: 4, d: 5, obstacles: rocks }); L.q.yaw = -1.4;
    let snap = 0, was = -1.4; for (let i = 0; i < 1200 && Math.abs(L.st.d) > 3; i++) { L.run(DT); expect(L.st.crash).toBeNull(); const w = L.st.yaw + L.st.board; if (i) snap = Math.max(snap, Math.abs(wrap(w - was))); was = w; }
    expect(Math.abs(L.st.d)).toBeLessThan(3.1); expect(L.events.some(e => e.type === 'reset')).toBe(false); expect(snap).toBeLessThan(0.2);
  });
  it('is never trapped between posts and bales, whatever is pressed', () => {
    const things: Solid[] = [-1, 1].flatMap(side => Array.from({ length: 24 }, (_, i): Solid[] => [
      { x: side * 6.2, y: 170, z: -500 + i * 3, r: 0.06, h: 40, kind: 'sign', soft: true }, { x: side * 7.9, y: 170, z: -500 + i * 1.75, r: 0.5, h: 40, kind: 'prop', soft: true }, { x: side * 7.9, y: 170, z: -499.5 + i * 1.75, r: 0.5, h: 40, kind: 'prop', soft: true }]).flat());
    const rnd = random(4); let worst = 0;
    for (let k = 0; k < 120; k++) {
      const L = lab({}, { v: [0, 2, 5, 9][k % 4], s: 98 + 40 * rnd(), d: (k % 2 ? 1 : -1) * (3.5 + 5.5 * rnd()), obstacles: things }), press = [0, 1, -1, 2][k % 4 ^ (k >> 2 & 3)]; L.q.yaw += (rnd() * 2 - 1) * 3; let x = L.st.x, z = L.st.z, since = 0, steer = 0;
      for (let i = 0; i < 120 * 14; i++) { if (i % 60 === 0) steer = press === 2 ? Math.round(rnd() * 2 - 1) : press * Math.sign(L.st.d); L.run(DT, { steer }); if (L.st.crash || Math.hypot(L.st.x - x, L.st.z - z) > 4) { x = L.st.x; z = L.st.z; since = i; } else worst = Math.max(worst, i - since); }
    }
    expect(worst / 120).toBeLessThan(9);
  }, 90_000);
  it('rolls on up the road when he brushes a rail that way, without being spun round', () => {
    const L = lab({ flags: () => TrackFlag.RailRight }, { v: 11, d: 4.2 }); L.q.yaw = Math.PI + 0.15; let snap = 0, was = L.q.yaw; for (let i = 0; i < 90; i++) { L.run(DT, { steer: 0 }); const w = L.st.yaw + L.st.board; snap = Math.max(snap, Math.abs(wrap(w - was))); was = w; }
    expect(L.events.some(e => e.type === 'rail')).toBe(true); expect(L.st.crash).toBeNull(); expect(snap).toBeLessThan(0.2); expect(Math.cos(L.st.yaw)).toBeLessThan(-0.8);
  });
  it('is still a rider who has finished when he is put back on the road after the line', () => {
    const L = lab({}, { v: 6, s: 300, d: 3 }); L.rider.parkAt(330, 2.7); L.run(1); L.rider.respawn(); L.run(20); expect(L.st.flags & RiderFlags.Finished).toBeTruthy(); expect(L.st.speed).toBeLessThan(0.1); expect(Math.abs(L.st.s - 330)).toBeLessThan(3);
  });
  it('stays on its side of a rail, and is not carried beside the bridge by thin air', () => {
    const rail = (s: number) => (s > 160 ? TrackFlag.RailRight : 0), L = lab({ flags: rail }, { s: 159, v: 8, d: 6 }); let step = 0, last = L.st.d;
    for (let i = 0; i < 240; i++) { L.run(1 / 120, { steer: -0.3 }); step = Math.max(step, Math.abs(L.st.d - last)); last = L.st.d; } expect(step).toBeLessThan(0.12); expect(L.st.d).toBeGreaterThan(3.9 + 1.1);
    const M = lab({ flags: s => (s > 160 ? TrackFlag.Bridge : 0) }, { s: 150, v: 8, d: 7 }); M.run(3, {}, () => M.events.some(e => e.type === 'crash')); expect(M.st.crash?.cause).toBe('offroad'); expect(M.st.s).toBeLessThan(163);
  });
  it('scrapes along a rail at a small angle and crashes into it at a large one', () => {
    const rail = { flags: () => TrackFlag.RailRight }, L = lab(rail, { v: 20, d: 3.9 }); L.q.yaw = -0.08; L.run(1.5); expect(L.st.crash).toBeNull(); expect(L.events.some(e => e.type === 'rail')).toBe(true); expect(L.st.d).toBeLessThan(4.8);
    const M = lab(rail, { v: 20, d: 3 }); M.q.yaw = -0.5; M.run(1, {}, () => M.st.crash !== null); expect(M.st.crash?.cause).toBe('rail');
    M.run(1.5); expect(M.st.d).toBeLessThan(5.1);
  });
  it('hits what stands beside the road', () => {
    for (const kind of ['tree', 'rock', 'pole', 'cliff'] as const) {
      const at = lab().track.at(140), o: Obstacle = { x: at.x - 5.2, y: at.y - 1, z: at.z, r: 0.4, h: 4, kind }, L = lab({}, { v: 18, d: 5.2, obstacles: [o] });
      L.run(4, {}, () => L.st.crash !== null); expect(L.st.crash?.cause).toBe(kind);
      L.run(1); expect(Math.hypot(L.st.x - o.x, L.st.z - o.z)).toBeGreaterThan(0.6);
    }
  });
  it('falls by a body of its own, comes to rest and stands on the road again: on request after 1.2 s, by itself as soon as he has lain still for a moment', () => {
    for (const ask of [true, false]) {
      const L = lab({}, { v: 22 }); L.run(1); const x0 = L.st.x, z0 = L.st.z; L.rider.crash('highside'); const s = L.st.s; let high = 0, still = 0, far = 0, jump = 0, was = L.st.z; if (ask) L.rider.ask();
      expect(L.st.flags & RiderFlags.Crashed).toBeTruthy(); expect(Math.hypot(L.st.x - x0, L.st.z - z0)).toBeLessThan(0.05);                  // where he was a moment ago
      const t = L.run(6, {}, () => {
        const f = L.rider.down?.fall; if (!f || !L.st.crash) return true; high = Math.max(high, f.high); still = f.still; far = Math.hypot(L.st.x - x0, L.st.z - z0); jump = Math.max(jump, Math.abs(L.st.z - was)); was = L.st.z; expect(L.st.crash.high).toBe(f.high); return false;
      });
      if (ask) expect(t).toBeCloseTo(1.2, 1); else { expect(t).toBeGreaterThan(1.6); expect(t).toBeLessThan(T.respawnMax + 0.05); expect(still).toBeGreaterThan(0.25); expect(L.st.crash).toBeNull(); }
      expect(high).toBeGreaterThan(1.3); expect(high).toBeLessThan(3.5); expect(far).toBeGreaterThan(8); expect(jump).toBeLessThan(0.25); expect(L.rider.down).toBeNull(); expect(L.events.at(-1)?.type).toBe('reset');
      const thuds = L.events.filter(e => e.type === 'thud'); expect(thuds.length).toBeGreaterThan(1); for (const e of thuds) if (e.type === 'thud') { expect(e.hard).toBeGreaterThan(1); expect(e.id).toBe('me'); expect(e.on).toBe('ground'); }
      expect(L.st.speed).toBeCloseTo(4, 1); expect(L.st.s).toBeLessThan(s); expect(s - L.st.s).toBeLessThan(60); expect(Math.abs(L.st.d)).toBeLessThan(3);
    }
  });
  it('leaves the ground a little over a sharp crest and lands again', () => {
    const L = lab({ climb: s => { const u = (s - 220) / 14; return 0.9 * Math.exp(-u * u); } }, { v: 25 }); let up = 0; L.run(8, { tuck: true }, () => { if (!L.st.grounded) up += DT; return L.st.s > 300; });
    expect(up).toBeGreaterThan(0.1); expect(up).toBeLessThan(1); expect(L.airs.length).toBeGreaterThan(0); expect(L.st.grounded).toBe(true); expect(L.st.crash).toBeNull();
  });
});
