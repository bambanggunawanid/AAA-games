import { beforeAll, describe, expect, it } from 'vitest';
import { quat, rng, type V3 } from '../../src/engine/math.ts';
import { makeWorld } from '../../src/engine/skeleton.ts';
import { DECKS, PART, PARTS, PLAN, createBody, deckOf, newPose, standing, type Pose } from '../../src/game/body.ts';
import { LIMITS, createFall } from '../../src/game/fall.ts';
import { gap, type Solid } from '../../src/game/obstacles.ts';
import { boxShapes, distanceTo, frameOf, type Shapes } from '../../src/game/shapes.ts';
import type { CarView } from '../../src/game/types.ts';
import { carShapes, evenPlace, hitCases, pastRail, people, ready, realRoad, roadCase, roadReady, run, skinned, trafficCases, type Case, type Even, type Person, type Report, type World3 } from './falls.ts';

/** What has to be true of every fall, whoever falls and whatever hits him: metres, radians, seconds, joules. */
function sound(r: Report, note: string): void {
  const at = (what: string) => `${what}: ${note}`;
  expect(r.nan, at('numbers')).toBe(false); expect(r.gap, at('joints hold together')).toBeLessThan(0.015); expect(r.strain, at('joints bend as they can')).toBeLessThan(0.5);
  expect(r.backward, at('no knee or elbow bends backwards')).toBeLessThan(0.15); expect(r.limb, at('an arm or a leg in his own body, s')).toBeLessThan(0.3);
  expect(r.car, at('in the car')).toBeLessThan(0.03); expect(r.ground, at('in the ground')).toBeLessThan(0.03); expect(r.thing, at('in a thing')).toBeLessThan(0.035); expect(r.board, at('the board in the car or the ground')).toBeLessThan(0.03);
  expect(r.jump, at('energy from nowhere in one step')).toBeLessThan(45); expect(r.gained, at('energy from nowhere')).toBeLessThan(350); expect(r.high, at('height')).toBeLessThan(6);
}
const middle = (l: number[], f = 0.5) => [...l].sort((a, b) => a - b)[Math.floor((l.length - 1) * f)];

describe.skipIf(!ready)('somebody hit by a car', () => {
  let crowd: Person[], shapes: Shapes; beforeAll(async () => { crowd = await people(); shapes = await carShapes(); }, 60000);

  for (const seed of [1, 2, 3]) it(`80 hits, seed ${seed}: never inside car or road, joints hold, everything ends`, () => {
    const all = hitCases(crowd, shapes, 80, seed).map(c => { const r = run(c, shapes); sound(r, c.note); expect(r.rest, c.note).toBeLessThan(4.3); return { ...c, r }; }), hits = all.filter(a => a.r.hit), fast = hits.filter(a => a.speed > 14);
    expect(middle(all.map(a => a.r.rest), 0.95)).toBeLessThan(3.6); expect(middle(all.map(a => a.r.strain), 0.9)).toBeLessThan(0.2);
    // a quick arm is through his chest within a step or two: it has to come out where it went in
    expect(all.reduce((s, a) => s + a.r.limbs, 0), 'arms and legs in his own body, s in all').toBeLessThan(1.5);
    // a real throw, and never a silly one
    expect(hits.length).toBeGreaterThan(60); expect(Math.max(...hits.map(a => a.r.high))).toBeLessThan(LIMITS.high + 0.4); expect(Math.max(...hits.map(a => a.r.far))).toBeLessThan(30);
    expect(middle(fast.map(a => a.r.high))).toBeGreaterThan(1.8); expect(middle(fast.map(a => a.r.far))).toBeGreaterThan(7);
    expect(Math.max(...hits.map(a => a.r.spin))).toBeLessThan(20); expect(hits.filter(a => a.r.hits > 1).length, 'thrown clear of the car, but for a leg on the roof rack').toBeLessThan(5);
  }, 60000);

  it('goes over a low nose, off to the side of a flat one, and is only knocked over by a light touch', () => {
    const cases = hitCases(crowd, shapes, 240, 11).filter(c => Math.abs(c.off) < 0.6 && c.speed > 12 && !c.note.includes('slide')), ways = (k: string) => cases.filter(c => c.kind === k).slice(0, 12).map(c => run(c, shapes)),
      low = [...ways('wagon'), ...ways('pickup')], flat = ways('van');
    expect(low.filter(r => r.hit?.way === 'over').length / low.length).toBeGreaterThan(0.7); expect(flat.filter(r => r.hit?.way === 'aside').length / flat.length).toBeGreaterThan(0.9);
    for (const r of low) if (r.hit?.way === 'over') expect(r.high).toBeGreaterThan(1.9);
    // a car that creeps, a rider who nearly stands
    for (const who of crowd) {
      const [c] = hitCases([who], shapes, 1, 5), r = run({ ...c, v: [0, 0, 1.2], place: evenPlace({ grade: 0, car: { kind: 'wagon', x: 0.2, z: shapes.wagon.max[2] + 0.6, v: 1.5 } }), ground: () => 0 }, shapes);
      sound({ ...r, ground: 0 }, who.name); expect(r.high).toBeLessThan(1.35); expect(r.far).toBeLessThan(4);
    }
  }, 60000);

  it('comes down clear of the car: beside it or behind it, not on the road before it', () => {
    let before = 0, n = 0; for (const c of hitCases(crowd, shapes, 48, 21)) {
      const car = {} as CarView; let touched = 0;
      const r = run({ ...c, every: (f, ms, i) => { if (i > 110) { const C = f.body.cars; for (let k = 0; k < C.n; k++) if (C.hit[k] > 60) touched++; } if (i === 480) c.place.traffic!.pose(0, ms, car); } }, shapes);
      if (!r.hit) continue; n++; if (touched > 3) before++;
    } expect(n).toBeGreaterThan(36); expect(before).toBeLessThan(3);
  }, 60000);

  it('is the same every time, also in a body that has fallen before', () => {
    const [a, b] = hitCases(crowd, shapes, 2, 77), F = createFall(a.who.plan, DECKS.board, a.place, shapes), go = (c: Case) => {
      const f = c === a ? F : createFall(c.who.plan, DECKS.board, c.place, shapes), s = c.who.link.start(c.at.world, c.at.root, c.at.board), o: number[] = []; f.start({ ...s, ms: 0, v: c.v, seed: 3 });
      for (let i = 1; i <= 300; i++) { f.step(i * 1000 / 120); o.push(...f.pose(1, newPose()).p, ...f.pose(1, newPose()).q); } return o;
    };
    const first = go(a); go(b); expect(go(a)).toEqual(first);
  });

  it('keeps the drawn skin out of the car, not only the balls', () => {
    let deepest = 0, frames = 0, bad = 0; const M = new Float64Array(12), out = new Float64Array(3), car = {} as CarView, p = newPose();
    for (const c of hitCases(crowd, shapes, 12, 11)) {
      const w = makeWorld(c.who.rig), s = c.place.traffic!; run({ ...c, seconds: 0.45, every: (f, ms, i) => {
        if (i % 2) return; f.pose(1, p); s.pose(0, ms, car); frameOf(car, M); const o: [number, number, number] = [p.p[0], p.p[1], p.p[2]]; c.who.link.bones(p, o, w); let deep = 0; frames++;
        for (const V of skinned(c.who, w, o)) for (let n = 0; n < V.length; n += 6) deep = Math.max(deep, -distanceTo(shapes[c.kind], M, 0, V[n], V[n + 1], V[n + 2], out)); deepest = Math.max(deepest, deep); if (deep > 0.03) bad++;
      } }, shapes);
    } expect(frames).toBeGreaterThan(300); expect(deepest).toBeLessThan(0.045); expect(bad / frames).toBeLessThan(0.01);
  }, 60000);

  it('somebody lying before a car is kicked aside, never driven through', () => {
    for (const [i, off] of [-0.8, -0.3, 0, 0.4, 0.9].entries()) for (const kind of ['wagon', 'van', 'pickup'] as const) {
      const who = crowd[i], fallen = (z: number): Even => ({ grade: 0.06, car: { kind, x: off, z, v: 11 } }), start = hitCases([who], shapes, 1, 9)[0], far = 40,
        base: Case = { ...start, ground: (_x, z) => -0.06 * z, v: [0, 0.3, 4], place: evenPlace(fallen(far)), seconds: 8 };
      let lay: V3 | null = null, moved = 0, still = 0;
      const r = run({ ...base, every: f => { if (!lay && f.still > 0.35) lay = [...f.mid] as V3; if (lay) moved = Math.max(moved, Math.hypot(f.mid[0] - lay[0], f.mid[2] - lay[2])); still = f.still; } }, shapes);
      // he lies still before the car comes; run() ends there, so the second part goes on by hand
      expect(lay, `${kind} ${off}`).not.toBeNull(); sound(r, `${kind} ${off}`); void moved; void still;
      const place = evenPlace(fallen(far)), F = createFall(who.plan, DECKS.board, place, shapes), s = who.link.start(start.at.world, start.at.root, start.at.board), M = new Float64Array(12), out = new Float64Array(3), car = {} as CarView;
      let deep = 0, shifted = 0, home: V3 | null = null; F.start({ ...s, ms: 0, v: [0, 0.3, 4], seed: 1 });
      for (let n = 1; n <= 840; n++) {
        const ms = n * 1000 / 120; F.step(ms); if (F.still > 0.3 && !home) home = [...F.mid] as V3; place.traffic!.pose(0, ms, car); frameOf(car, M); const B = F.body.balls();
        for (let b = 0; b < who.plan.balls.length; b++) deep = Math.max(deep, B[b * 4 + 3] - distanceTo(shapes[kind], M, 0, B[b * 4], B[b * 4 + 1], B[b * 4 + 2], out));
        if (home) shifted = Math.hypot(F.mid[0] - home[0], F.mid[2] - home[2]);
      }
      expect(deep, `${kind} ${off}`).toBeLessThan(0.03); if (Math.abs(off - home![0]) < 0.7) expect(shifted, `${kind} ${off}`).toBeGreaterThan(1); expect(F.still, `${kind} ${off}`).toBeGreaterThan(0.3);
    }
  }, 60000);

  it('drawn inside the car already, he goes back to where he touched it', () => {
    for (const [k, c] of hitCases(crowd, shapes, 24, 41).entries()) {
      const into = 0.1 + 0.3 * (k % 4) / 3, v: V3 = [0, 0, 10 + k], place = evenPlace({ grade: 0, car: { kind: c.kind, x: c.off * 0.6, z: shapes[c.kind].max[2] + 0.35 - into, v: 10 } }),
        F = createFall(c.who.plan, DECKS.board, place, shapes), s = c.who.link.start(c.at.world, c.at.root, c.at.board), M = new Float64Array(12), out = new Float64Array(3), car = {} as CarView, was = s.at.p.slice(),
        p = newPose();
      F.start({ ...s, ms: 0, v, seed: k }); F.pose(1, p); place.traffic!.pose(0, 0, car); frameOf(car, M); const B = F.body.balls(); let deep = 0;
      for (let b = 0; b < B.length / 4; b++) deep = Math.max(deep, B[b * 4 + 3] - distanceTo(shapes[c.kind], M, 0, B[b * 4], B[b * 4 + 1], B[b * 4 + 2], out)); expect(deep, c.note).toBeLessThan(0.01);
      const back = was[2] - p.p[2]; expect(back, c.note).toBeGreaterThan(-0.05); expect(Math.hypot(was[0] - p.p[0], back), c.note).toBeLessThan(into + 0.9); expect(Math.abs(was[1] - p.p[1]), c.note).toBeLessThan(0.3);
      for (let j = 1; j < PARTS; j++) for (let a = 0; a < 3; a++) expect(p.p[j * 3 + a] - p.p[a], 'the whole body together').toBeCloseTo(was[j * 3 + a] - was[a], 2);
    }
  });
  it('a parked car has its real shape: he hits bonnet and windows, not the air above them', () => {
    let bonnet = 0; const out = new Float64Array(3); for (const [k, c] of hitCases(crowd, shapes, 36, 61).entries()) {
      const yaw = k * 0.7, frame = frameOf({ kind: c.kind, x: 0, y: 0, z: 6, yaw, pitch: 0, roll: 0 }, new Float64Array(12)), box = { hx: 0.98, hz: 2.78, ux: Math.cos(yaw), uz: -Math.sin(yaw) };
      const q: Solid = { x: 0, y: 0, z: 6, r: 3, h: 1.6, kind: 'prop', what: 'a parked car', stuff: 'steel', box, car: { kind: c.kind, frame } }, note = `${c.kind} ${k}`;
      const r = run({ ...c, place: evenPlace({ grade: 0, things: [q] }), ground: () => 0, things: () => [q], v: [c.off, 1 + (k % 4), 8 + (k % 7) * 2], every: f => {
        for (const t of f.touches) if (t.thing === q) { expect(Math.abs(distanceTo(shapes[c.kind], frame, 0, t.x, t.y, t.z, out)), note).toBeLessThan(0.08); if (t.y < 1.2 && t.ny > 0.7 && gap(q, t.x, t.z) < -0.1) bonnet++; }
      } }, shapes); sound({ ...r, ground: 0 }, note);
    } expect(bonnet).toBeGreaterThan(5);
  }, 60000);
  it('a sign is narrower than a leg is long: nobody who lies there with a leg in it lengthwise is thrown about', () => {
    let far = 0, where = '', touched = 0; for (const [k, c] of hitCases(crowd, shapes, 120, 37).entries()) {
      // it shows him its edge, and he comes to lie around it because somebody else says that he does
      const yaw = Math.PI / 2 + ((k * 5) % 11 - 5) * 0.04, ux = Math.cos(yaw), uz = -Math.sin(yaw), sign: Solid = { x: ((k % 5) - 2) * 0.03, y: 0, z: 1.2 + (k % 6) * 0.35, r: 0.255, h: 1.84, kind: 'sign', what: 'a sign', stuff: 'steel', soft: true, light: 'sign', box: { hx: 0.25, hz: 0.05, ux, uz } };
      let last: number[] | null = null, was = 0, hit = false; const r = run({ ...c, place: evenPlace({ grade: 0, things: [sign] }), ground: () => 0, things: () => [sign], v: [((k * 7) % 5 - 2) * 0.2, 0.5, 2.5 + (k % 5)], every: (f, _, i) => {
        f.lead(sign.x + ((k * 3) % 7 - 3) * 0.04, 0, sign.z + ((k % 3) - 1) * 0.55, 0, 0, 0); for (const t of f.touches) if (t.thing) hit = true;
        const m = [...f.mid], v = Math.hypot(...f.vel); if (last && i > 6) { const d = Math.hypot(m[0] - last[0], m[1] - last[1], m[2] - last[2]) - Math.max(v, was) / 120; if (d > far) { far = d; where = `#${k} at ${(i / 120).toFixed(2)} s`; } } last = m; was = v;
      } }, shapes); if (hit) touched++; expect(r.nan).toBe(false);
    } if (process.env.TELL) process.stderr.write(`  ${touched} of 120 at the sign; at most ${(far * 100).toFixed(1)} cm farther in a step than his speed (${where})\n`);
    expect(touched).toBeGreaterThan(60); expect(far, where).toBeLessThan(0.05);
  }, 60000);
  it('a fence is thinner than an arm is long: no limb gets stuck in it, and none leaps out of it', () => {
    let fast = 0, stuck = 0, where = '', touched = 0; for (const [k, c] of hitCases(crowd, shapes, 150, 81).entries()) {
      const yaw = ((k * 5) % 11 - 5) * 0.17, ux = Math.cos(yaw), uz = -Math.sin(yaw), row: Solid[] = [-1, 0, 1].map(i => ({ x: i * 3.1 * ux, y: 0, z: 0.2 + (k % 4) * 0.25 + i * 3.1 * uz, r: 1.6, h: k % 3 ? 1.3 : 0.9, kind: 'prop', what: 'the fence', stuff: 'wood', box: { hx: 1.55, hz: k % 2 ? 0.08 : 0.28, ux, uz } })), q = row[1];
      // how far beyond the middle of the fence a point is, seen from where he comes
      const beyond = (x: number, z: number) => (z - q.z) * ux - (x - q.x) * uz; let last: Float64Array | null = null, held = 0, hit = false;
      const r = run({ ...c, place: evenPlace({ grade: 0, things: row }), ground: () => 0, things: () => row, v: [((k * 7) % 5 - 2) * 0.8, (k % 4) * 0.6, 4 + (k % 9) * 2.4], every: (f, _, i) => {
        const X = f.body.X, B = f.body.balls(); for (const t of f.touches) if (t.thing) hit = true; if (last && i > 6) for (let b = 0; b <= PARTS; b++) { const v = Math.hypot(X[b * 3] - last[b * 3], X[b * 3 + 1] - last[b * 3 + 1], X[b * 3 + 2] - last[b * 3 + 2]) * 120; if (v > fast) { fast = v; where = `part ${b} of #${k} at ${(i / 120).toFixed(2)} s`; } } last = Float64Array.from(X);
        // a forearm that has its elbow side here and its hand on the other side, below the top
        let through = false; for (const b of [4, 6]) { const on = c.who.plan.balls.map((l, n) => (l.part === b ? n : -1)).filter(n => n >= 0), side = on.map(n => (B[n * 4 + 1] < q.h - 0.12 ? Math.sign(beyond(B[n * 4], B[n * 4 + 2])) * (Math.abs(beyond(B[n * 4], B[n * 4 + 2])) > q.box!.hz ? 1 : 0) : 0)); if (side.includes(1) && side.includes(-1)) through = true; } held = through ? held + 1 : 0; if (held > 24) { stuck++; held = -1e9; }
      } }, shapes); if (hit) touched++; expect(r.nan).toBe(false);
    } if (process.env.TELL) process.stderr.write(`  ${touched} of 150 at the fence; fastest ${fast.toFixed(0)} m/s (${where}); an arm stuck in it longer than 0.2 s: ${stuck}\n`);
    expect(touched).toBeGreaterThan(120); expect(fast, where).toBeLessThan(45); expect(stuck).toBe(0);
  }, 60000);
  it('the same on wheel shoes, which stay on his feet', async () => {
    const shod = await people(['rider_b', 'rider_e', 'alien_a'], 0.095); for (const c of hitCases(shod, shapes, 18, 51)) { const r = run({ ...c, deck: null }, shapes); sound(r, c.note); expect(r.rest, c.note).toBeLessThan(4.3); }
  }, 60000);

  it('a braid swings after her, lies on the road, on her back and on cars, and hangs down in the end', async () => {
    const mika = await people(['rider_b']), [{ plan }] = mika, tail = plan.tail!; expect(tail.length).toBe(4); expect((await people(['rider_a']))[0].plan.tail ?? []).toEqual([]);
    const out = new Float64Array(3), M = new Float64Array(12), car = {} as CarView, long = tail.map((t, i) => (i ? Math.hypot(...t.p.map((x, k) => x - tail[i - 1].p[k])) : 0)); let ground = 0, inCar = 0, inHer = 0, stretch = 0, up = 0, still = 0, swings = 0;
    for (const c of hitCases(mika, shapes, 24, 71)) run({ ...c, every: (f, ms, i) => {
      if (i % 2) return; const P = f.pose(1, newPose()), t = P.tail!, B = f.body.balls(), head = B.subarray(4 * plan.balls.findIndex(b => b.part === PART.head && b.on === 'head')); c.place.traffic!.pose(0, ms, car); frameOf(car, M);
      for (let k = 1; k < 4; k++) {
        const x = t[k * 3], y = t[k * 3 + 1], z = t[k * 3 + 2], l = Math.hypot(x - t[k * 3 - 3], y - t[k * 3 - 2], z - t[k * 3 - 1]); expect(Number.isFinite(x + y + z)).toBe(true); stretch = Math.max(stretch, Math.abs(l / long[k] - 1));
        ground = Math.max(ground, tail[k].r - (y - c.ground(x, z)) * 0.99); inCar = Math.max(inCar, -distanceTo(shapes[c.kind], M, 0, x, y, z, out)); plan.balls.forEach((b, n) => { if (b.part < 3) inHer = Math.max(inHer, B[n * 4 + 3] - Math.hypot(x - B[n * 4], y - B[n * 4 + 1], z - B[n * 4 + 2])); });
      }
      // how far the tip is from where it would be on a stiff braid
      const q = [...P.q.subarray(8, 12)], stiff = quat.rot(q as [number, number, number, number], [0, 1, 2].map(k => tail[3].p[k] - tail[0].p[k]) as V3); if (Math.hypot(t[9] - t[0] - stiff[0], t[10] - t[1] - stiff[1], t[11] - t[2] - stiff[2]) > 0.1) swings++;
      if (f.still > 0.1) { still++; if (t[10] > head[1] + head[3] + 0.05) up++; }
    } }, shapes);
    expect(ground).toBeLessThan(0.02); expect(inCar).toBeLessThan(0.02); expect(inHer).toBeLessThan(0.03); expect(stretch).toBeLessThan(0.35); expect(swings).toBeGreaterThan(1000); expect(still).toBeGreaterThan(200); expect(up / still, 'stands up although she lies still').toBeLessThan(0.12);
  }, 60000);
  it('works without the file of the shapes, with boxes', () => {
    const boxes = boxShapes();
    for (const c of hitCases(crowd, shapes, 9, 31)) { const r = run(c, boxes); expect(r.nan).toBe(false); expect(r.gap, c.note).toBeLessThan(0.02); expect(r.car, c.note).toBeLessThan(0.04); expect(r.rest, c.note).toBeLessThan(4.5); }
  }, 60000);
});

describe.skipIf(!roadReady)('falls on the real road', () => {
  let crowd: Person[], shapes: Shapes, w: World3; beforeAll(async () => { crowd = await people(); shapes = await carShapes(); w = await realRoad(); }, 60000);
  it('hits by the traffic, in bends and on slopes', () => {
    const all = trafficCases(w, crowd, shapes, 56, 5).map(c => { const r = run(c, shapes); sound(r, c.note); for (const m of r.mid) expect(pastRail(w, m[0], m[2], c.s), `past a rail: ${c.note}`).toBeLessThan(0); return r; });
    expect(all.filter(r => r.hit).length).toBeGreaterThan(45); expect(middle(all.map(r => r.rest), 0.95)).toBeLessThan(4);
  }, 60000);
  it('rocks and trees are to him what is drawn: he lies on them and at them, never in them, also on stones that wheels roll over', () => {
    const r = rng(12), list = w.solids.filter(o => o.form && shapes.nature?.has(o.form.model)), out = new Float64Array(3); expect(list.filter(o => o.low).length).toBeGreaterThan(300); let n = 0, met = 0, trees = 0, low = 0;
    for (let k = 0; n < 45 && k < 9000; k++) {
      const o = list[Math.floor(r() * list.length)], q = { s: 0, d: 0 }; let best = 1e9; if (n % 3 === 0 && o.kind !== 'tree' || n % 3 === 1 && !o.low) continue; for (let u = 60; u < 4200; u += 25) { const t = w.track.at(u), e = Math.hypot(t.x - o.x, t.z - o.z); if (e < best) { best = e; q.s = u; } }
      w.track.projectTo(o.x, o.z, q.s, q); if (Math.abs(q.d) > 11 || q.s < 80) continue; const d = Math.sign(q.d) * Math.max(3.4, Math.abs(q.d) - 2.5), v = 6 + r() * 9, t = w.track.at(q.s - 5), l = 1 / Math.hypot(t.tx, t.tz), x = t.x - t.tz * l * d, z = t.z + t.tx * l * d; let on = false;
      if (w.hazards.under(x, z).some(t => (!t.light || t.soft) && gap(t, x, z) < 1.3)) continue;                                 // he does not begin within a wall
      const c = roadCase(w, crowd[n % 8], q.s - 5, d, v, (q.d - d) / 5 * v, r() * 2.5, ['cruise', 'tuck', 'airbrake'][n % 3], n, { spin: [(r() - 0.3) * 4, (r() - 0.5) * 4, (r() - 0.5) * 4], seconds: 6 }), note = `#${n} ${o.form!.model} at s ${q.s.toFixed(0)} d ${q.d.toFixed(1)}`;
      const got = run({ ...c, every: f => { for (const t of f.touches) if (t.thing?.form) { on = true; if (t.thing.kind === 'tree') trees++; if (t.thing.low) low++; expect(Math.abs(distanceTo(shapes.nature!.get(t.thing.form.model)!, t.thing.form.frame, 0, t.x, t.y, t.z, out, t.thing.form.k)), `touches the air: ${note}`).toBeLessThan(0.1); } } }, shapes);
      sound(got, note); expect(got.rest, note).toBeLessThan(5.6); if (on) met++; n++;
    } expect(n).toBe(45); expect(met).toBeGreaterThan(20); expect(trees).toBeGreaterThan(5); expect(low).toBeGreaterThan(5);
  }, 60000);
  it('falls of every kind: rails, the bridge, rocks, trees and parked cars hold him', () => {
    const r = rng(8), firm = w.solids.filter(o => (!o.light || o.soft) && !o.low), near = new Map<Solid, { s: number; d: number }>(); let n = 0;
    for (let k = 0; n < 60 && k < 4000; k++) {
      let s = 60 + r() * 4100, d = (r() * 2 - 1) * 3.4, v = 6 + r() * 22, side = (r() - 0.5) * 14; const f = w.track.flagsAt(s), mode = n % 3;
      if (mode === 0) { if (!(f & 7)) continue; side = (f & 1 || f & 4 && r() < 0.5 ? -1 : 1) * (4 + r() * 6); }                    // at a rail or the parapet
      // at a thing
      if (mode === 1) {
        const o = firm[Math.floor(r() * firm.length)], q = { s: 0, d: 0 }; let best = 1e9; for (let u = 60; u < 4200; u += 25) { const t = w.track.at(u), e = Math.hypot(t.x - o.x, t.z - o.z); if (e < best) { best = e; q.s = u; } }
        w.track.projectTo(o.x, o.z, q.s, q); if (Math.abs(q.d) > 8 || q.s < 80) continue; near.set(o, q); s = q.s - 8; d = Math.max(-3.4, Math.min(3.4, q.d)); side = (q.d - d) / 8 * v;
      }
      const c = roadCase(w, crowd[n % 8], s, d, v, side, r() * 2, ['cruise', 'tuck', 'carve_heel', 'airbrake'][n % 4], n, { spin: [(r() - 0.3) * 4, (r() - 0.5) * 4, (r() - 0.5) * 4], seconds: 6 }),
        note = `#${n} s ${s.toFixed(0)} d ${d.toFixed(1)} v ${v.toFixed(0)} side ${side.toFixed(1)}`, got = run(c, shapes);
      sound(got, note); expect(got.rest, note).toBeLessThan(5.2); n++;
      if (mode === 0) for (const m of got.mid) { const p = pastRail(w, m[0], m[2], s); if (p > 0 && p < 1.5) expect(p, `through the rail: ${note}`).toBeLessThan(0.1); }
    } expect(n).toBe(60);
  }, 60000);
});

describe('the body alone', () => {
  it('falls like a stone where the ground ends, not faster, and hangs neither on the edge nor on the air above it', () => {
    const edge = (x: number) => (x > 0.8 ? -40 : 0); for (const [v, up] of [[5, 0], [9, 3], [2.5, 0]] as const) for (const turn of [0, 0.7]) {
      const F = createFall(PLAN, DECKS.board, { ...evenPlace({ grade: 0 }), height: edge }, boxShapes()); F.start({ at: standing(PLAN, 0, 0.3, 0, [0, Math.sin(turn / 2), 0, Math.cos(turn / 2)]), ms: 0, v: [v, up, 0], spin: [0, 0, -1] }); let last: number = up, most = 0, gone = 0;
      for (let i = 1; i <= 300 && F.mid[1] > -36; i++) { F.step(i * 1000 / 120); const y = F.vel[1]; if (F.mid[0] > 1.6) { gone++; most = Math.max(most, last - y); expect(Math.hypot(F.vel[0], F.vel[2])).toBeLessThan(v + 0.5); } last = y; }
      expect(gone, `${v} m/s`).toBeGreaterThan(100); expect(most, `${v} m/s`).toBeLessThan(9.81 / 120 + 0.03); expect(F.mid[1]).toBeLessThan(-20);
    }
  });
  const shapes = boxShapes(), flat = (o: Even = {}) => evenPlace({ grade: 0, ...o }), drop = (y: number, turn = [0, 0, 0, 1], plan = PLAN): Pose => standing(plan, 0, y, 0, turn);
  it('begins exactly where it is put, blends between steps, and comes to rest', () => {
    const F = createFall(PLAN, DECKS.board, flat(), shapes), at = drop(0.4, [0.1, 0.2, 0, 0.97468]), a = newPose(), b = newPose(), m = newPose(); F.start({ at, ms: 0, v: [0, 0, 6] }); F.pose(1, a);
    for (let i = 0; i < 39; i++) expect(a.p[i]).toBeCloseTo(at.p[i], 2); for (let i = 0; i < 56; i++) expect(a.q[i]).toBeCloseTo(at.q[i], 3);
    for (let i = 1; i <= 40; i++) F.step(i * 1000 / 120); F.pose(0, a); F.pose(1, b); F.pose(0.5, m); for (let i = 0; i < 42; i++) expect(m.p[i]).toBeCloseTo((a.p[i] + b.p[i]) / 2, 9); expect(Math.hypot(...m.q.subarray(0, 4))).toBeCloseTo(1, 9);
    // and stays there
    let i = 41; for (; i < 480 && F.still < 0.4; i++) F.step(i * 1000 / 120); expect(i).toBeLessThan(440); expect(F.high).toBeLessThan(0.45); const z = F.mid[2]; for (let k = 0; k < 60; k++) F.step((i + k) * 1000 / 120); expect(F.mid[2]).toBe(z);
    F.body.shove(0, 1, 2); F.step(i * 1000 / 120); expect(F.still).toBeLessThan(0.1);
  });
  it('a second in the air: nothing drifts, energy only goes', () => {
    const b = createBody(PLAN, null, flat(), shapes); b.start({ at: drop(50), ms: 0, v: [3, 0, 0], spin: [1, 2, 0.5] }); const e = b.energy(), x = b.mid[0]; for (let i = 1; i <= 120; i++) b.step(i * 1000 / 120);
    expect(b.mid[0] - x).toBeCloseTo(3, 1); expect(b.mid[1]).toBeCloseTo(50 + (PLAN.joint[0][1] + 0.113 - 0.95) - 9.81 / 2 + 0.95, 0); expect(b.energy()).toBeLessThan(e + 1); expect(b.energy()).toBeGreaterThan(e - 160);
    expect(b.strain()).toBeLessThan(0.05);
  });
  it('lies on a slope without creeping', () => {
    const lie = (grade: number) => {
      const F = createFall(PLAN, null, evenPlace({ grade }), shapes), g = Math.atan(grade); F.start({ at: standing(PLAN, 0, 0.1, 0, [Math.sin(0.785 + g / 2), 0, 0, Math.cos(0.785 + g / 2)]), ms: 0, v: [0, 0, 0] });
      for (let i = 1; i <= 480; i++) F.step(i * 1000 / 120); return F;
    };
    const a = lie(0.12); expect(a.still).toBeGreaterThan(1); expect(Math.hypot(a.mid[0], a.mid[2])).toBeLessThan(2.5);
  });
  it('the board rolls on along its wheels and stops across them; every deck behaves, wheel shoes have none', () => {
    const roll = (yaw: number) => {
      const F = createFall(PLAN, DECKS.board, flat(), shapes), at = drop(0), q = quat.axis([0, 1, 0], yaw); at.q.set(q, PARTS * 4); F.start({ at, ms: 0, v: [0, 4, -3], board: { v: [0, 0, 5] } });
      for (let i = 1; i <= 120; i++) F.step(i * 1000 / 120); return F.pose(1, newPose()).p[PART.board * 3 + 2];
    };
    expect(roll(0)).toBeGreaterThan(4); expect(roll(Math.PI / 2)).toBeLessThan(2.6);
    for (const deck of [DECKS.jet, DECKS.hover_a, DECKS.hover_b, null]) for (let k = 0; k < 4; k++) {
      const F = createFall(PLAN, deck, flat({ grade: 0.05 }), shapes); F.start({ at: drop(0), ms: 0, v: [k - 1, 1, 9 + 4 * k], spin: [3, 0, 1], seed: k }); let i = 1;
      for (; i < 600 && F.still < 0.4; i++) { F.step(i * 1000 / 120); const B = F.body.balls(); for (let n = 0; n < B.length / 4; n++) expect(B[n * 4 + 3] - (B[n * 4 + 1] + 0.05 * B[n * 4 + 2]) * 0.9988).toBeLessThan(0.03); }
      expect(i).toBeLessThan(560); expect(F.body.strain()).toBeLessThan(0.3);
    }
    expect(deckOf(0, 0)).toBe(DECKS.board); expect(deckOf(1, 0)).toBeNull(); expect(deckOf(2, 0)).toBe(DECKS.jet); expect(deckOf(3, 0)).toBe(DECKS.hover_a); expect(deckOf(3, 7)).toBe(DECKS.hover_b);
  });
  it('a rail and a wall hold him, and tell what was touched', () => {
    for (let k = 0; k < 12; k++) {
      const place = flat({ rail: 3 }), F = createFall(PLAN, DECKS.board, place, shapes), on = new Set<string>(), v = 3 + k; F.start({ at: drop(0.1 * (k % 5)), ms: 0, v: [v, 1.5 + (k % 3), 8], spin: [1, 0, -2], seed: k });
      let far = -9, hard = 0;
      for (let i = 1; i <= 480 && F.still < 0.4; i++) {
        F.step(i * 1000 / 120); far = Math.max(far, F.body.X[0], F.body.X[3]);
        for (const t of F.touches) { on.add(t.on); if (t.on === 'fence') { expect(t.fence).toBe('steel'); if (t.part < 3) { expect(t.nx).toBeLessThan(0.3); hard = Math.max(hard, t.hard); } } }
      }
      expect(far, `v ${v}`).toBeLessThan(3); expect(on.has('ground')).toBe(true); expect(on.has('fence')).toBe(true); expect(hard).toBeGreaterThan(1);
    }
    const wall: Solid = { x: 0, y: 0, z: 8, r: 3, h: 2.5, kind: 'wall', what: 'the wall', stuff: 'stone', box: { hx: 3, hz: 0.3, ux: 1, uz: 0 } }, cone: Solid = { x: 0, y: 0, z: 4, r: 0.17, h: 0.69, kind: 'prop', light: 'cone' };
    const F = createFall(PLAN, DECKS.board, flat({ things: [wall, cone] }), shapes); F.start({ at: drop(0), ms: 0, v: [0, 2, 12] }); let hit = 0, knocked = 0;
    for (let i = 1; i <= 360; i++) {
      F.step(i * 1000 / 120); for (const t of F.touches) if (t.thing === wall) hit = Math.max(hit, t.hard); knocked += F.met.filter(o => o === cone).length; for (let p = 0; p < PARTS; p++) expect(F.body.X[p * 3 + 2]).toBeLessThan(7.75);
    }
    expect(hit).toBeGreaterThan(4); expect(knocked).toBe(1);
  });
  it('scrapes while he slides and is silent when he lies', () => {
    const F = createFall(PLAN, null, flat(), shapes); F.start({ at: drop(0), ms: 0, v: [0, 0, 10], spin: [2, 0, 0] }); let loud = 0, i = 1;
    for (; i < 500 && F.still < 0.4; i++) { F.step(i * 1000 / 120); if (F.scrape[0].slip > 1) { loud++; expect(F.scrape[0].on).toBe('ground'); expect(Math.abs(F.scrape[0].y)).toBeLessThan(0.05); } }
    expect(loud).toBeGreaterThan(20); F.step(i * 1000 / 120); expect(F.scrape[0].slip).toBe(0); expect(F.touches.length).toBe(0);
  });
  it('is led gently to where somebody else says he is', () => {
    const go = (k: number) => {
      const F = createFall(PLAN, DECKS.board, flat(), shapes); F.start({ at: drop(0), ms: 0, v: [0, 1, 8], seed: 4 }); let most = 0, vx = 0, vz = 8;
      for (let i = 1; i <= 360; i++) { if (k) F.lead(2, 0, 9, 0, 0, 0); F.step(i * 1000 / 120); if (i > 60) most = Math.max(most, Math.hypot(F.vel[0] - vx, F.vel[2] - vz)); vx = F.vel[0]; vz = F.vel[2]; }
      return { off: Math.hypot(F.mid[0] - 2, F.mid[2] - 9), most };
    }, alone = go(0), led = go(1);
    expect(led.off).toBeLessThan(0.8); expect(led.off).toBeLessThan(alone.off); expect(led.most).toBeLessThan(4);
  });
  it('a blow that he has taken over there, but not here, sends him the same way at once', () => {
    const F = createFall(PLAN, DECKS.board, flat(), shapes); F.start({ at: drop(0), ms: 0, v: [0, 0, 9], seed: 4 }); let x = 0, y = 0, z = 0.04; for (let i = 1; i <= 24; i++) { z += 9 / 120; F.lead(0, 0, z, 0, 0, 9); F.step(i * 1000 / 120); } expect(F.vel[2]).toBeGreaterThan(6);
    const v = [4, 5, -13]; for (let i = 25; i <= 29; i++) { x += v[0] / 120; y += v[1] / 120; z += v[2] / 120; F.lead(x, y, z, v[0], v[1], v[2]); F.step(i * 1000 / 120); } expect(Math.hypot(F.vel[0] - v[0], F.vel[1] - v[1], F.vel[2] - v[2])).toBeLessThan(4);
  });
  it('a body far away may run with half the substeps', () => {
    const F = createFall(PLAN, DECKS.board, flat({ grade: 0.06 }), shapes); F.least = 2; F.start({ at: drop(0), ms: 0, v: [1, 1, 14], spin: [2, 0, 1] }); let i = 1, deep = 0;
    for (; i < 600 && F.still < 0.4; i++) { F.step(i * 1000 / 120); const B = F.body.balls(); for (let n = 0; n < PLAN.balls.length; n++) deep = Math.max(deep, B[n * 4 + 3] - (B[n * 4 + 1] + 0.06 * B[n * 4 + 2]) * 0.998); }
    expect(i).toBeLessThan(560); expect(deep).toBeLessThan(0.05);
  });
});
