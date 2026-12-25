/** Rockets, drones, plasma, the mothership and who wins. */
import { describe, expect, it, vi } from 'vitest';
import { ActionKind, RiderFlags, type RiderAction } from '../../src/net/types.ts';
import type { Controls, GameEvent, OtherRider } from '../../src/game/types.ts';
import { newNetState } from '../../src/game/bots.ts';
import { random } from '../../src/game/math.ts';
import { createShip } from '../../src/game/pattern.ts';
import type { SessionPlus } from '../../src/game/session.ts';
import { createPlayback } from '../../src/net/playback.ts';
import { createDriver, createFighter, DECENT, EXPERT, NOVICE } from './drivers.ts';
import { deed, FRAME, has, open, person, plain, ride } from './fights.ts';
import { act, still } from './plain.ts';
import { made, madeGround } from './world.ts';

vi.setConfig({ testTimeout: 120_000 });                        // whole races, on a machine that may be busy

/** Rolls along the made-up road for `to` ms with a driver, against aliens. */
const against = (o = {}) => open({ mode: 1, bots: 5, ...o }, made, madeGround);

describe('rockets', () => {
  /** Rolling down the plain with three rockets from the first crate. */
  const armed = (o = {}) => { const s = open({ mode: 0, rockets: true, skills: false, ...o }); let ms = 0; while (!s.arena.ammo && ms < 60_000) { const c = s.arena.crates[0]; ride(s, ms, ms + 200, act({ steer: c ? Math.max(-0.2, Math.min(0.2, (plain.project(c.x, c.z, c.s).d - s.rider.d) * 0.2 + s.rider.yaw * 2)) : 0 })); ms += 200; } return { s, ms }; };
  it('need a crate, and say so', () => { const s = open({ mode: 0, rockets: true, bots: 0 }); ride(s, 0, 3000); expect(has(ride(s, 3000, 3100, act({ fire: true })), 'denied').map(e => e.why)).toEqual(['ammo']); const f = open({ mode: 1, bots: 0 }); ride(f, 0, 3000); expect(f.arena.ammo).toBe(3); expect(s.takeActions()).toEqual([]); expect(armed().s.arena.ammo).toBe(3); });
  it('lock on somebody ahead after 0.45 s and tell the others target and flight time', () => {
    const { s, ms } = armed(), p = person('p'); let at = 0; expect(s.rider.flags & RiderFlags.Armed).toBeTruthy(); s.takeActions();
    const e = ride(s, ms, ms + 1500, still, [p], t => { p.put(s.rider.s + 60, s.rider.d, s.rider.speed); if (!at && (s.arena.lock?.hold ?? 0) >= 1) at = t - ms; });
    expect(has(e, 'locked').map(q => q.id)).toEqual(['p']); expect(at).toBeGreaterThan(430); expect(at).toBeLessThan(620); expect(has(ride(s, ms + 1500, ms + 1600, act({ fire: true }), [p]), 'fire')).toMatchObject([{ id: 'me', target: 'p' }]); expect(s.arena.ammo).toBe(2);
    const a = s.takeActions(); expect(a.length).toBe(1); expect(a[0]).toMatchObject({ kind: ActionKind.Rocket, target: 'p', b: 1 }); expect(a[0].a).toBeGreaterThan(1000); expect(a[0].a).toBeLessThan(1700); expect(s.arena.shots[0]).toMatchObject({ kind: 'rocket', from: 'me', to: 'p' });
    // no word from him: it hit. If he says it came to nothing, it did not
    const more = ride(s, ms + 1600, ms + 4500, still, [p], () => p.put(s.rider.s + 60, s.rider.d, s.rider.speed)); expect(has(more, 'blast').length).toBe(1); expect(has(more, 'struck')).toMatchObject([{ id: 'p', by: 'me', how: 'rocket' }]);
    ride(s, ms + 4500, ms + 4600, act({ fire: true }), [p]); s.receive('p', deed(ActionKind.Block, ms + 5700, 'me', 1, 0)); expect(has(ride(s, ms + 4600, ms + 8000, still, [p]), 'struck')).toEqual([]);
  });
  it('do not lock on whoever is behind, beside, too near or too far, and fly straight without a target', () => {
    const { s, ms } = armed(); let t = ms; for (const [ds, d] of [[-40, 0], [8, 0], [170, 0], [20, -8]]) { const p = person('p'); ride(s, t, t + 900, still, [p], () => p.put(s.rider.s + ds, s.rider.d + d, s.rider.speed)); t += 900; expect([ds, s.arena.lock]).toEqual([ds, null]); }
    s.takeActions(); const e = ride(s, t, t + 2500, act({ fire: true })); expect(s.takeActions()[0]).toMatchObject({ kind: ActionKind.Rocket, target: '' }); expect(has(e, 'blast').length).toBe(1); expect(has(e, 'struck')).toEqual([]);
  });
  /** A rocket flies at this rider; `then` happens at its launch. */
  const incoming = (c: (t: number) => Partial<Controls>, before?: (s: SessionPlus) => void, who = 0, flight = 1000) => {
    const s = open({ who, gear: 0, skills: true, rockets: true }), p = person('p'); let all: GameEvent[] = []; ride(s, 0, 12_000, act({ tuck: true }), [p], () => p.put(Math.max(1, s.rider.s - 40), 1, s.rider.speed)); before?.(s); s.takeActions();
    s.receive('p', deed(ActionKind.Rocket, 12_000, 'me', flight)); all = ride(s, 12_000, 13_600, t => act(c(t - 12_000)), [p]); return { s, all, acts: s.takeActions() };
  };
  it('throw the one they hit', () => { const { all, acts, s } = incoming(() => ({})); expect(has(all, 'fire')).toMatchObject([{ id: 'p', target: 'me' }]); expect(has(all, 'hurt')).toMatchObject([{ how: 'rocket', by: 'p' }]); expect(has(all, 'crash').map(e => e.cause)).toEqual(['rocket']); expect(acts.filter(a => a.kind === ActionKind.Block)).toEqual([]); expect(s.arena.hurt).toBeGreaterThan(0); });
  it('and everything else that the host has switched off are not to be had by a changed client either', () => {
    const calm = { who: 0, gear: 0, rockets: false, skills: false } as const, after = (o: Parameters<typeof open>[0]) => {
      const s = open(o), p = person('p'); ride(s, 0, 12_000, act({ tuck: true }), [p], () => p.put(Math.max(1, s.rider.s - 3), 1, s.rider.speed)); s.takeActions();
      for (const k of [ActionKind.Rocket, ActionKind.Zap, ActionKind.Shove, ActionKind.Skill]) s.receive('p', deed(k, 12_000, 'me', k === ActionKind.Skill ? 0 : 600)); return ride(s, 12_000, 13_600, act({ tuck: true }), [p]).map(e => e.type).filter(t => /^(fire|hurt|shove|skill|crash|rocket)$/.test(t));
    };
    expect(after(calm)).toEqual([]); expect(after({ ...calm, rockets: true })).toContain('fire'); expect(after({ ...calm, skills: true })).toEqual(expect.arrayContaining(['shove', 'skill']));
  });
  it('come to nothing against a hard swerve, a dash, a leap and whoever just came back, who say so', () => {
    const dash = incoming(t => ({ skill: t > 750, steer: t > 750 && t < 900 ? -1 : 0 }), s => s.charge(1000), 3), leap = incoming(t => ({ skill: t > 300 }), s => s.charge(1000), 5), back = incoming(() => ({}), s => s.respawn()), swerve = incoming(t => ({ steer: t > 300 && t < 1350 ? -1 : 0 }), undefined, 0, 1300);
    expect(incoming(t => ({ steer: t > 700 && t < 1050 ? -1 : 0 })).s.arena.hurt).toBeGreaterThan(0);       // too late
    for (const x of [swerve, dash, leap, back]) { expect(has(x.all, 'crash')).toEqual([]); expect(has(x.all, 'hurt')).toEqual([]); expect(has(x.all, 'blocked')).toMatchObject([{ how: 'rocket', by: 'p' }]); expect(x.acts.filter(a => a.kind === ActionKind.Block)).toMatchObject([{ target: 'p' }]); }
  });
});

describe('against the aliens', () => {
  it('are Zix and Brugg in turn on hoverboards, with names of their own and three hit points', () => {
    const s = against(); ride(s, 0, 4000); expect(s.bots.map(b => b.who)).toEqual([6, 7, 6, 7, 6]); for (const b of s.bots) { expect(b.gear).toBe(3); expect(b.hp).toBe(3); expect(b.maxHp).toBe(3); expect(b.name).not.toBe('Nico'); expect(b.state.flags & RiderFlags.Pushing).toBe(0); }
    for (const b of open({ bots: 3 }).bots) expect([b.who, b.gear, b.maxHp]).toEqual([0, 0, 0]);
  });
  it('a struck one spins to a stop, three hits take it out, and it never finishes', () => {
    const s = against(); ride(s, 0, 20_000); s.setKnocks([{ bot: 0, t: 20_100, hits: 1 }]); ride(s, 20_000, 21_000); const b = s.bots[0]; expect(b.hp).toBe(2); expect(b.state.flags & RiderFlags.Struck).toBeTruthy(); expect(Math.hypot(b.state.vx, b.state.vz)).toBeLessThan(0.1);
    const list = [{ bot: 0, t: 20_100, hits: 1 }, { bot: 0, t: 26_000, hits: 1 }, { bot: 0, t: 32_000, hits: 1 }]; s.setKnocks(list); const e = ride(s, 21_000, 34_000); expect(b.hp).toBe(0);
    // it flies off its board, lies there for a while, and is gone
    expect(b.state.flags & RiderFlags.Crashed).toBeTruthy(); expect(b.state.flags & RiderFlags.Gone).toBeFalsy(); const d = s.fallen(b.id)!; expect(d.fall.high).toBeLessThan(0.6); expect(Math.hypot(b.state.x - d.fall.mid[0], b.state.z - d.fall.mid[2])).toBeLessThan(1e-6);
    e.push(...ride(s, 34_000, 36_500)); expect(b.state.flags & RiderFlags.Gone).toBeTruthy(); expect(s.fallen(b.id)).toBeNull(); expect(has(e, 'thud').filter(x => x.id === b.id).length).toBeGreaterThan(1); expect(has(e, 'blast').filter(x => x.kind === 'board').length).toBe(1); expect(s.expectedFinish(0)).toBe(Infinity);
    expect(s.place([]).of).toBe(6);
  });
  it('give every client the same ride to the centimetre, whatever its frame rate and the order of the news', () => {
    const rnd = random(3), events: { at: number; from: string; a: RiderAction }[] = [];
    for (let i = 0; i < 14; i++) { const t = 9000 + i * 1900, from = i % 2 ? 'ann' : 'ben'; events.push({ at: t + 150, from, a: { n: i + 1, kind: i % 3 === 2 ? ActionKind.Shove : ActionKind.Rocket, t, target: `bot${Math.floor(rnd() * 5)}`, a: i % 3 === 2 ? 1 : 700, b: i % 3 === 2 ? 0.55 : 1 } }); }
    const knocks = events.map(({ a }) => ({ bot: +a.target.slice(3), t: a.kind === ActionKind.Rocket ? a.t + a.a : a.t, hits: a.kind === ActionKind.Rocket ? 1 : 0 }));
    const play = (fps: number, how: 'live' | 'late' | 'list') => {
      const s = against({ self: 'me', order: ['me', 'ann', 'ben'], whoOf: () => 0 }), people = [person('ann', made), person('ben', made)]; people.forEach((p, i) => p.put(20 + i * 3, 1, 5)); let k = 0;
      const news = how === 'late' ? [...events].sort((a, b) => (a.at % 700) - (b.at % 700)).map(e => ({ ...e, at: 38_000 })) : events;
      for (let i = 1; i <= 50 * fps; i++) { const ms = i * 1000 / fps; if (how !== 'list') while (k < news.length && news[k].at <= ms) { s.receive(news[k].from, news[k].a); k++; } else if (ms > 37_000) s.setKnocks([...knocks].reverse()); s.update(ms, act({ tuck: true }), people); }
      return s.bots.map(b => ({ hp: b.hp, x: b.state.x, y: b.state.y, z: b.state.z, flags: b.state.flags, end: b.hp ? s.expectedFinish(b.look) : 0 }));
    };
    const a = play(60, 'live'), all = [play(25, 'live'), play(144, 'live'), play(60, 'late'), play(30, 'list')]; expect(a.some(b => b.hp < 3)).toBe(true);
    for (const b of all) b.forEach((q, i) => { expect(q.hp).toBe(a[i].hp); expect(q.flags).toBe(a[i].flags); expect(Math.hypot(q.x - a[i].x, q.y - a[i].y, q.z - a[i].z)).toBeLessThan(0.01); expect(Math.abs(q.end - a[i].end)).toBeLessThan(1); });
  });
  /** One bolt after the other flies at a rider who holds his lane or swerves away from each of them. */
  const bolts = (swerve: boolean, o: { ghost?: boolean; seconds?: number; seed?: number } = {}) => {
    const s = against({ seed: o.seed ?? 4 }), all: GameEvent[] = [], seen = new Map<string, number>(), drive = createDriver(made, EXPERT); const volleys = new Set<string>(); let ghost = 0;
    for (let i = 1; i < 60 * (o.seconds ?? 80); i++) {
      const ms = i * FRAME, c: Controls = { ...drive(s, ms) }; let start = -1; for (const q of s.arena.shots) if (q.kind === 'plasma') { if (!seen.has(q.id)) { seen.set(q.id, ms); volleys.add(q.id.slice(0, q.id.lastIndexOf('-'))); } start = Math.max(start, seen.get(q.id)!); }
      if (swerve && start > 0 && ms - start > 130) { c.steer = s.rider.d > 1.6 ? -1 : 1; c.slide = false; }
      const e = s.update(ms, c, []); all.push(...e.map(x => ({ ...x }))); if (s.rider.flags & RiderFlags.Ghost && e.some(x => x.type === 'hurt')) ghost++;
      if (o.ghost && !s.rider.crash) (s as SessionPlus).respawn();
    }
    return { volleys: volleys.size, hits: has(all, 'hurt').filter(h => h.how === 'plasma').length, crashes: has(all, 'crash').filter(c => c.cause === 'plasma').length, ghost };
  };
  it('shoot bolts that hit whoever rides on, and that a swerve dodges', () => {
    const sum = (swerve: boolean) => [4, 5, 6].map(seed => bolts(swerve, { seed })).reduce((a, b) => ({ volleys: a.volleys + b.volleys, hits: a.hits + b.hits }), { volleys: 0, hits: 0 }), on = sum(false), off = sum(true);
    console.log(`  plasma: ${on.volleys} volleys, ${on.hits} hits riding on; ${off.volleys} volleys, ${off.hits} hits when swerving`); expect(on.hits).toBeGreaterThan(8); expect(off.hits / off.volleys).toBeLessThan(on.hits / on.volleys * 0.65);
  });
  it('mothership and bolts never hurt anybody while he is a ghost', () => { const g = bolts(false, { ghost: true, seconds: 30 }); expect(g.hits).toBe(0); expect(g.ghost).toBe(0); });
  it('the mothership burns whoever stays on a marked spot: a fifth of the speed, then a crash', () => {
    const s = against({ bots: 0 }), ship = createShip(made, 11), drive = createDriver(made, DECENT), all: GameEvent[] = []; let ms = 0, wasUfo = false, hurt = 0;
    while (s.rider.s < ship.over[0].s1 && ms < 150_000) {
      ms += FRAME; const c = { ...drive(s, ms) }; const spot = s.arena.strikes.find(q => { const p = made.project(q.x, q.z, s.rider.s); return p.s > s.rider.s && p.s < s.rider.s + 14 && p.d > 0.2; }); if (spot) c.steer = Math.max(-0.6, Math.min(0.6, (made.project(spot.x, spot.z, s.rider.s).d - s.rider.d) * 0.6));
      const v = s.rider.speed; for (const e of s.update(ms, c, [])) { all.push({ ...e }); if (e.type === 'hurt') hurt = v; } if (hurt && !all.slice(-2).some(e => e.type === 'hurt' && s.rider.speed === hurt)) { s.update(ms += FRAME, c, []); if (!s.rider.crash) expect(s.rider.speed / hurt).toBeCloseTo(0.8, 1); hurt = 0; } wasUfo ||= s.arena.ufo !== null;
    }
    expect(wasUfo).toBe(true); expect(has(all, 'ufo')[0].on).toBe(true); expect(has(all, 'hurt').filter(e => e.how === 'beam').length).toBeGreaterThan(1);
  });
  it('a drone takes one hit, says so and is gone; the next one lands', () => {
    const p = person('zed', made), s = against({ seed: 4, bots: 0, order: ['me', 'zed'], whoOf: () => 6 }), drive = createDriver(made, EXPERT), all: GameEvent[] = []; let ms = 0;
    const go = (until: () => boolean, most: number) => { const end = ms + most; while (ms < end && !until()) { ms += FRAME; p.put(Math.max(1, s.rider.s - 30), 1, s.rider.speed); const c = drive(s, ms), q = s.arena.crates.find(x => x.kind === 'drone' && x.s > s.rider.s + 2 && x.s < s.rider.s + 60); if (q && !c.slide) c.steer = Math.max(-1, Math.min(1, c.steer * 0.5 + (made.project(q.x, q.z, q.s).d - s.rider.d) * 0.4)); all.push(...s.update(ms, c, [p]).map(e => ({ ...e }))); } };
    go(() => s.arena.drone > 0, 200_000); expect(s.arena.drone).toBeCloseTo(1, 2); go(() => (s.rider.flags & RiderFlags.Drone) !== 0 && s.rider.grounded && !s.rider.crash, 5000); expect(s.rider.flags & RiderFlags.Drone).toBeTruthy(); s.takeActions();
    s.receive('zed', deed(ActionKind.Rocket, ms, 'me', 100)); go(() => false, 200); expect(has(all, 'blocked')).toMatchObject([{ how: 'rocket', by: 'zed' }]); expect(s.arena.drone).toBe(0); expect(s.takeActions()).toMatchObject([{ kind: ActionKind.Block, target: 'zed' }]);
    go(() => s.rider.grounded, 3000); s.receive('zed', deed(ActionKind.Rocket, ms, 'me', 100)); go(() => false, 200); expect(has(all, 'crash').at(-1)?.cause).toBe('rocket');
  });
});

describe('hits that count', () => {
  it('alone an alien that waits for a slow rider can be hit as long as it rides, not only until its planned time', () => {
    const s = against({ solo: true, bots: 4, seed: 12 }), planned = s.bots.map((_, i) => s.expectedFinish(i)), drive = createFighter(made, NOVICE, 2, { shoot: false }); let ms = 0, late = 0, struck = 0; const hp = () => s.bots.reduce((n, b) => n + b.hp, 0);
    while (s.finished === null && ms < 500_000 && struck < 1) {
      ms += FRAME; const c = drive(s, ms), lock = s.arena.lock, i = lock ? Number(lock.id.slice(3)) : -1; c.fire = i >= 0 && lock!.hold >= 1 && ms > planned[i] + 2000 && Math.floor(ms / 100) % 2 === 0; const before = hp();
      for (const e of s.update(ms, c, [])) { if (e.type === 'fire') late++; if (e.type === 'struck' && e.by === 'me' && e.how === 'rocket') { struck++; expect(hp()).toBeLessThan(before + 1); } }
    }
    console.log(`  ${late} late rockets, first hit at ${(ms / 1000).toFixed(0)} s, planned finishes ${planned.map(p => (p / 1000).toFixed(0))}`); expect(struck).toBe(1);
  });
  it('in a room only as many as the room keeps, so that nothing has to be undone later', () => {
    const list = [0, 1, 2, 3, 4].map(i => ({ bot: 0, t: 9000 + i * 2500, hits: 0 })), a = against(), b = against(), pace = (s: SessionPlus) => Math.hypot(s.bots[0].state.vx, s.bots[0].state.vz); for (const s of [a, b]) { s.setKnocks(list); ride(s, 0, 24_000); }
    a.receive('ann', deed(ActionKind.Shove, 24_000, 'bot0', 1, 0.55)); let most = 0; for (let ms = 24_000; ms < 31_000; ms += 50) { if (ms === 27_000) a.setKnocks([...list, { bot: 1, t: 26_900, hits: 1 }]); a.update(ms, still, []); b.update(ms, still, []); most = Math.max(most, Math.abs(pace(a) - pace(b))); } expect(most).toBeLessThan(0.5);
    // a shove right after another does not use up a place either, a rocket always counts while there is room
    a.receive('ann', deed(ActionKind.Rocket, 31_000, 'bot0', 400)); const e = ride(a, 31_000, 32_500); expect(has(e, 'struck')).toMatchObject([{ id: 'bot0', how: 'rocket' }]); expect(a.bots[0].hp).toBe(2);
  });
});

describe('who wins', () => {
  it('alone the aliens wait for somebody who fell behind, online they never do', () => {
    const at = (solo: boolean) => { const s = against({ solo }); ride(s, 0, 60_000, act({ brake: true })); return Math.max(...s.bots.map(b => b.state.s)); }, a = at(true), b = at(false); expect(a).toBeLessThan(b * 0.9); expect(a).toBeGreaterThan(b * 0.78);
  });
  const fight = (o: object, step: (s: SessionPlus, ms: number) => void, people: OtherRider[] = [], until = 420_000) => { const s = against(o); let ms = 0, won: GameEvent | undefined; while (!won && ms < until) { ms += 50; step(s, ms); won = s.update(ms, still, people).map(e => ({ ...e })).find(e => e.type === 'won'); } return { won, ms, s }; };
  it('nobody waits behind an alien that is off the road, though its body still lies ahead', () => {
    const s = against({ bots: 2 }); ride(s, 0, 9000, act({ brake: true })); expect(s.place([]).place).toBe(3); s.setKnocks([0, 1, 2].map(i => ({ bot: 0, t: 3000 + 2900 * i, hits: 1 }))); ride(s, 9000, 9100, act({ brake: true })); expect(s.bots[0].hp).toBe(0); expect(s.place([]).place).toBe(2);
  });
  it('humans, once every alien is off the road', () => { const { won, ms, s } = fight({ bots: 2 }, () => {}, [], 1); expect(won).toBeUndefined(); s.setKnocks([0, 1].flatMap(bot => [0, 1, 2].map(i => ({ bot, t: 5000 + 3000 * i, hits: 1 })))); const e = ride(s, ms, 13_000); expect(has(e, 'won')).toMatchObject([{ team: 'humans', why: 'wiped' }]); expect(s.arena.won).toBe('humans'); expect(has(ride(s, 13_000, 16_000), 'won')).toEqual([]); });
  it('aliens, if the first of them reaches the beach; humans, if one of them was quicker, even if the news comes late', () => {
    const lost = fight({ bots: 2 }, () => {}); expect(lost.won).toMatchObject({ team: 'aliens', why: 'beach' }); const first = Math.min(...lost.s.bots.map(b => b.finishMs ?? Infinity)); expect(lost.ms - first).toBeGreaterThan(450); expect(lost.ms - first).toBeLessThan(700);
    for (const [early, team] of [[80, 'humans'], [-80, 'aliens']] as const) {
      const p = person('p', made), at = first - early, r = fight({ bots: 2, order: ['me', 'p'], whoOf: () => 0 }, (_, ms) => { const t = ms - 250; p.put(Math.min(made.finish + 40, made.finish + (t - at) / 1000 * 20), 1, 20); p.state.t = t; }, [p]); expect([early, r.won]).toMatchObject([early, { team, why: 'beach' }]);
    }
  });
  it('a player who rides as an alien wins with the aliens and is left alone by them', () => {
    const p = person('p', made), r = fight({ bots: 1, who: 6, gear: 3, order: ['me', 'p', 'q'], whoOf: (id: string) => (id === 'q' ? 0 : 6) }, (_, ms) => { p.put(Math.min(made.finish + 40, ms / 1000 * 60), 1, 60); p.state.t = ms; }, [p]); expect(r.won).toMatchObject({ team: 'aliens', why: 'beach' });
  });
  it('nobody, where aliens are among themselves', () => { for (const o of [{ solo: true, order: ['me'] }, { order: ['me', 'p'], whoOf: () => 7 }]) { const r = fight({ bots: 2, who: 6, gear: 3, ...o }, () => {}); expect(r.won).toBeUndefined(); expect(r.s.bots.every(b => b.finishMs !== null)).toBe(true); } });
  it('not the humans while a friend only slides over the line on his back', () => {
    const first = Math.min(...fight({ bots: 2 }, () => {}).s.bots.map(b => b.finishMs ?? Infinity)), p = person('p', made), at = first - 9000;
    for (const back of [6000, 12_000]) {                                                          // he gets up and rolls over it, before the aliens or after them
      let s!: SessionPlus; const r = fight({ bots: 2, order: ['me', 'p'], whoOf: () => 0 }, (q, ms) => {
        s = q; const t = ms - at; p.put(t < 0 ? made.finish + t / 1000 * 18 : t < 2500 ? made.finish + Math.min(18, t / 1000 * 18) : Math.min(made.finish + 40, made.finish + (t - back) / 1000 * 8), 1, 18, t > -500 && t < 2500 ? RiderFlags.Crashed : 0); p.state.t = ms;
        if (t > back + 200) { p.state.flags = RiderFlags.Finished; s.finishes('p', at + back); }
      }, [p]); expect([back, r.won]).toMatchObject([back, { team: back === 6000 ? 'humans' : 'aliens', why: 'beach' }]); expect(r.ms - Math.min(first, at + back)).toBeGreaterThan(450); expect(r.ms - Math.min(first, at + back)).toBeLessThan(800);
    }
  });
  it('the same team where a friend cannot be seen at that moment', () => {
    const first = Math.min(...fight({ bots: 2 }, () => {}).s.bots.map(b => b.finishMs ?? Infinity)), at = first - 8000, o = { bots: 2, order: ['me', 'p'], whoOf: () => 0 };
    const run = (from: number, seen: (ms: number) => boolean, word: (ms: number) => boolean) => {
      const p = person('p', made), s = against(o); let ms = 0, won: GameEvent | undefined; const look = () => { p.put(Math.min(made.finish + 40, made.finish + (ms - at) / 1000 * 20), 1, 20, ms > at ? RiderFlags.Finished : 0); p.state.t = ms; if (word(ms)) s.finishes('p', at); won ??= s.update(ms, still, seen(ms) ? [p] : []).map(e => ({ ...e })).find(e => e.type === 'won'); };
      for (; ms < from; ms += 50) look(); if (from < Infinity) ms = first + 5000; const back = ms; for (; ms < back + 9000 && !won; ms += 50) look(); return { won, late: ms - Math.max(back, first) };
    };
    const away = first - 40_000, back = first + 5000;
    expect(run(away, ms => ms < away || ms > back + 100, ms => ms > back + 100)).toMatchObject({ won: { team: 'humans' } });                                                              // a locked tablet: the line needs a moment
    expect(run(away, ms => ms < away, ms => ms > at)).toMatchObject({ won: { team: 'humans' } });                                                                                       // he finished and left while nobody looked here
    const gone = run(away, ms => ms < away, () => false); expect(gone).toMatchObject({ won: { team: 'aliens' } }); expect(gone.late).toBeLessThan(3300);                                 // he left and never arrived
    const quiet = (until: number) => { const p = person('p', made), s = against(o); let ms = 0, won: GameEvent | undefined; for (; ms < first + 9000 && !won; ms += 50) { const seen = ms < at - 100 || ms > until; p.put(Math.min(made.finish + 40, made.finish + (ms - at) / 1000 * 20), 1, 20, ms > at ? RiderFlags.Finished : 0); p.state.t = ms; if (seen && ms > at) s.finishes('p', at); won = s.update(ms, still, seen ? [p] : []).map(e => ({ ...e })).find(e => e.type === 'won'); } return { won, late: ms - first }; };
    expect(quiet(first + 1000)).toMatchObject({ won: { team: 'humans' } }); const never = quiet(Infinity); expect(never).toMatchObject({ won: { team: 'aliens' } }); expect(never.late).toBeLessThan(3300);       // his line was silent around the finish
    // somebody far behind who goes silent holds nothing up
    const p = person('p', made), s = against(o); let ms = 0, won: GameEvent | undefined; for (; ms < first + 9000 && !won; ms += 50) { p.put(made.finish * 0.4, 1, 0); p.state.t = ms; won = s.update(ms, still, ms < first - 3000 ? [p] : []).map(e => ({ ...e })).find(e => e.type === 'won'); } expect(won).toMatchObject({ team: 'aliens' }); expect(ms - first).toBeLessThan(700);
  });
  it('the same team while a friend cannot be heard for some seconds: his picture glides on, but it is known that this is a guess', () => {
    const first = Math.min(...fight({ bots: 2 }, () => {}).s.bots.map(b => b.finishMs ?? Infinity)), o = { bots: 2, order: ['me', 'p'], whoOf: () => 0 };
    // he crosses `lead` ms before the aliens; nothing arrives from `silent` to `back`, or this client sleeps in that time; all relative to the first alien
    const run = (lead: number, silent: number, back: number, sleeps = false) => {
      const at = first - lead, p = person('p', made), glide = createPlayback(), s = against(o); let won: GameEvent | undefined, ms = 0;
      for (; ms < first + 9000 && !won; ms += 50) {
        const off = ms > first + silent && ms < first + back; if (off && sleeps) continue; if (!off) { p.put(Math.min(made.finish + 40, made.finish + (ms - at) / 1000 * 20), 1, 20, ms > at ? RiderFlags.Finished : 0); glide.push([{ ...p.state, t: ms }], ms + 60); if (ms > at) s.finishes('p', at); }
        const state = glide.sample(ms + 60, newNetState(), 60); won = s.update(ms, still, state ? [{ ...p, state, news: glide.last }] : []).map(e => ({ ...e })).find(e => e.type === 'won');
      } return { team: won?.type === 'won' ? won.team : null, late: ms - first };
    };
    for (const [lead, silent, back] of [[1000, 0, 0], [1000, -1500, 1500], [1000, -2500, 1500], [500, -1500, 1000], [100, -400, 700], [3000, -8000, 1000]]) expect([lead, silent, back, run(lead, silent, back).team]).toEqual([lead, silent, back, 'humans']);
    for (const [from, to] of [[-3000, 1500], [-6000, 1500], [-1500, 3000]]) expect([from, to, run(1000, from, to, true).team]).toEqual([from, to, 'humans']);
    // somebody who is heard and still on the road, or lies there, holds nothing up; whoever is never heard again does so for three seconds at most
    const behind = run(-2000, 0, 0); expect(behind.team).toBe('aliens'); expect(behind.late).toBeLessThan(700); const lost = run(1000, -1500, 99_000); expect(lost.team).toBe('aliens'); expect(lost.late).toBeGreaterThan(2900); expect(lost.late).toBeLessThan(3300);
  });
  it('the same team for somebody who looked away while a friend finished: the friend says when that was, and is waited for a moment', () => {
    const first = Math.min(...fight({ bots: 2 }, () => {}).s.bots.map(b => b.finishMs ?? Infinity)), at = first - 8000;
    for (const [word, team] of [[0, 'humans'], [2000, 'humans'], [Infinity, 'aliens']] as const) {
      const p = person('p', made), s = against({ bots: 2, order: ['me', 'p'], whoOf: () => 0 }), back = first + 15_000; let won: GameEvent | undefined, ms = 0;
      const look = () => { p.put(Math.min(made.finish + 40, made.finish + (ms - at) / 1000 * 20), 1, 20, ms > at ? RiderFlags.Finished : 0); p.state.t = ms; if (ms > at && ms > back + word) s.finishes('p', at); won ??= s.update(ms, still, [p]).map(e => ({ ...e })).find(e => e.type === 'won'); };
      for (; ms < first - 50_000; ms += 50) look(); for (ms = back; ms < back + 6000 && !won; ms += 50) look();                    // a minute without a picture
      expect([word, won]).toMatchObject([word, { team, why: 'beach' }]); expect(ms - back).toBeLessThan(word === 0 ? 200 : word === Infinity ? 3300 : 2200); if (word === Infinity) expect(ms - back).toBeGreaterThan(2900);
    }
  });
});
