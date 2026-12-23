/** Hits on rivals, crates, skills and elbows. */
import { describe, expect, it, vi } from 'vitest';
import { ActionKind, RiderFlags, type Knock } from '../../src/net/types.ts';
import type { Controls, GameEvent } from '../../src/game/types.ts';
import { random } from '../../src/game/math.ts';
import { createShip, placeCrates } from '../../src/game/pattern.ts';
import { characterOf, SKILL_IDS, SKILLS } from '../../src/game/roster.ts';
import { fateOf } from '../../src/game/struck.ts';
import { createTrack } from '../../src/game/track.ts';
import { createFighter, DECENT, EXPERT } from './drivers.ts';
import { charge, deed, FRAME, has, open, person, plain, plainGround, ready, ride } from './fights.ts';
import { act, plainData, still } from './plain.ts';
import { syntheticGround } from './synthetic.ts';
import { made, madeGround, worlds } from './world.ts';

vi.setConfig({ testTimeout: 90_000 });                         // whole races, on a machine that may be busy

describe('what a hit does to a rival', () => {
  const END = 230_000, run = (k: Knock[], lives = 3) => fateOf(k, 0, END, lives);
  it('stops it within half a second, lets it go again smoothly and costs 2.6 s, a stumble 0.8 s', () => {
    const f = run([{ bot: 0, t: 50_000, hits: 1 }]); expect(f.own(49_000)).toBe(49_000); expect(f.pace(50_501)).toBe(0); expect(f.pace(51_500)).toBe(0); expect(f.pace(54_000)).toBe(1);
    expect(60_000 - f.own(60_000)).toBeCloseTo(2600, 3); expect(f.when(END) - END).toBeCloseTo(2600, 1); expect(60_000 - run([{ bot: 0, t: 50_000, hits: 0 }]).own(60_000)).toBeCloseTo(780, 3);
    let last = f.own(49_990), pace = 1; for (let t = 50_000; t < 56_000; t += 10) { const o = f.own(t), p = f.pace(t); expect(o).toBeGreaterThanOrEqual(last); expect(Math.abs(p - pace)).toBeLessThan(0.05); expect(Math.abs((o - last) / 10 - (p + pace) / 2)).toBeLessThan(0.01); last = o; pace = p; }
  });
  it('does not depend on the order in which hits became known', () => {
    const rnd = random(4), k: Knock[] = Array.from({ length: 9 }, () => ({ bot: 0, t: Math.round(20_000 + rnd() * 60_000), hits: rnd() < 0.5 ? 1 : 0 })), a = run(k, 0), b = run([...k].reverse(), 0), c = run([k[4], ...k, k[2]], 0);
    for (let t = 0; t < 120_000; t += 777) { expect(b.own(t)).toBe(a.own(t)); expect(c.own(t)).toBe(a.own(t)); }
  });
  it('spares it for 1.5 s after a hit, and takes it off the road with the last hit point', () => {
    const f = run([{ bot: 0, t: 10_000, hits: 1 }, { bot: 0, t: 11_400, hits: 1 }, { bot: 1, t: 12_000, hits: 3 }, { bot: 0, t: 11_600, hits: 1 }, { bot: 0, t: 30_000, hits: 1 }]);
    expect(f.hits.map(h => [h.t, h.hp])).toEqual([[10_000, 2], [11_600, 1], [30_000, 0]]); expect(f.goneAt).toBe(30_000); expect(f.when(END)).toBe(Infinity); expect(f.own(90_000)).toBeCloseTo(f.own(30_500), 6);
    // a rocket right after an elbow still counts
    expect(run([{ bot: 0, t: 10_000, hits: 0 }, { bot: 0, t: 10_300, hits: 1 }]).hp(10_300)).toBe(2);
  });
});

describe('crates and the mothership', () => {
  it.each(worlds)('lie every 260 to 340 m in the right lane of the %s, the same for everybody', (_, track) => {
    for (let seed = 1; seed < 30; seed++) {
      const c = placeCrates(track, seed, ['rocket', 'drone', 'energy']); expect(c).toEqual(placeCrates(track, seed, ['rocket', 'drone', 'energy'])); expect(c[0].kind).toBe('rocket'); expect(c[0].s - track.start).toBeLessThan(220);
      const at = [...new Map(c.map(q => [q.place, q.s])).values()]; for (let i = 1; i < at.length; i++) { expect(at[i] - at[i - 1]).toBeGreaterThanOrEqual(260); expect(at[i] - at[i - 1]).toBeLessThanOrEqual(340); }
      for (const q of c) { expect(q.d).toBeGreaterThan(0.6); expect(q.d).toBeLessThan(track.halfWidth(q.s, 1) - 0.7); } expect(at.length).toBeGreaterThan(10);
    }
  });
  it('gives a crate once, three rockets each and six at most', () => {
    const s = open({ mode: 1, bots: 0, skills: false }), c = placeCrates(plain, 11, ['rocket', 'drone']), got: GameEvent[] = [];
    // steers for the rocket crate of every place
    got.push(...ride(s, 0, 90_000, () => { const q = c.find(x => x.s > s.rider.s + 1 && x.kind === 'rocket'); return act({ steer: q ? Math.max(-0.3, Math.min(0.3, (q.d - s.rider.d) * 0.3 - Math.sin(-s.rider.yaw) * 3)) : 0, tuck: s.rider.speed < 5 }); }));
    const p = has(got, 'pickup'); expect(p.length).toBeGreaterThan(1); expect(p[0].kind).toBe('rocket'); expect(s.arena.ammo).toBeLessThanOrEqual(6); expect(s.arena.ammo).toBe(Math.min(6, 3 * p.filter(q => q.kind === 'rocket').length));
    expect(new Set(p.map(q => q.z)).size).toBe(p.length);
  });
  it('nothing is left at a place where one was taken, also for whoever is put back behind it', () => {
    const seed = 3, s = open({ mode: 1, bots: 0, skills: true, seed }), c = placeCrates(plain, seed, ['rocket', 'drone', 'energy']); let got: GameEvent[] = [], ms = 0;
    while (!has(got, 'pickup').length && ms < 60_000) { got = ride(s, ms, ms + 100, () => { const q = c.find(x => x.s > s.rider.s + 1 && x.kind === 'rocket'); return act({ steer: q ? Math.max(-0.3, Math.min(0.3, (q.d - s.rider.d) * 0.3 - Math.sin(-s.rider.yaw) * 3)) : 0, tuck: s.rider.speed < 5 }); }); ms += 100; }
    const at = s.rider.s; expect(c.filter(q => Math.abs(q.s - at) < 6).length).toBeGreaterThan(1); s.respawn(); ride(s, ms, ms + 200); expect(s.rider.s).toBeLessThan(at - 5); expect(s.arena.crates.filter(q => q.s < at + 100)).toEqual([]);
  });
  it('warns of every spot for 1.1 s, and only over its two stretches', () => {
    const ship = createShip(made, 5), first = new Map<string, number>(); let burnt = 0;
    for (let t = 20_000; t < 40_000; t += 20) ship.spots(t, 0, made.length, (o, j) => {
      expect(ship.over.some(z => o.s > z.s0 - 6 && o.s < z.s1 + 6)).toBe(true); const key = `${j}:${o.s.toFixed(3)}`;
      if (!first.has(key)) { first.set(key, t); if (t > 20_000) expect(o.fire).toBe(0); } if (o.fire > 0 && first.get(key)! > 20_000) { burnt++; expect(t - first.get(key)!).toBeGreaterThanOrEqual(1080); }
    });
    expect(ship.over.length).toBe(2); expect(burnt).toBeGreaterThan(500);
  });
});

describe('skills', () => {
  const press = (o: Partial<Controls> = {}) => act({ skill: true, ...o });
  it('end when he is put back on the road, for himself and for everybody who sees him', () => {
    const s = ready(4); ride(s, 9000, 9100, press()); ride(s, 9100, 10_000); expect(s.arena.skill?.id).toBe('bullet'); expect(s.rider.flags & RiderFlags.Skill).toBeTruthy(); s.respawn(); ride(s, 10_000, 10_050); expect(s.arena.skill).toBeNull(); expect(s.rider.flags & RiderFlags.Skill).toBe(0);
    s.charge(1000); ride(s, 10_050, 10_100); ride(s, 10_100, 10_200, press()); expect(s.arena.skill?.id).toBe('bullet');
  });
  it('and rockets pressed while waiting for the start are forgotten', () => {
    const s = open({ mode: 1, bots: 0, skills: true }); ride(s, -3000, -2000); const e = [...ride(s, -2000, -1900, act({ fire: true, skill: true, shove: true })), ...ride(s, -1900, 500)]; expect(e.filter(x => x.type === 'fire' || x.type === 'denied' || x.type === 'shove')).toEqual([]); expect(s.arena.ammo).toBe(3);
    // held over the start it does not fire by itself either
    const h = open({ mode: 1, bots: 0 }), f = ride(h, -3000, 400, act({ fire: true })); expect(has(f, 'fire')).toEqual([]);
  });
  it('need a full charge, say so when there is none, and empty it', () => {
    const s = open({ who: 0 }); ride(s, 0, 5000); expect(has(ride(s, 5000, 5100, press()), 'denied').map(e => e.why)).toEqual(['energy']); expect(s.takeActions()).toEqual([]);
    charge(s); expect(has(ride(s, 5100, 5200), 'skill')).toEqual([]); const e = ride(s, 5200, 5300, press()); expect(has(e, 'skill')[0]).toMatchObject({ id: 'me', skill: 'wind' }); expect(s.arena.energy).toBe(0); expect(s.rider.flags & RiderFlags.Skill).toBeTruthy();
    const a = s.takeActions(); expect(a.length).toBe(1); expect(a[0]).toMatchObject({ kind: ActionKind.Skill, a: SKILL_IDS.indexOf('wind'), b: 3000, target: '' }); expect(Number.isInteger(a[0].t)).toBe(true);
    expect(s.arena.skill!.left).toBeGreaterThan(0.95); ride(s, 5300, 8400); expect(s.arena.skill).toBeNull(); expect(s.rider.flags & RiderFlags.Skill).toBeFalsy();
    const off = open({ skills: false }); ride(off, 0, 3000, press()); expect(off.takeActions()).toEqual([]);
  });
  /** Metres won within `seconds` over the same rider who does not use it. */
  const gain = (who: number, seconds: number, c: Partial<Controls> = {}) => { const go = (use: boolean) => { const s = ready(who, {}, [], plain, plainGround, act(c)); ride(s, 9000, 9100, use ? press(c) : act(c)); ride(s, 9100, 9000 + seconds * 1000, act(c)); return { s: s.rider.s, v: s.rider.speed, top: s.topSpeed }; }; const a = go(true), b = go(false); return { metres: a.s - b.s, faster: a.v - b.v, top: a.top }; };
  it('wind, bullet, dash, leap and blink are all worth 10 to 45 m', () => {
    const w = gain(0, 6), b = gain(4, 7, { tuck: true }), d = gain(3, 4), l = gain(5, 5), k = gain(6, 4), show = (x: { metres: number; faster: number }) => `${x.metres.toFixed(0)} m, ${x.faster.toFixed(1)} m/s`;
    console.log(`  won: second wind ${show(w)}; bullet ${show(b)} (top ${b.top.toFixed(1)}); dash ${show(d)}; jump jet ${show(l)}; blink ${show(k)}`);
    for (const x of [w, b, d, l, k]) { expect(x.metres).toBeGreaterThan(8); expect(x.metres).toBeLessThan(45); } expect(k.metres).toBeGreaterThan(17); expect(k.metres).toBeLessThan(23); expect(b.top).toBeLessThan(31.5);
  });
  it('rails hold a bend at a speed that carries everybody else off the road', () => {
    const bend = createTrack(plainData({ grade: 0.07, kappa: s => (s > 190 && s < 260 ? 1 / 18 : 0) })), ground = syntheticGround(bend);
    const go = (use: boolean) => { const s = open({ who: 1, assist: 0 }, bend, ground); let far = 0, off = false; charge(s); ride(s, 0, 40_000, () => act({ tuck: s.rider.s < 150, skill: use && s.rider.s > 183, steer: s.rider.s > 187 && s.rider.s < 260 ? Math.max(-1, Math.min(1, (s.rider.d > 1.7 ? 0.4 : 0.8) + (1.2 - s.rider.d) * 0.5 + 3 * Math.sin(s.rider.yaw - Math.atan2(bend.at(s.rider.s).tx, bend.at(s.rider.s).tz)))) : 0 }), [], () => { if (s.rider.s > 187 && s.rider.s < 256) { far = Math.max(far, Math.abs(s.rider.d)); off ||= s.rider.surface !== 'asphalt' || s.rider.crash !== null; } }); return { off, far }; };
    expect(go(false).off).toBe(true); expect(go(true).off).toBe(false);
  });
  it('the jump jet flies 35 to 45 m over cars and riders and lands softly on the road', () => {
    for (const v of [6, 14, 22]) {
      const p = person('p'), s = open({ who: 5, gear: 2 }); let ms = 0; while (s.rider.speed < v && ms < 40_000) { ride(s, ms, ms + 100, act({ tuck: true })); ms += 100; } charge(s);
      const from = s.rider.s; p.put(from + 16, s.rider.d, 0); let up = 0, landed = 0, hard = 0; const was = s.rider.speed;
      const e = ride(s, ms, ms + 3500, press(), [p], () => { up = Math.max(up, s.rider.y - plain.surfaceY(s.rider.s, s.rider.d)); if (!landed && up > 1 && s.rider.grounded) { landed = s.rider.s; hard = s.rider.bump; } });
      expect(landed - from).toBeGreaterThan(34); expect(landed - from).toBeLessThan(47); expect(up).toBeGreaterThan(3.5); expect(has(e, 'crash')).toEqual([]); expect(Math.abs(hard)).toBeLessThan(0.6); expect(s.rider.speed).toBeGreaterThan(was - 2);
    }
  });
  it('a stomp throws rivals within ten metres off balance and others not, and a gravity well holds those ahead', () => {
    const s = ready(2, { mode: 1, bots: 5 }, [], made, madeGround), near = s.bots.filter(b => Math.hypot(b.state.x - s.rider.x, b.state.z - s.rider.z) < 9.5).length; const e = ride(s, 9000, 9050, press()); expect(has(e, 'struck').length).toBeGreaterThanOrEqual(near); for (const b of s.bots) expect(b.hp).toBe(3 - Number(has(e, 'struck').some(q => q.id === b.id)));
    const w = open({ who: 0 }), foe = person('foe'); const hit = (skill: 'quake' | 'well', ds: number) => { const q = open(); ride(q, 0, 9000); foe.put(q.rider.s + ds, q.rider.d + 1.5, q.rider.speed); q.receive('foe', deed(ActionKind.Skill, 9000, '', SKILL_IDS.indexOf(skill), SKILLS[skill].seconds * 1000)); const v = q.rider.speed, ev = ride(q, 9000, 9900, still, [foe], ms => foe.put(q.rider.s + ds, q.rider.d + 1.5, q.rider.speed)); return { hurt: has(ev, 'hurt').map(h => h.how), lost: v - q.rider.speed }; };
    ride(w, 0, 100); expect(hit('quake', 6).hurt).toEqual(['quake']); expect(hit('quake', 14).hurt).toEqual([]); expect(hit('well', -30).hurt).toEqual(['well']); expect(hit('well', -30).lost).toBeGreaterThan(1.2); expect(hit('well', 30).hurt).toEqual([]);
  });
  it('dash and blink never end in a wall, a car or beside the road', () => {
    for (const [name, track, ground] of worlds) for (const who of [3, 6]) {
      const s = open({ who, gear: characterOf(who).gears[0], traffic: 2, seed: 3 }, track, ground), drive = createFighter(track, EXPERT, 2, { skill: false }), rnd = random(who); let uses = 0, bad = 0, since = 1e9, next = 9000;
      for (let i = 1; i < 60 * 90; i++) {
        const ms = i * FRAME, c = drive(s, ms); c.skill = false;
        if (ms > next && !s.rider.crash && s.rider.surface === 'asphalt') { charge(s); c.skill = true; c.steer = rnd() < 0.4 ? 0 : rnd() < 0.5 ? -1 : 1; next = ms + 2200; since = 0; uses++; } else since += FRAME;
        for (const e of s.update(ms, c, [])) if (since < 600 && (e.type === 'crash' || e.type === 'rail')) bad++;
        if (since < 420 && Math.abs(s.rider.d) > track.halfWidth(s.rider.s, s.rider.d)) bad++;
      }
      expect([name, who, bad]).toEqual([name, who, 0]); expect(uses).toBeGreaterThan(30);
    }
  });
});

describe('energy', () => {
  it('good riding fills it about every 35 to 50 s', () => {
    const count = (seed: number) => { const s = open({ seed, bots: 3, traffic: 1, solo: true, who: 0 }, made, madeGround), d = createFighter(made, DECENT, seed), all: GameEvent[] = []; let ms = 0; while (s.finished === null && ms < 300_000) { ms += FRAME; all.push(...s.update(ms, d(s, ms), []).filter(e => e.type === 'skill' && e.id === 'me')); } return ms / 1000 / Math.max(1, all.length); };
    const every = [1, 2].map(count); console.log(`  one skill every ${every.map(x => x.toFixed(0)).join(' and ')} s`); for (const x of every) { expect(x).toBeGreaterThan(28); expect(x).toBeLessThan(56); }
  });
});

describe('elbows', () => {
  it('push whoever rides beside, the third one from the hip', () => {
    const p = person('p'), s = open(); ride(s, 0, 8000); s.takeActions(); let ms = 8000; const shove = () => { const e = ride(s, ms, ms + 1000, t => act({ shove: t < ms + 100 }), [p], () => p.put(s.rider.s + 0.2, s.rider.d - 0.95, s.rider.speed)); ms += 1000; return has(e, 'shove').concat(); };
    expect(shove()).toMatchObject([{ id: 'me', target: 'p', side: -1, hit: true }]); shove(); shove(); const a = s.takeActions(); expect(a.map(x => x.kind)).toEqual([1, 1, 1]); expect(a.map(x => x.a)).toEqual([-1, -1, -1]); expect(a[2].b).toBeGreaterThan(a[0].b + 0.3);
    p.put(s.rider.s + 30, 0, 10); const miss = has(ride(s, ms, ms + 100, act({ shove: true }), [p]), 'shove'); expect(miss).toMatchObject([{ target: '', hit: false }]);
  });
  it('unsettle the one who is hit, less the better his balance', () => {
    const go = (who: number, b: number) => { const p = person('p'), s = open({ who, gear: 0, assist: 0 }); ride(s, 0, 8000, still, [p], () => p.put(s.rider.s, s.rider.d - 0.95, s.rider.speed)); const v = s.rider.speed, y = s.rider.yaw; s.receive('p', deed(ActionKind.Shove, 8000, 'me', 1, b)); const e = ride(s, 8000, 8050, still, [p]); expect(has(e, 'hurt').map(h => h.how)).toEqual(['shove']); return { wobble: s.rider.wobble, turn: y - s.rider.yaw, lost: v - s.rider.speed }; };
    const dax = go(0, 0.55), hip = go(0, 1), otto = go(2, 0.55); expect(dax.turn).toBeGreaterThan(0.05); expect(hip.turn).toBeGreaterThan(dax.turn); expect(hip.wobble).toBeGreaterThan(dax.wobble); expect(otto.wobble).toBeLessThan(dax.wobble * 0.85); expect(otto.turn).toBeLessThan(dax.turn);
  });
});
