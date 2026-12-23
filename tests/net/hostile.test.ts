import { describe, expect, it } from 'vitest';
import { PROTOCOL } from '../../src/net/protocol.ts';
import type { Link } from '../../src/net/types.ts';
import { blank, createParty, createWorld, frames, prng, weave, type Person } from './sim.ts';

const LIMIT = 20000;
/** Two honest people, and a client that says whatever it likes. */
async function setup(seed: number, before = false) {
  const world = createWorld(seed), party = createParty(world, { latency: 20, jitter: 10 });
  const people = ['Ann', 'Bo'].map((n) => party.person(n)), env = world.machine(5000);
  const enter = async () => { let link!: Link; void party.hub.transport(env).open('test').then((l) => { link = l; }); await world.run(200); return link; };
  let evil: Link | undefined;
  if (before) evil = await enter();
  await party.join(world, people);
  await world.run(1000);
  evil ??= await enter();
  const say = (p: Record<string, unknown>) => evil!.set({ v: PROTOCOL, t: env.now(), j: 3, n: 'Eve', l: [], s: 'lobby', ...p });
  return { world, people, evil, say, env };
}
const rides = (world: Parameters<typeof frames>[0], people: Person[]) => { for (const p of people) frames(world, p.env, (now) => { if (p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); }); };
const well = (people: Person[]) => {
  for (const p of people) {
    expect(p.mp.status).toBe('online');
    expect(p.mp.players.size).toBeLessThanOrEqual(3);
    for (const v of p.mp.players.values()) {
      expect([...v.name].length).toBeLessThanOrEqual(16);
      expect(v.name).not.toMatch(/[<>"\u202a-\u202e\u2066-\u2069]/);
      expect(v.finishMs === null || (Number.isInteger(v.finishMs) && v.finishMs > 0)).toBe(true);
      expect(Number.isFinite(v.ping) && Number.isFinite(v.lastSeen)).toBe(true);
    }
    expect(Number.isFinite(p.mp.race.startAt)).toBe(true);
  }
};

describe('a hostile client', () => {
  it('cannot upset others with junk at full speed', { timeout: LIMIT }, async () => {
    const { world, people, evil } = await setup(1);
    people[0].mp.startRace(); rides(world, people);
    const random = prng(9), odd = [null, -1, 1e999, 'x'.repeat(900), [], [[]], {}, [1, 2], ['a', 'b'], NaN, { p: 'racing' }, Array(16).fill(1e999), Array(32).fill('9'), true];
    const out = blank();
    frames(world, people[0].env, (now) => { const s = people[0].mp.sample(evil.selfId, now, out); if (s) expect(Object.values(s).every(Number.isFinite)).toBe(true); });
    for (let i = 0; i < 300; i++) {
      const p: Record<string, unknown> = { v: PROTOCOL, t: random() < 0.8 ? world.time : odd[Math.floor(random() * odd.length)] };
      for (const k of 'jnlshrfmepak') if (random() < 0.7) p[k] = odd[Math.floor(random() * odd.length)];
      evil.set(p);
      await world.run(34);
    }
    well(people);
    expect(people[0].mp.race.phase).toBe('racing');
    expect(people[1].mp.race.id).toBe(people[0].mp.race.id);
  });

  it('is shown under a harmless name', { timeout: LIMIT }, async () => {
    const { world, people, say } = await setup(2);
    say({ n: '\u202e<img src=x onerror=alert(1)>\u0000'.repeat(50) });
    await world.run(500);
    well(people);
    expect([...people[0].mp.players.values()].map((v) => v.name)).toContain('img src=x onerro');
  });

  it('as host cannot hold others in a countdown or hand them an absurd clock', { timeout: LIMIT }, async () => {
    const { world, people, say, env } = await setup(3);
    const claim = (r: unknown) => say({ h: 1e9, j: -5, r });
    for (const [a, low, high] of [[1e12, 0, 20500], [-1e12, -3600500, -3599500], [env.now() + 3000, 0, 4000]]) {
      claim({ p: 'countdown', i: 'evil', s: 1e99, a, b: 1e9, c: -4, e: Array(5000).fill('x') });
      await world.run(1000);
      for (const p of people) {
        const ahead = p.mp.race.startAt - p.env.now();
        expect(ahead).toBeGreaterThan(low); expect(ahead).toBeLessThan(high);
        expect(p.mp.race).toMatchObject({ seed: 0xffffffff, settings: { bots: 15, traffic: 0 }, entrants: ['x'] });
      }
    }
    for (const r of [{ p: 'racing', i: '__proto__', a: 5 }, { p: 'nonsense' }, { p: 'racing', i: 'ok', a: 'soon' }, 7, null]) { claim(r); await world.run(200); well(people); }
  });

  it('as host cannot throw others from race to race without end', { timeout: LIMIT }, async () => {
    const { world, people, say } = await setup(10), before = people[0].heard('race').length;
    for (let i = 0; i < 300; i++) { say({ h: 1e6, r: { p: 'countdown', i: `r${i}`, s: i, a: world.time + 9000, b: 0, c: 0, e: [] } }); await world.run(34); }
    expect(people[0].heard('race').length - before).toBeLessThan(15);            // in ten seconds
    well(people);
  });

  it('that claimed the highest term leaves no room without a host', { timeout: LIMIT }, async () => {
    const { world, people, evil, say } = await setup(4);
    say({ h: 1e300, j: 1 });
    await world.run(500);
    expect(people.some((p) => p.mp.isHost)).toBe(false);
    await evil.close();
    await world.run(1500);
    expect(people.map((p) => p.mp.isHost)).toEqual([true, false]);
    await people[0].mp.leave();
    await world.run(1500);
    expect(people[1].mp.isHost).toBe(true);
  });

  it('can neither claim impossible finish times nor flood the screen', { timeout: LIMIT }, async () => {
    const { world, people, say } = await setup(5);
    people[0].mp.startRace(); rides(world, people);
    await world.run(10000);
    const race = people[0].mp.race.id;
    for (const f of [[race, 3600000], [race, -5], [race, 0], ['other', 4000], race, [race]]) { say({ f }); await world.run(100); }
    expect(people[0].heard('finish')).toEqual([]);
    for (let i = 1; i <= 150; i++) { say({ m: [i * 1000, 1, 2, 3, 4], s: i % 2 ? 'ready' : 'riding' }); await world.run(34); }
    expect(people[0].heard('emote').length).toBeLessThan(5 + 5.2 * 3.4 + 2);
    say({ f: [race, 12000] }); await world.run(200);
    say({ f: [race, 9000] }); await world.run(200);
    expect(people[0].heard('finish').map((v) => v.finishMs)).toEqual([12000]);               // the first word counts
    well(people);
  });

  it('sitting in the room before everybody else and saying nothing does not stop them', { timeout: LIMIT }, async () => {
    const { world, people, evil } = await setup(6, true);
    await world.run(3000);
    expect(people.map((p) => p.mp.isHost)).toEqual([true, false]);
    evil.set({ v: 99, t: 1, n: 'From the future', h: 7, r: { p: 'racing', i: 'zz', a: 0 } });
    await world.run(1000);
    expect(people[1].heard('notice')).toEqual(['Someone here runs another version of the game. Reload the page to ride together.']);
    expect(people[1].mp.players.size).toBe(2);
    people[0].mp.startRace();
    await world.run(6000);
    expect(people[1].mp.race.phase).toBe('racing');
  });

  it('with a wild clock only confuses itself', { timeout: LIMIT }, async () => {
    const { world, people, say } = await setup(7);
    people[0].mp.startRace(); rides(world, people);
    await world.run(8000);
    const apart = () => Math.abs((people[1].env.now() - people[1].mp.race.startAt) - (people[0].env.now() - people[0].mp.race.startAt)), before = apart();
    for (let i = 0; i < 200; i++) {
      say({ t: (i % 2 ? 1 : -1) * 1e12, e: [people[0].mp.selfId, i * 1e9, people[1].mp.selfId, -i * 1e9], p: Array.from({ length: 32 }, (_, k) => (k * i * 7919) % 1e6) });
      await world.run(34);
    }
    expect(Math.abs(apart() - before)).toBeLessThan(10);
    well(people);
  });

  it('cannot break a listener chain: one that throws does not stop the rest', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(8);
    const error = console.error, seen: string[] = [];
    console.error = () => { seen.push('told'); };
    try {
      ann.mp.on('race', () => { throw new Error('broken listener'); });
      ann.mp.on('race', (r) => seen.push(r.phase));
      ann.mp.startRace();
      await world.run(300);
    } finally { console.error = error; }
    expect(seen).toEqual(['told', 'countdown']);
    expect(bo.mp.race.phase).toBe('countdown');
  });
});
