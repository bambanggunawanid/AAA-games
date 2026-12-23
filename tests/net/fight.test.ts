import { describe, expect, it } from 'vitest';
import { PROTOCOL } from '../../src/net/protocol.ts';
import { ActionKind, type Knock, type Link, type PlayerView, type RiderAction } from '../../src/net/types.ts';
import { createParty, createWorld, frames, weave, type Person } from './sim.ts';

const LIMIT = 20000;
const setup = async (names: string[], seed = 1, net = {}, settings = { bots: 11 }) => {
  const world = createWorld(seed), party = createParty(world, { latency: [10, 100], jitter: 30, ...net });
  const people = names.map((n) => party.person(n));
  await party.join(world, people);
  await world.run(1000);
  people[0].mp.setSettings(settings);
  await world.run(500);
  return { world, party, people };
};
const ride = (world: Parameters<typeof frames>[0], people: Person[]) => { for (const p of people) frames(world, p.env, (now) => { if (p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); }); };
const race = async (names: string[], seed = 1, net = {}, settings?: { bots: number }) => {
  const s = await setup(names, seed, net, settings);
  s.people[0].mp.startRace(); ride(s.world, s.people);
  await s.world.run(7000);
  for (const p of s.people) expect(p.mp.race.phase).toBe('racing');
  return s;
};
const clock = (p: Person) => p.env.now() - p.mp.race.startAt;
const shove = (p: Person, target = '', b = 0.5): Omit<RiderAction, 'n'> => ({ kind: ActionKind.Shove, t: clock(p), target, a: 1, b });
const told = (p: Person) => p.heard('action').map(([who, a]: [PlayerView, RiderAction]) => `${who.name}${a.n}`);
const row = (name: string, from: number, to: number) => Array.from({ length: to - from + 1 }, (_, i) => `${name}${from + i}`);
const hit = (p: Person, bot: number, hits = 1, ago = 100): Knock => ({ bot, t: Math.round(clock(p) - ago), hits });
const line = (list: readonly Knock[]) => list.map((k) => `${k.bot}:${k.t}:${k.hits}`).join(' ');
const agree = (people: Person[]) => { expect(new Set(people.map((p) => line(p.mp.race.knocks))).size).toBe(1); return people[0].mp.race.knocks; };

describe('actions', () => {
  it('arrive as they were, at the others only, and soon', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo, cy] } = await race(['Ann', 'Bo', 'Cy']);
    const all: Omit<RiderAction, 'n'>[] = [
      { kind: ActionKind.Shove, t: 7001, target: bo.mp.selfId, a: -1, b: 0.75 }, { kind: ActionKind.Rocket, t: 7002, target: 'bot3', a: 850, b: 1 }, { kind: ActionKind.Rocket, t: 7003, target: '', a: 1500, b: 1 },
      { kind: ActionKind.Skill, t: 7004, target: '', a: 7, b: 3000 }, { kind: ActionKind.Zap, t: 7005, target: 'bot0', a: 300, b: 0 }, { kind: ActionKind.Block, t: 7006, target: cy.mp.selfId, a: 12, b: 0 },
    ];
    for (const a of all) ann.mp.act(a);
    await world.run(330);
    for (const p of [bo, cy]) expect(p.heard('action').map(([who, a]) => ({ who: who.name, ...a }))).toEqual(all.map((a, i) => ({ who: 'Ann', n: i + 1, ...a })));
    expect(ann.heard('action')).toEqual([]);
  });

  it('arrive once each, in order, also over a bad line', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await race(['Ann', 'Bo'], 2, { loss: 0.3, jitter: 80 });
    for (let i = 0; i < 40; i++) { bo.mp.act(shove(bo)); if (i % 3 === 0) ann.mp.act(shove(ann)); await world.run(i % 4 === 3 ? 900 : 60); }
    await world.run(1000);
    expect(told(ann)).toEqual(row('Bo', 1, 40));
    expect(told(bo)).toEqual(row('Ann', 1, 14));
  });

  it('missed during ten seconds without a line are made good, both ways, exactly once', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo, cy] } = await race(['Ann', 'Bo', 'Cy'], 3);
    ann.mp.act(shove(ann)); bo.mp.act(shove(bo));
    await world.run(1000);
    bo.line.plug(false);
    for (let i = 0; i < 9; i++) { ann.mp.act(shove(ann)); await world.run(500); }
    for (let i = 0; i < 20; i++) { cy.mp.act(shove(cy)); if (i < 4) bo.mp.act(shove(bo)); await world.run(275); }
    expect(told(bo)).toEqual(['Ann1']);
    expect(told(ann).filter((n) => n.startsWith('Bo'))).toEqual(['Bo1']);
    bo.line.plug(true);
    await world.run(3000);
    // Ann did fewer than the ring holds, so nothing is lost. Of Cy's twenty the latest are there, without a gap.
    expect(told(bo).filter((n) => n.startsWith('Ann'))).toEqual(row('Ann', 1, 10));
    const late = told(bo).filter((n) => n.startsWith('Cy'));
    expect(late).toEqual(row('Cy', 21 - late.length, 20));
    expect(late.length).toBeGreaterThanOrEqual(12);
    for (const p of [ann, cy]) expect(told(p).filter((n) => n.startsWith('Bo'))).toEqual(row('Bo', 1, 5));
    ann.mp.act(shove(ann));
    await world.run(500);
    expect(told(bo).filter((n) => n.startsWith('Ann'))).toEqual(row('Ann', 1, 11));
  });

  it('are forgotten when a new race starts, and nobody who comes later hears old ones', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await race(['Ann', 'Bo'], 4);
    bo.mp.act(shove(bo));
    await world.run(300);
    const cy = party.person('Cy');
    await party.join(world, [cy]);
    await world.run(1000);
    expect(told(cy)).toEqual([]);
    bo.mp.act(shove(bo));
    await world.run(300);
    expect(told(cy)).toEqual(['Bo2']);
    // Ann hears nothing of the last ones before the next race begins.
    ann.line.plug(false);
    bo.mp.act(shove(bo));
    await world.run(300);
    ann.mp.finish(9000); ann.mp.backToLobby();
    ann.line.plug(true);
    await world.run(100);
    ann.mp.startRace();
    await world.run(1500);
    expect(bo.mp.race.phase).toBe('countdown');
    await world.run(5000);
    bo.mp.act(shove(bo));
    await world.run(500);
    expect(told(ann)).toEqual(['Bo1', 'Bo2', 'Bo4']);
    expect(told(cy)).toEqual(['Bo2', 'Bo3', 'Bo4']);
  });

  it('of a race somebody has not heard of yet wait until he has', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await setup(['Ann', 'Bo'], 5);
    let evil!: Link;
    void party.hub.transport(world.machine(9)).open('test').then((l) => { evil = l; });
    await world.run(500);
    evil.set({ v: PROTOCOL, t: 1, j: 9, n: 'Eve', l: [], s: 'riding' });
    await world.run(500);
    evil.set({ v: PROTOCOL, t: 2, j: 9, n: 'Eve', l: [], s: 'riding', a: ['future', 2, [1, 5, '', 1, 1], [1, 4, '', 1, 1]] });
    await world.run(1000);
    expect(told(bo)).toEqual([]);
    ann.mp.startRace();
    await world.run(1000);
    evil.set({ v: PROTOCOL, t: 3, j: 9, n: 'Eve', l: [], s: 'riding', a: [ann.mp.race.id, 3, [1, 5, '', 1, 1], [1, 4, '', 1, 1]] });
    await world.run(500);
    expect(told(bo)).toEqual(['Eve2', 'Eve3']);
  });

  it('are cleaned, and a flood of them stays a trickle', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await race(['Ann', 'Bo'], 6);
    let evil!: Link, t = 1;
    void party.hub.transport(world.machine(9)).open('test').then((l) => { evil = l; });
    await world.run(300);
    const id = ann.mp.race.id, say = (a: unknown) => evil.set({ v: PROTOCOL, t: t++, j: 9, n: 'Eve', l: [], s: 'riding', a });
    say(undefined);
    await world.run(500);
    const junk: unknown[] = [[9, 1, '', 1, 1], [0, 1, '', 1, 1], [1, NaN, '', 1, 1], [1, 1, '<b>', 1, 1], [1, 1, { x: 1 }, 1, 1], [3, 1, '', 99, 1], [3, 1, '', 1.5, 1], [2, 1, 'a'.repeat(65), 1, 1], [], null, 'x', 7, [2, 1, '', 'soon', 1]];
    say([id, junk.length + 1, [2, 1e999, 'bot1', 1e12, -5], ...junk]);
    await world.run(500);
    expect(ann.heard('action').map(([, a]) => a)).toEqual([{ n: 14, kind: 2, t: 864e5, target: 'bot1', a: 30000, b: 0 }]);
    for (const a of [5, 'x', {}, [id], [id, -4, [1, 1, '', 1, 1]], [id, 1e99, [1, 1, '', 1, 1]], ['__proto__', 50, [1, 1, '', 1, 1]]]) { say(a); await world.run(60); }
    expect(ann.heard('action')).toHaveLength(1);
    for (let i = 1; i <= 300; i++) { say([id, 100 + i * 50, ...Array(3000).fill([1, 1, '', 1, 1])]); await world.run(34); }
    expect(ann.heard('action').length).toBeLessThan(1 + 24 + 8 * 10.3 + 1);
    // Nobody else suffers from that, and whoever talks too much is cut short at home already.
    bo.mp.act(shove(bo));
    await world.run(400);
    expect(told(ann).filter((n) => n.startsWith('Bo'))).toEqual(['Bo1']);
    frames(world, bo.env, () => bo.mp.act(shove(bo)));
    await world.run(5000);
    const heard = told(ann).filter((n) => n.startsWith('Bo'));
    expect(heard).toEqual(row('Bo', 1, heard.length));                         // nothing that was said is lost
    expect(heard.length).toBeLessThan(1 + 20 + 6 * 5.5);
    bo.mp.act({ kind: 9 as never, t: 1, target: '', a: 1, b: 1 }); bo.mp.act(null as never);
  });
});

describe('hits on rivals', () => {
  it('are collected from everybody into one list, and told when it grows', { timeout: LIMIT }, async () => {
    const { world, people } = await race(['Ann', 'Bo', 'Cy'], 11);
    const [ann, bo, cy] = people, events = people.map((p) => p.heard('race').length);
    const a = hit(ann, 2), b = hit(bo, 4, 1, 900), c = hit(cy, 2, 0, 300);
    ann.mp.knock(a); bo.mp.knock(b); cy.mp.knock(c); cy.mp.knock(c);
    await world.run(1500);
    expect(agree(people)).toEqual([b, c, a]);                                    // oldest first, whoever was quicker to say so
    people.forEach((p, i) => { const n = p.heard('race').length - events[i]; expect(n).toBeGreaterThanOrEqual(1); expect(n).toBeLessThanOrEqual(3); });
    const quiet = people.map((p) => p.heard('race').length);
    bo.mp.knock({ ...a, t: a.t + 2 });                                         // Bo saw the same rocket hit
    await world.run(3000);
    expect(agree(people)).toHaveLength(3);
    expect(people.map((p) => p.heard('race').length)).toEqual(quiet);
  });

  it('come through a bad line, and people who join later know them', { timeout: LIMIT }, async () => {
    const { world, party, people } = await race(['Ann', 'Bo', 'Cy'], 12, { loss: 0.3, jitter: 80 });
    for (let i = 0; i < 24; i++) { const p = people[i % 3]; p.mp.knock(hit(p, i % 11, i % 4 ? 1 : 0)); await world.run(350); }
    await world.run(3000);
    expect(agree(people)).toHaveLength(24);
    const di = party.person('Di');
    await party.join(world, [di]);
    await world.run(1500);
    expect(agree([...people, di])).toHaveLength(24);
  });

  it('survive a change of host in the middle of the fight', { timeout: LIMIT }, async () => {
    for (let seed = 20; seed < 28; seed++) {
      const { world, people } = await race(['Ann', 'Bo', 'Cy', 'Di'], seed, { loss: 0.25, latency: [20, 120] });
      const [ann, ...rest] = people, all: Knock[] = [];
      const strike = (p: Person, bot: number) => { const k = hit(p, bot); all.push(k); p.mp.knock(k); };
      for (let i = 0; i < 6; i++) { strike(rest[i % 3], i); await world.run(120); }
      // The host is gone before everybody has seen what was taken in last.
      strike(rest[2], 7); strike(rest[1], 8);
      await world.run(150);
      ann.line.plug(false);
      strike(rest[0], 9);
      const count = rest.map((p) => p.mp.race.knocks.length);
      rest.forEach((p, i) => p.mp.on('race', (r) => { expect(r.knocks.length).toBeGreaterThanOrEqual(count[i]); count[i] = r.knocks.length; }));
      await world.run(9000);
      expect(rest.filter((p) => p.mp.isHost)).toHaveLength(1);
      expect(line(agree(rest))).toBe(line([...all].sort((a, b) => a.t - b.t)));
      // The old host comes back with what it knew, and that is not lost either.
      const own = hit(ann, 3);
      ann.mp.knock(own);
      await world.run(300);
      ann.line.plug(true);
      await world.run(4000);
      expect([people.filter((p) => p.mp.isHost).length, ann.mp.isHost]).toEqual([1, false]);
      expect(line(agree(people))).toBe(line([...all, own].sort((a, b) => a.t - b.t)));
    }
  });

  it('are brought to a new host who knows nothing of them, by those who do', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo, cy] } = await race(['Ann', 'Bo', 'Cy'], 30), env = world.machine(9000);
    let eve!: Link;
    void party.hub.transport(env).open('test').then((l) => { eve = l; });
    const own = hit(ann, 4);
    ann.mp.knock(own);
    await world.run(1000);
    const { id, seed } = ann.mp.race, a = env.now() - clock(ann), say = () => eve.set({ v: PROTOCOL, t: env.now(), j: 9, n: 'Eve', l: [], s: 'watching', h: 7, r: { p: 'racing', i: id, s: seed, a, b: 11, c: 1, e: [] }, k: [id, '61002s'] });
    await ann.mp.leave();                                    // the only one who saw it happen
    say();
    await world.run(1000);
    for (const p of [bo, cy]) {
      expect([p.mp.isHost, [...p.mp.players.values()].find((v) => v.isHost)?.name]).toEqual([false, 'Eve']);
      expect(p.mp.race.knocks).toEqual([{ bot: 6, t: 100, hits: 1 }, own]);         // it does not vanish in between
      expect((eve.peers().get(p.mp.selfId)!.k as string[])[0]).toBe(id);
      expect((eve.peers().get(p.mp.selfId)!.k as string[])[1]).toHaveLength(6);
    }
  });

  it('reported by two hosts at once end up in one list', { timeout: LIMIT }, async () => {
    const { world, people } = await race(['Ann', 'Bo', 'Cy'], 31);
    const [ann, bo, cy] = people;
    ann.line.plug(false);
    await world.run(6000);
    expect([ann.mp.isHost, bo.mp.isHost]).toEqual([true, true]);              // each in his own world
    const mine = [hit(ann, 1), hit(ann, 5, 1, 40)], theirs = [hit(bo, 1, 1, 400), hit(cy, 6, 1, 20)];
    for (const k of mine) ann.mp.knock(k);
    bo.mp.knock(theirs[0]); cy.mp.knock(theirs[1]);
    await world.run(500);
    expect([ann.mp.race.knocks.length, bo.mp.race.knocks.length]).toEqual([2, 2]);
    ann.line.plug(true);
    await world.run(2500);
    expect(people.filter((p) => p.mp.isHost)).toEqual([bo]);
    expect(line(agree(people))).toBe(line([...mine, ...theirs].sort((a, b) => a.t - b.t)));
  });

  it('start from nothing in every race, and mean nothing outside one', { timeout: LIMIT }, async () => {
    const { world, people } = await race(['Ann', 'Bo'], 32);
    const [ann, bo] = people;
    ann.mp.knock(hit(ann, 1)); bo.mp.knock(hit(bo, 2));
    await world.run(1000);
    expect(agree(people)).toHaveLength(2);
    ann.mp.backToLobby();
    await world.run(1000);
    expect(agree(people)).toEqual([]);
    bo.mp.knock({ bot: 1, t: 500, hits: 1 });
    ann.mp.startRace();
    await world.run(7000);
    expect(agree(people)).toEqual([]);
    for (const k of [{ bot: 11, t: 5, hits: 1 }, { bot: -1, t: 5, hits: 1 }, { bot: 0.5, t: 5, hits: 1 }, { bot: 1, t: NaN, hits: 1 }, { bot: 1, t: -9, hits: 1 }, { bot: 1, t: 5, hits: NaN }, null]) bo.mp.knock(k as Knock);
    await world.run(1000);
    expect(agree(people)).toEqual([]);
  });

  it('are bounded, and shoves cannot take the room of hits that count', { timeout: LIMIT }, async () => {
    const { world, people } = await race(['Ann', 'Bo'], 33);
    const [ann, bo] = people;
    for (let i = 0; i < 30; i++) { bo.mp.knock({ bot: 3, t: 100 + i * 20, hits: 0 }); await world.run(100); }
    await world.run(3000);
    expect(agree(people)).toHaveLength(5);
    for (let i = 0; i < 30; i++) { bo.mp.knock({ bot: 3, t: 2000 + i * 20, hits: 1 }); ann.mp.knock({ bot: 3, t: 4000 + i * 20, hits: 1 }); await world.run(100); }
    await world.run(3000);
    expect(agree(people)).toHaveLength(10);
    for (let i = 0; i < 90; i++) { bo.mp.knock({ bot: i % 11, t: 5000 + i * 20, hits: 1 }); ann.mp.knock({ bot: i % 11, t: 5010 + i * 20, hits: 1 }); await world.run(100); }
    await world.run(20000);
    const full = agree(people);
    expect(full).toHaveLength(110);
    expect(full.map((k) => k.t)).toEqual(full.map((k) => k.t).sort((a, b) => a - b));
  });

  it('from a stranger come in slowly, and none from the future', { timeout: LIMIT }, async () => {
    const { world, party, people } = await race(['Ann', 'Bo'], 34);
    let evil!: Link, t = 1;
    void party.hub.transport(world.machine(9)).open('test').then((l) => { evil = l; });
    await world.run(300);
    const id = people[0].mp.race.id, say = (k: unknown) => evil.set({ v: PROTOCOL, t: t++, j: 9, n: 'Eve', l: [], s: 'riding', k });
    for (const k of [5, 'x', [id], [id, 7], [id, '../../'], [id, 'zzzzzz'], [id, '31'], [id, '0'.repeat(9999)], ['other', '110100'], [id, '11zzzz']]) { say(k); await world.run(100); }
    expect(agree(people)).toEqual([]);
    const far = Math.round(clock(people[0]) + 60000).toString(36).padStart(4, '0');
    say([id, Array.from({ length: 110 }, (_, i) => `${(i % 11).toString(36)}1${(20 * (i + 1)).toString(36).padStart(4, '0')}`).join('').slice(6) + `01${far}`]);
    await world.run(1000);
    expect(agree(people).length).toBeLessThanOrEqual(12 + 4);
    expect(agree(people).some((k) => k.t > clock(people[0]))).toBe(false);
  });
});
