import { describe, expect, it } from 'vitest';
import type { RaceView } from '../../src/net/types.ts';
import { createParty, createWorld, frames, weave, type Person } from './sim.ts';

const LIMIT = 20000;
const hosts = (people: Person[]) => people.map((p) => [...p.mp.players.values()].find((v) => v.isHost)?.name);
const agreeOn = (people: Person[], name: string) => {
  expect(hosts(people)).toEqual(people.map(() => name));
  expect(people.filter((p) => p.mp.isHost).map((p) => p.name)).toEqual([name]);
};
const setup = async (names: string[], seed = 1, net = {}) => {
  const world = createWorld(seed), party = createParty(world, { latency: [10, 100], jitter: 30, ...net });
  const people = names.map((n) => party.person(n));
  await party.join(world, people);
  await world.run(1000);
  return { world, party, people };
};

describe('host', () => {
  it('is whoever came first, on every screen', { timeout: LIMIT }, async () => {
    const { people } = await setup(['Ann', 'Bo', 'Cy', 'Di', 'Ed']);
    agreeOn(people, 'Ann');
    expect(people.map((p) => [...p.mp.players.values()].map((v) => v.name).join())).toEqual(people.map(() => 'Ann,Bo,Cy,Di,Ed'));
  });

  it('hands over in order of arrival when one after the other leaves', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy', 'Di', 'Ed'], 2);
    while (people.length > 1) {
      await people.shift()!.mp.leave();
      await world.run(1500);
      agreeOn(people, people[0].name);
    }
    expect(people[0].heard('notice')).toContain('You are the host now.');
  });

  it('is settled when several open the same new room in the same moment', { timeout: LIMIT }, async () => {
    for (let seed = 1; seed <= 12; seed++) {
      const world = createWorld(seed), party = createParty(world, { latency: [10, 100], jitter: 30 });
      const people = ['Ann', 'Bo', 'Cy', 'Di'].map((n) => party.person(n));
      await party.join(world, people, 'test', 0);
      await world.run(2500);
      expect(people.filter((p) => p.mp.isHost)).toHaveLength(1);
      expect(new Set(hosts(people)).size).toBe(1);
    }
  });

  it('does not flap when the old host drops out for a while and returns', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo, cy] } = await setup(['Ann', 'Bo', 'Cy'], 4);
    ann.line.plug(false);
    await world.run(3000);
    expect(ann.mp.status).toBe('reconnecting');
    expect(hosts([bo, cy])).toEqual(['Ann', 'Ann']);        // a short gap changes nothing
    expect([bo, cy].some((p) => p.mp.isHost)).toBe(false);
    await world.run(4000);
    agreeOn([bo, cy], 'Bo');
    ann.line.plug(true);
    await world.run(1500);
    expect(ann.mp.status).toBe('online');
    agreeOn([ann, bo, cy], 'Bo');
    const calm = [ann, bo, cy].map((p) => p.heard('players').length);
    await world.run(5000);
    agreeOn([ann, bo, cy], 'Bo');
    expect([ann, bo, cy].map((p) => p.heard('players').length)).toEqual(calm);
    expect(bo.heard('left').concat(cy.heard('left'))).toEqual([]);
  });

  it('stays the same when a client that is not the host loses its line', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy'], 5);
    people[2].line.plug(false);
    await world.run(6000);
    expect(people[2].mp.isHost).toBe(false);                // alone in the dark is no reason to take over
    people[2].line.plug(true);
    await world.run(1500);
    agreeOn(people, 'Ann');
    expect(people[2].heard('notice')).toEqual(['Connection lost. Trying to get back in.', 'Back in the room.']);
  });

  it('passes on a running race without a hitch', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy', 'Di'], 6);
    const [ann, ...rest] = people;
    ann.mp.setSettings({ bots: 7, traffic: 2 });
    ann.mp.startRace();
    for (const p of people) frames(world, p.env, (now) => { if (p.mp.status === 'online') p.mp.sendState(weave(now - p.mp.race.startAt)); });
    await world.run(9000);
    const clocks = () => rest.map((p) => p.env.now() - p.mp.race.startAt), before = clocks(), race = rest[0].mp.race;
    expect(race).toMatchObject({ phase: 'racing', settings: { bots: 7, traffic: 2 } });
    const events = rest.map((p) => p.heard('race').length);
    await ann.mp.leave();
    await world.run(5000);
    agreeOn(rest, 'Bo');
    for (const p of rest) expect(p.mp.race).toMatchObject({ phase: 'racing', id: race.id, seed: race.seed, entrants: race.entrants, settings: race.settings });
    clocks().forEach((c, i) => expect(Math.abs(c - before[i] - 5000)).toBeLessThan(20));
    expect(rest.map((p) => p.heard('race').length)).toEqual(events);
    // The new host runs the race to its end and starts the next one.
    for (const p of rest) p.mp.finish(9000 + 100 * rest.indexOf(p));
    await world.run(3000);
    for (const p of rest) expect(p.mp.race.phase).toBe('results');
    rest[0].mp.startRace();
    await world.run(1000);
    for (const p of rest) { expect(p.mp.race.phase).toBe('countdown'); expect(p.mp.race.entrants).toHaveLength(3); }
    expect(new Set(rest.map((p) => p.mp.race.id)).size).toBe(1);
  });

  it('leaves during the countdown and everybody still goes together', { timeout: LIMIT }, async () => {
    const { world, people: [ann, ...rest] } = await setup(['Ann', 'Bo', 'Cy', 'Di'], 7);
    ann.mp.startRace();
    await world.run(1500);
    await ann.mp.leave();
    const zero: number[] = [];
    for (const p of rest) p.mp.on('race', (r: RaceView) => { if (r.phase === 'racing') zero.push(world.time - (p.env.now() - r.startAt)); });
    await world.run(5000);
    expect(zero).toHaveLength(3);
    expect(Math.max(...zero) - Math.min(...zero)).toBeLessThan(20);
    agreeOn(rest, 'Bo');
  });

  it('is the only one who can start, change settings or go back', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo'], 8);
    bo.mp.startRace(); bo.mp.setSettings({ bots: 9 });
    await world.run(500);
    expect(ann.mp.race).toMatchObject({ phase: 'lobby', settings: { bots: 3 } });
    ann.mp.setSettings({ bots: 9 });
    await world.run(500);
    expect(bo.mp.race.settings).toMatchObject({ bots: 9, traffic: 1 });
    ann.mp.startRace();
    await world.run(6000);
    ann.mp.setSettings({ bots: 1 }); ann.mp.startRace(); bo.mp.backToLobby();       // none of this counts while they ride
    await world.run(500);
    expect(bo.mp.race).toMatchObject({ phase: 'racing', settings: { bots: 9 } });
    ann.mp.backToLobby();
    await world.run(500);
    expect(bo.mp.race).toMatchObject({ phase: 'lobby', id: '', entrants: [], settings: { bots: 9 } });
  });

  it('is found again after everybody lost the relay at once', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy'], 9);
    for (const p of people) p.line.plug(false);
    await world.run(8000);
    for (const p of [...people].reverse()) { p.line.plug(true); await world.run(700); }         // the host is the last one back
    await world.run(3000);
    agreeOn(people, 'Ann');
    for (const p of people) expect(p.heard('left')).toEqual([]);
  });
});
