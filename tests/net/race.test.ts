import { describe, expect, it } from 'vitest';
import { createMultiplayer } from '../../src/net/index.ts';
import type { Transport } from '../../src/net/types.ts';
import { LOOK, blank, createParty, createWorld, frames, weave, type Person } from './sim.ts';

const LIMIT = 20000;
const setup = async (names: string[], seed = 1, net = {}) => {
  const world = createWorld(seed), party = createParty(world, { latency: [10, 100], jitter: 30, ...net });
  const people = names.map((n) => party.person(n));
  await party.join(world, people);
  await world.run(1000);
  return { world, party, people };
};
const see = (p: Person, name: string) => [...p.mp.players.values()].find((v) => v.name === name);
const ride = (world: Parameters<typeof frames>[0], p: Person) => frames(world, p.env, (now) => { if (p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); });

describe('lobby', () => {
  it('shows names, looks and ready flags, and forgets the flags after a race', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo']);
    bo.mp.setReady(true);
    bo.mp.setProfile({ name: 'Bo <3 & \u202eco', look: { ...LOOK, shirt: 0x123456 } });
    await world.run(500);
    expect([...ann.mp.players.values()][1]).toMatchObject({ name: 'Bo 3 + co', status: 'ready', isSelf: false, look: { shirt: 0x123456 } });
    expect(bo.mp.players.get(bo.mp.selfId)).toMatchObject({ status: 'ready', isSelf: true });
    ann.mp.startRace();
    await world.run(500);
    expect([...ann.mp.players.values()].map((v) => v.status)).toEqual(['riding', 'riding']);
    ann.mp.backToLobby();
    await world.run(500);
    expect([...bo.mp.players.values()].map((v) => v.status)).toEqual(['lobby', 'lobby']);
  });

  it('is quiet when nothing happens, and slow', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy']);
    await world.run(4000);
    const told = people.map((p) => p.log.length);
    let beats = 0, last = 0;
    frames(world, people[0].env, () => { const seen = see(people[0], 'Bo')!.lastSeen; if (seen !== last) { last = seen; beats++; } });
    await world.run(20000);
    expect(people.map((p) => p.log.length)).toEqual(told);
    expect(beats).toBeGreaterThan(15);
    expect(beats).toBeLessThan(25);
  });

  it('tells who comes and goes, but not who was there before me', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await setup(['Ann', 'Bo']);
    const cy = party.person('Cy');
    await party.join(world, [cy]);
    await world.run(500);
    expect(ann.heard('joined').map((v) => v.name)).toEqual(['Bo', 'Cy']);
    expect(cy.heard('joined')).toEqual([]);
    await bo.mp.leave();
    await world.run(500);
    expect(cy.heard('left').map((v) => v.name)).toEqual(['Bo']);
    expect(bo.mp.status).toBe('offline');
    expect(bo.mp.players.size).toBe(0);
    expect(party.hub.members()).toBe(2);
  });

  it('measures the way between people', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo'], 3, { latency: 40, jitter: 10 });
    await world.run(3000);
    expect(see(ann, 'Bo')!.ping).toBeGreaterThanOrEqual(160);
    expect(see(ann, 'Bo')!.ping).toBeLessThan(180);
    expect(Math.abs(see(ann, 'Bo')!.ping - see(bo, 'Ann')!.ping)).toBeLessThan(12);
  });

  it('refuses codes that are none and rooms that are full', { timeout: LIMIT }, async () => {
    const world = createWorld(4), party = createParty(world, { latency: 10 });
    const people = Array.from({ length: 17 }, (_, i) => party.person(`P${i}`));
    await expect(people[0].mp.join('!!!', { name: 'X', look: LOOK })).rejects.toThrow('room code');
    await party.join(world, people.slice(0, 16), 'full', 50);
    let why = '';
    people[16].mp.join('FULL', { name: 'Late', look: LOOK }).catch((e) => { why = e.message; });
    await world.run(1000);
    expect(why).toBe('This room is full.');
    expect(people[16].mp.status).toBe('offline');
    expect(people[0].mp.players.size).toBe(16);
  });

  it('can be left while it is still opening', { timeout: LIMIT }, async () => {
    const world = createWorld(5), party = createParty(world, { latency: 100 }), p = party.person('Ann');
    let name = '';
    p.mp.join('x', { name: 'Ann', look: LOOK }).catch((e) => { name = e.name; });
    await world.run(50);
    expect(p.mp.status).toBe('connecting');
    await p.mp.leave();
    await world.run(1000);
    expect([name, p.mp.status, party.hub.members()]).toEqual(['AbortError', 'offline', 0]);
  });

  it('sets a player free at once who does not wait for a slow room, and closes that when it opens after all', { timeout: LIMIT }, async () => {
    const world = createWorld(6), party = createParty(world), line = party.hub.transport(world.machine()), gates: (() => void)[] = [];
    const slow: Transport = { kind: 'server', async open(room) { await new Promise<void>((done) => { gates.push(done); }); return line.open(room); } };
    const mp = createMultiplayer({ env: world.machine(), transport: slow }), profile = { name: 'Ann', look: LOOK };
    const first = mp.join('x', profile).then(() => 'in', (e) => e.name);
    await world.run(100);
    void mp.leave();
    expect([await first, mp.status]).toEqual(['AbortError', 'offline']);         // no time has passed
    const second = mp.join('y', profile);
    await world.run(100); gates[0](); await world.run(100);
    expect([mp.status, party.hub.members()]).toEqual(['connecting', 0]);
    gates[1](); await world.run(100); await second;
    expect([mp.status, mp.room, mp.players.size, party.hub.members()]).toEqual(['online', 'y', 1, 1]);
  });
});

describe('race', () => {
  it('collects the finish times, once each, and closes when all are down', { timeout: LIMIT }, async () => {
    const { world, people } = await setup(['Ann', 'Bo', 'Cy'], 11);
    people[0].mp.startRace();
    const stops = people.map((p) => ride(world, p));
    await world.run(10000);
    people.forEach((p, i) => { stops[i](); p.mp.finish(4900.4 + i); p.mp.finish(1); });
    await world.run(600);
    for (const p of people) {
      expect([...p.mp.players.values()].map((v) => [v.name, v.finishMs, v.status])).toEqual([['Ann', 4900, 'finished'], ['Bo', 4901, 'finished'], ['Cy', 4902, 'finished']]);
      expect(p.heard('finish').map((v) => v.name).sort()).toEqual(['Ann', 'Bo', 'Cy']);
      expect(p.mp.race.phase).toBe('racing');
    }
    await world.run(2000);
    for (const p of people) { expect(p.mp.race.phase).toBe('results'); expect(see(p, 'Bo')!.finishMs).toBe(4901); }
    people[0].mp.startRace();                                                  // straight into the next one
    await world.run(600);
    for (const p of people) expect([...p.mp.players.values()].map((v) => v.finishMs)).toEqual([null, null, null]);
  });

  it('frees the room soon after the last rider has left without finishing', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann] } = await setup(['Ann']);
    ann.mp.startRace(); const stop = ride(world, ann); await world.run(70000);
    const bo = party.person('Bo'); await party.join(world, [bo]); await world.run(1000); expect(bo.mp.race.phase).toBe('racing');
    stop(); void ann.mp.leave(); await world.run(25000);
    expect(bo.mp.isHost).toBe(true); expect(bo.mp.race.phase).toBe('results'); bo.mp.startRace(); expect(bo.mp.race.phase).toBe('countdown');
  });
  it('waits a minute for a rider whose line broke while only a latecomer is there', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann] } = await setup(['Ann']);
    ann.mp.startRace(); const stop = ride(world, ann); await world.run(70000);
    const cy = party.person('Cy'); await party.join(world, [cy]); await world.run(1000);
    ann.line.plug(false); await world.run(45000); ann.line.plug(true); await world.run(15000);
    expect(ann.mp.race.phase).toBe('racing'); expect(cy.mp.race.phase).toBe('racing'); stop();
  });
  it('keeps the race of a rider whose tab is hidden for a minute', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo']);
    ann.mp.startRace(); const stop = [ann, bo].map((p) => ride(world, p)); await world.run(30000); stop.forEach((s) => s()); await world.run(60000);
    expect(ann.mp.race.phase).toBe('racing'); expect(bo.mp.race.phase).toBe('racing');
  });
  it('waits for stragglers, but not for ever', { timeout: LIMIT }, async () => {
    const world = createWorld(12), party = createParty(world, { latency: 30 });
    const [ann, bo] = ['Ann', 'Bo'].map((n) => party.person(n, {}, { stragglersMs: 10000 }));
    await party.join(world, [ann, bo]);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(8000);
    ann.mp.finish(2900);
    await world.run(9000);
    expect(bo.mp.race.phase).toBe('racing');
    await world.run(2000);
    expect(bo.mp.race.phase).toBe('results');
    bo.mp.finish(13900);                                                        // still counts
    await world.run(500);
    expect(see(ann, 'Bo')!.finishMs).toBe(13900);
  });

  it('is there for those who come late, to watch or to ride', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await setup(['Ann', 'Bo'], 13);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(20000);
    const cy = party.person('Cy');
    await party.join(world, [cy]);
    await world.run(1500);
    expect(cy.mp.race).toMatchObject({ phase: 'racing', id: ann.mp.race.id, seed: ann.mp.race.seed });
    expect(cy.mp.race.entrants).not.toContain(cy.mp.selfId);
    expect([see(ann, 'Cy')!.status, see(cy, 'Cy')!.status, see(cy, 'Ann')!.status]).toEqual(['watching', 'watching', 'riding']);
    const clock = (p: Person) => p.env.now() - p.mp.race.startAt;
    expect(Math.abs(clock(cy) - clock(ann))).toBeLessThan(20);
    expect(cy.mp.sample(ann.mp.selfId, cy.env.now(), blank())!.s).toBeGreaterThan(300);
    ride(world, cy);
    await world.run(1000);
    expect(see(ann, 'Cy')!.status).toBe('riding');
    expect(ann.mp.sample(cy.mp.selfId, ann.env.now(), blank())).not.toBeNull();
    cy.mp.finish(clock(cy));
    await world.run(500);
    expect(see(bo, 'Cy')!.status).toBe('finished');
  });

  it('shows the results to those who only come for them', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await setup(['Ann', 'Bo'], 17);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(9000);
    ann.mp.finish(3500); bo.mp.finish(3600);
    await world.run(3000);
    const cy = party.person('Cy');
    await party.join(world, [cy]);
    await world.run(1000);
    expect(cy.mp.race.phase).toBe('results');
    expect([...cy.mp.players.values()].map((v) => [v.name, v.finishMs, v.status])).toEqual([['Ann', 3500, 'finished'], ['Bo', 3600, 'finished'], ['Cy', null, 'watching']]);
  });

  it('takes people back who reload the page, as someone new', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann, bo] } = await setup(['Ann', 'Bo'], 14);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(8000);
    bo.line.plug(false);                                                       // the old page dies without a word
    const again = party.person('Bo');
    await party.join(world, [again]);
    await world.run(1000);
    expect([...ann.mp.players.values()].map((v) => v.name)).toEqual(['Ann', 'Bo', 'Bo']);
    expect(ann.mp.sample(bo.mp.selfId, ann.env.now(), blank())).not.toBeNull();
    expect(again.mp.race.phase).toBe('racing');
    await world.run(12000);
    expect([...ann.mp.players.keys()]).toEqual([ann.mp.selfId, again.mp.selfId]);
    expect(ann.heard('left').map((v) => v.id)).toHaveLength(1);
    expect(ann.mp.sample(ann.heard('left')[0].id, ann.env.now(), blank())).toBeNull();
  });

  it('goes on for a rider whose line breaks for ten seconds', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo'], 15);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(9000);
    const race = bo.mp.race.id;
    bo.line.plug(false);
    await world.run(5000);
    const stuck = ann.mp.sample(bo.mp.selfId, ann.env.now(), blank())!;
    expect(Math.hypot(stuck.vx, stuck.vz)).toBeLessThan(0.01);
    await world.run(5000);
    bo.line.plug(true);
    await world.run(2500);
    expect(bo.mp.race).toMatchObject({ id: race, phase: 'racing' });
    const s = ann.mp.sample(bo.mp.selfId, ann.env.now(), blank())!, real = weave(s.t);
    expect(Math.hypot(s.x - real.x, s.z - real.z)).toBeLessThan(0.05);
  });

  it('stays within 30 updates a second while everybody presses everything', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo'], 16, { latency: 20, jitter: 0 });
    const times: number[] = [];
    const original = bo.mp.selfId;
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    frames(world, bo.env, () => { bo.mp.emote(3); bo.mp.setProfile({ name: `Bo${Math.floor(world.time / 50) % 10}`, look: LOOK }); });
    let last = 0;
    frames(world, ann.env, () => { const seen = ann.mp.players.get(original)!.lastSeen; if (seen !== last) { last = seen; times.push(world.time); } }, 240);
    await world.run(8000);
    const rate = times.filter((t) => t > world.time - 5000).length / 5;
    expect(rate).toBeGreaterThan(19);
    expect(rate).toBeLessThanOrEqual(30);
  });
});

describe('emotes', () => {
  it('arrive once each, in order, also over a bad line', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await setup(['Ann', 'Bo'], 21, { loss: 0.3, jitter: 80 });
    const sent: number[] = [];
    for (let i = 0; i < 20; i++) { bo.mp.emote(i); sent.push(i); await world.run(i % 4 === 3 ? 1800 : 60); }
    await world.run(1000);
    expect(ann.heard('emote').map(([who, id]) => [who.name, id])).toEqual(sent.map((id) => ['Bo', id]));
    expect(bo.heard('emote')).toHaveLength(20);
  });

  it('are not replayed to people who come later', { timeout: LIMIT }, async () => {
    const { world, party, people: [ann] } = await setup(['Ann']);
    ann.mp.emote(5);
    await world.run(300);
    const bo = party.person('Bo');
    await party.join(world, [bo]);
    await world.run(1000);
    expect(bo.heard('emote')).toEqual([]);
    ann.mp.emote(6);
    await world.run(500);
    expect(bo.heard('emote').map(([, id]) => id)).toEqual([6]);
  });
});
