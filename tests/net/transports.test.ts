import { afterEach, describe, expect, it, vi } from 'vitest';
import { createArtifactTransport } from '../../src/net/transport-artifact.ts';
import { createTabTransport } from '../../src/net/transport-local.ts';
import { LOOK, blank, createParty, createWorld, frames, weave, type Person } from './sim.ts';
import { createSite, type SiteTab } from './site.ts';

const LIMIT = 20000, SHORT = 10000;
type Visitor = Person & { tab: SiteTab };

/** People on a hosted page whose site offers rooms. */
async function visit(names: string[], seed = 1, net: Parameters<typeof createSite>[1] = {}) {
  const world = createWorld(seed), site = createSite(world, net), party = createParty(world);
  const guest = (name: string): Visitor => {
    const tab = site.tab(), env = world.machine(1000 + world.random() * 1e6, (world.random() - 0.5) * 100);
    return { ...party.person(name, {}, { env, transport: createArtifactTransport({ env, room: tab.room }) }), env, tab };
  };
  const people = names.map(guest);
  for (const p of people) { void p.mp.join('amber-gull-42', { name: p.name, look: LOOK }); await world.run(3000); }
  return { world, site, people, guest };
}
const ride = (world: Parameters<typeof frames>[0], p: Person) => frames(world, p.env, (now) => { if (p.mp.race.phase !== 'lobby') p.mp.sendState(weave(now - p.mp.race.startAt)); });
const wait = (ms: number) => new Promise((done) => { setTimeout(done, ms); });
const oneHost = (people: Person[]) => {
  expect(people.filter((p) => p.mp.isHost)).toHaveLength(1);
  expect(new Set(people.map((p) => [...p.mp.players.values()].find((v) => v.isHost)?.name)).size).toBe(1);
};

describe('rooms of a hosted page', () => {
  it('carry a whole race', { timeout: LIMIT }, async () => {
    const { world, people } = await visit(['Ann', 'Bo', 'Cy']);
    oneHost(people);
    for (const p of people) { expect(p.mp.kind).toBe('artifact'); expect([...p.mp.players.values()].map((v) => v.name)).toEqual(['Ann', 'Bo', 'Cy']); }
    people[0].mp.setSettings({ bots: 5 }); people[0].mp.startRace();
    const zero: number[] = [];
    for (const p of people) { p.mp.on('race', (r) => { if (r.phase === 'racing') zero.push(world.time - (p.env.now() - r.startAt)); }); ride(world, p); }
    await world.run(12000);
    expect(zero).toHaveLength(3);
    expect(Math.max(...zero) - Math.min(...zero)).toBeLessThan(25);
    const s = people[1].mp.sample(people[2].mp.selfId, people[1].env.now(), blank())!, real = weave(s.t);
    expect(100 * Math.hypot(s.x - real.x, s.z - real.z)).toBeLessThan(2);
    people.forEach((p, i) => p.mp.finish(6000 + i));
    await world.run(4000);
    for (const p of people) { expect(p.mp.race).toMatchObject({ phase: 'results', settings: { bots: 5 } }); expect([...p.mp.players.values()].map((v) => v.finishMs)).toEqual([6000, 6001, 6002]); }
  });

  it('get fields taken away again that are no longer meant', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await visit(['Ann', 'Bo'], 2);
    ann.mp.startRace(); ride(world, bo);
    await world.run(7000);
    bo.mp.finish(1500);
    await world.run(500);
    expect(Object.keys(bo.tab.presence())).toEqual(expect.arrayContaining(['f', 'p']));
    ann.mp.backToLobby();
    await world.run(4000);
    expect(Object.keys(bo.tab.presence()).sort()).toEqual(['e', 'j', 'l', 'n', 's', 't', 'v']);
    expect(Object.keys(ann.tab.presence())).toEqual(expect.arrayContaining(['h', 'r']));
  });

  it('do not look empty just because nobody has answered yet', { timeout: LIMIT }, async () => {
    for (let seed = 1; seed <= 10; seed++) {
      const { world, people, guest } = await visit(['Ann', 'Bo'], seed, { answer: [900, 2000] });
      people[0].mp.startRace();
      await world.run(6000);
      const race = people[0].mp.race.id, cy = guest('Cy');
      void cy.mp.join('amber-gull-42', { name: 'Cy', look: LOOK });
      await world.run(5000);
      expect(cy.heard('notice')).toEqual([]);
      for (const p of [...people, cy]) expect(p.mp.race).toMatchObject({ id: race, phase: 'racing' });
      oneHost([...people, cy]);
    }
  });

  it('even then leave the race of the others alone', { timeout: LIMIT }, async () => {
    for (let seed = 1; seed <= 10; seed++) {
      const { world, people, guest } = await visit(['Ann', 'Bo'], seed, { answer: [6000, 7000] });      // Bo, too, comes in blind
      await world.run(8000);
      const host = people.find((p) => p.mp.isHost)!;
      host.mp.startRace();
      await world.run(6000);
      const race = host.mp.race.id, cy = guest('Cy');
      void cy.mp.join('amber-gull-42', { name: 'Cy', look: LOOK });
      await world.run(12000);
      for (const p of [...people, cy]) expect(p.mp.race).toMatchObject({ id: race, phase: 'racing' });
      oneHost([...people, cy]);
    }
  });

  it('keep up with a hidden tab, which gets no frames', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo], guest } = await visit(['Ann', 'Bo'], 3);
    ann.tab.hide(true);
    const cy = guest('Cy');
    void cy.mp.join('amber-gull-42', { name: 'Cy', look: LOOK });
    await world.run(6000);
    expect(ann.heard('joined').map((v) => v.name)).toEqual(['Bo', 'Cy']);
    await bo.mp.leave();
    await world.run(2500);
    expect(ann.heard('left').map((v) => v.name)).toEqual(['Bo']);
  });

  it('open soon in a tab behind others too, where timers run once a second', { timeout: LIMIT }, async () => {
    const world = createWorld(8), site = createSite(world), took: number[] = [];
    for (let i = 0; i < 4; i++) {
      const own = world.machine(0), env = { ...own, after: (ms: number, fn: () => void) => own.after(Math.max(1000, ms), fn) }, from = own.now();
      void createArtifactTransport({ env, room: site.tab().room }).open('amber-gull-42').then((l) => { took.push(own.now() - from); expect(l.peers().size).toBe(i); });
      await world.run(60000);
    }
    expect(took).toHaveLength(4);
    expect(Math.max(...took)).toBeLessThan(5500);
  });

  it('may flicker without anybody noticing, but a real gap is told', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await visit(['Ann', 'Bo'], 4);
    bo.tab.drop(1500);
    await world.run(3000);
    expect([bo.mp.status, bo.heard('notice')]).toEqual(['online', []]);
    bo.tab.drop(4000);
    await world.run(3000);
    expect(bo.mp.status).toBe('reconnecting');
    await world.run(3000);
    expect(bo.mp.status).toBe('online');
    expect(bo.heard('notice')).toEqual(['Connection lost. Trying to get back in.', 'Back in the room.']);
    oneHost([ann, bo]);
    expect(ann.heard('left')).toEqual([]);
  });

  it('are joined again when the site gives up on one', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await visit(['Ann', 'Bo'], 5);
    ann.mp.startRace(); ride(world, ann); ride(world, bo);
    await world.run(7000);
    const race = ann.mp.race.id;
    bo.tab.refuse = 'limit_reached'; bo.tab.end('upstream_error');
    await world.run(5000);
    expect([bo.mp.status, bo.tab.joins > 2]).toEqual(['reconnecting', true]);
    bo.tab.refuse = '';
    await world.run(9000);
    expect(bo.mp.status).toBe('online');
    expect(bo.mp.race).toMatchObject({ id: race, phase: 'racing' });
    expect([...ann.mp.players.values()].map((v) => v.name)).toEqual(['Ann', 'Bo']);
    expect(ann.mp.sample(bo.mp.selfId, ann.env.now(), blank())).not.toBeNull();
    oneHost([ann, bo]);
  });

  it('end with a sentence when access is taken away', { timeout: LIMIT }, async () => {
    const { world, people: [ann, bo] } = await visit(['Ann', 'Bo'], 6);
    bo.tab.end('revoked');
    await world.run(3000);
    expect([bo.mp.status, bo.mp.players.size, bo.tab.joins]).toEqual(['offline', 0, 1]);
    expect(bo.heard('notice')).toEqual(['This view was disconnected from the room.']);
    expect([...ann.mp.players.values()].map((v) => v.name)).toEqual(['Ann']);
  });

  it('say in plain words why they do not open', { timeout: LIMIT }, async () => {
    const { world, guest } = await visit([], 7);
    for (const [code, words] of [['not_permitted', 'Sign in'], ['not_granted', 'Sign in'], ['limit_reached', 'Try again'], ['upstream_error', 'Try again'], ['something_new', 'Try again']]) {
      const p = guest('Ann');
      let said = '';
      p.tab.refuse = code;
      p.mp.join('x', { name: 'Ann', look: LOOK }).catch((e) => { said = e.message; });
      await world.run(words === 'Sign in' ? 500 : 7000);
      expect(said).toContain(words);
      expect(p.mp.status).toBe('offline');
    }
  });

  it('are asked for again when the site is only not ready yet', { timeout: LIMIT }, async () => {
    const { world, people: [ann], guest } = await visit(['Ann'], 10), bo = guest('Bo');
    bo.tab.refuse = 'upstream_error';
    void bo.mp.join('amber-gull-42', { name: 'Bo', look: LOOK });
    await world.run(1200);
    bo.tab.refuse = '';
    await world.run(5000);
    expect([bo.mp.status, bo.tab.joins > 1]).toEqual(['online', true]);
    for (const p of [ann, bo]) expect([...p.mp.players.values()].map((v) => v.name)).toEqual(['Ann', 'Bo']);
  });

  it('survive leaving and joining in a hurry', { timeout: LIMIT }, async () => {
    const { world, people: [ann], guest } = await visit(['Ann'], 8), bo = guest('Bo'), profile = { name: 'Bo', look: LOOK };
    bo.mp.join('amber-gull-42', profile).catch(() => {});
    await world.run(300);
    void bo.mp.leave();
    void bo.mp.join('amber-gull-42', profile);
    await world.run(6000);
    expect(bo.mp.status).toBe('online');
    expect([...ann.mp.players.values()].map((v) => v.name)).toEqual(['Ann', 'Bo']);
    expect(bo.mp.players.size).toBe(2);
    await bo.mp.leave();
    await world.run(500);
    expect(ann.mp.players.size).toBe(1);
  });

  it('take no notice of helpers that are no people', { timeout: LIMIT }, async () => {
    const { world, site, people: [ann] } = await visit(['Ann'], 9);
    site.agent('dk-amber-gull-42');
    await world.run(2000);
    expect(ann.mp.players.size).toBe(1);
  });
});

describe('tabs of one browser', () => {
  const until = async (ok: () => boolean, ms = 3000) => { for (const end = Date.now() + ms; !ok() && Date.now() < end;) await wait(10); expect(ok()).toBe(true); };

  it('find each other, hear changes and notice who leaves', { timeout: SHORT }, async () => {
    const room = `t${process.pid}`, a = await createTabTransport().open(room);
    const seen: string[] = [];
    a.onPeers((c) => seen.push(...c.joined.map((id) => `+${id}`), ...c.left.map((id) => `-${id}`)));
    a.set({ n: 'Ann' });
    const b = await createTabTransport().open(room);
    expect(b.peers().get(a.selfId)).toEqual({ n: 'Ann' });                      // known as soon as the room is open
    b.set({ n: 'Bo' });
    await until(() => a.peers().get(b.selfId)?.n === 'Bo');
    const elsewhere = await createTabTransport().open(`${room}x`);
    expect(elsewhere.peers().size).toBe(0);
    await b.close(); await elsewhere.close();
    await until(() => a.peers().size === 0);
    expect(seen).toEqual([`+${b.selfId}`, `-${b.selfId}`]);
    await a.close();
  });

  it('forget a tab that died without a word, but not one that only sleeps', { timeout: SHORT }, async () => {
    // Time runs ten times as fast for the transport under test.
    const env = { now: () => performance.now() * 10, after: (ms: number, fn: () => void) => { const id = setTimeout(fn, ms / 10); return () => clearTimeout(id); }, every: () => () => {}, random: Math.random };
    const room = `d${process.pid}`, a = await createTabTransport({ env }).open(room), sleeper = await createTabTransport().open(room), dead = new BroadcastChannel(`duskline-${room}`);
    dead.postMessage({ t: 'hi', id: 'dead', p: {} });
    for (const junk of [null, 7, 'x', {}, { id: 5 }, { t: 'set', id: 'odd', p: null }, { t: 'nonsense', id: 'odd' }]) dead.postMessage(junk);
    await until(() => a.peers().size === 2);
    const beat = setInterval(() => a.set({}), 5);
    await until(() => !a.peers().has('dead'));
    await wait(600);
    clearInterval(beat);
    expect([...a.peers().keys()]).toEqual([sleeper.selfId]);
    dead.close(); await a.close(); await sleeper.close();
  });
});

describe('what the interface is told', () => {
  afterEach(() => { vi.unstubAllGlobals(); vi.resetModules(); });
  const fresh = async () => { vi.resetModules(); return import('../../src/net/index.ts'); };

  it('names the best way to play that works here', { timeout: SHORT }, async () => {
    expect(await (await fresh()).onlineAvailability()).toEqual({ kind: 'local', canPlayOnline: true, reach: 'tabs', onlineNote: 'No game server answered, so a room only connects tabs of this browser.' });
    vi.stubGlobal('BroadcastChannel', undefined);
    expect(await (await fresh()).onlineAvailability()).toMatchObject({ canPlayOnline: false, reach: 'nobody' });
    vi.stubGlobal('claude', { use: async () => null });
    expect(await (await fresh()).onlineAvailability()).toMatchObject({ canPlayOnline: false, reach: 'nobody', onlineNote: expect.stringContaining('Sign in') });
    vi.stubGlobal('claude', { use: () => Promise.reject(new Error('no')) });
    expect(await (await fresh()).onlineAvailability()).toMatchObject({ canPlayOnline: false });
    vi.stubGlobal('claude', { use: () => new Promise(() => {}) });                                       // a site that never answers
    const net = await fresh(), first = net.onlineAvailability();
    expect(await Promise.race([first, wait(100)])).toBeUndefined();
    vi.stubGlobal('claude', { use: async (name: string) => (name === 'room' ? { join() {} } : null) });
    expect(await (await fresh()).onlineAvailability()).toEqual({ kind: 'artifact', canPlayOnline: true, reach: 'friends', onlineNote: '' });
  });

  it('is also what somebody hears who follows a link without being signed in, instead of waiting alone', { timeout: SHORT }, async () => {
    vi.stubGlobal('claude', { use: async () => null });
    const net = await fresh(), mp = net.createMultiplayer(), { canPlayOnline, onlineNote } = await net.onlineAvailability();
    await expect(mp.join('amber-gull-42', { name: 'Ann', look: LOOK })).rejects.toThrow(onlineNote);
    expect([canPlayOnline, mp.status, mp.room, mp.players.size]).toEqual([false, 'offline', '', 0]);
  });
});
