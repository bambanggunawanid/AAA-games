import { afterEach, describe, expect, it } from 'vitest';
import { createMultiplayer } from '../../src/net/index.ts';
import { createArtifactTransport } from '../../src/net/transport-artifact.ts';
import { createTabTransport } from '../../src/net/transport-local.ts';
import type { Multiplayer, OpenRoom } from '../../src/net/types.ts';
import { LOOK, createParty, createWorld, type Person } from './sim.ts';
import { createSite, type SiteTab } from './site.ts';

const LIMIT = 20000;
type Visitor = Person & { tab: SiteTab };

function page(seed = 1) {
  const world = createWorld(seed), site = createSite(world), party = createParty(world);
  const guest = (name: string): Visitor => {
    const tab = site.tab(), env = world.machine(1000 + world.random() * 1e6);
    return { ...party.person(name, {}, { env, transport: createArtifactTransport({ env, room: tab.room }) }), env, tab };
  };
  const enter = async (p: Visitor, room: string, open = true) => { void p.mp.join(room, { name: p.name, look: LOOK }); await world.run(4000); if (open) p.mp.setSettings({ open: true }); await world.run(1500); };
  const ask = async (p: Visitor, ms = 2000) => { let list: OpenRoom[] | undefined; void p.mp.openRooms().then((l) => { list = l; }); await world.run(ms); return list!; };
  return { world, guest, enter, ask };
}

describe('open rooms of a hosted page', () => {
  it('are seen by everybody on the page, fullest first, without joining anything', { timeout: LIMIT }, async () => {
    const { world, guest, enter, ask } = page(), [ann, bo, cy, di, eve] = ['Ann', 'Bo', 'Cy', 'Di', 'Eve'].map(guest);
    expect(await ask(eve)).toEqual([]);
    await enter(ann, 'amber-gull-42'); await enter(bo, 'calm-owl-11'); await enter(cy, 'calm-owl-11', false); await enter(di, 'dusty-fox-77', false);
    expect(await ask(eve, 0)).toEqual([
      { code: 'calm-owl-11', host: 'Bo', riders: 2, mode: 0, time: 0, phase: 'lobby' }, { code: 'amber-gull-42', host: 'Ann', riders: 1, mode: 0, time: 0, phase: 'lobby' },
    ]);
    expect(cy.tab.base()).toEqual({});                       // only hosts announce
    expect([eve.mp.status, eve.tab.joins]).toEqual(['offline', 0]);
    bo.mp.setSettings({ mode: 1, time: 1 });
    await world.run(1500);
    bo.mp.startRace();
    await world.run(1500);
    expect((await ask(eve, 0))[0]).toEqual({ code: 'calm-owl-11', host: 'Bo', riders: 2, mode: 1, time: 1, phase: 'countdown' });
    await world.run(6000);
    expect((await ask(eve, 0))[0].phase).toBe('racing');
  });

  it('come off the list when closed, left or without a host, and stay when another one takes over', { timeout: LIMIT }, async () => {
    const { world, guest, enter, ask } = page(2), [ann, bo, cy, eve] = ['Ann', 'Bo', 'Cy', 'Eve'].map(guest);
    await enter(ann, 'amber-gull-42'); await enter(bo, 'amber-gull-42', false); await enter(cy, 'calm-owl-11');
    expect((await ask(eve)).map((r) => r.host)).toEqual(['Ann', 'Cy']);
    cy.mp.setSettings({ open: false });
    await world.run(500);
    expect((await ask(eve, 0)).map((r) => r.host)).toEqual(['Ann']);
    void ann.mp.leave();
    await world.run(2500);
    expect(await ask(eve, 0)).toMatchObject([{ code: 'amber-gull-42', host: 'Bo', riders: 1 }]);
    bo.tab.close();
    await world.run(100);
    expect(await ask(eve, 0)).toEqual([]);
  });

  it('come off the list within seconds when the page of the host froze', { timeout: LIMIT }, async () => {
    const { world, guest, enter, ask } = page(3), [ann, bo, eve] = ['Ann', 'Bo', 'Eve'].map(guest);
    await enter(ann, 'amber-gull-42'); await enter(bo, 'calm-owl-11');
    expect(await ask(eve)).toHaveLength(2);
    ann.tab.froze = true;
    for (let i = 0; i < 12; i++) { await world.run(1000); await ask(eve, 0); }
    expect((await ask(eve, 0)).map((r) => r.host)).toEqual(['Bo']);
  });

  it('cost the page next to nothing', { timeout: LIMIT }, async () => {
    const { world, guest, enter } = page(4), ann = guest('Ann');
    await enter(ann, 'amber-gull-42');
    let said = 0;
    const presence = ann.tab.room.presence;
    ann.tab.room.presence = (p) => { said++; return presence(p); };
    await world.run(30000);
    expect(said).toBeGreaterThanOrEqual(6); expect(said).toBeLessThanOrEqual(10);
  });

  it('survive changing rooms in a hurry, and lies in the base room', { timeout: LIMIT }, async () => {
    const { world, guest, enter, ask } = page(5), [ann, eve, liar] = ['Ann', 'Eve', 'Liar'].map(guest);
    await enter(ann, 'amber-gull-42');
    const profile = { name: 'Ann', look: LOOK };
    void ann.mp.join('calm-owl-11', profile);               // the settings go along, so this one is open as well
    await world.run(5000);
    for (const o of [5, 'x', [], {}, { v: 2, code: '<script>', phase: 'lobby' }, { v: 2, code: 'x'.repeat(3000) }]) { void liar.tab.room.presence({ dk_open: o }); await world.run(200); expect((await ask(eve)).map((r) => r.code)).toEqual(['calm-owl-11']); }
    void ann.mp.leave();
    await world.run(300);
    expect(ann.tab.base()).toEqual({});
  });
});

describe('open rooms between tabs', () => {
  const wait = (ms: number) => new Promise((done) => { setTimeout(done, ms); }), open: Multiplayer[] = [];
  afterEach(async () => { for (const mp of open.splice(0)) await mp.leave(); });
  const tab = () => { const mp = createMultiplayer({ transport: createTabTransport() }); open.push(mp); return mp; };

  it('are found while somebody hosts them', { timeout: 10000 }, async () => {
    const ann = tab(), eve = tab(), code = `t${process.pid}`, mine = async () => (await eve.openRooms()).filter((r) => r.code === code);
    await ann.join(code, { name: 'Ann', look: LOOK });
    await wait(200);
    expect(await mine()).toEqual([]);
    ann.setSettings({ open: true, time: 1 });
    await wait(1200);
    expect(await mine()).toEqual([{ code, host: 'Ann', riders: 1, mode: 0, time: 1, phase: 'lobby' }]);
    await ann.leave();
    expect(await mine()).toEqual([]);
  });
});

it('nobody knows any open rooms where the way to play has no list, or fails', async () => {
  const dead = { kind: 'local' as const, open: () => Promise.reject(new Error('no')) };
  expect(await createMultiplayer({ transport: dead }).openRooms()).toEqual([]);
  expect(await createMultiplayer({ transport: { ...dead, rooms: () => Promise.reject(new Error('no')) } as never }).openRooms()).toEqual([]);
});
