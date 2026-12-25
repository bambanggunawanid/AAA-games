import { spawn } from 'node:child_process';
import { once } from 'node:events';
import { get as httpGet, type IncomingMessage } from 'node:http';
import { connect, createServer, type AddressInfo, type Socket } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import { WebSocket as Client } from 'ws';
import { createMultiplayer, type MultiplayerOptions } from '../../src/net/index.ts';
import type { NetLink } from '../../src/net/link.ts';
import { createNative } from '../../src/net/native-socket.ts';
import { createServerTransport, probeServer } from '../../src/net/transport-server.ts';
import { createStandIn, through } from './bridge.ts';
import { JAVA, startServer, type RunningServer, type ServerOptions } from './serve.ts';
import { LOOK, blank, weave } from './sim.ts';

globalThis.WebSocket ??= Client as never;                                       // Node 20 has none of its own
const LIMIT = 15000;
const wait = (ms: number) => new Promise<void>((done) => { setTimeout(done, ms); });
async function until(ok: () => unknown, ms = 4000): Promise<void> {
  const end = Date.now() + ms;
  while (!ok()) { if (Date.now() > end) throw new Error(`waited in vain for ${ok}`); await wait(5); }
}

const cleanup: (() => unknown)[] = [];
afterEach(async () => { for (const fn of cleanup.splice(0).reverse()) await fn(); });
async function serve(o: ServerOptions = {}): Promise<RunningServer> {
  const s = await startServer({ port: 0, host: '127.0.0.1', dist: '/nowhere', warm: false, ...o });
  cleanup.push(() => s.close());
  return s;
}

/** A client without any manners of its own.  It confirms what it gets unless told not to. */
function raw(port: number, o: { headers?: Record<string, string>; polite?: boolean } = {}) {
  const ws = new Client(`ws://127.0.0.1:${port}/ws`, { headers: o.headers }), got: any[] = [];
  let closed = 0;
  ws.on('message', (d) => { const m = JSON.parse(String(d)); got.push(m); if (o.polite !== false && m.q) say({ t: 'ack', q: m.q }); });
  ws.on('close', (code) => { closed = code; }); ws.on('error', () => {});
  cleanup.push(() => ws.terminate());
  const say = (m: unknown) => { if (ws.readyState === ws.OPEN) ws.send(typeof m === 'string' || m instanceof Buffer ? m : JSON.stringify(m)); };
  return {
    ws, got, say,
    get closed() { return closed; },
    of: (t: string) => got.filter((m) => m.t === t),
    async join(room: string, more: object = {}) { await until(() => got.length); say({ t: 'join', room, ...more }); await until(() => got.some((m) => m.t === 'room' || m.t === 'no') || closed); return got.find((m) => m.t === 'room'); },
  };
}

/** A wire to the server that can be slow, cut, or dead without anybody being told. */
async function wire(to: number, delay = 0) {
  const ends = new Set<Socket>();
  let open = true, dead = false;
  const relay = createServer((a) => {
    if (!open) return a.destroy();
    const b = connect(to, '127.0.0.1');
    for (const [from, into] of [[a, b], [b, a]]) {
      ends.add(from);
      from.setNoDelay(true);
      from.on('data', (d) => { if (!dead) setTimeout(() => { if (!into.destroyed) into.write(d); }, delay); });
      from.on('error', () => {}); from.on('close', () => { ends.delete(from); setTimeout(() => into.destroy(), delay); });
    }
  });
  await new Promise<void>((done) => { relay.listen(0, '127.0.0.1', done); });
  const cut = () => { for (const s of ends) s.destroy(); };
  cleanup.push(() => { cut(); relay.close(); });
  return {
    port: (relay.address() as AddressInfo).port,
    plug(on: boolean) { open = on; if (!on) cut(); },
    kill(on: boolean) { dead = on; },
  };
}
/** The way to a server: straight, or in native.test.ts over a phone of its own for every rider. */
const way = (port: number): { url: string; WebSocket?: typeof WebSocket } => {
  const url = `ws://127.0.0.1:${port}/ws`; if (!through.app) return { url };
  const app = createStandIn(); cleanup.push(() => app.stop()); return { url, WebSocket: createNative(app.port).WebSocket };
};
async function link(port: number, room: string, o: Parameters<typeof createServerTransport>[0] = {}): Promise<NetLink> {
  const l = await createServerTransport({ ...way(port), ...o }).open(room) as NetLink;
  cleanup.push(() => l.close());
  return l;
}

describe.skipIf(through.app)('the room server', () => {
  it('passes on what changed, and nothing else', { timeout: LIMIT }, async () => {
    const { port, stats } = await serve(), a = raw(port), b = raw(port), other = raw(port);
    const me = await a.join('x', { p: { n: 'Ann', a: [1, 2], b: 1 } });
    const you = await b.join('x');
    await other.join('y');
    expect(you.p).toEqual({ [me.id]: { n: 'Ann', a: [1, 2], b: 1 } });
    expect(you.id).toMatch(/^[a-z0-9]{8}$/);
    await until(() => a.of('peers').length);
    expect(a.of('peers')[0].p).toEqual({ [you.id]: {} });
    a.say({ t: 'set', p: { n: 'Ann', a: [1, 2], b: 2 } });
    await until(() => b.of('peers').length);
    expect(b.of('peers')[0]).toMatchObject({ p: { [me.id]: { b: 2 } } });
    expect(Object.keys(b.of('peers')[0].p[me.id])).toEqual(['b']);
    a.say({ t: 'set', p: { n: 'Ann', b: 2 } }); a.say({ t: 'set', p: { c: 5 }, x: ['a', 'zz'] });
    await until(() => b.of('peers').length > 1);
    expect(b.of('peers')[1]).toMatchObject({ p: { [me.id]: { c: 5 } }, x: { [me.id]: ['a'] } });
    await wait(80);
    expect(b.of('peers')).toHaveLength(2);
    expect(stats()).toEqual({ rooms: 2, players: 3 });
    a.ws.close(1000);
    await until(() => b.of('peers').length > 2);
    expect(b.of('peers')[2].g).toEqual([me.id]);
    expect(other.of('peers')).toEqual([]);
    b.ws.close(1000); other.ws.close(1001);
    await until(() => stats().players === 0);
    expect(stats()).toEqual({ rooms: 0, players: 0 });
  });

  it('folds quick changes into 30 messages a second', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { rate: 1000, burst: 1000 } }), a = raw(port), b = raw(port);
    const me = await a.join('x');
    await b.join('x');
    const begun = performance.now();
    for (let i = 1; i <= 200; i++) { a.say({ t: 'set', p: { i } }); await wait(1); }
    const took = performance.now() - begun;
    await until(() => b.of('peers').at(-1)?.p?.[me.id]?.i === 200);
    expect(b.of('peers').length).toBeLessThanOrEqual(took / 33 + 3);
    expect(b.of('peers').length).toBeGreaterThan(took / 33 / 2);
  });

  it('keeps the place of a client that was cut off, for a while', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { hold: 1000 } }), a = raw(port), b = raw(port);
    const me = await a.join('x', { p: { n: 'Ann', old: 1 } });
    await b.join('x');
    a.ws.terminate();
    await wait(200);
    const again = raw(port), back = await again.join('x', { id: me.id, key: me.key, p: { n: 'Ann', new: 1 } });
    expect(back).toMatchObject({ id: me.id, key: me.key });
    await until(() => b.of('peers').length);
    expect(b.of('peers')).toHaveLength(1);
    expect(b.of('peers')[0]).toMatchObject({ p: { [me.id]: { new: 1 } }, x: { [me.id]: ['old'] } });
    // Rivals are called bot0, bot1 ...: nobody gets such a name, or the others would take him for one of them.
    { const c = raw(port), sly = await c.join('x', { id: 'bot00077', key: 'b'.repeat(24) }); expect(sly.id).toMatch(/^(?!bot)[a-z0-9]{8}$/); c.ws.close(1000); }
    // Someone who only saw the id cannot take the place.
    for (const fake of [{ id: me.id, key: 'a'.repeat(24) }, { id: me.id }, { id: [me.id], key: [me.key] }, { id: [me.id], key: 'a'.repeat(24) }]) {
      const c = raw(port), thief = await c.join('x', fake);
      expect(typeof thief.id).toBe('string');
      expect(thief.id).not.toBe(me.id);
      c.ws.close(1000);
    }
    // A second page with the key replaces the first.
    await raw(port).join('x', { id: me.id, key: me.key });
    await until(() => again.closed);
    expect(again.closed).toBe(4001);
    expect(b.of('peers').some((m) => m.g?.includes(me.id))).toBe(false);
  });

  it('lets it go after that', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { hold: 300 } }), a = raw(port), b = raw(port);
    const me = await a.join('x');
    await b.join('x');
    a.ws.terminate();
    await until(() => b.of('peers').some((m) => m.g?.includes(me.id)), 3000);
    expect(await raw(port).join('x', { id: me.id, key: me.key })).toMatchObject({ id: me.id });      // free again, so the old name fits
  });

  it('says no in plain words', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { perRoom: 2, rooms: 2, perAddress: 5, hold: 60000 } });
    const no = async (room: unknown, words: string) => { const c = raw(port); await c.join(room as string); expect([room, c.of('no')[0]?.text ?? '']).toEqual([room, expect.stringContaining(words)]); await until(() => c.closed); expect(c.closed).toBe(4003); };
    for (const bad of ['', 'UPPER', 'a b', '-a', '../x', 'x'.repeat(17), 7, null, { a: 1 }, ['x'], '__proto__']) await no(bad, 'does not look like a room code');
    const a = raw(port), b = raw(port), c = raw(port);
    await a.join('one'); await b.join('one'); await c.join('two');
    await no('one', 'This room is full');
    await no('three', 'server is full');
    b.ws.terminate();                                                           // a place that is only kept is given to somebody who is here
    await wait(50);
    const d = raw(port);
    expect(await d.join('one')).toBeTruthy();
    const e = raw(port), f = raw(port);
    await until(() => e.got.length && f.got.length);
    const g = raw(port);
    await until(() => g.of('no').length);
    expect(g.of('no')[0].text).toContain('Too many connections');
  });

  it('shows the door to clients that misbehave', { timeout: LIMIT }, async () => {
    const { port, stats } = await serve({ limits: { joinWait: 300, joinBurst: 100, perAddress: 100 } });
    const deep = (n: number): unknown => (n ? [deep(n - 1)] : 1);
    const cases: [unknown, number][] = [
      ['nonsense', 4004], ['null', 4004], ['[1]', 0], [Buffer.from([1, 2, 3]), 4004], [`"${'x'.repeat(5000)}"`, 1009], [{ t: 'join', room: 'again' }, 4004],
      [{ t: 'set', p: [1] }, 4004], [{ t: 'set', p: 'x' }, 4004], [{ t: 'set', p: { 'a b': 1 } }, 4004], [{ t: 'set', p: { '1a': 1 } }, 4004], ['{"t":"set","p":{"__proto__":1}}', 4004],
      [{ t: 'set', p: { a: 'x'.repeat(3600) } }, 4004], [{ t: 'set', p: { a: deep(9) } }, 4004], [{ t: 'set', p: Object.fromEntries(Array.from({ length: 40 }, (_, i) => [`k${i}`, i])) }, 4004],
      [{ t: 'set', p: { a: '\u20ac'.repeat(1300) } }, 4004],                    // counted in bytes, not letters
      [{ t: 'unknown' }, 0], [{ t: 'set' }, 0], [{ t: 'set', x: 'a' }, 0], [{ t: 'ping', c: 'x' }, 0], [{ t: 'ack', q: 1e99 }, 0], [{ t: 'ack', q: -5 }, 0],
    ];
    await Promise.all(cases.map(async ([m, code], i) => {
      const c = raw(port);
      await c.join(`r${i}`, { p: { ok: 1 } });
      c.say(m);
      if (code) await until(() => c.closed); else await wait(100);
      expect([m, c.closed]).toEqual([m, code]);
    }));
    const silent = raw(port), fast = raw(port);
    await fast.join('fast');
    for (let i = 0; i < 500; i++) fast.say({ t: 'ping', c: i });
    await until(() => fast.closed && silent.closed);
    expect([fast.closed, silent.closed]).toEqual([4008, 4004]);
    expect(stats().players).toBeGreaterThan(0);
    expect(({} as Record<string, unknown>).ok).toBeUndefined();
  });

  it('does not queue old news for slow clients, and lets go of dead ones', { timeout: LIMIT }, async () => {
    const { port, stats } = await serve({ limits: { lag: 300, stuck: 2500, hold: 200 } });
    const a = raw(port), slow = raw(port, { polite: false }), dead = raw(port, { polite: false }), fine = raw(port);
    const me = await a.join('x');
    for (const c of [slow, dead, fine]) await c.join('x');
    let i = 0;
    const talk = setInterval(() => a.say({ t: 'set', p: { i: ++i } }), 40);
    cleanup.push(() => clearInterval(talk));
    await wait(1200);
    const told = slow.of('peers').length;
    expect(told).toBeLessThan(16);                                               // it was given up on after 300 ms without an answer
    expect(slow.of('ask')).toHaveLength(1);
    expect(fine.of('peers').length).toBeGreaterThan(20);
    slow.say({ t: 'ack', q: slow.got.at(-1).q });
    await until(() => slow.of('room').length === 2);
    expect(slow.of('room')[1].p[me.id].i).toBeGreaterThanOrEqual(i - 2);          // the present, not the backlog
    slow.ws.on('message', () => slow.say({ t: 'ack', q: slow.got.at(-1).q }));
    await until(() => dead.closed, 6000);
    await until(() => stats().players === 3);
    expect([slow.closed, fine.closed]).toEqual([0, 0]);
  });

  it('counts people behind a proxy one by one, but believes only the proxy', { timeout: LIMIT }, async () => {
    const open = async (port: number, from: string) => { const c = raw(port, { headers: { 'X-Forwarded-For': from } }); await until(() => c.got.length); await wait(20); return c.of('no').length === 0; };
    const behind = (await serve({ trustProxy: 1, limits: { perAddress: 1 } })).port;
    expect(await open(behind, '1.1.1.1')).toBe(true);
    expect(await open(behind, '2.2.2.2')).toBe(true);
    expect(await open(behind, '9.9.9.9, 1.1.1.1')).toBe(false);                   // the first entry is what the client claims
    expect(await open(behind, '2001:db8:1:2:aaaa::1')).toBe(true);
    expect(await open(behind, '2001:db8:1:2:bbbb::2')).toBe(false);               // same home line
    expect(await open(behind, '2001:db8:1:ff03::2')).toBe(false);
    expect(await open(behind, '2001:db8:2:3::2')).toBe(true);
    const bare = (await serve({ limits: { perAddress: 1 } })).port;
    expect(await open(bare, '1.1.1.1')).toBe(true);
    expect(await open(bare, '2.2.2.2')).toBe(false);
  });

  it('sends visitors on who came to Cloudflare without https, and nobody else', { timeout: LIMIT }, async () => {
    const ask = async (port: number, scheme?: string) => {
      const headers = { Host: 'ride.example.com:8080', ...(scheme && { 'CF-Visitor': `{"scheme":"${scheme}"}`, 'X-Forwarded-For': '1.1.1.1' }) };
      const [res] = await once(httpGet({ port, host: '127.0.0.1', path: '/health?room=amber-gull-42', headers }), 'response') as [IncomingMessage]; res.resume();
      return [res.statusCode, res.headers.location];
    };
    const behind = (await serve({ trustProxy: 1 })).port, bare = (await serve()).port;
    expect(await ask(behind, 'http')).toEqual([308, 'https://ride.example.com/health?room=amber-gull-42']);
    expect(await ask(behind, 'https')).toEqual([200, undefined]);
    expect(await ask(behind)).toEqual([200, undefined]);
    expect(await ask(bare, 'http')).toEqual([200, undefined]);                    // without a proxy anybody could claim it
  });

  it('takes rooms only on /ws, and no storms', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { joinBurst: 3, joinRate: 0.001 } });
    const status = (path: string) => new Promise<number>((done) => {
      const ws = new Client(`ws://127.0.0.1:${port}${path}`);
      ws.on('error', () => {}); ws.on('open', () => { done(101); ws.terminate(); });
      ws.on('unexpected-response', (_, res) => { done(res.statusCode!); res.destroy(); });
    });
    expect(await status('/other')).toBe(404);
    expect([await status('/ws'), await status('/ws?x=1'), await status('/ws'), await status('/ws')]).toEqual([101, 101, 101, 429]);
  });

  it('lists open rooms, and only while somebody hosts them', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { listFor: 100, silent: 600, listed: 3 } }), get = async (o?: RequestInit) => fetch(`http://127.0.0.1:${port}/rooms`, o);
    const rooms = async () => { await wait(110); return (await (await get()).json()).rooms; };
    const host = (o: object = {}) => ({ v: 2, n: 'Ann', h: 1, r: { p: 'lobby', o: true, m: 1, n: 1 }, ...o });
    expect(await rooms()).toEqual([]);
    const a = raw(port), b = raw(port), c = raw(port);
    await a.join('amber', { p: host() }); await b.join('amber', { p: { v: 2, n: 'Bo' } }); await c.join('closed', { p: host({ r: { p: 'lobby', o: false } }) });
    expect(await rooms()).toEqual([{ v: 2, code: 'amber', host: 'Ann', riders: 2, mode: 1, time: 1, phase: 'lobby' }]);
    b.say({ t: 'set', p: { h: 2, r: { p: 'racing', o: true } } });             // Bo has taken over
    await until(() => a.of('peers').length);
    expect(await rooms()).toMatchObject([{ host: 'Bo', mode: 0, phase: 'racing' }]);
    b.ws.terminate();
    a.say({ t: 'set', p: {}, x: ['h', 'r'] });
    await wait(50);
    expect(await rooms()).toEqual([]);                                         // Ann is there, but hosts nothing any more
    a.say({ t: 'set', p: host({ h: 3 }) });
    await wait(50);
    expect(await rooms()).toMatchObject([{ host: 'Ann', riders: 1 }]);
    await wait(700);
    expect(await rooms()).toEqual([]);                                         // and not a word for a while
    // Whatever a host says stays small and harmless, the list short, and it is only for reading.
    for (const [i, r] of [5, null, [], { o: true, p: { x: 1 }, m: 'x' }, { o: true }, { o: true }, { o: true }].entries()) await raw(port).join(`x${i}`, { p: host({ r, n: i === 3 ? 'x'.repeat(2000) : { a: 1 }, v: 'x' }) });
    const list = await rooms();
    expect(list).toHaveLength(3);
    expect(list[0]).toEqual({ v: 0, code: 'x3', host: 'x'.repeat(64), riders: 1, mode: 0, time: 0, phase: 'lobby' });
    expect((await get({ method: 'POST' })).status).toBe(405);
    const r = await get();
    expect([r.headers.get('content-type'), r.headers.get('access-control-allow-origin'), r.headers.get('cache-control')]).toEqual(['application/json', '*', 'no-store']);
  });

  it('stays up and keeps its list whatever people say about themselves', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { listFor: 0, joinBurst: 1000, perAddress: 1000, silent: 60000 } });
    const honest = raw(port), said = { h: 1, v: 2, n: 'Mira', r: { o: true, m: 0, n: 0, p: 'lobby' } }; await honest.join('honest', { p: said });
    const odd: unknown[] = [{ toString: 1, valueOf: 1 }, { toJSON: 1, length: -1 }, [], [[1]], {}, null, true, '', '9', 1e308, -1, 0.5, 'x'.repeat(300)];
    const lies = odd.flatMap((x) => [{ h: x }, { v: x }, { n: x }, { r: x }, { r: { o: x } }, { r: { o: true, m: x, n: x, p: x } }]);
    const people = await Promise.all(lies.map(async (lie, i) => { const c = raw(port); await c.join(`odd-${i}`, { p: { ...said, ...lie } }); return c; }));
    const list = async () => { const r = await fetch(`http://127.0.0.1:${port}/rooms`); expect(r.status).toBe(200); return (await r.json()).rooms; };
    for (const row of await list()) expect(row).toEqual({ v: expect.any(Number), code: expect.any(String), host: expect.any(String), riders: 1, mode: expect.any(Number), time: expect.any(Number), phase: 'lobby' });
    expect((await list()).filter((r: any) => r.code === 'honest')).toEqual([{ v: 2, code: 'honest', host: 'Mira', riders: 1, mode: 0, time: 0, phase: 'lobby' }]);
    for (const [i, c] of people.entries()) c.say({ t: 'set', p: lies[(i + 7) % lies.length], x: odd[i % odd.length] });      // and later on in the same way
    await wait(100); await list();
    for (const [i, x] of odd.entries()) for (const m of [{ t: x }, { t: 'join', room: x, id: x, key: x, p: x }, { t: 'set', p: x, x }, { t: 'ping', c: x, q: x }]) people[i].say(m);
    await wait(100); await list();
    expect(honest.closed).toBe(0);
  });

  it('makes the list once a second, however many ask', { timeout: LIMIT }, async () => {
    const { port } = await serve(), get = async () => (await (await fetch(`http://127.0.0.1:${port}/rooms`)).json()).rooms.length;
    expect(await get()).toBe(0);
    await raw(port).join('amber', { p: { v: 2, h: 1, r: { p: 'lobby', o: true } } });
    expect(await get()).toBe(0);
    await wait(1050);
    expect(await get()).toBe(1);
  });

  it('tells how it is, and closes in good order', { timeout: LIMIT }, async () => {
    const s = await serve(), a = raw(s.port), undecided = raw(s.port), deaf = raw(s.port);
    await a.join('x');
    await until(() => undecided.got.length && deaf.got.length);
    deaf.ws.pause();                                                            // will not even answer the goodbye
    const health = await fetch(`http://127.0.0.1:${s.port}/health`);
    expect(health.headers.get('content-type')).toBe('application/json');
    expect(await health.json()).toEqual({ ok: true, seconds: expect.any(Number), rooms: 1, players: 1 });
    const begun = Date.now();
    await Promise.all([s.close(), s.close()]);
    expect(Date.now() - begun).toBeLessThan(1500);
    await until(() => a.closed);
    expect([a.closed, undecided.closed]).toEqual([1012, 1012]);
    expect(await probeServer(way(s.port))).toBe(false);
  });
});

describe('our own client on that server', () => {
  it('knows if there is a server', { timeout: LIMIT }, async () => {
    const { port } = await serve(), web = await wire(port), mute = createServer(() => {});
    await new Promise<void>((done) => { mute.listen(0, '127.0.0.1', done); });
    cleanup.push(() => mute.close());
    expect(await probeServer(way(port))).toBe(true);
    web.plug(false);
    expect(await probeServer(way(web.port))).toBe(false);
    const begun = Date.now();
    expect(await probeServer(way((mute.address() as AddressInfo).port), 300)).toBe(false);      // answers, but never says a word
    expect(Date.now() - begun).toBeLessThan(600);
    await expect(createServerTransport(way(web.port)).open('x')).rejects.toThrow('does not answer');
  });
  it('is patient with a device that stands still while it draws its first pictures: the answer has long been there', { timeout: LIMIT }, async () => {
    const { port } = await serve(), still = (ms: number) => { const end = Date.now() + ms; while (Date.now() < end); };
    const answer = probeServer(way(port), 600); still(1500); expect(await answer).toBe(true);
    const room = createServerTransport(way(port)).open('slow'); still(6300); const link = await room; expect(link.peers().size).toBeGreaterThanOrEqual(0); await link.close();
  });

  it('comes back under the same id after a cut, unnoticed by the others', { timeout: LIMIT }, async () => {
    const { port } = await serve(), web = await wire(port), a = await link(port, 'x'), b = await link(web.port, 'x');
    const told: string[] = [], line: boolean[] = [], id = b.selfId;
    a.onPeers((c) => told.push(...c.joined.map(() => 'joined'), ...c.left.map(() => 'left')));
    b.onConnection((on) => line.push(on));
    a.set({ n: 'Ann', x: 1 }); b.set({ n: 'Bo' });
    await until(() => a.peers().get(id)?.n === 'Bo' && b.peers().get(a.selfId)?.n === 'Ann');
    web.plug(false);
    await until(() => !b.connected());
    a.set({ n: 'Ann', y: 2 }); b.set({ n: 'Bob' });
    await wait(700);
    web.plug(true);
    await until(() => b.connected());
    expect(b.selfId).toBe(id);
    await until(() => a.peers().get(id)?.n === 'Bob');
    expect(b.peers().get(a.selfId)).toEqual({ n: 'Ann', y: 2 });                  // x went away meanwhile
    expect(line).toEqual([false, true]);
    expect(told.filter((t) => t === 'left')).toEqual([]);
  });

  it('comes back after a restart of the server, with everybody else', { timeout: LIMIT }, async () => {
    const first = await serve(), { port } = first, links = [await link(port, 'x'), await link(port, 'x'), await link(port, 'x')], ids = links.map((l) => l.selfId);
    links.forEach((l, i) => l.set({ i }));
    await until(() => links.every((l) => [...l.peers().values()].filter((p) => p.i !== undefined).length === 2));
    await first.close();
    await until(() => links.every((l) => !l.connected()));
    await serve({ port });
    await until(() => links.every((l) => l.connected() && l.peers().size === 2), 6000);
    expect(links.map((l) => l.selfId)).toEqual(ids);
    expect(links[0].peers().get(ids[2])).toEqual({ i: 2 });
  });

  it('notices a line that went dead without a word', { timeout: LIMIT }, async () => {
    const { port } = await serve(), web = await wire(port);
    // Its time runs ten times as fast, so that seven seconds of silence are soon over.
    const env = { now: () => performance.now() * 10, after: (ms: number, fn: () => void) => { const id = setTimeout(fn, ms / 10); return () => clearTimeout(id); }, every: () => () => {}, random: Math.random };
    const l = await link(web.port, 'x', { env });
    let n = 0;
    const beat = setInterval(() => l.set({ n: ++n }), 40);
    cleanup.push(() => clearInterval(beat));
    await wait(1200);
    expect(l.connected()).toBe(true);
    web.kill(true);
    await until(() => !l.connected(), 3000);
    web.kill(false);
    await until(() => l.connected(), 5000);
  });

  it('gives up with the sentence of the server', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { perRoom: 1 } });
    await link(port, 'x');
    await expect(createServerTransport(way(port)).open('x')).rejects.toThrow('This room is full.');
  });

  it('measures the way to the server', { timeout: LIMIT }, async () => {
    const { port } = await serve(), web = await wire(port, 30), l = await link(web.port, 'x');
    expect(l.latency!()).toBe(-1);
    l.set({}); await until(() => l.latency!() >= 0);
    expect(l.latency!()).toBeGreaterThan(55);
    expect(l.latency!()).toBeLessThan(110);
  });
});

describe('a game over real connections', () => {
  const player = async (port: number, name: string, o: MultiplayerOptions = {}) => {
    const to = way(port), mp = createMultiplayer({ ...(through.app ? { transport: createServerTransport(to) } : { server: to.url }), countdownMs: 1500, ...o }), notices: string[] = [];
    mp.on('notice', (t) => notices.push(t));
    cleanup.push(() => mp.leave());
    await mp.join('amber-gull-42', { name, look: LOOK });
    return { mp, name, notices };
  };

  it('starts together, survives a cut and ends for all', { timeout: LIMIT }, async () => {
    const { port } = await serve(), wires = [await wire(port, 5), await wire(port, 25), await wire(port, 60)];
    const people: Awaited<ReturnType<typeof player>>[] = [];
    for (const [i, name] of ['Ann', 'Bo', 'Cy'].entries()) people.push(await player(wires[i].port, name));
    const [ann, bo, cy] = people;
    await until(() => people.every((p) => p.mp.players.size === 3 && [...p.mp.players.values()].some((v) => v.isHost)));
    expect(people.map((p) => p.mp.isHost)).toEqual([true, false, false]);
    expect(ann.mp.kind).toBe('server');
    await wait(500);
    ann.mp.startRace();
    const ride = setInterval(() => { for (const { mp } of people) if (mp.race.phase !== 'lobby') mp.sendState(weave(performance.now() - mp.race.startAt)); }, 16);
    cleanup.push(() => clearInterval(ride));
    await until(() => people.every((p) => p.mp.race.phase === 'racing'));
    // All three live in this process and share its clock, so their ideas of the start can be compared directly.
    const starts = people.map((p) => p.mp.race.startAt), spread = Math.max(...starts) - Math.min(...starts);
    console.log(`[server] three riders 10, 50 and 120 ms from the server start within ${spread.toFixed(1)} ms`);
    expect(spread).toBeLessThan(25);
    wires[1].plug(false);
    await until(() => bo.mp.status === 'reconnecting');
    await wait(300);
    wires[1].plug(true);
    await until(() => bo.mp.status === 'online');
    await wait(1500);
    expect(bo.notices).toEqual(['Connection lost. Trying to get back in.', 'Back in the room.']);
    const out = blank(), off: number[] = [];
    for (let i = 0; i < 40; i++) {
      for (const viewer of people) for (const p of people) {
        if (p === viewer) continue;
        const s = viewer.mp.sample(p.mp.selfId, performance.now(), out);
        expect(s).not.toBeNull();
        const real = weave(s!.t);
        off.push(100 * Math.hypot(s!.x - real.x, s!.z - real.z));
      }
      await wait(16);
    }
    off.sort((a, b) => a - b);
    console.log(`[server] off the line ${off[off.length >> 1].toFixed(1)} cm in the middle, ${off.at(-1)!.toFixed(1)} cm at worst of ${off.length}`);
    expect(off[off.length >> 1]).toBeLessThan(3);
    people.forEach((p, i) => p.mp.finish(3000 + i));
    await until(() => people.every((p) => p.mp.race.phase === 'results'));
    for (const p of people) expect([...p.mp.players.values()].map((v) => v.finishMs)).toEqual([3000, 3001, 3002]);
    expect([ann, cy].flatMap((p) => p.notices)).toEqual([]);
  });

  it('is found by strangers when it is open, and brings hits and actions to everybody', { timeout: LIMIT }, async () => {
    const { port } = await serve(), make = () => { const mp = createMultiplayer({ transport: createServerTransport(way(port)), countdownMs: 1000 }); cleanup.push(() => mp.leave()); return mp; };
    const ann = make(), bo = make(), eve = make();
    expect(await eve.openRooms()).toEqual([]);
    await ann.join('amber-gull-42', { name: 'Ann', look: LOOK }); await bo.join('amber-gull-42', { name: 'Bo', look: LOOK });
    await until(() => ann.isHost && bo.players.size === 2);
    ann.setSettings({ open: true, mode: 1, bots: 4 });
    await wait(1200);
    expect(await eve.openRooms()).toEqual([{ code: 'amber-gull-42', host: 'Ann', riders: 2, mode: 1, time: 0, phase: 'lobby' }]);
    const seen: number[] = [];
    ann.on('action', (p, a) => { expect(p.name).toBe('Bo'); seen.push(a.n); });
    ann.startRace();
    await until(() => bo.race.phase === 'racing');
    for (let i = 0; i < 6; i++) { bo.act({ kind: 2, t: 100 + i, target: 'bot1', a: 500, b: 1 }); await wait(40); }
    bo.knock({ bot: 1, t: 50, hits: 1 });
    await until(() => seen.length === 6 && ann.race.knocks.length === 1 && bo.race.knocks.length === 1);
    expect(seen).toEqual([1, 2, 3, 4, 5, 6]);
    await ann.leave(); await bo.leave();
    await wait(1050);
    expect(await eve.openRooms()).toEqual([]);
  });

  it('goes on when the server is restarted', { timeout: LIMIT }, async () => {
    const first = await serve(), { port } = first, people = [await player(port, 'Ann'), await player(port, 'Bo')], left: string[] = [];
    for (const { mp } of people) mp.on('left', (p) => left.push(p.name));
    await until(() => people.every((p) => p.mp.players.size === 2) && people[0].mp.isHost);
    people[0].mp.startRace();
    const ride = setInterval(() => { for (const { mp } of people) if (mp.race.phase !== 'lobby') mp.sendState(weave(performance.now() - mp.race.startAt)); }, 16);
    cleanup.push(() => clearInterval(ride));
    await until(() => people.every((p) => p.mp.race.phase === 'racing'));
    const ids = people.map((p) => p.mp.selfId), race = people[0].mp.race;
    await first.close();
    await until(() => people.every((p) => p.mp.status === 'reconnecting'));
    await wait(1000);
    await serve({ port });
    await until(() => people.every((p) => p.mp.status === 'online'), 6000);
    await wait(1500);
    expect(people.map((p) => p.mp.selfId)).toEqual(ids);
    expect(people.map((p) => p.mp.isHost)).toEqual([true, false]);
    for (const p of people) { expect(p.mp.players.size).toBe(2); expect(p.mp.race).toMatchObject({ id: race.id, phase: 'racing', entrants: race.entrants }); }
    expect(people[1].mp.sample(ids[0], performance.now(), blank())!.s).toBeGreaterThan(50);
    expect(left).toEqual([]);
  });

  it('works for a full room', { timeout: LIMIT }, async () => {
    const { port } = await serve(), people: Awaited<ReturnType<typeof player>>[] = [];
    for (let i = 0; i < 16; i++) people.push(await player(port, `P${i}`));
    await until(() => people.every((p) => p.mp.players.size === 16));
    await expect(player(port, 'Late')).rejects.toThrow('This room is full.');
    people[0].mp.startRace();
    const ride = setInterval(() => { for (const { mp } of people) mp.sendState(weave(performance.now() - mp.race.startAt)); }, 16);
    cleanup.push(() => clearInterval(ride));
    await until(() => people.every((p) => p.mp.race.phase === 'racing'));
    await wait(1000);
    const starts = people.map((p) => p.mp.race.startAt);
    expect(Math.max(...starts) - Math.min(...starts)).toBeLessThan(25);
    for (const p of people) { expect(p.mp.race.entrants).toHaveLength(16); expect([...p.mp.players.values()].every((v) => v.status === 'riding')).toBe(true); }
    expect(people[3].mp.sample(people[9].mp.selfId, performance.now(), blank())).not.toBeNull();
  });
});

describe.skipIf(JAVA || through.app)('the program', () => {
  const run = (env: Record<string, string>) => {
    const child = spawn(process.execPath, ['server/index.mjs'], { env: { PATH: process.env.PATH, ...env }, stdio: ['ignore', 'pipe', 'pipe'] });
    let text = '';
    child.stdout.on('data', (d) => { text += d; }); child.stderr.on('data', (d) => { text += d; });
    cleanup.push(() => child.kill('SIGKILL'));
    return { child, said: () => text };
  };

  it('starts, says where it is and stops when asked to', { timeout: LIMIT }, async () => {
    const { child, said } = run({ PORT: '0', HOST: '127.0.0.1' });
    await until(() => /localhost:\d+/.test(said()), 8000);
    const port = Number(/localhost:(\d+)/.exec(said())![1]), c = raw(port);
    expect(await c.join('x')).toBeTruthy();
    child.kill('SIGTERM');
    const [code] = await once(child, 'exit');
    expect(code).toBe(0);
    expect(c.closed).toBe(1012);
  });

  it('explains a port that is taken', { timeout: LIMIT }, async () => {
    const { port } = await serve(), { child, said } = run({ PORT: String(port), HOST: '127.0.0.1' });
    const [code] = await once(child, 'exit');
    expect([code, said().trim()]).toEqual([1, `Port ${port} is taken. Set PORT to another one.`]);
  });
});
