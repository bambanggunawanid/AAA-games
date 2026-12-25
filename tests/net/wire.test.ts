/** What lies under the rooms: requests and frames as they come over the wire, whole, in crumbs, broken and hostile. Both servers answer in the same way, see serve.ts. */
import { randomBytes } from 'node:crypto';
import { mkdtempSync, rmSync, truncateSync, writeFileSync } from 'node:fs';
import { connect, type Socket } from 'node:net';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, describe, expect, it } from 'vitest';
import { WebSocket as Client } from 'ws';
import { JAVA, phone, startServer, type ServerOptions } from './serve.ts';
import { prng } from './sim.ts';

const LIMIT = 15000, wait = (ms: number) => new Promise<void>((done) => { setTimeout(done, ms); });
const until = async (ok: () => unknown, ms = 4000) => { for (const end = Date.now() + ms; !ok();) { if (Date.now() > end) throw new Error(`waited in vain for ${ok}`); await wait(4); } };
const cleanup: (() => unknown)[] = [];
afterEach(async () => { for (const fn of cleanup.splice(0).reverse()) await fn(); });
const serve = async (o: ServerOptions = {}) => { const s = await startServer({ port: 0, host: '127.0.0.1', dist: '/nowhere', warm: false, ...o }); cleanup.push(() => s.close()); return s; };

/** A plain connection that keeps every byte. */
function tcp(port: number) {
  const s: Socket = connect(port, '127.0.0.1'), parts: Buffer[] = [], o = { s, ended: false, closed: false, get got() { return Buffer.concat(parts); }, text: () => Buffer.concat(parts).toString('latin1'), say: (d: string | Buffer) => { s.write(d); } };
  s.setNoDelay(true); s.on('data', (d) => parts.push(d as Buffer)); s.on('end', () => { o.ended = true; }); s.on('close', () => { o.closed = true; }); s.on('error', () => {}); cleanup.push(() => s.destroy());
  return o;
}
const HELLO = 'GET /ws HTTP/1.1\r\nHost: x\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n';
/** One frame as a client sends it. `head` changes the first byte, `length` lies about the size. */
function frame(op: number, data: Buffer | string = '', o: { fin?: boolean; mask?: boolean; bits?: number; length?: bigint } = {}): Buffer {
  const d = Buffer.from(data as string), n = d.length, key = randomBytes(4), m = o.mask === false ? 0 : 128, long = o.length !== undefined;
  const head = long || n > 65535 ? Buffer.alloc(10) : n > 125 ? Buffer.alloc(4) : Buffer.alloc(2);
  head[0] = (o.fin === false ? 0 : 128) | (o.bits ?? 0) | op; head[1] = m | (long || n > 65535 ? 127 : n > 125 ? 126 : n);
  if (head.length === 4) head.writeUInt16BE(n, 2); if (head.length === 10) head.writeBigUInt64BE(o.length ?? BigInt(n), 2);
  return Buffer.concat([head, m ? key : Buffer.alloc(0), m ? d.map((b, i) => b ^ key[i & 3]) : d]);
}
/** What the server has sent after the handshake. */
function frames(all: Buffer): { op: number; data: Buffer }[] {
  const out = []; let at = all.indexOf('\r\n\r\n') + 4;
  while (at >= 4 && at + 2 <= all.length) { let n = all[at + 1] & 127, head = 2; expect(all[at + 1] & 128).toBe(0); if (n === 126) { n = all.readUInt16BE(at + 2); head = 4; } if (at + head + n > all.length) break;
    out.push({ op: all[at] & 15, data: all.subarray(at + head, at + head + n) }); at += head + n; }
  return out;
}
const goodbye = (all: Buffer) => { const c = frames(all).find((f) => f.op === 8); return c ? (c.data.length ? c.data.readUInt16BE(0) : 1005) : 0; };
const code = (n: number, why: Buffer | string = '') => { const b = Buffer.alloc(2); b.writeUInt16BE(n); return Buffer.concat([b, Buffer.from(why as string)]); };

describe('frames', () => {
  it('that break the rules end the line with the right code', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { perAddress: 100, joinBurst: 200 } }), ping = '{"t":"ping","c":7}', bad = Buffer.from([0x22, 0xc3, 0x28, 0x22]);
    const cases: [string, Buffer | Buffer[], number][] = [
      ['not masked', frame(1, ping, { mask: false }), 1002], ['compressed, though nobody agreed to that', frame(1, ping, { bits: 0x40 }), 1002], ['a reserved bit', frame(1, ping, { bits: 0x20 }), 1002],
      ['kind 3', frame(3), 1002], ['kind 11', frame(11), 1002], ['goes on with nothing', frame(0, 'x'), 1002], ['begins in the middle of another one', [frame(1, '{', { fin: false }), frame(1, '}')], 1002],
      ['a ping in pieces', frame(9, 'a', { fin: false }), 1002], ['a long ping', frame(9, 'x'.repeat(126)), 1002], ['half a code', frame(8, 'x'), 1002],
      ['code 1005', frame(8, code(1005)), 1002], ['code 999', frame(8, code(999)), 1002], ['code 1006', frame(8, code(1006)), 1002], ['code 2999', frame(8, code(2999)), 1002], ['a reason that is no text', frame(8, code(1000, bad)), 1007],
      ['no text', frame(1, bad), 1007], ['cut letter', frame(1, Buffer.from('"\u20ac"').subarray(0, 3)), 1007],
      ['too long', frame(1, 'x'.repeat(4097)), 1009], ['says it is enormous', frame(1, '', { length: 1n << 40n }), 1009], ['says it is below zero', frame(1, '', { length: 1n << 63n }), 1009],
      ['too long in pieces', [frame(1, 'x'.repeat(4000), { fin: false }), frame(0, 'x'.repeat(97))], 1009], ['a picture', frame(2, 'x'), 4004],
      ['endless crumbs', [frame(1, '', { fin: false }), Buffer.concat(Array.from({ length: 17000 }, () => frame(0, '', { fin: false })))], 1008],
      ['a proper goodbye', frame(8, code(1000)), 1000], ['one with a reason', frame(8, code(4321, 'enough')), 4321], ['one without a word', frame(8), 1005],
    ];
    await Promise.all(cases.map(async ([what, say, want]) => {
      const c = tcp(port); c.say(HELLO); await until(() => frames(c.got).length);
      for (const f of [say].flat()) c.say(f);
      await until(() => goodbye(c.got)); expect([what, goodbye(c.got)]).toEqual([what, want]);
      if (want !== 4004) await until(() => c.ended || c.closed);                                  // told why, and then the server hangs up. After a rule of the game it waits for the goodbye of the other side
      expect(frames(c.got).filter((f) => f.op === 1).map((f) => String(f.data))).toEqual(['{"t":"hello","v":1}']);
    }));
  });

  it('may come in crumbs, in pieces with a ping in between, or all at once', { timeout: LIMIT }, async () => {
    const { port } = await serve(), said = (c: ReturnType<typeof tcp>) => frames(c.got).filter((f) => f.op === 1).map((f) => JSON.parse(String(f.data)));
    const crumbs = tcp(port); for (const b of Buffer.concat([Buffer.from(HELLO), frame(1, '{"t":"ping","c":1}')])) { crumbs.say(Buffer.from([b])); if (b % 16 === 0) await wait(1); }
    await until(() => said(crumbs).length === 2); expect(said(crumbs)[1]).toEqual({ t: 'pong', c: 1 });
    const pieces = tcp(port); pieces.say(Buffer.concat([Buffer.from(HELLO), frame(1, '{"t":"pi', { fin: false }), frame(9, 'still there?'), frame(0, '', { fin: false }), frame(0, 'ng","c":2}'), frame(1, '{"t":"ping","c":3}'),
      frame(1, '{"t":"join","room":"x"}')]));
    await until(() => said(pieces).length === 4); expect(said(pieces).map((m) => m.c ?? m.t)).toEqual(['hello', 2, 3, 'room']); expect(frames(pieces.got).filter((f) => f.op === 10).map((f) => String(f.data))).toEqual(['still there?']);
    const long = tcp(port), text = `{"t":"set","p":{"a":"${'\u20ac'.repeat(1100)}"}}`; long.say(HELLO); long.say(frame(1, '{"t":"join","room":"x"}')); long.say(frame(1, text));
    await until(() => said(pieces).some((m) => Object.values<any>(m.p ?? {}).some((p) => p.a?.length === 1100)));
  });

  it('say "ping" back only as long as somebody listens', { timeout: LIMIT }, async () => {
    const { port, stats } = await serve(), c = tcp(port); c.say(HELLO); c.say(frame(1, '{"t":"join","room":"x"}')); await until(() => stats().players === 1);
    c.s.pause(); const storm = Buffer.concat(Array.from({ length: 200 }, () => frame(9, 'x'.repeat(100)))); let sent = 0;
    // Sooner or later it has had enough of the storm, or no longer takes it in. In no case it answers into the void for ever.
    for (; sent < 4000 && !c.closed && !c.s.destroyed; sent++) { if (!c.s.write(storm)) { await Promise.race([new Promise((done) => { c.s.once('drain', done); }), wait(300)]); if (c.s.writableNeedDrain) break; } }
    c.s.resume(); await until(() => c.closed || c.ended || sent < 4000, 6000);
    const other = tcp(port); other.say(HELLO); await until(() => frames(other.got).length);          // and everybody else is served as before
  });
});

describe('requests', () => {
  const ask = async (port: number, text: string | Buffer, ms = 4000) => { const c = tcp(port); c.say(text); await until(() => c.ended || c.closed, ms); return c.text(); };
  const status = (answer: string) => [...answer.matchAll(/(?:^|\n|[^\r\n])HTTP\/1\.1 (\d+)/g)].map((m) => Number(m[1]));

  it('that are none are turned away, and the line ends', { timeout: LIMIT }, async () => {
    const { port } = await serve();
    for (const [what, text, want] of [
      ['nonsense', 'hello there\r\n\r\n', 400], ['a wrong version', 'GET / HTTP/7.1\r\nHost: x\r\n\r\n', 400], ['no host', 'GET /health HTTP/1.1\r\n\r\n', 400], ['a header without a name', 'GET /health HTTP/1.1\r\nHost: x\r\n: y\r\n\r\n', 400],
      ['a gap before the colon', 'GET /health HTTP/1.1\r\nHost: x\r\nA : y\r\n\r\n', 400], ['two lengths', 'POST /times HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nContent-Length: 3\r\n\r\n{}', 400],
      ['a length that is none', 'POST /times HTTP/1.1\r\nHost: x\r\nContent-Length: -2\r\n\r\n{}', 400],
      ['a length and chunks', 'POST /times HTTP/1.1\r\nHost: x\r\nContent-Length: 2\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n', 400], ['a control character', 'GET /health HTTP/1.1\r\nHost: x\r\nA: b\u0001c\r\n\r\n', 400],
      ['far too long', `GET /health HTTP/1.1\r\nHost: x\r\nA: ${'x'.repeat(20000)}\r\n\r\n`, 431],
      ['a handshake without a key', HELLO.replace(/Sec-WebSocket-Key.*\r\n/, ''), 400], ['one with a bad key', HELLO.replace('dGhlIHNhbXBsZSBub25jZQ==', 'short'), 400], ['one of an old version', HELLO.replace('Version: 13', 'Version: 7'), 400],
      ['one to another place', HELLO.replace('/ws', '/rooms'), 404],
    ] as const) expect([what, status(await ask(port, text))]).toEqual([what, [want]]);
    expect(await (await fetch(`http://127.0.0.1:${port}/health`)).json()).toMatchObject({ ok: true });
  });

  it('come one after the other on one line, and each gets its own answer', { timeout: LIMIT }, async () => {
    const { port } = await serve(), get = (path: string, more = '', method = 'GET') => `${method} ${path} HTTP/1.1\r\nHost: x\r\n${more}\r\n`, last = 'Connection: close\r\n';
    const row = await ask(port, get('/health') + get('/rooms') + get('/nothing') + get('/rooms', '', 'HEAD') + get('/times?me=x', last));
    expect(status(row)).toEqual([200, 200, 404, 200, 200]); expect(row.match(/\{"rooms":\[\]\}/g)).toHaveLength(1);           // HEAD names the size and sends nothing
    expect(status(await ask(port, 'GET /health HTTP/1.0\r\n\r\n'))).toEqual([200]);
    const time = JSON.stringify({ me: 'a'.repeat(16), name: 'Mira', ms: 200000 }), half = time.length >> 1, hex = (n: number) => n.toString(16);
    const chunks = `${hex(half)}\r\n${time.slice(0, half)}\r\n${hex(time.length - half)};x=y\r\n${time.slice(half)}\r\n0\r\n\r\n`;
    const posts = await ask(port, get('/times', `Content-Length: ${time.length}\r\n`, 'POST') + time + get('/times', `${last}Transfer-Encoding: chunked\r\n`, 'POST') + chunks);
    expect(status(posts)).toEqual([200, 200]); expect(posts.match(/"id":"me","name":"Mira","ms":200000/g)).toHaveLength(2);
    // What somebody brings along uninvited is never taken for the next request.
    const hidden = await ask(port, `POST /rooms HTTP/1.1\r\nHost: x\r\nContent-Length: ${get('/health').length}\r\n\r\n${get('/health')}${get('/rooms', last)}`);
    expect(status(hidden)[0]).toBe(405); expect(hidden).not.toContain('"seconds"');
  });

  it('that dawdle or hang about do not keep others waiting', { timeout: 30000 }, async () => {
    const { port } = await serve(), slow = Array.from({ length: 40 }, () => tcp(port)); for (const s of slow) s.say('GET /health HTTP/1.1\r\nHost: x\r\nA: ');
    const drip = setInterval(() => { for (const s of slow) if (!s.closed) s.say('x'); }, 50); cleanup.push(() => clearInterval(drip));
    for (let i = 0; i < 10; i++) { const at = performance.now(); expect((await fetch(`http://127.0.0.1:${port}/health`)).status).toBe(200); expect(performance.now() - at).toBeLessThan(1500); }
    if (JAVA) await until(() => slow.every((s) => s.closed || s.ended), 20000);                    // a phone has fewer handles to give away than a computer
  });

  it('of somebody on a weak Wi-Fi bring him the end of a file too', { timeout: LIMIT }, async () => {
    // He stops reading for three seconds. Where the system keeps about 4 MB on the way, the last piece of one of these files still lies in the server then.
    const dist = mkdtempSync(join(tmpdir(), 'duskline-weak-')), sizes = Array.from({ length: 22 }, (_, i) => (3500 + i * 60) * 1024); cleanup.push(() => rmSync(dist, { recursive: true, force: true }));
    for (const n of sizes) { const f = join(dist, `${n}.webp`); writeFileSync(f, ''); truncateSync(f, n); }
    const { port } = await serve({ dist, limits: { perAddress: 60 } }), got = await Promise.all(sizes.map((n) => new Promise<number>((done) => {
      const s = connect(port, '127.0.0.1'); let sum = 0, head = 0; s.on('connect', () => s.write(`GET /${n}.webp HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n`)); s.on('error', () => {});
        s.on('close', () => done(sum - head)); cleanup.push(() => s.destroy());
      s.on('data', (d) => { if (!head) { head = d.indexOf('\r\n\r\n') + 4; s.pause(); setTimeout(() => s.resume(), 3000); } sum += d.length; });
    })));
    expect(got).toEqual(sizes);
  });

  it('of friends who still load the game when they close the page, or when the room ends, take nobody along', { timeout: LIMIT }, async () => {
    // A file inside the app that is closed under the hands of its reader is the end of the whole app, and so it is of Desk.java. The pieces come slowly here: somebody is reading nearly all the time.
    const dist = mkdtempSync(join(tmpdir(), 'duskline-gone-')), size = 30 << 20, big = join(dist, 'big.webp'); cleanup.push(() => rmSync(dist, { recursive: true, force: true })); writeFileSync(big, ''); truncateSync(big, size);
    const load = (port: number, hear: (s: Socket) => void) => new Promise<number>((done) => {
      const s = connect(port, '127.0.0.1'); let sum = 0; cleanup.push(() => s.destroy()); s.on('connect', () => { s.write('GET /big.webp HTTP/1.1\r\nHost: x\r\n\r\n'); hear(s); });
      s.on('data', (d) => { sum += d.length; }); s.on('error', () => {}); s.on('close', () => done(sum));
    });
    const { port } = await serve({ dist, slow: 2, limits: { perAddress: 60 } }), random = prng(3), alive = async () => expect((await fetch(`http://127.0.0.1:${port}/health`)).status).toBe(200);
    for (let i = 0; i < 6; i++) await Promise.all(Array.from({ length: 12 }, () => load(port, (s) => { s.pause(); setTimeout(() => s.resetAndDestroy(), random() * 300); }))); await alive();
    const ends = await startServer({ port: 0, host: '127.0.0.1', dist, slow: 200 }), late = load(ends.port, (s) => { s.on('data', () => { s.pause(); setTimeout(() => s.resume(), 20); }); });
    await wait(700); await ends.close(); expect(await late).toBeLessThan(size); await alive();
  });

  it('are answered only for as long as somebody reads the answers', { timeout: LIMIT }, async () => {
    const { port } = await serve(), c = tcp(port), megabyte = 'GET /health HTTP/1.1\r\nHost: x\r\n\r\n'.repeat(30000); let taken = 0; c.s.pause();
    for (let on = true; on && taken < 40;) on = await Promise.race([new Promise<boolean>((done) => { c.s.write(megabyte, () => { taken++; done(true); }); }), wait(1500).then(() => false)]);
    expect(taken).toBeLessThan(30);                                                                // the system itself takes in some ten; a million answers that nobody fetches would fill the memory of any phone
    const read = c.s.bytesRead; c.s.resume(); await until(() => c.s.bytesRead > read + 6e6); c.s.destroy(); expect((await fetch(`http://127.0.0.1:${port}/health`)).status).toBe(200);
  });
});

describe('a friend with bad intentions', () => {
  it('costs the others next to nothing', { timeout: 25000 }, async () => {
    const { port } = await serve({ limits: { joinBurst: 1000, perAddress: 200 } }), open = (room: string, hear: (m: any) => void) => new Promise<Client>((done) => {
      const ws = new Client(`ws://127.0.0.1:${port}/ws`); cleanup.push(() => ws.terminate()); ws.on('error', () => {});
      ws.on('message', (d) => { const m = JSON.parse(String(d)); if (m.t === 'hello') ws.send(JSON.stringify({ t: 'join', room })); else { if (m.q) ws.send(`{"t":"ack","q":${m.q}}`); if (m.t === 'room') done(ws); hear(m); } });
    });
    const late: number[] = [], ann = await open('honest', () => {}); await open('honest', (m) => { for (const p of Object.values<any>(m.p ?? {})) if (p.at) late.push(performance.now() - p.at); });
    const measure = async (count: number) => {
      late.length = 0; for (const end = performance.now() + 9000; late.length < count && performance.now() < end;) { ann.send(JSON.stringify({ t: 'set', p: { at: performance.now() } })); await wait(40); }
      late.sort((a, b) => a - b); return { n: late.length, mid: late[late.length >> 1], most: late[Math.floor(late.length * 0.9)], worst: late.at(-1)! };
    };
    await measure(10); const calm = await measure(30), random = prng(5);
    // Junk of every kind from forty lines at once, each opened again as soon as the server has had enough of it. It lies ready, or this computer would be busy with making it instead of with reading it.
    let on = true, thrown = 0; const junk = Array.from({ length: 40 }, (_, k) => [randomBytes(1 + random() * 900), Buffer.from('GET /health HTTP/1.1\r\nHost: x\r\n\r\n'.repeat(20)),
      Buffer.from(`GET /${'a/../'.repeat(400)} HTTP/1.1\r\nHost: x\r\nX: ${' \t'.repeat(3000)}y\r\n\r\n`),
      Buffer.concat([Buffer.from(HELLO), frame(1, '['.repeat(4000)), frame(1, `[${'5e-324,'.repeat(500)}1]`), frame(1, `{"t":"join","room":"evil","p":{"a":${'['.repeat(1000)}`)]),
      Buffer.concat([Buffer.from(HELLO), frame(1, '{"t":"join","room":"evil"}'), ...Array.from({ length: 200 }, (_, i) => frame(1, JSON.stringify({ t: 'set', p: { n: i, s: 'x'.repeat(3000) } })))])][k % 5]);
    const attack = async () => { while (on) { const c = tcp(port); c.say(junk[Math.floor(random() * junk.length)]); thrown++; for (let i = 0; i < 60 && on && !c.closed; i++) await wait(5); c.s.destroy(); } }, all = Array.from({ length: 40 }, attack);
    const storm = await measure(60); on = false; await Promise.all(all);
    const ms = (n: number) => n.toFixed(1), quiet = `a change arrives after ${ms(calm.mid)} ms, at worst ${ms(calm.worst)}`;
    console.log(`[${JAVA ? 'java' : 'node'}] ${quiet}; under ${thrown} lines of junk after ${ms(storm.mid)}, 90 % within ${ms(storm.most)}, at worst ${ms(storm.worst)}`);
    expect(storm.n).toBeGreaterThan(30); expect(storm.mid).toBeLessThan(100); expect(storm.most).toBeLessThan(600); expect(storm.worst).toBeLessThan(3000);           // this computer may have other work at the same time
    expect((await fetch(`http://127.0.0.1:${port}/health`)).status).toBe(200);
  });
});

describe.runIf(JAVA)('the two numbers of a server in Java, rooms and riders', () => {
  it('are always of the same moment, whoever reads them', { timeout: LIMIT }, async () => {
    const { port } = await serve({ limits: { joinBurst: 1e4, joinRate: 1e4 } }), read = new Promise<{ changes: number; torn: number }>((done) => phone().ask({ do: 'pairs', port, ms: 2000 }, (t) => { done(t as never); return false; }));
    const visit = (room: string) => new Promise<void>((done) => { const ws = new Client(`ws://127.0.0.1:${port}/ws`); cleanup.push(() => ws.terminate()); ws.on('error', () => {}); ws.on('close', () => done());
      ws.on('message', (d) => { const { t } = JSON.parse(String(d)); if (t === 'hello') ws.send(JSON.stringify({ t: 'join', room })); if (t === 'room') ws.close(1000); }); });
    let on = true; const all = ['a', 'b', 'a'].map(async (room) => { while (on) await visit(room); }), { changes, torn } = await read; on = false; await Promise.all(all); expect(changes).toBeGreaterThan(20); expect(torn).toBe(0);
  });
});

describe.runIf(JAVA)('JSON in Java', () => {
  it('means the same as in a browser', { timeout: LIMIT }, async () => {
    const d = phone(), there = (text: string) => new Promise<string | null>((done) => d.ask({ do: 'json', text }, (t) => { done(t.text); return false; })), here = (text: string) => { try { return JSON.stringify(JSON.parse(text)); } catch { return null; } };
    const random = prng(11), pick = <T,>(a: readonly T[]) => a[Math.floor(random() * a.length)];
    const texts = ['', ' ', '{}', '[]', ' { "a" : [ 1 , 2 ] } ', '{"a":1,"a":2}', '{"a":1,}', '[1,]', '[,1]', '{"a"}', '{a:1}', "{'a':1}", '01', '-', '-0', '0.0', '-0.0', '1.', '.5', '1e', '1e+', '1E5', '1e-7', '0.000001', '0.0000001', '1e21',
      '1e20', '123456789012345678', '9007199254740993', '1e999', '-1e999', '5e-324', '0.1', '0.30000000000000004', '3.141592653589793', '100', '1.50', '1.5e3', '12e-1', 'true', 'tru', 'truex', 'null', 'nul',
      '"', '"\\', '"\\u12', '"\\u12G4"', '"\\ud83d\\ude00"', '"\\ud83d"', '"\\ude00x"', '"\\x"', '"\t"', '"\\t\\n\\r\\b\\f\\/\\\\\\""', '"\u007f\u2028\u00e9\u20ac\u{1f600}"', '\ufeff{}', '{"__proto__":1,"constructor":2}', '[1 2]', '[1]]', '{"a":1}}',
      '[[[[[[]]]]]]', `${'['.repeat(3000)}${']'.repeat(3000)}`.slice(0, 5999), '\u00a01', '1\n', '1\u000b'];
    const some = <T,>(most: number, fn: () => T) => Array.from({ length: random() * most }, fn), kinds: ((deep: number) => unknown)[] = [
      () => pick([true, false, null]), () => Math.round(random() * 1e6) - 5e5, () => (random() - 0.5) * 10 ** Math.floor(random() * 60 - 30), () => Math.round(random() * 1e5) / 10 ** Math.floor(random() * 5),
      () => some(6, () => String.fromCharCode(pick([34, 92, 9, 10, 97, 8364, 0xd83d, 0xde00, 31, 127]))).join(''), () => pick(['', 'a', '\u{1f6f9}']),
      (deep) => some(5, () => value(deep - 1)), (deep) => Object.fromEntries(some(5, () => [pick(['a', 'b', 'c', 'x"y', '\n', 'z']), value(deep - 1)])),
    ];
    const value = (deep: number): unknown => kinds[Math.floor(random() * (deep ? 8 : 6))](deep);
    for (let i = 0; i < 3000; i++) { let t = JSON.stringify(value(4));
      if (i % 3 === 0 && t.length) { const at = Math.floor(random() * t.length); t = t.slice(0, at) + pick(['', ',', '"', '\\', '}', ']', '0', 'e', '-', ' ', '.', ':', '\u0000']) + t.slice(at + Math.floor(random() * 3)); } texts.push(t); }
    const got = await Promise.all(texts.map(there));
    // Letter by letter, but for two things: JavaScript puts names that are numbers first, and of the very smallest numbers 4.9e-324 and 5e-324 are the same one.
    for (const [i, t] of texts.entries()) if (t.length < 5000) expect([t, got[i] && /"\d+":|\de-3[12]\d/.test(got[i]!) ? here(got[i]!) : got[i]]).toEqual([t, here(t)]);
  });
});
