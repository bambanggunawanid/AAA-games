/** The lines that the Android app opens for its page: once by themselves, and then under everything our own client does in server.test.ts. The phone is played by bridge.ts. */
import { createServer, type AddressInfo, type Socket } from 'node:net';
import { afterEach, describe, expect, it } from 'vitest';
import { WebSocketServer, type WebSocket as Peer } from 'ws';
import { createNative, openNative, type Native, type PhoneState } from '../../src/net/native-socket.ts';
import { createStandIn, through, type StandIn } from './bridge.ts';
import { JAVA, startServer } from './serve.ts';

const wait = (ms: number) => new Promise<void>((done) => { setTimeout(done, ms); });
const until = async (ok: () => unknown, ms = 5000) => { for (const end = Date.now() + ms; !ok();) { if (Date.now() > end) throw new Error(`waited in vain for ${ok}`); await wait(4); } };
const cleanup: (() => unknown)[] = [];
afterEach(async () => { for (const fn of cleanup.splice(0).reverse()) await fn(); });
const app = (o?: Parameters<typeof createStandIn>[0]): { phone: StandIn; native: Native; told: PhoneState[] } => { const phone = createStandIn(o), native = createNative(phone.port), told: PhoneState[] = []; native.onState((s) => told.push(s));
  cleanup.push(() => phone.stop()); return { phone, native, told }; };
/** A server without manners: says what the test wants. */
async function peer(hear: (ws: Peer, port: number) => void = () => {}) {
  const s = new WebSocketServer({ port: 0, host: '127.0.0.1', perMessageDeflate: false }), codes: number[] = []; await new Promise((done) => { s.once('listening', done); }); const { port } = s.address() as AddressInfo;
  s.on('connection', (ws) => { ws.on('close', (c) => codes.push(c)); ws.on('error', () => {}); hear(ws, port); }); cleanup.push(() => { for (const c of s.clients) c.terminate(); s.close(); });
    return { port, url: `ws://127.0.0.1:${port}/ws`, codes, clients: s.clients };
}

describe('a line that the app opens', () => {
  it('looks like a WebSocket to the page', async () => {
    const { native: { WebSocket: Line } } = app(), seen: string[] = [], other = await peer((ws) => { ws.on('message', (d) => ws.send(`you said ${d}`)); ws.send('\u20ac \u{1f6f9} "quoted"\n'); });
    const ws = new Line(other.url); expect([ws.readyState, ws.url, Line.OPEN, ws.CLOSED]).toEqual([0, other.url, 1, 3]); expect(() => ws.send('too early')).toThrow('Still connecting');
    ws.onopen = () => { seen.push(`open ${ws.readyState}`); ws.send('one'); ws.send('two'); }; ws.onmessage = (e) => { seen.push(e.data); if (seen.length === 4) ws.close(4321, 'enough'); };
      ws.addEventListener('close', (e) => seen.push(`close ${e.code} ${e.wasClean} ${ws.readyState}`));
    await until(() => seen.length === 5); expect(seen).toEqual(['open 1', '\u20ac \u{1f6f9} "quoted"\n', 'you said one', 'you said two', 'close 4321 true 3']);
    await until(() => other.codes.length); expect(other.codes).toEqual([4321]); ws.send('into the void'); ws.close(); expect(() => ws.close(1001)).toThrow('not for pages');
  });

  it('tells when nobody is there, and when the other end goes', async () => {
    const { native: { WebSocket: Line } } = app(), ends = async (url: string) => { const ws = new Line(url), seen: string[] = []; ws.onerror = () => seen.push('error'); ws.onclose = (e) => seen.push(`close ${e.code}`);
      await until(() => seen.includes('close 1006') || seen.at(-1)?.startsWith('close')); return seen; };
    const none = createServer(); await new Promise<void>((done) => { none.listen(0, '127.0.0.1', done); }); const { port } = none.address() as AddressInfo; await new Promise((done) => { none.close(done); });
    expect(await ends(`ws://127.0.0.1:${port}/ws`)).toEqual(['error', 'close 1006']);
    const web = createServer((s: Socket) => { s.on('error', () => {}); s.on('data', () => s.end('HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nhi')); }); await new Promise<void>((done) => { web.listen(0, '127.0.0.1', done); }); cleanup.push(() => web.close());
    expect(await ends(`ws://127.0.0.1:${(web.address() as AddressInfo).port}/ws`)).toEqual(['error', 'close 1006']);
    expect(await ends((await peer((ws) => ws.close(4003, 'full'))).url)).toEqual(['close 4003']); expect(await ends((await peer((ws) => ws.terminate())).url)).toEqual(['error', 'close 1006']);
  });

  it('leads only to the own network', async () => {
    const { native, phone, told } = app({ strict: true }), { port } = await startServer({ port: 0, host: '127.0.0.1', dist: '/nowhere', warm: false }).then((s) => { cleanup.push(() => s.close()); return s; });
    const code = (url: string) => new Promise<number>((done) => { new native.WebSocket(url).onclose = (e) => done(e.code); });
    for (const url of [`ws://127.0.0.1:${port}/ws`, `wss://127.0.0.1:${port}/ws`, `ws://localhost:${port}/ws`, 'ws://8.8.8.8:8787/ws', 'ws://example.com/ws', 'ws://192.168.1.300:8787/ws', 'ws://192.168.1.5:99999/ws',
      'ws://192.168.1.5.example.com/ws', 'ws://user@192.168.1.5:8787/ws', 'ws://192.168.1.5:8787/ws\r\nX: y', 'ws://0.0.0.0:8787/ws', 'ws://[::1]:8787/ws', 'ws://172.32.0.1:8787/ws', 'http://192.168.1.5/ws', 'file:///etc/passwd', ''])
      expect([url, await Promise.race([code(url), wait(1500)])]).toEqual([url, 1006]);
    for (const url of ['http://127.0.0.1:1/rooms', `http://127.0.0.1:${port}/rooms`, 'http://93.184.216.34/rooms', 'ws://192.168.1.5:8787/rooms', 'https://192.168.1.5/rooms']) expect([url, await native.ask(url)]).toEqual([url, null]);
    // The server on this phone is the one exception, and the page may end what it began before it stands.
    native.host('Mira'); await until(() => told.at(-1)?.port); const own = new native.WebSocket(`ws://127.0.0.1:${told.at(-1)!.port}/ws`), heard: string[] = []; own.onmessage = (e) => heard.push(e.data); await until(() => heard.length);
      expect(heard[0]).toContain('hello'); own.close();
    const far = new native.WebSocket('ws://192.168.77.77:8787/ws'); far.close(); expect(await new Promise((done) => { far.onclose = (e) => done(e.code); })).toBe(1006);
    expect(phone.wishes.filter((w) => w[0] === 'route').map((w) => w[1])).toEqual(JAVA ? ['192.168.77.77'] : []);
  });

  it('keeps order and pace, and never swallows more than the page can read', { timeout: 20000 }, async () => {
    const { native: { WebSocket: Line } } = app(), got: number[] = []; let stop = false, sent = 0;
    const other = await peer((ws) => { let n = 0; const go = () => { while (!stop && ws.bufferedAmount < 1 << 20) ws.send(`${n++} ${'x'.repeat(3000)}`); sent = n; if (!stop) setTimeout(go, 1); }; go(); });
    const ws = new Line(other.url); ws.onmessage = (e) => { got.push(parseInt(e.data)); };
    await until(() => got.length > 5000); stop = true; await until(() => got.length === sent, 10000); expect(got.every((n, i) => n === i)).toBe(true); ws.close();
  });

  it('knows how much still waits when the other end does not read', async () => {
    const { native: { WebSocket: Line } } = app(), sockets: Socket[] = [], deaf = new WebSocketServer({ port: 0, host: '127.0.0.1' }); await new Promise((done) => { deaf.once('listening', done); });
      cleanup.push(() => { for (const c of deaf.clients) c.terminate(); deaf.close(); });
    deaf.on('connection', (ws, q) => { ws.pause(); sockets.push(q.socket); }); const ws = new Line(`ws://127.0.0.1:${(deaf.address() as AddressInfo).port}/ws`); await until(() => ws.readyState === 1); expect(ws.bufferedAmount).toBe(0);
    for (let i = 0; i < 400 && !ws.bufferedAmount; i++) { ws.send('x'.repeat(50000)); await wait(2); } expect(ws.bufferedAmount).toBeGreaterThan(16384);
    for (const c of deaf.clients) c.resume(); await until(() => ws.bufferedAmount === 0); ws.close();
  });
});

describe('the phone around the page', () => {
  it('opens a server for friends, says so on the network, and ends it when nobody is left', { timeout: 15000 }, async () => {
    const { native, phone, told } = app(); native.host('Mira'); await until(() => told.at(-1)?.port); const { port, addresses } = native.state; expect(addresses).toEqual(['192.168.1.23']);
    expect(phone.wishes.find((w) => w[0] === 'announce')).toEqual(['announce', 'Mira', port]);
    const friend = new native.WebSocket(`ws://127.0.0.1:${port}/ws`); friend.onopen = () => friend.send('{"t":"join","room":"x","p":{"v":3,"n":"Mira","h":1,"r":{"o":true,"p":"lobby"}}}'); let id = '';
      friend.onmessage = (e) => { id ||= JSON.parse(e.data).id ?? ''; }; await until(() => id);
    native.leave(); await wait(2200); expect(JSON.parse((await native.ask(`http://127.0.0.1:${port}/rooms`))!.text)).toEqual({ rooms: [{ v: 3, code: 'x', host: 'Mira', riders: 1, mode: 0, time: 0, phase: 'lobby' }] });      // somebody is still in it
    const me = 'a'.repeat(16); expect(JSON.parse((await native.ask(`http://127.0.0.1:${port}/times`, JSON.stringify({ me, name: 'Mira', ms: 200000 })))!.text).times).toHaveLength(1);
      expect((await native.ask(`http://127.0.0.1:${port}/nothing`))!.status).toBe(404);
    friend.close(1000); await until(() => native.state.port === 0); expect(phone.wishes.at(-1)).toEqual(['announce', '', 0]); expect(await native.ask(`http://127.0.0.1:${port}/rooms`)).toBeNull();
  });

  it('is told about other phones, and takes nobody at his word', async () => {
    const { native, phone, told } = app(); phone.found([{ name: '<b>Teo</b>', at: '192.168.1.5:8787' }, { name: 'x'.repeat(500), at: '192.168.1.6:8788' }, { name: 'evil', at: 'evil.example.com:80' }, { name: 'evil', at: '192.168.1.7:8787/x' }]);
      await until(() => told.at(-1)?.found.length);
    expect(native.state.found.map((f) => [f.name.length, f.at])).toEqual([[10, '192.168.1.5:8787'], [64, '192.168.1.6:8788']]);
    phone.addresses([]); await until(() => native.state.addresses.length === 0); native.look(true); native.refresh(); await until(() => phone.wishes.some((w) => w[0] === 'look' && w[1] === true));
  });

  it('forgets the lines of a page that is loaded anew, but not the friends who ride over it', { timeout: 15000 }, async () => {
    const { native, phone, told } = app(), other = await peer(); native.host('Mira'); await until(() => told.at(-1)?.port); const { port } = native.state, ws = new native.WebSocket(other.url); await until(() => ws.readyState === 1);
    const raw = new (await import('ws')).WebSocket(`ws://127.0.0.1:${port}/ws`); cleanup.push(() => raw.terminate()); raw.on('message', (d) => { if (JSON.parse(String(d)).t === 'hello') raw.send('{"t":"join","room":"x"}'); }); await wait(200);
    const next = createNative(phone.again()); await until(() => other.codes.length); expect(other.codes).toEqual([1001]);                  // what a browser says when a window is closed
    await until(() => next.state.port); await wait(1500); expect(next.state.port).toBe(port); expect(raw.readyState).toBe(1); raw.close(1000); next.refresh(); await until(() => next.state.port === 0);
  });

  it('is not there in a browser, and is found in the app', async () => {
    const g = globalThis as any, was = [g.DusklineNearby, g.addEventListener, g.removeEventListener], page = new EventTarget(); cleanup.push(() => { [g.DusklineNearby, g.addEventListener, g.removeEventListener] = was; });
    expect(await openNative()).toBeNull(); g.addEventListener = page.addEventListener.bind(page); g.removeEventListener = page.removeEventListener.bind(page);
    const phone = createStandIn(); cleanup.push(() => phone.stop());
      g.DusklineNearby = { open: () => { setTimeout(() => page.dispatchEvent(Object.assign(new Event('message'), { data: 'something else', ports: [] })));
      setTimeout(() => page.dispatchEvent(Object.assign(new Event('message'), { data: 'duskline-nearby', ports: [phone.port] })), 5); } };
    const native = await openNative(); await until(() => native!.state.addresses.length); g.DusklineNearby = { open() {} }; expect(await openNative(50)).toBeNull();
  });
});

through.app = true;
await import('./server.test.ts');
