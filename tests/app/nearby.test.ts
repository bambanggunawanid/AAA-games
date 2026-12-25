/** Rooms on phones, as the app's page sees them: with a phone made of cardboard for the rules, and with the stand-ins of tests/net/bridge.ts for whole rides from phone to phone. */
import { afterEach, describe, expect, it, vi } from 'vitest';
import { cleanAddress, createNearby, isNear, type Nearby } from '../../src/app/nearby.ts';
import { openStore } from '../../src/app/store.ts';
import { createTimes, served } from '../../src/app/times.ts';
import { createMultiplayer } from '../../src/net/index.ts';
import { signal } from '../../src/net/link.ts';
import { createNative, type Native, type PhoneState } from '../../src/net/native-socket.ts';
import { PROTOCOL } from '../../src/net/protocol.ts';
import type { Multiplayer } from '../../src/net/types.ts';
import { inviteWords } from '../../src/ui/format.ts';
import { createStandIn, type StandIn } from '../net/bridge.ts';
import { startServer } from '../net/serve.ts';
import { LOOK, blank, weave } from '../net/sim.ts';

const wait = (ms: number) => new Promise<void>((done) => { setTimeout(done, ms); });
const until = async (ok: () => unknown, ms = 6000) => { for (const end = Date.now() + ms; !ok();) { if (Date.now() > end) throw new Error(`waited in vain for ${ok}`); await wait(5); } };
const cleanup: (() => unknown)[] = [];
afterEach(async () => { for (const fn of cleanup.splice(0).reverse()) await fn(); vi.unstubAllGlobals(); });

describe('an address that somebody types', () => {
  it('is understood in every form people paste it in', () => {
    for (const [raw, at, room] of [
      ['ride.example.com', 'ride.example.com', ''], [' https://Ride.Example.com/ ', 'ride.example.com', ''], ['wss://ride.example.com/ws', 'ride.example.com', ''], ['ride.example.com:8443', 'ride.example.com:8443', ''],
      ['example.com/games/duskline/index.html', 'example.com/games/duskline', ''],
      ['https://ride.example.com/?room=amber-gull-42', 'ride.example.com', 'amber-gull-42'], ['192.168.1.23', '192.168.1.23:8787', ''], ['http://192.168.1.23:8787/?room=amber-gull-42', '192.168.1.23:8787', 'amber-gull-42'],
      ['172.20.10.1:8788', '172.20.10.1:8788', ''], ['93.184.216.34', '93.184.216.34', ''], ['m\u00fcller.example', 'xn--mller-kva.example', ''],
    ] as const) expect([raw, cleanAddress(raw)]).toEqual([raw, { at, room }]);
    for (const raw of ['', ' ', 'localhost', 'hello', '[fe80::1]:8787', 'two words.com', 'ride.example.com/<script>', 'https://me:secret@ride.example.com', 'javascript:alert(1)', 'http://', '...', 'a.b-', 'x'.repeat(500), 7, null, undefined, {}])
      expect([raw, cleanAddress(raw)]).toEqual([raw, null]);
  });
  it('is known to lie in the own network or outside', () => {
    for (const at of ['192.168.1.23:8787', '10.0.0.1', '172.16.0.1:80', '172.31.255.1', '169.254.3.4', '[fe80::1234%wlan0]:8787', '[fd00::1]:8787']) expect([at, isNear(at)]).toEqual([at, true]);
    for (const at of ['192.169.1.1', '172.32.0.1', '8.8.8.8', '10.example.com', 'ride.example.com', '127.0.0.1:8787', '192.168.1', '']) expect([at, isNear(at)]).toEqual([at, false]);
  });
  it('is remembered', async () => {
    let kept: Record<string, string> = {}; vi.stubGlobal('window', globalThis); vi.stubGlobal('localStorage', { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => { kept[k] = v; } });
    const a = openStore(); expect(a.data.server).toBe(''); a.data.server = 'ride.example.com'; a.save(); await wait(300); expect(openStore().data.server).toBe('ride.example.com');
    kept = { 'duskline.1': JSON.stringify({ server: 'java script:1', name: 'Mira' }) }; expect([openStore().data.server, openStore().data.name]).toEqual(['', 'Mira']);
  });
});

/** A phone made of cardboard: answers what the test has written on it. */
function cardboard(create = createNearby) {
  const states = signal<PhoneState>(), asked: string[] = [], wishes: string[] = [], shelf: Record<string, string> = {}; let time = 1000, state: PhoneState = { port: 0, addresses: ['192.168.1.23'], found: [], problem: '' };
  const says: Record<string, unknown> = {}, tell = (s: Partial<PhoneState>) => { state = { ...state, ...s }; states.emit(state); };
  const native: Native = {
    WebSocket: class {} as never, get state() { return state; }, onState: states.on, ask: async (url) => { asked.push(url); const a = says[url]; return a === undefined ? null : { status: 200, text: typeof a === 'string' ? a : JSON.stringify(a) }; },
    host: (n) => { wishes.push(`host ${n}`); }, leave: () => { wishes.push('leave'); }, look: (on) => { wishes.push(`look ${on}`); }, refresh: () => { wishes.push('refresh'); },
  };
  const near = create(native, { getItem: (k) => shelf[k] ?? null, setItem: (k, v) => { shelf[k] = v; } }, () => time);
  return { near, native, asked, wishes, says, shelf, tell, async pass(ms: number, screen = 'friends') { for (let t = 0; t < ms; t += 100) { time += 100; near.step(screen, time); for (let i = 0; i < 4; i++) await Promise.resolve(); } } };
}
it('a build for a server of one\'s own knows its address, and never remembers it as if it had been typed', async () => {
  vi.stubEnv('VITE_SERVER', 'https://ride.example.com/'); vi.resetModules(); const { near } = cardboard((await import('../../src/app/nearby.ts')).createNearby); vi.unstubAllEnvs(); vi.resetModules();
  expect([near.server(''), near.model.server]).toEqual(['', 'ride.example.com']); expect([near.server('192.168.1.10:8787'), near.model.server]).toEqual(['192.168.1.10:8787', '192.168.1.10:8787']);
  expect([near.server('ride.example.com'), near.model.server]).toEqual(['', 'ride.example.com']); const plain = cardboard().near; expect([plain.server('ride.example.com'), plain.server(''), plain.model.server]).toEqual(['ride.example.com', '', '']);
});
const room = (code: string, more: object = {}) => ({ v: PROTOCOL, code, host: 'Mira', riders: 1, mode: 0, time: 0, phase: 'lobby', ...more });

describe('rooms nearby', () => {
  it('are looked for only while somebody looks at the list', async () => {
    const p = cardboard(); p.tell({ found: [{ name: 'Mira', at: '192.168.1.30:8787' }] }); await p.pass(5000, 'title'); expect([p.asked, p.wishes.filter((w) => w.startsWith('look'))]).toEqual([[], []]);
    p.says['http://192.168.1.30:8787/rooms'] = { rooms: [room('amber-gull-42', { riders: 3 })] }; await p.pass(10000);
    expect(p.near.model.rooms).toEqual([{ code: 'amber-gull-42', host: 'Mira', riders: 3, mode: 0, time: 0, phase: 'lobby', at: '192.168.1.30:8787' }]); expect(p.asked.length).toBeGreaterThan(2); expect(p.asked.length).toBeLessThan(6);
      expect(p.wishes.filter((w) => w === 'refresh').length).toBeLessThan(8);
    const n = p.asked.length; await p.pass(9000, 'lobby'); expect([p.asked.length, p.near.model.rooms, p.wishes.filter((w) => w.startsWith('look'))]).toEqual([n, [], ['look true', 'look false']]);
  });
  it('come from many phones, the fullest first, and leave the list when their phone does', async () => {
    const p = cardboard(), at = ['192.168.1.30:8787', '192.168.1.31:8787', '192.168.1.32:8788', '192.168.1.1:8787']; p.tell({ found: at.map((a) => ({ name: '', at: a })) });
    p.says[`http://${at[0]}/rooms`] = { rooms: [room('a'), room('b', { riders: 4, phase: 'racing' })] }; p.says[`http://${at[1]}/rooms`] = { rooms: [room('a', { riders: 4 }), { junk: true }, null, 'x'] };
      p.says[`http://${at[2]}/rooms`] = '<html>a printer</html>'; await p.pass(3000);
    expect(p.near.model.rooms.map((r) => `${r.at.slice(-7, -5)} ${r.code} ${r.riders}`)).toEqual(['31 a 4', '30 b 4', '30 a 1']);
    delete p.says[`http://${at[1]}/rooms`]; p.tell({ found: at.filter((_, i) => i !== 1).map((a) => ({ name: '', at: a })) }); await p.pass(14000); expect(p.near.model.rooms.map((r) => r.code)).toEqual(['b', 'a']);
    p.tell({ found: [] }); await p.pass(9000); expect(p.near.model.rooms).toHaveLength(2);                                 // no longer announced, but it answers: it stays
  });
  it('say in plain words what is in the way', async () => {
    const p = cardboard(); await p.pass(1000); expect([p.near.model.looking, p.near.model.note]).toEqual([true, '']); await p.pass(4000); p.tell({}); expect(p.near.model.looking).toBe(false);
    p.tell({ addresses: [] }); expect([p.near.model.wifi, p.near.model.note]).toEqual([false, expect.stringContaining('hotspot')]); p.tell({ addresses: ['10.0.0.7'], problem: 'This phone could not open a room: no' });
      expect(p.near.model.note).toContain('could not open');
    p.tell({ problem: '', found: [{ name: 'Teo', at: '192.168.1.30:8787' }] }); p.says['http://192.168.1.30:8787/rooms'] = { rooms: [room('old', { v: PROTOCOL + 1 })] }; await p.pass(3000);
      expect([p.near.model.rooms, p.near.model.note]).toEqual([[], expect.stringContaining('another version')]);
  });
  it('know the way to a room on this phone, also when its address changes', async () => {
    const p = cardboard(), going = p.near.to(null, 'Mira'); expect(p.wishes.at(-1)).toBe('host Mira'); p.tell({ port: 8788 }); await going; const code = p.near.code();
    expect(code).toMatch(/^[a-z]+-[a-z]+-\d\d$/); expect(p.near.code()).toBe(code);                                         // whoever got lost finds back under the same code
    expect([p.near.phone, p.near.link(code)]).toEqual([{ address: 'http://192.168.1.23:8788' }, `http://192.168.1.23:8788/?room=${code}`]); expect(inviteWords({ code, link: p.near.link(code), phone: p.near.phone })).toContain('Join the Wi-Fi I am on');
    p.tell({ addresses: ['192.168.43.1', '192.168.1.23'] }); expect(p.near.link(code)).toBe(`http://192.168.43.1:8788/?room=${code}`); p.tell({ addresses: [] }); expect([p.near.phone, p.near.link(code)]).toEqual([{ address: '' }, '']);
    p.near.leave(); expect([p.near.phone, p.wishes.at(-1)]).toEqual([null, 'leave']); p.shelf['duskline.room'] = JSON.stringify([code, Date.now() - 13 * 3600e3]); expect(p.near.code()).not.toBe(code); p.shelf['duskline.room'] = '{';
      expect(p.near.code()).toBeTruthy();
    const fails = p.near.to(null, 'Mira'); p.tell({ port: 0, problem: 'This phone could not open a room: no' }); await expect(fails).rejects.toThrow('could not open a room');
    await p.near.to('192.168.1.30:8787', 'Mira'); expect([p.near.phone, p.near.link('x')]).toEqual([null, 'http://192.168.1.30:8787/?room=x']);
    await p.near.to('', 'Mira'); expect(p.near.link('x')).toBe(''); await expect(p.near.transport.open('x')).rejects.toThrow('First type the address'); p.near.server('ride.example.com/duskline');
      expect(p.near.link('x')).toBe('https://ride.example.com/duskline/?room=x');
  });
  it('open a room on a phone that is so busy with its first pictures that the page stands still: what the phone has answered meanwhile counts', async () => {
    const p = cardboard(), going = p.near.to(null, 'Mira'), code = p.near.code(); setTimeout(() => { p.tell({ port: 8787 }); }, 300); const end = Date.now() + 8600; while (Date.now() < end); await going; expect(p.near.link(code)).toBe(`http://192.168.1.23:8787/?room=${code}`);
  }, 20000);
  it('ask a server on the internet over https, and one at home over the phone', async () => {
    const p = cardboard(), fetched: string[] = []; vi.stubGlobal('fetch', async (u: string) => { fetched.push(u); if (u.includes('gone')) throw new TypeError('no'); return { ok: true, json: async () => ({ rooms: [room('far')] }) }; });
    expect(await p.near.transport.rooms!()).toEqual([]); p.near.server('ride.example.com'); expect(p.near.model.answers).toBeNull(); expect(await p.near.transport.rooms!()).toEqual([room('far')]);
      expect([fetched, p.near.model.answers]).toEqual([['https://ride.example.com/rooms'], true]);
    p.near.server('gone.example.com'); expect(await p.near.transport.rooms!()).toEqual([]); expect(p.near.model.answers).toBe(false);
    p.near.server('ride.example.com'); const late = p.near.transport.rooms!(); p.near.server('192.168.1.10:8787'); expect([await late, p.near.model.answers]).toEqual([[], null]); fetched.length = 2;       // chosen another one meanwhile
    expect(await p.near.transport.rooms!()).toEqual([]); p.says['http://192.168.1.10:8787/rooms'] = { rooms: [room('home')] }; expect(await p.near.transport.rooms!()).toEqual([room('home')]); expect([p.near.model.answers, fetched.length]).toEqual([true, 2]);
  });
  it('keep the fastest times where one rides, under a word of their own', async () => {
    const p = cardboard(), kept: Record<string, string> = {}, bodies: any[] = [], fetched: [string, RequestInit?][] = [], list = (name: string) => ({ times: [{ id: 'me', name, ms: 200000, color: 1 }] });
      vi.stubGlobal('localStorage', { getItem: (k: string) => kept[k] ?? null, setItem: (k: string, v: string) => { kept[k] = v; } });
    vi.stubGlobal('fetch', async (u: string, o?: RequestInit) => { fetched.push([u, o]); return new Response(JSON.stringify(list('far')), { headers: { 'content-type': 'application/json' } }); }); const was = p.native.ask;
      p.native.ask = async (u, body) => { bodies.push([u, body && JSON.parse(body)]); return u.startsWith('http://192.168.1.30:8787/times') ? { status: 200, text: JSON.stringify(list('near')) } : was(u, body); };
    const changed = vi.fn(), board = createTimes(changed, (c) => served(c, p.near.times, true)); await board.open(); expect(board.top).toEqual([]); await board.submit('Mira', 1, 200000);
      expect([board.top, bodies, fetched]).toEqual([[], [], []]);      // alone, without any server
    await p.near.to('192.168.1.30:8787', ''); await board.submit('Mira', 1, 200000); expect(board.top.map((r) => r.name)).toEqual(['near']);
      expect(bodies[0]).toEqual(['http://192.168.1.30:8787/times', { me: kept['duskline.id.near'], name: 'Mira', ms: 200000, color: 1 }]);
    p.near.leave(); await board.open(); expect(board.top).toEqual([]); p.near.server('ride.example.com'); await board.open(); expect(board.top.map((r) => r.name)).toEqual(['far']); await board.submit('Mira', 1, 190000);
    expect(fetched.map(([u, o]) => [u, o?.method, o?.headers])).toEqual([[`https://ride.example.com/times?me=${kept['duskline.id@ride.example.com']}`, undefined, undefined], ['https://ride.example.com/times', 'POST', undefined]]);
    p.near.server('other.example.com'); await board.open(); const words = ['near', '@ride.example.com', '@other.example.com'].map((k) => kept[`duskline.id${k === 'near' ? '.near' : k}`]); expect([new Set(words).size, words.every((w) => /^[a-z0-9]{16,40}$/.test(w))]).toEqual([3, true]);          // who runs one server cannot write in one's name on another
  });
  it('are reached through the app wherever it has found them, never by the browser itself', async () => {
    vi.stubGlobal('WebSocket', class { constructor(url: string) { throw new Error(`the browser was asked for ${url}`); } }); vi.stubGlobal('fetch', async (u: string) => { throw new Error(`the browser was asked for ${u}`); });
    vi.stubGlobal('localStorage', { getItem: () => null, setItem: () => {} });
    for (const at of ['192.168.1.30:8787', '10.9.8.7:8788', '[fe80::1234%wlan0]:8787', '[fd12::7]:8787']) {
      const p = cardboard(), lines: string[] = []; (p.native as { WebSocket: unknown }).WebSocket = class { onclose?: (e: object) => void; constructor(url: string) { lines.push(url); setTimeout(() => this.onclose?.({ code: 1006 })); } close() {} };
      p.says[`http://${at}/rooms`] = { rooms: [room('amber-gull-42')] }; p.tell({ found: [{ name: 'Teo', at }] }); await p.pass(3000); expect(p.near.model.rooms.map((r) => r.at)).toEqual([at]);
      await p.near.to(at, 'Mira'); await expect(p.near.transport.open('amber-gull-42')).rejects.toThrow('That phone does not answer any more.'); expect(lines).toEqual([`ws://${at}/ws`]);
      await p.near.times(); expect(p.asked.at(-1)).toContain(`http://${at}/times?me=`);
    }
  });
  it('let a player back in after the page has started again by itself, but not for long and never by a strange address', async () => {
    vi.useFakeTimers({ toFake: ['Date'] }); const p = cardboard(); expect(p.near.back()).toBeNull(); await p.near.to('192.168.1.30:8787', ''); p.near.keep('amber-gull-42'); expect(p.near.back()).toEqual({ at: '192.168.1.30:8787', room: 'amber-gull-42' });
    vi.advanceTimersByTime(2 * 60e3); p.near.keep('amber-gull-42'); vi.advanceTimersByTime(2 * 60e3); expect(p.near.back()?.room).toBe('amber-gull-42'); vi.advanceTimersByTime(2 * 60e3); expect(p.near.back()).toBeNull();
    p.near.leave(); p.near.keep('amber-gull-42'); expect(p.near.back()).toEqual({ at: '', room: 'amber-gull-42' }); p.near.keep(''); expect(p.near.back()).toBeNull();
    for (const bad of ['{', '[]', JSON.stringify(['evil.example.com', 'amber-gull-42', Date.now()]), JSON.stringify([null, '../x', Date.now()]), JSON.stringify([7, 'amber-gull-42', Date.now()])]) { p.shelf['duskline.back'] = bad; expect(p.near.back()).toBeNull(); } vi.useRealTimers();
  });
  it('hand a link to whoever can share it', () => { const p = cardboard(), said: string[] = []; vi.stubGlobal('DusklineApp', { share: (t: string) => said.push(t) }); p.near.share('come'); expect(said).toEqual(['come']); });
});

describe('from phone to phone', () => {
  interface Person { phone: StandIn; near: Nearby; mp: Multiplayer; native: Native }
  const person = (): Person => { const phone = createStandIn(), native = createNative(phone.port), near = createNearby(native, null), mp = createMultiplayer({ transport: near.transport, countdownMs: 1000, lead: true });
    cleanup.push(() => phone.stop(), () => mp.leave()); return { phone, near, mp, native }; };
  const at = (p: Person) => `127.0.0.1:${p.native.state.port}`;

  it('one opens a room, others find it, ride, and go on when the first one leaves', { timeout: 25000 }, async () => {
    const [ann, bo, cy] = [person(), person(), person()], profile = (name: string) => ({ name, look: LOOK }); await ann.near.to(null, 'Ann'); await ann.mp.join(ann.near.code(), profile('Ann')); await until(() => ann.mp.isHost);
      ann.mp.setSettings({ open: true });
    const eyes = setInterval(() => { for (const p of [bo, cy]) p.near.step(p.mp.status === 'offline' ? 'friends' : 'lobby', performance.now()); }, 50); cleanup.push(() => clearInterval(eyes));
    for (const p of [bo, cy]) p.phone.found([`${at(ann)} Ann`]); await until(() => bo.near.model.rooms.length && cy.near.model.rooms.length); const found = bo.near.model.rooms[0];
      expect(found).toMatchObject({ host: 'Ann', riders: 1, phase: 'lobby', at: at(ann) });
    for (const [i, p] of [bo, cy].entries()) { await p.near.to(found.at, ''); await p.mp.join(found.code, profile(['Bo', 'Cy'][i])); } await until(() => [ann, bo, cy].every((p) => p.mp.players.size === 3));
    ann.mp.startRace(); const ride = setInterval(() => { for (const { mp } of [ann, bo, cy]) if (mp.race.phase !== 'lobby') mp.sendState(weave(performance.now() - mp.race.startAt)); }, 16); cleanup.push(() => clearInterval(ride));
    await until(() => [ann, bo, cy].every((p) => p.mp.race.phase === 'racing')); await wait(1200); const out = blank(), s = bo.mp.sample(cy.mp.selfId, performance.now(), out)!, real = weave(s.t);
      expect(100 * Math.hypot(s.x - real.x, s.z - real.z)).toBeLessThan(5);
    // Ann has enough, but the others ride over her phone: it stays until they are done.
    await ann.mp.leave(); ann.near.leave(); await wait(2500); expect([bo.mp.status, bo.mp.isHost, bo.mp.players.size, ann.native.state.port > 0]).toEqual(['online', true, 2, true]);
    await bo.mp.leave(); await cy.mp.leave(); await until(() => ann.native.state.port === 0);
    await bo.near.to(found.at, ''); await expect(bo.mp.join(found.code, profile('Bo'))).rejects.toThrow('That phone does not answer any more.');
  });

  it('a server at home that one types in works like any other', { timeout: 15000 }, async () => {
    const s = await startServer({ port: 0, host: '127.0.0.1', dist: '/nowhere', warm: false }), ann = person(), bo = person(); cleanup.push(() => s.close());
    for (const [p, name] of [[ann, 'Ann'], [bo, 'Bo']] as const) { await p.near.to(`127.0.0.1:${s.port}`, ''); await p.mp.join('amber-gull-42', { name, look: LOOK }); } await until(() => ann.mp.players.size === 2 && bo.mp.players.size === 2);
      expect([ann.mp.kind, bo.mp.isHost]).toEqual(['server', false]);
  });
});
