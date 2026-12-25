/** Nearby.java itself, in an Android made of cardboard (phone/android.txt): what others hear of its room, how it hears of theirs, and what is left when the app ends. The page over it is the real one.
 *  Needs a JDK, so it runs with JAVA_SERVER=1 only: npm run test:phone. */
import { networkInterfaces } from 'node:os';
import { afterEach, describe, expect, it } from 'vitest';
import { WebSocket as Client } from 'ws';
import { createNearby, isNear } from '../../src/app/nearby.ts';
import { createMultiplayer } from '../../src/net/index.ts';
import { createNative, type Native } from '../../src/net/native-socket.ts';
import { place } from './bridge.ts';
import { JAVA, phone } from './serve.ts';
import { LOOK } from './sim.ts';

const wait = (ms: number) => new Promise<void>((done) => { setTimeout(done, ms); });
const until = async (ok: () => unknown, ms = 4000) => { for (const end = Date.now() + ms; !await ok();) { if (Date.now() > end) throw new Error(`waited in vain for ${ok}`); await wait(5); } };
const cleanup: (() => unknown)[] = [];
afterEach(async () => { for (const fn of cleanup.splice(0).reverse()) await fn(); await until(async () => !(await air()).length); });

/** All names on the network, after some have come and others gone. `busy`: so many announcements fail from now on. */
const air = (m: { come?: string[]; go?: string[]; busy?: number } = {}) => new Promise<string[]>((done) => phone().ask({ do: 'air', ...m }, (t) => { done(t.air); return false; }));
/** `open`: searches, announcements and questions that Android has not done with. */
interface How { open: number; ears: boolean; pace: boolean; /** The display does not go dark. */ awake: boolean; watching: number; threads: number }

let count = 5e8;
/** A phone with the app. It has these addresses, or those of this computer. */
async function home(addresses?: string[]) {
  const id = ++count; let mine: MessagePort | null = null, hello = (_: string) => {}, told = (_: How) => {};
  const say = (what: string, more: object = {}) => phone().ask({ do: what, id, ...more }, (t) => {
    if (t.events) mine?.postMessage(JSON.stringify(t.events)); if (t.hello) hello(t.hello); if (t.how) told(t.how);
    return true;
  });
  /** A page that is loaded, and gets the channel to the app. */
  const load = async (what: string): Promise<Native> => {
    mine?.close(); const c = new MessageChannel(), greeting = new Promise<string>((done) => { hello = done; }); mine = c.port1; say(what, { addresses }); expect(await greeting).toBe('duskline-nearby');
    c.port1.onmessage = (e) => say('home hears', { text: e.data }); return createNative(c.port2);
  };
  cleanup.push(() => { say('home ends'); mine?.close(); });
  return { native: await load('home'), again: () => load('home loads'), say, how: () => new Promise<How>((done) => { told = done; say('how'); }) };
}
const seen = (n: Native) => n.state.found.map((f) => `${f.name}@${f.at}`).sort().join(' ');

describe.runIf(JAVA)('the app on a phone', () => {
  it('finds rooms by their names, whatever other phones do or leave undone', { timeout: 20000 }, async () => {
    const me = await home(['192.168.1.23']), { native } = me, gone = 'Gone@192.168.1.99:8787'; await air({ come: ['192.168.1.99:8787 Gone', 'Printer'] });
    // Somebody has gone without a word, so the name is still there and nobody would answer for it. Meanwhile the screen is opened again and again, as people do who wait for each other.
    for (let i = 0; i < 12; i++) { native.look(true); await until(() => seen(native) === gone); native.look(false); await until(() => !seen(native)); }
    native.look(true); await until(() => seen(native) === gone); const at = performance.now();
    await air({ come: ['192.168.1.30:8787 Teo', '192.168.1.31:8787 Kai'] }); await air({ go: ['192.168.1.31:8787 Kai'] }); await air({ come: ['192.168.1.32:8787 Ann'] });
    await until(() => seen(native) === `Ann@192.168.1.32:8787 ${gone} Teo@192.168.1.30:8787`); expect(performance.now() - at).toBeLessThan(3000);
    expect((await me.how()).open).toBe(1);                                          // one search, and no question to anybody
    await air({ go: ['192.168.1.32:8787 Ann', '192.168.1.30:8787 Teo'] }); await until(() => seen(native) === gone); await air({ go: ['192.168.1.99:8787 Gone', 'Printer'] });
    // On somebody's hotspot that phone is worth a try, also when its name never comes.
    me.say('home in', { net: { name: 'wlan0', at: '192.168.43.57', behind: '192.168.43.1' } }); await until(() => seen(native) === '@192.168.43.1:8787'); me.say('home in'); await until(() => !seen(native));
  });

  it('says where its room is, and says it anew when that changes', { timeout: 25000 }, async () => {
    const me = await home(['192.168.1.23']), { native } = me; native.host('Mira'); await until(() => native.state.port);
    const { port } = native.state, is = (name: string, ms?: number) => until(async () => (await air()).join('|') === name, ms);
    await is(`192.168.1.23:${port} Mira`); native.look(true); await wait(50); expect(seen(native)).toBe('');                       // and does not take itself for somebody else
    // The hotspot is switched on. Android tells nobody, but a look now and then shows it.
    me.say('home has', { addresses: ['192.168.43.1', '192.168.1.23'] }); await is(`192.168.43.1,192.168.1.23:${port} Mira`, 5000);
    me.say('home has', { addresses: [] }); me.say('home in'); await is(''); expect(native.state.port).toBe(port);                  // out of the Wi-Fi: nobody could come, but the room is still there
    // Android has other things to do for a moment. That is no reason to stay unknown for the whole evening.
    await air({ busy: 1 }); me.say('home has', { addresses: ['10.0.0.7'] }); me.say('home in'); await wait(300); expect(await air()).toEqual([]); await is(`10.0.0.7:${port} Mira`, 8000);
    for (let i = 0; i < 12; i++) { me.say('home has', { addresses: [`10.0.0.${i + 8}`] }); native.refresh(); await is(`10.0.0.${i + 8}:${port} Mira`); }
    expect((await me.how()).open).toBe(2);                                          // this name, and the search
    native.leave(); await is('', 8000); await until(() => native.state.port === 0);
  });

  it('keeps its room in the background, listens only while somebody looks, and leaves nothing behind', { timeout: 20000 }, async () => {
    const me = await home(['192.168.1.23']), { native } = me; expect(await me.how()).toMatchObject({ open: 0, ears: false, pace: false, awake: false, watching: 1 });
    native.host('Mira'); native.look(true); await until(() => native.state.port); const { port } = native.state, url = `ws://127.0.0.1:${port}/ws`;
    await until(async () => (await me.how()).open === 2); const ws = new native.WebSocket(url); await until(() => ws.readyState === 1); await until(async () => (await me.how()).pace); expect(await me.how()).toMatchObject({ ears: true, awake: true });
    me.say('home pauses'); await until(async () => (await me.how()).open === 1); expect([await air(), (await me.how()).ears, ws.readyState]).toEqual([[`192.168.1.23:${port} Mira`], false, 1]);
    me.say('home resumes'); await until(async () => (await me.how()).open === 2); expect((await me.how()).ears).toBe(true);
    // The page is loaded anew. It looks at nothing yet, and the room of the page before waits for those who are in it.
    const guest = new Client(url); let inside = false; cleanup.push(() => guest.terminate()); guest.on('error', () => {});
    guest.on('message', (d) => { const { t } = JSON.parse(String(d)); if (t === 'hello') guest.send('{"t":"join","room":"x"}'); inside ||= t === 'room'; }); await until(() => inside);
    const next = await me.again(); await until(() => next.state.port === port); expect(await me.how()).toMatchObject({ open: 1, awake: true });          // somebody is still in its room
    me.say('home ends'); await until(async () => !(await air()).length);
    await until(async () => { const h = await me.how(); return h.open === 0 && h.watching === 0 && !h.ears && !h.pace && h.threads === 0; }, 8000);
  });

  it('leads from the name to the ride', { timeout: 20000 }, async (t) => {
    const at = await place(); if (!at) return t.skip(); const ann = await home([at]), bo = await home(['192.168.77.30']);
    const rider = ({ native }: typeof ann) => { const near = createNearby(native, null), mp = createMultiplayer({ transport: near.transport }); cleanup.push(() => mp.leave()); return { near, mp }; }, a = rider(ann), b = rider(bo);
    bo.say('home in', { net: { name: 'wlan0', at: '192.168.77.30' } });
    await a.near.to(null, 'Ann'); await a.mp.join(a.near.code(), { name: 'Ann', look: LOOK }); await until(() => a.mp.isHost); a.mp.setSettings({ open: true });
    const eyes = setInterval(() => b.near.step(b.mp.status === 'offline' ? 'friends' : 'lobby', performance.now()), 50); cleanup.push(() => clearInterval(eyes));
    await until(() => b.near.model.rooms.length); const [room] = b.near.model.rooms; expect(room).toMatchObject({ host: 'Ann', riders: 1, at: `${at}:${ann.native.state.port}` });
    await b.near.to(room.at, 'Bo'); await b.mp.join(room.code, { name: 'Bo', look: LOOK }); await until(() => a.mp.players.size === 2 && b.mp.players.size === 2);
  });

  it('knows its own addresses, and which of them lead to the mobile network', { timeout: 10000 }, async (t) => {
    const all = Object.entries(networkInterfaces()).flatMap(([name, list]) => list!.filter((a) => a.family === 'IPv4' && !a.internal).map((a) => ({ name, at: a.address }))), on = (at: string) => all.find((a) => a.at === at)?.name;
    const { native, say } = await home(), told: string[][] = []; native.onState((s) => told.push(s.addresses)); native.refresh(); await until(() => told.length);
    const own = told.at(-1)!; if (!own.length) return t.skip();                     // this computer is in no such network
    expect(own.every((at) => isNear(at) && on(at) && !/^(?:rmnet|ccmni|tun)/.test(on(at)!))).toBe(true);          // the names that mobile networks and tunnels have on phones
    say('home in', { net: { mobile: true, name: on(own[0]) } }); await until(() => !native.state.addresses.includes(own[0])); expect(native.state.addresses).toEqual(own.filter((at) => on(at) !== on(own[0])));
  });
});
