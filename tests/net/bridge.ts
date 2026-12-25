/** Stands in for the phone around the page (android/…/Bridge.java). With JAVA_SERVER=1 it is the real thing, run by the java on this computer; otherwise a copy of its manners in JavaScript, with real sockets. */
import { get, request } from 'node:http';
import { WebSocket as Client } from 'ws';
import type { PhoneState } from '../../src/net/native-socket.ts';
import { JAVA, phone, startServer, type RunningServer } from './serve.ts';

export interface StandIn {
  /** What the app hands to the page. */
  port: MessagePort;
  /** What the phone was asked to do and only Android can do, in order. */
  wishes: unknown[][];
  addresses(list: string[]): void;
  /** All names of other phones that are in the air, "192.168.1.30:8787 Teo", and the address of the phone whose hotspot this one is on. */
  found(names: string[], gateway?: string): void;
  /** The page is loaded anew: a new end of a new channel. */
  again(): MessagePort;
  stop(): Promise<void>;
}

const NEAR = /^(?:10\.|192\.168\.|172\.(?:1[6-9]|2\d|3[01])\.|169\.254\.)/, HOME = ['192.168.1.23'];

interface Options { addresses?: string[]; dist?: string; /** Refuses this computer itself, as the app does: only its own server and the network count. */ strict?: boolean }
export const createStandIn = (o: Options = {}): StandIn => (JAVA ? inJava(o) : inScript(o));
/** An address like those in a Wi-Fi under which this computer reaches itself, '' if it has none, or if something in between changes who is calling. With JAVA_SERVER=1 only. */
export async function place(): Promise<string> {
  const all = await new Promise<string[]>((done) => phone().ask({ do: 'places' }, (m) => { done(m.places); return false; })), s = await startServer({ port: 0, dist: '/nowhere', warm: false });
  try { for (const host of all) if (await status(host, s.port) === 200) return host; return ''; } finally { await s.close(); }
}
/** What a server answers to somebody who comes for the first time, 0 for nothing. */
export const status = (host: string, port: number) => new Promise<number>((done) => { get({ host, port, path: '/rooms', agent: false }, (r) => { r.resume(); done(r.statusCode!); }).on('error', () => done(0)); });
/** native.test.ts switches this on: then all lines of our own client in server.test.ts go over the app. */
export const through = { app: false };

function inJava(o: Options): StandIn {
  const d = phone(), wishes: unknown[][] = [], id = 1e6 + Math.floor(Math.random() * 1e8); let mine: MessagePort | null = null, gone = () => {};
  const tell = (m: Record<string, unknown>) => d.ask({ ...m, id }, hear);
  const hear = (t: Record<string, any>) => { if (t.events) mine?.postMessage(JSON.stringify(t.events)); if (t.wish) wishes.push(t.wish); if (t.stopped) gone(); return true; };
  tell({ do: 'bridge', addresses: o.addresses ?? HOME, dist: o.dist, strict: !!o.strict });
  const again = () => { mine?.close(); const c = new MessageChannel(); mine = c.port1; mine.onmessage = (e) => tell({ do: 'hear', text: e.data }); tell({ do: 'begin' }); return c.port2; };
  const stop = () => new Promise<void>((done) => { gone = () => { mine?.close(); done(); }; tell({ do: 'stop' }); setTimeout(gone, 5000).unref(); });           // or it has died before
  return { port: again(), wishes, again, addresses: (addresses) => tell({ do: 'addresses', addresses }), found: (names, gateway) => tell({ do: 'found', names, gateway }), stop };
}

function inScript(o: Options): StandIn {
  const wishes: unknown[][] = [], lines = new Map<number, Client>(); let mine: MessagePort | null = null, server: RunningServer | null = null, leaving = false, batch: unknown[] = [];
  let addresses = o.addresses ?? HOME, found: PhoneState['found'] = [], name = '', said = '';
  const say = (...e: unknown[]) => { if (!batch.length) setImmediate(() => { const all = JSON.stringify(batch); batch = []; mine?.postMessage(all); }); batch.push(e); };
  const announce = () => { const now = server && addresses.length ? `${addresses.join()}:${server.port} ${name}` : ''; if (now !== said) wishes.push(['announce', said = now, now ? server!.port : 0]); };
  const state = () => { announce(); say('state', { port: server?.port ?? 0, addresses, found, problem: '' }); };
  /** The other phones of the tests are other ports of this computer. */
  const allowed = (url: string, kind: string) => {
    const u = /^(\w+):\/\/(\d+\.\d+\.\d+\.\d+)(?::(\d+))?(\/[\w./?=&%-]*)?$/.exec(url); if (!u || u[1] !== kind || Number(u[3]) > 65535 || u[2].split('.').some((n) => Number(n) > 255)) return false;
    return u[2].startsWith('127.') ? !o.strict || Number(u[3]) === server?.port : NEAR.test(u[2]);
  };
  const forget = () => { for (const ws of lines.values()) { ws.removeAllListeners(); ws.on('error', () => {}); ws.close(1001); } lines.clear(); };
  const wish: Record<string, (...a: any[]) => void> = {
    open(id: number, url: string) {
      if (!allowed(url, 'ws')) return say('close', id, 1006, '');
      const ws = new Client(url); lines.set(id, ws);
      ws.on('open', () => say('open', id)); ws.on('message', (d) => { if (ws.readyState === ws.OPEN) say('text', id, String(d)); }); ws.on('error', () => {}); ws.on('close', (code, why) => { lines.delete(id); say('close', id, code, String(why)); });
    },
    send(id: number, text: string) { const ws = lines.get(id); ws?.send(text, () => { if (ws.bufferedAmount === 0) say('slow', id, 0); }); if (ws?.bufferedAmount) say('slow', id, ws.bufferedAmount); },
    close(id: number, code: number) { const ws = lines.get(id); if (ws?.readyState === ws?.CONNECTING) ws?.terminate(); else ws?.close(code === 1005 ? undefined : code); },
    ask(id: number, method: string, url: string, body: string) {
      if (!allowed(url, 'http')) return say('said', id, 0, '');
      const q = request(url, { method, timeout: 4000 }, (r) => { let t = ''; r.setEncoding('utf8'); r.on('data', (d) => { t += d; }); r.on('end', () => say('said', id, r.statusCode, t)); });
      q.on('timeout', () => q.destroy()); q.on('error', () => say('said', id, 0, '')); q.end(body);
    },
    async host(who: string) { leaving = false; name = who || 'Duskline'; server ??= await startServer({ port: 0, host: '127.0.0.1', dist: o.dist ?? '/nowhere', warm: false }); state(); },
    leave() { leaving = true; }, look(on: boolean) { wishes.push(['look', on]); }, state, seen() {},
  };
  const pulse = setInterval(() => { if (server && leaving && !server.stats().players) { void server.close(); server = null; state(); } }, 1000);
  const again = () => { forget(); mine?.close(); leaving = true; const c = new MessageChannel(); mine = c.port1; mine.onmessage = (e) => { const [what, ...a] = JSON.parse(e.data); wish[what]?.(...a); }; wishes.push(['look', false]); state(); return c.port2; };
  const read = (n: string) => { const at = n.split(' ')[0]; return { at, name: n.slice(at.length + 1) }; };
  return { port: again(), wishes, again, addresses(list) { addresses = list; state(); }, found(names) { found = names.map(read); state(); }, async stop() { clearInterval(pulse); forget(); await server?.close(); mine?.close(); } };
}
